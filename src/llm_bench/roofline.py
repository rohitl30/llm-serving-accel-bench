"""Analytical prefill compute / decode memory-bandwidth roofline and disaggregated P/D model."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from llm_bench.compatibility import (
    PRECISION_BYTES_PER_PARAM,
    PRECISION_KV_BYTES,
    CompatibilityStatus,
    lookup_compatibility,
)
from llm_bench.memory_model import estimate_feasibility
from llm_bench.specs import AcceleratorSpec, ModelSpec


class RooflineEstimate(BaseModel):
    """Analytical first-principles performance estimate (explicitly NOT measured hardware telemetry)."""

    data_source: Literal["analytical_estimate"] = "analytical_estimate"
    model_id: str
    accelerator_id: str
    precision: str
    compatibility_status: CompatibilityStatus
    compute_path: str
    prompt_len: int
    output_len: int
    batch_size: int
    fits_in_memory: bool
    mfu_assumed: float
    bw_efficiency_assumed: float
    effective_tflops: float
    effective_bw_gb_s: float
    prefill_flops: float
    prefill_ttft_ms: float
    prefill_tok_per_s: float
    decode_bytes_per_step: float
    decode_itl_ms: float
    decode_tok_per_s_per_req: float
    decode_tok_per_s_total: float
    e2e_latency_ms: float
    arithmetic_intensity_prefill: float
    arithmetic_intensity_decode: float
    ridge_point_flops_per_byte: float
    decode_bottleneck: Literal["memory_bound", "compute_bound"]


class DisaggregationEstimate(BaseModel):
    """Analytical comparison of aggregated vs disaggregated (P/D separated) serving."""

    data_source: Literal["analytical_estimate"] = "analytical_estimate"
    model_id: str
    accelerator_id: str
    precision: str
    prompt_len: int
    output_len: int
    decode_batch_size: int
    interconnect_name: str
    interconnect_bw_gb_s: float
    kv_transfer_mb: float
    kv_transfer_ms: float
    prefill_compute_ms: float
    aggregated_itl_p50_ms: float
    aggregated_itl_p99_interference_ms: float
    disaggregated_itl_ms: float
    disaggregated_ttft_ms: float
    itl_p99_reduction_pct: float
    note: str


def _prefill_flops(model: ModelSpec, prompt_len: int, batch_size: int) -> float:
    """First-principles forward prefill FLOPs: 2*N*T (projections/MLP) + 4*L*d_model*T^2 (attention QK^T & AV)."""
    total_tokens = prompt_len * batch_size
    linear_flops = 2.0 * model.params_count * total_tokens
    # Self-attention matmuls: QK^T (2*S^2*H) + AV (2*S^2*H) = 4*S^2*H per layer per sequence
    attn_flops = 4.0 * model.num_hidden_layers * model.hidden_size * (prompt_len**2) * batch_size
    return linear_flops + attn_flops


def estimate_roofline(
    model: ModelSpec,
    accelerator: AcceleratorSpec,
    precision: str,
    prompt_len: int = 4096,
    output_len: int = 256,
    batch_size: int = 1,
    mfu: float | None = None,
    bw_efficiency: float | None = None,
) -> RooflineEstimate:
    """Estimate prefill TTFT, decode ITL/TPOT, tok/s, and roofline regime analytically."""
    compat = lookup_compatibility(accelerator.accelerator_id, precision)
    feas = estimate_feasibility(
        model=model,
        accelerator=accelerator,
        precision=precision,
        context_len=prompt_len + output_len,
        batch_size=batch_size,
    )

    peak_tflops, compute_path = accelerator.peak_compute_tflops(precision)
    eff_mfu = mfu if mfu is not None else accelerator.default_mfu
    eff_bw_frac = bw_efficiency if bw_efficiency is not None else accelerator.default_bw_efficiency

    # Weight-only quantization runs matmuls on FP16/BF16 Tensor Cores; apply minor dequant overhead.
    dequant_penalty = (
        0.88 if precision in {"int4_awq", "int4_gptq", "int4_nf4_bnb", "gguf_q4_k_m"} else 1.0
    )
    effective_tflops = peak_tflops * eff_mfu * dequant_penalty
    effective_bw_gb_s = accelerator.memory_bw_gb_s * eff_bw_frac

    # Prefill is typically compute-bound at moderate/long prompt lengths.
    p_flops = _prefill_flops(model, prompt_len, batch_size)
    weight_bytes = model.params_count * PRECISION_BYTES_PER_PARAM[precision]
    kv_bytes_per_tok = model.kv_bytes_per_token(PRECISION_KV_BYTES[precision])

    prefill_compute_s = p_flops / (effective_tflops * 1e12)
    prefill_bw_s = weight_bytes / (effective_bw_gb_s * 1e9)
    prefill_s = max(prefill_compute_s, prefill_bw_s)
    prefill_ttft_ms = prefill_s * 1000.0
    prefill_tok_per_s = (prompt_len * batch_size) / prefill_s

    # Decode step: read all weights once + read active KV cache for all requests in batch.
    avg_ctx = prompt_len + (output_len / 2.0)
    decode_kv_read_bytes = kv_bytes_per_tok * avg_ctx * batch_size
    decode_bytes_per_step = weight_bytes + decode_kv_read_bytes

    decode_flops_per_step = (
        2.0 * model.params_count * batch_size
        + 4.0 * model.num_hidden_layers * model.hidden_size * avg_ctx * batch_size
    )

    decode_bw_s = decode_bytes_per_step / (effective_bw_gb_s * 1e9)
    decode_compute_s = decode_flops_per_step / (effective_tflops * 1e12)
    decode_step_s = max(decode_bw_s, decode_compute_s)
    decode_itl_ms = decode_step_s * 1000.0
    decode_tok_s_per_req = 1.0 / decode_step_s
    decode_tok_s_total = batch_size / decode_step_s
    e2e_ms = prefill_ttft_ms + max(output_len - 1, 0) * decode_itl_ms

    ridge = (effective_tflops * 1e12) / (effective_bw_gb_s * 1e9)
    ai_prefill = p_flops / max(weight_bytes, 1.0)
    ai_decode = decode_flops_per_step / max(decode_bytes_per_step, 1.0)
    bottleneck: Literal["memory_bound", "compute_bound"] = (
        "memory_bound" if decode_bw_s >= decode_compute_s else "compute_bound"
    )

    return RooflineEstimate(
        model_id=model.model_id,
        accelerator_id=accelerator.accelerator_id,
        precision=precision,
        compatibility_status=compat.status,
        compute_path=compute_path,
        prompt_len=prompt_len,
        output_len=output_len,
        batch_size=batch_size,
        fits_in_memory=feas.fits,
        mfu_assumed=round(eff_mfu, 3),
        bw_efficiency_assumed=round(eff_bw_frac, 3),
        effective_tflops=round(effective_tflops, 2),
        effective_bw_gb_s=round(effective_bw_gb_s, 1),
        prefill_flops=p_flops,
        prefill_ttft_ms=round(prefill_ttft_ms, 2),
        prefill_tok_per_s=round(prefill_tok_per_s, 1),
        decode_bytes_per_step=decode_bytes_per_step,
        decode_itl_ms=round(decode_itl_ms, 2),
        decode_tok_per_s_per_req=round(decode_tok_s_per_req, 2),
        decode_tok_per_s_total=round(decode_tok_s_total, 2),
        e2e_latency_ms=round(e2e_ms, 2),
        arithmetic_intensity_prefill=round(ai_prefill, 2),
        arithmetic_intensity_decode=round(ai_decode, 2),
        ridge_point_flops_per_byte=round(ridge, 2),
        decode_bottleneck=bottleneck,
    )


def estimate_disaggregated_vs_aggregated(
    model: ModelSpec,
    accelerator: AcceleratorSpec,
    precision: str,
    prompt_len: int = 8192,
    output_len: int = 256,
    decode_batch_size: int = 8,
    link_efficiency: float = 0.70,
    rpc_overhead_ms: float = 1.5,
) -> DisaggregationEstimate:
    """Model KV-cache transfer overhead and P/D interference mitigation in disaggregated serving."""
    prefill_est = estimate_roofline(
        model=model,
        accelerator=accelerator,
        precision=precision,
        prompt_len=prompt_len,
        output_len=1,
        batch_size=1,
    )
    decode_est = estimate_roofline(
        model=model,
        accelerator=accelerator,
        precision=precision,
        prompt_len=prompt_len,
        output_len=output_len,
        batch_size=decode_batch_size,
    )

    kv_bytes = model.kv_bytes_per_token(PRECISION_KV_BYTES[precision]) * prompt_len
    kv_mb = kv_bytes / (1024**2)
    eff_link_gb_s = accelerator.interconnect_bw_gb_s * link_efficiency
    kv_transfer_ms = (kv_bytes / (eff_link_gb_s * 1e9)) * 1000.0 + rpc_overhead_ms

    # Aggregated serving with chunked prefill stalls active decode steps by a prefill chunk slice.
    # Model conservative interference: 25% of a single long prefill stalls P99 ITL (or full slice if short).
    prefill_interference_ms = min(
        prefill_est.prefill_ttft_ms, max(prefill_est.prefill_ttft_ms * 0.35, 10.0)
    )
    agg_itl_p50 = decode_est.decode_itl_ms * 1.12
    agg_itl_p99 = decode_est.decode_itl_ms + prefill_interference_ms
    disagg_itl = decode_est.decode_itl_ms
    disagg_ttft = prefill_est.prefill_ttft_ms + kv_transfer_ms
    reduction_pct = ((agg_itl_p99 - disagg_itl) / max(agg_itl_p99, 1e-6)) * 100.0

    return DisaggregationEstimate(
        model_id=model.model_id,
        accelerator_id=accelerator.accelerator_id,
        precision=precision,
        prompt_len=prompt_len,
        output_len=output_len,
        decode_batch_size=decode_batch_size,
        interconnect_name=accelerator.interconnect_name,
        interconnect_bw_gb_s=accelerator.interconnect_bw_gb_s,
        kv_transfer_mb=round(kv_mb, 2),
        kv_transfer_ms=round(kv_transfer_ms, 2),
        prefill_compute_ms=round(prefill_est.prefill_ttft_ms, 2),
        aggregated_itl_p50_ms=round(agg_itl_p50, 2),
        aggregated_itl_p99_interference_ms=round(agg_itl_p99, 2),
        disaggregated_itl_ms=round(disagg_itl, 2),
        disaggregated_ttft_ms=round(disagg_ttft, 2),
        itl_p99_reduction_pct=round(reduction_pct, 1),
        note=(
            f"Assumes {link_efficiency:.0%} effective {accelerator.interconnect_name} BW "
            f"+ {rpc_overhead_ms:.1f} ms RPC overhead. Aggregated P99 assumes 35% prefill stall interference."
        ),
    )
