"""Exact GQA HBM / VRAM feasibility model across context lengths, batch sizes, and precisions."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from llm_bench.compatibility import (
    PRECISION_BYTES_PER_PARAM,
    PRECISION_KV_BYTES,
    CompatibilityStatus,
    lookup_compatibility,
)
from llm_bench.specs import GIB, AcceleratorSpec, ModelSpec

FeasibilityStatus = Literal["fits_with_headroom", "tight_fit", "oom", "unsupported_precision"]


class MemoryOverheadConfig(BaseModel):
    """Explicit runtime memory overhead assumptions (never hidden)."""

    cuda_or_runtime_fixed_gb: float = 1.2
    tpu_xla_runtime_fixed_gb: float = 1.5
    cpu_runtime_fixed_gb: float = 0.8
    kv_fragmentation_factor: float = 1.08
    activation_overhead_fraction_of_weights: float = 0.10
    recommended_headroom_fraction: float = 0.10


class FeasibilityResult(BaseModel):
    """Detailed VRAM / HBM memory breakdown and feasibility verdict (analytical_estimate)."""

    data_source: Literal["analytical_estimate"] = "analytical_estimate"
    model_id: str
    accelerator_id: str
    precision: str
    compatibility_status: CompatibilityStatus
    context_len: int
    batch_size: int
    kv_dtype_bytes: float
    weights_gib: float
    kv_cache_raw_gib: float
    kv_cache_with_frag_gib: float
    activation_gib: float
    runtime_fixed_gib: float
    total_required_gib: float
    accelerator_memory_gb: float
    utilization_pct: float
    headroom_gib: float
    fits: bool
    status: FeasibilityStatus
    overhead_assumption_note: str


def _fixed_runtime_gb(accel: AcceleratorSpec, overhead: MemoryOverheadConfig) -> float:
    if accel.vendor == "google_tpu":
        return overhead.tpu_xla_runtime_fixed_gb
    if accel.vendor == "cpu":
        return overhead.cpu_runtime_fixed_gb
    return overhead.cuda_or_runtime_fixed_gb


def kv_cache_gib(
    model: ModelSpec,
    context_len: int,
    batch_size: int,
    kv_dtype_bytes: float = 2.0,
) -> float:
    """Exact GQA KV cache memory in GiB: (2 * L * n_kv * d_head * bytes * S * B) / 1024^3."""
    return (model.kv_bytes_per_token(kv_dtype_bytes) * context_len * batch_size) / GIB


def estimate_feasibility(
    model: ModelSpec,
    accelerator: AcceleratorSpec,
    precision: str,
    context_len: int,
    batch_size: int = 1,
    kv_dtype_bytes: float | None = None,
    overhead: MemoryOverheadConfig | None = None,
) -> FeasibilityResult:
    """Estimate total HBM/VRAM footprint and feasibility for a serving configuration."""
    if precision not in PRECISION_BYTES_PER_PARAM:
        raise ValueError(f"Unsupported precision key: {precision!r}")
    if context_len <= 0 or batch_size <= 0:
        raise ValueError("context_len and batch_size must be positive integers.")

    oh = overhead or MemoryOverheadConfig()
    compat = lookup_compatibility(accelerator.accelerator_id, precision)
    kv_bytes = kv_dtype_bytes if kv_dtype_bytes is not None else PRECISION_KV_BYTES[precision]

    weights_bytes = model.params_count * PRECISION_BYTES_PER_PARAM[precision]
    weights_gib = weights_bytes / GIB

    kv_raw = kv_cache_gib(model, context_len, batch_size, kv_bytes)
    kv_with_frag = kv_raw * oh.kv_fragmentation_factor

    # Activation scratchpad scales modestly with batch and context; floor at fraction of weights.
    act_prefill_proxy_gib = (
        model.hidden_size * context_len * min(batch_size, 4) * 2 * 4  # ~4 intermediate tensors FP16
    ) / GIB
    activation_gib = max(
        weights_gib * oh.activation_overhead_fraction_of_weights,
        act_prefill_proxy_gib,
    )
    runtime_fixed = _fixed_runtime_gb(accelerator, oh)

    total = weights_gib + kv_with_frag + activation_gib + runtime_fixed
    headroom = accelerator.memory_gb - total
    util_pct = (total / accelerator.memory_gb) * 100.0

    fits = (total <= accelerator.memory_gb) and (compat.status != "unsupported")
    if compat.status == "unsupported":
        status: FeasibilityStatus = "unsupported_precision"
    elif total > accelerator.memory_gb:
        status = "oom"
    elif headroom < accelerator.memory_gb * oh.recommended_headroom_fraction:
        status = "tight_fit"
    else:
        status = "fits_with_headroom"

    note = (
        f"Assumes {oh.kv_fragmentation_factor:.2f}x KV fragmentation, "
        f"{runtime_fixed:.1f} GiB fixed runtime/workspace, "
        f"and {PRECISION_BYTES_PER_PARAM[precision]:.2f} B/param incl. quant metadata."
    )

    return FeasibilityResult(
        model_id=model.model_id,
        accelerator_id=accelerator.accelerator_id,
        precision=precision,
        compatibility_status=compat.status,
        context_len=context_len,
        batch_size=batch_size,
        kv_dtype_bytes=kv_bytes,
        weights_gib=round(weights_gib, 3),
        kv_cache_raw_gib=round(kv_raw, 3),
        kv_cache_with_frag_gib=round(kv_with_frag, 3),
        activation_gib=round(activation_gib, 3),
        runtime_fixed_gib=round(runtime_fixed, 3),
        total_required_gib=round(total, 3),
        accelerator_memory_gb=accelerator.memory_gb,
        utilization_pct=round(util_pct, 1),
        headroom_gib=round(headroom, 3),
        fits=fits,
        status=status,
        overhead_assumption_note=note,
    )


def max_feasible_batch_size(
    model: ModelSpec,
    accelerator: AcceleratorSpec,
    precision: str,
    context_len: int,
    max_search: int = 256,
    kv_dtype_bytes: float | None = None,
    overhead: MemoryOverheadConfig | None = None,
) -> int:
    """Return the largest integer batch size that fits in memory (0 if even batch=1 OOMs or unsupported)."""
    lo, hi, best = 1, max_search, 0
    while lo <= hi:
        mid = (lo + hi) // 2
        res = estimate_feasibility(
            model=model,
            accelerator=accelerator,
            precision=precision,
            context_len=context_len,
            batch_size=mid,
            kv_dtype_bytes=kv_dtype_bytes,
            overhead=overhead,
        )
        if res.fits:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return best
