"""Tests for model specs, exact GQA KV-cache math, HBM feasibility, and compatibility matrix."""

from __future__ import annotations

import pytest

from llm_bench.compatibility import (
    PRECISIONS,
    get_compatibility_matrix,
    lookup_compatibility,
)
from llm_bench.memory_model import estimate_feasibility, kv_cache_gib, max_feasible_batch_size
from llm_bench.specs import (
    GIB,
    exact_qwen2_param_count,
    load_accelerators,
    load_models,
)


def test_models_loaded_and_param_counts_match_qwen2() -> None:
    models = load_models()
    assert set(models.keys()) == {
        "qwen2.5-0.5b-instruct",
        "qwen2.5-3b-instruct",
        "qwen2.5-7b-instruct",
    }
    p05 = exact_qwen2_param_count(models["qwen2.5-0.5b-instruct"]) / 1e9
    p3 = exact_qwen2_param_count(models["qwen2.5-3b-instruct"]) / 1e9
    p7 = exact_qwen2_param_count(models["qwen2.5-7b-instruct"]) / 1e9

    assert p05 == pytest.approx(0.494, abs=0.005)
    assert p3 == pytest.approx(3.086, abs=0.01)
    assert p7 == pytest.approx(7.616, abs=0.01)


def test_exact_gqa_kv_cache_formula() -> None:
    models = load_models()
    m3 = models["qwen2.5-3b-instruct"]
    # Exact formula: 2 * L * n_kv * d_head * bytes * seq * batch
    expected_bytes = 2 * 36 * 2 * 128 * 2 * 8192 * 4
    expected_gib = expected_bytes / GIB
    actual_gib = kv_cache_gib(m3, context_len=8192, batch_size=4, kv_dtype_bytes=2.0)
    assert actual_gib == pytest.approx(expected_gib, rel=1e-9)
    # 2x sequence length doubles KV cache exactly.
    assert kv_cache_gib(m3, 16384, 1, 2.0) == pytest.approx(2.0 * kv_cache_gib(m3, 8192, 1, 2.0))


def test_hbm_feasibility_and_max_batch_size() -> None:
    models = load_models()
    accels = load_accelerators()
    m3 = models["qwen2.5-3b-instruct"]
    m7 = models["qwen2.5-7b-instruct"]

    # Qwen2.5-3B in FP16 at 8k ctx fits comfortably on L4 (24GB).
    res_l4 = estimate_feasibility(
        m3, accels["nvidia_l4_24gb"], "fp16", context_len=8192, batch_size=1
    )
    assert res_l4.fits is True
    assert res_l4.data_source == "analytical_estimate"
    assert res_l4.total_required_gib < 24.0

    # Qwen2.5-7B in FP16 OOMs on T4 (16GB) even at 1k ctx, bs=1.
    res_t4_7b = estimate_feasibility(
        m7, accels["nvidia_t4_16gb"], "fp16", context_len=1024, batch_size=1
    )
    assert res_t4_7b.fits is False
    assert res_t4_7b.status == "oom"
    assert max_feasible_batch_size(m7, accels["nvidia_t4_16gb"], "fp16", context_len=1024) == 0

    # Qwen2.5-3B in FP8 on T4 is marked unsupported_precision regardless of VRAM.
    res_t4_fp8 = estimate_feasibility(
        m3, accels["nvidia_t4_16gb"], "fp8_e4m3", context_len=1024, batch_size=1
    )
    assert res_t4_fp8.fits is False
    assert res_t4_fp8.status == "unsupported_precision"

    # Larger VRAM yields >= max batch size for same precision & context.
    bs_l4 = max_feasible_batch_size(m3, accels["nvidia_l4_24gb"], "bf16", context_len=8192)
    bs_a100 = max_feasible_batch_size(m3, accels["nvidia_a100_80gb"], "bf16", context_len=8192)
    assert bs_a100 > bs_l4 >= 1


def test_compatibility_matrix_completeness_and_hardware_rules() -> None:
    accels = load_accelerators()
    all_cells = get_compatibility_matrix()
    assert len(all_cells) == len(accels) * len(PRECISIONS) == 100

    # Key real-world hardware rules:
    assert lookup_compatibility("nvidia_t4_16gb", "bf16").status == "supported_emulated"
    assert lookup_compatibility("nvidia_t4_16gb", "fp8_e4m3").status == "unsupported"
    assert lookup_compatibility("nvidia_h100_80gb", "fp8_e4m3").status == "native"
    assert lookup_compatibility("amd_mi300x_192gb", "fp8_e4m3").status == "native"
    assert "E4M3FNUZ" in lookup_compatibility("amd_mi300x_192gb", "fp8_e4m3").backend_note
    assert lookup_compatibility("google_tpu_v5e_1_16gb", "bf16").status == "native"
    assert lookup_compatibility("google_tpu_v5e_1_16gb", "int4_nf4_bnb").status == "unsupported"
    assert lookup_compatibility("google_tpu_v5e_1_16gb", "int4_gptq").status == "unsupported"
    assert (
        lookup_compatibility("google_tpu_v2_8_16gb", "int8_smoothquant_w8a8").status
        == "unsupported"
    )
    assert lookup_compatibility("local_cpu", "gguf_q4_k_m").status == "native"
