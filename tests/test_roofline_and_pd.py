"""Tests for analytical roofline and disaggregated P/D KV-transfer models."""

from __future__ import annotations

import pytest

from llm_bench.roofline import estimate_disaggregated_vs_aggregated, estimate_roofline
from llm_bench.specs import load_accelerators, load_models


def test_roofline_scaling_and_bottleneck_classification() -> None:
    models = load_models()
    accels = load_accelerators()
    m3 = models["qwen2.5-3b-instruct"]

    t4 = estimate_roofline(
        m3, accels["nvidia_t4_16gb"], "fp16", prompt_len=4096, output_len=256, batch_size=1
    )
    h100 = estimate_roofline(
        m3, accels["nvidia_h100_80gb"], "bf16", prompt_len=4096, output_len=256, batch_size=1
    )
    mi300x = estimate_roofline(
        m3, accels["amd_mi300x_192gb"], "bf16", prompt_len=4096, output_len=256, batch_size=1
    )

    assert t4.data_source == "analytical_estimate"
    assert h100.data_source == "analytical_estimate"
    assert t4.decode_bottleneck == "memory_bound"
    assert h100.decode_bottleneck == "memory_bound"
    # Higher memory bandwidth & compute must give faster prefill and decode.
    assert h100.prefill_ttft_ms < t4.prefill_ttft_ms
    assert h100.decode_itl_ms < t4.decode_itl_ms
    assert mi300x.decode_tok_per_s_per_req > h100.decode_tok_per_s_per_req


def test_disaggregated_kv_transfer_exact_bytes_and_link_ordering() -> None:
    models = load_models()
    accels = load_accelerators()
    m3 = models["qwen2.5-3b-instruct"]

    pcie_l4 = estimate_disaggregated_vs_aggregated(
        m3, accels["nvidia_l4_24gb"], "bf16", prompt_len=8192
    )
    nvlink_h100 = estimate_disaggregated_vs_aggregated(
        m3, accels["nvidia_h100_80gb"], "bf16", prompt_len=8192
    )

    expected_kv_mb = (2 * 36 * 2 * 128 * 2 * 8192) / (1024**2)
    assert pcie_l4.kv_transfer_mb == pytest.approx(expected_kv_mb, rel=1e-3)
    assert nvlink_h100.kv_transfer_mb == pytest.approx(expected_kv_mb, rel=1e-3)
    # NVLink 4.0 transfers the exact same KV cache much faster than PCIe Gen4.
    assert nvlink_h100.kv_transfer_ms < pcie_l4.kv_transfer_ms
    assert nvlink_h100.disaggregated_itl_ms < nvlink_h100.aggregated_itl_p99_interference_ms
