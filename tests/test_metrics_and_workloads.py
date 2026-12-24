"""Tests for deterministic workloads, prefix sharing, and serving KPI computations."""

from __future__ import annotations

import pytest

from llm_bench.metrics import percentile, request_meets_slo, summarize_requests
from llm_bench.schemas import PerRequestMetric
from llm_bench.workloads import generate_workload


def test_workload_determinism_and_prefix_sharing() -> None:
    p_a = generate_workload(
        "aggregated",
        context_len=1024,
        output_len=64,
        num_requests=4,
        shared_prefix_ratio=0.75,
        prefix_cache_enabled=True,
        seed=123,
    )
    p_b = generate_workload(
        "aggregated",
        context_len=1024,
        output_len=64,
        num_requests=4,
        shared_prefix_ratio=0.75,
        prefix_cache_enabled=True,
        seed=123,
    )
    assert [x.prompt_text for x in p_a] == [x.prompt_text for x in p_b]
    assert len({x.prefix_hash for x in p_a}) == 1
    assert all(x.shared_prefix_tokens == 768 for x in p_a)

    p_off = generate_workload(
        "aggregated",
        context_len=1024,
        output_len=64,
        num_requests=4,
        shared_prefix_ratio=0.75,
        prefix_cache_enabled=False,
        seed=123,
    )
    assert len({x.prefix_hash for x in p_off}) == 4
    assert all(x.shared_prefix_tokens == 0 for x in p_off)

    p_prefill = generate_workload("prefill_only", context_len=2048, output_len=128, num_requests=2)
    assert all(x.max_new_tokens == 1 for x in p_prefill)

    p_decode = generate_workload("decode_only", context_len=2048, output_len=128, num_requests=2)
    assert all(x.prompt_tokens == 64 and x.max_new_tokens == 128 for x in p_decode)


def test_kpi_summary_and_goodput_calculation() -> None:
    reqs = [
        PerRequestMetric(
            request_id="r1",
            mode="aggregated",
            prompt_tokens=1000,
            shared_prefix_tokens=750,
            output_tokens=10,
            ttft_ms=200.0,
            itl_samples_ms=[20.0, 22.0, 24.0],
            tpot_ms=22.0,
            e2e_latency_ms=420.0,
            prefix_cache_hit=True,
            prefix_cache_hit_tokens=750,
            success=True,
        ),
        PerRequestMetric(
            request_id="r2",
            mode="aggregated",
            prompt_tokens=1000,
            shared_prefix_tokens=750,
            output_tokens=10,
            ttft_ms=800.0,  # fails TTFT SLO=500ms
            itl_samples_ms=[30.0, 35.0, 40.0],
            tpot_ms=35.0,
            e2e_latency_ms=1150.0,
            prefix_cache_hit=False,
            prefix_cache_hit_tokens=0,
            success=True,
        ),
    ]
    assert request_meets_slo(reqs[0], slo_ttft_ms=500.0, slo_itl_ms=50.0) is True
    assert request_meets_slo(reqs[1], slo_ttft_ms=500.0, slo_itl_ms=50.0) is False

    summary = summarize_requests(
        reqs, total_wall_time_s=2.0, slo_ttft_ms=500.0, slo_itl_ms=50.0, peak_memory_gb=1.5
    )
    assert summary.goodput_pct == pytest.approx(50.0)
    assert summary.prefill_tok_per_s == pytest.approx(1000.0)
    assert summary.decode_tok_per_s == pytest.approx(10.0)
    assert summary.qps == pytest.approx(1.0)
    assert summary.prefix_cache_hit_rate == pytest.approx(0.5)
    assert percentile([], 50) == 0.0
