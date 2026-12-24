"""KPI computation helpers: percentiles, TTFT, TPOT/ITL, E2E, throughput, QPS, and goodput."""

from __future__ import annotations

import numpy as np

from llm_bench.schemas import PerRequestMetric, SummaryKPIs


def percentile(values: list[float], q: float) -> float:
    """Compute linear-interpolated percentile q in [0, 100]; returns 0.0 for empty input."""
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def request_meets_slo(
    req: PerRequestMetric,
    slo_ttft_ms: float,
    slo_itl_ms: float,
) -> bool:
    """Return True if a request succeeded and meets both TTFT and TPOT/ITL SLO thresholds."""
    if not req.success:
        return False
    if req.ttft_ms > slo_ttft_ms:
        return False
    # For prefill_only (output_tokens <= 1), ITL is not applicable; only TTFT governs SLO.
    if req.output_tokens <= 1:
        return True
    itl_p95 = percentile(req.itl_samples_ms, 95) if req.itl_samples_ms else req.tpot_ms
    return itl_p95 <= slo_itl_ms


def summarize_requests(
    requests: list[PerRequestMetric],
    total_wall_time_s: float,
    slo_ttft_ms: float = 500.0,
    slo_itl_ms: float = 50.0,
    peak_memory_gb: float = 0.0,
) -> SummaryKPIs:
    """Aggregate per-request telemetry into standardized SummaryKPIs."""
    succeeded = [r for r in requests if r.success]
    wall_s = max(total_wall_time_s, 1e-6)

    ttfts = [r.ttft_ms for r in succeeded]
    tpots = [r.tpot_ms for r in succeeded if r.output_tokens > 1]
    all_itls = [sample for r in succeeded for sample in r.itl_samples_ms]
    e2es = [r.e2e_latency_ms for r in succeeded]
    kv_transfers = [r.kv_transfer_ms for r in succeeded if r.kv_transfer_ms > 0]

    total_prompt = sum(r.prompt_tokens for r in succeeded)
    total_decode = sum(r.output_tokens for r in succeeded)
    total_cacheable = sum(r.shared_prefix_tokens for r in succeeded)
    total_cache_hits = sum(r.prefix_cache_hit_tokens for r in succeeded)

    good_count = sum(1 for r in requests if request_meets_slo(r, slo_ttft_ms, slo_itl_ms))
    goodput_pct = (good_count / len(requests) * 100.0) if requests else 0.0
    cache_hit_rate = (
        (total_cache_hits / total_cacheable)
        if total_cacheable > 0
        else (
            sum(1 for r in succeeded if r.prefix_cache_hit) / len(succeeded) if succeeded else 0.0
        )
    )

    return SummaryKPIs(
        num_requests=len(requests),
        num_succeeded=len(succeeded),
        total_wall_time_s=round(wall_s, 4),
        ttft_ms_p50=round(percentile(ttfts, 50), 2),
        ttft_ms_p95=round(percentile(ttfts, 95), 2),
        ttft_ms_p99=round(percentile(ttfts, 99), 2),
        tpot_ms_p50=round(percentile(tpots, 50), 2),
        tpot_ms_p95=round(percentile(tpots, 95), 2),
        tpot_ms_p99=round(percentile(tpots, 99), 2),
        itl_ms_p50=round(percentile(all_itls, 50), 2),
        itl_ms_p95=round(percentile(all_itls, 95), 2),
        itl_ms_p99=round(percentile(all_itls, 99), 2),
        e2e_latency_ms_p50=round(percentile(e2es, 50), 2),
        e2e_latency_ms_p95=round(percentile(e2es, 95), 2),
        e2e_latency_ms_p99=round(percentile(e2es, 99), 2),
        prefill_tok_per_s=round(total_prompt / wall_s, 2),
        decode_tok_per_s=round(total_decode / wall_s, 2),
        total_tok_per_s=round((total_prompt + total_decode) / wall_s, 2),
        qps=round(len(succeeded) / wall_s, 4),
        goodput_pct=round(goodput_pct, 2),
        peak_memory_gb=round(peak_memory_gb, 4),
        prefix_cache_hit_rate=round(cache_hit_rate, 4),
        kv_transfer_ms_p50=round(percentile(kv_transfers, 50), 2),
    )
