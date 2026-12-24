"""Standardized JSONL benchmark result schema shared across CPU, GPU, TPU, and AMD runs."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

DataSource = Literal["measured", "analytical_estimate"]
BenchmarkMode = Literal["prefill_only", "decode_only", "aggregated", "disaggregated"]


class PerRequestMetric(BaseModel):
    """Per-request timing and token telemetry emitted by any serving backend."""

    request_id: str
    mode: BenchmarkMode
    prompt_tokens: int = Field(ge=0)
    shared_prefix_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    ttft_ms: float = Field(ge=0.0)
    itl_samples_ms: list[float] = Field(default_factory=list)
    tpot_ms: float = Field(ge=0.0)
    e2e_latency_ms: float = Field(ge=0.0)
    prefix_cache_hit: bool = False
    prefix_cache_hit_tokens: int = Field(default=0, ge=0)
    kv_transfer_ms: float = Field(default=0.0, ge=0.0)
    success: bool = True
    error: str | None = None


class SummaryKPIs(BaseModel):
    """Aggregated serving KPIs matching the standardized benchmark table."""

    num_requests: int
    num_succeeded: int
    total_wall_time_s: float
    ttft_ms_p50: float
    ttft_ms_p95: float
    ttft_ms_p99: float
    tpot_ms_p50: float
    tpot_ms_p95: float
    tpot_ms_p99: float
    itl_ms_p50: float
    itl_ms_p95: float
    itl_ms_p99: float
    e2e_latency_ms_p50: float
    e2e_latency_ms_p95: float
    e2e_latency_ms_p99: float
    prefill_tok_per_s: float
    decode_tok_per_s: float
    total_tok_per_s: float
    qps: float
    goodput_pct: float
    peak_memory_gb: float
    prefix_cache_hit_rate: float
    kv_transfer_ms_p50: float = 0.0


class BenchmarkRunRecord(BaseModel):
    """Top-level JSONL record written to `results/runs/*.jsonl`."""

    schema_version: str = "1.0"
    run_id: str
    timestamp_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    data_source: DataSource
    measured: bool
    backend: str
    accelerator_id: str
    model_id: str
    precision: str
    mode: BenchmarkMode
    prefix_cache_enabled: bool
    context_len: int
    output_len: int
    target_qps: float | None = None
    slo_ttft_ms: float
    slo_itl_ms: float
    summary: SummaryKPIs
    metadata: dict[str, Any] = Field(default_factory=dict)
