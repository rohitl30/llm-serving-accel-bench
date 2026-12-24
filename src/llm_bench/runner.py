"""Unified benchmark runner emitting standardized JSONL run records."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from llm_bench.backends.base import ServingBackend
from llm_bench.metrics import summarize_requests
from llm_bench.schemas import BenchmarkMode, BenchmarkRunRecord
from llm_bench.workloads import generate_workload


def write_run_record(record: BenchmarkRunRecord, output_path: Path) -> Path:
    """Append one standardized BenchmarkRunRecord as a JSON line."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record.model_dump()) + "\n")
    return output_path


def run_benchmark(
    backend: ServingBackend,
    accelerator_id: str,
    model_id: str,
    precision: str,
    mode: BenchmarkMode,
    context_len: int,
    output_len: int,
    num_requests: int = 6,
    shared_prefix_ratio: float = 0.75,
    prefix_cache_enabled: bool = True,
    target_qps: float | None = None,
    slo_ttft_ms: float = 500.0,
    slo_itl_ms: float = 50.0,
    seed: int = 42,
    output_jsonl: Path | None = None,
    run_id: str | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> BenchmarkRunRecord:
    """Execute one benchmark configuration and optionally append its JSONL record."""
    prompts = generate_workload(
        mode=mode,
        context_len=context_len,
        output_len=output_len,
        num_requests=num_requests,
        shared_prefix_ratio=shared_prefix_ratio,
        prefix_cache_enabled=prefix_cache_enabled,
        seed=seed,
    )
    out = backend.run_workload(
        prompts=prompts,
        mode=mode,
        prefix_cache_enabled=prefix_cache_enabled,
        target_qps=target_qps,
    )
    summary = summarize_requests(
        requests=out.requests,
        total_wall_time_s=out.total_wall_time_s,
        slo_ttft_ms=slo_ttft_ms,
        slo_itl_ms=slo_itl_ms,
        peak_memory_gb=out.peak_memory_gb,
    )

    rid = run_id or (
        f"{accelerator_id}_{model_id}_{precision}_{mode}_ctx{context_len}_"
        f"pc{'on' if prefix_cache_enabled else 'off'}_{uuid.uuid4().hex[:6]}"
    )
    merged_meta = dict(out.metadata)
    if extra_metadata:
        merged_meta.update(extra_metadata)

    record = BenchmarkRunRecord(
        run_id=rid,
        data_source="measured",
        measured=True,
        backend=backend.backend_name,
        accelerator_id=accelerator_id,
        model_id=model_id,
        precision=precision,
        mode=mode,
        prefix_cache_enabled=prefix_cache_enabled,
        context_len=context_len,
        output_len=output_len,
        target_qps=target_qps,
        slo_ttft_ms=slo_ttft_ms,
        slo_itl_ms=slo_itl_ms,
        summary=summary,
        metadata=merged_meta,
    )
    if output_jsonl is not None:
        write_run_record(record, output_jsonl)
    return record
