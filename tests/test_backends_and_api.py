"""Tests for SSE parser, real local CPU microbenchmark, run comparison, and FastAPI service."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from llm_bench.api import app
from llm_bench.backends.local_kv_cpu_microbench import LocalKVCpuMicrobenchBackend
from llm_bench.backends.openai_compat_http import parse_sse_delta_line
from llm_bench.compare_runs import compare_runs_markdown, load_run_records
from llm_bench.runner import run_benchmark
from llm_bench.specs import load_models


def test_parse_sse_delta_line_completions_and_chat() -> None:
    assert parse_sse_delta_line("") == (None, False)
    assert parse_sse_delta_line(": keep-alive") == (None, False)
    assert parse_sse_delta_line("data: [DONE]") == (None, True)
    assert parse_sse_delta_line('data: {"choices":[{"text":"Hello"}]}') == ("Hello", False)
    assert parse_sse_delta_line('data: {"choices":[{"delta":{"content":" world"}}]}') == (
        " world",
        False,
    )
    assert parse_sse_delta_line("data: {bad-json") == (None, False)


def test_local_cpu_microbench_and_compare_runs(tmp_path: Path) -> None:
    model = load_models()["qwen2.5-0.5b-instruct"]
    backend = LocalKVCpuMicrobenchBackend(model=model, layers_executed=1, seed=11)
    jsonl_path = tmp_path / "cpu_test.jsonl"

    rec_on = run_benchmark(
        backend=backend,
        accelerator_id="local_cpu",
        model_id=model.model_id,
        precision="fp32",
        mode="aggregated",
        context_len=64,
        output_len=8,
        num_requests=3,
        shared_prefix_ratio=0.75,
        prefix_cache_enabled=True,
        slo_ttft_ms=5000.0,
        slo_itl_ms=500.0,
        output_jsonl=jsonl_path,
    )
    assert rec_on.measured is True
    assert rec_on.data_source == "measured"
    assert rec_on.summary.num_succeeded == 3
    # Request 0 warms the prefix cache; requests 1 & 2 hit (2/3 of shared prefix tokens).
    assert rec_on.summary.prefix_cache_hit_rate > 0.6
    assert rec_on.summary.peak_memory_gb > 0.0

    rec_disagg = run_benchmark(
        backend=backend,
        accelerator_id="local_cpu",
        model_id=model.model_id,
        precision="fp32",
        mode="disaggregated",
        context_len=64,
        output_len=8,
        num_requests=2,
        prefix_cache_enabled=False,
        slo_ttft_ms=5000.0,
        slo_itl_ms=500.0,
        output_jsonl=jsonl_path,
    )
    assert rec_disagg.summary.kv_transfer_ms_p50 >= 0.0

    loaded = load_run_records(tmp_path)
    assert len(loaded) == 2
    md = compare_runs_markdown(tmp_path)
    assert "local_cpu" in md
    assert "measured" in md


def test_fastapi_endpoints() -> None:
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_feas = client.post(
        "/feasibility",
        json={
            "model_id": "qwen2.5-3b-instruct",
            "accelerator_id": "nvidia_l4_24gb",
            "precision": "bf16",
            "context_len": 8192,
            "batch_size": 1,
        },
    )
    assert r_feas.status_code == 200
    payload = r_feas.json()
    assert payload["data_source"] == "analytical_estimate"
    assert payload["fits"] is True
    assert payload["safe_max_batch_size"] >= 1

    r_404 = client.post("/feasibility", json={"model_id": "unknown-model"})
    assert r_404.status_code == 404

    r_compat = client.get("/compatibility", params={"accelerator_id": "google_tpu_v5e_1_16gb"})
    assert r_compat.status_code == 200
    assert r_compat.json()["count"] == 10

    r_roof = client.get(
        "/roofline", params={"model_id": "qwen2.5-3b-instruct", "precision": "bf16"}
    )
    assert r_roof.status_code == 200
    assert r_roof.json()["data_source"] == "analytical_estimate"
    assert len(r_roof.json()["roofline"]) >= 8

    r_runs = client.get("/runs")
    assert r_runs.status_code == 200
    assert "runs" in r_runs.json()
