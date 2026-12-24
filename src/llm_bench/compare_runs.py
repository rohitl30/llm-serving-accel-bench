"""Aggregate and compare standardized JSONL benchmark runs across CPU, GPU, TPU, and AMD."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from llm_bench.schemas import BenchmarkRunRecord


def load_run_records(runs_dir: Path) -> list[BenchmarkRunRecord]:
    """Load all `.jsonl` BenchmarkRunRecord entries from a directory (or single `.jsonl` file)."""
    path = Path(runs_dir)
    if not path.exists():
        return []
    files = [path] if path.is_file() else sorted(path.glob("*.jsonl"))
    records: list[BenchmarkRunRecord] = []
    for file_path in files:
        for line in file_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            records.append(BenchmarkRunRecord.model_validate(json.loads(stripped)))
    return records


def records_to_dataframe(records: list[BenchmarkRunRecord]) -> pd.DataFrame:
    """Flatten BenchmarkRunRecord objects into a tidy comparison DataFrame."""
    rows = []
    for rec in records:
        s = rec.summary
        rows.append(
            {
                "run_id": rec.run_id,
                "data_source": rec.data_source,
                "measured": rec.measured,
                "backend": rec.backend,
                "accelerator_id": rec.accelerator_id,
                "model_id": rec.model_id,
                "precision": rec.precision,
                "mode": rec.mode,
                "prefix_cache": "ON" if rec.prefix_cache_enabled else "OFF",
                "context_len": rec.context_len,
                "output_len": rec.output_len,
                "target_qps": rec.target_qps,
                "ttft_p50_ms": s.ttft_ms_p50,
                "ttft_p95_ms": s.ttft_ms_p95,
                "itl_p50_ms": s.itl_ms_p50,
                "itl_p95_ms": s.itl_ms_p95,
                "tpot_p50_ms": s.tpot_ms_p50,
                "e2e_p50_ms": s.e2e_latency_ms_p50,
                "prefill_tok_s": s.prefill_tok_per_s,
                "decode_tok_s": s.decode_tok_per_s,
                "total_tok_s": s.total_tok_per_s,
                "qps": s.qps,
                "goodput_pct": s.goodput_pct,
                "peak_mem_gb": s.peak_memory_gb,
                "prefix_hit_rate": s.prefix_cache_hit_rate,
                "kv_transfer_p50_ms": s.kv_transfer_ms_p50,
            }
        )
    return pd.DataFrame(rows)


def compare_runs_markdown(runs_dir: Path) -> str:
    """Render a side-by-side markdown table for all JSONL runs found in `runs_dir`."""
    records = load_run_records(runs_dir)
    if not records:
        return "No JSONL run records found."
    df = records_to_dataframe(records)
    cols = [
        "accelerator_id",
        "model_id",
        "precision",
        "mode",
        "prefix_cache",
        "context_len",
        "data_source",
        "ttft_p50_ms",
        "itl_p50_ms",
        "itl_p95_ms",
        "prefill_tok_s",
        "decode_tok_s",
        "goodput_pct",
        "prefix_hit_rate",
        "kv_transfer_p50_ms",
    ]
    sub = df[cols]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [header, sep]
    for row in sub.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(str(val) for val in row) + " |")
    return "\n".join(lines)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Compare standardized LLM benchmark JSONL runs.")
    parser.add_argument("--runs-dir", type=Path, default=Path("results/runs"))
    parser.add_argument("--csv-out", type=Path, default=None)
    args = parser.parse_args()

    records = load_run_records(args.runs_dir)
    if not records:
        print(f"No JSONL records found in {args.runs_dir}")
        return
    df = records_to_dataframe(records)
    if args.csv_out is not None:
        args.csv_out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.csv_out, index=False)
        print(f"Saved comparison CSV to {args.csv_out}")
    print(compare_runs_markdown(args.runs_dir))


if __name__ == "__main__":
    main()
