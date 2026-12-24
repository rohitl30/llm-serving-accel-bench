"""Run the real local_cpu_microbench suite and export analytical tables."""

from __future__ import annotations

from pathlib import Path

from llm_bench.backends.local_kv_cpu_microbench import LocalKVCpuMicrobenchBackend
from llm_bench.cli import _cmd_export_all
from llm_bench.runner import run_benchmark
from llm_bench.specs import load_models


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    runs_file = repo_root / "results" / "runs" / "local_cpu_microbench.jsonl"
    if runs_file.exists():
        runs_file.unlink()

    model = load_models(repo_root / "configs")["qwen2.5-0.5b-instruct"]
    backend = LocalKVCpuMicrobenchBackend(model=model, layers_executed=4, seed=42)

    print("1) Measuring prefix cache ON vs OFF across context lengths (256, 512, 1024, 2048)...")
    for ctx in (256, 512, 1024, 2048):
        for pc_enabled in (False, True):
            rec = run_benchmark(
                backend=backend,
                accelerator_id="local_cpu",
                model_id=model.model_id,
                precision="fp32",
                mode="aggregated",
                context_len=ctx,
                output_len=16,
                num_requests=4,
                shared_prefix_ratio=0.75,
                prefix_cache_enabled=pc_enabled,
                slo_ttft_ms=1500.0,
                slo_itl_ms=120.0,
                output_jsonl=runs_file,
                extra_metadata={"experiment": "prefix_cache_scaling"},
            )
            print(
                f"   ctx={ctx:4d} pc={'ON ' if pc_enabled else 'OFF'} | "
                f"TTFT_p50={rec.summary.ttft_ms_p50:7.1f} ms | "
                f"ITL_p50={rec.summary.itl_ms_p50:5.1f} ms | "
                f"ITL_p95={rec.summary.itl_ms_p95:5.1f} ms | "
                f"hit={rec.summary.prefix_cache_hit_rate:.2f} | "
                f"goodput={rec.summary.goodput_pct:5.1f}%"
            )

    print("2) Measuring prefill_only vs decode_only vs aggregated vs disaggregated at ctx=1024...")
    for mode, out_len in (
        ("prefill_only", 1),
        ("decode_only", 32),
        ("aggregated", 24),
        ("disaggregated", 24),
    ):
        rec = run_benchmark(
            backend=backend,
            accelerator_id="local_cpu",
            model_id=model.model_id,
            precision="fp32",
            mode=mode,  # type: ignore[arg-type]
            context_len=1024,
            output_len=out_len,
            num_requests=4,
            shared_prefix_ratio=0.75,
            prefix_cache_enabled=False,
            slo_ttft_ms=1500.0,
            slo_itl_ms=120.0,
            output_jsonl=runs_file,
            extra_metadata={"experiment": "mode_comparison"},
        )
        print(
            f"   mode={mode:13s} | "
            f"TTFT_p50={rec.summary.ttft_ms_p50:7.1f} ms | "
            f"ITL_p50={rec.summary.itl_ms_p50:5.1f} ms | "
            f"ITL_p95={rec.summary.itl_ms_p95:5.1f} ms | "
            f"decode_tok/s={rec.summary.decode_tok_per_s:5.1f} | "
            f"kv_xfer_ms={rec.summary.kv_transfer_ms_p50:4.2f}"
        )

    print("3) Exporting analytical feasibility, roofline, and disaggregated P/D CSVs...")
    import argparse

    _cmd_export_all(argparse.Namespace(out_dir=repo_root / "results" / "analytical"))
    print(f"Done. Measured runs written to {runs_file}")


if __name__ == "__main__":
    main()
