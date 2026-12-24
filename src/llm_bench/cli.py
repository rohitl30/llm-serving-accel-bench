"""Command-line interface for planning, roofline estimation, benchmarking, and comparing runs."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from llm_bench.backends.local_kv_cpu_microbench import LocalKVCpuMicrobenchBackend
from llm_bench.backends.openai_compat_http import OpenAICompatHTTPBackend
from llm_bench.compare_runs import compare_runs_markdown
from llm_bench.memory_model import estimate_feasibility, max_feasible_batch_size
from llm_bench.roofline import estimate_disaggregated_vs_aggregated, estimate_roofline
from llm_bench.runner import run_benchmark
from llm_bench.specs import load_accelerators, load_models


def _cmd_plan(args: argparse.Namespace) -> None:
    models = load_models()
    accels = load_accelerators()
    model = models[args.model]
    precisions = (
        args.precisions.split(",")
        if args.precisions
        else ["fp16", "bf16", "fp8_e4m3", "int8_smoothquant_w8a8", "int4_awq"]
    )

    rows = []
    for accel in accels.values():
        for prec in precisions:
            res = estimate_feasibility(
                model=model,
                accelerator=accel,
                precision=prec,
                context_len=args.context,
                batch_size=args.batch_size,
            )
            max_bs = max_feasible_batch_size(
                model=model,
                accelerator=accel,
                precision=prec,
                context_len=args.context,
            )
            rows.append(
                {
                    "accelerator": accel.accelerator_id,
                    "precision": prec,
                    "compat": res.compatibility_status,
                    "weights_gib": res.weights_gib,
                    "kv_gib": res.kv_cache_with_frag_gib,
                    "total_gib": res.total_required_gib,
                    "mem_gb": res.accelerator_memory_gb,
                    "util_%": res.utilization_pct,
                    "status": res.status,
                    "max_bs": max_bs,
                }
            )
    df = pd.DataFrame(rows)
    print(
        f"\n[analytical_estimate] Feasibility Plan: {model.display_name} | ctx={args.context} | bs={args.batch_size}\n"
    )
    print(df.to_string(index=False))


def _cmd_roofline(args: argparse.Namespace) -> None:
    models = load_models()
    accels = load_accelerators()
    model = models[args.model]
    rows = []
    for accel in accels.values():
        if accel.accelerator_id == "local_cpu" and not args.include_cpu:
            continue
        est = estimate_roofline(
            model=model,
            accelerator=accel,
            precision=args.precision,
            prompt_len=args.prompt_len,
            output_len=args.output_len,
            batch_size=args.batch_size,
        )
        rows.append(
            {
                "accelerator": accel.accelerator_id,
                "path": est.compute_path,
                "fits": est.fits_in_memory,
                "prefill_ttft_ms": est.prefill_ttft_ms,
                "prefill_tok_s": est.prefill_tok_per_s,
                "decode_itl_ms": est.decode_itl_ms,
                "decode_tok_s_req": est.decode_tok_per_s_per_req,
                "decode_tok_s_tot": est.decode_tok_per_s_total,
                "bottleneck": est.decode_bottleneck,
            }
        )
    print(
        f"\n[analytical_estimate] Roofline: {model.display_name} | precision={args.precision} "
        f"| prompt={args.prompt_len} | out={args.output_len} | bs={args.batch_size}\n"
    )
    print(pd.DataFrame(rows).to_string(index=False))


def _cmd_run(args: argparse.Namespace) -> None:
    models = load_models()
    model = models[args.model]

    if args.backend == "local_cpu_microbench":
        backend = LocalKVCpuMicrobenchBackend(model=model, layers_executed=args.layers)
        accel_id = "local_cpu"
        prec = "fp32"
    elif args.backend == "openai_compat_http":
        if not args.base_url:
            raise SystemExit("--base-url is required for --backend openai_compat_http")
        backend = OpenAICompatHTTPBackend(
            base_url=args.base_url,
            prefill_base_url=args.prefill_base_url,
            model_name=args.serving_model_name or model.hf_repo,
            max_concurrency=args.concurrency,
        )
        accel_id = args.accelerator_id
        prec = args.precision
    else:
        raise SystemExit(f"Unsupported CLI backend: {args.backend}")

    record = run_benchmark(
        backend=backend,
        accelerator_id=accel_id,
        model_id=model.model_id,
        precision=prec,
        mode=args.mode,
        context_len=args.context,
        output_len=args.output_len,
        num_requests=args.num_requests,
        shared_prefix_ratio=args.shared_prefix_ratio,
        prefix_cache_enabled=not args.no_prefix_cache,
        target_qps=args.target_qps,
        slo_ttft_ms=args.slo_ttft_ms,
        slo_itl_ms=args.slo_itl_ms,
        output_jsonl=args.output_jsonl,
    )
    print(f"Completed measured run: {record.run_id}")
    print(record.summary.model_dump_json(indent=2))


def _cmd_compare(args: argparse.Namespace) -> None:
    print(compare_runs_markdown(args.runs_dir))


def _cmd_export_all(args: argparse.Namespace) -> None:
    """Export analytical CSV tables (feasibility, compatibility, roofline, disaggregated P/D)."""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    models = load_models()
    accels = load_accelerators()

    feas_rows = []
    for model in models.values():
        for accel in accels.values():
            for prec in [
                "fp16",
                "bf16",
                "fp8_e4m3",
                "int8_smoothquant_w8a8",
                "int4_awq",
                "int4_nf4_bnb",
            ]:
                for ctx in [1024, 8192, 16384, 24576]:
                    res = estimate_feasibility(model, accel, prec, ctx, batch_size=1)
                    feas_rows.append(res.model_dump())
    pd.DataFrame(feas_rows).to_csv(out_dir / "hbm_feasibility.csv", index=False)

    roof_rows = []
    disagg_rows = []
    for accel in accels.values():
        if accel.accelerator_id == "local_cpu":
            continue
        for prec in ["fp16", "bf16", "fp8_e4m3", "int8_smoothquant_w8a8", "int4_awq"]:
            roof = estimate_roofline(
                models["qwen2.5-3b-instruct"],
                accel,
                prec,
                prompt_len=4096,
                output_len=256,
                batch_size=1,
            )
            roof_rows.append(roof.model_dump())
        disagg = estimate_disaggregated_vs_aggregated(
            models["qwen2.5-3b-instruct"],
            accel,
            "bf16",
            prompt_len=8192,
            output_len=256,
            decode_batch_size=8,
        )
        disagg_rows.append(disagg.model_dump())
    pd.DataFrame(roof_rows).to_csv(out_dir / "roofline_qwen3b.csv", index=False)
    pd.DataFrame(disagg_rows).to_csv(out_dir / "disaggregated_pd_qwen3b.csv", index=False)
    print(f"Exported analytical tables to {out_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-bench", description="LLM Serving & Accelerator Benchmark CLI"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan", help="Show analytical HBM feasibility & compatibility plan.")
    p_plan.add_argument("--model", default="qwen2.5-3b-instruct")
    p_plan.add_argument("--context", type=int, default=8192)
    p_plan.add_argument("--batch-size", type=int, default=1)
    p_plan.add_argument("--precisions", default=None)
    p_plan.set_defaults(func=_cmd_plan)

    p_roof = sub.add_parser("roofline", help="Show analytical prefill/decode roofline estimates.")
    p_roof.add_argument("--model", default="qwen2.5-3b-instruct")
    p_roof.add_argument("--precision", default="bf16")
    p_roof.add_argument("--prompt-len", type=int, default=4096)
    p_roof.add_argument("--output-len", type=int, default=256)
    p_roof.add_argument("--batch-size", type=int, default=1)
    p_roof.add_argument("--include-cpu", action="store_true")
    p_roof.set_defaults(func=_cmd_roofline)

    p_run = sub.add_parser("run", help="Run a real measured benchmark against a backend.")
    p_run.add_argument(
        "--backend",
        choices=["local_cpu_microbench", "openai_compat_http"],
        default="local_cpu_microbench",
    )
    p_run.add_argument("--model", default="qwen2.5-0.5b-instruct")
    p_run.add_argument("--accelerator-id", default="local_cpu")
    p_run.add_argument("--precision", default="fp32")
    p_run.add_argument(
        "--mode",
        choices=["prefill_only", "decode_only", "aggregated", "disaggregated"],
        default="aggregated",
    )
    p_run.add_argument("--context", type=int, default=1024)
    p_run.add_argument("--output-len", type=int, default=32)
    p_run.add_argument("--num-requests", type=int, default=6)
    p_run.add_argument("--shared-prefix-ratio", type=float, default=0.75)
    p_run.add_argument("--no-prefix-cache", action="store_true")
    p_run.add_argument("--target-qps", type=float, default=None)
    p_run.add_argument("--slo-ttft-ms", type=float, default=1500.0)
    p_run.add_argument("--slo-itl-ms", type=float, default=120.0)
    p_run.add_argument("--layers", type=int, default=4)
    p_run.add_argument("--base-url", default=None)
    p_run.add_argument("--prefill-base-url", default=None)
    p_run.add_argument("--serving-model-name", default=None)
    p_run.add_argument("--concurrency", type=int, default=4)
    p_run.add_argument(
        "--output-jsonl", type=Path, default=Path("results/runs/measured_runs.jsonl")
    )
    p_run.set_defaults(func=_cmd_run)

    p_cmp = sub.add_parser("compare", help="Compare standardized JSONL benchmark runs.")
    p_cmp.add_argument("--runs-dir", type=Path, default=Path("results/runs"))
    p_cmp.set_defaults(func=_cmd_compare)

    p_exp = sub.add_parser("export-all", help="Export analytical feasibility, roofline & P/D CSVs.")
    p_exp.add_argument("--out-dir", type=Path, default=Path("results/analytical"))
    p_exp.set_defaults(func=_cmd_export_all)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
