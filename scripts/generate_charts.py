"""Generate 4 publication-quality matplotlib charts into docs/assets/."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

matplotlib.use("Agg")

from llm_bench.compare_runs import load_run_records, records_to_dataframe
from llm_bench.compatibility import PRECISION_LABELS, PRECISIONS, lookup_compatibility
from llm_bench.memory_model import estimate_feasibility
from llm_bench.roofline import estimate_roofline
from llm_bench.specs import load_accelerators, load_models

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO_ROOT / "docs" / "assets"
RUNS_FILE = REPO_ROOT / "results" / "runs" / "local_cpu_microbench.jsonl"

# Crisp editorial palette
BG = "#ffffff"
TEXT = "#111827"
MUTED = "#4b5563"
GRID = "#e5e7eb"

ACCEL_SHORT = {
    "nvidia_t4_16gb": "T4 16GB",
    "nvidia_l4_24gb": "L4 24GB",
    "nvidia_a100_40gb": "A100 40GB",
    "nvidia_a100_80gb": "A100 80GB",
    "nvidia_h100_80gb": "H100 80GB",
    "amd_mi300x_192gb": "MI300X 192GB",
    "google_tpu_v2_8_16gb": "TPU v2-8\n(16GB/chip)",
    "google_tpu_v5e_1_16gb": "TPU v5e-1\n(16GB)",
    "google_tpu_v5p_95gb": "TPU v5p-1\n(95GB)",
    "local_cpu": "Local CPU\n(Ryzen 5825U)",
}


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": BG,
            "axes.edgecolor": "#d1d5db",
            "axes.labelcolor": TEXT,
            "xtick.color": TEXT,
            "ytick.color": TEXT,
            "text.color": TEXT,
            "font.family": "DejaVu Sans",
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "font.size": 9.5,
        }
    )


def plot_hbm_feasibility() -> None:
    """Model x Precision x Context (1k-24k) HBM utilization heatmap vs T4/L4/A100-40/TPU-v5e."""
    models = load_models(REPO_ROOT / "configs")
    accels = load_accelerators(REPO_ROOT / "configs")
    target_accels = [
        ("nvidia_t4_16gb", "T4 (16GB)"),
        ("nvidia_l4_24gb", "L4 (24GB)"),
        ("google_tpu_v5e_1_16gb", "TPU v5e (16GB)"),
        ("nvidia_a100_40gb", "A100 (40GB)"),
    ]
    rows_spec = [
        ("qwen2.5-3b-instruct", "bf16", "Qwen2.5-3B BF16"),
        ("qwen2.5-3b-instruct", "int8_smoothquant_w8a8", "Qwen2.5-3B INT8"),
        ("qwen2.5-3b-instruct", "int4_awq", "Qwen2.5-3B INT4-AWQ"),
        ("qwen2.5-7b-instruct", "bf16", "Qwen2.5-7B BF16"),
        ("qwen2.5-7b-instruct", "int8_smoothquant_w8a8", "Qwen2.5-7B INT8"),
        ("qwen2.5-7b-instruct", "int4_awq", "Qwen2.5-7B INT4-AWQ"),
    ]
    contexts = [1024, 8192, 16384, 24576]

    fig, axes = plt.subplots(1, 4, figsize=(15.5, 5.2), sharey=True)
    fig.subplots_adjust(left=0.14, right=0.98, top=0.79, bottom=0.14, wspace=0.09)

    for ax, (accel_id, label) in zip(axes, target_accels, strict=True):
        accel = accels[accel_id]
        mat = np.zeros((len(rows_spec), len(contexts)))
        ann = [["" for _ in contexts] for _ in rows_spec]
        for r, (mid, prec, _) in enumerate(rows_spec):
            for c, ctx in enumerate(contexts):
                res = estimate_feasibility(models[mid], accel, prec, ctx, batch_size=1)
                if res.compatibility_status == "unsupported":
                    mat[r, c] = 150.0  # render red/blocked
                    ann[r][c] = "N/A"
                else:
                    mat[r, c] = min(res.utilization_pct, 130.0)
                    tag = "OOM" if not res.fits else f"{res.total_required_gib:.1f}G"
                    ann[r][c] = tag

        ax.imshow(mat, cmap="RdYlGn_r", vmin=20, vmax=115, aspect="auto")
        ax.set_title(label, pad=8, fontsize=11)
        ax.set_xticks(range(len(contexts)))
        ax.set_xticklabels([f"{c // 1024}k" for c in contexts])
        ax.set_xlabel("Context Length (bs=1)")

        for r in range(len(rows_spec)):
            for c in range(len(contexts)):
                val = mat[r, c]
                txt_color = "white" if (val > 102 or val < 35) else "#111827"
                ax.text(
                    c,
                    r,
                    ann[r][c],
                    ha="center",
                    va="center",
                    fontsize=8.0,
                    fontweight="bold",
                    color=txt_color,
                )

        if ax is axes[0]:
            ax.set_yticks(range(len(rows_spec)))
            ax.set_yticklabels([r[2] for r in rows_spec], fontsize=9)
        ax.set_xticks(np.arange(-0.5, len(contexts), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(rows_spec), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.2)
        ax.tick_params(which="minor", bottom=False, left=False)

    fig.suptitle(
        "HBM / VRAM Feasibility Heatmap — Analytical Estimate (Batch Size = 1)",
        fontsize=14,
        fontweight="bold",
        y=0.95,
    )
    fig.text(
        0.5,
        0.875,
        "Exact GQA KV-cache + weights + 1.2–1.5 GiB runtime overhead + 8% fragmentation  |  'N/A' = unsupported precision kernel on accelerator",
        ha="center",
        fontsize=9.2,
        color=MUTED,
    )
    out_path = ASSETS_DIR / "hbm_feasibility_heatmap.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_precision_compatibility() -> None:
    """Accelerator x Precision compatibility matrix heatmap."""
    accels = list(load_accelerators(REPO_ROOT / "configs").keys())
    status_code = {
        "native": 3,
        "supported_emulated": 2,
        "limited_backend": 1,
        "unsupported": 0,
    }
    status_short = {
        "native": "Native",
        "supported_emulated": "Emul.",
        "limited_backend": "Limit.",
        "unsupported": "No",
    }
    cmap = ListedColormap(["#dc2626", "#f59e0b", "#60a5fa", "#16a34a"])

    mat = np.zeros((len(accels), len(PRECISIONS)), dtype=int)
    labels = [["" for _ in PRECISIONS] for _ in accels]
    for r, aid in enumerate(accels):
        for c, prec in enumerate(PRECISIONS):
            cell = lookup_compatibility(aid, prec)
            mat[r, c] = status_code[cell.status]
            labels[r][c] = status_short[cell.status]

    fig, ax = plt.subplots(figsize=(14.0, 6.4))
    ax.imshow(mat, cmap=cmap, vmin=0, vmax=3, aspect="auto")

    ax.set_xticks(range(len(PRECISIONS)))
    ax.set_xticklabels(
        [PRECISION_LABELS[p] for p in PRECISIONS], rotation=25, ha="right", fontsize=9
    )
    ax.set_yticks(range(len(accels)))
    ax.set_yticklabels([ACCEL_SHORT[a] for a in accels], fontsize=9)

    for r in range(len(accels)):
        for c in range(len(PRECISIONS)):
            ax.text(
                c,
                r,
                labels[r][c],
                ha="center",
                va="center",
                fontsize=8.0,
                fontweight="bold",
                color="white",
            )

    ax.set_xticks(np.arange(-0.5, len(PRECISIONS), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(accels), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.6)
    ax.tick_params(which="minor", bottom=False, left=False)

    legend_handles = [
        Patch(facecolor="#16a34a", label="Native hardware/kernel"),
        Patch(facecolor="#60a5fa", label="Supported (emulated/cast)"),
        Patch(facecolor="#f59e0b", label="Limited backend / partial"),
        Patch(facecolor="#dc2626", label="Unsupported"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.11),
        ncol=4,
        frameon=False,
        fontsize=9.2,
    )
    fig.suptitle(
        "Accelerator × Precision / Quantization Compatibility Matrix",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(left=0.14, right=0.98, top=0.82, bottom=0.18)

    out_path = ASSETS_DIR / "precision_compatibility_matrix.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_roofline_comparison() -> None:
    """Analytical decode tok/s and prefill TTFT comparison across accelerators for Qwen2.5-3B."""
    models = load_models(REPO_ROOT / "configs")
    accels = load_accelerators(REPO_ROOT / "configs")
    m3 = models["qwen2.5-3b-instruct"]
    selected_accels = [
        ("nvidia_t4_16gb", "T4\n16GB"),
        ("nvidia_l4_24gb", "L4\n24GB"),
        ("google_tpu_v2_8_16gb", "TPU v2-8\n(1 chip)"),
        ("google_tpu_v5e_1_16gb", "TPU v5e-1\n16GB"),
        ("nvidia_a100_40gb", "A100\n40GB"),
        ("nvidia_a100_80gb", "A100\n80GB"),
        ("google_tpu_v5p_95gb", "TPU v5p-1\n95GB"),
        ("nvidia_h100_80gb", "H100\n80GB"),
        ("amd_mi300x_192gb", "MI300X\n192GB"),
    ]
    precs = [
        ("bf16", "BF16 (or FP16 on T4)", "#2563eb"),
        ("int8_smoothquant_w8a8", "INT8 W8A8", "#0d9488"),
        ("int4_awq", "INT4 AWQ", "#ea580c"),
    ]

    x = np.arange(len(selected_accels))
    w = 0.26

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.2, 7.6), sharex=True)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.83, bottom=0.11, hspace=0.22)

    for i, (prec_key, prec_label, color) in enumerate(precs):
        decode_vals = []
        ttft_vals = []
        hatches = []
        for aid, _ in selected_accels:
            actual_prec = "fp16" if (aid == "nvidia_t4_16gb" and prec_key == "bf16") else prec_key
            est = estimate_roofline(
                m3, accels[aid], actual_prec, prompt_len=4096, output_len=256, batch_size=1
            )
            if est.compatibility_status == "unsupported":
                decode_vals.append(0.0)
                ttft_vals.append(0.0)
                hatches.append("")
            else:
                decode_vals.append(est.decode_tok_per_s_per_req)
                ttft_vals.append(est.prefill_ttft_ms)
                hatches.append("///" if est.compatibility_status == "limited_backend" else "")

        offset = (i - 1) * w
        bars1 = ax1.bar(
            x + offset,
            decode_vals,
            width=w,
            color=color,
            alpha=0.9,
            label=prec_label,
            edgecolor="white",
        )
        bars2 = ax2.bar(x + offset, ttft_vals, width=w, color=color, alpha=0.9, edgecolor="white")
        for b1, b2, h in zip(bars1, bars2, hatches, strict=True):
            if h:
                b1.set_hatch(h)
                b2.set_hatch(h)
            if b1.get_height() > 0:
                ax1.text(
                    b1.get_x() + b1.get_width() / 2,
                    b1.get_height() + 8,
                    f"{b1.get_height():.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.6,
                    color=TEXT,
                )
            if b2.get_height() > 0:
                ax2.text(
                    b2.get_x() + b2.get_width() / 2,
                    b2.get_height() + 18,
                    f"{b2.get_height():.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.6,
                    color=TEXT,
                )

    ax1.set_ylabel("Decode Speed (tok/s / req)\nHigher is better")
    ax1.set_title("Single-Request Decode Throughput (Memory-Bandwidth Bound)", loc="left", pad=6)
    ax1.grid(axis="y", color=GRID, linestyle="--", linewidth=0.8)
    ax1.set_axisbelow(True)
    ax1.set_ylim(0, ax1.get_ylim()[1] * 1.16)
    ax1.legend(loc="upper left", ncol=3, frameon=False, fontsize=9)

    ax2.set_ylabel("Prefill TTFT (ms)\nLower is better")
    ax2.set_title("4,096-Token Prefill Time-to-First-Token (Compute Bound)", loc="left", pad=6)
    ax2.grid(axis="y", color=GRID, linestyle="--", linewidth=0.8)
    ax2.set_axisbelow(True)
    ax2.set_ylim(0, ax2.get_ylim()[1] * 1.18)
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in selected_accels], fontsize=9)

    fig.suptitle(
        "Qwen2.5-3B-Instruct — Analytical Roofline Estimate (NOT Measured GPU/TPU Telemetry)",
        fontsize=13.5,
        fontweight="bold",
        y=0.96,
    )
    fig.text(
        0.5,
        0.905,
        "Prompt = 4,096 tok, Output = 256 tok, Batch = 1  |  Explicit MFU (0.35–0.50) & BW efficiency (0.60–0.76)  |  Hatched = limited/AQT backend  |  Blank = unsupported CUDA kernel",
        ha="center",
        fontsize=8.6,
        color=MUTED,
    )
    fig.text(
        0.5,
        0.02,
        "WATERMARK: ANALYTICAL ROOFLINE ESTIMATE — run notebooks/01–03 on real hardware to replace with measured JSONL runs.",
        ha="center",
        fontsize=8.0,
        color="#9ca3af",
        style="italic",
    )
    out_path = ASSETS_DIR / "roofline_ttft_decode_comparison.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_local_microbench() -> None:
    """Plot ACTUAL measured local_cpu_microbench results from JSONL."""
    records = load_run_records(RUNS_FILE)
    if not records:
        raise FileNotFoundError(
            f"No measured JSONL runs found at {RUNS_FILE}. Run scripts/run_local_suite.py first."
        )
    df = records_to_dataframe(records)

    pc_df = df[
        (df["mode"] == "aggregated") & (df["context_len"].isin([256, 512, 1024, 2048]))
    ].copy()
    # Keep only prefix_cache_scaling records (output_len == 16)
    pc_df = pc_df[pc_df["output_len"] == 16].sort_values("context_len")
    mode_df = df[
        (df["context_len"].isin([64, 1024]))
        & (df["output_len"].isin([1, 24, 32]))
        & (df["prefix_cache"] == "OFF")
    ].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.79, bottom=0.17, wspace=0.25)

    # Panel A: Prefix caching ON vs OFF TTFT P50 across context lengths
    ctxs = sorted(pc_df["context_len"].unique())
    off_ttft = [
        pc_df[(pc_df["context_len"] == c) & (pc_df["prefix_cache"] == "OFF")]["ttft_p50_ms"].values[
            0
        ]
        for c in ctxs
    ]
    on_ttft = [
        pc_df[(pc_df["context_len"] == c) & (pc_df["prefix_cache"] == "ON")]["ttft_p50_ms"].values[
            0
        ]
        for c in ctxs
    ]
    x = np.arange(len(ctxs))
    w = 0.35
    b_off = ax1.bar(
        x - w / 2, off_ttft, width=w, color="#ef4444", label="Prefix Cache OFF (full prefill)"
    )
    b_on = ax1.bar(
        x + w / 2, on_ttft, width=w, color="#16a34a", label="Prefix Cache ON (75% shared KV)"
    )
    for b in list(b_off) + list(b_on):
        ax1.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 8,
            f"{b.get_height():.0f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{c} tok" for c in ctxs])
    ax1.set_ylabel("TTFT P50 (ms) — Lower is better")
    ax1.set_title("A. Prefix Caching ON vs OFF (Measured)", loc="left", pad=8)
    ax1.grid(axis="y", color=GRID, linestyle="--", linewidth=0.8)
    ax1.set_axisbelow(True)
    ax1.set_ylim(0, max(off_ttft) * 1.24)
    ax1.legend(loc="upper left", frameon=False, fontsize=8.5)

    # Panel B: Mode comparison ITL P50 vs P95 (decode_only vs aggregated vs disaggregated)
    order = ["decode_only", "aggregated", "disaggregated"]
    sub = mode_df[mode_df["mode"].isin(order)].copy()
    sub["ord"] = sub["mode"].apply(lambda m: order.index(m))
    sub = sub.sort_values("ord")
    xm = np.arange(len(sub))
    b_p50 = ax2.bar(xm - w / 2, sub["itl_p50_ms"], width=w, color="#2563eb", label="ITL P50 (ms)")
    b_p95 = ax2.bar(xm + w / 2, sub["itl_p95_ms"], width=w, color="#f59e0b", label="ITL P95 (ms)")
    for b in list(b_p50) + list(b_p95):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.6,
            f"{b.get_height():.1f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    label_map = {
        "decode_only": "Decode-Only\n(ctx=64, out=32)",
        "aggregated": "Aggregated\n(prefill contention)",
        "disaggregated": "Disaggregated\n(isolated decode)",
    }
    ax2.set_xticks(xm)
    ax2.set_xticklabels([label_map[m] for m in sub["mode"]], fontsize=8.5)
    ax2.set_ylabel("Inter-Token Latency (ms) — Lower is better")
    ax2.set_title("B. Decode ITL Interference by Mode (Measured)", loc="left", pad=8)
    ax2.grid(axis="y", color=GRID, linestyle="--", linewidth=0.8)
    ax2.set_axisbelow(True)
    ax2.set_ylim(0, max(sub["itl_p95_ms"]) * 1.28)
    ax2.legend(loc="upper left", frameon=False, fontsize=8.5)

    fig.suptitle(
        "Measured Local CPU Microbenchmark — Qwen2.5-0.5B GQA Shapes (4/24 Layers, FP32 NumPy)",
        fontsize=13,
        fontweight="bold",
        y=0.95,
    )
    fig.text(
        0.5,
        0.87,
        "Host: AMD Ryzen 7 5825U (16 GB DDR4)  |  data_source=measured  |  Real matrix ops, real KV-cache reuse, zero sleep/simulation",
        ha="center",
        fontsize=9.0,
        color=MUTED,
    )
    out_path = ASSETS_DIR / "local_microbench_results.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    _style()
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    plot_hbm_feasibility()
    plot_precision_compatibility()
    plot_roofline_comparison()
    plot_local_microbench()
    print(f"Generated 4 charts in {ASSETS_DIR}")


if __name__ == "__main__":
    main()
