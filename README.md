# LLM Serving & Accelerator Benchmark Suite

Cross-accelerator LLM serving benchmark engine, exact GQA HBM/VRAM feasibility planner, precision × accelerator compatibility matrix, analytical prefill/decode roofline model, and disaggregated prefill/decode (P/D) KV-transfer analyzer.

> **Provenance Guarantee — Zero Fabricated Hardware Numbers**  
> Every dataset, table, and chart in this repository strictly separates three evidence tiers:
> 1. **`measured`** — Actually executed on the local host (`AMD Ryzen 7 5825U`, 16 GB DDR4) via `local_cpu_microbench` running real NumPy FP32 GQA attention & KV-cache operations (zero sleeps or synthetic timings).
> 2. **`analytical_estimate`** — Exact first-principles memory math, FLOPs/bandwidth roofline bounds, and P/D KV-transfer estimates derived from verified Hugging Face `config.json` dimensions and published vendor datasheets with explicit MFU/efficiency assumptions.
> 3. **Unrun multi-accelerator templates** — Ready-to-run Colab/Cloud notebooks (`notebooks/01–04`) that emit the exact same standardized JSONL schema into `results/runs/` so dropping in real GPU/TPU/AMD runs feeds straight into `llm-bench compare`.

---

## 1. KPIs & What We Measured

All backends (`openai_compat_http`, `hf_transformers`, `local_cpu_microbench`) emit standardized JSONL records (`src/llm_bench/schemas.py`) capturing:

| KPI | Definition | Primary Bottleneck |
| --- | --- | --- |
| **TTFT** (`ttft_ms` P50/P95/P99) | Time to First Token (request start → first streamed token) | Compute-bound (prefill) + queueing |
| **TPOT / ITL** (`tpot_ms`, `itl_ms` P50/P95/P99) | Time Per Output Token / Inter-Token Latency | Memory-bandwidth-bound (decode) + prefill interference |
| **E2E Latency** (`e2e_latency_ms` P50/P95/P99) | Full request completion time | Prefill + decode + handoff |
| **Throughput** (`prefill_tok_per_s`, `decode_tok_per_s`, `total_tok_per_s`) | Prompt and generated tokens per wall-clock second | Compute (prefill) / HBM BW & batching (decode) |
| **QPS & Goodput %** (`qps`, `goodput_pct`) | Completed requests/s & % meeting **both** TTFT and ITL P95 SLOs | Tail latency & scheduling |
| **Peak Memory** (`peak_memory_gb`) | Measured peak allocated weight + KV-cache memory (or external GPU monitor) | HBM / VRAM capacity |
| **Prefix Cache Hit Rate** (`prefix_cache_hit_rate`) | Fraction of cacheable shared-prefix tokens served from KV reuse | Shared-prefix workloads (RAG/system prompts) |
| **KV Transfer Latency** (`kv_transfer_ms_p50`) | Handoff latency from prefill pool → decode pool in `disaggregated` mode | Interconnect BW (PCIe / NVLink / xGMI / ICI) |

**Benchmark Modes:** `prefill_only` (`max_new_tokens=1`), `decode_only` (minimal 64-tok prompt, long decode), `aggregated` (mixed prefill + decode interference), `disaggregated` (two-pool P/D hook + local host-RAM KV buffer copy timing), and **prefix caching `ON` vs `OFF`** (75% deterministic shared prefix).

---

## 2. Model Selection, HBM Math & Accelerator × Precision Compatibility Matrix

### Verified Model Registry (`configs/models.yaml`)

All dimensions were verified directly against raw Hugging Face `config.json` files (all Apache-2.0, ungated):

| Model ID | Role | Params (exact Qwen2) | Layers ($L$) | Hidden ($H$) | Q / KV Heads | `head_dim` | Intermediate | Vocab | `tie_word_embeddings` | Max Ctx |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `qwen2.5-0.5b-instruct` | Smoke / CI / local CPU | 0.494B | 24 | 896 | 14 / 2 (7:1 GQA) | 64 | 4,864 | 151,936 | `true` | 32,768 |
| `qwen2.5-3b-instruct` | Primary flagship | 3.086B | 36 | 2,048 | 16 / 2 (8:1 GQA) | 128 | 11,008 | 151,936 | `true` | 32,768 |
| `qwen2.5-7b-instruct` | Stretch datacenter | 7.616B | 28 | 3,584 | 28 / 4 (7:1 GQA) | 128 | 18,944 | 152,064 | `false` | 32,768 |

### Exact GQA KV-Cache & Total HBM Formula (`src/llm_bench/memory_model.py`)

$$\text{KV bytes} = 2 \times L \times n_{\text{kv}} \times d_{\text{head}} \times b_{\text{kv}} \times S \times B$$

Total required memory includes **explicit overhead assumptions** (`configs/benchmark_suites.yaml`):
- **Quantized weights** including scale/zero-point metadata (`fp32`: 4.00, `fp16/bf16`: 2.00, `fp8_e4m3`: 1.02, `int8_bnb`: 1.06, `int8_smoothquant_w8a8`: 1.03, `int4_nf4_bnb`: 0.56, `int4_awq/gptq`: 0.55, `gguf_q4_k_m`: 0.60 B/param).
- **8% PagedAttention block fragmentation** (`1.08×` KV cache).
- **Fixed runtime workspace:** `1.2 GiB` CUDA/ROCm, `1.5 GiB` TPU/XLA, `0.8 GiB` CPU.
- **Activation scratchpad:** `max(10% of weights, prefill proxy)`.

For `qwen2.5-3b-instruct` at `S=8,192`, `BF16` KV cache (`b_kv=2`), the exact KV footprint per sequence is **288.0 MiB** (`0.281 GiB`) — showing the dramatic memory savings of 8:1 GQA compared to MHA.

![HBM Feasibility Heatmap](docs/assets/hbm_feasibility_heatmap.png)

### Accelerator × Precision Compatibility Matrix (`src/llm_bench/compatibility.py`)

10 accelerators × 10 precisions = **100 explicit cells** encoding real backend/kernel constraints (e.g., **NVIDIA T4** lacks native BF16/FP8 Tensor Cores; **Google TPU v2/v5e** cannot run CUDA `bitsandbytes`, `AWQ`, `GPTQ`, or `GGUF`; **AMD MI300X** uses CDNA 3 `E4M3FNUZ` FP8 rather than Hopper `E4M3FN`; **A100** lacks native FP8 Tensor Cores).

![Precision Compatibility Matrix](docs/assets/precision_compatibility_matrix.png)

---

## 3. Measured & Analytical Results

### A. Measured Local CPU Microbenchmark (`data_source=measured`)

Executed directly on **AMD Ryzen 7 5825U (8C/16T, ~15.3 GiB usable DDR4)** via `scripts/run_local_suite.py` using `LocalKVCpuMicrobenchBackend` (real NumPy FP32 GQA projections & attention across **4/24 layers** of `Qwen2.5-0.5B-Instruct` shapes, real K/V dict reuse, and real competing background prefill matmul threads in `aggregated` mode). Raw JSONL: [local_cpu_microbench.jsonl](results/runs/local_cpu_microbench.jsonl).

#### Prefix Caching `ON` vs `OFF` (75% shared prefix, `aggregated`, `out=16`, `SLO: TTFT<=1500ms, ITL<=120ms`)

| Context Len | Prefix Cache | TTFT P50 (ms) | ITL P50 (ms) | ITL P95 (ms) | Cache Hit Rate | Goodput (%) | Observation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | OFF | 76.5 | 3.2 | 5.2 | 0.00 | 100.0 | Short prompt: cache concat/warmup slightly exceeds compute saved |
| 256 | ON | 104.2 | 3.0 | 4.6 | 0.75 | 100.0 | Warmup overhead dominates tiny contexts |
| 512 | OFF | 583.9 | 4.3 | 6.8 | 0.00 | 100.0 | Baseline full prefill |
| 512 | ON | **187.9** | 4.4 | 7.2 | 0.75 | 100.0 | **3.1× faster TTFT P50** |
| 1,024 | OFF | 1,259.5 | 7.0 | 13.2 | 0.00 | 100.0 | Full prefill approaches SLO |
| 1,024 | ON | **697.5** | 5.9 | 12.5 | 0.75 | 75.0 | **1.8× faster TTFT P50** (1/4 cold-cache request misses SLO) |
| 2,048 | OFF | 3,445.2 | 8.9 | 15.8 | 0.00 | 0.0 | Full prefill misses 1,500 ms SLO on every request |
| 2,048 | ON | **1,010.8** | 7.7 | 14.3 | 0.75 | **75.0** | **3.4× faster TTFT P50**, rescues SLO goodput from 0% → 75% |

#### Serving Modes (`ctx=1024`, prefix cache OFF)

| Mode | TTFT P50 (ms) | ITL P50 (ms) | ITL P95 (ms) | Decode tok/s | KV Transfer P50 (ms) |
| --- | --- | --- | --- | --- | --- |
| `prefill_only` (`out=1`) | 1,027.3 | 0.0 | 0.0 | 1.0 | 0.00 |
| `decode_only` (`ctx=64, out=32`) | 56.2 | 2.3 | 2.8 | 219.5 | 0.00 |
| `aggregated` (prefill contention) | 1,124.1 | 5.0 | **10.6** | 18.7 | 0.00 |
| `disaggregated` (isolated decode) | 966.2 | 4.3 | **5.3** | 22.5 | 0.93 |

Isolating decode from concurrent prefill threads cut **ITL P95 by 50.0%** (`10.6 ms` → `5.3 ms`) with only `0.93 ms` measured host-RAM KV-buffer copy overhead.

![Measured Local CPU Microbenchmark Results](docs/assets/local_microbench_results.png)

### B. Analytical Roofline Estimates (`data_source=analytical_estimate`)

> **NOT measured GPU/TPU/AMD telemetry.** Derived from published dense hardware specs (`configs/accelerators.yaml`), exact Qwen2.5-3B FLOPs/bytes, and explicit MFU (`0.35–0.50`) & BW-efficiency (`0.60–0.76`) assumptions. Full CSV: [roofline_qwen3b.csv](results/analytical/roofline_qwen3b.csv).

**Key Systems Insight:** Notice why `INT4 AWQ` **speeds up decode ~3.4×** (memory-bandwidth bound) while showing slightly **higher prefill TTFT than BF16** (weight-only INT4 still executes matmuls on FP16/BF16 Tensor Cores plus our `0.88×` dequant overhead), whereas native **`INT8 W8A8`** halves compute-bound prefill TTFT on Tensor/MXU INT8 units.

| Accelerator | BF16* Prefill TTFT (ms) | BF16* Decode (tok/s) | INT8 W8A8 Prefill TTFT (ms) | INT8 W8A8 Decode (tok/s) | INT4 AWQ Prefill TTFT (ms) | INT4 AWQ Decode (tok/s) |
| --- | --- | --- | --- | --- | --- | --- |
| NVIDIA T4 16GB (`fp16`*) | 1,328.7 | 30.8 | 664.4 | 58.5 | 1,509.9 | 105.2 |
| NVIDIA L4 24GB | 624.5 | 32.2 | 312.3 | 61.2 | 709.7 | 110.1 |
| Google TPU v2-8 (1 chip) | 1,919.2 | 56.9 | Unsupported | Unsupported | Unsupported | Unsupported |
| Google TPU v5e-1 16GB | 341.0 | 90.6 | 170.9 | 171.9 | 387.5 *(AQT)* | 309.4 *(AQT)* |
| NVIDIA A100 40GB | 215.3 | 176.9 | 107.7 | 335.8 | 244.7 | 604.2 |
| NVIDIA A100 80GB SXM | 215.3 | 238.5 | 107.7 | 452.5 | 244.7 | 814.3 |
| Google TPU v5p-1 95GB | 137.2 | 323.4 | 68.6 | 613.7 | 155.9 *(AQT)* | 1,104.2 *(AQT)* |
| NVIDIA H100 80GB SXM5 | 61.1 | 402.4 | 30.6 | 763.6 | 69.4 | 1,374.0 |
| AMD MI300X 192GB | 55.1 | 603.1 | 27.5 *(lim.)* | 1,144.5 *(lim.)* | 62.6 | 2,059.4 |

*(\*T4 row uses native `fp16` because Turing lacks native BF16 Tensor Cores. Workload: `qwen2.5-3b-instruct`, `prompt=4096`, `output=256`, `bs=1`.)*

![Analytical Roofline Estimate Chart](docs/assets/roofline_ttft_decode_comparison.png)

### C. Analytical Disaggregated P/D KV-Transfer (`qwen2.5-3b-instruct`, `BF16`, `ctx=8192`, `bs=8`)

Exact KV payload per request = **288.0 MB** (assumes 70% effective interconnect BW + `1.5 ms` RPC overhead; aggregated P99 assumes 35% prefill stall interference). Full CSV: [disaggregated_pd_qwen3b.csv](results/analytical/disaggregated_pd_qwen3b.csv).

| Accelerator | Interconnect | KV Transfer (ms) | Prefill Compute (ms) | Agg. ITL P99 Est. (ms) | Disagg. ITL (ms) | Est. P99 Reduction |
| --- | --- | --- | --- | --- | --- | --- |
| NVIDIA T4 16GB | PCIe Gen3 x16 (16 GB/s) | 28.46 | 3,092.4 | 1,126.6 | 44.2 | 96.1% |
| NVIDIA L4 24GB | PCIe Gen4 x16 (32 GB/s) | 14.98 | 1,453.5 | 551.0 | 42.3 | 92.3% |
| NVIDIA A100 80GB | NVLink 3.0 (300 GB/s uni-dir) | 2.94 | 501.1 | 181.1 | 5.7 | 96.8% |
| NVIDIA H100 80GB | NVLink 4.0 (450 GB/s uni-dir) | 2.46 | 142.2 | 53.2 | 3.4 | 93.6% |
| AMD MI300X 192GB | Infinity Fabric / xGMI (448 GB/s) | 2.46 | 128.1 | 47.1 | 2.3 | 95.2% |
| Google TPU v5e-1 | ICI (200 GB/s uni-dir) | 3.66 | 793.6 | 292.8 | 15.1 | 94.9% |
| Google TPU v5p-1 | ICI (600 GB/s uni-dir) | 2.22 | 319.3 | 116.0 | 4.2 | 96.4% |

---

## 4. Quickstart

```bash
# Install locally (CPU-only, lightweight dependencies)
python -m venv .venv
.venv\Scripts\activate      # or: source .venv/bin/activate
pip install -e ".[dev]"

# 1. Pre-flight HBM feasibility & compatibility plan
llm-bench plan --model qwen2.5-3b-instruct --context 8192 --batch-size 4

# 2. Analytical prefill/decode roofline comparison
llm-bench roofline --model qwen2.5-3b-instruct --precision bf16 --prompt-len 4096 --output-len 256

# 3. Run real measured local CPU microbenchmark (zero download)
llm-bench run --backend local_cpu_microbench --model qwen2.5-0.5b-instruct --mode aggregated --context 1024 --output-len 16

# 4. Run against any real vLLM / SGLang / vLLM-TPU / ROCm / llama.cpp OpenAI-compatible server
llm-bench run --backend openai_compat_http --base-url http://127.0.0.1:8000 \
    --accelerator-id nvidia_l4_24gb --model qwen2.5-3b-instruct --precision bf16 \
    --mode aggregated --context 8192 --output-len 128 --num-requests 16 \
    --output-jsonl results/runs/l4_qwen3b_bf16.jsonl

# 5. Compare all JSONL runs side-by-side
llm-bench compare --runs-dir results/runs

# 6. Start FastAPI service (/health, /feasibility, /compatibility, /roofline, /runs)
uvicorn llm_bench.api:app --reload
```

### Multi-Accelerator Notebook Templates (Unrun)
- [01_nvidia_gpu_t4_l4_vllm_quant.ipynb](notebooks/01_nvidia_gpu_t4_l4_vllm_quant.ipynb) — T4/L4/A100/H100 `vLLM` + quantization + prefix cache + QPS sweep
- [02_google_tpu_v5e_v2_benchmark.ipynb](notebooks/02_google_tpu_v5e_v2_benchmark.ipynb) — TPU `v2-8` / `v5e-1` / `v5p-1` BF16 (+ XLA/AQT INT8 notes)
- [03_amd_rocm_mi300x_benchmark.ipynb](notebooks/03_amd_rocm_mi300x_benchmark.ipynb) — AMD Instinct MI300X ROCm `BF16` vs `FP8 E4M3FNUZ` vs `AWQ`
- [04_disaggregated_pd_serving.ipynb](notebooks/04_disaggregated_pd_serving.ipynb) — Prefill/decode disaggregation analysis + two-pool HTTP hook

---

## Limitations & Scope for Improvement

1. **No live GPU/TPU/AMD measurements executed yet in this environment:** Only `local_cpu_microbench` runs carry `data_source="measured"`. All GPU, TPU, and MI300X numbers are explicitly labeled `analytical_estimate` from published dense specs until `notebooks/01–03` are executed on real hardware.
2. **Local CPU microbenchmark scope:** `LocalKVCpuMicrobenchBackend` runs real FP32 NumPy GQA attention and QKV/O projections across **4 of 24 layers** (omitting SwiGLU MLP and vocabulary head projections) so the full local suite finishes in under one minute with zero weight downloads. It validates prefix-cache reuse physics and decode thread contention — **not** absolute full-model tokens/sec.
3. **Analytical roofline simplifications:** Fixed MFU (`0.35–0.50`), BW efficiency (`0.60–0.76`), and `0.88×` INT4 dequant factors ignore real-world kernel launch latency, CUDA graph capture overhead, FlashAttention-2/3 vs PagedAttention tiling effects, and continuous batching scheduler bubbles.
4. **Disaggregated P/D model simplifications:** Our P/D estimator models a single-request KV transfer plus `1.5 ms` RPC overhead and a `35%` prefill interference heuristic for aggregated P99 ITL; production systems (DistServe, Splitwise, SGLang PD, vLLM Nixl) also depend on NIC/RDMA congestion, KV-block streaming overlap, and router load balancing.
5. **Memory unit & non-quantized layer nuances:** Vendor VRAM ratings mix decimal GB and binary GiB (`1 GiB = 1.074 GB`), and real quantized engines often keep embeddings/`lm_head`/RMSNorm in FP16/BF16 — our effective bytes/param values are transparent approximations with explicit overhead buffers.
6. **Next steps:** Execute `notebooks/01–03` on Colab T4/L4/TPU v5e and cloud MI300X, commit the real `results/runs/*.jsonl` files alongside `local_cpu_microbench.jsonl`, add RDMA/NCCL/Nixl multi-node P/D runs, and add real `nvidia-smi` / `tpu-info` peak memory scraping to `OpenAICompatHTTPBackend`.

---

## License

MIT © 2026 Rohit Luniya — see [LICENSE](LICENSE).
