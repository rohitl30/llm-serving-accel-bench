"""Precision / Quantization × Accelerator compatibility matrix."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

CompatibilityStatus = Literal[
    "native",
    "supported_emulated",
    "limited_backend",
    "unsupported",
]

PRECISIONS: tuple[str, ...] = (
    "fp32",
    "fp16",
    "bf16",
    "fp8_e4m3",
    "int8_bnb",
    "int8_smoothquant_w8a8",
    "int4_nf4_bnb",
    "int4_awq",
    "int4_gptq",
    "gguf_q4_k_m",
)

# Effective bytes per parameter including quantization metadata (scales / zero points).
PRECISION_BYTES_PER_PARAM: dict[str, float] = {
    "fp32": 4.00,
    "fp16": 2.00,
    "bf16": 2.00,
    "fp8_e4m3": 1.02,
    "int8_bnb": 1.06,
    "int8_smoothquant_w8a8": 1.03,
    "int4_nf4_bnb": 0.56,
    "int4_awq": 0.55,
    "int4_gptq": 0.55,
    "gguf_q4_k_m": 0.60,
}

# Default KV-cache precision element size in bytes.
PRECISION_KV_BYTES: dict[str, float] = {
    "fp32": 4.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8_e4m3": 1.0,  # FP8 KV cache optional on H100/MI300X/L4; model default here
    "int8_bnb": 2.0,
    "int8_smoothquant_w8a8": 2.0,
    "int4_nf4_bnb": 2.0,
    "int4_awq": 2.0,
    "int4_gptq": 2.0,
    "gguf_q4_k_m": 2.0,
}

# Human-readable labels for charts & tables.
PRECISION_LABELS: dict[str, str] = {
    "fp32": "FP32",
    "fp16": "FP16",
    "bf16": "BF16",
    "fp8_e4m3": "FP8 (E4M3)",
    "int8_bnb": "INT8 (BnB)",
    "int8_smoothquant_w8a8": "INT8 W8A8",
    "int4_nf4_bnb": "INT4 NF4 (BnB)",
    "int4_awq": "INT4 AWQ",
    "int4_gptq": "INT4 GPTQ",
    "gguf_q4_k_m": "GGUF Q4_K_M",
}


class CompatibilityCell(BaseModel):
    """Single cell in the Accelerator × Precision compatibility matrix."""

    accelerator_id: str
    precision: str
    status: CompatibilityStatus
    backend_note: str
    recommended_engine: str


def _cell(
    accel: str,
    prec: str,
    status: CompatibilityStatus,
    note: str,
    engine: str,
) -> CompatibilityCell:
    return CompatibilityCell(
        accelerator_id=accel,
        precision=prec,
        status=status,
        backend_note=note,
        recommended_engine=engine,
    )


def _build_matrix() -> dict[tuple[str, str], CompatibilityCell]:
    cells: list[CompatibilityCell] = [
        # --- NVIDIA T4 (Turing, sm_75): NO native BF16/FP8 Tensor Cores ---
        _cell(
            "nvidia_t4_16gb",
            "fp32",
            "native",
            "Native CUDA FP32 cores (8.1 TFLOPS).",
            "transformers",
        ),
        _cell(
            "nvidia_t4_16gb",
            "fp16",
            "native",
            "Native Turing FP16 Tensor Cores (65 TFLOPS).",
            "vLLM / SGLang",
        ),
        _cell(
            "nvidia_t4_16gb",
            "bf16",
            "supported_emulated",
            "Turing lacks native BF16 Tensor Cores; downcast to FP16 or emulate in FP32.",
            "vLLM (dtype=float16)",
        ),
        _cell(
            "nvidia_t4_16gb",
            "fp8_e4m3",
            "unsupported",
            "Requires Ada/Hopper (sm_89+) or CDNA3 Tensor Cores; no hardware FP8 on T4.",
            "N/A",
        ),
        _cell(
            "nvidia_t4_16gb",
            "int8_bnb",
            "native",
            "Supported via CUDA bitsandbytes LLM.int8().",
            "transformers + BnB",
        ),
        _cell(
            "nvidia_t4_16gb",
            "int8_smoothquant_w8a8",
            "native",
            "Turing INT8 IMMA Tensor Cores (130 TOPS).",
            "TensorRT-LLM / vLLM",
        ),
        _cell(
            "nvidia_t4_16gb",
            "int4_nf4_bnb",
            "native",
            "Supported via CUDA bitsandbytes NF4 (dequant to FP16).",
            "transformers + BnB",
        ),
        _cell(
            "nvidia_t4_16gb",
            "int4_awq",
            "native",
            "Supported via Marlin/ExLlama/AWQ kernels (FP16 compute).",
            "vLLM / AutoAWQ",
        ),
        _cell(
            "nvidia_t4_16gb",
            "int4_gptq",
            "native",
            "Supported via GPTQ/ExLlama kernels on sm_75 (FP16 compute).",
            "vLLM / AutoGPTQ",
        ),
        _cell(
            "nvidia_t4_16gb",
            "gguf_q4_k_m",
            "native",
            "Excellent CUDA support via llama.cpp Q4_K_M.",
            "llama.cpp / Ollama",
        ),
        # --- NVIDIA L4 (Ada Lovelace, sm_89): Native FP16, BF16, FP8 ---
        _cell("nvidia_l4_24gb", "fp32", "native", "Native FP32 (30.3 TFLOPS).", "transformers"),
        _cell(
            "nvidia_l4_24gb",
            "fp16",
            "native",
            "Native Ada FP16 Tensor Cores (121 TFLOPS).",
            "vLLM / SGLang",
        ),
        _cell(
            "nvidia_l4_24gb",
            "bf16",
            "native",
            "Native Ada BF16 Tensor Cores (121 TFLOPS).",
            "vLLM / SGLang",
        ),
        _cell(
            "nvidia_l4_24gb",
            "fp8_e4m3",
            "native",
            "Native Ada FP8 Tensor Cores (242 TFLOPS dense); great for weights + KV cache.",
            "vLLM / SGLang / TRT-LLM",
        ),
        _cell(
            "nvidia_l4_24gb",
            "int8_bnb",
            "native",
            "Supported via bitsandbytes LLM.int8().",
            "transformers + BnB",
        ),
        _cell(
            "nvidia_l4_24gb",
            "int8_smoothquant_w8a8",
            "native",
            "Native INT8 Tensor Cores (242 TOPS).",
            "vLLM / TRT-LLM",
        ),
        _cell(
            "nvidia_l4_24gb",
            "int4_nf4_bnb",
            "native",
            "Supported via CUDA bitsandbytes NF4.",
            "transformers + BnB",
        ),
        _cell(
            "nvidia_l4_24gb",
            "int4_awq",
            "native",
            "Fast Marlin AWQ kernels supported on sm_89.",
            "vLLM / SGLang",
        ),
        _cell(
            "nvidia_l4_24gb",
            "int4_gptq",
            "native",
            "Fast Marlin/GPTQ kernels supported on sm_89.",
            "vLLM / SGLang",
        ),
        _cell(
            "nvidia_l4_24gb",
            "gguf_q4_k_m",
            "native",
            "Full CUDA acceleration via llama.cpp.",
            "llama.cpp / Ollama",
        ),
        # --- NVIDIA A100 40GB (Ampere, sm_80): NO native FP8 ---
        _cell(
            "nvidia_a100_40gb", "fp32", "native", "Native FP32 + TF32 Tensor Cores.", "transformers"
        ),
        _cell(
            "nvidia_a100_40gb",
            "fp16",
            "native",
            "Native Ampere FP16 Tensor Cores (312 TFLOPS).",
            "vLLM / SGLang",
        ),
        _cell(
            "nvidia_a100_40gb",
            "bf16",
            "native",
            "Native Ampere BF16 Tensor Cores (312 TFLOPS).",
            "vLLM / SGLang",
        ),
        _cell(
            "nvidia_a100_40gb",
            "fp8_e4m3",
            "limited_backend",
            "No native FP8 Tensor Cores on sm_80; weight-only Marlin dequant to FP16 only.",
            "vLLM (W8A16 Marlin)",
        ),
        _cell(
            "nvidia_a100_40gb",
            "int8_bnb",
            "native",
            "Supported via CUDA bitsandbytes LLM.int8().",
            "transformers + BnB",
        ),
        _cell(
            "nvidia_a100_40gb",
            "int8_smoothquant_w8a8",
            "native",
            "Native INT8 Tensor Cores (624 TOPS).",
            "vLLM / TRT-LLM",
        ),
        _cell(
            "nvidia_a100_40gb",
            "int4_nf4_bnb",
            "native",
            "Supported via bitsandbytes NF4.",
            "transformers + BnB",
        ),
        _cell(
            "nvidia_a100_40gb",
            "int4_awq",
            "native",
            "Fast Marlin INT4-AWQ kernels on sm_80.",
            "vLLM / SGLang",
        ),
        _cell(
            "nvidia_a100_40gb",
            "int4_gptq",
            "native",
            "Fast Marlin INT4-GPTQ kernels on sm_80.",
            "vLLM / SGLang",
        ),
        _cell(
            "nvidia_a100_40gb",
            "gguf_q4_k_m",
            "native",
            "Full CUDA acceleration via llama.cpp.",
            "llama.cpp / Ollama",
        ),
        # --- NVIDIA A100 80GB SXM (Ampere, sm_80) ---
        _cell(
            "nvidia_a100_80gb", "fp32", "native", "Native FP32 + TF32 Tensor Cores.", "transformers"
        ),
        _cell(
            "nvidia_a100_80gb",
            "fp16",
            "native",
            "Native Ampere FP16 Tensor Cores (312 TFLOPS) + 2 TB/s HBM2e.",
            "vLLM / SGLang",
        ),
        _cell(
            "nvidia_a100_80gb",
            "bf16",
            "native",
            "Native Ampere BF16 Tensor Cores (312 TFLOPS) + 2 TB/s HBM2e.",
            "vLLM / SGLang",
        ),
        _cell(
            "nvidia_a100_80gb",
            "fp8_e4m3",
            "limited_backend",
            "No native FP8 Tensor Cores on sm_80; weight-only Marlin dequant to FP16 only.",
            "vLLM (W8A16 Marlin)",
        ),
        _cell(
            "nvidia_a100_80gb",
            "int8_bnb",
            "native",
            "Supported via bitsandbytes LLM.int8().",
            "transformers + BnB",
        ),
        _cell(
            "nvidia_a100_80gb",
            "int8_smoothquant_w8a8",
            "native",
            "Native INT8 Tensor Cores (624 TOPS).",
            "vLLM / TRT-LLM",
        ),
        _cell(
            "nvidia_a100_80gb",
            "int4_nf4_bnb",
            "native",
            "Supported via bitsandbytes NF4.",
            "transformers + BnB",
        ),
        _cell(
            "nvidia_a100_80gb",
            "int4_awq",
            "native",
            "Fast Marlin INT4-AWQ kernels on sm_80.",
            "vLLM / SGLang",
        ),
        _cell(
            "nvidia_a100_80gb",
            "int4_gptq",
            "native",
            "Fast Marlin INT4-GPTQ kernels on sm_80.",
            "vLLM / SGLang",
        ),
        _cell(
            "nvidia_a100_80gb",
            "gguf_q4_k_m",
            "native",
            "Full CUDA acceleration via llama.cpp.",
            "llama.cpp / Ollama",
        ),
        # --- NVIDIA H100 80GB SXM5 (Hopper, sm_90) ---
        _cell(
            "nvidia_h100_80gb", "fp32", "native", "Native FP32 + TF32 Tensor Cores.", "transformers"
        ),
        _cell(
            "nvidia_h100_80gb",
            "fp16",
            "native",
            "Native Hopper FP16 Tensor Cores (989.4 TFLOPS).",
            "vLLM / SGLang",
        ),
        _cell(
            "nvidia_h100_80gb",
            "bf16",
            "native",
            "Native Hopper BF16 Tensor Cores (989.4 TFLOPS) + 3.35 TB/s HBM3.",
            "vLLM / SGLang",
        ),
        _cell(
            "nvidia_h100_80gb",
            "fp8_e4m3",
            "native",
            "Native Hopper Transformer Engine FP8 (1,978.9 TFLOPS dense) + FP8 KV cache.",
            "vLLM / SGLang / TRT-LLM",
        ),
        _cell(
            "nvidia_h100_80gb",
            "int8_bnb",
            "native",
            "Supported via bitsandbytes LLM.int8() (typically slower than FP8 on H100).",
            "transformers + BnB",
        ),
        _cell(
            "nvidia_h100_80gb",
            "int8_smoothquant_w8a8",
            "native",
            "Native INT8 Tensor Cores (1,978.9 TOPS).",
            "vLLM / TRT-LLM",
        ),
        _cell(
            "nvidia_h100_80gb",
            "int4_nf4_bnb",
            "native",
            "Supported via bitsandbytes NF4.",
            "transformers + BnB",
        ),
        _cell(
            "nvidia_h100_80gb",
            "int4_awq",
            "native",
            "Fast Marlin INT4-AWQ kernels on sm_90.",
            "vLLM / SGLang",
        ),
        _cell(
            "nvidia_h100_80gb",
            "int4_gptq",
            "native",
            "Fast Marlin INT4-GPTQ kernels on sm_90.",
            "vLLM / SGLang",
        ),
        _cell(
            "nvidia_h100_80gb",
            "gguf_q4_k_m",
            "native",
            "Full CUDA acceleration via llama.cpp.",
            "llama.cpp / Ollama",
        ),
        # --- AMD Instinct MI300X 192GB (CDNA3, gfx942, ROCm) ---
        _cell(
            "amd_mi300x_192gb",
            "fp32",
            "native",
            "Native CDNA3 FP32 matrix/vector cores (163.4 TFLOPS).",
            "transformers (ROCm)",
        ),
        _cell(
            "amd_mi300x_192gb",
            "fp16",
            "native",
            "Native CDNA3 FP16 MFMA (1,307.4 TFLOPS) + 5.3 TB/s HBM3.",
            "vLLM (ROCm) / SGLang",
        ),
        _cell(
            "amd_mi300x_192gb",
            "bf16",
            "native",
            "Native CDNA3 BF16 MFMA (1,307.4 TFLOPS) + 5.3 TB/s HBM3.",
            "vLLM (ROCm) / SGLang",
        ),
        _cell(
            "amd_mi300x_192gb",
            "fp8_e4m3",
            "native",
            "CDNA3 native FP8 uses E4M3FNUZ format (2,614.9 TFLOPS dense); use ROCm-calibrated checkpoints.",
            "vLLM (ROCm FP8)",
        ),
        _cell(
            "amd_mi300x_192gb",
            "int8_bnb",
            "limited_backend",
            "ROCm bitsandbytes port exists but lags CUDA parity & kernel speed.",
            "transformers (ROCm BnB)",
        ),
        _cell(
            "amd_mi300x_192gb",
            "int8_smoothquant_w8a8",
            "limited_backend",
            "CDNA3 supports INT8 MFMA; vLLM ROCm kernel coverage varies by release.",
            "vLLM (ROCm)",
        ),
        _cell(
            "amd_mi300x_192gb",
            "int4_nf4_bnb",
            "limited_backend",
            "ROCm bitsandbytes NF4 requires compatible build; slower than AWQ/GPTQ on MI300X.",
            "transformers (ROCm BnB)",
        ),
        _cell(
            "amd_mi300x_192gb",
            "int4_awq",
            "native",
            "Supported via ROCm Triton/ExLlama/AWQ kernels in vLLM ROCm.",
            "vLLM (ROCm)",
        ),
        _cell(
            "amd_mi300x_192gb",
            "int4_gptq",
            "native",
            "Supported via ROCm GPTQ/ExLlama kernels in vLLM ROCm.",
            "vLLM (ROCm)",
        ),
        _cell(
            "amd_mi300x_192gb",
            "gguf_q4_k_m",
            "native",
            "Supported via llama.cpp HIP/ROCm backend.",
            "llama.cpp (HIP)",
        ),
        # --- Google Cloud TPU v2-8 (16GB/chip, BF16-first legacy) ---
        _cell(
            "google_tpu_v2_8_16gb",
            "fp32",
            "supported_emulated",
            "XLA executes matmuls on BF16 MXUs (or slower FP32 passes).",
            "JAX / XLA",
        ),
        _cell(
            "google_tpu_v2_8_16gb",
            "fp16",
            "unsupported",
            "TPU v2 lacks native FP16 MXUs; cast weights to BF16.",
            "JAX (cast to BF16)",
        ),
        _cell(
            "google_tpu_v2_8_16gb",
            "bf16",
            "native",
            "Native TPU v2 BF16 MXUs (45 TFLOPS/chip, 180 TFLOPS total v2-8).",
            "JAX / MaxText / vLLM-TPU",
        ),
        _cell(
            "google_tpu_v2_8_16gb",
            "fp8_e4m3",
            "unsupported",
            "No hardware FP8 support on TPU v2.",
            "N/A",
        ),
        _cell(
            "google_tpu_v2_8_16gb",
            "int8_bnb",
            "unsupported",
            "CUDA-only bitsandbytes kernels do not run on TPU/XLA.",
            "N/A",
        ),
        _cell(
            "google_tpu_v2_8_16gb",
            "int8_smoothquant_w8a8",
            "unsupported",
            "Legacy TPU v2 MXUs lack modern v5e/v5p INT8 systolic paths.",
            "N/A",
        ),
        _cell(
            "google_tpu_v2_8_16gb",
            "int4_nf4_bnb",
            "unsupported",
            "CUDA-only bitsandbytes NF4 does not run on TPU/XLA.",
            "N/A",
        ),
        _cell(
            "google_tpu_v2_8_16gb",
            "int4_awq",
            "unsupported",
            "CUDA AWQ kernels are unavailable on TPU/XLA.",
            "N/A",
        ),
        _cell(
            "google_tpu_v2_8_16gb",
            "int4_gptq",
            "unsupported",
            "CUDA GPTQ kernels are unavailable on TPU/XLA.",
            "N/A",
        ),
        _cell(
            "google_tpu_v2_8_16gb",
            "gguf_q4_k_m",
            "unsupported",
            "llama.cpp GGUF backend does not target Cloud TPUs.",
            "N/A",
        ),
        # --- Google Cloud TPU v5e-1 (16GB HBM, BF16 + INT8) ---
        _cell(
            "google_tpu_v5e_1_16gb",
            "fp32",
            "supported_emulated",
            "XLA defaults matmuls to BF16; pure FP32 reduces throughput.",
            "JAX / vLLM-TPU",
        ),
        _cell(
            "google_tpu_v5e_1_16gb",
            "fp16",
            "limited_backend",
            "BF16 is preferred native TPU format; FP16 usually cast to BF16.",
            "vLLM-TPU (BF16)",
        ),
        _cell(
            "google_tpu_v5e_1_16gb",
            "bf16",
            "native",
            "Native TPU v5e BF16 MXU (197 TFLOPS, 819 GB/s HBM2e).",
            "vLLM-TPU / JetStream / JAX",
        ),
        _cell(
            "google_tpu_v5e_1_16gb",
            "fp8_e4m3",
            "unsupported",
            "TPU v5e lacks native FP8 (use INT8 or BF16; FP8 arrives in v5p/Trillium).",
            "N/A",
        ),
        _cell(
            "google_tpu_v5e_1_16gb",
            "int8_bnb",
            "unsupported",
            "CUDA-only bitsandbytes library does not run on TPU/XLA.",
            "N/A",
        ),
        _cell(
            "google_tpu_v5e_1_16gb",
            "int8_smoothquant_w8a8",
            "native",
            "Native TPU v5e INT8 systolic path (393 TOPS) via AQT / JetStream / vLLM-TPU.",
            "JetStream / AQT / vLLM-TPU",
        ),
        _cell(
            "google_tpu_v5e_1_16gb",
            "int4_nf4_bnb",
            "unsupported",
            "CUDA-only bitsandbytes NF4 does not run on TPU/XLA.",
            "N/A",
        ),
        _cell(
            "google_tpu_v5e_1_16gb",
            "int4_awq",
            "limited_backend",
            "Use XLA/AQT INT4 weight-only quantization instead of CUDA AWQ kernels.",
            "JetStream / MaxText AQT",
        ),
        _cell(
            "google_tpu_v5e_1_16gb",
            "int4_gptq",
            "unsupported",
            "CUDA GPTQ kernels do not run on TPU/XLA (use AQT INT4).",
            "N/A",
        ),
        _cell(
            "google_tpu_v5e_1_16gb",
            "gguf_q4_k_m",
            "unsupported",
            "llama.cpp GGUF backend does not target Cloud TPUs.",
            "N/A",
        ),
        # --- Google Cloud TPU v5p-1 (95GB HBM3, BF16 + INT8) ---
        _cell(
            "google_tpu_v5p_95gb",
            "fp32",
            "supported_emulated",
            "XLA defaults matmuls to BF16.",
            "JAX / vLLM-TPU",
        ),
        _cell(
            "google_tpu_v5p_95gb",
            "fp16",
            "limited_backend",
            "BF16 is the primary native TPU format.",
            "vLLM-TPU (BF16)",
        ),
        _cell(
            "google_tpu_v5p_95gb",
            "bf16",
            "native",
            "Native TPU v5p BF16 MXUs (459 TFLOPS, 2,765 GB/s HBM3).",
            "vLLM-TPU / JetStream / MaxText",
        ),
        _cell(
            "google_tpu_v5p_95gb",
            "fp8_e4m3",
            "limited_backend",
            "TPU v5p docs focus on BF16/INT8; XLA FP8 support varies by stack version.",
            "JAX / MaxText",
        ),
        _cell(
            "google_tpu_v5p_95gb",
            "int8_bnb",
            "unsupported",
            "CUDA-only bitsandbytes does not run on TPU/XLA.",
            "N/A",
        ),
        _cell(
            "google_tpu_v5p_95gb",
            "int8_smoothquant_w8a8",
            "native",
            "Native TPU v5p INT8 (918 TOPS) via AQT / JetStream / vLLM-TPU.",
            "JetStream / AQT / vLLM-TPU",
        ),
        _cell(
            "google_tpu_v5p_95gb",
            "int4_nf4_bnb",
            "unsupported",
            "CUDA-only bitsandbytes NF4 does not run on TPU/XLA.",
            "N/A",
        ),
        _cell(
            "google_tpu_v5p_95gb",
            "int4_awq",
            "limited_backend",
            "Use XLA/AQT INT4 weight-only quantization instead of CUDA AWQ.",
            "JetStream / MaxText AQT",
        ),
        _cell(
            "google_tpu_v5p_95gb",
            "int4_gptq",
            "unsupported",
            "CUDA GPTQ kernels do not run on TPU/XLA.",
            "N/A",
        ),
        _cell(
            "google_tpu_v5p_95gb",
            "gguf_q4_k_m",
            "unsupported",
            "llama.cpp GGUF backend does not target Cloud TPUs.",
            "N/A",
        ),
        # --- Local CPU (x86-64 AVX2, Ryzen 7 5825U) ---
        _cell(
            "local_cpu",
            "fp32",
            "native",
            "Native AVX2 FP32 execution (NumPy/PyTorch CPU).",
            "NumPy / PyTorch / llama.cpp",
        ),
        _cell(
            "local_cpu",
            "fp16",
            "supported_emulated",
            "Zen 3 lacks AVX-512 FP16; upcast to FP32 during compute.",
            "PyTorch / llama.cpp",
        ),
        _cell(
            "local_cpu",
            "bf16",
            "supported_emulated",
            "No AVX-512 BF16 on Zen 3; upcast to FP32 during compute.",
            "PyTorch / llama.cpp",
        ),
        _cell(
            "local_cpu",
            "fp8_e4m3",
            "unsupported",
            "No hardware FP8 support on x86 AVX2 CPU.",
            "N/A",
        ),
        _cell(
            "local_cpu",
            "int8_bnb",
            "unsupported",
            "bitsandbytes LLM.int8() requires CUDA (or experimental CPU/ROCm forks).",
            "N/A",
        ),
        _cell(
            "local_cpu",
            "int8_smoothquant_w8a8",
            "limited_backend",
            "Supported via llama.cpp Q8_0 / PyTorch dynamic INT8, not CUDA SmoothQuant.",
            "llama.cpp / PyTorch",
        ),
        _cell(
            "local_cpu",
            "int4_nf4_bnb",
            "unsupported",
            "bitsandbytes NF4 is GPU-centric (not native AVX2).",
            "N/A",
        ),
        _cell("local_cpu", "int4_awq", "unsupported", "CUDA AWQ kernels do not run on CPU.", "N/A"),
        _cell(
            "local_cpu",
            "int4_gptq",
            "limited_backend",
            "Slow CPU fallback only; prefer GGUF Q4_K_M on CPU.",
            "llama.cpp",
        ),
        _cell(
            "local_cpu",
            "gguf_q4_k_m",
            "native",
            "Best practical CPU inference path with AVX2 quantized kernels.",
            "llama.cpp / Ollama",
        ),
    ]
    return {(c.accelerator_id, c.precision): c for c in cells}


COMPATIBILITY_MATRIX: dict[tuple[str, str], CompatibilityCell] = _build_matrix()


def lookup_compatibility(accelerator_id: str, precision: str) -> CompatibilityCell:
    """Look up compatibility status and backend note for an accelerator × precision pair."""
    key = (accelerator_id, precision)
    if key not in COMPATIBILITY_MATRIX:
        raise KeyError(
            f"Unknown compatibility pair: accelerator={accelerator_id!r}, precision={precision!r}"
        )
    return COMPATIBILITY_MATRIX[key]


def get_compatibility_matrix(
    accelerator_id: str | None = None,
    precision: str | None = None,
) -> list[CompatibilityCell]:
    """Return all compatibility cells, optionally filtered by accelerator and/or precision."""
    items = list(COMPATIBILITY_MATRIX.values())
    if accelerator_id:
        items = [c for c in items if c.accelerator_id == accelerator_id]
    if precision:
        items = [c for c in items if c.precision == precision]
    return items
