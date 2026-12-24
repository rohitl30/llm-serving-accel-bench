"""Model, accelerator, and benchmark suite specification registry."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

GIB = 1024**3


def find_configs_dir(configs_dir: Path | None = None) -> Path:
    """Locate the repository `configs/` directory reliably from package or repo root."""
    if configs_dir is not None:
        return Path(configs_dir)
    candidates = [
        Path.cwd() / "configs",
        Path(__file__).resolve().parents[2] / "configs",
    ]
    for path in candidates:
        if path.is_dir():
            return path
    raise FileNotFoundError(
        "Could not locate configs/ directory. Pass configs_dir explicitly or run from repo root."
    )


class ModelSpec(BaseModel):
    """Exact transformer architecture parameters for HBM, KV-cache, and FLOPs math."""

    model_id: str
    display_name: str
    hf_repo: str
    role: str
    license: str
    gated: bool = False
    params_billions: float = Field(gt=0)
    num_hidden_layers: int = Field(gt=0)
    hidden_size: int = Field(gt=0)
    intermediate_size: int = Field(gt=0)
    num_attention_heads: int = Field(gt=0)
    num_key_value_heads: int = Field(gt=0)
    head_dim: int = Field(gt=0)
    vocab_size: int = Field(gt=0)
    max_position_embeddings: int = Field(gt=0)
    tie_word_embeddings: bool = True
    default_dtype: str = "bf16"
    source: str
    notes: str = ""

    @property
    def gqa_ratio(self) -> float:
        return self.num_attention_heads / self.num_key_value_heads

    @property
    def params_count(self) -> int:
        return exact_qwen2_param_count(self)

    def kv_bytes_per_token(self, kv_dtype_bytes: float = 2.0) -> float:
        """Exact GQA KV-cache bytes per token per sequence across all layers: 2 * L * n_kv * d_head * bytes."""
        return (
            2.0
            * self.num_hidden_layers
            * self.num_key_value_heads
            * self.head_dim
            * kv_dtype_bytes
        )


class AcceleratorSpec(BaseModel):
    """Published dense hardware specifications for analytical roofline and feasibility modeling."""

    accelerator_id: str
    display_name: str
    vendor: str
    architecture: str
    memory_gb: float = Field(gt=0)
    memory_type: str
    memory_bw_gb_s: float = Field(gt=0)
    fp32_tflops: float | None = None
    fp16_tflops: float | None = None
    bf16_tflops: float | None = None
    fp8_tflops: float | None = None
    int8_tops: float | None = None
    interconnect_name: str
    interconnect_bw_gb_s: float = Field(gt=0)
    default_mfu: float = Field(gt=0, le=1.0)
    default_bw_efficiency: float = Field(gt=0, le=1.0)
    device_count_note: str = ""
    source: str = ""

    def peak_compute_tflops(self, precision: str) -> tuple[float, str]:
        """Return (peak_tflops_or_tops, compute_path_label) for a requested precision."""
        p = precision.lower()
        if p == "fp32":
            if self.fp32_tflops is not None:
                return self.fp32_tflops, "fp32"
            if self.bf16_tflops is not None:
                return self.bf16_tflops * 0.5, "bf16_emulated_fp32"
        if p in {"fp16", "int4_awq", "int4_gptq", "int4_nf4_bnb", "gguf_q4_k_m"}:
            # Weight-only quantized decode/prefill executes matmuls in FP16/BF16 Tensor Cores (or FP32 CPU).
            if self.fp16_tflops is not None:
                return self.fp16_tflops, "fp16_dequant_matmul"
            if self.bf16_tflops is not None:
                return self.bf16_tflops, "bf16_dequant_matmul"
            if self.fp32_tflops is not None:
                return self.fp32_tflops, "fp32_dequant_matmul"
        if p == "bf16":
            if self.bf16_tflops is not None:
                return self.bf16_tflops, "bf16"
            if self.fp16_tflops is not None:
                return self.fp16_tflops, "fp16_fallback"
            if self.fp32_tflops is not None:
                return self.fp32_tflops, "fp32_fallback"
        if p == "fp8_e4m3":
            if self.fp8_tflops is not None:
                return self.fp8_tflops, "fp8"
            if self.bf16_tflops is not None:
                return self.bf16_tflops, "bf16_fallback"
            if self.fp16_tflops is not None:
                return self.fp16_tflops, "fp16_fallback"
        if p in {"int8_smoothquant_w8a8", "int8_bnb"}:
            if p == "int8_smoothquant_w8a8" and self.int8_tops is not None:
                return self.int8_tops, "int8_w8a8"
            if self.fp16_tflops is not None:
                return self.fp16_tflops, "fp16_mixed_int8"
            if self.bf16_tflops is not None:
                return self.bf16_tflops, "bf16_mixed_int8"
            if self.int8_tops is not None:
                return self.int8_tops, "int8"
        return (self.fp32_tflops or 1.0), "fp32_fallback"


def exact_qwen2_param_count(model: ModelSpec) -> int:
    """Compute exact parameter count for a Qwen2ForCausalLM architecture (with QKV biases, SwiGLU MLP, RMSNorm)."""
    h = model.hidden_size
    i = model.intermediate_size
    q_dim = model.num_attention_heads * model.head_dim
    kv_dim = model.num_key_value_heads * model.head_dim

    embed = model.vocab_size * h
    q_proj = h * q_dim + q_dim  # weight + bias
    k_proj = h * kv_dim + kv_dim
    v_proj = h * kv_dim + kv_dim
    o_proj = q_dim * h  # no bias
    mlp = 3 * h * i  # gate_proj, up_proj, down_proj (no bias)
    norms_per_layer = 2 * h
    per_layer = q_proj + k_proj + v_proj + o_proj + mlp + norms_per_layer

    final_norm = h
    lm_head = 0 if model.tie_word_embeddings else model.vocab_size * h
    return embed + model.num_hidden_layers * per_layer + final_norm + lm_head


def load_models(configs_dir: Path | None = None) -> dict[str, ModelSpec]:
    """Load model registry from configs/models.yaml."""
    cfg_path = find_configs_dir(configs_dir) / "models.yaml"
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    return {
        model_id: ModelSpec(model_id=model_id, **data) for model_id, data in raw["models"].items()
    }


def load_accelerators(configs_dir: Path | None = None) -> dict[str, AcceleratorSpec]:
    """Load accelerator registry from configs/accelerators.yaml."""
    cfg_path = find_configs_dir(configs_dir) / "accelerators.yaml"
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    return {
        accel_id: AcceleratorSpec(accelerator_id=accel_id, **data)
        for accel_id, data in raw["accelerators"].items()
    }


def load_benchmark_suites(configs_dir: Path | None = None) -> dict[str, Any]:
    """Load benchmark suites, context grids, SLOs, and overhead assumptions."""
    cfg_path = find_configs_dir(configs_dir) / "benchmark_suites.yaml"
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
