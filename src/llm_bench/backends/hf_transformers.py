"""Optional local Hugging Face Transformers token-streaming backend (CPU / CUDA / ROCm)."""

from __future__ import annotations

import threading
import time
from typing import Any

from llm_bench.backends.base import BackendRunOutput, ServingBackend
from llm_bench.schemas import BenchmarkMode, PerRequestMetric
from llm_bench.workloads import BenchmarkPrompt


class HFTransformersBackend(ServingBackend):
    """Token-streaming backend wrapping `transformers.AutoModelForCausalLM`.

    Requires optional dependencies: `pip install -e ".[hf]"` (and `bitsandbytes` for CUDA INT8/NF4).
    """

    backend_name = "hf_transformers"

    def __init__(
        self,
        model_repo: str,
        precision: str = "bf16",
        device_map: str = "auto",
    ) -> None:
        self.model_repo = model_repo
        self.precision = precision
        self.device_map = device_map
        self._model: Any = None
        self._tokenizer: Any = None

    def _lazy_load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "HFTransformersBackend requires optional packages. Install with: pip install -e '.[hf]'"
            ) from exc

        kwargs: dict[str, Any] = {"device_map": self.device_map}
        if self.precision == "fp16":
            kwargs["torch_dtype"] = torch.float16
        elif self.precision == "bf16":
            kwargs["torch_dtype"] = torch.bfloat16
        elif self.precision == "fp32":
            kwargs["torch_dtype"] = torch.float32
        elif self.precision in {"int8_bnb", "int4_nf4_bnb"}:
            from transformers import BitsAndBytesConfig

            if self.precision == "int8_bnb":
                kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            else:
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.float16,
                )
        else:
            raise ValueError(f"Unsupported HFTransformersBackend precision: {self.precision!r}")

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_repo)
        self._model = AutoModelForCausalLM.from_pretrained(self.model_repo, **kwargs)
        self._model.eval()

    def run_workload(
        self,
        prompts: list[BenchmarkPrompt],
        mode: BenchmarkMode,
        prefix_cache_enabled: bool,
        target_qps: float | None = None,
    ) -> BackendRunOutput:
        import torch
        from transformers import TextIteratorStreamer

        self._lazy_load()
        t0 = time.perf_counter()
        metrics: list[PerRequestMetric] = []

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        for prompt in prompts:
            inputs = self._tokenizer(prompt.prompt_text, return_tensors="pt")
            inputs = {k: v.to(self._model.device) for k, v in inputs.items()}
            streamer = TextIteratorStreamer(
                self._tokenizer, skip_prompt=True, skip_special_tokens=True
            )
            gen_kwargs = {
                **inputs,
                "max_new_tokens": prompt.max_new_tokens,
                "do_sample": False,
                "streamer": streamer,
                "use_cache": True,
            }

            t_start = time.perf_counter()
            thread = threading.Thread(target=self._model.generate, kwargs=gen_kwargs)
            thread.start()

            token_times: list[float] = []
            for _chunk in streamer:
                token_times.append(time.perf_counter())
            thread.join()
            t_end = time.perf_counter()

            ttft_ms = (
                ((token_times[0] - t_start) * 1000.0)
                if token_times
                else (t_end - t_start) * 1000.0
            )
            itls = [
                (token_times[i] - token_times[i - 1]) * 1000.0
                for i in range(1, len(token_times))
            ]
            metrics.append(
                PerRequestMetric(
                    request_id=prompt.request_id,
                    mode=mode,
                    prompt_tokens=int(inputs["input_ids"].shape[1]),
                    shared_prefix_tokens=prompt.shared_prefix_tokens if prefix_cache_enabled else 0,
                    output_tokens=len(token_times),
                    ttft_ms=round(ttft_ms, 3),
                    itl_samples_ms=[round(x, 3) for x in itls],
                    tpot_ms=round(sum(itls) / len(itls), 3) if itls else 0.0,
                    e2e_latency_ms=round((t_end - t_start) * 1000.0, 3),
                    prefix_cache_hit=False,
                    prefix_cache_hit_tokens=0,
                    success=True,
                )
            )

        peak_gb = (
            torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
        )
        return BackendRunOutput(
            requests=metrics,
            total_wall_time_s=time.perf_counter() - t0,
            peak_memory_gb=round(peak_gb, 4),
            metadata={"model_repo": self.model_repo, "precision": self.precision},
        )
