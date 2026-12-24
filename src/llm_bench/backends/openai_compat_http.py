"""OpenAI-compatible SSE streaming client for vLLM, SGLang, TGI, vLLM-TPU, llama.cpp, and Ollama."""

from __future__ import annotations

import concurrent.futures
import json
import time
from typing import Any

import httpx

from llm_bench.backends.base import BackendRunOutput, ServingBackend
from llm_bench.schemas import BenchmarkMode, PerRequestMetric
from llm_bench.workloads import BenchmarkPrompt


def parse_sse_delta_line(line: str) -> tuple[str | None, bool]:
    """Parse one SSE `data: ...` line from an OpenAI-compatible streaming response.

    Returns `(delta_text, is_done)`. Non-data lines return `(None, False)`.
    """
    stripped = line.strip()
    if not stripped or not stripped.startswith("data:"):
        return None, False
    payload = stripped[5:].strip()
    if payload == "[DONE]":
        return None, True
    try:
        obj = json.loads(payload)
    except json.JSONDecodeError:
        return None, False

    choices = obj.get("choices") or []
    if not choices:
        return None, False
    choice = choices[0]
    # Supports both /v1/chat/completions (`delta.content`) and /v1/completions (`text`).
    text = choice.get("text")
    if text is None:
        delta = choice.get("delta") or {}
        text = delta.get("content")
    if isinstance(text, str) and text:
        return text, False
    return None, False


class OpenAICompatHTTPBackend(ServingBackend):
    """Streaming SSE benchmark client capturing exact client-side TTFT and per-token ITL."""

    backend_name = "openai_compat_http"

    def __init__(
        self,
        base_url: str,
        model_name: str,
        api_key: str = "EMPTY",
        timeout_s: float = 120.0,
        max_concurrency: int = 8,
        use_chat_endpoint: bool = False,
        prefill_base_url: str | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.prefill_base_url = prefill_base_url.rstrip("/") if prefill_base_url else None
        self.model_name = model_name
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.max_concurrency = max(1, max_concurrency)
        self.use_chat_endpoint = use_chat_endpoint

    def _build_request(
        self, prompt: BenchmarkPrompt, max_tokens: int
    ) -> tuple[str, dict[str, Any]]:
        if self.use_chat_endpoint:
            path = "/v1/chat/completions"
            body: dict[str, Any] = {
                "model": self.model_name,
                "messages": [{"role": "user", "content": prompt.prompt_text}],
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": True,
            }
        else:
            path = "/v1/completions"
            body = {
                "model": self.model_name,
                "prompt": prompt.prompt_text,
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": True,
            }
        return path, body

    def _stream_single(
        self,
        client: httpx.Client,
        url_root: str,
        prompt: BenchmarkPrompt,
        max_tokens: int,
    ) -> tuple[float, list[float], int, float, str | None]:
        path, body = self._build_request(prompt, max_tokens)
        headers = {"Authorization": f"Bearer {self.api_key}"}

        t_start = time.perf_counter()
        t_first: float | None = None
        token_times: list[float] = []
        chunks_received = 0
        error: str | None = None

        try:
            with client.stream("POST", f"{url_root}{path}", json=body, headers=headers) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    text, is_done = parse_sse_delta_line(line)
                    if is_done:
                        break
                    if text is not None:
                        now = time.perf_counter()
                        if t_first is None:
                            t_first = now
                        token_times.append(now)
                        chunks_received += 1
        except Exception as exc:  # pragma: no cover - network failure path
            error = f"{type(exc).__name__}: {exc}"

        t_end = time.perf_counter()
        e2e_ms = (t_end - t_start) * 1000.0
        ttft_ms = ((t_first - t_start) * 1000.0) if t_first is not None else e2e_ms
        itls = [(token_times[i] - token_times[i - 1]) * 1000.0 for i in range(1, len(token_times))]
        return ttft_ms, itls, max(chunks_received, 0), e2e_ms, error

    def _execute_one(
        self,
        prompt: BenchmarkPrompt,
        mode: BenchmarkMode,
        prefix_cache_enabled: bool,
    ) -> PerRequestMetric:
        kv_transfer_ms = 0.0
        with httpx.Client(timeout=self.timeout_s) as client:
            if mode == "disaggregated" and self.prefill_base_url:
                # Two-pool P/D hook: trigger prefill on prefill endpoint (max_tokens=1), then decode on decode endpoint.
                p_ttft, _, _, p_e2e, p_err = self._stream_single(
                    client, self.prefill_base_url, prompt, max_tokens=1
                )
                if p_err is not None:
                    return PerRequestMetric(
                        request_id=prompt.request_id,
                        mode=mode,
                        prompt_tokens=prompt.prompt_tokens,
                        shared_prefix_tokens=prompt.shared_prefix_tokens,
                        output_tokens=0,
                        ttft_ms=p_ttft,
                        tpot_ms=0.0,
                        e2e_latency_ms=p_e2e,
                        success=False,
                        error=f"prefill_pool: {p_err}",
                    )
                t_xfer_start = time.perf_counter()
                d_ttft, itls, n_tok, d_e2e, d_err = self._stream_single(
                    client, self.base_url, prompt, max_tokens=prompt.max_new_tokens
                )
                kv_transfer_ms = max(
                    0.0, d_ttft
                )  # Client-observed handoff until first decode token
                _ = t_xfer_start
                ttft_ms = p_e2e + d_ttft
                e2e_ms = p_e2e + d_e2e
                err = d_err
            else:
                ttft_ms, itls, n_tok, e2e_ms, err = self._stream_single(
                    client, self.base_url, prompt, max_tokens=prompt.max_new_tokens
                )

        tpot_ms = (sum(itls) / len(itls)) if itls else 0.0
        return PerRequestMetric(
            request_id=prompt.request_id,
            mode=mode,
            prompt_tokens=prompt.prompt_tokens,
            shared_prefix_tokens=prompt.shared_prefix_tokens,
            output_tokens=n_tok,
            ttft_ms=round(ttft_ms, 3),
            itl_samples_ms=[round(x, 3) for x in itls],
            tpot_ms=round(tpot_ms, 3),
            e2e_latency_ms=round(e2e_ms, 3),
            prefix_cache_hit=prefix_cache_enabled and prompt.shared_prefix_tokens > 0,
            prefix_cache_hit_tokens=prompt.shared_prefix_tokens if prefix_cache_enabled else 0,
            kv_transfer_ms=round(kv_transfer_ms, 3),
            success=err is None,
            error=err,
        )

    def run_workload(
        self,
        prompts: list[BenchmarkPrompt],
        mode: BenchmarkMode,
        prefix_cache_enabled: bool,
        target_qps: float | None = None,
    ) -> BackendRunOutput:
        t0 = time.perf_counter()
        results: list[PerRequestMetric] = []
        interval_s = (1.0 / target_qps) if (target_qps and target_qps > 0) else 0.0

        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_concurrency) as pool:
            futures: list[concurrent.futures.Future[PerRequestMetric]] = []
            for idx, prompt in enumerate(prompts):
                if interval_s > 0 and idx > 0:
                    target_t = t0 + idx * interval_s
                    sleep_s = target_t - time.perf_counter()
                    if sleep_s > 0:
                        time.sleep(sleep_s)
                futures.append(pool.submit(self._execute_one, prompt, mode, prefix_cache_enabled))
            for fut in futures:
                results.append(fut.result())

        wall_s = time.perf_counter() - t0
        return BackendRunOutput(
            requests=results,
            total_wall_time_s=wall_s,
            peak_memory_gb=0.0,
            metadata={
                "base_url": self.base_url,
                "prefill_base_url": self.prefill_base_url,
                "model_name": self.model_name,
                "max_concurrency": self.max_concurrency,
                "note": "peak_memory_gb=0.0 when measured client-side; record nvidia-smi/tpu-info externally.",
            },
        )
