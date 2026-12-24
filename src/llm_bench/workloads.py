"""Deterministic synthetic workload generator for cross-accelerator apples-to-apples prompts."""

from __future__ import annotations

import hashlib

from pydantic import BaseModel

from llm_bench.schemas import BenchmarkMode


class BenchmarkPrompt(BaseModel):
    """Single deterministic prompt item with explicit shared prefix metadata."""

    request_id: str
    mode: BenchmarkMode
    prompt_text: str
    prompt_tokens: int
    shared_prefix_tokens: int
    unique_suffix_tokens: int
    prefix_hash: str
    max_new_tokens: int


_VOCAB_FRAGMENTS = (
    "system",
    "policy",
    "latency",
    "throughput",
    "context",
    "cache",
    "router",
    "kvblock",
    "batch",
    "kernel",
    "prefill",
    "decode",
    "quant",
    "tensor",
    "shard",
    "stream",
    "token",
    "metric",
    "queue",
    "window",
)


def _deterministic_token_words(count: int, seed: int) -> list[str]:
    """Generate `count` whitespace-delimited synthetic words reproducibly without external tokenizers."""
    n = len(_VOCAB_FRAGMENTS)
    return [_VOCAB_FRAGMENTS[(seed * 31 + idx * 17) % n] for idx in range(count)]


def generate_workload(
    mode: BenchmarkMode,
    context_len: int,
    output_len: int,
    num_requests: int = 8,
    shared_prefix_ratio: float = 0.75,
    prefix_cache_enabled: bool = True,
    seed: int = 42,
) -> list[BenchmarkPrompt]:
    """Build deterministic benchmark prompts with configurable shared prefix length.

    When `prefix_cache_enabled=True`, all requests share the same prefix block of size
    `int(context_len * shared_prefix_ratio)`. When `False`, each request gets a unique
    prefix salted by request index so prefix caching cannot reuse KV entries.
    """
    if context_len <= 0 or num_requests <= 0:
        raise ValueError("context_len and num_requests must be positive.")
    if not (0.0 <= shared_prefix_ratio <= 0.95):
        raise ValueError("shared_prefix_ratio must be in [0.0, 0.95].")

    if mode == "prefill_only":
        eff_prompt_len = context_len
        eff_out_len = 1
    elif mode == "decode_only":
        eff_prompt_len = min(context_len, 64)
        eff_out_len = max(output_len, 16)
    else:
        eff_prompt_len = context_len
        eff_out_len = max(output_len, 1)

    shared_len = int(eff_prompt_len * shared_prefix_ratio) if prefix_cache_enabled else 0
    unique_len = eff_prompt_len - shared_len

    # Build canonical shared prefix once (so all requests carry byte-identical prefix).
    shared_words = _deterministic_token_words(shared_len, seed=seed) if shared_len > 0 else []
    shared_text = " ".join(shared_words)
    shared_hash = hashlib.sha256(shared_text.encode("utf-8")).hexdigest()[:16]

    prompts: list[BenchmarkPrompt] = []
    for req_idx in range(num_requests):
        if prefix_cache_enabled:
            suffix_words = _deterministic_token_words(unique_len, seed=seed + 1000 + req_idx)
            prompt_text = f"{shared_text} {' '.join(suffix_words)}".strip()
            prefix_hash = shared_hash
        else:
            unique_words = _deterministic_token_words(eff_prompt_len, seed=seed + 5000 + req_idx)
            prompt_text = " ".join(unique_words)
            prefix_hash = hashlib.sha256(
                f"unique-{req_idx}-{prompt_text[:64]}".encode()
            ).hexdigest()[:16]

        prompts.append(
            BenchmarkPrompt(
                request_id=f"{mode}-ctx{eff_prompt_len}-out{eff_out_len}-r{req_idx:03d}",
                mode=mode,
                prompt_text=prompt_text,
                prompt_tokens=eff_prompt_len,
                shared_prefix_tokens=shared_len,
                unique_suffix_tokens=unique_len,
                prefix_hash=prefix_hash,
                max_new_tokens=eff_out_len,
            )
        )
    return prompts
