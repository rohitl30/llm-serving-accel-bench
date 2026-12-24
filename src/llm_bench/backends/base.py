"""Abstract backend interface shared across HTTP engines, HF local, and CPU microbench."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field

from llm_bench.schemas import BenchmarkMode, PerRequestMetric
from llm_bench.workloads import BenchmarkPrompt


class BackendRunOutput(BaseModel):
    """Raw output from executing a workload batch on a serving backend."""

    requests: list[PerRequestMetric]
    total_wall_time_s: float
    peak_memory_gb: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class ServingBackend(ABC):
    """Unified backend interface so local CPU, vLLM, SGLang, vLLM-TPU, and ROCm share one runner."""

    backend_name: str

    @abstractmethod
    def run_workload(
        self,
        prompts: list[BenchmarkPrompt],
        mode: BenchmarkMode,
        prefix_cache_enabled: bool,
        target_qps: float | None = None,
    ) -> BackendRunOutput:
        """Execute a deterministic prompt workload and return per-request timing telemetry."""
