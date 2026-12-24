"""Cross-accelerator LLM serving benchmark and analytical modeling toolkit."""

from llm_bench.compatibility import (
    PRECISIONS,
    CompatibilityCell,
    get_compatibility_matrix,
    lookup_compatibility,
)
from llm_bench.memory_model import FeasibilityResult, estimate_feasibility, max_feasible_batch_size
from llm_bench.roofline import (
    DisaggregationEstimate,
    RooflineEstimate,
    estimate_disaggregated_vs_aggregated,
    estimate_roofline,
)
from llm_bench.specs import (
    AcceleratorSpec,
    ModelSpec,
    exact_qwen2_param_count,
    load_accelerators,
    load_benchmark_suites,
    load_models,
)

__all__ = [
    "AcceleratorSpec",
    "CompatibilityCell",
    "DisaggregationEstimate",
    "FeasibilityResult",
    "ModelSpec",
    "PRECISIONS",
    "RooflineEstimate",
    "estimate_disaggregated_vs_aggregated",
    "estimate_feasibility",
    "estimate_roofline",
    "exact_qwen2_param_count",
    "get_compatibility_matrix",
    "load_accelerators",
    "load_benchmark_suites",
    "load_models",
    "lookup_compatibility",
    "max_feasible_batch_size",
]
