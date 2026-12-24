"""FastAPI service exposing HBM feasibility, compatibility matrix, roofline, and benchmark runs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from llm_bench.compare_runs import load_run_records, records_to_dataframe
from llm_bench.compatibility import get_compatibility_matrix
from llm_bench.memory_model import estimate_feasibility, max_feasible_batch_size
from llm_bench.roofline import estimate_disaggregated_vs_aggregated, estimate_roofline
from llm_bench.specs import load_accelerators, load_models

app = FastAPI(
    title="LLM Serving & Accelerator Benchmark API",
    version="0.1.0",
    description=(
        "Exposes exact GQA HBM/VRAM feasibility math, Accelerator x Precision compatibility, "
        "analytical roofline estimates (explicitly labeled `analytical_estimate`), and measured JSONL runs."
    ),
)

_RUNS_DIR = Path("results/runs")


class FeasibilityRequest(BaseModel):
    model_id: str = "qwen2.5-3b-instruct"
    accelerator_id: str = "nvidia_t4_16gb"
    precision: str = "fp16"
    context_len: int = Field(default=8192, gt=0, le=131072)
    batch_size: int = Field(default=1, gt=0, le=256)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "llm-serving-accel-bench",
        "version": app.version,
        "models_loaded": len(load_models()),
        "accelerators_loaded": len(load_accelerators()),
    }


@app.post("/feasibility")
def check_feasibility(req: FeasibilityRequest) -> dict[str, Any]:
    models = load_models()
    accels = load_accelerators()
    if req.model_id not in models:
        raise HTTPException(status_code=404, detail=f"Unknown model_id: {req.model_id}")
    if req.accelerator_id not in accels:
        raise HTTPException(status_code=404, detail=f"Unknown accelerator_id: {req.accelerator_id}")
    try:
        feas = estimate_feasibility(
            model=models[req.model_id],
            accelerator=accels[req.accelerator_id],
            precision=req.precision,
            context_len=req.context_len,
            batch_size=req.batch_size,
        )
        safe_max_bs = max_feasible_batch_size(
            model=models[req.model_id],
            accelerator=accels[req.accelerator_id],
            precision=req.precision,
            context_len=req.context_len,
        )
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        **feas.model_dump(),
        "safe_max_batch_size": safe_max_bs,
    }


@app.get("/compatibility")
def list_compatibility(
    accelerator_id: str | None = Query(default=None),
    precision: str | None = Query(default=None),
) -> dict[str, Any]:
    cells = get_compatibility_matrix(accelerator_id=accelerator_id, precision=precision)
    return {
        "count": len(cells),
        "cells": [c.model_dump() for c in cells],
    }


@app.get("/roofline")
def get_roofline(
    model_id: str = Query(default="qwen2.5-3b-instruct"),
    precision: str = Query(default="bf16"),
    prompt_len: int = Query(default=4096, gt=0),
    output_len: int = Query(default=256, gt=0),
    batch_size: int = Query(default=1, gt=0),
) -> dict[str, Any]:
    models = load_models()
    accels = load_accelerators()
    if model_id not in models:
        raise HTTPException(status_code=404, detail=f"Unknown model_id: {model_id}")
    model = models[model_id]
    items = []
    disagg = []
    for accel in accels.values():
        if accel.accelerator_id == "local_cpu":
            continue
        est = estimate_roofline(
            model=model,
            accelerator=accel,
            precision=precision,
            prompt_len=prompt_len,
            output_len=output_len,
            batch_size=batch_size,
        )
        items.append(est.model_dump())
        disagg.append(
            estimate_disaggregated_vs_aggregated(
                model=model,
                accelerator=accel,
                precision=precision,
                prompt_len=prompt_len,
                output_len=output_len,
                decode_batch_size=max(batch_size, 4),
            ).model_dump()
        )
    return {
        "data_source": "analytical_estimate",
        "model_id": model_id,
        "precision": precision,
        "roofline": items,
        "disaggregated_vs_aggregated": disagg,
    }


@app.get("/runs")
def list_runs(
    data_source: str | None = Query(default=None, pattern="^(measured|analytical_estimate)$"),
) -> dict[str, Any]:
    records = load_run_records(_RUNS_DIR)
    if data_source:
        records = [r for r in records if r.data_source == data_source]
    df = records_to_dataframe(records)
    return {
        "count": len(records),
        "runs": df.to_dict(orient="records") if not df.empty else [],
    }
