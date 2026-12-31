"""Single-generator inference service. Only supplied fields affect sampling."""

import logging
import math
from contextlib import asynccontextmanager
from typing import List, Optional

import torch
from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from plugins.quantum_code_generator import QuantumCodeGeneratorPlugin


DEFAULT_CONFIG = {
    "model_name": "microsoft/CodeGPT-small-py",
    "quantum_coherence_weight": 0.2,
    "max_length": 64,
    "temperature": 0.8,
    "top_p": 0.95
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.generator = None
    try:
        generator = QuantumCodeGeneratorPlugin()
        await run_in_threadpool(generator.initialize, DEFAULT_CONFIG)
        app.state.generator = generator
    except Exception as exc:
        # Leave readiness available without exposing model paths to clients.
        logging.error("Generator startup failed (%s)", type(exc).__name__)
    try:
        yield
    finally:
        app.state.generator = None


app = FastAPI(
    title="Code Generation",
    description="One causal language model with optional field-based sampling.",
    version="0.2.0",
    lifespan=lifespan,
)


class CodeGenRequest(BaseModel):
    code_prompt: str
    use_quantum: bool = True
    quantum_field: Optional[List[float]] = Field(
        default=None,
        description="Optional numeric feature vector. No vector means baseline decoding.",
    )


class CodeGenResponse(BaseModel):
    final_code: str
    quantum_coherence: float = Field(description="Mean absolute field value, zero if disabled.")
    adjusted_temperature: float
    adjusted_top_p: float
    field_applied: bool


def _generator() -> QuantumCodeGeneratorPlugin:
    generator = getattr(app.state, "generator", None)
    if generator is None:
        raise HTTPException(status_code=503, detail="Generator unavailable")
    return generator


@app.get("/ready")
async def readiness():
    _generator()
    return {"ready": True}


@app.post("/generate_code", response_model=CodeGenResponse)
async def generate_code(request: CodeGenRequest):
    if not request.code_prompt.strip():
        raise HTTPException(status_code=422, detail="A nonblank code prompt is required")
    generator = _generator()
    values = request.quantum_field if request.use_quantum else None
    field = None
    if values is not None:
        if not 1 <= len(values) <= 4096 or not all(math.isfinite(v) for v in values):
            raise HTTPException(status_code=422, detail="Supply 1 to 4096 finite features")
        field = torch.tensor(values, dtype=torch.float64)
    state = {"code_prompt": request.code_prompt, "quantum_field": field}
    try:
        updated = await run_in_threadpool(generator.process_state, state)
        result = updated["quantum_code_generation"]
        if "error" in result or not result["final_code"].strip():
            raise ValueError("Missing completion")
        return CodeGenResponse(**result, field_applied=field is not None)
    except Exception as exc:
        logging.error("Generator request failed (%s)", type(exc).__name__)
        raise HTTPException(status_code=500, detail="Code generation failed") from exc
