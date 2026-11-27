"""Text analysis service (internal)."""
from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from common.observability import RequestIdMiddleware, setup_logging

from .classifier import TextClassifier

logger = setup_logging("text-service")
MAX_TEXT_CHARS = int(os.getenv("MAX_TEXT_CHARS", "10000"))


class TextRequest(BaseModel):
    text: str = Field(..., max_length=MAX_TEXT_CHARS)


class TextBatchRequest(BaseModel):
    texts: list[str] = Field(..., max_length=64)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not hasattr(app.state, "classifier"):
        app.state.classifier = TextClassifier()
    yield


app = FastAPI(title="AuraSafe Text Service", version="3.0.0", lifespan=lifespan)
app.add_middleware(RequestIdMiddleware)


@app.post("/analyze/text")
async def analyze_text(request: TextRequest):
    try:
        return await run_in_threadpool(app.state.classifier.analyze_text, request.text)
    except Exception:
        logger.exception("Text inference failed")
        raise HTTPException(500, "Inference failed") from None


@app.post("/analyze/batch")
async def analyze_batch(request: TextBatchRequest):
    if any(len(t) > MAX_TEXT_CHARS for t in request.texts):
        raise HTTPException(413, f"Each text must be at most {MAX_TEXT_CHARS} characters")
    try:
        return {"results": await run_in_threadpool(app.state.classifier.analyze_batch, request.texts)}
    except Exception:
        logger.exception("Text inference failed")
        raise HTTPException(500, "Inference failed") from None


@app.get("/health")
def health():
    c = app.state.classifier
    return {"status": "ok", "model_loaded": c.model_loaded, "model_version": c.model_version}
