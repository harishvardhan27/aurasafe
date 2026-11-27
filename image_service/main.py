"""Image analysis service (internal). Returns explicit-content confidence for images.

Endpoints
  POST /analyze/image   one image (multipart "file")
  POST /analyze/batch   up to MAX_BATCH images (multipart "files"), one forward pass
  GET  /health
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

from common.observability import RequestIdMiddleware, setup_logging

from .model_loader import ImageClassifier, InvalidImageError

logger = setup_logging("image-service")

MAX_IMAGE_BYTES = int(os.getenv("MAX_IMAGE_BYTES", str(10 * 1024 * 1024)))
MAX_BATCH = int(os.getenv("MAX_BATCH", "16"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not hasattr(app.state, "classifier"):  # tests may inject a fake classifier
        app.state.classifier = ImageClassifier()
    yield


app = FastAPI(title="AuraSafe Image Service", version="3.0.0", lifespan=lifespan)
app.add_middleware(RequestIdMiddleware)


async def _read_limited(file: UploadFile) -> bytes:
    data = await file.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, f"Image exceeds {MAX_IMAGE_BYTES} bytes")
    if not data:
        raise HTTPException(400, "Empty file")
    return data


async def _classify(blobs: list[bytes]) -> list[dict]:
    classifier = app.state.classifier
    if not classifier.model_loaded:
        raise HTTPException(503, "Image model not loaded")
    try:
        return await run_in_threadpool(classifier.predict_bytes, blobs)
    except InvalidImageError as e:
        raise HTTPException(400, str(e)) from e
    except Exception:
        logger.exception("Image inference failed")
        raise HTTPException(500, "Inference failed") from None


@app.post("/analyze/image")
async def analyze_image(file: UploadFile = File(...)):
    data = await _read_limited(file)
    return (await _classify([data]))[0]


@app.post("/analyze/batch")
async def analyze_batch(files: list[UploadFile] = File(...)):
    if len(files) > MAX_BATCH:
        raise HTTPException(413, f"At most {MAX_BATCH} images per batch")
    blobs = [await _read_limited(f) for f in files]
    return {"results": await _classify(blobs)}


@app.get("/health")
def health():
    c = app.state.classifier
    return {"status": "ok" if c.model_loaded else "degraded", "model_loaded": c.model_loaded,
            "model_version": c.model_version}
