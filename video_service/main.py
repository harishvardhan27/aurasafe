"""Video analysis service (internal).

WebSocket /ws/analyze-video protocol
  client -> {"threshold": 0.7}            (text, first message)
  client -> <binary chunks>...
  client -> {"event": "eof"}              (text, upload finished)
  server -> {"event": "frame",   "sample": n, "confidence": c}   per sampled frame
  server -> {"event": "blocked", "sample": n, "confidence": c}   then a final summary, then close
  server -> {"event": "complete"|"blocked"|"error", ...summary}  then close

HTTP POST /analyze/video  (multipart "file", form "threshold") scans a complete file.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect

from common.observability import (
    REQUEST_ID_HEADER,
    RequestIdMiddleware,
    new_request_id,
    request_id_var,
    setup_logging,
)

from .stream_processor import FFMPEG, VideoScanner, scan_file

logger = setup_logging("video-service")

IMAGE_SERVICE_URL = os.getenv("IMAGE_SERVICE_URL", "http://localhost:8001")
MAX_VIDEO_BYTES = int(os.getenv("MAX_VIDEO_BYTES", str(200 * 1024 * 1024)))


def make_analyzer(client: httpx.AsyncClient, request_id: str):
    async def analyze(jpegs: list[bytes]) -> list[float]:
        files = [("files", (f"frame{i}.jpg", data, "image/jpeg")) for i, data in enumerate(jpegs)]
        resp = await client.post(f"{IMAGE_SERVICE_URL}/analyze/batch", files=files,
                                 headers={REQUEST_ID_HEADER: request_id})
        resp.raise_for_status()
        return [r["confidence"] for r in resp.json()["results"]]
    return analyze


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not hasattr(app.state, "http"):
        app.state.http = httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=5.0))
    if not hasattr(app.state, "analyzer_factory"):
        app.state.analyzer_factory = lambda rid: make_analyzer(app.state.http, rid)
    yield
    await app.state.http.aclose()


app = FastAPI(title="AuraSafe Video Service", version="3.0.0", lifespan=lifespan)
app.add_middleware(RequestIdMiddleware)


def _threshold(value) -> float:
    t = float(value)
    if not 0.0 < t <= 1.0:
        raise ValueError("threshold must be in (0, 1]")
    return t


@app.websocket("/ws/analyze-video")
async def analyze_video_stream(websocket: WebSocket):
    await websocket.accept()
    request_id = websocket.headers.get(REQUEST_ID_HEADER) or new_request_id()
    try:
        threshold = _threshold(json.loads(await websocket.receive_text())["threshold"])
    except Exception:
        await websocket.close(code=1008, reason="First message must be {\"threshold\": float}")
        return

    async def report(msg: dict):
        try:
            await websocket.send_json(msg)
        except Exception:  # noqa: BLE001 - peer gone
            pass

    scanner = VideoScanner(app.state.analyzer_factory(request_id), threshold, report)
    await scanner.start()
    summary = None
    try:
        while not scanner.done:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                logger.info("Upstream disconnected before EOF; aborting scan")
                return
            if message.get("bytes") is not None:
                if scanner.bytes_received + len(message["bytes"]) > MAX_VIDEO_BYTES:
                    await report({"event": "error", "message": f"Video exceeds {MAX_VIDEO_BYTES} bytes"})
                    await websocket.close(code=1009)
                    return
                await scanner.feed(message["bytes"])
            elif message.get("text") is not None and json.loads(message["text"]).get("event") == "eof":
                break
        summary = await scanner.finish()
        await report(summary)
        await websocket.close(code=1000)
    except WebSocketDisconnect:
        pass
    finally:
        scanner.close()
        logger.info("Video stream scan finished", extra={"extra_fields": {
            "summary": summary, "bytes": scanner.bytes_received}})


@app.post("/analyze/video")
async def analyze_video_file(file: UploadFile = File(...), threshold: float = Form(0.7)):
    try:
        threshold = _threshold(threshold)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    fd, path = tempfile.mkstemp(suffix=".video")
    try:
        size = 0
        with os.fdopen(fd, "wb") as out:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_VIDEO_BYTES:
                    raise HTTPException(413, f"Video exceeds {MAX_VIDEO_BYTES} bytes")
                out.write(chunk)
        summary = await scan_file(path, app.state.analyzer_factory(request_id_var.get()), threshold)
    finally:
        os.remove(path)
    if summary["event"] == "error":
        status = 502 if "analysis failed" in summary["message"] else 400
        raise HTTPException(status, summary["message"])
    return summary


@app.get("/health")
def health():
    ffmpeg_ok = shutil.which(FFMPEG) is not None or os.path.exists(FFMPEG)
    return {"status": "ok" if ffmpeg_ok else "degraded", "ffmpeg": ffmpeg_ok}
