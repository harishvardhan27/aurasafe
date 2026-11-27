"""AuraSafe API gateway: the only public entry point.

Authenticates the caller, resolves their region server-side, validates uploads, calls the
internal analysis services, applies the region policy, and records metrics + an audit trail.
"""
from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import math
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import websockets
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.websockets import WebSocketState

from common.observability import (
    REQUEST_ID_HEADER,
    RequestIdMiddleware,
    new_request_id,
    request_id_var,
    setup_logging,
)

from . import metrics
from .audit import AuditLog
from .config import Settings
from .region_policy import RegionPolicy
from .schemas import BatchScanResult, ErrorResponse, ScanResult, TextScanRequest
from .security import (
    Principal,
    RateLimiter,
    authenticate,
    client_host,
    effective_region,
    sniff_image,
    sniff_video,
)

logger = setup_logging("gateway")
FRONTEND_DIR = Path(__file__).resolve().parents[1] / "frontend"
ERRORS = {code: {"model": ErrorResponse} for code in (400, 401, 413, 415, 429, 502, 503, 504)}


class StreamAbort(Exception):
    """Client-side protocol violation during a video stream."""


def create_app(settings: Settings | None = None, http_client: httpx.AsyncClient | None = None) -> FastAPI:
    settings = settings or Settings()
    policy = RegionPolicy(settings.region_policy_path)
    limiter = RateLimiter(settings.rate_limit_per_minute)
    audit = AuditLog(settings.audit_log_path)

    if settings.env != "dev" and not settings.parsed_api_keys():
        raise RuntimeError("API_KEYS must be set when AURASAFE_ENV is not 'dev'")
    if settings.env != "dev" and settings.allow_region_override:
        raise RuntimeError("ALLOW_REGION_OVERRIDE must be false outside dev")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.http = http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(settings.request_timeout, connect=5.0),
            limits=httpx.Limits(max_connections=100, max_keepalive_connections=20))
        logger.info("Gateway started (env=%s, auth=%s, region policy=%s)",
                    settings.env, settings.auth_enabled, policy.source)
        yield
        if http_client is None:
            await app.state.http.aclose()

    app = FastAPI(title="AuraSafe API Gateway", version="3.0.0", lifespan=lifespan,
                  description="Real-time explicit-content moderation for images, text and video.")
    app.state.settings, app.state.policy, app.state.limiter = settings, policy, limiter

    # ------------------------------------------------------------------ middleware
    @app.middleware("http")
    async def record_metrics(request: Request, call_next):
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            route = request.scope.get("route")
            path = getattr(route, "path", "unmatched")
            metrics.REQUESTS.labels(path, request.method, str(status)).inc()
            metrics.LATENCY.labels(path).observe(time.perf_counter() - start)

    app.add_middleware(RequestIdMiddleware)
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_credentials=False,
                       allow_methods=["GET", "POST"], allow_headers=["Content-Type", "X-API-Key", REQUEST_ID_HEADER],
                       expose_headers=[REQUEST_ID_HEADER])

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException):
        return JSONResponse({"detail": exc.detail, "request_id": request_id_var.get()},
                            status_code=exc.status_code, headers=getattr(exc, "headers", None))

    # ------------------------------------------------------------------ dependencies / helpers
    def check_rate(principal: Principal) -> None:
        allowed, retry_after = limiter.allow(principal.key_id)
        if not allowed:
            metrics.RATE_LIMITED.inc()
            raise HTTPException(429, "Rate limit exceeded", headers={"Retry-After": str(math.ceil(retry_after))})

    async def get_principal(request: Request, x_api_key: str | None = Header(None)) -> Principal:
        principal = authenticate(settings, x_api_key, client_host(request))
        check_rate(principal)
        return principal

    def backend_headers() -> dict:
        return {REQUEST_ID_HEADER: request_id_var.get()}

    async def call_backend(service: str, method: str, url: str, **kwargs) -> dict:
        try:
            resp = await app.state.http.request(method, url, headers=backend_headers(), **kwargs)
        except httpx.TimeoutException:
            metrics.BACKEND_ERRORS.labels(service, "timeout").inc()
            raise HTTPException(504, f"{service} service timed out") from None
        except httpx.TransportError:
            metrics.BACKEND_ERRORS.labels(service, "unavailable").inc()
            raise HTTPException(503, f"{service} service unavailable") from None
        if resp.status_code == 200:
            return resp.json()
        metrics.BACKEND_ERRORS.labels(service, str(resp.status_code)).inc()
        if resp.status_code in (400, 413, 415, 422):
            try:
                detail = resp.json().get("detail", "Invalid input")
            except ValueError:
                detail = "Invalid input"
            raise HTTPException(resp.status_code if resp.status_code != 422 else 400, detail)
        if resp.status_code == 503:
            raise HTTPException(503, f"{service} service not ready (model not loaded)")
        raise HTTPException(502, f"{service} service error")

    async def read_limited(file: UploadFile, limit: int) -> bytes:
        data = await file.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(413, f"File exceeds {limit} bytes")
        if not data:
            raise HTTPException(400, "Empty file")
        return data

    async def decide(content_type: str, content_hash: str, result: dict, region: str, principal: Principal,
                     started: float) -> ScanResult:
        confidence = float(result.get("confidence", result.get("max_confidence", 0.0)))
        threshold = policy.threshold(region, content_type)
        safe = confidence < threshold
        action = "allow" if safe else "block"
        metrics.DECISIONS.labels(content_type, policy.resolve_region(region), action).inc()
        await audit.record(kind=content_type, content_sha256=content_hash, safe=safe, confidence=confidence,
                           threshold=threshold, region=region, key_id=principal.key_id,
                           request_id=request_id_var.get(), model_version=result.get("model_version"))
        return ScanResult(safe=safe, action=action, confidence=round(confidence, 4), threshold=threshold,
                          region=policy.resolve_region(region), content_type=content_type,
                          categories=result.get("categories"), model_version=result.get("model_version"),
                          frames_analyzed=result.get("frames_analyzed"),
                          latency_ms=int((time.perf_counter() - started) * 1000), request_id=request_id_var.get())

    # ------------------------------------------------------------------ scan endpoints
    @app.post("/v1/scan/image", response_model=ScanResult, responses=ERRORS, tags=["scan"])
    async def scan_image(file: UploadFile = File(...), region: str | None = Form(None),
                         principal: Principal = Depends(get_principal)):
        started = time.perf_counter()
        data = await read_limited(file, settings.max_image_bytes)
        kind = sniff_image(data)
        if not kind:
            raise HTTPException(415, "Unsupported or invalid image (JPEG, PNG, GIF, WEBP, BMP accepted)")
        result = await call_backend("image", "POST", f"{settings.image_service_url}/analyze/image",
                                    files={"file": (file.filename or f"upload.{kind}", data, f"image/{kind}")})
        return await decide("image", hashlib.sha256(data).hexdigest(), result,
                            effective_region(settings, principal, region), principal, started)

    @app.post("/v1/scan/batch", response_model=BatchScanResult, responses=ERRORS, tags=["scan"])
    async def scan_batch(files: list[UploadFile] = File(...), region: str | None = Form(None),
                         principal: Principal = Depends(get_principal)):
        started = time.perf_counter()
        if len(files) > settings.max_batch:
            raise HTTPException(413, f"At most {settings.max_batch} images per batch")
        blobs = []
        for f in files:
            data = await read_limited(f, settings.max_image_bytes)
            kind = sniff_image(data)
            if not kind:
                raise HTTPException(415, f"{f.filename}: unsupported or invalid image")
            blobs.append((f.filename or f"upload.{kind}", data, f"image/{kind}"))
        result = await call_backend("image", "POST", f"{settings.image_service_url}/analyze/batch",
                                    files=[("files", b) for b in blobs])
        region = effective_region(settings, principal, region)
        return BatchScanResult(results=[
            await decide("image", hashlib.sha256(blob[1]).hexdigest(), r, region, principal, started)
            for blob, r in zip(blobs, result["results"])])

    @app.post("/v1/scan/text", response_model=ScanResult, responses=ERRORS, tags=["scan"])
    async def scan_text(body: TextScanRequest, principal: Principal = Depends(get_principal)):
        started = time.perf_counter()
        if len(body.text) > settings.max_text_chars:
            raise HTTPException(413, f"Text exceeds {settings.max_text_chars} characters")
        result = await call_backend("text", "POST", f"{settings.text_service_url}/analyze/text",
                                    json={"text": body.text})
        return await decide("text", hashlib.sha256(body.text.encode()).hexdigest(), result,
                            effective_region(settings, principal, body.region), principal, started)

    @app.post("/v1/scan/video", response_model=ScanResult, responses=ERRORS, tags=["scan"])
    async def scan_video(file: UploadFile = File(...), region: str | None = Form(None),
                         principal: Principal = Depends(get_principal)):
        """Scan a complete video file. For mid-upload blocking use the WebSocket stream instead."""
        started = time.perf_counter()
        if file.size is not None and file.size > settings.max_video_bytes:
            raise HTTPException(413, f"Video exceeds {settings.max_video_bytes} bytes")
        head = await file.read(16)
        if not sniff_video(head):
            raise HTTPException(415, "Unsupported or invalid video (MP4, MOV, WEBM, MKV, AVI accepted)")
        await file.seek(0)
        hasher = hashlib.sha256()
        while chunk := await file.read(1024 * 1024):
            hasher.update(chunk)
        await file.seek(0)
        region = effective_region(settings, principal, region)
        result = await call_backend(
            "video", "POST", f"{settings.video_service_url}/analyze/video",
            files={"file": (file.filename or "upload.video", file.file, "application/octet-stream")},
            data={"threshold": str(policy.threshold(region, "video"))},
            timeout=settings.video_timeout)
        return await decide("video", hasher.hexdigest(), result, region, principal, started)

    # ------------------------------------------------------------------ streaming upload
    @app.websocket("/v1/ws/upload-stream")
    async def upload_stream(ws: WebSocket):
        """Stream a video and block it mid-upload.

        Auth: ?api_key=... (browsers cannot set WebSocket headers) or X-API-Key.
        Protocol: server {"event":"connected"} -> client {"filename":..} -> client <binary chunks>
        -> client {"event":"eof"} -> server {"event":"complete"|"blocked"|"error", ...}.
        """
        rid = ws.headers.get(REQUEST_ID_HEADER) or new_request_id()
        request_id_var.set(rid)
        try:
            principal = authenticate(settings, ws.query_params.get("api_key") or ws.headers.get("x-api-key"),
                                     ws.client.host if ws.client else "unknown")
            check_rate(principal)
        except HTTPException as e:
            await ws.close(code=1008, reason=str(e.detail))
            return

        await ws.accept()
        await ws.send_json({"event": "connected", "request_id": rid})
        try:
            meta = json.loads(await ws.receive_text())
        except Exception:  # noqa: BLE001
            await ws.close(code=1008, reason="First message must be JSON metadata")
            return
        region = effective_region(settings, principal, meta.get("region"))
        threshold = policy.threshold(region, "video")
        started = time.perf_counter()
        hasher = hashlib.sha256()
        received = 0
        final: dict | None = None
        video_ws_url = settings.video_service_url.replace("http", "ws", 1) + "/ws/analyze-video"

        async def send(msg: dict):
            if ws.client_state == WebSocketState.CONNECTED:
                with contextlib.suppress(Exception):
                    await ws.send_json(msg)

        metrics.ACTIVE_STREAMS.inc()
        try:
            async with websockets.connect(video_ws_url, additional_headers={REQUEST_ID_HEADER: rid},
                                          max_size=None, open_timeout=5) as backend:
                await backend.send(json.dumps({"threshold": threshold}))

                async def pump_client():
                    nonlocal received
                    while True:
                        msg = await ws.receive()
                        if msg["type"] == "websocket.disconnect":
                            raise StreamAbort("client disconnected")
                        if msg.get("bytes") is not None:
                            data = msg["bytes"]
                            if received == 0 and not sniff_video(data):
                                raise StreamAbort("Unsupported or invalid video format")
                            received += len(data)
                            if received > settings.max_video_bytes:
                                raise StreamAbort(f"Video exceeds {settings.max_video_bytes} bytes")
                            hasher.update(data)
                            await backend.send(data)
                        elif msg.get("text") and json.loads(msg["text"]).get("event") == "eof":
                            if received == 0:
                                raise StreamAbort("No video data received")
                            await backend.send(json.dumps({"event": "eof"}))
                            return

                async def pump_backend() -> dict:
                    async for raw in backend:
                        msg = json.loads(raw)
                        event = msg.get("event")
                        if event == "frame":
                            await send({"event": "analyzing", "sample": msg["sample"],
                                        "confidence": msg["confidence"], "safe": True})
                        elif event in ("blocked", "complete", "error"):
                            return msg  # first "blocked" arrives mid-stream: stop immediately
                    return {"event": "error", "message": "Video service closed the stream"}

                client_task = asyncio.create_task(pump_client())
                backend_task = asyncio.create_task(pump_backend())
                done, _ = await asyncio.wait({client_task, backend_task}, return_when=asyncio.FIRST_COMPLETED)
                if client_task in done and client_task.exception() is not None:
                    backend_task.cancel()
                    raise client_task.exception()
                final = await asyncio.wait_for(backend_task, timeout=settings.video_timeout)
                client_task.cancel()
        except StreamAbort as e:
            if str(e) != "client disconnected":
                await send({"event": "error", "message": str(e), "request_id": rid})
                await ws.close(code=1008, reason=str(e)[:120])
            return
        except (OSError, websockets.exceptions.WebSocketException, asyncio.TimeoutError) as e:
            metrics.BACKEND_ERRORS.labels("video", e.__class__.__name__).inc()
            logger.warning("Video stream failed: %r", e)
            final = {"event": "error", "message": "Video service unavailable"}
        finally:
            metrics.ACTIVE_STREAMS.dec()

        if final["event"] == "error":
            await send({"event": "error", "message": final.get("message", "Scan failed"), "request_id": rid})
            if ws.client_state == WebSocketState.CONNECTED:
                await ws.close(code=1011)
            return

        result = await decide("video", hasher.hexdigest(),
                              {"confidence": final.get("confidence", final.get("max_confidence", 0.0)),
                               "frames_analyzed": final.get("frames_analyzed")},
                              region, principal, started)
        if final["event"] == "blocked" or not result.safe:
            await send({"event": "blocked", **result.model_dump(),
                        "reason": "Explicit content detected during upload", "bytes_received": received})
            await ws.close(code=1008, reason="Content blocked")
        else:
            await send({"event": "complete", **result.model_dump(), "bytes_received": received})
            await ws.close(code=1000)

    # ------------------------------------------------------------------ meta endpoints
    @app.get("/v1/config", tags=["meta"])
    def public_config():
        """What the frontend needs to render: auth requirement, regions, limits."""
        return {"auth_required": settings.auth_enabled, "region_override": settings.allow_region_override,
                "regions": policy.regions(), "max_image_bytes": settings.max_image_bytes,
                "max_video_bytes": settings.max_video_bytes, "max_text_chars": settings.max_text_chars}

    @app.get("/health", tags=["meta"])
    def health():
        return {"status": "ok"}

    @app.get("/health/ready", tags=["meta"])
    async def ready():
        async def probe(name, url):
            try:
                r = await app.state.http.get(f"{url}/health", timeout=3.0)
                return name, r.json() if r.status_code == 200 else {"status": f"http {r.status_code}"}
            except Exception as e:  # noqa: BLE001
                return name, {"status": "down", "error": e.__class__.__name__}

        services = dict(await asyncio.gather(
            probe("image", settings.image_service_url), probe("text", settings.text_service_url),
            probe("video", settings.video_service_url)))
        ok = all(s.get("status") == "ok" for s in services.values())
        return JSONResponse({"status": "ok" if ok else "degraded", "services": services},
                            status_code=200 if ok else 503)

    @app.get("/metrics", include_in_schema=False)
    def prometheus_metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    if settings.serve_frontend and FRONTEND_DIR.is_dir():
        app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")

    return app


app = create_app()
