"""Gateway HTTP API with the backend services mocked by an httpx MockTransport."""
from __future__ import annotations

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from gateway_service.config import Settings
from gateway_service.main import create_app
from tests.conftest import png_bytes


class Backend:
    """Programmable fake of the image/text/video services."""

    def __init__(self):
        self.image_conf = 0.1
        self.text_conf = 0.1
        self.video_conf = 0.1
        self.fail: Exception | None = None
        self.status = 200
        self.calls: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        if self.fail:
            raise self.fail
        if self.status != 200:
            return httpx.Response(self.status, json={"detail": "backend says no"})
        path = request.url.path
        if path == "/analyze/image":
            return httpx.Response(200, json={"confidence": self.image_conf, "model_version": "m1",
                                             "categories": {"porn": self.image_conf, "neutral": 1 - self.image_conf}})
        if path == "/analyze/batch":
            n = request.content.count(b'name="files"')
            return httpx.Response(200, json={"results": [{"confidence": self.image_conf, "model_version": "m1"}] * n})
        if path == "/analyze/text":
            return httpx.Response(200, json={"confidence": self.text_conf, "model_version": "t1"})
        if path == "/analyze/video":
            return httpx.Response(200, json={"event": "complete", "max_confidence": self.video_conf,
                                             "frames_analyzed": 6})
        if path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        return httpx.Response(404)


def make_settings(tmp_path, **kw) -> Settings:
    s = Settings()
    s.env, s.api_keys, s.allow_region_override = "dev", "", False
    s.region_policy_path = str(tmp_path / "none.json")
    s.audit_log_path = str(tmp_path / "audit.jsonl")
    s.rate_limit_per_minute = 1000
    s.serve_frontend = False
    for k, v in kw.items():
        setattr(s, k, v)
    return s


@pytest.fixture
def backend():
    return Backend()


@pytest.fixture
def make_client(tmp_path, backend):
    clients = []

    def _make(**kw):
        app = create_app(make_settings(tmp_path, **kw),
                         http_client=httpx.AsyncClient(transport=httpx.MockTransport(backend.handler)))
        c = TestClient(app)
        c.__enter__()
        clients.append(c)
        return c

    yield _make
    for c in clients:
        c.__exit__(None, None, None)


# ---------------------------------------------------------------- image
def test_safe_image_is_allowed(make_client, backend):
    r = make_client().post("/v1/scan/image", files={"file": ("a.png", png_bytes(), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert body["safe"] and body["action"] == "allow"
    assert body["content_type"] == "image" and body["model_version"] == "m1"
    assert body["request_id"] == r.headers["X-Request-ID"]


def test_explicit_image_is_blocked(make_client, backend):
    backend.image_conf = 0.95
    body = make_client().post("/v1/scan/image", files={"file": ("a.png", png_bytes(), "image/png")}).json()
    assert not body["safe"] and body["action"] == "block"


def test_image_type_checked_by_content_not_header(make_client, backend):
    r = make_client().post("/v1/scan/image", files={"file": ("x.png", b"<script>alert(1)</script>", "image/png")})
    assert r.status_code == 415
    assert not backend.calls  # rejected before reaching the model


def test_oversized_image_rejected(make_client):
    r = make_client(max_image_bytes=100).post("/v1/scan/image", files={"file": ("a.png", png_bytes(), "image/png")})
    assert r.status_code == 413


@pytest.mark.parametrize("exc,status", [(httpx.ConnectError("down"), 503), (httpx.ReadTimeout("slow"), 504)])
def test_backend_failures_map_to_proper_status(make_client, backend, exc, status):
    backend.fail = exc
    r = make_client().post("/v1/scan/image", files={"file": ("a.png", png_bytes(), "image/png")})
    assert r.status_code == status
    assert "request_id" in r.json()


def test_backend_model_not_loaded_is_503(make_client, backend):
    backend.status = 503
    r = make_client().post("/v1/scan/image", files={"file": ("a.png", png_bytes(), "image/png")})
    assert r.status_code == 503


def test_backend_500_is_502_without_leaking_details(make_client, backend):
    backend.status = 500
    r = make_client().post("/v1/scan/image", files={"file": ("a.png", png_bytes(), "image/png")})
    assert r.status_code == 502 and "backend says no" not in r.text


def test_batch(make_client, backend):
    files = [("files", (f"{i}.png", png_bytes(), "image/png")) for i in range(3)]
    r = make_client().post("/v1/scan/batch", files=files)
    assert r.status_code == 200 and len(r.json()["results"]) == 3


def test_batch_limit(make_client):
    files = [("files", (f"{i}.png", png_bytes(), "image/png")) for i in range(3)]
    assert make_client(max_batch=2).post("/v1/scan/batch", files=files).status_code == 413


# ---------------------------------------------------------------- text
def test_text_threshold_depends_on_region(make_client, backend):
    backend.text_conf = 0.55  # EU text threshold 0.5 (block), US 0.6 (allow)
    c = make_client(api_keys="eu-key:EU,us-key:US")
    assert c.post("/v1/scan/text", json={"text": "x"}, headers={"X-API-Key": "eu-key"}).json()["action"] == "block"
    assert c.post("/v1/scan/text", json={"text": "x"}, headers={"X-API-Key": "us-key"}).json()["action"] == "allow"


def test_client_cannot_pick_region_without_override(make_client, backend):
    backend.text_conf = 0.55
    c = make_client(api_keys="eu-key:EU")
    body = c.post("/v1/scan/text", json={"text": "x", "region": "MIDDLE_EAST"},
                  headers={"X-API-Key": "eu-key"}).json()
    assert body["region"] == "EU" and body["action"] == "block"


def test_region_override_in_demo_mode(make_client, backend):
    backend.text_conf = 0.55
    body = make_client(allow_region_override=True).post(
        "/v1/scan/text", json={"text": "x", "region": "MIDDLE_EAST"}).json()
    assert body["region"] == "MIDDLE_EAST" and body["action"] == "allow"


def test_text_too_long(make_client):
    assert make_client(max_text_chars=5).post("/v1/scan/text", json={"text": "toolong"}).status_code == 413


# ---------------------------------------------------------------- auth / rate limit / config
def test_auth_required_when_keys_configured(make_client):
    c = make_client(api_keys="secret:US")
    assert c.post("/v1/scan/text", json={"text": "x"}).status_code == 401
    assert c.post("/v1/scan/text", json={"text": "x"}, headers={"X-API-Key": "nope"}).status_code == 401
    assert c.post("/v1/scan/text", json={"text": "x"}, headers={"X-API-Key": "secret"}).status_code == 200


def test_rate_limit(make_client):
    c = make_client(rate_limit_per_minute=2)
    codes = [c.post("/v1/scan/text", json={"text": "x"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_production_requires_keys(tmp_path):
    with pytest.raises(RuntimeError):
        create_app(make_settings(tmp_path, env="prod"))
    with pytest.raises(RuntimeError):
        create_app(make_settings(tmp_path, env="prod", api_keys="k:US", allow_region_override=True))


def test_public_config(make_client):
    body = make_client(api_keys="k:US").get("/v1/config").json()
    assert body["auth_required"] and "EU" in body["regions"]


# ---------------------------------------------------------------- video (HTTP)
def test_video_http_scan(make_client, backend):
    mp4_head = b"\x00\x00\x00\x18ftypisom" + b"\x00" * 100
    r = make_client(api_keys="k:EU").post("/v1/scan/video", files={"file": ("v.mp4", mp4_head, "video/mp4")},
                                          headers={"X-API-Key": "k"})
    assert r.status_code == 200 and r.json()["frames_analyzed"] == 6
    sent = [c for c in backend.calls if c.url.path == "/analyze/video"][0]
    assert b'name="threshold"\r\n\r\n0.6' in sent.content  # EU video threshold forwarded to the service


def test_video_rejects_non_video(make_client):
    r = make_client().post("/v1/scan/video", files={"file": ("v.mp4", png_bytes(), "video/mp4")})
    assert r.status_code == 415


# ---------------------------------------------------------------- observability
def test_audit_log_has_hash_not_content(make_client, tmp_path):
    make_client().post("/v1/scan/text", json={"text": "my private message"})
    line = json.loads((tmp_path / "audit.jsonl").read_text().splitlines()[-1])
    assert line["kind"] == "text" and len(line["content_sha256"]) == 64
    assert "private" not in json.dumps(line)


def test_request_id_propagates_to_backend(make_client, backend):
    make_client().post("/v1/scan/text", json={"text": "x"}, headers={"X-Request-ID": "abc123"})
    assert backend.calls[-1].headers["X-Request-ID"] == "abc123"


def test_metrics_endpoint(make_client):
    c = make_client()
    c.post("/v1/scan/text", json={"text": "x"})
    text = c.get("/metrics").text
    assert "aurasafe_decisions_total" in text and "aurasafe_requests_total" in text


def test_readiness_reports_backends(make_client, backend):
    assert make_client().get("/health/ready").json()["status"] == "ok"
    backend.fail = httpx.ConnectError("down")
    r = make_client().get("/health/ready")
    assert r.status_code == 503 and r.json()["services"]["image"]["status"] == "down"
