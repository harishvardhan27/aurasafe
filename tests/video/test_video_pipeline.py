"""Video scanning: ffmpeg decoding, early blocking, fail-closed errors, and the full
client -> gateway -> video service WebSocket path (image model faked)."""
from __future__ import annotations

import asyncio
import json
import socket
import threading
import time

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from gateway_service.main import create_app
from tests.api.test_gateway import make_settings
from tests.conftest import requires_ffmpeg
from video_service import main as video_main
from video_service.stream_processor import VideoScanner, scan_file

pytestmark = requires_ffmpeg


def fake_analyzer(scores=None, default=0.1, fail=False):
    """Returns per-frame scores from `scores` (in order), then `default`."""
    seq = list(scores or [])
    calls = []

    async def analyze(jpegs):
        calls.append(len(jpegs))
        if fail:
            raise httpx.ConnectError("image service down")
        assert all(j.startswith(b"\xff\xd8") for j in jpegs)  # real JPEG frames
        return [seq.pop(0) if seq else default for _ in jpegs]

    analyze.calls = calls
    return analyze


async def stream(path, analyzer, threshold=0.7, chunk=8192):
    events = []

    async def report(msg):
        events.append(msg)

    scanner = VideoScanner(analyzer, threshold, report)
    await scanner.start()
    data = path.read_bytes()
    for i in range(0, len(data), chunk):
        if scanner.done:
            break
        await scanner.feed(data[i:i + chunk])
        await asyncio.sleep(0.01)
    return await scanner.finish(), events


@pytest.mark.parametrize("video", ["webm_video", "mp4_video"])
async def test_safe_video_completes(video, request):
    summary, events = await stream(request.getfixturevalue(video), fake_analyzer())
    assert summary["event"] == "complete" and summary["safe"]
    # 3 s clip sampled every 0.5 s -> ~6 frames, not 30
    assert 4 <= summary["frames_analyzed"] <= 10
    assert sum(e["event"] == "frame" for e in events) == summary["frames_analyzed"]


async def test_explicit_frame_blocks_early(webm_video):
    analyzer = fake_analyzer(scores=[0.1, 0.95])
    summary, events = await stream(webm_video, analyzer)
    assert summary["event"] == "blocked" and not summary["safe"]
    assert summary["frames_analyzed"] == 2  # stopped right after the explicit frame
    assert events[-1] == {"event": "blocked", "sample": 1, "confidence": 0.95}


async def test_region_threshold_is_respected(webm_video):
    # 0.75 is explicit for a 0.7 region but allowed for a 0.9 region: scanning must continue.
    summary, _ = await stream(webm_video, fake_analyzer(scores=[0.75]), threshold=0.9)
    assert summary["event"] == "complete" and summary["frames_analyzed"] > 1


async def test_analysis_failure_fails_closed(webm_video):
    summary, _ = await stream(webm_video, fake_analyzer(fail=True))
    assert summary["event"] == "error"


async def test_undecodable_upload_is_error(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"\x00\x00\x00\x18ftypisom" + b"\x00" * 5000)
    summary, _ = await stream(bad, fake_analyzer())
    assert summary["event"] == "error"


async def test_scan_file(mp4_video):
    summary = await scan_file(str(mp4_video), fake_analyzer(), 0.7)
    assert summary["event"] == "complete"


# ------------------------------------------------------------------ service + gateway over real WebSockets
@pytest.fixture
def video_service():
    """Run the real video service on a free port with a fake image analyzer."""
    state = {"analyzer": fake_analyzer()}
    video_main.app.state.analyzer_factory = lambda rid: state["analyzer"]
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(video_main.app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}", state
    server.should_exit = True
    thread.join(5)
    del video_main.app.state.analyzer_factory


def upload(client, path, region=None, chunk=16384):
    with client.websocket_connect("/v1/ws/upload-stream") as ws:
        assert ws.receive_json()["event"] == "connected"
        ws.send_text(json.dumps({"filename": path.name, "region": region}))
        data = path.read_bytes()
        for i in range(0, len(data), chunk):
            ws.send_bytes(data[i:i + chunk])
        ws.send_text(json.dumps({"event": "eof"}))
        events = []
        try:
            while True:
                events.append(ws.receive_json())
        except WebSocketDisconnect:
            pass
    return events


def gateway(tmp_path, url, **kw):
    s = make_settings(tmp_path, video_service_url=url, **kw)
    return TestClient(create_app(s))


def test_stream_end_to_end_safe(tmp_path, video_service, webm_video):
    url, _ = video_service
    with gateway(tmp_path, url) as c:
        events = upload(c, webm_video)
    assert any(e["event"] == "analyzing" for e in events)
    final = events[-1]
    assert final["event"] == "complete" and final["safe"] and final["frames_analyzed"] >= 4


def test_stream_end_to_end_blocked(tmp_path, video_service, mp4_video):
    url, state = video_service
    state["analyzer"] = fake_analyzer(scores=[0.2, 0.99])
    with gateway(tmp_path, url) as c:
        events = upload(c, mp4_video)
    final = events[-1]
    assert final["event"] == "blocked" and not final["safe"] and final["confidence"] == 0.99


def test_stream_rejects_non_video(tmp_path, video_service):
    url, _ = video_service
    with gateway(tmp_path, url) as c, c.websocket_connect("/v1/ws/upload-stream") as ws:
        ws.receive_json()
        ws.send_text("{}")
        ws.send_bytes(b"<html>definitely not a video</html>")
        assert ws.receive_json()["event"] == "error"


def test_stream_requires_api_key(tmp_path, video_service):
    url, _ = video_service
    with gateway(tmp_path, url, api_keys="k:US") as c:
        with pytest.raises(WebSocketDisconnect), c.websocket_connect("/v1/ws/upload-stream") as ws:
            ws.receive_json()
        with c.websocket_connect("/v1/ws/upload-stream?api_key=k") as ws:
            assert ws.receive_json()["event"] == "connected"


def test_stream_reports_error_when_video_service_down(tmp_path, webm_video):
    with gateway(tmp_path, "http://127.0.0.1:9") as c:
        events = upload(c, webm_video)
    assert events[-1]["event"] == "error"
