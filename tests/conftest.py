from __future__ import annotations

import io
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("LOG_FORMAT", "text")
os.environ.setdefault("LOG_LEVEL", "WARNING")

HAS_FFMPEG = shutil.which(os.getenv("FFMPEG_BIN", "ffmpeg")) is not None
requires_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")


def png_bytes(color=(120, 160, 200), size=(64, 64), fmt="PNG") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture
def png():
    return png_bytes()


@pytest.fixture
def jpeg():
    return png_bytes(fmt="JPEG")


def _make_video(path: Path, args: list[str]) -> Path:
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc=duration=3:size=160x120:rate=10", *args, str(path)], check=True)
    return path


@pytest.fixture(scope="session")
def video_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("videos")


@pytest.fixture(scope="session")
def webm_video(video_dir):
    if not HAS_FFMPEG:
        pytest.skip("ffmpeg not installed")
    return _make_video(video_dir / "clip.webm", ["-c:v", "libvpx", "-b:v", "200k"])


@pytest.fixture(scope="session")
def mp4_video(video_dir):
    """Regular (non-faststart) MP4: moov atom at the end of the file."""
    if not HAS_FFMPEG:
        pytest.skip("ffmpeg not installed")
    return _make_video(video_dir / "clip.mp4", ["-c:v", "libx264", "-pix_fmt", "yuv420p"])
