"""API-key authentication, server-side region resolution, rate limiting and upload validation."""
from __future__ import annotations

import hashlib
import hmac
import threading
import time
from dataclasses import dataclass

from fastapi import HTTPException, Request

from .config import Settings


@dataclass(frozen=True)
class Principal:
    key_id: str  # short, non-reversible id safe to log
    region: str  # region bound to the key (server-side source of truth)
    authenticated: bool


def key_id(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()[:12]


def authenticate(settings: Settings, api_key: str | None, client_host: str) -> Principal:
    if not settings.auth_enabled:
        return Principal(key_id=f"anon:{client_host}", region="DEFAULT", authenticated=False)
    if not api_key:
        raise HTTPException(401, "Missing API key (X-API-Key header)")
    for known, region in settings.parsed_api_keys().items():
        if hmac.compare_digest(known.encode(), api_key.encode()):
            return Principal(key_id=key_id(api_key), region=region, authenticated=True)
    raise HTTPException(401, "Invalid API key")


def effective_region(settings: Settings, principal: Principal, requested: str | None) -> str:
    """The key's region wins; a requested region is honoured only when override is enabled (demo)."""
    if requested and settings.allow_region_override:
        return requested.upper()
    return principal.region


class RateLimiter:
    """In-memory token bucket per principal.

    Good for a single gateway instance; behind multiple replicas move this to Redis
    so all instances share the same buckets.
    """

    def __init__(self, per_minute: int):
        self.capacity = float(per_minute)
        self.refill_per_sec = per_minute / 60.0
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> tuple[bool, float]:
        """Returns (allowed, retry_after_seconds)."""
        if self.capacity <= 0:
            return True, 0.0
        now = time.monotonic()
        with self._lock:
            tokens, last = self._buckets.get(key, (self.capacity, now))
            tokens = min(self.capacity, tokens + (now - last) * self.refill_per_sec)
            if tokens >= 1:
                self._buckets[key] = (tokens - 1, now)
                return True, 0.0
            self._buckets[key] = (tokens, now)
            return False, (1 - tokens) / self.refill_per_sec


def client_host(request: Request) -> str:
    return request.client.host if request.client else "unknown"


# --------------------------------------------------------------------------- magic bytes
def sniff_image(data: bytes) -> str | None:
    """Return the real image type from its leading bytes, ignoring the client's Content-Type."""
    if data.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    if data.startswith(b"BM"):
        return "bmp"
    return None


def sniff_video(data: bytes) -> str | None:
    if len(data) >= 12 and data[4:8] == b"ftyp":
        return "mp4/mov"
    if data.startswith(b"\x1a\x45\xdf\xa3"):
        return "webm/mkv"
    if data[:4] == b"RIFF" and data[8:12] == b"AVI ":
        return "avi"
    return None
