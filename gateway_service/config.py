"""Gateway configuration, read once from environment variables (see .env.example)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


def _list(name: str, default: str) -> list[str]:
    return [x.strip() for x in os.getenv(name, default).split(",") if x.strip()]


@dataclass
class Settings:
    env: str = field(default_factory=lambda: os.getenv("AURASAFE_ENV", "dev"))
    image_service_url: str = field(default_factory=lambda: os.getenv("IMAGE_SERVICE_URL", "http://localhost:8001"))
    video_service_url: str = field(default_factory=lambda: os.getenv("VIDEO_SERVICE_URL", "http://localhost:8002"))
    text_service_url: str = field(default_factory=lambda: os.getenv("TEXT_SERVICE_URL", "http://localhost:8003"))

    # "key:REGION,key2:REGION". A key's region is enforced server-side.
    api_keys: str = field(default_factory=lambda: os.getenv("API_KEYS", ""))
    # Allows the request to pick its region (demo/dev only; never enable in production).
    allow_region_override: bool = field(default_factory=lambda: _bool("ALLOW_REGION_OVERRIDE", False))
    region_policy_path: str = field(
        default_factory=lambda: os.getenv("REGION_POLICY_PATH", "config/region_policy.json"))

    cors_origins: list[str] = field(default_factory=lambda: _list(
        "CORS_ORIGINS", "http://localhost:8000,http://127.0.0.1:8000"))
    rate_limit_per_minute: int = field(default_factory=lambda: int(os.getenv("RATE_LIMIT_PER_MINUTE", "60")))

    max_image_bytes: int = field(default_factory=lambda: int(os.getenv("MAX_IMAGE_BYTES", str(10 * 1024 * 1024))))
    max_video_bytes: int = field(default_factory=lambda: int(os.getenv("MAX_VIDEO_BYTES", str(200 * 1024 * 1024))))
    max_text_chars: int = field(default_factory=lambda: int(os.getenv("MAX_TEXT_CHARS", "10000")))
    max_batch: int = field(default_factory=lambda: int(os.getenv("MAX_BATCH", "16")))

    request_timeout: float = field(default_factory=lambda: float(os.getenv("BACKEND_TIMEOUT_SECONDS", "30")))
    video_timeout: float = field(default_factory=lambda: float(os.getenv("VIDEO_TIMEOUT_SECONDS", "300")))
    audit_log_path: str = field(default_factory=lambda: os.getenv("AUDIT_LOG_PATH", "logs/audit.jsonl"))
    serve_frontend: bool = field(default_factory=lambda: _bool("SERVE_FRONTEND", True))

    def parsed_api_keys(self) -> dict[str, str]:
        keys = {}
        for item in filter(None, (x.strip() for x in self.api_keys.split(","))):
            key, _, region = item.partition(":")
            keys[key.strip()] = (region.strip() or "DEFAULT").upper()
        return keys

    @property
    def auth_enabled(self) -> bool:
        # Auth is required whenever keys are configured, and always outside dev.
        return bool(self.parsed_api_keys()) or self.env != "dev"
