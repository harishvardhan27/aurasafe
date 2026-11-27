"""Append-only audit log of moderation decisions.

Records a SHA-256 of the content (never the content itself) so a decision can be traced
for appeals without retaining user uploads or text.
"""
from __future__ import annotations

import asyncio
import json
import os
import threading
import time


class AuditLog:
    def __init__(self, path: str | None):
        self.path = path
        self._lock = threading.Lock()
        if path:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    def _write(self, record: dict) -> None:
        with self._lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    async def record(self, *, kind: str, content_sha256: str, safe: bool, confidence: float, threshold: float,
                     region: str, key_id: str, request_id: str, model_version: str | None) -> None:
        if not self.path:
            return
        await asyncio.to_thread(self._write, {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "kind": kind, "content_sha256": content_sha256, "action": "allow" if safe else "block",
            "confidence": confidence, "threshold": threshold, "region": region, "key_id": key_id,
            "request_id": request_id, "model_version": model_version,
        })
