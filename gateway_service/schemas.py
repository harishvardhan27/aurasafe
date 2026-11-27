from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class TextScanRequest(BaseModel):
    text: str = Field(..., description="Text to scan")
    region: str | None = Field(None, description="Only honoured when ALLOW_REGION_OVERRIDE=true (demo)")


class ScanResult(BaseModel):
    safe: bool
    action: Literal["allow", "block"]
    confidence: float = Field(..., ge=0, le=1)
    threshold: float
    region: str
    content_type: Literal["image", "text", "video"]
    categories: dict[str, float] | None = None
    model_version: str | None = None
    frames_analyzed: int | None = None
    latency_ms: int
    request_id: str


class BatchScanResult(BaseModel):
    results: list[ScanResult]


class ErrorResponse(BaseModel):
    detail: str
    request_id: str | None = None
