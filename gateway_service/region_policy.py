"""Per-region blocking thresholds.

Content is blocked when ``confidence >= threshold``; a lower threshold is stricter.
Defaults are overridden by config/region_policy.json, which ai_pipelines/evaluate.py writes from
calibrated precision/recall targets.
"""
from __future__ import annotations

import json
import logging
import os

logger = logging.getLogger("gateway.region_policy")

CONTENT_TYPES = ("image", "video", "text")

DEFAULT_POLICIES: dict[str, dict[str, float]] = {
    "US": {"image": 0.7, "video": 0.7, "text": 0.6},
    "EU": {"image": 0.6, "video": 0.6, "text": 0.5},
    "ASIA": {"image": 0.8, "video": 0.8, "text": 0.7},
    "MIDDLE_EAST": {"image": 0.9, "video": 0.9, "text": 0.8},
    "DEFAULT": {"image": 0.7, "video": 0.7, "text": 0.6},
}


class RegionPolicy:
    def __init__(self, path: str | None = None, policies: dict | None = None):
        self.policies = {k: dict(v) for k, v in (policies or DEFAULT_POLICIES).items()}
        self.source = "defaults"
        if path and os.path.exists(path):
            with open(path) as f:
                loaded = json.load(f)
            for region, thresholds in loaded.get("regions", {}).items():
                self.policies.setdefault(region.upper(), {}).update(thresholds)
            self.source = path
            logger.info("Loaded region policy from %s", path)
        self._validate()

    def _validate(self):
        if "DEFAULT" not in self.policies:
            raise ValueError("Region policy must define DEFAULT")
        for region, thresholds in self.policies.items():
            for ctype in CONTENT_TYPES:
                t = thresholds.get(ctype)
                if t is None or not 0.0 < float(t) <= 1.0:
                    raise ValueError(f"Invalid {ctype} threshold for {region}: {t!r}")

    def regions(self) -> list[str]:
        return sorted(self.policies)

    def resolve_region(self, region: str | None) -> str:
        region = (region or "DEFAULT").upper()
        return region if region in self.policies else "DEFAULT"

    def threshold(self, region: str, content_type: str) -> float:
        return float(self.policies[self.resolve_region(region)][content_type])

    def is_content_safe(self, confidence: float, region: str, content_type: str) -> bool:
        return confidence < self.threshold(region, content_type)
