import pytest
from fastapi import HTTPException

from gateway_service.config import Settings
from gateway_service.security import (
    RateLimiter,
    authenticate,
    effective_region,
    sniff_image,
    sniff_video,
)
from tests.conftest import png_bytes


def settings(**kw) -> Settings:
    s = Settings()
    s.env, s.api_keys, s.allow_region_override = "dev", "", False
    for k, v in kw.items():
        setattr(s, k, v)
    return s


def test_dev_without_keys_allows_anonymous():
    p = authenticate(settings(), None, "1.2.3.4")
    assert not p.authenticated and p.region == "DEFAULT"


def test_keys_configured_requires_valid_key():
    s = settings(api_keys="k1:EU,k2:us")
    with pytest.raises(HTTPException) as e:
        authenticate(s, None, "h")
    assert e.value.status_code == 401
    with pytest.raises(HTTPException):
        authenticate(s, "wrong", "h")
    p = authenticate(s, "k2", "h")
    assert p.authenticated and p.region == "US"
    assert "k2" not in p.key_id  # never log the raw key


def test_non_dev_always_requires_auth():
    assert settings(env="prod", api_keys="").auth_enabled


def test_region_comes_from_key_unless_override_enabled():
    s = settings(api_keys="k1:EU")
    p = authenticate(s, "k1", "h")
    assert effective_region(s, p, "MIDDLE_EAST") == "EU"
    s.allow_region_override = True
    assert effective_region(s, p, "middle_east") == "MIDDLE_EAST"
    assert effective_region(s, p, None) == "EU"


def test_rate_limiter_blocks_after_capacity_and_reports_retry():
    rl = RateLimiter(per_minute=3)
    assert all(rl.allow("a")[0] for _ in range(3))
    allowed, retry = rl.allow("a")
    assert not allowed and retry > 0
    assert rl.allow("b")[0]  # buckets are per key


def test_rate_limiter_disabled_with_zero():
    rl = RateLimiter(per_minute=0)
    assert all(rl.allow("a")[0] for _ in range(1000))


@pytest.mark.parametrize("fmt,expected", [("PNG", "png"), ("JPEG", "jpeg"), ("GIF", "gif"), ("WEBP", "webp"),
                                          ("BMP", "bmp")])
def test_sniff_image_real_formats(fmt, expected):
    assert sniff_image(png_bytes(fmt=fmt)) == expected


def test_sniff_image_rejects_non_images():
    assert sniff_image(b"<html>not an image</html>") is None
    assert sniff_image(b"\x00\x00\x00\x18ftypmp42") is None


def test_sniff_video():
    assert sniff_video(b"\x00\x00\x00\x18ftypisom\x00\x00") == "mp4/mov"
    assert sniff_video(b"\x1a\x45\xdf\xa3\x01\x00") == "webm/mkv"
    assert sniff_video(b"RIFF\x00\x00\x00\x00AVI LIST") == "avi"
    assert sniff_video(png_bytes()) is None
