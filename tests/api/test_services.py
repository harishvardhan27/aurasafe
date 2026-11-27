"""Image and text service endpoints with lightweight classifiers injected."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from image_service import main as image_main
from image_service.model_loader import ImageClassifier
from tests.conftest import png_bytes
from text_service import main as text_main
from text_service.classifier import TextClassifier


class FakeImageClassifier(ImageClassifier):
    def __init__(self, loaded=True):  # noqa: D401 - skip real model loading
        self.model = object() if loaded else None
        self.model_version = "fake-1" if loaded else "none"

    def predict(self, images):
        return [{"confidence": 0.25, "categories": {"neutral": 1.0}, "model_version": self.model_version}
                for _ in images]


@pytest.fixture
def image_client():
    def _make(loaded=True):
        image_main.app.state.classifier = FakeImageClassifier(loaded)
        return TestClient(image_main.app)
    yield _make
    del image_main.app.state.classifier


def test_image_analyze(image_client):
    with image_client() as c:
        r = c.post("/analyze/image", files={"file": ("a.png", png_bytes(), "image/png")})
    assert r.status_code == 200 and r.json()["confidence"] == 0.25


def test_image_batch(image_client):
    with image_client() as c:
        files = [("files", (f"{i}.png", png_bytes(), "image/png")) for i in range(4)]
        assert len(c.post("/analyze/batch", files=files).json()["results"]) == 4


def test_image_invalid_bytes_is_400(image_client):
    with image_client() as c:
        assert c.post("/analyze/image", files={"file": ("a.png", b"garbage", "image/png")}).status_code == 400


def test_image_without_model_is_503(image_client):
    with image_client(loaded=False) as c:
        assert c.post("/analyze/image", files={"file": ("a.png", png_bytes(), "image/png")}).status_code == 503
        assert c.get("/health").json()["status"] == "degraded"


@pytest.fixture
def text_client():
    text_main.app.state.classifier = TextClassifier(model_dir="does/not/exist")
    with TestClient(text_main.app) as c:
        yield c
    del text_main.app.state.classifier


def test_text_analyze(text_client):
    assert text_client.post("/analyze/text", json={"text": "porn"}).json()["confidence"] > 0
    assert text_client.post("/analyze/text", json={"text": "hello"}).json()["confidence"] == 0


def test_text_batch_and_validation(text_client):
    assert len(text_client.post("/analyze/batch", json={"texts": ["a", "b"]}).json()["results"]) == 2
    assert text_client.post("/analyze/text", json={}).status_code == 422
