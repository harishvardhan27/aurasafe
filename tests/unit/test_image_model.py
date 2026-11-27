import pytest
import torch

from common.nsfw_model import CATEGORIES, build_model, explicit_score, load_checkpoint
from image_service.model_loader import ImageClassifier, InvalidImageError, decode_image
from tests.conftest import png_bytes


def test_explicit_score_weights():
    assert explicit_score({"neutral": 1.0}) == 0.0
    assert explicit_score({"porn": 0.5, "hentai": 0.2}) == pytest.approx(0.7)
    assert explicit_score({"sexy": 1.0}) == pytest.approx(0.4)
    assert explicit_score({"porn": 0.9, "hentai": 0.3}) == 1.0  # capped


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    model = build_model("mobilenet_v3_large", pretrained=False)
    path = tmp_path_factory.mktemp("ckpt") / "model.pth"
    torch.save({"arch": "mobilenet_v3_large", "classes": CATEGORIES, "version": "test-v1",
                "state_dict": model.state_dict()}, path)
    return str(path)


def test_checkpoint_roundtrip(checkpoint):
    model, meta = load_checkpoint(checkpoint, torch.device("cpu"))
    assert meta["version"] == "test-v1" and not model.training


def test_legacy_resnet_state_dict_loads(tmp_path):
    model = build_model("resnet50", pretrained=False)
    legacy = {f"resnet.{k}": v for k, v in model.state_dict().items()}  # old NSFWCNN wrapper layout
    path = tmp_path / "nsfw_resnet.pth"
    torch.save(legacy, path)
    _, meta = load_checkpoint(str(path), torch.device("cpu"))
    assert meta["arch"] == "resnet50"


def test_wrong_class_order_rejected(tmp_path):
    model = build_model("mobilenet_v3_large", pretrained=False)
    path = tmp_path / "bad.pth"
    torch.save({"arch": "mobilenet_v3_large", "classes": list(reversed(CATEGORIES)),
                "state_dict": model.state_dict()}, path)
    with pytest.raises(ValueError):
        load_checkpoint(str(path), torch.device("cpu"))


def test_classifier_batch_prediction(checkpoint):
    clf = ImageClassifier(checkpoint)
    results = clf.predict_bytes([png_bytes(), png_bytes((10, 10, 10), fmt="JPEG")])
    assert len(results) == 2
    for r in results:
        assert set(r["categories"]) == set(CATEGORIES)
        assert sum(r["categories"].values()) == pytest.approx(1.0, abs=1e-3)
        assert 0.0 <= r["confidence"] <= 1.0
        assert r["model_version"] == "test-v1"


def test_classifier_without_model(tmp_path):
    clf = ImageClassifier(str(tmp_path / "missing.pth"))
    assert not clf.model_loaded
    with pytest.raises(RuntimeError):
        clf.predict_bytes([png_bytes()])


def test_decode_rejects_garbage():
    with pytest.raises(InvalidImageError):
        decode_image(b"definitely not an image")
