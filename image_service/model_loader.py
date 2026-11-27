"""NSFW image classifier used by the image service (and by ai_pipelines/evaluate.py)."""
from __future__ import annotations

import io
import logging
import os
import warnings

import torch
from PIL import Image

from common.nsfw_model import CATEGORIES, eval_transform, explicit_score, load_checkpoint

logger = logging.getLogger("image_service.model")

# Decompression-bomb guard: refuse images above ~50 MP (PIL raises above 2x this).
Image.MAX_IMAGE_PIXELS = int(os.getenv("MAX_IMAGE_PIXELS", str(50_000_000)))
warnings.simplefilter("error", Image.DecompressionBombWarning)


class InvalidImageError(ValueError):
    """The bytes are not a decodable image (or exceed the pixel limit)."""


def default_model_path() -> str | None:
    """MODEL_PATH, else the current checkpoint name, else the legacy name."""
    if os.getenv("MODEL_PATH"):
        return os.environ["MODEL_PATH"]
    model_dir = os.getenv("MODEL_DIR", "models")
    for name in ("nsfw_classifier.pth", "nsfw_resnet.pth"):
        candidate = os.path.join(model_dir, name)
        if os.path.exists(candidate):
            return candidate
    return None


def decode_image(data: bytes) -> Image.Image:
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
        return img.convert("RGB")
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as e:
        raise InvalidImageError(f"Image too large: {e}") from e
    except Exception as e:  # noqa: BLE001 - any decode failure is a client error
        raise InvalidImageError("Could not decode image") from e


class ImageClassifier:
    def __init__(self, model_path: str | None = None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.transform = eval_transform()
        self.model = None
        self.model_version = "none"
        path = model_path or default_model_path()
        if path and os.path.exists(path):
            self.model, meta = load_checkpoint(path, self.device)
            self.model_version = meta["version"]
            logger.info("Loaded image model %s from %s", self.model_version, path)
        else:
            logger.warning("No image model found (MODEL_PATH/MODEL_DIR). Train one with "
                           "`python -m ai_pipelines.cnn_training`; image scans will return 503 until then.")

    @property
    def model_loaded(self) -> bool:
        return self.model is not None

    @torch.inference_mode()
    def predict(self, images: list[Image.Image]) -> list[dict]:
        """Classify a batch of decoded RGB images in one forward pass."""
        if self.model is None:
            raise RuntimeError("Image model not loaded")
        if not images:
            return []
        batch = torch.stack([self.transform(img) for img in images]).to(self.device)
        probs = torch.softmax(self.model(batch), dim=1).cpu()
        results = []
        for row in probs:
            categories = {cat: round(float(p), 4) for cat, p in zip(CATEGORIES, row)}
            results.append({
                "confidence": round(explicit_score(categories), 4),
                "categories": categories,
                "model_version": self.model_version,
            })
        return results

    def predict_bytes(self, blobs: list[bytes]) -> list[dict]:
        return self.predict([decode_image(b) for b in blobs])
