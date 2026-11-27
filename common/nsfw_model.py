"""Image classifier definition shared by training (ai_pipelines) and serving (image_service).

Keeping one definition guarantees the layer names / class order used at training time
are exactly what the image service loads.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models, transforms

CATEGORIES = ["drawings", "hentai", "neutral", "porn", "sexy"]

# Weight of each category in the overall "explicit" score. "sexy" (suggestive, non-nude) at 0.4 was
# chosen on the validation split: it keeps suggestive images below lenient-region thresholds while
# strict regions can still block them (see docs/DESIGN.md 4.3).
EXPLICIT_WEIGHTS = {"porn": 1.0, "hentai": 1.0, "sexy": 0.4}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
INPUT_SIZE = 224

SUPPORTED_ARCHS = ("resnet50", "mobilenet_v3_large", "efficientnet_b0")


def explicit_score(probabilities: dict[str, float]) -> float:
    """Collapse per-category probabilities into one explicit-content confidence in [0, 1]."""
    score = sum(probabilities.get(cat, 0.0) * w for cat, w in EXPLICIT_WEIGHTS.items())
    return float(min(max(score, 0.0), 1.0))


def build_model(arch: str = "resnet50", num_classes: int = len(CATEGORIES), pretrained: bool = False) -> nn.Module:
    """Build a backbone with a fresh classification head."""
    if arch == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif arch == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_large(weights=weights)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    elif arch == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    else:
        raise ValueError(f"Unsupported arch {arch!r}; choose one of {SUPPORTED_ARCHS}")
    return model


def head_parameters(model: nn.Module, arch: str):
    """Parameters of the classification head (always trainable)."""
    return model.fc.parameters() if arch == "resnet50" else model.classifier.parameters()


def last_block_parameters(model: nn.Module, arch: str):
    """Parameters of the last feature block, unfrozen for fine-tuning after warm-up."""
    if arch == "resnet50":
        return model.layer4.parameters()
    # mobilenet / efficientnet: last two stages of .features
    return [p for block in list(model.features)[-2:] for p in block.parameters()]


def eval_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def train_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.RandomResizedCrop(INPUT_SIZE, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def load_checkpoint(path: str, device: torch.device) -> tuple[nn.Module, dict]:
    """Load a checkpoint written by ai_pipelines/cnn_training.py.

    Supports the current format ({"arch", "classes", "state_dict", ...}) and the legacy
    format (a bare ResNet50 state_dict wrapped in an ``NSFWCNN`` module with a ``resnet.`` prefix).
    """
    raw = torch.load(path, map_location=device, weights_only=False)
    if isinstance(raw, dict) and "state_dict" in raw:
        meta = {k: v for k, v in raw.items() if k != "state_dict"}
        state = raw["state_dict"]
    else:  # legacy bare state_dict
        meta = {"arch": "resnet50", "classes": CATEGORIES, "version": "resnet50-legacy"}
        state = {k.removeprefix("resnet."): v for k, v in raw.items()}

    if list(meta.get("classes", CATEGORIES)) != CATEGORIES:
        raise ValueError(f"Checkpoint classes {meta.get('classes')} do not match serving order {CATEGORIES}")

    model = build_model(meta.get("arch", "resnet50"), num_classes=len(CATEGORIES), pretrained=False)
    model.load_state_dict(state)
    model.to(device).eval()
    meta.setdefault("version", f"{meta.get('arch', 'resnet50')}-unversioned")
    return model, meta
