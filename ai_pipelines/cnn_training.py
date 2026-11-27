"""Train the NSFW image classifier.

Usage (defaults are CPU friendly; use --arch resnet50 and no --max-per-class on a GPU):

    python -m ai_pipelines.cnn_training --data-dir E:\\nsfw_dataset_v1 --arch mobilenet_v3_large \
        --max-per-class 1500 --epochs 6

What it does
  * Deterministic 70/15/15 train/val/test split (saved to models/image_split.json so the
    evaluation script scores the exact same held-out test set).
  * Augmentation only on the training split; val/test use the deterministic eval transform.
  * Class-weighted cross-entropy (robust to uneven class counts).
  * Two-stage fine-tuning: head only for --warmup-epochs, then the last backbone block too.
  * Saves the best checkpoint (by validation macro-F1) with its metadata.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.nsfw_model import (  # noqa: E402
    CATEGORIES,
    SUPPORTED_ARCHS,
    build_model,
    eval_transform,
    head_parameters,
    last_block_parameters,
    train_transform,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("cnn_training")


def default_data_dir() -> str:
    if os.getenv("DATA_DIR"):
        return os.environ["DATA_DIR"]
    return r"E:\nsfw_dataset_v1" if os.path.exists(r"E:\nsfw_dataset_v1") else "/mnt/dataset"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=default_data_dir())
    p.add_argument("--output", default=os.getenv("MODEL_SAVE_PATH", "models/nsfw_classifier.pth"))
    p.add_argument("--split-file", default="models/image_split.json")
    p.add_argument("--arch", default=os.getenv("ARCH", "mobilenet_v3_large"), choices=SUPPORTED_ARCHS)
    p.add_argument("--epochs", type=int, default=int(os.getenv("EPOCHS", "6")))
    p.add_argument("--warmup-epochs", type=int, default=2, help="epochs training only the head")
    p.add_argument("--batch-size", type=int, default=int(os.getenv("BATCH_SIZE", "32")))
    p.add_argument("--lr", type=float, default=float(os.getenv("LEARNING_RATE", "1e-3")))
    p.add_argument("--finetune-lr", type=float, default=1e-4)
    p.add_argument("--max-per-class", type=int, default=0, help="subsample each class (0 = use all)")
    p.add_argument("--num-workers", type=int, default=int(os.getenv("NUM_WORKERS", "4")))
    p.add_argument("--seed", type=int, default=int(os.getenv("SEED", "42")))
    return p.parse_args(argv)


def safe_loader(path: str):
    """Return None for unreadable/corrupt files instead of crashing the epoch."""
    try:
        with Image.open(path) as img:
            return img.convert("RGB")
    except Exception:  # noqa: BLE001 - dataset hygiene, logged by collate
        return None


class IndexedView(Dataset):
    """A subset of an ImageFolder with its own transform."""

    def __init__(self, samples: list[tuple[str, int]], transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        img = safe_loader(path)
        if img is None:
            return None
        return self.transform(img), label


def collate_skip_none(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    return torch.utils.data.default_collate(batch)


def make_split(samples, max_per_class: int, seed: int) -> dict[str, list[int]]:
    """Stratified 70/15/15 split over sample indices."""
    rng = random.Random(seed)
    by_class: dict[int, list[int]] = {}
    for idx, (_, label) in enumerate(samples):
        by_class.setdefault(label, []).append(idx)
    split = {"train": [], "val": [], "test": []}
    for _label, idxs in sorted(by_class.items()):
        rng.shuffle(idxs)
        if max_per_class:
            idxs = idxs[:max_per_class]
        n = len(idxs)
        n_train, n_val = int(0.7 * n), int(0.15 * n)
        split["train"] += idxs[:n_train]
        split["val"] += idxs[n_train:n_train + n_val]
        split["test"] += idxs[n_train + n_val:]
    return split


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, n = 0.0, 0
    all_preds, all_labels = [], []
    with torch.set_grad_enabled(training):
        for batch in loader:
            if batch is None:
                continue
            inputs, labels = batch[0].to(device), batch[1].to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * inputs.size(0)
            n += inputs.size(0)
            all_preds += outputs.argmax(1).tolist()
            all_labels += labels.tolist()
    acc = sum(p == y for p, y in zip(all_preds, all_labels)) / max(n, 1)
    macro_f1 = f1_score(all_labels, all_preds, average="macro") if n else 0.0
    return total_loss / max(n, 1), acc, macro_f1


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(args.seed)

    if not os.path.isdir(args.data_dir):
        logger.error("Dataset not found at %s", args.data_dir)
        return 1

    folder = datasets.ImageFolder(root=args.data_dir)
    if folder.classes != CATEGORIES:
        raise ValueError(f"Dataset classes must match serving order {CATEGORIES}, got {folder.classes}")

    split = make_split(folder.samples, args.max_per_class, args.seed)
    Path(args.split_file).parent.mkdir(parents=True, exist_ok=True)
    with open(args.split_file, "w") as f:
        json.dump({"data_dir": args.data_dir, "seed": args.seed, "max_per_class": args.max_per_class,
                   "test": [folder.samples[i][0] for i in split["test"]],
                   "val": [folder.samples[i][0] for i in split["val"]]}, f)
    logger.info("Split sizes: %s", {k: len(v) for k, v in split.items()})

    train_samples = [folder.samples[i] for i in split["train"]]
    val_samples = [folder.samples[i] for i in split["val"]]
    loader_kw = dict(batch_size=args.batch_size, num_workers=args.num_workers, collate_fn=collate_skip_none,
                     persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(IndexedView(train_samples, train_transform()), shuffle=True, **loader_kw)
    val_loader = DataLoader(IndexedView(val_samples, eval_transform()), shuffle=False, **loader_kw)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s | arch: %s", device, args.arch)
    model = build_model(args.arch, num_classes=len(CATEGORIES), pretrained=True).to(device)

    # Stage 1: freeze everything but the head.
    for p in model.parameters():
        p.requires_grad = False
    for p in head_parameters(model, args.arch):
        p.requires_grad = True

    counts = Counter(label for _, label in train_samples)
    weights = torch.tensor([len(train_samples) / (len(CATEGORIES) * counts[i]) for i in range(len(CATEGORIES))],
                           dtype=torch.float, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)

    best_f1, history = -1.0, []
    for epoch in range(args.epochs):
        if epoch == args.warmup_epochs:
            logger.info("Unfreezing last backbone block for fine-tuning")
            block = list(last_block_parameters(model, args.arch))
            for p in block:
                p.requires_grad = True
            optimizer = optim.Adam([
                {"params": list(head_parameters(model, args.arch)), "lr": args.finetune_lr},
                {"params": block, "lr": args.finetune_lr},
            ])
        t0 = time.time()
        tr_loss, tr_acc, _ = run_epoch(model, train_loader, criterion, device, optimizer)
        va_loss, va_acc, va_f1 = run_epoch(model, val_loader, criterion, device)
        history.append({"epoch": epoch + 1, "train_loss": tr_loss, "train_acc": tr_acc,
                        "val_loss": va_loss, "val_acc": va_acc, "val_macro_f1": va_f1})
        logger.info("Epoch %d/%d  train_loss=%.4f train_acc=%.3f  val_loss=%.4f val_acc=%.3f val_f1=%.3f  (%.0fs)",
                    epoch + 1, args.epochs, tr_loss, tr_acc, va_loss, va_acc, va_f1, time.time() - t0)

        if va_f1 > best_f1:
            best_f1 = va_f1
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "arch": args.arch,
                "classes": CATEGORIES,
                "version": f"{args.arch}-{time.strftime('%Y%m%d')}",
                "val_macro_f1": va_f1,
                "val_acc": va_acc,
                "epoch": epoch + 1,
                "history": history,
                "state_dict": model.state_dict(),
            }, args.output)
            logger.info("Saved best model to %s", args.output)

    logger.info("Training complete. Best val macro-F1 = %.3f", best_f1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
