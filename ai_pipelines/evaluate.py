"""Evaluate the trained models on their held-out test splits and calibrate region thresholds.

    python -m ai_pipelines.evaluate image     # uses models/image_split.json from cnn_training
    python -m ai_pipelines.evaluate text      # uses data/text_val.csv + data/text_test.csv
    python -m ai_pipelines.evaluate report    # rebuild docs/MODEL_REPORT.md + config/region_policy.json

Calibration
  Each region declares (a) which image classes it must block and (b) a target *recall* on them.
  Strict regions block suggestive ("sexy") content as well as porn/hentai; lenient regions only
  porn/hentai. On the validation split we pick the highest threshold that still meets the
  target, so the policy is derived from data instead of guessed. Those thresholds are reported
  on the untouched test split and written to config/region_policy.json (loaded by the gateway).
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("evaluate")

EVAL_DIR = ROOT / "docs" / "eval"
REPORT_PATH = ROOT / "docs" / "MODEL_REPORT.md"
POLICY_PATH = ROOT / "config" / "region_policy.json"

# Per-region policy intent. Ordering follows the original product policy
# (EU strictest ... MIDDLE_EAST most lenient); change it here and re-run `evaluate report`.
STRICT = ("porn", "hentai", "sexy")  # also blocks suggestive content
EXPLICIT_ONLY = ("porn", "hentai")
REGION_SPECS = {
    "EU": {"recall": 0.95, "image_blocks": STRICT},
    "US": {"recall": 0.92, "image_blocks": STRICT},
    "DEFAULT": {"recall": 0.92, "image_blocks": STRICT},
    "ASIA": {"recall": 0.92, "image_blocks": EXPLICIT_ONLY},
    "MIDDLE_EAST": {"recall": 0.88, "image_blocks": EXPLICIT_ONLY},
}
REGION_RECALL_TARGETS = {r: spec["recall"] for r, spec in REGION_SPECS.items()}
THRESHOLD_BOUNDS = (0.05, 0.95)
SCORE_CACHE = ROOT / "models" / "image_eval_cache.npz"


# --------------------------------------------------------------------------- metrics helpers
def threshold_for_recall(scores: np.ndarray, labels: np.ndarray, target: float) -> float:
    """Highest threshold t with recall(score >= t) >= target."""
    pos = np.sort(scores[labels == 1])[::-1]
    if len(pos) == 0:
        return 0.5
    k = int(np.ceil(target * len(pos)))  # need at least k positives at or above t
    t = float(pos[min(k, len(pos)) - 1])
    return float(np.clip(t, *THRESHOLD_BOUNDS))


def binary_metrics(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    pred = scores >= threshold
    tp = int(np.sum(pred & (labels == 1)))
    fp = int(np.sum(pred & (labels == 0)))
    fn = int(np.sum(~pred & (labels == 1)))
    tn = int(np.sum(~pred & (labels == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"threshold": round(threshold, 4), "precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(f1, 4), "fpr": round(fp / (fp + tn), 4) if fp + tn else 0.0,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def calibrate(val_scores, val_labels, test_scores, test_labels, region_labels=None) -> dict:
    """Overall binary metrics plus one calibrated threshold per region.

    ``region_labels`` optionally maps region -> (val_labels, test_labels, blocked_classes) when
    regions disagree on what counts as a violation (images); otherwise the given labels are used.
    """
    from sklearn.metrics import average_precision_score, roc_auc_score

    regions = {}
    for region, target in REGION_RECALL_TARGETS.items():
        vy, ty, blocks = (region_labels or {}).get(region, (val_labels, test_labels, None))
        t = threshold_for_recall(val_scores, vy, target)
        regions[region] = {"target_recall": target, **binary_metrics(test_scores, ty, t)}
        if blocks:
            regions[region]["blocks"] = list(blocks)
    return {
        "roc_auc": round(float(roc_auc_score(test_labels, test_scores)), 4),
        "pr_auc": round(float(average_precision_score(test_labels, test_scores)), 4),
        "at_0.5": binary_metrics(test_scores, test_labels, 0.5),
        "regions": regions,
    }


# --------------------------------------------------------------------------- image
def eval_image(args) -> dict:
    from sklearn.metrics import classification_report, confusion_matrix

    from common.nsfw_model import CATEGORIES, explicit_score

    val_p, val_y, test_p, test_y, version, ips = _image_probabilities(args)

    def to_score(probs):
        return np.array([explicit_score(dict(zip(CATEGORIES, row))) for row in probs])

    def binarize(y, classes):
        return np.isin(y, [CATEGORIES.index(c) for c in classes]).astype(int)

    val_conf, test_conf = to_score(val_p), to_score(test_p)
    test_pred = test_p.argmax(1)
    region_labels = {r: (binarize(val_y, spec["image_blocks"]), binarize(test_y, spec["image_blocks"]),
                         spec["image_blocks"]) for r, spec in REGION_SPECS.items()}
    report = classification_report(test_y, test_pred, target_names=CATEGORIES, output_dict=True, zero_division=0)
    cm = confusion_matrix(test_y, test_pred, labels=range(len(CATEGORIES)))
    result = {
        "model_version": version,
        "test_size": int(len(test_y)), "val_size": int(len(val_y)),
        "accuracy": round(float(report["accuracy"]), 4),
        "macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
        "per_class": {c: {k: round(float(report[c][k]), 4) for k in ("precision", "recall", "f1-score")}
                      for c in CATEGORIES},
        "confusion_matrix": {"labels": CATEGORIES, "matrix": cm.tolist()},
        "mean_explicit_score_by_class": {c: round(float(test_conf[test_y == i].mean()), 4)
                                         for i, c in enumerate(CATEGORIES)},
        "binary": {"positive_classes": list(EXPLICIT_ONLY),
                   **calibrate(val_conf, binarize(val_y, EXPLICIT_ONLY), test_conf, binarize(test_y, EXPLICIT_ONLY),
                               region_labels)},
        "images_per_second": ips,
    }
    _plot_confusion(cm, CATEGORIES, EVAL_DIR / "image_confusion.png")
    return result


def _image_probabilities(args):
    """Class probabilities for the val/test splits, cached so re-calibrating needs no re-scoring."""
    from PIL import Image

    from common.nsfw_model import CATEGORIES
    from image_service.model_loader import ImageClassifier

    model_mtime = Path(args.model).stat().st_mtime if Path(args.model).exists() else -1.0
    if SCORE_CACHE.exists() and not args.rescore:
        c = np.load(SCORE_CACHE, allow_pickle=False)
        if float(c["model_mtime"]) == model_mtime:
            logger.info("Using cached probabilities from %s", SCORE_CACHE.relative_to(ROOT))
            return c["val_p"], c["val_y"], c["test_p"], c["test_y"], str(c["version"]), float(c["ips"])

    split = json.loads(Path(args.split_file).read_text())
    clf = ImageClassifier(args.model)
    if not clf.model_loaded:
        raise SystemExit(f"No image model at {args.model}")

    def score(paths):
        probs, labels = [], []
        for i in range(0, len(paths), 64):
            batch = []
            for p in paths[i:i + 64]:
                try:
                    with Image.open(p) as im:
                        batch.append(im.convert("RGB"))
                    labels.append(CATEGORIES.index(Path(p).parent.name))
                except Exception:  # noqa: BLE001 - corrupt file, skip
                    continue
            probs += [[r["categories"][c] for c in CATEGORIES] for r in clf.predict(batch)]
            if i % 640 == 0:
                logger.info("scored %d/%d", i + len(batch), len(paths))
        return np.array(probs), np.array(labels)

    t0 = time.time()
    val_p, val_y = score(split["val"])
    test_p, test_y = score(split["test"])
    ips = round((len(val_y) + len(test_y)) / (time.time() - t0), 1)
    np.savez(SCORE_CACHE, val_p=val_p, val_y=val_y, test_p=test_p, test_y=test_y, version=clf.model_version,
             ips=ips, model_mtime=model_mtime)
    return val_p, val_y, test_p, test_y, clf.model_version, ips


def _plot_confusion(cm, labels, path: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=30)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=8)
    fig.colorbar(im)
    ax.set_title("Image classifier - test set (row-normalised)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


# --------------------------------------------------------------------------- text
def eval_text(args) -> dict:
    import pandas as pd

    from text_service.classifier import TextClassifier

    clf = TextClassifier(args.model)
    val, test = pd.read_csv(args.val_csv), pd.read_csv(args.test_csv)

    def score(df):
        texts = df["text"].astype(str).tolist()
        out = []
        for i in range(0, len(texts), 32):
            out += [r["confidence"] for r in clf.analyze_batch(texts[i:i + 32])]
        return np.array(out), df["label"].astype(int).to_numpy()

    t0 = time.time()
    val_s, val_y = score(val)
    test_s, test_y = score(test)
    return {"model_version": clf.model_version, "test_size": int(len(test_y)), "val_size": int(len(val_y)),
            "binary": {"positive_classes": ["explicit"], **calibrate(val_s, val_y, test_s, test_y)},
            "eval_seconds": round(time.time() - t0, 1)}


# --------------------------------------------------------------------------- outputs
def write_policy_and_report() -> None:
    image = _load(EVAL_DIR / "image_metrics.json")
    text = _load(EVAL_DIR / "text_metrics.json")
    from gateway_service.region_policy import DEFAULT_POLICIES

    regions = {r: dict(v) for r, v in DEFAULT_POLICIES.items()}
    for region in regions:
        if image and region in image["binary"]["regions"]:
            t = image["binary"]["regions"][region]["threshold"]
            regions[region]["image"] = regions[region]["video"] = t
        if text and region in text["binary"]["regions"]:
            regions[region]["text"] = text["binary"]["regions"][region]["threshold"]
    POLICY_PATH.parent.mkdir(parents=True, exist_ok=True)
    POLICY_PATH.write_text(json.dumps({
        "generated_by": "ai_pipelines/evaluate.py",
        "generated_at": time.strftime("%Y-%m-%d"),
        "method": "highest threshold meeting the region's recall target on the validation split",
        "recall_targets": REGION_RECALL_TARGETS,
        "models": {"image": image and image["model_version"], "text": text and text["model_version"]},
        "regions": regions,
    }, indent=2))
    REPORT_PATH.write_text(render_report(image, text, regions))
    logger.info("Wrote %s and %s", POLICY_PATH.relative_to(ROOT), REPORT_PATH.relative_to(ROOT))


def _load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def _region_table(binary: dict, kind: str) -> list[str]:
    image = kind == "image"
    rows = ["| Region |" + (" Blocks |" if image else "") +
            " Recall target | Threshold | Precision | Recall | F1 | False-positive rate |",
            "|---|" + ("---|" if image else "") + "---|---|---|---|---|---|"]
    for region, m in binary["regions"].items():
        blocks = f" {', '.join(m.get('blocks', []))} |" if image else ""
        rows.append(f"| {region} |{blocks} {m['target_recall']:.2f} | {m['threshold']:.3f} | {m['precision']:.3f} | "
                    f"{m['recall']:.3f} | {m['f1']:.3f} | {m['fpr']:.3f} |")
    return rows


def render_report(image: dict | None, text: dict | None, regions: dict) -> str:
    out = ["# AuraSafe model report", "",
           f"_Generated by `python -m ai_pipelines.evaluate report` on {time.strftime('%Y-%m-%d')}._", "",
           "All numbers are on held-out **test** splits that were never used for training or for choosing "
           "thresholds. Thresholds were calibrated on the separate validation split.", ""]
    if image:
        b = image["binary"]
        out += ["## Image classifier", "",
                f"- Model: `{image['model_version']}`; test images: {image['test_size']}",
                f"- 5-class accuracy: **{image['accuracy']:.3f}**, macro-F1: **{image['macro_f1']:.3f}**",
                f"- Explicit-vs-not ({' + '.join(b['positive_classes'])} as explicit): "
                f"ROC-AUC **{b['roc_auc']:.3f}**, PR-AUC **{b['pr_auc']:.3f}**",
                f"- Throughput (CPU, batch 64, incl. JPEG decode): ~{image['images_per_second']} images/s", "",
                "| Class | Precision | Recall | F1 | Mean explicit score |", "|---|---|---|---|---|"]
        for c, m in image["per_class"].items():
            out.append(f"| {c} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1-score']:.3f} | "
                       f"{image['mean_explicit_score_by_class'][c]:.3f} |")
        out += ["", "![Confusion matrix](eval/image_confusion.png)", "",
                "### Per-region thresholds (image and video)", "", *_region_table(b, "image"), "",
                "Each region is measured against the classes *it* blocks: strict regions treat suggestive "
                "(`sexy`) images as violations, lenient regions only `porn` and `hentai`. The explicit score is "
                "`porn + hentai + 0.4 x sexy`; the 0.4 weight was chosen on the validation split.", "",
                "**Reading the table:** a lenient region with a high recall target can end up with a threshold "
                "just below where suggestive images score (about 0.44), and then it blocks many of them. Lower that "
                "region's recall target, or let it block `sexy`, in `REGION_SPECS` (ai_pipelines/evaluate.py).",
                ""]
    else:
        out += ["## Image classifier", "", "_Not evaluated yet: run `python -m ai_pipelines.evaluate image`._", ""]
    if text:
        b = text["binary"]
        out += ["## Text classifier", "",
                f"- Model: `{text['model_version']}`; test texts: {text['test_size']}",
                f"- ROC-AUC **{b['roc_auc']:.3f}**, PR-AUC **{b['pr_auc']:.3f}**",
                f"- At threshold 0.5: precision {b['at_0.5']['precision']:.3f}, recall {b['at_0.5']['recall']:.3f},"
                f" F1 {b['at_0.5']['f1']:.3f}", "",
                "### Per-region thresholds (text)", "", *_region_table(b, "text"), ""]
    else:
        out += ["## Text classifier", "", "_Not evaluated yet: run `python -m ai_pipelines.evaluate text`._", ""]
    out += ["## Active region policy (`config/region_policy.json`)", "",
            "| Region | Image | Video | Text |", "|---|---|---|---|"]
    for r, t in sorted(regions.items()):
        out.append(f"| {r} | {t['image']:.3f} | {t['video']:.3f} | {t['text']:.3f} |")
    out += ["", "## Limitations", "",
            "- The image dataset is web-scraped; labels are noisy, especially between `sexy` and `porn`.",
            "- The text model is trained on Civil Comments (news-site comments). It detects explicit/obscene "
            "language, not every kind of harmful text, and will be weaker on slang from other communities.",
            "- Video uses the image model on sampled frames; it has no temporal or audio understanding.", ""]
    return "\n".join(out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    pi = sub.add_parser("image")
    pi.add_argument("--model", default="models/nsfw_classifier.pth")
    pi.add_argument("--split-file", default="models/image_split.json")
    pi.add_argument("--rescore", action="store_true", help="ignore the cached probabilities")
    pt = sub.add_parser("text")
    pt.add_argument("--model", default="models/distilbert_nsfw")
    pt.add_argument("--val-csv", default="data/text_val.csv")
    pt.add_argument("--test-csv", default="data/text_test.csv")
    sub.add_parser("report")
    args = p.parse_args(argv)

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    if args.cmd in ("image", "text"):
        result = eval_image(args) if args.cmd == "image" else eval_text(args)
        (EVAL_DIR / f"{args.cmd}_metrics.json").write_text(json.dumps(result, indent=2))
        logger.info("%s: %s", args.cmd, json.dumps({k: v for k, v in result.items()
                                                     if k in ("accuracy", "macro_f1")} | {
            "roc_auc": result["binary"]["roc_auc"]}))
    write_policy_and_report()


if __name__ == "__main__":
    main()
