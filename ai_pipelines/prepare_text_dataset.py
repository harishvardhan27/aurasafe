"""Build a balanced explicit-text CSV (text,label) from the public Civil Comments dataset.

Label 1 ("explicit") = sexual_explicit >= 0.5 OR obscene >= 0.5 (annotator agreement fraction).
Label 0 ("safe")     = toxicity < 0.1 and both explicit scores < 0.1.
Borderline rows are dropped so the classifier learns a clean boundary.

    python -m ai_pipelines.prepare_text_dataset --per-class 4000 --output data/text_nsfw_dataset.csv
"""
from __future__ import annotations

import argparse
import csv
import logging
import random
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("prepare_text_dataset")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--per-class", type=int, default=4000)
    p.add_argument("--max-rows", type=int, default=1_500_000, help="stop streaming after this many rows")
    p.add_argument("--output", default="data/text_nsfw_dataset.csv")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    from datasets import load_dataset  # heavy import, keep local

    rng = random.Random(args.seed)
    stream = load_dataset("google/civil_comments", split="train", streaming=True)
    positives, negatives = [], []
    for i, row in enumerate(stream):
        if i >= args.max_rows or (len(positives) >= args.per_class and len(negatives) >= args.per_class):
            break
        text = (row["text"] or "").strip()
        if not text or len(text) > 1000:
            continue
        explicit = max(row["sexual_explicit"], row["obscene"])
        if explicit >= 0.5 and len(positives) < args.per_class:
            positives.append(text)
        elif explicit < 0.1 and row["toxicity"] < 0.1 and len(negatives) < args.per_class and rng.random() < 0.05:
            negatives.append(text)
        if i and i % 100_000 == 0:
            logger.info("streamed %d rows: %d explicit, %d safe", i, len(positives), len(negatives))

    n = min(len(positives), len(negatives))
    rows = [(t, 1) for t in positives[:n]] + [(t, 0) for t in negatives[:n]]
    rng.shuffle(rows)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["text", "label"])
        w.writerows(rows)
    logger.info("Wrote %d rows (%d per class) to %s", len(rows), n, args.output)


if __name__ == "__main__":
    main()
