"""Fine-tune DistilBERT as a binary explicit-text classifier (0 = safe, 1 = explicit).

    python -m ai_pipelines.prepare_text_dataset          # builds data/text_nsfw_dataset.csv
    python -m ai_pipelines.distilbert_tuning --epochs 2

The held-out test split is written to data/text_test.csv for ai_pipelines/evaluate.py.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("distilbert_tuning")

BASE_MODEL = "distilbert-base-uncased"


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default=os.getenv("TEXT_DATASET_CSV", "data/text_nsfw_dataset.csv"))
    p.add_argument("--output-dir", default=os.getenv("TEXT_MODEL_DIR", "models/distilbert_nsfw"))
    p.add_argument("--test-csv", default="data/text_test.csv")
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-length", type=int, default=128)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="binary", zero_division=0)
    return {"accuracy": accuracy_score(labels, preds), "precision": precision, "recall": recall, "f1": f1}


def main(argv=None):
    args = parse_args(argv)
    if not os.path.exists(args.dataset):
        logger.error("Dataset %s not found. Run `python -m ai_pipelines.prepare_text_dataset` first "
                     "or pass --dataset with a CSV of text,label columns.", args.dataset)
        return 1

    from datasets import Dataset
    from transformers import (
        DataCollatorWithPadding,
        DistilBertForSequenceClassification,
        DistilBertTokenizerFast,
        Trainer,
        TrainingArguments,
    )

    df = pd.read_csv(args.dataset).dropna(subset=["text", "label"])
    df["label"] = df["label"].astype(int)
    train_df, rest = train_test_split(df, test_size=0.3, stratify=df["label"], random_state=args.seed)
    val_df, test_df = train_test_split(rest, test_size=0.5, stratify=rest["label"], random_state=args.seed)
    os.makedirs(os.path.dirname(args.test_csv) or ".", exist_ok=True)
    test_df.to_csv(args.test_csv, index=False)
    val_df.to_csv(args.test_csv.replace("test", "val"), index=False)
    logger.info("Split sizes: train=%d val=%d test=%d", len(train_df), len(val_df), len(test_df))

    tokenizer = DistilBertTokenizerFast.from_pretrained(BASE_MODEL)
    model = DistilBertForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=2, id2label={0: "safe", 1: "explicit"}, label2id={"safe": 0, "explicit": 1})

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=args.max_length)

    train_ds = Dataset.from_pandas(train_df[["text", "label"]], preserve_index=False).map(tokenize, batched=True)
    val_ds = Dataset.from_pandas(val_df[["text", "label"]], preserve_index=False).map(tokenize, batched=True)

    training_args = TrainingArguments(
        output_dir="results/distilbert",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        learning_rate=args.lr,
        warmup_ratio=0.1,
        weight_decay=0.01,
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        seed=args.seed,
        report_to=[],
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )

    logger.info("Training...")
    trainer.train()
    metrics = trainer.evaluate()
    logger.info("Validation metrics: %s", metrics)

    os.makedirs(args.output_dir, exist_ok=True)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    logger.info("Model and tokenizer saved to %s", args.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
