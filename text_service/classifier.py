"""Explicit-text classifier: fine-tuned DistilBERT, with a keyword fallback when no model is trained."""
from __future__ import annotations

import logging
import os
import re

logger = logging.getLogger("text_service.classifier")

# Fallback lexicon. Matched as whole words (with common suffixes), so "Sussex" or
# "Dickens" do not trigger, unlike a plain substring search.
EXPLICIT_TERMS = [
    "porn", "porno", "pornography", "nude", "nudes", "naked", "sex", "sexy", "sexual", "fuck", "fucking",
    "fucked", "shit", "bitch", "dick", "cock", "pussy", "cunt", "slut", "whore", "tits", "boobs", "blowjob",
    "handjob", "masturbate", "masturbation", "orgasm", "horny", "nsfw", "xxx", "anal", "cum", "dildo",
]
_TERM_RE = re.compile(r"\b(" + "|".join(map(re.escape, EXPLICIT_TERMS)) + r")(s|es|ed|ing)?\b", re.IGNORECASE)
KEYWORD_WEIGHT = 0.35  # confidence added per distinct explicit term


def keyword_score(text: str) -> float:
    found = {m.group(1).lower() for m in _TERM_RE.finditer(text)}
    return min(len(found) * KEYWORD_WEIGHT, 1.0)


def default_model_dir() -> str:
    return os.getenv("TEXT_MODEL_DIR") or os.path.join(os.getenv("MODEL_DIR", "models"), "distilbert_nsfw")


class TextClassifier:
    def __init__(self, model_dir: str | None = None, max_length: int = 256):
        self.max_length = max_length
        self.model = None
        self.tokenizer = None
        self.model_version = "keyword-fallback"
        model_dir = model_dir or default_model_dir()

        if os.path.isdir(model_dir) and os.path.exists(os.path.join(model_dir, "config.json")):
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._torch = torch
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device).eval()
            self.model_version = f"distilbert-{os.path.basename(os.path.normpath(model_dir))}"
            logger.info("Loaded text model from %s", model_dir)
        else:
            logger.warning("No fine-tuned text model at %s; using keyword fallback. "
                           "Train one with `python -m ai_pipelines.distilbert_tuning`.", model_dir)

    @property
    def model_loaded(self) -> bool:
        return self.model is not None

    def analyze_batch(self, texts: list[str]) -> list[dict]:
        results: list[dict | None] = [None] * len(texts)
        todo = []
        for i, text in enumerate(texts):
            if not text.strip():
                results[i] = {"confidence": 0.0, "model_version": self.model_version}
            else:
                todo.append(i)

        if self.model is None:
            for i in todo:
                results[i] = {"confidence": round(keyword_score(texts[i]), 4), "model_version": self.model_version}
            return results

        if todo:
            torch = self._torch
            inputs = self.tokenizer([texts[i] for i in todo], return_tensors="pt", truncation=True,
                                    padding=True, max_length=self.max_length).to(self.device)
            with torch.inference_mode():
                probs = torch.softmax(self.model(**inputs).logits, dim=-1)[:, 1].cpu().tolist()
            for i, p in zip(todo, probs):
                results[i] = {"confidence": round(float(p), 4), "model_version": self.model_version}
        return results

    def analyze_text(self, text: str) -> dict:
        return self.analyze_batch([text])[0]
