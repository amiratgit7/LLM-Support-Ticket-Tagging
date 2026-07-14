"""Evaluation metrics for top-K ticket tagging.

Because the classifier outputs a *ranked* list of tags, two complementary
metrics matter:

* **Top-1 accuracy** — did the highest-ranked tag match the gold label?
* **Top-3 accuracy (hit rate)** — was the gold label anywhere in the top-3?

Plus macro precision / recall / F1 over the top-1 prediction, which reveal
per-class strengths and weaknesses on this balanced taxonomy.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from . import config


def evaluate_predictions(gold: list[str], ranked_preds: list[list[dict]]) -> dict:
    """Compute metrics from gold labels and ranked prediction lists."""
    top1 = [preds[0]["tag"] if preds else None for preds in ranked_preds]
    top3_hit = [
        gold_label in [p["tag"] for p in preds]
        for gold_label, preds in zip(gold, ranked_preds)
    ]

    return {
        "n": len(gold),
        "top1_accuracy": float(np.mean([g == p for g, p in zip(gold, top1)])),
        "top3_accuracy": float(np.mean(top3_hit)),
        "precision_macro": float(precision_score(gold, top1, labels=config.CATEGORIES,
                                                  average="macro", zero_division=0)),
        "recall_macro": float(recall_score(gold, top1, labels=config.CATEGORIES,
                                            average="macro", zero_division=0)),
        "f1_macro": float(f1_score(gold, top1, labels=config.CATEGORIES,
                                   average="macro", zero_division=0)),
    }


def confusion(gold: list[str], ranked_preds: list[list[dict]]) -> np.ndarray:
    """Top-1 confusion matrix over the taxonomy."""
    top1 = [preds[0]["tag"] if preds else config.CATEGORIES[0] for preds in ranked_preds]
    return confusion_matrix(gold, top1, labels=config.CATEGORIES)


def format_metrics(metrics: dict) -> str:
    order = ["top1_accuracy", "top3_accuracy", "precision_macro", "recall_macro", "f1_macro"]
    return "\n".join(f"  {k:<16}: {metrics[k]:.4f}" for k in order if k in metrics)
