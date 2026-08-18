"""Evaluation metrics.

Accuracy alone is misleading on EuroSAT because the classes are imbalanced
(~2,000-3,000 images per class), so macro-F1 is reported alongside it. Macro-F1
weights every class equally regardless of size, which surfaces poor performance
on the smaller classes that accuracy would otherwise hide.
"""

from __future__ import annotations

from collections.abc import Sequence

from sklearn.metrics import accuracy_score, classification_report, f1_score


def evaluate(y_true: Sequence[int], y_pred: Sequence[int]) -> dict[str, float]:
    """Headline metrics: accuracy and macro-F1."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
    }


def per_class_report(
    y_true: Sequence[int], y_pred: Sequence[int], classes: Sequence[str]
) -> str:
    """Full per-class precision/recall/F1 table for the write-up."""
    return classification_report(
        y_true, y_pred, target_names=list(classes), digits=4, zero_division=0
    )
