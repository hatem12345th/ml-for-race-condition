"""Detection and line-level localization metrics for race condition models."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_detection_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_prob: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Compute binary classification metrics, guarding single-class AUC edge cases."""
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be non-empty sequences of equal length")
    if y_prob is not None and len(y_prob) != len(y_true):
        raise ValueError("y_prob must match the length of y_true")

    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "roc_auc": None,
        "pr_auc": None,
    }

    if y_prob is not None and len(set(y_true)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        metrics["pr_auc"] = float(average_precision_score(y_true, y_prob))

    return metrics


def compute_line_localization_metrics(
    true_lines: Sequence[int],
    pred_lines: Sequence[int],
    k: int = 5,
) -> dict[str, float]:
    """Compute set-based IoU, precision, recall, F1, and top-k hit for race lines."""
    if k <= 0:
        raise ValueError("k must be a positive integer")

    true_set = set(true_lines)
    pred_set = set(pred_lines)
    top_k_set = set(list(pred_lines)[:k])

    if not true_set and not pred_set:
        return {"iou": 1.0, "precision": 1.0, "recall": 1.0, "f1": 1.0, "top_k_hit": 1.0}
    if not true_set or not pred_set:
        return {"iou": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "top_k_hit": 0.0}

    intersection = len(true_set & pred_set)
    union = len(true_set | pred_set)
    precision = intersection / len(pred_set)
    recall = intersection / len(true_set)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    top_k_hit = 1.0 if (true_set & top_k_set) else 0.0

    return {
        "iou": intersection / union,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "top_k_hit": top_k_hit,
    }
