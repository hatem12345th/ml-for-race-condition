"""Calibrated multi-model probability ensemble for race condition detection."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from race_detector.metrics import compute_detection_metrics


class CalibratedEnsemble:
    """Weighted probability combiner with validation-calibrated threshold."""

    def __init__(
        self,
        weights: Mapping[str, float] | None = None,
        threshold: float = 0.5,
    ) -> None:
        self.weights = dict(weights) if weights is not None else {}
        self.threshold = float(threshold)

    def combine_probabilities(self, model_probs: Mapping[str, Sequence[float]]) -> list[float]:
        """Compute weighted average race probabilities across available models."""
        if not model_probs:
            raise ValueError("model_probs must contain at least one model")

        names = list(model_probs.keys())
        n = len(model_probs[names[0]])
        raw_weights = np.array([self.weights.get(name, 1.0) for name in names], dtype=np.float64)
        if raw_weights.sum() <= 0:
            raw_weights = np.ones(len(names), dtype=np.float64)
        norm_weights = raw_weights / raw_weights.sum()

        stacked = np.vstack([np.asarray(model_probs[name], dtype=np.float64) for name in names])
        if stacked.shape[1] != n:
            raise ValueError("All model probability sequences must have identical length")
        combined = np.sum(norm_weights[:, None] * stacked, axis=0)
        return [float(p) for p in combined]

    def calibrate_threshold(
        self,
        model_probs: Mapping[str, Sequence[float]],
        y_true: Sequence[int],
    ) -> float:
        """Select the validation probability threshold maximizing binary F1."""
        probs = self.combine_probabilities(model_probs)
        best_thresh = 0.5
        best_f1 = -1.0
        for candidate in np.linspace(0.25, 0.75, 21):
            preds = [1 if p >= candidate else 0 for p in probs]
            f1 = compute_detection_metrics(y_true, preds, probs)["f1"]
            if f1 > best_f1:
                best_f1 = f1
                best_thresh = float(candidate)
        self.threshold = best_thresh
        return self.threshold

    def evaluate(
        self,
        model_probs: Mapping[str, Sequence[float]],
        y_true: Sequence[int],
    ) -> dict[str, Any]:
        """Return detection metrics using the calibrated threshold."""
        probs = self.combine_probabilities(model_probs)
        preds = [1 if p >= self.threshold else 0 for p in probs]
        metrics = compute_detection_metrics(y_true, preds, probs)
        metrics["threshold"] = self.threshold
        return metrics
