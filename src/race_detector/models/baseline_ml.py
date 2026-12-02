"""Classical ML baseline: TF-IDF + static concurrency features + RandomForest."""

from __future__ import annotations

import json
import pickle
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer

from race_detector.config import AppConfig, set_seed
from race_detector.features import extract_concurrency_features
from race_detector.metrics import compute_detection_metrics
from race_detector.schema import RaceSample, read_samples_jsonl


class ClassicalRaceBaseline:
    """Combines character/token TF-IDF with domain concurrency features."""

    def __init__(
        self,
        max_features: int = 5000,
        ngram_range: tuple[int, int] = (1, 2),
        classifier_name: str = "random_forest",
        n_estimators: int = 200,
        seed: int = 42,
    ) -> None:
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            token_pattern=r"[A-Za-z_]\w*|\d+|==|!=|<=|>=|&&|\|\||->|::|[^\s]",
        )
        self.feature_names: list[str] = []
        if classifier_name == "hist_gbdt":
            self.clf: Any = HistGradientBoostingClassifier(
                max_iter=n_estimators, random_state=seed
            )
            self._needs_dense = True
        else:
            self.clf = RandomForestClassifier(
                n_estimators=n_estimators,
                class_weight="balanced",
                random_state=seed,
                n_jobs=-1,
            )
            self._needs_dense = False

    def _static_matrix(self, codes: Sequence[str]) -> np.ndarray:
        rows = [extract_concurrency_features(c) for c in codes]
        if not self.feature_names and rows:
            self.feature_names = sorted(rows[0].keys())
        return np.array([[r[k] for k in self.feature_names] for r in rows], dtype=np.float32)

    def fit(self, samples: Sequence[RaceSample]) -> "ClassicalRaceBaseline":
        codes = [s.code for s in samples]
        labels = np.array([s.label for s in samples], dtype=np.int64)
        tfidf_mat = self.vectorizer.fit_transform(codes)
        static_mat = self._static_matrix(codes)
        X = hstack([tfidf_mat, csr_matrix(static_mat)])
        if self._needs_dense:
            X = X.toarray()
        self.clf.fit(X, labels)
        return self

    def predict_proba(self, codes: Sequence[str]) -> list[float]:
        tfidf_mat = self.vectorizer.transform(codes)
        static_mat = self._static_matrix(codes)
        X = hstack([tfidf_mat, csr_matrix(static_mat)])
        if self._needs_dense:
            X = X.toarray()
        probs = self.clf.predict_proba(X)
        if probs.shape[1] == 1:
            return [float(self.clf.classes_[0])] * len(codes)
        pos_idx = list(self.clf.classes_).index(1)
        return [float(p) for p in probs[:, pos_idx]]

    def save(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str | Path) -> "ClassicalRaceBaseline":
        with Path(path).open("rb") as f:
            return pickle.load(f)


def train_baseline(
    config: AppConfig,
    data_dir: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Train and evaluate the classical TF-IDF + concurrency-feature baseline."""
    set_seed(config.project.seed)
    data_path = Path(data_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    train_samples = read_samples_jsonl(data_path / "train.jsonl")
    val_samples = read_samples_jsonl(data_path / "val.jsonl")
    test_samples = read_samples_jsonl(data_path / "test.jsonl")

    model = ClassicalRaceBaseline(
        max_features=config.baseline.tfidf_max_features,
        ngram_range=config.baseline.ngram_range,
        classifier_name=config.baseline.classifier,
        n_estimators=config.baseline.n_estimators,
        seed=config.project.seed,
    ).fit(train_samples)

    val_probs = model.predict_proba([s.code for s in val_samples])
    val_preds = [1 if p >= 0.5 else 0 for p in val_probs]
    val_metrics = compute_detection_metrics([s.label for s in val_samples], val_preds, val_probs)

    test_probs = model.predict_proba([s.code for s in test_samples])
    test_preds = [1 if p >= 0.5 else 0 for p in test_probs]
    test_metrics = compute_detection_metrics([s.label for s in test_samples], test_preds, test_probs)

    model.save(out_path / "baseline_model.pkl")
    summary = {
        "model_type": f"tfidf_{config.baseline.classifier}",
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
    (out_path / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
