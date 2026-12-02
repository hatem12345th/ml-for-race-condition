"""Pluggable model backends for Part 2 race condition detection and localization."""

from race_detector.cnn_train import CodeVocabulary, RaceTextCNN, train_cnn
from race_detector.models.baseline_ml import ClassicalRaceBaseline, train_baseline
from race_detector.models.cnn_cam import localize_race_lines_cam
from race_detector.models.ensemble import CalibratedEnsemble
from race_detector.models.gnn_model import ConcurrencyGNN, predict_gnn_sample, train_gnn

__all__ = [
    "CalibratedEnsemble",
    "ClassicalRaceBaseline",
    "CodeVocabulary",
    "ConcurrencyGNN",
    "RaceTextCNN",
    "localize_race_lines_cam",
    "predict_gnn_sample",
    "train_baseline",
    "train_cnn",
    "train_gnn",
]
