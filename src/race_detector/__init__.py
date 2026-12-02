"""Core package for ML-based race condition and data race detection."""

from race_detector.cnn_train import CodeVocabulary, RaceTextCNN, tokenize_code, train_cnn
from race_detector.config import AppConfig, CNNConfig, HybridConfig, load_config, set_seed
from race_detector.features import extract_concurrency_features
from race_detector.hybrid import (
    export_cloud_bundle,
    import_cloud_results,
    verify_bundle_manifest,
)
from race_detector.metrics import compute_detection_metrics, compute_line_localization_metrics
from race_detector.schema import (
    RaceSample,
    deduplicate_samples,
    normalize_code_for_hash,
    read_samples_jsonl,
    write_samples_jsonl,
)
from race_detector.split import group_stratified_split

__all__ = [
    "AppConfig",
    "CNNConfig",
    "CodeVocabulary",
    "HybridConfig",
    "RaceSample",
    "RaceTextCNN",
    "compute_detection_metrics",
    "compute_line_localization_metrics",
    "deduplicate_samples",
    "export_cloud_bundle",
    "extract_concurrency_features",
    "group_stratified_split",
    "import_cloud_results",
    "load_config",
    "normalize_code_for_hash",
    "read_samples_jsonl",
    "set_seed",
    "tokenize_code",
    "train_cnn",
    "verify_bundle_manifest",
    "write_samples_jsonl",
]
