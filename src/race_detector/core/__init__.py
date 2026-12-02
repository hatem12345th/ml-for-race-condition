"""Core configuration, schema, splitting, and metric primitives."""

from race_detector.config import AppConfig, BaselineConfig, CNNConfig, HybridConfig, load_config, set_seed
from race_detector.metrics import compute_detection_metrics, compute_line_localization_metrics
from race_detector.schema import (
    RaceSample,
    compute_code_hash,
    deduplicate_samples,
    normalize_code_for_hash,
    read_samples_jsonl,
    write_samples_jsonl,
)
from race_detector.split import group_stratified_split

__all__ = [
    "AppConfig",
    "BaselineConfig",
    "CNNConfig",
    "HybridConfig",
    "RaceSample",
    "compute_code_hash",
    "compute_detection_metrics",
    "compute_line_localization_metrics",
    "deduplicate_samples",
    "group_stratified_split",
    "load_config",
    "normalize_code_for_hash",
    "read_samples_jsonl",
    "set_seed",
    "write_samples_jsonl",
]
