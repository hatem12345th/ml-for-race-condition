"""Configuration loading, validation, and deterministic seed setup."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
import yaml
from pydantic import BaseModel, Field, model_validator


class ProjectConfig(BaseModel):
    """High-level project scope metadata."""

    name: str
    track: str
    language_scope: list[str]
    concurrency_models: list[str]
    seed: int = Field(ge=0)


class PathsConfig(BaseModel):
    """Workspace-relative data and output directory paths."""

    raw_dir: Path
    processed_dir: Path
    results_dir: Path


class SplitConfig(BaseModel):
    """Train/validation/test group-split ratios and deduplication policy."""

    train_ratio: float = Field(gt=0.0, lt=1.0)
    val_ratio: float = Field(gt=0.0, lt=1.0)
    test_ratio: float = Field(gt=0.0, lt=1.0)
    deduplicate: bool = True

    @model_validator(mode="after")
    def validate_ratios_sum_to_one(self) -> "SplitConfig":
        """Ensure train, validation, and test ratios sum to 1.0."""
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Split ratios must sum to 1.0, got {total:.6f}")
        return self


class BaselineConfig(BaseModel):
    """Hyperparameters for the classical TF-IDF + feature baseline."""

    tfidf_max_features: int = Field(gt=0)
    ngram_range: tuple[int, int]
    classifier: str
    n_estimators: int = Field(gt=0)


class CNNConfig(BaseModel):
    """Hyperparameters for the lightweight 1D TextCNN code classifier."""

    max_vocab_size: int = Field(default=10000, gt=0)
    min_freq: int = Field(default=2, ge=1)
    max_length: int = Field(default=512, gt=0)
    embed_dim: int = Field(default=64, gt=0)
    num_filters: int = Field(default=64, gt=0)
    kernel_sizes: list[int] = Field(default_factory=lambda: [3, 5, 7])
    dropout: float = Field(default=0.3, ge=0.0, lt=1.0)
    batch_size: int = Field(default=16, gt=0)
    learning_rate: float = Field(default=1e-3, gt=0.0)
    epochs: int = Field(default=10, gt=0)


class TransformerConfig(BaseModel):
    """Hyperparameters for pretrained code transformer fine-tuning."""

    model_name: str
    max_length: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    grad_accum_steps: int = Field(default=1, gt=0)
    learning_rate: float = Field(gt=0.0)
    warmup_ratio: float = Field(default=0.1, ge=0.0, lt=1.0)
    epochs: int = Field(gt=0)
    weight_decay: float = Field(ge=0.0)
    fp16: bool = True


class HybridConfig(BaseModel):
    """Paths and settings for local-to-cloud GPU bundle exchange."""

    platform: str = "kaggle_or_colab"
    bundle_dir: Path = Path("results/cloud_bundle")
    bundle_archive: Path = Path("results/cloud_bundle.zip")
    cloud_results_dir: Path = Path("results/transformer")


class AppConfig(BaseModel):
    """Top-level validated experiment configuration."""

    project: ProjectConfig
    paths: PathsConfig
    split: SplitConfig
    baseline: BaselineConfig
    cnn: CNNConfig = Field(default_factory=CNNConfig)
    transformer: TransformerConfig
    hybrid: HybridConfig = Field(default_factory=HybridConfig)


def load_config(path: str | Path) -> AppConfig:
    """Load and validate a YAML configuration file into an AppConfig."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as f:
        raw_data = yaml.safe_load(f)
    if not isinstance(raw_data, dict):
        raise ValueError(f"Expected mapping in config file {config_path}")
    return AppConfig.model_validate(raw_data)


def set_seed(seed: int) -> None:
    """Set RNG seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
