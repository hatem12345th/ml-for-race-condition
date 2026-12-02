"""Tests for configuration loading, validation, and seed determinism."""

from pathlib import Path

import numpy as np
import pytest
import torch

from race_detector.config import SplitConfig, load_config, set_seed


def test_load_default_config() -> None:
    cfg = load_config(Path("configs/default.yaml"))
    assert cfg.project.name == "ml-for-race-condition"
    assert cfg.project.track == "track_a_code_lm_and_static_baseline"
    assert cfg.split.train_ratio == pytest.approx(0.70)
    assert cfg.transformer.model_name == "microsoft/codebert-base"


def test_split_config_rejects_invalid_sum() -> None:
    with pytest.raises(ValueError, match="sum to 1.0"):
        SplitConfig(train_ratio=0.7, val_ratio=0.2, test_ratio=0.2)


def test_set_seed_determinism() -> None:
    set_seed(123)
    a_np = np.random.rand(4)
    a_torch = torch.rand(4)
    set_seed(123)
    b_np = np.random.rand(4)
    b_torch = torch.rand(4)
    assert np.allclose(a_np, b_np)
    assert torch.allclose(a_torch, b_torch)
