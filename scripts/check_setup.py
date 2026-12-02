"""Step 1 readiness check: validates config, core modules, and system hardware."""

from __future__ import annotations

import os
import platform
import shutil
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import torch  # noqa: E402

from race_detector.config import load_config, set_seed  # noqa: E402
from race_detector.data_sources import DATASET_SOURCES  # noqa: E402
from race_detector.features import extract_concurrency_features  # noqa: E402
from race_detector.metrics import compute_detection_metrics, compute_line_localization_metrics  # noqa: E402
from race_detector.schema import RaceSample, deduplicate_samples  # noqa: E402
from race_detector.split import group_stratified_split  # noqa: E402


def main() -> None:
    """Validate project configuration, environment, and Step 1 pipeline primitives."""
    config = load_config(ROOT_DIR / "configs" / "default.yaml")
    set_seed(config.project.seed)

    smoke_samples = [
        RaceSample(
            sample_id="s1",
            source="custom",
            repo_id="repo_a",
            file_path="a.c",
            language="c",
            concurrency_model="openmp",
            code="#pragma omp parallel for\nfor (int i = 0; i < n; i++) sum += a[i];",
            label=1,
            race_lines=[2],
            shared_vars=["sum"],
        ),
        RaceSample(
            sample_id="s2",
            source="custom",
            repo_id="repo_b",
            file_path="b.c",
            language="c",
            concurrency_model="openmp",
            code="#pragma omp parallel for reduction(+:sum)\nfor (int i = 0; i < n; i++) sum += a[i];",
            label=0,
        ),
        RaceSample(
            sample_id="s3",
            source="custom",
            repo_id="repo_c",
            file_path="c.c",
            language="c",
            concurrency_model="pthreads",
            code="pthread_mutex_lock(&m); shared++; pthread_mutex_unlock(&m);",
            label=0,
        ),
    ]

    deduped = deduplicate_samples(smoke_samples)
    splits = group_stratified_split(
        deduped,
        train_ratio=config.split.train_ratio,
        val_ratio=config.split.val_ratio,
        test_ratio=config.split.test_ratio,
        seed=config.project.seed,
    )
    feats = extract_concurrency_features(deduped[0].code)
    det_metrics = compute_detection_metrics([1, 0, 0], [1, 0, 0], [0.9, 0.1, 0.2])
    loc_metrics = compute_line_localization_metrics([2], [2, 3], k=5)

    print(f"Project: {config.project.name} ({config.project.track})")
    print(f"Python: {platform.python_version()} | CPUs: {os.cpu_count()} | CUDA: {torch.cuda.is_available()}")
    print(f"Compilers: gcc={shutil.which('gcc')} clang={shutil.which('clang')}")
    print(f"Configured Step 2 sources: {[src.key for src in DATASET_SOURCES]}")
    split_counts = {k: len(v) for k, v in splits.items()}
    print(
        "Smoke check passed:",
        f"splits={split_counts}",
        f"omp_parallel={feats['omp_parallel']}",
        f"f1={det_metrics['f1']:.2f}",
        f"loc_iou={loc_metrics['iou']:.2f}",
    )


if __name__ == "__main__":
    main()
