"""CLI entrypoint for training and evaluating the lightweight 1D TextCNN classifier."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from race_detector.cnn_train import train_cnn  # noqa: E402
from race_detector.config import load_config  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for RaceTextCNN training."""
    parser = argparse.ArgumentParser(description="Train 1D TextCNN on race condition source code.")
    parser.add_argument("--config", type=Path, default=ROOT_DIR / "configs" / "default.yaml")
    parser.add_argument("--data-dir", type=Path, default=None, help="Directory with train/val/test JSONL")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory for CNN results")
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch count override")
    parser.add_argument("--batch-size", type=int, default=None, help="Optional batch size override")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap per split")
    return parser.parse_args()


def main() -> None:
    """Load config and execute RaceTextCNN training and evaluation."""
    args = parse_args()
    cfg = load_config(args.config)
    data_dir = args.data_dir or cfg.paths.processed_dir
    output_dir = args.output_dir or (cfg.paths.results_dir / "cnn")

    summary = train_cnn(
        config=cfg,
        data_dir=data_dir,
        output_dir=output_dir,
        epochs_override=args.epochs,
        batch_size_override=args.batch_size,
        max_samples=args.max_samples,
    )
    print(json.dumps(summary["test_metrics"], indent=2))


if __name__ == "__main__":
    main()
