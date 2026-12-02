"""CLI entrypoint for training and evaluating the transformer model (cloud GPU or local)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from race_detector.config import load_config  # noqa: E402
from race_detector.transformer_train import train_transformer  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for transformer fine-tuning."""
    parser = argparse.ArgumentParser(description="Fine-tune CodeBERT/transformer on race data.")
    parser.add_argument("--config", type=Path, default=ROOT_DIR / "configs" / "default.yaml")
    parser.add_argument("--data-dir", type=Path, default=None, help="Directory with train/val/test JSONL")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory for results")
    parser.add_argument("--model-name", type=str, default=None, help="Optional HF model override")
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch count override")
    parser.add_argument("--batch-size", type=int, default=None, help="Optional batch size override")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap per split for smoke runs")
    return parser.parse_args()


def main() -> None:
    """Load config and execute transformer training + test evaluation."""
    args = parse_args()
    cfg = load_config(args.config)
    data_dir = args.data_dir or cfg.paths.processed_dir
    output_dir = args.output_dir or cfg.hybrid.cloud_results_dir

    summary = train_transformer(
        config=cfg,
        data_dir=data_dir,
        output_dir=output_dir,
        model_name_override=args.model_name,
        epochs_override=args.epochs,
        batch_size_override=args.batch_size,
        max_samples=args.max_samples,
    )
    print(json.dumps(summary["test_metrics"], indent=2))


if __name__ == "__main__":
    main()
