"""Import Kaggle/Colab GPU training results locally and recompute evaluation metrics."""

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
from race_detector.hybrid import import_cloud_results  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for importing downloaded cloud GPU results."""
    parser = argparse.ArgumentParser(description="Import Kaggle/Colab transformer results.")
    parser.add_argument("--config", type=Path, default=ROOT_DIR / "configs" / "default.yaml")
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Path to downloaded transformer_results.zip or extracted results directory",
    )
    parser.add_argument("--dest-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    """Import cloud predictions and print locally verified test metrics."""
    args = parse_args()
    cfg = load_config(args.config)
    dest_dir = args.dest_dir or cfg.hybrid.cloud_results_dir
    summary = import_cloud_results(source_path=args.source, dest_dir=dest_dir)
    print(f"Imported cloud results into {dest_dir}:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
