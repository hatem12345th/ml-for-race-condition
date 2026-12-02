"""Export processed splits, config, and training code into an uploadable Kaggle/Colab bundle."""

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
from race_detector.hybrid import export_cloud_bundle  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for exporting the cloud training bundle."""
    parser = argparse.ArgumentParser(description="Export local splits/code for Kaggle or Colab GPU.")
    parser.add_argument("--config", type=Path, default=ROOT_DIR / "configs" / "default.yaml")
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--bundle-dir", type=Path, default=None)
    parser.add_argument("--archive", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    """Build cloud bundle directory + zip archive with SHA-256 manifest."""
    args = parse_args()
    cfg = load_config(args.config)
    manifest = export_cloud_bundle(
        processed_dir=args.processed_dir or cfg.paths.processed_dir,
        config_path=args.config,
        bundle_dir=args.bundle_dir or cfg.hybrid.bundle_dir,
        archive_path=args.archive or cfg.hybrid.bundle_archive,
        project_root=ROOT_DIR,
    )
    print("Exported cloud bundle:")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
