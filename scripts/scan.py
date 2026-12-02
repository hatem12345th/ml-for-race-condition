"""CLI to scan a local source file or directory for race condition risk & suspect lines."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from race_detector.config import load_config
from race_detector.inference.scanner import scan_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Scan source files for race condition risk.")
    parser.add_argument("target", help="File or directory to scan")
    parser.add_argument("--config", default=str(ROOT_DIR / "configs" / "default.yaml"))
    parser.add_argument("--results-dir", default=str(ROOT_DIR / "results"))
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    cfg = load_config(args.config)
    reports = scan_path(args.target, config=cfg, results_dir=args.results_dir, top_k=args.top_k)
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
