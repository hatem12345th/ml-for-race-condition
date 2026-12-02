"""Utilities for exporting datasets/code to Kaggle or Colab and importing GPU results."""

from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from race_detector.metrics import compute_detection_metrics
from race_detector.schema import read_samples_jsonl

SPLIT_FILENAMES: tuple[str, ...] = ("train.jsonl", "val.jsonl", "test.jsonl")


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file using fixed-size chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_tree_filtered(src: Path, dst: Path) -> None:
    """Copy a directory tree while excluding Python cache artifacts."""
    shutil.copytree(
        src,
        dst,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", ".pytest_cache"),
    )


def export_cloud_bundle(
    processed_dir: str | Path,
    config_path: str | Path,
    bundle_dir: str | Path,
    archive_path: str | Path | None = None,
    project_root: str | Path = ".",
) -> dict[str, Any]:
    """Package processed JSONL splits, config, and training code for Kaggle/Colab GPU runs.

    Returns the generated manifest dictionary describing split counts and file checksums.
    """
    proc_path = Path(processed_dir)
    cfg_path = Path(config_path)
    out_dir = Path(bundle_dir)
    root_path = Path(project_root)

    missing_splits = [name for name in SPLIT_FILENAMES if not (proc_path / name).is_file()]
    if missing_splits:
        raise FileNotFoundError(
            f"Missing processed split files in {proc_path}: {missing_splits}. "
            "Run Step 2 preprocessing before exporting a cloud bundle."
        )
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "data" / "processed").mkdir(parents=True, exist_ok=True)
    (out_dir / "configs").mkdir(parents=True, exist_ok=True)
    (out_dir / "scripts").mkdir(parents=True, exist_ok=True)

    split_stats: dict[str, dict[str, int]] = {}
    checksums: dict[str, str] = {}

    for filename in SPLIT_FILENAMES:
        src_file = proc_path / filename
        dst_file = out_dir / "data" / "processed" / filename
        shutil.copy2(src_file, dst_file)
        samples = read_samples_jsonl(dst_file)
        pos_count = sum(s.label for s in samples)
        split_stats[filename.removesuffix(".jsonl")] = {
            "total": len(samples),
            "positive": pos_count,
            "negative": len(samples) - pos_count,
            "repos": len({s.repo_id for s in samples}),
        }
        checksums[f"data/processed/{filename}"] = sha256_file(dst_file)

    dst_cfg = out_dir / "configs" / cfg_path.name
    shutil.copy2(cfg_path, dst_cfg)
    checksums[f"configs/{cfg_path.name}"] = sha256_file(dst_cfg)

    src_pkg = root_path / "src"
    if src_pkg.is_dir():
        _copy_tree_filtered(src_pkg, out_dir / "src")

    for script_name in ("train_transformer.py", "check_setup.py"):
        script_src = root_path / "scripts" / script_name
        if script_src.is_file():
            shutil.copy2(script_src, out_dir / "scripts" / script_name)

    for meta_file in ("pyproject.toml", "requirements.txt"):
        meta_src = root_path / meta_file
        if meta_src.is_file():
            shutil.copy2(meta_src, out_dir / meta_file)

    manifest: dict[str, Any] = {
        "config_file": f"configs/{cfg_path.name}",
        "splits": split_stats,
        "checksums": checksums,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if archive_path is not None:
        zip_path = Path(archive_path)
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for file_path in sorted(out_dir.rglob("*")):
                if file_path.is_file():
                    zf.write(file_path, arcname=file_path.relative_to(out_dir))
        manifest["archive_path"] = str(zip_path)

    return manifest


def verify_bundle_manifest(bundle_dir: str | Path) -> dict[str, Any]:
    """Verify SHA-256 checksums for all tracked files inside an extracted cloud bundle."""
    root = Path(bundle_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Bundle manifest not found: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for rel_path, expected_hash in manifest.get("checksums", {}).items():
        target = root / rel_path
        if not target.is_file():
            raise FileNotFoundError(f"Missing tracked bundle file: {target}")
        actual_hash = sha256_file(target)
        if actual_hash != expected_hash:
            raise ValueError(
                f"Checksum mismatch for {rel_path}: expected {expected_hash}, got {actual_hash}"
            )
    return manifest


def read_predictions_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load prediction records exported by cloud GPU training."""
    in_path = Path(path)
    rows: list[dict[str, Any]] = []
    with in_path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            for required in ("sample_id", "label", "pred", "prob"):
                if required not in row:
                    raise ValueError(f"Missing '{required}' at {in_path}:{line_num}")
            rows.append(row)
    return rows


def _extract_zip_safely(zip_path: Path, dest_dir: Path) -> None:
    """Extract zip archive after verifying every member stays within dest_dir."""
    resolved_dest = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            member_path = (dest_dir / member.filename).resolve()
            if resolved_dest != member_path and resolved_dest not in member_path.parents:
                raise ValueError(f"Unsafe zip member path detected: {member.filename}")
        zf.extractall(dest_dir)


def import_cloud_results(
    source_path: str | Path,
    dest_dir: str | Path,
) -> dict[str, Any]:
    """Import cloud GPU metrics and prediction files (.zip or directory) and recompute metrics."""
    src = Path(source_path)
    dst = Path(dest_dir)
    dst.mkdir(parents=True, exist_ok=True)

    if src.is_file() and src.suffix.lower() == ".zip":
        _extract_zip_safely(src, dst)
    elif src.is_dir():
        _copy_tree_filtered(src, dst)
    else:
        raise FileNotFoundError(f"Cloud results source must be a .zip file or directory: {src}")

    pred_file = dst / "test_predictions.jsonl"
    if not pred_file.is_file():
        raise FileNotFoundError(f"Expected test_predictions.jsonl inside {dst}")

    preds = read_predictions_jsonl(pred_file)
    y_true: Sequence[int] = [int(row["label"]) for row in preds]
    y_pred: Sequence[int] = [int(row["pred"]) for row in preds]
    y_prob: Sequence[float] = [float(row["prob"]) for row in preds]

    recomputed = compute_detection_metrics(y_true, y_pred, y_prob)
    summary = {
        "num_test_samples": len(preds),
        "test_metrics": recomputed,
    }
    (dst / "verified_local_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
