"""Train and benchmark Part 2 models (Baseline ML, TextCNN+CAM, ConcurrencyGNN, Ensemble) on CPU."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from race_detector.cnn_train import CodeVocabulary, RaceTextCNN, train_cnn
from race_detector.config import load_config
from race_detector.metrics import compute_line_localization_metrics
from race_detector.models.baseline_ml import ClassicalRaceBaseline, train_baseline
from race_detector.models.cnn_cam import localize_race_lines_cam
from race_detector.models.ensemble import CalibratedEnsemble
from race_detector.models.gnn_model import ConcurrencyGNN, predict_gnn_sample, train_gnn
from race_detector.schema import read_samples_jsonl


def main() -> None:
    cfg = load_config(ROOT_DIR / "configs" / "default.yaml")
    data_dir = ROOT_DIR / cfg.paths.processed_dir
    results_dir = ROOT_DIR / cfg.paths.results_dir

    print("1/4 Training Classical Baseline (TF-IDF + Concurrency Features + RF)...")
    baseline_res = train_baseline(cfg, data_dir, results_dir / "baseline")

    print("2/4 Training TextCNN + 1D CAM...")
    cnn_res = train_cnn(cfg, data_dir, results_dir / "cnn", epochs_override=8)

    print("3/4 Training ConcurrencyGNN (AST & Lock-Scope Graph)...")
    gnn_res = train_gnn(cfg, data_dir, results_dir / "gnn", epochs_override=12)

    print("4/4 Evaluating CAM Localization & Calibrated Ensemble...")
    val_samples = read_samples_jsonl(data_dir / "val.jsonl")
    test_samples = read_samples_jsonl(data_dir / "test.jsonl")

    baseline_model = ClassicalRaceBaseline.load(results_dir / "baseline" / "baseline_model.pkl")
    vocab = CodeVocabulary.load(results_dir / "cnn" / "vocab.json")
    cnn_model = RaceTextCNN(
        vocab_size=len(vocab),
        embed_dim=cfg.cnn.embed_dim,
        num_filters=cfg.cnn.num_filters,
        kernel_sizes=cfg.cnn.kernel_sizes,
        dropout=cfg.cnn.dropout,
        pad_id=vocab.pad_id,
    )
    cnn_model.load_state_dict(torch.load(results_dir / "cnn" / "best_cnn.pt", map_location="cpu", weights_only=True))

    gnn_model = ConcurrencyGNN(in_features=12, hidden_dim=32, dropout=0.2)
    gnn_model.load_state_dict(torch.load(results_dir / "gnn" / "gnn_model.pt", map_location="cpu", weights_only=True))

    val_probs = {
        "baseline": baseline_model.predict_proba([s.code for s in val_samples]),
        "cnn_cam": [localize_race_lines_cam(cnn_model, vocab, s.code, cfg.cnn.max_length)["prob_race"] for s in val_samples],
        "gnn": [predict_gnn_sample(gnn_model, s.code)["prob_race"] for s in val_samples],
    }
    test_probs = {
        "baseline": baseline_model.predict_proba([s.code for s in test_samples]),
        "cnn_cam": [],
        "gnn": [predict_gnn_sample(gnn_model, s.code)["prob_race"] for s in test_samples],
    }

    cam_ious: list[float] = []
    cam_hits: list[float] = []
    for s in test_samples:
        cam_out = localize_race_lines_cam(cnn_model, vocab, s.code, cfg.cnn.max_length, top_k=3)
        test_probs["cnn_cam"].append(cam_out["prob_race"])
        if s.race_lines:
            loc = compute_line_localization_metrics(
                s.race_lines, cam_out["pred_race_lines"][: max(1, len(s.race_lines))], k=3
            )
            cam_ious.append(loc["iou"])
            cam_hits.append(loc["top_k_hit"])

    ensemble = CalibratedEnsemble(weights={"baseline": 1.0, "cnn_cam": 1.0, "gnn": 1.2})
    ensemble.calibrate_threshold(val_probs, [s.label for s in val_samples])
    ens_test = ensemble.evaluate(test_probs, [s.label for s in test_samples])

    summary: dict[str, Any] = {
        "dataset": {
            "train": len(read_samples_jsonl(data_dir / "train.jsonl")),
            "val": len(val_samples),
            "test": len(test_samples),
        },
        "models": {
            "baseline_rf": baseline_res["test_metrics"],
            "text_cnn": cnn_res["test_metrics"],
            "concurrency_gnn": gnn_res["test_metrics"],
            "ensemble": ens_test,
        },
        "localization": {
            "cnn_cam": {
                "mean_iou": float(np.mean(cam_ious)) if cam_ious else 0.0,
                "top_3_hit": float(np.mean(cam_hits)) if cam_hits else 0.0,
            },
            "concurrency_gnn": gnn_res["test_localization"],
        },
    }
    (results_dir / "part2_benchmark.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Plot comparison
    names = ["Baseline RF", "TextCNN", "ConcurrencyGNN", "Ensemble"]
    keys = ["baseline_rf", "text_cnn", "concurrency_gnn", "ensemble"]
    accs = [summary["models"][k]["accuracy"] for k in keys]
    f1s = [summary["models"][k]["f1"] for k in keys]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    x = np.arange(len(names))
    w = 0.35
    axes[0].bar(x - w / 2, accs, w, label="Accuracy", color="#3b82f6")
    axes[0].bar(x + w / 2, f1s, w, label="F1", color="#10b981")
    axes[0].set_xticks(x, names, rotation=15)
    axes[0].set_ylim(0, 1.1)
    axes[0].set_title("Detection Performance (Test Split)")
    axes[0].legend()

    loc_names = ["TextCNN CAM", "ConcurrencyGNN"]
    ious = [summary["localization"]["cnn_cam"]["mean_iou"], summary["localization"]["concurrency_gnn"]["mean_iou"]]
    hits = [summary["localization"]["cnn_cam"]["top_3_hit"], summary["localization"]["concurrency_gnn"]["top_3_hit"]]
    lx = np.arange(len(loc_names))
    axes[1].bar(lx - w / 2, ious, w, label="Line IoU", color="#f59e0b")
    axes[1].bar(lx + w / 2, hits, w, label="Top-3 Hit", color="#8b5cf6")
    axes[1].set_xticks(lx, loc_names)
    axes[1].set_ylim(0, 1.1)
    axes[1].set_title("Line-Level Localization")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(results_dir / "part2_comparison.png", dpi=150, bbox_inches="tight")
    print("Benchmark summary saved to:", results_dir / "part2_benchmark.json")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
