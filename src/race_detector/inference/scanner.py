"""Local file and directory scanner combining trained models and lock-scope analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from race_detector.cnn_train import CodeVocabulary, RaceTextCNN
from race_detector.config import AppConfig
from race_detector.models.baseline_ml import ClassicalRaceBaseline
from race_detector.models.cnn_cam import localize_race_lines_cam
from race_detector.models.ensemble import CalibratedEnsemble
from race_detector.models.gnn_model import ConcurrencyGNN, predict_gnn_sample
from race_detector.representations.ast_graph import build_concurrency_graph

SUPPORTED_EXTENSIONS = {".c", ".cpp", ".cc", ".h", ".hpp", ".py", ".go", ".java", ".js", ".ts", ".tsx", ".jsx"}


def scan_code_snippet(
    code: str,
    config: AppConfig,
    results_dir: str | Path = "results",
    top_k: int = 3,
) -> dict[str, Any]:
    """Analyze a single source string with available Part 2 models and AST lock-scope checks."""
    res_path = Path(results_dir)
    graph = build_concurrency_graph(code)
    model_probs: dict[str, float] = {}
    suspect_lines: list[int] = []

    baseline_pkl = res_path / "baseline" / "baseline_model.pkl"
    if baseline_pkl.is_file():
        baseline = ClassicalRaceBaseline.load(baseline_pkl)
        model_probs["baseline"] = baseline.predict_proba([code])[0]

    cnn_ckpt = res_path / "cnn" / "best_cnn.pt"
    cnn_vocab = res_path / "cnn" / "vocab.json"
    if cnn_ckpt.is_file() and cnn_vocab.is_file():
        vocab = CodeVocabulary.load(cnn_vocab)
        cnn = RaceTextCNN(
            vocab_size=len(vocab),
            embed_dim=config.cnn.embed_dim,
            num_filters=config.cnn.num_filters,
            kernel_sizes=config.cnn.kernel_sizes,
            dropout=config.cnn.dropout,
            pad_id=vocab.pad_id,
        )
        cnn.load_state_dict(torch.load(cnn_ckpt, map_location="cpu", weights_only=True))
        cam_out = localize_race_lines_cam(cnn, vocab, code, max_length=config.cnn.max_length, top_k=top_k)
        model_probs["cnn_cam"] = cam_out["prob_race"]
        suspect_lines.extend(cam_out["pred_race_lines"])

    gnn_ckpt = res_path / "gnn" / "gnn_model.pt"
    if gnn_ckpt.is_file():
        gnn = ConcurrencyGNN(in_features=12, hidden_dim=32, dropout=0.2)
        gnn.load_state_dict(torch.load(gnn_ckpt, map_location="cpu", weights_only=True))
        gnn_out = predict_gnn_sample(gnn, code, top_k=top_k)
        model_probs["gnn"] = gnn_out["prob_race"]
        suspect_lines = gnn_out["pred_race_lines"] or suspect_lines

    if model_probs:
        ensemble = CalibratedEnsemble(weights={"baseline": 1.0, "cnn_cam": 1.0, "gnn": 1.2})
        risk_score = ensemble.combine_probabilities({k: [v] for k, v in model_probs.items()})[0]
    else:
        # Structural fallback when no checkpoints exist yet
        unlocked_writes = float(graph.node_features[:, 10].sum())
        check_then_act = float(graph.node_features[:, 11].sum())
        risk_score = min(0.95, 0.25 * unlocked_writes + 0.35 * check_then_act)

    # Deduplicate suspect lines preserving priority order
    ordered_lines: list[int] = []
    for ln in suspect_lines:
        if ln not in ordered_lines:
            ordered_lines.append(ln)

    unlocked_lines = [
        idx + 1 for idx in range(len(graph.line_numbers)) if graph.node_features[idx, 10] > 0
    ]

    return {
        "risk_score": round(float(risk_score), 4),
        "predicted_label": 1 if risk_score >= 0.5 else 0,
        "model_probabilities": {k: round(v, 4) for k, v in model_probs.items()},
        "suspect_lines": ordered_lines[:top_k],
        "unlocked_write_lines": unlocked_lines,
        "shared_vars": graph.shared_vars,
    }


def scan_path(
    target: str | Path,
    config: AppConfig,
    results_dir: str | Path = "results",
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Scan a source file or directory recursively and return per-file race reports."""
    target_path = Path(target)
    if target_path.is_file():
        files = [target_path]
    elif target_path.is_dir():
        files = sorted(
            p for p in target_path.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
    else:
        raise FileNotFoundError(f"Target path not found: {target_path}")

    reports: list[dict[str, Any]] = []
    for file_path in files:
        code = file_path.read_text(encoding="utf-8", errors="ignore")
        if not code.strip():
            continue
        report = scan_code_snippet(code, config=config, results_dir=results_dir, top_k=top_k)
        report["file_path"] = str(file_path)
        reports.append(report)
    return reports
