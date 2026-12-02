"""Tests for Part 2 architecture: representations, baseline, GNN, CAM, ensemble, and scanner."""

from __future__ import annotations

from pathlib import Path

from race_detector.config import load_config
from race_detector.inference.scanner import scan_code_snippet, scan_path
from race_detector.models.baseline_ml import train_baseline
from race_detector.models.cnn_cam import localize_race_lines_cam
from race_detector.models.ensemble import CalibratedEnsemble
from race_detector.models.gnn_model import train_gnn
from race_detector.representations.ast_graph import build_concurrency_graph
from race_detector.schema import RaceSample, write_samples_jsonl


def _make_sample(idx: int, label: int, split: str) -> RaceSample:
    if label == 1:
        code = (
            f"cur = db.get('acct_{idx}')\n"
            f"if cur >= 10:\n"
            f"    db.set('acct_{idx}', cur - 10)"
        )
        race_lines = [1, 3]
    else:
        code = (
            f"with lock:\n"
            f"    cur = db.get('acct_{idx}')\n"
            f"    if cur >= 10:\n"
            f"        db.set('acct_{idx}', cur - 10)"
        )
        race_lines = []
    return RaceSample(
        sample_id=f"{split}_{idx}",
        source="custom",
        repo_id=f"{split}_repo_{idx % 2}",
        file_path=f"src/f_{idx}.py",
        language="python",
        concurrency_model="cwe362",
        code=code,
        label=label,  # type: ignore[arg-type]
        race_lines=race_lines,
        shared_vars=["cur"],
    )


def test_ast_graph_detects_lock_scope_and_shared_vars() -> None:
    vuln_code = "bal = db.get(uid)\nif bal >= 5:\n    db.set(uid, bal - 5)"
    safe_code = "with lock:\n    bal = db.get(uid)\n    if bal >= 5:\n        db.set(uid, bal - 5)"
    vg = build_concurrency_graph(vuln_code)
    sg = build_concurrency_graph(safe_code)
    assert "bal" in vg.shared_vars
    assert vg.node_features[:, 10].sum() > 0  # unlocked write detected
    assert sg.in_lock_mask[1] is True
    assert sg.node_features[:, 10].sum() == 0


def test_part2_models_and_scanner_end_to_end(tmp_path: Path) -> None:
    cfg = load_config("configs/default.yaml")
    data_dir = tmp_path / "data"
    write_samples_jsonl([_make_sample(i, i % 2, "tr") for i in range(12)], data_dir / "train.jsonl")
    write_samples_jsonl([_make_sample(i, i % 2, "va") for i in range(6)], data_dir / "val.jsonl")
    write_samples_jsonl([_make_sample(i, i % 2, "te") for i in range(6)], data_dir / "test.jsonl")

    res_dir = tmp_path / "results"
    base_res = train_baseline(cfg, data_dir, res_dir / "baseline")
    assert base_res["test_metrics"]["accuracy"] >= 0.5

    gnn_res = train_gnn(cfg, data_dir, res_dir / "gnn", epochs_override=4)
    assert "test_localization" in gnn_res
    assert 0.0 <= gnn_res["test_metrics"]["f1"] <= 1.0

    ens = CalibratedEnsemble(weights={"baseline": 1.0, "gnn": 1.0})
    ens.calibrate_threshold({"baseline": [0.1, 0.9], "gnn": [0.2, 0.8]}, [0, 1])
    ev = ens.evaluate({"baseline": [0.1, 0.9], "gnn": [0.2, 0.8]}, [0, 1])
    assert ev["accuracy"] == 1.0

    target_file = tmp_path / "sample.py"
    target_file.write_text("bal = db.get(uid)\ndb.set(uid, bal - 1)\n", encoding="utf-8")
    reports = scan_path(target_file, config=cfg, results_dir=res_dir)
    assert len(reports) == 1
    assert "risk_score" in reports[0]
    assert reports[0]["suspect_lines"]


def test_cam_localization_returns_ranked_lines() -> None:
    from race_detector.cnn_train import CodeVocabulary, RaceTextCNN

    code = "bal = db.get(uid)\nif bal > 0:\n    db.set(uid, bal - 1)"
    vocab = CodeVocabulary.fit([code], min_freq=1)
    model = RaceTextCNN(vocab_size=len(vocab), embed_dim=16, num_filters=8, kernel_sizes=[3])
    out = localize_race_lines_cam(model, vocab, code, max_length=64, top_k=2)
    assert 0.0 <= out["prob_race"] <= 1.0
    assert len(out["pred_race_lines"]) == 2
