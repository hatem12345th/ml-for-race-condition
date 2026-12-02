"""Lightweight 2-layer PyTorch GCN over line-level concurrency AST/lock graphs."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from race_detector.config import AppConfig, set_seed
from race_detector.metrics import compute_detection_metrics, compute_line_localization_metrics
from race_detector.representations.ast_graph import ConcurrencyGraph, build_concurrency_graph
from race_detector.schema import RaceSample, read_samples_jsonl


class ConcurrencyGNN(nn.Module):
    """2-layer Graph Convolutional Network with line-level attention pooling."""

    def __init__(self, in_features: int = 12, hidden_dim: int = 32, dropout: float = 0.2) -> None:
        super().__init__()
        self.lin1 = nn.Linear(in_features, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, hidden_dim)
        self.attn_proj = nn.Linear(hidden_dim, 1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim * 2, 2)

    def forward_graph(
        self, x: torch.Tensor, adj: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return graph logits (1, 2) and normalized per-line importance weights (num_lines,)."""
        h = torch.relu(self.lin1(adj @ x))
        h = self.dropout(h)
        h = torch.relu(self.lin2(adj @ h))

        attn_scores = self.attn_proj(h).squeeze(-1)  # (num_lines,)
        attn_weights = torch.softmax(attn_scores, dim=0)
        mean_pool = torch.sum(attn_weights.unsqueeze(-1) * h, dim=0)
        max_pool = torch.max(h, dim=0).values
        graph_repr = torch.cat([mean_pool, max_pool], dim=0).unsqueeze(0)
        logits = self.classifier(graph_repr)
        return logits, attn_weights


def _eval_gnn(
    model: ConcurrencyGNN,
    graphs: Sequence[ConcurrencyGraph],
    samples: Sequence[RaceSample],
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, float]]:
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    y_prob: list[float] = []
    loc_ious: list[float] = []
    loc_hits: list[float] = []

    with torch.no_grad():
        for graph, sample in zip(graphs, samples):
            x = torch.tensor(graph.node_features, dtype=torch.float32, device=device)
            adj = torch.tensor(graph.adjacency, dtype=torch.float32, device=device)
            logits, attn = model.forward_graph(x, adj)
            probs = torch.softmax(logits, dim=-1)[0]
            prob_race = float(probs[1].item())
            pred = 1 if prob_race >= 0.5 else 0

            y_true.append(sample.label)
            y_pred.append(pred)
            y_prob.append(prob_race)

            if sample.race_lines:
                ranked_lines = [
                    int(idx + 1)
                    for idx in torch.argsort(attn, descending=True).cpu().tolist()
                ]
                loc = compute_line_localization_metrics(
                    sample.race_lines, ranked_lines[: max(1, len(sample.race_lines))], k=3
                )
                loc_ious.append(loc["iou"])
                loc_hits.append(loc["top_k_hit"])

    det_metrics = compute_detection_metrics(y_true, y_pred, y_prob)
    loc_summary = {
        "mean_iou": float(np.mean(loc_ious)) if loc_ious else 0.0,
        "top_3_hit": float(np.mean(loc_hits)) if loc_hits else 0.0,
    }
    return det_metrics, loc_summary


def predict_gnn_sample(
    model: ConcurrencyGNN,
    code: str,
    top_k: int = 3,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run ConcurrencyGNN inference on one code snippet and return score + ranked race lines."""
    target_device = device or torch.device("cpu")
    graph = build_concurrency_graph(code)
    x = torch.tensor(graph.node_features, dtype=torch.float32, device=target_device)
    adj = torch.tensor(graph.adjacency, dtype=torch.float32, device=target_device)
    model.eval()
    with torch.no_grad():
        logits, attn = model.forward_graph(x, adj)
        prob_race = float(torch.softmax(logits, dim=-1)[0, 1].item())
        ranked = [int(i + 1) for i in torch.argsort(attn, descending=True).cpu().tolist()]
    return {
        "prob_race": prob_race,
        "pred_race_lines": ranked[:top_k],
        "line_scores": [float(s) for s in attn.cpu().tolist()],
        "shared_vars": graph.shared_vars,
    }


def train_gnn(
    config: AppConfig,
    data_dir: str | Path,
    output_dir: str | Path,
    epochs_override: int | None = None,
) -> dict[str, Any]:
    """Train ConcurrencyGNN on CPU over AST/lock-scope graphs and evaluate detection + localization."""
    set_seed(config.project.seed)
    device = torch.device("cpu")
    data_path = Path(data_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    train_samples = read_samples_jsonl(data_path / "train.jsonl")
    val_samples = read_samples_jsonl(data_path / "val.jsonl")
    test_samples = read_samples_jsonl(data_path / "test.jsonl")

    train_graphs = [build_concurrency_graph(s.code) for s in train_samples]
    val_graphs = [build_concurrency_graph(s.code) for s in val_samples]
    test_graphs = [build_concurrency_graph(s.code) for s in test_samples]

    model = ConcurrencyGNN(in_features=12, hidden_dim=32, dropout=0.2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    epochs = epochs_override if epochs_override is not None else 15
    best_val_f1 = -1.0
    best_epoch = 0
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    history: list[dict[str, Any]] = []

    batch_size = 16
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        for step_idx, (graph, sample) in enumerate(zip(train_graphs, train_samples), start=1):
            x = torch.tensor(graph.node_features, dtype=torch.float32, device=device)
            adj = torch.tensor(graph.adjacency, dtype=torch.float32, device=device)
            target = torch.tensor([sample.label], dtype=torch.long, device=device)
            logits, attn = model.forward_graph(x, adj)
            loss = criterion(logits, target)
            if sample.race_lines:
                line_mask = torch.zeros_like(attn)
                for ln in sample.race_lines:
                    if 1 <= ln <= len(line_mask):
                        line_mask[ln - 1] = 1.0
                if line_mask.sum() > 0:
                    line_target = line_mask / line_mask.sum()
                    loss = loss + 0.5 * torch.sum(-line_target * torch.log(attn + 1e-8))
            (loss / batch_size).backward()
            total_loss += float(loss.item())
            if step_idx % batch_size == 0 or step_idx == len(train_samples):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        val_det, val_loc = _eval_gnn(model, val_graphs, val_samples, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / max(1, len(train_samples)),
                "val_metrics": val_det,
                "val_localization": val_loc,
            }
        )
        if val_det["f1"] >= best_val_f1:
            best_val_f1 = val_det["f1"]
            best_epoch = epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    torch.save(model.state_dict(), out_path / "gnn_model.pt")
    test_det, test_loc = _eval_gnn(model, test_graphs, test_samples, device)

    summary = {
        "model_type": "concurrency_gnn",
        "best_epoch": best_epoch,
        "test_metrics": test_det,
        "test_localization": test_loc,
        "history": history,
    }
    (out_path / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
