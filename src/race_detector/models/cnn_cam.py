"""1D Class Activation Map (CAM) line-level localization for RaceTextCNN."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import torch

from race_detector.cnn_train import CodeVocabulary, RaceTextCNN
from race_detector.representations.tokenizers import tokenize_code_with_lines


@torch.no_grad()
def localize_race_lines_cam(
    model: RaceTextCNN,
    vocab: CodeVocabulary,
    code: str,
    max_length: int = 512,
    top_k: int = 3,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Compute race probability and rank suspicious 1-based lines via 1D CAM."""
    target_device = device or torch.device("cpu")
    model.eval()

    tokens_with_lines = tokenize_code_with_lines(code)[:max_length]
    token_ids = vocab.encode(code, max_length=max_length)
    input_tensor = torch.tensor([token_ids], dtype=torch.long, device=target_device)

    embedded = model.embedding(input_tensor).transpose(1, 2)  # (1, E, L)
    logits = model(input_tensor)
    prob_race = float(torch.softmax(logits, dim=-1)[0, 1].item())

    # Project fc weights for class 1 (race) back onto each conv branch's token activations
    race_weights = model.fc.weight[1] - model.fc.weight[0]  # (F * num_convs,)
    token_cam = torch.zeros(len(token_ids), dtype=torch.float32, device=target_device)

    offset = 0
    for conv in model.convs:
        num_filters = conv.out_channels
        act = torch.relu(conv(embedded))[0]  # (F, L)
        w = race_weights[offset : offset + num_filters]  # (F,)
        token_cam += torch.matmul(w, act)
        offset += num_filters

    line_scores: dict[int, float] = defaultdict(float)
    for pos, (_, line_no) in enumerate(tokens_with_lines):
        score = float(token_cam[pos].item())
        if score > line_scores[line_no]:
            line_scores[line_no] = score

    ranked = sorted(line_scores.items(), key=lambda kv: kv[1], reverse=True)
    return {
        "prob_race": prob_race,
        "pred_race_lines": [line_no for line_no, _ in ranked[:top_k]],
        "line_scores": {int(ln): float(sc) for ln, sc in ranked},
    }
