"""Lightweight 1D TextCNN model and training pipeline for source-code race detection."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset

from race_detector.config import AppConfig, set_seed
from race_detector.metrics import compute_detection_metrics
from race_detector.schema import RaceSample, read_samples_jsonl
from race_detector.transformer_train import compute_class_weights

_TOKEN_RE = re.compile(r"[A-Za-z_]\w*|\d+|==|!=|<=|>=|&&|\|\||->|::|[^\s]")


def tokenize_code(code: str) -> list[str]:
    """Tokenize source code into identifiers, numbers, operators, and punctuation."""
    return _TOKEN_RE.findall(code)


class CodeVocabulary:
    """Word-level vocabulary mapping source tokens to integer IDs."""

    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"

    def __init__(self, token_to_id: dict[str, int] | None = None) -> None:
        self.token_to_id: dict[str, int] = token_to_id or {
            self.PAD_TOKEN: 0,
            self.UNK_TOKEN: 1,
        }

    @property
    def pad_id(self) -> int:
        return self.token_to_id[self.PAD_TOKEN]

    @property
    def unk_id(self) -> int:
        return self.token_to_id[self.UNK_TOKEN]

    def __len__(self) -> int:
        return len(self.token_to_id)

    @classmethod
    def fit(
        cls,
        texts: Sequence[str],
        max_vocab_size: int = 10000,
        min_freq: int = 2,
    ) -> "CodeVocabulary":
        """Build vocabulary from training code snippets."""
        counts: Counter[str] = Counter()
        for text in texts:
            counts.update(tokenize_code(text))

        vocab: dict[str, int] = {cls.PAD_TOKEN: 0, cls.UNK_TOKEN: 1}
        for token, freq in counts.most_common():
            if freq < min_freq or len(vocab) >= max_vocab_size:
                break
            if token not in vocab:
                vocab[token] = len(vocab)
        return cls(vocab)

    def encode(self, code: str, max_length: int) -> list[int]:
        """Convert code into a fixed-length padded/truncated token ID list."""
        ids = [self.token_to_id.get(tok, self.unk_id) for tok in tokenize_code(code)[:max_length]]
        if len(ids) < max_length:
            ids.extend([self.pad_id] * (max_length - len(ids)))
        return ids

    def save(self, path: str | Path) -> None:
        """Persist vocabulary mapping to JSON."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.token_to_id, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CodeVocabulary":
        """Load vocabulary mapping from JSON."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls({str(k): int(v) for k, v in data.items()})


class CNNCodeDataset(Dataset[dict[str, Any]]):
    """PyTorch Dataset encoding RaceSample source code for TextCNN."""

    def __init__(
        self,
        samples: Sequence[RaceSample],
        vocab: CodeVocabulary,
        max_length: int = 512,
    ) -> None:
        self.samples = list(samples)
        self.vocab = vocab
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = self.samples[idx]
        return {
            "input_ids": torch.tensor(self.vocab.encode(sample.code, self.max_length), dtype=torch.long),
            "labels": torch.tensor(int(sample.label), dtype=torch.long),
            "sample_id": sample.sample_id,
            "repo_id": sample.repo_id,
        }


class RaceTextCNN(nn.Module):
    """Multi-kernel 1D Convolutional Neural Network for source-code classification."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 64,
        num_filters: int = 64,
        kernel_sizes: Sequence[int] = (3, 5, 7),
        dropout: float = 0.3,
        pad_id: int = 0,
        num_classes: int = 2,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(
                    in_channels=embed_dim,
                    out_channels=num_filters,
                    kernel_size=k,
                    padding=k // 2,
                )
                for k in kernel_sizes
            ]
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Compute class logits of shape (batch_size, num_classes)."""
        embedded = self.embedding(input_ids).transpose(1, 2)  # (B, E, L)
        pooled = [torch.relu(conv(embedded)).max(dim=2).values for conv in self.convs]
        cat = self.dropout(torch.cat(pooled, dim=1))
        return self.fc(cat)


@torch.no_grad()
def evaluate_cnn(
    model: RaceTextCNN,
    dataloader: DataLoader[dict[str, Any]],
    device: torch.device,
    loss_fn: nn.Module,
) -> tuple[float, dict[str, Any], list[dict[str, Any]]]:
    """Evaluate RaceTextCNN and return average loss, metrics, and predictions."""
    model.eval()
    total_loss = 0.0
    total_items = 0
    y_true: list[int] = []
    y_pred: list[int] = []
    y_prob: list[float] = []
    rows: list[dict[str, Any]] = []

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)

        logits = model(input_ids)
        loss = loss_fn(logits, labels)
        probs = torch.softmax(logits, dim=-1)[:, 1]
        preds = torch.argmax(logits, dim=-1)

        bs = labels.size(0)
        total_loss += float(loss.item()) * bs
        total_items += bs

        labels_list = labels.cpu().tolist()
        preds_list = preds.cpu().tolist()
        probs_list = probs.cpu().tolist()

        y_true.extend(labels_list)
        y_pred.extend(preds_list)
        y_prob.extend(probs_list)

        for sid, rid, yt, yp, prob in zip(
            batch["sample_id"],
            batch["repo_id"],
            labels_list,
            preds_list,
            probs_list,
            strict=True,
        ):
            rows.append(
                {
                    "sample_id": sid,
                    "repo_id": rid,
                    "label": int(yt),
                    "pred": int(yp),
                    "prob": float(prob),
                }
            )

    return total_loss / max(1, total_items), compute_detection_metrics(y_true, y_pred, y_prob), rows


def _write_jsonl(rows: Sequence[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def train_cnn(
    config: AppConfig,
    data_dir: str | Path,
    output_dir: str | Path,
    epochs_override: int | None = None,
    batch_size_override: int | None = None,
    max_samples: int | None = None,
) -> dict[str, Any]:
    """Train RaceTextCNN on processed splits and save best checkpoint, vocab, and metrics."""
    set_seed(config.project.seed)

    data_path = Path(data_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    train_samples = read_samples_jsonl(data_path / "train.jsonl")
    val_samples = read_samples_jsonl(data_path / "val.jsonl")
    test_samples = read_samples_jsonl(data_path / "test.jsonl")

    if max_samples is not None:
        train_samples = train_samples[:max_samples]
        val_samples = val_samples[:max_samples]
        test_samples = test_samples[:max_samples]

    cnn_cfg = config.cnn
    epochs = epochs_override if epochs_override is not None else cnn_cfg.epochs
    batch_size = batch_size_override if batch_size_override is not None else cnn_cfg.batch_size

    vocab = CodeVocabulary.fit(
        [s.code for s in train_samples],
        max_vocab_size=cnn_cfg.max_vocab_size,
        min_freq=cnn_cfg.min_freq,
    )
    vocab.save(out_path / "vocab.json")

    train_loader = DataLoader(
        CNNCodeDataset(train_samples, vocab, cnn_cfg.max_length),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        CNNCodeDataset(val_samples, vocab, cnn_cfg.max_length),
        batch_size=batch_size,
        shuffle=False,
    )
    test_loader = DataLoader(
        CNNCodeDataset(test_samples, vocab, cnn_cfg.max_length),
        batch_size=batch_size,
        shuffle=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RaceTextCNN(
        vocab_size=len(vocab),
        embed_dim=cnn_cfg.embed_dim,
        num_filters=cnn_cfg.num_filters,
        kernel_sizes=cnn_cfg.kernel_sizes,
        dropout=cnn_cfg.dropout,
        pad_id=vocab.pad_id,
    ).to(device)

    class_weights = compute_class_weights([s.label for s in train_samples], device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = AdamW(model.parameters(), lr=cnn_cfg.learning_rate)

    best_f1 = -1.0
    best_epoch = 0
    best_ckpt = out_path / "best_cnn.pt"
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(input_ids)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()

            bs = labels.size(0)
            running_loss += float(loss.item()) * bs
            seen += bs

        val_loss, val_metrics, _ = evaluate_cnn(model, val_loader, device, loss_fn)
        history.append(
            {
                "epoch": epoch,
                "train_loss": running_loss / max(1, seen),
                "val_loss": val_loss,
                "val_metrics": val_metrics,
            }
        )
        if float(val_metrics["f1"]) >= best_f1:
            best_f1 = float(val_metrics["f1"])
            best_epoch = epoch
            torch.save(model.state_dict(), best_ckpt)

    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
    val_loss, val_metrics, val_preds = evaluate_cnn(model, val_loader, device, loss_fn)
    test_loss, test_metrics, test_preds = evaluate_cnn(model, test_loader, device, loss_fn)

    _write_jsonl(val_preds, out_path / "val_predictions.jsonl")
    _write_jsonl(test_preds, out_path / "test_predictions.jsonl")

    summary: dict[str, Any] = {
        "model_type": "RaceTextCNN",
        "vocab_size": len(vocab),
        "device": str(device),
        "best_epoch": best_epoch,
        "val_loss": val_loss,
        "val_metrics": val_metrics,
        "test_loss": test_loss,
        "test_metrics": test_metrics,
        "history": history,
    }
    (out_path / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
