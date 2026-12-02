"""Transformer fine-tuning and evaluation pipeline for local CPU or cloud CUDA GPUs."""

from __future__ import annotations

import json
import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    get_linear_schedule_with_warmup,
)

from race_detector.config import AppConfig, set_seed
from race_detector.metrics import compute_detection_metrics
from race_detector.schema import RaceSample, read_samples_jsonl


class RaceCodeDataset(Dataset[dict[str, Any]]):
    """PyTorch Dataset tokenizing RaceSample snippets for binary classification."""

    def __init__(
        self,
        samples: Sequence[RaceSample],
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = 512,
    ) -> None:
        self.samples = list(samples)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = self.samples[idx]
        encoded = self.tokenizer(
            sample.code,
            truncation=True,
            max_length=self.max_length,
        )
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "labels": int(sample.label),
            "sample_id": sample.sample_id,
            "repo_id": sample.repo_id,
        }


def build_collate_fn(tokenizer: PreTrainedTokenizerBase) -> Callable[[list[dict[str, Any]]], dict[str, Any]]:
    """Build dynamic padding collate function compatible with any HF tokenizer."""

    def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
        features = [
            {"input_ids": item["input_ids"], "attention_mask": item["attention_mask"]}
            for item in batch
        ]
        padded = tokenizer.pad(features, padding=True, return_tensors="pt")
        padded["labels"] = torch.tensor([item["labels"] for item in batch], dtype=torch.long)
        padded["sample_id"] = [item["sample_id"] for item in batch]
        padded["repo_id"] = [item["repo_id"] for item in batch]
        return padded

    return collate_fn


def compute_class_weights(labels: Sequence[int], device: torch.device) -> torch.Tensor:
    """Compute balanced inverse-frequency weights for classes 0 and 1."""
    total = len(labels)
    pos = sum(1 for y in labels if y == 1)
    neg = total - pos
    if pos == 0 or neg == 0:
        return torch.tensor([1.0, 1.0], dtype=torch.float32, device=device)

    w_neg = total / (2.0 * neg)
    w_pos = total / (2.0 * pos)
    return torch.tensor([w_neg, w_pos], dtype=torch.float32, device=device)


def _write_predictions_jsonl(rows: Sequence[dict[str, Any]], path: Path) -> None:
    """Write standardized prediction dictionaries to a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


@torch.no_grad()
def evaluate_classifier(
    model: PreTrainedModel,
    dataloader: DataLoader[dict[str, Any]],
    device: torch.device,
    loss_fn: nn.Module,
) -> tuple[float, dict[str, Any], list[dict[str, Any]]]:
    """Run evaluation loop and return average loss, detection metrics, and predictions."""
    model.eval()
    total_loss = 0.0
    total_items = 0
    y_true: list[int] = []
    y_pred: list[int] = []
    y_prob: list[float] = []
    prediction_rows: list[dict[str, Any]] = []

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        loss = loss_fn(logits, labels)

        probs = torch.softmax(logits, dim=-1)[:, 1]
        preds = torch.argmax(logits, dim=-1)

        batch_size = labels.size(0)
        total_loss += float(loss.item()) * batch_size
        total_items += batch_size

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
            prediction_rows.append(
                {
                    "sample_id": sid,
                    "repo_id": rid,
                    "label": int(yt),
                    "pred": int(yp),
                    "prob": float(prob),
                }
            )

    avg_loss = total_loss / max(1, total_items)
    metrics = compute_detection_metrics(y_true, y_pred, y_prob)
    return avg_loss, metrics, prediction_rows


def _package_results_zip(output_dir: Path, zip_path: Path) -> None:
    """Create downloadable zip of metrics, predictions, and best checkpoint config."""
    files_to_include = [
        output_dir / "metrics.json",
        output_dir / "val_predictions.jsonl",
        output_dir / "test_predictions.jsonl",
    ]
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in files_to_include:
            if file_path.is_file():
                zf.write(file_path, arcname=file_path.name)


def train_transformer(
    config: AppConfig,
    data_dir: str | Path,
    output_dir: str | Path,
    model_name_override: str | None = None,
    epochs_override: int | None = None,
    batch_size_override: int | None = None,
    max_samples: int | None = None,
    pretrained_model: PreTrainedModel | None = None,
    pretrained_tokenizer: PreTrainedTokenizerBase | None = None,
) -> dict[str, Any]:
    """Fine-tune a sequence classifier on processed splits and export metrics + predictions."""
    set_seed(config.project.seed)

    data_path = Path(data_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    best_model_dir = out_path / "best_model"

    train_samples = read_samples_jsonl(data_path / "train.jsonl")
    val_samples = read_samples_jsonl(data_path / "val.jsonl")
    test_samples = read_samples_jsonl(data_path / "test.jsonl")

    if max_samples is not None:
        train_samples = train_samples[:max_samples]
        val_samples = val_samples[:max_samples]
        test_samples = test_samples[:max_samples]

    model_name = model_name_override or config.transformer.model_name
    epochs = epochs_override if epochs_override is not None else config.transformer.epochs
    batch_size = batch_size_override if batch_size_override is not None else config.transformer.batch_size
    grad_accum = config.transformer.grad_accum_steps

    tokenizer = pretrained_tokenizer or AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model = pretrained_model or AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(config.transformer.fp16 and device.type == "cuda")
    model.to(device)

    collate_fn = build_collate_fn(tokenizer)
    train_loader = DataLoader(
        RaceCodeDataset(train_samples, tokenizer, config.transformer.max_length),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        RaceCodeDataset(val_samples, tokenizer, config.transformer.max_length),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        RaceCodeDataset(test_samples, tokenizer, config.transformer.max_length),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    class_weights = compute_class_weights([s.label for s in train_samples], device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = AdamW(
        model.parameters(),
        lr=config.transformer.learning_rate,
        weight_decay=config.transformer.weight_decay,
    )
    steps_per_epoch = max(1, (len(train_loader) + grad_accum - 1) // grad_accum)
    total_steps = max(1, steps_per_epoch * epochs)
    warmup_steps = int(total_steps * config.transformer.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_score = -1.0
    best_epoch = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        seen = 0

        for step, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                raw_loss = loss_fn(outputs.logits, labels)
                scaled_loss = raw_loss / grad_accum

            scaler.scale(scaled_loss).backward()

            batch_n = labels.size(0)
            running_loss += float(raw_loss.item()) * batch_n
            seen += batch_n

            if step % grad_accum == 0 or step == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        train_loss = running_loss / max(1, seen)
        val_loss, val_metrics, _ = evaluate_classifier(model, val_loader, device, loss_fn)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_metrics": val_metrics,
            }
        )

        score = float(val_metrics["f1"])
        if score >= best_score:
            best_score = score
            best_epoch = epoch
            best_model_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(best_model_dir)
            tokenizer.save_pretrained(best_model_dir)

    best_model = AutoModelForSequenceClassification.from_pretrained(best_model_dir).to(device)
    val_loss, val_metrics, val_preds = evaluate_classifier(best_model, val_loader, device, loss_fn)
    test_loss, test_metrics, test_preds = evaluate_classifier(best_model, test_loader, device, loss_fn)

    _write_predictions_jsonl(val_preds, out_path / "val_predictions.jsonl")
    _write_predictions_jsonl(test_preds, out_path / "test_predictions.jsonl")

    summary: dict[str, Any] = {
        "model_name": model_name,
        "device": str(device),
        "fp16_enabled": use_amp,
        "best_epoch": best_epoch,
        "val_loss": val_loss,
        "val_metrics": val_metrics,
        "test_loss": test_loss,
        "test_metrics": test_metrics,
        "history": history,
    }
    (out_path / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _package_results_zip(out_path, out_path / "transformer_results.zip")
    return summary
