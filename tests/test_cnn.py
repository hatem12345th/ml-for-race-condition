"""Tests for tokenization, CodeVocabulary, RaceTextCNN, and end-to-end CNN training."""

from __future__ import annotations

from pathlib import Path

import torch

from race_detector.cnn_train import CodeVocabulary, RaceTextCNN, tokenize_code, train_cnn
from race_detector.config import load_config
from race_detector.schema import RaceSample, write_samples_jsonl


def _sample(sample_id: str, repo_id: str, label: int) -> RaceSample:
    code = (
        "balance = db.get(id); if (balance >= amount) { db.set(id, balance - amount); }"
        if label == 1
        else "with db.transaction(): row = db.select_for_update(id); row.balance -= amount;"
    )
    return RaceSample(
        sample_id=sample_id,
        source="custom",
        repo_id=repo_id,
        file_path=f"{sample_id}.py",
        language="other",
        concurrency_model="mixed",
        code=code,
        label=label,
    )


def test_tokenize_and_vocabulary_roundtrip(tmp_path: Path) -> None:
    tokens = tokenize_code("if (x >= 10) { pthread_mutex_lock(&m); }")
    assert "pthread_mutex_lock" in tokens
    assert ">=" in tokens

    vocab = CodeVocabulary.fit(
        ["a b c a b", "a b d"],
        max_vocab_size=10,
        min_freq=2,
    )
    encoded = vocab.encode("a b z", max_length=5)
    assert len(encoded) == 5
    assert encoded[2] == vocab.unk_id
    assert encoded[3:] == [vocab.pad_id, vocab.pad_id]

    vocab_path = tmp_path / "vocab.json"
    vocab.save(vocab_path)
    loaded = CodeVocabulary.load(vocab_path)
    assert loaded.token_to_id == vocab.token_to_id


def test_race_text_cnn_forward_shape() -> None:
    model = RaceTextCNN(vocab_size=32, embed_dim=16, num_filters=8, kernel_sizes=(3, 5))
    x = torch.randint(0, 32, (4, 20))
    logits = model(x)
    assert logits.shape == (4, 2)


def test_train_cnn_end_to_end(tmp_path: Path) -> None:
    cfg = load_config(Path("configs/default.yaml"))
    data_dir = tmp_path / "processed"
    write_samples_jsonl(
        [_sample("tr1", "r1", 1), _sample("tr2", "r1", 0), _sample("tr3", "r2", 1), _sample("tr4", "r2", 0)],
        data_dir / "train.jsonl",
    )
    write_samples_jsonl([_sample("va1", "r3", 1), _sample("va2", "r3", 0)], data_dir / "val.jsonl")
    write_samples_jsonl([_sample("te1", "r4", 1), _sample("te2", "r4", 0)], data_dir / "test.jsonl")

    out_dir = tmp_path / "cnn_out"
    summary = train_cnn(
        config=cfg,
        data_dir=data_dir,
        output_dir=out_dir,
        epochs_override=2,
        batch_size_override=2,
    )
    assert summary["model_type"] == "RaceTextCNN"
    assert summary["best_epoch"] in (1, 2)
    assert (out_dir / "best_cnn.pt").is_file()
    assert (out_dir / "vocab.json").is_file()
    assert (out_dir / "metrics.json").is_file()
    assert (out_dir / "test_predictions.jsonl").is_file()
