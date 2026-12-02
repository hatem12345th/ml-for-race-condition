"""Offline tests for hybrid Kaggle/Colab bundling, import security, notebook, and transformer training."""

from __future__ import annotations

import ast
import json
import zipfile
from pathlib import Path

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, RobertaConfig, RobertaForSequenceClassification

from race_detector.config import load_config
from race_detector.hybrid import (
    export_cloud_bundle,
    import_cloud_results,
    verify_bundle_manifest,
)
from race_detector.schema import RaceSample, write_samples_jsonl
from race_detector.transformer_train import train_transformer


def _sample(sample_id: str, repo_id: str, label: int) -> RaceSample:
    code = (
        "#pragma omp parallel for\nfor (int i = 0; i < n; i++) sum += a[i];"
        if label == 1
        else "#pragma omp parallel for reduction(+:sum)\nfor (int i = 0; i < n; i++) sum += a[i];"
    )
    return RaceSample(
        sample_id=sample_id,
        source="custom",
        repo_id=repo_id,
        file_path=f"{sample_id}.c",
        language="c",
        concurrency_model="openmp",
        code=code,
        label=label,
    )


def _write_synthetic_splits(processed_dir: Path) -> None:
    write_samples_jsonl(
        [_sample("tr1", "repo1", 1), _sample("tr2", "repo1", 0), _sample("tr3", "repo2", 1), _sample("tr4", "repo2", 0)],
        processed_dir / "train.jsonl",
    )
    write_samples_jsonl(
        [_sample("va1", "repo3", 1), _sample("va2", "repo3", 0)],
        processed_dir / "val.jsonl",
    )
    write_samples_jsonl(
        [_sample("te1", "repo4", 1), _sample("te2", "repo4", 0)],
        processed_dir / "test.jsonl",
    )


def _build_tiny_roberta_and_tokenizer() -> tuple[RobertaForSequenceClassification, PreTrainedTokenizerFast]:
    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[CLS]": 2,
        "[SEP]": 3,
        "#pragma": 4,
        "omp": 5,
        "parallel": 6,
        "for": 7,
        "sum": 8,
        "reduction(+:sum)": 9,
    }
    tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok_backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
    )
    cfg = RobertaConfig(
        vocab_size=len(vocab),
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=64,
        num_labels=2,
        pad_token_id=0,
    )
    model = RobertaForSequenceClassification(cfg)
    return model, tokenizer


def test_export_verify_and_tamper_detection(tmp_path: Path) -> None:
    processed_dir = tmp_path / "processed"
    _write_synthetic_splits(processed_dir)

    bundle_dir = tmp_path / "bundle"
    archive_path = tmp_path / "cloud_bundle.zip"
    manifest = export_cloud_bundle(
        processed_dir=processed_dir,
        config_path=Path("configs/default.yaml"),
        bundle_dir=bundle_dir,
        archive_path=archive_path,
        project_root=Path("."),
    )
    assert archive_path.is_file()
    assert manifest["splits"]["train"]["total"] == 4
    assert manifest["splits"]["val"]["repos"] == 1
    assert (bundle_dir / "scripts" / "train_transformer.py").is_file()
    assert (bundle_dir / "src" / "race_detector" / "transformer_train.py").is_file()

    verified = verify_bundle_manifest(bundle_dir)
    assert verified["splits"] == manifest["splits"]

    # Tampering with a file must fail SHA-256 verification.
    train_file = bundle_dir / "data" / "processed" / "train.jsonl"
    train_file.write_text(train_file.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        verify_bundle_manifest(bundle_dir)


def test_transformer_training_and_cloud_results_import(tmp_path: Path) -> None:
    cfg = load_config(Path("configs/default.yaml"))
    processed_dir = tmp_path / "processed"
    _write_synthetic_splits(processed_dir)

    cloud_out = tmp_path / "cloud_out"
    tiny_model, tiny_tok = _build_tiny_roberta_and_tokenizer()
    summary = train_transformer(
        config=cfg,
        data_dir=processed_dir,
        output_dir=cloud_out,
        model_name_override="tiny-offline-roberta",
        epochs_override=1,
        batch_size_override=2,
        pretrained_model=tiny_model,
        pretrained_tokenizer=tiny_tok,
    )
    assert summary["best_epoch"] == 1
    assert (cloud_out / "metrics.json").is_file()
    assert (cloud_out / "test_predictions.jsonl").is_file()
    assert (cloud_out / "transformer_results.zip").is_file()

    local_import_dir = tmp_path / "local_imported"
    imported = import_cloud_results(
        source_path=cloud_out / "transformer_results.zip",
        dest_dir=local_import_dir,
    )
    assert imported["num_test_samples"] == 2
    assert imported["test_metrics"] == summary["test_metrics"]
    assert (local_import_dir / "verified_local_summary.json").is_file()


def test_import_cloud_results_blocks_zip_slip(tmp_path: Path) -> None:
    bad_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.txt", "bad")

    with pytest.raises(ValueError, match="Unsafe zip member path"):
        import_cloud_results(bad_zip, tmp_path / "dest")


def test_kaggle_colab_notebook_structure_and_syntax() -> None:
    nb_path = Path("notebooks/kaggle_colab_train_codebert.ipynb")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [cell for cell in nb["cells"] if cell["cell_type"] == "code"]
    assert len(code_cells) >= 4

    for cell in code_cells:
        lines = [line for line in cell["source"] if not line.lstrip().startswith(("!", "%"))]
        ast.parse("".join(lines))
