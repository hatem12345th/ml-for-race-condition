# Hybrid Local + Free Cloud GPU Workflow (Kaggle / Google Colab)

This project splits work cleanly between your **local CPU machine** (data acquisition, deduplication, repo-level splits, classical baselines, and final evaluation) and a **free cloud GPU** (Kaggle T4/P100 or Google Colab T4) for fine-tuning `microsoft/codebert-base` or `microsoft/graphcodebert-base`.

---

## Kaggle vs. Google Colab

| Feature | Kaggle Notebooks (Recommended) | Google Colab |
| :--- | :--- | :--- |
| **Free GPU** | T4 x2 / P100 (weekly quota) | T4 (dynamic idle timeouts) |
| **Data Upload** | Upload `results/cloud_bundle.zip` as a private Kaggle Dataset (persists across sessions) | Upload `cloud_bundle.zip` to `/content/` or Google Drive |
| **Important Toggle** | Turn **Internet ON** in Settings (required to download `microsoft/codebert-base` from HuggingFace) | Internet enabled by default |
| **Output Artifact** | Download `/kaggle/working/transformer_out/transformer_results.zip` | Download `/content/transformer_out/transformer_results.zip` |

---

## 4-Step End-to-End Execution

### 1. Local: Prepare Data & Verify Splits (Step 2)
Produce normalized, deduplicated, repo-split JSONL files:
- `data/processed/train.jsonl`
- `data/processed/val.jsonl`
- `data/processed/test.jsonl`

### 2. Local: Export the Cloud Bundle
Packages the processed splits, `configs/default.yaml`, `src/race_detector/`, `scripts/train_transformer.py`, and a SHA-256 `manifest.json`:

```bash
python3 scripts/export_for_cloud.py
```

Outputs:
- `results/cloud_bundle/` (folder)
- `results/cloud_bundle.zip` (uploadable archive)

### 3. Cloud GPU (Kaggle or Colab): Train CodeBERT
1. Upload [notebooks/kaggle_colab_train_codebert.ipynb](../notebooks/kaggle_colab_train_codebert.ipynb) to Kaggle or Colab.
2. Enable **GPU** (and **Internet ON** on Kaggle).
3. Attach/upload `results/cloud_bundle.zip`.
4. **Run All** cells. The notebook verifies SHA-256 checksums, runs `scripts/train_transformer.py` with `fp16` mixed precision and class-weighted cross-entropy loss, selects the best checkpoint by validation **F1**, and produces `transformer_results.zip` (`metrics.json`, `val_predictions.jsonl`, `test_predictions.jsonl`).

### 4. Local: Import & Verify Cloud Results
Download `transformer_results.zip` locally and import it:

```bash
python3 scripts/import_cloud_results.py --source ~/Downloads/transformer_results.zip
```

This safely extracts predictions into `results/transformer/`, recomputes metrics locally via `race_detector.metrics.compute_detection_metrics`, and writes `results/transformer/verified_local_summary.json` for apples-to-apples comparison against your local baseline.
