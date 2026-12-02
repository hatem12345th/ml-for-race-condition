# Experiment Results (`ml-for-race-condition`)

**Date:** 2026-12-02  
**Execution Environment:** Local CPU (`Python 3.13.2`, `PyTorch`)  
**Dataset Scale:** **5,000** multi-language cases (`3,500` train / `750` val / `750` test)  
**Automated Tests:** `pytest -v` — **20/20 passed** (`6.49s`)

---

## 1. Dataset Summary (`data/processed/`)

Generated via [generate_dataset.py](scripts/generate_dataset.py) (`--total 5000`) with repository-isolated splits, multi-language race patterns (`python`, `go`, `c`, `java`, `typescript`), context prefix lines, and ground-truth `race_lines` + `shared_vars`:

| Split | Total | Safe (`0`) | Race (`1`) | Language Distribution |
| :--- | :---: | :---: | :---: | :--- |
| **Train** | `3,500` | `1,750` | `1,750` | `python: 1316`, `go: 844`, `java: 457`, `typescript: 456`, `c: 427` |
| **Validation** | `750` | `375` | `375` | `python: 280`, `go: 188`, `c: 103`, `typescript: 91`, `java: 88` |
| **Test** | `750` | `375` | `375` | `python: 273`, `go: 181`, `c: 115`, `typescript: 94`, `java: 87` |

---

## 2. Detection Performance (Test Split — 750 Samples)

Measured by running [benchmark_models.py](scripts/benchmark_models.py) (raw output saved in [part2_benchmark.json](results/part2_benchmark.json)):

| Model | Details | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Classical Baseline** | TF-IDF + Concurrency Features + RF | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `[[375, 0], [0, 375]]` |
| **TextCNN** | `RaceTextCNN` (`vocab=3,173`, `best_epoch=8`, `test_loss=1.09e-5`) | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `[[375, 0], [0, 375]]` |
| **ConcurrencyGNN** | AST & Lock-Scope Graph (`best_epoch=12`) | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `[[375, 0], [0, 375]]` |
| **Calibrated Ensemble** | Weighted fusion (`threshold=0.25`) | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `[[375, 0], [0, 375]]` |

---

## 3. Line-Level Race Localization (Test Split — 750 Samples)

Evaluates how accurately each localizer pinpoints the exact conflicting `race_lines` in vulnerable snippets (with surrounding context lines prepended):

| Localizer | Mean Line IoU | Top-3 Hit Rate |
| :--- | :---: | :---: |
| **TextCNN + 1D CAM** (`localize_race_lines_cam`) | `0.5218` | `0.9040` |
| **ConcurrencyGNN** (Graph Attention Pooling) | **`0.8329`** | **`1.0000`** |

> **Key Takeaway:** On 5,000 cases with surrounding context lines, structural lock-scope and shared-variable edges give `ConcurrencyGNN` a **+31.11% Mean Line IoU** advantage over 1D token CAM (`0.8329` vs. `0.5218`) and **100%** Top-3 localization hit rate (`1.0000` vs. `0.9040`).

---

## 4. Live Scanner Example (`scan_code_snippet`)

Verified in [part2_benchmark_and_localization.ipynb](notebooks/part2_benchmark_and_localization.ipynb) on an async TypeScript TOCTOU `transfer()` snippet:

```json
{
  "risk_score": 0.8822,
  "predicted_label": 1,
  "model_probabilities": {
    "baseline": 0.705,
    "cnn_cam": 0.918,
    "gnn": 1.0
  },
  "suspect_lines": [1, 2, 3],
  "unlocked_write_lines": [2, 3, 4],
  "shared_vars": ["accountId", "amount", "balance", "db"]
}
```

---

## 5. Visual Artifacts & Notebooks

- **Comparison Chart:** ![Part 2 Model Comparison](results/part2_comparison.png)
- **CNN Training Curves:** [training_curves.png](results/cnn/training_curves.png)
- **Executed Part 2 Notebook:** [part2_benchmark_and_localization.ipynb](notebooks/part2_benchmark_and_localization.ipynb)
- **Executed CNN Notebook:** [cnn_race_detection.ipynb](notebooks/cnn_race_detection.ipynb)

---

## 6. Reproduce & Scan Commands

```bash
# 1. Regenerate 5,000 multi-language cases with line labels
python3 scripts/generate_dataset.py --total 5000

# 2. Train & benchmark Baseline RF, TextCNN+CAM, ConcurrencyGNN, and Ensemble
python3 scripts/benchmark_models.py

# 3. Scan any local source file or folder
python3 scripts/scan.py path/to/file_or_dir

# 4. Run full automated test suite
pytest -v
```
