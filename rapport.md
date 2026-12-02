# Technical Report: Machine Learning & Deep Learning for Race Condition Detection

**Project:** `ml-for-race-condition`  
**Selected Track:** Track A — Static Concurrency Baseline & Code Transformer (`microsoft/codebert-base`) with Hybrid Local + Cloud GPU Execution  
**Current Status:** Project Initialization, Step 1 (Scope & Core Pipeline), and Hybrid Kaggle/Colab GPU Workflow **Completed & Verified** (`14/14` tests passing); Steps 2–6 **Planned**

---

## 1. Executive Summary

Race conditions—such as shared-memory **data races** in OpenMP and POSIX Pthreads (`CWE-362`) and **Time-of-Check to Time-of-Use (TOCTOU)** vulnerabilities (`CWE-367`)—occur when concurrent threads or asynchronous operations access shared state without proper synchronization. Traditional detection relies on either:
- **Static analyzers**, which run quickly without execution but suffer from high false-positive rates or miss complex concurrency semantics.
- **Dynamic analyzers** (e.g., ThreadSanitizer, Helgrind), which accurately confirm observed races at runtime but introduce heavy overhead and miss unexercised thread interleavings.

This project investigates **Machine Learning (ML)** and **Deep Learning (DL)** techniques to detect and localize race conditions directly from C/C++ source code. Because the local development workstation runs on CPU only (`Intel Core i7-10610U`, 8 threads, 15 GiB RAM, no NVIDIA GPU, 21 GiB free disk), the project implements a **Hybrid Local + Free Cloud GPU architecture**:
- **Local Machine:** Data acquisition, code normalization, SHA-256 deduplication, leakage-free repository-level splitting, static feature baselines, and final verification/evaluation.
- **Cloud GPU (Kaggle T4/P100 or Google Colab T4):** Mixed-precision (`fp16`) fine-tuning of pretrained code transformers (`microsoft/codebert-base`) over checksum-verified dataset bundles.

---

## 2. Literature & State-of-the-Art Review

Research applying ML/DL to race conditions and concurrency defects clusters into five main paradigms:

| Paradigm | Representative Work | Representation & Model | Target & Granularity |
| :--- | :--- | :--- | :--- |
| **AST Sequence + CNN** | **DeepRace** (*Tehrani et al.*, [arXiv:1907.07110](https://arxiv.org/abs/1907.07110)) | AST token sequences + CNN + Class Activation Maps (CAM) | OpenMP & Pthreads file detection + line localization |
| **Program Graphs + GNNs** | **Convul** (*Feng et al.*, [arXiv:2508.20911](https://arxiv.org/abs/2508.20911)) | Concurrent Code Property Graph (CCPG) + CodeBERT node embeddings + Relational GCN (RGCN) | Multi-threaded C/C++ concurrency bug detection & localization |
| **Static OpenMP GNN** | **GORC** (*Tran et al.*, ISC 2025, [DOI](https://doi.org/10.23919/isc.2025.11017732)) | Control/data-dependency & OpenMP-trait graph + GNN | Static OpenMP data race checking |
| **Code LMs & LLMs** | **DRB-ML** (*Chen et al.*, [arXiv:2308.08473](https://arxiv.org/abs/2308.08473), [arXiv:2308.07505](https://arxiv.org/abs/2308.07505)) | Prompted/fine-tuned LLMs & code encoders with line/variable metadata | OpenMP data race detection & reasoning |
| **RL-Refined Localization** | *Enhancing Fine-Grained Vulnerability Detection With RL* (IEEE TSE 2025, [DOI](https://doi.org/10.1109/TSE.2025.3603400)) | Pretrained code model + RL reward optimization (evaluated on `CWE-362`) | Fine-grained token/line localization (IoU) |
| **Dynamic RL / Concurrency Fuzzing** | **QL** ([ACM DL](https://dl.acm.org/doi/10.1145/3428298)), **Razzer** ([GitHub](https://github.com/compsec-snu/razzer)), **KRACE** ([GitHub](https://github.com/sslab-gatech/krace)) | Q-learning / alias-coverage fuzzing + controlled thread scheduling | Runtime interleaving exploration & kernel races |
| **Web / Agentic Races** | **ReqRacer** ([GitHub](https://github.com/caseqiu213/reqracer_fse_artifact)), **TOCTOU-Bench** ([arXiv:2508.17155](https://arxiv.org/abs/2508.17155)) | HTTP happens-before modeling; state-mismatch testing | Server-side request races & agentic TOCTOU |

### Why Track A Was Selected
While graph neural networks (`Convul`, `GORC`) and full LLM fine-tuning (`Track B`/`Track C`) are strong directions, they require heavy graph-extraction toolchains (e.g., Joern CCPG) or high-VRAM multi-GPU environments. **Track A** establishes a rigorous static ML baseline (`TF-IDF` + domain concurrency features + `RandomForest`) followed by `microsoft/codebert-base` fine-tuning via the hybrid Kaggle/Colab GPU workflow, making the project reproducible under limited local hardware.

---

## 3. Dataset Survey & Data Hygiene Strategy

### 3.1 Candidate Datasets Configured for Step 2
Four verified upstream sources are registered in `src/race_detector/data_sources.py`:

| Source | Repository | Focus & Contents | Role in Project |
| :--- | :--- | :--- | :--- |
| **LLNL DataRaceBench** | [`LLNL/dataracebench`](https://github.com/LLNL/dataracebench) | `120+` self-contained C/C++ and Fortran OpenMP microbenchmarks (`race-yes` / `race-no`) | Clean unit-level benchmark & sanity validation |
| **DataRaceBench-ML (`DRB-ML`)** | [`thelechen/DataRaceBench-ML`](https://github.com/thelechen/DataRaceBench-ML) | Structured `data_race` labels, conflicting variable names, line numbers, read/write ops, `code_len`, prompt-response pairs | Fine-grained detection & localization benchmark |
| **DeepRace** | [`tehranixyz/DeepRace`](https://github.com/tehranixyz/DeepRace) | `15,800+` C/C++ GitHub files (`5,000+` OpenMP, `8,000+` POSIX Pthreads) | Primary large-scale training/evaluation corpus |
| **DiverseVul** | [`wagner-group/diversevul`](https://github.com/wagner-group/diversevul) | Real-world C/C++ CVE fix commits across open-source repos | Optional real-world `CWE-362` / `CWE-367` subset |

*(Additional reference benchmarks documented in `README.md`: `Big-Vul`, `Devign`/`ReVeal`, and `SecurityEval`.)*

### 3.2 Methodological Safeguards Built Into the Pipeline
To avoid common pitfalls in ML-based vulnerability detection:
1. **Unified Schema (`RaceSample`):** All sources normalize into a single Pydantic schema (`src/race_detector/schema.py`) capturing `sample_id`, `source`, `repo_id`, `file_path`, `language`, `concurrency_model`, `code`, `label` (`0` or `1`), `cwe`, `race_lines` (sorted positive 1-based line numbers), `shared_vars`, and `metadata`.
2. **Normalized SHA-256 Deduplication & Conflict Removal:** `deduplicate_samples()` collapses trivial whitespace differences before hashing and **drops all copies when identical normalized code appears with conflicting labels (`0` and `1`)**.
3. **Leakage-Free Repository-Level Splitting:** `group_stratified_split()` in `src/race_detector/split.py` assigns every `repo_id` strictly to a single split (`70% train / 15% val / 15% test`) using deterministic greedy stratified assignment so project-specific identifiers never leak across train and test sets.

---

## 4. Implemented System Architecture

```text
ml-for-race-condition/
├── configs/default.yaml                      # Validated track, split, baseline & GPU training config
├── docs/HYBRID_WORKFLOW.md                   # Local CPU + Kaggle/Colab GPU execution guide
├── notebooks/kaggle_colab_train_codebert.ipynb # Self-contained GPU notebook (Kaggle & Colab)
├── scripts/
│   ├── check_setup.py                        # Step 1 environment & pipeline smoke verification
│   ├── export_for_cloud.py                   # Packages processed splits + code + SHA-256 manifest
│   ├── train_transformer.py                  # CLI for cloud GPU / local CodeBERT fine-tuning
│   └── import_cloud_results.py               # Zip-slip-safe import & local metric recomputation
├── src/race_detector/
│   ├── config.py                             # Pydantic config validation & deterministic seeding
│   ├── data_sources.py                       # Step 2 upstream repository manifest
│   ├── features.py                           # Regex static concurrency primitive extractor
│   ├── hybrid.py                             # Bundle export, SHA-256 verification & results import
│   ├── metrics.py                            # Detection (F1, PR-AUC, ROC-AUC) & line IoU/Top-k
│   ├── schema.py                             # RaceSample schema, JSONL I/O & deduplication
│   ├── split.py                              # Zero-leakage repo-level stratified splitter
│   └── transformer_train.py                  # PyTorch + HF training loop (AMP fp16, class weights)
└── tests/                                    # 14 offline unit & integration tests
```

### Key Technical Components Implemented
- **Static Concurrency Feature Extractor (`features.py`):** Extracts line counts (`loc`, `nonempty_lines`), OpenMP directive/parallel/sync/data-clause counts, POSIX Pthread spawn/join/mutex/rwlock/cond counts, C++ `std::thread`/`mutex`/`atomic` constructs, TOCTOU filesystem syscalls (`access`, `stat`, `open`, etc.), and `sync_to_concurrency_ratio`.
- **Evaluation Module (`metrics.py`):** Computes `accuracy`, `precision`, `recall`, `f1`, `confusion_matrix`, `roc_auc`, and `pr_auc` (safely returning `None` on single-class batches), plus line-level `iou`, `precision`, `recall`, `f1`, and `top_k_hit`.
- **Hybrid GPU Trainer (`transformer_train.py` & `hybrid.py`):**
  - Uses dynamic batch padding (`tokenizer.pad`), inverse-frequency class weights in `CrossEntropyLoss`, AdamW + linear warmup, CUDA `fp16` mixed precision (`torch.amp.autocast` & `GradScaler`), and best-checkpoint selection by validation **F1**.
  - Exports `cloud_bundle.zip` with SHA-256 checksums (`manifest.json`) verified on Kaggle/Colab prior to training, and protects local import against zip-slip path traversal (`_extract_zip_safely`).

---

## 5. Verification Status (Observed Checks)

All implemented components have been verified locally after the final code edit:
- **Unit & Offline Integration Suite (`pytest -v`):** **14 passed in 6.25s** across:
  - `tests/test_config.py` (3 tests): YAML config loading, split-ratio sum validation, NumPy/PyTorch seed determinism.
  - `tests/test_schema_and_split.py` (4 tests): normalized deduplication + conflicting-label removal, JSONL roundtrip, zero `repo_id` overlap across `train`/`val`/`test`, minimum-group error handling.
  - `tests/test_metrics_and_features.py` (3 tests): OpenMP & Pthreads feature counts, detection metrics + single-class edge case, line-level IoU/top-$k$ metrics.
  - `tests/test_hybrid_and_transformer.py` (4 tests): bundle export + SHA-256 tamper detection, end-to-end offline tiny RoBERTa training + export/import roundtrip, zip-slip attack rejection, and `kaggle_colab_train_codebert.ipynb` JSON/AST syntax validation.
- **System Readiness (`scripts/check_setup.py`):** Exited `0` (Python `3.13.2`, `torch 2.10.0+cpu`, `transformers 5.3.0`, `sklearn 1.8.0`, `gcc`, `clang`, smoke check passed).
- **CLI Verification:** `--help` checks passed on `export_for_cloud.py`, `train_transformer.py`, and `import_cloud_results.py`.

---

## 6. Roadmap (Remaining Steps)

1. **Step 2 — Data Acquisition & Preprocessing:** Clone and parse `DataRaceBench`, `DRB-ML`, and `DeepRace` (and optionally filter `DiverseVul` for `CWE-362`/`CWE-367`) into deduplicated `data/processed/{train,val,test}.jsonl` splits.
2. **Step 3 — Classical ML Baseline:** Train and evaluate `TF-IDF` + `extract_concurrency_features` with `RandomForest` / gradient boosting locally as the baseline lower bound.
3. **Step 4 — Cloud GPU Transformer Training:** Export `results/cloud_bundle.zip`, fine-tune `microsoft/codebert-base` (and `microsoft/graphcodebert-base`) on Kaggle/Colab GPU, and import `transformer_results.zip` locally.
4. **Step 5 — Cross-Benchmark Evaluation:** Compare Classical ML vs. CodeBERT on `DeepRace` test split and zero-shot/fine-tuned generalization on `DRB-ML` / `DataRaceBench`.
5. **Step 6 — Error Analysis & Ablations:** Inspect false positives on safely synchronized code (e.g., proper mutex/reduction guards) and evaluate ablations (removing comments/identifiers vs. raw code).

---

## 7. CV / Resume Snippets (English)

> *Note: Replace `[...]` placeholders with measured F1 / PR-AUC numbers once Steps 3–4 experiments are executed.*

### Option A: Full Project Entry (Technical / Research CV)
**ML & Deep Learning for Race Condition Detection** — *Python, PyTorch, HuggingFace Transformers, scikit-learn, Kaggle GPU*
- Designed and initialized a reproducible ML research pipeline for detecting concurrency race conditions (**OpenMP**, **POSIX Pthreads**, **CWE-362 / CWE-367**) in C/C++ source code using a unified Pydantic schema (`RaceSample`) and static concurrency primitive feature extraction.
- Engineered leakage-free dataset preprocessing combining whitespace-normalized **SHA-256 deduplication** (removing label-conflicting collisions) with **repository-level stratified splitting** (`train`/`val`/`test`).
- Built a **Hybrid Local + Cloud GPU** training workflow (`fp16` mixed precision, class-weighted loss, dynamic batch padding) with checksum-verified bundle packaging (`manifest.json`), zip-slip-safe results ingestion, and a Kaggle/Colab training notebook for `CodeBERT` fine-tuning.
- Validated core modules and offline end-to-end transformer training/packaging pipelines with a **14-test `pytest` suite** (`100%` passing).
- *(After Steps 3–4, add: "Benchmarked classical TF-IDF/RandomForest baselines against fine-tuned CodeBERT on DeepRace and DataRaceBench-ML, achieving [X%] F1 and [Y%] PR-AUC.")*

### Option B: Concise 2-Line CV Bullet Version
- **Race Condition Detection Pipeline (`Python`, `PyTorch`, `Transformers`, `scikit-learn`):** Built a modular C/C++ concurrency bug detection framework with SHA-256 code deduplication, zero-leakage repository-level splitting, static concurrency feature extraction, and an `fp16` Kaggle/Colab GPU fine-tuning pipeline for `CodeBERT` (`14/14` automated tests passing).

### Relevant Skills Keywords for CV
`Python` · `PyTorch` · `HuggingFace Transformers` · `CodeBERT` · `scikit-learn` · `Pydantic` · `Static Code Analysis` · `C/C++ Concurrency (OpenMP, Pthreads)` · `Vulnerability Detection (CWE-362, CWE-367)` · `Kaggle / Colab GPU` · `pytest` · `Git`
