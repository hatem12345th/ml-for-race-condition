# ML / Deep Learning for Race Condition Detection

> **Status:** Project initialization & literature/dataset survey  
> **Reference Paper Pending:** IEEE Xplore document `11650346` (pending title/abstract confirmation from user to align exact model details)

---

## 1. Problem Overview

A **race condition** occurs when multiple threads, processes, or asynchronous requests access or modify a shared resource without proper synchronization, making program behavior dependent on execution timing or interleaving. In security and reliability benchmarks, these commonly appear as:

- **Data Races (Shared-Memory Concurrency):** Unsynchronized concurrent reads/writes where at least one access is a write (common in C/C++ Pthreads and OpenMP).
- **CWE-362:** Concurrent Execution using Shared Resource with Improper Synchronization.
- **CWE-367 (TOCTOU):** Time-of-Check to Time-of-Use race conditions.
- **Web / API / Distributed Races:** Server-side request races and business-logic concurrency flaws across parallel HTTP/database operations.

Traditional detectors split into **static analyzers** (fast, but often high false positives or limited inter-procedural modeling) and **dynamic analyzers** like ThreadSanitizer/Helgrind (accurate on observed runs, but high runtime overhead and miss unexercised thread interleavings). **Machine Learning (ML) / Deep Learning (DL)** aims to learn structural, semantic, or scheduling patterns directly from code, program graphs, or execution feedback.

---

## 2. Main Research Directions (Literature Summary)

| Approach | Representative Work | Representation & Model | Output Granularity |
| :--- | :--- | :--- | :--- |
| **AST Sequence + CNN** | **DeepRace** (*Tehrani et al., arXiv:1907.07110*) | AST token sequences + CNN + Class Activation Map (CAM) | File classification + line localization |
| **Concurrency Graphs + GNN** | **Convul** (*arXiv, Aug 2025*) | Concurrent Code Property Graph (CCPG) + CodeBERT node embeddings + Relational GCN (RGCN) | Concurrency bug detection & localization |
| **Static OpenMP GNN** | **GORC** (*Tran et al., ISC 2025*) | Graph representation of dependencies, control flow & OpenMP constructs + GNN | Static OpenMP data race detection |
| **Code LMs / LLMs** | **DRB-ML** & **DRDBench / FineEval-Race** (*ICLR 2026 submission*) | Prompted source code / fine-tuned LLMs, CodeBERT, GraphCodeBERT, UniXcoder | Binary detection + fine-grained line/variable reasoning |
| **RL-Refined Vulnerability Localization** | *RL + CodeBERT (2024–2025)* | Pretrained code model + Reinforcement Learning reward optimization (evaluated on CWE-362) | Fine-grained token/line localization (IoU) |
| **RL Thread Scheduling / Concurrency Fuzzing** | **QL** (*Microsoft Research*), **Razzer**, **KRACE** | Q-learning / coverage-guided fuzzing + controlled thread interleaving | Runtime dynamic race triggering |
| **Web / API / Agentic Races** | **ReqRacer**, **Raccoon**, **RACEDB**, **TOCTOU-Bench** | Happens-before HTTP/DB modeling, LLM/agent state-mismatch checks | Server-side / workflow TOCTOU detection |

---

## 3. Datasets & Benchmarks Explained

Choosing the right dataset depends on whether you target **C/C++ multithreaded code (OpenMP / Pthreads)**, **CVE/CWE-level vulnerability datasets**, or **LLM evaluation**:

### A. Dedicated Concurrency / Data-Race Datasets
1. **DeepRace Corpus (OpenMP & POSIX)**
   - **Size:** Over 15,800 C/C++ source files mined from GitHub (~5,000+ OpenMP files, ~8,000+ POSIX Pthreads files).
   - **Use Case:** Training and testing sequence/AST-based binary classifiers and CAM-based line localizers.
   - **Repo:** `https://github.com/tehranixyz/DeepRace`

2. **DataRaceBench & DataRaceBench-ML (`DRB-ML`)**
   - **Size:** Built on DataRaceBench (V1.4.1 has 120+ self-contained parallel C/C++ and Fortran microbenchmarks divided into `race-yes` and `race-no`).
   - **ML Features:** `DRB-ML` adds structured metadata (`data_race: true/false`, variable names, line numbers, read/write operations, `code_len`) and prompt-response pairs for LLM fine-tuning.
   - **Best Use:** Clean unit-level validation and LLM evaluation/fine-tuning (small size makes it better for benchmarking/fine-tuning than training deep models from scratch).
   - **Repos:** `https://github.com/HPC-FAIR/DRB-ML-Dataset` and `https://github.com/thelechen/DataRaceBench-ML`

3. **DRDBench + FineEval-Race**
   - **Size:** 1,003 real-world and handcrafted Pthreads programs, including 549 annotated data races across 226 buggy programs with line-level locations.
   - **Best Use:** Fine-grained data race localization benchmarking (especially for LLMs or line-level detectors).

4. **Convul Concurrency Dataset**
   - **Size:** 41,317 concurrency bug instances filtered from DiverseVul, Big-Vul, SARD, and DeepRace using concurrency keywords (`lock`, `deadlock`, `mutex`, `race`) plus manual verification.
   - **Best Use:** Large-scale training of graph-based (CCPG + RGCN) or transformer models.

### B. General Vulnerability Datasets (CWE-362 / CWE-367 Subsets)
- **DiverseVul / Big-Vul / Devign / SecurityEval:** Real-world C/C++ CVE commits and security benchmarks containing `CWE-362` and `CWE-367` samples.
- **Caveat:** Race condition samples are much sparser than memory-corruption CWEs (e.g., buffer overflows), so class imbalance handling and careful filtering are required.

### C. Web / Agentic TOCTOU Benchmarks
- **TOCTOU-Bench:** Evaluates time-of-check to time-of-use flaws in LLM/API agent workflows where external state changes between planning and execution.

---

## 4. Key Challenges to Plan Around

1. **Context Beyond Single Functions:** Race conditions often span two or more functions/threads sharing memory or locks; single-function snippets miss inter-procedural synchronization.
2. **Syntax vs. Semantics Overfitting:** Token-only models frequently memorize keywords (`pthread_mutex`, `#pragma omp`) rather than learning whether a lock actually protects the shared write.
3. **Data Leakage in Splits:** Random file-level splits can leak near-duplicate functions from the same GitHub repository across train and test sets; always split at the **repository/project level** and deduplicate.
4. **Coarse vs. Fine-Grained Labels:** Knowing a file has a race is far less actionable than pinpointing the conflicting lines/variables (`line A` write vs. `line B` read/write).

---

## 5. Step-by-Step Project Plan

### Step 1: Lock Scope & Target Track ✅ Completed
- **Selected Track:** **Track A (Static Feature/TF-IDF Baseline -> Pretrained Code LM `microsoft/codebert-base`)**, tailored for CPU training/evaluation (`8` cores, `15 GiB` RAM, no GPU).
- **Target Domain:** Shared-memory C/C++ concurrency race conditions (**OpenMP**, **POSIX Pthreads**, plus **CWE-362 / CWE-367**).
- **Repository & Core Scaffold Initialized:**
  - `configs/default.yaml`: Validated project, split, baseline, and transformer settings.
  - `src/race_detector/schema.py`: Unified `RaceSample` schema, JSONL I/O, and SHA-256 normalized deduplication (dropping label-conflicting code hashes).
  - `src/race_detector/split.py`: Leakage-free `group_stratified_split` ensuring zero `repo_id` overlap across `train` / `val` / `test`.
  - `src/race_detector/features.py` & `src/race_detector/metrics.py`: Static concurrency primitive extractor and detection/line-localization metrics.
  - `scripts/check_setup.py` & `tests/`: Automated readiness and unit tests.

### Step 2: Data Acquisition & Preprocessing
- Download chosen corpus (e.g., `DRB-ML` + `DRDBench` + filtered `DiverseVul`/`DeepRace`).
- Deduplicate samples and normalize comments/formatting where appropriate.
- Create **repository-level** train / validation / test splits to prevent leakage.
- Verify label schema: `(code, label, race_lines, shared_vars, concurrency_model)`.

### Step 3: Baseline Models
- Implement a fast classic baseline (e.g., TF-IDF / static concurrency feature vector + XGBoost/RandomForest) to establish a lower bound.
- Compare with a classical static analyzer (e.g., compiler warnings / ThreadSanitizer on compilable microbenchmarks like DataRaceBench) if applicable.

### Step 4: Deep Learning Model Training
- Build a clean PyTorch / HuggingFace / PyTorch Geometric pipeline:
  - Tokenize or extract AST/CPG graphs.
  - Handle class imbalance (weighted loss / focal loss / balanced sampling).
  - Train and log hyperparameters, seeds, and validation curves.

### Step 5: Evaluation & Localization Metrics
- **Detection level:** Accuracy, Precision, Recall, Macro/Binary F1, ROC-AUC, PR-AUC.
- **Localization level (if line annotations exist):** Top-k line accuracy, line-level F1, IoU on conflicting line pairs.
- **Generalization test:** Train on mined/large corpus (`DeepRace` / filtered `DiverseVul`), evaluate zero-shot or fine-tuned performance on curated benchmarks (`DataRaceBench`, `DRDBench`).

### Step 6: Error Analysis & Ablations
- Inspect false positives (properly locked code misclassified due to shared-variable keywords) and false negatives (missing inter-procedural lock/thread context).
- Run ablations (e.g., raw code tokens vs. AST/graph edges, or removing comments/identifiers).

---

## 6. Repository Structure & Quickstart

```text
ml-for-race-condition/
├── README.md
├── pyproject.toml                 # Package metadata & pytest configuration
├── requirements.txt               # Python dependencies
├── configs/
│   └── default.yaml               # Locked Step 1 scope, split, baseline, and hybrid GPU configs
├── docs/
│   └── HYBRID_WORKFLOW.md         # Local CPU + Kaggle/Colab GPU execution guide
├── data/
│   ├── raw/                       # Downloaded datasets (gitignored)
│   └── processed/                 # Deduplicated splits & processed corpora (gitignored)
├── scripts/
│   ├── check_setup.py             # Step 1 verification & hardware readiness check
│   ├── export_for_cloud.py        # Export dataset/code zip + SHA-256 manifest for Kaggle/Colab
│   ├── train_transformer.py       # Cloud GPU / local transformer training CLI
│   └── import_cloud_results.py    # Import cloud GPU predictions & verify metrics locally
├── src/race_detector/
│   ├── __init__.py
│   ├── config.py                  # Pydantic config validation & deterministic seeding
│   ├── data_sources.py            # Step 2 upstream dataset manifest
│   ├── features.py                # Static concurrency primitive feature extractor
│   ├── hybrid.py                  # Cloud bundle export, checksum check & results import
│   ├── metrics.py                 # Detection (F1/AUC) & line localization (IoU/Top-k)
│   ├── schema.py                  # Unified RaceSample schema, JSONL I/O & dedup
│   ├── split.py                   # Leakage-free repo-level stratified splitter
│   └── transformer_train.py       # PyTorch/HF training & AMP GPU loop
├── tests/                         # Unit tests for config, schema, split, features, metrics & hybrid
├── notebooks/
│   └── kaggle_colab_train_codebert.ipynb  # Ready-to-run Kaggle/Colab GPU notebook
└── results/                       # Metrics, confusion matrices, ablation reports
```

### Quickstart (Verify Step 1 & Hybrid Workflow)
```bash
pytest -v
python3 scripts/check_setup.py
```

See [docs/HYBRID_WORKFLOW.md](docs/HYBRID_WORKFLOW.md) for the Kaggle / Google Colab GPU training workflow.

---

## 7. Verified Links & References

### Core ML / DL Papers for Data Races & Concurrency Bugs
- **DeepRace:** [arXiv:1907.07110](https://arxiv.org/abs/1907.07110) | [GitHub (`tehranixyz/DeepRace`)](https://github.com/tehranixyz/DeepRace)
- **DataRaceBench & DRB-ML:** [DataRaceBench V1.4.1 / DRB-ML V0.1 (`arXiv:2308.08473`)](https://arxiv.org/abs/2308.08473) | [Data Race Detection Using LLMs (`arXiv:2308.07505`)](https://arxiv.org/abs/2308.07505) | [SC-W 2023 DOI (`10.1145/3624062.3624088`)](https://doi.org/10.1145/3624062.3624088)
- **Convul (CCPG + CodeBERT + RGCN):** [arXiv:2508.20911](https://arxiv.org/abs/2508.20911)
- **GORC (OpenMP Static GNN Checker, ISC 2025):** [DOI (`10.23919/isc.2025.11017732`)](https://doi.org/10.23919/isc.2025.11017732) | [DBLP](https://dblp.org/rec/conf/supercomputer/TranLPGG25) | [ResearchGate](https://www.researchgate.net/publication/396518149_GORC_A_Graph_Neural_Network_Based_Static_Data_Race_Checker_for_OpenMP)
- **Enhancing Fine-Grained Vulnerability Detection With RL (IEEE TSE 2025):** [DOI (`10.1109/TSE.2025.3603400`)](https://doi.org/10.1109/TSE.2025.3603400)
- **TOCTOU-Bench / Agentic TOCTOU:** [arXiv:2508.17155](https://arxiv.org/abs/2508.17155)

### Dynamic / RL Concurrency Testing & Web Race Detection
- **QL (Learning-Based Controlled Concurrency Testing, OOPSLA):** [ACM DL](https://dl.acm.org/doi/10.1145/3428298) | [Microsoft Research](https://www.microsoft.com/en-us/research/publication/learning-based-controlled-concurrency-testing/)
- **Razzer (Kernel Race Fuzzing):** [GitHub (`compsec-snu/razzer`)](https://github.com/compsec-snu/razzer)
- **KRACE (Kernel FS Data Race Fuzzing):** [GitHub (`sslab-gatech/krace`)](https://github.com/sslab-gatech/krace)
- **ReqRacer (Server-Side Web Request Races):** [GitHub (`caseqiu213/reqracer_fse_artifact`)](https://github.com/caseqiu213/reqracer_fse_artifact)

### Datasets & Repositories
- **DataRaceBench (LLNL):** [GitHub (`LLNL/dataracebench`)](https://github.com/LLNL/dataracebench)
- **DataRaceBench-ML (`DRB-ML`):** [GitHub (`thelechen/DataRaceBench-ML`)](https://github.com/thelechen/DataRaceBench-ML) | [GitHub (`HPC-FAIR/DRB-ML-Dataset`)](https://github.com/HPC-FAIR/DRB-ML-Dataset)
- **DeepRace Dataset/Code:** [GitHub (`tehranixyz/DeepRace`)](https://github.com/tehranixyz/DeepRace)
- **DiverseVul:** [GitHub (`wagner-group/diversevul`)](https://github.com/wagner-group/diversevul)
- **Big-Vul:** [GitHub (`rshariffdeen/Big-Vul`)](https://github.com/rshariffdeen/Big-Vul) | [LineVul (`awsm-research/LineVul`)](https://github.com/awsm-research/LineVul)
- **Devign / ReVeal:** [GitHub (`epicosy/devign`)](https://github.com/epicosy/devign) | [GitHub (`saikat107/Devign`)](https://github.com/saikat107/Devign) | [GitHub (`VulDetProject/ReVeal`)](https://github.com/VulDetProject/ReVeal)
- **SecurityEval:** [GitHub (`s2e-lab/SecurityEval`)](https://github.com/s2e-lab/SecurityEval)

---

## Next Step (Step 2: Data Acquisition & Preprocessing)
Download and normalize **DataRaceBench / DRB-ML** (`thelechen/DataRaceBench-ML`, `LLNL/dataracebench`) and **DeepRace** (`tehranixyz/DeepRace`) into `RaceSample` JSONL splits under `data/processed/`.
