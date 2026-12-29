# CodeAsModel-Bench

**Traditional Machine Learning vs. Code-as-Model — 13 Real Benchmarks · 5 ML Domains · 101 Verified Entries**

[![Live Leaderboard](https://img.shields.io/badge/Live%20Leaderboard-GitHub%20Pages-2563eb?style=flat-square)](https://shangliy.github.io/code-as-model-bench/)
[![Verification](https://img.shields.io/badge/SHA--256%20Re--Verified-28%2F28%20Models%20(max%20%CE%94%3D5e--6)-059669?style=flat-square)](docs/verification_report.json)
[![Entries](https://img.shields.io/badge/Entries-101%20(89%20Local%20%2B%2012%20Online%20Refs)-9333ea?style=flat-square)](docs/entries.json)
[![License: MIT](https://img.shields.io/badge/License-MIT-64748b?style=flat-square)](LICENSE)

> **Interactive Pareto Arena:** 👉 **[https://shangliy.github.io/code-as-model-bench/](https://shangliy.github.io/code-as-model-bench/)**

![CodeAsModel-Bench 13-Benchmark Summary](docs/benchmark_summary_chart.png)

---

## Why CodeAsModel-Bench?

In late 2026, a wave of **"Code-as-Model"** breakthroughs—Miles Cranmer's 154-byte 3-line NumPy MNIST classifier, Joe Philleo's 993-byte Codex classifier, and MSR + UC Berkeley's 4-agent 1,957-byte search—reignited a fundamental ML question: **how far can self-contained, zero-PyTorch / zero-SGD pure-NumPy programs go beyond toy MNIST?**

**CodeAsModel-Bench** is a reproducible, zero-leakage benchmark suite comparing **Traditional ML** (`scikit-learn` Random Forest, HistGradientBoosting/GBDT, MLP, Logistic Regression, LinearSVC, TF-IDF, Markov Chains, Item-kNN, User-kNN, SVD, NMF), **Pure-Code Models** (AST-verified zero-DL standalone `.py` programs), and **12 verified same-test-set Online Published References** across **13 real datasets**:

- **Computer Vision (5):** MNIST, Fashion-MNIST, CIFAR-10, **COCO-Pose (17-Keypoint 2D Human Pose Detection)**, **Penn-Fudan (Dense Pixel Semantic Segmentation)**
- **Recommender Systems (4):** MovieLens-100K, MovieLens-1M, **Amazon Digital Music 5-Core (Chronological LOO Sequential Next-Item)**, **Last.fm-2K (Social Graph + Folksonomy Tag + Play-Count)**
- **Tabular, NLP & Time-Series (4):** UCI Adult Census, California Housing, AG News (127K NLP), UCI HAR (Subject-Disjoint Sensors)

---

## 13-Benchmark Summary (100% Verified Results)

All 28 standalone pure-NumPy/SciPy `.py` files were independently re-executed end-to-end against real held-out test splits via [`scripts/verify_all_results.py`](scripts/verify_all_results.py) — **28/28 PASS** (`max |Δ| = 0.000005`, full SHA-256 receipts in [`docs/verification_report.json`](docs/verification_report.json)). Sizes below use binary `KB = 1,024 B`, `MB = 1,048,576 B` matching the live leaderboard and charts.

| Domain | Benchmark | Primary Metric | Best Traditional ML | Best Code-as-Model (Pure NumPy) | Metric Δ | Footprint Ratio | Online Ref (Same Official Test) |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| **CV · Cls** | **MNIST (28×28)** | Test Acc | MLP (`97.88%`, `1.56 MB`) | Final Hybrid (`98.56%`, `14.3 KB`) | **+0.68 pp** | **112× smaller** | MSR+UCB (`99.41%`, `1.91 KB`) · Cranmer (`95.0%`, `154 B`) |
| **CV · Cls** | **Fashion-MNIST** | Test Acc | GBDT (`89.16%`, `4.24 MB`) | Final Hybrid (`88.38%`, `15.3 KB`) | -0.78 pp | **284× smaller** | ResNet-18 (`93.50%`, `44.6 MB`) · LeNet-5 (`89.70%`, `234 KB`) |
| **CV · Cls** | **CIFAR-10 (RGB)** | Test Acc | Random Forest (`46.46%`, `316.8 MB`) | Final Hybrid (`64.99%`, `21.4 KB`) | **+18.53 pp** | **15,177× smaller** | `cifar10-airbench94` (`94.01%`, `7.5 MB`) · ResNet-20 (`91.25%`, `1.0 MB`) |
| **CV · Pose** | **COCO-Pose (17-KP)** | Test PCK@0.15 | Random Forest (`75.93%`, `9.51 MB`) | Track A Opp-HOG+TTA (`76.85%`, `6.20 KB`) | **+0.92 pp** | **1,571× smaller** | — *(compact 48×48 image-disjoint split)* |
| **CV · Seg** | **Penn-Fudan Seg** | Test mIoU | MLP Patch (`0.6351`, `29.1 KB`) | 2-Stage Spatial Cascade (`0.6697`, `6.01 KB`) | **+0.0346** | **4.8× smaller** | — *(64×64 dense split; **7,643×** smaller vs RF)* |
| **RecSys · CF** | **MovieLens-100K** | Test NDCG@10 | Cosine Item-kNN (`0.1725`, `10.8 MB`) | Final Hybrid (`0.1870`, `2.71 KB`) | **+0.0144** | **4,078× smaller** | — *(strict chronological 70/10/20 split)* |
| **RecSys · CF** | **MovieLens-1M** | Test NDCG@10 | Cosine Item-kNN (`0.1327`, `52.4 MB`) | Track B R2 (`0.1339`, `1.87 KB`) | **+0.0012** | **28,673× smaller** | — *(strict chronological 70/10/20 split)* |
| **RecSys · Seq** | **Amazon Music Seq** | Test NDCG@10 | 1st-Order Markov (`0.1332`, `91.4 KB`) | Multi-Lag + EASE + IUF (`0.1592`, `2.56 KB`) | **+0.0260** | **35.7× smaller** | — *(strict chronological LOO; HR@10 `26.32%`)* |
| **RecSys · Graph** | **Last.fm-2K Social** | Test NDCG@10 | Cosine Item-kNN (`0.2553`, `81.2 MB`) | EASE + RP3β + Social + Tag (`0.2587`, `1.73 KB`) | **+0.0033** | **47,975× smaller** | — *(zero-leakage tri-modal graph split)* |
| **Tabular Cls** | **UCI Adult Census** | Test ROC-AUC | GBDT (`0.9262`, `339.2 KB`) | Final Hybrid (`0.9069`, `4.65 KB`) | -0.0194 | **73× smaller** | — *(Code < 5KB Pareto; **9,253×** vs RF)* |
| **Tabular Reg** | **California Housing** | Test $R^2$ | GBDT (`0.8288`, `703.8 KB`) | Final Hybrid (`0.7981`, `3.82 KB`) | -0.0307 | **184× smaller** | — *(Code < 4KB Pareto; **45,043×** vs RF)* |
| **NLP** | **AG News (127K)** | Test Acc | LinearSVC TF-IDF (`92.43%`, `4.10 MB`) | Zero-Vocab 16K Hash (`89.59%`, `22.8 KB`) | -2.84 pp | **184× smaller** | StarSpace (`92.70%`) · fastText (`92.50%`) |
| **Time-Series** | **UCI HAR Sensors** | Test Acc | Logistic Reg (`95.59%`, `13.9 KB`) | Final Hybrid (`92.77%`, `5.78 KB`) | -2.82 pp | **2.4× smaller** | CNN-GRU (`96.71%`) · Anguita SVM (`96.40%`) |

### Honest Byte Accounting & Protocol Transparency

- **25 of 28** standalone Code-as-Model entries report **exact on-disk `.py` file bytes** (`os.path.getsize`).
- **3 ultra-compact Track A golf entries** (`mnist_code_track_a` `654 B` core / `2,090 B` file; `ml100k_code_track_a` `160 B` core / `1,440 B` file; `ml1m_code_track_a` `142 B` core / `1,299 B` file) report the executable core slice matching Cranmer/Philleo conventions while transparently displaying full annotated `file_bytes` right next to it in the leaderboard.
- **No apples-to-oranges online points:** Online published references are plotted ONLY on the 5 benchmarks where they evaluate on the **exact same official held-out test set** (MNIST, Fashion-MNIST, CIFAR-10, AG News, UCI HAR).

---

## Independent Verification & Reproducibility

```bash
git clone https://github.com/shangliy/code-as-model-bench.git
cd code-as-model-bench

# 1. CI integrity check (AST purity across all 28 standalone pure-NumPy models + rebuilds docs/index.html)
python3 scripts/validate_repo.py

# 2. Full end-to-end held-out test re-execution of all 28 standalone models (requires datasets in ./data)
python3 scripts/verify_all_results.py /path/to/data

# 3. Regenerate data-verified PNG charts (docs/og-banner.png & docs/benchmark_summary_chart.png)
python3 scripts/generate_assets.py
```

---

## Multi-Agent Synthesis Blueprints (`persona-org` v0.3.0)

Core CV and RecSys Code-as-Model entries were synthesized via a reusable dual-track parallel tournament architecture in [`blueprints/`](blueprints/):

- [`blueprints/cv-code-classifier.org.py`](blueprints/cv-code-classifier.org.py) — Track A (sub-KB spectral) vs. Track B (analytic HOG+RFF) + blind leak auditor + Pareto judge
- [`blueprints/recsys-code-ranker.org.py`](blueprints/recsys-code-ranker.org.py) — Track A (closed-form EASE^R) vs. Track B (symbolic IUF+content) + chronological zero-leakage gate

---

## Frequently Asked Questions (Direct Answers)

### What is CodeAsModel-Bench?
**CodeAsModel-Bench (v2.0.0)** is a reproducible, zero-leakage benchmark suite comparing **Traditional Machine Learning** against self-contained, zero-PyTorch / zero-SGD pure-NumPy/SciPy **Code-as-Model** programs across **13 real datasets** in **5 ML domains** (Computer Vision Classification/Pose/Segmentation, Recommender Systems CF/Sequential/Social-Graph, Tabular Classification/Regression, NLP, and Time-Series). It evaluates **101 verified entries** — **89 locally verified** (`28` standalone pure-code programs + `61` Traditional ML baselines) plus **12 same-test-set online published references** — comparing held-out primary metrics against exact byte footprint.

### Where does pure-NumPy Code-as-Model beat Traditional ML across the 13 benchmarks?
Standalone pure-NumPy/SciPy Code-as-Model programs rank **#1 overall** against all locally evaluated Traditional ML baselines on **8 of 13 benchmarks**:
- **CIFAR-10 (RGB):** `64.99%` (`21.4 KB`) vs. Random Forest `46.46%` (`316.83 MB`) — **+18.53 pp**, **15,177× smaller**
- **Penn-Fudan Seg:** `0.6697` mIoU (`6.01 KB`) vs. MLP Pixel Patch `0.6351` (`29.1 KB`) — **+0.0346**, **4.8× smaller**
- **Amazon Music Seq:** `0.1592` NDCG@10 (`2.56 KB`) vs. 1st-Order Markov Chain `0.1332` (`91.4 KB`) — **+0.0260**, **35.7× smaller**
- **MovieLens-100K:** `0.1870` NDCG@10 (`2.71 KB`) vs. Cosine Item-kNN `0.1725` (`10.79 MB`) — **+0.0144**, **4,078× smaller**
- **COCO-Pose (17-KP):** `76.85%` PCK@0.15 (`6.20 KB`) vs. Random Forest Regressor `75.93%` (`9.51 MB`) — **+0.92 pp**, **1,571× smaller**
- **MNIST (28×28):** `98.56%` (`14.3 KB`) vs. MLP `97.88%` (`1.56 MB`) — **+0.68 pp**, **112× smaller**
- **Last.fm-2K Social:** `0.2587` NDCG@10 (`1.73 KB`) vs. Cosine Item-kNN `0.2553` (`81.21 MB`) — **+0.0033**, **47,975× smaller** *(peak compression)*
- **MovieLens-1M:** `0.1339` NDCG@10 (`1.87 KB`) vs. Cosine Item-kNN `0.1327` (`52.39 MB`) — **+0.0012**, **28,673× smaller**

Across all 13 tasks, pure-code programs account for **26 of 37 (70%)** locally verified non-dominated Pareto-frontier points.

### Where do Traditional ML (GBDT, LinearSVC, Logistic Regression) and neural networks still win?
Traditional ML retains the highest local test score on **5 of 13 benchmarks**, though Code-as-Model still holds the compact Pareto frontier on every one:
- **Fashion-MNIST:** HistGradientBoosting (GBDT) `89.16%` (`4.24 MB`) vs. Code `88.38%` (`15.3 KB`, `-0.78 pp`, `284× smaller`)
- **UCI Adult Census:** HistGradientBoosting (GBDT) `0.9262` ROC-AUC (`339.2 KB`) vs. Code `0.9069` (`4.65 KB`, `-0.0194`, `73× smaller`)
- **California Housing:** HistGradientBoosting Regressor (GBDT) `0.8288` $R^2$ (`703.8 KB`) vs. Code `0.7981` (`3.82 KB`, `-0.0307`, `184× smaller`)
- **AG News (127K NLP):** LinearSVC TF-IDF `92.43%` (`4.10 MB`) vs. Code `89.59%` (`22.8 KB`, `-2.84 pp`, `184× smaller`)
- **UCI HAR Sensors:** Logistic Regression `95.59%` (`13.9 KB`) vs. Code `92.77%` (`5.78 KB`, `-2.82 pp`, `2.4× smaller`)

On shared official held-out test splits, deep neural networks and specialized external references also lead in peak absolute accuracy: `cifar10-airbench94` (`94.01%`, `7.51 MB`) on CIFAR-10, `ResNet-18` (`93.50%`, `44.63 MB`) on Fashion-MNIST, `Multi-Scale Separable CNN-GRU` (`96.71%`, `1.72 MB`) on UCI HAR, `StarSpace` (`92.70%`, `19.07 MB`) on AG News, and `MSR + UC Berkeley 4-Agent Search` (`99.41%`, `1.91 KB`) on MNIST.

### How are CodeAsModel-Bench results verified for purity and reproducibility?
Every standalone pure-code model passes two automated checks: (1) static AST purity verification via [`scripts/validate_repo.py`](scripts/validate_repo.py) forbidding `torch`, `tensorflow`, `keras`, `jax`, `flax`, `sklearn`, `xgboost`, `lightgbm`, `catboost`, `cv2`, `PIL`, `urllib`, `requests`, and `http` imports, and (2) independent end-to-end re-execution against real held-out test splits via [`scripts/verify_all_results.py`](scripts/verify_all_results.py). All **28/28** standalone models pass with **`max |Δ| = 0.000005` (`5e-06`)** and cryptographic SHA-256 receipts published in [`docs/verification_report.json`](docs/verification_report.json).

### How is model byte footprint measured and compared fairly?
All footprints use binary units (`1 KB = 1,024 B`, `1 MB = 1,048,576 B`), with standalone Code-as-Model sizes spanning **`142 B` to `28.6 KB` (`29,315 B`)**. Specifically, **25 of 28** standalone Code-as-Model entries report exact on-disk `.py` file bytes (`os.path.getsize`), while **3 ultra-compact Track A golf entries** (`mnist_code_track_a` `654 B` core / `2,090 B` file; `ml100k_code_track_a` `160 B` core / `1,440 B` file; `ml1m_code_track_a` `142 B` core / `1,299 B` file) report their executable core slice alongside full `file_bytes`. Online published references are plotted strictly on the **5 benchmarks** sharing the exact same official held-out test split (MNIST, Fashion-MNIST, CIFAR-10, AG News, UCI HAR).

---

## Machine-Readable & AI Search Endpoints

- [`llms.txt`](llms.txt) — Concise LLM-ready index & key verified takeaways ([GitHub Pages](https://shangliy.github.io/code-as-model-bench/llms.txt))
- [`docs/llms-full.txt`](docs/llms-full.txt) — Complete 13-benchmark verified reference tables, splits, and pure-code specs ([GitHub Pages](https://shangliy.github.io/code-as-model-bench/llms-full.txt))
- [`docs/entries.json`](docs/entries.json) — Structured JSON dataset of all 101 benchmark entries, Pareto flags, and secondary metrics ([GitHub Pages](https://shangliy.github.io/code-as-model-bench/entries.json))
- [`docs/verification_report.json`](docs/verification_report.json) — Cryptographic SHA-256 re-verification receipts for all 28 standalone pure-NumPy/SciPy models ([GitHub Pages](https://shangliy.github.io/code-as-model-bench/verification_report.json))
- [`CITATION.cff`](CITATION.cff) — Machine-readable Citation File Format metadata

---

## Citation

```bibtex
@misc{codeasmodelbench2026,
  title  = {CodeAsModel-Bench: Traditional Machine Learning vs. Pure-Code Models Across 13 Benchmarks},
  author = {shangliy},
  year   = {2026},
  url    = {https://github.com/shangliy/code-as-model-bench}
}
```
