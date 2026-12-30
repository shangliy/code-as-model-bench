# CodeAsModel-Bench

**Traditional Machine Learning vs. Pure-NumPy Code-as-Model — 13 Real Benchmarks · 5 ML Domains · 101 Entries**

[![Live Leaderboard](https://img.shields.io/badge/Live%20Leaderboard-GitHub%20Pages-2563eb?style=flat-square)](https://shangliy.github.io/code-as-model-bench/)
[![Verification](https://img.shields.io/badge/SHA--256%20Re--Verified-28%2F28%20Models%20(max%20%CE%94%3D5e--6)-059669?style=flat-square)](docs/verification_report.json)
[![Entries](https://img.shields.io/badge/Entries-101%20(89%20Local%20%2B%2012%20Online%20Refs)-9333ea?style=flat-square)](docs/entries.json)
[![License: MIT](https://img.shields.io/badge/License-MIT-64748b?style=flat-square)](LICENSE)

> **Interactive Pareto Leaderboard:** [https://shangliy.github.io/code-as-model-bench/](https://shangliy.github.io/code-as-model-bench/)

![CodeAsModel-Bench 13-Benchmark Summary](docs/benchmark_summary_chart.png)

---

## Quickstart (Zero Downloads, <1 Second)

Run 3 standalone pure-NumPy models (AG News 22.8 KB zero-vocab classifier, MNIST 14.3 KB digit classifier, and California Housing 3.82 KB regressor) locally with only `numpy`:

```bash
git clone https://github.com/shangliy/code-as-model-bench.git
cd code-as-model-bench
pip install numpy
python3 scripts/demo.py
# Or test your own English headline against the 22.8 KB zero-vocab AG News file:
python3 scripts/demo.py --text "Researchers release open-source sparse matrix compiler"
```

Example output:

```text
[1] NLP · AG News (`agnews_final_hybrid.py`, 23,309 B = 22.8 KB, pure NumPy) | 0.3 ms
    -> [World   ] UN Security Council meets in Geneva over ceasefire negotiations
    -> [Sports  ] Lakers rally in fourth quarter to beat Celtics in NBA overtime thriller
    -> [Business] Federal Reserve holds interest rates steady as quarterly earnings top forecasts
    -> [Sci/Tech] Researchers release open-source compiler optimization for sparse matrix kernels
[2] CV  · MNIST (`final_solution.py`, 14,611 B = 14.3 KB, pure NumPy) | 3.8 ms
    -> synthetic '0' predicted as digit 0 | synthetic '1' -> 1 | synthetic '7' -> 7
[3] Tab · California Housing (`cal_final_hybrid.py`, 3,913 B = 3.82 KB, pure NumPy) | 0.5 ms
    -> $404,506 (SF Bay) | $306,607 (LA Basin) | $61,357 (Central Valley Inland)
```

---

## What a "Code-as-Model" File Actually Contains

Every standalone entry is a single `.py` file verified by AST to import only standard library + `numpy` (or `scipy.sparse` on RecSys) — zero PyTorch, TensorFlow, scikit-learn, XGBoost, or network I/O. For example, on the 9 non-RecSys benchmarks, analytic feature engineering (deskewed HOG, multi-scale context, feature hashing, or fixed-seed Random Fourier Features) is paired with 4-bit `zlib+base85` quantized linear weights:

```python
# Excerpt from benchmarks/cv_mnist/final_solution.py (14.3 KB total on disk)
Z = (_extract_deskew_hog_fft_curvature(X) - _MU) / _SD   # 302-dim pure-NumPy features
H = np.cos(Z @ _R_from_fixed_seed + _B)                  # zero-byte-seed RFF (D=2000)
y_hat = np.argmax(H @ _W_q4_nibble, axis=1)              # 4-bit nibble-packed weights
```

**CodeAsModel-Bench** tests how far this paradigm goes beyond toy MNIST against **Traditional ML** (`scikit-learn` Random Forest, HistGradientBoosting/GBDT, MLP, Logistic Regression, LinearSVC, TF-IDF, Markov Chains, Item-kNN, User-kNN, SVD, NMF) and **12 same-test-set Online Published References** across **13 real datasets**:

- **Computer Vision (5):** MNIST, Fashion-MNIST, CIFAR-10, **COCO-Pose (Top-Down 48×48 Crop 17-Keypoint Regression)**, **Penn-Fudan (64×64 Dense Pedestrian Segmentation)**
- **Recommender Systems (4):** MovieLens-100K, MovieLens-1M, **Amazon Digital Music 5-Core (Chronological LOO Sequential Next-Item)**, **Last.fm-2K (Social Graph + Folksonomy Tag + Play-Count)**
- **Tabular, NLP & Time-Series (4):** UCI Adult Census, California Housing, AG News (127K NLP), UCI HAR (Subject-Disjoint Sensors)

---

## 13-Benchmark Verified Results

All 28 standalone pure-NumPy/SciPy `.py` files were independently re-executed end-to-end against real held-out test splits via [`scripts/verify_all_results.py`](scripts/verify_all_results.py) — **28/28 PASS** (`max |Δ| = 0.000005`, full SHA-256 receipts in [`docs/verification_report.json`](docs/verification_report.json)). Sizes use binary units (`1 KB = 1,024 B`, `1 MB = 1,048,576 B`) and exclude Python/NumPy/SciPy runtime binaries.

### Part A — Serialized Inference Artifacts (9 Tasks: CV, Tabular, NLP, Sensors)

On these 9 benchmarks, each standalone `.py` file embeds its quantized parameters (`~72.2%` of total file bytes on average are `zlib(base85(4-bit weights))`, e.g., `80.4%` on CIFAR-10 and `93.9%` on AG News) and runs inference directly with no fitting step. **Peak serialized compression: `15,177×` on CIFAR-10 (`21.4 KB` vs. `316.8 MB` Random Forest).**

| Domain | Benchmark | Primary Metric | Best Local Trad ML | Best Code-as-Model (Pure NumPy) | Metric Δ¹ | Serialized Ratio | Online Ref (Same Official Test) |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| **CV · Cls** | **MNIST (28×28)** | Test Acc | MLP (`97.88%`, `1.56 MB`) | Final Hybrid (`98.56%`, `14.3 KB`) | **+0.68 pp** | **112× smaller** | MSR+UCB (`99.41%`, `1.91 KB`) · Cranmer (`95.0%`, `154 B`) |
| **CV · Cls** | **Fashion-MNIST** | Test Acc | GBDT (`89.16%`, `4.24 MB`) | Final Hybrid (`88.38%`, `15.3 KB`) | -0.78 pp | **284× smaller** | ResNet-18 (`93.50%`, `44.6 MB`) · LeNet-5 (`89.70%`, `234 KB`) |
| **CV · Cls** | **CIFAR-10 (RGB)** | Test Acc | Random Forest (`46.46%`, `316.8 MB`) | Final Hybrid (`64.99%`, `21.4 KB`) | **+18.53 pp** | **15,177× smaller** | `cifar10-airbench94` (`94.01%`, `7.5 MB`) · ResNet-20 (`91.25%`, `1.0 MB`) |
| **CV · Keypoints** | **COCO-Pose (17-KP)** | Test PCK@0.15 | Random Forest (`75.93%`, `9.51 MB`) | Track A Opp-HOG+TTA (`76.85%`, `6.20 KB`) | **+0.92 pp** | **1,571× smaller** | — *(48×48 crops, N=253; 136 B mean-pose prior = `73.70%`)* |
| **CV · Seg** | **Penn-Fudan Seg** | Test mIoU | MLP Patch (`0.6351`, `29.1 KB`) | 2-Stage Spatial Cascade (`0.6697`, `6.01 KB`) | **+0.0346** | **4.8× smaller** | — *(64×64 dense split; `7,643×` smaller than 44.86 MB RF)* |
| **Tabular Cls** | **UCI Adult Census** | Test ROC-AUC | GBDT (`0.9262`, `339.2 KB`) | Final Hybrid (`0.9069`, `4.65 KB`) | -0.0194 | **73× smaller** | — *(Code <5 KB Pareto; GBDT leads accuracy)* |
| **Tabular Reg** | **California Housing** | Test $R^2$ | GBDT (`0.8288`, `703.8 KB`) | Final Hybrid (`0.7981`, `3.82 KB`) | -0.0307 | **184× smaller** | — *(Code <4 KB Pareto; GBDT leads accuracy)* |
| **NLP** | **AG News (127K)** | Test Acc | LinearSVC TF-IDF (`92.43%`, `4.10 MB`) | Zero-Vocab 16K Hash (`89.59%`, `22.8 KB`) | -2.84 pp | **184× smaller** | StarSpace (`92.70%`) · fastText (`92.50%`) |
| **Time-Series** | **UCI HAR Sensors** | Test Acc | Logistic Reg (`95.59%`, `13.9 KB`) | Final Hybrid (`92.77%`, `5.78 KB`) | -2.82 pp | **2.4× smaller** | CNN-GRU (`96.71%`) · Anguita SVM (`96.40%`) |

### Part B — Runtime-Fit Recommender Algorithms (4 Tasks: RecSys)

> **Byte Accounting Disclosure (Important):** Unlike Part A, all 10 RecSys Code-as-Model files are **unfitted `fit_scorer(...)` source code (`1.7–2.7 KB`, zero stored weights)** that fit closed-form linear/graph matrices (`EASE^R`, `RP3β`, multi-lag transitions) in RAM at runtime. Traditional CF baselines (`Item-kNN`, `Markov`) are measured by their fitted dense/sparse similarity matrices on disk. We therefore do **not** quote code-vs-matrix ratios as "weight compression."

| Domain | Benchmark | Primary Metric | Best Local Trad ML (Fitted Matrix) | Best Code-as-Model (Unfitted Source) | Metric Δ¹ | Runtime / Secondary Tradeoffs |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| **RecSys · CF** | **MovieLens-100K** | Test NDCG@10 | Cosine Item-kNN (`0.1725`, `10.8 MB`) | Final Hybrid (`0.1870`, `2.71 KB` src) | **+0.0144** | Closed-form `1682×1682` EASE^R + content/time (`430 ms` fit+score) |
| **RecSys · CF** | **MovieLens-1M** | Test NDCG@10 | Cosine Item-kNN (`0.1327`, `52.4 MB`) | Track B R2 (`0.1339`, `1.87 KB` src) | **+0.0012** | Overlapping 95% CIs (`[0.1294, 0.1384]` vs. `[0.1283, 0.1372]`) |
| **RecSys · Seq** | **Amazon Music Seq** | Test NDCG@10 | 1st-Order Markov (`0.1332`, `91.4 KB`) | Multi-Lag + EASE + IUF (`0.1592`, `2.56 KB` src) | **+0.0260** | Strict chronological LOO; HR@10 `26.32%` (`134 ms` fit) |
| **RecSys · Graph** | **Last.fm-2K Social** | Test NDCG@10 | Cosine Item-kNN (`0.2553`, `81.2 MB`) | EASE + RP3β + Social + Tag (`0.2587`, `1.73 KB` src) | **+0.0033** | Materializes `4614×4614` float64 inverse (`~170 MB` RAM, `5.2s` vs `0.34s`); Item-kNN leads Recall@10 (`0.2251` vs `0.2241`), TailRecall (`0.0590` vs `0.0240`), Coverage (`33.2%` vs `16.8%`) |

¹ *Deltas are computed from unrounded 5-decimal metrics in `docs/entries.json` before rounding for display.*

---

## Honest Tradeoffs & Byte Accounting

- **What the pure-NumPy models trade off:**
  - **Inference latency on CV:** Fixed-seed RFF projections + pure-NumPy HOG/TTA are significantly slower on CPU than compiled C/Cython `sklearn` trees or BLAS MLPs — e.g., CIFAR-10 Final Hybrid takes `1,463 ms / 1k` vs. `19.4 ms / 1k` for Random Forest (**75× slower**), and MNIST Final Hybrid takes `584 ms / 1k` vs. `1.1 ms / 1k` for MLP (**522× slower**).
  - **Absolute ceiling vs. deep learning:** Published neural nets and specialized external references still win by large margins on shared official test splits (`cifar10-airbench94` `94.01%` vs. our `64.99%`; `ResNet-18` `93.50%` vs. `88.38%` on Fashion-MNIST; `MSR+UCB` `99.41%` vs. `98.56%` on MNIST).
  - **COCO-Pose scope:** Benchmark #4 evaluates top-down `48×48` person-centered crops (`N=253` test crops), not full-frame multi-person detection. A `136 B` constant mean-pose prior already scores `73.70%` PCK@0.15; our `6.20 KB` model adds `+3.15 pp` (`76.85%`) vs. `+2.23 pp` (`75.93%`) for a `9.51 MB` Random Forest.
- **Core-slice vs. exact file bytes:** Standalone pure-code sizes span **`142 B` executable core (`722 B` minimum exact file) to `28.6 KB` (`29,315 B`)**. Specifically, **25 of 28** entries (including **all 8 local winners**) report exact on-disk `.py` bytes (`os.path.getsize`), while **3 Track A golf entries** (`mnist_code_track_a` `654 B` core / `2,090 B` file; `ml100k_code_track_a` `160 B` core / `1,440 B` file; `ml1m_code_track_a` `142 B` core / `1,299 B` file) report their executable core slice matching Cranmer/Philleo conventions with full `file_bytes` shown alongside.
- **No apples-to-oranges online points:** Online published references are plotted ONLY on the **5 benchmarks** sharing the exact same official held-out test set (MNIST, Fashion-MNIST, CIFAR-10, AG News, UCI HAR).

---

## Full Verification & Reproducibility

```bash
pip install -r requirements.txt

# 1. Zero-download live inference demo (<100 ms, pure NumPy only)
python3 scripts/demo.py

# 2. CI integrity check (AST purity, path hygiene, schema check, rebuilds docs/index.html)
python3 scripts/validate_repo.py

# 3. AI-search / GEO discovery files & 7-check audit (runs on every CI push)
python3 scripts/build_geo_files.py
python3 scripts/audit_geo.py

# 4. Regenerate data-verified PNG charts (docs/og-banner.png & docs/benchmark_summary_chart.png)
python3 scripts/generate_assets.py

# 5. End-to-end held-out test re-execution (all 28 models or a subset via --only; see docs/DATASETS.md)
python3 scripts/verify_all_results.py /path/to/data
python3 scripts/verify_all_results.py /path/to/data --only mnist,ag_news
```

See [`docs/DATASETS.md`](docs/DATASETS.md) for the exact expected directory tree, primary download URLs, and `coco_pose_mini.npz` preprocessing recipe.

---

## Multi-Agent Synthesis & Algorithm-Discovery Blueprints (`persona-org`)

The benchmark synthesis, GEO audit, and v3 Automated Algorithm Discovery teams are shipped as zero-copy reusable `persona-org` blueprints in [`blueprints/`](blueprints/):

- [`blueprints/cv-code-classifier.org.py`](blueprints/cv-code-classifier.org.py) — Track A (sub-KB spectral) vs. Track B (analytic HOG+RFF) + blind leak auditor + Pareto judge
- [`blueprints/recsys-code-ranker.org.py`](blueprints/recsys-code-ranker.org.py) — Track A (closed-form EASE^R) vs. Track B (symbolic IUF+content) + chronological zero-leakage gate
- [`blueprints/repo-geo-optimizer.org.py`](blueprints/repo-geo-optimizer.org.py) — 6-role cross-squad GEO & launch audit pipeline (`geo_crawler_eng`, `geo_semantic_eng`, `brand_lead`, `gtm_operator`, `rev_code`, `skeptic_dev`)
- [`blueprints/sys-heuristic-bench.org.py`](blueprints/sys-heuristic-bench.org.py) — *(v3)* Systems Heuristic Discovery Studio: zero-weight $O(1)$ cache eviction & scheduling policies across multi-workload traces
- [`blueprints/edge-signal-c99.org.py`](blueprints/edge-signal-c99.org.py) — *(v3)* Edge Signal C99/WASM 3D-Pareto Studio: `<16 KB` zero-malloc ANSI C99 biomedical/industrial DSP compiled with `-Werror` + UBSan
- [`blueprints/algo-discovery-ood.org.py`](blueprints/algo-discovery-ood.org.py) — *(v3)* Online Bandit & OOD Symbolic Physics Studio: causal non-stationary regret & out-of-distribution equation extrapolation

---

## Frequently Asked Questions

### What is CodeAsModel-Bench?
**CodeAsModel-Bench (v2.0.0)** is a reproducible, zero-leakage benchmark suite comparing **Traditional Machine Learning** against self-contained, zero-PyTorch / zero-SGD pure-NumPy/SciPy **Code-as-Model** programs across **13 real datasets** in **5 ML domains** (Computer Vision Classification/Keypoints/Segmentation, Recommender Systems CF/Sequential/Social-Graph, Tabular Classification/Regression, NLP, and Time-Series). It evaluates **101 entries** — **89 locally verified** (`28` standalone pure-code programs + `61` Traditional ML baselines) plus **12 same-test-set online published references**.

### Where does pure-NumPy Code-as-Model beat locally evaluated Traditional ML?
Standalone pure-NumPy/SciPy Code-as-Model programs rank **#1 against all locally evaluated Traditional ML baselines** on **8 of 13 benchmarks** (4 serialized inference tasks + 4 runtime-fit RecSys tasks):
- **CIFAR-10 (RGB):** `64.99%` (`21.4 KB`) vs. Random Forest `46.46%` (`316.83 MB`) — **+18.53 pp**, **15,177× smaller** serialized artifact *(75× slower CPU inference)*
- **Penn-Fudan Seg:** `0.6697` mIoU (`6.01 KB`) vs. MLP Pixel Patch `0.6351` (`29.1 KB`) — **+0.0346**, **4.8× smaller**
- **Amazon Music Seq:** `0.1592` NDCG@10 (`2.56 KB` unfitted source) vs. 1st-Order Markov `0.1332` (`91.4 KB` matrix) — **+0.0260**
- **MovieLens-100K:** `0.1870` NDCG@10 (`2.71 KB` unfitted source) vs. Cosine Item-kNN `0.1725` (`10.79 MB` matrix) — **+0.0144**
- **COCO-Pose (17-KP):** `76.85%` PCK@0.15 (`6.20 KB`) vs. Random Forest `75.93%` (`9.51 MB`) — **+0.92 pp**, **1,571× smaller** *(top-down 48×48 crops; mean-pose prior = `73.70%`)*
- **MNIST (28×28):** `98.56%` (`14.3 KB`) vs. MLP `97.88%` (`1.56 MB`) — **+0.68 pp**, **112× smaller** *(522× slower CPU inference)*
- **Last.fm-2K Social:** `0.2587` NDCG@10 (`1.73 KB` unfitted source; `~170 MB` RAM at fit time) vs. Cosine Item-kNN `0.2553` (`81.21 MB` matrix) — **+0.0033** *(Item-kNN still leads Recall@10, TailRecall, Coverage, and speed)*
- **MovieLens-1M:** `0.1339` NDCG@10 (`1.87 KB` unfitted source) vs. Cosine Item-kNN `0.1327` (`52.39 MB` matrix) — **+0.0012** *(overlapping 95% CIs)*

Across all 13 tasks, pure-code programs account for **26 of 37 (70%)** locally verified non-dominated Pareto-frontier points.

### Where do Traditional ML (GBDT, LinearSVC, Logistic Regression) and neural networks still win?
Traditional ML retains the highest local test score on **5 of 13 benchmarks**, though Code-as-Model holds the compact Pareto frontier on each:
- **Fashion-MNIST:** HistGradientBoosting (GBDT) `89.16%` (`4.24 MB`) vs. Code `88.38%` (`15.3 KB`, `-0.78 pp`, `284× smaller`)
- **UCI Adult Census:** HistGradientBoosting (GBDT) `0.9262` ROC-AUC (`339.2 KB`) vs. Code `0.9069` (`4.65 KB`, `-0.0194`, `73× smaller`)
- **California Housing:** HistGradientBoosting Regressor (GBDT) `0.8288` $R^2$ (`703.8 KB`) vs. Code `0.7981` (`3.82 KB`, `-0.0307`, `184× smaller`)
- **AG News (127K NLP):** LinearSVC TF-IDF `92.43%` (`4.10 MB`) vs. Code `89.59%` (`22.8 KB`, `-2.84 pp`, `184× smaller`)
- **UCI HAR Sensors:** Logistic Regression `95.59%` (`13.9 KB`) vs. Code `92.77%` (`5.78 KB`, `-2.82 pp`, `2.4× smaller`)

On shared official held-out test splits, published deep neural networks and specialized external references lead in peak absolute accuracy: `cifar10-airbench94` (`94.01%`, `7.51 MB`) on CIFAR-10, `ResNet-18` (`93.50%`, `44.63 MB`) on Fashion-MNIST, `Multi-Scale Separable CNN-GRU` (`96.71%`, `1.72 MB`) on UCI HAR, `StarSpace` (`92.70%`, `19.07 MB`) on AG News, and `MSR + UC Berkeley 4-Agent Search` (`99.41%`, `1.91 KB`) on MNIST.

### How are CodeAsModel-Bench results verified for purity and reproducibility?
Every standalone pure-code model passes two automated checks: (1) static AST purity and path-hygiene verification via [`scripts/validate_repo.py`](scripts/validate_repo.py) forbidding `torch`, `tensorflow`, `keras`, `jax`, `flax`, `sklearn`, `xgboost`, `lightgbm`, `catboost`, `cv2`, `PIL`, `urllib`, `requests`, and `http` imports, and (2) independent end-to-end re-execution against real held-out test splits via [`scripts/verify_all_results.py`](scripts/verify_all_results.py). All **28/28** standalone models pass with **`max |Δ| = 0.000005` (`5e-06`)** and cryptographic SHA-256 receipts published in [`docs/verification_report.json`](docs/verification_report.json).

### How is model byte footprint measured and compared fairly?
All footprints use binary units (`1 KB = 1,024 B`, `1 MB = 1,048,576 B`) excluding Python/NumPy/SciPy runtime binaries. Standalone pure-code sizes span **`142 B` executable core (`722 B` min exact file) to `28.6 KB` (`29,315 B`)**, with **25 of 28** entries (including all 8 local winners) reporting exact on-disk `.py` bytes and **3 Track A golf entries** reporting core slice bytes alongside full `file_bytes`. Crucially, the **9 CV/Tabular/NLP/Sensor tasks** are serialized inference artifacts (embedding ~72% 4-bit zlib+base85 quantized weights, peak `15,177×` smaller on CIFAR-10), whereas the **4 RecSys tasks** are unfitted `fit_scorer` algorithms (`1.7–2.7 KB` source code) that materialize CF matrices in RAM at runtime.

---

## Machine-Readable & AI Search Endpoints

- [`llms.txt`](llms.txt) — Concise LLM-ready index & verified takeaways ([GitHub Pages](https://shangliy.github.io/code-as-model-bench/llms.txt))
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
