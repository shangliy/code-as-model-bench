# CodeAsModel-Bench

**Traditional Machine Learning vs. Code-as-Model — 13 Benchmarks · 5 ML Domains · 92 Verified Entries**

[![Live Leaderboard](https://img.shields.io/badge/Live%20Leaderboard-GitHub%20Pages-2563eb?style=flat-square)](https://shangliy.github.io/code-as-model-bench/)
[![Benchmarks](https://img.shields.io/badge/Benchmarks-13%20Datasets%20%7C%20Pose%20%2B%20Seg%20%2B%20SeqRec-059669?style=flat-square)](https://shangliy.github.io/code-as-model-bench/)
[![Entries](https://img.shields.io/badge/Verified%20Entries-92%20(89%20Local%20%2B%203%20Refs)-ea580c?style=flat-square)](docs/entries.json)
[![License: MIT](https://img.shields.io/badge/License-MIT-64748b?style=flat-square)](LICENSE)

> **Interactive Pareto Leaderboard:** 👉 **[https://shangliy.github.io/code-as-model-bench/](https://shangliy.github.io/code-as-model-bench/)**

---

## Why CodeAsModel-Bench?

In late 2026, a wave of **"Code-as-Model"** breakthroughs (Miles Cranmer's 154-byte NumPy MNIST classifier, Joe Philleo's 993-byte Codex classifier, and MSR + UC Berkeley's 4-agent 1,957-byte search) demonstrated that LLM-synthesized, self-contained pure-NumPy programs—packing mathematical priors, deterministic PRNG projections, closed-form ridge/EASE/random-walk solves, and 4-bit nibble-packed weights into a few kilobytes—can rival or outperform megabyte-scale models.

**CodeAsModel-Bench** is a reproducible, zero-leakage multi-domain benchmark suite that puts **Traditional ML** (`scikit-learn` Random Forest, HistGradientBoosting/GBDT, MLP, Logistic Regression, LinearSVC, TF-IDF, Markov Chains, Item-kNN, User-kNN, SVD, NMF) head-to-head against **Pure-Code Models** (zero PyTorch / zero TensorFlow / zero scikit-learn / zero SGD at inference time) across **13 real datasets**—including **2D Human Pose Detection**, **Dense Pixel Semantic Segmentation**, **Sequential Next-Item E-Commerce RecSys**, and **Social + Tag Graph Music RecSys**—measuring both **held-out quality** and **exact deployment footprint (bytes)**.

---

## 13-Benchmark Summary (Verified Results)

All 89 local entries (58 Traditional ML + 31 Code-as-Model, 28 AST-audited standalone `.py` models) were evaluated on identical zero-leakage train/val/test splits. External MNIST frontier references (3 entries) are clearly marked as `external_ref`.

| Domain | Benchmark | Primary Metric | Best Traditional ML | Best Code-as-Model (Pure NumPy) | Metric Δ | Size Ratio (Trad / Code) | Local Pareto Outcome |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| **CV · Cls** | **MNIST (28×28)** | Test Acc | MLP (`97.88%`, `1.64 MB`) | Final Hybrid (`98.56%`, `14.6 KB`) | **+0.68 pp** | **112× smaller** | **Code-as-Model #1 (100% frontier)** |
| **CV · Cls** | **Fashion-MNIST** | Test Acc | GBDT (`89.16%`, `4.44 MB`) | Final Hybrid (`88.38%`, `15.7 KB`) | -0.78 pp | **284× smaller** | Split (Code < 16KB; MLP/GBDT > 1.6MB) |
| **CV · Cls** | **CIFAR-10 (RGB)** | Test Acc | Random Forest (`46.46%`, `332.2 MB`) | Final Hybrid (`64.99%`, `21.9 KB`) | **+18.53 pp** | **15,177× smaller** | **Code-as-Model #1 (strict dominance)** |
| **CV · Pose** | **COCO-Pose (17-KP)** | Test PCK@0.15 | Random Forest (`75.93%`, `9.97 MB`) | Track A Opp-HOG+TTA (`76.85%`, `6.35 KB`) | **+0.92 pp** | **1,571× smaller** | **Code-as-Model #1** (NME `0.1106`, beats 55.6MB GBDT) |
| **CV · Seg** | **Penn-Fudan Seg** | Test mIoU | MLP Patch (`0.6351`, `29.8 KB`) | 2-Stage Spatial Cascade (`0.6697`, `6.15 KB`) | **+0.0346** | **4.8× smaller** | **Code-as-Model #1** (fgIoU `0.4767`, **7,643×** vs RF) |
| **RecSys · CF** | **MovieLens-100K** | Test NDCG@10 | Cosine Item-kNN (`0.1725`, `11.3 MB`) | Final Hybrid (`0.1870`, `2.78 KB`) | **+0.0144** | **4,078× smaller** | **Code-as-Model #1 (100% frontier)** |
| **RecSys · CF** | **MovieLens-1M** | Test NDCG@10 | Cosine Item-kNN (`0.1327`, `54.9 MB`) | Track B R2 (`0.1339`, `1.92 KB`) | **+0.0012** | **28,673× smaller** | **Code-as-Model #1 (100% frontier)** |
| **RecSys · Seq** | **Amazon Music Seq** | Test NDCG@10 | 1st-Order Markov (`0.1332`, `93.6 KB`) | Multi-Lag + EASE + IUF (`0.1592`, `2.62 KB`) | **+0.0260** | **35.7× smaller** | **Code-as-Model #1** (HR@10 `26.32%`, +54.7% vs kNN) |
| **RecSys · Graph** | **Last.fm-2K Social** | Test NDCG@10 | Cosine Item-kNN (`0.2553`, `85.2 MB`) | EASE + RP3β + Social + Tag (`0.2587`, `1.78 KB`) | **+0.0033** | **47,975× smaller** | **Code-as-Model #1 (100% frontier)** |
| **Tabular Cls** | **UCI Adult Census** | Test ROC-AUC | GBDT (`0.9262`, `347.3 KB`) | Final Hybrid (`0.9069`, `4.76 KB`) | -0.0194 | **73× smaller** | Split (Code < 5KB; MLP/GBDT > 120KB) |
| **Tabular Reg** | **California Housing** | Test $R^2$ | GBDT (`0.8288`, `720.6 KB`) | Final Hybrid (`0.7981`, `3.91 KB`) | -0.0307 | **184× smaller** | Split (Code < 4KB; 45,043× vs RF) |
| **NLP** | **AG News (127K)** | Test Acc | LinearSVC TF-IDF (`92.43%`, `4.30 MB`) | Zero-Vocab Hash Hybrid (`89.59%`, `23.3 KB`) | -2.84 pp | **184× smaller** | Split (Zero-vocab < 24KB; SVC 4.3MB) |
| **Time-Series** | **UCI HAR Sensors** | Test Acc | Logistic Reg (`95.59%`, `14.2 KB`) | Final Hybrid (`92.77%`, `5.92 KB`) | -2.82 pp | **2.4× smaller** | Split (Code beats 6.87MB RF; LogReg 14.2KB) |

### Key Scientific Takeaways

1. **Structured CV (2D Pose Detection & Semantic Segmentation) amplifies Code-as-Model's advantage:**
   - **COCO-Pose Mini (17 anatomical joints, image-disjoint split)**: On compact real human pose crops (`773` train / `253` test), generic `MLP` collapses (`33.72%`), `34 per-coord GBDTs` bloat to `55.6 MB` (`75.15%`), and `Random Forest` needs `9.97 MB` (`75.93%`). A `6.35 KB` pure-NumPy Opponent-Pyramid + 6×6 HOG + masked Ridge program with anatomical Left/Right swap TTA achieves **`76.85%` PCK@0.15** (`0.1106` NME) — **#1 overall at 1,571×–8,756× smaller size**.
   - **Penn-Fudan Pedestrian Segmentation (`64×64` dense pixel masks, 139,264 test pixels)**: Pure-NumPy multi-scale Opponent-Color + border-saliency + zero-byte `5×5` random conv + RFF-700 feeding a **Stage-2 spatial context cascade** (`6.15 KB` total!) achieves **`0.6697` Test mIoU** (`0.4767` foreground IoU), beating pixel-wise MLP (`0.6351`), GBDT (`0.6300`), and `47 MB` Random Forest (`0.6096`, **7,643× smaller**).
2. **Harder RecSys (Sequential Leave-One-Out & Tri-Modal Social/Tag Graphs) proves pure-code matrix algebra beats both Markov Chains & 85 MB CF:**
   - **Amazon Digital Music 5-Core (Strict Chronological LOO Next-Item, `98.85%` sparsity)**: Fusing lags `1..3` directed transition graphs + recency-weighted sparse `EASE^R` + asymmetric IUF in `2.62 KB` achieves **`0.1592` NDCG@10** (`26.32%` HR@10), beating 1st-Order Markov Chain by **+19.5% relative NDCG@10** (`35.7×` smaller) and Cosine Item-kNN by **+54.7%**.
   - **Last.fm-2K (HetRec 2011, 4,614 artists + 24,870 friend edges + 1,623 zero-leakage tags)**: A `1.78 KB` tri-modal program fusing unit-norm log-playcount `EASE^R` + $RP^3_\beta$ 3-step bipartite walk + 2-hop social friend propagation + artist tag TF-IDF achieves **`0.2587` NDCG@10** — #1 overall at **47,975× smaller footprint** than `85.2 MB` Cosine Item-kNN.
3. **Where Traditional ML still holds the top-right corner (Tabular, NLP, Engineered Sensors):**
   - On **UCI Adult**, **California Housing**, **AG News**, and **UCI HAR**, GBDT / 60K-vocab LinearSVC / L2-LogReg hold the top accuracy/AUC corner, while Code-as-Model owns the entire `< 25 KB` Pareto frontier.

---

## Multi-Agent Team Architecture (`persona-org` v0.3.0)

Core CV and RecSys Code-as-Model entries were synthesized and verified using our reusable dual-track parallel tournament architecture in [`blueprints/`](blueprints/):

- [`blueprints/cv-code-classifier.org.py`](blueprints/cv-code-classifier.org.py) — Dual-track CV tournament blueprint (`ml_synth_compact` vs. `ml_synth_analytic` + `rev_code` + `ml_pareto_judge`)
- [`blueprints/recsys-code-ranker.org.py`](blueprints/recsys-code-ranker.org.py) — Dual-track chronological RecSys tournament blueprint

---

## Repository Structure

```text
code-as-model-bench/
├── docs/
│   ├── index.html                      # Live interactive GitHub Pages Pareto Leaderboard (zero-CDN)
│   └── entries.json                    # Canonical 92-entry, 13-benchmark dataset
├── leaderboard/
│   ├── build_leaderboard.py            # Aggregates all 13 benchmarks & renders interactive HTML
│   ├── run_traditional_baselines.py    # scikit-learn / classical CF baseline runner
│   └── traditional_baselines.json      # Verified traditional ML baseline metrics
├── benchmarks/
│   ├── cv_mnist/                       # MNIST (654B Track A, 11.2KB Track B, 14.6KB Hybrid + gate)
│   ├── cv_hard/                        # Fashion-MNIST & CIFAR-10 pure-NumPy models + gate
│   ├── recsys_ml100k/                  # MovieLens-100K chronological EASE^R / IUF / Hybrid + gate
│   ├── recsys_ml1m/                    # MovieLens-1M sparse CSR R2 models + gate
│   ├── tabular_nlp_timeseries/         # UCI Adult, California Housing, AG News, UCI HAR + runner
│   └── hard_cv_recsys/                 # COCO-Pose 17-KP, Penn-Fudan Seg, Amazon Seq, Last.fm-2K
├── blueprints/                         # persona-org v0.3.0 multi-agent team blueprints
├── scripts/
│   └── validate_repo.py                # CI integrity + 28-model AST purity checker
└── .github/workflows/ci.yml            # GitHub Actions validation workflow
```

---

## Quickstart & Reproducibility

```bash
git clone https://github.com/shangliy/code-as-model-bench.git
cd code-as-model-bench
python3 scripts/validate_repo.py
```

Or rebuild the standalone leaderboard directly:

```bash
python3 leaderboard/build_leaderboard.py \
  --mode github \
  --html-out docs/index.html \
  --json-out docs/entries.json
```

---

## Acknowledgments

Inspired by late-2026 Code-as-Model research from Miles Cranmer, Joe Philleo, and MSR + UC Berkeley, and orchestrated with [`persona-org`](https://github.com/shangliy/persona-org).
