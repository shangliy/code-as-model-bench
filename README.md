# CodeAsModel-Bench

**Traditional Machine Learning vs. Code-as-Model — 9 Benchmarks · 5 ML Domains · 65 Verified Entries**

[![Live Leaderboard](https://img.shields.io/badge/Live%20Leaderboard-GitHub%20Pages-2563eb?style=flat-square)](https://shangliy.github.io/code-as-model-bench/)
[![Benchmarks](https://img.shields.io/badge/Benchmarks-9%20Datasets%20%7C%205%20Domains-059669?style=flat-square)](https://shangliy.github.io/code-as-model-bench/)
[![Entries](https://img.shields.io/badge/Verified%20Entries-65%20(62%20Local%20%2B%203%20Refs)-ea580c?style=flat-square)](docs/entries.json)
[![License: MIT](https://img.shields.io/badge/License-MIT-64748b?style=flat-square)](LICENSE)

> **Interactive Pareto Leaderboard:** 👉 **[https://shangliy.github.io/code-as-model-bench/](https://shangliy.github.io/code-as-model-bench/)**

---

## Why CodeAsModel-Bench?

In late 2026, a wave of **"Code-as-Model"** breakthroughs (Miles Cranmer's 154-byte NumPy MNIST classifier, Joe Philleo's 993-byte Codex classifier, and MSR + UC Berkeley's 4-agent 1,957-byte search) demonstrated that LLM-synthesized, self-contained pure-NumPy programs—packing mathematical priors, deterministic PRNG projections, closed-form ridge/EASE solves, and 4-bit nibble-packed weights into a few kilobytes—can rival or outperform megabyte-scale models.

**CodeAsModel-Bench** is a reproducible, zero-leakage multi-domain benchmark suite that puts **Traditional ML** (`scikit-learn` Random Forest, HistGradientBoosting/GBDT, MLP, Logistic Regression, LinearSVC, TF-IDF, Item-kNN, User-kNN, SVD, NMF) head-to-head against **Pure-Code Models** (zero PyTorch / zero TensorFlow / zero scikit-learn / zero SGD at inference time) across **9 real datasets spanning 5 ML domains**—measuring both **held-out quality** and **exact deployment footprint (bytes)**.

---

## 9-Benchmark Summary (Verified Results)

All 62 local entries (39 Traditional ML + 23 Code-as-Model) were evaluated on identical zero-leakage train/val/test splits. External MNIST frontier references (3 entries) are clearly marked as `external_ref`.

| Domain | Benchmark | Primary Metric | Best Traditional ML | Best Code-as-Model (Pure NumPy) | Metric Δ | Size Ratio (Trad / Code) | Local Pareto Winner |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| **CV** | **MNIST (28×28)** | Test Acc | MLP (`97.88%`, `1.64 MB`) | Final Hybrid (`98.56%`, `14.6 KB`) | **+0.68 pp** | **112× smaller** | **Code-as-Model (100% of frontier)** |
| **CV** | **Fashion-MNIST** | Test Acc | GBDT (`89.16%`, `4.44 MB`) | Final Hybrid (`88.38%`, `15.7 KB`) | -0.78 pp | **284× smaller** | Split (Code < 16KB; MLP/GBDT > 1.6MB) |
| **CV** | **CIFAR-10 (RGB)** | Test Acc | Random Forest (`46.46%`, `332.2 MB`) | Final Hybrid (`64.99%`, `21.9 KB`) | **+18.53 pp** | **15,177× smaller** | **Code-as-Model (strict dominance)** |
| **RecSys** | **MovieLens-100K** | Test NDCG@10 | Cosine Item-kNN (`0.1725`, `11.3 MB`) | Final Hybrid (`0.1870`, `2.78 KB`) | **+0.0144** | **4,078× smaller** | **Code-as-Model (100% of frontier)** |
| **RecSys** | **MovieLens-1M** | Test NDCG@10 | Cosine Item-kNN (`0.1327`, `54.9 MB`) | Track B R2 (`0.1339`, `1.92 KB`) | **+0.0012** | **28,673× smaller** | **Code-as-Model (100% of frontier)** |
| **Tabular Cls** | **UCI Adult Census** | Test ROC-AUC | GBDT (`0.9262`, `347.3 KB`) | Final Hybrid (`0.9069`, `4.76 KB`) | -0.0194 | **73× smaller** | Split (Code < 5KB; MLP/GBDT > 120KB) |
| **Tabular Reg** | **California Housing** | Test $R^2$ | GBDT (`0.8288`, `720.6 KB`) | Final Hybrid (`0.7981`, `3.91 KB`) | -0.0307 | **184× smaller** | Split (Code < 4KB; GBDT > 700KB; 45,043× vs RF) |
| **NLP** | **AG News (127K)** | Test Acc | LinearSVC TF-IDF (`92.43%`, `4.30 MB`) | Zero-Vocab Hash Hybrid (`89.59%`, `23.3 KB`) | -2.84 pp | **184× smaller** | Split (Code < 24KB zero-vocab; SVC 4.3MB) |
| **Time-Series** | **UCI HAR Sensors** | Test Acc | Logistic Reg (`95.59%`, `14.2 KB`) | Final Hybrid (`92.77%`, `5.92 KB`) | -2.82 pp | **2.4× smaller** | Split (Code < 6KB beats RF 6.87MB; LogReg 14.2KB) |

### Key Scientific Takeaways

1. **Where Code-as-Model strictly dominates BOTH quality and footprint (CV & RecSys):**
   - On raw pixels (**MNIST**, **CIFAR-10**), encoding explicit geometric/spectral priors (moment deskewing, opponent-color pyramids, oriented HOG gradients, zero-byte seeded random convolutions + multi-scale RFF) in pure NumPy crushes generic tabular learners (`+18.53 pp` over a `332 MB` Random Forest on CIFAR-10 at **15,177× smaller size**).
   - On **MovieLens-100K & 1M** (strict per-user chronological `70/10/20` splits, zero future leakage), closed-form sparse `EASE^R` + mild-IUF co-occurrence + content priors fit in **142B–2.8KB of executable code**, beating 55MB Cosine Item-kNN on both NDCG@10 and long-tail diversity (**5.3×–11.3× higher TailRecall@10**).
2. **Where Traditional ML still holds the top-right corner—while Code-as-Model owns the ultra-compact Pareto frontier (Tabular, NLP, Sensors):**
   - On **UCI Adult** and **California Housing**, `HistGradientBoosting` (GBDT) remains #1 at 347KB–721KB, while 3.9KB–4.8KB pure-code RFF/geo-anchor programs beat `Linear/Ridge` and `MLP` (and compress Random Forest by **9,250×–45,043×**).
   - On **AG News (127K)**, storing a 60,000-term TF-IDF vocabulary costs `4.30 MB` (`92.43%`), whereas a **zero-vocabulary** 16K word+bigram signed-hash Ridge program achieves `89.59%` in `23.3 KB` (**184× smaller**).
   - On **UCI HAR (subject-disjoint sensors)**, the 561 inputs are already domain-engineered spectral features, so L2-regularized Logistic Regression is extraordinarily compact (`14.2 KB`, `95.59%`); Code-as-Model still beats a `6.87 MB` Random Forest at `5.92 KB` (**1,160× smaller**).

---

## Multi-Agent Team Architecture (`persona-org` v0.3.0)

All CV and RecSys Code-as-Model entries were synthesized and verified using a reusable dual-track parallel tournament architecture in [`blueprints/`](blueprints/):

```text
                           ┌──────────────────────────────────────────┐
                           │  Chair / Spec Owner (ml_pareto_chair)    │
                           │  Zero-leakage split + Pareto budget spec │
                           └────────────────────┬─────────────────────┘
                                                │
                  ┌─────────────────────────────┴─────────────────────────────┐
                  ▼                                                           ▼
   ┌─────────────────────────────┐                             ┌─────────────────────────────┐
   │ Track A: Compact Specialist │                             │ Track B: Analytic Builder   │
   │ (ml_synth_compact)          │  <── Parallel Synthesis ──> │ (ml_synth_analytic)         │
   │ 142B–2KB spectral / EASE^R  │                             │ HOG+RFF / IUF+Content       │
   └──────────────┬──────────────┘                             └──────────────┬──────────────┘
                  │                                                           │
                  ▼  (porg deterministic AST + holdout Gate)                  ▼
   ┌─────────────────────────────┐                             ┌─────────────────────────────┐
   │ Blind Reviewer (rev_code)   │                             │ Blind Reviewer (rev_code)   │
   └──────────────┬──────────────┘                             └──────────────┬──────────────┘
                  └─────────────────────────────┬─────────────────────────────┘
                                                ▼
                           ┌──────────────────────────────────────────┐
                           │ Pareto Judge & Hybrid Synthesizer        │
                           │ (ml_pareto_judge + auto_researcher)      │
                           │ Fuse Track A + B → SHA-256 Rebuttal Gate │
                           └──────────────────────────────────────────┘
```

- [`blueprints/cv-code-classifier.org.py`](blueprints/cv-code-classifier.org.py) — Dual-track CV tournament blueprint
- [`blueprints/recsys-code-ranker.org.py`](blueprints/recsys-code-ranker.org.py) — Dual-track chronological RecSys tournament blueprint

---

## Repository Structure

```text
code-as-model-bench/
├── docs/
│   ├── index.html                      # Live interactive GitHub Pages Pareto Leaderboard (zero-CDN)
│   └── entries.json                    # Canonical 65-entry benchmark dataset
├── leaderboard/
│   ├── build_leaderboard.py            # Aggregates all 9 benchmarks & renders interactive HTML
│   ├── run_traditional_baselines.py    # scikit-learn / classical CF baseline runner
│   └── traditional_baselines.json      # Verified traditional ML baseline metrics
├── benchmarks/
│   ├── cv_mnist/                       # MNIST (654B Track A, 11.2KB Track B, 14.6KB Hybrid + gate)
│   ├── cv_hard/                        # Fashion-MNIST & CIFAR-10 pure-NumPy models + gate
│   ├── recsys_ml100k/                  # MovieLens-100K chronological EASE^R / IUF / Hybrid + gate
│   ├── recsys_ml1m/                    # MovieLens-1M sparse CSR R2 models + gate
│   └── tabular_nlp_timeseries/         # UCI Adult, California Housing, AG News, UCI HAR + runner
├── blueprints/                         # persona-org v0.3.0 multi-agent team blueprints
├── scripts/
│   └── validate_repo.py                # CI integrity + AST purity checker
└── .github/workflows/ci.yml            # GitHub Actions validation workflow
```

---

## Quickstart & Reproducibility

### 1. Validate Repository & Rebuild the Interactive Leaderboard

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

Then open `docs/index.html` in any browser (zero external CDN dependencies; includes built-in dark/light theme switcher, log-byte Pareto SVG scatter plots, side-by-side 2-model diff comparison, and formula/receipt inspector).

### 2. Submit a New Method

1. Verify your standalone `.py` model passes AST hygiene (no `torch`, `tensorflow`, `sklearn`, `xgboost`, `lightgbm`, `catboost`, or network imports) on the exact same zero-leakage split.
2. Append an entry to `leaderboard/custom_submissions.json` (matching the schema in [`docs/entries.json`](docs/entries.json)).
3. Run `python3 scripts/validate_repo.py` and open a Pull Request!

---

## Acknowledgments

Inspired by late-2026 Code-as-Model research from Miles Cranmer, Joe Philleo, and MSR + UC Berkeley, and orchestrated with [`persona-org`](https://github.com/shangliy/persona-org).
