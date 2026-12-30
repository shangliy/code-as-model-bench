# CodeAsModel-Bench

**Traditional ML & Classic Baselines vs. Pure-Code & Bare-Metal C99 Models — 17 Benchmarks · 8 Domains · 131 Entries**

[![Live Leaderboard](https://img.shields.io/badge/Live%20Leaderboard-GitHub%20Pages-2563eb?style=flat-square)](https://shangliy.github.io/code-as-model-bench/)
[![Verification](https://img.shields.io/badge/SHA--256%20Re--Verified-40%2F40%20Python%2BC99%20Models-059669?style=flat-square)](docs/verification_report.json)
[![Entries](https://img.shields.io/badge/Entries-131%20(119%20Local%20%2B%2012%20Online%20Refs)-9333ea?style=flat-square)](docs/entries.json)
[![License: MIT](https://img.shields.io/badge/License-MIT-64748b?style=flat-square)](LICENSE)

> **Interactive Pareto Leaderboard:** [https://shangliy.github.io/code-as-model-bench/](https://shangliy.github.io/code-as-model-bench/)

![CodeAsModel-Bench 17-Benchmark Summary](docs/benchmark_summary_chart.png)

---

## Quickstart (Zero Downloads, <150 ms)

Run **5 standalone Code-as-Model programs** live with only `numpy` (zero dataset downloads, zero PyTorch, zero `scikit-learn`):

```bash
git clone https://github.com/shangliy/code-as-model-bench.git
cd code-as-model-bench
pip install numpy
python3 scripts/demo.py
# Or test your own English headline against the 22.8 KB zero-vocab AG News file:
python3 scripts/demo.py --text "Researchers release open-source sparse matrix compiler"
```

You can also independently re-verify **all 3 zero-download v3 algorithm-discovery benchmarks** (9 standalone policies/learners/symbolic regressors) with zero external data:

```bash
python3 scripts/verify_all_results.py --only cache_eviction,bandit_drift,ood_physics --no-write
```

---

## What's New in v3.0.0 — Automated Algorithm Discovery & Bare-Metal C99

v2 proved that `<30 KB` pure-NumPy files can match or beat `scikit-learn` on many classic ML benchmarks — **but revealed two fundamental limits**: (1) pure-NumPy CV models were `75–522×` slower on CPU than compiled C/Cython baselines, and (2) fixed-weight files mostly compressed parameters rather than discovering genuinely superior algorithms.

**CodeAsModel-Bench v3.0.0** expands the suite to **17 benchmarks across 8 domains** by introducing **4 new Automated Algorithm Discovery & Bare-Metal Edge benchmarks**:

1. **Edge DSP · Bare-Metal C99 Raw 50Hz IMU (`edge_imu_c99`)** — Zero-`malloc`, `-Wall -Wextra -Werror` + **UBSan/ASan-clean** ANSI C99 (`16.0 KB` source / **`13.2 KB` `.o` `.text`**, `0 B` `.data`/`.bss`) on raw 9-channel 128-sample smartphone waveforms (9 unseen official test subjects, `N=2,947`): **`96.37%` accuracy** vs. `HistGBDT` `87.78%` (`+8.59 pp`), **`315×` smaller**, AND **`10.32×` FASTER** (`17.0 µs/window` vs. `175.5 µs/window`) — breaking v2's Python latency ceiling on all 3 axes simultaneously.
2. **Systems · Multi-Regime Cache Eviction (`cache_eviction`)** — Pure Python stdlib `O(1)` policy (`final_policy.py`, `7.4 KB`, **zero weights**) evaluated across 5 adversarial trace regimes (`100,000` held-out ops, `C=256`): **`69.32%` mean hit rate**, beating **`S3-FIFO (SOSP'23)`** (`66.17%`, **+3.14 pp**), **ARC** (`52.68%`, **+16.64 pp**), and **LRU** (`49.06%`, **+20.26 pp**), hitting `99.97%` of offline Belady MIN on looping working sets.
3. **Online Learning · Non-Stationary Contextual Bandit (`bandit_drift`)** — Pure-NumPy causal `D-LinUCB + Page-Hinkley/EWMA` soft inflation (`final_bandit.py`, `4.5 KB`, **zero weights**, `11.9 KB` state RAM) over `T=10,000` steps with abrupt shifts + continuous drift: **`0.9121` oracle reward ratio** (`360.96` regret) vs. `Sliding-Window LinUCB` `0.8830` (`480.23` regret) — **-24.8% regret**, **`6.4×` less RAM**, and **`1.5×` faster**.
4. **SciML · OOD Symbolic Physics Extrapolation (`ood_physics`)** — Generic pure-NumPy symbolic discovery (`final_physics.py`, `16.2 KB`, **zero hardcoded equations**) trained strictly on low-regime noisy observations (`1%` noise) and extrapolated `2.5–5×` out-of-distribution across 4 nonlinear laws (Kepler, Relativistic KE, Pendulum, Drag): **`0.9993` OOD $R^2$** vs. `Ridge Poly-3` `0.1537` and `RF`/`GBDT`/`MLP` **`0.0000` clipped** (`-3.82` to `-5.20` raw). Passes randomized column-permutation + rescaling + unseen-constant generality audit at **`0.9992` OOD $R^2$**.

---

## 17-Benchmark Verified Results (40/40 SHA-256 Re-Verified)

All **40 standalone Code-as-Model files** (`38` AST-verified pure-Python/NumPy/SciPy `.py` + `2` zero-malloc ANSI C99 `.c` compiled with `-Werror` and checked with UBSan+ASan) were independently re-executed end-to-end against held-out splits via [`scripts/verify_all_results.py`](scripts/verify_all_results.py) — **40/40 PASS** (full SHA-256 receipts in [`docs/verification_report.json`](docs/verification_report.json)). Sizes use binary units (`1 KB = 1,024 B`, `1 MB = 1,048,576 B`) and exclude Python/NumPy/SciPy runtime binaries.

### Part A — Serialized Inference Artifacts (10 Tasks: CV, Edge C99, Tabular, NLP, Sensors)

Each standalone file embeds its quantized parameters or static `const` tables directly in source and runs inference with no fitting step. **Peak serialized compression: `15,177×` on CIFAR-10 (`21.4 KB` vs. `316.8 MB` RF); Peak bare-metal speedup: `10.32×` faster than `sklearn` HGB on Edge IMU C99.**

| Domain | Benchmark | Primary Metric | Best Local Baseline | Best Code-as-Model | Metric Δ¹ | Footprint / Speed | Online Ref (Same Official Test) |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| **Edge · C99** | **Edge IMU Raw C99** | Test Acc | HistGBDT (`87.78%`, `4.90 MB`, `175.5 µs`) | **Zero-Malloc C99** (`96.37%`, `16.0 KB` src / `13.2 KB` `.o`, **`17.0 µs`**) | **+8.59 pp** | **315× smaller · 10.3× faster** | — *(Raw 9ch×128 50Hz waveforms, 9 unseen test subjects)* |
| **CV · Cls** | **MNIST (28×28)** | Test Acc | MLP (`97.88%`, `1.56 MB`) | Final Hybrid (`98.56%`, `14.3 KB`) | **+0.68 pp** | **112× smaller** | MSR+UCB (`99.41%`, `1.91 KB`) · Cranmer (`95.0%`, `154 B`) |
| **CV · Cls** | **Fashion-MNIST** | Test Acc | GBDT (`89.16%`, `4.24 MB`) | Final Hybrid (`88.38%`, `15.3 KB`) | -0.78 pp | **284× smaller** | ResNet-18 (`93.50%`, `44.6 MB`) · LeNet-5 (`89.70%`, `234 KB`) |
| **CV · Cls** | **CIFAR-10 (RGB)** | Test Acc | Random Forest (`46.46%`, `316.8 MB`) | Final Hybrid (`64.99%`, `21.4 KB`) | **+18.53 pp** | **15,177× smaller** | `cifar10-airbench94` (`94.01%`, `7.5 MB`) · ResNet-20 (`91.25%`, `1.0 MB`) |
| **CV · Keypoints** | **COCO-Pose (17-KP)** | Test PCK@0.15 | Random Forest (`75.93%`, `9.51 MB`) | Track A Opp-HOG+TTA (`76.85%`, `6.20 KB`) | **+0.92 pp** | **1,571× smaller** | — *(48×48 crops, N=253; 136 B mean-pose prior = `73.70%`)* |
| **CV · Seg** | **Penn-Fudan Seg** | Test mIoU | MLP Patch (`0.6351`, `29.1 KB`) | 2-Stage Spatial Cascade (`0.6697`, `6.01 KB`) | **+0.0346** | **4.8× smaller** | — *(64×64 dense split; `7,643×` smaller than 44.86 MB RF)* |
| **Tabular Cls** | **UCI Adult Census** | Test ROC-AUC | GBDT (`0.9262`, `339.2 KB`) | Final Hybrid (`0.9069`, `4.65 KB`) | -0.0194 | **73× smaller** | — *(Code <5 KB Pareto; GBDT leads accuracy)* |
| **Tabular Reg** | **California Housing** | Test $R^2$ | GBDT (`0.8288`, `703.8 KB`) | Final Hybrid (`0.7981`, `3.82 KB`) | -0.0307 | **184× smaller** | — *(Code <4 KB Pareto; GBDT leads accuracy)* |
| **NLP** | **AG News (127K)** | Test Acc | LinearSVC TF-IDF (`92.43%`, `4.10 MB`) | Zero-Vocab 16K Hash (`89.59%`, `22.8 KB`) | -2.84 pp | **184× smaller** | StarSpace (`92.70%`) · fastText (`92.50%`) |
| **Time-Series** | **UCI HAR Sensors** | Test Acc | Logistic Reg (`95.59%`, `13.9 KB`) | Final Hybrid (`92.77%`, `5.78 KB`) | -2.82 pp | **2.4× smaller** | CNN-GRU (`96.71%`) · Anguita SVM (`96.40%`) |

### Part B — Zero-Weight v3 Algorithm Discovery Tasks (3 Tasks: Systems, Online Bandit, OOD SciML)

> **Honest Accounting:** These 3 tasks store **zero pretrained weights** — the artifact is a standalone algorithm/policy (`4.5–16.2 KB` source code). Source byte counts are reported for auditability and are **never** quoted as weight compression.

| Domain | Benchmark | Primary Metric | Best Classic / ML Baseline | Best Code-as-Model (Zero-Weight Algo) | Metric Δ¹ | Runtime / Memory / Generality |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| **Systems · Cache** | **Cache Eviction (5-Regime)** | Mean Hit Rate | S3-FIFO (SOSP'23) (`66.17%`, `0.30 µs/op`) | **RHG-Cache** (`69.32%`, `7.43 KB` stdlib) | **+3.14 pp** | `1.79 µs/op`, `24.5 B/entry` (`<=4C` slots); `99.97%` of Belady MIN on loops; beats ARC `+16.6 pp`, LRU `+20.3 pp` |
| **Online · Bandit** | **Contextual Bandit Drift** | Oracle Reward Ratio | SW-LinUCB W=500 (`0.8830`, `76.6 µs/step`, `74.5 KB` RAM) | **D-LinUCB + PH Soft-Inflate** (`0.9121`, `4.51 KB` NumPy) | **+0.0291** | **`-24.8%` regret** (`361` vs `480`), **`6.4×` less RAM** (`11.6 KB`), **`1.5×` faster** (`52.3 µs/step`) |
| **SciML · OOD** | **OOD Symbolic Physics** | Mean OOD $R^2$ | Ridge Poly-3 (`0.1537`) · RF/GBDT/MLP (`0.0000` clipped) | **Dual-Regime Symbolic** (`0.9993`, `16.2 KB` NumPy) | **+0.8456** | `225 ms` fit+pred; **passes randomized permute/rescale/constant audit at `0.9992` OOD $R^2$** |

### Part C — Runtime-Fit Recommender Algorithms (4 Tasks: RecSys)

> **Byte Accounting Disclosure:** All 10 RecSys Code-as-Model files are **unfitted `fit_scorer(...)` source code (`1.7–2.7 KB`, zero stored weights)** that fit closed-form linear/graph matrices (`EASE^R`, `RP3β`, multi-lag transitions) in RAM at runtime. Traditional CF baselines (`Item-kNN`, `Markov`) are measured by their fitted dense/sparse similarity matrices on disk; we never quote code-vs-matrix ratios as weight compression.

| Domain | Benchmark | Primary Metric | Best Local Trad ML (Fitted Matrix) | Best Code-as-Model (Unfitted Source) | Metric Δ¹ | Runtime / Secondary Tradeoffs |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| **RecSys · CF** | **MovieLens-100K** | Test NDCG@10 | Cosine Item-kNN (`0.1725`, `10.8 MB`) | Final Hybrid (`0.1870`, `2.71 KB` src) | **+0.0144** | Closed-form `1682×1682` EASE^R + content/time (`430 ms` fit+score) |
| **RecSys · CF** | **MovieLens-1M** | Test NDCG@10 | Cosine Item-kNN (`0.1327`, `52.4 MB`) | Track B R2 (`0.1339`, `1.87 KB` src) | **+0.0012** | Overlapping 95% CIs (`[0.1294, 0.1384]` vs. `[0.1283, 0.1372]`) |
| **RecSys · Seq** | **Amazon Music Seq** | Test NDCG@10 | 1st-Order Markov (`0.1332`, `91.4 KB`) | Multi-Lag + EASE + IUF (`0.1592`, `2.56 KB` src) | **+0.0260** | Strict chronological LOO; HR@10 `26.32%` (`134 ms` fit) |
| **RecSys · Graph** | **Last.fm-2K Social** | Test NDCG@10 | Cosine Item-kNN (`0.2553`, `81.2 MB`) | EASE + RP3β + Social + Tag (`0.2587`, `1.73 KB` src) | **+0.0033** | Materializes `4614×4614` float64 inverse (`~170 MB` RAM, `5.2s` vs `0.34s`); Item-kNN leads Recall@10, TailRecall, Coverage |

¹ *Deltas are computed from unrounded 5-decimal metrics in `docs/entries.json` before rounding for display.*

---

## Honest Tradeoffs & Byte Accounting

- **Where Code-as-Model wins vs. where it loses:**
  - **Wins `12/17` local benchmarks** (`4/4` v3 Discovery + `8/13` v2 ML/RecSys), including **all 3 axes simultaneously** (accuracy + size + `10.3×` latency) on `edge_imu_c99` when compiled to bare-metal ANSI C99.
  - **Pure-NumPy CV latency caveat:** Unlike bare-metal C99 (`17 µs/window`), interpreted pure-NumPy CV models remain `75–522×` slower on CPU than compiled C/Cython `sklearn` trees or BLAS MLPs (CIFAR-10 `1,463 ms/1k` vs. `19.4 ms/1k` RF; MNIST `584 ms/1k` vs. `1.1 ms/1k` MLP).
  - **Cache Eviction throughput caveat:** `RHG-Cache` beats `S3-FIFO` by `+3.14 pp` mean hit rate (`0.6932` vs `0.6617`), but incurs `1.79 µs/op` vs `0.30 µs/op` in Python and `-1.25 pp` on the pure `zipf_heavy` workload (`0.5484` vs `0.5608`).
  - **Deep learning ceiling:** On shared official CV/NLP test splits, published neural nets still lead peak absolute accuracy (`cifar10-airbench94` `94.01%`, `ResNet-18` `93.50%`, `MSR+UCB` `99.41%`).
- **Core-slice vs. exact file bytes:** **37 of 40** standalone models (including **all 12 local winners**) report exact on-disk file bytes; **3 Track A golf entries** (`mnist_code_track_a`, `ml100k_code_track_a`, `ml1m_code_track_a`) report executable core slice bytes alongside full `file_bytes`.
- **No apples-to-oranges online points:** Online published references are plotted ONLY on the **5 benchmarks** sharing the exact same official held-out test set.

---

## Full Verification & Reproducibility

```bash
pip install -r requirements.txt

# 1. Zero-download live demo of 5 standalone models (<150 ms, pure Python/NumPy)
python3 scripts/demo.py

# 2. Zero-download end-to-end verification of 3 v3 discovery benchmarks (9 models)
python3 scripts/verify_all_results.py --only cache_eviction,bandit_drift,ood_physics --no-write

# 3. CI integrity check (38 .py AST purity + 2 .c -Werror/malloc checks + path hygiene + rebuilds docs/index.html)
python3 scripts/validate_repo.py

# 4. AI-search / GEO discovery files & 7-check audit
python3 scripts/build_geo_files.py
python3 scripts/audit_geo.py

# 5. Regenerate data-verified PNG charts (docs/og-banner.png & docs/benchmark_summary_chart.png)
python3 scripts/generate_assets.py

# 6. Full 40-model end-to-end held-out verification (incl. UBSan+ASan on C99; see docs/DATASETS.md)
python3 scripts/verify_all_results.py /path/to/data
```

See [`docs/DATASETS.md`](docs/DATASETS.md) for the exact expected directory tree, primary download URLs, `UCI HAR Inertial Signals` notes, and `coco_pose_mini.npz` preprocessing recipe.

---

## Multi-Agent Synthesis & Algorithm-Discovery Blueprints (`persona-org`)

All benchmark synthesis, GEO audit, and v3 Automated Algorithm Discovery teams are shipped as zero-copy reusable `persona-org` blueprints in [`blueprints/`](blueprints/):

- [`blueprints/cv-code-classifier.org.py`](blueprints/cv-code-classifier.org.py) — Track A (sub-KB spectral) vs. Track B (analytic HOG+RFF) + blind leak auditor + Pareto judge
- [`blueprints/recsys-code-ranker.org.py`](blueprints/recsys-code-ranker.org.py) — Track A (closed-form EASE^R) vs. Track B (symbolic IUF+content) + chronological zero-leakage gate
- [`blueprints/repo-geo-optimizer.org.py`](blueprints/repo-geo-optimizer.org.py) — 6-role cross-squad GEO & launch audit pipeline (`geo_crawler_eng`, `geo_semantic_eng`, `brand_lead`, `gtm_operator`, `rev_code`, `skeptic_dev`)
- [`blueprints/sys-heuristic-bench.org.py`](blueprints/sys-heuristic-bench.org.py) — *(v3)* Systems Heuristic Discovery Studio: zero-weight $O(1)$ cache eviction policies across multi-regime traces
- [`blueprints/edge-signal-c99.org.py`](blueprints/edge-signal-c99.org.py) — *(v3)* Edge Signal C99 3D-Pareto Studio: `<16 KB` zero-malloc ANSI C99 DSP compiled with `-Werror` + UBSan/ASan
- [`blueprints/algo-discovery-ood.org.py`](blueprints/algo-discovery-ood.org.py) — *(v3)* Online Bandit & OOD Symbolic Physics Studio: causal non-stationary regret & OOD equation extrapolation

---

## Frequently Asked Questions

### What is CodeAsModel-Bench?
**CodeAsModel-Bench (v3.0.0)** is a reproducible, zero-leakage benchmark suite comparing **Traditional Machine Learning & classic systems/online baselines** against self-contained, AST-verified pure-Python/NumPy/SciPy and bare-metal ANSI C99 **Code-as-Model** programs across **17 benchmarks** in **8 domains** (CV, Edge C99 DSP, Systems Cache Eviction, Online Contextual Bandits, OOD Symbolic Physics, Recommender Systems, Tabular, NLP, and Time-Series). It evaluates **131 entries** — **119 locally verified** (`40` standalone pure-code/C99 programs + `79` local baselines) plus **12 same-test-set online published references**.

### Where does Code-as-Model beat local baselines (including speed)?
Standalone Code-as-Model programs rank **#1 against all locally evaluated baselines on 12 of 17 benchmarks** (`4/4` v3 algorithm-discovery tracks + `8/13` v2 ML/RecSys tracks). Notably, on **Edge IMU Raw C99 (`edge_imu_c99`)**, our `16.0 KB` (`13.2 KB` `.o`) zero-malloc ANSI C99 DSP model beats `HistGBDT` on **all 3 axes simultaneously**: `+8.59 pp` accuracy (`96.37%` vs `87.78%`), `315×` smaller footprint, and **`10.32×` faster** inference (`17.0 µs` vs `175.5 µs`). On **Cache Eviction**, `RHG-Cache` beats **S3-FIFO (SOSP'23)** by `+3.14 pp` (`69.32%` vs `66.17%`); on **Bandit Drift**, `D-LinUCB + PH` cuts regret by `-24.8%` vs `SW-LinUCB` with `6.4×` less RAM; and on **OOD Physics**, generic symbolic discovery achieves **`0.9993` OOD $R^2$** vs `0.1537` Ridge Poly-3 and `0.0000` (clipped) for tree/MLP baselines.

### Where do Traditional ML and deep neural networks still win?
Traditional ML retains the highest local test score on **5 of 17 benchmarks** (`Fashion-MNIST`, `UCI Adult`, `California Housing`, `AG News`, and `UCI HAR 561-feat`), while Code-as-Model holds the compact Pareto frontier (`2.4×–284×` smaller). On shared official held-out test splits, published deep neural networks and specialized external references lead peak absolute accuracy (`cifar10-airbench94` `94.01%`, `ResNet-18` `93.50%`, `CNN-GRU` `96.71%`, `StarSpace` `92.70%`, `MSR+UCB` `99.41%`).

### How are CodeAsModel-Bench results verified for purity and reproducibility?
Every standalone model passes automated static & runtime verification: (1) [`scripts/validate_repo.py`](scripts/validate_repo.py) checks AST import purity on all `38` `.py` files, compiles both `.c` files with `-O3 -std=c99 -Wall -Wextra -Werror -fsyntax-only` and zero-malloc token checks, and enforces zero hardcoded author paths; (2) [`scripts/verify_all_results.py`](scripts/verify_all_results.py) re-executes all **40/40** standalone models end-to-end (including UBSan+ASan and `nm -u` symbol checks on C99, plus randomized column-permutation/rescaling/constant anti-hardcoding checks on OOD Physics) with cryptographic SHA-256 receipts published in [`docs/verification_report.json`](docs/verification_report.json).

---

## Machine-Readable & AI Search Endpoints

- [`llms.txt`](llms.txt) — Concise LLM-ready index & verified takeaways ([GitHub Pages](https://shangliy.github.io/code-as-model-bench/llms.txt))
- [`docs/llms-full.txt`](docs/llms-full.txt) — Complete 17-benchmark verified reference tables, splits, and pure-code/C99 specs ([GitHub Pages](https://shangliy.github.io/code-as-model-bench/llms-full.txt))
- [`docs/entries.json`](docs/entries.json) — Structured JSON dataset of all 131 benchmark entries, Pareto flags, and secondary metrics ([GitHub Pages](https://shangliy.github.io/code-as-model-bench/entries.json))
- [`docs/verification_report.json`](docs/verification_report.json) — Cryptographic SHA-256 re-verification receipts for all 40 standalone Python & C99 models ([GitHub Pages](https://shangliy.github.io/code-as-model-bench/verification_report.json))
- [`CITATION.cff`](CITATION.cff) — Machine-readable Citation File Format metadata

---

## Citation

```bibtex
@misc{codeasmodelbench2026,
  title  = {CodeAsModel-Bench: Traditional Machine Learning vs. Pure-Code & ANSI C99 Models Across 17 Benchmarks},
  author = {shangliy},
  year   = {2026},
  url    = {https://github.com/shangliy/code-as-model-bench}
}
```
