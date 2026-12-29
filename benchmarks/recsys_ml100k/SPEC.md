# RecSys Code-as-Model Specification (MovieLens-100K)

## Goal
Synthesize self-contained pure-NumPy Top-10 recommendation programs (zero PyTorch/implicit/LightFM/sklearn, zero SGD epochs) evaluated under a **strict chronological per-user split** (70% train / 10% val / 20% strictly held-out test, full-catalog 1,682-item ranking) on the **NDCG@10 x TailRecall@10 x Coverage x Code Bytes x Latency** Pareto frontier.

## Dual Tracks
- **Track A (`candidate_a_spectral_ease.py`)**: Ultra-compact closed-form spectral inverse ranker (User-Normalized Temporal EASE^R, ~160B core, zero SGD).
- **Track B (`candidate_b_symbolic_ranker.py`)**: Interpretable multi-signal symbolic scoring formula (exponential recency decay + IUF asymmetric popularity-debiased co-occurrence + genre/era content prior, zero matrix inversion).
- **Final Hybrid (`final_solution.py`)**: Synthesized after cold blind `TOURNAMENT_JUDGE` (`SYNTHESIZE_HYBRID`), row-zscore blending Track A + Track B + content prior calibrated strictly on chronological validation split.
