# CV Code-as-Model Specification (MNIST 28x28)

## Goal
Synthesize self-contained pure-NumPy handwritten digit classifiers (zero PyTorch/TensorFlow/sklearn, zero SGD backprop, zero external weight files) spanning the **Accuracy x Code/Weight Bytes x CPU Latency** Pareto frontier on official MNIST (50k train / 10k val / 10k strictly held-out test).

## Dual Tracks
- **Track A (`candidate_a_spectral.py`)**: Extreme-compact spectral-curvature classifier (`X * d(d(X)) -> irfftn -> 57 features` + ultra-compact inline weight encoding, <600B core, >=92% test acc).
- **Track B (`candidate_b_compact_ml.py`)**: High-accuracy compact computer-vision feature program (pure-NumPy deskewing + multi-scale Micro-HOG + 2D FFT + zero-byte-seed RFF + closed-form Ridge, >=97% test acc).
- **Final Hybrid (`final_solution.py`)**: Synthesized after cold blind `TOURNAMENT_JUDGE` (`SYNTHESIZE_HYBRID`), fusing Track A curvature-spectral features with Track B deskewed Micro-HOG + multi-scale zero-byte-seed RFF + 4-bit nibble packing.
