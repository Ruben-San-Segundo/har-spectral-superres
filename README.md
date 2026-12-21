# Sub-Rayleigh Spectral Super-Resolution for Wearable Human Activity Recognition

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch 2.6+CUDA](https://img.shields.io/badge/PyTorch-2.6%2BCUDA-ee4c2c.svg)](https://pytorch.org/)
[![Tests](https://img.shields.io/badge/pytest-4%2F4%20passed-brightgreen.svg)](tests/test_spectral_equivalence.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Official reproducible PyTorch implementation accompanying the manuscript prepared for ***Internet of Things* (Elsevier)**:

> **Sub-Rayleigh Spectral Super-Resolution for Wearable Human Activity Recognition**

---

## Key Contributions

1. **Four GPU-Batched Spectral Super-Resolution Front-Ends** ([`src/spectral/superres.py`](src/spectral/superres.py)):
   - **IAA** (*Iterative Adaptive Approach*) & **Multi-Axis Group-IAA**
   - **IRLS** (*Iteratively Reweighted Least Squares*, $\ell_q$) & **Multi-Axis Group-IRLS** ($\ell_{2,q}$ mixed norm across IMU axes)
   - Exact Hermitian Toeplitz/FFT batching (`< 1e-5` error vs. NumPy reference) with **DC gravity decoupling & restoration** (`+2.94%` on UCI HAR).
   - **Real-time speed:** `0.900 ms/window` on GPU (RTX 3060) and `4.937 ms/window` on CPU for a 9-channel 2.56 s window (**2.7×–3.8× faster than IAA**).
2. **Irregular-Sampling Estimators** (`gpu_irregular_irls_batch`): handle random BLE wireless packet loss (10%–40% missing samples) on exact non-uniform timestamps without time-domain interpolation.
3. **100% Leave-One-Subject-Out (LOSO) Benchmark across 7 Public HAR Datasets × 3 Retrained Spectral Backbones** (107,558 windows, 167 subjects, 73 classes, 50% overlap, native sampling rates, zero subject leakage) ([`src/eval_protocol.py`](src/eval_protocol.py)):
   - `Spectral-CNN+MLP` (`ManuelSpectralCNN`)
   - `Spectral-ResNet` (Resolution-invariant Residual Conv2D + GAP/GMP)
   - `CNN-BiGRU-Attn` (`SpectralCNNBiGRUAttn`: Conv2D + Bidirectional GRU + Soft-Attention)
   - Validation-optimized **Late Fusion** (`FFT + Best-SR`) and **Dual-Branch Fusion** (`DualBranchFusionNet`).

---

## Main Benchmark Results (100% LOSO, 7 Datasets × 3 Backbones)

Under a common zero-leakage **100% LOSO Train/Validation/Test** protocol (early stopping, Best-SR estimator, and Late Fusion weight $\alpha_{\text{FFT}}$ selected on 10% held-out Validation subjects; window-by-window evaluation with no temporal post-processing):
- Single-model **Best-SR** beats classical FFT in **20/21** configurations (**+1.95%** mean ΔAcc).
- **Late Fusion** (`FFT + Best-SR`) beats classical FFT in **21/21 (100%)** configurations (**+2.26%** mean ΔAcc, **+2.94%** mean ΔMacro-F1; 20/21 statistically significant under paired McNemar $p < 0.05$).

### `Spectral-ResNet` Per-Dataset LOSO Results

| Dataset ($f_s$, $N$) | FFT (Acc / F1 %) | Best-SR (Val-selected) | Late Fusion (Acc / F1 %) | ΔAcc vs. FFT (McNemar $p$) |
| :--- | :---: | :---: | :---: | :---: |
| **UCI HAR** (50 Hz, 128) | 93.74 / 93.81 | Group-IAA: 94.56 | **95.09 / 95.15** | **+1.35%** ($p < 10^{-5}$) |
| **MotionSense** (50 Hz, 128) | 94.74 / 92.86 | Group-IRLS: 96.38 | **96.63 / 95.28** | **+1.89%** ($p < 10^{-5}$) |
| **HAR70+** (50 Hz, 128) | 92.92 / 58.83 | Group-IRLS: **96.39** | 93.11 / **60.04** | **+0.19%** ($p < 10^{-5}$) |
| **HARTH** (50 Hz, 128) | 90.96 / 64.20 | Group-IAA: 92.39 | **92.86 / 71.72** | **+1.90%** ($p < 10^{-5}$) |
| **WISDM-19** (20 Hz, 100) | 66.12 / 65.96 | Group-IAA: 68.83 | **70.19 / 69.93** | **+4.07%** ($p < 10^{-5}$) |
| **USC-HAD** (100 Hz, 256) | 75.43 / 72.30 | Group-IAA: 80.25 | **80.84 / 77.73** | **+5.41%** ($p < 10^{-5}$) |
| **PAMAP2** (100 Hz, 256) | 88.19 / 88.08 | IRLS: 89.66 | **90.46 / 90.43** | **+2.27%** ($p < 10^{-5}$) |

### Key 100% LOSO Ablation Highlights (`Spectral-ResNet`)
- **Genuine Sub-Rayleigh Resolution vs. Zero-Padding (4 datasets):** 4× IRLS / Group-IRLS surpasses 4× ZP-FFT on all 4 datasets (`UCI HAR`: `95.24%` vs `94.33%`; `MotionSense`: `96.61%` vs `95.73%`; `WISDM-19`: `68.37%` vs `66.49%`; `USC-HAD`: `80.16%` vs `77.90%`).
- **Short Windows (Rayleigh Limit):** On `N = 32` (0.64 s, $\Delta f = 1.56\text{ Hz}$), super-resolution gains **+2.68%** Accuracy on `MotionSense` and **+8.12%** Macro-F1 on `HARTH`.
- **Low Sampling Rates (75% Reduction):** **12.5 Hz Super-Resolution surpasses 50 Hz Classical FFT on both datasets** (`UCI HAR`: `94.15% > 93.81%`; `MotionSense`: `95.54% > 94.90%`).
- **Wireless Packet Drop (0%–40%, UCI HAR):** Both `Irregular IRLS` and `Irregular Group-IRLS` beat `Interp + FFT` at **5/5** drop rates (all $p < 0.05$, peaking at **+1.59%** at 20% drop). Even at **40% packet drop**, `Irregular Group-IRLS` (`94.23%`) surpasses clean **0%-drop FFT (`94.01%`)**.

---

## Repository Structure

```text
har-spectral-superres/
├── src/
│   ├── spectral/
│   │   └── superres.py              # NumPy + GPU PyTorch IAA, Group-IAA, IRLS, Group-IRLS, Irregular-IRLS
│   ├── models/
│   │   └── backbones.py             # Spectral-CNN+MLP, Spectral-ResNet, CNN-BiGRU-Attn, DualBranchFusionNet
│   ├── datasets/
│   │   ├── loaders.py               # Unified loaders for all 7 public HAR datasets (native fs, 50% overlap)
│   │   └── download_extra.py        # Auto-downloader for USC-HAD & PAMAP2
│   └── eval_protocol.py             # 100% LOSO Train/Val/Test + 95% CI + paired McNemar test
├── experiments/
│   ├── run_main_benchmark.py        # 7 datasets x 3 backbones -> results/main_7datasets_3backbones.json
│   ├── run_ablations.py             # Ablations A-D (K vs ZP, N, low fs, hyperparams & runtime) -> results/ablations.json
│   ├── run_packet_drop.py           # Wireless packet-drop study (0%-40%) -> results/packet_drop.json
│   ├── generate_figures.py          # Generates 300 DPI Figs 1-5 -> paper/figures/
│   └── print_summary.py             # Prints formatted summary tables from saved JSONs
├── results/
│   ├── main_7datasets_3backbones.json
│   ├── ablations.json
│   └── packet_drop.json
├── paper/
│   └── figures/                     # 300 DPI publication figures (Fig. 1 - Fig. 5)
├── tests/
│   └── test_spectral_equivalence.py # Verifies GPU/NumPy equivalence (<1e-5), sub-Rayleigh & packet-drop
├── LICENSE
├── requirements.txt
└── README.md
```

---

## Installation & Quick Start

```bash
# 1. Create virtual environment and install dependencies (PyTorch with CUDA recommended)
python -m venv .venv
.venv\Scripts\activate          # Windows (or `source .venv/bin/activate` on Linux/macOS)
pip install -r requirements.txt

# 2. Verify GPU/NumPy mathematical equivalence and sub-Rayleigh resolution
pytest -v tests/test_spectral_equivalence.py

# 3. Download USC-HAD & PAMAP2 (set HAR_DATA_DIR for UCI HAR, MotionSense, HAR70+, HARTH, WISDM-19)
python src/datasets/download_extra.py
python -m src.datasets.loaders
```

## Reproducing All Experiments and Figures

```bash
# Main 100% LOSO benchmark (7 datasets x 3 spectral backbones)
python experiments/run_main_benchmark.py

# Systematic 100% LOSO ablations (K vs. ZP-FFT, window N, low fs, IRLS hyperparams & GPU/CPU runtime)
python experiments/run_ablations.py

# Wireless packet-drop robustness (0%-40% on UCI HAR)
python experiments/run_packet_drop.py

# Generate all 300 DPI publication figures (paper/figures/*.png)
python experiments/generate_figures.py
```

---

## License

This project is released under the [MIT License](LICENSE) for academic and research reproducibility.
