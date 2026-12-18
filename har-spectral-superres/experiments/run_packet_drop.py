"""
experiments/run_packet_drop.py
==============================
Irregular Sampling / Missing-Sample (Packet Drop) Experiment for Signal Processing (Elsevier):
Evaluates robustness to random wearable wireless packet loss (drop rates 0%, 10%, 20%, 30%, 40%)
on UCI HAR (official Subject-Wise Train / Val / Test), comparing:
  1. Linear Interpolation + Classical Hanning FFT
  2. Native Irregular IRLS (4x, non-uniform Fourier dictionary, NO interpolation)
  3. Native Irregular Group-IRLS (4x, multi-axis shared support, NO interpolation)

Saves incrementally to results/packet_drop.json.
"""

import json
import os
import sys
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.datasets.loaders import load_dataset
from src.spectral.superres import fft_hanning_batch, gpu_irregular_irls_batch
from src.eval_protocol import evaluate_single_representation, mcnemar_pvalue

RESULTS_PATH = os.path.join(ROOT, "results", "packet_drop.json")
DROP_RATES = [0.0, 0.10, 0.20, 0.30, 0.40]


def apply_packet_drop(X: np.ndarray, drop_rate: float, seed: int = 123):
    """
    Randomly drops a fixed number of timestamps per window (shared across all C channels
    of a wearable IMU packet) and returns:
      - Y_obs: (W, C, N_obs) observed values at irregular timestamps
      - t_obs: (W, N_obs) normalized timestamps in [0, N-1]
      - X_interp: (W, C, N) linearly interpolated uniform grid for FFT baseline
    """
    W, C, N = X.shape
    N_obs = max(16, int(round(N * (1.0 - drop_rate))))
    rng = np.random.RandomState(seed)
    t_full = np.arange(N, dtype=np.float32)

    Y_obs = np.empty((W, C, N_obs), dtype=np.float32)
    t_obs = np.empty((W, N_obs), dtype=np.float32)
    X_interp = np.empty((W, C, N), dtype=np.float32)

    for w in range(W):
        if drop_rate == 0.0:
            idx = np.arange(N)
        else:
            idx = np.sort(rng.choice(N, size=N_obs, replace=False))
        t_obs[w] = idx.astype(np.float32) / 50.0
        Y_obs[w] = X[w, :, idx].T  # (C, N_obs)
        if drop_rate == 0.0:
            X_interp[w] = X[w]
        else:
            for c in range(C):
                X_interp[w, c] = np.interp(t_full / 50.0, t_obs[w], Y_obs[w, c])
    return Y_obs, t_obs, X_interp


def strip_arrays(res: dict) -> dict:
    return {k: v for k, v in res.items() if not isinstance(v, (np.ndarray, list))}


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    d = load_dataset("uci_har")
    X, y, s = d["X"], d["y"], d["subjects"]
    n_tr = len(d["y_train"])

    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH, "r", encoding="utf-8") as f:
            results = json.load(f)
    else:
        results = {"dataset": "UCI HAR", "backbone": "spectral_resnet", "drop_rates": {}}

    for dr in DROP_RATES:
        key = f"drop_{int(dr*100)}pct"
        if key in results["drop_rates"]:
            print(f"[SKIP] {key} already done.")
            continue

        print(f"\n--- Packet Drop Rate: {int(dr*100)}% ---", flush=True)
        Y_obs, t_obs, X_interp = apply_packet_drop(X, dr, seed=123)
        M = 4 * X.shape[2]  # 512

        spec_fft = fft_hanning_batch(X_interp)
        spec_irls = gpu_irregular_irls_batch(
            Y_obs, t_obs, fs=50.0, M=M, n_iters=8, p_exp=1.30, share_across_channels=False,
            preserve_dc=True, batch_size=64, device=device,
        )
        spec_gir = gpu_irregular_irls_batch(
            Y_obs, t_obs, fs=50.0, M=M, n_iters=8, p_exp=1.30, share_across_channels=True,
            preserve_dc=True, batch_size=64, device=device,
        )

        entry = {"drop_rate": dr, "n_obs": int(Y_obs.shape[2])}
        fft_preds = None
        for mname, spec in [
            ("interp_fft", spec_fft),
            ("irregular_irls", spec_irls),
            ("irregular_group_irls", spec_gir),
        ]:
            r = evaluate_single_representation(
                spec, y, s, backbone_name="spectral_resnet", n_classes=6,
                official_split=True, n_train_official=n_tr,
                n_splits=5, epochs=35, batch_size=100, lr=5e-4, device=device,
            )
            e = strip_arrays(r)
            if mname == "interp_fft":
                fft_preds = r["test_preds"]
            else:
                e["delta_acc_vs_fft"] = round(r["test_acc"] - entry["interp_fft"]["test_acc"], 2)
                e["p_value_vs_fft"] = round(mcnemar_pvalue(r["test_y"], fft_preds, r["test_preds"]), 6)
            entry[mname] = e
            print(
                f"  {mname:22s} | Val={r['val_acc']:5.2f}% | Test={r['test_acc']:5.2f}% +/- {r['test_ci95']:.2f} | F1={r['test_f1']:5.2f}%",
                flush=True,
            )

        results["drop_rates"][key] = entry
        os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
        with open(RESULTS_PATH, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    print(f"\n[DONE] Packet drop study saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
