"""
experiments/run_ablations.py
============================
Systematic LOSO Ablation Studies using the best-performing backbone (Spectral-ResNet)
across up to 4 public HAR datasets:
  - Ablation A: Oversampling Factor K in {1x FFT, 4x ZP-FFT, 2x, 4x, 8x, 16x IRLS, 4x Group-IRLS}
                on 4 datasets: UCI HAR, MotionSense, WISDM-19 (20 Hz), and USC-HAD (100 Hz).
  - Ablation B: Window Duration / Samples N in {32, 64, 128, 256} (0.64s to 5.12s)
                on MotionSense and HARTH (Spectral-ResNet, 50% overlap, LOSO).
  - Ablation C: Low Sampling Rate Degradation fs in {50 Hz, 25 Hz, 12.5 Hz}
                on UCI HAR and MotionSense (Spectral-ResNet, LOSO).
  - Ablation D: IRLS exponent p, iteration count, DC preservation (UCI HAR, Spectral-ResNet)
                and exact GPU/CPU runtime per window.

Saves incrementally to results/ablations.json.
"""

import json
import os
import sys
import time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.datasets.loaders import load_dataset
from src.spectral.superres import compute_spectrum
from src.eval_protocol import evaluate_single_representation, mcnemar_pvalue

RESULTS_PATH = os.path.join(ROOT, "results", "ablations.json")
BEST_BACKBONE = "spectral_resnet"


def load_saved():
    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"backbone": BEST_BACKBONE}


def save_results(data):
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def strip_arrays(res: dict) -> dict:
    return {k: v for k, v in res.items() if not isinstance(v, (np.ndarray, list))}


def run_ablation_oversampling(results, device):
    print("\n" + "=" * 72 + "\nABLATION A: OVERSAMPLING FACTOR K vs. ZP-FFT (4 DATASETS, Spectral-ResNet)\n" + "=" * 72, flush=True)
    sec = results.setdefault("oversampling_K", {})
    configs = [
        ("fft_1x", "fft", 1),
        ("fft_zp_4x", "fft_zp", 4),
        ("irls_2x", "irls", 2),
        ("irls_4x", "irls", 4),
        ("irls_8x", "irls", 8),
        ("group_irls_4x", "group_irls", 4),
    ]
    for ds_name in ["uci_har", "motionsense", "wisdm19", "usc_had"]:
        ds_sec = sec.setdefault(ds_name, {})
        if all(c[0] in ds_sec for c in configs):
            print(f"  [SKIP] {ds_name} already completed.")
            continue
        d = load_dataset(ds_name)
        X, y, s = d["X"], d["y"], d["subjects"]
        n_classes = d["n_classes"]

        fft_preds = None
        for label, method, k in configs:
            if label in ds_sec and label != "fft_1x":
                continue
            spec = compute_spectrum(X, method=method, oversample=k, n_iters=10, p_exp=1.30, device=device)
            r = evaluate_single_representation(
                spec, y, s, backbone_name=BEST_BACKBONE, n_classes=n_classes, device=device,
            )
            entry = strip_arrays(r)
            entry["n_bins"] = int(spec.shape[2])
            if label == "fft_1x":
                fft_preds = r["test_preds"]
            elif fft_preds is not None:
                entry["p_value_vs_fft"] = round(mcnemar_pvalue(r["test_y"], fft_preds, r["test_preds"]), 6)
            ds_sec[label] = entry
            print(
                f"  [{ds_name}] {label:14s} (bins={spec.shape[2]:4d}) | "
                f"Val={r['val_acc']:5.2f}% | Test={r['test_acc']:5.2f}% +/- {r['test_ci95']:.2f} | F1={r['test_f1']:5.2f}%",
                flush=True,
            )
            save_results(results)


def run_ablation_window_length(results, device):
    print("\n" + "=" * 72 + "\nABLATION B: WINDOW DURATION / SAMPLES N (Spectral-ResNet, LOSO)\n" + "=" * 72, flush=True)
    sec = results.setdefault("window_length_N", {})
    win_lens = [32, 64, 128, 256]
    for ds_name in ["motionsense", "harth"]:
        ds_sec = sec.setdefault(ds_name, {})
        for wl in win_lens:
            key = f"N_{wl}"
            if key in ds_sec and all(m in ds_sec[key] for m in ["fft", "irls", "group_irls"]):
                continue
            wl_sec = ds_sec.setdefault(key, {})
            d = load_dataset(ds_name, win_len=wl, step=max(1, wl // 2))
            X, y, s = d["X"], d["y"], d["subjects"]
            wl_sec["duration_sec"] = round(wl / d["fs"], 2)
            wl_sec["rayleigh_df_hz"] = round(d["fs"] / wl, 3)
            wl_sec["n_windows"] = int(len(y))
            fft_preds = None
            for m in ["fft", "irls", "group_irls"]:
                spec = compute_spectrum(X, method=m, oversample=4, n_iters=10, p_exp=1.30, device=device)
                r = evaluate_single_representation(
                    spec, y, s, backbone_name=BEST_BACKBONE, n_classes=d["n_classes"], device=device,
                )
                entry = strip_arrays(r)
                if m == "fft":
                    fft_preds = r["test_preds"]
                elif fft_preds is not None:
                    entry["p_value_vs_fft"] = round(mcnemar_pvalue(r["test_y"], fft_preds, r["test_preds"]), 6)
                wl_sec[m] = entry
                print(
                    f"  [{ds_name} N={wl:3d} ({wl_sec['duration_sec']}s, df={wl_sec['rayleigh_df_hz']}Hz)] "
                    f"{m:10s} | Val={r['val_acc']:5.2f}% | Test={r['test_acc']:5.2f}% | F1={r['test_f1']:5.2f}%",
                    flush=True,
                )
            save_results(results)


def run_ablation_low_fs(results, device):
    print("\n" + "=" * 72 + "\nABLATION C: LOW SAMPLING RATE DEGRADATION (50 -> 25 -> 12.5 Hz, Spectral-ResNet)\n" + "=" * 72, flush=True)
    sec = results.setdefault("low_sampling_rate", {})
    for ds_name in ["uci_har", "motionsense"]:
        ds_sec = sec.setdefault(ds_name, {})
        for factor in [1, 2, 4]:
            fs_hz = 50.0 / factor
            key = f"fs_{fs_hz:.1f}Hz"
            fs_sec = ds_sec.setdefault(key, {})
            if all(m in fs_sec for m in ["fft", "iaa", "irls", "group_irls"]):
                continue
            if ds_name == "uci_har":
                d = load_dataset("uci_har", downsample=factor)
            else:
                wl = 128 // factor
                d = load_dataset("motionsense", win_len=wl, step=max(1, wl // 2), downsample=factor)
            X, y, s = d["X"], d["y"], d["subjects"]
            fs_sec["samples_per_win"] = int(X.shape[2])

            fft_preds = None
            for m in ["fft", "iaa", "irls", "group_irls"]:
                spec = compute_spectrum(X, method=m, oversample=4, n_iters=10, p_exp=1.30, device=device)
                r = evaluate_single_representation(
                    spec, y, s, backbone_name=BEST_BACKBONE, n_classes=d["n_classes"], device=device,
                )
                entry = strip_arrays(r)
                if m == "fft":
                    fft_preds = r["test_preds"]
                elif fft_preds is not None:
                    entry["p_value_vs_fft"] = round(mcnemar_pvalue(r["test_y"], fft_preds, r["test_preds"]), 6)
                fs_sec[m] = entry
                print(
                    f"  [{ds_name} {key} N={X.shape[2]:3d}] {m:10s} | "
                    f"Val={r['val_acc']:5.2f}% | Test={r['test_acc']:5.2f}% | F1={r['test_f1']:5.2f}%",
                    flush=True,
                )
            save_results(results)


def run_ablation_hyperparams_and_timing(results, device):
    print("\n" + "=" * 72 + "\nABLATION D: IRLS HYPERPARAMS, DC PRESERVATION & TIMING\n" + "=" * 72, flush=True)
    sec = results.setdefault("hyperparams_and_timing", {})
    d = load_dataset("uci_har")
    X, y, s = d["X"], d["y"], d["subjects"]

    hp = sec.setdefault("irls_uci_har", {})
    grid = [
        ("p_0.70_it10_dc1", 0.70, 10, True),
        ("p_1.00_it10_dc1", 1.00, 10, True),
        ("p_1.30_it10_dc1", 1.30, 10, True),
        ("p_1.60_it10_dc1", 1.60, 10, True),
        ("p_1.30_it05_dc1", 1.30, 5, True),
        ("p_1.30_it10_dc0", 1.30, 10, False),
    ]
    for label, p_exp, iters, dc in grid:
        if label in hp:
            continue
        spec = compute_spectrum(X, method="irls", oversample=4, n_iters=iters, p_exp=p_exp, preserve_dc=dc, device=device)
        r = evaluate_single_representation(
            spec, y, s, backbone_name=BEST_BACKBONE, n_classes=6, device=device,
        )
        hp[label] = strip_arrays(r)
        print(f"  [HP] {label:18s} | Val={r['val_acc']:5.2f}% | Test={r['test_acc']:5.2f}% | F1={r['test_f1']:5.2f}%", flush=True)
        save_results(results)

    if "runtime_ms_per_window" not in sec:
        X_sub = X[:1000]
        timings = {}
        for m in ["fft", "iaa", "group_iaa", "irls", "group_irls"]:
            _ = compute_spectrum(X_sub[:64], method=m, oversample=4, n_iters=10, device=device)
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = compute_spectrum(X_sub, method=m, oversample=4, n_iters=10, device=device)
            if device == "cuda":
                torch.cuda.synchronize()
            dt_gpu = (time.perf_counter() - t0) * 1000.0 / len(X_sub)

            t0 = time.perf_counter()
            _ = compute_spectrum(X_sub[:100], method=m, oversample=4, n_iters=10, device="cpu")
            dt_cpu = (time.perf_counter() - t0) * 1000.0 / 100.0

            timings[m] = {
                "gpu_ms_per_window_9ch": round(dt_gpu, 4),
                "cpu_ms_per_window_9ch": round(dt_cpu, 4),
            }
            print(f"  [TIME] {m:10s} | GPU={dt_gpu:.4f} ms/win | CPU={dt_cpu:.4f} ms/win", flush=True)
        sec["runtime_ms_per_window"] = timings
        save_results(results)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    results = load_saved()
    run_ablation_oversampling(results, device)
    run_ablation_window_length(results, device)
    run_ablation_low_fs(results, device)
    run_ablation_hyperparams_and_timing(results, device)
    print(f"\n[DONE] All LOSO ablations saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
