"""
experiments/run_main_benchmark.py
=================================
Main Journal Benchmark (Elsevier Signal Processing):
  - 7 Public HAR Datasets: UCI HAR, MotionSense, HAR70+, HARTH, WISDM-19, USC-HAD, PAMAP2
  - 3 SOTA Spectral Backbones: ManuelSpectralCNN, SpectralResNet, SpectralCNNBiGRUAttn
  - 5 Spectral Representations: FFT (baseline), IAA 4x, Group-IAA 4x, IRLS 4x, Group-IRLS 4x
  - Plus Zero-Leakage Validation-Selected Best-SR, Late Fusion (FFT + Best-SR), and
    DualBranchFusionNet (for ManuelSpectralCNN).

Strict Subject-Wise Train / Validation / Test protocol with McNemar significance testing.
Saves incrementally to results/main_7datasets_3backbones.json.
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
from src.eval_protocol import (
    evaluate_single_representation,
    optimize_late_fusion_on_val,
    evaluate_dual_branch,
    mcnemar_pvalue,
)

RESULTS_PATH = os.path.join(ROOT, "results", "main_7datasets_3backbones.json")
DATASETS = ["pamap2", "usc_had", "uci_har", "motionsense", "har70", "harth", "wisdm19"]
BACKBONES = ["manuel_cnn", "spectral_resnet", "spectral_cnn_bigru"]
METHODS = ["fft", "iaa", "group_iaa", "irls", "group_irls"]
SR_METHODS = ["iaa", "group_iaa", "irls", "group_irls"]


def load_saved():
    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"datasets": {}}


def save_results(data):
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def strip_arrays(res: dict) -> dict:
    return {
        k: v for k, v in res.items()
        if not isinstance(v, (np.ndarray, list))
    }


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[MAIN BENCHMARK] Device: {device}")
    results = load_saved()

    for ds_name in DATASETS:
        ds_entry = results["datasets"].setdefault(ds_name, {"backbones": {}})
        # Check if all 3 backbones already completed
        if all(b in ds_entry["backbones"] for b in BACKBONES):
            print(f"[SKIP] {ds_name} already completed for all 3 backbones.")
            continue

        print(f"\n{'='*78}\nDATASET: {ds_name.upper()}\n{'='*78}", flush=True)
        t0 = time.time()
        d = load_dataset(ds_name)
        X, y, subjects = d["X"], d["y"], d["subjects"]
        n_classes = d["n_classes"]
        official_split = d["official_split"]
        n_train_official = len(d["y_train"]) if official_split else None

        ds_entry["meta"] = {
            "display_name": d["name"],
            "n_windows": int(X.shape[0]),
            "n_channels": int(X.shape[1]),
            "win_len": int(X.shape[2]),
            "fs": float(d["fs"]),
            "n_classes": int(n_classes),
            "n_subjects": int(len(np.unique(subjects))),
            "protocol": f"LOSO ({len(np.unique(subjects))} subjects)",
            "n_test": int(X.shape[0]),
        }
        print(
            f"  Loaded {d['name']}: shape={X.shape}, fs={d['fs']} Hz, "
            f"classes={n_classes}, subjects={len(np.unique(subjects))} ({time.time()-t0:.1f}s)",
            flush=True,
        )

        # Precompute all 5 spectral representations once on GPU
        specs = {}
        spec_times = {}
        for m in METHODS:
            ts = time.time()
            specs[m] = compute_spectrum(
                X, method=m, oversample=4, n_iters=10, p_exp=1.30, preserve_dc=True, device=device
            )
            dt = time.time() - ts
            spec_times[m] = round(dt, 2)
            print(f"  [SPEC] {m:10s} -> shape={specs[m].shape} in {dt:.2f}s", flush=True)
        ds_entry["spec_compute_sec"] = spec_times

        for bb in BACKBONES:
            if bb in ds_entry["backbones"]:
                print(f"  [SKIP] {ds_name} / {bb} already done.", flush=True)
                continue

            print(f"\n  --- Backbone: {bb} ---", flush=True)
            bb_res = {}
            raw_runs = {}

            for m in METHODS:
                tb = time.time()
                r = evaluate_single_representation(
                    specs[m], y, subjects,
                    backbone_name=bb,
                    n_classes=n_classes,
                    official_split=official_split,
                    n_train_official=n_train_official,
                    n_splits=5,
                    epochs=35,
                    batch_size=100,
                    lr=5e-4,
                    device=device,
                )
                raw_runs[m] = r
                entry = strip_arrays(r)
                if m != "fft":
                    entry["delta_acc_vs_fft"] = round(r["test_acc"] - raw_runs["fft"]["test_acc"], 2)
                    entry["delta_f1_vs_fft"] = round(r["test_f1"] - raw_runs["fft"]["test_f1"], 2)
                    entry["p_value_vs_fft"] = round(
                        mcnemar_pvalue(r["test_y"], raw_runs["fft"]["test_preds"], r["test_preds"]), 6
                    )
                entry["train_eval_sec"] = round(time.time() - tb, 1)
                bb_res[m] = entry
                print(
                    f"    {m:10s} | Val Acc={r['val_acc']:5.2f}% | "
                    f"Test Acc={r['test_acc']:5.2f}% +/- {r['test_ci95']:.2f} | "
                    f"Macro-F1={r['test_f1']:5.2f}% ({entry['train_eval_sec']}s)",
                    flush=True,
                )

            # Strictly select Best Super-Resolution method on Validation Accuracy
            best_sr_name = max(SR_METHODS, key=lambda m: raw_runs[m]["val_acc"])
            best_sr_entry = dict(bb_res[best_sr_name])
            best_sr_entry["selected_method"] = best_sr_name
            bb_res["best_sr_val_selected"] = best_sr_entry

            # Late Fusion (FFT + Best-SR selected on Validation)
            lf = optimize_late_fusion_on_val(raw_runs["fft"], raw_runs[best_sr_name])
            lf_clean = strip_arrays(lf)
            lf_clean["sr_method"] = best_sr_name
            lf_clean["delta_acc_vs_fft"] = round(lf["test_acc"] - raw_runs["fft"]["test_acc"], 2)
            lf_clean["delta_f1_vs_fft"] = round(lf["test_f1"] - raw_runs["fft"]["test_f1"], 2)
            lf_clean["p_value_vs_fft"] = round(lf["p_value_vs_fft"], 6)
            bb_res["late_fusion"] = lf_clean
            print(
                f"    LATE FUSION ({best_sr_name}, alpha_fft={lf_clean['best_alpha_fft']}) | "
                f"Val={lf_clean['val_acc']:5.2f}% | Test Acc={lf_clean['test_acc']:5.2f}% +/- {lf_clean['test_ci95']:.2f} "
                f"(+{lf_clean['delta_acc_vs_fft']:.2f}%, p={lf_clean['p_value_vs_fft']:.4g}) | "
                f"F1={lf_clean['test_f1']:5.2f}%",
                flush=True,
            )

            # DualBranchFusionNet on ManuelSpectralCNN
            if bb == "manuel_cnn":
                td = time.time()
                db = evaluate_dual_branch(
                    specs["fft"], specs[best_sr_name], y, subjects,
                    n_classes=n_classes,
                    official_split=official_split,
                    n_train_official=n_train_official,
                    n_splits=5,
                    epochs=35,
                    batch_size=100,
                    lr=5e-4,
                    device=device,
                )
                db_clean = strip_arrays(db)
                db_clean["sr_method"] = best_sr_name
                db_clean["delta_acc_vs_fft"] = round(db["test_acc"] - raw_runs["fft"]["test_acc"], 2)
                db_clean["delta_f1_vs_fft"] = round(db["test_f1"] - raw_runs["fft"]["test_f1"], 2)
                db_clean["p_value_vs_fft"] = round(
                    mcnemar_pvalue(raw_runs["fft"]["test_y"], raw_runs["fft"]["test_preds"], db["test_preds"]), 6
                )
                db_clean["train_eval_sec"] = round(time.time() - td, 1)
                bb_res["dual_branch_fusion"] = db_clean
                print(
                    f"    DUAL-BRANCH ({best_sr_name}) | Val={db_clean['val_acc']:5.2f}% | "
                    f"Test Acc={db_clean['test_acc']:5.2f}% +/- {db_clean['test_ci95']:.2f} "
                    f"(+{db_clean['delta_acc_vs_fft']:.2f}%) | F1={db_clean['test_f1']:5.2f}%",
                    flush=True,
                )

            ds_entry["backbones"][bb] = bb_res
            save_results(results)

    print(f"\n[DONE] Main benchmark saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
