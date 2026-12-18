import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(ROOT, "results", "main_7datasets_3backbones.json"), "r", encoding="utf-8") as f:
    d = json.load(f)["datasets"]

wins_sr, wins_lf, total = 0, 0, 0
deltas_sr, deltas_lf = [], []

print(f"{'Dataset':11s} | {'Backbone':18s} | {'FFT Acc/F1':11s} | {'BestSR (Val-sel)':22s} | {'LateFusion Acc/F1 (Delta, p)':30s}")
print("-" * 105)
for ds, v in d.items():
    for bb, b in v["backbones"].items():
        total += 1
        ft = b["fft"]
        sr = b["best_sr_val_selected"]
        lf = b["late_fusion"]
        if sr["test_acc"] > ft["test_acc"]:
            wins_sr += 1
        if lf["test_acc"] > ft["test_acc"]:
            wins_lf += 1
        deltas_sr.append(sr["delta_acc_vs_fft"])
        deltas_lf.append(lf["delta_acc_vs_fft"])
        print(
            f"{ds:11s} | {bb:18s} | {ft['test_acc']:5.2f}/{ft['test_f1']:5.2f} | "
            f"{sr['selected_method']:10s} {sr['test_acc']:5.2f} ({sr['delta_acc_vs_fft']:+5.2f}) | "
            f"{lf['test_acc']:5.2f}/{lf['test_f1']:5.2f} ({lf['delta_acc_vs_fft']:+5.2f}, p={lf['p_value_vs_fft']:.4g})"
        )
print("-" * 105)
print(f"BestSR wins vs FFT: {wins_sr}/{total} (mean delta Acc: {sum(deltas_sr)/total:+.2f}%)")
print(f"LateFusion wins vs FFT: {wins_lf}/{total} (mean delta Acc: {sum(deltas_lf)/total:+.2f}%)")
