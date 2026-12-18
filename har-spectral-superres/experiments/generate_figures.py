"""
experiments/generate_figures.py
===============================
Generates 5 publication-ready 300 DPI figures for Elsevier Signal Processing:
  - Fig 1: 3-panel spectral comparison with high-contrast colors + solid/dashed styles.
  - Fig 2: Stacked feature-map CNN/ResNet/BiGRU architecture diagram (classic visual style
           with layered feature-map cards, receptive-field dashed connectors, and FC output).
  - Fig 3: 7-Dataset x 3-Backbone LOSO benchmark with vibrant palette and shared top legend.
  - Fig 4: Systematic Ablations on Spectral-ResNet.
  - Fig 5: Clear 2-panel Packet Drop plot: (a) Accuracy with dodged 95% CI & shaded bands,
           (b) Direct ΔAcc gain bars over Interp + FFT at each drop rate (0%-40%).
"""

import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, Circle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

FIG_DIR = os.path.join(ROOT, "paper", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.2,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.4,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COLORS = {
    "fft": "#F59E0B",
    "fft_line": "#334155",
    "fft_zp": "#94A3B8",
    # High-contrast pairs for Fig 1(b) and Fig 1(c)
    "iaa": "#0072B2",         # vivid blue (solid)
    "group_iaa": "#E11D48",   # vivid crimson (dashed)
    "irls": "#059669",        # vivid emerald green (solid)
    "group_irls": "#9333EA",  # vivid purple (dashed)
    "best_sr": "#0EA5E9",
    "late_fusion": "#10B981",
}


def make_fig1_spectral_comparison():
    from src.datasets.loaders import load_dataset
    from src.spectral.superres import compute_spectrum
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    d = load_dataset("uci_har")
    X, y = d["X_test"], d["y_test"]
    idx_walk = np.where(y == 0)[0][18]
    win = X[idx_walk : idx_walk + 1]
    fs = 50.0
    N = win.shape[2]
    t = np.arange(N) / fs

    s_fft = compute_spectrum(win, "fft", oversample=1, device=device)[0, 0]
    s_zp = compute_spectrum(win, "fft_zp", oversample=4, device=device)[0, 0]
    s_iaa = compute_spectrum(win, "iaa", oversample=4, n_iters=10, device=device)[0, 0]
    s_giaa = compute_spectrum(win, "group_iaa", oversample=4, n_iters=10, device=device)[0, 0]
    s_irls = compute_spectrum(win, "irls", oversample=4, n_iters=10, p_exp=1.30, device=device)[0, 0]
    s_gir = compute_spectrum(win, "group_irls", oversample=4, n_iters=10, p_exp=1.30, device=device)[0, 0]

    f_fft = np.linspace(0, fs / 2, len(s_fft))
    f_sr = np.linspace(0, fs / 2, len(s_irls))

    def _norm(v):
        v = v.copy()
        v[0] = 0.0
        return v / (v.max() + 1e-12)

    fig, axes = plt.subplots(3, 1, figsize=(7.2, 6.6), gridspec_kw={"height_ratios": [0.95, 1.35, 1.35]})

    axes[0].plot(t, win[0, 0], color="#0F172A", lw=1.25)
    axes[0].set_title("(a) Raw Inertial Signal $y_c[n]$ (UCI HAR, Walking, Body Acc-X, $f_s = 50$ Hz, $N = 128$, $T = 2.56$ s)", loc="left")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("$y_c[n]$ (g)")
    axes[0].set_xlim(0, t[-1])

    # (b) High-contrast Blue (solid) vs Crimson (dashed)
    ax = axes[1]
    ax.plot(f_fft, _norm(s_fft), "o:", color=COLORS["fft_line"], ms=2.8, lw=1.0, alpha=0.8, label="FFT ($1\\times$, $\\Delta f = 0.39$ Hz)")
    ax.plot(f_sr, _norm(s_zp), "-.", color=COLORS["fft_zp"], lw=1.15, alpha=0.8, label="ZP-FFT ($4\\times$)")
    ax.plot(f_sr, _norm(s_iaa), "-", color=COLORS["iaa"], lw=1.75, label="IAA ($4\\times$, solid)")
    ax.plot(f_sr, _norm(s_giaa), "--", color=COLORS["group_iaa"], lw=1.75, label="Group-IAA ($4\\times$, dashed)")
    ax.set_xlim(0, 12.0)
    ax.set_ylim(-0.03, 1.08)
    ax.set_title("(b) Iterative Adaptive Estimators vs. Classical FFT (0–12 Hz Gait Band)", loc="left")
    ax.set_ylabel("Normalized $|x_c|$")
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, ncol=2)

    # (c) High-contrast Emerald Green (solid) vs Vivid Purple (dashed)
    ax = axes[2]
    ax.plot(f_fft, _norm(s_fft), "o:", color=COLORS["fft_line"], ms=2.8, lw=1.0, alpha=0.8, label="FFT ($1\\times$, $\\Delta f = 0.39$ Hz)")
    ax.plot(f_sr, _norm(s_zp), "-.", color=COLORS["fft_zp"], lw=1.15, alpha=0.8, label="ZP-FFT ($4\\times$)")
    ax.plot(f_sr, _norm(s_irls), "-", color=COLORS["irls"], lw=1.75, label="IRLS ($4\\times$, $p=1.3$, solid)")
    ax.plot(f_sr, _norm(s_gir), "--", color=COLORS["group_irls"], lw=1.75, label="Group-IRLS ($4\\times$, $\\ell_{2,q}$, dashed)")
    ax.set_xlim(0, 12.0)
    ax.set_ylim(-0.03, 1.08)
    ax.set_title("(c) Sparse Reweighted Estimators vs. Classical FFT (0–12 Hz Gait Band)", loc="left")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Normalized $|x_c|$")
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, ncol=2)

    plt.tight_layout()
    out = os.path.join(FIG_DIR, "fig1_spectral_comparison.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[FIG] Saved {out}")


def _draw_feature_stack(ax, x0, y0, w, h, n_cards, dx, dy, facecolor, edgecolor="#1E3A5F", lw=0.9):
    """Draws classic stacked 2D feature-map cards back-to-front."""
    front = None
    for k in range(n_cards - 1, -1, -1):
        cx = x0 + (n_cards - 1 - k) * dx
        cy = y0 - (n_cards - 1 - k) * dy
        rect = Rectangle((cx, cy), w, h, facecolor=facecolor, edgecolor=edgecolor, linewidth=lw, zorder=2 + (n_cards - k))
        ax.add_patch(rect)
        if k == 0:
            front = (cx, cy, w, h)
    return front  # (fx, fy, w, h) of front-most card


def _draw_rf_connector(ax, src_box, dst_pt, rf_color="#475569"):
    """Draws a small receptive-field rectangle on src_box with dashed lines to dst_pt."""
    sx, sy, sw, sh = src_box
    rw, rh = sw * 0.28, sh * 0.28
    rx, ry = sx + sw * 0.32, sy + sh * 0.36
    ax.add_patch(Rectangle((rx, ry), rw, rh, facecolor="none", edgecolor=rf_color, linewidth=1.0, zorder=20))
    tx, ty = dst_pt
    ax.plot([rx + rw, tx], [ry + rh, ty], linestyle="--", color="#1E293B", lw=1.0, zorder=21)
    ax.plot([rx + rw, tx], [ry, ty], linestyle="--", color="#1E293B", lw=1.0, zorder=21)


def _draw_fc_output(ax, x_fc, y_mid, h_fc, fc_label, out_x, color="#334155"):
    """Draws a clearly labeled Dense/MLP block connected cleanly to Output (Softmax) nodes."""
    fc_box = FancyBboxPatch(
        (x_fc - 5.0, y_mid - h_fc / 2), 10.0, h_fc,
        boxstyle="round,pad=0.3,rounding_size=0.9",
        facecolor="#E2E8F0", edgecolor="#0F172A", lw=1.1, zorder=15,
    )
    ax.add_patch(fc_box)
    ax.text(x_fc, y_mid, fc_label, ha="center", va="center", fontsize=7.5, fontweight="bold", color="#0F172A", zorder=16)

    # Clean dashed connections to Output nodes
    y_top, y_bot = y_mid + 3.0, y_mid - 3.0
    ax.plot([x_fc + 5.2, out_x - 0.8], [y_mid + h_fc / 2 - 0.5, y_top], "--", color="#1E293B", lw=0.95, zorder=14)
    ax.plot([x_fc + 5.2, out_x - 0.8], [y_mid - h_fc / 2 + 0.5, y_bot], "--", color="#1E293B", lw=0.95, zorder=14)
    ax.plot([out_x, out_x], [y_bot, y_top], ":", color="#334155", lw=1.3, zorder=14)
    for yo in (y_top, y_mid, y_bot):
        ax.add_patch(Circle((out_x, yo), 0.72, facecolor="#475569", edgecolor="#0F172A", lw=0.8, zorder=16))
    ax.text(out_x + 1.5, y_mid, "Output\n(Softmax)", ha="left", va="center", fontsize=7.8, fontweight="bold", color="#0F172A")


def _draw_input_spectrum_card(ax, x0, y0, w, h):
    """Draws a grayscale input spectrum matrix card with stylized harmonic peaks inside."""
    ax.add_patch(Rectangle((x0, y0), w, h, facecolor="#FFFFFF", edgecolor="#0F172A", lw=1.1, zorder=4))
    xs = np.linspace(x0 + 0.8, x0 + w - 0.8, 45)
    for row_i, base_y in enumerate(np.linspace(y0 + 1.8, y0 + h - 2.2, 4)):
        peaks = 1.6 * np.exp(-((xs - (x0 + w * 0.28)) ** 2) / 1.4) + 1.1 * np.exp(-((xs - (x0 + w * 0.56)) ** 2) / 1.6)
        ax.plot(xs, base_y + peaks * (0.7 + 0.1 * row_i), color="#1E293B", lw=0.9, zorder=6)
    ax.text(x0 + w / 2, y0 + h + 1.2, "Input Spectrum $|x_c|$\n(C × F)", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#0F172A")
    return (x0, y0, w, h)


def make_fig2_architectures():
    """Clean grayscale stacked feature-map diagrams for all 3 spectral HAR backbones."""
    fig, axes = plt.subplots(3, 1, figsize=(9.6, 7.8))

    for ax in axes:
        ax.set_xlim(0, 102)
        ax.set_ylim(0, 28)
        ax.axis("off")

    # -------------------------------------------------------------------------
    # (a) Spectral-CNN+MLP (Gil-Martín et al. [4–6])
    # -------------------------------------------------------------------------
    ax = axes[0]
    ax.text(0.5, 25.8, "(a) Spectral-CNN+MLP  (Gil-Martín et al. [4–6])", fontsize=9.8, fontweight="bold", color="#0F172A")
    inp = _draw_input_spectrum_card(ax, 1.0, 7.5, 11.0, 11.0)

    f1 = _draw_feature_stack(ax, 17.5, 10.5, 10.0, 10.0, n_cards=5, dx=0.9, dy=0.75, facecolor="#E2E8F0", edgecolor="#0F172A")
    ax.text(23.8, 21.8, "32 f.maps (1×5)", ha="center", va="bottom", fontsize=7.6)
    _draw_rf_connector(ax, inp, (f1[0] + 3.8, f1[1] + 4.3))
    ax.annotate("Conv2D + ReLU", xy=(15.8, 6.2), xytext=(15.8, 1.5), ha="center", fontsize=7.5,
                arrowprops=dict(arrowstyle="->", color="#0F172A", lw=1.0))

    p1 = _draw_feature_stack(ax, 35.5, 11.0, 6.8, 6.8, n_cards=5, dx=0.8, dy=0.65, facecolor="#CBD5E1", edgecolor="#0F172A")
    ax.text(40.2, 19.0, "Pool (1×2)", ha="center", va="bottom", fontsize=7.6)
    _draw_rf_connector(ax, f1, (p1[0] + 2.8, p1[1] + 3.2))
    ax.annotate("MaxPool + Drop(0.3)", xy=(34.0, 7.4), xytext=(34.0, 1.5), ha="center", fontsize=7.5,
                arrowprops=dict(arrowstyle="->", color="#0F172A", lw=1.0))

    f2 = _draw_feature_stack(ax, 49.5, 12.2, 5.5, 5.5, n_cards=7, dx=0.7, dy=0.55, facecolor="#E2E8F0", edgecolor="#0F172A")
    ax.text(54.8, 18.8, "32 f.maps (1×5)", ha="center", va="bottom", fontsize=7.6)
    _draw_rf_connector(ax, p1, (f2[0] + 2.3, f2[1] + 2.5))
    ax.annotate("Conv2D + ReLU", xy=(48.2, 8.2), xytext=(48.2, 1.5), ha="center", fontsize=7.5,
                arrowprops=dict(arrowstyle="->", color="#0F172A", lw=1.0))

    p2 = _draw_feature_stack(ax, 63.0, 13.0, 4.0, 4.0, n_cards=7, dx=0.55, dy=0.45, facecolor="#94A3B8", edgecolor="#0F172A")
    ax.text(67.2, 18.2, "Pool (1×2)", ha="center", va="bottom", fontsize=7.6)
    _draw_rf_connector(ax, f2, (p2[0] + 1.7, p2[1] + 1.8))
    ax.annotate("MaxPool + Flatten", xy=(62.2, 8.8), xytext=(62.2, 1.5), ha="center", fontsize=7.5,
                arrowprops=dict(arrowstyle="->", color="#0F172A", lw=1.0))

    ax.annotate("", xy=(75.2, 12.5), xytext=(71.5, 12.5), arrowprops=dict(arrowstyle="->", color="#0F172A", lw=1.2))
    _draw_fc_output(ax, 80.5, 12.5, 8.5, "MLP\n128 → 64\nReLU+Drop", 91.5)

    # -------------------------------------------------------------------------
    # (b) Spectral-ResNet (Resolution-Invariant GAP ⊕ GMP)
    # -------------------------------------------------------------------------
    ax = axes[1]
    ax.text(0.5, 25.8, "(b) Spectral-ResNet  (Adapted from [21, 22], Resolution-Invariant GAP ⊕ GMP)", fontsize=9.8, fontweight="bold", color="#0F172A")
    inp = _draw_input_spectrum_card(ax, 1.0, 7.5, 11.0, 11.0)

    r1 = _draw_feature_stack(ax, 17.5, 10.5, 9.0, 9.0, n_cards=4, dx=0.85, dy=0.7, facecolor="#E2E8F0", edgecolor="#0F172A")
    ax.text(23.2, 5.8, "Stem + Res1 (32)", ha="center", va="top", fontsize=7.5)
    _draw_rf_connector(ax, inp, (r1[0] + 3.6, r1[1] + 4.2))

    r2 = _draw_feature_stack(ax, 33.5, 11.2, 7.2, 7.2, n_cards=6, dx=0.75, dy=0.6, facecolor="#CBD5E1", edgecolor="#0F172A")
    ax.text(39.2, 5.8, "ResBlock 2 (64, s=2)", ha="center", va="top", fontsize=7.5)
    _draw_rf_connector(ax, r1, (r2[0] + 2.8, r2[1] + 3.2))
    ax.annotate("", xy=(37.2, 19.2), xytext=(22.5, 20.2),
                arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=-0.22", color="#1E293B", lw=1.25))
    ax.text(29.8, 22.8, "Skip (1×1)", ha="center", fontsize=7.3, color="#0F172A", fontweight="bold")

    r3 = _draw_feature_stack(ax, 48.5, 12.2, 5.5, 5.5, n_cards=8, dx=0.6, dy=0.5, facecolor="#94A3B8", edgecolor="#0F172A")
    ax.text(53.8, 5.8, "ResBlock 3 (128, s=2)", ha="center", va="top", fontsize=7.5)
    _draw_rf_connector(ax, r2, (r3[0] + 2.2, r3[1] + 2.5))
    ax.annotate("", xy=(51.6, 18.6), xytext=(39.5, 19.2),
                arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=-0.22", color="#1E293B", lw=1.25))
    ax.text(45.6, 21.8, "Skip (1×1)", ha="center", fontsize=7.3, color="#0F172A", fontweight="bold")

    cm = FancyBboxPatch((62.0, 8.25), 10.5, 8.5, boxstyle="round,pad=0.3,rounding_size=0.9",
                        facecolor="#F1F5F9", edgecolor="#0F172A", lw=1.1, zorder=10)
    ax.add_patch(cm)
    ax.text(67.25, 12.5, "Ch-Mix (C×1)\nGAP ⊕ GMP\n(256-D)", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#0F172A", zorder=16)
    ax.annotate("", xy=(61.6, 12.5), xytext=(58.6, 12.5), arrowprops=dict(arrowstyle="->", color="#0F172A", lw=1.2))
    ax.annotate("", xy=(75.2, 12.5), xytext=(72.8, 12.5), arrowprops=dict(arrowstyle="->", color="#0F172A", lw=1.2))
    ax.text(39.0, 1.4, "Each ResBlock: Conv(1×5) + BN + ReLU + Drop(0.2) + Conv(1×3) + BN", ha="center", fontsize=7.4, color="#334155", style="italic")

    _draw_fc_output(ax, 80.5, 12.5, 8.5, "Dense (128)\nReLU+Drop", 91.5)

    # -------------------------------------------------------------------------
    # (c) CNN-BiGRU-Attn
    # -------------------------------------------------------------------------
    ax = axes[2]
    ax.text(0.5, 25.8, "(c) CNN-BiGRU-Attn  (Adapted from [23, 24], Frequency-Axis BiGRU + Soft-Attention)", fontsize=9.8, fontweight="bold", color="#0F172A")
    inp = _draw_input_spectrum_card(ax, 1.0, 7.5, 11.0, 11.0)

    c1 = _draw_feature_stack(ax, 17.5, 10.5, 9.0, 9.0, n_cards=5, dx=0.85, dy=0.7, facecolor="#E2E8F0", edgecolor="#0F172A")
    ax.text(23.5, 20.8, "32 f.maps (1×5)", ha="center", va="bottom", fontsize=7.6)
    _draw_rf_connector(ax, inp, (c1[0] + 3.6, c1[1] + 4.2))
    ax.annotate("Conv2D + BN + Pool", xy=(16.0, 6.2), xytext=(16.0, 1.5), ha="center", fontsize=7.5,
                arrowprops=dict(arrowstyle="->", color="#0F172A", lw=1.0))

    c2 = _draw_feature_stack(ax, 34.5, 11.5, 6.6, 6.6, n_cards=7, dx=0.7, dy=0.55, facecolor="#CBD5E1", edgecolor="#0F172A")
    ax.text(40.2, 19.3, "64 Ch-Mix (C×5)", ha="center", va="bottom", fontsize=7.6)
    _draw_rf_connector(ax, c1, (c2[0] + 2.6, c2[1] + 3.0))

    gru_box = FancyBboxPatch((49.5, 8.25), 10.5, 8.5, boxstyle="round,pad=0.3,rounding_size=0.9",
                             facecolor="#F1F5F9", edgecolor="#0F172A", lw=1.1, zorder=10)
    ax.add_patch(gru_box)
    ax.text(54.75, 12.5, "BiGRU (64×2)\nFwd ⇄ Bwd\nalong Freq. F'", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#0F172A", zorder=16)
    ax.annotate("", xy=(49.1, 12.5), xytext=(45.8, 12.5), arrowprops=dict(arrowstyle="->", color="#0F172A", lw=1.2))

    att_box = FancyBboxPatch((62.5, 8.25), 10.0, 8.5, boxstyle="round,pad=0.3,rounding_size=0.9",
                             facecolor="#CBD5E1", edgecolor="#0F172A", lw=1.1, zorder=10)
    ax.add_patch(att_box)
    ax.text(67.5, 12.5, "Soft-Attention\nPooling\n(128-D ctx)", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#0F172A", zorder=16)
    ax.annotate("", xy=(62.1, 12.5), xytext=(60.3, 12.5), arrowprops=dict(arrowstyle="->", color="#0F172A", lw=1.2))
    ax.annotate("", xy=(75.2, 12.5), xytext=(72.8, 12.5), arrowprops=dict(arrowstyle="->", color="#0F172A", lw=1.2))
    ax.annotate("Harmonic Sequence Modeling", xy=(54.75, 7.6), xytext=(54.75, 1.5), ha="center", fontsize=7.5,
                arrowprops=dict(arrowstyle="->", color="#0F172A", lw=1.0))

    _draw_fc_output(ax, 80.5, 12.5, 8.5, "Dense (128)\nReLU+Drop", 91.5)

    plt.tight_layout(h_pad=0.7)
    out = os.path.join(FIG_DIR, "fig2_architectures.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[FIG] Saved {out}")


def _sig_star(p):
    if p is None:
        return ""
    if p < 0.005:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def make_fig3_main_benchmark():
    path = os.path.join(ROOT, "results", "main_7datasets_3backbones.json")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)["datasets"]

    ds_order = ["uci_har", "motionsense", "har70", "harth", "wisdm19", "usc_had", "pamap2"]
    ds_labels = [
        "UCI HAR\n(50 Hz)", "MotionSense\n(50 Hz)", "HAR70+\n(50 Hz)",
        "HARTH\n(50 Hz)", "WISDM-19\n(20 Hz)", "USC-HAD\n(100 Hz)", "PAMAP2\n(100 Hz)",
    ]
    backbones = [
        ("manuel_cnn", "(a) Spectral-CNN+MLP"),
        ("spectral_resnet", "(b) Spectral-ResNet"),
        ("spectral_cnn_bigru", "(c) CNN-BiGRU-Attn"),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(7.4, 7.8), sharex=True)
    x = np.arange(len(ds_order))
    w = 0.26

    handles, labels = None, None
    for ax, (bb_key, bb_title) in zip(axes, backbones):
        acc_fft, acc_sr, acc_lf = [], [], []
        ci_fft, ci_sr, ci_lf = [], [], []
        stars_lf = []
        for ds in ds_order:
            b = data[ds]["backbones"][bb_key]
            acc_fft.append(b["fft"]["test_acc"])
            ci_fft.append(b["fft"]["test_ci95"])
            acc_sr.append(b["best_sr_val_selected"]["test_acc"])
            ci_sr.append(b["best_sr_val_selected"]["test_ci95"])
            acc_lf.append(b["late_fusion"]["test_acc"])
            ci_lf.append(b["late_fusion"]["test_ci95"])
            stars_lf.append(_sig_star(b["late_fusion"]["p_value_vs_fft"]) if b["late_fusion"]["delta_acc_vs_fft"] > 0 else "")

        b1 = ax.bar(x - w, acc_fft, width=w, yerr=ci_fft, capsize=2, color=COLORS["fft"], edgecolor="#92400E", linewidth=0.5, label="FFT (Baseline)")
        b2 = ax.bar(x, acc_sr, width=w, yerr=ci_sr, capsize=2, color=COLORS["best_sr"], edgecolor="#075985", linewidth=0.5, label="Best-SR (Val-selected)")
        b3 = ax.bar(x + w, acc_lf, width=w, yerr=ci_lf, capsize=2, color=COLORS["late_fusion"], edgecolor="#065F46", linewidth=0.5, label="Late Fusion (FFT + Best-SR)")
        if handles is None:
            handles, labels = [b1, b2, b3], ["FFT (Baseline)", "Best-SR (Val-selected)", "Late Fusion (FFT + Best-SR)"]

        for rect, st, val, ci in zip(b3, stars_lf, acc_lf, ci_lf):
            if st:
                ax.text(rect.get_x() + rect.get_width() / 2.0, val + ci + 0.6, st, ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#065F46")

        ax.set_title(bb_title, loc="left", fontweight="bold")
        ax.set_ylabel("Test Accuracy (%)")
        ax.set_ylim(55, 105)

    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(ds_labels)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=3, frameon=True, framealpha=0.96)
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out = os.path.join(FIG_DIR, "fig3_main_7datasets_3backbones.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[FIG] Saved {out}")


def make_fig4_ablations():
    path = os.path.join(ROOT, "results", "ablations.json")
    arch = os.path.join(ROOT, "results", "archive_5fold", "ablations.json")
    with open(path if os.path.exists(path) else arch, "r", encoding="utf-8") as f:
        ab = json.load(f)
    if "hyperparams_and_timing" not in ab and os.path.exists(arch):
        with open(arch, "r", encoding="utf-8") as f:
            ab = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.5))

    ax = axes[0]
    keys = ["fft_1x", "fft_zp_4x", "irls_2x", "irls_4x", "irls_8x", "group_irls_4x"]
    xlabels = ["FFT\n1×", "ZP-FFT\n4×", "IRLS\n2×", "IRLS\n4×", "IRLS\n8×", "Grp-IRLS\n4×"]
    xpos = np.arange(len(keys))
    ds_cfg = [
        ("uci_har", "UCI HAR", "#0072B2", "o"),
        ("motionsense", "MotionSense", "#10B981", "s"),
        ("wisdm19", "WISDM-19", "#E11D48", "^"),
        ("usc_had", "USC-HAD", "#F59E0B", "D"),
    ]
    for ds_key, ds_lbl, col, mkr in ds_cfg:
        if ds_key not in ab["oversampling_K"]:
            continue
        sec = ab["oversampling_K"][ds_key]
        if "spectral_resnet" in sec:
            sec = sec["spectral_resnet"]
        vals = [sec[k]["test_acc"] for k in keys]
        deltas = [v - vals[0] for v in vals]
        ax.plot(xpos, deltas, marker=mkr, lw=1.7, ms=4.8, color=col, label=ds_lbl)
    ax.axhline(0.0, color="#64748b", ls="--", lw=0.9)
    ax.set_xticks(xpos)
    ax.set_xticklabels(xlabels, fontsize=7.6)
    ax.set_ylabel("Δ Test Accuracy vs. FFT 1× (%)")
    ax.set_title("(a) Oversampling $K$ vs. ZP-FFT")
    ax.legend(frameon=True, framealpha=0.92, fontsize=7.5)

    ax = axes[1]
    wls = [32, 64, 128, 256]
    durs = [wl / 50.0 for wl in wls]
    for ds_key, ds_lbl, col, mkr in [
        ("motionsense", "MotionSense (ΔAcc)", "#10B981", "o"),
        ("harth", "HARTH (ΔMacro-F1)", "#F97316", "^"),
    ]:
        sec = ab["window_length_N"][ds_key]
        metric = "test_acc" if ds_key == "motionsense" else "test_f1"
        gains = []
        for wl in wls:
            e = sec[f"N_{wl}"]
            best_sr = max(e["irls"][metric], e["group_irls"][metric])
            gains.append(best_sr - e["fft"][metric])
        ax.plot(durs, gains, marker=mkr, lw=1.8, color=col, label=ds_lbl)
    ax.axhline(0.0, color="#64748b", ls="--", lw=0.9)
    ax.set_xticks(durs)
    ax.set_xticklabels([f"{d:.2f}s\n({w})" for d, w in zip(durs, wls)], fontsize=7.6)
    ax.set_xlabel("Window Duration $T$ (Samples $N$)")
    ax.set_ylabel("Super-Resolution Gain over FFT (%)")
    ax.set_title("(b) Window Duration and Rayleigh Limit")
    ax.legend(frameon=True, framealpha=0.92, fontsize=7.8)

    ax = axes[2]
    fs_list = ["fs_50.0Hz", "fs_25.0Hz", "fs_12.5Hz"]
    fs_lbls = ["50 Hz\n(N=128)", "25 Hz\n(N=64)", "12.5 Hz\n(N=32)"]
    xpos_fs = np.arange(len(fs_list))

    def _get_fs(ds_k):
        s_ds = ab["low_sampling_rate"][ds_k]
        ffts, srs = [], []
        for k in fs_list:
            e = s_ds[k]["spectral_resnet"] if "spectral_resnet" in s_ds[k] else s_ds[k]
            ffts.append(e["fft"]["test_acc"])
            srs.append(max(e[m]["test_acc"] for m in ("iaa", "irls", "group_irls")))
        return ffts, srs

    fft_u, sr_u = _get_fs("uci_har")
    fft_m, sr_m = _get_fs("motionsense")
    ax.plot(xpos_fs, fft_u, "o--", color="#F59E0B", lw=1.4, label="UCI HAR (FFT)")
    ax.plot(xpos_fs, sr_u, "o-", color="#0072B2", lw=1.9, label="UCI HAR (Best-SR)")
    ax.plot(xpos_fs, fft_m, "s--", color="#FB923C", lw=1.4, label="MotionSense (FFT)")
    ax.plot(xpos_fs, sr_m, "s-", color="#10B981", lw=1.9, label="MotionSense (Best-SR)")
    ax.set_xticks(xpos_fs)
    ax.set_xticklabels(fs_lbls, fontsize=8)
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("(c) Low Sampling Rate Robustness")
    ax.legend(frameon=True, framealpha=0.92, fontsize=7.4)

    plt.tight_layout()
    out = os.path.join(FIG_DIR, "fig4_ablations.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[FIG] Saved {out}")


def make_fig5_packet_drop():
    """Clear 2-panel Packet Drop figure: (a) Accuracy with shaded 95% CI, (b) ΔAcc Gain bars vs Interp+FFT."""
    path = os.path.join(ROOT, "results", "packet_drop.json")
    arch = os.path.join(ROOT, "results", "archive_5fold", "packet_drop.json")
    with open(path if os.path.exists(path) else arch, "r", encoding="utf-8") as f:
        pd = json.load(f)["drop_rates"]

    rates = np.array([0, 10, 20, 30, 40], dtype=float)
    keys = [f"drop_{int(r)}pct" for r in rates]

    fft_acc = np.array([pd[k]["interp_fft"]["test_acc"] for k in keys])
    fft_ci = np.array([pd[k]["interp_fft"]["test_ci95"] for k in keys])
    irls_acc = np.array([pd[k]["irregular_irls"]["test_acc"] for k in keys])
    irls_ci = np.array([pd[k]["irregular_irls"]["test_ci95"] for k in keys])
    gir_acc = np.array([pd[k]["irregular_group_irls"]["test_acc"] for k in keys])
    gir_ci = np.array([pd[k]["irregular_group_irls"]["test_ci95"] for k in keys])

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.6), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # (a) Accuracy trends with dodged error bars + clean shaded bands
    ax = axes[0]
    ax.fill_between(rates, fft_acc - fft_ci, fft_acc + fft_ci, color=COLORS["fft"], alpha=0.14)
    ax.fill_between(rates, irls_acc - irls_ci, irls_acc + irls_ci, color="#0072B2", alpha=0.14)
    ax.errorbar(rates - 0.7, fft_acc, yerr=fft_ci, fmt="o--", capsize=3, lw=1.6, ms=5.5, color=COLORS["fft"], label="Interp + FFT")
    ax.errorbar(rates, irls_acc, yerr=irls_ci, fmt="s-", capsize=3, lw=1.9, ms=5.5, color="#0072B2", label="Irregular IRLS ($4\\times$)")
    ax.errorbar(rates + 0.7, gir_acc, yerr=gir_ci, fmt="^:", capsize=3, lw=1.6, ms=5.5, color=COLORS["group_irls"], label="Irregular Group-IRLS ($4\\times$)")
    ax.set_xlabel("Random Wireless Packet Drop Rate (%)")
    ax.set_ylabel("UCI HAR Test Accuracy (%)")
    ax.set_title("(a) Test Accuracy (± 95% CI Shaded Bands)", loc="left")
    ax.set_xticks(rates)
    ax.set_ylim(min(fft_acc.min(), gir_acc.min()) - 1.3, max(irls_acc.max(), gir_acc.max()) + 1.1)
    ax.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=8.0)

    # (b) Direct gain bar chart (Best Irregular IRLS vs Interp+FFT)
    ax2 = axes[1]
    best_ir = np.maximum(irls_acc, gir_acc)
    gains = best_ir - fft_acc
    bars = ax2.bar(rates, gains, width=5.2, color="#10B981", edgecolor="#065F46", lw=0.8)
    ax2.axhline(0.0, color="#334155", lw=0.9)
    for rect, g in zip(bars, gains):
        ax2.text(rect.get_x() + rect.get_width() / 2.0, g + 0.03, f"{g:+.2f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#065F46")
    ax2.set_xlabel("Random Wireless Packet Drop Rate (%)")
    ax2.set_ylabel("Δ Accuracy vs. Interp + FFT (%)")
    ax2.set_title("(b) Consistent Gain Without Interpolation", loc="left")
    ax2.set_xticks(rates)
    ax2.set_ylim(0.0, max(gains.max() + 0.22, 0.9))

    plt.tight_layout()
    out = os.path.join(FIG_DIR, "fig5_packet_drop.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[FIG] Saved {out}")


if __name__ == "__main__":
    make_fig1_spectral_comparison()
    make_fig2_architectures()
    make_fig3_main_benchmark()
    make_fig4_ablations()
    make_fig5_packet_drop()
    print("[DONE] All 5 publication figures generated.")
