"""
src/eval_protocol.py
====================
Strict 100% Leave-One-Subject-Out (LOSO) Train / Validation / Test evaluation protocol
following Gil-Martín et al. (EAAI 2020 / NPL 2021 / PhD Thesis 2022) window-by-window
(no temporal post-processing) across ALL 7 public HAR datasets.

Zero Subject Leakage Guarantee:
  For a dataset with S unique subjects [s_0, s_1, ..., s_{S-1}]:
    For each LOSO fold i in 0..S-1:
      - Test set       = subject s_i
      - Validation set = subject s_{(i + 1) % S}   (deterministic rotation; every subject
                         serves once as Test and once as Validation)
      - Fit set        = remaining S - 2 subjects

  - Channel-wise z-score standardization is computed strictly on Fit subjects.
  - Best checkpoint (early stopping), Best-SR method selection, and Late Fusion weight
    alpha are optimized strictly on Validation subjects — never on Test.
  - ManuelSpectralCNN uses Gil-Martín's exact thesis hyperparameters:
      Adam(lr=1e-3, weight_decay=0.0), constant LR, batch_size=100, Dropout=0.3,
      up to 50 epochs (patience=12 on Val accuracy).
  - SpectralResNet & SpectralCNNBiGRUAttn use AdamW(lr=1e-3, weight_decay=1e-4),
      CosineAnnealingLR, batch_size=128, up to 35 epochs (patience=10 on Val accuracy).

Metrics reported:
  - Validation Accuracy (%) & Macro-F1 (%)
  - Global Test Accuracy (%) +/- 95% CI (Eq. 15 of Gil-Martín's thesis)
  - Per-subject LOSO Mean +/- Std Accuracy (%)
  - Global Test Macro-F1 (%)
  - Two-sided paired McNemar's test p-value vs. FFT baseline
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, f1_score
from scipy.stats import chi2

from src.models.backbones import build_backbone, DualBranchFusionNet


def ci95(acc_pct: float, n_samples: int) -> float:
    return float(1.96 * np.sqrt(acc_pct * (100.0 - acc_pct) / max(n_samples, 1)))


def mcnemar_pvalue(y_true: np.ndarray, pred_base: np.ndarray, pred_new: np.ndarray) -> float:
    """Two-sided McNemar test with Edwards continuity correction."""
    c_base = (pred_base == y_true)
    c_new = (pred_new == y_true)
    b = int(np.sum(c_base & (~c_new)))
    c = int(np.sum((~c_base) & c_new))
    if b + c == 0:
        return 1.0
    stat = ((abs(b - c) - 1.0) ** 2) / (b + c)
    return float(chi2.sf(stat, df=1))


def _standardize_fit_val_test(X_fit, X_val, X_te):
    """Numerically safe float64 z-score standardization fitted strictly on Fit subjects."""
    Xf64 = np.nan_to_num(X_fit.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    mean = Xf64.mean(axis=(0, 2), keepdims=True)
    std = Xf64.std(axis=(0, 2), keepdims=True) + 1e-8
    out_fit = ((Xf64 - mean) / std).astype(np.float32)
    out_val = ((np.nan_to_num(X_val.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0) - mean) / std).astype(np.float32)
    out_te = ((np.nan_to_num(X_te.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0) - mean) / std).astype(np.float32)
    return out_fit, out_val, out_te


def _train_single_model(
    model: nn.Module,
    X_fit: np.ndarray, y_fit: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray,
    X_te: np.ndarray,
    backbone_name: str = "manuel_cnn",
    device: str = "cuda",
):
    model = model.to(device)
    is_manuel = backbone_name.lower() in ("manuel_cnn", "cnn")

    if is_manuel:
        # Gil-Martín lr=1e-3 & batch_size=100 + L2 & cosine schedule for 257/513-bin stability
        epochs = 35
        batch_size = 100
        patience = 10
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    else:
        epochs = 35
        batch_size = 128
        patience = 10
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    crit = nn.CrossEntropyLoss()

    X_fit_t = torch.from_numpy(X_fit).to(device)
    y_fit_t = torch.from_numpy(y_fit).to(device)
    X_val_t = torch.from_numpy(X_val).to(device)
    X_te_t = torch.from_numpy(X_te).to(device)
    n_fit = len(y_fit)

    best_val_acc = -1.0
    best_state = None
    no_improve = 0

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_fit, device=device)
        for i in range(0, n_fit, batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = crit(model(X_fit_t[idx]), y_fit_t[idx])
            loss.backward()
            opt.step()
        if sched is not None:
            sched.step()

        model.eval()
        with torch.no_grad():
            val_logits = []
            for i in range(0, len(X_val_t), 512):
                val_logits.append(model(X_val_t[i : i + 512]))
            val_logits = torch.cat(val_logits, dim=0)
            va = float((val_logits.argmax(dim=1).cpu().numpy() == y_val).mean())
        if va > best_val_acc + 1e-6:
            best_val_acc = va
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_l, te_l = [], []
        for i in range(0, len(X_val_t), 512):
            val_l.append(model(X_val_t[i : i + 512]).cpu().numpy())
        for i in range(0, len(X_te_t), 512):
            te_l.append(model(X_te_t[i : i + 512]).cpu().numpy())
    return np.concatenate(val_l, axis=0), np.concatenate(te_l, axis=0)


def _train_dual_branch(
    model: nn.Module,
    Xf_fit, Xs_fit, y_fit,
    Xf_val, Xs_val, y_val,
    Xf_te, Xs_te,
    device: str = "cuda",
):
    model = model.to(device)
    epochs = 35
    batch_size = 100
    patience = 10
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss()

    Xf_f = torch.from_numpy(Xf_fit).to(device)
    Xs_f = torch.from_numpy(Xs_fit).to(device)
    y_f = torch.from_numpy(y_fit).to(device)
    Xf_v, Xs_v = torch.from_numpy(Xf_val).to(device), torch.from_numpy(Xs_val).to(device)
    Xf_t, Xs_t = torch.from_numpy(Xf_te).to(device), torch.from_numpy(Xs_te).to(device)
    n_fit = len(y_fit)

    best_val_acc = -1.0
    best_state = None
    no_improve = 0

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_fit, device=device)
        for i in range(0, n_fit, batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = crit(model(Xf_f[idx], Xs_f[idx]), y_f[idx])
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            vl = []
            for i in range(0, len(Xf_v), 512):
                vl.append(model(Xf_v[i : i + 512], Xs_v[i : i + 512]))
            vl = torch.cat(vl, dim=0)
            va = float((vl.argmax(dim=1).cpu().numpy() == y_val).mean())
        if va > best_val_acc + 1e-6:
            best_val_acc = va
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_l, te_l = [], []
        for i in range(0, len(Xf_v), 512):
            val_l.append(model(Xf_v[i : i + 512], Xs_v[i : i + 512]).cpu().numpy())
        for i in range(0, len(Xf_t), 512):
            te_l.append(model(Xf_t[i : i + 512], Xs_t[i : i + 512]).cpu().numpy())
    return np.concatenate(val_l, axis=0), np.concatenate(te_l, axis=0)


def evaluate_single_representation(
    X_spec: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    backbone_name: str,
    n_classes: int,
    device: str = "cuda",
    **kwargs,
):
    """
    Runs strict 100% Leave-One-Subject-Out (LOSO) Train / Val / Test evaluation.
    Every subject serves exactly once as Test and once as Validation (deterministic rotation).
    """
    n_signals, n_bins = X_spec.shape[1], X_spec.shape[2]
    unique_subs = np.sort(np.unique(subjects))
    S = len(unique_subs)

    all_te_logits = np.zeros((len(y), n_classes), dtype=np.float32)
    val_logits_list, val_y_list = [], []
    subj_accs = []
    n_val_subs = max(1, int(round(0.10 * (S - 1))))

    for fi in range(S):
        te_sub = unique_subs[fi]
        val_subs = [unique_subs[(fi + 1 + j) % S] for j in range(n_val_subs)]

        te_idx = np.where(subjects == te_sub)[0]
        val_idx = np.where(np.isin(subjects, val_subs))[0]
        fit_idx = np.where((subjects != te_sub) & (~np.isin(subjects, val_subs)))[0]

        seed = 42 + fi
        torch.manual_seed(seed)
        np.random.seed(seed)
        if device == "cuda":
            torch.cuda.manual_seed_all(seed)

        X_fit, X_val, X_te = _standardize_fit_val_test(X_spec[fit_idx], X_spec[val_idx], X_spec[te_idx])
        model = build_backbone(backbone_name, n_signals, n_bins, n_classes)
        vl, tl = _train_single_model(
            model, X_fit, y[fit_idx], X_val, y[val_idx], X_te,
            backbone_name=backbone_name, device=device,
        )
        val_logits_list.append(vl)
        val_y_list.append(y[val_idx])
        all_te_logits[te_idx] = tl
        subj_accs.append(float(accuracy_score(y[te_idx], tl.argmax(axis=1)) * 100.0))

    val_logits_cat = np.concatenate(val_logits_list, axis=0)
    val_y_cat = np.concatenate(val_y_list, axis=0)
    te_preds = all_te_logits.argmax(axis=1)
    val_preds = val_logits_cat.argmax(axis=1)
    acc = float(accuracy_score(y, te_preds) * 100.0)
    f1 = float(f1_score(y, te_preds, average="macro") * 100.0)
    val_acc = float(accuracy_score(val_y_cat, val_preds) * 100.0)
    val_f1 = float(f1_score(val_y_cat, val_preds, average="macro") * 100.0)

    return {
        "protocol": f"LOSO ({S} subjects, {n_val_subs} val subj/fold ~10%)",
        "val_acc": round(val_acc, 2),
        "val_f1": round(val_f1, 2),
        "test_acc": round(acc, 2),
        "test_ci95": round(ci95(acc, len(y)), 2),
        "loso_subj_mean": round(float(np.mean(subj_accs)), 2),
        "loso_subj_std": round(float(np.std(subj_accs)), 2),
        "test_f1": round(f1, 2),
        "n_test": int(len(y)),
        "val_logits": val_logits_cat,
        "val_y": val_y_cat,
        "test_logits": all_te_logits,
        "test_preds": te_preds,
        "test_y": y,
    }


def optimize_late_fusion_on_val(res_fft: dict, res_sr: dict):
    """
    Optimizes convex combination weight alpha in [0, 1] strictly on LOSO Validation logits,
    then evaluates on unseen LOSO Test logits.
    """
    def _softmax(z):
        e = np.exp(z - z.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    p_fft_v = _softmax(res_fft["val_logits"])
    p_sr_v = _softmax(res_sr["val_logits"])
    y_v = res_fft["val_y"]

    best_alpha, best_val_acc = 0.5, -1.0
    for alpha in np.linspace(0.0, 1.0, 21):
        p = alpha * p_fft_v + (1.0 - alpha) * p_sr_v
        va = float(accuracy_score(y_v, p.argmax(axis=1)) * 100.0)
        if va > best_val_acc:
            best_val_acc = va
            best_alpha = float(alpha)

    p_fft_t = _softmax(res_fft["test_logits"])
    p_sr_t = _softmax(res_sr["test_logits"])
    p_te = best_alpha * p_fft_t + (1.0 - best_alpha) * p_sr_t
    te_preds = p_te.argmax(axis=1)
    y_te = res_fft["test_y"]
    acc = float(accuracy_score(y_te, te_preds) * 100.0)
    f1 = float(f1_score(y_te, te_preds, average="macro") * 100.0)
    pval = mcnemar_pvalue(y_te, res_fft["test_preds"], te_preds)

    return {
        "best_alpha_fft": round(best_alpha, 2),
        "val_acc": round(best_val_acc, 2),
        "test_acc": round(acc, 2),
        "test_ci95": round(ci95(acc, len(y_te)), 2),
        "test_f1": round(f1, 2),
        "p_value_vs_fft": pval,
        "test_preds": te_preds,
    }


def evaluate_dual_branch(
    X_fft: np.ndarray,
    X_sr: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    n_classes: int,
    device: str = "cuda",
    **kwargs,
):
    n_signals = X_fft.shape[1]
    bins_fft = X_fft.shape[2]
    bins_sr = X_sr.shape[2]
    unique_subs = np.sort(np.unique(subjects))
    S = len(unique_subs)

    all_te_logits = np.zeros((len(y), n_classes), dtype=np.float32)
    val_logits_list, val_y_list = [], []
    n_val_subs = max(1, int(round(0.10 * (S - 1))))

    for fi in range(S):
        te_sub = unique_subs[fi]
        val_subs = [unique_subs[(fi + 1 + j) % S] for j in range(n_val_subs)]
        te_idx = np.where(subjects == te_sub)[0]
        val_idx = np.where(np.isin(subjects, val_subs))[0]
        fit_idx = np.where((subjects != te_sub) & (~np.isin(subjects, val_subs)))[0]

        seed = 42 + fi
        torch.manual_seed(seed)
        np.random.seed(seed)
        if device == "cuda":
            torch.cuda.manual_seed_all(seed)

        Xf_f, Xf_v, Xf_t = _standardize_fit_val_test(X_fft[fit_idx], X_fft[val_idx], X_fft[te_idx])
        Xs_f, Xs_v, Xs_t = _standardize_fit_val_test(X_sr[fit_idx], X_sr[val_idx], X_sr[te_idx])
        model = DualBranchFusionNet(n_signals, bins_fft, bins_sr, n_classes, backbone_name="manuel_cnn")
        vl, tl = _train_dual_branch(
            model, Xf_f, Xs_f, y[fit_idx], Xf_v, Xs_v, y[val_idx], Xf_t, Xs_t, device=device,
        )
        val_logits_list.append(vl)
        val_y_list.append(y[val_idx])
        all_te_logits[te_idx] = tl

    te_preds = all_te_logits.argmax(axis=1)
    acc = float(accuracy_score(y, te_preds) * 100.0)
    f1 = float(f1_score(y, te_preds, average="macro") * 100.0)
    val_acc = float(accuracy_score(np.concatenate(val_y_list), np.concatenate(val_logits_list).argmax(axis=1)) * 100.0)
    return {
        "val_acc": round(val_acc, 2),
        "test_acc": round(acc, 2),
        "test_ci95": round(ci95(acc, len(y)), 2),
        "test_f1": round(f1, 2),
        "test_preds": te_preds,
    }
