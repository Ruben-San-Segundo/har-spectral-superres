"""
src/datasets/loaders.py
=======================
Unified loaders for the 7 public HAR datasets used in the benchmark:
  1. UCI HAR     (30 subj, 50 Hz,  9 ch,  6 classes) — local reference
  2. MotionSense (24 subj, 50 Hz,  9 ch,  6 classes) — local reference
  3. HAR70+      (18 subj, 50 Hz,  6 ch,  7 classes) — local reference
  4. HARTH       (22 subj, 50 Hz,  6 ch, 12 classes) — local reference
  5. WISDM-19    (51 subj, 20 Hz,  6 ch, 18 classes) — local reference
  6. USC-HAD     (14 subj, 100->50 Hz, 6 ch, 12 classes) — data/usc_had
  7. PAMAP2      ( 9 subj, 100->50 Hz, 18 ch, 12 classes) — data/pamap2

All loaders return windows of shape (N_windows, C_channels, N_samples) in float32,
integer labels y in [0, n_classes-1], and integer subject IDs for strict Subject-Wise
Train / Validation / Test splitting.
"""

import glob
import os
import numpy as np
import scipy.io as sio

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOCAL_EXTRA_DIR = os.path.join(ROOT, "data")


def _resolve_tranf_data_dir() -> str:
    env_dir = os.environ.get("HAR_DATA_DIR")
    if env_dir and os.path.isdir(env_dir):
        return env_dir
    for candidate in (
        r"C:\EXP\26_TRANF\data\har",
        r"C:\EXP\26_TRANF\HAR\data",
        os.path.join(ROOT, "data"),
    ):
        if os.path.isdir(candidate):
            return candidate
    return r"C:\EXP\26_TRANF\data\har"


TRANF_DATA_DIR = _resolve_tranf_data_dir()


def _interp_nans_2d(arr: np.ndarray) -> np.ndarray:
    """Linearly interpolates NaNs along axis 0 for each column."""
    out = arr.copy()
    T, C = out.shape
    t = np.arange(T)
    for c in range(C):
        mask = np.isnan(out[:, c])
        if mask.all():
            out[:, c] = 0.0
        elif mask.any():
            out[mask, c] = np.interp(t[mask], t[~mask], out[~mask, c])
    return out


def segment_continuous(
    data_2d: np.ndarray,
    labels_1d: np.ndarray,
    subj_id: int,
    win_len: int = 128,
    step: int = 128,
    max_wins: int = 350,
    ignore_label: int | None = None,
):
    N = len(labels_1d)
    W_list, y_list = [], []
    for ini in range(0, N - win_len + 1, step):
        lbl_slice = labels_1d[ini : ini + win_len]
        first = int(lbl_slice[0])
        if ignore_label is not None and first == ignore_label:
            continue
        if lbl_slice[-1] == first and np.all(lbl_slice == first):
            W_list.append(data_2d[ini : ini + win_len])
            y_list.append(first)
    if not W_list:
        return (
            np.empty((0, win_len, data_2d.shape[1]), dtype=np.float32),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
        )
    W_arr = np.asarray(W_list, dtype=np.float32)
    y_arr = np.asarray(y_list, dtype=np.int64)
    if max_wins is not None and len(W_arr) > max_wins:
        idx = np.linspace(0, len(W_arr) - 1, max_wins).astype(int)
        W_arr = W_arr[idx]
        y_arr = y_arr[idx]
    s_arr = np.full(len(W_arr), subj_id, dtype=np.int64)
    return W_arr, y_arr, s_arr


def load_uci_har(downsample: int = 1):
    """
    Loads UCI HAR official train/test inertial signals (9 ch, 50 Hz, 128 samples).
    Returns dict with official train/test arrays AND concatenated (X, y, subjects).
    """
    uci_dir = os.path.join(TRANF_DATA_DIR, "uci_har", "UCI HAR Dataset")
    signals = [
        "body_acc_x", "body_acc_y", "body_acc_z",
        "body_gyro_x", "body_gyro_y", "body_gyro_z",
        "total_acc_x", "total_acc_y", "total_acc_z",
    ]

    def _split(sp):
        base = os.path.join(uci_dir, sp)
        sig_dir = os.path.join(base, "Inertial Signals")
        chans = [np.loadtxt(os.path.join(sig_dir, f"{s}_{sp}.txt"), dtype=np.float32) for s in signals]
        X = np.stack(chans, axis=1)  # (W, 9, 128)
        if downsample > 1:
            X = X[:, :, ::downsample].copy()
        y = np.loadtxt(os.path.join(base, f"y_{sp}.txt"), dtype=np.int64) - 1
        subj = np.loadtxt(os.path.join(base, f"subject_{sp}.txt"), dtype=np.int64)
        return X, y, subj

    X_tr, y_tr, s_tr = _split("train")
    X_te, y_te, s_te = _split("test")
    return {
        "name": "UCI HAR",
        "fs": 50.0 / downsample,
        "official_split": True,
        "X_train": X_tr, "y_train": y_tr, "s_train": s_tr,
        "X_test": X_te, "y_test": y_te, "s_test": s_te,
        "X": np.concatenate([X_tr, X_te], axis=0),
        "y": np.concatenate([y_tr, y_te], axis=0),
        "subjects": np.concatenate([s_tr, s_te], axis=0),
        "n_classes": 6,
        "class_names": ["WALKING", "UPSTAIRS", "DOWNSTAIRS", "SITTING", "STANDING", "LAYING"],
    }


def load_motionsense(win_len: int = 128, step: int | None = None, downsample: int = 1, max_wins_per_trial: int | None = None):
    base = os.path.join(TRANF_DATA_DIR, "motionsense", "motion-sense-master", "data", "A_DeviceMotion_data")
    act_map = {"dws": 0, "ups": 1, "wlk": 2, "jog": 3, "std": 4, "sit": 5}
    folders = sorted([d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))])
    if step is None:
        step = max(1, win_len // 2)  # 50% overlap (Gil-Martín protocol)
    W_all, y_all, s_all = [], [], []
    for fld in folders:
        act_prefix = fld.split("_")[0]
        if act_prefix not in act_map:
            continue
        act_id = act_map[act_prefix]
        for sub_id in range(1, 25):
            fpath = os.path.join(base, fld, f"sub_{sub_id}.csv")
            if not os.path.exists(fpath):
                continue
            raw = np.genfromtxt(fpath, delimiter=",", skip_header=1, usecols=(4, 5, 6, 7, 8, 9, 10, 11, 12))
            raw = raw[~np.isnan(raw).any(axis=1)]
            ordered = raw[:, [6, 7, 8, 3, 4, 5, 0, 1, 2]]
            if downsample > 1:
                ordered = ordered[::downsample]
            lbls = np.full(len(ordered), act_id, dtype=np.int64)
            W_s, y_s, s_s = segment_continuous(
                ordered, lbls, sub_id, win_len=win_len, step=step, max_wins=max_wins_per_trial
            )
            if len(W_s) > 0:
                W_all.append(W_s); y_all.append(y_s); s_all.append(s_s)
    W = np.concatenate(W_all).transpose(0, 2, 1)
    y = np.concatenate(y_all)
    s = np.concatenate(s_all)
    return {
        "name": "MotionSense",
        "fs": 50.0 / downsample,
        "official_split": False,
        "X": W, "y": y, "subjects": s,
        "n_classes": int(len(np.unique(y))),
    }


def load_har70(win_len: int = 128, step: int | None = None, downsample: int = 1, max_wins_per_subj: int = 800):
    if step is None:
        step = max(1, win_len // 2)  # 50% overlap
    csv_files = sorted(glob.glob(os.path.join(TRANF_DATA_DIR, "har70", "**", "*.csv"), recursive=True))
    W_all, y_all, s_all = [], [], []
    for idx_s, fpath in enumerate(csv_files):
        raw = np.genfromtxt(fpath, delimiter=",", skip_header=1, usecols=(1, 2, 3, 4, 5, 6, 7))
        raw = raw[~np.isnan(raw).any(axis=1)]
        if downsample > 1:
            raw = raw[::downsample]
        W_s, y_s, s_s = segment_continuous(
            raw[:, :6], raw[:, 6].astype(int), idx_s + 1, win_len=win_len, step=step, max_wins=max_wins_per_subj
        )
        if len(W_s) > 0:
            W_all.append(W_s); y_all.append(y_s); s_all.append(s_s)
    W = np.concatenate(W_all).transpose(0, 2, 1)
    y = np.concatenate(y_all)
    _, y = np.unique(y, return_inverse=True)
    return {
        "name": "HAR70+",
        "fs": 50.0 / downsample,
        "official_split": False,
        "X": W, "y": y.astype(np.int64), "subjects": np.concatenate(s_all),
        "n_classes": int(len(np.unique(y))),
    }


def load_harth(win_len: int = 128, step: int | None = None, downsample: int = 1, max_wins_per_subj: int = 700):
    if step is None:
        step = max(1, win_len // 2)  # 50% overlap
    csv_files = sorted(glob.glob(os.path.join(TRANF_DATA_DIR, "harth", "**", "S*.csv"), recursive=True))
    W_all, y_all, s_all = [], [], []
    for idx_s, fpath in enumerate(csv_files):
        lines = []
        with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
            header = f.readline().strip().split(",")
            lbl_col = header.index("label") if "label" in header else 7
            for line in f:
                parts = line.strip().split(",")
                if len(parts) > lbl_col:
                    try:
                        vals = [float(parts[c]) for c in range(1, 7)] + [float(parts[lbl_col])]
                        lines.append(vals)
                    except Exception:
                        continue
        if not lines:
            continue
        raw = np.asarray(lines, dtype=np.float32)
        if downsample > 1:
            raw = raw[::downsample]
        W_s, y_s, s_s = segment_continuous(
            raw[:, :6], raw[:, 6].astype(int), idx_s + 1, win_len=win_len, step=step, max_wins=max_wins_per_subj
        )
        if len(W_s) > 0:
            W_all.append(W_s); y_all.append(y_s); s_all.append(s_s)
    W = np.concatenate(W_all).transpose(0, 2, 1)
    y = np.concatenate(y_all)
    _, y = np.unique(y, return_inverse=True)
    return {
        "name": "HARTH",
        "fs": 50.0 / downsample,
        "official_split": False,
        "X": W, "y": y.astype(np.int64), "subjects": np.concatenate(s_all),
        "n_classes": int(len(np.unique(y))),
    }


def load_wisdm19(win_len: int = 100, step: int | None = None, downsample: int = 1, max_wins_per_act: int = 12):
    if step is None:
        step = max(1, win_len // 2)  # 50% overlap
    acc_dir = os.path.join(TRANF_DATA_DIR, "wisdm19", "wisdm-dataset", "raw", "watch", "accel")
    gyro_dir = os.path.join(TRANF_DATA_DIR, "wisdm19", "wisdm-dataset", "raw", "watch", "gyro")
    acc_files = sorted(glob.glob(os.path.join(acc_dir, "data_*_accel_watch.txt")))

    def _parse(path):
        by_act = {}
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip().rstrip(";")
                parts = line.split(",")
                if len(parts) == 6:
                    try:
                        by_act.setdefault(parts[1], []).append([float(parts[3]), float(parts[4]), float(parts[5])])
                    except Exception:
                        continue
        return by_act

    W_all, y_all, s_all = [], [], []
    for af in acc_files:
        subj_id = int(os.path.basename(af).split("_")[1])
        gf = os.path.join(gyro_dir, f"data_{subj_id}_gyro_watch.txt")
        if not os.path.exists(gf):
            continue
        acc_acts = _parse(af)
        gyro_acts = _parse(gf)
        for act in sorted(acc_acts.keys()):
            if act not in gyro_acts:
                continue
            a_arr = np.asarray(acc_acts[act], dtype=np.float32)
            g_arr = np.asarray(gyro_acts[act], dtype=np.float32)
            L = min(len(a_arr), len(g_arr))
            comb = np.hstack([a_arr[:L], g_arr[:L]])
            if downsample > 1:
                comb = comb[::downsample]
            if len(comb) < win_len:
                continue
            act_num = ord(act[0]) - ord("A")
            count = 0
            for ini in range(0, len(comb) - win_len + 1, step):
                W_all.append(comb[ini : ini + win_len])
                y_all.append(act_num)
                s_all.append(subj_id)
                count += 1
                if max_wins_per_act is not None and count >= max_wins_per_act:
                    break

    W = np.asarray(W_all, dtype=np.float32).transpose(0, 2, 1)
    y = np.asarray(y_all, dtype=np.int64)
    _, y = np.unique(y, return_inverse=True)
    return {
        "name": "WISDM-19",
        "fs": 20.0 / downsample,
        "official_split": False,
        "X": W, "y": y.astype(np.int64), "subjects": np.asarray(s_all, dtype=np.int64),
        "n_classes": int(len(np.unique(y))),
    }


def load_usc_had(win_len: int = 256, step: int | None = None, downsample: int = 1, max_wins_per_trial: int | None = None):
    """
    Loads USC-HAD (14 subjects, 12 activities, 6 channels: 3D acc + 3D gyro).
    Native fs = 100 Hz; default win_len=256 (2.56 s), step=128 (50% overlap) — Gil-Martín thesis protocol.
    """
    if step is None:
        step = max(1, win_len // 2)
    base = os.path.join(LOCAL_EXTRA_DIR, "usc_had", "USC-HAD")
    W_all, y_all, s_all = [], [], []
    for sub_id in range(1, 15):
        sub_dir = os.path.join(base, f"Subject{sub_id}")
        if not os.path.isdir(sub_dir):
            continue
        mat_files = sorted(glob.glob(os.path.join(sub_dir, "*.mat")))
        for mf in mat_files:
            m = sio.loadmat(mf)
            sig = np.asarray(m["sensor_readings"], dtype=np.float32)  # (T, 6)
            if sig.ndim != 2 or sig.shape[1] < 6:
                continue
            sig = _interp_nans_2d(sig[:, :6])
            if downsample > 1:
                sig = sig[::downsample]
            if "activity_number" in m:
                act_id = int(str(m["activity_number"][0]).strip()) - 1
            else:
                fname = os.path.basename(mf).lower()
                act_id = int(fname.split("t")[0].lstrip("a")) - 1  # a12t3.mat -> 11
            lbls = np.full(len(sig), act_id, dtype=np.int64)
            W_s, y_s, s_s = segment_continuous(
                sig, lbls, sub_id, win_len=win_len, step=step, max_wins=max_wins_per_trial
            )
            if len(W_s) > 0:
                W_all.append(W_s); y_all.append(y_s); s_all.append(s_s)
    W = np.concatenate(W_all).transpose(0, 2, 1)
    y = np.concatenate(y_all)
    _, y = np.unique(y, return_inverse=True)
    return {
        "name": "USC-HAD",
        "fs": 100.0 / downsample,
        "official_split": False,
        "X": W, "y": y.astype(np.int64), "subjects": np.concatenate(s_all),
        "n_classes": int(len(np.unique(y))),
    }


def load_pamap2(win_len: int = 256, step: int | None = None, downsample: int = 1, max_wins_per_subj: int | None = None):
    """
    Loads PAMAP2 Protocol (9 subjects, 12 activities, 18 channels = 3 IMUs x [3D acc16g + 3D gyro]).
    Native fs = 100 Hz; default win_len=256 (2.56 s), step=128 (50% overlap) — Gil-Martín thesis protocol.
    """
    if step is None:
        step = max(1, win_len // 2)
    proto_dir = os.path.join(LOCAL_EXTRA_DIR, "pamap2", "PAMAP2_Dataset", "Protocol")
    dat_files = sorted(glob.glob(os.path.join(proto_dir, "subject*.dat")))
    imu_cols = [4, 5, 6, 10, 11, 12, 21, 22, 23, 27, 28, 29, 38, 39, 40, 44, 45, 46]
    valid_acts = {1, 2, 3, 4, 5, 6, 7, 12, 13, 16, 17, 24}
    W_all, y_all, s_all = [], [], []
    for fpath in dat_files:
        fname = os.path.basename(fpath)
        sub_id = int("".join(ch for ch in fname if ch.isdigit()))
        raw = np.loadtxt(fpath, dtype=np.float32)
        labels = raw[:, 1].astype(np.int64)
        sigs = _interp_nans_2d(raw[:, imu_cols])
        # Mark non-protocol / transient activities as 0 to ignore
        mask_invalid = ~np.isin(labels, list(valid_acts))
        labels[mask_invalid] = 0
        if downsample > 1:
            sigs = sigs[::downsample]
            labels = labels[::downsample]
        W_s, y_s, s_s = segment_continuous(
            sigs, labels, sub_id, win_len=win_len, step=step, max_wins=max_wins_per_subj, ignore_label=0
        )
        if len(W_s) > 0:
            W_all.append(W_s); y_all.append(y_s); s_all.append(s_s)
    W = np.concatenate(W_all).transpose(0, 2, 1)
    y = np.concatenate(y_all)
    _, y = np.unique(y, return_inverse=True)
    return {
        "name": "PAMAP2",
        "fs": 100.0 / downsample,
        "official_split": False,
        "X": W, "y": y.astype(np.int64), "subjects": np.concatenate(s_all),
        "n_classes": int(len(np.unique(y))),
    }


DATASET_REGISTRY = {
    "uci_har": load_uci_har,
    "motionsense": load_motionsense,
    "har70": load_har70,
    "harth": load_harth,
    "wisdm19": load_wisdm19,
    "usc_had": load_usc_had,
    "pamap2": load_pamap2,
}


def load_dataset(name: str, **kwargs):
    if name not in DATASET_REGISTRY:
        raise ValueError(f"Unknown dataset '{name}'. Available: {list(DATASET_REGISTRY.keys())}")
    return DATASET_REGISTRY[name](**kwargs)


if __name__ == "__main__":
    for ds_name in DATASET_REGISTRY:
        d = load_dataset(ds_name)
        X, y, s = d["X"], d["y"], d["subjects"]
        print(
            f"{ds_name:12s} | shape={str(X.shape):18s} | fs={d['fs']:4.1f} Hz | "
            f"classes={d['n_classes']:2d} | subjs={len(np.unique(s)):2d} | nans={int(np.isnan(X).sum())}"
        )

