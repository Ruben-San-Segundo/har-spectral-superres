"""
src/spectral/superres.py
========================
Exact Toeplitz/FFT-Accelerated Spectral Super-Resolution for Wearable IMU / HAR Signals.
Provides both pure-NumPy reference routines and mathematically equivalent PyTorch GPU
batched routines:
  - FFT with Hanning window (classical baseline)
  - IAA (Iterative Adaptive Approach — Capon/MVDR)
  - Group-IAA (Multi-Axis Joint-Support IAA across IMU channels)
  - IRLS (Iterative Reweighted Least Squares, L_p sparse spectrum)
  - Group-IRLS (Multi-Axis Joint-Support L_{2,p} IRLS across IMU channels)
  - Irregular-IAA (Non-uniform timestamps / packet-drop super-resolution)
"""

import numpy as np
import torch


# =============================================================================
# 1. PURE NUMPY REFERENCE IMPLEMENTATIONS
# =============================================================================

def fast_iaa_frame(y, M, n_iters=10, sigma2=None, remove_dc=True):
    """Exact Toeplitz/FFT IAA on a single 1D uniformly sampled window y (length N)."""
    y = np.asarray(y, dtype=np.float64)
    dc = float(np.mean(y))
    if remove_dc:
        y = y - dc
    N = len(y)
    if sigma2 is None:
        sigma2 = max(float(np.mean(y ** 2)) * 2e-4, 1e-10)

    x = np.fft.fft(y, n=M) / N
    idx_t = (np.arange(N)[:, None] - np.arange(N)[None, :]) % M
    diag_offsets = np.arange(-(N - 1), N)
    buf_indices = (-diag_offsets) % M

    for _ in range(n_iters):
        p = (np.abs(x) ** 2) + 1e-12
        R = (np.fft.ifft(p) * M)[idx_t]
        R[np.arange(N), np.arange(N)] += sigma2

        Q = np.linalg.inv(R)
        num = np.fft.fft(Q @ y, n=M)

        buf = np.zeros(M, dtype=np.complex128)
        for d, bi in zip(diag_offsets, buf_indices):
            buf[bi] = np.trace(Q, offset=d)
        den = np.real(np.fft.fft(buf))
        x = num / np.maximum(den, 1e-12)
    return x


def fast_irls_frame(y, M, n_iters=10, lam=None, p_exp=1.30, remove_dc=True):
    """Exact Toeplitz/FFT Sparse IRLS on a single 1D window y (length N)."""
    y = np.asarray(y, dtype=np.float64)
    dc = float(np.mean(y))
    if remove_dc:
        y = y - dc
    N = len(y)
    if lam is None:
        lam = max(float(np.mean(y ** 2)) * 1e-6, 1e-12)

    x = np.fft.fft(y, n=M) / N
    idx_t = (np.arange(N)[:, None] - np.arange(N)[None, :]) % M

    for _ in range(n_iters):
        w = (np.abs(x) ** p_exp) + 1e-9
        R = (np.fft.ifft(w) * M)[idx_t]
        R[np.arange(N), np.arange(N)] += lam
        x = w * np.fft.fft(np.linalg.solve(R, y), n=M)
    return x


def irregular_iaa_frame(y, t_sec, freqs_hz, n_iters=10, sigma2=None, remove_dc=True):
    """
    General IAA for irregularly sampled wearable / IMU data (handles dropped packets
    directly without prior interpolation).
    """
    y = np.asarray(y, dtype=np.float64)
    t_sec = np.asarray(t_sec, dtype=np.float64)
    freqs_hz = np.asarray(freqs_hz, dtype=np.float64)
    if remove_dc:
        y = y - np.mean(y)
    N = len(y)
    if sigma2 is None:
        sigma2 = max(float(np.mean(y ** 2)) * 2e-4, 1e-10)

    F = np.exp(1j * 2.0 * np.pi * t_sec[:, None] * freqs_hz[None, :])  # (N, M)
    x = (F.conj().T @ y) / N

    for _ in range(n_iters):
        p = (np.abs(x) ** 2) + 1e-12
        R = (F * p[None, :]) @ F.conj().T + sigma2 * np.eye(N)
        R_inv_y = np.linalg.solve(R, y)
        R_inv_F = np.linalg.solve(R, F)
        num = F.conj().T @ R_inv_y
        den = np.real(np.sum(F.conj() * R_inv_F, axis=0))
        x = num / np.maximum(den, 1e-12)
    return x


# =============================================================================
# 2. BATCHED GPU IMPLEMENTATIONS (PYTORCH) FOR LARGE-SCALE HAR BENCHMARKS
# =============================================================================

def fft_hanning_batch(Y_np, n_fft=None):
    """
    Classical Hanning-windowed FFT magnitude spectrum on (W, C, N) windows.
    If n_fft is provided (zero-padding), returns (W, C, n_fft//2 + 1).
    """
    N = Y_np.shape[2]
    M = N if n_fft is None else int(n_fft)
    win = np.hanning(N).astype(np.float32)[None, None, :]
    spec = np.abs(np.fft.rfft(Y_np * win, n=M, axis=2)) / N
    return spec.astype(np.float32)


@torch.no_grad()
def gpu_iaa_batch(
    Y_np,
    M=None,
    oversample=4,
    n_iters=10,
    share_across_channels=False,
    preserve_dc=True,
    batch_size=256,
    device="cuda",
):
    """
    Exact Toeplitz/FFT IAA (and Multi-Axis Group-IAA when share_across_channels=True)
    on (W, C, N) windows. Removes DC during super-resolution to avoid gravity leakage,
    then optionally restores exact |DC| magnitude in bin 0 (essential for postures).
    Returns positive-frequency amplitude spectrum of shape (W, C, M//2 + 1).
    """
    W_tot, C, N = Y_np.shape
    M = int(oversample * N) if M is None else int(M)
    n_pos = M // 2 + 1
    out = np.empty((W_tot, C, n_pos), dtype=np.float32)

    # Auto-scale batch size for VRAM safety when N=256 or C=18
    scale = (128.0 / max(N, 128)) ** 2 * (9.0 / max(C, 9))
    batch_size = max(16, min(batch_size, int(batch_size * scale)))

    idx_t = (torch.arange(N, device=device)[:, None] - torch.arange(N, device=device)[None, :]) % M
    diag_offsets = np.arange(-(N - 1), N)
    buf_indices = (-diag_offsets) % M
    eye_N = torch.eye(N, device=device, dtype=torch.complex64)

    for start in range(0, W_tot, batch_size):
        end = min(start + batch_size, W_tot)
        Y = torch.from_numpy(np.ascontiguousarray(Y_np[start:end])).to(device=device, dtype=torch.float32)
        B = Y.shape[0]
        dc = Y.mean(dim=2)
        Y0 = Y - dc.unsqueeze(2)
        frame_pwr = (Y0 ** 2).mean(dim=2)
        s2 = torch.clamp(frame_pwr * 2e-4, min=1e-10)

        X = torch.fft.fft(Y0, n=M, dim=2) / N

        for _ in range(n_iters):
            P = (X.abs() ** 2) + 1e-12
            if share_across_channels and C > 1:
                ch_scale = P.mean(dim=2, keepdim=True) + 1e-12
                P_norm = P / ch_scale
                shared = P_norm.mean(dim=1, keepdim=True)
                P = shared * ch_scale

            r_col = torch.fft.ifft(P, dim=2) * M
            R = r_col[:, :, idx_t] + s2[:, :, None, None] * eye_N[None, None, :, :]

            Q = torch.linalg.inv(R)
            Qy = torch.matmul(Q, Y0.to(torch.complex64).unsqueeze(-1)).squeeze(-1)
            num = torch.fft.fft(Qy, n=M, dim=2)

            buf = torch.zeros((B, C, M), device=device, dtype=torch.complex64)
            for d, bi in zip(diag_offsets, buf_indices):
                buf[:, :, bi] = torch.diagonal(Q, offset=int(d), dim1=-2, dim2=-1).sum(dim=-1)
            den = torch.fft.fft(buf, dim=2).real
            X = num / torch.clamp(den, min=1e-12)

        mag = 2.0 * X[:, :, :n_pos].abs()
        if preserve_dc:
            mag[:, :, 0] = dc.abs()
        out[start:end] = mag.cpu().numpy()

    return out


@torch.no_grad()
def gpu_irls_batch(
    Y_np,
    M=None,
    oversample=4,
    n_iters=10,
    p_exp=1.30,
    share_across_channels=False,
    preserve_dc=True,
    batch_size=256,
    device="cuda",
):
    """
    Exact Toeplitz/FFT Sparse IRLS (and Multi-Axis Group-IRLS L_{2,p} when
    share_across_channels=True) on (W, C, N) windows. Preserves exact |DC| in bin 0.
    Returns positive-frequency amplitude spectrum of shape (W, C, M//2 + 1).
    """
    W_tot, C, N = Y_np.shape
    M = int(oversample * N) if M is None else int(M)
    n_pos = M // 2 + 1
    out = np.empty((W_tot, C, n_pos), dtype=np.float32)

    # Auto-scale batch size for VRAM safety when N=256 or C=18
    scale = (128.0 / max(N, 128)) ** 2 * (9.0 / max(C, 9))
    batch_size = max(16, min(batch_size, int(batch_size * scale)))

    idx_t = (torch.arange(N, device=device)[:, None] - torch.arange(N, device=device)[None, :]) % M
    eye_N = torch.eye(N, device=device, dtype=torch.complex64)

    for start in range(0, W_tot, batch_size):
        end = min(start + batch_size, W_tot)
        Y = torch.from_numpy(np.ascontiguousarray(Y_np[start:end])).to(device=device, dtype=torch.float32)
        dc = Y.mean(dim=2)
        Y0 = Y - dc.unsqueeze(2)
        frame_pwr = (Y0 ** 2).mean(dim=2)
        lv = torch.clamp(frame_pwr * 1e-6, min=1e-12)

        X = torch.fft.fft(Y0, n=M, dim=2) / N

        for _ in range(n_iters):
            P = X.abs() ** 2
            if share_across_channels and C > 1:
                ch_scale = P.mean(dim=2, keepdim=True) + 1e-12
                P_norm = P / ch_scale
                shared = P_norm.mean(dim=1, keepdim=True)
                P = shared * ch_scale
                W = (torch.sqrt(P + 1e-12) ** p_exp) + 1e-8
            else:
                W = (X.abs() ** p_exp) + 1e-9

            r_col = torch.fft.ifft(W, dim=2) * M
            R = r_col[:, :, idx_t] + lv[:, :, None, None] * eye_N[None, None, :, :]
            sol = torch.linalg.solve(R, Y0.to(torch.complex64).unsqueeze(-1)).squeeze(-1)
            X = W * torch.fft.fft(sol, n=M, dim=2)

        mag = 2.0 * X[:, :, :n_pos].abs()
        if preserve_dc:
            mag[:, :, 0] = dc.abs()
        out[start:end] = mag.cpu().numpy()

    return out


@torch.no_grad()
def gpu_irregular_irls_batch(
    Y_obs,
    t_obs,
    fs,
    M=256,
    n_iters=10,
    p_exp=1.30,
    share_across_channels=True,
    preserve_dc=True,
    batch_size=128,
    device="cuda",
):
    """
    Batched GPU Non-Uniform (Irregular) Sparse IRLS / Group-IRLS for packet-drop
    wearable IMU streams:
      - Y_obs: (W, C, N_obs) observed values at timestamps t_obs (W, N_obs) in seconds
      - Computes exact non-uniform Fourier dictionary F_{n,k} = exp(j 2pi t_n f_k)
        on full two-sided grid f_k in [-fs/2, fs/2) of size M, directly without interpolation!
    Returns positive-frequency amplitude spectrum (W, C, M//2 + 1).
    """
    W_tot, C, N_obs = Y_obs.shape
    freqs = np.fft.fftfreq(M, d=1.0 / fs).astype(np.float32)  # length M
    n_pos = M // 2 + 1
    out = np.empty((W_tot, C, n_pos), dtype=np.float32)

    freqs_t = torch.from_numpy(freqs).to(device=device)  # (M,)
    eye_N = torch.eye(N_obs, device=device, dtype=torch.complex64)

    for start in range(0, W_tot, batch_size):
        end = min(start + batch_size, W_tot)
        Y = torch.from_numpy(np.ascontiguousarray(Y_obs[start:end])).to(device=device, dtype=torch.float32)
        T = torch.from_numpy(np.ascontiguousarray(t_obs[start:end])).to(device=device, dtype=torch.float32)
        B = Y.shape[0]
        dc = Y.mean(dim=2)
        Y0 = Y - dc.unsqueeze(2)
        frame_pwr = (Y0 ** 2).mean(dim=2)
        lv = torch.clamp(frame_pwr * 1e-6, min=1e-12)

        # F: (B, N_obs, M)
        phase = 2.0 * np.pi * T[:, :, None] * freqs_t[None, None, :]
        F = torch.complex(torch.cos(phase), torch.sin(phase))  # (B, N_obs, M)
        Fh = F.conj().transpose(1, 2)  # (B, M, N_obs)

        # Initial adjoint estimate: X = (1/N_obs) * Y0 @ F^* -> (B, C, M)
        Y0_c = Y0.to(torch.complex64)
        X = torch.matmul(Y0_c, F.conj()) / float(N_obs)

        for _ in range(n_iters):
            P = X.abs() ** 2
            if share_across_channels and C > 1:
                ch_scale = P.mean(dim=2, keepdim=True) + 1e-12
                P_norm = P / ch_scale
                shared = P_norm.mean(dim=1, keepdim=True)
                P = shared * ch_scale
                W = (torch.sqrt(P + 1e-12) ** p_exp) + 1e-8
            else:
                W = (X.abs() ** p_exp) + 1e-9  # (B, C, M)

            # R_c = F @ diag(W_c) @ F^H + lv * I  -> (B, C, N_obs, N_obs)
            # Compute per channel via einsum: (B, N, M), (B, C, M), (B, M, N) -> (B, C, N, N)
            Fw = F[:, None, :, :] * W[:, :, None, :]  # (B, C, N_obs, M)
            R = torch.matmul(Fw, Fh[:, None, :, :]) + lv[:, :, None, None] * eye_N[None, None, :, :]
            sol = torch.linalg.solve(R, Y0_c.unsqueeze(-1)).squeeze(-1)  # (B, C, N_obs)
            # X = W * (F^H @ sol)
            X = W * torch.matmul(sol, F.conj())

        mag = 2.0 * X[:, :, :n_pos].abs()
        if preserve_dc:
            mag[:, :, 0] = dc.abs()
        out[start:end] = mag.cpu().numpy()

    return out


def compute_spectrum(Y_np, method="fft", oversample=4, n_iters=10, p_exp=1.30, preserve_dc=True, device="cuda"):
    """Unified dispatcher for all 5 uniform spectral representations."""
    method = method.lower()
    if method == "fft":
        return fft_hanning_batch(Y_np)
    elif method == "fft_zp":
        return fft_hanning_batch(Y_np, n_fft=int(oversample * Y_np.shape[2]))
    elif method == "iaa":
        return gpu_iaa_batch(Y_np, oversample=oversample, n_iters=n_iters, share_across_channels=False, preserve_dc=preserve_dc, device=device)
    elif method == "group_iaa":
        return gpu_iaa_batch(Y_np, oversample=oversample, n_iters=n_iters, share_across_channels=True, preserve_dc=preserve_dc, device=device)
    elif method == "irls":
        return gpu_irls_batch(Y_np, oversample=oversample, n_iters=n_iters, p_exp=p_exp, share_across_channels=False, preserve_dc=preserve_dc, device=device)
    elif method == "group_irls":
        return gpu_irls_batch(Y_np, oversample=oversample, n_iters=n_iters, p_exp=p_exp, share_across_channels=True, preserve_dc=preserve_dc, device=device)
    else:
        raise ValueError(f"Unknown spectral method: {method}")
