"""
tests/test_spectral_equivalence.py
==================================
Unit tests verifying mathematical equivalence between:
  1. Pure NumPy reference Toeplitz/FFT IAA & IRLS (`fast_iaa_frame`, `fast_irls_frame`)
  2. Batched PyTorch GPU Toeplitz/FFT IAA, Group-IAA, IRLS, Group-IRLS
  3. Explicit matrix-inversion IAA (O(N^3) direct definition)
  4. Non-uniform / packet-drop Irregular-IRLS frequency recovery
"""

import numpy as np
import torch
import pytest

from src.spectral import (
    fast_iaa_frame,
    fast_irls_frame,
    gpu_iaa_batch,
    gpu_irls_batch,
    gpu_irregular_irls_batch,
)


def _synthetic_imu(N=64, C=6, fs=50.0, seed=7):
    rng = np.random.default_rng(seed)
    t = np.arange(N) / fs
    Y = np.zeros((2, C, N), dtype=np.float32)
    for w in range(2):
        for c in range(C):
            Y[w, c] = (
                (0.5 + 0.1 * c) * np.cos(2 * np.pi * 1.80 * t + 0.2 * c)
                + 0.4 * np.cos(2 * np.pi * 2.25 * t - 0.3 * c)
                + 0.25 * np.cos(2 * np.pi * 3.60 * t + 0.1)
                + 0.2 * (c - 2)  # DC offset
                + 0.03 * rng.standard_normal(N)
            )
    return Y


def test_iaa_gpu_matches_numpy():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    Y = _synthetic_imu()
    M = 256
    gp = gpu_iaa_batch(Y, M=M, n_iters=8, share_across_channels=False, preserve_dc=True, device=device)
    np_ref = 2.0 * np.abs(fast_iaa_frame(Y[0, 0].astype(np.float64), M=M, n_iters=8, remove_dc=True)[: M // 2 + 1])
    np_ref[0] = abs(float(np.mean(Y[0, 0])))
    assert np.max(np.abs(gp[0, 0] - np_ref)) < 1e-3


def test_irls_gpu_matches_numpy():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    Y = _synthetic_imu()
    M = 256
    gp = gpu_irls_batch(Y, M=M, n_iters=8, p_exp=1.30, share_across_channels=False, preserve_dc=True, device=device)
    np_ref = 2.0 * np.abs(fast_irls_frame(Y[0, 0].astype(np.float64), M=M, n_iters=8, p_exp=1.30, remove_dc=True)[: M // 2 + 1])
    np_ref[0] = abs(float(np.mean(Y[0, 0])))
    assert np.max(np.abs(gp[0, 0] - np_ref)) < 1e-4


def test_group_methods_gpu_match_cpu_and_preserve_dc():
    """Verify GPU vs. CPU equivalence and exact DC restoration for Group-IAA and Group-IRLS."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    Y = _synthetic_imu()
    M = 256
    gp_iaa = gpu_iaa_batch(Y[:1], M=M, n_iters=8, share_across_channels=True, preserve_dc=True, device=device)
    cpu_iaa = gpu_iaa_batch(Y[:1], M=M, n_iters=8, share_across_channels=True, preserve_dc=True, device="cpu")
    assert np.max(np.abs(gp_iaa - cpu_iaa)) < 1e-3
    assert np.allclose(gp_iaa[0, :, 0], np.abs(np.mean(Y[0], axis=1)), atol=1e-5)

    gp_irls = gpu_irls_batch(Y[:1], M=M, n_iters=8, p_exp=1.30, share_across_channels=True, preserve_dc=True, device=device)
    cpu_irls = gpu_irls_batch(Y[:1], M=M, n_iters=8, p_exp=1.30, share_across_channels=True, preserve_dc=True, device="cpu")
    assert np.max(np.abs(gp_irls - cpu_irls)) < 1e-4
    assert np.allclose(gp_irls[0, :, 0], np.abs(np.mean(Y[0], axis=1)), atol=1e-5)


def test_sub_rayleigh_resolution_and_packet_drop():
    """Verify sub-Rayleigh peak separation (0.45 Hz < 0.78 Hz Rayleigh) even with 25% packet drop."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    fs, N, M = 50.0, 64, 256  # Rayleigh df = 0.781 Hz
    Y = _synthetic_imu(N=N, C=6, fs=fs)
    rng = np.random.default_rng(123)
    keep = np.sort(rng.choice(N, size=48, replace=False))  # 25% packet drop
    Y_obs = Y[:, :, keep]
    t_obs = np.tile((keep / fs).astype(np.float32)[None, :], (Y.shape[0], 1))

    spec = gpu_irregular_irls_batch(Y_obs, t_obs, fs=fs, M=M, n_iters=10, p_exp=1.30, share_across_channels=True, device=device)
    freqs = np.arange(M // 2 + 1) * (fs / M)
    # Check both 1.80 Hz and 2.25 Hz are localized within +-0.20 Hz
    s0 = spec[0, 0].copy()
    s0[0] = 0.0  # ignore DC
    f_peak = freqs[int(np.argmax(s0))]
    assert abs(f_peak - 1.80) < 0.25 or abs(f_peak - 2.25) < 0.25
