"""
src/models/backbones.py
=======================
Three SOTA Spectral HAR Deep Learning Backbones for model-agnostic evaluation of
Classical FFT vs. Spectral Super-Resolution (IAA, Group-IAA, IRLS, Group-IRLS):

  1. ManuelSpectralCNN   : Exact replica of Gil-Martín et al. (EAAI 2020 / NPL 2021)
  2. SpectralResNet      : Residual 2D ConvNet along frequency + Global Average Pooling
                           (parameter count invariant to oversampling factor K!)
  3. SpectralCNNBiGRUAttn: Hybrid CNN + Bidirectional GRU + Soft-Attention over frequency
                           bins (models long-range harmonic relations f0, 2f0, 3f0)
  4. DualBranchFusionNet : Feature-level dual-branch fusion of FFT + Super-Resolution
"""

import torch
import torch.nn as nn


class ManuelSpectralCNN(nn.Module):
    """Exact replica of Gil-Martín et al. (EAAI 2020 / NPL 2021) spectral CNN."""
    def __init__(self, n_signals, n_bins, n_classes, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=(1, 5), stride=1, padding=(0, 2)),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(1, 2)),
            nn.Dropout(dropout),
            nn.Conv2d(32, 32, kernel_size=(1, 5), stride=1, padding=(0, 2)),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(1, 2)),
            nn.Dropout(dropout),
        )
        with torch.no_grad():
            flat_dim = self.features(torch.zeros(1, 1, n_signals, n_bins)).numel()

        self.embed = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, n_classes),
        )
        self.embed_dim = 128
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward_embed(self, x):
        if x.ndim == 3:
            x = x.unsqueeze(1)
        return self.embed(self.features(x))

    def forward(self, x):
        return self.head(self.forward_embed(x))


class _ResBlock1DFreq(nn.Module):
    def __init__(self, in_ch, out_ch, stride_f=1, dropout=0.2):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=(1, 5), stride=(1, stride_f), padding=(0, 2), bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=(1, 3), stride=1, padding=(0, 1), bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.skip = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=(1, stride_f), bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if (in_ch != out_ch or stride_f != 1)
            else nn.Identity()
        )

    def forward(self, x):
        out = self.drop(self.relu(self.bn1(self.conv1(x))))
        out = self.bn2(self.conv2(out))
        return self.relu(out + self.skip(x))


class SpectralResNet(nn.Module):
    """
    SOTA Residual Spectral CNN with frequency-axis Global Average Pooling.
    Crucial property: parameter count is independent of frequency grid size M,
    eliminating Flatten-induced overfitting at high oversampling factors K=4x, 8x, 16x.
    """
    def __init__(self, n_signals, n_bins, n_classes, dropout=0.3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=(1, 7), stride=1, padding=(0, 3), bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.block1 = _ResBlock1DFreq(32, 32, stride_f=2, dropout=0.2)
        self.block2 = _ResBlock1DFreq(32, 64, stride_f=2, dropout=0.2)
        self.block3 = _ResBlock1DFreq(64, 128, stride_f=2, dropout=0.2)
        # Cross-channel fusion + frequency global average & max pooling
        self.ch_mix = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=(n_signals, 1), bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.embed = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.head = nn.Linear(128, n_classes)
        self.embed_dim = 128

    def forward_embed(self, x):
        if x.ndim == 3:
            x = x.unsqueeze(1)
        h = self.stem(x)
        h = self.block1(h)
        h = self.block2(h)
        h = self.block3(h)
        h = self.ch_mix(h).squeeze(2)  # (B, 128, F')
        gap = h.mean(dim=2)
        gmp = h.amax(dim=2)
        return self.embed(torch.cat([gap, gmp], dim=1))

    def forward(self, x):
        return self.head(self.forward_embed(x))


class SpectralCNNBiGRUAttn(nn.Module):
    """
    Hybrid SOTA Spectral Architecture: Conv2D front-end + Bidirectional GRU along
    the frequency axis + learned Soft-Attention pooling. Explicitly models harmonic
    relationships (f0, 2f0, 3f0) across the spectrum.
    """
    def __init__(self, n_signals, n_bins, n_classes, dropout=0.3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=(1, 5), stride=1, padding=(0, 2), bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(1, 2)),
            nn.Dropout(0.2),
            nn.Conv2d(32, 64, kernel_size=(n_signals, 5), stride=1, padding=(0, 2), bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(1, 2)),
            nn.Dropout(0.2),
        )
        self.gru = nn.GRU(input_size=64, hidden_size=64, num_layers=1, batch_first=True, bidirectional=True)
        self.attn = nn.Sequential(
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )
        self.embed = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.head = nn.Linear(128, n_classes)
        self.embed_dim = 128

    def forward_embed(self, x):
        if x.ndim == 3:
            x = x.unsqueeze(1)
        h = self.conv(x).squeeze(2)       # (B, 64, F')
        h = h.transpose(1, 2)             # (B, F', 64)
        seq, _ = self.gru(h)              # (B, F', 128)
        w = torch.softmax(self.attn(seq), dim=1)  # (B, F', 1)
        ctx = (seq * w).sum(dim=1)        # (B, 128)
        return self.embed(ctx)

    def forward(self, x):
        return self.head(self.forward_embed(x))


class DualBranchFusionNet(nn.Module):
    """Generic feature-level dual-branch fusion of FFT + Super-Resolution."""
    def __init__(self, n_signals, n_bins_a, n_bins_b, n_classes, backbone_name="manuel_cnn", dropout=0.3):
        super().__init__()
        self.branch_a = build_backbone(backbone_name, n_signals, n_bins_a, n_classes, dropout)
        self.branch_b = build_backbone(backbone_name, n_signals, n_bins_b, n_classes, dropout)
        dim = self.branch_a.embed_dim + self.branch_b.embed_dim
        self.head = nn.Sequential(
            nn.Linear(dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, n_classes),
        )

    def forward(self, xa, xb):
        ea = self.branch_a.forward_embed(xa)
        eb = self.branch_b.forward_embed(xb)
        return self.head(torch.cat([ea, eb], dim=1))


def build_backbone(name, n_signals, n_bins, n_classes, dropout=0.3):
    name = name.lower()
    if name in ("manuel_cnn", "cnn"):
        return ManuelSpectralCNN(n_signals, n_bins, n_classes, dropout)
    elif name in ("resnet", "spectral_resnet"):
        return SpectralResNet(n_signals, n_bins, n_classes, dropout)
    elif name in ("spectral_cnn_bigru", "cnn_bigru_attn", "bigru", "hybrid"):
        return SpectralCNNBiGRUAttn(n_signals, n_bins, n_classes, dropout)
    else:
        raise ValueError(f"Unknown backbone: {name}")
