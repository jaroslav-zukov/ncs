"""Lightweight CPU-friendly neural decoders & 1-D convolutional autoencoders (Direction 1C).

Two clean architectures aligned with the nanopore roadmap:
1. ``AnalogFrontendConvDecoder``: keeps the encoder 100% FIXED and ANALOG-FEASIBLE
   (e.g. uniform decimation, integrate-and-dump, or analog FIR + decimation) and
   learns a lightweight residual 1-D CNN decoder refining the linear interpolation
   of ``y = Φ z``.
2. ``Conv1DAutoencoder``: end-to-end learned 1-D convolutional encoder (downsampling
   to exact scalar rate ``m / n``) + residual 1-D convolutional decoder — establishes
   the empirical nonlinear rate-distortion ceiling on ``cliveome.pod5`` and provides
   a compressed latent representation suitable for future Dorado front-end fine-tuning.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ncs.encoders.analog import Encoder


class _ResBlock1D(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 7, dilation: int = 1) -> None:
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.conv1(x))
        h = self.conv2(h)
        return x + h


class ResidualRefinementCNN(nn.Module):
    """Lightweight residual 1-D CNN refining an initial linear reconstruction ``z_0 ∈ ℝⁿ``."""

    def __init__(self, channels: int = 32) -> None:
        super().__init__()
        self.stem = nn.Conv1d(1, channels, kernel_size=7, padding=3)
        self.blocks = nn.Sequential(
            _ResBlock1D(channels, kernel_size=7, dilation=1),
            _ResBlock1D(channels, kernel_size=7, dilation=2),
            _ResBlock1D(channels, kernel_size=7, dilation=4),
            _ResBlock1D(channels, kernel_size=5, dilation=1),
        )
        self.head = nn.Conv1d(channels, 1, kernel_size=5, padding=2)

    def forward(self, z0: torch.Tensor) -> torch.Tensor:
        # z0: (B, 1, n) -> predicts residual correction Δz
        h = F.gelu(self.stem(z0))
        h = self.blocks(h)
        return z0 + self.head(h)


class Conv1DAutoencoderNet(nn.Module):
    """Strided 1-D Convolutional Autoencoder with exact scalar bottleneck size ``m``.

    Uses a strided 1-D conv encoder compressing ``(B, 1, n) -> (B, 1, m)`` (via
    exact integer stride ``q`` or adaptive linear bottleneck) and a residual 1-D
    CNN decoder reconstructing ``(B, 1, n)``.
    """

    def __init__(self, n: int, m: int, channels: int = 32) -> None:
        super().__init__()
        self.n = int(n)
        self.m = int(m)
        # Encoder: feature extraction then learned downsampling to exactly m scalars
        self.enc_feat = nn.Sequential(
            nn.Conv1d(1, channels, kernel_size=9, padding=4),
            nn.GELU(),
            _ResBlock1D(channels, kernel_size=7, dilation=1),
            _ResBlock1D(channels, kernel_size=7, dilation=2),
            nn.Conv1d(channels, 1, kernel_size=5, padding=2),
        )
        # Exact rate control to m scalars via linear interpolation + residual refinement
        self.dec_net = ResidualRefinementCNN(channels=channels)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, n) -> y: (B, 1, m)
        feat = self.enc_feat(x)
        return F.interpolate(feat, size=self.m, mode="linear", align_corners=False)

    def decode(self, y: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(y, size=self.n, mode="linear", align_corners=False)
        return self.dec_net(up)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y = self.encode(x)
        return self.decode(y), y


@dataclass
class TrainedNeuralModel:
    """Wrapper around trained PyTorch models providing pure NumPy ``reconstruct(z)`` API."""

    name: str
    n: int
    m: int
    analog_feasible: bool
    train_losses: list[float]
    val_losses: list[float]
    _reconstruct_fn: object
    _decode_y_fn: object | None = None

    @property
    def rate(self) -> float:
        return float(self.m / self.n)

    def reconstruct(self, z: np.ndarray) -> np.ndarray:
        return np.asarray(self._reconstruct_fn(z), dtype=np.float64)

    def decode_measurements(self, y: np.ndarray) -> np.ndarray:
        if self._decode_y_fn is None:
            raise ValueError(f"Model '{self.name}' does not expose standalone linear-measurement decoding")
        return np.asarray(self._decode_y_fn(y), dtype=np.float64)


def _initial_linear_lift(enc: Encoder, y: np.ndarray) -> np.ndarray:
    """Fast linear upsampling of analog measurements ``y`` to ``ℝⁿ`` as CNN decoder input."""
    n = enc.n
    if "indices" in enc.metadata and "kernel" not in enc.metadata:
        idx = enc.metadata["indices"]
        scale = float(enc.metadata["scale"])
        vals = y / scale
        return np.interp(np.arange(n, dtype=np.float64), idx.astype(np.float64), vals)
    if "starts" in enc.metadata and "ends" in enc.metadata:
        starts = enc.metadata["starts"]
        ends = enc.metadata["ends"]
        mids = 0.5 * (starts + ends - 1.0)
        lens = (ends - starts).astype(np.float64)
        vals = y / np.sqrt(lens)
        return np.interp(np.arange(n, dtype=np.float64), mids, vals)
    if "indices" in enc.metadata and "kernel" in enc.metadata:
        idx = enc.metadata["indices"]
        h = enc.metadata["kernel"]
        scale = float(enc.metadata.get("scale", 1.0))
        dc = float(np.sum(h)) * scale
        vals = y / dc if abs(dc) > 1e-6 else y
        return np.interp(np.arange(n, dtype=np.float64), idx.astype(np.float64), vals)
    # Fallback: scaled adjoint backprojection
    return enc.op.rmatvec(y)


def fit_analog_frontend_cnn_decoder(
    enc: Encoder,
    train_windows: np.ndarray,
    val_windows: np.ndarray,
    channels: int = 32,
    epochs: int = 35,
    batch_size: int = 32,
    lr: float = 3e-3,
    seed: int = 0,
) -> TrainedNeuralModel:
    """Train a lightweight 1-D Residual CNN decoder on FIXED analog measurements ``y = Φ z``."""
    torch.manual_seed(seed)
    tr = np.asarray(train_windows, dtype=np.float64)
    va = np.asarray(val_windows, dtype=np.float64)
    mu = float(np.mean(tr))
    std = float(np.std(tr)) + 1e-12

    tr_z0 = np.stack([(_initial_linear_lift(enc, enc.encode(z)) - mu) / std for z in tr], axis=0)
    va_z0 = np.stack([(_initial_linear_lift(enc, enc.encode(z)) - mu) / std for z in va], axis=0)
    tr_tgt = (tr - mu) / std
    va_tgt = (va - mu) / std

    x_tr = torch.tensor(tr_z0[:, None, :], dtype=torch.float32)
    y_tr = torch.tensor(tr_tgt[:, None, :], dtype=torch.float32)
    x_va = torch.tensor(va_z0[:, None, :], dtype=torch.float32)
    y_va = torch.tensor(va_tgt[:, None, :], dtype=torch.float32)

    model = ResidualRefinementCNN(channels=channels)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    train_losses, val_losses = [], []
    best_val = float("inf")
    best_state = {k: v.clone() for k, v in model.state_dict().items()}

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(x_tr))
        ep_loss = 0.0
        n_batches = 0
        for i in range(0, len(x_tr), batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad()
            pred = model(x_tr[idx])
            loss = F.mse_loss(pred, y_tr[idx])
            loss.backward()
            opt.step()
            ep_loss += float(loss.item())
            n_batches += 1
        sched.step()
        train_losses.append(ep_loss / max(n_batches, 1))

        model.eval()
        with torch.no_grad():
            vl = float(F.mse_loss(model(x_va), y_va).item())
        val_losses.append(vl)
        if vl < best_val:
            best_val = vl
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()

    def decode_y_fn(y: np.ndarray) -> np.ndarray:
        z0 = (_initial_linear_lift(enc, np.asarray(y, dtype=np.float64)) - mu) / std
        with torch.no_grad():
            pred = model(torch.tensor(z0[None, None, :], dtype=torch.float32))[0, 0].cpu().numpy()
        return pred.astype(np.float64) * std + mu

    def reconstruct_fn(z: np.ndarray) -> np.ndarray:
        return decode_y_fn(enc.encode(z))

    return TrainedNeuralModel(
        name=f"{enc.name}+ResCNN",
        n=enc.n,
        m=enc.m,
        analog_feasible=enc.analog_feasible,
        train_losses=train_losses,
        val_losses=val_losses,
        _reconstruct_fn=reconstruct_fn,
        _decode_y_fn=decode_y_fn,
    )


def fit_conv1d_autoencoder(
    train_windows: np.ndarray,
    val_windows: np.ndarray,
    m: int,
    channels: int = 32,
    epochs: int = 40,
    batch_size: int = 32,
    lr: float = 3e-3,
    seed: int = 0,
) -> TrainedNeuralModel:
    """Train an end-to-end nonlinear 1-D Convolutional Autoencoder with bottleneck size ``m``."""
    torch.manual_seed(seed)
    tr = np.asarray(train_windows, dtype=np.float64)
    va = np.asarray(val_windows, dtype=np.float64)
    n = tr.shape[1]
    mu = float(np.mean(tr))
    std = float(np.std(tr)) + 1e-12

    x_tr = torch.tensor(((tr - mu) / std)[:, None, :], dtype=torch.float32)
    x_va = torch.tensor(((va - mu) / std)[:, None, :], dtype=torch.float32)

    model = Conv1DAutoencoderNet(n=n, m=m, channels=channels)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    train_losses, val_losses = [], []
    best_val = float("inf")
    best_state = {k: v.clone() for k, v in model.state_dict().items()}

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(x_tr))
        ep_loss = 0.0
        n_batches = 0
        for i in range(0, len(x_tr), batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad()
            pred, _ = model(x_tr[idx])
            loss = F.mse_loss(pred, x_tr[idx])
            loss.backward()
            opt.step()
            ep_loss += float(loss.item())
            n_batches += 1
        sched.step()
        train_losses.append(ep_loss / max(n_batches, 1))

        model.eval()
        with torch.no_grad():
            pred_va, _ = model(x_va)
            vl = float(F.mse_loss(pred_va, x_va).item())
        val_losses.append(vl)
        if vl < best_val:
            best_val = vl
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()

    def reconstruct_fn(z: np.ndarray) -> np.ndarray:
        zn = (np.asarray(z, dtype=np.float64) - mu) / std
        with torch.no_grad():
            pred, _ = model(torch.tensor(zn[None, None, :], dtype=torch.float32))
            arr = pred[0, 0].cpu().numpy()
        return arr.astype(np.float64) * std + mu

    return TrainedNeuralModel(
        name=f"Conv1D_AE(m={m})",
        n=n,
        m=m,
        analog_feasible=False,
        train_losses=train_losses,
        val_losses=val_losses,
        _reconstruct_fn=reconstruct_fn,
    )
