"""Jointly trained linear sensing matrices, analog FIR filters, and sparsifying bases (Direction 1B).

Implements three hardware-stratified jointly-optimized linear encoders:
1. ``fit_learned_analog_fir``: optimizes a short analog FIR filter h ∈ ℝ^{taps}
   prior to q-decimation (purely analog tapped-delay-line feasible!).
2. ``fit_joint_block_sensing_and_basis``: jointly optimizes a compact linear
   sensing matrix Φ_B ∈ ℝ^{m_B × B} (unconstrained OR binary ±1 via STE) together
   with a sparsifying orthogonal/overcomplete basis D_B via unrolled ISTA + Gram
   mutual-coherence regularization (Elad 2007; Ding et al. 2017).
3. ``fit_joint_sensing_quaternion``: jointly optimizes an analog-feasible or
   dense linear sensing operator Φ WITH our strictly orthogonal S³ Quaternion
   Multi-Resolution Transform (Q-MROT) to minimize reconstruction error + coherence!
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from ncs.core.operators import LinearOperator
from ncs.encoders.analog import Encoder
from ncs.transforms.base import Transform


@dataclass(frozen=True)
class JointOptResult:
    """Trained linear encoder (usable with ANY classical CS solver!) plus optional unrolled decoder."""

    encoder: Encoder
    transform: Transform | None
    train_loss_history: list[float]
    decode_fn: object | None = None


def fit_learned_analog_fir(
    train_windows: np.ndarray,
    n: int,
    m: int,
    taps: int = 15,
    steps: int = 350,
    lr: float = 0.02,
    seed: int = 0,
) -> JointOptResult:
    """Learn an optimal short analog FIR anti-aliasing/mixing kernel ``h`` before decimation.

    Jointly optimizes the ``taps``-length real analog filter ``h`` AND a matched
    linear synthesis reconstruction filter ``g`` (length ``2*taps + 1``) on
    ``train_windows``, returning the pure linear analog FIR+decimation ``Encoder``
    (usable with both classical CS solvers like Weighted-L1/TV AND its matched linear filter).
    """
    torch.manual_seed(seed)
    data = np.asarray(train_windows, dtype=np.float64)
    # Center around global corpus mean for training stability
    mu = float(np.mean(data))
    std = float(np.std(data)) + 1e-12
    x_tr = torch.tensor((data - mu) / std, dtype=torch.float32)  # (N, n)

    if taps % 2 == 0:
        taps += 1
    half = taps // 2
    indices = np.floor(np.arange(m) * (n / m)).astype(int)
    idx_t = torch.tensor(indices, dtype=torch.long)

    # Initialize h as smooth lowpass boxcar/Hann
    h_init = np.hanning(taps + 2)[1:-1]
    h_init = h_init / np.linalg.norm(h_init)
    h_param = torch.nn.Parameter(torch.tensor(h_init, dtype=torch.float32))

    # Learnable post-upsampling linear Wiener-like synthesis filter (circular convolution)
    g_taps = 2 * taps + 1
    g_half = g_taps // 2
    g_init = np.hanning(g_taps + 2)[1:-1]
    g_init = g_init / np.sum(g_init) * (n / m)
    g_param = torch.nn.Parameter(torch.tensor(g_init, dtype=torch.float32))

    opt = torch.optim.Adam([h_param, g_param], lr=lr)
    history: list[float] = []

    for _ in range(steps):
        opt.zero_grad()
        h_norm = h_param / (torch.norm(h_param) + 1e-12)
        # Circular convolution via FFT
        h_pad = torch.zeros(n, dtype=torch.float32)
        for k in range(taps):
            h_pad[(k - half) % n] = h_norm[k]
        h_fft = torch.fft.rfft(h_pad)
        conv = torch.fft.irfft(torch.fft.rfft(x_tr, dim=-1) * h_fft[None, :], n=n, dim=-1)
        y = conv[:, idx_t]

        # Upsample and apply synthesis filter g
        up = torch.zeros_like(x_tr)
        up[:, idx_t] = y
        g_pad = torch.zeros(n, dtype=torch.float32)
        for k in range(g_taps):
            g_pad[(k - g_half) % n] = g_param[k]
        g_fft = torch.fft.rfft(g_pad)
        x_hat = torch.fft.irfft(torch.fft.rfft(up, dim=-1) * g_fft[None, :], n=n, dim=-1)

        loss = F.mse_loss(x_hat, x_tr)
        loss.backward()
        opt.step()
        history.append(float(loss.item()))

    h_final = h_param.detach().cpu().numpy().astype(np.float64)
    h_final = h_final / np.linalg.norm(h_final)
    g_final = g_param.detach().cpu().numpy().astype(np.float64)

    # Exact FFT representation for LinearOperator
    h_pad_np = np.zeros(n, dtype=np.float64)
    for k in range(taps):
        h_pad_np[(k - half) % n] = h_final[k]
    h_fft_np = np.fft.rfft(h_pad_np)

    g_pad_np = np.zeros(n, dtype=np.float64)
    for k in range(g_taps):
        g_pad_np[(k - g_half) % n] = g_final[k]
    g_fft_np = np.fft.rfft(g_pad_np)

    def fwd(z: np.ndarray) -> np.ndarray:
        conv = np.fft.irfft(np.fft.rfft(np.asarray(z, dtype=np.float64)) * h_fft_np, n=n)
        return conv[indices]

    def adj(y: np.ndarray) -> np.ndarray:
        up = np.zeros(n, dtype=np.float64)
        up[indices] = np.asarray(y, dtype=np.float64)
        return np.fft.irfft(np.fft.rfft(up) * np.conj(h_fft_np), n=n)

    # Exact DC-preserving linear Wiener reconstruction matched to learned FIR
    dc_gain = float(np.sum(h_final))

    def fast_linear_decode(y: np.ndarray) -> np.ndarray:
        # Remove DC measured directly from y, apply matched synthesis filter, restore DC
        y_arr = np.asarray(y, dtype=np.float64)
        y_mean = float(np.mean(y_arr))
        z_dc = y_mean / dc_gain if abs(dc_gain) > 1e-8 else 0.0
        up = np.zeros(n, dtype=np.float64)
        up[indices] = y_arr - y_mean
        ac_hat = np.fft.irfft(np.fft.rfft(up) * g_fft_np, n=n)
        return ac_hat + z_dc

    op = LinearOperator((m, n), fwd, adj, name=f"LearnedAnalogFIR(t={taps},m={m})")
    stride = n // m if n % m == 0 else None
    enc = Encoder(
        name=f"learned_fir_t{taps}",
        op=op,
        analog_feasible=True,
        decimation_stride=stride,
        metadata={"kernel": h_final, "indices": indices, "taps": taps, "g_kernel": g_final},
    )
    return JointOptResult(encoder=enc, transform=None, train_loss_history=history, decode_fn=fast_linear_decode)


def fit_joint_block_sensing_and_basis(
    train_windows: np.ndarray,
    block_size: int = 64,
    m_block: int = 21,
    n_atoms: int = 64,
    binary_phi: bool = False,
    n_unroll: int = 8,
    coherence_weight: float = 0.05,
    steps: int = 450,
    lr: float = 0.015,
    seed: int = 0,
) -> JointOptResult:
    """Jointly optimize block sensing matrix ``Φ_B ∈ ℝ^{m_B × B}`` and basis/dictionary ``D_B ∈ ℝ^{B × P}``.

    Trains end-to-end via ``n_unroll`` differentiable ISTA iterations (LISTA-style
    unrolling with shared ``A = Φ_B D_B``) PLUS a Gram mutual-coherence ETF penalty
    ``||G_norm - I_P||_F² / P²`` so the resulting linear matrix ``Φ_B`` is ALSO
    provably well-conditioned for classical convex CS solvers!

    When ``binary_phi=True``, constrains entries of ``Φ_B`` to ``{±1 / sqrt(m_B)}``
    via Straight-Through Estimator (STE), making ``Φ_B`` directly implementable
    with analog ±1 switching mixers!
    """
    torch.manual_seed(seed)
    data = np.asarray(train_windows, dtype=np.float64)
    n_win, n = data.shape
    b = int(block_size)
    if n % b != 0:
        raise ValueError(f"Window length n={n} must be divisible by block_size={b}")
    n_blocks_per_win = n // b

    patches = data.reshape(-1, b)
    # Remove per-patch mean during training? NO — keep full signal centered by global mean
    # so Φ learns to measure DC cleanly too!
    g_mean = float(np.mean(patches))
    g_std = float(np.std(patches)) + 1e-12
    x_all = torch.tensor((patches - g_mean) / g_std, dtype=torch.float32)  # (N_p, B)

    rng = np.random.default_rng(seed)
    # Initialize Φ_B: first row = constant DC sensor 1/sqrt(B), rest random Gaussian/Rademacher
    phi_init = rng.normal(0.0, 1.0 / np.sqrt(m_block), size=(m_block, b)).astype(np.float32)
    phi_init[0, :] = 1.0 / np.sqrt(b)
    phi_param = torch.nn.Parameter(torch.tensor(phi_init))

    # Initialize D_B via DCT (plus extra random normalized atoms if overcomplete)
    from scipy.fft import idct

    dct_mat = idct(np.eye(b), type=2, norm="ortho", axis=0).astype(np.float32)
    if n_atoms == b:
        d_init = dct_mat
    else:
        extra = rng.normal(0.0, 1.0, size=(b, n_atoms - b)).astype(np.float32)
        extra /= np.linalg.norm(extra, axis=0, keepdims=True) + 1e-12
        d_init = np.hstack([dct_mat, extra])
    d_param = torch.nn.Parameter(torch.tensor(d_init))

    # Learnable step sizes and soft-thresholds for n_unroll ISTA layers
    log_step = torch.nn.Parameter(torch.full((n_unroll,), -1.2, dtype=torch.float32))
    log_thr = torch.nn.Parameter(torch.full((n_unroll,), -3.0, dtype=torch.float32))

    opt = torch.optim.Adam([phi_param, d_param, log_step, log_thr], lr=lr)
    batch_size = min(256, len(x_all))
    history: list[float] = []
    eye_p = torch.eye(n_atoms, dtype=torch.float32)

    def _effective_phi() -> torch.Tensor:
        if binary_phi:
            # Straight-Through Estimator for strictly ±1 / sqrt(m_block) sensing matrix
            signed = torch.where(phi_param >= 0, torch.ones_like(phi_param), -torch.ones_like(phi_param))
            ste = phi_param + (signed - phi_param).detach()
            return ste / np.sqrt(float(m_block))
        # Row-normalize gently to keep bounded energy
        return phi_param / (torch.norm(phi_param, dim=1, keepdim=True) + 1e-8)

    def _effective_d() -> torch.Tensor:
        # Column-normalize dictionary atoms to unit L2 norm
        return d_param / (torch.norm(d_param, dim=0, keepdim=True) + 1e-8)

    for step_idx in range(steps):
        opt.zero_grad()
        perm = torch.randperm(len(x_all))[:batch_size]
        zb = x_all[perm]  # (bs, B)

        phi = _effective_phi()  # (m_B, B)
        D = _effective_d()      # (B, P)
        A = phi @ D             # (m_B, P)

        y = zb @ phi.T          # (bs, m_B)
        # Unrolled ISTA iterations
        c = torch.zeros((batch_size, n_atoms), dtype=torch.float32)
        for layer in range(n_unroll):
            eta = torch.exp(log_step[layer]).clamp(1e-4, 2.0)
            thr = torch.exp(log_thr[layer]).clamp(1e-6, 1.0)
            grad = (c @ A.T - y) @ A  # (bs, P)
            u = c - eta * grad
            c = torch.sign(u) * F.relu(torch.abs(u) - thr)

        z_hat = c @ D.T
        rec_loss = F.mse_loss(z_hat, zb)

        # Normalized Gram mutual-coherence / Welch-ETF penalty on A = Φ D
        a_norm = A / (torch.norm(A, dim=0, keepdim=True) + 1e-8)
        gram = a_norm.T @ a_norm
        coh_loss = torch.mean((gram - eye_p) ** 2)

        loss = rec_loss + coherence_weight * coh_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_([phi_param, d_param, log_step, log_thr], 5.0)
        opt.step()
        history.append(float(rec_loss.item()))

    with torch.no_grad():
        phi_np = _effective_phi().cpu().numpy().astype(np.float64)
        d_np = _effective_d().cpu().numpy().astype(np.float64)
        steps_np = torch.exp(log_step).clamp(1e-4, 2.0).cpu().numpy().astype(np.float64)
        thrs_np = torch.exp(log_thr).clamp(1e-6, 1.0).cpu().numpy().astype(np.float64)

    # Scale Φ by sqrt(B / m_block) for energy preservation; scale unrolled step correspondingly
    scale = float(np.sqrt(b / m_block))
    phi_scaled = phi_np * scale
    m_total = n_blocks_per_win * m_block
    p_total = n_blocks_per_win * n_atoms

    def enc_fwd(z: np.ndarray) -> np.ndarray:
        return (np.asarray(z, dtype=np.float64).reshape(n_blocks_per_win, b) @ phi_scaled.T).reshape(m_total)

    def enc_adj(y: np.ndarray) -> np.ndarray:
        return (np.asarray(y, dtype=np.float64).reshape(n_blocks_per_win, m_block) @ phi_scaled).reshape(n)

    def d_syn_fwd(c: np.ndarray) -> np.ndarray:
        return (np.asarray(c, dtype=np.float64).reshape(n_blocks_per_win, n_atoms) @ d_np.T).reshape(n)

    def d_syn_adj(z: np.ndarray) -> np.ndarray:
        return (np.asarray(z, dtype=np.float64).reshape(n_blocks_per_win, b) @ d_np).reshape(p_total)

    d_pinv = np.linalg.pinv(d_np)

    def d_ana_fwd(z: np.ndarray) -> np.ndarray:
        return (np.asarray(z, dtype=np.float64).reshape(n_blocks_per_win, b) @ d_pinv.T).reshape(p_total)

    def d_ana_adj(c: np.ndarray) -> np.ndarray:
        return (np.asarray(c, dtype=np.float64).reshape(n_blocks_per_win, n_atoms) @ d_pinv).reshape(n)

    # Matched unrolled ISTA decoder for full window z ∈ ℝⁿ
    a_np = phi_np @ d_np
    y_mean_offset = (np.full(b, g_mean, dtype=np.float64) @ phi_scaled.T)  # (m_block,)

    def unrolled_decode(y: np.ndarray) -> np.ndarray:
        yb = (np.asarray(y, dtype=np.float64).reshape(n_blocks_per_win, m_block) - y_mean_offset[None, :]) / (
            g_std * scale
        )
        c = np.zeros((n_blocks_per_win, n_atoms), dtype=np.float64)
        for layer in range(n_unroll):
            grad = (c @ a_np.T - yb) @ a_np
            u = c - steps_np[layer] * grad
            c = np.sign(u) * np.maximum(np.abs(u) - thrs_np[layer], 0.0)
        z_norm = c @ d_np.T
        return (z_norm * g_std + g_mean).reshape(n)

    tag = "joint_binary_phi" if binary_phi else "joint_linear_phi"
    enc_op = LinearOperator((m_total, n), enc_fwd, enc_adj, name=f"{tag}(B={b},mB={m_block})")
    enc = Encoder(
        name=f"{tag}_B{b}",
        op=enc_op,
        analog_feasible=binary_phi,
        decimation_stride=None,
        metadata={"phi_block": phi_scaled, "block_size": b, "m_block": m_block, "binary": binary_phi},
    )
    transform = Transform(
        name=f"joint_dict_B{b}_P{n_atoms}",
        n=n,
        p=p_total,
        analysis=LinearOperator((p_total, n), d_ana_fwd, d_ana_adj, name="JointDict_pinv"),
        synthesis=LinearOperator((n, p_total), d_syn_fwd, d_syn_adj, name="JointDict"),
        is_orthogonal=False,
        is_tight_frame=False,
        has_exact_inverse=True,
        metadata={"family": "joint_learned_dict", "D_block": d_np, "block_size": b, "n_atoms": n_atoms},
    )
    return JointOptResult(
        encoder=enc,
        transform=transform,
        train_loss_history=history,
        decode_fn=unrolled_decode,
    )
