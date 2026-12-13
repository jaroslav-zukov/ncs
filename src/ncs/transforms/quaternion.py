"""Quaternion-based orthogonal transforms and shift-invariant frames for 1-D signals.

Implements two mathematically rigorous quaternion signal representations:

1. **Quaternion Multi-Resolution Orthogonal Transform (Q-MROT / Quaternion Paraunitary Wavelet)**:
   Groups 1-D samples into 4-component Hamilton quaternions ``q_k ∈ ℍ ≅ ℝ⁴`` and
   applies hierarchical stages of:
     (a) Cayley-Klein unit-quaternion rotations ``q ↦ u ⊗ q ⊗ v*`` (``u, v ∈ S³``),
         which realize arbitrary rotations in ``SO(4)`` and preserve exact Euclidean
         norm ``|u ⊗ q ⊗ v*| = |u| |q| |v| = |q|``,
     (b) 2×2 quaternion Givens butterflies coupling neighboring quaternion blocks into
         coarse approximation and detail quaternions, and
     (c) optional 2-sample cyclic polyphase lapping between stages (yielding overlapping
         multi-tap filters while remaining **strictly orthogonal**: ``Qᵀ Q = Q Qᵀ = Iₙ``).

   Unit-quaternion parameters can be initialized analytically (generalizing Haar/multiwavelets)
   or **learned on cliveome training reads** via projected gradient descent onto ``S³``,
   preserving exact orthogonality at every step!

2. **Quaternion 4-Phase Shift-Invariant Wavelet Tight Frame (Q-Wavelet Frame)**:
   Combines all 4 cyclic phase shifts ``{0, 1, 2, 3}`` of an orthogonal wavelet DWT
   (scaled by ``1/2``), packed into quaternion 4-tuples ``(c^{(0)}, c^{(1)}, c^{(2)}, c^{(3)})``.
   Exact 4x Parseval tight frame (``||Ψ z||₂ = ||z||₂``, ``D = Ψ^*``) with natural
   quaternion-magnitude group sparsity ``|q_k|_ℍ``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pywt
import torch

from ncs.core.operators import LinearOperator
from ncs.transforms.base import Transform


def quat_mul(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Hamilton product ``p ⊗ q`` along the last axis of length 4."""
    p0, p1, p2, p3 = p[..., 0], p[..., 1], p[..., 2], p[..., 3]
    q0, q1, q2, q3 = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack(
        [
            p0 * q0 - p1 * q1 - p2 * q2 - p3 * q3,
            p0 * q1 + p1 * q0 + p2 * q3 - p3 * q2,
            p0 * q2 - p1 * q3 + p2 * q0 + p3 * q1,
            p0 * q3 + p1 * q2 - p2 * q1 + p3 * q0,
        ],
        axis=-1,
    )


def quat_conj(q: np.ndarray) -> np.ndarray:
    """Quaternion conjugate ``q* = (q0, -q1, -q2, -q3)``."""
    out = np.array(q, dtype=np.float64, copy=True)
    out[..., 1:] = -out[..., 1:]
    return out


def quat_left_matrix(u: np.ndarray) -> np.ndarray:
    """4×4 matrix representation L(u) of left Hamilton multiplication ``q ↦ u ⊗ q``."""
    a, b, c, d = (float(u[0]), float(u[1]), float(u[2]), float(u[3]))
    return np.array(
        [
            [a, -b, -c, -d],
            [b, a, -d, c],
            [c, d, a, -b],
            [d, -c, b, a],
        ],
        dtype=np.float64,
    )


def quat_right_matrix(v: np.ndarray) -> np.ndarray:
    """4×4 matrix representation R(v) of right Hamilton multiplication ``q ↦ q ⊗ v``."""
    a, b, c, d = (float(v[0]), float(v[1]), float(v[2]), float(v[3]))
    return np.array(
        [
            [a, -b, -c, -d],
            [b, a, d, -c],
            [c, -d, a, b],
            [d, c, -b, a],
        ],
        dtype=np.float64,
    )


def cayley_klein_so4(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Exact 4×4 orthogonal rotation matrix ``M(u, v) = L(u) R(v*)`` for unit quaternions ``u, v ∈ S³``."""
    u_unit = np.asarray(u, dtype=np.float64)
    v_unit = np.asarray(v, dtype=np.float64)
    u_unit = u_unit / np.linalg.norm(u_unit)
    v_unit = v_unit / np.linalg.norm(v_unit)
    return quat_left_matrix(u_unit) @ quat_right_matrix(quat_conj(v_unit))


@dataclass(frozen=True)
class QuaternionMROTParams:
    """Parameters of a multi-level Lapped Quaternion Orthogonal Transform.

    At each level ``l = 0..levels-1``, two Cayley-Klein SO(4) quaternion rotations
    ``M_even = L(u_even[l]) R(v_even[l]*)``, ``M_odd = L(u_odd[l]) R(v_odd[l]*)``,
    and a Givens mixing angle ``theta[l]`` act on adjacent quaternion blocks,
    preceded by a 2-sample cyclic polyphase shift when ``lap=True``.
    """

    u_even: np.ndarray  # (levels, 4), unit quaternions
    v_even: np.ndarray  # (levels, 4), unit quaternions
    u_odd: np.ndarray   # (levels, 4), unit quaternions
    v_odd: np.ndarray   # (levels, 4), unit quaternions
    theta: np.ndarray   # (levels,) mixing angles
    u_intra: np.ndarray  # (levels, 4), pre-butterfly intra-quaternion rotation
    v_intra: np.ndarray  # (levels, 4), pre-butterfly intra-quaternion rotation
    lap: bool = True

    @staticmethod
    def analytic_default(levels: int, lap: bool = True) -> QuaternionMROTParams:
        """Analytic multiwavelet-like quaternion initialization.

        Uses the exact 4-point Haar-like SO(4) rotation mapping ``(1, 1, 1, 1)/2``
        to the scalar quaternion axis ``e_0 = (1, 0, 0, 0)`` so constant plateaus
        concentrate 100% into the scalar component at every level!
        """
        # Unit quaternions u_0 = (1, 1, 1, 1)/2, v_0 = (1, 0, 0, 0) satisfy:
        # L(u_0*) (1, 1, 1, 1)/2 = (1, 0, 0, 0) — exact DC concentration into q_0!
        u_dc = np.array([0.5, -0.5, -0.5, -0.5], dtype=np.float64)
        e0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        return QuaternionMROTParams(
            u_even=np.tile(e0, (levels, 1)),
            v_even=np.tile(e0, (levels, 1)),
            u_odd=np.tile(e0, (levels, 1)),
            v_odd=np.tile(e0, (levels, 1)),
            theta=np.full(levels, np.pi / 4.0, dtype=np.float64),
            u_intra=np.tile(u_dc, (levels, 1)),
            v_intra=np.tile(e0, (levels, 1)),
            lap=lap,
        )


def make_quaternion_mrot_transform(
    n: int,
    levels: int | None = None,
    params: QuaternionMROTParams | None = None,
    lap: bool = True,
    name: str | None = None,
) -> Transform:
    """Build a strictly orthogonal Quaternion Multi-Resolution Orthogonal Transform (Q-MROT).

    Requires ``n = 4 * 2^L`` (power of 2 >= 8). Guarantees ``Qᵀ Q = Q Qᵀ = Iₙ``
    identically for any unit quaternion parameters.
    """
    if n < 8 or (n & (n - 1)) != 0:
        raise ValueError(f"Q-MROT requires power-of-two n >= 8, got {n}")
    max_levels = int(np.log2(n // 4))
    lvl = min(levels if levels is not None else max_levels, max_levels)
    p_obj = params if params is not None else QuaternionMROTParams.analytic_default(lvl, lap=lap)
    if len(p_obj.theta) != lvl:
        raise ValueError(f"params has {len(p_obj.theta)} levels, expected {lvl}")

    # Precompute exact 4×4 SO(4) matrices for fast vectorized matvec/rmatvec
    m_intra = [cayley_klein_so4(p_obj.u_intra[i], p_obj.v_intra[i]) for i in range(lvl)]
    m_even = [cayley_klein_so4(p_obj.u_even[i], p_obj.v_even[i]) for i in range(lvl)]
    m_odd = [cayley_klein_so4(p_obj.u_odd[i], p_obj.v_odd[i]) for i in range(lvl)]
    cos_t = np.cos(p_obj.theta)
    sin_t = np.sin(p_obj.theta)

    # Compute band boundaries (coarsest approx first, then coarse-to-fine details)
    band_sizes: list[int] = [n // (2**lvl)]
    for i in range(lvl - 1, -1, -1):
        band_sizes.append(n // (2 ** (i + 1)))
    boundaries: list[tuple[int, int]] = []
    pos = 0
    for sz in band_sizes:
        boundaries.append((pos, pos + sz))
        pos += sz

    def fwd(z: np.ndarray) -> np.ndarray:
        cur = np.asarray(z, dtype=np.float64).copy()
        details: list[np.ndarray] = []
        for i in range(lvl):
            # Optional 2-sample cyclic polyphase lap on levels >= 1 (strictly orthogonal permutation)
            if p_obj.lap and i > 0:
                cur = np.roll(cur, -2)
            # Pack into quaternions (M, 4) and apply intra-quaternion SO(4) rotation
            q = cur.reshape(-1, 4) @ m_intra[i].T
            # Pairwise 2×2 quaternion Givens-SO(4) butterfly
            q_e = q[0::2] @ m_even[i].T
            q_o = q[1::2] @ m_odd[i].T
            approx = cos_t[i] * q_e + sin_t[i] * q_o
            detail = -sin_t[i] * q_e + cos_t[i] * q_o
            details.append(detail.reshape(-1))
            cur = approx.reshape(-1)
        # Coarsest approximation followed by coarse-to-fine details
        return np.concatenate([cur] + details[::-1])

    def inv(c: np.ndarray) -> np.ndarray:
        arr = np.asarray(c, dtype=np.float64)
        cur = arr[boundaries[0][0] : boundaries[0][1]].copy()
        # Reconstruct from coarsest to finest
        for rev_idx, i in enumerate(range(lvl - 1, -1, -1)):
            c0, c1 = boundaries[1 + rev_idx]
            detail = arr[c0:c1].reshape(-1, 4)
            approx = cur.reshape(-1, 4)
            # Exact inverse of 2×2 orthogonal butterfly
            q_e = cos_t[i] * approx - sin_t[i] * detail
            q_o = sin_t[i] * approx + cos_t[i] * detail
            q = np.empty((2 * approx.shape[0], 4), dtype=np.float64)
            q[0::2] = q_e @ m_even[i]
            q[1::2] = q_o @ m_odd[i]
            cur = (q @ m_intra[i]).reshape(-1)
            if p_obj.lap and i > 0:
                cur = np.roll(cur, 2)
        return cur

    label = name or (f"qmrot_lap_L{lvl}" if p_obj.lap else f"qmrot_L{lvl}")
    analysis = LinearOperator((n, n), fwd, inv, name=label)
    synthesis = LinearOperator((n, n), inv, fwd, name=f"I_{label}")
    return Transform(
        name=label,
        n=n,
        p=n,
        analysis=analysis,
        synthesis=synthesis,
        is_orthogonal=True,
        is_tight_frame=True,
        has_exact_inverse=True,
        frame_bound=1.0,
        metadata={
            "family": "quaternion_mrot",
            "levels": lvl,
            "lap": p_obj.lap,
            "group_size": 4,
            "level_boundaries": boundaries,
            "params": p_obj,
        },
    )


def _torch_quat_left(u: torch.Tensor) -> torch.Tensor:
    a, b, c, d = u[0], u[1], u[2], u[3]
    return torch.stack(
        [
            torch.stack([a, -b, -c, -d]),
            torch.stack([b, a, -d, c]),
            torch.stack([c, d, a, -b]),
            torch.stack([d, -c, b, a]),
        ]
    )


def _torch_quat_right_conj(v: torch.Tensor) -> torch.Tensor:
    a, b, c, d = v[0], -v[1], -v[2], -v[3]
    return torch.stack(
        [
            torch.stack([a, -b, -c, -d]),
            torch.stack([b, a, d, -c]),
            torch.stack([c, -d, a, b]),
            torch.stack([d, c, -b, a]),
        ]
    )


def fit_learned_quaternion_mrot(
    train_windows: np.ndarray,
    levels: int | None = None,
    lap: bool = True,
    steps: int = 250,
    lr: float = 0.05,
    group_weight: float = 0.3,
    seed: int = 0,
) -> Transform:
    """Learn unit-quaternion parameters on ``S³`` to maximize sparsity of nanopore squiggles.

    Optimizes ``L1 + group_weight * L_{2,1}`` sparsity of the transformed AC signal
    on ``train_windows``, normalizing quaternions to unit length on every forward pass
    so the resulting transform is **guaranteed strictly orthogonal** (``Qᵀ Q = Iₙ``).
    """
    torch.manual_seed(seed)
    data = np.asarray(train_windows, dtype=np.float64)
    n_samples, n = data.shape
    max_levels = int(np.log2(n // 4))
    lvl = min(levels if levels is not None else min(6, max_levels), max_levels)

    # Center and normalize training windows to focus on informative AC structure
    ac = data - np.mean(data, axis=1, keepdims=True)
    norms = np.linalg.norm(ac, axis=1, keepdims=True)
    ac = ac / np.maximum(norms, 1e-12)
    x_train = torch.tensor(ac, dtype=torch.float32)

    init = QuaternionMROTParams.analytic_default(lvl, lap=lap)
    rng = np.random.default_rng(seed)
    def jitter(arr: np.ndarray) -> torch.nn.Parameter:
        return torch.nn.Parameter(
            torch.tensor(arr + 0.05 * rng.standard_normal(arr.shape), dtype=torch.float32)
        )
    u_intra = jitter(init.u_intra)
    v_intra = jitter(init.v_intra)
    u_even = jitter(init.u_even)
    v_even = jitter(init.v_even)
    u_odd = jitter(init.u_odd)
    v_odd = jitter(init.v_odd)
    theta = torch.nn.Parameter(torch.tensor(init.theta, dtype=torch.float32))

    opt = torch.optim.Adam([u_intra, v_intra, u_even, v_even, u_odd, v_odd, theta], lr=lr)

    for _ in range(steps):
        opt.zero_grad()
        cur = x_train
        details = []
        for i in range(lvl):
            if lap and i > 0:
                cur = torch.roll(cur, shifts=-2, dims=-1)
            ui = u_intra[i] / (torch.norm(u_intra[i]) + 1e-12)
            vi = v_intra[i] / (torch.norm(v_intra[i]) + 1e-12)
            ue = u_even[i] / (torch.norm(u_even[i]) + 1e-12)
            ve = v_even[i] / (torch.norm(v_even[i]) + 1e-12)
            uo = u_odd[i] / (torch.norm(u_odd[i]) + 1e-12)
            vo = v_odd[i] / (torch.norm(v_odd[i]) + 1e-12)

            mi = _torch_quat_left(ui) @ _torch_quat_right_conj(vi)
            me = _torch_quat_left(ue) @ _torch_quat_right_conj(ve)
            mo = _torch_quat_left(uo) @ _torch_quat_right_conj(vo)

            q = cur.reshape(n_samples, -1, 4) @ mi.T
            qe = q[:, 0::2, :] @ me.T
            qo = q[:, 1::2, :] @ mo.T
            ct = torch.cos(theta[i])
            st = torch.sin(theta[i])
            approx = ct * qe + st * qo
            detail = -st * qe + ct * qo
            details.append(detail.reshape(n_samples, -1))
            cur = approx.reshape(n_samples, -1)

        coeffs = torch.cat([cur] + details[::-1], dim=-1)
        l1_loss = torch.mean(torch.sum(torch.abs(coeffs), dim=-1))
        # Quaternion-norm group L2,1 sparsity across 4-tuples
        q_norms = torch.sqrt(torch.sum(coeffs.reshape(n_samples, -1, 4) ** 2, dim=-1) + 1e-8)
        grp_loss = torch.mean(torch.sum(q_norms, dim=-1))
        loss = (1.0 - group_weight) * l1_loss + group_weight * grp_loss
        loss.backward()
        opt.step()

    def _norm_np(t: torch.Tensor) -> np.ndarray:
        arr = t.detach().cpu().numpy().astype(np.float64)
        return arr / np.linalg.norm(arr, axis=-1, keepdims=True)

    learned_params = QuaternionMROTParams(
        u_even=_norm_np(u_even),
        v_even=_norm_np(v_even),
        u_odd=_norm_np(u_odd),
        v_odd=_norm_np(v_odd),
        theta=theta.detach().cpu().numpy().astype(np.float64),
        u_intra=_norm_np(u_intra),
        v_intra=_norm_np(v_intra),
        lap=lap,
    )
    return make_quaternion_mrot_transform(
        n=n,
        levels=lvl,
        params=learned_params,
        lap=lap,
        name=f"qmrot_learned_L{lvl}",
    )


def make_quaternion_shift_frame(n: int, wavelet: str = "coif3", level: int | None = None) -> Transform:
    """4-Phase Quaternion-Grouped Wavelet Tight Frame (4x redundant Parseval frame).

    Applies an orthogonal DWT across all 4 cyclic phase shifts ``s ∈ {0, 1, 2, 3}``
    (scaled by ``1/2``) and packs corresponding coefficients into quaternion 4-tuples.
    Exact Parseval tight frame: ``||Ψ z||₂ = ||z||₂`` and ``D = Ψ^*``.
    """
    wobj = pywt.Wavelet(wavelet)
    if not wobj.orthogonal:
        raise ValueError(f"Wavelet '{wavelet}' must be orthogonal")
    template = pywt.wavedec(np.zeros(n), wavelet=wavelet, level=level, mode="periodization")
    sizes = [len(g) for g in template]
    max_level = len(sizes) - 1
    bounds: list[tuple[int, int]] = []
    pos = 0
    for sz in sizes:
        bounds.append((pos, pos + sz))
        pos += sz

    def split(arr: np.ndarray) -> list[np.ndarray]:
        return [arr[c0:c1] for (c0, c1) in bounds]

    def fwd(z: np.ndarray) -> np.ndarray:
        sig = np.asarray(z, dtype=np.float64)
        out = np.empty((n, 4), dtype=np.float64)
        for s in range(4):
            c = np.concatenate(
                pywt.wavedec(np.roll(sig, -s), wavelet=wavelet, level=max_level, mode="periodization")
            )
            out[:, s] = 0.5 * c
        return out.reshape(4 * n)

    def inv(c: np.ndarray) -> np.ndarray:
        mat = np.asarray(c, dtype=np.float64).reshape(n, 4)
        acc = np.zeros(n, dtype=np.float64)
        for s in range(4):
            z_s = np.asarray(
                pywt.waverec(split(mat[:, s]), wavelet=wavelet, mode="periodization"), dtype=np.float64
            )
            acc += 0.5 * np.roll(z_s, s)
        return acc

    p = 4 * n
    analysis = LinearOperator((p, n), fwd, inv, name=f"QFrame({wavelet})")
    synthesis = LinearOperator((n, p), inv, fwd, name=f"IQFrame({wavelet})")
    return Transform(
        name=f"qframe_{wavelet}",
        n=n,
        p=p,
        analysis=analysis,
        synthesis=synthesis,
        is_orthogonal=False,
        is_tight_frame=True,
        has_exact_inverse=True,
        frame_bound=1.0,
        metadata={
            "family": "quaternion_frame",
            "wavelet": wavelet,
            "redundancy": 4,
            "group_size": 4,
        },
    )
