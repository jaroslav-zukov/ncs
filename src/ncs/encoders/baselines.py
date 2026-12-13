"""Reference baseline encoders: Gaussian, Rademacher, Real-DOF Fourier, and DCT."""

from __future__ import annotations

import numpy as np
from scipy.fft import dct, idct

from ncs.core.operators import LinearOperator, from_matrix
from ncs.encoders.analog import Encoder, _allocate_capped
from ncs.transforms.orthogonal import make_rfft_real_transform


def make_gaussian_encoder(n: int, m: int, seed: int = 0) -> Encoder:
    """Dense i.i.d. Gaussian sensing matrix Φ_{ij} ~ N(0, 1/m) (theoretical lower-bound baseline)."""
    if not (1 <= m < n):
        raise ValueError(f"m must satisfy 1 <= m < n={n}, got {m}")
    rng = np.random.default_rng(seed)
    phi = rng.normal(0.0, 1.0 / np.sqrt(m), size=(m, n))
    return Encoder(
        name="gaussian",
        op=from_matrix(phi, name=f"Gaussian({m}x{n})"),
        analog_feasible=False,
        metadata={"seed": seed},
    )


def make_rademacher_encoder(n: int, m: int, seed: int = 0) -> Encoder:
    """Dense i.i.d. ±1 / sqrt(m) Rademacher sensing matrix (binary universal baseline)."""
    if not (1 <= m < n):
        raise ValueError(f"m must satisfy 1 <= m < n={n}, got {m}")
    rng = np.random.default_rng(seed)
    phi = rng.choice([-1.0, 1.0], size=(m, n)).astype(np.float64) / np.sqrt(m)
    return Encoder(
        name="rademacher",
        op=from_matrix(phi, name=f"Rademacher({m}x{n})"),
        analog_feasible=False,
        metadata={"seed": seed},
    )


def make_fourier_real_encoder(
    n: int,
    m: int,
    mode: str = "multilevel",
    power_law: float = 0.75,
    seed: int = 0,
) -> Encoder:
    """Real-DOF Fourier subsampling (exactly ``m`` real scalar measurements, fixing v1 2x DOF bug).

    Modes:
      - ``uniform``: uniform random selection of m real Fourier components (scaled by sqrt(n/m)).
      - ``multilevel``: variable-density frequency sampling with exact importance weights sqrt(N_k/m_k).
      - ``lowpass``: deterministic lowest-m real Fourier modes (classic Nyquist low-pass baseline).
    """
    if not (1 <= m < n):
        raise ValueError(f"m must satisfy 1 <= m < n={n}, got {m}")
    rfft_t = make_rfft_real_transform(n)
    rng = np.random.default_rng(seed)

    if mode == "uniform":
        indices = np.sort(rng.choice(n, size=m, replace=False))
        weights = np.full(m, np.sqrt(n / m), dtype=np.float64)
    elif mode == "lowpass":
        indices = np.arange(m, dtype=int)
        weights = np.ones(m, dtype=np.float64)
    elif mode == "multilevel":
        bands = rfft_t.metadata["level_boundaries"]
        r = len(bands)
        sizes = np.array([b1 - b0 for (b0, b1) in bands], dtype=int)
        raw_w = np.array([sizes[k] * (2.0 ** (-power_law * k)) for k in range(r)], dtype=np.float64)
        if m >= r:
            base = np.minimum(np.ones(r, dtype=int), sizes)
            alloc = base + _allocate_capped(raw_w, m - int(np.sum(base)), sizes - base)
        else:
            alloc = _allocate_capped(raw_w, m, sizes)
        idx_l, w_l = [], []
        for (b0, b1), mk, nk in zip(bands, alloc, sizes):
            if mk <= 0:
                continue
            idx_l.append(np.sort(rng.choice(np.arange(b0, b1), size=int(mk), replace=False)))
            w_l.append(np.full(int(mk), np.sqrt(float(nk) / float(mk)), dtype=np.float64))
        indices = np.concatenate(idx_l)
        weights = np.concatenate(w_l)
    else:
        raise ValueError(f"Unknown fourier mode '{mode}'")

    def fwd(z: np.ndarray) -> np.ndarray:
        return rfft_t.forward(z)[indices] * weights

    def adj(y: np.ndarray) -> np.ndarray:
        buf = np.zeros(n, dtype=np.float64)
        buf[indices] = np.asarray(y, dtype=np.float64) * weights
        return rfft_t.inverse(buf)

    op = LinearOperator((m, n), fwd, adj, name=f"RealFFT_{mode}(m={m})")
    return Encoder(
        name=f"fourier_{mode}",
        op=op,
        analog_feasible=False,
        metadata={"indices": indices, "weights": weights, "mode": mode},
    )


def make_dct_encoder(
    n: int,
    m: int,
    mode: str = "multilevel",
    power_law: float = 0.75,
    seed: int = 0,
) -> Encoder:
    """Orthonormal Type-II DCT subsampling encoder (uniform, multilevel, or deterministic lowpass)."""
    if not (1 <= m < n):
        raise ValueError(f"m must satisfy 1 <= m < n={n}, got {m}")
    rng = np.random.default_rng(seed)

    if mode == "uniform":
        indices = np.sort(rng.choice(n, size=m, replace=False))
        weights = np.full(m, np.sqrt(n / m), dtype=np.float64)
    elif mode == "lowpass":
        indices = np.arange(m, dtype=int)
        weights = np.ones(m, dtype=np.float64)
    elif mode == "multilevel":
        # Dyadic bands covering [0, n)
        bands = [(0, 2)]
        k = 2
        while k < n:
            bands.append((k, min(2 * k, n)))
            k *= 2
        r = len(bands)
        sizes = np.array([b1 - b0 for (b0, b1) in bands], dtype=int)
        raw_w = np.array([sizes[j] * (2.0 ** (-power_law * j)) for j in range(r)], dtype=np.float64)
        if m >= r:
            base = np.minimum(np.ones(r, dtype=int), sizes)
            alloc = base + _allocate_capped(raw_w, m - int(np.sum(base)), sizes - base)
        else:
            alloc = _allocate_capped(raw_w, m, sizes)
        idx_l, w_l = [], []
        for (b0, b1), mk, nk in zip(bands, alloc, sizes):
            if mk <= 0:
                continue
            idx_l.append(np.sort(rng.choice(np.arange(b0, b1), size=int(mk), replace=False)))
            w_l.append(np.full(int(mk), np.sqrt(float(nk) / float(mk)), dtype=np.float64))
        indices = np.concatenate(idx_l)
        weights = np.concatenate(w_l)
    else:
        raise ValueError(f"Unknown DCT mode '{mode}'")

    def fwd(z: np.ndarray) -> np.ndarray:
        return np.asarray(dct(np.asarray(z, dtype=np.float64), type=2, norm="ortho"))[indices] * weights

    def adj(y: np.ndarray) -> np.ndarray:
        buf = np.zeros(n, dtype=np.float64)
        buf[indices] = np.asarray(y, dtype=np.float64) * weights
        return np.asarray(idct(buf, type=2, norm="ortho"), dtype=np.float64)

    op = LinearOperator((m, n), fwd, adj, name=f"DCT_{mode}(m={m})")
    return Encoder(
        name=f"dct_{mode}",
        op=op,
        analog_feasible=False,
        metadata={"indices": indices, "weights": weights, "mode": mode},
    )
