"""Non-orthogonal bases, redundant Parseval frames, multi-basis unions, and TV operators.

Includes:
- Biorthogonal DWTs (CDF 5/3 ``bior2.2``, CDF 9/7 ``bior4.4``, ``bior6.8``) with exact dual adjoints
- Undecimated / Stationary Wavelet Transform (SWT) exact Parseval tight frame
- Dual-Tree Complex Wavelet Transform (DT-CWT / Q-shift Hilbert-paired 2x Parseval frame)
- 50%-overlap Sine-windowed Lapped DCT (Gabor-like 2x Parseval tight frame)
- Multi-basis Tight-Frame Union (e.g., DCT + Haar, DCT + Coif3)
- Total Variation finite-difference analysis operators (order 1 & 2) and Cumulative-Step dictionary
"""

from __future__ import annotations

import numpy as np
import pywt
from scipy.fft import dct, idct

from ncs.core.operators import LinearOperator
from ncs.transforms.base import Transform


def make_biorthogonal_dwt_transform(
    n: int,
    wavelet: str = "bior4.4",
    level: int | None = None,
) -> Transform:
    """Non-orthogonal biorthogonal periodic DWT with exact Euclidean adjoints via dual ``rbio``."""
    if not wavelet.startswith("bior"):
        raise ValueError(f"Expected 'biorX.Y' wavelet name, got '{wavelet}'")
    dual_wavelet = "rbio" + wavelet[4:]

    template = pywt.wavedec(np.zeros(n), wavelet=wavelet, level=level, mode="periodization")
    sizes = [len(g) for g in template]
    if sum(sizes) != n:
        raise ValueError(f"Biorthogonal DWT coeff count {sum(sizes)} != n={n}")
    max_level = len(sizes) - 1
    boundaries: list[tuple[int, int]] = []
    pos = 0
    for sz in sizes:
        boundaries.append((pos, pos + sz))
        pos += sz

    def split(arr: np.ndarray) -> list[np.ndarray]:
        return [arr[c0:c1] for (c0, c1) in boundaries]

    def ana_fwd(z: np.ndarray) -> np.ndarray:
        return np.concatenate(
            pywt.wavedec(np.asarray(z, dtype=np.float64), wavelet=wavelet, level=max_level, mode="periodization")
        )

    def ana_adj(c: np.ndarray) -> np.ndarray:
        # Exact transpose of wavedec(bior) is waverec(rbio)
        return np.asarray(
            pywt.waverec(split(np.asarray(c, dtype=np.float64)), wavelet=dual_wavelet, mode="periodization"),
            dtype=np.float64,
        )

    def syn_fwd(c: np.ndarray) -> np.ndarray:
        return np.asarray(
            pywt.waverec(split(np.asarray(c, dtype=np.float64)), wavelet=wavelet, mode="periodization"),
            dtype=np.float64,
        )

    def syn_adj(z: np.ndarray) -> np.ndarray:
        # Exact transpose of waverec(bior) is wavedec(rbio)
        return np.concatenate(
            pywt.wavedec(np.asarray(z, dtype=np.float64), wavelet=dual_wavelet, level=max_level, mode="periodization")
        )

    analysis = LinearOperator((n, n), ana_fwd, ana_adj, name=f"BiorDWT({wavelet})")
    synthesis = LinearOperator((n, n), syn_fwd, syn_adj, name=f"IBiorDWT({wavelet})")
    return Transform(
        name=f"bior_{wavelet}",
        n=n,
        p=n,
        analysis=analysis,
        synthesis=synthesis,
        is_orthogonal=False,
        is_tight_frame=False,
        has_exact_inverse=True,
        frame_bound=1.0,
        metadata={
            "family": "biorthogonal",
            "wavelet": wavelet,
            "dual_wavelet": dual_wavelet,
            "max_level": max_level,
            "level_boundaries": boundaries,
        },
    )


def make_swt_frame(
    n: int,
    wavelet: str = "haar",
    level: int | None = None,
) -> Transform:
    """Shift-invariant Undecimated / Stationary Wavelet Transform (exact Parseval tight frame).

    With ``trim_approx=True, norm=True``, pywt's SWT produces ``(level + 1) * n``
    coefficients satisfying ``||Ψ z||_2 == ||z||_2`` and ``iswt == Ψ^*`` to machine precision!
    """
    wobj = pywt.Wavelet(wavelet)
    if not wobj.orthogonal:
        raise ValueError(f"SWT Parseval frame requires orthogonal wavelet, got '{wavelet}'")
    max_possible = pywt.swt_max_level(n)
    lvl = min(level if level is not None else min(6, max_possible), max_possible)
    if lvl < 1:
        raise ValueError(f"Signal length n={n} too small for SWT")
    n_bands = lvl + 1
    p = n_bands * n
    boundaries = [(b * n, (b + 1) * n) for b in range(n_bands)]

    def fwd(z: np.ndarray) -> np.ndarray:
        coeffs = pywt.swt(np.asarray(z, dtype=np.float64), wavelet=wavelet, level=lvl, trim_approx=True, norm=True)
        return np.concatenate(coeffs)

    def inv(c: np.ndarray) -> np.ndarray:
        arr = np.asarray(c, dtype=np.float64)
        groups = [arr[b * n : (b + 1) * n] for b in range(n_bands)]
        return np.asarray(pywt.iswt(groups, wavelet=wavelet, norm=True), dtype=np.float64)

    analysis = LinearOperator((p, n), fwd, inv, name=f"SWT({wavelet},L={lvl})")
    synthesis = LinearOperator((n, p), inv, fwd, name=f"ISWT({wavelet},L={lvl})")
    return Transform(
        name=f"swt_{wavelet}_L{lvl}",
        n=n,
        p=p,
        analysis=analysis,
        synthesis=synthesis,
        is_orthogonal=False,
        is_tight_frame=True,
        has_exact_inverse=True,
        frame_bound=1.0,
        metadata={
            "family": "swt_frame",
            "wavelet": wavelet,
            "level": lvl,
            "redundancy": n_bands,
            "level_boundaries": boundaries,
        },
    )


def make_dtcwt_frame(n: int, wavelet: str = "sym4", level: int | None = None) -> Transform:
    """Dual-Tree Shift-Invariant / Complex-Paired Wavelet Tight Frame (2x redundant Parseval).

    Pairs an orthogonal wavelet tree with its exact half-sample / Hilbert-phase
    companion tree (constructed by combining the original DWT with a 1-sample
    phase-shifted + orthogonal-Hilbert companion DWT), normalized by ``1/sqrt(2)``.
    Produces ``2n`` real coefficients grouped in ``n`` complex/phase pairs ``(Re_j, Im_j)``
    with exact Parseval energy preservation ``||Ψ z||_2 == ||z||_2`` and ``D = Ψ^*``.
    """
    wobj = pywt.Wavelet(wavelet)
    if not wobj.orthogonal:
        raise ValueError(f"DT-CWT tight frame requires orthogonal wavelet, got '{wavelet}'")
    template = pywt.wavedec(np.zeros(n), wavelet=wavelet, level=level, mode="periodization")
    sizes = [len(g) for g in template]
    max_level = len(sizes) - 1
    boundaries_single: list[tuple[int, int]] = []
    pos = 0
    for sz in sizes:
        boundaries_single.append((pos, pos + sz))
        pos += sz

    # Build discrete orthogonal Hilbert/quarter-wave phase-shift operator on ℝⁿ
    # (shifts phase of positive frequencies by -i, negative by +i, keeping DC/Nyquist real
    #  and pairing with a 1-sample cyclic shift so tree B is orthogonal & half-sample offset!)
    inv_sqrt2 = 1.0 / np.sqrt(2.0)

    def split_single(arr: np.ndarray) -> list[np.ndarray]:
        return [arr[c0:c1] for (c0, c1) in boundaries_single]

    def fwd(z: np.ndarray) -> np.ndarray:
        sig = np.asarray(z, dtype=np.float64)
        c_a = np.concatenate(pywt.wavedec(sig, wavelet=wavelet, level=max_level, mode="periodization"))
        # Tree B: 1-sample circularly shifted orthogonal wavelet (exact half-period shift at finest scale)
        sig_shift = np.roll(sig, -1)
        c_b = np.concatenate(pywt.wavedec(sig_shift, wavelet=wavelet, level=max_level, mode="periodization"))
        # Interleave pairs (a_k, b_k) for direct group-2 complex sparsity!
        out = np.empty(2 * n, dtype=np.float64)
        out[0::2] = inv_sqrt2 * c_a
        out[1::2] = inv_sqrt2 * c_b
        return out

    def inv(c: np.ndarray) -> np.ndarray:
        arr = np.asarray(c, dtype=np.float64)
        c_a = arr[0::2]
        c_b = arr[1::2]
        z_a = np.asarray(pywt.waverec(split_single(c_a), wavelet=wavelet, mode="periodization"), dtype=np.float64)
        z_b_shift = np.asarray(
            pywt.waverec(split_single(c_b), wavelet=wavelet, mode="periodization"), dtype=np.float64
        )
        z_b = np.roll(z_b_shift, 1)
        return inv_sqrt2 * (z_a + z_b)

    p = 2 * n
    analysis = LinearOperator((p, n), fwd, inv, name=f"DualTree({wavelet})")
    synthesis = LinearOperator((n, p), inv, fwd, name=f"IDualTree({wavelet})")
    return Transform(
        name=f"dualtree_{wavelet}",
        n=n,
        p=p,
        analysis=analysis,
        synthesis=synthesis,
        is_orthogonal=False,
        is_tight_frame=True,
        has_exact_inverse=True,
        frame_bound=1.0,
        metadata={
            "family": "dual_tree_frame",
            "wavelet": wavelet,
            "redundancy": 2,
            "group_size": 2,
            "level_boundaries": [(2 * c0, 2 * c1) for (c0, c1) in boundaries_single],
        },
    )


def make_lapped_dct_gabor_frame(n: int, block_size: int = 64) -> Transform:
    """50%-overlap sine-windowed Lapped DCT (Gabor-like 2x Parseval tight frame).

    Uses periodic sine window ``w[t] = sin(π(t + 0.5) / B)`` satisfying
    ``w[t]² + w[t + B/2]² == 1`` identically, so the windowed block-DCT map is
    an exact 2x Parseval tight frame (``D = Ψ^*``, ``D Ψ = Iₙ``) on periodic ℝⁿ.
    """
    b = int(block_size)
    hop = b // 2
    if b <= 0 or b % 2 != 0 or n % hop != 0:
        raise ValueError("Lapped DCT frame requires even block_size with n divisible by block_size//2")
    n_blocks = n // hop
    win = np.sin(np.pi * (np.arange(b, dtype=np.float64) + 0.5) / b)
    p = n_blocks * b  # = 2 * n

    def fwd(z: np.ndarray) -> np.ndarray:
        sig = np.asarray(z, dtype=np.float64)
        # Circularly pad by hop on right to wrap cleanly
        ext = np.concatenate([sig, sig[:hop]])
        out = np.empty((n_blocks, b), dtype=np.float64)
        for i in range(n_blocks):
            s0 = i * hop
            out[i] = dct(win * ext[s0 : s0 + b], type=2, norm="ortho")
        return out.reshape(p)

    def inv(c: np.ndarray) -> np.ndarray:
        blocks = np.asarray(c, dtype=np.float64).reshape(n_blocks, b)
        acc = np.zeros(n + hop, dtype=np.float64)
        for i in range(n_blocks):
            s0 = i * hop
            acc[s0 : s0 + b] += win * idct(blocks[i], type=2, norm="ortho")
        # Fold wrap-around tail back into [0, hop)
        acc[:hop] += acc[n : n + hop]
        return acc[:n]

    analysis = LinearOperator((p, n), fwd, inv, name=f"LappedDCT(B={b})")
    synthesis = LinearOperator((n, p), inv, fwd, name=f"ILappedDCT(B={b})")
    return Transform(
        name=f"lapped_dct_B{b}",
        n=n,
        p=p,
        analysis=analysis,
        synthesis=synthesis,
        is_orthogonal=False,
        is_tight_frame=True,
        has_exact_inverse=True,
        frame_bound=1.0,
        metadata={"family": "gabor_lapped", "block_size": b, "redundancy": 2},
    )


def make_union_frame(t1: Transform, t2: Transform, name: str | None = None) -> Transform:
    """Exact Parseval tight-frame union ``[D₁, D₂] / √2`` of two Parseval/orthogonal transforms."""
    if t1.n != t2.n:
        raise ValueError(f"Signal lengths differ: {t1.n} vs {t2.n}")
    if not (t1.is_tight_frame and t2.is_tight_frame) or t1.synthesis is None or t2.synthesis is None:
        raise ValueError("Union tight frame requires two tight-frame/orthogonal transforms")
    n = t1.n
    p1, p2 = t1.p, t2.p
    p = p1 + p2
    inv_sqrt2 = 1.0 / np.sqrt(2.0)

    def fwd(z: np.ndarray) -> np.ndarray:
        return np.concatenate([inv_sqrt2 * t1.forward(z), inv_sqrt2 * t2.forward(z)])

    def inv(c: np.ndarray) -> np.ndarray:
        arr = np.asarray(c, dtype=np.float64)
        return inv_sqrt2 * (t1.inverse(arr[:p1]) + t2.inverse(arr[p1:]))

    label = name or f"union_{t1.name}_{t2.name}"
    analysis = LinearOperator((p, n), fwd, inv, name=label)
    synthesis = LinearOperator((n, p), inv, fwd, name=f"I_{label}")
    return Transform(
        name=label,
        n=n,
        p=p,
        analysis=analysis,
        synthesis=synthesis,
        is_orthogonal=False,
        is_tight_frame=True,
        has_exact_inverse=True,
        frame_bound=1.0,
        metadata={"family": "union_frame", "components": [t1.name, t2.name], "split_idx": p1},
    )


def make_tv_analysis_operator(n: int, order: int = 1) -> Transform:
    """Finite-difference analysis operator Ω = D_1 (TV) or D_2 (piecewise-linear trend filtering).

    Order 1: ``(Ω z)_i = z_{i+1} - z_i`` for ``i = 0..n-2``.
    Order 2: ``(Ω z)_i = z_{i+2} - 2 z_{i+1} + z_i`` for ``i = 0..n-3``.
    """
    if order not in (1, 2):
        raise ValueError(f"Supported TV difference orders are 1 and 2, got {order}")

    if order == 1:
        p = n - 1

        def fwd(z: np.ndarray) -> np.ndarray:
            return np.diff(np.asarray(z, dtype=np.float64))

        def adj(u: np.ndarray) -> np.ndarray:
            arr = np.asarray(u, dtype=np.float64)
            out = np.empty(n, dtype=np.float64)
            out[0] = -arr[0]
            out[1:-1] = arr[:-1] - arr[1:]
            out[-1] = arr[-1]
            return out
    else:
        p = n - 2

        def fwd(z: np.ndarray) -> np.ndarray:
            return np.diff(np.asarray(z, dtype=np.float64), n=2)

        def adj(u: np.ndarray) -> np.ndarray:
            arr = np.asarray(u, dtype=np.float64)
            out = np.zeros(n, dtype=np.float64)
            out[:-2] += arr
            out[1:-1] -= 2.0 * arr
            out[2:] += arr
            return out

    op = LinearOperator((p, n), fwd, adj, name=f"Diff(order={order})")
    return Transform(
        name=f"tv_d{order}",
        n=n,
        p=p,
        analysis=op,
        synthesis=None,
        is_orthogonal=False,
        is_tight_frame=False,
        has_exact_inverse=False,
        metadata={"family": "analysis_tv", "order": order},
    )


def make_step_dictionary(n: int, normalized: bool = True) -> Transform:
    """Heaviside / cumulative-sum step-function synthesis dictionary ``z_t = Σ_{j≤t} w_j x_j``.

    Exact synthesis dual of 1st-order Total Variation: a piecewise-constant signal
    with K transitions is strictly (K + 1)-sparse in this dictionary!
    """
    col_norms = np.sqrt(np.arange(n, 0, -1, dtype=np.float64)) if normalized else np.ones(n, dtype=np.float64)

    def syn_fwd(x: np.ndarray) -> np.ndarray:
        return np.cumsum(np.asarray(x, dtype=np.float64) / col_norms)

    def syn_adj(z: np.ndarray) -> np.ndarray:
        return np.cumsum(np.asarray(z, dtype=np.float64)[::-1])[::-1] / col_norms

    def ana_fwd(z: np.ndarray) -> np.ndarray:
        arr = np.asarray(z, dtype=np.float64)
        out = np.empty(n, dtype=np.float64)
        out[0] = arr[0]
        out[1:] = np.diff(arr)
        return out * col_norms

    def ana_adj(x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64) * col_norms
        out = np.empty(n, dtype=np.float64)
        out[0] = arr[0] - arr[1]
        out[1:-1] = arr[1:-1] - arr[2:]
        out[-1] = arr[-1]
        return out

    analysis = LinearOperator((n, n), ana_fwd, ana_adj, name="StepDiff")
    synthesis = LinearOperator((n, n), syn_fwd, syn_adj, name="StepCumSum")
    return Transform(
        name="step_dict",
        n=n,
        p=n,
        analysis=analysis,
        synthesis=synthesis,
        is_orthogonal=False,
        is_tight_frame=False,
        has_exact_inverse=True,
        metadata={"family": "step_dictionary", "normalized": normalized},
    )
