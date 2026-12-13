"""Orthogonal fast transforms: DWT, DCT, DST, Real-DOF Fourier, and Fast Walsh-Hadamard."""

from __future__ import annotations

import numpy as np
import pywt
from scipy.fft import dct, dst, idct, idst

from ncs.core.operators import LinearOperator
from ncs.sparsity.projections import dyadic_level_boundaries
from ncs.transforms.base import Transform


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _fwht_natural(x: np.ndarray) -> np.ndarray:
    """In-place-style fast O(n log n) orthonormal Walsh-Hadamard transform (natural order)."""
    arr = np.array(x, dtype=np.float64, copy=True)
    n = arr.size
    if not _is_power_of_two(n):
        raise ValueError(f"FWHT requires power-of-two length, got {n}")
    h = 1
    while h < n:
        reshaped = arr.reshape(-1, 2 * h)
        a = reshaped[:, :h].copy()
        b = reshaped[:, h:]
        reshaped[:, :h] = a + b
        reshaped[:, h:] = a - b
        h *= 2
    arr /= np.sqrt(n)
    return arr


def _sequency_permutation(n: int) -> np.ndarray:
    """Exact bit-reversal + Gray-code map from natural Hadamard order to sequency order.

    In sequency order, row k has exactly k sign changes across [0, n-1].
    """
    bits = int(np.log2(n))
    k = np.arange(n, dtype=np.int64)
    # Gray code g = k ^ (k >> 1), then bit-reverse `bits` bits to get natural Hadamard index
    gray = k ^ (k >> 1)
    rev = np.zeros_like(gray)
    for b in range(bits):
        rev = (rev << 1) | ((gray >> b) & 1)
    return rev


def fwht_sequency(x: np.ndarray) -> np.ndarray:
    """Orthonormal O(n log n) sequency-ordered Walsh-Hadamard transform (self-adjoint up to permutation)."""
    n = x.size
    perm = _sequency_permutation(n)
    return _fwht_natural(x)[perm]


def ifwht_sequency(c: np.ndarray) -> np.ndarray:
    """Exact inverse/adjoint of ``fwht_sequency``."""
    n = c.size
    perm = _sequency_permutation(n)
    buf = np.empty(n, dtype=np.float64)
    buf[perm] = c
    return _fwht_natural(buf)


def get_orthogonal_wavelets() -> list[str]:
    """Return all discrete orthogonal wavelets available in PyWavelets."""
    return [w for w in pywt.wavelist(kind="discrete") if pywt.Wavelet(w).orthogonal]


def make_dwt_transform(n: int, wavelet: str = "coif3", level: int | None = None) -> Transform:
    """Orthogonal periodic DWT with full dyadic tree metadata."""
    wobj = pywt.Wavelet(wavelet)
    if not wobj.orthogonal:
        raise ValueError(f"Wavelet '{wavelet}' is not orthogonal")

    template = pywt.wavedec(np.zeros(n), wavelet=wavelet, level=level, mode="periodization")
    group_sizes = [len(g) for g in template]
    if sum(group_sizes) != n:
        raise ValueError(
            f"Periodization DWT for n={n}, wavelet='{wavelet}' produced {sum(group_sizes)} coeffs != {n}"
        )
    root_count = group_sizes[0]
    max_level = len(group_sizes) - 1
    boundaries = dyadic_level_boundaries(root_count, max_level)

    def fwd(z: np.ndarray) -> np.ndarray:
        return np.concatenate(
            pywt.wavedec(np.asarray(z, dtype=np.float64), wavelet=wavelet, level=max_level, mode="periodization")
        )

    def inv(c: np.ndarray) -> np.ndarray:
        arr = np.asarray(c, dtype=np.float64)
        groups = [arr[c0:c1] for (c0, c1) in boundaries]
        return np.asarray(pywt.waverec(groups, wavelet=wavelet, mode="periodization"), dtype=np.float64)

    analysis = LinearOperator((n, n), fwd, inv, name=f"DWT({wavelet})")
    synthesis = LinearOperator((n, n), inv, fwd, name=f"IDWT({wavelet})")
    return Transform(
        name=f"dwt_{wavelet}",
        n=n,
        p=n,
        analysis=analysis,
        synthesis=synthesis,
        is_orthogonal=True,
        is_tight_frame=True,
        has_exact_inverse=True,
        frame_bound=1.0,
        metadata={
            "family": "dwt",
            "wavelet": wavelet,
            "root_count": root_count,
            "max_level": max_level,
            "level_boundaries": boundaries,
            "supports_tree_sparsity": True,
            "dec_len": wobj.dec_len,
            "vanishing_moments": wobj.vanishing_moments_psi,
        },
    )


def make_dct_transform(n: int) -> Transform:
    """Orthonormal Type-II DCT (naturally reflect-symmetric at window boundaries)."""

    def fwd(z: np.ndarray) -> np.ndarray:
        return np.asarray(dct(np.asarray(z, dtype=np.float64), type=2, norm="ortho"), dtype=np.float64)

    def inv(c: np.ndarray) -> np.ndarray:
        return np.asarray(idct(np.asarray(c, dtype=np.float64), type=2, norm="ortho"), dtype=np.float64)

    analysis = LinearOperator((n, n), fwd, inv, name="DCT-II")
    synthesis = LinearOperator((n, n), inv, fwd, name="IDCT-II")
    # Dyadic frequency bands for multilevel analysis
    bands = _dyadic_freq_bands(n)
    return Transform(
        name="dct",
        n=n,
        p=n,
        analysis=analysis,
        synthesis=synthesis,
        is_orthogonal=True,
        is_tight_frame=True,
        has_exact_inverse=True,
        frame_bound=1.0,
        metadata={"family": "harmonic", "level_boundaries": bands},
    )


def make_dst_transform(n: int) -> Transform:
    """Orthonormal Type-II DST."""

    def fwd(z: np.ndarray) -> np.ndarray:
        return np.asarray(dst(np.asarray(z, dtype=np.float64), type=2, norm="ortho"), dtype=np.float64)

    def inv(c: np.ndarray) -> np.ndarray:
        return np.asarray(idst(np.asarray(c, dtype=np.float64), type=2, norm="ortho"), dtype=np.float64)

    analysis = LinearOperator((n, n), fwd, inv, name="DST-II")
    synthesis = LinearOperator((n, n), inv, fwd, name="IDST-II")
    return Transform(
        name="dst",
        n=n,
        p=n,
        analysis=analysis,
        synthesis=synthesis,
        is_orthogonal=True,
        is_tight_frame=True,
        has_exact_inverse=True,
        frame_bound=1.0,
        metadata={"family": "harmonic", "level_boundaries": _dyadic_freq_bands(n)},
    )


def make_rfft_real_transform(n: int) -> Transform:
    """Real-valued orthonormal n-DOF Fourier basis (fixes complex 2x DOF mismatch).

    Ordering for even n:
        [DC, Re(F_1), Im(F_1), ..., Re(F_{n/2-1}), Im(F_{n/2-1}), Nyquist]
    with interior components scaled by sqrt(2) so ``||Ψ z||_2 == ||z||_2`` exactly.
    """
    if n % 2 != 0:
        raise ValueError(f"make_rfft_real_transform requires even n, got {n}")
    sqrt2 = np.sqrt(2.0)
    half = n // 2

    def fwd(z: np.ndarray) -> np.ndarray:
        f = np.fft.rfft(np.asarray(z, dtype=np.float64), norm="ortho")
        out = np.empty(n, dtype=np.float64)
        out[0] = f[0].real
        out[1 : n - 1 : 2] = sqrt2 * f[1:half].real
        out[2 : n - 1 : 2] = sqrt2 * f[1:half].imag
        out[n - 1] = f[half].real
        return out

    def inv(c: np.ndarray) -> np.ndarray:
        arr = np.asarray(c, dtype=np.float64)
        f = np.empty(half + 1, dtype=np.complex128)
        f[0] = arr[0]
        f[1:half] = (arr[1 : n - 1 : 2] + 1j * arr[2 : n - 1 : 2]) / sqrt2
        f[half] = arr[n - 1]
        return np.asarray(np.fft.irfft(f, n=n, norm="ortho"), dtype=np.float64)

    analysis = LinearOperator((n, n), fwd, inv, name="RealFFT")
    synthesis = LinearOperator((n, n), inv, fwd, name="IRealFFT")
    return Transform(
        name="rfft_real",
        n=n,
        p=n,
        analysis=analysis,
        synthesis=synthesis,
        is_orthogonal=True,
        is_tight_frame=True,
        has_exact_inverse=True,
        frame_bound=1.0,
        metadata={"family": "harmonic", "level_boundaries": _dyadic_freq_bands(n)},
    )


def make_wht_transform(n: int) -> Transform:
    """Fast O(n log n) orthonormal sequency-ordered Walsh-Hadamard transform."""
    if not _is_power_of_two(n):
        raise ValueError(f"WHT requires power-of-two n, got {n}")
    perm = _sequency_permutation(n)

    def fwd(z: np.ndarray) -> np.ndarray:
        return _fwht_natural(z)[perm]

    def inv(c: np.ndarray) -> np.ndarray:
        buf = np.empty(n, dtype=np.float64)
        buf[perm] = c
        return _fwht_natural(buf)

    analysis = LinearOperator((n, n), fwd, inv, name="WHT-seq")
    synthesis = LinearOperator((n, n), inv, fwd, name="IWHT-seq")
    return Transform(
        name="wht",
        n=n,
        p=n,
        analysis=analysis,
        synthesis=synthesis,
        is_orthogonal=True,
        is_tight_frame=True,
        has_exact_inverse=True,
        frame_bound=1.0,
        metadata={"family": "sequency", "level_boundaries": _dyadic_freq_bands(n)},
    )


def _dyadic_freq_bands(n: int) -> list[tuple[int, int]]:
    """Partition [0, n) into dyadic frequency/sequency bands."""
    if _is_power_of_two(n) and n >= 2:
        bands = [(0, 2)]
        k = 2
        while k < n:
            bands.append((k, 2 * k))
            k *= 2
        return bands
    edges = np.linspace(0, n, 9, dtype=int)
    return [(int(edges[i]), int(edges[i + 1])) for i in range(len(edges) - 1)]
