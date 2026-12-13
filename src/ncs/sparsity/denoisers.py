"""Signal and coefficient denoisers for proximal splitting, PnP-ADMM, and D-AMP.

Includes Condat's (2013) exact O(n) 1-D Total Variation proximal operator,
soft / weighted-soft / group-soft thresholding, and transform-domain shrinkage.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pywt


def soft_threshold(x: np.ndarray, threshold: float | np.ndarray) -> np.ndarray:
    """Elementwise soft thresholding prox_{λ ||·||₁}(x)."""
    arr = np.asarray(x, dtype=np.float64)
    return np.sign(arr) * np.maximum(np.abs(arr) - threshold, 0.0)


def group_soft_threshold(x: np.ndarray, threshold: float, group_size: int = 4) -> np.ndarray:
    """Block/group ℓ₂,₁ proximal operator (ideal for quaternion 4-tuples / complex pairs)."""
    arr = np.asarray(x, dtype=np.float64)
    n = arr.size
    if n % group_size != 0:
        raise ValueError(f"Length {n} not divisible by group_size={group_size}")
    g = arr.reshape(-1, group_size)
    norms = np.linalg.norm(g, axis=1, keepdims=True)
    scale = np.maximum(1.0 - threshold / np.maximum(norms, 1e-15), 0.0)
    return (g * scale).reshape(n)


def tv1d_denoise(y: np.ndarray, lam: float) -> np.ndarray:
    """Exact O(n) 1-D Total Variation proximal operator (Condat, 2013).

    Solves:
        arg min_{x ∈ ℝⁿ}  0.5 * ||x - y||₂² + lam * Σ_{i=0}^{n-2} |x_{i+1} - x_i|.

    Reference:
        Laurent Condat, "A Direct Algorithm for 1-D Total Variation Denoising",
        IEEE Signal Processing Letters 20(11), 1054–1057, 2013.
    """
    sig = np.asarray(y, dtype=np.float64)
    n = sig.size
    if n <= 1 or lam <= 0.0:
        return sig.copy()

    x = np.empty(n, dtype=np.float64)
    k = 0
    k0 = 0
    k_minus = 0
    k_plus = 0
    v_min = sig[0] - lam
    v_max = sig[0] + lam
    u_min = lam
    u_max = -lam
    two_lam = 2.0 * lam

    while True:
        if k == n - 1:
            if u_min < 0.0:
                x[k0 : k_minus + 1] = v_min
                k = k0 = k_minus = k_plus = k_minus + 1
                v_min = sig[k]
                v_max = sig[k] + two_lam
                u_min = lam
                u_max = -lam
            elif u_max > 0.0:
                x[k0 : k_plus + 1] = v_max
                k = k0 = k_minus = k_plus = k_plus + 1
                v_min = sig[k] - two_lam
                v_max = sig[k]
                u_min = lam
                u_max = -lam
            else:
                val = v_min + u_min / (k - k0 + 1)
                x[k0 : n] = val
                break
            if k == n - 1:
                x[n - 1] = sig[n - 1]
                # Final single-element check already handled cleanly if loop continues
                # Actually break only when k0 == n - 1 and processed:
                if k0 == n - 1:
                    # Single trailing element gets its boundary-clamped value
                    if u_min < 0.0:
                        x[n - 1] = v_min
                    elif u_max > 0.0:
                        x[n - 1] = v_max
                    else:
                        x[n - 1] = v_min + u_min
                    break
            continue

        yk1 = sig[k + 1]
        u_min += yk1 - v_min
        u_max += yk1 - v_max

        if u_min < -lam:
            x[k0 : k_minus + 1] = v_min
            k = k0 = k_minus = k_plus = k_minus + 1
            v_min = sig[k]
            v_max = sig[k] + two_lam
            u_min = lam
            u_max = -lam
        elif u_max > lam:
            x[k0 : k_plus + 1] = v_max
            k = k0 = k_minus = k_plus = k_plus + 1
            v_min = sig[k] - two_lam
            v_max = sig[k]
            u_min = lam
            u_max = -lam
        else:
            k += 1
            if u_min >= lam:
                v_min += (u_min - lam) / (k - k0 + 1)
                u_min = lam
                k_minus = k
            if u_max <= -lam:
                v_max += (u_max + lam) / (k - k0 + 1)
                u_max = -lam
                k_plus = k

    return x


def make_tv_denoiser(scale: float = 1.0) -> Callable[[np.ndarray, float], np.ndarray]:
    """Return a noise-level-adaptive TV denoiser ``D(z, sigma)`` for D-AMP / PnP."""

    def denoise(z: np.ndarray, sigma: float) -> np.ndarray:
        return tv1d_denoise(z, lam=max(scale * float(sigma), 0.0))

    return denoise


def make_swt_denoiser(
    wavelet: str = "haar",
    level: int | None = None,
    scale: float = 1.5,
) -> Callable[[np.ndarray, float], np.ndarray]:
    """Return a shift-invariant undecimated wavelet (SWT) soft-threshold denoiser."""

    def denoise(z: np.ndarray, sigma: float) -> np.ndarray:
        sig = np.asarray(z, dtype=np.float64)
        n = sig.size
        max_lvl = pywt.swt_max_level(n)
        lvl = min(level if level is not None else max_lvl, max_lvl)
        if lvl < 1:
            return sig.copy()
        coeffs = pywt.swt(sig, wavelet, level=lvl, trim_approx=True, norm=True)
        # Keep coarsest approximation untouched; soft-threshold detail levels
        thr = scale * float(sigma)
        out_coeffs = [coeffs[0]] + [soft_threshold(d, thr) for d in coeffs[1:]]
        return np.asarray(pywt.iswt(out_coeffs, wavelet, norm=True), dtype=np.float64)

    return denoise


def make_wavelet_denoiser(
    wavelet: str = "coif3",
    scale: float = 1.5,
) -> Callable[[np.ndarray, float], np.ndarray]:
    """Return an orthogonal DWT soft-threshold denoiser ``D(z, sigma)``."""

    def denoise(z: np.ndarray, sigma: float) -> np.ndarray:
        sig = np.asarray(z, dtype=np.float64)
        coeffs = pywt.wavedec(sig, wavelet, mode="periodization")
        thr = scale * float(sigma)
        out_coeffs = [coeffs[0]] + [soft_threshold(d, thr) for d in coeffs[1:]]
        return np.asarray(pywt.waverec(out_coeffs, wavelet, mode="periodization"), dtype=np.float64)

    return denoise
