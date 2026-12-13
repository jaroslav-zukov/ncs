"""Full-read arbitrary-length windowing and overlap-add (COLA) stitching.

Supports two mathematically distinct acquisition regimes:
1. **Block windowing** (``reconstruct_full_read_blocks``): partitions an
   arbitrary-length read ``z ∈ ℝ^L`` into non-overlapping blocks of length ``n``
   (with reflect padding on the final tail block). Exact for global block
   encoders (Gaussian, Hadamard, learned dense Φ, block autoencoders).
2. **Overlap-Add COLA windowing** (``reconstruct_full_read_ola``): decomposes
   ``z`` into 50%-overlapping windows blended with a strict partition-of-unity
   periodic Hann synthesis window ``w[t] = sin²(π(t + 0.5)/n)``. For streaming
   analog encoders (decimation, integrate-and-dump, FIR+decimation, random
   demodulator), overlapping reconstruction windows read directly from slices
   of ONE shared measurement stream, eliminating block-boundary artifacts at
   zero extra measurement cost!
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


def cola_hann_window(n: int) -> np.ndarray:
    """Periodic Hann window satisfying exact 50%-overlap COLA: ``w[t] + w[t + n/2] == 1``."""
    if n <= 0 or n % 2 != 0:
        raise ValueError(f"COLA Hann window requires positive even n, got {n}")
    t = np.arange(n, dtype=np.float64)
    return np.sin(np.pi * (t + 0.5) / n) ** 2


def pad_signal_reflect(signal: np.ndarray, pad_left: int, pad_right: int) -> np.ndarray:
    """Reflect-pad a 1-D signal safely even when padding exceeds signal length."""
    sig = np.asarray(signal, dtype=np.float64)
    if sig.ndim != 1:
        raise ValueError(f"Expected 1-D signal, got shape {sig.shape}")
    if pad_left == 0 and pad_right == 0:
        return sig.copy()
    mode = "reflect" if len(sig) > max(pad_left, pad_right) else "edge"
    return np.pad(sig, (pad_left, pad_right), mode=mode)


@dataclass(frozen=True)
class FullReadResult:
    """Result of arbitrary-length full-read reconstruction."""

    reconstructed: np.ndarray
    original_length: int
    window_size: int
    n_windows: int
    total_measurements: int
    effective_rate: float


def reconstruct_full_read_blocks(
    signal: np.ndarray,
    window_size: int,
    block_fn: Callable[[np.ndarray], tuple[np.ndarray, int]],
) -> FullReadResult:
    """Reconstruct an arbitrary-length read using non-overlapping length-``window_size`` blocks.

    Args:
        signal: 1-D signal of arbitrary length ``L``.
        window_size: Block length ``n``.
        block_fn: Callable ``block (n,) -> (reconstructed_block (n,), m_used)``.
    """
    sig = np.asarray(signal, dtype=np.float64)
    orig_len = int(sig.size)
    n = int(window_size)
    if orig_len == 0:
        raise ValueError("signal must be non-empty")
    if n <= 0:
        raise ValueError("window_size must be positive")

    n_blocks = int(np.ceil(orig_len / n))
    pad_right = n_blocks * n - orig_len
    padded = pad_signal_reflect(sig, 0, pad_right)

    out = np.empty_like(padded)
    total_m = 0
    for b in range(n_blocks):
        s0 = b * n
        rec_b, m_b = block_fn(padded[s0 : s0 + n])
        out[s0 : s0 + n] = rec_b
        total_m += int(m_b)

    return FullReadResult(
        reconstructed=out[:orig_len],
        original_length=orig_len,
        window_size=n,
        n_windows=n_blocks,
        total_measurements=total_m,
        effective_rate=float(total_m / orig_len),
    )


def reconstruct_full_read_ola(
    signal: np.ndarray,
    window_size: int,
    window_fn: Callable[[np.ndarray], np.ndarray],
    total_measurements: int,
) -> FullReadResult:
    """Reconstruct an arbitrary-length read with 50%-overlap COLA Hann stitching.

    Pads both ends by ``hop = window_size // 2`` (plus tail alignment) so every
    original sample in ``[0, L)`` is covered by exactly two half-overlapped
    windows whose synthesis weights sum identically to 1.

    Note: ``total_measurements`` must reflect the true measurement budget of the
    underlying encoder (e.g. for a shared streaming analog encoder of rate ``ρ``,
    ``total_measurements ≈ ρ * L``; for independent overlapping block encoders,
    pass the true sum across all windows).
    """
    sig = np.asarray(signal, dtype=np.float64)
    orig_len = int(sig.size)
    n = int(window_size)
    if n <= 0 or n % 2 != 0:
        raise ValueError(f"OLA requires positive even window_size, got {n}")
    hop = n // 2

    # Pad left by hop and right by at least hop so padded length = hop * (n_windows + 1)
    pad_left = hop
    min_total = orig_len + 2 * hop
    n_hops = int(np.ceil(min_total / hop))
    padded_len = n_hops * hop
    pad_right = padded_len - orig_len - pad_left

    padded = pad_signal_reflect(sig, pad_left, pad_right)
    n_windows = n_hops - 1
    win = cola_hann_window(n)

    acc = np.zeros(padded_len, dtype=np.float64)
    weight_sum = np.zeros(padded_len, dtype=np.float64)

    for b in range(n_windows):
        s0 = b * hop
        rec_w = np.asarray(window_fn(padded[s0 : s0 + n]), dtype=np.float64)
        acc[s0 : s0 + n] += win * rec_w
        weight_sum[s0 : s0 + n] += win

    # On [pad_left : pad_left + orig_len], weight_sum is identically 1.0
    valid_slice = slice(pad_left, pad_left + orig_len)
    reconstructed = acc[valid_slice] / weight_sum[valid_slice]

    return FullReadResult(
        reconstructed=reconstructed,
        original_length=orig_len,
        window_size=n,
        n_windows=n_windows,
        total_measurements=int(total_measurements),
        effective_rate=float(total_measurements / orig_len),
    )


def reconstruct_stream_ola(
    signal: np.ndarray,
    window_size: int,
    decimation_factor: int,
    encode_stream_fn: Callable[[np.ndarray], np.ndarray],
    reconstruct_window_from_y: Callable[[np.ndarray], np.ndarray],
) -> FullReadResult:
    """True zero-overhead streaming analog encode + 50%-overlap COLA decode.

    For shift-local analog encoders with stride ``q`` (e.g. every-q-th sample,
    integrate-and-dump over blocks of ``q``, or causal/aligned FIR + q-decimation):
      1. The encoder runs ONCE on the padded read, producing ONE continuous
         measurement stream ``Y`` of length ``padded_len // q``.
      2. Each 50%-overlapped reconstruction window (aligned to multiples of ``q``)
         slices its own local measurements ``Y[b*hop_y : b*hop_y + m_win]`` with
         ZERO duplicate measurements!
      3. Reconstructed windows are blended via exact COLA Hann weights.

    Requires ``(window_size // 2) % decimation_factor == 0`` so window hops align
    exactly with the analog sampling grid.
    """
    sig = np.asarray(signal, dtype=np.float64)
    orig_len = int(sig.size)
    n = int(window_size)
    q = int(decimation_factor)
    hop = n // 2
    if n % 2 != 0 or hop % q != 0:
        raise ValueError(
            f"Streaming OLA requires even window_size with (window_size//2) divisible by q={q}; got n={n}"
        )

    pad_left = hop
    min_total = orig_len + 2 * hop
    n_hops = int(np.ceil(min_total / hop))
    padded_len = n_hops * hop
    pad_right = padded_len - orig_len - pad_left
    padded = pad_signal_reflect(sig, pad_left, pad_right)

    # Single analog acquisition pass across the entire read!
    y_stream = np.asarray(encode_stream_fn(padded), dtype=np.float64)
    m_win = n // q
    hop_y = hop // q
    n_windows = n_hops - 1
    win = cola_hann_window(n)

    acc = np.zeros(padded_len, dtype=np.float64)
    weight_sum = np.zeros(padded_len, dtype=np.float64)
    for b in range(n_windows):
        y_slice = y_stream[b * hop_y : b * hop_y + m_win]
        rec_w = np.asarray(reconstruct_window_from_y(y_slice), dtype=np.float64)
        s0 = b * hop
        acc[s0 : s0 + n] += win * rec_w
        weight_sum[s0 : s0 + n] += win

    valid_slice = slice(pad_left, pad_left + orig_len)
    reconstructed = acc[valid_slice] / weight_sum[valid_slice]
    # True physical measurements covering [0, orig_len) is ceil(orig_len / q)
    true_m = int(np.ceil(orig_len / q))

    return FullReadResult(
        reconstructed=reconstructed,
        original_length=orig_len,
        window_size=n,
        n_windows=n_windows,
        total_measurements=true_m,
        effective_rate=float(true_m / orig_len),
    )
