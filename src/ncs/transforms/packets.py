"""Corpus-optimal Wavelet Packet best-basis selection (strictly non-oracle).

Selects ONE fixed orthonormal Wavelet Packet basis tree on training squiggles
using Coifman-Wickerhauser dynamic programming, then reuses that fixed basis
at test time without needing access to the ground-truth test signal.
"""

from __future__ import annotations

import numpy as np
import pywt

from ncs.core.operators import LinearOperator
from ncs.transforms.base import Transform


def _additive_cost(coeffs: np.ndarray, cost: str = "l1") -> float:
    """Strictly additive Coifman-Wickerhauser cost function across subbands.

    Note: Classical Shannon entropy on normalized probabilities is only additive
    when computed on unnormalized ``-Σ c_i² log(c_i²)`` (after normalizing the
    WHOLE signal to unit ℓ₂ norm once at the root!). We normalize each training
    signal at the root so both ``shannon`` and ``l1`` are strictly additive.
    """
    if cost == "l1":
        return float(np.sum(np.abs(coeffs)))
    if cost == "shannon":
        e = coeffs**2
        e = e[e > 1e-15]
        return float(-np.sum(e * np.log(e)))
    raise ValueError(f"Unsupported WP cost '{cost}' (choose 'l1' or 'shannon')")


def fit_corpus_wavelet_packet_transform(
    train_windows: np.ndarray,
    wavelet: str = "coif3",
    max_level: int = 6,
    cost: str = "l1",
) -> Transform:
    """Learn a single orthonormal Wavelet Packet basis on ``train_windows``."""
    data = np.asarray(train_windows, dtype=np.float64)
    if data.ndim != 2:
        raise ValueError(f"Expected 2-D train_windows (N, n), got {data.shape}")
    n_samples, n = data.shape
    wobj = pywt.Wavelet(wavelet)
    if not wobj.orthogonal:
        raise ValueError(f"Wavelet '{wavelet}' must be orthogonal")

    max_lvl = min(max_level, int(np.log2(n)))
    # Accumulate additive costs across all training windows (centered & unit-normalized)
    node_costs: dict[str, float] = {}
    for i in range(n_samples):
        sig = data[i] - np.mean(data[i])
        norm = float(np.linalg.norm(sig))
        if norm > 1e-12:
            sig = sig / norm
        wp = pywt.WaveletPacket(data=sig, wavelet=wavelet, mode="periodization", maxlevel=max_lvl)
        for lvl in range(1, max_lvl + 1):
            for node in wp.get_level(lvl, "natural"):
                node_costs[node.path] = node_costs.get(node.path, 0.0) + _additive_cost(
                    node.data, cost=cost
                )

    def best_subtree(path: str, lvl: int) -> tuple[float, list[str]]:
        c_here = node_costs[path]
        if lvl >= max_lvl:
            return c_here, [path]
        c_l, leaves_l = best_subtree(path + "a", lvl + 1)
        c_r, leaves_r = best_subtree(path + "d", lvl + 1)
        if c_here <= c_l + c_r:
            return c_here, [path]
        return c_l + c_r, leaves_l + leaves_r

    _, leaves_a = best_subtree("a", 1)
    _, leaves_d = best_subtree("d", 1)
    leaf_paths = sorted(leaves_a + leaves_d)
    return make_wavelet_packet_transform(n=n, wavelet=wavelet, leaf_paths=leaf_paths, max_level=max_lvl)


def make_wavelet_packet_transform(
    n: int,
    wavelet: str,
    leaf_paths: list[str],
    max_level: int,
) -> Transform:
    """Build an orthonormal Wavelet Packet transform from a fixed list of leaf paths."""
    sorted_paths = sorted(leaf_paths)
    # Verify exact partition of ℝⁿ
    template_wp = pywt.WaveletPacket(
        data=np.zeros(n), wavelet=wavelet, mode="periodization", maxlevel=max_level
    )
    sizes = [len(template_wp[p].data) for p in sorted_paths]
    if sum(sizes) != n:
        raise ValueError(f"WP leaf paths sum to {sum(sizes)} != n={n}")

    boundaries: list[tuple[int, int]] = []
    pos = 0
    for sz in sizes:
        boundaries.append((pos, pos + sz))
        pos += sz

    def fwd(z: np.ndarray) -> np.ndarray:
        wp = pywt.WaveletPacket(
            data=np.asarray(z, dtype=np.float64),
            wavelet=wavelet,
            mode="periodization",
            maxlevel=max_level,
        )
        return np.concatenate([wp[p].data for p in sorted_paths])

    def inv(c: np.ndarray) -> np.ndarray:
        arr = np.asarray(c, dtype=np.float64)
        wp = pywt.WaveletPacket(
            data=None, wavelet=wavelet, mode="periodization", maxlevel=max_level
        )
        for p, (c0, c1) in zip(sorted_paths, boundaries):
            wp[p] = arr[c0:c1]
        return np.asarray(wp.reconstruct(update=False), dtype=np.float64)[:n]

    analysis = LinearOperator((n, n), fwd, inv, name=f"WP({wavelet})")
    synthesis = LinearOperator((n, n), inv, fwd, name=f"IWP({wavelet})")
    return Transform(
        name=f"wp_{wavelet}",
        n=n,
        p=n,
        analysis=analysis,
        synthesis=synthesis,
        is_orthogonal=True,
        is_tight_frame=True,
        has_exact_inverse=True,
        frame_bound=1.0,
        metadata={
            "family": "wavelet_packet",
            "wavelet": wavelet,
            "leaf_paths": sorted_paths,
            "max_level": max_level,
            "level_boundaries": boundaries,
        },
    )
