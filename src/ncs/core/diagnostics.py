"""Coherence, Babel function, local coherence, and empirical RIP diagnostics."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from ncs.core.operators import LinearOperator


def column_mutual_coherence(A: np.ndarray) -> float:
    """Standard compressive sensing mutual coherence of sensing matrix A ∈ ℂ^{m×p}.

    Defined as:
        μ(A) = max_{i ≠ j} |⟨a_i, a_j⟩| / (‖a_i‖₂ ‖a_j‖₂) ∈ [0, 1].

    Columns with near-zero norm (< 1e-12) signal a blind-spot / nullspace atom;
    in that case this function returns ``1.0`` (worst possible coherence).
    """
    mat = np.asarray(A)
    if mat.ndim != 2:
        raise ValueError(f"Expected 2-D matrix, got {mat.shape}")
    norms = np.linalg.norm(mat, axis=0)
    if np.any(norms < 1e-12):
        return 1.0
    normed = mat / norms[None, :]
    gram = np.abs(normed.conj().T @ normed)
    np.fill_diagonal(gram, 0.0)
    return float(np.max(gram))


def column_norm_stats(A: np.ndarray) -> dict[str, float]:
    """Summary statistics of column norms of A (detects blind-spot atoms)."""
    norms = np.linalg.norm(np.asarray(A), axis=0)
    mean_norm = float(np.mean(norms))
    return {
        "min_col_norm": float(np.min(norms)),
        "p05_col_norm": float(np.quantile(norms, 0.05)),
        "median_col_norm": float(np.median(norms)),
        "max_col_norm": float(np.max(norms)),
        "zero_col_fraction": float(np.mean(norms < 1e-10 * max(mean_norm, 1.0))),
        "condition_ratio": float(np.max(norms) / max(float(np.min(norms)), 1e-12)),
    }


def welch_lower_bound(m: int, p: int) -> float:
    """Welch bound: μ(A) ≥ sqrt((p - m) / (m * (p - 1))) for any A ∈ ℝ^{m×p}, p > m."""
    if p <= m:
        return 0.0
    return float(np.sqrt((p - m) / (m * (p - 1))))


def babel_function(A: np.ndarray, k: int) -> float:
    """Cumulative coherence (Babel function) μ₁(k) of Tropp (2004).

    μ₁(k) = max_i  max_{|Λ|=k, i∉Λ}  Σ_{j∈Λ} |⟨a_i, a_j⟩| / (‖a_i‖₂ ‖a_j‖₂).

    If μ₁(k) + μ₁(k - 1) < 1, OMP and ℓ₁ minimization guarantee exact recovery
    of every k-sparse signal.
    """
    mat = np.asarray(A)
    p = mat.shape[1]
    if k < 1 or k >= p:
        raise ValueError(f"k must satisfy 1 <= k < {p}, got {k}")
    norms = np.linalg.norm(mat, axis=0)
    if np.any(norms < 1e-12):
        return float(k)
    normed = mat / norms[None, :]
    gram = np.abs(normed.conj().T @ normed)
    np.fill_diagonal(gram, 0.0)
    # Sum of k largest off-diagonal entries per row
    part = np.partition(gram, p - k, axis=1)[:, p - k :]
    return float(np.max(np.sum(part, axis=1)))


def transform_coherence(U: np.ndarray) -> float:
    """Orthonormal basis pair coherence μ(U) = n * max_{i,j} |U_{ij}|² ∈ [1, n].

    For an n × n unitary/orthogonal change-of-basis matrix U = Φ_full Ψ⁻¹:
    - μ(U) = 1 is maximally incoherent (e.g., Fourier vs spikes, Hadamard vs spikes).
    - μ(U) = n is maximally coherent (e.g., identity).
    """
    mat = np.asarray(U)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"Expected square unitary/orthogonal matrix, got {mat.shape}")
    n = mat.shape[0]
    return float(n * np.max(np.abs(mat) ** 2))


def local_coherence_matrix(
    U: np.ndarray,
    row_bands: Sequence[tuple[int, int]],
    col_bands: Sequence[tuple[int, int]],
) -> np.ndarray:
    """Adcock-Hansen-Poon local coherence matrix μ_{N,M}(k, l).

    For each row band k = [r_start, r_end) and column scale l = [c_start, c_end):
        μ(k, l) = sqrt(max_{i∈B_k, j∈S_l} |U_{ij}|² * max_{i∈B_k, all j} |U_{ij}|²).
    """
    abs_sq = np.abs(np.asarray(U)) ** 2
    out = np.zeros((len(row_bands), len(col_bands)), dtype=float)
    for kb, (r0, r1) in enumerate(row_bands):
        row_block = abs_sq[r0:r1, :]
        if row_block.size == 0:
            continue
        row_max = float(np.max(row_block))
        for lb, (c0, c1) in enumerate(col_bands):
            sub = abs_sq[r0:r1, c0:c1]
            sub_max = float(np.max(sub)) if sub.size > 0 else 0.0
            out[kb, lb] = float(np.sqrt(sub_max * row_max))
    return out


def empirical_isometry(
    op: LinearOperator,
    vector_sampler: Callable[[np.random.Generator], np.ndarray],
    n_trials: int = 200,
    seed: int = 0,
) -> dict[str, float]:
    """Estimate empirical isometry / Model-RIP constants over sampled vectors.

    Measures the distribution of energy ratios r = ‖A x‖₂² / ‖x‖₂².
    """
    rng = np.random.default_rng(seed)
    ratios = np.empty(n_trials, dtype=float)
    for t in range(n_trials):
        x = vector_sampler(rng)
        x_energy = float(np.sum(np.abs(x) ** 2))
        if x_energy < 1e-15:
            ratios[t] = 1.0
            continue
        y = op.matvec(x)
        y_energy = float(np.sum(np.abs(y) ** 2))
        ratios[t] = y_energy / x_energy

    return {
        "mean_ratio": float(np.mean(ratios)),
        "std_ratio": float(np.std(ratios)),
        "min_ratio": float(np.min(ratios)),
        "max_ratio": float(np.max(ratios)),
        "p05_ratio": float(np.quantile(ratios, 0.05)),
        "p95_ratio": float(np.quantile(ratios, 0.95)),
        "empirical_delta": float(np.max(np.abs(ratios - 1.0))),
        "conditioning": float(np.max(ratios) / max(float(np.min(ratios)), 1e-12)),
    }
