"""Structured sparsity projections for model-based compressive sensing.

Includes:
- Plain hard thresholding (k-sparsity)
- Vectorized exact Cartis-Thompson (2013) tree projection in O(n k) time
- Group / block hard thresholding (for quaternion 4-tuples, complex pairs, blocks)
- Sparsity-in-levels projection (Adcock-Hansen-Poon model)
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def hard_threshold(x: np.ndarray, k: int) -> np.ndarray:
    """Best k-sparse approximation in ℓ₂ (retains k largest-magnitude entries)."""
    arr = np.asarray(x, dtype=np.float64)
    n = arr.size
    if k <= 0:
        return np.zeros_like(arr)
    if k >= n:
        return arr.copy()
    idx = np.argpartition(np.abs(arr), n - k)[n - k :]
    out = np.zeros_like(arr)
    out[idx] = arr[idx]
    return out


def group_hard_threshold(x: np.ndarray, k_groups: int, group_size: int = 4) -> np.ndarray:
    """Best group-sparse approximation retaining ``k_groups`` contiguous groups."""
    arr = np.asarray(x, dtype=np.float64)
    n = arr.size
    if n % group_size != 0:
        raise ValueError(f"Length {n} not divisible by group_size={group_size}")
    n_groups = n // group_size
    if k_groups <= 0:
        return np.zeros_like(arr)
    if k_groups >= n_groups:
        return arr.copy()
    reshaped = arr.reshape(n_groups, group_size)
    energies = np.sum(reshaped**2, axis=1)
    top = np.argpartition(energies, n_groups - k_groups)[n_groups - k_groups :]
    out = np.zeros_like(reshaped)
    out[top] = reshaped[top]
    return out.reshape(n)


def level_sparse_projection(
    x: np.ndarray,
    level_sparsities: Sequence[int],
    level_boundaries: Sequence[tuple[int, int]],
) -> np.ndarray:
    """Project onto the Adcock-Hansen-Poon sparsity-in-levels model ``M_s``."""
    arr = np.asarray(x, dtype=np.float64)
    out = np.zeros_like(arr)
    for s_l, (c0, c1) in zip(level_sparsities, level_boundaries):
        if s_l <= 0 or c1 <= c0:
            continue
        seg = arr[c0:c1]
        if s_l >= seg.size:
            out[c0:c1] = seg
        else:
            idx = np.argpartition(np.abs(seg), seg.size - s_l)[seg.size - s_l :]
            out[c0 + idx] = seg[idx]
    return out


def estimate_level_sparsities(
    coeff_matrix: np.ndarray,
    level_boundaries: Sequence[tuple[int, int]],
    total_k: int,
) -> np.ndarray:
    """Estimate optimal integer sparsity-in-levels allocation ``(s_1, ..., s_r)`` on a training corpus.

    Selects the top ``total_k`` coefficients per training sample and averages the
    per-level support counts, rounded via largest-remainder subject to level capacities.
    """
    coeffs = np.asarray(coeff_matrix, dtype=np.float64)
    n_samples, n = coeffs.shape
    capacities = np.array([c1 - c0 for c0, c1 in level_boundaries], dtype=int)
    if total_k >= n:
        return capacities.copy()

    counts = np.zeros(len(level_boundaries), dtype=np.float64)
    for i in range(n_samples):
        row = np.abs(coeffs[i])
        top_idx = np.argpartition(row, n - total_k)[n - total_k :]
        mask = np.zeros(n, dtype=bool)
        mask[top_idx] = True
        for b, (c0, c1) in enumerate(level_boundaries):
            counts[b] += float(np.sum(mask[c0:c1]))
    raw = counts / max(n_samples, 1)
    alloc = np.minimum(np.floor(raw).astype(int), capacities)
    deficit = int(total_k - np.sum(alloc))
    if deficit > 0:
        frac = raw - np.floor(raw)
        for idx in np.argsort(-frac):
            avail = int(capacities[idx] - alloc[idx])
            if avail <= 0:
                continue
            take = min(avail, deficit)
            alloc[idx] += take
            deficit -= take
            if deficit == 0:
                break
    return alloc


def dyadic_level_boundaries(root_count: int, max_level: int) -> list[tuple[int, int]]:
    """Return half-open slice intervals ``[(c0, c1), ...]`` for pywt periodization DWT."""
    bounds: list[tuple[int, int]] = []
    start = 0
    for level in range(max_level + 1):
        size = root_count if level == 0 else root_count * (2 ** (level - 1))
        bounds.append((start, start + size))
        start += size
    return bounds


def exact_tree_projection(
    flat_coeffs: np.ndarray,
    k: int,
    root_count: int,
    max_level: int,
) -> np.ndarray:
    """Vectorized exact Cartis & Thompson (2013) tree-k-sparse projection.

    Finds the connected rooted subtree (or rooted forest across ``root_count``
    scaling roots) of size ``k`` maximizing ``Σ_{i ∈ T} c_i²`` in O(n k) time.

    Tree topology matches periodization-mode ``pywt.wavedec``:
    - Level 0 (approximation): ``root_count`` roots ``r ∈ [0, root_count)``.
    - Level 1 (coarsest detail): ``root_count`` nodes; root ``r`` has unique child ``r``.
    - Level j ≥ 2: ``root_count * 2^{j-1}`` nodes; node ``i`` at level ``j-1`` has
      children ``2*i`` and ``2*i + 1`` at level ``j``.
    """
    c = np.asarray(flat_coeffs, dtype=np.float64)
    n = c.size
    expected_n = root_count * (2**max_level)
    if n != expected_n:
        raise ValueError(f"Expected flat length {expected_n}, got {n}")
    k = int(k)
    if k <= 0:
        return np.zeros_like(c)
    if k >= n:
        return c.copy()

    bounds = dyadic_level_boundaries(root_count, max_level)
    energy_levels = [c[c0:c1] ** 2 for (c0, c1) in bounds]

    # Bottom-up DP tables per level j = 1..max_level:
    # f[j] has shape (N_j, cap_j + 1) where f[j][i, b] is max energy for b nodes in subtree(j, i)
    # split_left[j] has shape (N_j, cap_j + 1) giving budget sent to left child (for j=1..max_level-1)
    f_levels: list[np.ndarray | None] = [None] * (max_level + 1)
    split_left: list[np.ndarray | None] = [None] * (max_level + 1)

    # Leaves: level = max_level
    n_leaves = energy_levels[max_level].size
    f_leaf = np.zeros((n_leaves, 2), dtype=np.float64)
    f_leaf[:, 1] = energy_levels[max_level]
    f_levels[max_level] = f_leaf

    # Internal detail levels j = max_level - 1 down to 1 (binary children)
    for j in range(max_level - 1, 0, -1):
        child_f = f_levels[j + 1]
        assert child_f is not None
        cap_child = child_f.shape[1] - 1
        # Max nodes reachable in a binary subtree rooted at level j
        full_subtree = (2 ** (max_level - j + 1)) - 1
        # A node at level j requires its root (level 0) + j-1 ancestors => budget <= k - j
        cap_j = min(full_subtree, max(1, k - j))
        n_nodes = energy_levels[j].size

        left_f = child_f[0::2]   # (n_nodes, cap_child + 1)
        right_f = child_f[1::2]  # (n_nodes, cap_child + 1)

        fj = np.zeros((n_nodes, cap_j + 1), dtype=np.float64)
        fj[:, 1] = energy_levels[j]
        sl = np.zeros((n_nodes, cap_j + 1), dtype=np.int32)

        # For each total budget b in 2..cap_j, b - 1 is split between left (s) and right (b - 1 - s)
        for b in range(2, cap_j + 1):
            rem = b - 1
            s_lo = max(0, rem - cap_child)
            s_hi = min(rem, cap_child)
            # Vectorized max-plus over all n_nodes simultaneously
            s_vals = np.arange(s_lo, s_hi + 1)
            scores = left_f[:, s_vals] + right_f[:, rem - s_vals]  # (n_nodes, len(s_vals))
            best_pos = np.argmax(scores, axis=1)
            fj[:, b] = energy_levels[j] + scores[np.arange(n_nodes), best_pos]
            sl[:, b] = s_vals[best_pos]

        f_levels[j] = fj
        split_left[j] = sl

    # Level 0 (roots): each root r has a single child r at level 1 (if max_level >= 1)
    if max_level >= 1:
        child1 = f_levels[1]
        assert child1 is not None
        cap_child1 = child1.shape[1] - 1
        cap_root = min(1 + cap_child1, k)
        f0 = np.zeros((root_count, cap_root + 1), dtype=np.float64)
        f0[:, 1] = energy_levels[0]
        if cap_root >= 2:
            # Budget b >= 2 at root r uses root r (1) + b - 1 in child1[r]
            f0[:, 2 : cap_root + 1] = energy_levels[0][:, None] + child1[:, 1:cap_root]
    else:
        cap_root = 1
        f0 = np.zeros((root_count, 2), dtype=np.float64)
        f0[:, 1] = energy_levels[0]
    f_levels[0] = f0

    # Combine across root_count roots via vectorized knapsack DP up to total budget k
    if root_count == 1:
        root_budgets = np.array([k], dtype=np.int32)
    else:
        dp = np.full((root_count + 1, k + 1), -np.inf, dtype=np.float64)
        choice = np.zeros((root_count + 1, k + 1), dtype=np.int32)
        dp[0, 0] = 0.0
        b_grid = np.arange(k + 1)
        s_grid = np.arange(cap_root + 1)
        # Precompute shifted index matrix idx[b, s] = b - s (clamped, masked where s > b)
        diff = b_grid[:, None] - s_grid[None, :]  # (k+1, cap_root+1)
        valid = diff >= 0
        diff_safe = np.where(valid, diff, 0)
        for r in range(root_count):
            scores = np.where(valid, dp[r, diff_safe] + f0[r][None, :], -np.inf)
            best_s = np.argmax(scores, axis=1)
            dp[r + 1] = scores[b_grid, best_s]
            choice[r + 1] = best_s

        root_budgets = np.zeros(root_count, dtype=np.int32)
        rem_b = k
        for r in range(root_count - 1, -1, -1):
            take = int(choice[r + 1, rem_b])
            root_budgets[r] = take
            rem_b -= take

    # Top-down traceback to recover binary support mask
    mask_levels = [np.zeros(energy_levels[j].size, dtype=bool) for j in range(max_level + 1)]
    cur_budgets = root_budgets
    mask_levels[0] = cur_budgets > 0

    if max_level >= 1:
        # Root -> Level 1 (1-to-1)
        cur_budgets = np.maximum(cur_budgets - 1, 0)
        mask_levels[1] = cur_budgets > 0

        for j in range(1, max_level):
            sl = split_left[j]
            assert sl is not None
            n_nodes = cur_budgets.size
            next_budgets = np.zeros(2 * n_nodes, dtype=np.int32)
            active = np.nonzero(cur_budgets >= 2)[0]
            if active.size > 0:
                b_act = cur_budgets[active]
                left_b = sl[active, b_act]
                right_b = (b_act - 1) - left_b
                next_budgets[2 * active] = left_b
                next_budgets[2 * active + 1] = right_b
            mask_levels[j + 1] = next_budgets > 0
            cur_budgets = next_budgets

    full_mask = np.concatenate(mask_levels)
    out = np.zeros_like(c)
    out[full_mask] = c[full_mask]
    return out


def tree_projection_support_size(x: np.ndarray) -> int:
    return int(np.count_nonzero(x))
