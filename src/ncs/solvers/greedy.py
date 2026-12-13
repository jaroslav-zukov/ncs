"""Matrix-free greedy & model-based compressive sensing solvers.

Implements:
- ``omp``: Orthogonal Matching Pursuit (Pati et al. 1993; Tropp 2004)
- ``tree_omp``: Tree-Based OMP (La & Do, ICIP 2006)
- ``iht``: Normalized Iterative Hard Thresholding & Model-IHT (Blumensath & Davies 2010; Baraniuk et al. 2010)
- ``htp``: Hard Thresholding Pursuit & Model-HTP (Foucart 2011)
- ``cosamp``: Matrix-Free CoSaMP & Model-CoSaMP (Needell & Tropp 2009; Baraniuk et al. 2010)
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ncs.core.operators import LinearOperator
from ncs.sparsity.projections import exact_tree_projection, hard_threshold

ProjectorFn = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class SolverResult:
    """Output of a sparse recovery solver with convergence diagnostics."""

    x: np.ndarray
    n_iter: int
    residual_norm: float
    converged: bool


def _append_qr_atom(
    A: LinearOperator,
    j: int,
    q_cols: list[np.ndarray],
    a_cols: list[np.ndarray],
    r: np.ndarray,
) -> np.ndarray:
    """Compute column a_j = A e_j, re-orthogonalize against q_cols, and update residual r."""
    e = np.zeros(A.n, dtype=np.float64)
    e[j] = 1.0
    col = A.matvec(e)
    a_cols.append(col)
    q = col.copy()
    # Twice-is-enough modified Gram-Schmidt for numerical stability
    for _ in range(2):
        for q_prev in q_cols:
            q -= float(np.dot(q_prev, q)) * q_prev
    q_norm = float(np.linalg.norm(q))
    if q_norm > 1e-12:
        q /= q_norm
        q_cols.append(q)
        r = r - float(np.dot(q, r)) * q
    return r


def omp(
    A: LinearOperator,
    y: np.ndarray,
    k: int,
    tol: float = 1e-6,
    col_norms: np.ndarray | None = None,
) -> SolverResult:
    """Matrix-free Orthogonal Matching Pursuit with exact incremental QR residual updates."""
    y_vec = np.asarray(y, dtype=np.float64)
    y_norm = float(np.linalg.norm(y_vec))
    k = min(int(k), A.n, A.m)
    if y_norm <= 1e-15 or k <= 0:
        return SolverResult(np.zeros(A.n), 0, y_norm, True)

    support: list[int] = []
    in_support = np.zeros(A.n, dtype=bool)
    q_cols: list[np.ndarray] = []
    a_cols: list[np.ndarray] = []
    r = y_vec.copy()
    converged = False

    it = 0
    for it in range(1, k + 1):
        corr = np.abs(A.rmatvec(r))
        if col_norms is not None:
            corr = corr / np.maximum(col_norms, 1e-12)
        corr[in_support] = -1.0
        j = int(np.argmax(corr))
        if corr[j] <= 1e-15:
            break
        support.append(j)
        in_support[j] = True
        r = _append_qr_atom(A, j, q_cols, a_cols, r)
        if float(np.linalg.norm(r)) <= tol * y_norm:
            converged = True
            break

    x = np.zeros(A.n, dtype=np.float64)
    if support:
        A_s = np.column_stack(a_cols)
        coeffs, _, _, _ = np.linalg.lstsq(A_s, y_vec, rcond=1e-10)
        x[support] = coeffs
    r_final = float(np.linalg.norm(y_vec - A.matvec(x)))
    return SolverResult(x=x, n_iter=it, residual_norm=r_final, converged=converged)


def _dyadic_parent_array(root_count: int, max_level: int) -> np.ndarray:
    """Parent index for each flat wavelet coefficient (-1 for roots)."""
    n = root_count * (2**max_level)
    parent = np.full(n, -1, dtype=int)
    if max_level >= 1:
        for r in range(root_count):
            parent[root_count + r] = r
    for lvl in range(2, max_level + 1):
        start_prev = root_count * (2 ** (lvl - 2))
        start_cur = root_count * (2 ** (lvl - 1))
        count = root_count * (2 ** (lvl - 1))
        for idx in range(count):
            parent[start_cur + idx] = start_prev + (idx // 2)
    return parent


def tree_omp(
    A: LinearOperator,
    y: np.ndarray,
    k: int,
    root_count: int,
    max_level: int,
    tol: float = 1e-6,
) -> SolverResult:
    """Tree-Based Orthogonal Matching Pursuit (La & Do, ICIP 2006) with exact incremental QR."""
    y_vec = np.asarray(y, dtype=np.float64)
    y_norm = float(np.linalg.norm(y_vec))
    k = min(int(k), A.n, A.m)
    if y_norm <= 1e-15 or k <= 0:
        return SolverResult(np.zeros(A.n), 0, y_norm, True)

    parent = _dyadic_parent_array(root_count, max_level)
    in_support = np.zeros(A.n, dtype=bool)
    support: list[int] = []
    q_cols: list[np.ndarray] = []
    a_cols: list[np.ndarray] = []
    r = y_vec.copy()
    converged = False
    it = 0

    while len(support) < k:
        it += 1
        g2 = A.rmatvec(r) ** 2
        rem = k - len(support)

        path_energy = np.zeros(A.n, dtype=np.float64)
        path_len = np.zeros(A.n, dtype=int)
        for idx in range(A.n):
            if in_support[idx]:
                continue
            p = parent[idx]
            if p == -1 or in_support[p]:
                path_energy[idx] = g2[idx]
                path_len[idx] = 1
            else:
                path_energy[idx] = path_energy[p] + g2[idx]
                path_len[idx] = path_len[p] + 1

        feasible = (~in_support) & (path_len > 0) & (path_len <= rem)
        if not np.any(feasible):
            break
        scores = np.full(A.n, -1.0, dtype=np.float64)
        scores[feasible] = path_energy[feasible] / path_len[feasible]
        best = int(np.argmax(scores))

        added: list[int] = []
        cur = best
        while cur != -1 and not in_support[cur]:
            in_support[cur] = True
            support.append(cur)
            added.append(cur)
            cur = int(parent[cur])

        for j in added:
            r = _append_qr_atom(A, j, q_cols, a_cols, r)

        if float(np.linalg.norm(r)) <= tol * y_norm:
            converged = True
            break

    x = np.zeros(A.n, dtype=np.float64)
    if support:
        A_s = np.column_stack(a_cols)
        coeffs, _, _, _ = np.linalg.lstsq(A_s, y_vec, rcond=1e-10)
        x[support] = coeffs
    r_final = float(np.linalg.norm(y_vec - A.matvec(x)))
    return SolverResult(x=x, n_iter=it, residual_norm=r_final, converged=converged)


def iht(
    A: LinearOperator,
    y: np.ndarray,
    projector: ProjectorFn,
    max_iter: int = 150,
    tol: float = 1e-6,
    step_size: float | None = None,
    adaptive_step: bool = True,
) -> SolverResult:
    """Normalized Iterative Hard Thresholding & Model-IHT (Blumensath & Davies 2010; Baraniuk et al. 2010).

    Works with ANY structured sparsity projector (plain k-sparse, exact tree-k,
    group-k, sparsity-in-levels) with monotone residual-descent backtracking.
    """
    y_vec = np.asarray(y, dtype=np.float64)
    y_norm = float(np.linalg.norm(y_vec))
    if y_norm <= 1e-15:
        return SolverResult(np.zeros(A.n), 0, 0.0, True)

    if step_size is None:
        sigma_max = A.spectral_norm(n_iter=20)
        base_mu = 1.0 / max(sigma_max**2, 1e-12)
    else:
        base_mu = float(step_size)

    x = np.zeros(A.n, dtype=np.float64)
    r = y_vec.copy()
    best_x = x.copy()
    best_r_norm = y_norm
    converged = False

    it = 0
    for it in range(1, max_iter + 1):
        g = A.rmatvec(r)
        if adaptive_step:
            supp = np.nonzero(x)[0]
            if supp.size > 0:
                g_s = np.zeros_like(g)
                g_s[supp] = g[supp]
                ag_s = A.matvec(g_s)
                denom = float(np.dot(ag_s, ag_s))
                mu = float(np.dot(g_s, g_s) / denom) if denom > 1e-15 else base_mu
                mu = float(np.clip(mu, 0.25 * base_mu, 8.0 * base_mu))
            else:
                mu = base_mu
        else:
            mu = base_mu

        x_next = projector(x + mu * g)
        r_next = y_vec - A.matvec(x_next)
        r_next_norm = float(np.linalg.norm(r_next))

        # Backtracking safety guard against divergence on ill-conditioned operators
        if adaptive_step:
            cur_r_norm = float(np.linalg.norm(r))
            bt = 0
            while r_next_norm > cur_r_norm * (1.0 + 1e-6) and bt < 6:
                mu *= 0.5
                x_next = projector(x + mu * g)
                r_next = y_vec - A.matvec(x_next)
                r_next_norm = float(np.linalg.norm(r_next))
                bt += 1

        step_diff = float(np.linalg.norm(x_next - x)) / max(float(np.linalg.norm(x_next)), 1e-12)
        x = x_next
        r = r_next
        if r_next_norm < best_r_norm:
            best_r_norm = r_next_norm
            best_x = x.copy()

        if r_next_norm <= tol * y_norm or step_diff <= tol:
            converged = True
            break

    return SolverResult(x=best_x, n_iter=it, residual_norm=best_r_norm, converged=converged)


def htp(
    A: LinearOperator,
    y: np.ndarray,
    projector: ProjectorFn,
    max_iter: int = 40,
    tol: float = 1e-6,
    step_size: float | None = None,
) -> SolverResult:
    """Hard Thresholding Pursuit & Model-HTP (Foucart, 2011).

    Alternates a gradient + model-projection support identification step with an
    exact matrix-free least-squares debiasing solve on the selected support.
    """
    y_vec = np.asarray(y, dtype=np.float64)
    y_norm = float(np.linalg.norm(y_vec))
    if y_norm <= 1e-15:
        return SolverResult(np.zeros(A.n), 0, 0.0, True)

    x = np.zeros(A.n, dtype=np.float64)
    r = y_vec.copy()
    prev_supp: set[int] = set()
    best_x = x.copy()
    best_r_norm = y_norm
    converged = False

    it = 0
    for it in range(1, max_iter + 1):
        g = A.rmatvec(r)
        if step_size is not None:
            mu = float(step_size)
        else:
            # Foucart (2011) Normalized HTP step size on active gradient proxy
            ag = A.matvec(g)
            denom = float(np.dot(ag, ag))
            mu = float(np.dot(g, g) / denom) if denom > 1e-15 else 1.0
            # Scale slightly above full-gradient Rayleigh quotient (since g is restricted to sparse support)
            mu = max(mu, 1.0) if step_size is None else mu

        cand = projector(x + mu * g)
        supp = set(int(i) for i in np.nonzero(cand)[0])
        if not supp:
            break
        x = A.solve_ls_on_support(y_vec, sorted(supp), damp=1e-8)
        r = y_vec - A.matvec(x)
        r_norm = float(np.linalg.norm(r))
        if r_norm < best_r_norm:
            best_r_norm = r_norm
            best_x = x.copy()
        if supp == prev_supp or r_norm <= tol * y_norm:
            converged = True
            break
        prev_supp = supp

    return SolverResult(x=best_x, n_iter=it, residual_norm=best_r_norm, converged=converged)


def cosamp(
    A: LinearOperator,
    y: np.ndarray,
    projector_k: ProjectorFn,
    projector_2k: ProjectorFn,
    max_iter: int = 35,
    tol: float = 1e-6,
    debias_final: bool = True,
) -> SolverResult:
    """Matrix-free CoSaMP & Model-CoSaMP (Needell & Tropp 2009; Baraniuk et al. 2010).

    Never materializes the full ``(m, n)`` sensing matrix; solves the support-restricted
    least-squares problem on ``T = supp(x) ∪ Ω`` via matrix-free LSQR.
    """
    y_vec = np.asarray(y, dtype=np.float64)
    y_norm = float(np.linalg.norm(y_vec))
    if y_norm <= 1e-15:
        return SolverResult(np.zeros(A.n), 0, 0.0, True)

    x = np.zeros(A.n, dtype=np.float64)
    r = y_vec.copy()
    best_x = x.copy()
    best_r_norm = y_norm
    prev_supp: set[int] = set()
    converged = False

    it = 0
    for it in range(1, max_iter + 1):
        proxy = A.rmatvec(r)
        omega = set(int(i) for i in np.nonzero(projector_2k(proxy))[0])
        cur_supp = set(int(i) for i in np.nonzero(x)[0])
        merged = sorted(cur_supp | omega)
        if not merged:
            break

        b = A.solve_ls_on_support(y_vec, merged, damp=1e-8)
        x = projector_k(b)
        r = y_vec - A.matvec(x)
        r_norm = float(np.linalg.norm(r))

        if r_norm < best_r_norm:
            best_r_norm = r_norm
            best_x = x.copy()

        new_supp = set(int(i) for i in np.nonzero(x)[0])
        if r_norm <= tol * y_norm or (it > 2 and new_supp == prev_supp):
            converged = True
            break
        prev_supp = new_supp

    if debias_final:
        final_supp = sorted(int(i) for i in np.nonzero(best_x)[0])
        if final_supp:
            debiased = A.solve_ls_on_support(y_vec, final_supp, damp=1e-8)
            deb_r = float(np.linalg.norm(y_vec - A.matvec(debiased)))
            if deb_r <= best_r_norm:
                best_x = debiased
                best_r_norm = deb_r

    return SolverResult(x=best_x, n_iter=it, residual_norm=best_r_norm, converged=converged)


def make_plain_projectors(k: int) -> tuple[ProjectorFn, ProjectorFn]:
    return (lambda x: hard_threshold(x, k), lambda x: hard_threshold(x, 2 * k))


def make_tree_projectors(k: int, root_count: int, max_level: int) -> tuple[ProjectorFn, ProjectorFn]:
    return (
        lambda x: exact_tree_projection(x, k, root_count, max_level),
        lambda x: exact_tree_projection(x, 2 * k, root_count, max_level),
    )
