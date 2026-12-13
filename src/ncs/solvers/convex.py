"""Convex, Multilevel Weighted-ℓ₁, Reweighted-ℓ₁, and Analysis-TV CS solvers.

Implements:
- ``fista_l1``: Accelerated Proximal Gradient (FISTA + adaptive restart) for
  standard ℓ₁, Multilevel Weighted ℓ₁ (Adcock-Hansen-Poon), and Group-Lasso ℓ₂,₁.
- ``irls_reweighted_l1``: Iteratively Reweighted ℓ₁ (Candès, Wakin & Boyd, 2008).
- ``tv_fista``: Exact-prox FISTA using Condat's O(n) 1-D Total Variation denoiser.
- ``chambolle_pock_analysis``: Matrix-free Primal-Dual Hybrid Gradient (PDHG, 2011)
  for both constrained Analysis-BPDN (``min ||W Ω z||₁ s.t. ||Φ z - y||₂ ≤ ε``)
  and penalized Analysis-CS (``min 0.5 ||Φ z - y||₂² + λ ||W Ω z||₁``).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ncs.core.operators import LinearOperator
from ncs.solvers.greedy import SolverResult
from ncs.sparsity.denoisers import group_soft_threshold, soft_threshold, tv1d_denoise


def multilevel_weights(
    p: int,
    level_boundaries: Sequence[tuple[int, int]],
    scheme: str = "sqrt_level",
    unpenalized_levels: int = 1,
) -> np.ndarray:
    """Build scale-dependent weights ``w_i`` for Multilevel Weighted ℓ₁ (Adcock et al.).

    Leaves the coarsest ``unpenalized_levels`` (e.g. DC / scaling coefficients)
    unpenalized (``w = 0``), and weights finer scales according to ``scheme``:
      - ``sqrt_level``: ``w_l = sqrt(N_l / N_1)`` (higher penalty on dense fine scales)
      - ``linear_level``: ``w_l = 1 + 0.5 * l``
      - ``uniform``: ``w_l = 1`` for detail scales, ``0`` for coarse roots
    """
    w = np.ones(p, dtype=np.float64)
    for idx, (c0, c1) in enumerate(level_boundaries):
        if idx < unpenalized_levels:
            w[c0:c1] = 0.0
        elif scheme == "sqrt_level":
            base_sz = max(level_boundaries[unpenalized_levels][1] - level_boundaries[unpenalized_levels][0], 1)
            w[c0:c1] = np.sqrt(max(c1 - c0, 1) / base_sz)
        elif scheme == "linear_level":
            w[c0:c1] = 1.0 + 0.5 * (idx - unpenalized_levels)
        elif scheme == "uniform":
            w[c0:c1] = 1.0
        else:
            raise ValueError(f"Unknown multilevel weight scheme '{scheme}'")
    # Normalize mean nonzero weight to 1.0 so λ stays scale-consistent across schemes
    nz = w > 0
    if np.any(nz):
        w[nz] /= float(np.mean(w[nz]))
    return w


def fista_l1(
    A: LinearOperator,
    y: np.ndarray,
    lam: float,
    weights: np.ndarray | None = None,
    group_size: int = 1,
    max_iter: int = 400,
    tol: float = 1e-6,
    restart: bool = True,
    x_init: np.ndarray | None = None,
    lipschitz: float | None = None,
) -> SolverResult:
    """FISTA with adaptive gradient restart for (weighted) ℓ₁ or group-ℓ₂,₁ minimization.

    Solves:
        min_x  0.5 * ||A x - y||₂² + lam * Σ_i w_i |x_i|     (group_size == 1)
        min_x  0.5 * ||A x - y||₂² + lam * Σ_g ||x_g||₂       (group_size > 1)
    """
    y_vec = np.asarray(y, dtype=np.float64)
    y_norm = float(np.linalg.norm(y_vec))
    if y_norm <= 1e-15:
        return SolverResult(np.zeros(A.n), 0, 0.0, True)

    L = float(lipschitz) if lipschitz is not None else 1.05 * (A.spectral_norm(n_iter=25) ** 2)
    step = 1.0 / max(L, 1e-12)
    thr = step * float(lam) * (np.asarray(weights, dtype=np.float64) if weights is not None else 1.0)

    x = np.zeros(A.n, dtype=np.float64) if x_init is None else np.asarray(x_init, dtype=np.float64).copy()
    z = x.copy()
    t = 1.0
    converged = False

    it = 0
    for it in range(1, max_iter + 1):
        grad = A.rmatvec(A.matvec(z) - y_vec)
        cand = z - step * grad
        if group_size > 1:
            x_next = group_soft_threshold(cand, threshold=float(step * lam), group_size=group_size)
        else:
            x_next = soft_threshold(cand, threshold=thr)

        # Adaptive restart (O'Donoghue & Candès 2015): reset momentum when opposing gradient
        if restart and float(np.dot(z - x_next, x_next - x)) > 0.0:
            t_next = 1.0
            z = x_next.copy()
        else:
            t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
            z = x_next + ((t - 1.0) / t_next) * (x_next - x)

        diff = float(np.linalg.norm(x_next - x)) / max(float(np.linalg.norm(x_next)), 1e-12)
        x = x_next
        t = t_next
        if diff <= tol:
            converged = True
            break

    res_norm = float(np.linalg.norm(A.matvec(x) - y_vec))
    return SolverResult(x=x, n_iter=it, residual_norm=res_norm, converged=converged)


def irls_reweighted_l1(
    A: LinearOperator,
    y: np.ndarray,
    lam: float,
    n_outer: int = 4,
    init_weights: np.ndarray | None = None,
    eps_factor: float = 0.1,
    max_iter_inner: int = 250,
    tol: float = 1e-5,
) -> SolverResult:
    """Iteratively Reweighted ℓ₁ minimization (Candès, Wakin & Boyd, 2008).

    Approximates the non-convex log-sum sparsity penalty via a sequence of
    warm-started weighted FISTA problems with weights ``w_i ← w_i^{(0)} / (|x_i| + ε)``.
    """
    L = 1.05 * (A.spectral_norm(n_iter=25) ** 2)
    base_w = (
        np.ones(A.n, dtype=np.float64)
        if init_weights is None
        else np.asarray(init_weights, dtype=np.float64).copy()
    )
    w = base_w.copy()
    x = np.zeros(A.n, dtype=np.float64)
    total_iter = 0
    res = SolverResult(x, 0, float(np.linalg.norm(y)), False)

    for outer in range(n_outer):
        res = fista_l1(
            A,
            y,
            lam=lam,
            weights=w,
            max_iter=max_iter_inner,
            tol=tol,
            restart=True,
            x_init=x,
            lipschitz=L,
        )
        x = res.x
        total_iter += res.n_iter
        # Adaptive stability epsilon shrinking mildly across outer iterations
        eps = max(float(np.std(x)) * eps_factor * (0.6**outer), 1e-4)
        w = base_w * (eps / (np.abs(x) + eps))
        # Preserve zero weights on explicitly unpenalized coordinates (e.g., DC)
        w[base_w == 0.0] = 0.0

    return SolverResult(x=x, n_iter=total_iter, residual_norm=res.residual_norm, converged=res.converged)


def tv_fista(
    Phi: LinearOperator,
    y: np.ndarray,
    lam: float,
    max_iter: int = 350,
    tol: float = 1e-6,
    restart: bool = True,
    x_init: np.ndarray | None = None,
) -> SolverResult:
    """Exact-prox FISTA for Total Variation CS: ``min_z 0.5 ||Φ z - y||₂² + λ ||D₁ z||₁``.

    Uses Condat's exact O(n) 1-D TV proximal operator directly in the signal domain
    with O(1/K²) accelerated convergence and adaptive gradient restart.
    """
    y_vec = np.asarray(y, dtype=np.float64)
    y_norm = float(np.linalg.norm(y_vec))
    if y_norm <= 1e-15:
        return SolverResult(np.zeros(Phi.n), 0, 0.0, True)

    L = 1.05 * (Phi.spectral_norm(n_iter=25) ** 2)
    step = 1.0 / max(L, 1e-12)
    prox_lam = step * float(lam)

    z_cur = np.zeros(Phi.n, dtype=np.float64) if x_init is None else np.asarray(x_init, dtype=np.float64).copy()
    w = z_cur.copy()
    t = 1.0
    converged = False

    it = 0
    for it in range(1, max_iter + 1):
        grad = Phi.rmatvec(Phi.matvec(w) - y_vec)
        z_next = tv1d_denoise(w - step * grad, lam=prox_lam)

        if restart and float(np.dot(w - z_next, z_next - z_cur)) > 0.0:
            t_next = 1.0
            w = z_next.copy()
        else:
            t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
            w = z_next + ((t - 1.0) / t_next) * (z_next - z_cur)

        diff = float(np.linalg.norm(z_next - z_cur)) / max(float(np.linalg.norm(z_next)), 1e-12)
        z_cur = z_next
        t = t_next
        if diff <= tol:
            converged = True
            break

    res_norm = float(np.linalg.norm(Phi.matvec(z_cur) - y_vec))
    return SolverResult(x=z_cur, n_iter=it, residual_norm=res_norm, converged=converged)


def chambolle_pock_analysis(
    Phi: LinearOperator,
    Omega: LinearOperator,
    y: np.ndarray,
    lam: float | None = None,
    eps: float | None = None,
    weights: np.ndarray | None = None,
    max_iter: int = 500,
    tol: float = 1e-5,
) -> SolverResult:
    """Matrix-free Chambolle-Pock PDHG (2011) for Analysis-CS / Analysis-BPDN.

    Solves either:
      - Penalized (when ``lam`` is provided):
            min_z  0.5 * ||Φ z - y||₂² + lam * ||W Ω z||₁
      - Constrained BPDN (when ``eps`` is provided and ``lam is None``):
            min_z  ||W Ω z||₁   s.t.   ||Φ z - y||₂ ≤ eps

    Works for arbitrary measurement operators Φ and arbitrary analysis operators Ω
    (finite differences D₁/D₂, SWT, Dual-Tree, DCT, orthogonal/biorthogonal DWT).
    """
    if (lam is None) == (eps is None):
        raise ValueError("Specify exactly one of `lam` (penalized) or `eps` (constrained BPDN)")

    y_vec = np.asarray(y, dtype=np.float64)
    m = Phi.m
    p = Omega.m

    # Estimate ||K||_2 where K = [Phi; Omega] via upper bound sqrt(||Phi||_2^2 + ||Omega||_2^2)
    norm_phi = Phi.spectral_norm(n_iter=20)
    norm_om = Omega.spectral_norm(n_iter=20)
    norm_k = float(np.sqrt(norm_phi**2 + norm_om**2))
    tau = 0.98 / max(norm_k, 1e-12)
    sigma = 0.98 / max(norm_k, 1e-12)

    w = np.ones(p, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    box_bound = (float(lam) * w) if lam is not None else w

    # Initialize z with simple scaled adjoint backprojection for faster warm start
    z = Phi.rmatvec(y_vec) / max(norm_phi**2, 1e-12)
    z_bar = z.copy()
    u1 = np.zeros(m, dtype=np.float64)
    u2 = np.zeros(p, dtype=np.float64)
    converged = False

    it = 0
    for it in range(1, max_iter + 1):
        # Dual update for data fidelity (u1)
        p1 = u1 + sigma * Phi.matvec(z_bar)
        if lam is not None:
            # Penalized 0.5 ||v - y||_2^2 => prox_{sigma f1*}(p1) = (p1 - sigma*y) / (1 + sigma)
            u1 = (p1 - sigma * y_vec) / (1.0 + sigma)
        else:
            # Constrained ||v - y||_2 <= eps => Moreau projection onto B_2(0, sigma * eps)
            assert eps is not None
            shifted = p1 - sigma * y_vec
            s_norm = float(np.linalg.norm(shifted))
            radius = sigma * float(eps)
            if s_norm > radius and s_norm > 1e-15:
                u1 = shifted * (1.0 - radius / s_norm)
            else:
                u1 = np.zeros_like(shifted)

        # Dual update for ||W Ω z||_1 (u2): clip to [-box_bound, +box_bound]
        p2 = u2 + sigma * Omega.matvec(z_bar)
        u2 = np.clip(p2, -box_bound, box_bound)

        # Primal update
        z_next = z - tau * (Phi.rmatvec(u1) + Omega.rmatvec(u2))
        z_bar = 2.0 * z_next - z

        diff = float(np.linalg.norm(z_next - z)) / max(float(np.linalg.norm(z_next)), 1e-12)
        z = z_next
        if it > 20 and diff <= tol:
            converged = True
            break

    res_norm = float(np.linalg.norm(Phi.matvec(z) - y_vec))
    return SolverResult(x=z, n_iter=it, residual_norm=res_norm, converged=converged)


def linear_tikhonov_smooth(
    Phi: LinearOperator,
    Omega: LinearOperator,
    y: np.ndarray,
    lam: float = 0.05,
    max_iter: int = 200,
    tol: float = 1e-7,
) -> SolverResult:
    """Classical linear quadratic-regularized baseline: ``min_z 0.5 ||Φ z - y||₂² + 0.5 λ ||Ω z||₂²``.

    Solved matrix-free via conjugate gradients on ``(Φᵀ Φ + λ Ωᵀ Ω) z = Φᵀ y``.
    Serves as the honest linear DSP / smoothing-spline benchmark against nonlinear CS.
    """
    from scipy.sparse.linalg import LinearOperator as ScipyLinOp
    from scipy.sparse.linalg import cg

    y_vec = np.asarray(y, dtype=np.float64)
    n = Phi.n
    rhs = Phi.rmatvec(y_vec)
    lam_f = float(lam)

    def normal_mv(v: np.ndarray) -> np.ndarray:
        return Phi.rmatvec(Phi.matvec(v)) + lam_f * Omega.rmatvec(Omega.matvec(v))

    normal_op = ScipyLinOp((n, n), matvec=normal_mv, dtype=np.float64)
    z, info = cg(normal_op, rhs, rtol=tol, maxiter=max_iter)
    res_norm = float(np.linalg.norm(Phi.matvec(z) - y_vec))
    return SolverResult(x=np.asarray(z, dtype=np.float64), n_iter=max_iter, residual_norm=res_norm, converged=(info == 0))
