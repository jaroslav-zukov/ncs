"""Denoising-based AMP (D-AMP) and Plug-and-Play ADMM (PnP-ADMM) solvers.

- ``d_amp`` (Metzler, Maleki & Baraniuk, 2016): incorporates the Monte-Carlo
  divergence Onsager correction. Theoretically valid for i.i.d. sub-Gaussian
  sensing matrices; included explicitly to test its behavior on both Gaussian
  and structured analog nanopore operators.
- ``pnp_admm`` (Venkatakrishnan et al., 2013; Chan et al., 2017): replaces the
  Onsager step with an exact matrix-free LSQR data-fidelity step, making it
  robustly compatible with arbitrary analog/structured operators (decimation,
  integrate-and-dump, FIR, Hadamard) and arbitrary denoisers (Condat TV, SWT, DWT).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.sparse.linalg import LinearOperator as ScipyLinearOperator
from scipy.sparse.linalg import lsqr

from ncs.core.operators import LinearOperator
from ncs.solvers.greedy import SolverResult

DenoiserFn = Callable[[np.ndarray, float], np.ndarray]


def d_amp(
    Phi: LinearOperator,
    y: np.ndarray,
    denoiser: DenoiserFn,
    max_iter: int = 35,
    mc_samples: int = 2,
    damping: float = 0.3,
    tol: float = 1e-5,
    seed: int = 0,
) -> SolverResult:
    """Denoising-based Approximate Message Passing (D-AMP) with Monte-Carlo Onsager term."""
    y_vec = np.asarray(y, dtype=np.float64)
    y_norm = float(np.linalg.norm(y_vec))
    m, n = Phi.shape
    if y_norm <= 1e-15:
        return SolverResult(np.zeros(n), 0, 0.0, True)

    rng = np.random.default_rng(seed)
    x = np.zeros(n, dtype=np.float64)
    z = y_vec.copy()
    best_x = x.copy()
    best_res = y_norm
    converged = False

    it = 0
    for it in range(1, max_iter + 1):
        sigma_hat = float(np.linalg.norm(z)) / np.sqrt(float(m))
        if not np.isfinite(sigma_hat) or sigma_hat > 1e6 * y_norm:
            # Divergence guard (expected on some structured operators!)
            break
        r = x + Phi.rmatvec(z)
        x_den = denoiser(r, sigma_hat)

        # Monte-Carlo divergence estimate: div D(r) ≈ E[ b^T (D(r + eps*b) - D(r)) / eps ]
        eps = max(float(np.max(np.abs(r))) / 1000.0, 1e-4)
        div_acc = 0.0
        for _ in range(mc_samples):
            b = rng.standard_normal(n)
            div_acc += float(np.dot(b, denoiser(r + eps * b, sigma_hat) - x_den)) / eps
        div = (div_acc / mc_samples) / float(m)
        # Clamp divergence slightly for numerical stability on structured operators
        div = float(np.clip(div, -2.0, 2.0))

        x_next = (1.0 - damping) * x_den + damping * x
        z_next = y_vec - Phi.matvec(x_next) + div * z

        res_norm = float(np.linalg.norm(y_vec - Phi.matvec(x_next)))
        if np.isfinite(res_norm) and res_norm < best_res:
            best_res = res_norm
            best_x = x_next.copy()

        diff = float(np.linalg.norm(x_next - x)) / max(float(np.linalg.norm(x_next)), 1e-12)
        x = x_next
        z = z_next
        if diff <= tol or res_norm <= tol * y_norm:
            converged = True
            break

    return SolverResult(x=best_x, n_iter=it, residual_norm=best_res, converged=converged)


def pnp_admm(
    Phi: LinearOperator,
    y: np.ndarray,
    denoiser: DenoiserFn,
    sigma: float,
    rho: float = 1.0,
    max_iter: int = 50,
    tol: float = 1e-5,
    lsqr_iter: int = 40,
) -> SolverResult:
    """Plug-and-Play ADMM solving ``min_x 0.5 ||Φ x - y||₂² + R(x)`` via arbitrary denoiser.

    Uses matrix-free damped LSQR for the x-update so it works cleanly with EVERY
    analog and structured operator Φ (no matrix inversion required).
    """
    y_vec = np.asarray(y, dtype=np.float64)
    y_norm = float(np.linalg.norm(y_vec))
    n = Phi.n
    if y_norm <= 1e-15:
        return SolverResult(np.zeros(n), 0, 0.0, True)

    scipy_phi: ScipyLinearOperator = Phi.to_scipy()
    sqrt_rho = float(np.sqrt(max(rho, 1e-12)))
    den_sigma = float(sigma) / sqrt_rho

    # Warm start from damped least-squares minimum-norm solution
    x = lsqr(scipy_phi, y_vec, damp=1e-3, iter_lim=lsqr_iter)[0]
    v = denoiser(x, den_sigma)
    u = x - v
    converged = False

    it = 0
    for it in range(1, max_iter + 1):
        # Solve min_x 0.5 ||Φ x - y||² + 0.5 ρ ||x - w||² with w = v - u:
        # Let d = x - w => min_d 0.5 ||Φ d - (y - Φ w)||² + 0.5 ρ ||d||²!
        w = v - u
        rhs = y_vec - Phi.matvec(w)
        d = lsqr(scipy_phi, rhs, damp=sqrt_rho, atol=1e-7, btol=1e-7, iter_lim=lsqr_iter)[0]
        x_next = w + d
        v_next = denoiser(x_next + u, den_sigma)
        u = u + (x_next - v_next)

        primal_diff = float(np.linalg.norm(x_next - v_next)) / max(float(np.linalg.norm(v_next)), 1e-12)
        dual_diff = float(np.linalg.norm(v_next - v)) / max(float(np.linalg.norm(v_next)), 1e-12)
        x = x_next
        v = v_next
        if primal_diff <= tol and dual_diff <= tol:
            converged = True
            break

    res_norm = float(np.linalg.norm(Phi.matvec(v) - y_vec))
    return SolverResult(x=v, n_iter=it, residual_norm=res_norm, converged=converged)
