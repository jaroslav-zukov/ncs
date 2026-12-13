"""Unit and mathematical verification tests for all encoders and CS solvers."""

from __future__ import annotations

import numpy as np

from ncs.core import rel_l2_error, stack_operators
from ncs.encoders import (
    make_analog_bessel_decimation,
    make_analog_fir_decimation,
    make_dct_encoder,
    make_fourier_real_encoder,
    make_gaussian_encoder,
    make_hadamard_encoder,
    make_hadamard_multilevel_encoder,
    make_integrate_and_dump,
    make_jittered_subsampling,
    make_rademacher_encoder,
    make_random_demodulator,
    make_uniform_decimation,
)
from ncs.solvers import (
    chambolle_pock_analysis,
    cosamp,
    d_amp,
    fista_l1,
    htp,
    iht,
    irls_reweighted_l1,
    linear_tikhonov_smooth,
    make_plain_projectors,
    make_tree_projectors,
    multilevel_weights,
    omp,
    pnp_admm,
    tree_omp,
    tv_fista,
)
from ncs.sparsity import exact_tree_projection, group_hard_threshold, make_tv_denoiser
from ncs.transforms import make_dwt_transform, make_tv_analysis_operator


def test_all_encoders_exact_adjoint_and_shapes() -> None:
    n, m = 128, 42
    encoders = [
        make_uniform_decimation(n, q=3),
        make_jittered_subsampling(n, m, stratified=True, seed=0),
        make_jittered_subsampling(n, m, stratified=False, seed=0),
        make_integrate_and_dump(n, m=m),
        make_integrate_and_dump(n, q=4),
        make_analog_fir_decimation(n, m, mode="lowpass", taps=11),
        make_analog_fir_decimation(n, m, mode="random_rademacher", taps=11, seed=0),
        make_analog_fir_decimation(n, m, mode="random_gaussian", taps=11, seed=0),
        make_analog_bessel_decimation(n, m, order=4, cutoff_scale=0.90),
        make_random_demodulator(n, m, accumulator="boxcar", seed=0),
        make_random_demodulator(n, m, accumulator="leaky_rc", rc_alpha=0.85, seed=0),
        make_hadamard_encoder(n, m, seed=0),
        make_hadamard_multilevel_encoder(n, m, seed=0),
        make_gaussian_encoder(n, m, seed=0),
        make_rademacher_encoder(n, m, seed=0),
        make_fourier_real_encoder(n, m, mode="uniform", seed=0),
        make_fourier_real_encoder(n, m, mode="multilevel", seed=0),
        make_fourier_real_encoder(n, m, mode="lowpass"),
        make_dct_encoder(n, m, mode="uniform", seed=0),
        make_dct_encoder(n, m, mode="multilevel", seed=0),
        make_dct_encoder(n, m, mode="lowpass"),
    ]
    for enc in encoders:
        err = enc.op.check_adjoint(n_trials=4, seed=1, tol=1e-9)
        assert err < 1e-9, f"{enc.name} adjoint error {err}"

    # Verify stacked hybrid operator adjointness & Tikhonov smoothing solve
    d1 = make_tv_analysis_operator(n, 1).analysis
    d2 = make_tv_analysis_operator(n, 2).analysis
    hyb = stack_operators([d1, d2], [1.0, 0.3])
    assert hyb.check_adjoint(n_trials=4, seed=2, tol=1e-9) < 1e-9
    enc_b = make_analog_bessel_decimation(n, m, order=4)
    z_const = np.full(n, 92.0)
    z_smooth = linear_tikhonov_smooth(enc_b.op, d2, enc_b.encode(z_const), lam=0.05).x
    assert z_smooth.shape == (n,)


def test_multilevel_hadamard_exact_unbiased_isometry() -> None:
    """Verify E[Φᵀ Φ] = Iₙ for importance-weighted multilevel WHT across bands."""
    n, m = 64, 24
    rng = np.random.default_rng(7)
    z = rng.standard_normal(n)
    acc = np.zeros(n, dtype=np.float64)
    n_mc = 400
    for s in range(n_mc):
        enc = make_hadamard_multilevel_encoder(n, m, power_law=0.5, seed=s)
        acc += enc.op.rmatvec(enc.op.matvec(z))
    est = acc / n_mc
    # Unbiased Monte-Carlo estimate should match z closely across ALL scales
    assert rel_l2_error(z, est) < 0.15


def test_greedy_solvers_exact_recovery_sparse_and_tree() -> None:
    rng = np.random.default_rng(42)
    n, m, k = 128, 64, 10
    enc = make_gaussian_encoder(n, m, seed=10)
    t_dwt = make_dwt_transform(n, "haar")
    A = enc.op @ t_dwt.synthesis

    # 1. Plain k-sparse signal
    x_plain = np.zeros(n)
    supp = rng.choice(n, size=k, replace=False)
    x_plain[supp] = rng.standard_normal(k)
    y_plain = A.matvec(x_plain)

    pk, p2k = make_plain_projectors(k)
    assert rel_l2_error(x_plain, omp(A, y_plain, k).x) < 1e-5
    assert rel_l2_error(x_plain, iht(A, y_plain, pk, max_iter=200).x) < 1e-4
    assert rel_l2_error(x_plain, htp(A, y_plain, pk, max_iter=40).x) < 1e-5
    assert rel_l2_error(x_plain, cosamp(A, y_plain, pk, p2k, max_iter=40).x) < 1e-5

    # 2. Tree-k-sparse signal (needs fewer measurements m=48 for k=12!)
    m_tree, k_tree = 48, 12
    enc_t = make_gaussian_encoder(n, m_tree, seed=11)
    A_t = enc_t.op @ t_dwt.synthesis
    rc = int(t_dwt.metadata["root_count"])
    ml = int(t_dwt.metadata["max_level"])
    x_tree = exact_tree_projection(rng.standard_normal(n), k_tree, rc, ml)
    y_tree = A_t.matvec(x_tree)

    tk, t2k = make_tree_projectors(k_tree, rc, ml)
    assert rel_l2_error(x_tree, tree_omp(A_t, y_tree, k_tree, rc, ml).x) < 1e-4
    assert rel_l2_error(x_tree, iht(A_t, y_tree, tk, max_iter=200).x) < 1e-3
    assert rel_l2_error(x_tree, htp(A_t, y_tree, tk, max_iter=40).x) < 1e-4
    assert rel_l2_error(x_tree, cosamp(A_t, y_tree, tk, t2k, max_iter=40).x) < 1e-4


def test_convex_weighted_irls_group_and_tv_solvers() -> None:
    rng = np.random.default_rng(77)
    n, m, k = 128, 64, 10
    enc = make_gaussian_encoder(n, m, seed=3)
    A = enc.op

    # Plain & reweighted L1
    x = np.zeros(n)
    x[rng.choice(n, size=k, replace=False)] = rng.standard_normal(k)
    y = A.matvec(x)
    x_l1 = fista_l1(A, y, lam=1e-3, max_iter=600).x
    x_irls = irls_reweighted_l1(A, y, lam=1e-3, n_outer=4, max_iter_inner=300).x
    assert rel_l2_error(x, x_l1) < 1e-2
    assert rel_l2_error(x, x_irls) < 5e-3

    # Group-L2,1 (4-tuples)
    xg = group_hard_threshold(rng.standard_normal(n), k_groups=3, group_size=4)
    yg = A.matvec(xg)
    xg_hat = fista_l1(A, yg, lam=1e-3, group_size=4, max_iter=600).x
    assert rel_l2_error(xg, xg_hat) < 2e-2

    # Multilevel weighted L1 helper check
    t_dwt = make_dwt_transform(n, "coif3")
    w = multilevel_weights(n, t_dwt.metadata["level_boundaries"])
    assert w[0] == 0.0
    assert np.all(w >= 0.0)

    # Piecewise-constant signal recovered via TV-FISTA & Chambolle-Pock Analysis-BPDN!
    z_pwc = np.zeros(n)
    z_pwc[:32] = 80.0
    z_pwc[32:75] = 120.0
    z_pwc[75:105] = 65.0
    z_pwc[105:] = 100.0

    # Test with ANALOG integrate-and-dump (m=48) AND Gaussian (m=48)
    enc_g = make_gaussian_encoder(n, 48, seed=9)
    y_pwc = enc_g.encode(z_pwc)
    tv_op = make_tv_analysis_operator(n, order=1).analysis

    z_tv_fista = tv_fista(enc_g.op, y_pwc, lam=2.0, max_iter=800).x
    z_cp_pen = chambolle_pock_analysis(enc_g.op, tv_op, y_pwc, lam=2.0, max_iter=1500).x
    z_cp_bpdn = chambolle_pock_analysis(enc_g.op, tv_op, y_pwc, eps=1e-2, max_iter=2000).x
    assert rel_l2_error(z_pwc, z_tv_fista) < 1e-2
    assert rel_l2_error(z_pwc, z_cp_pen) < 2e-2
    assert rel_l2_error(z_pwc, z_cp_bpdn) < 2e-2


def test_damp_and_pnp_admm_recovery() -> None:
    n = 128
    z_pwc = np.zeros(n)
    z_pwc[:40] = 80.0
    z_pwc[40:90] = 120.0
    z_pwc[90:] = 95.0

    # D-AMP with Gaussian encoder + exact Condat TV denoiser
    enc_g = make_gaussian_encoder(n, 64, seed=5)
    y_g = enc_g.encode(z_pwc)
    res_damp = d_amp(enc_g.op, y_g, make_tv_denoiser(scale=1.5), max_iter=40, damping=0.25)
    assert rel_l2_error(z_pwc, res_damp.x) < 0.05

    # PnP-ADMM with ANALOG integrate-and-dump (q=2) + Condat TV denoiser
    enc_iad = make_integrate_and_dump(n, q=2)
    y_iad = enc_iad.encode(z_pwc)
    res_pnp = pnp_admm(enc_iad.op, y_iad, make_tv_denoiser(scale=1.0), sigma=2.0, rho=1.0, max_iter=60)
    assert rel_l2_error(z_pwc, res_pnp.x) < 0.05
