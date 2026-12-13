"""Step 5 Benchmark: Systematic Encoder × Transform × Solver evaluation on real cliveome.pod5 reads.

Stage 5A: Broad screening across ALL solvers (greedy, tree, convex, weighted-L1,
          IRLS, analysis-TV/SWT, D-AMP, PnP-ADMM, plus classical linear baselines),
          ALL major transform families (DWT, biorthogonal, DCT, WHT, WP, SWT,
          Dual-Tree, Lapped DCT, DCT+Haar union, Quaternion MROT & Q-Frame, KL),
          and ALL analog-feasible + reference encoders at target rate ρ ≈ 1/3.
Stage 5B: Multi-rate sweep ρ ∈ {0.15, 0.20, 0.25, 0.333, 0.50} on held-out TEST reads
          for the top-performing mechanisms from Stage 5A.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

from ncs.config import RESULTS_DIR
from ncs.core import evaluate_reconstruction
from ncs.data import CliveomeDataset
from ncs.encoders import (
    Encoder,
    make_analog_fir_decimation,
    make_dct_encoder,
    make_fourier_real_encoder,
    make_gaussian_encoder,
    make_hadamard_encoder,
    make_hadamard_multilevel_encoder,
    make_integrate_and_dump,
    make_jittered_subsampling,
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
    make_plain_projectors,
    make_tree_projectors,
    multilevel_weights,
    omp,
    pnp_admm,
    tree_omp,
    tv_fista,
)
from ncs.sparsity import (
    estimate_level_sparsities,
    level_sparse_projection,
    make_swt_denoiser,
    make_tv_denoiser,
)
from ncs.transforms import (
    Transform,
    fit_block_kl_basis,
    fit_corpus_wavelet_packet_transform,
    fit_learned_quaternion_mrot,
    make_biorthogonal_dwt_transform,
    make_dct_transform,
    make_dtcwt_frame,
    make_dwt_transform,
    make_lapped_dct_gabor_frame,
    make_quaternion_shift_frame,
    make_rfft_real_transform,
    make_swt_frame,
    make_tv_analysis_operator,
    make_union_frame,
    make_wht_transform,
)


def _zero_dc_weights(t: Transform) -> np.ndarray:
    """Default weights leaving coarsest/DC coefficients unpenalized to avoid DC bias."""
    w = np.ones(t.p, dtype=np.float64)
    bounds = t.metadata.get("level_boundaries")
    if bounds:
        c0, c1 = bounds[0]
        w[c0:c1] = 0.0
    elif t.name.startswith(("kl_", "lapped_kl_", "lapped_dct_")):
        b = int(t.metadata.get("block_size", 64))
        w[0::b] = 0.0
    elif t.name.startswith("union_"):
        # Unpenalize DC of both components
        split_idx = int(t.metadata["split_idx"])
        w[0] = 0.0
        w[split_idx] = 0.0
    elif t.name.startswith("qframe_"):
        w[:4] = 0.0
    elif t.name.startswith("dualtree_"):
        w[:2] = 0.0
    else:
        w[0] = 0.0
    return w


def _build_encoders(n: int, m: int, seed: int = 0) -> dict[str, Encoder]:
    q = max(1, int(round(n / m)))
    encs = {
        "decim": make_uniform_decimation(n, q=q),
        "jitter_strat": make_jittered_subsampling(n, m, stratified=True, seed=seed),
        "integrate_dump": make_integrate_and_dump(n, m=m),
        "fir_lowpass": make_analog_fir_decimation(n, m, mode="lowpass", taps=15),
        "fir_rand_rad": make_analog_fir_decimation(n, m, mode="random_rademacher", taps=15, seed=seed),
        "rand_demod_box": make_random_demodulator(n, m, accumulator="boxcar", seed=seed),
        "rand_demod_rc": make_random_demodulator(n, m, accumulator="leaky_rc", rc_alpha=0.80, seed=seed),
        "hadamard_unif": make_hadamard_encoder(n, m, seed=seed),
        "hadamard_ml": make_hadamard_multilevel_encoder(n, m, power_law=0.65, seed=seed),
        "gaussian": make_gaussian_encoder(n, m, seed=seed),
        "fourier_ml": make_fourier_real_encoder(n, m, mode="multilevel", power_law=0.65, seed=seed),
        "dct_lowpass": make_dct_encoder(n, m, mode="lowpass"),
    }
    return encs


def _cubic_spline_baseline(enc: Encoder, y: np.ndarray) -> np.ndarray:
    """Classical cubic spline interpolation baseline for time-domain sampling encoders."""
    idx = enc.metadata["indices"]
    scale = float(enc.metadata["scale"])
    vals = y / scale
    cs = CubicSpline(idx, vals, bc_type="natural", extrapolate=True)
    return np.asarray(cs(np.arange(enc.n, dtype=np.float64)), dtype=np.float64)


def _eval_method(
    windows: np.ndarray,
    enc: Encoder,
    reconstruct_fn: Callable[[np.ndarray], np.ndarray],
    label: dict[str, object],
) -> dict[str, object]:
    raw_l2s, cen_l2s, ac_l2s, snrs, corrs, times = [], [], [], [], [], []
    for z in windows:
        y = enc.encode(z)
        t0 = time.perf_counter()
        z_hat = reconstruct_fn(y)
        dt = time.perf_counter() - t0
        met = evaluate_reconstruction(z, z_hat, m=enc.m, runtime_s=dt)
        raw_l2s.append(met.rel_l2)
        cen_l2s.append(met.centered_rel_l2)
        ac_l2s.append(met.ac_rel_l2)
        snrs.append(met.centered_snr_db)
        corrs.append(met.pearson_r)
        times.append(dt)
    row = dict(label)
    row.update(
        {
            "n": enc.n,
            "m": enc.m,
            "rate": enc.rate,
            "analog_feasible": enc.analog_feasible,
            "centered_rel_l2_mean": float(np.mean(cen_l2s)),
            "centered_rel_l2_std": float(np.std(cen_l2s)),
            "raw_rel_l2_mean": float(np.mean(raw_l2s)),
            "ac_rel_l2_mean": float(np.mean(ac_l2s)),
            "centered_snr_db": float(np.mean(snrs)),
            "pearson_r": float(np.mean(corrs)),
            "ms_per_window": float(np.mean(times) * 1e3),
        }
    )
    return row


def _tune_lambda(
    val_subset: np.ndarray,
    enc: Encoder,
    solver_from_lam: Callable[[float, np.ndarray], np.ndarray],
    lam_grid: list[float],
) -> float:
    """Pick best regularization strength λ on a small calibration subset."""
    best_lam = lam_grid[0]
    best_err = float("inf")
    for lam in lam_grid:
        errs = []
        for z in val_subset:
            y = enc.encode(z)
            z_hat = solver_from_lam(lam, y)
            errs.append(evaluate_reconstruction(z, z_hat, m=enc.m).centered_rel_l2)
        mean_e = float(np.mean(errs))
        if np.isfinite(mean_e) and mean_e < best_err:
            best_err = mean_e
            best_lam = lam
    return best_lam


def run_stage_5a(
    part: str = "all",
    n: int = 1024,
    rate: float = 1.0 / 3.0,
    n_val: int = 8,
    seed: int = 2026,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Screen (5a1) all solvers on key encoders, and (5a2) all transforms × all encoders."""
    ds = CliveomeDataset()
    train_wins, _ = ds.extract_windows("train", window_size=n, n_windows=180, seed=seed)
    cal_wins, _ = ds.extract_windows("val", window_size=n, n_windows=3, seed=seed + 10)
    val_wins, _ = ds.extract_windows("val", window_size=n, n_windows=n_val, seed=seed + 20)

    m = int(round(n * rate))
    encs = _build_encoders(n, m, seed=seed)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    t_coif3 = make_dwt_transform(n, "coif3")
    tv1_op = make_tv_analysis_operator(n, order=1).analysis
    tv2_op = make_tv_analysis_operator(n, order=2).analysis

    solver_df: pd.DataFrame | None = None
    matrix_df: pd.DataFrame | None = None

    # ------------------------------------------------------------------
    # PART 1: Complete Solver Showdown across 6 representative encoders
    # ------------------------------------------------------------------
    if part in ("all", "5a1"):
        print("\n--- Stage 5A-1: Complete Solver Showdown (ρ ≈ 1/3, n=1024) ---", flush=True)
        solver_rows: list[dict[str, object]] = []
        rep_encoders = ["decim", "integrate_dump", "fir_lowpass", "rand_demod_box", "hadamard_ml", "gaussian"]
        k_sparse = int(round(0.38 * m))
        rc_c3, ml_c3 = int(t_coif3.metadata["root_count"]), int(t_coif3.metadata["max_level"])
        bounds_c3 = t_coif3.metadata["level_boundaries"]
        train_c3_mat = np.stack([t_coif3.forward(w) for w in train_wins[:60]])
        s_lvls_c3 = estimate_level_sparsities(train_c3_mat, bounds_c3, total_k=k_sparse)
        s_lvls_2k_c3 = estimate_level_sparsities(train_c3_mat, bounds_c3, total_k=min(2 * k_sparse, n - 1))

        for enc_name in rep_encoders:
            t_enc = time.perf_counter()
            print(f"  [5A-1] Evaluating all solvers on encoder={enc_name}...", flush=True)
            enc = encs[enc_name]
            A_c3 = enc.op @ t_coif3.synthesis
            w_zero_c3 = _zero_dc_weights(t_coif3)
            w_ml_c3 = multilevel_weights(n, bounds_c3, scheme="sqrt_level", unpenalized_levels=1)

            if enc_name in ("decim", "jitter_strat"):
                solver_rows.append(
                    _eval_method(
                        val_wins,
                        enc,
                        lambda y, e=enc: _cubic_spline_baseline(e, y),
                        {"encoder": enc_name, "transform": "spline_interp", "solver": "CubicSpline"},
                    )
                )
            if enc_name == "integrate_dump":
                starts = enc.metadata["starts"]
                ends = enc.metadata["ends"]
                mids = 0.5 * (starts + ends - 1.0)
                lens = (ends - starts).astype(np.float64)

                def _iad_spline(y: np.ndarray, m_=mids, l_=lens, n_=n) -> np.ndarray:
                    vals = y / np.sqrt(l_)
                    cs = CubicSpline(m_, vals, bc_type="natural", extrapolate=True)
                    return np.asarray(cs(np.arange(n_, dtype=np.float64)), dtype=np.float64)

                solver_rows.append(
                    _eval_method(
                        val_wins,
                        enc,
                        _iad_spline,
                        {"encoder": enc_name, "transform": "spline_interp", "solver": "CubicSpline_IAD"},
                    )
                )

            pk, p2k = make_plain_projectors(k_sparse)
            tk, t2k = make_tree_projectors(k_sparse, rc_c3, ml_c3)
            def lk(x: np.ndarray) -> np.ndarray:
                return level_sparse_projection(x, s_lvls_c3, bounds_c3)

            def l2k(x: np.ndarray) -> np.ndarray:
                return level_sparse_projection(x, s_lvls_2k_c3, bounds_c3)

            greedy_specs: list[tuple[str, Callable[[np.ndarray], np.ndarray]]] = [
                ("OMP", lambda y, A=A_c3: t_coif3.inverse(omp(A, y, k_sparse).x)),
                ("Tree-OMP", lambda y, A=A_c3: t_coif3.inverse(tree_omp(A, y, k_sparse, rc_c3, ml_c3).x)),
                ("IHT", lambda y, A=A_c3: t_coif3.inverse(iht(A, y, pk, max_iter=100).x)),
                ("Tree-IHT", lambda y, A=A_c3: t_coif3.inverse(iht(A, y, tk, max_iter=50, adaptive_step=False).x)),
                ("HTP", lambda y, A=A_c3: t_coif3.inverse(htp(A, y, pk, max_iter=15).x)),
                ("Tree-HTP", lambda y, A=A_c3: t_coif3.inverse(htp(A, y, tk, max_iter=15).x)),
                ("CoSaMP", lambda y, A=A_c3: t_coif3.inverse(cosamp(A, y, pk, p2k, max_iter=12).x)),
                ("Tree-CoSaMP", lambda y, A=A_c3: t_coif3.inverse(cosamp(A, y, tk, t2k, max_iter=12).x)),
                ("Levels-CoSaMP", lambda y, A=A_c3: t_coif3.inverse(cosamp(A, y, lk, l2k, max_iter=12).x)),
            ]
            for sname, sfn in greedy_specs:
                solver_rows.append(
                    _eval_method(
                        val_wins, enc, sfn, {"encoder": enc_name, "transform": "dwt_coif3", "solver": sname}
                    )
                )

            L_c3 = 1.05 * (A_c3.spectral_norm(n_iter=18) ** 2)
            lam_l1 = _tune_lambda(
                cal_wins,
                enc,
                lambda lam, y, A=A_c3, L=L_c3: t_coif3.inverse(
                    fista_l1(A, y, lam=lam, weights=w_zero_c3, max_iter=220, lipschitz=L).x
                ),
                [0.5, 2.0, 8.0, 25.0],
            )
            solver_rows.append(
                _eval_method(
                    val_wins,
                    enc,
                    lambda y, A=A_c3, L=L_c3, l_=lam_l1: t_coif3.inverse(
                        fista_l1(A, y, lam=l_, weights=w_zero_c3, max_iter=300, lipschitz=L).x
                    ),
                    {"encoder": enc_name, "transform": "dwt_coif3", "solver": f"FISTA-L1(λ={lam_l1})"},
                )
            )

            lam_wl1 = _tune_lambda(
                cal_wins,
                enc,
                lambda lam, y, A=A_c3, L=L_c3: t_coif3.inverse(
                    fista_l1(A, y, lam=lam, weights=w_ml_c3, max_iter=220, lipschitz=L).x
                ),
                [0.5, 2.0, 8.0, 25.0],
            )
            solver_rows.append(
                _eval_method(
                    val_wins,
                    enc,
                    lambda y, A=A_c3, L=L_c3, l_=lam_wl1: t_coif3.inverse(
                        fista_l1(A, y, lam=l_, weights=w_ml_c3, max_iter=300, lipschitz=L).x
                    ),
                    {"encoder": enc_name, "transform": "dwt_coif3", "solver": f"Weighted-L1(λ={lam_wl1})"},
                )
            )

            solver_rows.append(
                _eval_method(
                    val_wins,
                    enc,
                    lambda y, A=A_c3, l_=lam_wl1: t_coif3.inverse(
                        irls_reweighted_l1(A, y, lam=l_, n_outer=4, init_weights=w_ml_c3, max_iter_inner=180).x
                    ),
                    {"encoder": enc_name, "transform": "dwt_coif3", "solver": "IRLS-Reweighted-L1"},
                )
            )

            lam_tv1 = _tune_lambda(
                cal_wins,
                enc,
                lambda lam, y, op=enc.op: tv_fista(op, y, lam=lam, max_iter=200).x,
                [0.5, 2.0, 8.0, 25.0],
            )
            solver_rows.append(
                _eval_method(
                    val_wins,
                    enc,
                    lambda y, op=enc.op, l_=lam_tv1: tv_fista(op, y, lam=l_, max_iter=300).x,
                    {"encoder": enc_name, "transform": "tv_d1", "solver": f"TV-FISTA(λ={lam_tv1})"},
                )
            )

            lam_tv2 = _tune_lambda(
                cal_wins,
                enc,
                lambda lam, y, op=enc.op: chambolle_pock_analysis(op, tv2_op, y, lam=lam, max_iter=300).x,
                [1.0, 5.0, 20.0, 60.0],
            )
            solver_rows.append(
                _eval_method(
                    val_wins,
                    enc,
                    lambda y, op=enc.op, l_=lam_tv2: chambolle_pock_analysis(op, tv2_op, y, lam=l_, max_iter=450).x,
                    {"encoder": enc_name, "transform": "tv_d2", "solver": f"CP-Analysis-TV2(λ={lam_tv2})"},
                )
            )

            solver_rows.append(
                _eval_method(
                    val_wins,
                    enc,
                    lambda y, op=enc.op: chambolle_pock_analysis(
                        op, tv1_op, y, eps=0.01 * float(np.linalg.norm(y)), max_iter=450
                    ).x,
                    {"encoder": enc_name, "transform": "tv_d1", "solver": "CP-BPDN-TV1"},
                )
            )

            solver_rows.append(
                _eval_method(
                    val_wins,
                    enc,
                    lambda y, op=enc.op: d_amp(op, y, make_tv_denoiser(scale=0.8), max_iter=25, damping=0.35).x,
                    {"encoder": enc_name, "transform": "tv_d1", "solver": "D-AMP(TV)"},
                )
            )
            solver_rows.append(
                _eval_method(
                    val_wins,
                    enc,
                    lambda y, op=enc.op: d_amp(
                        op, y, make_swt_denoiser("coif3", level=4, scale=1.2), max_iter=25, damping=0.35
                    ).x,
                    {"encoder": enc_name, "transform": "swt_coif3", "solver": "D-AMP(SWT)"},
                )
            )
            sig_pnp_tv = _tune_lambda(
                cal_wins,
                enc,
                lambda s_, y, op=enc.op: pnp_admm(op, y, make_tv_denoiser(scale=1.0), sigma=s_, rho=1.0, max_iter=30).x,
                [1.0, 4.0, 12.0],
            )
            solver_rows.append(
                _eval_method(
                    val_wins,
                    enc,
                    lambda y, op=enc.op, s_=sig_pnp_tv: pnp_admm(
                        op, y, make_tv_denoiser(scale=1.0), sigma=s_, rho=1.0, max_iter=40
                    ).x,
                    {"encoder": enc_name, "transform": "tv_d1", "solver": f"PnP-ADMM(TV,σ={sig_pnp_tv})"},
                )
            )
            sig_pnp_swt = _tune_lambda(
                cal_wins,
                enc,
                lambda s_, y, op=enc.op: pnp_admm(
                    op, y, make_swt_denoiser("coif3", level=4, scale=1.0), sigma=s_, rho=1.0, max_iter=30
                ).x,
                [2.0, 6.0, 15.0],
            )
            solver_rows.append(
                _eval_method(
                    val_wins,
                    enc,
                    lambda y, op=enc.op, s_=sig_pnp_swt: pnp_admm(
                        op, y, make_swt_denoiser("coif3", level=4, scale=1.0), sigma=s_, rho=1.0, max_iter=40
                    ).x,
                    {"encoder": enc_name, "transform": "swt_coif3", "solver": f"PnP-ADMM(SWT,σ={sig_pnp_swt})"},
                )
            )
            solver_df = pd.DataFrame(solver_rows)
            solver_df.to_csv(RESULTS_DIR / "stage5a_solver_showdown.csv", index=False)
            print(f"    done {enc_name} in {time.perf_counter() - t_enc:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # PART 2: Full Transform × Encoder Matrix using strong Weighted-L1 / FISTA
    # ------------------------------------------------------------------
    if part in ("all", "5a2"):
        print("\n--- Stage 5A-2: Full Transform × Encoder Matrix (Weighted-L1, ρ ≈ 1/3, n=1024) ---", flush=True)
        t_haar = make_dwt_transform(n, "haar")
        t_sym4 = make_dwt_transform(n, "sym4")
        t_coif9 = make_dwt_transform(n, "coif9")
        t_bior22 = make_biorthogonal_dwt_transform(n, "bior2.2")
        t_bior44 = make_biorthogonal_dwt_transform(n, "bior4.4")
        t_dct = make_dct_transform(n)
        t_rfft = make_rfft_real_transform(n)
        t_wht = make_wht_transform(n)
        t_wp_haar = fit_corpus_wavelet_packet_transform(train_wins, "haar", max_level=5, cost="l1")
        t_swt_haar = make_swt_frame(n, "haar", level=4)
        t_swt_coif3 = make_swt_frame(n, "coif3", level=4)
        t_dt = make_dtcwt_frame(n, "sym4")
        t_lapped_dct = make_lapped_dct_gabor_frame(n, block_size=64)
        t_union_dh = make_union_frame(t_dct, t_haar, name="union_dct_haar")
        t_qmrot = fit_learned_quaternion_mrot(train_wins[:120], levels=6, lap=True, steps=220, lr=0.05, seed=0)
        t_qframe = make_quaternion_shift_frame(n, "coif3")
        t_kl = fit_block_kl_basis(train_wins, block_size=64, lapped=False)
        t_kl_lap = fit_block_kl_basis(train_wins, block_size=64, lapped=True)

        transforms_to_test: list[Transform] = [
            t_haar,
            t_sym4,
            t_coif3,
            t_coif9,
            t_bior22,
            t_bior44,
            t_dct,
            t_rfft,
            t_wht,
            t_wp_haar,
            t_swt_haar,
            t_swt_coif3,
            t_dt,
            t_lapped_dct,
            t_union_dh,
            t_qmrot,
            t_qframe,
            t_kl,
            t_kl_lap,
        ]
        all_encoder_names = [
            "decim",
            "jitter_strat",
            "integrate_dump",
            "fir_lowpass",
            "fir_rand_rad",
            "rand_demod_box",
            "rand_demod_rc",
            "hadamard_unif",
            "hadamard_ml",
            "gaussian",
            "fourier_ml",
            "dct_lowpass",
        ]

        matrix_csv = RESULTS_DIR / "stage5a_encoder_transform_matrix.csv"
        if matrix_csv.exists():
            prev_df = pd.read_csv(matrix_csv)
            matrix_rows: list[dict[str, object]] = prev_df.to_dict(orient="records")
            done_encoders = set(prev_df["encoder"].unique().tolist())
            print(f"  [5A-2] Resuming with {len(done_encoders)} already completed encoders: {sorted(done_encoders)}", flush=True)
        else:
            matrix_rows = []
            done_encoders = set()

        for enc_name in all_encoder_names:
            if enc_name in done_encoders:
                continue
            t_enc = time.perf_counter()
            print(f"  [5A-2] Sweeping 20 transforms on encoder={enc_name}...", flush=True)
            enc = encs[enc_name]
            if enc_name == "dct_lowpass":
                matrix_rows.append(
                    _eval_method(
                        val_wins,
                        enc,
                        lambda y, op=enc.op: op.rmatvec(y),
                        {"encoder": enc_name, "transform": "dct", "solver": "DirectLowpass"},
                    )
                )
                continue

            lam_tv = _tune_lambda(
                cal_wins,
                enc,
                lambda lam, y, op=enc.op: tv_fista(op, y, lam=lam, max_iter=180).x,
                [1.0, 4.0, 15.0],
            )
            matrix_rows.append(
                _eval_method(
                    val_wins,
                    enc,
                    lambda y, op=enc.op, l_=lam_tv: tv_fista(op, y, lam=l_, max_iter=260).x,
                    {"encoder": enc_name, "transform": "tv_d1", "solver": "TV-FISTA"},
                )
            )

            for t in transforms_to_test:
                assert t.synthesis is not None
                A = enc.op @ t.synthesis
                L_lip = 1.05 * (A.spectral_norm(n_iter=15) ** 2)
                bounds = t.metadata.get("level_boundaries")
                if bounds is not None and t.p == n and t.metadata.get("family") in (
                    "dwt",
                    "biorthogonal",
                    "harmonic",
                    "sequency",
                    "quaternion_mrot",
                ):
                    w = multilevel_weights(t.p, bounds, scheme="sqrt_level", unpenalized_levels=1)
                    solver_tag = "Weighted-L1"
                else:
                    w = _zero_dc_weights(t)
                    solver_tag = "FISTA-L1(zeroDC)"

                lam_best = _tune_lambda(
                    cal_wins,
                    enc,
                    lambda lam, y, A_=A, w_=w, L_=L_lip, t_=t: t_.inverse(
                        fista_l1(A_, y, lam=lam, weights=w_, max_iter=180, lipschitz=L_).x
                    ),
                    [0.5, 2.5, 10.0],
                )
                matrix_rows.append(
                    _eval_method(
                        val_wins,
                        enc,
                        lambda y, A_=A, w_=w, L_=L_lip, t_=t, l_=lam_best: t_.inverse(
                            fista_l1(A_, y, lam=l_, weights=w_, max_iter=260, lipschitz=L_).x
                        ),
                        {"encoder": enc_name, "transform": t.name, "solver": solver_tag},
                    )
                )

            matrix_df = pd.DataFrame(matrix_rows)
            matrix_df.to_csv(RESULTS_DIR / "stage5a_encoder_transform_matrix.csv", index=False)
            print(f"    done {enc_name} in {time.perf_counter() - t_enc:.1f}s", flush=True)

    return solver_df, matrix_df


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["5a1", "5a2", "all"], default="all")
    args = parser.parse_args()

    solver_df, matrix_df = run_stage_5a(part=args.part)
    if solver_df is not None:
        print("\n=== STAGE 5A-1: TOP 25 SOLVERS (by centered_rel_l2) ===")
        print(
            solver_df.sort_values("centered_rel_l2_mean")[
                ["encoder", "transform", "solver", "centered_rel_l2_mean", "raw_rel_l2_mean", "centered_snr_db", "pearson_r", "ms_per_window"]
            ]
            .head(25)
            .to_string(index=False)
        )
        print("\n=== STAGE 5A-1: BEST SOLVER PER ENCODER ===")
        best_s = solver_df.loc[solver_df.groupby("encoder")["centered_rel_l2_mean"].idxmin()]
        print(
            best_s.sort_values("centered_rel_l2_mean")[
                ["encoder", "transform", "solver", "centered_rel_l2_mean", "raw_rel_l2_mean", "centered_snr_db"]
            ].to_string(index=False)
        )
    if matrix_df is not None:
        print("\n=== STAGE 5A-2: TOP 25 (ENCODER x TRANSFORM) PAIRS (by centered_rel_l2) ===")
        print(
            matrix_df.sort_values("centered_rel_l2_mean")[
                ["encoder", "transform", "solver", "analog_feasible", "centered_rel_l2_mean", "raw_rel_l2_mean", "centered_snr_db", "pearson_r"]
            ]
            .head(25)
            .to_string(index=False)
        )
        print("\n=== STAGE 5A-2: BEST TRANSFORM PER ENCODER ===")
        best_m = matrix_df.loc[matrix_df.groupby("encoder")["centered_rel_l2_mean"].idxmin()]
        print(
            best_m.sort_values("centered_rel_l2_mean")[
                ["encoder", "transform", "solver", "analog_feasible", "centered_rel_l2_mean", "raw_rel_l2_mean", "centered_snr_db"]
            ].to_string(index=False)
        )
