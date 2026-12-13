"""Master Multi-Rate Benchmark (Stages 5B & 6): Linear DSP, Classical CS,
Analog-Feasible Encoders, Jointly Optimized Sensing Matrices, and Neural Autoencoders.

Evaluated strictly on held-out TEST reads from ``cliveome.pod5`` across compression
rates ρ ∈ {0.15, 0.20, 0.25, 1/3, 0.50} (zero data leakage: all learned filters,
joint matrices, dictionaries, and neural weights are fit on ``train`` and model-
selected on ``val``).
"""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
import pandas as pd

from ncs.config import RESULTS_DIR
from ncs.core import evaluate_reconstruction, stack_operators
from ncs.data import CliveomeDataset
from ncs.encoders import (
    Encoder,
    fit_analog_frontend_cnn_decoder,
    fit_conv1d_autoencoder,
    fit_joint_block_sensing_and_basis,
    fit_learned_analog_fir,
    make_analog_bessel_decimation,
    make_analog_fir_decimation,
    make_dct_encoder,
    make_gaussian_encoder,
    make_hadamard_multilevel_encoder,
    make_integrate_and_dump,
    make_uniform_decimation,
)
from ncs.solvers import (
    chambolle_pock_analysis,
    fista_l1,
    linear_tikhonov_smooth,
    multilevel_weights,
    tv_fista,
)
from ncs.transforms import (
    make_dwt_transform,
    make_lapped_dct_gabor_frame,
    make_quaternion_shift_frame,
    make_tv_analysis_operator,
)


def _eval_on_test(
    test_windows: np.ndarray,
    reconstruct_from_z: Callable[[np.ndarray], np.ndarray],
    m: int,
    meta: dict[str, object],
) -> dict[str, object]:
    raw_l2s, cen_l2s, ac_l2s, snrs, corrs, times = [], [], [], [], [], []
    n = int(test_windows.shape[1])
    for z in test_windows:
        t0 = time.perf_counter()
        z_hat = reconstruct_from_z(z)
        dt = time.perf_counter() - t0
        met = evaluate_reconstruction(z, z_hat, m=m, runtime_s=dt)
        raw_l2s.append(met.rel_l2)
        cen_l2s.append(met.centered_rel_l2)
        ac_l2s.append(met.ac_rel_l2)
        snrs.append(met.centered_snr_db)
        corrs.append(met.pearson_r)
        times.append(dt)
    row = dict(meta)
    row.update(
        {
            "n": n,
            "m": int(m),
            "rate": float(m / n),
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


def _tune_lam_on_val(
    val_wins: np.ndarray,
    enc: Encoder,
    solver_fn: Callable[[float, np.ndarray], np.ndarray],
    grid: list[float],
) -> float:
    best_l = grid[0]
    best_e = float("inf")
    for lam in grid:
        errs = [
            evaluate_reconstruction(z, solver_fn(lam, enc.encode(z)), enc.m).centered_rel_l2
            for z in val_wins
        ]
        me = float(np.mean(errs))
        if np.isfinite(me) and me < best_e:
            best_e = me
            best_l = lam
    return best_l


def run_master_multirate_benchmark(
    n: int = 1024,
    rates: list[float] | None = None,
    n_train: int = 400,
    n_val: int = 40,
    n_test: int = 20,
    seed: int = 2026,
) -> pd.DataFrame:
    if rates is None:
        rates = [0.15, 0.20, 0.25, 1.0 / 3.0, 0.50]

    ds = CliveomeDataset()
    print(f"Loading leak-free cliveome splits: train={n_train}, val={n_val}, test={n_test} (n={n})...", flush=True)
    train_wins, _ = ds.extract_windows("train", window_size=n, n_windows=n_train, seed=seed, windows_per_read=2)
    val_wins, _ = ds.extract_windows("val", window_size=n, n_windows=n_val, seed=seed + 100)
    test_wins, _ = ds.extract_windows("test", window_size=n, n_windows=n_test, seed=seed + 200)
    cal_wins = val_wins[:4]

    d1 = make_tv_analysis_operator(n, order=1).analysis
    d2 = make_tv_analysis_operator(n, order=2).analysis
    hyb_d12 = stack_operators([d1, d2], [1.0, 0.25], name="TV1+0.25TV2")
    t_coif3 = make_dwt_transform(n, "coif3")
    w_ml_c3 = multilevel_weights(n, t_coif3.metadata["level_boundaries"], scheme="sqrt_level", unpenalized_levels=1)
    t_lapped_dct = make_lapped_dct_gabor_frame(n, block_size=64)
    w_ldct = np.ones(t_lapped_dct.p, dtype=np.float64)
    w_ldct[0::64] = 0.0
    t_qframe = make_quaternion_shift_frame(n, "coif3")
    w_qf = np.ones(t_qframe.p, dtype=np.float64)
    w_qf[:4] = 0.0

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = RESULTS_DIR / "master_multirate_test_benchmark.csv"
    if out_csv.exists():
        rows = pd.read_csv(out_csv).to_dict(orient="records")
        done_rates = set(round(float(r["target_rate"]), 4) for r in rows)
        print(f"Resuming master benchmark; already done target rates: {sorted(done_rates)}", flush=True)
    else:
        rows = []
        done_rates = set()

    for rate in rates:
        rkey = round(float(rate), 4)
        if rkey in done_rates:
            continue
        t_rate = time.perf_counter()
        m = int(round(n * rate))
        q = max(1, int(round(n / m)))
        print(f"\n================ MASTER BENCHMARK RATE ρ = {rate:.3f} (m={m}/{n}) ================", flush=True)

        # Build encoders at this rate
        enc_dct_lp = make_dct_encoder(n, m, mode="lowpass")
        enc_fir = make_analog_fir_decimation(n, m, mode="lowpass", taps=25)
        enc_bessel = make_analog_bessel_decimation(n, m, order=4, cutoff_scale=0.90)
        enc_iad = make_integrate_and_dump(n, m=m)
        enc_decim = make_uniform_decimation(n, q=q)
        enc_had_ml = make_hadamard_multilevel_encoder(n, m, power_law=0.75, seed=seed)
        enc_gauss = make_gaussian_encoder(n, m, seed=seed)

        # --- 1. Reference linear & CS baselines ---
        rows.append(
            _eval_on_test(
                test_wins,
                lambda z, e=enc_dct_lp: e.op.rmatvec(e.encode(z)),
                m=enc_dct_lp.m,
                meta={"target_rate": rkey, "category": "linear_ref", "method": "dct_lowpass + DirectLP", "encoder": "dct_lowpass", "decoder": "DirectLP", "analog_feasible": False},
            )
        )
        lam_dlp = _tune_lam_on_val(cal_wins, enc_dct_lp, lambda l_, y, op=enc_dct_lp.op: tv_fista(op, y, lam=l_, max_iter=250).x, [0.3, 1.0, 3.0])
        rows.append(
            _eval_on_test(
                test_wins,
                lambda z, e=enc_dct_lp, l_=lam_dlp: tv_fista(e.op, e.encode(z), lam=l_, max_iter=350).x,
                m=enc_dct_lp.m,
                meta={"target_rate": rkey, "category": "cs_ref", "method": "dct_lowpass + TV-FISTA", "encoder": "dct_lowpass", "decoder": "TV-FISTA", "analog_feasible": False},
            )
        )

        # --- 2. Analog FIR Low-Pass + Linear vs TV vs Hybrid-TV vs Lapped-DCT ---
        rows.append(
            _eval_on_test(
                test_wins,
                lambda z, e=enc_fir: linear_tikhonov_smooth(e.op, d2, e.encode(z), lam=0.02, max_iter=200).x,
                m=enc_fir.m,
                meta={"target_rate": rkey, "category": "linear_analog", "method": "fir_lowpass + Linear(D2)", "encoder": "fir_lowpass", "decoder": "Linear(D2)", "analog_feasible": True},
            )
        )
        lam_fir_tv = _tune_lam_on_val(cal_wins, enc_fir, lambda l_, y, op=enc_fir.op: tv_fista(op, y, lam=l_, max_iter=250).x, [0.25, 0.6, 1.5, 4.0])
        rows.append(
            _eval_on_test(
                test_wins,
                lambda z, e=enc_fir, l_=lam_fir_tv: tv_fista(e.op, e.encode(z), lam=l_, max_iter=350).x,
                m=enc_fir.m,
                meta={"target_rate": rkey, "category": "cs_analog", "method": "fir_lowpass + TV-FISTA", "encoder": "fir_lowpass", "decoder": "TV-FISTA", "analog_feasible": True},
            )
        )
        lam_fir_hyb = _tune_lam_on_val(cal_wins, enc_fir, lambda l_, y, op=enc_fir.op: chambolle_pock_analysis(op, hyb_d12, y, lam=l_, max_iter=350).x, [0.3, 0.8, 2.0])
        rows.append(
            _eval_on_test(
                test_wins,
                lambda z, e=enc_fir, l_=lam_fir_hyb: chambolle_pock_analysis(e.op, hyb_d12, e.encode(z), lam=l_, max_iter=450).x,
                m=enc_fir.m,
                meta={"target_rate": rkey, "category": "cs_analog", "method": "fir_lowpass + Hybrid(TV1+TV2)", "encoder": "fir_lowpass", "decoder": "Hybrid-TV1+TV2", "analog_feasible": True},
            )
        )
        A_fir_ldct = enc_fir.op @ t_lapped_dct.synthesis
        L_fl = 1.05 * (A_fir_ldct.spectral_norm(n_iter=15) ** 2)
        lam_fl = _tune_lam_on_val(cal_wins, enc_fir, lambda l_, y, A_=A_fir_ldct, L_=L_fl: t_lapped_dct.inverse(fista_l1(A_, y, lam=l_, weights=w_ldct, max_iter=200, lipschitz=L_).x), [0.5, 2.0, 6.0])
        rows.append(
            _eval_on_test(
                test_wins,
                lambda z, e=enc_fir, A_=A_fir_ldct, L_=L_fl, l_=lam_fl: t_lapped_dct.inverse(fista_l1(A_, e.encode(z), lam=l_, weights=w_ldct, max_iter=300, lipschitz=L_).x),
                m=enc_fir.m,
                meta={"target_rate": rkey, "category": "cs_analog", "method": "fir_lowpass + LappedDCT-L1", "encoder": "fir_lowpass", "decoder": "FISTA(LappedDCT)", "analog_feasible": True},
            )
        )

        # --- 3. Passive Analog Bessel LPF (ONT ASIC model) + Linear vs TV ---
        rows.append(
            _eval_on_test(
                test_wins,
                lambda z, e=enc_bessel: linear_tikhonov_smooth(e.op, d2, e.encode(z), lam=0.02, max_iter=200).x,
                m=enc_bessel.m,
                meta={"target_rate": rkey, "category": "linear_analog", "method": "bessel_lpf + Linear(D2)", "encoder": "bessel_lpf_o4", "decoder": "Linear(D2)", "analog_feasible": True},
            )
        )
        lam_bes_tv = _tune_lam_on_val(cal_wins, enc_bessel, lambda l_, y, op=enc_bessel.op: tv_fista(op, y, lam=l_, max_iter=250).x, [0.25, 0.6, 1.5, 4.0])
        rows.append(
            _eval_on_test(
                test_wins,
                lambda z, e=enc_bessel, l_=lam_bes_tv: tv_fista(e.op, e.encode(z), lam=l_, max_iter=350).x,
                m=enc_bessel.m,
                meta={"target_rate": rkey, "category": "cs_analog", "method": "bessel_lpf + TV-FISTA", "encoder": "bessel_lpf_o4", "decoder": "TV-FISTA", "analog_feasible": True},
            )
        )

        # --- 4. Integrate-and-Dump + Quaternion 4-Phase Frame & Multilevel Hadamard + TV & Gaussian + TV/Coif3 ---
        A_iad_qf = enc_iad.op @ t_qframe.synthesis
        L_iq = 1.05 * (A_iad_qf.spectral_norm(n_iter=15) ** 2)
        lam_iq = _tune_lam_on_val(cal_wins, enc_iad, lambda l_, y, A_=A_iad_qf, L_=L_iq: t_qframe.inverse(fista_l1(A_, y, lam=l_, weights=w_qf, max_iter=200, lipschitz=L_).x), [0.5, 2.0, 6.0])
        rows.append(
            _eval_on_test(
                test_wins,
                lambda z, e=enc_iad, A_=A_iad_qf, L_=L_iq, l_=lam_iq: t_qframe.inverse(fista_l1(A_, e.encode(z), lam=l_, weights=w_qf, max_iter=300, lipschitz=L_).x),
                m=enc_iad.m,
                meta={"target_rate": rkey, "category": "cs_analog", "method": "integrate_dump + QFrame(coif3)", "encoder": "integrate_dump", "decoder": "FISTA(QFrame)", "analog_feasible": True},
            )
        )
        lam_iad_hyb = _tune_lam_on_val(cal_wins, enc_iad, lambda l_, y, op=enc_iad.op: chambolle_pock_analysis(op, hyb_d12, y, lam=l_, max_iter=300).x, [0.3, 1.0, 3.0])
        rows.append(
            _eval_on_test(
                test_wins,
                lambda z, e=enc_iad, l_=lam_iad_hyb: chambolle_pock_analysis(e.op, hyb_d12, e.encode(z), lam=l_, max_iter=420).x,
                m=enc_iad.m,
                meta={"target_rate": rkey, "category": "cs_analog", "method": "integrate_dump + Hybrid(TV1+TV2)", "encoder": "integrate_dump", "decoder": "Hybrid-TV1+TV2", "analog_feasible": True},
            )
        )

        lam_had = _tune_lam_on_val(cal_wins, enc_had_ml, lambda l_, y, op=enc_had_ml.op: tv_fista(op, y, lam=l_, max_iter=250).x, [0.5, 2.0, 6.0])
        rows.append(
            _eval_on_test(
                test_wins,
                lambda z, e=enc_had_ml, l_=lam_had: tv_fista(e.op, e.encode(z), lam=l_, max_iter=350).x,
                m=enc_had_ml.m,
                meta={"target_rate": rkey, "category": "cs_analog", "method": "hadamard_ml + TV-FISTA", "encoder": "hadamard_ml", "decoder": "TV-FISTA", "analog_feasible": True},
            )
        )

        lam_g_tv = _tune_lam_on_val(cal_wins, enc_gauss, lambda l_, y, op=enc_gauss.op: tv_fista(op, y, lam=l_, max_iter=250).x, [0.5, 2.0, 6.0])
        rows.append(
            _eval_on_test(
                test_wins,
                lambda z, e=enc_gauss, l_=lam_g_tv: tv_fista(e.op, e.encode(z), lam=l_, max_iter=350).x,
                m=enc_gauss.m,
                meta={"target_rate": rkey, "category": "cs_ref", "method": "gaussian + TV-FISTA", "encoder": "gaussian", "decoder": "TV-FISTA", "analog_feasible": False},
            )
        )
        A_g_c3 = enc_gauss.op @ t_coif3.synthesis
        L_gc3 = 1.05 * (A_g_c3.spectral_norm(n_iter=15) ** 2)
        lam_gc3 = _tune_lam_on_val(cal_wins, enc_gauss, lambda l_, y, A_=A_g_c3, L_=L_gc3: t_coif3.inverse(fista_l1(A_, y, lam=l_, weights=w_ml_c3, max_iter=200, lipschitz=L_).x), [0.5, 2.0, 6.0])
        rows.append(
            _eval_on_test(
                test_wins,
                lambda z, e=enc_gauss, A_=A_g_c3, L_=L_gc3, l_=lam_gc3: t_coif3.inverse(fista_l1(A_, e.encode(z), lam=l_, weights=w_ml_c3, max_iter=300, lipschitz=L_).x),
                m=enc_gauss.m,
                meta={"target_rate": rkey, "category": "cs_ref", "method": "gaussian + WeightedL1(coif3)", "encoder": "gaussian", "decoder": "Weighted-L1(coif3)", "analog_feasible": False},
            )
        )

        # --- 5. Direction 1B: Jointly Trained Linear Encoders (Learned Analog FIR, Continuous & Binary Block Φ+D) ---
        print(f"  [1B] Training Learned Analog FIR + Joint Continuous/Binary (Φ, D) for ρ={rate:.3f}...", flush=True)
        res_lfir = fit_learned_analog_fir(train_wins, n=n, m=m, taps=15, steps=300, lr=0.02, seed=seed)
        rows.append(
            _eval_on_test(
                test_wins,
                lambda z, r_=res_lfir: r_.decode_fn(r_.encoder.encode(z)),
                m=res_lfir.encoder.m,
                meta={"target_rate": rkey, "category": "joint_analog", "method": "learned_fir_t15 + MatchedLinear", "encoder": "learned_fir_t15", "decoder": "MatchedLinear", "analog_feasible": True},
            )
        )
        lam_lfir_tv = _tune_lam_on_val(cal_wins, res_lfir.encoder, lambda l_, y, op=res_lfir.encoder.op: tv_fista(op, y, lam=l_, max_iter=250).x, [0.25, 0.6, 1.5, 4.0])
        rows.append(
            _eval_on_test(
                test_wins,
                lambda z, e=res_lfir.encoder, l_=lam_lfir_tv: tv_fista(e.op, e.encode(z), lam=l_, max_iter=350).x,
                m=res_lfir.encoder.m,
                meta={"target_rate": rkey, "category": "joint_analog", "method": "learned_fir_t15 + TV-FISTA", "encoder": "learned_fir_t15", "decoder": "TV-FISTA", "analog_feasible": True},
            )
        )

        m_blk = max(4, int(round(64 * rate)))
        res_jcont = fit_joint_block_sensing_and_basis(
            train_wins, block_size=64, m_block=m_blk, n_atoms=64, binary_phi=False, n_unroll=8, steps=450, lr=0.015, seed=seed
        )
        rows.append(
            _eval_on_test(
                test_wins,
                lambda z, r_=res_jcont: r_.decode_fn(r_.encoder.encode(z)),
                m=res_jcont.encoder.m,
                meta={"target_rate": rkey, "category": "joint_linear", "method": "joint_linear_phi + UnrolledISTA", "encoder": "joint_linear_phi", "decoder": "UnrolledISTA", "analog_feasible": False},
            )
        )
        lam_jc_tv = _tune_lam_on_val(cal_wins, res_jcont.encoder, lambda l_, y, op=res_jcont.encoder.op: tv_fista(op, y, lam=l_, max_iter=200).x, [0.5, 2.0, 6.0])
        rows.append(
            _eval_on_test(
                test_wins,
                lambda z, e=res_jcont.encoder, l_=lam_jc_tv: tv_fista(e.op, e.encode(z), lam=l_, max_iter=300).x,
                m=res_jcont.encoder.m,
                meta={"target_rate": rkey, "category": "joint_linear", "method": "joint_linear_phi + TV-FISTA", "encoder": "joint_linear_phi", "decoder": "TV-FISTA", "analog_feasible": False},
            )
        )

        res_jbin = fit_joint_block_sensing_and_basis(
            train_wins, block_size=64, m_block=m_blk, n_atoms=64, binary_phi=True, n_unroll=8, steps=450, lr=0.015, seed=seed
        )
        rows.append(
            _eval_on_test(
                test_wins,
                lambda z, r_=res_jbin: r_.decode_fn(r_.encoder.encode(z)),
                m=res_jbin.encoder.m,
                meta={"target_rate": rkey, "category": "joint_analog", "method": "joint_binary_phi + UnrolledISTA", "encoder": "joint_binary_phi", "decoder": "UnrolledISTA", "analog_feasible": True},
            )
        )

        # --- 6. Direction 1C: Analog-Frontend Residual CNN Decoders & End-to-End 1D-Conv Autoencoder ---
        print(f"  [1C] Training Analog-Frontend CNN Decoders & 1D-Conv Autoencoder for ρ={rate:.3f}...", flush=True)
        for ename, enc_obj in [
            ("decim", enc_decim),
            ("integrate_dump", enc_iad),
            ("fir_lowpass", enc_fir),
            ("bessel_lpf", enc_bessel),
        ]:
            cnn_model = fit_analog_frontend_cnn_decoder(
                enc_obj, train_wins, val_wins, channels=24, epochs=25, batch_size=32, lr=3e-3, seed=seed
            )
            rows.append(
                _eval_on_test(
                    test_wins,
                    cnn_model.reconstruct,
                    m=enc_obj.m,
                    meta={"target_rate": rkey, "category": "neural_analog_frontend", "method": f"{ename} + ResCNN", "encoder": ename, "decoder": "ResCNN", "analog_feasible": True},
                )
            )

        ae_model = fit_conv1d_autoencoder(
            train_wins, val_wins, m=m, channels=24, epochs=30, batch_size=32, lr=3e-3, seed=seed
        )
        rows.append(
            _eval_on_test(
                test_wins,
                ae_model.reconstruct,
                m=m,
                meta={"target_rate": rkey, "category": "neural_ae", "method": "Conv1D_Autoencoder", "encoder": "Conv1D_Enc", "decoder": "Conv1D_Dec", "analog_feasible": False},
            )
        )

        df = pd.DataFrame(rows)
        df.to_csv(out_csv, index=False)
        print(f"  Completed ρ={rate:.3f} in {time.perf_counter() - t_rate:.1f}s!", flush=True)
        sub = df[df["target_rate"] == rkey].sort_values("centered_rel_l2_mean")
        print(sub[["method", "analog_feasible", "rate", "centered_rel_l2_mean", "raw_rel_l2_mean", "centered_snr_db", "pearson_r"]].to_string(index=False), flush=True)

    return pd.DataFrame(rows)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--rates", type=float, nargs="+", default=[0.15, 0.20, 0.25, 1.0 / 3.0, 0.50])
    args = parser.parse_args()

    df = run_master_multirate_benchmark(rates=args.rates)
    print("\n================ MASTER SUMMARY: CENTERED RELATIVE L2 ERROR BY RATE ================")
    piv = df.pivot_table(index=["method", "analog_feasible"], columns="target_rate", values="centered_rel_l2_mean")
    sort_col = round(1.0 / 3.0, 4) if round(1.0 / 3.0, 4) in piv.columns else piv.columns[0]
    print(piv.sort_values(sort_col).to_string())
