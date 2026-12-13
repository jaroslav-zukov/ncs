"""Step 8 Validation: Full arbitrary-length read reconstruction on held-out cliveome.pod5 test reads.

Validates that our winning analog-feasible sampling + reconstruction mechanisms
scale seamlessly to un-truncated arbitrary-length ONT reads (11k–80k+ samples)
via BOTH non-overlapping block windowing and true zero-overhead 50%-overlap COLA
Hann streaming windowing, eliminating block-edge seam artifacts.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.signal import bessel, firwin, lfilter

from ncs.config import RESULTS_DIR
from ncs.core import evaluate_reconstruction, stack_operators
from ncs.data import (
    CliveomeDataset,
    reconstruct_full_read_blocks,
    reconstruct_stream_ola,
)
from ncs.encoders import (
    fit_analog_frontend_cnn_decoder,
    make_analog_bessel_decimation,
    make_analog_fir_decimation,
    make_hadamard_multilevel_encoder,
    make_integrate_and_dump,
)
from ncs.solvers import chambolle_pock_analysis, linear_tikhonov_smooth, tv_fista
from ncs.transforms import make_tv_analysis_operator


def _seam_vs_interior_rmse(z_true: np.ndarray, z_hat: np.ndarray, window_size: int, margin: int = 8) -> tuple[float, float]:
    """Compare RMSE within ``margin`` samples of block boundaries vs block interiors."""
    err2 = (z_true - z_hat) ** 2
    n = len(z_true)
    idx = np.arange(n)
    rem = idx % window_size
    is_seam = ((rem < margin) | (rem >= window_size - margin)) & (idx >= margin) & (idx < n - margin)
    is_int = (~is_seam) & (idx >= margin) & (idx < n - margin)
    seam_rmse = float(np.sqrt(np.mean(err2[is_seam]))) if np.any(is_seam) else 0.0
    int_rmse = float(np.sqrt(np.mean(err2[is_int]))) if np.any(is_int) else 0.0
    return seam_rmse, int_rmse


def run_full_read_validation(
    n_reads: int = 6,
    window_size: int = 1020,  # Even and (window_size // 2 = 510) divisible by q=3!
    q: int = 3,
    seed: int = 2026,
) -> pd.DataFrame:
    """Validate full arbitrary-length cliveome TEST reads at q=3 (ρ = 1/3, zero truncation)."""
    ds = CliveomeDataset()
    # Select 6 diverse real test reads of arbitrary non-power-of-two lengths between 15k and 50k samples
    test_reads = list(
        ds.iter_reads(split="test", limit=n_reads, min_length=15000, max_length=55000, calibrated=True, seed=seed)
    )
    print(f"Loaded {len(test_reads)} full arbitrary-length TEST reads:", flush=True)
    for rid, sig in test_reads:
        print(f"  read={rid[:12]}... length={len(sig)} (non-pow2, mean={sig.mean():.1f} pA, std={sig.std():.1f} pA)", flush=True)

    # Also train a lightweight analog-frontend CNN decoder strictly on train/val windows of length window_size
    n_win = int(window_size)
    m_win = n_win // q
    enc_fir_win = make_analog_fir_decimation(n_win, m_win, mode="lowpass", taps=25)
    enc_bes_win = make_analog_bessel_decimation(n_win, m_win, order=4, cutoff_scale=0.90)
    enc_iad_win = make_integrate_and_dump(n_win, q=q)

    train_w, _ = ds.extract_windows("train", window_size=n_win, n_windows=240, seed=seed, windows_per_read=2)
    val_w, _ = ds.extract_windows("val", window_size=n_win, n_windows=24, seed=seed + 10)
    print("Training analog-frontend ResCNN decoder on train split for full-read comparison...", flush=True)
    cnn_fir = fit_analog_frontend_cnn_decoder(
        enc_fir_win, train_w, val_w, channels=24, epochs=22, batch_size=32, lr=3e-3, seed=seed
    )

    # For block Hadamard (power of 2 = 1024)
    n_pow2 = 1024
    m_pow2 = n_pow2 // q
    enc_had_pow2 = make_hadamard_multilevel_encoder(n_pow2, m_pow2, power_law=0.75, seed=seed)

    # Shared streaming analog filter kernels (exact physical continuous streams!)
    h_fir = firwin(25, cutoff=0.95 / q, window="hamming")
    h_fir = h_fir / np.linalg.norm(h_fir)
    b_bes, a_bes = bessel(4, 0.90 / q, btype="low", norm="phase")

    d1_w = make_tv_analysis_operator(n_win, order=1).analysis
    d2_w = make_tv_analysis_operator(n_win, order=2).analysis
    hyb_w = stack_operators([d1_w, d2_w], [1.0, 0.25], name="TV1+0.25TV2")

    def stream_fir_encode(padded: np.ndarray) -> np.ndarray:
        # Zero-phase symmetric reflect-padded FIR then q-decimation across the full read
        half = len(h_fir) // 2
        ext = np.pad(padded, (half, half), mode="reflect")
        conv = np.convolve(ext, h_fir, mode="valid")
        return conv[::q]

    def stream_iad_encode(padded: np.ndarray) -> np.ndarray:
        return np.sum(padded.reshape(-1, q), axis=1) / np.sqrt(float(q))

    def stream_bessel_encode(padded: np.ndarray) -> np.ndarray:
        # Causal analog Bessel filter across the ENTIRE read in one continuous pass!
        # Warm-start steady state at padded[0] (physical resting baseline)
        zi_scale = padded[0]
        filtered = lfilter(b_bes, a_bes, padded - zi_scale) + zi_scale
        return filtered[::q]

    rows: list[dict[str, object]] = []
    saved_example: dict[str, np.ndarray] = {}

    for r_idx, (rid, sig) in enumerate(test_reads):
        L = len(sig)
        print(f"\n[Full Read {r_idx + 1}/{len(test_reads)}] id={rid[:12]}... L={L}", flush=True)

        # 1. Bare uniform decimation + CubicSpline (classical full-read baseline)
        t0 = time.perf_counter()
        idx_dec = np.arange(0, L, q)
        cs = CubicSpline(idx_dec, sig[idx_dec], bc_type="natural", extrapolate=True)
        rec_spline = np.asarray(cs(np.arange(L, dtype=np.float64)), dtype=np.float64)
        dt = time.perf_counter() - t0
        met = evaluate_reconstruction(sig, rec_spline, m=len(idx_dec), runtime_s=dt)
        seam, intr = _seam_vs_interior_rmse(sig, rec_spline, n_win)
        rows.append({"read_id": rid, "length": L, "method": "decim_q3 + CubicSpline (stream)", "windowing": "stream", "rate": len(idx_dec) / L, "centered_rel_l2": met.centered_rel_l2, "raw_rel_l2": met.rel_l2, "centered_snr_db": met.centered_snr_db, "pearson_r": met.pearson_r, "seam_rmse": seam, "interior_rmse": intr, "ksamples_per_s": (L / 1e3) / max(dt, 1e-6)})

        # 2. Analog FIR (taps=25) + Linear(D2) via zero-overhead COLA streaming
        t0 = time.perf_counter()
        res_fir_lin = reconstruct_stream_ola(
            sig,
            window_size=n_win,
            decimation_factor=q,
            encode_stream_fn=stream_fir_encode,
            reconstruct_window_from_y=lambda y: linear_tikhonov_smooth(enc_fir_win.op, d2_w, y, lam=0.02, max_iter=150).x,
        )
        dt = time.perf_counter() - t0
        met = evaluate_reconstruction(sig, res_fir_lin.reconstructed, m=res_fir_lin.total_measurements, runtime_s=dt)
        seam, intr = _seam_vs_interior_rmse(sig, res_fir_lin.reconstructed, n_win)
        rows.append({"read_id": rid, "length": L, "method": "fir_lowpass + Linear(D2) [COLA]", "windowing": "COLA_stream", "rate": res_fir_lin.effective_rate, "centered_rel_l2": met.centered_rel_l2, "raw_rel_l2": met.rel_l2, "centered_snr_db": met.centered_snr_db, "pearson_r": met.pearson_r, "seam_rmse": seam, "interior_rmse": intr, "ksamples_per_s": (L / 1e3) / max(dt, 1e-6)})

        # 3. Analog FIR (taps=25) + TV-FISTA via NON-OVERLAPPING BLOCKS (to measure seam effect!)
        t0 = time.perf_counter()
        res_fir_blk = reconstruct_full_read_blocks(
            sig,
            window_size=n_win,
            block_fn=lambda blk: (tv_fista(enc_fir_win.op, enc_fir_win.encode(blk), lam=0.6, max_iter=280).x, m_win),
        )
        dt = time.perf_counter() - t0
        met = evaluate_reconstruction(sig, res_fir_blk.reconstructed, m=res_fir_blk.total_measurements, runtime_s=dt)
        seam, intr = _seam_vs_interior_rmse(sig, res_fir_blk.reconstructed, n_win)
        rows.append({"read_id": rid, "length": L, "method": "fir_lowpass + TV-FISTA [Block]", "windowing": "block", "rate": res_fir_blk.effective_rate, "centered_rel_l2": met.centered_rel_l2, "raw_rel_l2": met.rel_l2, "centered_snr_db": met.centered_snr_db, "pearson_r": met.pearson_r, "seam_rmse": seam, "interior_rmse": intr, "ksamples_per_s": (L / 1e3) / max(dt, 1e-6)})

        # 4. Analog FIR (taps=25) + TV-FISTA via ZERO-OVERHEAD COLA STREAMING!
        t0 = time.perf_counter()
        res_fir_ola = reconstruct_stream_ola(
            sig,
            window_size=n_win,
            decimation_factor=q,
            encode_stream_fn=stream_fir_encode,
            reconstruct_window_from_y=lambda y: tv_fista(enc_fir_win.op, y, lam=0.6, max_iter=280).x,
        )
        dt = time.perf_counter() - t0
        met = evaluate_reconstruction(sig, res_fir_ola.reconstructed, m=res_fir_ola.total_measurements, runtime_s=dt)
        seam, intr = _seam_vs_interior_rmse(sig, res_fir_ola.reconstructed, n_win)
        rows.append({"read_id": rid, "length": L, "method": "fir_lowpass + TV-FISTA [COLA]", "windowing": "COLA_stream", "rate": res_fir_ola.effective_rate, "centered_rel_l2": met.centered_rel_l2, "raw_rel_l2": met.rel_l2, "centered_snr_db": met.centered_snr_db, "pearson_r": met.pearson_r, "seam_rmse": seam, "interior_rmse": intr, "ksamples_per_s": (L / 1e3) / max(dt, 1e-6)})

        # 5. Passive ONT-ASIC Bessel LPF + TV-FISTA via Block & COLA
        t0 = time.perf_counter()
        res_bes_ola = reconstruct_stream_ola(
            sig,
            window_size=n_win,
            decimation_factor=q,
            encode_stream_fn=stream_bessel_encode,
            reconstruct_window_from_y=lambda y: (
                tv_fista(enc_bes_win.op, y - y[0], lam=0.6, max_iter=280).x + y[0]
            ),
        )
        dt = time.perf_counter() - t0
        met = evaluate_reconstruction(sig, res_bes_ola.reconstructed, m=res_bes_ola.total_measurements, runtime_s=dt)
        seam, intr = _seam_vs_interior_rmse(sig, res_bes_ola.reconstructed, n_win)
        rows.append({"read_id": rid, "length": L, "method": "bessel_lpf_o4 + TV-FISTA [COLA]", "windowing": "COLA_stream", "rate": res_bes_ola.effective_rate, "centered_rel_l2": met.centered_rel_l2, "raw_rel_l2": met.rel_l2, "centered_snr_db": met.centered_snr_db, "pearson_r": met.pearson_r, "seam_rmse": seam, "interior_rmse": intr, "ksamples_per_s": (L / 1e3) / max(dt, 1e-6)})

        # 6. Switched-Capacitor Integrate-and-Dump + Hybrid(TV1+TV2) via ZERO-OVERHEAD COLA!
        t0 = time.perf_counter()
        res_iad_ola = reconstruct_stream_ola(
            sig,
            window_size=n_win,
            decimation_factor=q,
            encode_stream_fn=stream_iad_encode,
            reconstruct_window_from_y=lambda y: chambolle_pock_analysis(enc_iad_win.op, hyb_w, y, lam=0.8, max_iter=360).x,
        )
        dt = time.perf_counter() - t0
        met = evaluate_reconstruction(sig, res_iad_ola.reconstructed, m=res_iad_ola.total_measurements, runtime_s=dt)
        seam, intr = _seam_vs_interior_rmse(sig, res_iad_ola.reconstructed, n_win)
        rows.append({"read_id": rid, "length": L, "method": "integrate_dump + HybridTV [COLA]", "windowing": "COLA_stream", "rate": res_iad_ola.effective_rate, "centered_rel_l2": met.centered_rel_l2, "raw_rel_l2": met.rel_l2, "centered_snr_db": met.centered_snr_db, "pearson_r": met.pearson_r, "seam_rmse": seam, "interior_rmse": intr, "ksamples_per_s": (L / 1e3) / max(dt, 1e-6)})

        # 7. Binary Multilevel Hadamard + TV-FISTA [Block]
        t0 = time.perf_counter()
        res_had_blk = reconstruct_full_read_blocks(
            sig,
            window_size=n_pow2,
            block_fn=lambda blk: (tv_fista(enc_had_pow2.op, enc_had_pow2.encode(blk), lam=1.5, max_iter=280).x, m_pow2),
        )
        dt = time.perf_counter() - t0
        met = evaluate_reconstruction(sig, res_had_blk.reconstructed, m=res_had_blk.total_measurements, runtime_s=dt)
        seam, intr = _seam_vs_interior_rmse(sig, res_had_blk.reconstructed, n_pow2)
        rows.append({"read_id": rid, "length": L, "method": "hadamard_ml + TV-FISTA [Block]", "windowing": "block", "rate": res_had_blk.effective_rate, "centered_rel_l2": met.centered_rel_l2, "raw_rel_l2": met.rel_l2, "centered_snr_db": met.centered_snr_db, "pearson_r": met.pearson_r, "seam_rmse": seam, "interior_rmse": intr, "ksamples_per_s": (L / 1e3) / max(dt, 1e-6)})

        # 8. Analog FIR + ResCNN [COLA] decoding directly from the SINGLE shared stream!
        t0 = time.perf_counter()
        res_cnn_ola = reconstruct_stream_ola(
            sig,
            window_size=n_win,
            decimation_factor=q,
            encode_stream_fn=stream_fir_encode,
            reconstruct_window_from_y=cnn_fir.decode_measurements,
        )
        dt = time.perf_counter() - t0
        met = evaluate_reconstruction(sig, res_cnn_ola.reconstructed, m=res_cnn_ola.total_measurements, runtime_s=dt)
        seam, intr = _seam_vs_interior_rmse(sig, res_cnn_ola.reconstructed, n_win)
        rows.append({"read_id": rid, "length": L, "method": "fir_lowpass + ResCNN [COLA]", "windowing": "COLA_stream", "rate": res_cnn_ola.effective_rate, "centered_rel_l2": met.centered_rel_l2, "raw_rel_l2": met.rel_l2, "centered_snr_db": met.centered_snr_db, "pearson_r": met.pearson_r, "seam_rmse": seam, "interior_rmse": intr, "ksamples_per_s": (L / 1e3) / max(dt, 1e-6)})

        if r_idx == 0:
            saved_example = {
                "true": sig,
                "fir_tv_block": res_fir_blk.reconstructed,
                "fir_tv_cola": res_fir_ola.reconstructed,
                "fir_linear_cola": res_fir_lin.reconstructed,
                "bessel_tv_cola": res_bes_ola.reconstructed,
                "decim_spline": rec_spline,
                "window_size": np.array([n_win]),
            }

    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_DIR / "full_read_validation.csv", index=False)
    if saved_example:
        np.savez_compressed(RESULTS_DIR / "full_read_example_waveforms.npz", **saved_example)

    print("\n================ FULL ARBITRARY-LENGTH READ VALIDATION SUMMARY (ρ = 1/3) ================")
    summary = (
        df.groupby("method", as_index=False)[
            ["rate", "centered_rel_l2", "raw_rel_l2", "centered_snr_db", "pearson_r", "seam_rmse", "interior_rmse", "ksamples_per_s"]
        ]
        .mean()
        .sort_values("centered_rel_l2")
    )
    print(summary.to_string(index=False))
    return df


if __name__ == "__main__":
    run_full_read_validation()
