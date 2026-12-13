"""End-to-end Dorado basecalling validation of NCS v2 compressed-sensing reconstructions.

Evaluates reconstructed full arbitrary-length held-out ``cliveome.pod5`` test reads
through Oxford Nanopore's official Dorado basecaller on two complementary ground truths:
  1. **Self-consistency vs. full-rate raw Dorado** (global NW edit distance, identity,
     gap-compressed identity, mismatch/ins/del rates, Phred ΔQ, and homopolymer accuracy).
  2. **True genomic alignment vs. Cliveome de novo assembly** (Flye v2.9 35x Q20 assembly
     of Clive Brown's genome) via ``dorado aligner`` (minimap2 ``--eqx``), measuring
     mapping rate, MAPQ, true genomic identity, ΔGenomic Identity vs. raw Dorado, and
     genomic homopolymer exact-length accuracy.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.signal import bessel, filtfilt, firwin, lfilter

from ncs.basecalling import (
    ensure_dorado_model,
    evaluate_alignment_bam,
    evaluate_self_consistency,
    parse_bam_reads,
    run_dorado_basecaller,
    run_minimap2_align_bams,
    write_raw_subset_pod5,
    write_reconstructed_pod5,
)
from ncs.config import (
    CLIVEOME_POD5_PATH,
    DATA_DIR,
    DORADO_MODELS_DIR,
    REFERENCES_DIR,
    RESULTS_DIR,
)
from ncs.core import evaluate_reconstruction, stack_operators
from ncs.data import CliveomeDataset, reconstruct_stream_ola
from ncs.encoders import (
    fit_analog_frontend_cnn_decoder,
    make_analog_bessel_decimation,
    make_analog_fir_decimation,
    make_integrate_and_dump,
)
from ncs.solvers import chambolle_pock_analysis, linear_tikhonov_smooth, tv_fista
from ncs.transforms import make_tv_analysis_operator


DEFAULT_MODEL_FAST = "dna_r10.4.1_e8.2_400bps_fast@v4.1.0"
DEFAULT_MODEL_HAC = "dna_r10.4.1_e8.2_400bps_hac@v4.1.0"


def apply_nullspace_hp_dither(
    xhat: np.ndarray,
    q: int,
    sigma_hf: float = 1.4,
    seed: int = 2026,
) -> np.ndarray:
    """Inject zero-mean Gaussian pore-noise texture strictly in the high-pass complement of Φ.

    Matches the missing out-of-band pore noise floor above ``0.95 / q`` Nyquist without
    perturbing the measured baseband ``k``-mer plateau levels (approximate nullspace
    projection ``η_⊥ ∈ ker(Φ)``). Restores in-distribution texture for pre-trained Dorado.
    """
    if sigma_hf <= 0.0:
        return xhat
    rng = np.random.default_rng(seed)
    eta = rng.normal(0.0, 1.0, size=len(xhat))
    h = firwin(61, min(0.95 / q, 0.98), window="hamming")
    eta_hp = eta - filtfilt(h, [1.0], eta)
    std_hp = float(np.std(eta_hp))
    if std_hp > 1e-12:
        eta_hp = eta_hp * (sigma_hf / std_hp)
    return xhat + eta_hp


def _make_stream_encoders(q: int, fir_taps: int = 25) -> tuple[
    Callable[[np.ndarray], np.ndarray],
    Callable[[np.ndarray], np.ndarray],
    Callable[[np.ndarray], np.ndarray],
]:
    """Build exact continuous-stream analog front-end encoders matching window operators."""
    h_fir = firwin(fir_taps, cutoff=min(0.95 / q, 0.99), window="hamming")
    h_fir = h_fir / np.linalg.norm(h_fir)
    b_bes, a_bes = bessel(4, min(0.90 / q, 0.95), btype="low", norm="phase")

    def stream_fir(padded: np.ndarray) -> np.ndarray:
        half = len(h_fir) // 2
        ext = np.pad(padded, (half, half), mode="reflect")
        conv = np.convolve(ext, h_fir, mode="valid")
        return conv[::q]

    def stream_iad(padded: np.ndarray) -> np.ndarray:
        return np.sum(padded.reshape(-1, q), axis=1) / np.sqrt(float(q))

    def stream_bessel(padded: np.ndarray) -> np.ndarray:
        zi_scale = padded[0]
        filtered = lfilter(b_bes, a_bes, padded - zi_scale) + zi_scale
        return filtered[::q]

    return stream_fir, stream_iad, stream_bessel


def _tv_lam_for_q(q: int) -> float:
    """Lighter TV regularization preserving subtle 1-3 pA k-mer steps for Dorado."""
    return {2: 0.15, 3: 0.20, 4: 0.30, 5: 0.40}.get(q, 0.20)


def _dither_sigma_for_q(q: int) -> float:
    """Out-of-band pore noise floor std (pA) calibrated for Dorado's front-end."""
    return {2: 1.40, 3: 1.45, 4: 1.50, 5: 1.50}.get(q, 1.45)


def _reconstruct_reads_for_condition(
    test_reads: list[tuple[str, np.ndarray]],
    method: str,
    q: int,
    n_win: int,
    train_windows: np.ndarray,
    val_windows: np.ndarray,
    seed: int = 2026,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, float]]]:
    """Reconstruct all ``test_reads`` with ``method`` at decimation factor ``q``."""
    use_dither = "+ NS-Dither" in method
    base_method = method.replace(" + NS-Dither", "")

    m_win = n_win // q
    stream_fir, stream_iad, stream_bessel = _make_stream_encoders(q, fir_taps=25)
    enc_fir = make_analog_fir_decimation(n_win, m_win, mode="lowpass", taps=25)
    enc_bes = make_analog_bessel_decimation(n_win, m_win, order=4, cutoff_scale=0.90)
    enc_iad = make_integrate_and_dump(n_win, q=q)

    d1_w = make_tv_analysis_operator(n_win, order=1).analysis
    d2_w = make_tv_analysis_operator(n_win, order=2).analysis
    hyb_w = stack_operators([d1_w, d2_w], [1.0, 0.25], name="TV1+0.25TV2")
    lam_tv = _tv_lam_for_q(q)
    sigma_dither = _dither_sigma_for_q(q)

    cnn_model = None
    if base_method == "fir_lowpass + ResCNN [COLA]":
        cnn_model = fit_analog_frontend_cnn_decoder(
            enc_fir, train_windows, val_windows, channels=24, epochs=22, batch_size=32, lr=3e-3, seed=seed
        )
    elif base_method == "bessel_lpf_o4 + ResCNN [COLA]":
        cnn_model = fit_analog_frontend_cnn_decoder(
            enc_bes, train_windows, val_windows, channels=24, epochs=22, batch_size=32, lr=3e-3, seed=seed
        )

    recon_map: dict[str, np.ndarray] = {}
    sig_metrics: dict[str, dict[str, float]] = {}

    for r_i, (rid, sig) in enumerate(test_reads):
        L = len(sig)
        t0 = time.perf_counter()
        if base_method == "decim + CubicSpline":
            idx = np.arange(0, L, q)
            cs = CubicSpline(idx, sig[idx], bc_type="natural", extrapolate=True)
            rec = np.asarray(cs(np.arange(L, dtype=np.float64)), dtype=np.float64)
            m_tot = len(idx)
            eff_rate = m_tot / L
        elif base_method == "fir_lowpass + Linear(D2) [COLA]":
            res = reconstruct_stream_ola(
                sig,
                window_size=n_win,
                decimation_factor=q,
                encode_stream_fn=stream_fir,
                reconstruct_window_from_y=lambda y: linear_tikhonov_smooth(
                    enc_fir.op, d2_w, y, lam=0.015, max_iter=150
                ).x,
            )
            rec, m_tot, eff_rate = res.reconstructed, res.total_measurements, res.effective_rate
        elif base_method == "fir_lowpass + TV-FISTA [COLA]":
            res = reconstruct_stream_ola(
                sig,
                window_size=n_win,
                decimation_factor=q,
                encode_stream_fn=stream_fir,
                reconstruct_window_from_y=lambda y: tv_fista(
                    enc_fir.op, y, lam=lam_tv, max_iter=200
                ).x,
            )
            rec, m_tot, eff_rate = res.reconstructed, res.total_measurements, res.effective_rate
        elif base_method == "fir_lowpass + HybridTV [COLA]":
            res = reconstruct_stream_ola(
                sig,
                window_size=n_win,
                decimation_factor=q,
                encode_stream_fn=stream_fir,
                reconstruct_window_from_y=lambda y: chambolle_pock_analysis(
                    enc_fir.op, hyb_w, y, lam=lam_tv * 1.25, max_iter=280
                ).x,
            )
            rec, m_tot, eff_rate = res.reconstructed, res.total_measurements, res.effective_rate
        elif base_method == "bessel_lpf_o4 + TV-FISTA [COLA]":
            res = reconstruct_stream_ola(
                sig,
                window_size=n_win,
                decimation_factor=q,
                encode_stream_fn=stream_bessel,
                reconstruct_window_from_y=lambda y: (
                    tv_fista(enc_bes.op, y - y[0], lam=lam_tv, max_iter=200).x + y[0]
                ),
            )
            rec, m_tot, eff_rate = res.reconstructed, res.total_measurements, res.effective_rate
        elif base_method == "integrate_dump + HybridTV [COLA]":
            res = reconstruct_stream_ola(
                sig,
                window_size=n_win,
                decimation_factor=q,
                encode_stream_fn=stream_iad,
                reconstruct_window_from_y=lambda y: chambolle_pock_analysis(
                    enc_iad.op, hyb_w, y, lam=lam_tv * 1.4, max_iter=300
                ).x,
            )
            rec, m_tot, eff_rate = res.reconstructed, res.total_measurements, res.effective_rate
        elif base_method == "fir_lowpass + ResCNN [COLA]":
            assert cnn_model is not None
            res = reconstruct_stream_ola(
                sig,
                window_size=n_win,
                decimation_factor=q,
                encode_stream_fn=stream_fir,
                reconstruct_window_from_y=cnn_model.decode_measurements,
            )
            rec, m_tot, eff_rate = res.reconstructed, res.total_measurements, res.effective_rate
        elif base_method == "bessel_lpf_o4 + ResCNN [COLA]":
            assert cnn_model is not None
            res = reconstruct_stream_ola(
                sig,
                window_size=n_win,
                decimation_factor=q,
                encode_stream_fn=stream_bessel,
                reconstruct_window_from_y=cnn_model.decode_measurements,
            )
            rec, m_tot, eff_rate = res.reconstructed, res.total_measurements, res.effective_rate
        else:
            raise ValueError(f"Unknown reconstruction method: {method}")

        if use_dither:
            rec = apply_nullspace_hp_dither(rec, q=q, sigma_hf=sigma_dither, seed=seed + r_i)

        dt = time.perf_counter() - t0
        met = evaluate_reconstruction(sig, rec, m=m_tot, runtime_s=dt)
        recon_map[rid] = rec
        sig_metrics[rid] = {
            "length": float(L),
            "effective_rate": float(eff_rate),
            "centered_rel_l2": float(met.centered_rel_l2),
            "raw_rel_l2": float(met.rel_l2),
            "centered_snr_db": float(met.centered_snr_db),
            "pearson_r": float(met.pearson_r),
            "recon_ksps": float((L / 1e3) / max(dt, 1e-6)),
        }

    return recon_map, sig_metrics


def run_basecalling_validation(
    *,
    n_reads: int = 8,
    min_length: int = 15000,
    max_length: int = 45000,
    n_win: int = 960,
    model_name: str = DEFAULT_MODEL_FAST,
    reference_fasta: Path | None = None,
    conditions: list[tuple[int, str]] | None = None,
    device: str = "cpu",
    output_csv: Path | None = None,
    work_dir: Path | None = None,
    pod5_cache_dir: Path | None = None,
    seed: int = 2026,
) -> pd.DataFrame:
    """Run full-read reconstruction -> POD5 write -> Dorado basecall -> alignment benchmark."""
    ds = CliveomeDataset()
    test_reads = list(
        ds.iter_reads(
            split="test",
            limit=n_reads,
            min_length=min_length,
            max_length=max_length,
            calibrated=True,
            seed=seed,
        )
    )
    read_ids = [rid for rid, _ in test_reads]
    print(
        f"Loaded {len(test_reads)} held-out TEST reads "
        f"(total {sum(len(s) for _, s in test_reads):,} samples).",
        flush=True,
    )

    if conditions is None:
        # Full analog comparison at q=2 (ρ=0.50) & q=3 (ρ=1/3) + multi-rate sweep to q=4, 5
        conditions = [
            # ρ = 0.50 (2x compression — high-accuracy genomic regime)
            (2, "fir_lowpass + TV-FISTA [COLA]"),
            (2, "fir_lowpass + TV-FISTA + NS-Dither [COLA]"),
            (2, "fir_lowpass + ResCNN [COLA]"),
            (2, "fir_lowpass + ResCNN + NS-Dither [COLA]"),
            (2, "bessel_lpf_o4 + TV-FISTA + NS-Dither [COLA]"),
            (2, "fir_lowpass + Linear(D2) [COLA]"),
            (2, "decim + CubicSpline"),
            # ρ = 1/3 (3x compression — complete encoder x decoder comparison)
            (3, "fir_lowpass + TV-FISTA [COLA]"),
            (3, "fir_lowpass + TV-FISTA + NS-Dither [COLA]"),
            (3, "fir_lowpass + HybridTV [COLA]"),
            (3, "fir_lowpass + ResCNN [COLA]"),
            (3, "fir_lowpass + ResCNN + NS-Dither [COLA]"),
            (3, "bessel_lpf_o4 + TV-FISTA + NS-Dither [COLA]"),
            (3, "integrate_dump + HybridTV [COLA]"),
            (3, "fir_lowpass + Linear(D2) [COLA]"),
            (3, "decim + CubicSpline"),
            # ρ = 0.25 (4x) & ρ = 0.20 (5x) stress test
            (4, "fir_lowpass + TV-FISTA + NS-Dither [COLA]"),
            (4, "fir_lowpass + ResCNN + NS-Dither [COLA]"),
            (4, "fir_lowpass + Linear(D2) [COLA]"),
            (5, "fir_lowpass + ResCNN + NS-Dither [COLA]"),
        ]

    model_tag = model_name.replace("@", "_")
    wdir = work_dir or (DATA_DIR / "basecalling_work" / model_tag)
    bams_dir = wdir / "bams"
    aligned_dir = wdir / "aligned"
    bams_dir.mkdir(parents=True, exist_ok=True)
    aligned_dir.mkdir(parents=True, exist_ok=True)
    out_csv = output_csv or (RESULTS_DIR / f"basecalling_validation_{model_tag}.csv")

    model_path = ensure_dorado_model(model_name, DORADO_MODELS_DIR)
    print(f"Using Dorado model: {model_path}", flush=True)

    # 1. Raw full-rate reference basecalls (ρ = 1.0)
    raw_pod5 = wdir / "raw_unmodified.pod5"
    raw_bam = bams_dir / "raw_unmodified.bam"
    if not raw_pod5.exists():
        write_raw_subset_pod5(CLIVEOME_POD5_PATH, raw_pod5, read_ids)
    if not raw_bam.exists():
        print("Basecalling raw unmodified reference reads with Dorado...", flush=True)
        t0 = time.perf_counter()
        run_dorado_basecaller(raw_pod5, model_path, raw_bam, device=device)
        print(f"  Raw basecalling done in {time.perf_counter() - t0:.1f}s", flush=True)
    raw_calls = parse_bam_reads(raw_bam)
    print(
        f"  Raw reference calls: {len(raw_calls)}/{len(read_ids)} reads, "
        f"mean len={np.mean([len(r.sequence) for r in raw_calls.values()]):.0f} bp, "
        f"mean Q={np.mean([r.mean_qscore for r in raw_calls.values()]):.2f}",
        flush=True,
    )

    # Load existing checkpoint rows if present
    rows: list[dict[str, object]] = []
    done_keys: set[tuple[int, str]] = set()
    if out_csv.exists():
        prev_df = pd.read_csv(out_csv)
        rows = prev_df.to_dict("records")
        for r in rows:
            done_keys.add((int(r["q"]), str(r["method"])))
        print(f"Resuming from checkpoint ({len(done_keys)} conditions already saved).", flush=True)

    def _slug(q_val: int, method_name: str) -> str:
        if q_val == 1 and method_name == "raw_unmodified":
            return "raw_unmodified"
        return f"q{q_val}_" + "".join(c if c.isalnum() else "_" for c in method_name).strip("_")

    # Save raw baseline rows once
    if (1, "raw_unmodified") not in done_keys:
        for rid, sig in test_reads:
            rc = raw_calls.get(rid)
            if rc is None:
                continue
            sc = evaluate_self_consistency(rc, rc)
            rows.append(
                {
                    "model": model_name,
                    "q": 1,
                    "target_rate": 1.0,
                    "method": "raw_unmodified",
                    "slug": "raw_unmodified",
                    "read_id": rid,
                    "signal_len": len(sig),
                    "effective_rate": 1.0,
                    "centered_rel_l2": 0.0,
                    "raw_rel_l2": 0.0,
                    "centered_snr_db": float("inf"),
                    "pearson_r": 1.0,
                    "recon_ksps": float("inf"),
                    "basecalled": True,
                    "raw_bp": sc.ref_len,
                    "recon_bp": sc.query_len,
                    "length_ratio": 1.0,
                    "self_identity": sc.identity,
                    "self_gc_identity": sc.gap_compressed_identity,
                    "self_mismatch_rate": sc.mismatch_rate,
                    "self_ins_rate": sc.insertion_rate,
                    "self_del_rate": sc.deletion_rate,
                    "raw_qscore": sc.raw_qscore,
                    "recon_qscore": sc.recon_qscore,
                    "delta_qscore": 0.0,
                    "self_hp_exact": sc.hp_exact_rate,
                    "self_hp_mae": sc.hp_mae,
                    "genome_mapped": False,
                    "genome_mapq": 0,
                    "genome_identity": float("nan"),
                    "genome_gc_identity": float("nan"),
                    "genome_mismatch_rate": float("nan"),
                    "genome_ins_rate": float("nan"),
                    "genome_del_rate": float("nan"),
                    "genome_query_cov": float("nan"),
                    "genome_hp_exact": float("nan"),
                    "genome_hp_mae": float("nan"),
                }
            )
        done_keys.add((1, "raw_unmodified"))
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out_csv, index=False)

    # Extract train/val windows once if any neural condition is pending
    needs_cnn = any("ResCNN" in m and (q, m) not in done_keys for q, m in conditions)
    if needs_cnn:
        print("Extracting train/val windows for ResCNN analog-frontend training...", flush=True)
        train_w, _ = ds.extract_windows(
            "train", window_size=n_win, n_windows=260, seed=seed, windows_per_read=2
        )
        val_w, _ = ds.extract_windows("val", window_size=n_win, n_windows=24, seed=seed + 10)
    else:
        train_w = np.empty((0, n_win))
        val_w = np.empty((0, n_win))

    for q, method in conditions:
        if (q, method) in done_keys:
            print(f"[SKIP] q={q} {method} (already checkpointed)", flush=True)
            continue

        slug = _slug(q, method)
        cond_pod5 = wdir / f"{slug}.pod5"
        cond_bam = bams_dir / f"{slug}.bam"

        print(f"\n[RUN] q={q} (ρ={1.0 / q:.4f}) | {method}", flush=True)
        t_rec = time.perf_counter()

        # Reuse cached POD5 (local work_dir or shared pod5_cache_dir) when available
        base_method = method.replace(" + NS-Dither", "")
        base_slug = _slug(q, base_method)
        cached_exact = cond_pod5 if cond_pod5.exists() else (
            (pod5_cache_dir / f"{slug}.pod5") if pod5_cache_dir and (pod5_cache_dir / f"{slug}.pod5").exists() else None
        )
        cached_base = (wdir / f"{base_slug}.pod5") if (wdir / f"{base_slug}.pod5").exists() else (
            (pod5_cache_dir / f"{base_slug}.pod5") if pod5_cache_dir and (pod5_cache_dir / f"{base_slug}.pod5").exists() else None
        )
        reused = False
        recon_map: dict[str, np.ndarray] = {}
        sig_metrics: dict[str, dict[str, float]] = {}

        if cached_exact is not None:
            import pod5 as _pod5

            with _pod5.Reader(cached_exact) as r_cached:
                cached = {str(rec.read_id): rec.signal_pa.astype(np.float64) for rec in r_cached.reads()}
            if all(rid in cached for rid, _ in test_reads):
                reused = True
                for rid, sig in test_reads:
                    rec = cached[rid]
                    met = evaluate_reconstruction(sig, rec, m=max(1, len(sig) // q), runtime_s=0.0)
                    recon_map[rid] = rec
                    sig_metrics[rid] = {
                        "length": float(len(sig)),
                        "effective_rate": float(1.0 / q),
                        "centered_rel_l2": float(met.centered_rel_l2),
                        "raw_rel_l2": float(met.rel_l2),
                        "centered_snr_db": float(met.centered_snr_db),
                        "pearson_r": float(met.pearson_r),
                        "recon_ksps": float("nan"),
                    }
                if cached_exact != cond_pod5:
                    write_reconstructed_pod5(CLIVEOME_POD5_PATH, cond_pod5, recon_map)
        elif "+ NS-Dither" in method and cached_base is not None:
            import pod5 as _pod5

            with _pod5.Reader(cached_base) as r_base:
                cached = {str(rec.read_id): rec.signal_pa.astype(np.float64) for rec in r_base.reads()}
            if all(rid in cached for rid, _ in test_reads):
                reused = True
                sigma_d = _dither_sigma_for_q(q)
                for r_i, (rid, sig) in enumerate(test_reads):
                    rec = apply_nullspace_hp_dither(cached[rid], q=q, sigma_hf=sigma_d, seed=seed + r_i)
                    met = evaluate_reconstruction(sig, rec, m=max(1, len(sig) // q), runtime_s=0.0)
                    recon_map[rid] = rec
                    sig_metrics[rid] = {
                        "length": float(len(sig)),
                        "effective_rate": float(1.0 / q),
                        "centered_rel_l2": float(met.centered_rel_l2),
                        "raw_rel_l2": float(met.rel_l2),
                        "centered_snr_db": float(met.centered_snr_db),
                        "pearson_r": float(met.pearson_r),
                        "recon_ksps": float("nan"),
                    }
                write_reconstructed_pod5(CLIVEOME_POD5_PATH, cond_pod5, recon_map)

        if not reused:
            recon_map, sig_metrics = _reconstruct_reads_for_condition(
                test_reads, method, q, n_win, train_w, val_w, seed=seed
            )
            write_reconstructed_pod5(CLIVEOME_POD5_PATH, cond_pod5, recon_map)

        mean_l2 = float(np.mean([m["centered_rel_l2"] for m in sig_metrics.values()]))
        mean_snr = float(np.mean([m["centered_snr_db"] for m in sig_metrics.values()]))
        print(
            f"  {'Loaded/dithered' if reused else 'Reconstructed'} {len(recon_map)} reads "
            f"in {time.perf_counter() - t_rec:.1f}s "
            f"| centered_rel_l2={mean_l2:.4f}, SNR={mean_snr:.2f} dB",
            flush=True,
        )

        t_bc = time.perf_counter()
        run_dorado_basecaller(cond_pod5, model_path, cond_bam, device=device)
        recon_calls = parse_bam_reads(cond_bam)
        print(
            f"  Dorado basecalled {len(recon_calls)}/{len(read_ids)} reads "
            f"in {time.perf_counter() - t_bc:.1f}s",
            flush=True,
        )

        cond_rows: list[dict[str, object]] = []
        for rid, _sig in test_reads:
            raw_r = raw_calls.get(rid)
            if raw_r is None:
                continue
            rec_r = recon_calls.get(rid)
            sc = evaluate_self_consistency(raw_r, rec_r)
            sm = sig_metrics[rid]
            cond_rows.append(
                {
                    "model": model_name,
                    "q": q,
                    "target_rate": 1.0 / q,
                    "method": method,
                    "slug": slug,
                    "read_id": rid,
                    "signal_len": int(sm["length"]),
                    "effective_rate": sm["effective_rate"],
                    "centered_rel_l2": sm["centered_rel_l2"],
                    "raw_rel_l2": sm["raw_rel_l2"],
                    "centered_snr_db": sm["centered_snr_db"],
                    "pearson_r": sm["pearson_r"],
                    "recon_ksps": sm["recon_ksps"],
                    "basecalled": rec_r is not None and len(rec_r.sequence) > 0,
                    "raw_bp": sc.ref_len,
                    "recon_bp": sc.query_len,
                    "length_ratio": sc.length_ratio,
                    "self_identity": sc.identity,
                    "self_gc_identity": sc.gap_compressed_identity,
                    "self_mismatch_rate": sc.mismatch_rate,
                    "self_ins_rate": sc.insertion_rate,
                    "self_del_rate": sc.deletion_rate,
                    "raw_qscore": sc.raw_qscore,
                    "recon_qscore": sc.recon_qscore,
                    "delta_qscore": sc.delta_qscore,
                    "self_hp_exact": sc.hp_exact_rate,
                    "self_hp_mae": sc.hp_mae,
                    "genome_mapped": False,
                    "genome_mapq": 0,
                    "genome_identity": float("nan"),
                    "genome_gc_identity": float("nan"),
                    "genome_mismatch_rate": float("nan"),
                    "genome_ins_rate": float("nan"),
                    "genome_del_rate": float("nan"),
                    "genome_query_cov": float("nan"),
                    "genome_hp_exact": float("nan"),
                    "genome_hp_mae": float("nan"),
                }
            )

        c_df = pd.DataFrame(cond_rows)
        print(
            f"  => self_id={100.0 * c_df['self_identity'].mean():.2f}% "
            f"(gc={100.0 * c_df['self_gc_identity'].mean():.2f}%), "
            f"ΔQ={c_df['delta_qscore'].mean():+.2f}, "
            f"hp_exact={100.0 * c_df['self_hp_exact'].mean():.1f}%",
            flush=True,
        )

        rows.extend(cond_rows)
        done_keys.add((q, method))
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out_csv, index=False)

    final_df = pd.DataFrame(rows)

    # 2. Single-pass low-RAM minimap2 (--eqx, -I 1G --split-prefix) alignment of ALL BAMs!
    if reference_fasta is not None and reference_fasta.exists():
        bam_by_slug = {p.stem: p for p in sorted(bams_dir.glob("*.bam"))}
        combined_aln_bam = aligned_dir / "all_conditions_aligned.bam"
        print(
            f"\nBatch-aligning all {len(bam_by_slug)} BAMs to "
            f"{reference_fasta.name} in one low-RAM minimap2 (-I 1G --eqx) pass...",
            flush=True,
        )
        t_al = time.perf_counter()
        run_minimap2_align_bams(
            reference_fasta,
            bam_by_slug,
            combined_aln_bam,
            threads=2,
            index_batch_size="1G",
        )
        print(f"  Batch alignment finished in {time.perf_counter() - t_al:.1f}s", flush=True)

        aln_all = evaluate_alignment_bam(combined_aln_bam, reference_fasta=reference_fasta)

        for idx, row in final_df.iterrows():
            key = f"{row['slug']}::{row['read_id']}"
            ga = aln_all.get(key)
            if ga is not None:
                final_df.at[idx, "genome_mapped"] = bool(ga.mapped)
                final_df.at[idx, "genome_mapq"] = int(ga.mapq)
                final_df.at[idx, "genome_identity"] = float(ga.identity)
                final_df.at[idx, "genome_gc_identity"] = float(ga.gap_compressed_identity)
                final_df.at[idx, "genome_mismatch_rate"] = float(ga.mismatch_rate)
                final_df.at[idx, "genome_ins_rate"] = float(ga.insertion_rate)
                final_df.at[idx, "genome_del_rate"] = float(ga.deletion_rate)
                final_df.at[idx, "genome_query_cov"] = float(ga.query_coverage)
                final_df.at[idx, "genome_hp_exact"] = float(ga.hp_exact_rate)
                final_df.at[idx, "genome_hp_mae"] = float(ga.hp_mae)

        final_df.to_csv(out_csv, index=False)

    print("\n================ BASECALLING VALIDATION SUMMARY ================")
    summary = (
        final_df.groupby(["q", "method"], as_index=False)
        .agg(
            centered_rel_l2=("centered_rel_l2", "mean"),
            snr_db=("centered_snr_db", "mean"),
            self_id=("self_identity", "mean"),
            self_gc_id=("self_gc_identity", "mean"),
            delta_q=("delta_qscore", "mean"),
            self_hp=("self_hp_exact", "mean"),
            mapped_rate=("genome_mapped", "mean"),
            genome_id=("genome_identity", "mean"),
            genome_hp=("genome_hp_exact", "mean"),
        )
        .sort_values(["q", "self_id"], ascending=[True, False])
    )
    print(summary.to_string(index=False))
    return final_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Dorado basecalling validation for NCS v2.")
    parser.add_argument("--n-reads", type=int, default=8)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_FAST)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--reference",
        type=Path,
        default=REFERENCES_DIR / "cliveome_flye_v29.fasta",
    )
    parser.add_argument("--no-align", action="store_true")
    parser.add_argument("--align-only", action="store_true", help="Skip basecalling and only run Cliveome alignment on checkpointed BAMs.")
    parser.add_argument("--q-filter", type=int, nargs="*", default=None, help="Optional subset of decimation factors q to run.")
    parser.add_argument("--smoke", action="store_true", help="Quick 2-read smoke test.")
    parser.add_argument("--hac-finalists", action="store_true", help="Run HAC on top methods at q=2,3.")
    args = parser.parse_args()

    ref_path = None if args.no_align else args.reference
    if args.smoke:
        run_basecalling_validation(
            n_reads=2,
            model_name=args.model,
            reference_fasta=ref_path,
            conditions=[(3, "fir_lowpass + TV-FISTA [COLA]"), (3, "decim + CubicSpline")],
            device=args.device,
            output_csv=RESULTS_DIR / "basecalling_smoke.csv",
            work_dir=DATA_DIR / "basecalling_work" / "smoke",
        )
    elif args.hac_finalists:
        conds = [
            (2, "fir_lowpass + TV-FISTA [COLA]"),
            (2, "fir_lowpass + TV-FISTA + NS-Dither [COLA]"),
            (2, "fir_lowpass + ResCNN [COLA]"),
            (2, "fir_lowpass + Linear(D2) [COLA]"),
            (3, "fir_lowpass + TV-FISTA + NS-Dither [COLA]"),
            (3, "fir_lowpass + ResCNN [COLA]"),
            (3, "fir_lowpass + Linear(D2) [COLA]"),
            (3, "decim + CubicSpline"),
        ]
        if args.align_only:
            conds = []
        elif args.q_filter:
            conds = [c for c in conds if c[0] in args.q_filter]
        run_basecalling_validation(
            n_reads=args.n_reads,
            model_name=DEFAULT_MODEL_HAC,
            reference_fasta=ref_path,
            conditions=conds,
            device=args.device,
            output_csv=RESULTS_DIR / "basecalling_validation_hac_v4.1.0.csv",
            work_dir=DATA_DIR / "basecalling_work" / "hac_v4_1_0",
            pod5_cache_dir=DATA_DIR / "basecalling_work" / "fast_v4_1_0",
        )
    else:
        default_conds = [
            (2, "fir_lowpass + TV-FISTA [COLA]"),
            (2, "fir_lowpass + TV-FISTA + NS-Dither [COLA]"),
            (2, "fir_lowpass + ResCNN [COLA]"),
            (2, "fir_lowpass + ResCNN + NS-Dither [COLA]"),
            (2, "bessel_lpf_o4 + TV-FISTA + NS-Dither [COLA]"),
            (2, "fir_lowpass + Linear(D2) [COLA]"),
            (2, "decim + CubicSpline"),
            (3, "fir_lowpass + TV-FISTA [COLA]"),
            (3, "fir_lowpass + TV-FISTA + NS-Dither [COLA]"),
            (3, "fir_lowpass + HybridTV [COLA]"),
            (3, "fir_lowpass + ResCNN [COLA]"),
            (3, "fir_lowpass + ResCNN + NS-Dither [COLA]"),
            (3, "bessel_lpf_o4 + TV-FISTA + NS-Dither [COLA]"),
            (3, "integrate_dump + HybridTV [COLA]"),
            (3, "fir_lowpass + Linear(D2) [COLA]"),
            (3, "decim + CubicSpline"),
            (4, "fir_lowpass + TV-FISTA + NS-Dither [COLA]"),
            (4, "fir_lowpass + ResCNN + NS-Dither [COLA]"),
            (4, "fir_lowpass + Linear(D2) [COLA]"),
            (5, "fir_lowpass + ResCNN + NS-Dither [COLA]"),
        ]
        if args.align_only:
            conds = []
        elif args.q_filter:
            conds = [c for c in default_conds if c[0] in args.q_filter]
        else:
            conds = default_conds
        run_basecalling_validation(
            n_reads=args.n_reads,
            model_name=args.model,
            reference_fasta=ref_path,
            conditions=conds,
            device=args.device,
            output_csv=RESULTS_DIR / "basecalling_validation_fast_v4.1.0.csv",
            work_dir=DATA_DIR / "basecalling_work" / "fast_v4_1_0",
        )


if __name__ == "__main__":
    main()
