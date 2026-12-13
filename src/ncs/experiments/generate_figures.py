"""Generate publication-quality figures summarizing NCS v2 empirical findings."""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ncs.config import FIGURES_DIR, RESULTS_DIR


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 200,
            "savefig.dpi": 220,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def plot_fig1_transform_survey(out_dir: Path) -> Path:
    comp = pd.read_csv(RESULTS_DIR / "transform_compressibility_survey.csv")
    coh = pd.read_csv(RESULTS_DIR / "transform_coherence_survey.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))

    # Left: Best compressibility curves across representative transform families
    selected = [
        ("dwt_haar", "plain_k", "DWT Haar (plain)"),
        ("bior_bior4.4", "plain_k", "Biorthogonal 4.4"),
        ("dwt_coif3", "plain_k", "DWT Coif3 (plain)"),
        ("dwt_coif3", "tree_k", "DWT Coif3 (tree)"),
        ("dwt_coif9", "plain_k", "DWT Coif9 (v1 default)"),
        ("qmrot_learned_L6", "plain_k", "Learned Quaternion MROT (S³)"),
        ("dct", "plain_k", "DCT-II"),
        ("tv_d1_piecewise", "tv_jumps_k", "TV-D1 (piecewise jumps)"),
        ("wht", "plain_k", "Walsh-Hadamard (WHT)"),
    ]
    for tname, smodel, label in selected:
        sub = comp[(comp["transform"] == tname) & (comp["sparsity_model"] == smodel)].sort_values("k_frac")
        if len(sub):
            ls = "--" if "coif9" in tname or "tree" in smodel else "-"
            lw = 2.4 if ("haar" in tname or "qmrot" in tname or "tv_d1" in tname) else 1.7
            ax1.plot(sub["k_frac"] * 100, sub["centered_rel_l2"], marker="o", linestyle=ls, linewidth=lw, label=label)
    ax1.set_xlabel("Sparsity Budget k / n (%)")
    ax1.set_ylabel("Oracle Centered Relative ℓ₂ Error")
    ax1.set_title("A. Real cliveome.pod5 Compressibility (n=1024, val reads)")
    ax1.set_ylim(0.05, 0.70)
    ax1.legend(loc="upper right", frameon=True)

    # Right: Coherence heatmap for key transforms × analog q=3 encoders
    key_t = [
        "dct",
        "rfft_real",
        "wht",
        "kl_B64",
        "lapped_dct_B64",
        "dwt_coif3",
        "dwt_coif9",
        "bior_bior4.4",
        "qmrot_learned_L6",
        "dwt_haar",
    ]
    sub_coh = coh[coh["transform"].isin(key_t)]
    piv = sub_coh.pivot(index="transform", columns="encoder", values="mutual_coherence").loc[key_t]
    col_order = ["decim_q3", "iad_q3", "jitter_q3", "rand_demod_q3"]
    piv = piv[col_order]
    im = ax2.imshow(piv.values, aspect="auto", cmap="viridis_r", vmin=0.25, vmax=1.0)
    ax2.set_xticks(range(len(col_order)))
    ax2.set_xticklabels(["Uniform\nDecim (q=3)", "Integrate &\nDump (q=3)", "Jittered\nClock (q=3)", "Random\nDemod (q=3)"])
    ax2.set_yticks(range(len(key_t)))
    ax2.set_yticklabels(key_t)
    for r in range(len(key_t)):
        for c in range(len(col_order)):
            val = piv.values[r, c]
            txt_col = "white" if val < 0.65 else "black"
            ax2.text(c, r, f"{val:.2f}", ha="center", va="center", color=txt_col, fontsize=8.5, fontweight="bold")
    fig.colorbar(im, ax=ax2, label="Mutual Coherence μ(Φ D) (lower = better)")
    ax2.set_title("B. Mutual Coherence vs Analog q=3 Acquisition (n=256)")

    fig.tight_layout()
    path = out_dir / "fig1_transform_pareto.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_fig2_solver_showdown(out_dir: Path) -> Path:
    df = pd.read_csv(RESULTS_DIR / "stage5a_solver_showdown.csv")

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.4))

    # Left: Best solvers on fir_lowpass vs gaussian (top solver families)
    for ax, enc_name, title in [
        (axes[0], "fir_lowpass", "A. Analog FIR Low-Pass + q=3 Decimation (ρ = 1/3)"),
        (axes[1], "gaussian", "B. Dense Gaussian Baseline (ρ = 1/3)"),
    ]:
        sub = df[df["encoder"] == enc_name].copy()
        # Clean solver labels (drop lambda params for readability)
        sub["short_solver"] = sub["solver"].str.replace(r"\(.*\)", "", regex=True) + " [" + sub["transform"] + "]"
        sub = sub.sort_values("centered_rel_l2_mean").head(14)
        colors = [
            "#1b9e77" if ("TV" in s or "tv_" in s) else ("#7570b3" if ("Weighted" in s or "FISTA" in s or "IRLS" in s) else ("#d95f02" if "PnP" in s or "D-AMP" in s else "#666666"))
            for s in sub["short_solver"]
        ]
        y_pos = np.arange(len(sub))
        ax.barh(y_pos, sub["centered_rel_l2_mean"], color=colors, alpha=0.9)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(sub["short_solver"], fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlabel("Centered Relative ℓ₂ Error (lower = better)")
        ax.set_title(title)
        for i, val in enumerate(sub["centered_rel_l2_mean"]):
            ax.text(val + 0.004, i, f"{val:.3f}", va="center", fontsize=8)
        ax.set_xlim(0, max(sub["centered_rel_l2_mean"]) * 1.18)

    fig.tight_layout()
    path = out_dir / "fig2_solver_showdown.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_fig3_master_rate_distortion(out_dir: Path) -> Path:
    df = pd.read_csv(RESULTS_DIR / "master_multirate_test_benchmark.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    curves = [
        ("fir_lowpass + TV-FISTA", "Analog FIR + TV-FISTA (Winner)", "#1b9e77", "-", "o", 2.6),
        ("fir_lowpass + Hybrid(TV1+TV2)", "Analog FIR + Hybrid TV1+TV2", "#2ca25f", "--", "s", 2.0),
        ("bessel_lpf + TV-FISTA", "Passive Bessel LPF + TV-FISTA", "#006d2c", ":", "^", 2.0),
        ("integrate_dump + Hybrid(TV1+TV2)", "Integrate-and-Dump + Hybrid TV", "#386cb0", "-.", "D", 1.9),
        ("hadamard_ml + TV-FISTA", "Multilevel Hadamard + TV-FISTA", "#7570b3", "--", "v", 1.8),
        ("fir_lowpass + Linear(D2)", "Analog FIR + Linear (D2 baseline)", "#999999", "--", "x", 1.8),
        ("Conv1D_Autoencoder", "End-to-End 1D-Conv Autoencoder", "#e7298a", "-", "*", 2.4),
        ("fir_lowpass + ResCNN", "Analog FIR + ResCNN Decoder", "#d95f02", "-.", "P", 2.0),
        ("joint_linear_phi + TV-FISTA", "Joint Opt Φ + TV-FISTA", "#e6ab02", ":", "p", 1.9),
        ("gaussian + TV-FISTA", "Dense Gaussian + TV-FISTA", "#666666", ":", "h", 1.6),
        ("gaussian + WeightedL1(coif3)", "Dense Gaussian + Coif3 Weighted-L1 (v1)", "#a6761d", ":", "<", 1.6),
    ]

    for mname, label, col, ls, mk, lw in curves:
        sub = df[df["method"] == mname].sort_values("target_rate")
        if len(sub) == 0:
            continue
        x = sub["target_rate"] * 100.0
        ax1.plot(x, sub["centered_rel_l2_mean"], label=label, color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=6)
        ax2.plot(x, sub["centered_snr_db"], label=label, color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=6)

    ax1.set_xlabel("Measurement Rate ρ = m / n (%)")
    ax1.set_ylabel("Held-Out Test Centered Relative ℓ₂ Error")
    ax1.set_title("A. Rate-Distortion Curve (cliveome.pod5 Test Split, n=1024)")
    ax1.legend(loc="upper right", fontsize=7.6, frameon=True)

    ax2.set_xlabel("Measurement Rate ρ = m / n (%)")
    ax2.set_ylabel("Centered Reconstruction SNR (dB)")
    ax2.set_title("B. Centered SNR vs Measurement Rate (higher = better)")

    fig.tight_layout()
    path = out_dir / "fig3_master_rate_distortion.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_fig4_and_fig5_waveforms_and_cola(out_dir: Path) -> tuple[Path, Path]:
    npz_path = RESULTS_DIR / "full_read_example_waveforms.npz"
    val_csv = RESULTS_DIR / "full_read_validation.csv"
    data = np.load(npz_path)
    df = pd.read_csv(val_csv)

    sig = data["true"]
    fir_tv_cola = data["fir_tv_cola"]
    fir_tv_blk = data["fir_tv_block"]
    fir_lin = data["fir_linear_cola"]
    bes_tv = data["bessel_tv_cola"]
    dec_spl = data["decim_spline"]
    n_win = int(data["window_size"][0])

    # Fig 4: 300-sample interior zoom showing sharp k-mer plateaus + residuals
    start = 5200
    end = start + 300
    t_ax = np.arange(start, end)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.0, 6.2), sharex=True, gridspec_kw={"height_ratios": [2.4, 1.0]})
    ax1.plot(t_ax, sig[start:end], color="black", linewidth=2.0, label="Ground Truth (cliveome.pod5, pA)")
    ax1.plot(t_ax, fir_tv_cola[start:end], color="#1b9e77", linewidth=1.7, label="Analog FIR + TV-FISTA [COLA] (ρ=1/3)")
    ax1.plot(t_ax, bes_tv[start:end], color="#386cb0", linewidth=1.3, linestyle="--", label="Passive Bessel LPF + TV-FISTA [COLA]")
    ax1.plot(t_ax, fir_lin[start:end], color="#d95f02", linewidth=1.2, alpha=0.85, linestyle=":", label="Analog FIR + Linear(D2) [baseline]")
    ax1.plot(t_ax, dec_spl[start:end], color="#e7298a", linewidth=1.0, alpha=0.70, linestyle="-.", label="Bare Decim(q=3) + CubicSpline")
    ax1.set_ylabel("Ionic Current (pA)")
    ax1.set_title("Real Held-Out cliveome.pod5 Squiggle Reconstruction at 3× Compression (ρ = 1/3)")
    ax1.legend(loc="upper right", ncol=2, frameon=True)

    ax2.plot(t_ax, np.abs(sig[start:end] - fir_tv_cola[start:end]), color="#1b9e77", linewidth=1.5, label="|Err| FIR + TV-FISTA")
    ax2.plot(t_ax, np.abs(sig[start:end] - fir_lin[start:end]), color="#d95f02", linewidth=1.2, alpha=0.8, linestyle=":", label="|Err| FIR + Linear(D2)")
    ax2.plot(t_ax, np.abs(sig[start:end] - dec_spl[start:end]), color="#e7298a", linewidth=1.0, alpha=0.7, linestyle="-.", label="|Err| Decim + Spline")
    ax2.set_xlabel("Sample Index (4000 Hz)")
    ax2.set_ylabel("|Error| (pA)")
    ax2.legend(loc="upper right", ncol=3, frameon=True)
    fig.tight_layout()
    p4 = out_dir / "fig4_squiggle_waveform_zoom.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)

    # Fig 5: Block seam vs COLA Hann streaming artifact comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8))

    # Left: RMSE as a function of position relative to block boundary (folded over all blocks!)
    n_blocks = len(sig) // n_win
    err_blk = np.abs(sig[: n_blocks * n_win] - fir_tv_blk[: n_blocks * n_win]).reshape(n_blocks, n_win)
    err_ola = np.abs(sig[: n_blocks * n_win] - fir_tv_cola[: n_blocks * n_win]).reshape(n_blocks, n_win)
    # Show 40 samples around the seam (last 20 + first 20)
    seam_blk = np.concatenate([np.sqrt(np.mean(err_blk[:, -25:] ** 2, axis=0)), np.sqrt(np.mean(err_blk[:, :25] ** 2, axis=0))])
    seam_ola = np.concatenate([np.sqrt(np.mean(err_ola[:, -25:] ** 2, axis=0)), np.sqrt(np.mean(err_ola[:, :25] ** 2, axis=0))])
    rel_pos = np.arange(-25, 25)
    ax1.plot(rel_pos, seam_blk, color="#d95f02", linewidth=2.0, marker="o", markersize=4, label="Non-overlapping Block Windowing")
    ax1.plot(rel_pos, seam_ola, color="#1b9e77", linewidth=2.2, marker="s", markersize=4, label="Zero-Overhead 50%-Overlap COLA Hann")
    ax1.axvline(0, color="black", linestyle="--", linewidth=1.0, alpha=0.6, label="Block Boundary")
    ax1.set_xlabel("Offset from Block Boundary (samples)")
    ax1.set_ylabel("Root Mean Squared Error (pA)")
    ax1.set_title("A. Elimination of Block-Boundary Seam Artifacts via COLA")
    ax1.legend(loc="upper right", frameon=True)

    # Right: Summary bar chart across all full-read validation methods
    summary = (
        df.groupby("method", as_index=False)[["centered_rel_l2", "seam_rmse", "interior_rmse"]]
        .mean()
        .sort_values("centered_rel_l2")
    )
    y_pos = np.arange(len(summary))
    ax2.barh(y_pos, summary["centered_rel_l2"], color="#1b9e77", alpha=0.88)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(summary["method"], fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("Full-Read Centered Relative ℓ₂ Error (mean across arbitrary-length reads)")
    ax2.set_title("B. Full Arbitrary-Length Test Read Validation (ρ = 1/3)")
    for i, val in enumerate(summary["centered_rel_l2"]):
        ax2.text(val + 0.003, i, f"{val:.3f}", va="center", fontsize=8.5)
    ax2.set_xlim(0, max(summary["centered_rel_l2"]) * 1.18)

    fig.tight_layout()
    p5 = out_dir / "fig5_full_read_cola_validation.png"
    fig.savefig(p5, bbox_inches="tight")
    plt.close(fig)
    return p4, p5


def generate_all_figures(artifact_dir: Path | None = None) -> list[Path]:
    _setup_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    paths = [
        plot_fig1_transform_survey(FIGURES_DIR),
        plot_fig2_solver_showdown(FIGURES_DIR),
        plot_fig3_master_rate_distortion(FIGURES_DIR),
    ]
    p4, p5 = plot_fig4_and_fig5_waveforms_and_cola(FIGURES_DIR)
    paths.extend([p4, p5])

    if artifact_dir is not None:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        for p in paths:
            shutil.copy2(p, artifact_dir / p.name)
    return paths


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-dir", type=str, default=None)
    args = parser.parse_args()
    out = generate_all_figures(Path(args.artifact_dir) if args.artifact_dir else None)
    for p in out:
        print(f"Generated: {p}")
