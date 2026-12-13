"""Generate publication-grade figures for Dorado basecalling & Cliveome genomic validation."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ncs.config import FIGURES_DIR, RESULTS_DIR

PALETTE = {
    "raw_unmodified": "#111827",
    "fir_lowpass + TV-FISTA + NS-Dither [COLA]": "#059669",
    "bessel_lpf_o4 + TV-FISTA + NS-Dither [COLA]": "#2563eb",
    "fir_lowpass + TV-FISTA [COLA]": "#0f766e",
    "fir_lowpass + ResCNN + NS-Dither [COLA]": "#dc2626",
    "fir_lowpass + ResCNN [COLA]": "#f97316",
    "fir_lowpass + HybridTV [COLA]": "#0891b2",
    "integrate_dump + HybridTV [COLA]": "#7c3aed",
    "fir_lowpass + Linear(D2) [COLA]": "#64748b",
    "decim + CubicSpline": "#94a3b8",
}


def _short_label(method: str) -> str:
    return (
        method.replace(" [COLA]", "")
        .replace("fir_lowpass", "FIR")
        .replace("bessel_lpf_o4", "Bessel-4")
        .replace("integrate_dump", "IAD")
        .replace("NS-Dither", "NS-Dither")
    )


def generate_basecalling_figure(
    fast_csv: Path | None = None,
    hac_csv: Path | None = None,
    out_path: Path | None = None,
) -> Path:
    """Create a 3-panel publication figure summarizing Dorado fast/HAC + Cliveome validation."""
    fast_path = fast_csv or (RESULTS_DIR / "basecalling_validation_fast_v4.1.0.csv")
    hac_path = hac_csv or (RESULTS_DIR / "basecalling_validation_hac_v4.1.0.csv")
    dest = out_path or (FIGURES_DIR / "fig6_dorado_basecalling_validation.png")
    dest.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(fast_path)
    df_hac = pd.read_csv(hac_path) if hac_path.exists() else None

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 180,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.4))

    # ── Panel A: Method comparison at ρ = 1/3 (q = 3) with Cliveome Mappability ──
    ax = axes[0]
    q3 = df[df["q"] == 3].copy()

    def _mapped_mean(sub: pd.DataFrame) -> float:
        m = sub[sub["genome_mapped"].astype(bool)]["genome_identity"]
        return float(m.mean()) if len(m) > 0 else float("nan")

    records = []
    for method, grp in q3.groupby("method"):
        records.append(
            {
                "method": method,
                "self_id": float(grp["self_identity"].mean()),
                "mapped_rate": float(grp["genome_mapped"].astype(bool).mean()),
                "mapped_gen_id": _mapped_mean(grp),
                "eff_gen_id": float(grp["genome_identity"].fillna(0.0).mean()),
            }
        )
    agg_q3 = pd.DataFrame(records).sort_values("self_id", ascending=True)
    y_pos = np.arange(len(agg_q3))
    bar_h = 0.37

    colors_a = [PALETTE.get(m, "#475569") for m in agg_q3["method"]]
    bars_self = ax.barh(
        y_pos + bar_h / 2,
        100.0 * agg_q3["self_id"],
        height=bar_h,
        color=colors_a,
        alpha=0.92,
        label="Self-consistency vs. Raw Dorado",
    )
    bars_map = ax.barh(
        y_pos - bar_h / 2,
        100.0 * agg_q3["mapped_rate"],
        height=bar_h,
        color=colors_a,
        alpha=0.35,
        edgecolor=colors_a,
        linewidth=1.0,
        hatch="///",
        label="Cliveome Genome Mapped Rate (%)",
    )

    raw_gen = float(df.loc[(df["q"] == 1) & (df["genome_mapped"].astype(bool)), "genome_identity"].mean())
    if np.isfinite(raw_gen):
        ax.axvline(
            100.0 * raw_gen,
            color="#111827",
            linestyle="--",
            linewidth=1.2,
            label=f"Raw Dorado vs. Cliveome ({100.0 * raw_gen:.1f}%)",
        )

    for b, val in zip(bars_self, agg_q3["self_id"]):
        ax.text(
            100.0 * val + 1.0,
            b.get_y() + b.get_height() / 2,
            f"{100.0 * val:.1f}%",
            va="center",
            fontsize=7.8,
            fontweight="bold",
            color="#0f172a",
        )
    for b, mrate, mgid in zip(bars_map, agg_q3["mapped_rate"], agg_q3["mapped_gen_id"]):
        txt = f"{100.0 * mrate:.0f}% map" + (f" ({100.0 * mgid:.1f}%)" if np.isfinite(mgid) and mrate > 0 else "")
        x_txt = max(100.0 * mrate + 1.0, 2.0)
        ax.text(
            x_txt,
            b.get_y() + b.get_height() / 2,
            txt,
            va="center",
            fontsize=7.0,
            color="#334155",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([_short_label(m) for m in agg_q3["method"]], fontsize=8.2)
    ax.set_xlim(0.0, 134.0)
    ax.set_xlabel("Percentage (%)")
    ax.set_title("A. Dorado fast@v4.1.0 at ρ = 1/3 (3× Compression)")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, -0.16),
        ncol=1,
        fontsize=7.3,
        frameon=True,
    )

    # ── Panel B: Multi-rate basecalling curve (ρ = 0.20 .. 0.50) + HAC ────────
    ax = axes[1]
    curve_specs = [
        ("fir_lowpass + TV-FISTA + NS-Dither [COLA]", "o", "-"),
        ("bessel_lpf_o4 + TV-FISTA + NS-Dither [COLA]", "P", "--"),
        ("fir_lowpass + TV-FISTA [COLA]", "s", "-"),
        ("fir_lowpass + ResCNN + NS-Dither [COLA]", "^", "-"),
        ("fir_lowpass + Linear(D2) [COLA]", "D", ":"),
    ]
    for method, marker, ls in curve_specs:
        sub = (
            df[df["method"] == method]
            .groupby("target_rate", as_index=False)
            .agg(self_id=("self_identity", "mean"))
            .sort_values("target_rate")
        )
        if sub.empty:
            continue
        ax.plot(
            sub["target_rate"],
            100.0 * sub["self_id"],
            marker=marker,
            linestyle=ls,
            linewidth=2.0,
            markersize=6,
            color=PALETTE.get(method, "#334155"),
            label=_short_label(method),
        )

    if df_hac is not None and len(df_hac[df_hac["q"] > 1]) > 0:
        hac_tv = (
            df_hac[df_hac["method"] == "fir_lowpass + TV-FISTA + NS-Dither [COLA]"]
            .groupby("target_rate", as_index=False)
            .agg(
                self_id=("self_identity", "mean"),
                gen_id=("genome_identity", lambda s: s[s > 0].mean()),
            )
            .sort_values("target_rate")
        )
        if not hac_tv.empty:
            ax.plot(
                hac_tv["target_rate"],
                100.0 * hac_tv["self_id"],
                marker="*",
                markersize=10,
                linewidth=2.2,
                color="#111827",
                markerfacecolor="gold",
                label="HAC@v4.1.0: FIR+TV+NS-Dither",
            )

    if np.isfinite(raw_gen):
        ax.axhline(
            100.0 * raw_gen,
            color="#475569",
            linestyle="--",
            linewidth=1.0,
            alpha=0.7,
            label=f"Raw fast vs. Cliveome ({100.0 * raw_gen:.1f}%)",
        )
    ax.set_xlabel("Sampling Rate ρ = m / n")
    ax.set_ylabel("Self-Consistency Identity vs. Raw Dorado (%)")
    ax.set_title("B. Basecalling Identity vs. Compression Rate")
    ax.set_xticks([0.20, 0.25, 1.0 / 3.0, 0.50])
    ax.set_xticklabels(["0.20\n(5×)", "0.25\n(4×)", "0.33\n(3×)", "0.50\n(2×)"])
    ax.set_ylim(57.0, 99.0)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=7.2, frameon=True)

    # ── Panel C: Signal SNR (dB) vs. Dorado Identity (Edge-Sharpness Gap) ────
    ax = axes[2]
    comp = df[df["q"] > 1].copy()
    agg_c = (
        comp.groupby(["q", "method"], as_index=False)
        .agg(
            snr=("centered_snr_db", "mean"),
            self_id=("self_identity", "mean"),
            mapped=("genome_mapped", "mean"),
        )
    )
    q_markers = {2: "o", 3: "s", 4: "^", 5: "v"}
    plotted_methods: set[str] = set()
    for _, row in agg_c.iterrows():
        m = str(row["method"])
        qv = int(row["q"])
        lbl = _short_label(m) if m not in plotted_methods else None
        plotted_methods.add(m)
        ax.scatter(
            row["snr"],
            100.0 * row["self_id"],
            s=72,
            marker=q_markers.get(qv, "o"),
            color=PALETTE.get(m, "#475569"),
            edgecolor="#0f172a",
            linewidth=0.6,
            alpha=0.92,
            label=lbl,
        )

    # Annotate the NS-Dither Pareto jump at q=2 and q=3
    for qv in (2, 3):
        p0 = agg_c[(agg_c["q"] == qv) & (agg_c["method"] == "fir_lowpass + TV-FISTA [COLA]")]
        p1 = agg_c[(agg_c["q"] == qv) & (agg_c["method"] == "fir_lowpass + TV-FISTA + NS-Dither [COLA]")]
        if not p0.empty and not p1.empty:
            ax.annotate(
                "",
                xy=(float(p1["snr"].iloc[0]), 100.0 * float(p1["self_id"].iloc[0])),
                xytext=(float(p0["snr"].iloc[0]), 100.0 * float(p0["self_id"].iloc[0])),
                arrowprops={"arrowstyle": "->", "color": "#059669", "lw": 1.6, "ls": "--"},
            )
            ax.text(
                float(p1["snr"].iloc[0]) + 0.35,
                100.0 * float(p1["self_id"].iloc[0]) + 1.4,
                f"q={qv}\n+NS-Dither",
                fontsize=7.4,
                color="#047857",
                fontweight="bold",
                ha="center",
            )

    ax.set_xlabel("Reconstructed Signal Centered SNR (dB)")
    ax.set_ylabel("Dorado Self-Consistency Identity (%)")
    ax.set_title("C. Signal SNR vs. Dorado Identity\n(NS-Dither trades −1.5 dB SNR for +5 pp DNA accuracy)")
    ax.set_ylim(57.0, 94.0)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=6.6, frameon=True, ncol=1)

    fig.tight_layout()
    fig.savefig(dest, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved basecalling validation figure: {dest}", flush=True)
    return dest


def generate_finetune_poc_figure(
    poc_csv: Path | None = None,
    fast_csv: Path | None = None,
    out_path: Path | None = None,
) -> Path:
    """Create a 2-panel figure comparing Frozen, Iterative TV+NS-Dither, and Fine-Tuned Dorado."""
    poc_path = poc_csv or (RESULTS_DIR / "dorado_finetune_poc_fast_v4.1.0.csv")
    fast_path = fast_csv or (RESULTS_DIR / "basecalling_validation_fast_v4.1.0.csv")
    dest = out_path or (FIGURES_DIR / "fig7_dorado_finetune_poc.png")
    dest.parent.mkdir(parents=True, exist_ok=True)

    df_poc = pd.read_csv(poc_path)
    df_fast = pd.read_csv(fast_path)

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 180,
        }
    )

    def _stats(sub: pd.DataFrame) -> tuple[float, float, float, float]:
        m = sub[sub["genome_mapped"].astype(bool)]
        return (
            100.0 * float(sub["self_identity"].mean()),
            100.0 * float(sub["genome_mapped"].astype(bool).mean()),
            100.0 * float(m["genome_identity"].mean()) if len(m) else 0.0,
            100.0 * float(m["genome_hp_exact"].mean()) if len(m) else 0.0,
        )

    raw_row = _stats(df_poc[df_poc["q"] == 1])
    rows = [
        ("q=2 FIR\nFrozen", *_stats(df_poc[(df_poc["q"] == 2) & (df_poc["regime"] == "frozen_dorado")]), "#94a3b8"),
        ("q=2 FIR\nTV+Dither", *_stats(df_fast[(df_fast["q"] == 2) & (df_fast["method"] == "fir_lowpass + TV-FISTA + NS-Dither [COLA]")]), "#0f766e"),
        ("q=2 FIR\nFine-Tuned*", *_stats(df_poc[(df_poc["q"] == 2) & (df_poc["regime"] == "finetuned_stem_rnn2")]), "#059669"),
        ("q=3 FIR\nFrozen", *_stats(df_poc[(df_poc["q"] == 3) & (df_poc["frontend"] == "fir_cubic") & (df_poc["regime"] == "frozen_dorado")]), "#94a3b8"),
        ("q=3 FIR\nTV+Dither", *_stats(df_fast[(df_fast["q"] == 3) & (df_fast["method"] == "fir_lowpass + TV-FISTA + NS-Dither [COLA]")]), "#0f766e"),
        ("q=3 FIR\nFine-Tuned*", *_stats(df_poc[(df_poc["q"] == 3) & (df_poc["frontend"] == "fir_cubic") & (df_poc["regime"] == "finetuned_stem_rnn2")]), "#059669"),
        ("q=3 Bessel-4\nFrozen", *_stats(df_poc[(df_poc["q"] == 3) & (df_poc["frontend"] == "bessel_linear") & (df_poc["regime"] == "frozen_dorado")]), "#cbd5e1"),
        ("q=3 Bessel-4\nFine-Tuned*", *_stats(df_poc[(df_poc["q"] == 3) & (df_poc["frontend"] == "bessel_linear") & (df_poc["regime"] == "finetuned_stem_rnn2")]), "#2563eb"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(16.8, 5.4))
    x = np.arange(len(rows))
    labels = [r[0] for r in rows]
    self_ids = [r[1] for r in rows]
    map_rates = [r[2] for r in rows]
    gen_ids = [r[3] for r in rows]
    gen_hps = [r[4] for r in rows]
    colors = [r[5] for r in rows]

    # Panel A: Self-consistency & True Cliveome Genomic Identity
    ax = axes[0]
    w = 0.36
    b1 = ax.bar(x - w / 2, self_ids, width=w, color=colors, alpha=0.92, label="Self-consistency vs. Raw Dorado")
    b2 = ax.bar(
        x + w / 2,
        gen_ids,
        width=w,
        color=colors,
        alpha=0.42,
        edgecolor=colors,
        linewidth=1.1,
        hatch="///",
        label="True Cliveome Identity (mapped reads)",
    )
    ax.axhline(raw_row[2], color="#111827", linestyle="--", linewidth=1.2, label=f"Raw fast@v4.1.0 vs. Cliveome ({raw_row[2]:.1f}%)")
    for bar, val in zip(b1, self_ids):
        ax.text(
            bar.get_x() + bar.get_width() / 2 - 0.01,
            val + 1.1,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
        )
    for bar, val, mrate in zip(b2, gen_ids, map_rates):
        lbl = f"{val:.1f}" if mrate > 0 else "0% map"
        y_off = max(val, 2.0) + 1.1 if mrate > 0 else 2.0
        ax.text(
            bar.get_x() + bar.get_width() / 2 + 0.02,
            y_off,
            lbl,
            ha="center",
            va="bottom",
            fontsize=7.0,
            color="#334155",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylim(0.0, 105.0)
    ax.set_ylabel("Identity (%)")
    ax.set_title("A. 85-Second CPU Stem+RNN2 Distillation vs. Frozen & Iterative CS\n(*Zero iterative CS solver at inference — native C++ Dorado)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=7.8, frameon=True)

    # Panel B: Cliveome Mapped Rate & Genomic Homopolymer Exact Match Rate
    ax = axes[1]
    b3 = ax.bar(x - w / 2, map_rates, width=w, color=colors, alpha=0.88, label="Cliveome Mapped Rate (%)")
    b4 = ax.bar(
        x + w / 2,
        gen_hps,
        width=w,
        color=colors,
        alpha=0.40,
        edgecolor=colors,
        linewidth=1.1,
        hatch="...",
        label="Genomic Homopolymer Exact (≥4 bp, %)",
    )
    ax.axhline(raw_row[3], color="#111827", linestyle="--", linewidth=1.2, label=f"Raw fast@v4.1.0 Genomic HP ({raw_row[3]:.1f}%)")
    for bar, val in zip(b3, map_rates):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.1, f"{val:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    for bar, val in zip(b4, gen_hps):
        if val > 0:
            ax.text(bar.get_x() + bar.get_width() / 2, val + 1.1, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.1, color="#334155")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylim(0.0, 110.0)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("B. Genomic Mappability & Homopolymer Recovery on Cliveome")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=7.8, frameon=True)

    fig.tight_layout()
    fig.savefig(dest, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved fine-tuning PoC figure: {dest}", flush=True)
    return dest


if __name__ == "__main__":
    generate_basecalling_figure()
    if (RESULTS_DIR / "dorado_finetune_poc_fast_v4.1.0.csv").exists():
        generate_finetune_poc_figure()
