"""CPU Proof-of-Concept: Fine-tuning Dorado's conv stem + early RNNs via distillation.

Adapts Oxford Nanopore's ``dna_r10.4.1_e8.2_400bps_fast@v4.1.0`` directly to
analog-compressed measurement streams (``fir_lowpass`` at q=2, q=3 and passive
``bessel_lpf_o4`` at q=3) with **zero iterative CS reconstruction at inference**
(trivial linear/cubic upsample -> fine-tuned Dorado stem), exports native C++
Dorado ``.tensor`` weights, and evaluates live in C++ Dorado on the exact same
8 held-out Cliveome test reads aligned to Clive Brown's Flye v2.9 assembly.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from ncs.basecalling import (
    DistillationConfig,
    compress_and_upsample_stream,
    ensure_dorado_model,
    evaluate_alignment_bam,
    evaluate_self_consistency,
    finetune_dorado_distillation,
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
from ncs.data import CliveomeDataset

DEFAULT_MODEL = "dna_r10.4.1_e8.2_400bps_fast@v4.1.0"


def run_dorado_finetune_poc(
    *,
    n_test_reads: int = 8,
    n_train_chunks: int = 200,
    n_val_chunks: int = 28,
    chunk_len: int = 2000,
    epochs: int = 14,
    train_scope: Literal["stem", "stem_rnn2", "full"] = "stem_rnn2",
    reference_fasta: Path | None = None,
    seed: int = 2026,
) -> pd.DataFrame:
    """Train compressed-domain Dorado fast@v4.1.0 models on CPU and evaluate on Cliveome."""
    ds = CliveomeDataset()
    base_model_dir = ensure_dorado_model(DEFAULT_MODEL, DORADO_MODELS_DIR)

    # Exact same 8 held-out test reads as validate_basecalling.py!
    test_reads = list(
        ds.iter_reads(
            split="test",
            limit=n_test_reads,
            min_length=15000,
            max_length=45000,
            calibrated=True,
            seed=seed,
        )
    )
    read_ids = [rid for rid, _ in test_reads]
    print(
        f"Loaded {len(test_reads)} held-out TEST reads ({sum(len(s) for _, s in test_reads):,} samples).",
        flush=True,
    )

    # Strictly disjoint train / val chunks (L = 2000 -> 400 Dorado stride-5 frames)
    print(
        f"Extracting {n_train_chunks} train + {n_val_chunks} val chunks (L={chunk_len})...",
        flush=True,
    )
    train_raw, _ = ds.extract_windows(
        "train", window_size=chunk_len, n_windows=n_train_chunks, seed=seed, windows_per_read=2
    )
    val_raw, _ = ds.extract_windows(
        "val", window_size=chunk_len, n_windows=n_val_chunks, seed=seed + 10, windows_per_read=2
    )

    wdir = DATA_DIR / "basecalling_work" / "finetune_poc"
    bams_dir = wdir / "bams"
    bams_dir.mkdir(parents=True, exist_ok=True)

    # Reference unmodified basecalls
    raw_pod5 = wdir / "raw_unmodified.pod5"
    raw_bam = bams_dir / "raw_unmodified.bam"
    if not raw_pod5.exists():
        write_raw_subset_pod5(CLIVEOME_POD5_PATH, raw_pod5, read_ids)
    if not raw_bam.exists():
        run_dorado_basecaller(raw_pod5, base_model_dir, raw_bam, device="cpu")
    raw_calls = parse_bam_reads(raw_bam)

    experiments: list[tuple[int, Literal["fir_linear", "fir_cubic", "bessel_linear"], str]] = [
        (2, "fir_cubic", "q2_fir_cubic"),
        (3, "fir_cubic", "q3_fir_cubic"),
        (3, "bessel_linear", "q3_bessel_linear"),
    ]

    rows: list[dict[str, object]] = []
    # Raw baseline rows
    for rid, sig in test_reads:
        rc = raw_calls[rid]
        sc = evaluate_self_consistency(rc, rc)
        rows.append(
            {
                "q": 1,
                "frontend": "raw_unmodified",
                "regime": "raw_baseline",
                "slug": "raw_unmodified",
                "read_id": rid,
                "train_scope": "none",
                "val_crf_cos": 1.0,
                "train_time_s": 0.0,
                "self_identity": sc.identity,
                "self_gc_identity": sc.gap_compressed_identity,
                "length_ratio": sc.length_ratio,
                "recon_qscore": sc.recon_qscore,
                "delta_qscore": 0.0,
                "self_hp_exact": sc.hp_exact_rate,
                "genome_mapped": False,
                "genome_identity": float("nan"),
                "genome_gc_identity": float("nan"),
                "genome_hp_exact": float("nan"),
            }
        )

    for q, frontend, tag in experiments:
        print(f"\n================ EXPERIMENT: {tag} (q={q}, {frontend}) ================", flush=True)
        # Compress + zero-compute upsample train/val/test streams
        tr_comp = np.stack([compress_and_upsample_stream(c, q=q, frontend=frontend) for c in train_raw])
        va_comp = np.stack([compress_and_upsample_stream(c, q=q, frontend=frontend) for c in val_raw])

        test_comp_map = {
            rid: compress_and_upsample_stream(sig, q=q, frontend=frontend)
            for rid, sig in test_reads
        }
        comp_pod5 = wdir / f"{tag}_test.pod5"
        write_reconstructed_pod5(CLIVEOME_POD5_PATH, comp_pod5, test_comp_map)

        # 1. Zero-shot FROZEN Dorado baseline on the exact same compressed stream
        frozen_slug = f"{tag}_frozen"
        frozen_bam = bams_dir / f"{frozen_slug}.bam"
        run_dorado_basecaller(comp_pod5, base_model_dir, frozen_bam, device="cpu")
        frozen_calls = parse_bam_reads(frozen_bam)

        f_ids, f_gcs, f_dq, f_hp = [], [], [], []
        for rid, _ in test_reads:
            sc = evaluate_self_consistency(raw_calls[rid], frozen_calls.get(rid))
            f_ids.append(sc.identity)
            f_gcs.append(sc.gap_compressed_identity)
            f_dq.append(sc.delta_qscore)
            f_hp.append(sc.hp_exact_rate)
            rows.append(
                {
                    "q": q,
                    "frontend": frontend,
                    "regime": "frozen_dorado",
                    "slug": frozen_slug,
                    "read_id": rid,
                    "train_scope": "frozen",
                    "val_crf_cos": float("nan"),
                    "train_time_s": 0.0,
                    "self_identity": sc.identity,
                    "self_gc_identity": sc.gap_compressed_identity,
                    "length_ratio": sc.length_ratio,
                    "recon_qscore": sc.recon_qscore,
                    "delta_qscore": sc.delta_qscore,
                    "self_hp_exact": sc.hp_exact_rate,
                    "genome_mapped": False,
                    "genome_identity": float("nan"),
                    "genome_gc_identity": float("nan"),
                    "genome_hp_exact": float("nan"),
                }
            )
        print(
            f"  [Frozen Dorado]    self_id={100*np.mean(f_ids):.2f}% (gc={100*np.mean(f_gcs):.2f}%), "
            f"ΔQ={np.mean(f_dq):+.2f}, HP={100*np.mean(f_hp):.1f}%",
            flush=True,
        )

        # 2. Fine-tune stem + first 2 RNNs on CPU via Teacher-Student distillation!
        cfg = DistillationConfig(
            train_scope=train_scope,
            epochs=epochs,
            batch_size=8,
            lr=3e-3,
            device="cpu",
            seed=seed,
        )
        res = finetune_dorado_distillation(
            base_model_dir=base_model_dir,
            train_raw_chunks=train_raw,
            train_comp_chunks=tr_comp,
            val_raw_chunks=val_raw,
            val_comp_chunks=va_comp,
            output_root=wdir / f"model_{tag}",
            cfg=cfg,
        )
        print(
            f"  [Distilled {train_scope}] {res.trainable_params:,}/{res.total_params:,} params "
            f"in {res.runtime_s:.1f}s | val_loss: {res.initial_val_loss:.4f} -> {res.best_val_loss:.4f} "
            f"(CRF cos={res.val_crf_cosine:.4f})",
            flush=True,
        )

        # 3. Evaluate exported fine-tuned weights directly in native C++ Dorado!
        ft_slug = f"{tag}_finetuned_{train_scope}"
        ft_bam = bams_dir / f"{ft_slug}.bam"
        run_dorado_basecaller(comp_pod5, res.exported_model_dir, ft_bam, device="cpu")
        ft_calls = parse_bam_reads(ft_bam)

        ft_ids, ft_gcs, ft_dq, ft_hp = [], [], [], []
        for rid, _ in test_reads:
            sc = evaluate_self_consistency(raw_calls[rid], ft_calls.get(rid))
            ft_ids.append(sc.identity)
            ft_gcs.append(sc.gap_compressed_identity)
            ft_dq.append(sc.delta_qscore)
            ft_hp.append(sc.hp_exact_rate)
            rows.append(
                {
                    "q": q,
                    "frontend": frontend,
                    "regime": f"finetuned_{train_scope}",
                    "slug": ft_slug,
                    "read_id": rid,
                    "train_scope": train_scope,
                    "val_crf_cos": res.val_crf_cosine,
                    "train_time_s": res.runtime_s,
                    "self_identity": sc.identity,
                    "self_gc_identity": sc.gap_compressed_identity,
                    "length_ratio": sc.length_ratio,
                    "recon_qscore": sc.recon_qscore,
                    "delta_qscore": sc.delta_qscore,
                    "self_hp_exact": sc.hp_exact_rate,
                    "genome_mapped": False,
                    "genome_identity": float("nan"),
                    "genome_gc_identity": float("nan"),
                    "genome_hp_exact": float("nan"),
                }
            )
        print(
            f"  [FineTuned Dorado] self_id={100*np.mean(ft_ids):.2f}% (gc={100*np.mean(ft_gcs):.2f}%), "
            f"ΔQ={np.mean(ft_dq):+.2f}, HP={100*np.mean(ft_hp):.1f}% "
            f"(GAIN = +{100*(np.mean(ft_ids)-np.mean(f_ids)):.2f} pp!)",
            flush=True,
        )

    df = pd.DataFrame(rows)
    out_csv = RESULTS_DIR / "dorado_finetune_poc_fast_v4.1.0.csv"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    # Single-pass low-RAM Cliveome Flye v2.9 alignment of all BAMs!
    if reference_fasta is not None and reference_fasta.exists():
        print(f"\nBatch-aligning all {len(list(bams_dir.glob('*.bam')))} BAMs to {reference_fasta.name}...", flush=True)
        t_al = time.perf_counter()
        bam_by_slug = {p.stem: p for p in sorted(bams_dir.glob("*.bam"))}
        aln_bam = wdir / "cliveome_aligned.bam"
        run_minimap2_align_bams(reference_fasta, bam_by_slug, aln_bam, threads=2, index_batch_size="1G")
        print(f"  Aligned in {time.perf_counter() - t_al:.1f}s", flush=True)
        aln_all = evaluate_alignment_bam(aln_bam, reference_fasta=reference_fasta)
        for idx, row in df.iterrows():
            ga = aln_all.get(f"{row['slug']}::{row['read_id']}")
            if ga is not None:
                df.at[idx, "genome_mapped"] = bool(ga.mapped)
                df.at[idx, "genome_identity"] = float(ga.identity)
                df.at[idx, "genome_gc_identity"] = float(ga.gap_compressed_identity)
                df.at[idx, "genome_hp_exact"] = float(ga.hp_exact_rate)
        df.to_csv(out_csv, index=False)

    print("\n================ DORADO STEM-DISTILLATION POC SUMMARY (8 TEST READS) ================")
    summary_rows = []
    for (q, fe, reg), grp in df.groupby(["q", "frontend", "regime"], sort=False):
        m = grp[grp["genome_mapped"].astype(bool)]
        summary_rows.append(
            {
                "q": q,
                "frontend": fe,
                "regime": reg,
                "lenR": grp["length_ratio"].mean(),
                "selfID%": 100.0 * grp["self_identity"].mean(),
                "selfGC%": 100.0 * grp["self_gc_identity"].mean(),
                "dQ": grp["delta_qscore"].mean(),
                "selfHP%": 100.0 * grp["self_hp_exact"].mean(),
                "map%": 100.0 * grp["genome_mapped"].astype(bool).mean(),
                "mapGenID%": 100.0 * m["genome_identity"].mean() if len(m) else float("nan"),
                "mapGenGC%": 100.0 * m["genome_gc_identity"].mean() if len(m) else float("nan"),
                "genHP%": 100.0 * m["genome_hp_exact"].mean() if len(m) else float("nan"),
            }
        )
    print(pd.DataFrame(summary_rows).to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="CPU PoC: Dorado stem-distillation fine-tuning.")
    parser.add_argument("--n-reads", type=int, default=8)
    parser.add_argument("--n-train", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--scope", type=str, default="stem_rnn2", choices=["stem", "stem_rnn2", "full"])
    parser.add_argument("--no-align", action="store_true")
    parser.add_argument("--reference", type=Path, default=REFERENCES_DIR / "cliveome_flye_v29.fasta")
    args = parser.parse_args()

    run_dorado_finetune_poc(
        n_test_reads=args.n_reads,
        n_train_chunks=args.n_train,
        epochs=args.epochs,
        train_scope=args.scope,
        reference_fasta=None if args.no_align else args.reference,
    )


if __name__ == "__main__":
    main()
