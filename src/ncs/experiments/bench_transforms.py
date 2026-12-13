"""Direction 2 Benchmark: Compressibility & coherence survey on real cliveome.pod5 squiggles.

Evaluates orthogonal wavelets, harmonic/sequency bases, corpus Wavelet Packets,
biorthogonal bases, tight frames (SWT, Dual-Tree, Lapped DCT, DCT+Haar union),
Quaternion transforms (analytic + learned Q-MROT, 4-phase Q-Frame), learned KL/DL
representations, and TV analysis on held-out validation windows from cliveome.pod5.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ncs.config import RESULTS_DIR
from ncs.core import (
    centered_rel_l2_error,
    column_mutual_coherence,
    column_norm_stats,
    rel_l2_error,
)
from ncs.data import CliveomeDataset
from ncs.sparsity import (
    estimate_level_sparsities,
    exact_tree_projection,
    group_hard_threshold,
    hard_threshold,
    level_sparse_projection,
    tv1d_denoise,
)
from ncs.transforms import (
    Transform,
    fit_block_kl_basis,
    fit_corpus_wavelet_packet_transform,
    fit_learned_quaternion_mrot,
    fit_overcomplete_patch_dictionary,
    make_biorthogonal_dwt_transform,
    make_dct_transform,
    make_dst_transform,
    make_dtcwt_frame,
    make_dwt_transform,
    make_lapped_dct_gabor_frame,
    make_quaternion_mrot_transform,
    make_quaternion_shift_frame,
    make_rfft_real_transform,
    make_swt_frame,
    make_union_frame,
    make_wht_transform,
)


def _analog_probe_matrices(n: int, q: int = 3, seed: int = 0) -> dict[str, np.ndarray]:
    """Small diagnostic sensing matrices (m = n // q) for coherence screening."""
    m = n // q
    rng = np.random.default_rng(seed)

    # 1. Uniform decimation S_q (take every q-th sample)
    phi_dec = np.zeros((m, n), dtype=np.float64)
    for i in range(m):
        phi_dec[i, i * q] = np.sqrt(q)

    # 2. Integrate-and-dump (boxcar average over q consecutive samples)
    phi_iad = np.zeros((m, n), dtype=np.float64)
    for i in range(m):
        phi_iad[i, i * q : (i + 1) * q] = 1.0 / np.sqrt(q)

    # 3. True Random Demodulator: ±1 chipping then integrate-and-dump over q samples
    chip = rng.choice([-1.0, 1.0], size=n)
    phi_rd = phi_iad * chip[None, :]

    # 4. Random jittered subsampling (one random sample inside each stride-q bin)
    phi_jit = np.zeros((m, n), dtype=np.float64)
    for i in range(m):
        offset = int(rng.integers(0, q))
        phi_jit[i, i * q + offset] = np.sqrt(q)

    return {
        "decim_q3": phi_dec,
        "iad_q3": phi_iad,
        "rand_demod_q3": phi_rd,
        "jitter_q3": phi_jit,
    }


def _build_transform_suite(
    n: int,
    train_windows: np.ndarray,
    include_slow_learned: bool = True,
) -> list[Transform]:
    transforms: list[Transform] = []

    # Orthogonal DWTs spanning short to long filters
    for w in ["haar", "db2", "db4", "db8", "sym4", "sym8", "coif1", "coif3", "coif5", "coif9"]:
        transforms.append(make_dwt_transform(n, w))

    # Harmonic & sequency orthogonal bases
    transforms.append(make_dct_transform(n))
    transforms.append(make_dst_transform(n))
    transforms.append(make_rfft_real_transform(n))
    transforms.append(make_wht_transform(n))

    # Corpus-optimal Wavelet Packets (strictly non-oracle, fit on train)
    transforms.append(fit_corpus_wavelet_packet_transform(train_windows, wavelet="haar", max_level=5, cost="l1"))
    transforms.append(fit_corpus_wavelet_packet_transform(train_windows, wavelet="coif3", max_level=5, cost="l1"))

    # Biorthogonal wavelets
    transforms.append(make_biorthogonal_dwt_transform(n, "bior2.2"))
    transforms.append(make_biorthogonal_dwt_transform(n, "bior4.4"))

    # Redundant Parseval frames
    transforms.append(make_swt_frame(n, "haar", level=5))
    transforms.append(make_swt_frame(n, "coif3", level=5))
    transforms.append(make_dtcwt_frame(n, "sym4"))
    transforms.append(make_lapped_dct_gabor_frame(n, block_size=64))
    transforms.append(
        make_union_frame(make_dct_transform(n), make_dwt_transform(n, "haar"), name="union_dct_haar")
    )
    transforms.append(
        make_union_frame(make_dct_transform(n), make_dwt_transform(n, "coif3"), name="union_dct_coif3")
    )

    # Quaternion transforms (analytic, learned on S^3, and 4-phase frame)
    transforms.append(make_quaternion_mrot_transform(n, levels=6, lap=False, name="qmrot_nolap"))
    transforms.append(make_quaternion_mrot_transform(n, levels=6, lap=True, name="qmrot_lap"))
    if include_slow_learned:
        transforms.append(
            fit_learned_quaternion_mrot(train_windows[:120], levels=6, lap=True, steps=200, lr=0.05, seed=0)
        )
    transforms.append(make_quaternion_shift_frame(n, "coif3"))

    # Learned orthogonal/lapped Karhunen-Loève & overcomplete dictionary
    transforms.append(fit_block_kl_basis(train_windows, block_size=64, lapped=False))
    transforms.append(fit_block_kl_basis(train_windows, block_size=64, lapped=True))
    if include_slow_learned:
        transforms.append(
            fit_overcomplete_patch_dictionary(
                train_windows, block_size=64, n_atoms=128, alpha=0.5, max_iter=120, seed=0
            )
        )

    return transforms


def _tv_oracle_at_jumps(signal: np.ndarray, target_k: int) -> np.ndarray:
    """Binary search TV penalty λ to produce ~target_k changepoints for apples-to-apples comparison."""
    lo, hi = 0.0, float(np.std(signal) * 10.0)
    best = signal.copy()
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        cand = tv1d_denoise(signal, mid)
        jumps = int(np.sum(np.abs(np.diff(cand)) > 1e-4))
        best = cand
        if jumps > target_k:
            lo = mid
        else:
            hi = mid
    return best


def run_transform_survey(
    n: int = 1024,
    n_train: int = 200,
    n_val: int = 30,
    seed: int = 2026,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ds = CliveomeDataset()
    train_wins, _ = ds.extract_windows("train", window_size=n, n_windows=n_train, seed=seed)
    val_wins, _ = ds.extract_windows("val", window_size=n, n_windows=n_val, seed=seed + 1)

    transforms = _build_transform_suite(n=n, train_windows=train_wins, include_slow_learned=True)
    fracs = [0.05, 0.10, 0.15, 0.20, 0.30]

    comp_rows: list[dict[str, object]] = []
    for t in transforms:
        if t.synthesis is None:
            continue
        # Precompute training coefficient matrix if level_boundaries present (for sparsity-in-levels)
        level_bounds = t.metadata.get("level_boundaries")
        train_coeffs = None
        if level_bounds is not None and t.p == n:
            train_coeffs = np.stack([t.forward(w) for w in train_wins[:80]], axis=0)

        for frac in fracs:
            k = max(1, int(round(frac * n)))
            # 1. Plain k-sparsity (in coefficient domain; note for frames with p>n, top-k is k nonzeros total)
            errs_plain_c, errs_plain_r, l1_ratios = [], [], []
            for w in val_wins:
                c = t.forward(w)
                c_ac = t.forward(w - np.mean(w))
                l1_ratios.append(float(np.linalg.norm(c_ac, 1) / (np.sqrt(t.p) * max(np.linalg.norm(c_ac), 1e-12))))
                c_k = hard_threshold(c, k)
                z_hat = t.inverse(c_k)
                errs_plain_c.append(centered_rel_l2_error(w, z_hat))
                errs_plain_r.append(rel_l2_error(w, z_hat))

            comp_rows.append(
                {
                    "transform": t.name,
                    "family": t.metadata.get("family", "other"),
                    "redundancy": t.p / t.n,
                    "is_orthogonal": t.is_orthogonal,
                    "is_tight_frame": t.is_tight_frame,
                    "sparsity_model": "plain_k",
                    "k_frac": frac,
                    "k": k,
                    "centered_rel_l2": float(np.mean(errs_plain_c)),
                    "raw_rel_l2": float(np.mean(errs_plain_r)),
                    "ac_l1_over_sqrtp_l2": float(np.mean(l1_ratios)),
                }
            )

            # 2. Exact tree-k-sparsity for DWTs
            if t.metadata.get("supports_tree_sparsity"):
                rc = int(t.metadata["root_count"])
                ml = int(t.metadata["max_level"])
                errs_tc, errs_tr = [], []
                for w in val_wins:
                    c = t.forward(w)
                    c_tree = exact_tree_projection(c, k, rc, ml)
                    z_hat = t.inverse(c_tree)
                    errs_tc.append(centered_rel_l2_error(w, z_hat))
                    errs_tr.append(rel_l2_error(w, z_hat))
                comp_rows.append(
                    {
                        "transform": t.name,
                        "family": t.metadata.get("family", "other"),
                        "redundancy": 1.0,
                        "is_orthogonal": True,
                        "is_tight_frame": True,
                        "sparsity_model": "tree_k",
                        "k_frac": frac,
                        "k": k,
                        "centered_rel_l2": float(np.mean(errs_tc)),
                        "raw_rel_l2": float(np.mean(errs_tr)),
                        "ac_l1_over_sqrtp_l2": float(np.mean(l1_ratios)),
                    }
                )

            # 3. Sparsity-in-levels (Adcock model, learned strictly on train!)
            if train_coeffs is not None and level_bounds is not None:
                s_levels = estimate_level_sparsities(train_coeffs, level_bounds, total_k=k)
                errs_lc, errs_lr = [], []
                for w in val_wins:
                    c = t.forward(w)
                    c_lvl = level_sparse_projection(c, s_levels, level_bounds)
                    z_hat = t.inverse(c_lvl)
                    errs_lc.append(centered_rel_l2_error(w, z_hat))
                    errs_lr.append(rel_l2_error(w, z_hat))
                comp_rows.append(
                    {
                        "transform": t.name,
                        "family": t.metadata.get("family", "other"),
                        "redundancy": 1.0,
                        "is_orthogonal": t.is_orthogonal,
                        "is_tight_frame": t.is_tight_frame,
                        "sparsity_model": "levels_k",
                        "k_frac": frac,
                        "k": k,
                        "centered_rel_l2": float(np.mean(errs_lc)),
                        "raw_rel_l2": float(np.mean(errs_lr)),
                        "ac_l1_over_sqrtp_l2": float(np.mean(l1_ratios)),
                    }
                )

            # 4. Group sparsity for complex (g=2) and quaternion (g=4) transforms
            gsz = t.metadata.get("group_size")
            if gsz is not None:
                k_groups = max(1, k // int(gsz))
                errs_gc, errs_gr = [], []
                for w in val_wins:
                    c = t.forward(w)
                    c_grp = group_hard_threshold(c, k_groups=k_groups, group_size=int(gsz))
                    z_hat = t.inverse(c_grp)
                    errs_gc.append(centered_rel_l2_error(w, z_hat))
                    errs_gr.append(rel_l2_error(w, z_hat))
                comp_rows.append(
                    {
                        "transform": t.name,
                        "family": t.metadata.get("family", "other"),
                        "redundancy": t.p / t.n,
                        "is_orthogonal": t.is_orthogonal,
                        "is_tight_frame": t.is_tight_frame,
                        "sparsity_model": f"group{gsz}_k",
                        "k_frac": frac,
                        "k": k_groups * int(gsz),
                        "centered_rel_l2": float(np.mean(errs_gc)),
                        "raw_rel_l2": float(np.mean(errs_gr)),
                        "ac_l1_over_sqrtp_l2": float(np.mean(l1_ratios)),
                    }
                )

    # Also evaluate TV piecewise-constant approximation at matched jump counts k
    for frac in fracs:
        k = max(1, int(round(frac * n)))
        errs_tvc, errs_tvr = [], []
        for w in val_wins:
            z_hat = _tv_oracle_at_jumps(w, target_k=k)
            errs_tvc.append(centered_rel_l2_error(w, z_hat))
            errs_tvr.append(rel_l2_error(w, z_hat))
        comp_rows.append(
            {
                "transform": "tv_d1_piecewise",
                "family": "analysis_tv",
                "redundancy": 1.0,
                "is_orthogonal": False,
                "is_tight_frame": False,
                "sparsity_model": "tv_jumps_k",
                "k_frac": frac,
                "k": k,
                "centered_rel_l2": float(np.mean(errs_tvc)),
                "raw_rel_l2": float(np.mean(errs_tvr)),
                "ac_l1_over_sqrtp_l2": float("nan"),
            }
        )

    # 2. Exact coherence diagnostics at n_diag = 256 against analog encoders (q=3)
    n_diag = 256
    train_diag = train_wins[:, :n_diag]
    diag_transforms = _build_transform_suite(n=n_diag, train_windows=train_diag, include_slow_learned=True)
    probes = _analog_probe_matrices(n=n_diag, q=3, seed=seed)

    coh_rows: list[dict[str, object]] = []
    for t in diag_transforms:
        if t.synthesis is None:
            continue
        D = t.synthesis.materialize()  # (n_diag, p)
        for enc_name, phi in probes.items():
            A = phi @ D
            mu = column_mutual_coherence(A)
            nstats = column_norm_stats(A)
            coh_rows.append(
                {
                    "transform": t.name,
                    "family": t.metadata.get("family", "other"),
                    "encoder": enc_name,
                    "redundancy": t.p / t.n,
                    "mutual_coherence": mu,
                    "min_col_norm": nstats["min_col_norm"],
                    "zero_col_fraction": nstats["zero_col_fraction"],
                    "col_norm_ratio": nstats["condition_ratio"],
                }
            )

    comp_df = pd.DataFrame(comp_rows)
    coh_df = pd.DataFrame(coh_rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    comp_df.to_csv(RESULTS_DIR / "transform_compressibility_survey.csv", index=False)
    coh_df.to_csv(RESULTS_DIR / "transform_coherence_survey.csv", index=False)
    return comp_df, coh_df


if __name__ == "__main__":
    comp_df, coh_df = run_transform_survey()
    print("\n=== TOP 20 COMPRESSIBILITY AT k = 20% (n=1024, held-out cliveome val reads) ===")
    sub20 = comp_df[np.isclose(comp_df["k_frac"], 0.20)].sort_values("centered_rel_l2")
    print(
        sub20[
            ["transform", "sparsity_model", "redundancy", "centered_rel_l2", "raw_rel_l2", "ac_l1_over_sqrtp_l2"]
        ]
        .head(20)
        .to_string(index=False)
    )
    print("\n=== TOP 15 COMPRESSIBILITY AT k = 10% ===")
    sub10 = comp_df[np.isclose(comp_df["k_frac"], 0.10)].sort_values("centered_rel_l2")
    print(
        sub10[
            ["transform", "sparsity_model", "redundancy", "centered_rel_l2", "raw_rel_l2"]
        ]
        .head(15)
        .to_string(index=False)
    )
    print("\n=== COHERENCE SUMMARY BY TRANSFORM x ANALOG ENCODER (q=3, n=256) ===")
    piv = coh_df.pivot(index="transform", columns="encoder", values="mutual_coherence")
    piv_z = coh_df[coh_df["encoder"] == "decim_q3"].set_index("transform")["zero_col_fraction"]
    piv["decim_zero_cols"] = piv_z
    print(piv.sort_values("rand_demod_q3").to_string())
