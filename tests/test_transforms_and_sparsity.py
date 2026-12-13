"""Mathematical property tests for all transforms, frames, quaternion maps, and sparsity operators."""

from __future__ import annotations

import numpy as np
import pytest

from ncs.sparsity import (
    exact_tree_projection,
    group_hard_threshold,
    hard_threshold,
    tv1d_denoise,
)
from ncs.transforms import (
    cayley_klein_so4,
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
    make_step_dictionary,
    make_swt_frame,
    make_tv_analysis_operator,
    make_union_frame,
    make_wht_transform,
)


@pytest.mark.parametrize("wavelet", ["haar", "db4", "sym4", "coif3", "coif9"])
def test_orthogonal_dwt_properties(wavelet: str) -> None:
    t = make_dwt_transform(256, wavelet)
    stats = t.check_properties()
    assert stats["pr_rel_err"] < 1e-11
    assert stats["energy_ratio"] == pytest.approx(1.0, abs=1e-11)


def test_harmonic_and_wht_properties() -> None:
    n = 128
    for t in [
        make_dct_transform(n),
        make_dst_transform(n),
        make_rfft_real_transform(n),
        make_wht_transform(n),
    ]:
        stats = t.check_properties()
        assert stats["pr_rel_err"] < 1e-11
        assert stats["energy_ratio"] == pytest.approx(1.0, abs=1e-11)

    # Verify exact sequency ordering of WHT: row k has exactly k sign changes!
    wht = make_wht_transform(64)
    H = wht.analysis.materialize()
    sign_changes = np.sum(np.sign(H[:, 1:]) != np.sign(H[:, :-1]), axis=1)
    np.testing.assert_array_equal(sign_changes, np.arange(64))


def test_frames_biorthogonal_and_tv_properties() -> None:
    n = 128
    transforms = [
        make_biorthogonal_dwt_transform(n, "bior2.2"),
        make_biorthogonal_dwt_transform(n, "bior4.4"),
        make_swt_frame(n, "haar", level=4),
        make_swt_frame(n, "db4", level=4),
        make_dtcwt_frame(n, "sym4"),
        make_lapped_dct_gabor_frame(n, block_size=32),
        make_union_frame(make_dct_transform(n), make_dwt_transform(n, "haar")),
        make_step_dictionary(n),
        make_tv_analysis_operator(n, order=1),
        make_tv_analysis_operator(n, order=2),
    ]
    for t in transforms:
        t.check_properties(tol=1e-7)


def test_quaternion_so4_mrot_and_frame_properties() -> None:
    rng = np.random.default_rng(123)
    for _ in range(10):
        u = rng.standard_normal(4)
        v = rng.standard_normal(4)
        M = cayley_klein_so4(u, v)
        np.testing.assert_allclose(M.T @ M, np.eye(4), atol=1e-13)
        assert np.linalg.det(M) == pytest.approx(1.0, abs=1e-12)

    for lap in (False, True):
        t = make_quaternion_mrot_transform(128, levels=4, lap=lap)
        stats = t.check_properties()
        assert stats["pr_rel_err"] < 1e-12
        assert stats["energy_ratio"] == pytest.approx(1.0, abs=1e-12)

    # Learned quaternion MROT must remain strictly orthogonal!
    fake_train = np.cumsum(rng.standard_normal((16, 128)), axis=1)
    t_learned = fit_learned_quaternion_mrot(fake_train, levels=4, steps=30, seed=0)
    stats_l = t_learned.check_properties()
    assert stats_l["pr_rel_err"] < 1e-12
    assert stats_l["energy_ratio"] == pytest.approx(1.0, abs=1e-12)

    # 4-phase Quaternion Wavelet Tight Frame
    qf = make_quaternion_shift_frame(128, "coif3")
    stats_qf = qf.check_properties()
    assert stats_qf["pr_rel_err"] < 1e-11
    assert stats_qf["energy_ratio"] == pytest.approx(1.0, abs=1e-11)


def test_corpus_wp_and_learned_dictionaries() -> None:
    rng = np.random.default_rng(7)
    train_data = 90.0 + np.cumsum(rng.standard_normal((24, 128)), axis=1)

    wp = fit_corpus_wavelet_packet_transform(train_data, wavelet="coif3", max_level=4)
    wp.check_properties()

    kl = fit_block_kl_basis(train_data, block_size=32, lapped=False)
    kl.check_properties()

    kl_lap = fit_block_kl_basis(train_data, block_size=32, lapped=True)
    kl_lap.check_properties()

    dl = fit_overcomplete_patch_dictionary(train_data, block_size=32, n_atoms=48, max_iter=30, seed=0)
    dl.check_properties(tol=1e-7)


def test_sparsity_projections_and_tv_kkt() -> None:
    rng = np.random.default_rng(99)
    # Hard & group thresholding
    x = rng.standard_normal(64)
    ht = hard_threshold(x, 10)
    assert np.count_nonzero(ht) == 10
    gt = group_hard_threshold(x, 4, group_size=4)
    assert np.count_nonzero(gt) == 16

    # Exact tree projection matches connected-subtree constraint
    t = make_dwt_transform(128, "haar")
    c = t.forward(rng.standard_normal(128))
    proj = exact_tree_projection(c, 25, t.metadata["root_count"], t.metadata["max_level"])
    assert np.count_nonzero(proj) == 25

    # Condat TV exact KKT check
    for _ in range(30):
        y = rng.standard_normal(100) * 15.0 + 90.0
        lam = float(rng.uniform(0.5, 25.0))
        sol = tv1d_denoise(y, lam)
        assert abs(np.sum(y - sol)) < 1e-10
        dual = np.cumsum(y - sol)[:-1]
        assert np.max(np.abs(dual)) <= lam + 1e-10
