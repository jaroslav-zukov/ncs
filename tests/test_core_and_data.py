"""Unit and mathematical property tests for core algebra, metrics, diagnostics, and data."""

from __future__ import annotations

import numpy as np
import pytest

from ncs.core import (
    babel_function,
    centered_rel_l2_error,
    column_mutual_coherence,
    evaluate_reconstruction,
    from_matrix,
    identity_operator,
    rel_l2_error,
    welch_lower_bound,
)
from ncs.data import (
    CliveomeDataset,
    cola_hann_window,
    reconstruct_full_read_blocks,
    reconstruct_full_read_ola,
    reconstruct_stream_ola,
)


def test_linear_operator_adjoint_compose_and_lsqr() -> None:
    rng = np.random.default_rng(0)
    A = rng.standard_normal((24, 40))
    B = rng.standard_normal((40, 32))
    op_a = from_matrix(A, name="A")
    op_b = from_matrix(B, name="B")
    op_ab = op_a @ op_b

    assert op_a.check_adjoint() < 1e-12
    assert op_ab.check_adjoint() < 1e-12
    np.testing.assert_allclose(op_ab.materialize(), A @ B, atol=1e-11)

    # Exact recovery on known sparse support via matrix-free LSQR
    support = np.array([1, 5, 11, 20, 29])
    x_true = np.zeros(32)
    x_true[support] = rng.standard_normal(len(support))
    y = op_ab.matvec(x_true)
    x_ls = op_ab.solve_ls_on_support(y, support, damp=0.0)
    np.testing.assert_allclose(x_ls, x_true, atol=1e-7)


def test_metrics_raw_vs_centered() -> None:
    rng = np.random.default_rng(1)
    z = 100.0 + 10.0 * rng.standard_normal(512)
    # Constant-mean prediction has small raw rel_l2 (~0.1) but centered_rel_l2 == 1.0!
    z_mean = np.full_like(z, np.mean(z))
    assert rel_l2_error(z, z_mean) < 0.15
    assert np.isclose(centered_rel_l2_error(z, z_mean), 1.0, atol=1e-12)
    m = evaluate_reconstruction(z, z, m=128)
    assert m.rel_l2 == 0.0
    assert m.centered_rel_l2 == 0.0
    assert m.pearson_r == pytest.approx(1.0)


def test_coherence_and_welch_bound() -> None:
    rng = np.random.default_rng(2)
    A = rng.standard_normal((32, 64))
    mu = column_mutual_coherence(A)
    wb = welch_lower_bound(32, 64)
    assert mu >= wb - 1e-12
    assert babel_function(A, 1) == pytest.approx(mu, rel=1e-12)
    assert babel_function(A, 3) >= mu

    # Blind-spot column triggers coherence == 1.0
    A_blind = A.copy()
    A_blind[:, 0] = 0.0
    assert column_mutual_coherence(A_blind) == 1.0


@pytest.mark.parametrize("length", [100, 512, 1001, 4097])
def test_windowing_exact_identity(length: int) -> None:
    rng = np.random.default_rng(length)
    sig = 90.0 + 20.0 * rng.standard_normal(length)

    w = cola_hann_window(256)
    np.testing.assert_allclose(w[:128] + w[128:], np.ones(128), atol=1e-15)

    res_blk = reconstruct_full_read_blocks(sig, window_size=256, block_fn=lambda x: (x, 85))
    np.testing.assert_allclose(res_blk.reconstructed, sig, atol=1e-14)

    res_ola = reconstruct_full_read_ola(
        sig, window_size=256, window_fn=lambda x: x, total_measurements=length // 3
    )
    np.testing.assert_allclose(res_ola.reconstructed, sig, atol=1e-14)

    # Streaming OLA with q=4 (256//2 = 128 divisible by 4) using linear interpolation identity check
    res_stream = reconstruct_stream_ola(
        sig,
        window_size=256,
        decimation_factor=4,
        encode_stream_fn=lambda x: x[::4],
        reconstruct_window_from_y=lambda y: np.interp(
            np.arange(256), np.arange(0, 256, 4), y
        ),
    )
    assert res_stream.reconstructed.shape == sig.shape
    assert res_stream.effective_rate == pytest.approx(np.ceil(length / 4) / length)
    # Exact at sampled indices
    np.testing.assert_allclose(res_stream.reconstructed[::4], sig[::4], atol=1e-10)


def test_cliveome_dataset_streaming_and_disjoint_splits() -> None:
    ds = CliveomeDataset()
    train_ids = set(ds.read_ids("train"))
    val_ids = set(ds.read_ids("val"))
    test_ids = set(ds.read_ids("test"))
    assert len(train_ids) + len(val_ids) + len(test_ids) == 4000
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    windows, meta = ds.extract_windows("test", window_size=1024, n_windows=4, seed=7)
    assert windows.shape == (4, 1024)
    assert len(meta) == 4
    assert all(m["read_id"] in test_ids for m in meta)
    assert identity_operator(1024).check_adjoint() < 1e-14
