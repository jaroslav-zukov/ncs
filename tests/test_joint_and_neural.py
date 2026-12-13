"""Unit tests for jointly trained sensing matrices and lightweight neural models."""

from __future__ import annotations

import numpy as np

from ncs.encoders import (
    fit_analog_frontend_cnn_decoder,
    fit_conv1d_autoencoder,
    fit_joint_block_sensing_and_basis,
    fit_learned_analog_fir,
    make_integrate_and_dump,
)


def _synthetic_piecewise_corpus(n_samples: int, n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.empty((n_samples, n), dtype=np.float64)
    for i in range(n_samples):
        sig = np.zeros(n, dtype=np.float64)
        pos = 0
        while pos < n:
            dwell = int(rng.integers(8, 24))
            lvl = float(rng.normal(92.0, 22.0))
            sig[pos : min(pos + dwell, n)] = lvl
            pos += dwell
        out[i] = sig + rng.normal(0.0, 2.0, size=n)
    return out


def test_learned_analog_fir_adjoint_and_training() -> None:
    tr = _synthetic_piecewise_corpus(32, 128, seed=0)
    res = fit_learned_analog_fir(tr, n=128, m=42, taps=9, steps=40, seed=0)
    assert res.encoder.op.check_adjoint() < 1e-9
    assert res.train_loss_history[-1] < res.train_loss_history[0]
    assert res.decode_fn is not None
    z_hat = res.decode_fn(res.encoder.encode(tr[0]))
    assert z_hat.shape == (128,)


def test_joint_block_sensing_continuous_and_binary() -> None:
    tr = _synthetic_piecewise_corpus(24, 128, seed=1)
    for binary in (False, True):
        res = fit_joint_block_sensing_and_basis(
            tr, block_size=32, m_block=11, n_atoms=32, binary_phi=binary, n_unroll=4, steps=40, seed=0
        )
        assert res.encoder.op.check_adjoint() < 1e-9
        assert res.transform is not None
        res.transform.check_properties(tol=1e-6)
        assert res.decode_fn is not None
        z_hat = res.decode_fn(res.encoder.encode(tr[0]))
        assert z_hat.shape == (128,)
        if binary:
            phi_b = res.encoder.metadata["phi_block"]
            unique_abs = np.unique(np.round(np.abs(phi_b), 6))
            assert len(unique_abs) == 1


def test_neural_frontend_cnn_and_autoencoder() -> None:
    tr = _synthetic_piecewise_corpus(32, 128, seed=2)
    va = _synthetic_piecewise_corpus(8, 128, seed=3)

    enc = make_integrate_and_dump(128, m=42)
    cnn = fit_analog_frontend_cnn_decoder(enc, tr, va, channels=16, epochs=4, batch_size=16, seed=0)
    assert cnn.reconstruct(va[0]).shape == (128,)
    assert cnn.train_losses[-1] <= cnn.train_losses[0] * 1.1

    ae = fit_conv1d_autoencoder(tr, va, m=42, channels=16, epochs=4, batch_size=16, seed=0)
    assert ae.reconstruct(va[0]).shape == (128,)
    assert ae.rate == 42 / 128
