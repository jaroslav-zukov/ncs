"""Evaluation metrics for Nanopore Compressive Sensing reconstructions.

Because real Oxford Nanopore squiggles have a large constant DC baseline
(~92 pA mean vs ~23 pA standard deviation), >94% of raw signal energy sits in
the mean. We therefore always report BOTH:
  - ``rel_l2``: raw relative ℓ₂ error ``||z_hat - z||_2 / ||z||_2``
  - ``centered_rel_l2``: AC-normalized error ``||z_hat - z||_2 / ||z - mean(z)||_2``
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


def rel_l2_error(z_true: np.ndarray, z_hat: np.ndarray) -> float:
    """Raw relative ℓ₂ error ``||z_hat - z_true||_2 / ||z_true||_2``."""
    zt = np.asarray(z_true, dtype=float)
    zh = np.asarray(z_hat, dtype=float)
    denom = float(np.linalg.norm(zt))
    if denom == 0.0:
        return float(np.linalg.norm(zh))
    return float(np.linalg.norm(zh - zt) / denom)


def centered_rel_l2_error(z_true: np.ndarray, z_hat: np.ndarray) -> float:
    """Centered relative ℓ₂ error ``||z_hat - z_true||_2 / ||z_true - mean(z_true)||_2``.

    Penalizes both AC distortion AND DC bias relative to the signal's informative
    AC variation.
    """
    zt = np.asarray(z_true, dtype=float)
    zh = np.asarray(z_hat, dtype=float)
    ac_norm = float(np.linalg.norm(zt - np.mean(zt)))
    if ac_norm == 0.0:
        return float(np.linalg.norm(zh - zt))
    return float(np.linalg.norm(zh - zt) / ac_norm)


def ac_rel_l2_error(z_true: np.ndarray, z_hat: np.ndarray) -> float:
    """Mean-invariant relative ℓ₂ error after centering both signals."""
    zt = np.asarray(z_true, dtype=float)
    zh = np.asarray(z_hat, dtype=float)
    zt_c = zt - np.mean(zt)
    zh_c = zh - np.mean(zh)
    denom = float(np.linalg.norm(zt_c))
    if denom == 0.0:
        return float(np.linalg.norm(zh_c))
    return float(np.linalg.norm(zh_c - zt_c) / denom)


def snr_db(z_true: np.ndarray, z_hat: np.ndarray, centered: bool = False) -> float:
    """Signal-to-noise ratio in dB: ``-20 * log10(rel_l2)``."""
    err = centered_rel_l2_error(z_true, z_hat) if centered else rel_l2_error(z_true, z_hat)
    if err <= 1e-15:
        return 300.0
    return float(-20.0 * np.log10(err))


def pearson_corr(z_true: np.ndarray, z_hat: np.ndarray) -> float:
    """Pearson correlation coefficient between true and reconstructed signals."""
    zt = np.asarray(z_true, dtype=float)
    zh = np.asarray(z_hat, dtype=float)
    zt_c = zt - np.mean(zt)
    zh_c = zh - np.mean(zh)
    denom = float(np.linalg.norm(zt_c) * np.linalg.norm(zh_c))
    if denom <= 1e-15:
        return 0.0
    return float(np.dot(zt_c, zh_c) / denom)


@dataclass(frozen=True)
class ReconstructionMetrics:
    """Structured summary of a single reconstruction run."""

    n: int
    m: int
    rate: float
    rel_l2: float
    centered_rel_l2: float
    ac_rel_l2: float
    snr_db: float
    centered_snr_db: float
    mse: float
    mae: float
    max_abs_err: float
    pearson_r: float
    runtime_s: float = 0.0
    oracle_centered_rel_l2: float | None = None
    oracle_ratio: float | None = None

    def to_dict(self) -> dict[str, float | int | None]:
        return asdict(self)


def evaluate_reconstruction(
    z_true: np.ndarray,
    z_hat: np.ndarray,
    m: int,
    runtime_s: float = 0.0,
    oracle_centered_rel_l2: float | None = None,
) -> ReconstructionMetrics:
    """Compute the full suite of reconstruction accuracy metrics."""
    zt = np.asarray(z_true, dtype=float)
    zh = np.asarray(z_hat, dtype=float)
    diff = zh - zt
    n = int(zt.size)
    rl2 = rel_l2_error(zt, zh)
    crl2 = centered_rel_l2_error(zt, zh)
    acrl2 = ac_rel_l2_error(zt, zh)
    ratio = (
        float(crl2 / oracle_centered_rel_l2)
        if oracle_centered_rel_l2 is not None and oracle_centered_rel_l2 > 1e-15
        else None
    )
    return ReconstructionMetrics(
        n=n,
        m=int(m),
        rate=float(m / n),
        rel_l2=rl2,
        centered_rel_l2=crl2,
        ac_rel_l2=acrl2,
        snr_db=snr_db(zt, zh, centered=False),
        centered_snr_db=snr_db(zt, zh, centered=True),
        mse=float(np.mean(diff**2)),
        mae=float(np.mean(np.abs(diff))),
        max_abs_err=float(np.max(np.abs(diff))),
        pearson_r=pearson_corr(zt, zh),
        runtime_s=float(runtime_s),
        oracle_centered_rel_l2=oracle_centered_rel_l2,
        oracle_ratio=ratio,
    )
