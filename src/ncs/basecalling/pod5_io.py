"""Lossless-metadata POD5 writer for basecalling reconstructed nanopore squiggles."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
import pod5


def picoamps_to_adc_int16(
    signal_pa: np.ndarray,
    calibration: pod5.Calibration,
) -> np.ndarray:
    """Convert calibrated picoamp signal back to raw int16 ADC counts.

    Exact inverse of POD5's calibration formula ``signal_pa = (adc + offset) * scale``.
    Verified bit-exact (max diff = 0) on unmodified cliveome.pod5 reads.
    """
    arr = np.asarray(signal_pa, dtype=np.float64)
    adc_float = arr / float(calibration.scale) - float(calibration.offset)
    adc_rounded = np.rint(adc_float)
    adc_clipped = np.clip(adc_rounded, -32768, 32767)
    return adc_clipped.astype(np.int16)


def write_raw_subset_pod5(
    source_pod5_path: str | Path,
    output_pod5_path: str | Path,
    read_ids: Iterable[str],
) -> int:
    """Copy an unmodified subset of reads from ``source_pod5_path`` into ``output_pod5_path``."""
    target_ids = list(dict.fromkeys(str(rid) for rid in read_ids))
    out_path = Path(output_pod5_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()

    written = 0
    with pod5.Reader(source_pod5_path) as reader, pod5.Writer(out_path) as writer:
        for record in reader.reads(selection=target_ids, missing_ok=False):
            writer.add_read(record.to_read())
            written += 1
    return written


def write_reconstructed_pod5(
    source_pod5_path: str | Path,
    output_pod5_path: str | Path,
    reconstructed_signals: Mapping[str, np.ndarray],
) -> int:
    """Write reconstructed picoamp signals to a valid POD5 file preserving original read metadata.

    Parameters
    ----------
    source_pod5_path:
        Original raw ``.pod5`` file supplying ``calibration``, ``run_info``, ``pore``,
        ``end_reason``, ``tracked_scaling``, and ``predicted_scaling`` for each read.
    output_pod5_path:
        Destination ``.pod5`` path (overwritten if present).
    reconstructed_signals:
        Mapping ``read_id -> signal_pa`` (1-D array in picoamps, same length as original read).

    Returns
    -------
    int
        Number of reads written.
    """
    target_ids = list(reconstructed_signals.keys())
    out_path = Path(output_pod5_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()

    written = 0
    with pod5.Reader(source_pod5_path) as reader, pod5.Writer(out_path) as writer:
        for record in reader.reads(selection=target_ids, missing_ok=False):
            rid = str(record.read_id)
            sig_pa = np.asarray(reconstructed_signals[rid], dtype=np.float64)
            read = record.to_read()
            read.signal = picoamps_to_adc_int16(sig_pa, record.calibration)
            writer.add_read(read)
            written += 1
    return written
