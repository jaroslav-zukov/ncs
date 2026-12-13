"""Streaming Oxford Nanopore POD5 dataset loader with leak-free splits."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pod5

from ncs.config import CLIVEOME_INDEX_PATH, CLIVEOME_POD5_PATH


def build_cliveome_index(
    pod5_path: Path = CLIVEOME_POD5_PATH,
    index_path: Path = CLIVEOME_INDEX_PATH,
    seed: int = 2026,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    overwrite: bool = False,
) -> pd.DataFrame:
    """Scan ``cliveome.pod5`` metadata once and assign deterministic read splits.

    Splitting happens strictly at the *read* level (never sharing windows from the
    same read across train/val/test) to prevent data leakage during dictionary
    learning, joint sensing optimization, and neural autoencoder training.
    """
    if index_path.exists() and not overwrite:
        return pd.read_parquet(index_path)

    if not pod5_path.exists():
        raise FileNotFoundError(f"POD5 dataset not found at {pod5_path}")

    records: list[dict[str, object]] = []
    with pod5.Reader(pod5_path) as reader:
        for read in reader.reads():
            records.append(
                {
                    "read_id": str(read.read_id),
                    "sample_count": int(read.sample_count),
                    "sample_rate": int(read.run_info.sample_rate),
                }
            )

    df = pd.DataFrame(records)
    # Sort by read_id before deterministic shuffle for platform independence
    df = df.sort_values("read_id").reset_index(drop=True)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(df))
    n_train = int(round(train_frac * len(df)))
    n_val = int(round(val_frac * len(df)))

    splits = np.empty(len(df), dtype=object)
    splits[perm[:n_train]] = "train"
    splits[perm[n_train : n_train + n_val]] = "val"
    splits[perm[n_train + n_val :]] = "test"
    df["split"] = splits

    index_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(index_path, index=False)
    return df


class CliveomeDataset:
    """Streaming interface to Oxford Nanopore squiggles in ``cliveome.pod5``."""

    def __init__(
        self,
        pod5_path: Path = CLIVEOME_POD5_PATH,
        index_path: Path = CLIVEOME_INDEX_PATH,
    ) -> None:
        self.pod5_path = Path(pod5_path)
        self.index_path = Path(index_path)
        self.index = build_cliveome_index(self.pod5_path, self.index_path)

    def read_ids(self, split: str | None = None, min_length: int = 0) -> list[str]:
        df = self.index
        if split is not None:
            df = df[df["split"] == split]
        if min_length > 0:
            df = df[df["sample_count"] >= min_length]
        return df["read_id"].tolist()

    def load_reads(
        self,
        read_ids: list[str],
        calibrated: bool = True,
    ) -> dict[str, np.ndarray]:
        """Load selected reads as float64 1-D arrays (calibrated pA by default)."""
        out: dict[str, np.ndarray] = {}
        if not read_ids:
            return out
        with pod5.Reader(self.pod5_path) as reader:
            for read in reader.reads(selection=read_ids):
                arr = read.signal_pa if calibrated else read.signal
                out[str(read.read_id)] = np.asarray(arr, dtype=np.float64)
        return out

    def iter_reads(
        self,
        split: str = "test",
        limit: int | None = None,
        min_length: int = 0,
        max_length: int | None = None,
        calibrated: bool = True,
        seed: int = 0,
    ) -> Iterator[tuple[str, np.ndarray]]:
        """Yield ``(read_id, signal)`` pairs from the requested split."""
        df = self.index[self.index["split"] == split]
        if min_length > 0:
            df = df[df["sample_count"] >= min_length]
        if max_length is not None:
            df = df[df["sample_count"] <= max_length]
        ids = df["read_id"].tolist()
        if not ids:
            return
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(ids))
        chosen = [ids[i] for i in (order[:limit] if limit is not None else order)]
        loaded = self.load_reads(chosen, calibrated=calibrated)
        for rid in chosen:
            if rid in loaded:
                yield rid, loaded[rid]

    def extract_windows(
        self,
        split: str,
        window_size: int,
        n_windows: int,
        seed: int = 0,
        calibrated: bool = True,
        trim_edges: int = 512,
        windows_per_read: int = 1,
    ) -> tuple[np.ndarray, list[dict[str, object]]]:
        """Sample ``n_windows`` real nanopore windows of shape ``(n_windows, window_size)``.

        Draws distinct reads from ``split`` so each benchmark or training batch
        spans diverse sequencing reads while skipping adapter edges.
        """
        min_len = window_size + 2 * trim_edges
        n_reads_needed = int(np.ceil(n_windows / max(windows_per_read, 1)))
        rng = np.random.default_rng(seed)

        windows: list[np.ndarray] = []
        meta: list[dict[str, object]] = []
        for rid, sig in self.iter_reads(
            split=split,
            limit=n_reads_needed,
            min_length=min_len,
            calibrated=calibrated,
            seed=seed,
        ):
            usable_end = len(sig) - trim_edges - window_size
            if usable_end <= trim_edges:
                continue
            for _ in range(windows_per_read):
                if len(windows) >= n_windows:
                    break
                start = int(rng.integers(trim_edges, usable_end))
                windows.append(sig[start : start + window_size].copy())
                meta.append({"read_id": rid, "start": start, "length": window_size})
            if len(windows) >= n_windows:
                break

        if len(windows) < n_windows:
            raise ValueError(
                f"Only extracted {len(windows)} windows (requested {n_windows}) from split='{split}'"
            )
        return np.stack(windows, axis=0), meta
