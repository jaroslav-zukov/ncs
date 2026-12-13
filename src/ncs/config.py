"""Project-wide paths and default experiment constants for NCS v2."""

from __future__ import annotations

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
CLIVEOME_POD5_PATH = RAW_DATA_DIR / "cliveome.pod5"
CLIVEOME_INDEX_PATH = PROCESSED_DATA_DIR / "cliveome_index.parquet"

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"
FORMAL_DIR = PROJECT_ROOT / "formal"
