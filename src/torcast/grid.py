"""Static grid, terrain, water, NLCD land-cover, and frozen 1950-2021 climatology helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_grid(data_dir: str | Path | None = None) -> pd.DataFrame:
    """Load the frozen 263-cell (40 km x 40 km, EPSG:5070) MS/AL/TN grid."""
    base = Path(data_dir) if data_dir is not None else default_repo_root() / "data" / "static"
    return pd.read_parquet(base / "grid_cells.parquet")


def load_static_tables(data_dir: str | Path | None = None) -> dict[str, Any]:
    """Load all compact static reference tables needed for inference or live feature assembly."""
    base = Path(data_dir) if data_dir is not None else default_repo_root() / "data" / "static"
    return {
        "grid_cells": pd.read_parquet(base / "grid_cells.parquet"),
        "stations_metadata": pd.read_parquet(base / "stations_metadata.parquet"),
        "block_c_nlcd": pd.read_parquet(base / "block_c_nlcd_water.parquet"),
        "block_b_priors_2021": pd.read_parquet(base / "block_b_priors_2021.parquet"),
        "idw_weights": dict(np.load(base / "idw_weights.npz", allow_pickle=True)),
        "hrrr_grid_lookup": dict(np.load(base / "hrrr_grid_lookup.npz", allow_pickle=True)),
        "block_b_doy_2021": dict(np.load(base / "block_b_doy_2021.npz", allow_pickle=True)),
    }
