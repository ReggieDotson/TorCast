"""Build 2015-2025 multi-horizon tornado labels and convective non-tornado storm-day indicators."""
from __future__ import annotations
import os

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

BASE = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1"
DATA_DIR = BASE / "data"
SPC_DIR = DATA_DIR / "spc_reports"

START_UTC = pd.Timestamp("2015-01-01 00:00:00", tz="UTC")
END_UTC = pd.Timestamp("2025-12-31 23:00:00", tz="UTC")
HOURS = pd.date_range(START_UTC, END_UTC, freq="1h")
N_HOURS = len(HOURS)

TARGET_STATES = ["MS", "AL", "TN"]


def load_spc_events(df: pd.DataFrame, kind: str, grid_5070: gpd.GeoDataFrame) -> pd.DataFrame:
    df = df.copy()
    # Confirm tz handling: SPC tz=3 is fixed CST (UTC-6); tz=9 is GMT/UTC; handle both safely
    ts_local = pd.to_datetime(df["date"].astype(str) + " " + df["time"].astype(str), errors="coerce")
    tz_num = pd.to_numeric(df["tz"], errors="coerce").fillna(3)
    offset_h = np.where(tz_num == 3, 6, np.where(tz_num == 9, 0, np.where(tz_num == 4, 7, np.where(tz_num == 2, 5, 6))))
    df["ts_utc"] = (ts_local + pd.to_timedelta(offset_h, unit="h")).dt.tz_localize("UTC")
    df = df[df["ts_utc"].notna() & (df["ts_utc"] >= START_UTC) & (df["ts_utc"] <= END_UTC + pd.Timedelta(hours=1))]
    df = df[(df["slat"] != 0) & (df["slon"] != 0) & df["slat"].notna() & df["slon"].notna()].copy()

    # Spatial join points to grid cells in EPSG:5070
    pts = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df["slon"], df["slat"]),
        crs="EPSG:4326",
    ).to_crs("EPSG:5070")
    joined = gpd.sjoin(pts, grid_5070[["cell_id", "cell_idx", "geometry"]], how="inner", predicate="within")
    joined = joined.drop(columns=["index_right", "geometry"], errors="ignore")
    # Also ensure deduplication if point falls exactly on a shared cell boundary
    joined = joined.drop_duplicates(subset=["om", "ts_utc", "slat", "slon"]).copy()
    joined["kind"] = kind
    # Floor to UTC hour? Wait: exact horizon definition:
    # For forecast issued at integer hour t, window (t+1h, t+2h] contains events with t+1h < ts_utc <= t+2h.
    # Let hour_ceil = ceil(ts_utc to 1h): an event at 00:57 belongs to (00:00, 01:00], so hour_bin = 01:00.
    # Wait: an event at exactly 01:00:00 also belongs to (00:00, 01:00], so hour_ceil works for both!
    # Check: ts in (t+1h, t+2h]  <=>  ceil(ts) == t+2h!
    # Double check: 00:57 -> ceil = 01:00. t=23:00 -> t+1h=00:00, t+2h=01:00 -> 00:57 in (00:00, 01:00] TRUE!
    # Double check: 02:12 -> ceil = 03:00. t=23:00 -> t+2h=01:00, t+6h=05:00 -> 02:12 in (01:00, 05:00] TRUE! (ceil in {02,03,04,05})
    joined["ts_ceil_utc"] = joined["ts_utc"].dt.ceil("1h")
    joined["hour_idx_ceil"] = ((joined["ts_ceil_utc"] - START_UTC).dt.total_seconds() // 3600).astype(np.int64)
    joined["ts_floor_utc"] = joined["ts_utc"].dt.floor("1h")
    joined["hour_idx_floor"] = ((joined["ts_floor_utc"] - START_UTC).dt.total_seconds() // 3600).astype(np.int64)
    # Convective day (12Z to 12Z)
    joined["storm_day_12z"] = (joined["ts_utc"] - pd.Timedelta(hours=12)).dt.floor("1D").dt.tz_localize(None)
    return joined


def main():
    grid_ll = gpd.read_file(DATA_DIR / "grid_cells.geojson")
    grid_5070 = grid_ll.to_crs("EPSG:5070").sort_values("cell_id").reset_index(drop=True)
    grid_5070["cell_idx"] = np.arange(len(grid_5070), dtype=np.int32)
    cell_ids = grid_5070["cell_id"].to_numpy()
    n_cells = len(cell_ids)

    # 1. Tornadoes
    torn_raw = pd.read_csv(os.environ.get("TORCAST_WORKSPACE", ".") + "/1950-2025_actual_tornadoes.csv", low_memory=False)
    torn_raw = torn_raw[(torn_raw["yr"] >= 2015) & (torn_raw["yr"] <= 2025)].copy()
    torn_raw["mag_clean"] = pd.to_numeric(torn_raw["mag"], errors="coerce").fillna(-9)
    # Note: spatial join to the 263-cell grid naturally captures border tornadoes inside overlapping cells too!
    torn_grid = load_spc_events(torn_raw, "tornado", grid_5070)
    for col in ("om", "edat", "etime", "mt", "date", "time", "st", "kind", "cell_id"):
        if col in torn_grid.columns:
            torn_grid[col] = torn_grid[col].astype("string")
    torn_grid.to_parquet(DATA_DIR / "tornado_events_2015_2025.parquet", index=False)

    # 2. Hail and Wind (2015-2025) -- note: 2015 CSVs lack header rows
    HAIL_COLS_28 = ["om","yr","mo","dy","date","time","tz","st","stf","stn","mag","inj","fat","loss","closs","slat","slon","elat","elon","len","wid","ns","sn","sg","f1","f2","f3","f4"]
    WIND_COLS_29 = HAIL_COLS_28 + ["mt"]
    def _read_spc(path: Path, default_cols: list[str]) -> pd.DataFrame:
        first = path.open("r", encoding="utf-8", errors="ignore").readline().strip()
        if first.startswith("om,"):
            return pd.read_csv(path, low_memory=False)
        return pd.read_csv(path, header=None, names=default_cols, low_memory=False)
    hw_frames = []
    for y in range(2015, 2026):
        h = _read_spc(SPC_DIR / f"{y}_hail.csv", HAIL_COLS_28)
        h_ev = load_spc_events(h, "hail", grid_5070)
        w = _read_spc(SPC_DIR / f"{y}_wind.csv", WIND_COLS_29)
        w_ev = load_spc_events(w, "wind", grid_5070)
        hw_frames.extend([h_ev, w_ev])
    hw_grid = pd.concat(hw_frames, ignore_index=True)
    for col in ("om", "edat", "etime", "mt", "date", "time", "st", "kind", "cell_id"):
        if col in hw_grid.columns:
            hw_grid[col] = hw_grid[col].astype("string")
    hw_grid.to_parquet(DATA_DIR / "hail_wind_events_2015_2025.parquet", index=False)

    # 3. Build dense matrices (N_HOURS x n_cells)
    # torn_ceil[h, c] = 1 iff tornado started in (HOURS[h-1], HOURS[h]]
    torn_ceil = np.zeros((N_HOURS, n_cells), dtype=np.uint8)
    torn_ef_max = np.full((N_HOURS, n_cells), -1, dtype=np.int8)
    for r in torn_grid.itertuples():
        hi = int(r.hour_idx_ceil)
        ci = int(r.cell_idx)
        if 0 <= hi < N_HOURS:
            torn_ceil[hi, ci] = 1
            m = int(r.mag_clean) if r.mag_clean >= 0 else 0
            if m > torn_ef_max[hi, ci]:
                torn_ef_max[hi, ci] = m

    # Hail/wind counts at hour bin (ceil, for past/current storm context if needed — NOT leaked into future)
    hw_ceil = np.zeros((N_HOURS, n_cells), dtype=np.uint8)
    for r in hw_grid.itertuples():
        hi = int(r.hour_idx_ceil)
        ci = int(r.cell_idx)
        if 0 <= hi < N_HOURS:
            hw_ceil[hi, ci] = 1

    # Multi-horizon binary targets for issue time t (index i):
    # y_1_2h[i, c] = any tornado in (t+1h, t+2h] => torn_ceil[i+2, c]
    # y_2_6h[i, c] = any tornado in (t+2h, t+6h] => max(torn_ceil[i+3:i+7, c])
    # y_1_6h[i, c] = any tornado in (t+1h, t+6h] => max(torn_ceil[i+2:i+7, c])
    y_1_2h = np.zeros((N_HOURS, n_cells), dtype=np.uint8)
    y_2_6h = np.zeros((N_HOURS, n_cells), dtype=np.uint8)
    y_1_6h = np.zeros((N_HOURS, n_cells), dtype=np.uint8)
    # Valid horizon mask: need i+6 < N_HOURS
    valid_horizon = np.zeros(N_HOURS, dtype=bool)
    valid_horizon[: N_HOURS - 6] = True

    y_1_2h[:-2] = torn_ceil[2:]
    for k in (3, 4, 5, 6):
        y_2_6h[:-k] = np.maximum(y_2_6h[:-k], torn_ceil[k:])
    y_1_6h = np.maximum(y_1_2h, y_2_6h)

    # Regional storm day flags (12Z-12Z across the entire 263-cell domain)
    torn_days = set(torn_grid["storm_day_12z"].unique())
    hw_days = set(hw_grid["storm_day_12z"].unique())
    conv_days = torn_days | hw_days
    hw_only_days = hw_days - torn_days

    storm_day_of_hour = (HOURS - pd.Timedelta(hours=12)).floor("1D").tz_localize(None)
    is_torn_day = storm_day_of_hour.isin(torn_days).astype(np.uint8)
    is_hw_only_day = storm_day_of_hour.isin(hw_only_days).astype(np.uint8)
    is_conv_day = storm_day_of_hour.isin(conv_days).astype(np.uint8)

    # Also track any regional tornado in the domain during next 1-6h (for context)
    np.savez_compressed(
        DATA_DIR / "labels_matrix_2015_2025.npz",
        hours_utc=HOURS.asi8,  # int64 nanoseconds since epoch UTC
        cell_ids=cell_ids.astype(str),
        torn_ceil=torn_ceil,
        hw_ceil=hw_ceil,
        y_1_2h=y_1_2h,
        y_2_6h=y_2_6h,
        y_1_6h=y_1_6h,
        valid_horizon=valid_horizon,
        is_torn_day=is_torn_day,
        is_hw_only_day=is_hw_only_day,
        is_conv_day=is_conv_day,
    )

    # Summary stats
    years = HOURS.year.to_numpy()
    print(f"Grid: {n_cells} cells, Hours: {N_HOURS} ({START_UTC} to {END_UTC})")
    print(f"Tornado events inside 263-cell grid: {len(torn_grid)} (unique storm days: {len(torn_days)})")
    print(f"Tornado events by primary state in grid: {torn_grid['st'].value_counts().to_dict()}")
    print(f"Hail/Wind events inside 263-cell grid: {len(hw_grid)} (hail={(hw_grid['kind']=='hail').sum()}, wind={(hw_grid['kind']=='wind').sum()})")
    print(f"Unique 12Z convective days: {len(conv_days)} (tornado days: {len(torn_days)}, hail/wind-only days: {len(hw_only_days)}, quiet days: {4018 - len(conv_days)})")
    print("\nPositive cell-hours by split (valid_horizon only):")
    for name, mask in [
        ("TRAIN (2015-2021)", (years <= 2021) & valid_horizon),
        ("VAL   (2022-2023)", (years >= 2022) & (years <= 2023) & valid_horizon),
        ("TEST  (2024-2025, LOCKED)", (years >= 2024) & valid_horizon),
    ]:
        n_tot = int(mask.sum()) * n_cells
        p12 = int(y_1_2h[mask].sum())
        p26 = int(y_2_6h[mask].sum())
        p16 = int(y_1_6h[mask].sum())
        print(f"  {name:26s}: {n_tot:>10,d} cell-hrs | y_1_2h={p12:>5d} ({100*p12/n_tot:.4f}%) | y_2_6h={p26:>5d} ({100*p26/n_tot:.4f}%) | y_1_6h={p16:>5d} ({100*p16/n_tot:.4f}%)")

    # Sanity check Rolling Fork 2023-03-24 23:00 UTC
    rf_t = pd.Timestamp("2023-03-24 23:00:00", tz="UTC")
    rf_idx = int((rf_t - START_UTC).total_seconds() // 3600)
    print(f"\nSanity check 2023-03-24 23:00 UTC: y_1_2h cells={y_1_2h[rf_idx].sum()}, y_2_6h cells={y_2_6h[rf_idx].sum()}, y_1_6h cells={y_1_6h[rf_idx].sum()}")
    rf_ev = torn_grid[(torn_grid["ts_utc"] > rf_t + pd.Timedelta(hours=1)) & (torn_grid["ts_utc"] <= rf_t + pd.Timedelta(hours=6))]
    print(rf_ev[["ts_utc", "st", "mag", "slat", "slon", "cell_id", "fat"]].sort_values("ts_utc").head(12).to_string(index=False))


if __name__ == "__main__":
    main()
