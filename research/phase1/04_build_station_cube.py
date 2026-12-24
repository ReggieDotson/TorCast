"""Build clean hourly station cube (2014-12-31 12Z to 2025-12-31 23Z) and EPSG:5070 IDW weight matrices."""
from __future__ import annotations
import os

import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

BASE = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1"
DATA_DIR = BASE / "data"
ASOS_DIR = BASE / "asos"

CUBE_START = pd.Timestamp("2014-12-31 12:00:00", tz="UTC")
CUBE_END = pd.Timestamp("2025-12-31 23:00:00", tz="UTC")
CUBE_HOURS = pd.date_range(CUBE_START, CUBE_END, freq="1h")
N_CUBE_HOURS = len(CUBE_HOURS)

VARS = [
    "temp_c", "dwp_c", "depress_c", "relh", "pres_hpa",
    "u_ms", "v_ms", "wspd_ms", "p01i_mm", "theta_e_k",
]

# Upstream offsets in EPSG:5070 meters (x=East, y=North)
# Note: in Conus Albers EPSG:5070 near MS/AL/TN (meridian ~96W), grid North is slightly rotated ~4-6 deg from true North.
# That's totally consistent and we compute true-azimuth offsets in local tangent frame or EPSG:5070 meters.
INV_SQRT2 = 1.0 / math.sqrt(2.0)
PROBES = {
    "local": (0.0, 0.0),
    "W120": (-120_000.0, 0.0),
    "W240": (-240_000.0, 0.0),
    "SW120": (-120_000.0 * INV_SQRT2, -120_000.0 * INV_SQRT2),
    "SW240": (-240_000.0 * INV_SQRT2, -240_000.0 * INV_SQRT2),
    "S120": (0.0, -120_000.0),
    "S240": (0.0, -240_000.0),
}


def compute_idw_weights(target_xy: np.ndarray, stn_xy: np.ndarray, k: int = 6, power: float = 2.0) -> np.ndarray:
    """Return dense (n_targets, n_stations) IDW weight matrix using k nearest stations (unnormalized per-row distances handled cleanly)."""
    n_t = target_xy.shape[0]
    n_s = stn_xy.shape[0]
    tree = cKDTree(stn_xy)
    dists, idxs = tree.query(target_xy, k=min(k, n_s))
    W = np.zeros((n_t, n_s), dtype=np.float32)
    for i in range(n_t):
        d = np.maximum(dists[i], 5_000.0)  # 5 km floor avoids single-station singularity
        w = 1.0 / (d ** power)
        W[i, idxs[i]] = w.astype(np.float32)
    # Normalize to sum to 1 (also NaN-aware re-normalization happens at lookup time)
    row_sum = W.sum(axis=1, keepdims=True)
    W = W / np.maximum(row_sum, 1e-12)
    return W


def main():
    meta = pd.read_parquet(ASOS_DIR / "stations_metadata.parquet").sort_values("station").reset_index(drop=True)
    stations = meta["station"].tolist()
    n_s = len(stations)
    print(f"Building station cube for {n_s} stations x {N_CUBE_HOURS} hours x {len(VARS)} vars...")

    cube = np.full((N_CUBE_HOURS, n_s, len(VARS)), np.nan, dtype=np.float32)
    for si, stn in enumerate(stations):
        df = pd.read_parquet(ASOS_DIR / f"{stn}_2015_2025.parquet")
        df = df.set_index("hour_utc").reindex(CUBE_HOURS)

        # Physical unit conversions & spike filters
        temp_c = ((df["tmpf"] - 32.0) * (5.0 / 9.0)).clip(-35.0, 50.0)
        dwp_c = ((df["dwpf"] - 32.0) * (5.0 / 9.0)).clip(-40.0, 35.0)
        # Ensure dwp_c <= temp_c when both exist
        both_td = temp_c.notna() & dwp_c.notna()
        dwp_c = dwp_c.where(~both_td, np.minimum(dwp_c, temp_c))
        depress_c = (temp_c - dwp_c).clip(0.0, 50.0)

        relh = df["relh"].clip(0.0, 100.0)
        # Fallback RH from Magnus formula
        es = 6.112 * np.exp(17.67 * temp_c / (temp_c + 243.5))
        e_v = 6.112 * np.exp(17.67 * dwp_c / (dwp_c + 243.5))
        relh_calc = (100.0 * e_v / es).clip(0.0, 100.0)
        relh = relh.where(relh.notna(), relh_calc)

        alti_hpa = (df["alti"] * 33.8638866667).clip(930.0, 1065.0)
        mslp = df["mslp"].clip(930.0, 1065.0)
        pres_hpa = alti_hpa.where(alti_hpa.notna(), mslp)

        sknt = df["sknt"].clip(0.0, 120.0)
        drct = df["drct"].clip(0.0, 360.0)
        wspd_ms = sknt * 0.514444
        calm = sknt == 0
        rad = np.deg2rad(drct)
        u_ms = np.where(calm, 0.0, -wspd_ms * np.sin(rad))
        v_ms = np.where(calm, 0.0, -wspd_ms * np.cos(rad))
        u_ms = pd.Series(u_ms, index=CUBE_HOURS).where(calm | (drct.notna() & sknt.notna()), np.nan)
        v_ms = pd.Series(v_ms, index=CUBE_HOURS).where(calm | (drct.notna() & sknt.notna()), np.nan)

        p01i_mm = (df["p01i"].fillna(0.0) * 25.4).clip(0.0, 150.0)
        # Keep p01i missing only if station temp is missing (full outage)
        p01i_mm = p01i_mm.where(temp_c.notna() | dwp_c.notna(), np.nan)

        # Equivalent potential temperature proxy (K) using surface pres_hpa & vapor pressure
        q_kgkg = (0.622 * e_v / (pres_hpa - 0.378 * e_v)).clip(0.0, 0.04)
        t_k = temp_c + 273.15
        theta_k = t_k * (1000.0 / pres_hpa) ** 0.2854
        theta_e_k = (theta_k * np.exp((2.5e6 * q_kgkg) / (1005.7 * t_k))).clip(220.0, 400.0)

        s_df = pd.DataFrame({
            "temp_c": temp_c, "dwp_c": dwp_c, "depress_c": depress_c, "relh": relh,
            "pres_hpa": pres_hpa, "u_ms": u_ms, "v_ms": v_ms, "wspd_ms": wspd_ms,
            "p01i_mm": p01i_mm, "theta_e_k": theta_e_k,
        })
        # Forward-fill strictly up to 2 hours only (no lookahead, handles brief missed METARs)
        s_df = s_df.ffill(limit=2)
        cube[:, si, :] = s_df[VARS].to_numpy(dtype=np.float32)

    # Check completeness after 2h ffill
    print("Cube completeness after <=2h forward-fill (no lookahead):")
    for vi, v in enumerate(VARS):
        pct = 100.0 * np.isfinite(cube[:, :, vi]).mean()
        print(f"  {v:10s}: {pct:5.2f}%")

    # Compute EPSG:5070 IDW weights for grid centers + upstream probes
    grid = pd.read_parquet(DATA_DIR / "grid_cells.parquet").sort_values("cell_id").reset_index(drop=True)
    stn_gdf = gpd.GeoDataFrame(
        meta, geometry=gpd.points_from_xy(meta["lon"], meta["lat"]), crs="EPSG:4326"
    ).to_crs("EPSG:5070")
    stn_xy = np.column_stack([stn_gdf.geometry.x.to_numpy(), stn_gdf.geometry.y.to_numpy()])
    cell_xy = np.column_stack([grid["x_center_m"].to_numpy(), grid["y_center_m"].to_numpy()])

    weights = {}
    for pname, (dx, dy) in PROBES.items():
        tgt_xy = cell_xy + np.array([dx, dy])
        weights[pname] = compute_idw_weights(tgt_xy, stn_xy, k=6, power=2.0)

    # Save raw float32 cube (.npy for fast mmap!) and metadata + weights
    np.save(DATA_DIR / "station_cube.npy", cube)
    np.savez_compressed(
        DATA_DIR / "idw_weights.npz",
        stations=np.array(stations, dtype=str),
        vars=np.array(VARS, dtype=str),
        cube_hours=CUBE_HOURS.asi8,
        cell_ids=grid["cell_id"].to_numpy(dtype=str),
        **{f"W_{k}": v for k, v in weights.items()},
    )
    print(f"Saved station_cube.npy ({cube.nbytes/1e6:.1f} MB) and idw_weights.npz")

    # Sanity check interpolation for Rolling Fork 2023-03-24 23:00Z at cell G_07_01
    rf_t = pd.Timestamp("2023-03-24 23:00:00", tz="UTC")
    hi = int((rf_t - CUBE_START).total_seconds() // 3600)
    ci = int(grid.index[grid["cell_id"] == "G_07_01"][0])
    print("\nSanity check Rolling Fork cell G_07_01 at 2023-03-24 23:00 UTC:")
    for pname in ("local", "W120", "SW120", "S120"):
        w = weights[pname][ci]
        vals = {}
        for vi, v in enumerate(("temp_c", "dwp_c", "pres_hpa", "u_ms", "v_ms", "theta_e_k")):
            idx = VARS.index(v)
            x = cube[hi, :, idx]
            ok = np.isfinite(x)
            vals[v] = round(float(np.sum(w[ok] * x[ok]) / np.sum(w[ok])), 2) if (w[ok].sum() > 0) else np.nan
        print(f"  {pname:6s}: {vals}")


if __name__ == "__main__":
    main()
