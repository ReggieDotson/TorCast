"""Phase 3 Addition: Lightweight Leak-Free Bayesian Seasonal Block ('Block B_doy').

Strictly built from prior years < year(t) (and leave-one-year-out 2015-2021 for weather anomalies);
2024-2025 test set is STRICTLY LOCKED!

Features (11 total):
  1. doy_eb_cell          : Gaussian ±15d circular DOY EB rate per cell (1950..Y-1)
  2. doy_eb_3x3           : Gaussian ±15d circular DOY EB rate (3x3 neighborhood avg)
  3. doy_eb_regional      : Gaussian ±15d circular DOY regional mean rate
  4. doy_eb_cell_ef2      : Gaussian ±15d circular DOY EB rate for EF2+ per cell
  5. doy_sin2             : sin(4*pi*doy/365.25) (double-peak spring + late-fall harmonic)
  6. doy_cos2             : cos(4*pi*doy/365.25)
  7. doy_eb_cell_dn       : EB cell x (±15d season) x (day/night) prior at hour t
  8. doy_eb_reg_dn        : Regional smoothed (±15d season) x (day/night) prior at hour t
  9. doy_dn_night_frac    : Posterior P(nocturnal tornado | cell, ±15d season)
 10. doy_anom_stp         : cell h_stp_max - regional DOY climo mean STP (LOYO 2015-2021; 2015-2021 for val)
 11. doy_anom_srh1        : cell h_srh1_max - regional DOY climo mean SRH1
"""
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point

P1_DATA = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1/data"
P1B_CACHE = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1b/cache"
P3_CACHE = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase3/cache"
SPC_CSV = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "1950-2025_actual_tornadoes.csv"

def circular_gauss_weights(sigma=15.0):
    """366x366 matrix W[d, e] of circular Gaussian kernel weights (sum-scaled to ~effective window)."""
    d = np.arange(366, dtype=np.float64)
    diff = np.abs(d[:, None] - d[None, :])
    diff = np.minimum(diff, 365.0 - diff)
    # Normalize each row so constant signal preserves magnitude, scaled by ~30d (2*sigma) eq window
    K = np.exp(-0.5 * (diff / sigma) ** 2)
    return K

def build_neighbors(grid_df):
    rc_map = {(int(r), int(c)): i for i, (r, c) in enumerate(zip(grid_df["row_idx"], grid_df["col_idx"]))}
    return [[rc_map[(int(r)+dr, int(c)+dc)] for dr in (-1,0,1) for dc in (-1,0,1) if (int(r)+dr, int(c)+dc) in rc_map]
            for r, c in zip(grid_df["row_idx"], grid_df["col_idx"])]

def main():
    t0 = time.time()
    print("=== BUILDING BLOCK B_doy (STRICTLY CAUSAL, 2024-2025 LOCKED) ===", flush=True)
    grid_gdf = gpd.read_file(P1_DATA / "grid_cells.geojson").to_crs("EPSG:5070")
    grid_df = grid_gdf.drop(columns=["geometry"]).copy()
    nbrs_3x3 = build_neighbors(grid_df)
    n_cells = len(grid_df)

    hr = np.load(P1B_CACHE / "hrrr_features_7k.npz", allow_pickle=True)
    hours = pd.date_range("2015-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz="UTC")
    target_h = hr["hour_idx"].astype(np.int32)
    h_names = hr["feature_names"].tolist()
    H = hr["features"]
    h_ok = hr["ok_mask"]
    ts_arr = hours[target_h]
    yrs_arr = ts_arr.year.to_numpy()
    doys_arr = np.clip(ts_arr.day_of_year.to_numpy() - 1, 0, 365)  # 0..365
    hrs_utc_arr = ts_arr.hour.to_numpy()
    is_day_arr = ((hrs_utc_arr >= 12) & (hrs_utc_arr < 24)).astype(np.int32)  # 1=day (6am-6pm CST), 0=night
    assert int(yrs_arr.max()) <= 2023, "LOCKED TEST VIOLATION!"

    # Parse SPC 1950-2023 cleanly (FIXED index alignment!)
    df = pd.read_csv(SPC_CSV, low_memory=False)
    df = df[df["yr"] <= 2023].copy()
    df = df[(df["slat"] >= 29.0) & (df["slat"] <= 38.0) & (df["slon"] >= -93.0) & (df["slon"] <= -81.0)].copy()
    dt_str = df["date"].astype(str) + " " + df["time"].astype(str)
    dt_cst = pd.to_datetime(dt_str, errors="coerce")
    ok = dt_cst.notna().to_numpy()
    df = df.loc[ok].copy().reset_index(drop=True)
    ts_utc = (dt_cst.loc[ok].reset_index(drop=True) + pd.Timedelta(hours=6)).dt.tz_localize("UTC")
    df["doy0"] = np.clip(ts_utc.dt.day_of_year.to_numpy() - 1, 0, 365)
    df["is_day"] = ((ts_utc.dt.hour.to_numpy() >= 12) & (ts_utc.dt.hour.to_numpy() < 24)).astype(np.int32)
    df["ev_uid"] = np.arange(len(df))
    pts = gpd.GeoDataFrame(df[["ev_uid", "yr", "mag", "doy0", "is_day"]],
                           geometry=[Point(lon, lat) for lon, lat in zip(df["slon"], df["slat"])],
                           crs="EPSG:4326").to_crs(grid_gdf.crs)
    joined = gpd.sjoin(pts, grid_gdf[["cell_id", "geometry"]], how="inner", predicate="within")
    joined = joined.drop_duplicates(subset=["ev_uid"]).reset_index(drop=True)
    cid_map = {c: i for i, c in enumerate(grid_df["cell_id"].astype(str))}
    joined["ci"] = joined["cell_id"].astype(str).map(cid_map).astype(int)
    print(f"  SPC in-cells 1950-2023: {len(joined)} (day={(joined['is_day']==1).sum()}, night={(joined['is_day']==0).sum()})", flush=True)

    # Precompute circular Gaussian kernel (sigma = 15 days)
    K15 = circular_gauss_weights(sigma=15.0)  # (366, 366)
    # Effective window width (sum of weights per row ~ sqrt(2*pi)*15 = 37.6 days)
    eff_days = K15.sum(axis=1)  # (~37.6)

    ev_yr = joined["yr"].to_numpy()
    ev_ci = joined["ci"].to_numpy()
    ev_doy = joined["doy0"].to_numpy()
    ev_dn = joined["is_day"].to_numpy()
    ev_ef2 = (joined["mag"].to_numpy() >= 2).astype(np.int32)

    # Precompute per-year strictly causal (1950..Y-1) smoothed DOY lookup tables!
    doy_tables = {}
    for Y in range(2015, 2024):
        m = ev_yr < Y
        ny = float(Y - 1950)
        # Raw (366, n_cells) counts
        raw_all = np.zeros((366, n_cells), dtype=np.float64)
        raw_ef2 = np.zeros((366, n_cells), dtype=np.float64)
        raw_dn = np.zeros((2, 366, n_cells), dtype=np.float64)  # [0=night, 1=day]
        np.add.at(raw_all, (ev_doy[m], ev_ci[m]), 1.0)
        m2 = m & (ev_ef2 == 1)
        np.add.at(raw_ef2, (ev_doy[m2], ev_ci[m2]), 1.0)
        np.add.at(raw_dn, (ev_dn[m], ev_doy[m], ev_ci[m]), 1.0)

        # Circular Gaussian-weighted counts over ±15d effective window: shape (366, n_cells)
        sm_all = K15 @ raw_all
        sm_ef2 = K15 @ raw_ef2
        sm_ngt = K15 @ raw_dn[0]
        sm_day = K15 @ raw_dn[1]

        # Normalize to expected events per (cell, year, 30-day-equivalent season)
        # Regional smoothed DOY mean (across all 263 cells)
        reg_all = sm_all.mean(axis=1) / ny  # (366,)
        reg_ef2 = sm_ef2.mean(axis=1) / ny
        reg_ngt = sm_ngt.mean(axis=1) / ny
        reg_day = sm_day.mean(axis=1) / ny

        # Empirical Bayes shrinkage (prior strength = 15 effective years)
        eb_cell = (15.0 * reg_all[:, None] + sm_all) / (15.0 + ny)
        eb_ef2 = (20.0 * reg_ef2[:, None] + sm_ef2) / (20.0 + ny)

        # 3x3 average of eb_cell
        eb_3x3 = np.empty_like(eb_cell)
        for c in range(n_cells):
            eb_3x3[:, c] = eb_cell[:, nbrs_3x3[c]].mean(axis=1)

        # Cell x (±15d season) x (day/night) EB rate (shrunk toward regional DOY x DN rate with strength 15 yrs)
        eb_ngt_c = (15.0 * reg_ngt[:, None] + sm_ngt) / (15.0 + ny)
        eb_day_c = (15.0 * reg_day[:, None] + sm_day) / (15.0 + ny)
        # Posterior nocturnal fraction given cell & ±15d season (Beta-Binomial shrunk toward regional seasonal night fraction!)
        reg_nf = reg_ngt / np.maximum(reg_ngt + reg_day, 1e-6)  # (366,)
        n_tot = sm_ngt + sm_day
        # Prior pseudo-count = 8 tornadoes at regional seasonal night fraction
        nf_cell = (8.0 * reg_nf[:, None] + sm_ngt) / (8.0 + n_tot)

        doy_tables[Y] = {
            "eb_cell": eb_cell.astype(np.float32),
            "eb_3x3": eb_3x3.astype(np.float32),
            "reg_all": reg_all.astype(np.float32),
            "eb_ef2": eb_ef2.astype(np.float32),
            "eb_dn": np.stack([eb_ngt_c, eb_day_c], axis=0).astype(np.float32),
            "reg_dn": np.stack([reg_ngt, reg_day], axis=0).astype(np.float32),
            "nf_cell": nf_cell.astype(np.float32),
        }

    # Seasonal weather anomaly: regional DOY climatological mean STP & SRH1
    # Strictly leave-one-year-out inside 2015-2021 for training; strictly 2015-2021 for val (2022-2023)!
    i_stp = h_names.index("h_stp_max")
    i_srh1 = h_names.index("h_srh1_max")
    reg_stp_h = np.nanmean(H[:, :, i_stp], axis=1)
    reg_srh1_h = np.nanmean(H[:, :, i_srh1], axis=1)
    K20 = circular_gauss_weights(sigma=20.0)

    def fit_doy_climo(mask):
        sum_stp = np.zeros(366, dtype=np.float64)
        sum_srh = np.zeros(366, dtype=np.float64)
        cnt_d = np.zeros(366, dtype=np.float64)
        ok_m = mask & h_ok & np.isfinite(reg_stp_h) & np.isfinite(reg_srh1_h)
        np.add.at(sum_stp, doys_arr[ok_m], reg_stp_h[ok_m])
        np.add.at(sum_srh, doys_arr[ok_m], reg_srh1_h[ok_m])
        np.add.at(cnt_d, doys_arr[ok_m], 1.0)
        sm_cnt = np.maximum(K20 @ cnt_d, 1e-6)
        return (K20 @ sum_stp) / sm_cnt, (K20 @ sum_srh) / sm_cnt

    climo_stp_by_yr = {}
    climo_srh_by_yr = {}
    tr_all_m = yrs_arr <= 2021
    for vy in range(2015, 2022):
        cs, cr = fit_doy_climo(tr_all_m & (yrs_arr != vy))
        climo_stp_by_yr[vy] = cs.astype(np.float32)
        climo_srh_by_yr[vy] = cr.astype(np.float32)
    # Validation 2022 & 2023 strictly use 2015-2021!
    cs_val, cr_val = fit_doy_climo(tr_all_m)
    climo_stp_by_yr[2022] = cs_val.astype(np.float32); climo_srh_by_yr[2022] = cr_val.astype(np.float32)
    climo_stp_by_yr[2023] = cs_val.astype(np.float32); climo_srh_by_yr[2023] = cr_val.astype(np.float32)

    fnames = [
        "bdoy_eb_cell", "bdoy_eb_3x3", "bdoy_eb_regional", "bdoy_eb_cell_ef2",
        "bdoy_sin2", "bdoy_cos2",
        "bdoy_eb_cell_dn", "bdoy_eb_reg_dn", "bdoy_dn_night_frac",
        "bdoy_anom_stp", "bdoy_anom_srh1",
    ]
    T = len(target_h)
    B = np.empty((T, n_cells, len(fnames)), dtype=np.float32)
    doy_float = ts_arr.day_of_year.to_numpy(dtype=np.float64)
    sin2 = np.sin(4.0 * np.pi * doy_float / 365.25).astype(np.float32)
    cos2 = np.cos(4.0 * np.pi * doy_float / 365.25).astype(np.float32)

    for ti in range(T):
        Y = int(yrs_arr[ti])
        d0 = int(doys_arr[ti])
        dn = int(is_day_arr[ti])
        tb = doy_tables[Y]
        B[ti, :, 0] = tb["eb_cell"][d0]
        B[ti, :, 1] = tb["eb_3x3"][d0]
        B[ti, :, 2] = tb["reg_all"][d0]
        B[ti, :, 3] = tb["eb_ef2"][d0]
        B[ti, :, 4] = sin2[ti]
        B[ti, :, 5] = cos2[ti]
        B[ti, :, 6] = tb["eb_dn"][dn, d0]
        B[ti, :, 7] = tb["reg_dn"][dn, d0]
        B[ti, :, 8] = tb["nf_cell"][d0]
        B[ti, :, 9] = H[ti, :, i_stp] - climo_stp_by_yr[Y][d0]
        B[ti, :, 10] = H[ti, :, i_srh1] - climo_srh_by_yr[Y][d0]

    assert np.isfinite(B[:, :, :9]).all(), "Non-finite in B_doy priors!"
    assert np.isfinite(B[h_ok]).all(), "Non-finite in B_doy on ok hours!"
    out = P3_CACHE / "block_b_doy.npz"
    np.savez_compressed(out, hour_idx=target_h, features=B, feature_names=np.array(fnames, dtype=object))
    print(f"SAVED {out}: shape={B.shape} ({out.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s", flush=True)
    for i, nm in enumerate(fnames):
        a = B[:, :, i]
        print(f"  {i:2d} {nm:24s} min={a.min():.3f} med={np.median(a):.3f} max={a.max():.3f}")

if __name__ == "__main__":
    main()
