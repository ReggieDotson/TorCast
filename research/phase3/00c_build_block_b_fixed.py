"""Stage 0: Fixed & Strictly Delayed Block B SPC Priors (fixes 1981 pandas index bug!).

Builds:
  phase3/cache/block_b_fixed_delayed.npz
    - 10 Empirical Bayes annual/seasonal priors (yr <= Y - 1, identical valid math)
    - 5 prior counts (1yr/3yr/10yr cell & 3x3)
    - Strictly delayed recency (FIXES the 1981 truncation bug!):
        * lag30d: ev_hr < t_hr - 30*24  (zero same-storm / retrospective leakage!)
        * lag7d:  ev_hr < t_hr - 7*24   (sensitivity R3 sensitivity)
        * lag1d:  ev_hr < t_hr - 1*24   (sensitivity R2 sensitivity)
        * lag0d:  ev_hr < t_hr          (sensitivity R1 fixed retrospective sensitivity - NOT for live model!)
        * up/local 6h & 24h fixed (for sensitivity R1 retrospective sensitivity ONLY!)
2024-2025 test set is STRICTLY LOCKED!
"""
import os
import json, time
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point

P1_DATA = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1/data"
P1B_CACHE = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1b/cache"
P3_CACHE = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase3/cache"
SPC_CSV = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "1950-2025_actual_tornadoes.csv"

def parse_spc_fixed(grid_gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    df = pd.read_csv(SPC_CSV, low_memory=False)
    df = df[df["yr"] <= 2023].copy()  # 2024-2025 STRICTLY LOCKED!
    df = df[(df["slat"] >= 28.0) & (df["slat"] <= 39.0) & (df["slon"] >= -95.0) & (df["slon"] <= -80.0)].copy()
    dt_str = df["date"].astype(str) + " " + df["time"].astype(str)
    dt_cst = pd.to_datetime(dt_str, errors="coerce")
    ok = dt_cst.notna().to_numpy()
    df = df.loc[ok].copy().reset_index(drop=True)
    ts_utc = (dt_cst.loc[ok].reset_index(drop=True) + pd.Timedelta(hours=6)).dt.tz_localize("UTC")
    df["ev_uid"] = np.arange(len(df))
    df["ts_utc"] = ts_utc
    assert df["ts_utc"].notna().all(), "NaT found in fixed SPC parse!"
    assert int(df["yr"].max()) <= 2023

    pts = gpd.GeoDataFrame(
        df[["ev_uid", "om", "yr", "mo", "dy", "st", "mag", "slat", "slon", "ts_utc"]],
        geometry=[Point(lon, lat) for lon, lat in zip(df["slon"], df["slat"])],
        crs="EPSG:4326",
    ).to_crs(grid_gdf.crs)
    joined = gpd.sjoin(pts, grid_gdf[["cell_id", "row_idx", "col_idx", "state_primary", "geometry"]], how="left", predicate="within")
    joined = joined.drop_duplicates(subset=["ev_uid"]).reset_index(drop=True)
    cid_map = {c: i for i, c in enumerate(grid_gdf["cell_id"].astype(str).tolist())}
    joined["cell_idx"] = joined["cell_id"].astype(str).map(cid_map).fillna(-1).astype(int)
    joined["x_km"] = joined.geometry.x / 1000.0
    joined["y_km"] = joined.geometry.y / 1000.0
    return joined

def build_neighbors(grid_df):
    rc_map = {(int(r), int(c)): i for i, (r, c) in enumerate(zip(grid_df["row_idx"], grid_df["col_idx"]))}
    nbrs = []
    for r, c in zip(grid_df["row_idx"], grid_df["col_idx"]):
        nbrs.append([rc_map[(int(r)+dr, int(c)+dc)] for dr in (-1,0,1) for dc in (-1,0,1) if (int(r)+dr, int(c)+dc) in rc_map])
    return nbrs

def main():
    t0 = time.time()
    grid_gdf = gpd.read_file(P1_DATA / "grid_cells.geojson").to_crs("EPSG:5070")
    grid_df = grid_gdf.drop(columns=["geometry"]).copy()
    nbrs_3x3 = build_neighbors(grid_df)
    n_cells = len(grid_df)
    cell_x = grid_gdf.geometry.centroid.x.to_numpy() / 1000.0
    cell_y = grid_gdf.geometry.centroid.y.to_numpy() / 1000.0

    hr = np.load(P1B_CACHE / "hrrr_features_7k.npz", allow_pickle=True)
    hours = pd.date_range("2015-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz="UTC")
    target_h = hr["hour_idx"].astype(np.int32)
    assert int(hours[target_h].year.max()) <= 2023

    torn = parse_spc_fixed(grid_gdf)
    in_cells = torn[torn["cell_idx"] >= 0].copy()
    print(f"Fixed SPC parse: {len(torn)} bbox+buf, {len(in_cells)} in 263 cells, yr range={in_cells['yr'].min()}..{in_cells['yr'].max()}, ts_utc max={in_cells['ts_utc'].max()}", flush=True)

    # Check exact diff vs old buggy Phase 2 Block B
    old_bb = np.load(os.environ.get("TORCAST_WORKSPACE", ".") + "/phase2/cache/block_b_bayes.npz", allow_pickle=True)
    old_logd = old_bb["features"][:, :, 15]
    print(f"Old buggy b_log_days_since_cell: min={old_logd.min():.3f}, med={np.median(old_logd):.3f}, max={old_logd.max():.3f}", flush=True)

    ev_yr = in_cells["yr"].to_numpy()
    ev_mo = in_cells["mo"].to_numpy()
    ev_qtr = ((ev_mo - 1) // 3) + 1
    ev_mag = in_cells["mag"].to_numpy()
    ev_cell = in_cells["cell_idx"].to_numpy()
    epoch = pd.Timestamp("1950-01-01 00:00:00", tz="UTC")
    ev_hr = ((in_cells["ts_utc"] - epoch).dt.total_seconds() / 3600.0).to_numpy()
    assert np.isfinite(ev_hr).all()

    torn_s = torn.sort_values("ts_utc").reset_index(drop=True)
    all_hr = ((torn_s["ts_utc"] - epoch).dt.total_seconds() / 3600.0).to_numpy()
    all_x = torn_s["x_km"].to_numpy()
    all_y = torn_s["y_km"].to_numpy()
    all_mag = torn_s["mag"].to_numpy()

    # Annual/seasonal EB priors (strictly yr <= Y - 1)
    ann = {}
    for Y in range(2015, 2024):
        m_all = ev_yr < Y
        ny_all = float(Y - 1950)
        c_all = np.bincount(ev_cell[m_all], minlength=n_cells).astype(np.float64)
        mu_all = c_all.mean() / ny_all
        eb_all = (15.0 * mu_all + c_all) / (15.0 + ny_all)

        m_ef2 = m_all & (ev_mag >= 2)
        c_ef2 = np.bincount(ev_cell[m_ef2], minlength=n_cells).astype(np.float64)
        eb_ef2 = (20.0 * (c_ef2.mean() / ny_all) + c_ef2) / (20.0 + ny_all)

        m_mod = m_all & (ev_yr >= 1980)
        ny_mod = float(Y - 1980)
        c_mod = np.bincount(ev_cell[m_mod], minlength=n_cells).astype(np.float64)
        eb_mod = (12.0 * (c_mod.mean() / ny_mod) + c_mod) / (12.0 + ny_mod)

        c_1yr = np.bincount(ev_cell[ev_yr == Y - 1], minlength=n_cells).astype(np.float64)
        c_3yr = np.bincount(ev_cell[(ev_yr >= Y - 3) & (ev_yr < Y)], minlength=n_cells).astype(np.float64)
        c_5yr = np.bincount(ev_cell[(ev_yr >= Y - 5) & (ev_yr < Y)], minlength=n_cells).astype(np.float64)
        c_10yr = np.bincount(ev_cell[(ev_yr >= Y - 10) & (ev_yr < Y)], minlength=n_cells).astype(np.float64)

        c3_3x3 = np.array([c_3yr[n].sum() for n in nbrs_3x3])
        c10_3x3 = np.array([c_10yr[n].sum() for n in nbrs_3x3])
        eb_3x3 = np.array([eb_all[n].mean() for n in nbrs_3x3])
        eb_ef2_3x3 = np.array([eb_ef2[n].mean() for n in nbrs_3x3])

        alpha_cell = 15.0 * mu_all + c_all
        beta_cell = 15.0 + ny_all
        eb_post_5yr = (alpha_cell + c_5yr) / (beta_cell + 5.0)
        eb_post_ratio = eb_post_5yr / np.maximum(eb_all, 1e-6)

        eb_mo = np.zeros((12, n_cells))
        for mo in range(1, 13):
            cm = np.bincount(ev_cell[m_all & (ev_mo == mo)], minlength=n_cells).astype(np.float64)
            eb_mo[mo - 1] = (20.0 * (cm.mean() / ny_all) + cm) / (20.0 + ny_all)
        eb_qtr = np.zeros((4, n_cells))
        for qt in range(1, 5):
            cq = np.bincount(ev_cell[m_all & (ev_qtr == qt)], minlength=n_cells).astype(np.float64)
            eb_qtr[qt - 1] = (20.0 * (cq.mean() / ny_all) + cq) / (20.0 + ny_all)
        hit_yrs = np.zeros(n_cells)
        for yy in range(1950, Y):
            hit_yrs += (np.bincount(ev_cell[ev_yr == yy], minlength=n_cells) > 0).astype(np.float64)
        eb_hit_prob = (15.0 * (hit_yrs.mean() / ny_all) + hit_yrs) / (15.0 + ny_all)

        ann[Y] = dict(eb_all=eb_all, eb_ef2=eb_ef2, eb_mod=eb_mod, eb_hit_prob=eb_hit_prob,
                      eb_3x3=eb_3x3, eb_ef2_3x3=eb_ef2_3x3, eb_post_5yr=eb_post_5yr,
                      eb_post_ratio=eb_post_ratio, c_1yr=c_1yr, c_3yr=c_3yr, c_10yr=c_10yr,
                      c3_3x3=c3_3x3, c10_3x3=c10_3x3, eb_mo=eb_mo, eb_qtr=eb_qtr)

    # Sort events by time for pointer scans at 4 lags: 30d, 7d, 1d, 0d
    order_ev = np.argsort(ev_hr)
    ev_hr_s = ev_hr[order_ev]
    ev_cell_s = ev_cell[order_ev]
    n_ev_s = len(ev_hr_s)
    lags_h = [("30d", 30*24.0), ("7d", 7*24.0), ("1d", 24.0), ("0d", 0.0)]
    ptrs = {k: 0 for k, _ in lags_h}
    last_ev = {k: np.full(n_cells, -1e9, dtype=np.float64) for k, _ in lags_h}

    # Features:
    # 0..14: static annual/seasonal EB priors (15 features, strictly yr <= Y-1)
    # 15..16: lag30d log_days_since_cell, log_days_since_3x3 (clean, honest!)
    # 17..18: lag7d  log_days_since_cell, log_days_since_3x3 (sensitivity R3)
    # 19..20: lag1d  log_days_since_cell, log_days_since_3x3 (sensitivity R2)
    # 21..22: lag0d  log_days_since_cell, log_days_since_3x3 (sensitivity R1 fixed)
    # 23..27: lag0d  up_torn_6h, up_torn_24h, up_ef2_24h, local_torn_6h, dist_nearest_24h (R1 fixed ONLY!)
    fnames = [
        "b_eb_rate_all", "b_eb_rate_ef2", "b_eb_rate_mod80", "b_eb_hit_prob_yr",
        "b_eb_rate_3x3", "b_eb_rate_ef2_3x3", "b_eb_rate_month", "b_eb_rate_qtr",
        "b_eb_post_5yr", "b_eb_post_ratio",
        "b_prior_1yr_cell", "b_prior_3yr_cell", "b_prior_10yr_cell",
        "b_prior_3yr_3x3", "b_prior_10yr_3x3",
        "b_lag30d_log_days_cell", "b_lag30d_log_days_3x3",
        "b_lag7d_log_days_cell",  "b_lag7d_log_days_3x3",
        "b_lag1d_log_days_cell",  "b_lag1d_log_days_3x3",
        "b_lag0d_log_days_cell",  "b_lag0d_log_days_3x3",
        "b_r1_up_torn_cnt_6h", "b_r1_up_torn_cnt_24h", "b_r1_up_ef2_cnt_24h",
        "b_r1_local_torn_cnt_6h", "b_r1_dist_nearest_torn_24h_km",
    ]
    T = len(target_h)
    B = np.zeros((T, n_cells, len(fnames)), dtype=np.float32)

    for ti, hi in enumerate(target_h):
        ts = hours[int(hi)]
        t_hr = (ts - epoch).total_seconds() / 3600.0
        Y, mo = int(ts.year), int(ts.month)
        qt = (mo - 1) // 3
        a = ann[Y]
        B[ti, :, 0] = a["eb_all"]; B[ti, :, 1] = a["eb_ef2"]; B[ti, :, 2] = a["eb_mod"]
        B[ti, :, 3] = a["eb_hit_prob"]; B[ti, :, 4] = a["eb_3x3"]; B[ti, :, 5] = a["eb_ef2_3x3"]
        B[ti, :, 6] = a["eb_mo"][mo - 1]; B[ti, :, 7] = a["eb_qtr"][qt]
        B[ti, :, 8] = a["eb_post_5yr"]; B[ti, :, 9] = a["eb_post_ratio"]
        B[ti, :, 10] = a["c_1yr"]; B[ti, :, 11] = a["c_3yr"]; B[ti, :, 12] = a["c_10yr"]
        B[ti, :, 13] = a["c3_3x3"]; B[ti, :, 14] = a["c10_3x3"]

        col_off = 15
        for lk, lh in lags_h:
            cutoff = t_hr - lh
            p = ptrs[lk]
            le = last_ev[lk]
            while p < n_ev_s and ev_hr_s[p] < cutoff:
                le[ev_cell_s[p]] = ev_hr_s[p]
                p += 1
            ptrs[lk] = p
            days_c = np.clip((t_hr - le) / 24.0, 0.01, 25000.0)
            days_c = np.where(le < 0, (Y - 1950) * 365.0, days_c)
            days_3 = np.array([days_c[n].min() for n in nbrs_3x3])
            B[ti, :, col_off] = np.log1p(days_c)
            B[ti, :, col_off + 1] = np.log1p(days_3)
            col_off += 2

        # R1 fixed retrospective upstream counts (< t_hr)
        i_hi = np.searchsorted(all_hr, t_hr, side="left")
        i_6 = np.searchsorted(all_hr, t_hr - 6.0, side="left")
        i_24 = np.searchsorted(all_hr, t_hr - 24.0, side="left")
        dmin24 = np.full(n_cells, 500.0, dtype=np.float32)
        if i_hi > i_24:
            dx = all_x[i_24:i_hi][None, :] - cell_x[:, None]
            dy = all_y[i_24:i_hi][None, :] - cell_y[:, None]
            dist = np.hypot(dx, dy)
            dmin24 = np.clip(dist.min(axis=1), 0.0, 500.0).astype(np.float32)
            is_up = (dist >= 25.0) & (dist <= 300.0) & (dx <= 35.0) & (dy <= 60.0)
            B[ti, :, 24] = is_up.sum(axis=1)
            m2 = all_mag[i_24:i_hi] >= 2
            if m2.any():
                B[ti, :, 25] = (is_up & m2[None, :]).sum(axis=1)
            if i_hi > i_6:
                off = i_6 - i_24
                B[ti, :, 23] = is_up[:, off:].sum(axis=1)
                B[ti, :, 26] = (dist[:, off:] <= 50.0).sum(axis=1)
        B[ti, :, 27] = dmin24

    assert np.isfinite(B).all()
    out = P3_CACHE / "block_b_fixed_delayed.npz"
    np.savez_compressed(out, hour_idx=target_h, features=B, feature_names=np.array(fnames, dtype=object))
    print(f"Saved {out} ({B.shape}) in {time.time()-t0:.1f}s")
    for i, nm in enumerate(fnames[15:], start=15):
        a = B[:, :, i]
        print(f"  {i:2d} {nm:32s} min={a.min():.3f} med={np.median(a):.3f} max={a.max():.3f} nnz={int((a>0).sum()) if 'cnt' in nm else '-'}")

if __name__ == "__main__":
    main()
