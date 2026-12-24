"""Stage 2: Storm-Motion-Aligned (Advective) Upstream & Within-Hour Relative Features.

Uses:
  - True HRRR t-2h f04 Bunkers right-mover storm motion (USTM, VSTM) clipped to [5, 35] m/s
  - Backward advection along -(u_storm, v_storm) * dt for dt = 1, 2, 3, 4, 6 hr
  - Continuous 11-state NWS warning centroids (zero state-border truncation!)
  - Within-hour relative features (diff from hourly mean, hourly z-score, hourly pct rank)
  - UH x STP, UH x SRH1 interactions & forecast-vs-analysis reflectivity trend

2024-2025 test set is STRICTLY LOCKED!
"""
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.spatial import cKDTree
from scipy.stats import rankdata

P1_DATA = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1/data"
P1B_CACHE = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1b/cache"
P3_CACHE = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase3/cache"

def main():
    t0 = time.time()
    print("=== STAGE 2: STORM-MOTION ADVECTION & WITHIN-HOUR RELATIVE FEATURES ===", flush=True)
    grid_gdf = gpd.read_file(P1_DATA / "grid_cells.geojson").to_crs("EPSG:5070")
    cell_x = (grid_gdf.geometry.centroid.x / 1000.0).to_numpy(dtype=np.float64)
    cell_y = (grid_gdf.geometry.centroid.y / 1000.0).to_numpy(dtype=np.float64)
    cell_xy = np.column_stack([cell_x, cell_y])
    tree = cKDTree(cell_xy)
    n_cells = len(cell_x)

    hr = np.load(P1B_CACHE / "hrrr_features_7k.npz", allow_pickle=True)
    h_names = hr["feature_names"].tolist()
    H = hr["features"]
    target_h = hr["hour_idx"].astype(np.int32)
    hours = pd.date_range("2015-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz="UTC")
    assert int(hours[target_h].year.max()) <= 2023

    uh = np.load(P3_CACHE / "hrrr_uh_earlier_run.npz", allow_pickle=True)
    uh_names = uh["feature_names"].tolist()
    U = uh["features"]
    assert np.array_equal(uh["hour_idx"], target_h)

    nw = np.load(P3_CACHE / "nws_warnings_7k.npz", allow_pickle=True)
    w_names = nw["feature_names"].tolist()
    W = nw["features"]
    assert np.array_equal(nw["hour_idx"], target_h)

    ev_df = pd.read_parquet(P3_CACHE / "nws_warnings_events_2015_2023.parquet")
    epoch = pd.Timestamp("2015-01-01 00:00:00", tz="UTC")
    ev_iss_hr = ((ev_df["ts_issue"] - epoch).dt.total_seconds() / 3600.0).to_numpy()
    ev_is_to = (ev_df["phen"] == "TO").to_numpy()
    ev_is_sv = (ev_df["phen"] == "SV").to_numpy()
    ev_x = ev_df["x_km"].to_numpy(dtype=np.float64)
    ev_y = ev_df["y_km"].to_numpy(dtype=np.float64)
    ord_t = np.argsort(ev_iss_hr)
    ev_iss_hr, ev_is_to, ev_is_sv, ev_x, ev_y = ev_iss_hr[ord_t], ev_is_to[ord_t], ev_is_sv[ord_t], ev_x[ord_t], ev_y[ord_t]

    # Extract storm motion (u, v) in m/s; clip speed to [5, 35] m/s, fallback (12, 8) SW->NE
    iu = uh_names.index("ustm_f04_mean")
    iv = uh_names.index("vstm_f04_mean")
    ustm = U[:, :, iu].astype(np.float64)
    vstm = U[:, :, iv].astype(np.float64)
    bad = (~np.isfinite(ustm)) | (~np.isfinite(vstm))
    ustm = np.where(bad, 12.0, ustm)
    vstm = np.where(bad, 8.0, vstm)
    spd = np.hypot(ustm, vstm)
    # Clip speed preserving direction
    scale = np.where(spd < 5.0, 5.0 / np.maximum(spd, 0.1), np.where(spd > 35.0, 35.0 / spd, 1.0))
    u_kmh = ustm * scale * 3.6
    v_kmh = vstm * scale * 3.6
    # Use small-scale vector components for fallback direction when spd < 0.1
    u_kmh = np.where(spd < 0.1, 12.0 * 3.6, u_kmh)
    v_kmh = np.where(spd < 0.1, 8.0 * 3.6, v_kmh)

    # Indices of fields to advect
    idx_h = {k: h_names.index(k) for k in ["h_stp_max", "h_srh1_max", "h_srh3_max", "h_mlcape_mean", "h_refc_max", "h_refc_frac45"]}
    idx_u = {k: uh_names.index(k) for k in ["uh25_f04_max", "uh02_f04_max", "uh25_16_max", "refc_f04_max", "uvv_f04_max"]}
    idx_w_to3 = w_names.index("w_to_cnt_3h_cell")

    T = len(target_h)
    dts = [1.0, 2.0, 3.0, 4.0, 6.0]
    n_dt = len(dts)

    # Engineered UH interactions & trend (9 features)
    # Advected HRRR fields: 10 fields x (max_1_2, max_1_6, at_2h, mean_1_6) -> keep compact, high-SNR!
    adv_fields = [
        ("stp",   H[:, :, idx_h["h_stp_max"]]),
        ("srh1",  H[:, :, idx_h["h_srh1_max"]]),
        ("srh3",  H[:, :, idx_h["h_srh3_max"]]),
        ("cape",  H[:, :, idx_h["h_mlcape_mean"]]),
        ("refc",  H[:, :, idx_h["h_refc_max"]]),
        ("rf45",  H[:, :, idx_h["h_refc_frac45"]]),
        ("uh25",  U[:, :, idx_u["uh25_f04_max"]]),
        ("uh02",  U[:, :, idx_u["uh02_f04_max"]]),
        ("uh2516", U[:, :, idx_u["uh25_16_max"]]),
        ("refc4", U[:, :, idx_u["refc_f04_max"]]),
    ]

    # Within-hour relative fields (10 fields x 3 stats = 30 features)
    rel_src = [
        ("stp",   H[:, :, idx_h["h_stp_max"]]),
        ("srh1",  H[:, :, idx_h["h_srh1_max"]]),
        ("srh3",  H[:, :, idx_h["h_srh3_max"]]),
        ("cape",  H[:, :, idx_h["h_mlcape_mean"]]),
        ("refc",  H[:, :, idx_h["h_refc_max"]]),
        ("uh25f", U[:, :, idx_u["uh25_f04_max"]]),
        ("uh02f", U[:, :, idx_u["uh02_f04_max"]]),
        ("uh2516", U[:, :, idx_u["uh25_16_max"]]),
        ("uvvf",  U[:, :, idx_u["uvv_f04_max"]]),
        ("w_to3", W[:, :, idx_w_to3]),
    ]

    # Precompute feature names
    int_names = [
        "uh25f_x_stp", "uh2516_x_stp", "uh25f_x_srh1", "uh02f_x_stp", "uh02f_x_srh1",
        "uh25f_x_refc40", "refc_fcst_minus_f00", "refc_f06_minus_f04", "log1p_uh25_16_max",
    ]
    adv_names = []
    for nm, _ in adv_fields:
        adv_names.extend([f"adv_{nm}_12_max", f"adv_{nm}_16_max", f"adv_{nm}_2h", f"adv_{nm}_4h"])
    adv_w_names = [
        "adv_to_corridor_12_cnt", "adv_to_corridor_16_cnt", "adv_to_3h_near_km",
        "adv_sv_corridor_12_cnt", "adv_sv_corridor_16_cnt", "adv_to_along_dot_km",
        "adv_to_cross_abs_km",
    ]
    rel_names = []
    for nm, _ in rel_src:
        rel_names.extend([f"rel_{nm}_diff", f"rel_{nm}_z", f"rel_{nm}_pct"])

    # Separate index ranges for clean ablation:
    #   uh_int_names: belong with Stage 1 HRRR UH!
    #   adv_names + adv_w_names + rel_names: belong with Stage 2!
    fnames = int_names + adv_names + adv_w_names + rel_names
    F = np.full((T, n_cells, len(fnames)), np.nan, dtype=np.float32)

    # 1. Interactions & reflectivity trend (vectorized!)
    stp_v = np.maximum(np.nan_to_num(H[:, :, idx_h["h_stp_max"]], nan=0.0), 0.0)
    srh1_v = np.maximum(np.nan_to_num(H[:, :, idx_h["h_srh1_max"]], nan=0.0), 0.0)
    uh25f = np.maximum(U[:, :, idx_u["uh25_f04_max"]], 0.0)
    uh2516 = np.maximum(U[:, :, idx_u["uh25_16_max"]], 0.0)
    uh02f = np.maximum(U[:, :, idx_u["uh02_f04_max"]], 0.0)
    refc0 = H[:, :, idx_h["h_refc_max"]]
    refc4 = U[:, :, idx_u["refc_f04_max"]]
    refc6 = U[:, :, uh_names.index("refc_f06_max")]

    F[:, :, 0] = uh25f * stp_v
    F[:, :, 1] = uh2516 * stp_v
    F[:, :, 2] = uh25f * srh1_v / 100.0
    F[:, :, 3] = uh02f * stp_v
    F[:, :, 4] = uh02f * srh1_v / 100.0
    F[:, :, 5] = uh25f * np.maximum(np.nan_to_num(refc4, nan=-20.0) - 35.0, 0.0) / 10.0
    F[:, :, 6] = refc4 - refc0
    F[:, :, 7] = refc6 - refc4
    F[:, :, 8] = np.log1p(uh2516)

    # 2. Storm-motion backward advection for HRRR fields (nearest cell on 263-cell grid, masked if > 65 km off-grid)
    c_adv_off = len(int_names)
    # Build lookup index table (T, n_cells, n_dt) via vectorized query
    # Flatten all query coords? 7113*263 = 1.87M points x 5 dts; per dt cKDTree query takes ~0.3s!
    nn_idx = np.empty((n_dt, T, n_cells), dtype=np.int32)
    nn_ok = np.empty((n_dt, T, n_cells), dtype=bool)
    for di, dt in enumerate(dts):
        qx = (cell_x[None, :] - u_kmh * dt).ravel()
        qy = (cell_y[None, :] - v_kmh * dt).ravel()
        dists, idxs = tree.query(np.column_stack([qx, qy]), workers=4)
        nn_idx[di] = idxs.reshape(T, n_cells)
        nn_ok[di] = (dists <= 65.0).reshape(T, n_cells)
    print(f"  Computed cKDTree advection lookup for {n_dt} lags in {time.time()-t0:.1f}s", flush=True)

    t_arange = np.arange(T)[:, None]
    for fi, (nm, arr) in enumerate(adv_fields):
        # Gather across 5 lags: shape (5, T, n_cells)
        vals = np.empty((n_dt, T, n_cells), dtype=np.float32)
        for di in range(n_dt):
            g = arr[t_arange, nn_idx[di]]
            vals[di] = np.where(nn_ok[di], g, np.nan)
        base_c = c_adv_off + fi * 4
        with np.errstate(all="ignore"):
            import warnings; warnings.simplefilter("ignore", RuntimeWarning)
            F[:, :, base_c + 0] = np.nanmax(vals[:2], axis=0)   # 1-2h upstream
            F[:, :, base_c + 1] = np.nanmax(vals, axis=0)       # 1-6h upstream
            F[:, :, base_c + 2] = vals[1]                       # exact 2h upstream
            F[:, :, base_c + 3] = vals[3]                       # exact 4h upstream

    # 3. Continuous 11-state NWS warning storm-motion corridor features!
    c_w_off = c_adv_off + len(adv_names)
    # Unit storm-motion vector (ux_hat, vy_hat) pointing downstream (from storm -> target cell)
    sm_len = np.hypot(u_kmh, v_kmh)
    ux_hat = u_kmh / sm_len
    vy_hat = v_kmh / sm_len

    F[:, :, c_w_off + 0] = 0.0
    F[:, :, c_w_off + 1] = 0.0
    F[:, :, c_w_off + 2] = 500.0
    F[:, :, c_w_off + 3] = 0.0
    F[:, :, c_w_off + 4] = 0.0
    F[:, :, c_w_off + 5] = 500.0
    F[:, :, c_w_off + 6] = 500.0

    for ti, hi in enumerate(target_h):
        ts = hours[int(hi)]
        t_hr = (ts - epoch).total_seconds() / 3600.0
        i_hi = np.searchsorted(ev_iss_hr, t_hr, side="right")  # STRICT <= t_hr!
        i_lo = np.searchsorted(ev_iss_hr, t_hr - 6.0, side="left")
        if i_hi <= i_lo:
            continue
        age = t_hr - ev_iss_hr[i_lo:i_hi]
        to_m = ev_is_to[i_lo:i_hi]
        sv_m = ev_is_sv[i_lo:i_hi]
        # Vector FROM warning TO target cell (positive along = warning is UPSTREAM of cell!)
        dx = cell_x[:, None] - ev_x[i_lo:i_hi][None, :]  # (263, k)
        dy = cell_y[:, None] - ev_y[i_lo:i_hi][None, :]
        along = dx * ux_hat[ti, :, None] + dy * vy_hat[ti, :, None]
        cross = np.abs(-dx * vy_hat[ti, :, None] + dy * ux_hat[ti, :, None])
        # Corridor max distance scaled by storm speed & lead!
        max_d12 = (sm_len[ti, :, None] * 2.5) + 40.0
        max_d16 = (sm_len[ti, :, None] * 6.5) + 40.0
        in_c12 = (along >= -20.0) & (along <= max_d12) & (cross <= 65.0)
        in_c16 = (along >= -20.0) & (along <= max_d16) & (cross <= 85.0)
        ag3 = (age <= 3.0)[None, :]
        F[ti, :, c_w_off + 0] = (in_c12 & to_m[None, :] & ag3).sum(axis=1)
        F[ti, :, c_w_off + 1] = (in_c16 & to_m[None, :]).sum(axis=1)
        F[ti, :, c_w_off + 3] = (in_c12 & sv_m[None, :] & ag3).sum(axis=1)
        F[ti, :, c_w_off + 4] = (in_c16 & sv_m[None, :]).sum(axis=1)

        # Nearest upstream tornado warning (3h) in corridor-weighted distance
        m_to_up = to_m[None, :] & ag3 & (along >= -25.0)
        if m_to_up.any():
            eff_d = np.where(m_to_up, np.hypot(np.maximum(along, 0.0), 1.8 * cross), 500.0)
            best_j = np.argmin(eff_d, axis=1)
            row_i = np.arange(n_cells)
            best_d = eff_d[row_i, best_j]
            F[ti, :, c_w_off + 2] = np.clip(best_d, 0.0, 500.0)
            valid = best_d < 499.0
            F[ti, :, c_w_off + 5] = np.where(valid, np.clip(along[row_i, best_j], -25.0, 500.0), 500.0)
            F[ti, :, c_w_off + 6] = np.where(valid, np.clip(cross[row_i, best_j], 0.0, 500.0), 500.0)

    print(f"  Computed 11-state storm-motion NWS warning corridor features in {time.time()-t0:.1f}s", flush=True)

    # 4. Within-hour relative features (diff, z-score, percentile rank across 263 cells)
    c_rel_off = c_w_off + len(adv_w_names)
    for fi, (nm, arr) in enumerate(rel_src):
        bc = c_rel_off + fi * 3
        a = arr.astype(np.float64)
        for ti in range(T):
            row = a[ti]
            fin = np.isfinite(row)
            if fin.sum() < 10:
                continue
            vals_f = row[fin]
            mu = vals_f.mean()
            sd = vals_f.std()
            F[ti, :, bc + 0] = row - mu
            F[ti, :, bc + 1] = (row - mu) / (sd + 1e-4)
            pct = np.full(n_cells, np.nan, dtype=np.float32)
            pct[fin] = (rankdata(vals_f, method="average") - 0.5) / fin.sum()
            F[ti, :, bc + 2] = pct

    out = P3_CACHE / "stage2_adv_rel_7k.npz"
    np.savez_compressed(
        out, hour_idx=target_h, features=F,
        feature_names=np.array(fnames, dtype=object),
        uh_int_count=np.int32(len(int_names)),
        adv_count=np.int32(len(adv_names) + len(adv_w_names)),
        rel_count=np.int32(len(rel_names)),
    )
    print(f"SAVED {out}: shape={F.shape} ({out.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)
    print(f"  UH interactions={len(int_names)}, Advective={len(adv_names)+len(adv_w_names)}, Relative={len(rel_names)}, Total={len(fnames)}")

if __name__ == "__main__":
    main()
