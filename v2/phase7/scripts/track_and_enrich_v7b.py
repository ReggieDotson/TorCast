"""
TorCast v2 Phase 7B — Milestone 3: Strictly Causal Tracking, HRRR/SRH05/Terrain Enrichment
& SPC Tornado Labeling on Expanded Tier 1 (2017-2023 ONLY; ZERO Tier 2 / Tier 3 access!).

Saves:
  - cache/tracked_tier1_v7b.parquet
  - cache/spc_tier1_2017_2023.parquet
"""
import os, json, glob, time, math
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
from rasterio.features import rasterize
from rasterio.transform import from_origin
from scipy.optimize import linear_sum_assignment

BASE_DIR = Path("/workspace/tornado-research/torcast_v2_phase7b")
CACHE = BASE_DIR / "cache"
RAW_DIR = CACHE / "scans_raw_v7b"
CACHE_V2 = Path("/workspace/tornado-research/torcast_v2/cache")

HOURS = pd.date_range("2015-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz="UTC")
R0, R1, C0, C1 = 380, 2081, 840, 3241
DI, DJ = 0.005, 0.005
LAT0_SUB = 39.5025 - R0 * DJ
LON0_SUB = (262.9975 - 360.0) + C0 * DI
NY, NX = R1 - R0, C1 - C0
COS_LAT_REF = math.cos(math.radians(33.3))

HRRR_KEEP = [
    "h_sbcape_mean", "h_mlcape_mean", "h_mucape_mean", "h_sbcin_mean", "h_mlcin_mean",
    "h_srh1_mean", "h_srh3_mean", "h_sh1_mean", "h_sh6_mean", "h_lftx_mean",
    "h_pwat_mean", "h_hpbl_mean", "h_lcl_mean", "h_refc_mean", "h_stp_mean",
    "h_mlcape_max", "h_srh1_max", "h_srh3_max", "h_sh1_max", "h_sh6_max",
    "h_lcl_min", "h_refc_max", "h_refc_p90", "h_refc_frac35", "h_refc_frac45",
    "h_refc_frac50", "h_stp_max", "h_ehi1_max", "h_cape_sh6_max",
    "h_W120_mlcape_mean", "h_W120_stp_max", "h_W120_srh1_max", "h_W120_lcl_min", "h_W120_refc_max",
    "h_SW120_mlcape_mean", "h_SW120_stp_max", "h_SW120_srh1_max", "h_SW120_lcl_min", "h_SW120_refc_max",
    "h_S120_mlcape_mean", "h_S120_stp_max", "h_S120_srh1_max", "h_S120_lcl_min", "h_S120_refc_max",
]
SRH_KEEP = [
    "s5_srh05_mean", "s5_srh05_max", "s5_srh01_mean", "s5_srh03_mean",
    "s5_ratio_srh05_srh01", "s5_ratio_srh05_srh03", "s5_shr05_mean", "s5_shr01_mean",
    "s5_ratio_shr05_shr01", "s5_veer05_mean", "s5_ustm", "s5_vstm",
    "s5_up1h_srh05_mean", "s5_up1h_srh01_mean", "s5_srh05_3x3max", "s5_srh05_trend1h",
]
TREND_COLS = [
    "dv_g2g", "v_rot_cyc", "az_sh_max", "az_sh_tight_max", "area_sh4", "area_sh8",
    "conv_max", "ref_max_4", "ref_area50", "ref_grad_max",
    "mid_sh_max", "mid_dv_max", "ll_mid_ratio", "tilt_km",
    "prof_sh_1km", "prof_sh_2p5km", "prof_sh_4p5km", "prof_dv_4p5km",
    "zdr_p95_12", "zdr_area35", "kdp_p95_12", "kdp_area2",
    "cc_min_3", "cc_area85_35", "tds_score",
]
CONE30_W0, CONE30_W1, CONE30_BACK_KM = 5.0, 8.0, 4.0

def latlon_to_xy(lat, lon, lat0, lon0):
    return (lon - lon0) * 111.320 * math.cos(math.radians(lat0)), (lat - lat0) * 111.132

def cone_contains_pt(along_km, cross_km, L_km, w0=CONE30_W0, w1=CONE30_W1, back_km=CONE30_BACK_KM):
    ok_a = (along_km >= -back_km) & (along_km <= L_km)
    frac = np.clip(np.maximum(along_km, 0.0) / max(L_km, 1.0), 0.0, 1.0)
    hw = w0 + (w1 - w0) * frac
    return ok_a & (np.abs(cross_km) <= hw)

def cone_area_km2(L_km, w0=CONE30_W0, w1=CONE30_W1, back_km=CONE30_BACK_KM):
    return 2.0 * w0 * back_km + (w0 + w1) * L_km

def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2-p1)/2)**2 + np.cos(p1)*np.cos(p2)*np.sin(np.radians(lon2-lon1)/2)**2
    return 2.0 * 6371.0 * np.arcsin(np.sqrt(a))

def load_env_caches():
    hrrr_map, srh_map = {}, {}
    h_cols = s_cols = None
    u_idx = v_idx = None
    for hp in ["/workspace/tornado-research/phase1b/cache/hrrr_features_7k.npz",
               str(CACHE / "hrrr_extra_v7b.npz")]:
        if not os.path.exists(hp): continue
        d = np.load(hp, allow_pickle=True)
        fnames = [str(x) for x in d["feature_names"]]
        if h_cols is None:
            h_cols = [(fn, fnames.index(fn)) for fn in HRRR_KEEP if fn in fnames]
        hidx = d["hour_idx"]
        feats = d["features"]
        ok = d["ok_mask"]
        for i in np.where(ok)[0]:
            hi = int(hidx[i])
            if hi not in hrrr_map:
                hrrr_map[hi] = feats[i]
    d_s = np.load("/workspace/tornado-research/phase4/cache/srh05_hrrr_7k.npz", allow_pickle=True)
    sfnames = [str(x) for x in d_s["feature_names"]]
    s_cols = [(fn, sfnames.index(fn)) for fn in SRH_KEEP if fn in sfnames]
    u_idx = sfnames.index("s5_ustm")
    v_idx = sfnames.index("s5_vstm")
    s_feats = d_s["features"]  # load ONCE (NpzFile re-reads the full array on every __getitem__)
    s_hidx = d_s["hour_idx"]
    for i in np.where(d_s["ok_mask"])[0]:
        srh_map[int(s_hidx[i])] = s_feats[i]
    return hrrr_map, h_cols, srh_map, s_cols, u_idx, v_idx

def sample_terrain_batch(lats, lons, uxs, uys, ter):
    elev = ter["elev"]; slope = ter["slope_deg"]; relief = ter["local_relief"]
    tri = ter["tri_2km"]; tpi10 = ter["tpi_10km"]; tpi25 = ter["tpi_25km"]
    px, py = -uys, uxs
    c_swath = np.array([-5.0, -2.5, 0.0, 2.5, 5.0], dtype=np.float32)
    def get_band(arr, s_list, agg="mean"):
        s_arr = np.array(s_list, dtype=np.float32)
        dlat = (s_arr[None, :, None] * uys[:, None, None] + c_swath[None, None, :] * py[:, None, None]) / 111.132
        dlon = (s_arr[None, :, None] * uxs[:, None, None] + c_swath[None, None, :] * px[:, None, None]) / (111.320 * np.cos(np.radians(lats[:, None, None])))
        rr = np.rint((LAT0_SUB - (lats[:, None, None] + dlat)) / DJ).astype(np.int32)
        cc = np.rint(((lons[:, None, None] + dlon) - LON0_SUB) / DI).astype(np.int32)
        ok = (rr >= 0) & (rr < NY) & (cc >= 0) & (cc < NX)
        rr = np.clip(rr, 0, NY - 1); cc = np.clip(cc, 0, NX - 1)
        vals = np.where(ok.reshape(len(lats), -1), arr[rr, cc].reshape(len(lats), -1), np.nan)
        with np.errstate(all="ignore"):
            if agg == "mean": return np.nanmean(vals, axis=1).astype(np.float32)
            if agg == "max":  return np.nanmax(vals, axis=1).astype(np.float32)
            return np.nanmin(vals, axis=1).astype(np.float32)
    e_up = get_band(elev, [-12, -6], "mean")
    e_here = get_band(elev, [-2, 0, 2], "mean")
    e_dn15 = get_band(elev, [5, 10, 15], "mean")
    e_dn30 = get_band(elev, [15, 20, 25, 30], "mean")
    return {
        "ter_elev_here": e_here,
        "ter_dz_dn15": (e_dn15 - e_here).astype(np.float32),
        "ter_dz_dn30": (e_dn30 - e_here).astype(np.float32),
        "ter_dz_up": (e_here - e_up).astype(np.float32),
        "ter_slope_max15": get_band(slope, [0, 5, 10, 15], "max"),
        "ter_relief_max15": get_band(relief, [0, 5, 10, 15], "max"),
        "ter_tri_mean15": get_band(tri, [0, 5, 10, 15], "mean"),
        "ter_tpi10_dn15": get_band(tpi10, [5, 10, 15], "mean"),
        "ter_tpi25_dn15": get_band(tpi25, [5, 10, 15], "mean"),
    }

def track_stream(df, hrrr_u_init, hrrr_v_init):
    df = df.sort_values("ts_utc_s").reset_index(drop=True)
    n = len(df)
    ts_arr = df["ts_utc_s"].to_numpy(dtype=np.float64)
    lats = df["lat"].to_numpy(dtype=np.float64)
    lons = df["lon"].to_numpy(dtype=np.float64)
    dv_g2g_arr = df["dv_g2g"].to_numpy(dtype=np.float32)
    sh_arr = df["az_sh_max"].to_numpy(dtype=np.float32)
    vals_mat = df[TREND_COLS].to_numpy(dtype=np.float32)
    cc_idx = TREND_COLS.index("cc_min_3")

    track_ids = np.full(n, -1, dtype=np.int32)
    age_min = np.zeros(n, dtype=np.float32)
    n_scans = np.ones(n, dtype=np.int32)
    u_live = np.copy(hrrr_u_init).astype(np.float32)
    v_live = np.copy(hrrr_v_init).astype(np.float32)
    has_live = np.zeros(n, dtype=np.int8)
    pers_dv18 = np.zeros(n, dtype=np.float32)
    pers_sh6 = np.zeros(n, dtype=np.float32)
    pers_sh10 = np.zeros(n, dtype=np.float32)
    d5_mat = np.full((n, len(TREND_COLS)), np.nan, dtype=np.float32)
    d12_mat = np.full((n, len(TREND_COLS)), np.nan, dtype=np.float32)
    peak_mat = np.copy(vals_mat)

    active = {}
    next_tid = 0
    cut_groups = df.groupby("ts_utc_s", sort=True).indices
    for ts in sorted(cut_groups.keys()):
        r_idxs = cut_groups[ts]
        stale = [tid for tid, hist in active.items() if (ts - hist[-1][0]) > 780.0]
        for tid in stale: del active[tid]
        if not active:
            for ri in r_idxs:
                tid = next_tid; next_tid += 1
                track_ids[ri] = tid
                pers_dv18[ri] = 1.0 if dv_g2g_arr[ri] >= 18.0 else 0.0
                pers_sh6[ri] = 1.0 if sh_arr[ri] >= 6.0 else 0.0
                pers_sh10[ri] = 1.0 if sh_arr[ri] >= 10.0 else 0.0
                active[tid] = [(ts, lats[ri], lons[ri], ri)]
            continue
        tids = list(active.keys())
        pred_lat = np.empty(len(tids), dtype=np.float64)
        pred_lon = np.empty(len(tids), dtype=np.float64)
        last_ts = np.empty(len(tids), dtype=np.float64)
        for j, tid in enumerate(tids):
            hist = active[tid]
            t_l, la_l, lo_l, ri_l = hist[-1]
            last_ts[j] = t_l
            dt = max(0.0, ts - t_l)
            if len(hist) >= 2:
                t0_h, la0_h, lo0_h, _ = hist[0]
                for h_item in hist:
                    if (t_l - h_item[0]) <= 900.0:
                        t0_h, la0_h, lo0_h, _ = h_item; break
                span = t_l - t0_h
                if span >= 120.0:
                    dx_h, dy_h = latlon_to_xy(la_l, lo_l, la0_h, lo0_h)
                    um = float(np.clip(dx_h * 1000.0 / span, -35.0, 45.0))
                    vm = float(np.clip(dy_h * 1000.0 / span, -35.0, 45.0))
                    wl = min(1.0, span / 420.0)
                    u_e = wl * um + (1.0 - wl) * float(hrrr_u_init[ri_l])
                    v_e = wl * vm + (1.0 - wl) * float(hrrr_v_init[ri_l])
                else:
                    u_e, v_e = float(hrrr_u_init[ri_l]), float(hrrr_v_init[ri_l])
            else:
                u_e, v_e = float(hrrr_u_init[ri_l]), float(hrrr_v_init[ri_l])
            pred_lat[j] = la_l + (v_e * dt / 1000.0) / 111.132
            pred_lon[j] = lo_l + (u_e * dt / 1000.0) / (111.320 * math.cos(math.radians(la_l)))

        cost = np.zeros((len(r_idxs), len(tids)), dtype=np.float64)
        for ir, ri in enumerate(r_idxs):
            dx = (lons[ri] - pred_lon) * 111.320 * np.cos(np.radians(lats[ri]))
            dy = (lats[ri] - pred_lat) * 111.132
            cost[ir] = np.hypot(dx, dy)
        row_ind, col_ind = linear_sum_assignment(cost)
        matched = set()
        for ir, ic in zip(row_ind, col_ind):
            dt_m = (ts - last_ts[ic]) / 60.0
            if cost[ir, ic] <= min(18.0, 8.5 + 0.8 * max(0.0, dt_m)):
                ri = r_idxs[ir]; tid = tids[ic]; hist = active[tid]
                track_ids[ri] = tid; matched.add(ri)
                hist.append((ts, lats[ri], lons[ri], ri))
                if len(hist) > 18: hist[:] = hist[-18:]
                t0_h, la0_h, lo0_h, _ = hist[0]
                for h_item in hist:
                    if (ts - h_item[0]) <= 900.0:
                        t0_h, la0_h, lo0_h, _ = h_item; break
                span = ts - t0_h
                if span >= 120.0:
                    dx_h, dy_h = latlon_to_xy(lats[ri], lons[ri], la0_h, lo0_h)
                    um = float(np.clip(dx_h * 1000.0 / span, -35.0, 45.0))
                    vm = float(np.clip(dy_h * 1000.0 / span, -35.0, 45.0))
                    wl = min(1.0, span / 360.0)
                    u_live[ri] = wl * um + (1.0 - wl) * float(hrrr_u_init[ri])
                    v_live[ri] = wl * vm + (1.0 - wl) * float(hrrr_v_init[ri])
                    has_live[ri] = 1
                ri_prev = hist[-2][3]
                age_min[ri] = age_min[ri_prev] + float(dt_m)
                n_scans[ri] = n_scans[ri_prev] + 1
                pers_dv18[ri] = pers_dv18[ri_prev] + (1.0 if dv_g2g_arr[ri] >= 18.0 else 0.0)
                pers_sh6[ri] = pers_sh6[ri_prev] + (1.0 if sh_arr[ri] >= 6.0 else 0.0)
                pers_sh10[ri] = pers_sh10[ri_prev] + (1.0 if sh_arr[ri] >= 10.0 else 0.0)
                for cm in range(len(TREND_COLS)):
                    vp = vals_mat[ri, cm]; pp = peak_mat[ri_prev, cm]
                    if np.isfinite(vp) and np.isfinite(pp):
                        peak_mat[ri, cm] = min(vp, pp) if cm == cc_idx else max(vp, pp)
                    elif np.isfinite(pp):
                        peak_mat[ri, cm] = pp
                best5 = best12 = None
                for h_ts, _, _, h_ri in reversed(hist[:-1]):
                    lag = (ts - h_ts) / 60.0
                    if best5 is None and 2.5 <= lag <= 9.0: best5 = (h_ri, lag)
                    if best12 is None and 8.0 <= lag <= 18.0: best12 = (h_ri, lag)
                if best5 is not None:
                    d5_mat[ri] = (vals_mat[ri] - vals_mat[best5[0]]) * (5.0 / best5[1])
                if best12 is not None:
                    d12_mat[ri] = (vals_mat[ri] - vals_mat[best12[0]]) * (12.0 / best12[1])
        for ri in r_idxs:
            if ri not in matched:
                tid = next_tid; next_tid += 1
                track_ids[ri] = tid
                pers_dv18[ri] = 1.0 if dv_g2g_arr[ri] >= 18.0 else 0.0
                pers_sh6[ri] = 1.0 if sh_arr[ri] >= 6.0 else 0.0
                pers_sh10[ri] = 1.0 if sh_arr[ri] >= 10.0 else 0.0
                active[tid] = [(ts, lats[ri], lons[ri], ri)]

    df["track_id_local"] = track_ids
    df["age_min"] = age_min
    df["n_scans"] = n_scans
    df["u_live_ms"] = u_live
    df["v_live_ms"] = v_live
    df["has_live_motion"] = has_live
    df["pers_dv18"] = pers_dv18
    df["pers_sh6"] = pers_sh6
    df["pers_sh10"] = pers_sh10
    for cm, cn in enumerate(TREND_COLS):
        df[f"d5_{cn}"] = d5_mat[:, cm]
        df[f"d12_{cn}"] = d12_mat[:, cm]
        df[f"pk_{cn}"] = peak_mat[:, cm]
    return df

def main():
    t0 = time.time()
    files = sorted(glob.glob(str(RAW_DIR / "*.parquet")))
    print(f"Loading {len(files)} Tier-1 raw parquet files...", flush=True)
    dfs = [pd.read_parquet(f) for f in files]
    dfs = [d for d in dfs if len(d) > 0]
    df_all = pd.concat(dfs, ignore_index=True)
    # HARD SAFETY ASSERT: strictly 2017-2023 Tier 1, ZERO causal violations!
    assert int(df_all["yr"].min()) >= 2017 and int(df_all["yr"].max()) <= 2023, "TIER LEAKAGE!"
    assert int((df_all["mid_age_s"] < -1e-6).sum()) == 0, "MID LOOKAHEAD VIOLATION!"
    assert int((df_all["dp_age_s"] < -1e-6).sum()) == 0, "DP LOOKAHEAD VIOLATION!"
    df_all = df_all.drop_duplicates(subset=["radar", "scan_key", "ts_utc_s", "lat", "lon"]).reset_index(drop=True)
    print(f"Loaded {len(df_all)} detections | {df_all['day'].nunique()} days | {df_all['yr'].nunique()} yrs ({time.time()-t0:.1f}s)", flush=True)

    # 1. Domain & nearest HRRR cell
    grid_df = pd.read_parquet("/workspace/tornado-research/phase1/data/grid_cells.parquet")
    gdf_4326 = gpd.read_file("/workspace/tornado-research/phase1/data/grid_cells.geojson")
    dom_4326 = gdf_4326.geometry.union_all()
    tf = from_origin(LON0_SUB, LAT0_SUB, DI, DJ)
    dom_mask_grid = rasterize([(dom_4326, 1)], out_shape=(NY, NX), transform=tf, fill=0, dtype=np.uint8).astype(bool)
    cell_lat = grid_df["center_lat"].to_numpy(dtype=np.float64)
    cell_lon = grid_df["center_lon"].to_numpy(dtype=np.float64) * COS_LAT_REF
    q_lat = df_all["lat"].to_numpy(dtype=np.float64)
    q_lon = df_all["lon"].to_numpy(dtype=np.float64) * COS_LAT_REF
    cell_idx = np.empty(len(df_all), dtype=np.int32)
    for b0 in range(0, len(df_all), 25000):
        b1 = min(len(df_all), b0 + 25000)
        d2 = (q_lat[b0:b1, None] - cell_lat[None, :])**2 + (q_lon[b0:b1, None] - cell_lon[None, :])**2
        cell_idx[b0:b1] = np.argmin(d2, axis=1)
    rr_d = np.rint((LAT0_SUB - df_all["lat"].to_numpy()) / DJ).astype(np.int32)
    cc_d = np.rint((df_all["lon"].to_numpy() - LON0_SUB) / DI).astype(np.int32)
    in_ok = (rr_d >= 0) & (rr_d < NY) & (cc_d >= 0) & (cc_d < NX)
    in_dom = np.zeros(len(df_all), dtype=bool)
    in_dom[in_ok] = dom_mask_grid[rr_d[in_ok], cc_d[in_ok]]
    df_all["in_domain"] = in_dom

    # 2. Causal HRRR + SRH05 join
    hrrr_map, h_cols, srh_map, s_cols, u_si, v_si = load_env_caches()
    epoch_2015 = int(HOURS[0].timestamp())
    h_idx_arr = ((df_all["ts_utc_s"].to_numpy(dtype=np.float64) - epoch_2015) // 3600).astype(np.int64)
    H_mat = np.full((len(df_all), len(h_cols)), np.nan, dtype=np.float32)
    S_mat = np.full((len(df_all), len(s_cols)), np.nan, dtype=np.float32)
    hrrr_u = np.full(len(df_all), 12.0, dtype=np.float32)
    hrrr_v = np.full(len(df_all), 6.0, dtype=np.float32)
    h_idxs = [ci for _, ci in h_cols]
    s_idxs = [ci for _, ci in s_cols]
    for hu in np.unique(h_idx_arr):
        m = (h_idx_arr == hu)
        cm = cell_idx[m]
        ha = hrrr_map.get(int(hu), hrrr_map.get(int(hu - 1)))
        if ha is None: ha = hrrr_map.get(int(hu - 2))
        if ha is not None: H_mat[m] = ha[cm][:, h_idxs]
        sa = srh_map.get(int(hu), srh_map.get(int(hu - 1)))
        if sa is None: sa = srh_map.get(int(hu - 2))
        if sa is not None:
            S_mat[m] = sa[cm][:, s_idxs]
            uv = sa[cm][:, [u_si, v_si]]
            ok_u = np.isfinite(uv[:, 0]) & np.isfinite(uv[:, 1])
            hrrr_u[m] = np.where(ok_u, uv[:, 0], 12.0)
            hrrr_v[m] = np.where(ok_u, uv[:, 1], 6.0)
    for i, (fn, _) in enumerate(h_cols): df_all[fn] = H_mat[:, i]
    for i, (fn, _) in enumerate(s_cols): df_all[fn] = S_mat[:, i]
    df_all["_hrrr_u"] = hrrr_u
    df_all["_hrrr_v"] = hrrr_v
    print(f"Env join: HRRR STP valid={df_all['h_stp_max'].notna().mean():.3f}, SRH05 valid={df_all['s5_srh05_max'].notna().mean():.3f}", flush=True)

    # 3. Causal scan-to-scan tracking
    tracked = []
    g_off = 0
    for rad, g in df_all.groupby("radar", sort=True):
        g = g.sort_values("ts_utc_s").reset_index(drop=True)
        gaps = np.diff(g["ts_utc_s"].to_numpy(), prepend=g["ts_utc_s"].iloc[0])
        stream_id = np.cumsum(gaps > 7200.0)
        for sid, gs in g.groupby(stream_id):
            gt = track_stream(gs, gs["_hrrr_u"].to_numpy(), gs["_hrrr_v"].to_numpy())
            gt["track_id"] = f"{rad}_{g_off}_" + gt["track_id_local"].astype(str)
            g_off += 1
            tracked.append(gt)
    df = pd.concat(tracked, ignore_index=True).drop(columns=["track_id_local", "_hrrr_u", "_hrrr_v"])

    spd = np.hypot(df["u_live_ms"].to_numpy(), df["v_live_ms"].to_numpy()).astype(np.float32)
    spd_cl = np.clip(spd, 4.0, 35.0)
    ux = np.where(spd > 0.5, df["u_live_ms"].to_numpy() / np.maximum(spd, 0.5), 0.894).astype(np.float32)
    uy = np.where(spd > 0.5, df["v_live_ms"].to_numpy() / np.maximum(spd, 0.5), 0.447).astype(np.float32)
    df["motion_spd_ms"] = spd; df["ux"] = ux; df["uy"] = uy
    ts_dt = pd.to_datetime(df["ts_utc_s"], unit="s", utc=True)
    doy = ts_dt.dt.dayofyear.to_numpy(dtype=np.float32)
    hrf = ts_dt.dt.hour.to_numpy(dtype=np.float32) + ts_dt.dt.minute.to_numpy(dtype=np.float32) / 60.0
    df["doy_sin"] = np.sin(2 * math.pi * doy / 365.25).astype(np.float32)
    df["doy_cos"] = np.cos(2 * math.pi * doy / 365.25).astype(np.float32)
    df["hr_sin"] = np.sin(2 * math.pi * hrf / 24.0).astype(np.float32)
    df["hr_cos"] = np.cos(2 * math.pi * hrf / 24.0).astype(np.float32)
    df["year"] = ts_dt.dt.year.to_numpy(dtype=np.int32)
    zdx, zdy = df["zdr_arc_dx"].to_numpy(dtype=np.float32), df["zdr_arc_dy"].to_numpy(dtype=np.float32)
    zm = np.maximum(np.hypot(zdx, zdy), 0.5)
    df["zdr_arc_align"] = ((zdx * ux + zdy * uy) / zm).astype(np.float32)
    df["zdr_arc_right_align"] = ((zdx * uy - zdy * ux) / zm).astype(np.float32)
    # Vertical rotation continuity features from new >2.7 deg profile!
    df["ll_mid_dv_ratio"] = (df["dv_g2g"] / np.maximum(df["mid_dv_max"], 5.0)).astype(np.float32)
    df["ll_mid_dv_diff"] = (df["mid_dv_max"] - df["dv_g2g"]).astype(np.float32)
    df["prof_ratio_1_4p5"] = (df["prof_sh_1km"] / np.maximum(df["prof_sh_4p5km"], 1.5)).astype(np.float32)
    df["prof_ratio_2p5_4p5"] = (df["prof_sh_2p5km"] / np.maximum(df["prof_sh_4p5km"], 1.5)).astype(np.float32)
    df["prof_max_sh"] = np.fmax(np.fmax(df["prof_sh_1km"], df["prof_sh_2p5km"]), df["prof_sh_4p5km"]).astype(np.float32)
    df["prof_mean_sh"] = np.nanmean(df[["prof_sh_1km","prof_sh_2p5km","prof_sh_4p5km"]].to_numpy(dtype=np.float32), axis=1)

    # 4. 90m DEM downstream terrain
    ter = np.load(CACHE_V2 / "terrain_mrms_grid.npz")
    t_res = sample_terrain_batch(df["lat"].to_numpy(dtype=np.float64), df["lon"].to_numpy(dtype=np.float64), ux, uy, ter)
    for k, arr in t_res.items(): df[k] = arr

    # 5. Load official SPC tornadoes 2017-2023 ONLY & label tight live-anchored cones!
    spc = pd.read_csv("/workspace/tornado-research/1950-2025_actual_tornadoes.csv", low_memory=False)
    spc = spc[(spc["yr"] >= 2017) & (spc["yr"] <= 2023)].copy()
    spc = spc[(spc["slat"] >= 29.0) & (spc["slat"] <= 37.8) & (spc["slon"] >= -93.0) & (spc["slon"] <= -83.8)].copy()
    spc["ts_utc"] = pd.to_datetime(spc["date"] + " " + spc["time"], errors="coerce") + pd.Timedelta(hours=6)
    spc = spc[spc["ts_utc"].notna()].copy()
    spc["ts_utc"] = spc["ts_utc"].dt.tz_localize("UTC")
    spc["tor_id"] = np.arange(len(spc), dtype=np.int32)
    spc_t0 = spc["ts_utc"].dt.as_unit("s").astype("int64").to_numpy()
    spc_dur = np.clip(spc["len"].fillna(1.0).to_numpy(dtype=np.float64) * 1.60934 / 0.015, 120.0, 7200.0)
    spc_t1 = spc_t0 + spc_dur
    spc["ts_end"] = pd.to_datetime(spc_t1, unit="s", utc=True)
    spc.to_parquet(CACHE / "spc_tier1_2017_2023.parquet", index=False)

    slat = spc["slat"].to_numpy(dtype=np.float64); slon = spc["slon"].to_numpy(dtype=np.float64)
    elat = np.where(np.isfinite(spc["elat"].to_numpy()) & (spc["elat"].to_numpy() > 20), spc["elat"].to_numpy(), slat)
    elon = np.where(np.isfinite(spc["elon"].to_numpy()) & (spc["elon"].to_numpy() < -70), spc["elon"].to_numpy(), slon)
    smag = spc["mag"].fillna(-9).to_numpy(dtype=np.int32)
    sid_arr = spc["tor_id"].to_numpy(dtype=np.int32)

    L_30 = np.clip(spd_cl * 1.8, 15.0, 58.0).astype(np.float32)
    df["L_30"] = L_30
    df["cone30_area_km2"] = np.array([cone_area_km2(float(l)) for l in L_30], dtype=np.float32)

    n = len(df)
    y_pre30 = np.zeros(n, dtype=np.int8)
    y_any30 = np.zeros(n, dtype=np.int8)
    y_ef2_30 = np.zeros(n, dtype=np.int8)
    ts_all = df["ts_utc_s"].to_numpy(dtype=np.float64)
    lats_all = df["lat"].to_numpy(dtype=np.float64)
    lons_all = df["lon"].to_numpy(dtype=np.float64)
    for i in range(n):
        t = ts_all[i]
        m_t = (spc_t1 > t) & (spc_t0 <= t + 1800.0)
        if not m_t.any(): continue
        idxs = np.where(m_t)[0]
        la0, lo0 = lats_all[i], lons_all[i]
        uxi, uyi = float(ux[i]), float(uy[i])
        pxi, pyi = -uyi, uxi
        l30 = float(L_30[i])
        cl = math.cos(math.radians(la0))
        # Check start point and 5 sample points along track
        for ti in idxs:
            dx_s = (slon[ti] - lo0) * 111.320 * cl
            dy_s = (slat[ti] - la0) * 111.132
            if abs(dx_s) > 85 or abs(dy_s) > 85: continue
            al_s = dx_s * uxi + dy_s * uyi
            cr_s = dx_s * pxi + dy_s * pyi
            hit = bool(cone_contains_pt(al_s, cr_s, l30))
            if not hit:
                # Track midpoint/end overlap for ongoing tornadoes
                dx_e = (elon[ti] - lo0) * 111.320 * cl
                dy_e = (elat[ti] - la0) * 111.132
                for fr in (0.25, 0.5, 0.75, 1.0):
                    dx_f = dx_s + fr * (dx_e - dx_s)
                    dy_f = dy_s + fr * (dy_e - dy_s)
                    if cone_contains_pt(dx_f*uxi + dy_f*uyi, dx_f*pxi + dy_f*pyi, l30):
                        hit = True; break
            if hit:
                y_any30[i] = 1
                if spc_t0[ti] > t:
                    y_pre30[i] = 1
                if smag[ti] >= 2:
                    y_ef2_30[i] = 1

    df["y_any30"] = y_any30
    df["y_pre30"] = y_pre30
    df["y_ef2_30"] = y_ef2_30
    out_pq = CACHE / "tracked_tier1_v7b.parquet"
    df.to_parquet(out_pq, index=False)
    print(f"DONE ({time.time()-t0:.1f}s): {out_pq} | shape={df.shape} | tracks={df['track_id'].nunique()} | y_any30={int(y_any30.sum())} ({100*y_any30.mean():.2f}%) | y_pre30={int(y_pre30.sum())} ({100*y_pre30.mean():.2f}%) | y_ef2_30={int(y_ef2_30.sum())}", flush=True)

if __name__ == "__main__":
    main()