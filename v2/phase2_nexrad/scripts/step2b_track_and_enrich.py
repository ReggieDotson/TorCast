"""
Step 2b: Live Scan-to-Scan Couplet Tracking + 2-min GOES GLM Lightning Jump
         + HRRR/SRH05 Environment + 90m DEM Downstream Terrain + Tight Cone Targets.

Strictly causal (every feature uses ONLY data with timestamp <= t_scan).
Strictly separates pre-touchdown targets (t_start > t_scan) from ongoing-track targets.
Strictly excludes NLCD/urban/population/lat/lon/cell_idx from feature sets.
"""
import os, sys, json, time, math, glob
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, LineString
from rasterio.features import rasterize
from rasterio.transform import from_origin
from scipy.optimize import linear_sum_assignment

CACHE_P2 = Path('/workspace/tornado-research/torcast_v2_phase2/cache')
CACHE_V2 = Path('/workspace/tornado-research/torcast_v2/cache')
RAW_DIR = CACHE_P2 / 'scans_raw'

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

# Tight cone geometry defaults (anchored DIRECTLY on live 0.5 deg velocity couplet!)
# Half-widths: w0=5.0 km -> w1=8.0 km for 0-30m (median ~400-550 km^2 vs NWS 1,043 km^2!)
CONE30_W0, CONE30_W1 = 5.0, 8.0
CONE30_BACK_KM = 4.0  # slight upstream safety buffer for 1-2 km centroid jitter
CONE45_W0, CONE45_W1 = 5.5, 10.0
CONE45_BACK_KM = 4.0

def latlon_to_xy(lat, lon, lat0, lon0):
    return (lon - lon0) * 111.320 * math.cos(math.radians(lat0)), (lat - lat0) * 111.132

def cone_contains_pt(along_km, cross_km, L_km, w0, w1, back_km=4.0):
    """Trapezoidal storm-relative cone check (vectorized)."""
    ok_a = (along_km >= -back_km) & (along_km <= L_km)
    frac = np.clip(np.maximum(along_km, 0.0) / max(L_km, 1.0), 0.0, 1.0)
    hw = w0 + (w1 - w0) * frac
    return ok_a & (np.abs(cross_km) <= hw)

def cone_area_km2(L_km, w0, w1, back_km=4.0):
    """Exact area of cone = back rectangle (2*w0*back_km) + forward trapezoid ((w0+w1)*L_km)."""
    return 2.0 * w0 * back_km + (w0 + w1) * L_km

def load_env_caches():
    hrrr_map, srh_map = {}, {}
    for hp in ['/workspace/tornado-research/phase1b/cache/hrrr_features_7k.npz',
               '/workspace/tornado-research/final_test_2024_2025/cache/hrrr_features_test.npz']:
        z = np.load(hp, allow_pickle=True)
        names = list(z['feature_names'])
        if '__cols__' not in hrrr_map:
            hrrr_map['__cols__'] = [(fn, names.index(fn)) for fn in HRRR_KEEP]
        arr, hidx = z['features'], z['hour_idx']
        for i, h in enumerate(hidx):
            hrrr_map[int(h)] = arr[i]
    for sp in ['/workspace/tornado-research/phase4/cache/srh05_hrrr_7k.npz',
               '/workspace/tornado-research/final_test_2024_2025/cache/srh05_hrrr_test.npz']:
        z = np.load(sp, allow_pickle=True)
        names = list(z['feature_names'])
        if '__cols__' not in srh_map:
            srh_map['__cols__'] = [(fn, names.index(fn)) for fn in SRH_KEEP]
            srh_map['__u_idx__'] = names.index('s5_ustm')
            srh_map['__v_idx__'] = names.index('s5_vstm')
        arr, hidx = z['features'], z['hour_idx']
        for i, h in enumerate(hidx):
            srh_map[int(h)] = arr[i]
    return hrrr_map, srh_map

def build_glm_index():
    m = {}
    for gd in ['/workspace/tornado-research/phase4/cache/glm_hours',
               '/workspace/tornado-research/final_test_2024_2025/cache/glm_hours']:
        for f in os.listdir(gd):
            if f.startswith('glm_') and f.endswith('.npz'):
                m[f[4:14]] = os.path.join(gd, f)
    return m

def load_glm_for_window(t_min_s, t_max_s, glm_map, cache_mem):
    """Load all sub-second GLM flashes needed for [t_min_s - 20m, t_max_s] as sorted arrays."""
    h0 = int((t_min_s - 1200) // 3600)
    h1 = int(t_max_s // 3600)
    chunks = []
    avail_hrs = set()
    for h_ep in range(h0, h1 + 1):
        dt = datetime.fromtimestamp(h_ep * 3600, tz=timezone.utc)
        tag = dt.strftime('%Y%m%d%H')
        if tag in cache_mem:
            arr = cache_mem[tag]
            if arr is not None:
                avail_hrs.add(h_ep)
                if len(arr): chunks.append(arr)
            continue
        p = glm_map.get(tag)
        if p and os.path.exists(p):
            try:
                f = np.load(p)['flashes']
                if f.shape[0] > 0:
                    abs_t = (h_ep * 3600.0) + f[:, 0].astype(np.float64)
                    # [ts, lat, lon, energy, area]
                    arr = np.column_stack([abs_t, f[:, 1], f[:, 2], f[:, 3], f[:, 4]]).astype(np.float64)
                else:
                    arr = np.zeros((0, 5), dtype=np.float64)
                cache_mem[tag] = arr
                avail_hrs.add(h_ep)
                if len(arr): chunks.append(arr)
            except Exception:
                cache_mem[tag] = None
        else:
            cache_mem[tag] = None
    if len(cache_mem) > 48:
        for k in list(cache_mem.keys())[:24]:
            cache_mem.pop(k, None)
    if not chunks:
        return np.zeros((0, 5), dtype=np.float64), avail_hrs
    F = np.concatenate(chunks, axis=0)
    F = F[np.argsort(F[:, 0])]
    return F, avail_hrs

def compute_glm_feats_for_cut(cut_ts, lats, lons, F, avail_hrs):
    """Exact 2-minute Schultz-style 2-sigma lightning jump + 6m/14m rates for every couplet in cut."""
    n = len(lats)
    out_keys = [
        'glm_avail', 'glm_cnt2_18', 'glm_cnt6_18', 'glm_cnt14_18',
        'glm_cnt6_10', 'glm_cnt14_30',
        'glm_rate2_prev', 'glm_dfrdt_2m', 'glm_sigma_2m', 'glm_lj_ratio_2m',
        'glm_lj_2sig', 'glm_lj_3sig',
        'glm_dfrdt_6m', 'glm_lj_ratio_6m',
        'glm_en_max14', 'glm_area_mean14', 'glm_accel_2m',
    ]
    res = {k: np.full(n, np.nan, dtype=np.float32) for k in out_keys}
    h_cur = int(cut_ts // 3600)
    h_prev = int((cut_ts - 960.0) // 3600)
    av = 1.0 if (h_cur in avail_hrs and h_prev in avail_hrs) else 0.0
    res['glm_avail'][:] = av
    if av == 0.0:
        return res
    # Slice strictly causal flashes in (cut_ts - 960s, cut_ts] (16 min = 8 x 2-min bins)
    i0 = np.searchsorted(F[:, 0], cut_ts - 960.0, side='right')
    i1 = np.searchsorted(F[:, 0], cut_ts, side='right')
    sub = F[i0:i1]
    if len(sub) == 0:
        for k in ['glm_cnt2_18','glm_cnt6_18','glm_cnt14_18','glm_cnt6_10','glm_cnt14_30','glm_rate2_prev','glm_dfrdt_2m','glm_lj_ratio_2m','glm_lj_2sig','glm_lj_3sig','glm_dfrdt_6m','glm_lj_ratio_6m','glm_accel_2m']:
            res[k][:] = 0.0
        res['glm_sigma_2m'][:] = 0.5
        return res

    ft = sub[:, 0]; fla = sub[:, 1]; flo = sub[:, 2]; fen = sub[:, 3]; far = sub[:, 4]
    # Bin index 0..7 where bin 7 = [cut_ts-120, cut_ts], bin 6 = [cut_ts-240, cut_ts-120], etc.
    bins = np.clip(np.floor((ft - (cut_ts - 960.0)) / 120.0).astype(np.int32), 0, 7)

    for i in range(n):
        la, lo = float(lats[i]), float(lons[i])
        dx = (flo - lo) * 111.320 * math.cos(math.radians(la))
        dy = (fla - la) * 111.132
        d2 = dx*dx + dy*dy
        m18 = d2 <= 324.0  # 18 km
        m10 = d2 <= 100.0  # 10 km
        m30 = d2 <= 900.0  # 30 km
        if m18.any():
            bc = np.bincount(bins[m18], minlength=8).astype(np.float64)
            # Rates in flashes/min
            r2 = bc / 2.0
            c2 = float(bc[7])
            c6 = float(bc[5:8].sum())
            c14 = float(bc[1:8].sum())
            dfrdt_seq = (r2[1:] - r2[:-1]) / 2.0  # 7 values: indices 0..6, index 6 = last 2m vs prev 2m
            dfrdt_now = float(dfrdt_seq[6])
            dfrdt_prev = float(dfrdt_seq[5])
            sig = float(np.std(dfrdt_seq[:6], ddof=1)) if np.std(dfrdt_seq[:6]) > 0 else 0.0
            sig_eff = max(sig, 0.5)
            lj_r = dfrdt_now / sig_eff
            # Schultz-style: flash rate >= 10 fl/min (20 fl/2min) OR continuous ratio
            lj2 = 1.0 if (dfrdt_now > 2.0 * sig_eff and r2[7] >= 5.0) else 0.0
            lj3 = 1.0 if (dfrdt_now > 3.0 * sig_eff and r2[7] >= 5.0) else 0.0
            # 6-min comparison: [t-6,t] vs [t-12,t-6]
            r6_now = bc[5:8].sum() / 6.0
            r6_prv = bc[2:5].sum() / 6.0
            d6 = (r6_now - r6_prv) / 6.0
            lj6 = d6 / max(sig, 0.3)

            res['glm_cnt2_18'][i] = c2
            res['glm_cnt6_18'][i] = c6
            res['glm_cnt14_18'][i] = c14
            res['glm_rate2_prev'][i] = float(r2[6])
            res['glm_dfrdt_2m'][i] = dfrdt_now
            res['glm_sigma_2m'][i] = sig_eff
            res['glm_lj_ratio_2m'][i] = lj_r
            res['glm_lj_2sig'][i] = lj2
            res['glm_lj_3sig'][i] = lj3
            res['glm_dfrdt_6m'][i] = d6
            res['glm_lj_ratio_6m'][i] = lj6
            res['glm_accel_2m'][i] = dfrdt_now - dfrdt_prev
            res['glm_en_max14'][i] = float(np.max(fen[m18 & (bins >= 1)])) if (m18 & (bins >= 1)).any() else 0.0
            res['glm_area_mean14'][i] = float(np.mean(far[m18 & (bins >= 1)])) if (m18 & (bins >= 1)).any() else 0.0
        else:
            for k in ['glm_cnt2_18','glm_cnt6_18','glm_cnt14_18','glm_rate2_prev','glm_dfrdt_2m','glm_lj_ratio_2m','glm_lj_2sig','glm_lj_3sig','glm_dfrdt_6m','glm_lj_ratio_6m','glm_accel_2m']:
                res[k][i] = 0.0
            res['glm_sigma_2m'][i] = 0.5
        res['glm_cnt6_10'][i] = float((m10 & (bins >= 5)).sum())
        res['glm_cnt14_30'][i] = float((m30 & (bins >= 1)).sum())
    return res

def sample_terrain_batch(lats, lons, uxs, uys, ter):
    """Vectorized 90m-derived terrain sampling along live storm motion (ux, uy)."""
    elev = ter['elev']; slope = ter['slope_deg']; relief = ter['local_relief']
    tri = ter['tri_2km']; tpi10 = ter['tpi_10km']; tpi25 = ter['tpi_25km']
    gx = ter['grad_x_5km']; gy = ter['grad_y_5km']
    px, py = -uys, uxs
    c_swath = np.array([-5.0, -2.5, 0.0, 2.5, 5.0], dtype=np.float32)

    def get_band(arr, s_list, agg='mean'):
        s_arr = np.array(s_list, dtype=np.float32)
        # shapes: (N, S, C)
        dlat = (s_arr[None, :, None] * uys[:, None, None] + c_swath[None, None, :] * py[:, None, None]) / 111.132
        dlon = (s_arr[None, :, None] * uxs[:, None, None] + c_swath[None, None, :] * px[:, None, None]) / (111.320 * np.cos(np.radians(lats[:, None, None])))
        rr = np.rint((LAT0_SUB - (lats[:, None, None] + dlat)) / DJ).astype(np.int32)
        cc = np.rint(((lons[:, None, None] + dlon) - LON0_SUB) / DI).astype(np.int32)
        ok = (rr >= 0) & (rr < NY) & (cc >= 0) & (cc < NX)
        rr = np.clip(rr, 0, NY - 1); cc = np.clip(cc, 0, NX - 1)
        vals = arr[rr, cc].reshape(len(lats), -1)
        ok_f = ok.reshape(len(lats), -1) & np.isfinite(vals)
        vals = np.where(ok_f, vals, np.nan)
        with np.errstate(all='ignore'):
            if agg == 'mean': out = np.nanmean(vals, axis=1)
            elif agg == 'max': out = np.nanmax(vals, axis=1)
            elif agg == 'min': out = np.nanmin(vals, axis=1)
        return out.astype(np.float32)

    e_up = get_band(elev, [-12, -6], 'mean')
    e_here = get_band(elev, [-2, 0, 2], 'mean')
    e_dn15 = get_band(elev, [5, 10, 15], 'mean')
    e_dn30 = get_band(elev, [15, 20, 25, 30], 'mean')
    # Gradients along motion
    s_dn = np.array([5, 10, 15, 20, 25, 30], dtype=np.float32)
    dlat = (s_dn[None, :, None] * uys[:, None, None] + c_swath[None, None, :] * py[:, None, None]) / 111.132
    dlon = (s_dn[None, :, None] * uxs[:, None, None] + c_swath[None, None, :] * px[:, None, None]) / (111.320 * np.cos(np.radians(lats[:, None, None])))
    rr = np.clip(np.rint((LAT0_SUB - (lats[:, None, None] + dlat)) / DJ).astype(np.int32), 0, NY - 1)
    cc = np.clip(np.rint(((lons[:, None, None] + dlon) - LON0_SUB) / DI).astype(np.int32), 0, NX - 1)
    gxv = gx[rr, cc].reshape(len(lats), -1)
    gyv = gy[rr, cc].reshape(len(lats), -1)
    with np.errstate(all='ignore'):
        g_along = np.nanmean(gxv * uxs[:, None] + gyv * uys[:, None], axis=1).astype(np.float32)
        g_cross = np.nanmean(np.abs(gxv * uys[:, None] - gyv * uxs[:, None]), axis=1).astype(np.float32)

    return {
        'ter_elev_up': e_up,
        'ter_elev_here': e_here,
        'ter_elev_dn15': e_dn15,
        'ter_elev_dn30': e_dn30,
        'ter_delev_dn15': (e_dn15 - e_here).astype(np.float32),
        'ter_delev_dn30': (e_dn30 - e_here).astype(np.float32),
        'ter_delev_total': (e_dn30 - e_up).astype(np.float32),
        'ter_slope_mean_dn': get_band(slope, [5, 10, 15, 20, 25, 30], 'mean'),
        'ter_slope_max_dn': get_band(slope, [5, 10, 15, 20, 25, 30], 'max'),
        'ter_relief_max_dn': get_band(relief, [5, 10, 15, 20, 25, 30], 'max'),
        'ter_tri_mean_dn': get_band(tri, [5, 10, 15, 20, 25, 30], 'mean'),
        'ter_tpi10_here': get_band(tpi10, [-2, 0, 2], 'mean'),
        'ter_tpi10_dn': get_band(tpi10, [5, 10, 15, 20, 25, 30], 'mean'),
        'ter_tpi10_min_dn': get_band(tpi10, [5, 10, 15, 20, 25, 30], 'min'),
        'ter_tpi25_dn': get_band(tpi25, [5, 10, 15, 20, 25, 30], 'mean'),
        'ter_grad_along_dn': g_along,
        'ter_grad_cross_dn': g_cross,
    }

def track_stream(df_stream, hrrr_u_init, hrrr_v_init):
    """
    Live causal Hungarian scan-to-scan velocity-couplet tracker across a continuous radar stream.
    Computes track_id, live motion (u_ms, v_ms), track age, persistence, and 5m/12m trends.
    """
    df = df_stream.sort_values(['ts_utc_s', 'az_sh_max'], ascending=[True, False]).reset_index(drop=True)
    n = len(df)
    track_ids = np.full(n, -1, dtype=np.int32)
    age_min = np.zeros(n, dtype=np.float32)
    n_scans = np.ones(n, dtype=np.int32)
    u_live = np.zeros(n, dtype=np.float32)
    v_live = np.zeros(n, dtype=np.float32)
    has_live_motion = np.zeros(n, dtype=np.int8)

    # Trend columns
    trend_cols = ['v_rot_cyc', 'dv_g2g', 'az_sh_max', 'ref_max_4', 'zdr_p95_12', 'zdr_area35', 'kdp_p95_12', 'll_mid_ratio', 'cc_min_3', 'tds_score']
    vals_mat = df[trend_cols].to_numpy(dtype=np.float32)
    d5_mat = np.full((n, len(trend_cols)), np.nan, dtype=np.float32)
    d12_mat = np.full((n, len(trend_cols)), np.nan, dtype=np.float32)
    peak_so_far = np.copy(vals_mat)  # max for positive metrics, min for cc_min_3
    cc_idx = trend_cols.index('cc_min_3')
    pers_dv18 = np.zeros(n, dtype=np.float32)
    pers_sh6 = np.zeros(n, dtype=np.float32)
    pers_sh10 = np.zeros(n, dtype=np.float32)
    dv_g2g_arr = df['dv_g2g'].to_numpy(dtype=np.float32)
    sh_arr = df['az_sh_max'].to_numpy(dtype=np.float32)
    lats = df['lat'].to_numpy(dtype=np.float64)
    lons = df['lon'].to_numpy(dtype=np.float64)
    ts_arr = df['ts_utc_s'].to_numpy(dtype=np.float64)

    next_tid = 0
    # active tracks: tid -> history list of (ts, lat, lon, row_idx)
    active = {}

    cut_ts_list = df['ts_utc_s'].unique()
    cut_groups = df.groupby('ts_utc_s', sort=True).indices

    for ts in cut_ts_list:
        r_idxs = cut_groups[ts]
        # Prune stale tracks > 15 min old
        stale = [tid for tid, hist in active.items() if (ts - hist[-1][0]) > 900.0]
        for tid in stale:
            del active[tid]

        if not active:
            for ri in r_idxs:
                tid = next_tid; next_tid += 1
                track_ids[ri] = tid
                u_live[ri] = hrrr_u_init[ri]
                v_live[ri] = hrrr_v_init[ri]
                pers_dv18[ri] = 1.0 if dv_g2g_arr[ri] >= 18.0 else 0.0
                pers_sh6[ri] = 1.0 if sh_arr[ri] >= 6.0 else 0.0
                pers_sh10[ri] = 1.0 if sh_arr[ri] >= 10.0 else 0.0
                active[tid] = [(ts, lats[ri], lons[ri], ri)]
            continue

        tids = list(active.keys())
        pred_lat = np.zeros(len(tids))
        pred_lon = np.zeros(len(tids))
        last_ts = np.zeros(len(tids))
        est_uv = []
        for j, tid in enumerate(tids):
            hist = active[tid]
            t_l, la_l, lo_l, ri_l = hist[-1]
            dt = ts - t_l
            last_ts[j] = t_l
            # Estimate velocity from up to last 18 min of track history (weighted least / endpoint)
            if len(hist) >= 2:
                # pick earliest point within last 18 min (at least 2.5 min earlier)
                t0_h, la0_h, lo0_h, _ = hist[0]
                for h_item in hist:
                    if (t_l - h_item[0]) <= 1080.0:
                        t0_h, la0_h, lo0_h, _ = h_item
                        break
                span = t_l - t0_h
                if span >= 120.0:
                    dx_h, dy_h = latlon_to_xy(la_l, lo_l, la0_h, lo0_h)
                    um = float(np.clip(dx_h * 1000.0 / span, -35.0, 45.0))
                    vm = float(np.clip(dy_h * 1000.0 / span, -35.0, 45.0))
                    # Smooth with HRRR only when track is very young (< 7 min)
                    w_live = min(1.0, span / 420.0)
                    u_e = w_live * um + (1.0 - w_live) * float(hrrr_u_init[ri_l])
                    v_e = w_live * vm + (1.0 - w_live) * float(hrrr_v_init[ri_l])
                else:
                    u_e, v_e = float(hrrr_u_init[ri_l]), float(hrrr_v_init[ri_l])
            else:
                u_e, v_e = float(hrrr_u_init[ri_l]), float(hrrr_v_init[ri_l])
            est_uv.append((u_e, v_e))
            pred_lat[j] = la_l + (v_e * dt / 1000.0) / 111.132
            pred_lon[j] = lo_l + (u_e * dt / 1000.0) / (111.320 * math.cos(math.radians(la_l)))

        # Cost matrix (distance km between predicted track position and new couplet)
        cost = np.zeros((len(r_idxs), len(tids)), dtype=np.float64)
        for i_r, ri in enumerate(r_idxs):
            dx = (lons[ri] - pred_lon) * 111.320 * np.cos(np.radians(lats[ri]))
            dy = (lats[ri] - pred_lat) * 111.132
            cost[i_r] = np.hypot(dx, dy)
        # Allow matching slightly further when gap dt is larger (max 11 km for 3.5m, up to 18 km for 12m)
        row_ind, col_ind = linear_sum_assignment(cost)
        matched_rows = set()
        for ir, ic in zip(row_ind, col_ind):
            dt_m = (ts - last_ts[ic]) / 60.0
            max_d = min(18.0, 8.5 + 0.8 * max(0.0, dt_m))
            if cost[ir, ic] <= max_d:
                ri = r_idxs[ir]
                tid = tids[ic]
                hist = active[tid]
                track_ids[ri] = tid
                matched_rows.add(ri)
                # Update live velocity using current match too!
                hist.append((ts, lats[ri], lons[ri], ri))
                if len(hist) > 16:
                    hist[:] = hist[-16:]
                t0_h, la0_h, lo0_h, _ = hist[0]
                for h_item in hist:
                    if (ts - h_item[0]) <= 900.0:
                        t0_h, la0_h, lo0_h, _ = h_item
                        break
                span = ts - t0_h
                if span >= 120.0:
                    dx_h, dy_h = latlon_to_xy(lats[ri], lons[ri], la0_h, lo0_h)
                    um = float(np.clip(dx_h * 1000.0 / span, -35.0, 45.0))
                    vm = float(np.clip(dy_h * 1000.0 / span, -35.0, 45.0))
                    # Only blend with HRRR when span < 6 min
                    w_l = min(1.0, span / 360.0)
                    u_live[ri] = w_l * um + (1.0 - w_l) * float(hrrr_u_init[ri])
                    v_live[ri] = w_l * vm + (1.0 - w_l) * float(hrrr_v_init[ri])
                    has_live_motion[ri] = 1
                else:
                    u_live[ri] = hrrr_u_init[ri]
                    v_live[ri] = hrrr_v_init[ri]
                # Track age & persistence
                ri_prev = hist[-2][3]
                age_min[ri] = age_min[ri_prev] + float(dt_m)
                n_scans[ri] = n_scans[ri_prev] + 1
                pers_dv18[ri] = pers_dv18[ri_prev] + (1.0 if dv_g2g_arr[ri] >= 18.0 else 0.0)
                pers_sh6[ri] = pers_sh6[ri_prev] + (1.0 if sh_arr[ri] >= 6.0 else 0.0)
                pers_sh10[ri] = pers_sh10[ri_prev] + (1.0 if sh_arr[ri] >= 10.0 else 0.0)
                # Peak so far
                for ci_m in range(len(trend_cols)):
                    if ci_m == cc_idx:
                        vals_p = [vals_mat[ri, ci_m], peak_so_far[ri_prev, ci_m]]
                        vals_p = [x for x in vals_p if np.isfinite(x)]
                        peak_so_far[ri, ci_m] = min(vals_p) if vals_p else np.nan
                    else:
                        vals_p = [vals_mat[ri, ci_m], peak_so_far[ri_prev, ci_m]]
                        vals_p = [x for x in vals_p if np.isfinite(x)]
                        peak_so_far[ri, ci_m] = max(vals_p) if vals_p else np.nan

                # 5-min trend: closest past scan >= 2.5 min ago (<= 9 min ago)
                # 12-min trend: closest past scan >= 8 min ago (<= 18 min ago)
                best5 = best12 = None
                for h_ts, _, _, h_ri in reversed(hist[:-1]):
                    lag = (ts - h_ts) / 60.0
                    if best5 is None and 2.5 <= lag <= 9.0:
                        best5 = (h_ri, lag)
                    if best12 is None and 8.0 <= lag <= 18.0:
                        best12 = (h_ri, lag)
                if best5 is not None:
                    h_ri, lag = best5
                    d5_mat[ri] = (vals_mat[ri] - vals_mat[h_ri]) * (5.0 / lag)
                if best12 is not None:
                    h_ri, lag = best12
                    d12_mat[ri] = (vals_mat[ri] - vals_mat[h_ri]) * (12.0 / lag)

        # Unmatched rows start new tracks
        for ri in r_idxs:
            if ri not in matched_rows:
                tid = next_tid; next_tid += 1
                track_ids[ri] = tid
                u_live[ri] = hrrr_u_init[ri]
                v_live[ri] = hrrr_v_init[ri]
                pers_dv18[ri] = 1.0 if dv_g2g_arr[ri] >= 18.0 else 0.0
                pers_sh6[ri] = 1.0 if sh_arr[ri] >= 6.0 else 0.0
                pers_sh10[ri] = 1.0 if sh_arr[ri] >= 10.0 else 0.0
                active[tid] = [(ts, lats[ri], lons[ri], ri)]

    df['track_id_local'] = track_ids
    df['age_min'] = age_min
    df['n_scans'] = n_scans
    df['u_live_ms'] = u_live
    df['v_live_ms'] = v_live
    df['has_live_motion'] = has_live_motion
    df['pers_dv18'] = pers_dv18
    df['pers_sh6'] = pers_sh6
    df['pers_sh10'] = pers_sh10
    for ci_m, cname in enumerate(trend_cols):
        df[f'd5_{cname}'] = d5_mat[:, ci_m]
        df[f'd12_{cname}'] = d12_mat[:, ci_m]
        df[f'pk_{cname}'] = peak_so_far[:, ci_m]
    return df

def main():
    t0 = time.time()
    files = sorted(glob.glob(str(RAW_DIR / '*.parquet')))
    print(f"Loading {len(files)} raw scan parquet files...", flush=True)
    dfs = [pd.read_parquet(f) for f in files]
    dfs = [d for d in dfs if len(d) > 0]
    df_all = pd.concat(dfs, ignore_index=True)
    print(f"Loaded {len(df_all)} raw couplet detections across {df_all['day'].nunique()} days, {df_all['radar'].nunique()} radars ({time.time()-t0:.1f}s)", flush=True)

    # Deduplicate overlapping midnight-crossing scans per radar
    df_all = df_all.drop_duplicates(subset=['radar', 'scan_key', 'ts_utc_s', 'lat', 'lon']).reset_index(drop=True)

    # 1. Load domain polygon mask & 263-cell HRRR lookup grid
    grid_df = pd.read_parquet('/workspace/tornado-research/phase1/data/grid_cells.parquet')
    gdf_4326 = gpd.read_file('/workspace/tornado-research/phase1/data/grid_cells.geojson')
    dom_4326 = gdf_4326.geometry.union_all()
    tf = from_origin(LON0_SUB, LAT0_SUB, DI, DJ)
    dom_mask_grid = rasterize([(dom_4326, 1)], out_shape=(NY, NX), transform=tf, fill=0, dtype=np.uint8).astype(bool)
    cell_lat = grid_df['center_lat'].to_numpy(dtype=np.float64)
    cell_lon = grid_df['center_lon'].to_numpy(dtype=np.float64) * COS_LAT_REF

    # Map every detection to nearest 40km HRRR cell (for env lookup ONLY, never a model feature!)
    q_lat = df_all['lat'].to_numpy(dtype=np.float64)
    q_lon = df_all['lon'].to_numpy(dtype=np.float64) * COS_LAT_REF
    cell_idx = np.empty(len(df_all), dtype=np.int32)
    for b0 in range(0, len(df_all), 20000):
        b1 = min(len(df_all), b0 + 20000)
        d2 = (q_lat[b0:b1, None] - cell_lat[None, :])**2 + (q_lon[b0:b1, None] - cell_lon[None, :])**2
        cell_idx[b0:b1] = np.argmin(d2, axis=1)

    # Check domain membership of couplet center
    rr_d = np.rint((LAT0_SUB - df_all['lat'].to_numpy()) / DJ).astype(np.int32)
    cc_d = np.rint((df_all['lon'].to_numpy() - LON0_SUB) / DI).astype(np.int32)
    in_ok = (rr_d >= 0) & (rr_d < NY) & (cc_d >= 0) & (cc_d < NX)
    in_dom = np.zeros(len(df_all), dtype=bool)
    in_dom[in_ok] = dom_mask_grid[rr_d[in_ok], cc_d[in_ok]]
    df_all['in_domain'] = in_dom

    # 2. Load HRRR & SRH05 env caches and join by exact causal UTC hour (floor to hour <= t_scan)
    print("Joining HRRR & SRH05 environments...", flush=True)
    hrrr_map, srh_map = load_env_caches()
    epoch_2015 = int(HOURS[0].timestamp())
    h_idx_arr = ((df_all['ts_utc_s'].to_numpy(dtype=np.float64) - epoch_2015) // 3600).astype(np.int64)
    # Prepare arrays
    h_cols = hrrr_map['__cols__']
    s_cols = srh_map['__cols__']
    u_si, v_si = srh_map['__u_idx__'], srh_map['__v_idx__']
    H_mat = np.full((len(df_all), len(h_cols)), np.nan, dtype=np.float32)
    S_mat = np.full((len(df_all), len(s_cols)), np.nan, dtype=np.float32)
    hrrr_u = np.full(len(df_all), 12.0, dtype=np.float32)
    hrrr_v = np.full(len(df_all), 6.0, dtype=np.float32)
    for h_u in np.unique(h_idx_arr):
        m = (h_idx_arr == h_u)
        c_m = cell_idx[m]
        # Try exact hour, fallback -1h (strictly causal <= t_scan!)
        ha = hrrr_map.get(int(h_u))
        if ha is None:
            ha = hrrr_map.get(int(h_u - 1))
        if ha is not None:
            idxs = [ci for _, ci in h_cols]
            H_mat[m] = ha[c_m][:, idxs]
        sa = srh_map.get(int(h_u))
        if sa is None:
            sa = srh_map.get(int(h_u - 1))
        if sa is not None:
            idxs = [ci for _, ci in s_cols]
            S_mat[m] = sa[c_m][:, idxs]
            uv = sa[c_m][:, [u_si, v_si]]
            ok_u = np.isfinite(uv[:, 0]) & np.isfinite(uv[:, 1])
            hrrr_u[m] = np.where(ok_u, uv[:, 0], 12.0)
            hrrr_v[m] = np.where(ok_u, uv[:, 1], 6.0)
    for i, (fn, _) in enumerate(h_cols):
        df_all[fn] = H_mat[:, i]
    for i, (fn, _) in enumerate(s_cols):
        df_all[fn] = S_mat[:, i]
    df_all['_hrrr_u'] = hrrr_u
    df_all['_hrrr_v'] = hrrr_v
    print(f"Env join done ({time.time()-t0:.1f}s); STP valid frac={df_all['h_stp_max'].notna().mean():.3f}, SRH05 valid frac={df_all['s5_srh05_max'].notna().mean():.3f}", flush=True)

    # 3. Live scan-to-scan tracking grouped by (split, radar, contiguous_time_gap<=2h)
    print("Running live scan-to-scan couplet tracking...", flush=True)
    tracked_parts = []
    global_tid_offset = 0
    for (sp, rad), g in df_all.groupby(['split', 'radar'], sort=True):
        g = g.sort_values('ts_utc_s').reset_index(drop=True)
        # Split into contiguous streams wherever scan gap > 2 hours
        gaps = np.diff(g['ts_utc_s'].to_numpy(), prepend=g['ts_utc_s'].iloc[0])
        stream_id = np.cumsum(gaps > 7200.0)
        for sid, gs in g.groupby(stream_id):
            gs_t = track_stream(gs, gs['_hrrr_u'].to_numpy(), gs['_hrrr_v'].to_numpy())
            gs_t['track_id'] = f"{sp}_{rad}_{global_tid_offset}_" + gs_t['track_id_local'].astype(str)
            global_tid_offset += 1
            tracked_parts.append(gs_t)
    df = pd.concat(tracked_parts, ignore_index=True)
    df = df.drop(columns=['track_id_local', '_hrrr_u', '_hrrr_v'])

    # Derived live motion features
    spd = np.hypot(df['u_live_ms'].to_numpy(), df['v_live_ms'].to_numpy()).astype(np.float32)
    spd_cl = np.clip(spd, 4.0, 35.0)
    ux = np.where(spd > 0.5, df['u_live_ms'].to_numpy() / np.maximum(spd, 0.5), 0.894).astype(np.float32)
    uy = np.where(spd > 0.5, df['v_live_ms'].to_numpy() / np.maximum(spd, 0.5), 0.447).astype(np.float32)
    df['motion_spd_ms'] = spd
    df['motion_dir_sin'] = ux
    df['motion_dir_cos'] = uy
    df['ux'] = ux
    df['uy'] = uy
    # Cyclical time-of-day / season (NOT location!)
    ts_dt = pd.to_datetime(df['ts_utc_s'], unit='s', utc=True)
    doy = ts_dt.dt.dayofyear.to_numpy(dtype=np.float32)
    hrf = ts_dt.dt.hour.to_numpy(dtype=np.float32) + ts_dt.dt.minute.to_numpy(dtype=np.float32) / 60.0
    df['doy_sin'] = np.sin(2 * math.pi * doy / 365.25).astype(np.float32)
    df['doy_cos'] = np.cos(2 * math.pi * doy / 365.25).astype(np.float32)
    df['hr_sin'] = np.sin(2 * math.pi * hrf / 24.0).astype(np.float32)
    df['hr_cos'] = np.cos(2 * math.pi * hrf / 24.0).astype(np.float32)
    df['year'] = ts_dt.dt.year.to_numpy(dtype=np.int32)
    # ZDR arc alignment with live storm motion!
    zdx = df['zdr_arc_dx'].to_numpy(dtype=np.float32)
    zdy = df['zdr_arc_dy'].to_numpy(dtype=np.float32)
    z_mag = np.maximum(np.hypot(zdx, zdy), 0.5)
    df['zdr_arc_align'] = ((zdx * ux + zdy * uy) / z_mag).astype(np.float32)
    df['zdr_arc_right_align'] = ((zdx * uy - zdy * ux) / z_mag).astype(np.float32) # right-flank forward arc!
    print(f"Tracking done ({time.time()-t0:.1f}s): {len(df)} tracked objects, {df['track_id'].nunique()} tracks, live motion frac={df['has_live_motion'].mean():.3f}", flush=True)

    # 4. 2-minute GOES GLM Lightning Jump join (strictly causal <= cut_ts)
    print("Joining 2-min GOES GLM lightning jumps...", flush=True)
    glm_map = build_glm_index()
    glm_mem = {}
    glm_cols = None
    # Process day by day so cached hourly GLM files stay warm in RAM!
    idx_order = np.argsort(df['ts_utc_s'].to_numpy())
    df = df.iloc[idx_order].reset_index(drop=True)
    cut_groups = df.groupby(['day', 'ts_utc_s'], sort=True).indices
    n_tot = len(df)
    lats_all = df['lat'].to_numpy(dtype=np.float64)
    lons_all = df['lon'].to_numpy(dtype=np.float64)
    day_groups = df.groupby('day', sort=True).indices
    for di_i, (day_s, d_idx) in enumerate(day_groups.items(), 1):
        t_min_d = float(df['ts_utc_s'].iloc[d_idx].min())
        t_max_d = float(df['ts_utc_s'].iloc[d_idx].max())
        F_d, av_d = load_glm_for_window(t_min_d, t_max_d, glm_map, glm_mem)
        sub_df = df.iloc[d_idx]
        for cut_ts, local_pos in sub_df.groupby('ts_utc_s', sort=True).indices.items():
            g_pos = d_idx[local_pos]
            g_res = compute_glm_feats_for_cut(float(cut_ts), lats_all[g_pos], lons_all[g_pos], F_d, av_d)
            if glm_cols is None:
                glm_cols = {k: np.full(n_tot, np.nan, dtype=np.float32) for k in g_res.keys()}
            for k, arr in g_res.items():
                glm_cols[k][g_pos] = arr
        if di_i % 10 == 0 or di_i == len(day_groups):
            print(f"  GLM day {di_i}/{len(day_groups)} ({day_s}) done ({time.time()-t0:.1f}s)", flush=True)
    for k, arr in glm_cols.items():
        df[k] = arr
    print(f"GLM avail frac={df['glm_avail'].mean():.3f}, 2sig jumps={(df['glm_lj_2sig']==1).sum()}", flush=True)

    # 5. 90m DEM downstream terrain along LIVE scan-to-scan motion vector!
    print("Sampling 90m DEM downstream terrain along live couplet motion...", flush=True)
    ter = np.load(CACHE_V2 / 'terrain_mrms_grid.npz')
    t_res = sample_terrain_batch(lats_all, lons_all, ux, uy, ter)
    for k, arr in t_res.items():
        df[k] = arr

    # 6. Compute tight live-anchored cones & PRE-TOUCHDOWN / ONGOING-TRACK labels!
    print("Computing tight live-anchored cones & strictly pre-touchdown labels...", flush=True)
    spc = pd.read_parquet(CACHE_V2 / 'spc_domain_2020_2025.parquet')
    spc['ts_utc'] = pd.to_datetime(spc['ts_utc'], utc=True)
    spc_t0 = spc['ts_utc'].dt.as_unit('s').astype('int64').to_numpy()
    # End time estimate from edat/etime or track length (assume 35 mph avg if missing)
    spc_len_km = spc['len'].fillna(1.0).to_numpy(dtype=np.float64) * 1.60934
    spc_dur_s = np.clip(spc_len_km / 0.015, 120.0, 7200.0) # ~15 m/s avg translation
    if 'edat' in spc.columns and 'etime' in spc.columns:
        ed_ts = pd.to_datetime(spc['edat'].astype(str) + ' ' + spc['etime'].astype(str), errors='coerce') + pd.Timedelta(hours=6)
        ed_ts = ed_ts.dt.tz_localize('UTC')
        ok_ed = ed_ts.notna().to_numpy()
        dur_e = np.where(ok_ed, (ed_ts.fillna(spc['ts_utc']).dt.as_unit('s').astype('int64').to_numpy() - spc_t0), spc_dur_s)
        spc_dur_s = np.where((dur_e >= 60.0) & (dur_e <= 10800.0), dur_e, spc_dur_s)
    spc_t1 = spc_t0 + spc_dur_s
    spc_slat = spc['slat'].to_numpy(dtype=np.float64)
    spc_slon = spc['slon'].to_numpy(dtype=np.float64)
    spc_elat = np.where(np.isfinite(spc['elat'].to_numpy()) & (spc['elat'].to_numpy() > 20), spc['elat'].to_numpy(), spc_slat)
    spc_elon = np.where(np.isfinite(spc['elon'].to_numpy()) & (spc['elon'].to_numpy() < -70), spc['elon'].to_numpy(), spc_slon)
    spc_id = spc['tor_id'].to_numpy(dtype=np.int32)
    spc_mag = spc['mag'].fillna(-9).to_numpy(dtype=np.int32)

    # Cone lengths from live storm speed (clamped for physical sanity)
    L_30 = np.clip(spd_cl * 1.8, 15.0, 58.0).astype(np.float32)  # 1.8 km per m/s = 30 min!
    L_45 = np.clip(spd_cl * 2.7, 22.0, 82.0).astype(np.float32)  # 45 min
    df['L_30'] = L_30
    df['L_45'] = L_45
    df['cone30_area_km2'] = np.array([cone_area_km2(float(l), CONE30_W0, CONE30_W1, CONE30_BACK_KM) for l in L_30], dtype=np.float32)
    df['cone45_area_km2'] = np.array([cone_area_km2(float(l), CONE45_W0, CONE45_W1, CONE45_BACK_KM) for l in L_45], dtype=np.float32)

    # Evaluate targets for every object
    n = len(df)
    y_pre30 = np.zeros(n, dtype=np.int8)
    y_any30 = np.zeros(n, dtype=np.int8)
    y_pre45 = np.zeros(n, dtype=np.int8)
    y_any45 = np.zeros(n, dtype=np.int8)
    tor_id_pre30 = np.full(n, -1, dtype=np.int32)
    tor_mag_pre30 = np.full(n, -9, dtype=np.int32)
    tor_lead_pre30 = np.full(n, np.nan, dtype=np.float32)
    tor_along_pre30 = np.full(n, np.nan, dtype=np.float32)
    tor_cross_pre30 = np.full(n, np.nan, dtype=np.float32)
    # Closest tornado within 30 min (for miss diagnosis!)
    ts_all = df['ts_utc_s'].to_numpy(dtype=np.float64)

    for i in range(n):
        t = ts_all[i]
        # Candidate tornadoes active or starting in (t, t + 45m]
        m_t = (spc_t1 > t) & (spc_t0 <= t + 2700.0)
        if not m_t.any():
            continue
        idxs = np.where(m_t)[0]
        la0, lo0 = lats_all[i], lons_all[i]
        uxi, uyi = float(ux[i]), float(uy[i])
        pxi, pyi = -uyi, uxi
        l30, l45 = float(L_30[i]), float(L_45[i])
        best_pre30 = None
        for ti in idxs:
            # Interpolate tornado position at its start (for pre-touchdown) AND track samples (for ongoing)
            dt_s = spc_t0[ti] - t
            dx_s, dy_s = latlon_to_xy(spc_slat[ti], spc_slon[ti], la0, lo0)
            al_s = dx_s * uxi + dy_s * uyi
            cr_s = dx_s * pxi + dy_s * pyi
            # Strictly PRE-TOUCHDOWN: tornado starts strictly AFTER scan time (dt_s > 0)
            if 0.0 < dt_s <= 1800.0:
                if cone_contains_pt(al_s, cr_s, l30, CONE30_W0, CONE30_W1, CONE30_BACK_KM):
                    y_pre30[i] = 1
                    y_any30[i] = 1
                    y_pre45[i] = 1
                    y_any45[i] = 1
                    if best_pre30 is None or dt_s < best_pre30:
                        best_pre30 = dt_s
                        tor_id_pre30[i] = spc_id[ti]
                        tor_mag_pre30[i] = spc_mag[ti]
                        tor_lead_pre30[i] = dt_s / 60.0
                        tor_along_pre30[i] = al_s
                        tor_cross_pre30[i] = cr_s
            if 0.0 < dt_s <= 2700.0 and y_pre45[i] == 0:
                if cone_contains_pt(al_s, cr_s, l45, CONE45_W0, CONE45_W1, CONE45_BACK_KM):
                    y_pre45[i] = 1
                    y_any45[i] = 1
            # Ongoing track segment inside (t, t+30m] or (t, t+45m]
            if y_any30[i] == 0 or y_any45[i] == 0:
                t_a = max(t, spc_t0[ti])
                t_b30 = min(t + 1800.0, spc_t1[ti])
                t_b45 = min(t + 2700.0, spc_t1[ti])
                dur_tot = max(spc_t1[ti] - spc_t0[ti], 1.0)
                if t_b45 > t_a:
                    fs = np.linspace((t_a - spc_t0[ti]) / dur_tot, (t_b45 - spc_t0[ti]) / dur_tot, 5)
                    t_pts = spc_t0[ti] + fs * dur_tot
                    p_la = spc_slat[ti] + fs * (spc_elat[ti] - spc_slat[ti])
                    p_lo = spc_slon[ti] + fs * (spc_elon[ti] - spc_slon[ti])
                    dx_p, dy_p = latlon_to_xy(p_la, p_lo, la0, lo0)
                    al_p = dx_p * uxi + dy_p * uyi
                    cr_p = dx_p * pxi + dy_p * pyi
                    if y_any45[i] == 0 and np.any(cone_contains_pt(al_p, cr_p, l45, CONE45_W0, CONE45_W1, CONE45_BACK_KM)):
                        y_any45[i] = 1
                    m30_p = (t_pts <= t + 1800.0)
                    if y_any30[i] == 0 and m30_p.any() and np.any(cone_contains_pt(al_p[m30_p], cr_p[m30_p], l30, CONE30_W0, CONE30_W1, CONE30_BACK_KM)):
                        y_any30[i] = 1

    df['y_pre30'] = y_pre30
    df['y_any30'] = y_any30
    df['y_pre45'] = y_pre45
    df['y_any45'] = y_any45
    df['tor_id_pre30'] = tor_id_pre30
    df['tor_mag_pre30'] = tor_mag_pre30
    df['tor_lead_pre30_min'] = tor_lead_pre30
    df['tor_along_pre30'] = tor_along_pre30
    df['tor_cross_pre30'] = tor_cross_pre30

    out_p = CACHE_P2 / 'tracked_couplets_p2.parquet'
    df.to_parquet(out_p, index=False)
    print(f"\nSAVED {out_p}: shape={df.shape}, size={os.path.getsize(out_p)/1e6:.1f} MB ({time.time()-t0:.1f}s)")
    for sp in ['train', 'val', 'test']:
        s = df[df['split']==sp]
        print(f"  {sp:5s}: n={len(s):6d} | tracks={s['track_id'].nunique():5d} | y_pre30={s['y_pre30'].sum():4d} ({100*s['y_pre30'].mean():.2f}%) | y_any30={s['y_any30'].sum():4d} ({100*s['y_any30'].mean():.2f}%) | y_pre45={s['y_pre45'].sum():4d} | med_cone30={s['cone30_area_km2'].median():.0f} km2")

if __name__ == '__main__':
    main()
