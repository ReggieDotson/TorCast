"""TorCast v2 Phase 1 - Step 2: Fast parallel storm-object extraction & physics features.

Strictly internal (/workspace/tornado-research/torcast_v2/).
Zero data leakage (every feature strictly <= t).
Zero urban/population features (NLCD excluded entirely).
MRMS harmonized to >= 3.0 (10^-3 s^-1) across 2020-2025.
"""
import os, json, time, math, multiprocessing as mp
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
import geopandas as gpd
from scipy import ndimage

CACHE = Path("/workspace/tornado-research/torcast_v2/cache")
CACHE.mkdir(parents=True, exist_ok=True)

HOURS = pd.date_range("2015-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz="UTC")
R0, R1, C0, C1 = 380, 2081, 840, 3241
DI, DJ = 0.005, 0.005
LAT0_SUB = 39.5025 - R0 * DJ
LON0_SUB = (262.9975 - 360.0) + C0 * DI
NY, NX = R1 - R0, C1 - C0
PX_KM_Y = DJ * 111.132  # ~0.556 km
COS_LAT_REF = math.cos(math.radians(33.3))
PX_KM_X = DI * 111.320 * COS_LAT_REF  # ~0.465 km
PX_AREA_KM2 = PX_KM_Y * PX_KM_X       # ~0.258 km^2

# Detection parameters (validated in step2a)
SEED_TH = 5.0
CORE_TH = 5.0
MIN_CORE_PX = 6
PEAK_TH = 7.0
MERGE_KM = 12.0

# Tight cone defaults (can also recompute wider/narrower from saved along/cross coords!)
CONE30_W0, CONE30_W1 = 6.0, 9.0
CONE60_W0, CONE60_W1 = 6.0, 12.0

# Curated non-redundant HRRR & SRH05 feature names (exact match across train/val & test!)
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

# Globals populated once per worker via initializer (fork COW on Linux!)
_G = {}
_GLM_RAW_CACHE = {}
_MRMS_CACHE = {}
_PEAKS_CACHE = {}

def _load_mrms(path):
    if not path:
        return None
    if path in _MRMS_CACHE:
        return _MRMS_CACHE[path]
    if not os.path.exists(path):
        return None
    a = np.load(path)["crop"][R0:R1, C0:C1]
    a = np.where(a >= 3.0, a, 0.0).astype(np.float32, copy=False)
    if len(_MRMS_CACHE) >= 6:
        _MRMS_CACHE.pop(next(iter(_MRMS_CACHE)))
    _MRMS_CACHE[path] = a
    return a

def _detect_raw(arr, seed_th=SEED_TH, core_th=CORE_TH, min_core_px=MIN_CORE_PX, peak_th=PEAK_TH, merge_km=MERGE_KM):
    """Detect mesocyclone candidate peaks & stats on a harmonized MRMS ll30 frame."""
    m = ndimage.binary_dilation(arr >= seed_th, iterations=2)
    lbl, n = ndimage.label(m)
    if n == 0:
        return []
    slices = ndimage.find_objects(lbl)
    raw = []
    for cid, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        sub_lbl = lbl[sl] == cid
        sub_a = arr[sl]
        vals = sub_a[sub_lbl]
        mx = float(vals.max())
        if mx < peak_th:
            continue
        cmask = sub_lbl & (sub_a >= core_th)
        ncore = int(cmask.sum())
        if ncore < min_core_px:
            continue
        rs_c, cs_c = np.where(cmask)
        ws_c = sub_a[rs_c, cs_c]
        r_cent = sl[0].start + float(np.average(rs_c, weights=ws_c))
        c_cent = sl[1].start + float(np.average(cs_c, weights=ws_c))
        lat = LAT0_SUB - r_cent * DJ
        lon = LON0_SUB + c_cent * DI
        raw.append({
            "mx": mx, "lat": lat, "lon": lon,
            "r_cent": r_cent, "c_cent": c_cent,
            "ncore": ncore,
            "sl": sl, "sub_lbl": sub_lbl, "vals": vals,
            "rs_c": sl[0].start + rs_c, "cs_c": sl[1].start + cs_c, "ws_c": ws_c,
        })
    # Peak-first NMS within merge_km
    raw.sort(reverse=True, key=lambda d: d["mx"])
    kept = []
    for d in raw:
        too_close = False
        for k in kept:
            dlat = (d["lat"] - k["lat"]) * 111.132
            dlon = (d["lon"] - k["lon"]) * 111.320 * COS_LAT_REF
            if dlat * dlat + dlon * dlon <= merge_km * merge_km:
                too_close = True
                break
        if not too_close:
            kept.append(d)
    return kept

def _detect_prev_peaks(arr, peak_th=5.0, merge_km=10.0):
    """Lightweight detector for previous frame matching (t-30 min)."""
    m = ndimage.binary_dilation(arr >= 4.0, iterations=1)
    lbl, n = ndimage.label(m)
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32)
    slices = ndimage.find_objects(lbl)
    raw = []
    for cid, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        sub_lbl = lbl[sl] == cid
        sub_a = arr[sl]
        vals = sub_a[sub_lbl]
        mx = float(vals.max())
        if mx < peak_th:
            continue
        rs, cs = np.where(sub_lbl & (sub_a >= max(4.0, 0.7 * mx)))
        w = sub_a[rs, cs]
        rr = sl[0].start + float(np.average(rs, weights=w))
        cc = sl[1].start + float(np.average(cs, weights=w))
        raw.append((mx, LAT0_SUB - rr * DJ, LON0_SUB + cc * DI))
    raw.sort(reverse=True, key=lambda x: x[0])
    kept = []
    for mx, lat, lon in raw:
        if any(((lat-kl)*111.132)**2 + ((lon-ko)*111.320*COS_LAT_REF)**2 <= merge_km*merge_km for _, kl, ko in kept):
            continue
        kept.append((mx, lat, lon))
    return np.array(kept, dtype=np.float32) if kept else np.zeros((0, 3), dtype=np.float32)

def _load_glm_window(ts_ns, glm_dir_map):
    """Load strictly flashes in [ts - 90min, ts] from cached hourly GLM files."""
    ts = pd.Timestamp(ts_ns, tz="UTC")
    fl_list = []
    # Collect clock hours needed: t-2h, t-1h, and t (if minute==30)
    hrs_needed = [ts.floor("1h") - pd.Timedelta(hours=2), ts.floor("1h") - pd.Timedelta(hours=1)]
    if ts.minute >= 30:
        hrs_needed.append(ts.floor("1h"))
    avail_flags = {}
    for ch in hrs_needed:
        tag = ch.strftime("%Y%m%d%H")
        p = glm_dir_map.get(tag)
        if p is not None and os.path.exists(p):
            try:
                if tag in _GLM_RAW_CACHE:
                    f = _GLM_RAW_CACHE[tag]
                else:
                    f = np.load(p)["flashes"]
                    if len(_GLM_RAW_CACHE) >= 6:
                        _GLM_RAW_CACHE.pop(next(iter(_GLM_RAW_CACHE)))
                    _GLM_RAW_CACHE[tag] = f
                avail_flags[tag] = True
                if f.shape[0] > 0:
                    # Convert col 0 (sec since ch start) to sec relative to ts (<=0 means past!)
                    dt = (ch - ts).total_seconds() + f[:, 0].astype(np.float64)
                    keep = (dt <= 0.0) & (dt >= -5400.0) & (f[:, 1] >= 28.5) & (f[:, 1] <= 38.2) & (f[:, 2] >= -93.5) & (f[:, 2] <= -80.0)
                    if keep.any():
                        arr = np.column_stack([dt[keep], f[keep, 1], f[keep, 2], f[keep, 3], f[keep, 4]]).astype(np.float64)
                        fl_list.append(arr)
            except Exception:
                avail_flags[tag] = False
        else:
            avail_flags[tag] = False
    # Check availability for recent 30m and prev 30m
    def hour_ok(t_start, t_end):
        c = t_start.floor("1h")
        while c < t_end:
            if not avail_flags.get(c.strftime("%Y%m%d%H"), False):
                return False
            c += pd.Timedelta(hours=1)
        return True
    av_30 = 1.0 if hour_ok(ts - pd.Timedelta(minutes=30), ts) else 0.0
    av_p30 = 1.0 if hour_ok(ts - pd.Timedelta(minutes=60), ts - pd.Timedelta(minutes=30)) else 0.0
    if fl_list:
        F = np.concatenate(fl_list, axis=0)
    else:
        F = np.zeros((0, 5), dtype=np.float64)
    return F, av_30, av_p30

def _terrain_along_track(lat, lon, ux, uy, ter):
    """Sample 90m-derived terrain grids upstream, local, and downstream along storm motion (ux, uy)."""
    elev = ter["elev"]; slope = ter["slope_deg"]; relief = ter["local_relief"]
    tri = ter["tri_2km"]; tpi10 = ter["tpi_10km"]; tpi25 = ter["tpi_25km"]
    gx = ter["grad_x_5km"]; gy = ter["grad_y_5km"]
    px, py = -uy, ux  # perpendicular unit vector

    def sample_band(s_vals, c_vals):
        # Convert km offsets to grid row/col indices
        dlat = (s_vals[:, None] * uy + c_vals[None, :] * py) / 111.132
        dlon = (s_vals[:, None] * ux + c_vals[None, :] * px) / (111.320 * math.cos(math.radians(lat)))
        rr = np.rint((LAT0_SUB - (lat + dlat)) / DJ).astype(np.int32)
        cc = np.rint(((lon + dlon) - LON0_SUB) / DI).astype(np.int32)
        ok = (rr >= 0) & (rr < NY) & (cc >= 0) & (cc < NX)
        rr = np.clip(rr, 0, NY - 1); cc = np.clip(cc, 0, NX - 1)
        return rr, cc, ok

    c_swath = np.array([-6.0, -3.0, 0.0, 3.0, 6.0], dtype=np.float32)
    def stats(arr, s_vals, fn="mean"):
        rr, cc, ok = sample_band(np.array(s_vals, dtype=np.float32), c_swath)
        v = arr[rr, cc]
        v = v[ok & np.isfinite(v)]
        if v.size == 0:
            return np.nan
        if fn == "mean": return float(v.mean())
        if fn == "max": return float(v.max())
        if fn == "min": return float(v.min())
        return float(v.mean())

    e_up = stats(elev, [-15, -10, -5], "mean")
    e_here = stats(elev, [-2, 0, 2], "mean")
    e_dn15 = stats(elev, [5, 10, 15], "mean")
    e_dn30 = stats(elev, [15, 20, 25, 30], "mean")
    sl_mean_dn = stats(slope, [5, 10, 15, 20, 25, 30], "mean")
    sl_max_dn = stats(slope, [5, 10, 15, 20, 25, 30], "max")
    rel_max_dn = stats(relief, [5, 10, 15, 20, 25, 30], "max")
    tri_mean_dn = stats(tri, [5, 10, 15, 20, 25, 30], "mean")
    tpi10_here = stats(tpi10, [-2, 0, 2], "mean")
    tpi10_dn = stats(tpi10, [5, 10, 15, 20, 25, 30], "mean")
    tpi10_min_dn = stats(tpi10, [5, 10, 15, 20, 25, 30], "min")
    tpi25_dn = stats(tpi25, [5, 10, 15, 20, 25, 30], "mean")

    # Alignment of terrain gradient with storm motion vector (upslope > 0, downslope < 0)
    rr, cc, ok = sample_band(np.array([5, 10, 15, 20, 25, 30], dtype=np.float32), c_swath)
    gxv = gx[rr, cc]; gyv = gy[rr, cc]
    good = ok & np.isfinite(gxv) & np.isfinite(gyv)
    valid_frac = float(good.mean())
    if good.any():
        along = gxv[good] * ux + gyv[good] * uy
        cross = np.abs(gxv[good] * uy - gyv[good] * ux)
        grad_along = float(along.mean())
        grad_cross = float(cross.mean())
    else:
        grad_along = np.nan; grad_cross = np.nan

    return {
        "ter_elev_up": e_up,
        "ter_elev_here": e_here,
        "ter_elev_dn15": e_dn15,
        "ter_elev_dn30": e_dn30,
        "ter_delev_dn15": (e_dn15 - e_here) if (np.isfinite(e_dn15) and np.isfinite(e_here)) else np.nan,
        "ter_delev_dn30": (e_dn30 - e_here) if (np.isfinite(e_dn30) and np.isfinite(e_here)) else np.nan,
        "ter_delev_total": (e_dn30 - e_up) if (np.isfinite(e_dn30) and np.isfinite(e_up)) else np.nan,
        "ter_slope_mean_dn": sl_mean_dn,
        "ter_slope_max_dn": sl_max_dn,
        "ter_relief_max_dn": rel_max_dn,
        "ter_tri_mean_dn": tri_mean_dn,
        "ter_tpi10_here": tpi10_here,
        "ter_tpi10_dn": tpi10_dn,
        "ter_tpi10_min_dn": tpi10_min_dn,
        "ter_tpi25_dn": tpi25_dn,
        "ter_grad_along_dn": grad_along,
        "ter_grad_cross_dn": grad_cross,
        "ter_valid_frac_dn": valid_frac,
    }

def _process_chunk(tasks):
    """Process a batch of 30-min frames in one worker process."""
    ter = _G["ter"]
    cell_xy = _G["cell_xy"]
    hrrr_map = _G["hrrr_map"]
    srh_map = _G["srh_map"]
    glm_map = _G["glm_map"]
    spc_ts = _G['spc_ts']
    spc_lat = _G["spc_lat"]
    spc_lon = _G["spc_lon"]
    spc_id = _G["spc_id"]
    spc_mag = _G["spc_mag"]
    dom_bounds = _G["dom_bounds"]  # (minlon, minlat, maxlon, maxlat)
    cell_tree = _G["cell_tree"]
    dom_mask_grid = _G["dom_mask_grid"]

    rows = []
    frame_stats = []
    for task in tasks:
        ts_ns, ll30_p, ml30_p, ll30_m30_p, ml30_m30_p, h_idx, split_tag = task
        ll = _load_mrms(ll30_p)
        if ll is None:
            continue
        objs = _detect_raw(ll)
        if not objs:
            frame_stats.append((ts_ns, 0, split_tag))
            continue

        ml = _load_mrms(ml30_p)
        ll_prev = _load_mrms(ll30_m30_p)
        ml_prev = _load_mrms(ml30_m30_p)
        if ll30_m30_p in _PEAKS_CACHE:
            prev_peaks = _PEAKS_CACHE[ll30_m30_p]
        elif ll_prev is not None:
            prev_peaks = _detect_prev_peaks(ll_prev)
            if len(_PEAKS_CACHE) >= 4: _PEAKS_CACHE.pop(next(iter(_PEAKS_CACHE)))
            _PEAKS_CACHE[ll30_m30_p] = prev_peaks
        else:
            prev_peaks = np.zeros((0, 3), dtype=np.float32)

        ts = pd.Timestamp(ts_ns, tz="UTC")
        h_arr = hrrr_map.get(h_idx)
        s_arr = srh_map.get(h_idx)
        u_idx = srh_map["__u_idx__"]
        v_idx = srh_map["__v_idx__"]

        # Load GLM flashes once per frame
        F, av30, avp30 = _load_glm_window(ts_ns, glm_map)

        # Tornadoes in [ts, ts + 60 min]
        t0_s = int(ts.timestamp())
        i0 = np.searchsorted(spc_ts, t0_s, side="left")
        i1 = np.searchsorted(spc_ts, t0_s + 3600, side="right")
        cand_tor = slice(i0, i1)
        n_tor = i1 - i0

        # Precompute coords of kept objects for neighbor counting
        obj_lats = np.array([d["lat"] for d in objs], dtype=np.float32)
        obj_lons = np.array([d["lon"] for d in objs], dtype=np.float32)
        obj_mxs = np.array([d["mx"] for d in objs], dtype=np.float32)

        # Diurnal & seasonal harmonics
        doy = ts.day_of_year
        hr = ts.hour + ts.minute / 60.0
        doy_sin = math.sin(2 * math.pi * doy / 365.25)
        doy_cos = math.cos(2 * math.pi * doy / 365.25)
        hr_sin = math.sin(2 * math.pi * hr / 24.0)
        hr_cos = math.cos(2 * math.pi * hr / 24.0)

        n_kept_frame = 0
        for oi, d in enumerate(objs):
            lat, lon = d["lat"], d["lon"]
            # Rough spatial filter: keep if within domain + 0.7 deg upstream/margin
            if not (dom_bounds[0] - 0.75 <= lon <= dom_bounds[2] + 0.5 and dom_bounds[1] - 0.6 <= lat <= dom_bounds[3] + 0.5):
                continue

            # Nearest 40km grid cell for HRRR/SRH05
            _, ci = cell_tree.query([lat, lon * COS_LAT_REF])
            ci = int(ci)

            # Bunkers storm motion
            ub = float(s_arr[ci, u_idx]) if (s_arr is not None and np.isfinite(s_arr[ci, u_idx])) else np.nan
            vb = float(s_arr[ci, v_idx]) if (s_arr is not None and np.isfinite(s_arr[ci, v_idx])) else np.nan
            bunk_spd = math.hypot(ub, vb) if (np.isfinite(ub) and np.isfinite(vb)) else np.nan

            # Default motion guess for radar tracking
            if np.isfinite(bunk_spd) and bunk_spd >= 2.0:
                ug, vg = ub / bunk_spd, vb / bunk_spd
            else:
                ug, vg = 0.866, 0.500  # ENE fallback

            # Match to previous 30-min frame peak (strictly upstream or within 50 km!)
            has_rad = 0
            u_rad = np.nan; v_rad = np.nan; ll_prev_max = np.nan; ml_prev_max = np.nan
            if prev_peaks.shape[0] > 0:
                dy_km = (lat - prev_peaks[:, 1]) * 111.132  # displacement FROM prev TO curr
                dx_km = (lon - prev_peaks[:, 2]) * 111.320 * math.cos(math.radians(lat))
                dist_km = np.sqrt(dx_km * dx_km + dy_km * dy_km)
                along_m = dx_km * ug + dy_km * vg
                # Valid predecessor: 0..65 km away, preferably downstream motion consistent (along >= -10 km)
                valid_m = (dist_km <= 65.0) & (along_m >= -10.0)
                if valid_m.any():
                    idxs = np.where(valid_m)[0]
                    # Score: closer to predicted displacement (~bunk_spd*1.8km) + stronger peak
                    pred_dist = np.clip(bunk_spd * 1.8 if np.isfinite(bunk_spd) else 30.0, 12.0, 55.0)
                    err = np.hypot(dx_km[idxs] - ug * pred_dist, dy_km[idxs] - vg * pred_dist)
                    best_k = idxs[int(np.argmin(err - 1.0 * prev_peaks[idxs, 0]))]
                    ll_prev_max = float(prev_peaks[best_k, 0])
                    if dist_km[best_k] >= 3.0:
                        ur = dx_km[best_k] * 1000.0 / 1800.0
                        vr = dy_km[best_k] * 1000.0 / 1800.0
                        sp = math.hypot(ur, vr)
                        if 3.0 <= sp <= 38.0:
                            u_rad, v_rad = ur, vr
                            has_rad = 1
                    # Sample ml_prev around matched predecessor
                    if ml_prev is not None:
                        pr = int(round((LAT0_SUB - prev_peaks[best_k, 1]) / DJ))
                        pc = int(round((prev_peaks[best_k, 2] - LON0_SUB) / DI))
                        r_lo, r_hi = max(0, pr - 10), min(NY, pr + 11)
                        c_lo, c_hi = max(0, pc - 12), min(NX, pc + 13)
                        if r_hi > r_lo and c_hi > c_lo:
                            ml_prev_max = float(ml_prev[r_lo:r_hi, c_lo:c_hi].max())

            # Final blended storm motion vector
            if has_rad and np.isfinite(bunk_spd) and bunk_spd >= 2.0:
                u_sm = 0.6 * u_rad + 0.4 * ub
                v_sm = 0.6 * v_rad + 0.4 * vb
            elif has_rad:
                u_sm, v_sm = u_rad, v_rad
            elif np.isfinite(bunk_spd) and bunk_spd >= 2.0:
                u_sm, v_sm = ub, vb
            else:
                u_sm, v_sm = 14.0, 8.0
            spd_ms = math.hypot(u_sm, v_sm)
            spd_ms_cl = max(3.0, min(38.0, spd_ms))
            ux, uy = u_sm / max(spd_ms, 1e-6), v_sm / max(spd_ms, 1e-6)
            px, py = -uy, ux

            # Leading-edge anchor along storm motion (p85 of core pixels >= 0.65 * max)
            # Because ll30_t covers [t-30, t], the leading edge is where the storm IS at time t!
            dy_p = (LAT0_SUB - d["rs_c"] * DJ - lat) * 111.132
            dx_p = (LON0_SUB + d["cs_c"] * DI - lon) * 111.320 * math.cos(math.radians(lat))
            proj_s = dx_p * ux + dy_p * uy
            proj_c = dx_p * px + dy_p * py
            hi_mask = d["ws_c"] >= max(CORE_TH, 0.65 * d["mx"])
            s_lead = float(np.percentile(proj_s[hi_mask], 85)) if hi_mask.any() else 0.0
            s_lead = max(0.0, min(18.0, s_lead))
            anchor_lat = lat + (s_lead * uy) / 111.132
            anchor_lon = lon + (s_lead * ux) / (111.320 * math.cos(math.radians(lat)))

            # Check if anchor or projected 60-min cone overlaps actual 263-cell domain!
            L_30 = max(18.0, min(55.0, spd_ms_cl * 1.8)) + 5.0
            L_60 = max(30.0, min(95.0, spd_ms_cl * 3.6)) + 5.0
            def _in_dom(la, lo):
                ri = int(round((LAT0_SUB - la) / DJ))
                ci_g = int(round((lo - LON0_SUB) / DI))
                if 0 <= ri < NY and 0 <= ci_g < NX:
                    return bool(dom_mask_grid[ri, ci_g])
                return False
            end30_lat = anchor_lat + (L_30 * uy) / 111.132
            end30_lon = anchor_lon + (L_30 * ux) / (111.320 * math.cos(math.radians(anchor_lat)))
            end60_lat = anchor_lat + (L_60 * uy) / 111.132
            end60_lon = anchor_lon + (L_60 * ux) / (111.320 * math.cos(math.radians(anchor_lat)))
            in_dom = _in_dom(anchor_lat, anchor_lon)
            cone30_in = in_dom or _in_dom(end30_lat, end30_lon) or _in_dom(0.5*(anchor_lat+end30_lat), 0.5*(anchor_lon+end30_lon))
            cone60_in = cone30_in or _in_dom(end60_lat, end60_lon)
            if not cone60_in:
                continue

            # --- (A) MRMS ROTATION FEATURES ---
            vals = d["vals"]
            vals_ge5 = vals[vals >= 5.0]
            ll_p95 = float(np.percentile(vals_ge5, 95))
            ll_p90 = float(np.percentile(vals_ge5, 90))
            ll_mean = float(vals_ge5.mean())
            area_ge5 = float(d["ncore"] * PX_AREA_KM2)
            area_ge7 = float((vals >= 7.0).sum() * PX_AREA_KM2)
            area_ge10 = float((vals >= 10.0).sum() * PX_AREA_KM2)
            ll_int_ge5 = float(vals_ge5.sum() * PX_AREA_KM2)
            streak_len = float(np.percentile(proj_s, 95) - np.percentile(proj_s, 5))
            streak_wid = float(np.percentile(proj_c, 95) - np.percentile(proj_c, 5))
            aspect = streak_len / max(streak_wid, 1.0)
            lead_mask = proj_s >= np.median(proj_s)
            ll_lead_peak = float(d["ws_c"][lead_mask].max()) if lead_mask.any() else d["mx"]

            # Mid-level ML30 inside 15 km box around object
            ml_max = np.nan; ml_p90 = np.nan; ml_area_ge5 = np.nan
            if ml is not None:
                rc_i = int(round(d["r_cent"])); cc_i = int(round(d["c_cent"]))
                r_lo, r_hi = max(0, rc_i - 22), min(NY, rc_i + 23)
                c_lo, c_hi = max(0, cc_i - 26), min(NX, cc_i + 27)
                sub_ml = ml[r_lo:r_hi, c_lo:c_hi]
                ml_max = float(sub_ml.max())
                ml_pos = sub_ml[sub_ml >= 5.0]
                ml_p90 = float(np.percentile(ml_pos, 90)) if ml_pos.size else 0.0
                ml_area_ge5 = float(ml_pos.size * PX_AREA_KM2)
            ll_to_ml = d["mx"] / (ml_max + 1.0) if np.isfinite(ml_max) else np.nan
            ll_minus_ml = d["mx"] - ml_max if np.isfinite(ml_max) else np.nan
            ll_tend = (d["mx"] - ll_prev_max) if np.isfinite(ll_prev_max) else np.nan
            ml_tend = (ml_max - ml_prev_max) if (np.isfinite(ml_max) and np.isfinite(ml_prev_max)) else np.nan
            ll_to_ml_prev = (ll_prev_max / (ml_prev_max + 1.0)) if (np.isfinite(ll_prev_max) and np.isfinite(ml_prev_max)) else np.nan
            ll_to_ml_tend = (ll_to_ml - ll_to_ml_prev) if (np.isfinite(ll_to_ml) and np.isfinite(ll_to_ml_prev)) else np.nan

            # Context: neighbors within 30 km (isolated supercell vs QLCS cluster!)
            d_lat_o = (obj_lats - lat) * 111.132
            d_lon_o = (obj_lons - lon) * 111.320 * math.cos(math.radians(lat))
            d_o = np.sqrt(d_lat_o * d_lat_o + d_lon_o * d_lon_o)
            n_nbr_30 = int((d_o <= 30.0).sum() - 1)
            max_25 = float(obj_mxs[d_o <= 25.0].max())

            # --- (B) GOES GLM LIGHTNING JUMP FEATURES ---
            g_cnt15_20 = np.nan; g_p15_20 = np.nan; g_j15_20 = np.nan; g_jz15_20 = np.nan
            g_cnt30_20 = np.nan; g_p30_20 = np.nan; g_j30_20 = np.nan; g_jz30_20 = np.nan
            g_cnt30_40 = np.nan; g_p30_40 = np.nan; g_j30_40 = np.nan
            g_en30 = np.nan; g_enmax30 = np.nan; g_enp30 = np.nan; g_enj30 = np.nan
            g_area30 = np.nan; g_dn15 = np.nan
            if av30 > 0.5:
                if F.shape[0] > 0:
                    cos_l = math.cos(math.radians(lat))
                    df_y = (F[:, 1] - lat) * 111.132
                    df_x = (F[:, 2] - lon) * 111.320 * cos_l
                    df_r2 = df_x * df_x + df_y * df_y
                    dt = F[:, 0]
                    in20 = df_r2 <= 400.0
                    in40 = df_r2 <= 1600.0
                    m15 = in20 & (dt > -900.0)
                    mp15 = in20 & (dt <= -900.0) & (dt > -1800.0)
                    m30 = in20 & (dt > -1800.0)
                    m30_40 = in40 & (dt > -1800.0)
                    g_cnt15_20 = float(m15.sum())
                    g_p15_20 = float(mp15.sum())
                    g_j15_20 = g_cnt15_20 - g_p15_20
                    g_jz15_20 = g_j15_20 / math.sqrt(g_p15_20 + 1.0)
                    g_cnt30_20 = float(m30.sum())
                    g_cnt30_40 = float(m30_40.sum())
                    g_en30 = float(F[m30, 3].sum()) if m30.any() else 0.0
                    g_enmax30 = float(F[m30, 3].max()) if m30.any() else 0.0
                    g_area30 = float(F[m30, 4].mean()) if m30.any() else 0.0
                    # Downstream 20km circle centered +15km ahead of anchor
                    dn_lat = anchor_lat + (15.0 * uy) / 111.132
                    dn_lon = anchor_lon + (15.0 * ux) / (111.320 * cos_l)
                    dd_y = (F[:, 1] - dn_lat) * 111.132
                    dd_x = (F[:, 2] - dn_lon) * 111.320 * cos_l
                    g_dn15 = float(((dd_x*dd_x + dd_y*dd_y <= 400.0) & (dt > -900.0)).sum())
                    if avp30 > 0.5:
                        mp30 = in20 & (dt <= -1800.0) & (dt > -3600.0)
                        mp30_40 = in40 & (dt <= -1800.0) & (dt > -3600.0)
                        g_p30_20 = float(mp30.sum())
                        g_j30_20 = g_cnt30_20 - g_p30_20
                        g_jz30_20 = g_j30_20 / math.sqrt(g_p30_20 + 1.0)
                        g_p30_40 = float(mp30_40.sum())
                        g_j30_40 = g_cnt30_40 - g_p30_40
                        g_enp30 = float(F[mp30, 3].sum()) if mp30.any() else 0.0
                        g_enj30 = g_en30 - g_enp30
                else:
                    g_cnt15_20 = g_p15_20 = g_j15_20 = g_jz15_20 = 0.0
                    g_cnt30_20 = g_cnt30_40 = g_en30 = g_enmax30 = g_area30 = g_dn15 = 0.0
                    if avp30 > 0.5:
                        g_p30_20 = g_j30_20 = g_jz30_20 = g_p30_40 = g_j30_40 = g_enp30 = g_enj30 = 0.0

            # --- (D) DOWNSTREAM TERRAIN INTERACTION ---
            ter_feats = _terrain_along_track(anchor_lat, anchor_lon, ux, uy, ter)

            # --- LABELS (strictly future [t, t+30] and [t, t+60] inside tight cones!) ---
            y30 = 0; y60 = 0
            best_s = np.nan; best_c = np.nan; best_lead = np.nan; best_tid = -1; best_mag = -1
            if n_tor > 0:
                cos_a = math.cos(math.radians(anchor_lat))
                t_dy = (spc_lat[cand_tor] - anchor_lat) * 111.132
                t_dx = (spc_lon[cand_tor] - anchor_lon) * 111.320 * cos_a
                t_s = t_dx * ux + t_dy * uy
                t_c = t_dx * px + t_dy * py
                t_lead = (spc_ts[cand_tor] - t0_s) / 60.0  # minutes after t
                t_ids = spc_id[cand_tor]
                t_mags = spc_mag[cand_tor]
                # Check tight 0-30 min cone: -5 <= s <= L_30, |c| <= taper(w0=6, w1=9)
                for k in range(n_tor):
                    sk = float(t_s[k]); ck = float(t_c[k]); lk = float(t_lead[k])
                    if lk <= 30.0 and -5.0 <= sk <= L_30:
                        wk = CONE30_W0 + (CONE30_W1 - CONE30_W0) * max(0.0, min(1.0, sk / L_30))
                        if abs(ck) <= wk:
                            y30 = 1
                    if lk <= 60.0 and -5.0 <= sk <= L_60:
                        wk = CONE60_W0 + (CONE60_W1 - CONE60_W0) * max(0.0, min(1.0, sk / L_60))
                        if abs(ck) <= wk:
                            y60 = 1
                    # Track closest corridor tornado for sensitivity analysis
                    if -10.0 <= sk <= L_60 + 10.0 and abs(ck) <= 22.0:
                        if (best_tid < 0) or (abs(ck) < abs(best_c)):
                            best_s = sk; best_c = ck; best_lead = lk; best_tid = int(t_ids[k]); best_mag = int(t_mags[k])

            # Build record
            rec = {
                "ts_utc_s": int(t0_s),
                "year": int(ts.year),
                "split": split_tag,
                "cell_idx": ci,
                "lat": float(lat), "lon": float(lon),
                "anchor_lat": float(anchor_lat), "anchor_lon": float(anchor_lon),
                "ux": float(ux), "uy": float(uy),
                "L_30": float(L_30), "L_60": float(L_60),
                "in_domain": int(in_dom),
                "cone30_in_domain": int(cone30_in),
                "cone60_in_domain": int(cone60_in),
                # Labels & matching metadata
                "y_tor_30m": int(y30), "y_tor_60m": int(y60),
                "tor_along_km": best_s, "tor_cross_km": best_c,
                "tor_lead_min": best_lead, "tor_id": best_tid, "tor_mag": best_mag,
                # (A) MRMS Rotation
                "ll30_max": d["mx"], "ll30_p95": ll_p95, "ll30_p90": ll_p90, "ll30_mean_core": ll_mean,
                "ll30_area_ge5": area_ge5, "ll30_area_ge7": area_ge7, "ll30_area_ge10": area_ge10,
                "ll30_int_ge5": ll_int_ge5, "ll30_streak_len": streak_len, "ll30_streak_wid": streak_wid,
                "ll30_aspect": aspect, "ll30_lead_peak": ll_lead_peak,
                "ml30_max": ml_max, "ml30_p90": ml_p90, "ml30_area_ge5": ml_area_ge5,
                "ll_to_ml_ratio": ll_to_ml, "ll_minus_ml": ll_minus_ml,
                "ll30_prev_max": ll_prev_max, "ll30_tend": ll_tend,
                "ml30_prev_max": ml_prev_max, "ml30_tend": ml_tend, "ll_to_ml_tend": ll_to_ml_tend,
                "ll30_n_nbr30": float(n_nbr_30), "ll30_max25": max_25,
                "has_radar_track": float(has_rad), "radar_track_spd_ms": float(math.hypot(u_rad, v_rad)) if has_rad else np.nan,
                "bunkers_spd_ms": bunk_spd, "motion_spd_ms": spd_ms_cl,
                "motion_dir_sin": float(uy), "motion_dir_cos": float(ux),
                "doy_sin": doy_sin, "doy_cos": doy_cos, "hr_sin": hr_sin, "hr_cos": hr_cos,
                # (B) GLM Lightning Jump
                "glm_cnt15_20": g_cnt15_20, "glm_prev15_20": g_p15_20, "glm_jump15_20": g_j15_20, "glm_jumpz15_20": g_jz15_20,
                "glm_cnt30_20": g_cnt30_20, "glm_prev30_20": g_p30_20, "glm_jump30_20": g_j30_20, "glm_jumpz30_20": g_jz30_20,
                "glm_cnt30_40": g_cnt30_40, "glm_prev30_40": g_p30_40, "glm_jump30_40": g_j30_40,
                "glm_en30_20": g_en30, "glm_enmax30_20": g_enmax30, "glm_enprev30_20": g_enp30, "glm_enjump30_20": g_enj30,
                "glm_area30_20": g_area30, "glm_cnt15_dn": g_dn15,
                "glm_avail_30": av30, "glm_avail_prev30": avp30,
            }
            # (C) HRRR + SRH05 Environment
            if h_arr is not None:
                for fn, fi in hrrr_map["__cols__"]:
                    rec[fn] = float(h_arr[ci, fi])
            else:
                for fn in HRRR_KEEP:
                    rec[fn] = np.nan
            if s_arr is not None:
                for fn, fi in srh_map["__cols__"]:
                    rec[fn] = float(s_arr[ci, fi])
            else:
                for fn in SRH_KEEP:
                    rec[fn] = np.nan
            # (D) Downstream Terrain
            rec.update(ter_feats)
            rows.append(rec)
            n_kept_frame += 1
        frame_stats.append((ts_ns, n_kept_frame, split_tag))
    return rows, frame_stats

def main():
    t0 = time.time()
    print("=== TORCAST v2 STEP 2: STORM-OBJECT EXTRACTION (2020-10 to 2025-12) ===", flush=True)

    # 1. Load terrain grid
    ter_z = np.load(CACHE / "terrain_mrms_grid.npz")
    _G["ter"] = {k: ter_z[k] for k in ["elev","slope_deg","local_relief","tri_2km","tpi_10km","tpi_25km","grad_x_5km","grad_y_5km"]}

    # 2. Load domain geometry & rasterize domain mask onto MRMS sub-grid
    grid_df = pd.read_parquet("/workspace/tornado-research/phase1/data/grid_cells.parquet")
    gdf_4326 = gpd.read_file("/workspace/tornado-research/phase1/data/grid_cells.geojson")
    dom_4326 = gdf_4326.geometry.union_all()
    _G["dom_bounds"] = dom_4326.bounds
    dom_5070 = gdf_4326.to_crs("EPSG:5070").geometry.union_all()
    from rasterio.features import rasterize
    import rasterio
    tf = rasterio.transform.from_origin(LON0_SUB - DI/2, LAT0_SUB + DJ/2, DI, DJ)
    _G["dom_mask_grid"] = rasterize([(dom_4326, 1)], out_shape=(NY, NX), transform=tf, fill=0, dtype=np.uint8).astype(bool)
    from scipy.spatial import cKDTree
    _G["cell_xy"] = np.column_stack([grid_df["center_lat"].to_numpy(), grid_df["center_lon"].to_numpy() * COS_LAT_REF])
    _G["cell_tree"] = cKDTree(_G["cell_xy"])

    # 3. Load SPC tornadoes inside domain (2020-10..2025-12)
    spc = pd.read_csv("/workspace/tornado-research/1950-2025_actual_tornadoes.csv", low_memory=False)
    spc = spc[spc["yr"] >= 2020].copy()
    spc["ts_utc"] = (pd.to_datetime(spc["date"] + " " + spc["time"], errors="coerce") + pd.Timedelta(hours=6)).dt.tz_localize("UTC")
    spcg = gpd.GeoDataFrame(spc, geometry=gpd.points_from_xy(spc["slon"], spc["slat"]), crs="EPSG:4326").to_crs("EPSG:5070")
    spcg = spcg[spcg.geometry.within(dom_5070) & spcg["ts_utc"].notna()].copy()
    spcg = spcg.sort_values("ts_utc").reset_index(drop=True)
    spcg["tor_id"] = np.arange(len(spcg), dtype=np.int32)
    spcg.drop(columns="geometry").to_parquet(CACHE / "spc_domain_2020_2025.parquet", index=False)
    _G['spc_ts'] = spcg["ts_utc"].dt.as_unit("s").astype("int64").to_numpy()
    _G["spc_lat"] = spcg["slat"].to_numpy(dtype=np.float64)
    _G["spc_lon"] = spcg["slon"].to_numpy(dtype=np.float64)
    _G["spc_id"] = spcg["tor_id"].to_numpy(dtype=np.int32)
    _G["spc_mag"] = spcg["mag"].fillna(-9).to_numpy(dtype=np.int32)
    assert int(_G['spc_ts'].min()) > 1500000000, f"BAD spc_ts min={_G['spc_ts'].min()}"
    print(f"Loaded {len(spcg)} domain SPC tornadoes (2020-2025): {spcg['yr'].value_counts().sort_index().to_dict()}", flush=True)

    # 4. Load HRRR & SRH05 env caches into dict keyed by hour_idx (fork-shared!)
    hrrr_map = {}
    srh_map = {}
    for hp in ["/workspace/tornado-research/phase1b/cache/hrrr_features_7k.npz",
               "/workspace/tornado-research/final_test_2024_2025/cache/hrrr_features_test.npz"]:
        z = np.load(hp, allow_pickle=True)
        names = list(z["feature_names"])
        if "__cols__" not in hrrr_map:
            hrrr_map["__cols__"] = [(fn, names.index(fn)) for fn in HRRR_KEEP]
        arr = z["features"]; hidx = z["hour_idx"]
        for i, h in enumerate(hidx):
            hrrr_map[int(h)] = arr[i]
    for sp in ["/workspace/tornado-research/phase4/cache/srh05_hrrr_7k.npz",
               "/workspace/tornado-research/final_test_2024_2025/cache/srh05_hrrr_test.npz"]:
        z = np.load(sp, allow_pickle=True)
        names = list(z["feature_names"])
        if "__cols__" not in srh_map:
            srh_map["__cols__"] = [(fn, names.index(fn)) for fn in SRH_KEEP]
            srh_map["__u_idx__"] = names.index("s5_ustm")
            srh_map["__v_idx__"] = names.index("s5_vstm")
        arr = z["features"]; hidx = z["hour_idx"]
        for i, h in enumerate(hidx):
            srh_map[int(h)] = arr[i]
    _G["hrrr_map"] = hrrr_map
    _G["srh_map"] = srh_map
    print(f"Loaded env caches: HRRR={len(hrrr_map)-1} hrs, SRH05={len(srh_map)-3} hrs ({time.time()-t0:.1f}s)", flush=True)

    # 5. Build GLM filename lookup dict
    glm_map = {}
    for gd in ["/workspace/tornado-research/phase4/cache/glm_hours",
               "/workspace/tornado-research/final_test_2024_2025/cache/glm_hours"]:
        for f in os.listdir(gd):
            if f.endswith(".npz") and f.startswith("glm_"):
                glm_map[f[4:14]] = os.path.join(gd, f)
    _G["glm_map"] = glm_map
    print(f"Indexed {len(glm_map)} GLM clock-hour files", flush=True)

    # 6. Build list of all 30-min frames (both :00 and :30!) across 2020-10..2025-12
    frames = []
    # Map (ts -> {ll30, ml30}) from both index files
    fmap = {}
    for idx_p in ["/workspace/tornado-research/phase4/cache/mrms_rot_index.npz",
                  "/workspace/tornado-research/final_test_2024_2025/cache/mrms_rot_index_test.npz"]:
        z = np.load(idx_p, allow_pickle=True)
        for i, h in enumerate(z["hour_idx"]):
            h_int = int(h)
            ts = HOURS[h_int]
            # :00 frame
            if z["ll30_t"][i]:
                fmap[int(ts.value)] = (str(z["ll30_t"][i]), str(z["ml30_t"][i]), h_int)
            # :30 frame (at ts - 30 min; env strictly from floor(t-30m, 1h) == h_int - 1!)
            ts_m30 = ts - pd.Timedelta(minutes=30)
            if z["ll30_m30"][i]:
                fmap[int(ts_m30.value)] = (str(z["ll30_m30"][i]), str(z["ml30_m30"][i]), h_int - 1)

    sorted_ts = sorted(fmap.keys())
    step_30_ns = 30 * 60 * 10**9
    for ts_ns in sorted_ts:
        ll30_p, ml30_p, h_idx = fmap[ts_ns]
        prev = fmap.get(ts_ns - step_30_ns)
        ll30_m30_p = prev[0] if prev else ""
        ml30_m30_p = prev[1] if prev else ""
        yr = pd.Timestamp(ts_ns, tz="UTC").year
        split = "train" if yr <= 2022 else ("val" if yr == 2023 else "test")
        frames.append((ts_ns, ll30_p, ml30_p, ll30_m30_p, ml30_m30_p, h_idx, split))

    print(f"Total 30-min frames to process: {len(frames)} (train={sum(1 for x in frames if x[6]=='train')}, val={sum(1 for x in frames if x[6]=='val')}, test={sum(1 for x in frames if x[6]=='test')})", flush=True)

    # 7. Run in parallel across 8 workers (fork shares _G with zero pickle overhead!)
    n_workers = 8
    chunk_sz = 80
    chunks = [frames[i:i+chunk_sz] for i in range(0, len(frames), chunk_sz)]
    all_rows = []
    all_fstats = []
    t1 = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context('fork')) as ex:
        futs = [ex.submit(_process_chunk, ch) for ch in chunks]
        for fut in as_completed(futs):
            r, fs = fut.result()
            all_rows.extend(r)
            all_fstats.extend(fs)
            done += 1
            if done == 1 or done % 10 == 0 or done == len(chunks):
                el = time.time() - t1
                eta = (len(chunks) - done) * el / done
                print(f"  Chunk {done}/{len(chunks)} | objs={len(all_rows):,} | {el:.1f}s elapsed | ETA {eta:.0f}s", flush=True)

    df = pd.DataFrame(all_rows)
    out_pq = CACHE / "storm_objects_2020_2025.parquet"
    df.to_parquet(out_pq, index=False)
    fs_df = pd.DataFrame(all_fstats, columns=["ts_utc_ns", "n_objs", "split"])
    fs_df.to_parquet(CACHE / "frames_processed_2020_2025.parquet", index=False)

    print(f"\n=== DONE IN {time.time()-t0:.1f}s ===", flush=True)
    print(f"Saved {len(df):,} storm objects across {len(fs_df):,} frames -> {out_pq}", flush=True)
    for sp in ["train", "val", "test"]:
        s = df[df["split"] == sp]
        print(f"  {sp:5s}: n_objs={len(s):,}, y30={int(s['y_tor_30m'].sum()):,} ({s['y_tor_30m'].mean()*100:.3f}%), "
              f"y60={int(s['y_tor_60m'].sum()):,} ({s['y_tor_60m'].mean()*100:.3f}%), "
              f"uniq_tor30={s[s['y_tor_30m']==1]['tor_id'].nunique()}, uniq_tor60={s[s['y_tor_60m']==1]['tor_id'].nunique()}", flush=True)

if __name__ == "__main__":
    main()
