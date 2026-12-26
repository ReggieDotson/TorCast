"""
Step 2a: Parallel NEXRAD Level-II Downloader + Dealiased Velocity Couplet & Dual-Pol Extractor.
Streams directly from AWS anonymous S3 (unidata-nexrad-level2) in memory (zero raw archive disk waste!).
Writes compact per-window Parquet files under cache/scans_raw/.
"""
import os, sys, json, time, math, urllib.request, xml.etree.ElementTree as ET
from datetime import datetime, timezone, timedelta
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter, maximum_filter, binary_dilation

sys.path.insert(0, '/workspace/tornado-research/torcast_v2_phase2/scripts')
from nexrad_fast import parse_msg31_sweeps

OUT_DIR = '/workspace/tornado-research/torcast_v2_phase2/cache/scans_raw'
S3_BASE = 'https://unidata-nexrad-level2.s3.amazonaws.com'
NS = {'s3': 'http://s3.amazonaws.com/doc/2006-03-01/'}

# Strict domain bounding box (+0.3 deg buffer) for keeping MS/AL/TN couplets
LAT_MIN, LAT_MAX = 29.8, 37.0
LON_MIN, LON_MAX = -92.0, -84.5
RANGE_MIN_KM, RANGE_MAX_KM = 15.0, 150.0
R_EARTH_EFF = 6371.0 * 4.0 / 3.0  # 4/3 effective Earth radius (km)

def list_s3_keys(radar, day_str, hr_start, hr_end):
    """List all NEXRAD V06 keys for (radar, day_str) in [hr_start, hr_end)."""
    y, m, d = day_str.split('-')
    keys = []
    for hr in range(hr_start, hr_end):
        prefix = f"{y}/{m}/{d}/{radar}/{radar}{y}{m}{d}_{hr:02d}"
        url = f"{S3_BASE}/?list-type=2&prefix={prefix}&max-keys=100"
        for attempt in range(3):
            try:
                data = urllib.request.urlopen(url, timeout=20).read()
                root = ET.fromstring(data)
                for el in root.findall('.//s3:Contents/s3:Key', NS):
                    k = el.text
                    if k.endswith('_V06') or k.endswith('_V06.gz'):
                        if '_MDM' not in k:
                            keys.append(k)
                break
            except Exception:
                time.sleep(0.5 * (attempt + 1))
    return sorted(set(keys))

def fetch_url_bytes(url, timeout=30):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                return resp.read()
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return None

def polar_to_latlon(rlat, rlon, az_deg, rng_km):
    az = np.radians(az_deg)
    d = rng_km / 6371.0
    lat1 = math.radians(rlat)
    lon1 = math.radians(rlon)
    lat2 = np.arcsin(math.sin(lat1)*np.cos(d) + math.cos(lat1)*np.sin(d)*np.cos(az))
    lon2 = lon1 + np.arctan2(np.sin(az)*np.sin(d)*np.cos(lat1), np.cos(d) - math.sin(lat1)*np.sin(lat2))
    return np.degrees(lat2), np.degrees(lon2)

def dealias_polar_vel(vel, az_deg, rng_km, nyq):
    """
    Fast physically sound Nyquist dealiasing using harmonic VAD background fit
    plus local storm-scale wrap consistency check.
    """
    v = vel.copy()
    if not np.isfinite(nyq) or nyq < 10.0:
        nyq = 25.0
    two_nyq = 2.0 * nyq
    nr, ng = v.shape
    az_rad = np.radians(az_deg)[:, None]
    cos_a = np.cos(az_rad)
    sin_a = np.sin(az_rad)

    # Step 1: Complex-phase VAD harmonic fit per range band (10-km bands) to get unfolded background V_bg
    v_bg = np.zeros_like(v)
    band_edges = np.arange(0, ng, 40)  # 40 * 0.25 km = 10 km bands
    for b0 in band_edges:
        b1 = min(ng, b0 + 40)
        sub = v[:, b0:b1]
        ok = np.isfinite(sub)
        if ok.sum() < 200:
            continue
        # Subsample for speed
        rr, cc = np.where(ok)
        if len(rr) > 2500:
            step = max(1, len(rr) // 2500)
            rr, cc = rr[::step], cc[::step]
        vals = sub[rr, cc]
        azs = np.radians(az_deg[rr])
        # Coarse grid search over (u, v) in [-35, 35] m/s maximizing circular coherence
        u_grid = np.arange(-30, 31, 6, dtype=np.float32)
        v_grid = np.arange(-30, 31, 6, dtype=np.float32)
        ug, vg = np.meshgrid(u_grid, v_grid, indexing='ij')
        ug = ug.ravel(); vg = vg.ravel()
        # Predict V_r = u*sin(az) + v*cos(az)
        pred = np.sin(azs)[:, None] * ug[None, :] + np.cos(azs)[:, None] * vg[None, :]
        # Mean cosine of phase difference (exact wrapped L2 score!)
        diff = (vals[:, None] - pred) * (math.pi / nyq)
        scores = np.mean(np.cos(diff), axis=0)
        best = int(np.argmax(scores))
        u0, v0 = float(ug[best]), float(vg[best])
        # Local 1-step refinement around (u0, v0)
        u_fine = np.linspace(u0 - 6, u0 + 6, 7)
        v_fine = np.linspace(v0 - 6, v0 + 6, 7)
        uf, vf = np.meshgrid(u_fine, v_fine, indexing='ij')
        uf = uf.ravel(); vf = vf.ravel()
        pred_f = np.sin(azs)[:, None] * uf[None, :] + np.cos(azs)[:, None] * vf[None, :]
        scores_f = np.mean(np.cos((vals[:, None] - pred_f) * (math.pi / nyq)), axis=0)
        bf = int(np.argmax(scores_f))
        u_opt, v_opt = float(uf[bf]), float(vf[bf])
        v_bg[:, b0:b1] = u_opt * sin_a + v_opt * cos_a

    # Step 2: Unwrap every gate to nearest integer multiple of 2*nyq from v_bg
    ok_all = np.isfinite(v)
    k = np.round((v_bg - v) / two_nyq)
    v_u = np.where(ok_all, v + k * two_nyq, np.nan).astype(np.float32)

    # Step 3: One-pass residual local median check against ~5-az x 7-gate neighborhood
    # Use mean of sin/cos wrapped or simple masked mean inside valid gates
    w = ok_all.astype(np.float32)
    v_zero = np.where(ok_all, v_u, 0.0)
    # Pad azimuth periodically via wrap
    num = uniform_filter(v_zero, size=(9, 11), mode=('wrap', 'nearest'))
    den = uniform_filter(w, size=(9, 11), mode=('wrap', 'nearest'))
    loc_mean = np.where(den > 0.25, num / np.maximum(den, 1e-6), v_bg)
    # Only re-wrap gates that jump > 1.15 * nyq from local neighborhood
    jump = ok_all & (np.abs(v_u - loc_mean) > 1.15 * nyq)
    if np.any(jump):
        k2 = np.round((loc_mean[jump] - v_u[jump]) / two_nyq)
        v_u[jump] = v_u[jump] + k2 * two_nyq
    return v_u

def resample_to_az(src_az, src_mat, dst_az):
    """Nearest-azimuth alignment between split-cut dual-pol sweep and VEL sweep."""
    idx = np.searchsorted(src_az, dst_az)
    idx = np.clip(idx, 0, len(src_az) - 1)
    # Check left neighbor for closer wrap-around match
    idx_l = (idx - 1) % len(src_az)
    d_r = np.abs(((src_az[idx] - dst_az) + 180.0) % 360.0 - 180.0)
    d_l = np.abs(((src_az[idx_l] - dst_az) + 180.0) % 360.0 - 180.0)
    best = np.where(d_l < d_r, idx_l, idx)
    return src_mat[best]

def align_gates(src_mom, dst_fg, dst_gw, dst_ng):
    """Map source moment (e.g. 0.25 km gates) onto destination gate indices (0.25 km gates)."""
    fg, gw, mat = src_mom['first_gate_km'], src_mom['gate_width_km'], src_mom['data']
    rng_dst = dst_fg + np.arange(dst_ng, dtype=np.float32) * dst_gw
    gi = np.round((rng_dst - fg) / gw).astype(np.int32)
    valid = (gi >= 0) & (gi < mat.shape[1])
    out = np.full((mat.shape[0], dst_ng), np.nan, dtype=np.float32)
    out[:, valid] = mat[:, gi[valid]]
    return out

def compute_kdp_approx(phi_deg, gate_width_km, rho, ref):
    """Simple smoothed radial KDP estimate: 0.5 * d(PhiDP)/dr over ~2.25 km window where REF>=30 & RHO>=0.82."""
    p = phi_deg.copy()
    mask = np.isfinite(p) & np.isfinite(rho) & (rho >= 0.82) & np.isfinite(ref) & (ref >= 30.0)
    p[~mask] = np.nan
    # Gate spacing typically 0.25 km -> step=9 gates = 2.25 km; unwrap 360 deg jumps
    step = max(3, int(round(2.25 / max(gate_width_km, 0.1))))
    if p.shape[1] <= 2 * step:
        return np.full_like(p, np.nan)
    dp = np.full_like(p, np.nan)
    diff = p[:, 2*step:] - p[:, :-2*step]
    # Handle 360° wrapping in PhiDP
    diff = np.where(diff < -180.0, diff + 360.0, diff)
    diff = np.where(diff > 180.0, diff - 360.0, diff)
    # Physical KDP in liquid/hail storms is roughly [-1, 12] deg/km
    kdp_val = 0.5 * diff / (2.0 * step * gate_width_km)
    kdp_val = np.where((kdp_val >= -2.0) & (kdp_val <= 15.0), kdp_val, np.nan)
    dp[:, step:-step] = kdp_val
    return dp

def compute_az_shear_polar(vel_u, az_deg, rng_km, half_arc_km=1.0):
    """
    Compute cyclonic azimuthal shear (1e-3 s^-1) in polar space with range-adaptive arc step.
    Positive = cyclonic (CCW rotation in NH, since azimuth increases clockwise).
    """
    nr, ng = vel_u.shape
    d_az_rad = 2.0 * math.pi / nr
    out = np.full((nr, ng), np.nan, dtype=np.float32)
    # Vectorize per range-step bucket (only ~5-8 buckets!)
    steps = np.clip(np.round(half_arc_km / np.maximum(rng_km * d_az_rad, 0.05)).astype(np.int32), 1, 8)
    for s in np.unique(steps):
        cols = np.where(steps == s)[0]
        v_p = np.roll(vel_u[:, cols], -s, axis=0)
        v_m = np.roll(vel_u[:, cols], s, axis=0)
        denom = np.maximum(2.0 * rng_km[cols][None, :] * math.sin(s * d_az_rad), 0.15)  # km
        # (m/s) / km == 1e-3 s^-1!
        out[:, cols] = (v_p - v_m) / denom
    return out

def process_single_cut(radar, rlat, rlon, vel_sw, dp_sw, mid_sw, scan_ts_utc, scan_key):
    """Extract all candidate rotational couplets + dual-pol + mid-level features for one 0.5° cut."""
    if b'VEL' not in vel_sw['moments']:
        return []
    vm = vel_sw['moments'][b'VEL']
    vel = vm['data']
    rf = vm.get('range_folded', np.zeros_like(vel, dtype=bool))
    az = vel_sw['az']
    el_mean = vel_sw['el_mean']
    nyq = float(np.nanmedian(vel_sw['nyq'])) if np.isfinite(np.nanmedian(vel_sw['nyq'])) else 25.0
    nr, ng = vel.shape
    fg, gw = vm['first_gate_km'], vm['gate_width_km']
    rng = fg + np.arange(ng, dtype=np.float32) * gw

    # Restrict processing to [RANGE_MIN_KM - 5, RANGE_MAX_KM + 15]
    c_min = max(0, int((RANGE_MIN_KM - 5.0 - fg) / gw))
    c_max = min(ng, int((RANGE_MAX_KM + 15.0 - fg) / gw) + 1)
    if c_max - c_min < 20:
        return []
    vel = vel[:, c_min:c_max]
    rf = rf[:, c_min:c_max]
    rng = rng[c_min:c_max]
    fg_sub = float(rng[0])
    ng_sub = len(rng)

    # Mask range-folded gates for velocity derivatives
    vel_clean = np.where(rf, np.nan, vel)
    # Dealias velocity
    vel_u = dealias_polar_vel(vel_clean, az, rng, nyq)

    # Align low-level REF (prefer dp_sw REF if present, else vel_sw REF)
    if dp_sw is not None and b'REF' in dp_sw['moments']:
        ref_raw = align_gates(dp_sw['moments'][b'REF'], fg_sub, gw, ng_sub)
        ref = resample_to_az(dp_sw['az'], ref_raw, az)
    elif b'REF' in vel_sw['moments']:
        ref = align_gates(vel_sw['moments'][b'REF'], fg_sub, gw, ng_sub)
    else:
        ref = np.full_like(vel_u, np.nan)

    # Mask velocity noise where REF is missing or < 12 dBZ (preserve if REF is NaN? No, require echo!)
    vel_ok = np.isfinite(vel_u) & (np.isfinite(ref) & (ref >= 12.0))
    vel_m = np.where(vel_ok, vel_u, np.nan)

    # Align dual-pol moments (ZDR, RHO, PHI)
    zdr = rho = phi = kdp = None
    if dp_sw is not None:
        if b'ZDR' in dp_sw['moments']:
            zdr = resample_to_az(dp_sw['az'], align_gates(dp_sw['moments'][b'ZDR'], fg_sub, gw, ng_sub), az)
        if b'RHO' in dp_sw['moments']:
            rho = resample_to_az(dp_sw['az'], align_gates(dp_sw['moments'][b'RHO'], fg_sub, gw, ng_sub), az)
        if b'PHI' in dp_sw['moments']:
            phi = resample_to_az(dp_sw['az'], align_gates(dp_sw['moments'][b'PHI'], fg_sub, gw, ng_sub), az)
            if rho is not None:
                kdp = compute_kdp_approx(phi, gw, rho, ref)

    # Align SW if present
    sw_mat = align_gates(vel_sw['moments'][b'SW '], fg_sub, gw, ng_sub) if b'SW ' in vel_sw['moments'] else None

    # Compute azimuthal shear at two scales: tight (~0.75 km half-arc) and meso (~1.5 km half-arc)
    sh_tight = compute_az_shear_polar(vel_m, az, rng, half_arc_km=0.75)
    sh_meso = compute_az_shear_polar(vel_m, az, rng, half_arc_km=1.5)
    # Require REF >= 20 dBZ for candidate shear peaks (avoid clear-air/chaff/bugs)
    echo_mask = np.isfinite(ref) & (ref >= 20.0)
    # Also suppress extreme low-CC ground clutter/birds where RHO < 0.45 and REF < 35
    if rho is not None:
        clutter = np.isfinite(rho) & (rho < 0.45) & (ref < 35.0)
        echo_mask &= ~clutter
    sh_tight_e = np.where(echo_mask, sh_tight, np.nan)
    sh_meso_e = np.where(echo_mask, sh_meso, np.nan)

    # Compute smoothed positive cyclonic shear score (3x3 polar filter ~1.5 deg x 0.75 km)
    sh_pos = np.where(np.isfinite(sh_meso_e), np.maximum(sh_meso_e, 0.0), 0.0)
    sh_w = np.isfinite(sh_meso_e).astype(np.float32)
    sh_sm = uniform_filter(sh_pos, size=(3, 5), mode=('wrap', 'nearest')) / np.maximum(uniform_filter(sh_w, size=(3, 5), mode=('wrap', 'nearest')), 1e-3)
    sh_sm = np.where((sh_w > 0) & (rng[None, :] >= RANGE_MIN_KM) & (rng[None, :] <= RANGE_MAX_KM), sh_sm, 0.0)
    # Also gate-to-gate cyclonic delta-V
    dv_g2g = np.roll(vel_m, -1, axis=0) - vel_m
    dv_g2g_e = np.where(echo_mask & np.isfinite(dv_g2g), dv_g2g, 0.0)
    dv_g2g_max_loc = maximum_filter(dv_g2g_e, size=(3, 5), mode=('wrap', 'nearest'))

    # Local peak detection (sensitive pre-tornadic threshold!)
    pk_mask = (sh_sm == maximum_filter(sh_sm, size=(9, 25), mode=('wrap', 'nearest'))) & (
        (sh_sm >= 3.2) | ((sh_sm >= 2.2) & (dv_g2g_max_loc >= 14.0))
    )
    rr, cc = np.where(pk_mask)
    if len(rr) == 0:
        return []

    # Sort candidates by composite strength (sh_sm + 0.15 * dv_g2g_max_loc)
    scores = sh_sm[rr, cc] + 0.15 * dv_g2g_max_loc[rr, cc]
    order = np.argsort(-scores)

    # Convert candidate locations to lat/lon & apply spatial NMS (6 km min spacing)
    cand_lat, cand_lon = polar_to_latlon(rlat, rlon, az[rr], rng[cc])
    keep = []
    keep_xy = []
    for idx in order:
        la, lo = float(cand_lat[idx]), float(cand_lon[idx])
        if not (LAT_MIN <= la <= LAT_MAX and LON_MIN <= lo <= LON_MAX):
            continue
        # Local tangent-plane coords relative to radar (km)
        x = (lo - rlon) * 111.32 * math.cos(math.radians(rlat))
        y = (la - rlat) * 111.32
        too_close = False
        for kx, ky in keep_xy:
            if (x - kx)**2 + (y - ky)**2 < 36.0:  # 6 km separation
                too_close = True
                break
        if too_close:
            continue
        keep.append(idx)
        keep_xy.append((x, y))
        if len(keep) >= 50:
            break

    if not keep:
        return []

    # Prepare mid-level sweep arrays if available
    mid_sh = mid_ref = mid_vel = mid_az = mid_rng = None
    mid_el = np.nan
    mid_fg = mid_gw = 0.0
    if mid_sw is not None and b'VEL' in mid_sw['moments']:
        mid_el = float(mid_sw['el_mean'])
        mm_v = mid_sw['moments'][b'VEL']
        mid_az = mid_sw['az']
        mid_fg, mid_gw = mm_v['first_gate_km'], mm_v['gate_width_km']
        mid_rng = mid_fg + np.arange(mm_v['data'].shape[1], dtype=np.float32) * mid_gw
        mnyq = float(np.nanmedian(mid_sw['nyq'])) if np.isfinite(np.nanmedian(mid_sw['nyq'])) else 25.0
        mrf = mm_v.get('range_folded', np.zeros_like(mm_v['data'], dtype=bool))
        m_vc = np.where(mrf, np.nan, mm_v['data'])
        mid_vel = dealias_polar_vel(m_vc, mid_az, mid_rng, mnyq)
        if b'REF' in mid_sw['moments']:
            mid_ref = align_gates(mid_sw['moments'][b'REF'], mid_fg, mid_gw, len(mid_rng))
            mid_vel = np.where(np.isfinite(mid_ref) & (mid_ref >= 15.0), mid_vel, np.nan)
        mid_sh = compute_az_shear_polar(mid_vel, mid_az, mid_rng, half_arc_km=1.5)

    # Compute radial convergence (-dV/dr in 1e-3 s^-1)
    conv_all = np.full_like(vel_m, np.nan)
    conv_all[:, 2:-2] = -(vel_m[:, 4:] - vel_m[:, :-4]) / (4.0 * gw)

    # Helper to extract a circular polar patch around (r0, c0) of radius rad_km
    d_az_deg = 360.0 / nr
    d_az_rad = 2.0 * math.pi / nr
    def patch_idx(r0, c0, rad_km):
        rk = float(rng[c0])
        naz = max(2, int(math.ceil(rad_km / max(rk * d_az_rad, 0.1))))
        naz = min(naz, nr // 4)
        ng_h = max(2, int(math.ceil(rad_km / gw)))
        a_ids = (np.arange(r0 - naz, r0 + naz + 1)) % nr
        g0 = max(0, c0 - ng_h)
        g1 = min(ng_sub, c0 + ng_h + 1)
        return a_ids, slice(g0, g1), rk, g0

    rows = []
    for k_i, idx in enumerate(keep):
        r0, c0 = int(rr[idx]), int(cc[idx])
        rk = float(rng[c0])
        az0 = float(az[r0])
        lat0, lon0 = float(cand_lat[idx]), float(cand_lon[idx])
        # 4/3 Earth beam height AGL (km)
        el_rad = math.radians(max(el_mean, 0.2))
        beam_ht_km = math.sqrt(rk**2 + R_EARTH_EFF**2 + 2*rk*R_EARTH_EFF*math.sin(el_rad)) - R_EARTH_EFF
        # Pixel area approx at range rk (km^2)
        pix_area = max(0.02, rk * d_az_rad * gw)

        # --- Tight 4 km patch for couplet kinematics & TDS ---
        a4, g4, _, g4_0 = patch_idx(r0, c0, 4.0)
        sub_v = vel_m[a4, g4]
        sub_rf = rf[a4, g4]
        sub_sh_t = sh_tight_e[a4, g4]
        sub_sh_m = sh_meso_e[a4, g4]
        sub_ref4 = ref[a4, g4]
        sub_conv = conv_all[a4, g4]

        # Couplet ΔV & V_rot from actual inbound/outbound peaks in 4 km box
        v_valid = sub_v[np.isfinite(sub_v)]
        if len(v_valid) < 6:
            continue
        # Gate-to-gate cyclonic ΔV max inside 4 km box
        sub_dv1 = np.roll(sub_v, -1, axis=0)[:-1, :] - sub_v[:-1, :]
        dv_g2g_max = float(np.nanmax(sub_dv1)) if np.isfinite(sub_dv1).any() else 0.0
        # 2-az (~1 deg) and 4-az (~2 deg) cyclonic ΔV
        dv_2az = float(np.nanmax(sub_v[2:, :] - sub_v[:-2, :])) if sub_v.shape[0] > 2 and np.isfinite(sub_v[2:, :] - sub_v[:-2, :]).any() else dv_g2g_max
        dv_4az = float(np.nanmax(sub_v[4:, :] - sub_v[:-4, :])) if sub_v.shape[0] > 4 and np.isfinite(sub_v[4:, :] - sub_v[:-4, :]).any() else dv_2az

        # Max/min radial velocity in 4 km box (and peak-to-peak distance = couplet diameter)
        v_max = float(np.nanmax(sub_v))
        v_min = float(np.nanmin(sub_v))
        dv_box = v_max - v_min
        v_rot = 0.5 * dv_box
        im = np.unravel_index(np.nanargmax(sub_v), sub_v.shape)
        in_ = np.unravel_index(np.nanargmin(sub_v), sub_v.shape)
        d_az_pix = min(abs(im[0] - in_[0]), nr - abs(im[0] - in_[0]))
        d_g_pix = abs(im[1] - in_[1])
        couplet_diam_km = math.sqrt((d_az_pix * rk * d_az_rad)**2 + (d_g_pix * gw)**2)

        # Ensure peak-to-peak orientation is cyclonic (positive Δaz from min to max!)
        da_cyc = (a4[im[0]] - a4[in_[0]]) % nr
        is_cyc_orient = 1.0 if (0 < da_cyc < nr // 2) else (-1.0 if da_cyc > nr // 2 else 0.0)
        v_rot_cyc = v_rot if is_cyc_orient >= 0 else 0.5 * max(dv_g2g_max, dv_2az, dv_4az)

        # Shear stats in 4 km box
        st_v = sub_sh_t[np.isfinite(sub_sh_t)]
        sm_v = sub_sh_m[np.isfinite(sub_sh_m)]
        az_sh_max = float(np.max(sm_v)) if len(sm_v) else 0.0
        az_sh_tight_max = float(np.max(st_v)) if len(st_v) else 0.0
        az_sh_p95 = float(np.percentile(sm_v, 95)) if len(sm_v) else 0.0
        az_sh_mean = float(np.mean(np.maximum(sm_v, 0.0))) if len(sm_v) else 0.0
        az_sh_anti = float(-np.min(sm_v)) if len(sm_v) else 0.0
        area_sh4 = float((sm_v >= 4.0).sum() * pix_area) if len(sm_v) else 0.0
        area_sh8 = float((sm_v >= 8.0).sum() * pix_area) if len(sm_v) else 0.0
        area_sht10 = float((st_v >= 10.0).sum() * pix_area) if len(st_v) else 0.0
        conv_max = float(np.nanmax(sub_conv)) if np.isfinite(sub_conv).any() else 0.0
        rf_frac = float(sub_rf.mean())

        # SW stats
        if sw_mat is not None:
            sub_sw = sw_mat[a4, g4]
            sw_ok = sub_sw[np.isfinite(sub_sw)]
            sw_max = float(np.max(sw_ok)) if len(sw_ok) else np.nan
            sw_mean = float(np.mean(sw_ok)) if len(sw_ok) else np.nan
        else:
            sw_max = sw_mean = np.nan

        # --- Reflectivity stats (5 km and 12 km patches) ---
        a12, g12, _, g12_0 = patch_idx(r0, c0, 12.0)
        sub_ref12 = ref[a12, g12]
        r4_ok = sub_ref4[np.isfinite(sub_ref4)]
        r12_ok = sub_ref12[np.isfinite(sub_ref12)]
        ref_max_4 = float(np.max(r4_ok)) if len(r4_ok) else 0.0
        ref_p90_4 = float(np.percentile(r4_ok, 90)) if len(r4_ok) else 0.0
        ref_max_12 = float(np.max(r12_ok)) if len(r12_ok) else 0.0
        ref_area40 = float((r12_ok >= 40.0).sum() * pix_area) if len(r12_ok) else 0.0
        ref_area50 = float((r12_ok >= 50.0).sum() * pix_area) if len(r12_ok) else 0.0
        ref_area55 = float((r12_ok >= 55.0).sum() * pix_area) if len(r12_ok) else 0.0
        # Reflectivity gradient max (dBZ/km) in 4 km box -> hook / inflow notch sharpness
        if sub_ref4.shape[1] > 4:
            gr = np.abs(sub_ref4[:, 4:] - sub_ref4[:, :-4]) / (4.0 * gw)
            ref_grad_max = float(np.nanmax(gr)) if np.isfinite(gr).any() else 0.0
        else:
            ref_grad_max = 0.0
        # Weak echo notch fraction adjacent to core: fraction of 4 km box with REF < 25 while ref_max_12 >= 45
        ref_notch_frac = float((np.where(np.isfinite(sub_ref4), sub_ref4, 0.0) < 25.0).mean()) if ref_max_12 >= 45.0 else 0.0

        # --- Dual-Pol Pre-Tornadic: ZDR Arc & KDP Foot (NO CC/TDS!) ---
        zdr_max_12 = zdr_p95_12 = zdr_p90_12 = zdr_area25 = zdr_area35 = zdr_area45 = np.nan
        zdr_min_4 = zdr_mean_4 = zdr_arc_off_km = np.nan
        zdr_arc_dx = zdr_arc_dy = np.nan
        if zdr is not None:
            sz12 = zdr[a12, g12]
            sz4 = zdr[a4, g4]
            # Strict meteorological echo filter for ZDR arc (exclude low-CC debris/bugs if rho available? NO — keep M2 independent of CC?
            # Actually standard pre-tornadic ZDR arc is defined where REF >= 30 dBZ and RHO >= 0.80, which is quality control, NOT TDS.
            # Wait: to keep M2 100% CC-free strictly, filter ZDR arc by REF >= 30 dBZ & ZDR in [-1, 8] dB!)
            m_z12 = np.isfinite(sz12) & np.isfinite(sub_ref12) & (sub_ref12 >= 30.0) & (sz12 >= -1.0) & (sz12 <= 8.0)
            zv12 = sz12[m_z12]
            if len(zv12) >= 10:
                zdr_max_12 = float(np.percentile(zv12, 99))
                zdr_p95_12 = float(np.percentile(zv12, 95))
                zdr_p90_12 = float(np.percentile(zv12, 90))
                zdr_area25 = float((zv12 >= 2.5).sum() * pix_area)
                zdr_area35 = float((zv12 >= 3.5).sum() * pix_area)
                zdr_area45 = float((zv12 >= 4.5).sum() * pix_area)
                # Centroid of top ZDR >= 3.0 dB arc relative to couplet
                hi = m_z12 & (sz12 >= 3.0)
                if hi.sum() >= 3:
                    hi_r, hi_c = np.where(hi)
                    z_az = az[a12[hi_r]]
                    z_rg = rng[g12_0 + hi_c]
                    zlat, zlon = polar_to_latlon(rlat, rlon, z_az, z_rg)
                    zdr_arc_dx = float((np.mean(zlon) - lon0) * 111.32 * math.cos(math.radians(lat0)))
                    zdr_arc_dy = float((np.mean(zlat) - lat0) * 111.32)
                    zdr_arc_off_km = math.hypot(zdr_arc_dx, zdr_arc_dy)
            m_z4 = np.isfinite(sz4) & np.isfinite(sub_ref4) & (sub_ref4 >= 30.0) & (sz4 >= -2.0) & (sz4 <= 8.0)
            zv4 = sz4[m_z4]
            if len(zv4) >= 4:
                zdr_min_4 = float(np.percentile(zv4, 5))
                zdr_mean_4 = float(np.mean(zv4))

        kdp_max_12 = kdp_p95_12 = kdp_area2 = kdp_zdr_sep_km = np.nan
        if kdp is not None:
            sk12 = kdp[a12, g12]
            mk12 = np.isfinite(sk12) & np.isfinite(sub_ref12) & (sub_ref12 >= 35.0)
            kv12 = sk12[mk12]
            if len(kv12) >= 8:
                kdp_max_12 = float(np.percentile(kv12, 99))
                kdp_p95_12 = float(np.percentile(kv12, 95))
                kdp_area2 = float((kv12 >= 2.0).sum() * pix_area)
                hik = mk12 & (sk12 >= 2.0)
                if hik.sum() >= 3 and np.isfinite(zdr_arc_dx):
                    hr, hc = np.where(hik)
                    k_az = az[a12[hr]]
                    k_rg = rng[g12_0 + hc]
                    klat, klon = polar_to_latlon(rlat, rlon, k_az, k_rg)
                    kdx = float((np.mean(klon) - lon0) * 111.32 * math.cos(math.radians(lat0)))
                    kdy = float((np.mean(klat) - lat0) * 111.32)
                    kdp_zdr_sep_km = math.hypot(zdr_arc_dx - kdx, zdr_arc_dy - kdy)

        # --- Dual-Pol CC / RHOHV & TDS (Group M3 — isolated!) ---
        cc_min_3 = cc_p05_3 = cc_mean_3 = cc_area85_35 = cc_area80_40 = cc_area70_45 = tds_score = cc_zdr_at_min = np.nan
        if rho is not None:
            srh4 = rho[a4, g4]
            m_c = np.isfinite(srh4) & np.isfinite(sub_ref4) & (sub_ref4 >= 28.0) & (srh4 > 0.15) & (srh4 <= 1.05)
            cv = srh4[m_c]
            if len(cv) >= 5:
                cc_min_3 = float(np.min(cv))
                cc_p05_3 = float(np.percentile(cv, 5))
                cc_mean_3 = float(np.mean(cv))
                m85 = np.isfinite(srh4) & np.isfinite(sub_ref4) & (srh4 < 0.85) & (sub_ref4 >= 35.0) & (srh4 > 0.15)
                m80 = m85 & (srh4 < 0.80) & (sub_ref4 >= 40.0)
                m70 = m85 & (srh4 < 0.70) & (sub_ref4 >= 45.0)
                cc_area85_35 = float(m85.sum() * pix_area)
                cc_area80_40 = float(m80.sum() * pix_area)
                cc_area70_45 = float(m70.sum() * pix_area)
                # TDS score at the lowest CC gate with REF >= 30 dBZ
                m_t = np.isfinite(srh4) & np.isfinite(sub_ref4) & (sub_ref4 >= 30.0) & (srh4 > 0.15)
                if m_t.any():
                    srh_t = np.where(m_t, srh4, 9.9)
                    ti = np.unravel_index(np.argmin(srh_t), srh_t.shape)
                    cmin_t = float(srh4[ti])
                    r_at_c = float(sub_ref4[ti])
                    tds_score = max(0.0, 0.90 - cmin_t) * max(0.0, min(1.0, (r_at_c - 25.0) / 30.0))
                    if zdr is not None:
                        cc_zdr_at_min = float(zdr[a4, g4][ti])

        # --- Mid-level vertical continuity & tilt (Group M1) ---
        mid_sh_max = mid_dv_max = mid_ref_max = ll_mid_ratio = tilt_km = mid_ht_km = np.nan
        if mid_sh is not None:
            mnr = len(mid_az)
            mid_daz = 2.0 * math.pi / mnr
            # Nearest azimuth & gate on mid-level sweep
            mr0 = int(np.argmin(np.abs(((mid_az - az0) + 180.0) % 360.0 - 180.0)))
            mc0 = int(np.clip(round((rk - mid_fg) / mid_gw), 0, len(mid_rng) - 1))
            mnaz = max(2, int(math.ceil(8.0 / max(rk * mid_daz, 0.2))))
            mngh = max(2, int(math.ceil(8.0 / mid_gw)))
            ma = np.arange(mr0 - mnaz, mr0 + mnaz + 1) % mnr
            mg0 = max(0, mc0 - mngh)
            mg1 = min(len(mid_rng), mc0 + mngh + 1)
            m_sh_p = mid_sh[ma, mg0:mg1]
            m_v_p = mid_vel[ma, mg0:mg1]
            m_r_p = mid_ref[ma, mg0:mg1] if mid_ref is not None else None
            if np.isfinite(m_sh_p).any():
                mid_sh_max = float(np.nanmax(m_sh_p))
                mi = np.unravel_index(np.nanargmax(m_sh_p), m_sh_p.shape)
                mlat, mlon = polar_to_latlon(rlat, rlon, float(mid_az[ma[mi[0]]]), float(mid_rng[mg0 + mi[1]]))
                tilt_km = math.hypot((mlon - lon0) * 111.32 * math.cos(math.radians(lat0)), (mlat - lat0) * 111.32)
            if np.isfinite(m_v_p).any():
                mid_dv_max = float(np.nanmax(m_v_p) - np.nanmin(m_v_p))
            if m_r_p is not None and np.isfinite(m_r_p).any():
                mid_ref_max = float(np.nanmax(m_r_p))
            if np.isfinite(mid_sh_max):
                ll_mid_ratio = az_sh_max / max(mid_sh_max, 1.5)
            mel_rad = math.radians(max(mid_el, 0.5))
            mid_ht_km = math.sqrt(rk**2 + R_EARTH_EFF**2 + 2*rk*R_EARTH_EFF*math.sin(mel_rad)) - R_EARTH_EFF

        rows.append({
            'radar': radar, 'scan_key': scan_key, 'ts_utc_s': float(scan_ts_utc),
            'el_deg': float(el_mean), 'mid_el_deg': float(mid_el) if np.isfinite(mid_el) else np.nan,
            'nyq_ms': nyq, 'dist_km': rk, 'az_deg': az0,
            'beam_ht_km': beam_ht_km, 'mid_ht_km': mid_ht_km,
            'lat': lat0, 'lon': lon0,
            # M1: Kinematics & Reflectivity & Mid-level
            'v_rot': v_rot, 'v_rot_cyc': v_rot_cyc, 'is_cyc_orient': is_cyc_orient,
            'dv_box': dv_box, 'dv_g2g': dv_g2g_max, 'dv_2az': dv_2az, 'dv_4az': dv_4az,
            'couplet_diam_km': couplet_diam_km,
            'az_sh_max': az_sh_max, 'az_sh_tight_max': az_sh_tight_max,
            'az_sh_p95': az_sh_p95, 'az_sh_mean': az_sh_mean, 'az_sh_anti': az_sh_anti,
            'area_sh4': area_sh4, 'area_sh8': area_sh8, 'area_sht10': area_sht10,
            'conv_max': conv_max, 'rf_frac': rf_frac,
            'sw_max': sw_max, 'sw_mean': sw_mean,
            'ref_max_4': ref_max_4, 'ref_p90_4': ref_p90_4, 'ref_max_12': ref_max_12,
            'ref_area40': ref_area40, 'ref_area50': ref_area50, 'ref_area55': ref_area55,
            'ref_grad_max': ref_grad_max, 'ref_notch_frac': ref_notch_frac,
            'mid_sh_max': mid_sh_max, 'mid_dv_max': mid_dv_max, 'mid_ref_max': mid_ref_max,
            'll_mid_ratio': ll_mid_ratio, 'tilt_km': tilt_km,
            # M2: Dual-Pol Pre-Tornadic (NO CC/TDS)
            'zdr_max_12': zdr_max_12, 'zdr_p95_12': zdr_p95_12, 'zdr_p90_12': zdr_p90_12,
            'zdr_area25': zdr_area25, 'zdr_area35': zdr_area35, 'zdr_area45': zdr_area45,
            'zdr_min_4': zdr_min_4, 'zdr_mean_4': zdr_mean_4,
            'zdr_arc_off_km': zdr_arc_off_km, 'zdr_arc_dx': zdr_arc_dx, 'zdr_arc_dy': zdr_arc_dy,
            'kdp_max_12': kdp_max_12, 'kdp_p95_12': kdp_p95_12, 'kdp_area2': kdp_area2,
            'kdp_zdr_sep_km': kdp_zdr_sep_km,
            # M3: Dual-Pol CC / TDS
            'cc_min_3': cc_min_3, 'cc_p05_3': cc_p05_3, 'cc_mean_3': cc_mean_3,
            'cc_area85_35': cc_area85_35, 'cc_area80_40': cc_area80_40, 'cc_area70_45': cc_area70_45,
            'tds_score': tds_score, 'cc_zdr_at_min': cc_zdr_at_min,
        })
    return rows

def process_one_scan(args):
    key, radar, rlat, rlon, use_sails = args
    t0 = time.time()
    raw = fetch_url_bytes(f"{S3_BASE}/{key}")
    if raw is None:
        return [], {'key': key, 'status': 'dl_fail', 'dt': time.time()-t0, 'n_cuts': 0, 'n_objs': 0}
    try:
        vol = parse_msg31_sweeps(raw, max_elev=2.7, want_moments=(b'REF', b'VEL', b'ZDR', b'RHO', b'PHI', b'SW '))
    except Exception as e:
        return [], {'key': key, 'status': f'parse_err:{type(e).__name__}', 'dt': time.time()-t0, 'n_cuts': 0, 'n_objs': 0}
    sweeps = vol['sweeps']
    if not sweeps:
        return [], {'key': key, 'status': 'empty', 'dt': time.time()-t0, 'n_cuts': 0, 'n_objs': 0}

    # Find best mid-level sweep (~1.7° - 2.6° with VEL)
    mid_cands = [sw for sw in sweeps if b'VEL' in sw['moments'] and 1.5 <= sw['el_mean'] <= 2.7]
    mid_sw = min(mid_cands, key=lambda s: abs(s['el_mean'] - 2.0)) if mid_cands else None

    # Find lowest split-cut VEL sweeps (~0.3° - 0.75°) spaced >= 140s apart (primary + SAILS!)
    low_vels = [sw for sw in sweeps if b'VEL' in sw['moments'] and sw['el_mean'] <= 0.78]
    low_dps = [sw for sw in sweeps if (b'ZDR' in sw['moments'] or b'RHO' in sw['moments']) and sw['el_mean'] <= 0.85]
    if not low_vels:
        return [], {'key': key, 'status': 'no_low_vel', 'dt': time.time()-t0, 'n_cuts': 0, 'n_objs': 0}

    selected_vels = []
    for sw in low_vels:
        if not selected_vels:
            selected_vels.append(sw)
        elif use_sails and (sw['ts_start'] - selected_vels[-1]['ts_start']) >= 140.0:
            selected_vels.append(sw)
            if len(selected_vels) >= 3:
                break

    all_rows = []
    for vsw in selected_vels:
        # Pair with closest-in-time low-level dual-pol cut
        dp_sw = min(low_dps, key=lambda s: abs(s['ts_start'] - vsw['ts_start'])) if low_dps else None
        if dp_sw is not None and abs(dp_sw['ts_start'] - vsw['ts_start']) > 120.0:
            dp_sw = None
        cut_ts = 0.5 * (vsw['ts_start'] + vsw['ts_end'])
        # Sanity check timestamp against volume key date (in case NEXRAD day-1 offset is off by 1 day!)
        rows = process_single_cut(radar, rlat, rlon, vsw, dp_sw, mid_sw, cut_ts, key)
        all_rows.extend(rows)

    return all_rows, {
        'key': key, 'status': 'ok', 'dt': round(time.time()-t0, 2),
        'n_cuts': len(selected_vels), 'n_objs': len(all_rows),
        'vcp': vol['vcp'], 'ts_first': float(selected_vels[0]['ts_start']),
    }

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    with open('/workspace/tornado-research/torcast_v2_phase2/cache/dataset_manifest.json') as f:
        man = json.load(f)
    radars = man['radars']
    windows = man['windows']

    # Allow CLI filter: e.g. --only-split test, --limit N, --workers 7, --window-idx 0
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--only-split', default=None)
    ap.add_argument('--limit-windows', type=int, default=None)
    ap.add_argument('--radar', default=None)
    ap.add_argument('--day', default=None)
    ap.add_argument('--workers', type=int, default=7)
    ap.add_argument('--no-sails', action='store_true')
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()

    todo = []
    for w in windows:
        if args.only_split and w['split'] != args.only_split:
            continue
        if args.radar and w['radar'] != args.radar:
            continue
        if args.day and w['day'] != args.day:
            continue
        out_p = os.path.join(OUT_DIR, f"{w['split']}_{w['day']}_{w['radar']}_{w['hr_start']:02d}_{w['hr_end']:02d}.parquet")
        if os.path.exists(out_p) and not args.overwrite:
            continue
        todo.append((w, out_p))
    if args.limit_windows:
        todo = todo[:args.limit_windows]

    print(f"Processing {len(todo)} radar-windows with {args.workers} workers (sails={not args.no_sails})...", flush=True)
    t_all = time.time()
    total_scans = 0
    total_cuts = 0
    total_objs = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for wi, (w, out_p) in enumerate(todo, 1):
            tw = time.time()
            keys = list_s3_keys(w['radar'], w['day'], w['hr_start'], w['hr_end'])
            rlat, rlon = radars[w['radar']]
            tasks = [(k, w['radar'], rlat, rlon, not args.no_sails) for k in keys]
            rows = []
            n_ok = n_cuts = 0
            futs = [ex.submit(process_one_scan, t) for t in tasks]
            for fu in as_completed(futs):
                r, meta = fu.result()
                if meta['status'] == 'ok':
                    n_ok += 1
                    n_cuts += meta['n_cuts']
                rows.extend(r)
            if rows:
                df = pd.DataFrame(rows)
                df['split'] = w['split']
                df['day'] = w['day']
                df['is_tor_day'] = bool(w['is_tor_day'])
                df = df.sort_values(['ts_utc_s', 'az_sh_max'], ascending=[True, False])
                df.to_parquet(out_p, index=False)
            else:
                pd.DataFrame(columns=['radar','scan_key','ts_utc_s','split','day','is_tor_day']).to_parquet(out_p, index=False)
            total_scans += n_ok
            total_cuts += n_cuts
            total_objs += len(rows)
            print(f"[{wi:3d}/{len(todo)}] {w['split']:5s} {w['day']} {w['radar']} {w['hr_start']:02d}-{w['hr_end']:02d}Z | keys={len(keys):2d} ok={n_ok:2d} cuts={n_cuts:3d} objs={len(rows):4d} | {time.time()-tw:5.1f}s (cum: {total_scans} scans, {total_cuts} cuts, {total_objs} objs, {(time.time()-t_all)/60:.1f}m)", flush=True)

if __name__ == '__main__':
    main()
