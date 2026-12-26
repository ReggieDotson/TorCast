"""
TorCast v2 Phase 5 — Step 1: Fast Parallel HTTP Range Pull of True HRRR Mid-Level Profiles
Pulls 31 exact fields from public AWS noaa-hrrr-bdp-pds wrfsfcf00.grib2 (anl) across all
403 unique UTC hours spanned by the 36 benchmark days (2021-2025).
Computes exact Bolton(1980) theta-e, RH, dewpoint depression, moist-adiabatic DCAPE,
mid-level dry-air entrainment, lapse rates, storm-relative winds/ventilation, bulk shear,
and upstream SW60/S60 inflow gradients — zero future lookahead (uses exact floor UTC hour!).
Saves /workspace/tornado-research/torcast_v2_phase5/cache/hrrr_p5_profiles.parquet (257,387 rows).
"""
import math, os, sys, time, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import eccodes
from scipy.spatial import cKDTree

P4_PARQUET = Path('/workspace/tornado-research/torcast_v2_phase4/cache/fused_storms_p4.parquet')
OUT_PATH = Path('/workspace/tornado-research/torcast_v2_phase5/cache/hrrr_p5_profiles.parquet')

TARGETS = [
    ("HGT", "500 mb"), ("TMP", "500 mb"), ("DPT", "500 mb"), ("UGRD", "500 mb"), ("VGRD", "500 mb"),
    ("HGT", "700 mb"), ("TMP", "700 mb"), ("DPT", "700 mb"), ("UGRD", "700 mb"), ("VGRD", "700 mb"),
    ("HGT", "850 mb"), ("TMP", "850 mb"), ("DPT", "850 mb"), ("UGRD", "850 mb"), ("VGRD", "850 mb"),
    ("TMP", "925 mb"), ("DPT", "925 mb"), ("UGRD", "925 mb"), ("VGRD", "925 mb"),
    ("PRES", "surface"), ("HGT", "surface"),
    ("TMP", "2 m above ground"), ("DPT", "2 m above ground"),
    ("UGRD", "10 m above ground"), ("VGRD", "10 m above ground"),
    ("USTM", "0-6000 m above ground"), ("VSTM", "0-6000 m above ground"),
    ("VUCSH", "0-1000 m above ground"), ("VVCSH", "0-1000 m above ground"),
    ("VUCSH", "0-6000 m above ground"), ("VVCSH", "0-6000 m above ground"),
]
TARGET_SET = set(TARGETS)
KEY_TO_NAME = {
    ("HGT", "500 mb"): "h500", ("TMP", "500 mb"): "t500", ("DPT", "500 mb"): "td500", ("UGRD", "500 mb"): "u500", ("VGRD", "500 mb"): "v500",
    ("HGT", "700 mb"): "h700", ("TMP", "700 mb"): "t700", ("DPT", "700 mb"): "td700", ("UGRD", "700 mb"): "u700", ("VGRD", "700 mb"): "v700",
    ("HGT", "850 mb"): "h850", ("TMP", "850 mb"): "t850", ("DPT", "850 mb"): "td850", ("UGRD", "850 mb"): "u850", ("VGRD", "850 mb"): "v850",
    ("TMP", "925 mb"): "t925", ("DPT", "925 mb"): "td925", ("UGRD", "925 mb"): "u925", ("VGRD", "925 mb"): "v925",
    ("PRES", "surface"): "psfc", ("HGT", "surface"): "hsfc",
    ("TMP", "2 m above ground"): "t2m", ("DPT", "2 m above ground"): "td2m",
    ("UGRD", "10 m above ground"): "u10", ("VGRD", "10 m above ground"): "v10",
    ("USTM", "0-6000 m above ground"): "ustm", ("VSTM", "0-6000 m above ground"): "vstm",
    ("VUCSH", "0-1000 m above ground"): "u_sh01", ("VVCSH", "0-1000 m above ground"): "v_sh01",
    ("VUCSH", "0-6000 m above ground"): "u_sh06", ("VVCSH", "0-6000 m above ground"): "v_sh06",
}

# Constants
RD = 287.058
RV = 461.495
EPS = RD / RV
CP = 1005.7
LV0 = 2.501e6
G0 = 9.80665

# --- Exact Vectorized Thermodynamics ---
def esat_hpa(T_c):
    """Bolton (1980) saturation vapor pressure (hPa) for T in Celsius."""
    T_c = np.clip(T_c, -80.0, 60.0)
    return 6.112 * np.exp((17.67 * T_c) / (T_c + 243.5))

def mix_ratio(e_hpa, p_hpa):
    """Mixing ratio (kg/kg)."""
    e_safe = np.minimum(e_hpa, 0.99 * p_hpa)
    return np.maximum(EPS * e_safe / np.maximum(p_hpa - e_safe, 1.0), 1e-7)

def rh_from_t_td(T_c, Td_c):
    return np.clip(100.0 * esat_hpa(Td_c) / np.maximum(esat_hpa(T_c), 1e-6), 0.0, 100.0)

def tlcl_k(T_k, Td_k):
    """Bolton (1980) eq. 21 LCL temperature (K)."""
    Td_c_diff = np.maximum(T_k - Td_k, 0.0)
    denom = 1.0 / np.maximum(Td_k - 56.0, 1.0) + np.log(np.maximum(T_k / np.maximum(Td_k, 100.0), 1.0)) / 800.0
    tl = 1.0 / np.maximum(denom, 1e-6) + 56.0
    return np.minimum(tl, T_k)

def theta_e_bolton(T_k, Td_k, p_hpa):
    """Bolton (1980) eq. 43 equivalent potential temperature (K)."""
    T_c = T_k - 273.15
    Td_c = np.minimum(Td_k - 273.15, T_c)
    e = esat_hpa(Td_c)
    r = mix_ratio(e, p_hpa)
    Tl = tlcl_k(T_k, Td_c + 273.15)
    th = T_k * (1000.0 / np.maximum(p_hpa, 50.0)) ** (0.2854 * (1.0 - 0.28 * r))
    te = th * np.exp((3.376 / np.maximum(Tl, 150.0) - 0.00254) * (r * 1000.0) * (1.0 + 0.81 * r))
    return te

def tv_k(T_k, r):
    return T_k * (1.0 + 0.61 * r)

def solve_sat_temp_for_theta_e(target_te, p_hpa, T_init_k):
    """Vectorized Newton-Raphson inversion: find saturated T (K) at pressure p_hpa matching target_te."""
    T = np.clip(T_init_k.astype(np.float64), 190.0, 330.0)
    p = np.asarray(p_hpa, dtype=np.float64)
    for _ in range(7):
        Tc = T - 273.15
        es = esat_hpa(Tc)
        rs = mix_ratio(es, p)
        th = T * (1000.0 / np.maximum(p, 50.0)) ** (0.2854 * (1.0 - 0.28 * rs))
        te = th * np.exp((3.376 / np.maximum(T, 150.0) - 0.00254) * (rs * 1000.0) * (1.0 + 0.81 * rs))
        # finite diff derivative
        dT = 0.05
        Tp = T + dT
        esp = esat_hpa(Tp - 273.15)
        rsp = mix_ratio(esp, p)
        thp = Tp * (1000.0 / np.maximum(p, 50.0)) ** (0.2854 * (1.0 - 0.28 * rsp))
        tep = thp * np.exp((3.376 / np.maximum(Tp, 150.0) - 0.00254) * (rsp * 1000.0) * (1.0 + 0.81 * rsp))
        deriv = np.maximum((tep - te) / dT, 0.2)
        step = np.clip((te - target_te) / deriv, -15.0, 15.0)
        T = np.clip(T - step, 190.0, 335.0)
    return T

def compute_dcape_profile(p_start_hpa, te_start, p_sfc_hpa, env_p_arr, env_tv_arr):
    """
    Exact vectorized moist-adiabatic DCAPE (J/kg) descending from p_start_hpa to p_sfc_hpa
    preserving target theta_e (saturated downdraft parcel — standard SPC/Sharppy DCAPE definition!).
    env_p_arr: (5, N) descending pressure [p_sfc, 925, 850, 700, 500]
    env_tv_arr: (5, N) virtual temperature (K) at those levels
    Returns (dcape_pos, dcape_net, parcel_t_sfc_k)
    """
    N = p_sfc_hpa.shape[0]
    n_steps = 16
    fracs = np.linspace(0.0, 1.0, n_steps + 1)
    # p grid from p_start to p_sfc
    p_grid = p_start_hpa[None, :] + (p_sfc_hpa - p_start_hpa)[None, :] * fracs[:, None]  # (S+1, N)
    ln_p = np.log(np.maximum(p_grid, 50.0))

    # Interpolate env Tv linearly in ln(p)
    # env_p_arr is [p_sfc (high p), 925, 850, 700, 500 (low p)] -> reverse for increasing ln_p
    ep_ln = np.log(np.maximum(env_p_arr[::-1, :], 50.0))  # (5, N) increasing
    etv = env_tv_arr[::-1, :]  # (5, N)

    # Vectorized piecewise linear interp on 5 knots (fast!)
    env_tv_g = np.empty_like(p_grid)
    for k in range(4):
        p0, p1 = ep_ln[k:k+1, :], ep_ln[k+1:k+2, :]
        t0, t1 = etv[k:k+1, :], etv[k+1:k+2, :]
        if k == 0:
            m = ln_p <= p1
        elif k == 3:
            m = ln_p > p0
        else:
            m = (ln_p > p0) & (ln_p <= p1)
        w = np.clip((ln_p - p0) / np.maximum(p1 - p0, 1e-6), 0.0, 1.0)
        val = t0 + w * (t1 - t0)
        env_tv_g = np.where(m, val, env_tv_g)

    # Solve parcel saturated T descending layer-by-layer using previous level as warm start
    T_p = np.empty_like(p_grid)
    T_cur = np.full(N, 260.0 if np.mean(p_start_hpa) < 600 else (275.0 if np.mean(p_start_hpa) < 760 else 286.0))
    Tv_p = np.empty_like(p_grid)
    for s in range(n_steps + 1):
        ps = p_grid[s]
        T_cur = solve_sat_temp_for_theta_e(te_start, ps, T_cur)
        rs = mix_ratio(esat_hpa(T_cur - 273.15), ps)
        T_p[s] = T_cur
        Tv_p[s] = tv_k(T_cur, rs)

    # Integrate Rd * (Tv_env - Tv_parcel) d(ln p) (positive when parcel is colder/denser!)
    buoy_diff = env_tv_g - Tv_p
    dlnp = np.diff(ln_p, axis=0)
    b_mid = 0.5 * (buoy_diff[:-1] + buoy_diff[1:])
    dcape_net = np.sum(RD * b_mid * dlnp, axis=0)
    dcape_pos = np.sum(RD * np.maximum(b_mid, 0.0) * dlnp, axis=0)
    return dcape_pos, dcape_net, T_p[-1]


def fetch_grid_template(sample_url):
    r = requests.get(sample_url + ".idx", timeout=25)
    r.raise_for_status()
    lines = [l for l in r.text.splitlines() if l.strip()]
    for i, l in enumerate(lines):
        p = l.split(":")
        if (p[3], p[4]) == ("TMP", "500 mb"):
            s = int(p[1])
            e = int(lines[i+1].split(":")[1]) - 1
            rb = requests.get(sample_url, headers={"Range": f"bytes={s}-{e}"}, timeout=30)
            rb.raise_for_status()
            gid = eccodes.codes_new_from_message(rb.content)
            lats = eccodes.codes_get_array(gid, "latitudes")
            lons = eccodes.codes_get_array(gid, "longitudes")
            lons = np.where(lons > 180, lons - 360, lons)
            eccodes.codes_release(gid)
            return lats, lons
    raise RuntimeError("Could not locate TMP:500 mb in template idx")


def fetch_one_hour(hr_ts, row_idxs, tree_idx, sw60_idx, s60_idx, w60_idx, bbox_mask_idx):
    """Fetch 31 HRRR fields for one UTC hour, compute exact thermodynamics at queried points only."""
    ymd = hr_ts.strftime("%Y%m%d")
    hh = hr_ts.strftime("%H")
    url = f"https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{ymd}/conus/hrrr.t{hh}z.wrfsfcf00.grib2"
    sess = requests.Session()
    last_err = None
    for attempt in range(4):
        try:
            idx_r = sess.get(url + ".idx", timeout=25)
            idx_r.raise_for_status()
            lines = [l for l in idx_r.text.splitlines() if l.strip()]
            ranges = []
            for i, l in enumerate(lines):
                parts = l.split(":")
                if len(parts) < 5:
                    continue
                key = (parts[3], parts[4])
                if key in TARGET_SET:
                    s = int(parts[1])
                    e = int(lines[i+1].split(":")[1]) - 1 if i + 1 < len(lines) else ""
                    ranges.append((key, s, e))
            if len(ranges) < 29:
                raise RuntimeError(f"Only {len(ranges)}/31 ranges found for {hr_ts}")
            ranges.sort(key=lambda x: x[1])
            chunks = []
            for key, s, e in ranges:
                if chunks and isinstance(chunks[-1][1], int) and s == chunks[-1][1] + 1:
                    chunks[-1] = (chunks[-1][0], e, chunks[-1][2] + [(key, s, e)])
                else:
                    chunks.append((s, e, [(key, s, e)]))

            # Determine unique grid indices needed for this hour (super tiny!)
            all_q = np.concatenate([tree_idx, sw60_idx, s60_idx, w60_idx])
            uniq_q, inv_q = np.unique(all_q, return_inverse=True)
            # Map back
            n = len(row_idxs)
            i_here = inv_q[:n]
            i_sw60 = inv_q[n:2*n]
            i_s60 = inv_q[2*n:3*n]
            i_w60 = inv_q[3*n:4*n]

            # Note: eccodes codes_get_values returns full 1.9M array (~0.015s), index uniq_q immediately
            fields = {}
            for cs, ce, items in chunks:
                hdr = {"Range": f"bytes={cs}-{ce}"} if ce != "" else {"Range": f"bytes={cs}-"}
                rr = sess.get(url, headers=hdr, timeout=45)
                rr.raise_for_status()
                buf = rr.content
                for key, s, e in items:
                    sl = buf[(s - cs):] if e == "" else buf[(s - cs):(e - cs + 1)]
                    gid = eccodes.codes_new_from_message(sl)
                    vals = eccodes.codes_get_values(gid)
                    eccodes.codes_release(gid)
                    fields[KEY_TO_NAME[key]] = vals[uniq_q].astype(np.float64)

            # Compute exact thermodynamics on uniq_q (only ~1,000-2,500 unique HRRR cells per hour!!)
            psfc = fields['psfc'] / 100.0  # hPa
            t2m = fields['t2m']; td2m = np.minimum(fields['td2m'], t2m)
            t925 = fields['t925']; td925 = np.minimum(fields['td925'], t925)
            t850 = fields['t850']; td850 = np.minimum(fields['td850'], t850)
            t700 = fields['t700']; td700 = np.minimum(fields['td700'], t700)
            t500 = fields['t500']; td500 = np.minimum(fields['td500'], t500)

            p925 = np.full_like(psfc, 925.0)
            p850 = np.full_like(psfc, 850.0)
            p700 = np.full_like(psfc, 700.0)
            p500 = np.full_like(psfc, 500.0)

            # RH & TDD
            rh_sfc = rh_from_t_td(t2m - 273.15, td2m - 273.15)
            rh_925 = rh_from_t_td(t925 - 273.15, td925 - 273.15)
            rh_850 = rh_from_t_td(t850 - 273.15, td850 - 273.15)
            rh_700 = rh_from_t_td(t700 - 273.15, td700 - 273.15)
            rh_500 = rh_from_t_td(t500 - 273.15, td500 - 273.15)
            tdd_925 = t925 - td925
            tdd_850 = t850 - td850
            tdd_700 = t700 - td700
            tdd_500 = t500 - td500

            # Mixing ratio (g/kg)
            r_sfc = mix_ratio(esat_hpa(td2m - 273.15), psfc)
            r_925 = mix_ratio(esat_hpa(td925 - 273.15), p925)
            r_850 = mix_ratio(esat_hpa(td850 - 273.15), p850)
            r_700 = mix_ratio(esat_hpa(td700 - 273.15), p700)
            r_500 = mix_ratio(esat_hpa(td500 - 273.15), p500)

            # Equivalent potential temp (K)
            te_sfc = theta_e_bolton(t2m, td2m, psfc)
            te_925 = theta_e_bolton(t925, td925, p925)
            te_850 = theta_e_bolton(t850, td850, p850)
            te_700 = theta_e_bolton(t700, td700, p700)
            te_500 = theta_e_bolton(t500, td500, p500)

            # Find min theta-e in 850-500 mb
            te_stack = np.vstack([te_850, te_700, te_500])
            p_stack = np.vstack([p850, p700, p500])
            idx_min = np.argmin(te_stack, axis=0)
            te_min_mid = te_stack[idx_min, np.arange(len(psfc))]
            p_min_mid = p_stack[idx_min, np.arange(len(psfc))]

            dthetae_min = te_sfc - te_min_mid
            dthetae_850 = te_sfc - te_850
            dthetae_700 = te_sfc - te_700
            dthetae_500 = te_sfc - te_500

            # True moist-adiabatic DCAPE from (1) min-theta-e level, (2) 700 mb, (3) 500 mb
            env_p = np.vstack([psfc, p925, p850, p700, p500])
            env_tv = np.vstack([tv_k(t2m, r_sfc), tv_k(t925, r_925), tv_k(t850, r_850), tv_k(t700, r_700), tv_k(t500, r_500)])
            dcape_min_pos, dcape_min_net, t_dmin_sfc = compute_dcape_profile(p_min_mid, te_min_mid, psfc, env_p, env_tv)
            dcape_700_pos, _, t_d700_sfc = compute_dcape_profile(p700, te_700, psfc, env_p, env_tv)
            dcape_500_pos, _, _ = compute_dcape_profile(p500, te_500, psfc, env_p, env_tv)

            # Cold-pool surface temperature deficit (K)
            dt_coldpool = t2m - t_dmin_sfc
            dt_coldpool_700 = t2m - t_d700_sfc

            # Lapse rates (C/km)
            dz_700_500 = np.maximum((fields['h500'] - fields['h700']) / 1000.0, 0.5)
            dz_850_700 = np.maximum((fields['h700'] - fields['h850']) / 1000.0, 0.5)
            dz_850_500 = np.maximum((fields['h500'] - fields['h850']) / 1000.0, 1.0)
            dz_sfc_700 = np.maximum((fields['h700'] - fields['hsfc']) / 1000.0, 0.5)
            lr_700_500 = (t700 - t500) / dz_700_500
            lr_850_700 = (t850 - t700) / dz_850_700
            lr_850_500 = (t850 - t500) / dz_850_500
            lr_sfc_700 = (t2m - t700) / dz_sfc_700

            # Winds, Storm-Relative Winds (Bunkers), Bulk Shear, Veering
            ustm = fields['ustm']; vstm = fields['vstm']
            srv_10 = np.hypot(fields['u10'] - ustm, fields['v10'] - vstm)
            srv_925 = np.hypot(fields['u925'] - ustm, fields['v925'] - vstm)
            srv_850 = np.hypot(fields['u850'] - ustm, fields['v850'] - vstm)
            srv_700 = np.hypot(fields['u700'] - ustm, fields['v700'] - vstm)
            srv_500 = np.hypot(fields['u500'] - ustm, fields['v500'] - vstm)

            bwd_01 = np.hypot(fields['u_sh01'], fields['v_sh01'])
            bwd_06 = np.hypot(fields['u_sh06'], fields['v_sh06'])
            bwd_16 = np.hypot(fields['u_sh06'] - fields['u_sh01'], fields['v_sh06'] - fields['v_sh01'])
            bwd_sfc_850 = np.hypot(fields['u850'] - fields['u10'], fields['v850'] - fields['v10'])
            bwd_850_700 = np.hypot(fields['u700'] - fields['u850'], fields['v700'] - fields['v850'])
            bwd_700_500 = np.hypot(fields['u500'] - fields['u700'], fields['v500'] - fields['v700'])
            bwd_850_500 = np.hypot(fields['u500'] - fields['u850'], fields['v500'] - fields['v850'])
            wspd_850 = np.hypot(fields['u850'], fields['v850'])
            wspd_500 = np.hypot(fields['u500'], fields['v500'])

            # Veering (signed angle, deg, positive = clockwise/veering with height in NH)
            # cross(v_low, v_high) < 0 means clockwise (veering) in standard math coords
            def veer_deg(ul, vl, uh, vh):
                cross = ul * vh - vl * uh
                dot = ul * uh + vl * vh
                return -np.degrees(np.arctan2(cross, dot))

            veer_01_06 = veer_deg(fields['u_sh01'], fields['v_sh01'], fields['u_sh06'], fields['v_sh06'])
            veer_10_850 = veer_deg(fields['u10'], fields['v10'], fields['u850'], fields['v850'])
            veer_850_500 = veer_deg(fields['u850'], fields['v850'], fields['u500'], fields['v500'])
            # 0-1 to 0-6 curvature (sin(veer) * |sh01| * |sh06|)
            hodo_curv_0106 = -(fields['u_sh01'] * fields['v_sh06'] - fields['v_sh01'] * fields['u_sh06'])
            # Storm-relative inflow/mid venting ratios
            srv_mid_mean = 0.5 * (srv_700 + srv_500)
            srv_vent_ratio = srv_500 / np.maximum(srv_850, 2.0)
            srv_vent_diff = srv_500 - srv_850

            # Cold-pool speed & dimensionless ratios
            c_true = np.sqrt(2.0 * np.maximum(dcape_min_pos, 0.0))
            c_700 = np.sqrt(2.0 * np.maximum(dcape_700_pos, 0.0))
            c_over_bwd01 = c_true / np.maximum(bwd_01, 2.0)
            c_over_bwd06 = c_true / np.maximum(bwd_06, 4.0)
            c_over_srv850 = c_true / np.maximum(srv_850, 2.0)
            c_over_bwd16 = c_true / np.maximum(bwd_16, 2.0)
            rkw_sweet = np.exp(-0.5 * ((np.log10(np.clip(c_over_bwd01, 0.1, 10.0))) / 0.35) ** 2)
            rh_mid_min = np.minimum(rh_700, rh_500)
            rh_mid_mean = 0.5 * (rh_700 + rh_500)
            tdd_mid_mean = 0.5 * (tdd_700 + tdd_500)
            dry_vent = (100.0 - rh_mid_min) * srv_500 / 100.0
            dthe_over_bwd01 = np.maximum(dthetae_min, 0.0) / np.maximum(bwd_01, 2.0)
            bwd01_over_bwd06 = bwd_01 / np.maximum(bwd_06, 2.0)
            # SRH-like streamwise proxy at storm site (dot of 0-1 shear x SRV)
            sr_01_bwd_ratio = bwd_01 / np.maximum(srv_10, 2.0)
            # Deep-layer moisture convergence / profile
            q_ratio_700_sfc = r_700 / np.maximum(r_sfc, 1e-4)
            q_ratio_500_sfc = r_500 / np.maximum(r_sfc, 1e-4)
            # Brunt-Vaisala dry N proxy 850-500 for FD5 retest
            th_850 = t850 * (1000.0 / 850.0) ** 0.2854
            th_700 = t700 * (1000.0 / 700.0) ** 0.2854
            dth_dz = (th_700 - th_850) / np.maximum(fields['h700'] - fields['h850'], 500.0)
            bv_n2 = np.maximum(G0 / (0.5 * (th_850 + th_700)) * dth_dz, 1e-6)
            bv_n = np.sqrt(bv_n2)

            # Pack storm-site features
            site_dict = {
                'hp5_psfc_hpa': psfc,
                'hp5_t2m_c': t2m - 273.15,
                'hp5_td2m_c': td2m - 273.15,
                'hp5_rh_sfc': rh_sfc,
                'hp5_rh_925': rh_925,
                'hp5_rh_850': rh_850,
                'hp5_rh_700': rh_700,
                'hp5_rh_500': rh_500,
                'hp5_rh_mid_min': rh_mid_min,
                'hp5_rh_mid_mean': rh_mid_mean,
                'hp5_tdd_925': tdd_925,
                'hp5_tdd_850': tdd_850,
                'hp5_tdd_700': tdd_700,
                'hp5_tdd_500': tdd_500,
                'hp5_tdd_mid_mean': tdd_mid_mean,
                'hp5_q_sfc_gkg': r_sfc * 1000.0,
                'hp5_q_700_gkg': r_700 * 1000.0,
                'hp5_q_500_gkg': r_500 * 1000.0,
                'hp5_q_ratio_700_sfc': q_ratio_700_sfc,
                'hp5_q_ratio_500_sfc': q_ratio_500_sfc,
                'hp5_te_sfc': te_sfc,
                'hp5_te_850': te_850,
                'hp5_te_700': te_700,
                'hp5_te_500': te_500,
                'hp5_te_min_mid': te_min_mid,
                'hp5_p_te_min': p_min_mid,
                'hp5_dthetae_min': dthetae_min,
                'hp5_dthetae_850': dthetae_850,
                'hp5_dthetae_700': dthetae_700,
                'hp5_dthetae_500': dthetae_500,
                'hp5_dcape_min': dcape_min_pos,
                'hp5_dcape_net': dcape_min_net,
                'hp5_dcape_700': dcape_700_pos,
                'hp5_dcape_500': dcape_500_pos,
                'hp5_dt_coldpool': dt_coldpool,
                'hp5_dt_coldpool_700': dt_coldpool_700,
                'hp5_c_true': c_true,
                'hp5_c_700': c_700,
                'hp5_lr_700_500': lr_700_500,
                'hp5_lr_850_700': lr_850_700,
                'hp5_lr_850_500': lr_850_500,
                'hp5_lr_sfc_700': lr_sfc_700,
                'hp5_srv_10': srv_10,
                'hp5_srv_925': srv_925,
                'hp5_srv_850': srv_850,
                'hp5_srv_700': srv_700,
                'hp5_srv_500': srv_500,
                'hp5_srv_mid_mean': srv_mid_mean,
                'hp5_srv_vent_ratio': srv_vent_ratio,
                'hp5_srv_vent_diff': srv_vent_diff,
                'hp5_bwd_01': bwd_01,
                'hp5_bwd_06': bwd_06,
                'hp5_bwd_16': bwd_16,
                'hp5_bwd_sfc_850': bwd_sfc_850,
                'hp5_bwd_850_700': bwd_850_700,
                'hp5_bwd_700_500': bwd_700_500,
                'hp5_bwd_850_500': bwd_850_500,
                'hp5_wspd_850': wspd_850,
                'hp5_wspd_500': wspd_500,
                'hp5_veer_01_06': veer_01_06,
                'hp5_veer_10_850': veer_10_850,
                'hp5_veer_850_500': veer_850_500,
                'hp5_hodo_curv_0106': hodo_curv_0106,
                'hp5_bwd01_over_bwd06': bwd01_over_bwd06,
                'hp5_sr_01_bwd_ratio': sr_01_bwd_ratio,
                'hp5_c_over_bwd01': c_over_bwd01,
                'hp5_c_over_bwd06': c_over_bwd06,
                'hp5_c_over_srv850': c_over_srv850,
                'hp5_c_over_bwd16': c_over_bwd16,
                'hp5_rkw_sweet': rkw_sweet,
                'hp5_dry_vent': dry_vent,
                'hp5_dthe_over_bwd01': dthe_over_bwd01,
                'hp5_bv_n': bv_n,
            }
            out = {}
            for k, v in site_dict.items():
                out[k] = v[i_here].astype(np.float32)

            # Upstream inflow mean (SW60, S60, W60) & storm-minus-inflow gradients for key physics
            for nm, arr in [
                ('dcape_min', dcape_min_pos), ('dthetae_min', dthetae_min),
                ('rh_700', rh_700), ('rh_500', rh_500), ('srv_500', srv_500),
                ('srv_850', srv_850), ('bwd_01', bwd_01), ('bwd_06', bwd_06),
                ('lr_700_500', lr_700_500), ('c_over_bwd01', c_over_bwd01),
            ]:
                inf_mean = (arr[i_sw60] + arr[i_s60] + arr[i_w60]) / 3.0
                out[f'hp5_inf_{nm}'] = inf_mean.astype(np.float32)
                out[f'hp5_dinf_{nm}'] = (arr[i_here] - inf_mean).astype(np.float32)

            return hr_ts, row_idxs, out, None
        except Exception as exc:
            last_err = exc
            time.sleep(1.0 * (attempt + 1))
    return hr_ts, row_idxs, None, str(last_err)


def main():
    t0 = time.time()
    print("=== Phase 5 Step 1: Loading storm timestamps & coords ===", flush=True)
    df = pd.read_parquet(P4_PARQUET, columns=['ts_utc_s', 'lat', 'lon', 'day'])
    N = len(df)
    dt = pd.to_datetime(df['ts_utc_s'], unit='s', utc=True)
    hr_floor = dt.dt.floor('h')
    uniq_hrs = sorted(hr_floor.unique())
    print(f"Rows: {N:,} across {len(uniq_hrs)} unique UTC hours.", flush=True)

    # Fetch HRRR grid coordinates once
    sample_ts = uniq_hrs[len(uniq_hrs) // 2]
    sample_url = f"https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{sample_ts.strftime('%Y%m%d')}/conus/hrrr.t{sample_ts.strftime('%H')}z.wrfsfcf00.grib2"
    print(f"Fetching HRRR grid template from {sample_ts} ...", flush=True)
    lats_g, lons_g = fetch_grid_template(sample_url)

    # Crop to SE domain + 2-deg margin for fast KDTree
    in_box = (lats_g >= 28.0) & (lats_g <= 38.8) & (lons_g >= -93.8) & (lons_g <= -82.5)
    box_orig_idx = np.where(in_box)[0]
    def to_xyz(lat, lon):
        la = np.radians(lat); lo = np.radians(lon)
        return np.column_stack([np.cos(la)*np.cos(lo), np.cos(la)*np.sin(lo), np.sin(la)])
    tree = cKDTree(to_xyz(lats_g[box_orig_idx], lons_g[box_orig_idx]))

    slat = df['lat'].to_numpy(np.float64)
    slon = df['lon'].to_numpy(np.float64)
    cos_lat = np.cos(np.radians(slat))
    dlat_60 = 60.0 / 111.132
    dlon_60 = 60.0 / (111.320 * cos_lat)
    dlat_42 = 42.4 / 111.132
    dlon_42 = 42.4 / (111.320 * cos_lat)

    _, k_here = tree.query(to_xyz(slat, slon))
    _, k_s60 = tree.query(to_xyz(slat - dlat_60, slon))
    _, k_w60 = tree.query(to_xyz(slat, slon - dlon_60))
    _, k_sw60 = tree.query(to_xyz(slat - dlat_42, slon - dlon_42))

    idx_here_all = box_orig_idx[k_here]
    idx_s60_all = box_orig_idx[k_s60]
    idx_w60_all = box_orig_idx[k_w60]
    idx_sw60_all = box_orig_idx[k_sw60]
    print(f"KDTree mapped {N:,} storm + 3x60km inflow points onto {len(box_orig_idx):,} SE HRRR cells in {time.time()-t0:.1f}s.", flush=True)

    # Group row indices by floor UTC hour
    hr_vals = hr_floor.to_numpy()
    grp = {}
    for hr in uniq_hrs:
        grp[hr] = np.where(hr_vals == hr)[0]

    # Parallel pull (10 workers — gentle on AWS, fast ~1-2 min total)
    results_buf = {}
    failed = []
    done = 0
    t_pull = time.time()
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = {
            ex.submit(
                fetch_one_hour, hr, grp[hr],
                idx_here_all[grp[hr]], idx_sw60_all[grp[hr]],
                idx_s60_all[grp[hr]], idx_w60_all[grp[hr]], box_orig_idx
            ): hr for hr in uniq_hrs
        }
        for fut in as_completed(futs):
            hr, ridxs, out, err = fut.result()
            done += 1
            if err is not None:
                failed.append((str(hr), err))
                print(f"  [FAIL] {hr}: {err}", flush=True)
            else:
                if not results_buf:
                    for k in out.keys():
                        results_buf[k] = np.full(N, np.nan, dtype=np.float32)
                for k, arr in out.items():
                    results_buf[k][ridxs] = arr
            if done % 50 == 0 or done == len(uniq_hrs):
                el = time.time() - t_pull
                eta = el / done * (len(uniq_hrs) - done)
                print(f"  Progress: {done}/{len(uniq_hrs)} hrs | failed={len(failed)} | {el:.1f}s elapsed | ETA {eta:.1f}s", flush=True)

    print(f"\nPull finished in {time.time()-t_pull:.1f}s | {len(uniq_hrs)-len(failed)}/{len(uniq_hrs)} hours succeeded!", flush=True)
    if failed:
        print("Failed hours:", failed[:10], flush=True)

    out_df = pd.DataFrame(results_buf)
    out_df.replace([np.inf, -np.inf], np.nan, inplace=True)
    nan_frac = out_df.isna().mean().max()
    print(f"Output shape: {out_df.shape} | Max NaN fraction: {nan_frac:.5f}", flush=True)
    for c in ['hp5_dcape_min', 'hp5_dthetae_min', 'hp5_rh_700', 'hp5_rh_500', 'hp5_srv_500', 'hp5_bwd_01', 'hp5_bwd_06', 'hp5_c_over_bwd01', 'hp5_lr_700_500']:
        s = out_df[c].dropna()
        print(f"  {c:20s}: p10={s.quantile(0.1):8.2f}  med={s.median():8.2f}  p90={s.quantile(0.9):8.2f}  nan={out_df[c].isna().sum()}")
    out_df.to_parquet(OUT_PATH, index=False)
    print(f"Saved {OUT_PATH} ({OUT_PATH.stat().st_size/1e6:.1f} MB) in total {time.time()-t0:.1f}s", flush=True)


if __name__ == '__main__':
    main()
