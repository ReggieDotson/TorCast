"""
TorCast v2 Phase 4 — Step 1:
  A. Compute 5 Fluid-Dynamics Dimensionless Ratio feature groups (physically grounded, ZERO banned features)
     + track-temporal evolution of core fluid-dynamics invariants.
  B. Run Tornadic vs. Near-Miss Non-Tornadic Twin Difference Composite strictly on 2023 val
     (P3 Full false-alarm twins p>=0.16 vs true pre-TD tornadic couplets) + 2021-2022 physical twin replication.
     ZERO test-set peeking for discovery!
"""
import json, time, warnings
from pathlib import Path
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

P3_CACHE = Path('/workspace/tornado-research/torcast_v2_phase3/cache')
P4_DIR = Path('/workspace/tornado-research/torcast_v2_phase4')
CACHE_P4 = P4_DIR / 'cache'
CACHE_P4.mkdir(parents=True, exist_ok=True)


def safe_arr(df, col, fill=np.nan):
    return df[col].to_numpy(dtype=np.float64, copy=False) if col in df.columns else np.full(len(df), fill, dtype=np.float64)


def add_fluid_dynamics_features(df):
    """Compute the 5 Fluid-Dynamics Dimensionless Ratio families. Returns (df, fd_groups dict)."""
    n = len(df)
    fd_groups = {}

    v_rot_cyc = np.maximum(np.nan_to_num(safe_arr(df, 'v_rot_cyc'), nan=0.0), 0.0)
    mr_w_vrot = np.maximum(np.nan_to_num(safe_arr(df, 'mr_w_vrot'), nan=0.0), 0.0)
    dv_g2g = np.maximum(np.nan_to_num(safe_arr(df, 'dv_g2g'), nan=0.0), 0.0)
    diam_km = np.clip(np.nan_to_num(safe_arr(df, 'couplet_diam_km'), nan=4.5), 0.5, 20.0)
    conv_max = np.maximum(np.nan_to_num(safe_arr(df, 'conv_max'), nan=0.0), 0.0)
    az_sh_t = np.maximum(np.nan_to_num(safe_arr(df, 'az_sh_tight_max'), nan=0.0), 0.0)
    ll_mid = np.clip(np.nan_to_num(safe_arr(df, 'll_mid_dv_ratio'), nan=0.7), 0.0, 12.0)
    sq4s_dv = np.nan_to_num(safe_arr(df, 'sq4s_mr_w_dv'), nan=0.0)
    sqac_dv = np.nan_to_num(safe_arr(df, 'sqac_dv_g2g'), nan=0.0)
    mid_ht = np.clip(np.nan_to_num(safe_arr(df, 'mid_ht_km'), nan=3.0), 0.5, 10.0)
    ref4 = np.nan_to_num(safe_arr(df, 'ref_max_4'), nan=40.0)
    ref_a50 = np.maximum(np.nan_to_num(safe_arr(df, 'ref_area50'), nan=0.0), 0.0)
    kdp_max = np.maximum(np.nan_to_num(safe_arr(df, 'kdp_max_12'), nan=0.0), 0.0)
    kdp_a2 = np.maximum(np.nan_to_num(safe_arr(df, 'kdp_area2'), nan=0.0), 0.0)
    zdr_p95 = np.maximum(np.nan_to_num(safe_arr(df, 'zdr_p95_12'), nan=0.0), 0.0)
    zdr_a35 = np.maximum(np.nan_to_num(safe_arr(df, 'zdr_area35'), nan=0.0), 0.0)
    rf_frac = np.clip(np.nan_to_num(safe_arr(df, 'rf_frac'), nan=0.0), 0.0, 1.0)

    # Track-wise core tightening rate: -(d(diam_km)/dt) * v_rot_cyc (angular momentum conservation!)
    df_tmp = df[['fused_track_id', 'ts_utc_s', 'couplet_diam_km']].copy()
    prev_tid = df_tmp['fused_track_id'].shift(1)
    same = (df_tmp['fused_track_id'] == prev_tid).to_numpy()
    dt_min = np.where(same, np.clip((df_tmp['ts_utc_s'] - df_tmp['ts_utc_s'].shift(1)).to_numpy() / 60.0, 1.0, 15.0), np.nan)
    ddiam = np.where(same, (df_tmp['couplet_diam_km'] - df_tmp['couplet_diam_km'].shift(1)).to_numpy(), np.nan)
    tight_rate = np.clip(-np.nan_to_num(ddiam / dt_min, nan=0.0), -2.0, 2.0)

    # Env (keep NaN where HRRR truly missing — 0.2%)
    mlcape = safe_arr(df, 'h_mlcape_mean')
    sbcape = safe_arr(df, 'h_sbcape_mean')
    mlcin = safe_arr(df, 'h_mlcin_mean')
    lcl = np.clip(safe_arr(df, 'h_lcl_mean'), 50.0, 3000.0)
    hpbl = np.clip(safe_arr(df, 'h_hpbl_mean'), 100.0, 3500.0)
    pwat = safe_arr(df, 'h_pwat_mean')
    lftx = safe_arr(df, 'h_lftx_mean')
    hsh1 = np.maximum(safe_arr(df, 'h_sh1_mean'), 1.0)
    hsh6 = np.maximum(safe_arr(df, 'h_sh6_mean'), 1.0)
    hsrh1 = safe_arr(df, 'h_srh1_mean')
    s5_srh05 = safe_arr(df, 's5_srh05_mean')
    s5_srh01 = safe_arr(df, 's5_srh01_mean')
    s5_srh03 = safe_arr(df, 's5_srh03_mean')
    s5_shr05 = np.maximum(safe_arr(df, 's5_shr05_mean'), 1.0)
    s5_shr01 = np.maximum(safe_arr(df, 's5_shr01_mean'), 1.0)
    s5_veer05 = np.nan_to_num(safe_arr(df, 's5_veer05_mean'), nan=0.0)
    dev_vec = np.maximum(np.nan_to_num(safe_arr(df, 'dev_vec_bunkers'), nan=0.0), 1.0)
    dev_ang = np.nan_to_num(safe_arr(df, 'dev_right_ang_deg'), nan=0.0)
    fused_spd = np.maximum(np.nan_to_num(safe_arr(df, 'fused_spd_ms'), nan=15.0), 1.0)

    # Terrain (90m DEM, meters)
    ter_rel = np.maximum(np.nan_to_num(safe_arr(df, 'ter_relief_max_dn'), nan=45.0), 5.0)
    ter_delev15 = np.nan_to_num(safe_arr(df, 'ter_delev_dn15'), nan=0.0)
    ter_gcross = np.nan_to_num(safe_arr(df, 'ter_grad_cross_dn'), nan=0.0)
    ter_galong = np.nan_to_num(safe_arr(df, 'ter_grad_along_dn'), nan=0.0)

    new_cols = {}

    # FD1: Vortex Stretching
    new_cols['fd_stretch_core'] = v_rot_cyc * conv_max
    new_cols['fd_stretch_mr'] = mr_w_vrot * conv_max
    new_cols['fd_stretch_tight'] = v_rot_cyc * az_sh_t
    new_cols['fd_stretch_vert'] = ll_mid * conv_max
    new_cols['fd_stretch_3d'] = ll_mid * v_rot_cyc * conv_max / 100.0
    new_cols['fd_vort_density'] = v_rot_cyc / diam_km
    new_cols['fd_circ_gamma'] = np.pi * diam_km * v_rot_cyc
    new_cols['fd_stretch_rate_dv'] = mr_w_vrot * np.maximum(sq4s_dv, 0.0)
    new_cols['fd_stretch_accel_ll'] = ll_mid * np.maximum(sqac_dv, 0.0)
    new_cols['fd_conv_over_rot'] = conv_max / np.maximum(v_rot_cyc, 1.0)
    new_cols['fd_dv_over_diam'] = dv_g2g / diam_km
    new_cols['fd_tight_angmom'] = tight_rate * v_rot_cyc
    fd_groups['FD1_vortex_stretching'] = list(new_cols.keys())

    # FD2: Radar Swirl Ratio
    k0 = len(new_cols)
    R_m = diam_km * 500.0
    W_ml = np.sqrt(2.0 * np.maximum(mlcape, 5.0))
    W_sb = np.sqrt(2.0 * np.maximum(sbcape, 5.0))
    swirl_ml = (R_m * v_rot_cyc) / (2.0 * lcl * W_ml)
    swirl_mr = (R_m * mr_w_vrot) / (2.0 * lcl * W_ml)
    swirl_sb = (R_m * v_rot_cyc) / (2.0 * lcl * W_sb)
    swirl_pbl = (R_m * v_rot_cyc) / (2.0 * hpbl * W_ml)
    log_swirl = np.log10(np.clip(swirl_ml, 1e-4, 1e3))
    swirl_sweet = np.exp(-0.5 * ((log_swirl - np.log10(0.5)) / 0.5) ** 2)
    new_cols['fd_swirl_ml'] = swirl_ml
    new_cols['fd_swirl_mr_ml'] = swirl_mr
    new_cols['fd_swirl_sb'] = swirl_sb
    new_cols['fd_swirl_pbl'] = swirl_pbl
    new_cols['fd_swirl_log'] = log_swirl
    new_cols['fd_swirl_sweet'] = swirl_sweet
    new_cols['fd_swirl_sweet_x_vrot'] = swirl_sweet * mr_w_vrot
    new_cols['fd_swirl_radar_only'] = (diam_km * v_rot_cyc) / (mid_ht * np.maximum(ref4 - 20.0, 1.0))
    new_cols['fd_swirl_vrot_over_w'] = mr_w_vrot / np.maximum(W_ml, 1.0)
    new_cols['fd_swirl_zdr_up'] = (diam_km * mr_w_vrot) / np.maximum(np.sqrt(zdr_a35 + 1.0) * lcl / 100.0, 0.5)
    fd_groups['FD2_swirl_ratio'] = list(new_cols.keys())[k0:]

    # FD3: Streamwise Vorticity Efficiency
    k0 = len(new_cols)
    eff_05 = s5_srh05 / (s5_shr05 * dev_vec)
    eff_05_spd = s5_srh05 / (s5_shr05 * fused_spd)
    eff_01 = s5_srh01 / (s5_shr01 * dev_vec)
    eff_h1 = hsrh1 / (hsh1 * dev_vec)
    eff_05_h6 = s5_srh05 / (hsh6 * dev_vec)
    right_cos = np.cos(np.radians(np.clip(dev_ang, -180.0, 180.0)))
    new_cols['fd_stream_eff_05'] = eff_05
    new_cols['fd_stream_eff_05_spd'] = eff_05_spd
    new_cols['fd_stream_eff_01'] = eff_01
    new_cols['fd_stream_eff_h1'] = eff_h1
    new_cols['fd_stream_eff_05_h6'] = eff_05_h6
    new_cols['fd_stream_hel_conc'] = s5_srh05 / np.maximum(s5_srh03, 10.0)
    new_cols['fd_stream_right_cos'] = right_cos
    new_cols['fd_stream_eff_x_right'] = eff_05 * np.maximum(right_cos, 0.0)
    new_cols['fd_stream_eff_x_srh'] = eff_05 * np.maximum(s5_srh05, 0.0) / 100.0
    new_cols['fd_stream_veer_norm'] = s5_veer05 * s5_srh05 / np.maximum(hsh6 ** 2, 25.0)
    new_cols['fd_stream_vrot_over_srh'] = mr_w_vrot / np.sqrt(np.maximum(s5_srh05, 10.0))
    fd_groups['FD3_streamwise_eff'] = list(new_cols.keys())[k0:]

    # FD4: Cold-Pool vs Shear Balance (RKW theory proxies; DCAPE not in cached HRRR)
    k0 = len(new_cols)
    cin_mag = np.abs(np.minimum(mlcin, 0.0))
    c_cin = np.sqrt(2.0 * np.maximum(cin_mag, 1.0))
    dry_fac = np.maximum(1.0 - np.clip(pwat / 60.0, 0.0, 0.92), 0.08)
    c_evap = np.sqrt(np.maximum(lcl, 50.0) * dry_fac * 9.81 * 0.015)
    c_precip = np.sqrt(np.maximum(lcl, 50.0) * np.maximum(ref4 - 30.0, 0.5) / 100.0)
    c_kdp = np.sqrt(kdp_max * np.maximum(lcl, 50.0) / 20.0)
    cp_evap_01 = c_evap / s5_shr01
    new_cols['fd_cp_cin_over_sh01'] = c_cin / s5_shr01
    new_cols['fd_cp_cin_over_sh05'] = c_cin / s5_shr05
    new_cols['fd_cp_evap_over_sh01'] = cp_evap_01
    new_cols['fd_cp_evap_over_sh05'] = c_evap / s5_shr05
    new_cols['fd_cp_precip_over_sh01'] = c_precip / s5_shr01
    new_cols['fd_cp_kdp_over_sh01'] = c_kdp / s5_shr01
    new_cols['fd_cp_rkw_opt'] = np.exp(-0.5 * (np.log(np.clip(cp_evap_01, 0.05, 20.0)) / 0.6) ** 2)
    new_cols['fd_cp_rain_over_srh'] = ref_a50 / np.maximum(s5_srh05, 10.0)
    new_cols['fd_cp_kdp_over_sh'] = kdp_a2 / s5_shr01
    new_cols['fd_cp_w_over_c'] = W_ml / np.maximum(c_evap, 1.0)
    new_cols['fd_cp_zdr_over_c'] = zdr_p95 / np.maximum(c_evap, 1.0)
    new_cols['fd_cp_rf_x_sh01'] = rf_frac * (c_evap / s5_shr01)
    fd_groups['FD4_coldpool_shear'] = list(new_cols.keys())[k0:]

    # FD5: Terrain Froude Number Fr = U / (N * h) + PV stretching + cross-slope torque
    k0 = len(new_cols)
    N_cin = np.sqrt(2.0 * np.maximum(cin_mag, 1.0)) / lcl
    N_lftx = np.sqrt(np.maximum(lftx + 10.0, 0.5)) * 0.004
    h_delev = np.maximum(np.abs(ter_delev15), 5.0)
    fr_cin_rel = s5_shr01 / np.maximum(N_cin * ter_rel, 0.5)
    fr_cin_delev = s5_shr01 / np.maximum(N_cin * h_delev, 0.5)
    fr_05_rel = s5_shr05 / np.maximum(N_cin * ter_rel, 0.5)
    fr_lftx_rel = s5_shr01 / np.maximum(N_lftx * ter_rel, 0.5)
    fr_spd_rel = fused_spd / np.maximum(N_cin * ter_rel, 0.5)
    pv_stretch = -ter_delev15 / lcl
    new_cols['fd_fr_cin_rel'] = fr_cin_rel
    new_cols['fd_fr_cin_delev'] = fr_cin_delev
    new_cols['fd_fr_05_rel'] = fr_05_rel
    new_cols['fd_fr_lftx_rel'] = fr_lftx_rel
    new_cols['fd_fr_spd_rel'] = fr_spd_rel
    new_cols['fd_fr_log'] = np.log10(np.clip(fr_cin_rel, 0.05, 100.0))
    new_cols['fd_fr_blocked'] = (fr_cin_rel < 1.0).astype(np.float64)
    new_cols['fd_fr_block_x_rot'] = np.clip(1.0 - np.clip(fr_cin_rel, 0.0, 2.0) / 2.0, 0.0, 1.0) * mr_w_vrot
    new_cols['fd_topo_pv_stretch'] = pv_stretch
    new_cols['fd_topo_pv_x_vort'] = pv_stretch * mr_w_vrot
    new_cols['fd_topo_cross_torque'] = ter_gcross * s5_shr05
    new_cols['fd_topo_along_block'] = ter_galong * s5_shr01 / np.maximum(N_cin * 100.0, 0.1)
    fd_groups['FD5_terrain_froude'] = list(new_cols.keys())[k0:]

    add_df = pd.DataFrame(new_cols, index=df.index).replace([np.inf, -np.inf], np.nan)
    for c in add_df.columns:
        add_df[c] = add_df[c].astype(np.float32)

    df_out = pd.concat([df, add_df], axis=1)
    delta_cols = {}
    t_col = df_out['ts_utc_s'].to_numpy()
    tid = df_out['fused_track_id'].to_numpy()
    for base_c, gname in [
        ('fd_stretch_mr', 'FD1_vortex_stretching'),
        ('fd_vort_density', 'FD1_vortex_stretching'),
        ('fd_swirl_log', 'FD2_swirl_ratio'),
        ('fd_swirl_sweet_x_vrot', 'FD2_swirl_ratio'),
        ('fd_cp_kdp_over_sh01', 'FD4_coldpool_shear'),
    ]:
        arr = df_out[base_c].to_numpy(dtype=np.float64)
        d_prev = np.full(n, np.nan, dtype=np.float32)
        lag = 2
        same_l = np.zeros(n, dtype=bool)
        same_l[lag:] = (tid[lag:] == tid[:-lag])
        dt_l = np.zeros(n, dtype=np.float64)
        dt_l[lag:] = t_col[lag:] - t_col[:-lag]
        m = same_l & (dt_l >= 180) & (dt_l <= 900)
        d_prev[m] = arr[m] - arr[np.where(m)[0] - lag]
        cname = f'd2_{base_c}'
        delta_cols[cname] = d_prev
        fd_groups[gname].append(cname)

    df_out = pd.concat([df_out, pd.DataFrame(delta_cols, index=df_out.index)], axis=1)
    return df_out, fd_groups


def cohens_d_and_rb(x1, x0):
    x1 = x1[np.isfinite(x1)]
    x0 = x0[np.isfinite(x0)]
    if len(x1) < 15 or len(x0) < 15:
        return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
    m1, m0 = np.mean(x1), np.mean(x0)
    s1, s0 = np.std(x1, ddof=1), np.std(x0, ddof=1)
    sp = np.sqrt(((len(x1) - 1) * s1**2 + (len(x0) - 1) * s0**2) / max(len(x1) + len(x0) - 2, 1))
    d = (m1 - m0) / sp if sp > 1e-12 else 0.0
    try:
        u, _ = mannwhitneyu(x1, x0, alternative='two-sided')
        rb = (2.0 * u) / (len(x1) * len(x0)) - 1.0
    except Exception:
        rb = np.nan
    return float(d), float(rb), float(np.median(x1)), float(np.median(x0)), float(m1), float(m0)


def main():
    t0 = time.time()
    print("=== STEP 1: Loading Phase 3 fused dataset & computing 5 FD ratio families ===", flush=True)
    df = pd.read_parquet(P3_CACHE / 'fused_storms_p3.parquet')
    df['_orig_idx'] = np.arange(len(df))
    df = df.sort_values(['fused_track_id', 'ts_utc_s']).reset_index(drop=True)
    df, fd_groups = add_fluid_dynamics_features(df)
    df = df.sort_values('_orig_idx').drop(columns=['_orig_idx']).reset_index(drop=True)

    n_fd = sum(len(v) for v in fd_groups.values())
    print(f"Engineered {n_fd} fluid-dynamics features across 5 families:", flush=True)
    for g, cols in fd_groups.items():
        print(f"  {g:24s}: {len(cols):2d} feats -> {cols[:4]}...", flush=True)

    out_pq = CACHE_P4 / 'fused_storms_p4.parquet'
    df.to_parquet(out_pq, index=False)
    with open(CACHE_P4 / 'fd_groups.json', 'w') as f:
        json.dump(fd_groups, f, indent=2)
    print(f"Saved {out_pq} ({out_pq.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)

    print("\n=== STEP 1B: Twin Difference Composite (2023 Val Discovery + 2021-22 Replication) ===", flush=True)
    z = np.load(P3_CACHE / 'preds_p3.npz')
    p3_val = z['ens_y_any30_blend_cal_val']

    dv = df[df['split'] == 'val'].copy().reset_index(drop=True)
    dv['p3_prob'] = p3_val
    tor_tracks_val = set(dv.loc[dv['y_any30'] == 1, 'fused_track_id'].unique())
    m_tor = (dv['y_pre30'] == 1) & (dv['tor_lead_pre30_min'].notna()) & (dv['tor_lead_pre30_min'] <= 30.0)
    m_fa = (dv['p3_prob'] >= 0.16) & (~dv['fused_track_id'].isin(tor_tracks_val)) & (dv['y_any30'] == 0)

    print(f"2023 Val Discovery Twins: Tornadic pre-TD={int(m_tor.sum())} rows ({dv.loc[m_tor,'tor_id_pre30'].nunique()} tornadoes, {dv.loc[m_tor,'fused_track_id'].nunique()} tracks) | "
          f"False-Alarm Twins (p>=0.16, never tornadic)={int(m_fa.sum())} rows ({dv.loc[m_fa,'fused_track_id'].nunique()} tracks)", flush=True)

    dt = df[df['split'] == 'train'].copy().reset_index(drop=True)
    tor_tracks_tr = set(dt.loc[dt['y_any30'] == 1, 'fused_track_id'].unique())
    t_tor = (dt['y_pre30'] == 1) & (dt['tor_lead_pre30_min'].notna()) & (dt['tor_lead_pre30_min'] <= 30.0)
    t_fa = (dt['mr_w_dv'] >= 20.0) & (dt['h_stp_max'] >= 1.0) & (~dt['fused_track_id'].isin(tor_tracks_tr)) & (dt['y_any30'] == 0)
    print(f"2021-22 Replication Twins: Tornadic pre-TD={int(t_tor.sum())} rows ({dt.loc[t_tor,'tor_id_pre30'].nunique()} tornadoes) | "
          f"Physical Lookalike Twins (dV>=20, STP>=1)={int(t_fa.sum())} rows ({dt.loc[t_fa,'fused_track_id'].nunique()} tracks)", flush=True)

    all_fd = [c for v in fd_groups.values() for c in v]
    banned_ex = {'lat', 'lon', 'cell_idx', 'radar', 'day', 'split', 'track_id', 'fused_track_id',
                 'scan_key', 'ts_utc_s', 'bin_id', 'year', 'is_tor_day', 'in_domain',
                 'az_deg', 'dist_km', 'nyq_ms', 'el_deg', 'mid_el_deg',
                 'zdr_arc_dx', 'zdr_arc_dy', 'u_live_ms', 'v_live_ms', 'fused_u_ms', 'fused_v_ms',
                 'ux', 'uy', 'L_30', 'L_45', 'cone30_area_km2', 'cone45_area_km2', 'has_live_motion',
                 'doy_sin', 'doy_cos', 'hr_sin', 'hr_cos', 'p3_prob'}
    banned_sub = ('nlcd', 'imp', 'pop', 'urban', 'y_pre', 'y_any', 'tor_id', 'tor_mag', 'tor_lead', 'tor_along', 'tor_cross', 'glm_')
    cand_cols = [c for c in dv.columns if c not in banned_ex and not any(s in c.lower() for s in banned_sub)
                 and pd.api.types.is_numeric_dtype(dv[c])]

    rows = []
    for c in cand_cols:
        d23, rb23, med1, med0, mn1, mn0 = cohens_d_and_rb(dv.loc[m_tor, c].to_numpy(np.float64), dv.loc[m_fa, c].to_numpy(np.float64))
        d21, rb21, _, _, _, _ = cohens_d_and_rb(dt.loc[t_tor, c].to_numpy(np.float64), dt.loc[t_fa, c].to_numpy(np.float64))
        if np.isfinite(d23):
            fam = 'FD' if c in all_fd else ('SEQ' if c.startswith(('sq', 'd5_', 'd12_', 'pk_', 'st_', 'cnt6_')) else
                  ('RK' if c.startswith('rk_') else ('MR' if c.startswith('mr_') else
                  ('TER' if c.startswith('ter_') else ('ENV' if c.startswith(('h_', 's5_')) else
                  ('GLM' if c.startswith('glmn_') else ('SM' if c.startswith('sm_') else 'RAD')))))))
            rows.append({
                'feature': c, 'family': fam,
                'cohens_d_2023': d23, 'rb_2023': rb23,
                'cohens_d_2122': d21, 'rb_2122': rb21,
                'same_sign': bool(np.sign(d23) == np.sign(d21)) if np.isfinite(d21) else False,
                'tor_med_23': med1, 'fa_med_23': med0, 'tor_mean_23': mn1, 'fa_mean_23': mn0,
                'abs_d_2023': abs(d23),
            })

    res_df = pd.DataFrame(rows).sort_values('abs_d_2023', ascending=False).reset_index(drop=True)
    res_df.to_csv(CACHE_P4 / 'twin_composite_effects.csv', index=False)

    valid_both = res_df.dropna(subset=['cohens_d_2023', 'cohens_d_2122'])
    conc_r = float(np.corrcoef(valid_both['cohens_d_2023'], valid_both['cohens_d_2122'])[0, 1])
    print(f"Effect-size concordance (2023 Val P3-Twin vs 2021-22 Physical-Twin): r = {conc_r:.3f} across {len(valid_both)} features", flush=True)

    print("\n--- TOP 25 TWIN SEPARATORS (2023 Val, Cohen's d, positive = higher in Tornadoes) ---")
    for _, r in res_df.head(25).iterrows():
        sgn = 'OK' if r['same_sign'] else '--'
        print(f"  [{r['family']:3s}] {r['feature']:28s}: d23={r['cohens_d_2023']:+.3f} (rb={r['rb_2023']:+.3f}) | d2122={r['cohens_d_2122']:+.3f} [{sgn}] | med {r['tor_med_23']:.3g} vs {r['fa_med_23']:.3g}")

    print("\n--- TOP 20 FLUID-DYNAMICS FEATURES ONLY ---")
    for _, r in res_df[res_df['family'] == 'FD'].head(20).iterrows():
        sgn = 'OK' if r['same_sign'] else '--'
        print(f"  {r['feature']:28s}: d23={r['cohens_d_2023']:+.3f} (rb={r['rb_2023']:+.3f}) | d2122={r['cohens_d_2122']:+.3f} [{sgn}] | med {r['tor_med_23']:.3g} vs {r['fa_med_23']:.3g}")

    # Time Evolution t = -25m to t = 0m (Touchdown vs Peak False-Alarm Twin)
    tor_rows = dv[m_tor].copy()
    tor_rows['t_td_s'] = tor_rows['ts_utc_s'] + tor_rows['tor_lead_pre30_min'] * 60.0
    tor_anchors = tor_rows.groupby(['fused_track_id', 'tor_id_pre30'], as_index=False)['t_td_s'].median()

    fa_tracks = dv[m_fa].groupby('fused_track_id', as_index=False)['p3_prob'].idxmax()
    fa_peak = dv.loc[fa_tracks['p3_prob'], ['fused_track_id', 'ts_utc_s']].rename(columns={'ts_utc_s': 't_pk_s'})

    tor_hist = dv.merge(tor_anchors, on='fused_track_id', how='inner')
    tor_hist['rel_min'] = (tor_hist['ts_utc_s'] - tor_hist['t_td_s']) / 60.0
    tor_hist = tor_hist[(tor_hist['rel_min'] >= -27.5) & (tor_hist['rel_min'] <= 2.5)].copy()

    fa_hist = dv.merge(fa_peak, on='fused_track_id', how='inner')
    fa_hist['rel_min'] = (fa_hist['ts_utc_s'] - fa_hist['t_pk_s']) / 60.0
    fa_hist = fa_hist[(fa_hist['rel_min'] >= -27.5) & (fa_hist['rel_min'] <= 2.5)].copy()

    bins = [(-27.5, -22.5, -25), (-22.5, -17.5, -20), (-17.5, -12.5, -15),
            (-12.5, -7.5, -10), (-7.5, -2.5, -5), (-2.5, 2.5, 0)]
    evo_feats = [
        'mr_w_dv', 'mr_w_vrot', 'll_mid_dv_ratio', 'zdr_p95_12', 'zdr_area35',
        'kdp_p95_12', 'conv_max', 'couplet_diam_km', 'cc_min_3', 'tds_score',
        'fd_stretch_mr', 'fd_vort_density', 'fd_swirl_log', 'fd_swirl_sweet',
        'fd_stream_eff_05', 'fd_cp_evap_over_sh01', 'fd_fr_log', 'fd_topo_pv_stretch',
        'sq4s_mr_w_dv', 'sq_descent_ratio', 'rk_z150_mr_w_dv', 'sm_qlcs_lin',
    ]
    evo_data = {}
    for f_col in evo_feats:
        t_med, t_q25, t_q75, t_se, t_n = [], [], [], [], []
        f_med, f_q25, f_q75, f_se, f_n = [], [], [], [], []
        for lo, hi, ctr in bins:
            xt = tor_hist.loc[(tor_hist['rel_min'] >= lo) & (tor_hist['rel_min'] < hi), f_col].dropna().to_numpy(np.float64)
            xf = fa_hist.loc[(fa_hist['rel_min'] >= lo) & (fa_hist['rel_min'] < hi), f_col].dropna().to_numpy(np.float64)
            for arr, md, q2, q7, se, nn in [(xt, t_med, t_q25, t_q75, t_se, t_n), (xf, f_med, f_q25, f_q75, f_se, f_n)]:
                if len(arr) >= 5:
                    md.append(float(np.median(arr)))
                    q2.append(float(np.quantile(arr, 0.25)))
                    q7.append(float(np.quantile(arr, 0.75)))
                    se.append(float(np.std(arr, ddof=1) / np.sqrt(len(arr))))
                    nn.append(int(len(arr)))
                else:
                    md.append(None); q2.append(None); q7.append(None); se.append(None); nn.append(int(len(arr)))
        evo_data[f_col] = {
            't_centers': [b[2] for b in bins],
            'tor_med': t_med, 'tor_q25': t_q25, 'tor_q75': t_q75, 'tor_se': t_se, 'tor_n': t_n,
            'fa_med': f_med, 'fa_q25': f_q25, 'fa_q75': f_q75, 'fa_se': f_se, 'fa_n': f_n,
        }

    out_json = {
        'n_fd_features': n_fd,
        'fd_groups': fd_groups,
        'twins_2023': {
            'n_tor_rows': int(m_tor.sum()),
            'n_tor_unique': int(dv.loc[m_tor, 'tor_id_pre30'].nunique()),
            'n_tor_tracks': int(dv.loc[m_tor, 'fused_track_id'].nunique()),
            'n_fa_rows': int(m_fa.sum()),
            'n_fa_tracks': int(dv.loc[m_fa, 'fused_track_id'].nunique()),
            'n_tor_hist_rows': int(len(tor_hist)),
            'n_fa_hist_rows': int(len(fa_hist)),
        },
        'twins_2122': {
            'n_tor_rows': int(t_tor.sum()),
            'n_tor_unique': int(dt.loc[t_tor, 'tor_id_pre30'].nunique()),
            'n_fa_rows': int(t_fa.sum()),
            'n_fa_tracks': int(dt.loc[t_fa, 'fused_track_id'].nunique()),
        },
        'concordance_r_23_vs_2122': conc_r,
        'top_40_overall': res_df.head(40).to_dict(orient='records'),
        'top_25_fd': res_df[res_df['family'] == 'FD'].head(25).to_dict(orient='records'),
        'family_summary': (
            res_df.groupby('family')['abs_d_2023'].agg(['count', 'median', 'max']).sort_values('max', ascending=False).to_dict(orient='index')
        ),
        'time_evolution_2023': evo_data,
    }
    with open(CACHE_P4 / 'twin_composite.json', 'w') as fout:
        json.dump(out_json, fout, indent=2)
    print(f"\nSaved twin_composite.json & csv. Total Step 1 time: {time.time()-t0:.1f}s", flush=True)


if __name__ == '__main__':
    main()
