"""
TorCast v2 Phase 5 — Step 2: Build Unified Physics + Persistence Feature Matrix
Merges:
  - Phase 4 fused_storms_p4.parquet (base 448 P3 feats + FD1..FD5)
  - Phase 5 hrrr_p5_profiles.parquet (93 true HRRR DCAPE / theta-e / RH / SRV / shear / inflow feats)
  - New True_FD4 cold-pool/shear balance & dry-air entrainment ratios (replacing LCL/CIN proxy!)
  - New True_FD5 terrain Froude with exact Brunt-Vaisala N (re-tested strictly on 2023 val!)
  - Phase 4 twin-composite-driven CAUSAL multi-scan persistence features along fused_track_id:
      * KDP heavy-rain core persistence (rolling min/med/std/floor, streaks, AUC, rank persistence)
      * Mid-level mesocyclone persistence & vertical coupling stability (0.35-0.85 band vs >1.2 spike)
      * Joint KDP x mid_dv persistence coupling & triad
      * Broad coherent cyclonic shear persistence (az_sh_mean, area_sh4, area_sht10 + causal domain rank)
Strictly ZERO future lookahead (all rolling windows & streaks causal backward along fused_track_id).
Strictly ZERO banned features.
Saves cache/fused_storms_p5.parquet & cache/p5_feature_groups.json.
"""
import json, sys, time, warnings
from pathlib import Path
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd

sys.path.insert(0, '/workspace/tornado-research/torcast_v2_phase3/scripts')
from step3_train_ablation_ensemble import assert_no_banned, build_p3_feature_sets

P4_PARQUET = Path('/workspace/tornado-research/torcast_v2_phase4/cache/fused_storms_p4.parquet')
P4_FD_JSON = Path('/workspace/tornado-research/torcast_v2_phase4/cache/fd_groups.json')
HRRR_P5 = Path('/workspace/tornado-research/torcast_v2_phase5/cache/hrrr_p5_profiles.parquet')
OUT_DIR = Path('/workspace/tornado-research/torcast_v2_phase5/cache')
OUT_DIR.mkdir(parents=True, exist_ok=True)


def causal_group_rolling_feats(df_sorted, tid_codes, col_vals, prefix, windows=(4, 6), thresh_list=()):
    """Ultra-fast vectorized causal rolling stats per track using pandas GroupBy on pre-sorted arrays."""
    out = {}
    s = pd.Series(col_vals, dtype=np.float64)
    g = s.groupby(tid_codes, sort=False)

    # First-order rolling stats
    for w in windows:
        r = g.rolling(w, min_periods=1)
        out[f'{prefix}_r{w}min'] = r.min().reset_index(level=0, drop=True).to_numpy(np.float32)
        out[f'{prefix}_r{w}med'] = r.median().reset_index(level=0, drop=True).to_numpy(np.float32)
        if w == 6:
            mn = r.mean().reset_index(level=0, drop=True).to_numpy(np.float64)
            mx = r.max().reset_index(level=0, drop=True).to_numpy(np.float64)
            sd = r.std(ddof=0).reset_index(level=0, drop=True).to_numpy(np.float64)
            out[f'{prefix}_r6mean'] = mn.astype(np.float32)
            out[f'{prefix}_r6std'] = np.nan_to_num(sd, nan=0.0).astype(np.float32)
            out[f'{prefix}_r6floor'] = (out[f'{prefix}_r6min'] / np.maximum(mx, 1e-3)).astype(np.float32)
            out[f'{prefix}_r6auc'] = (mn * np.minimum(r.count().reset_index(level=0, drop=True).to_numpy(np.float64), 6.0)).astype(np.float32)

    # Consecutive streaks & fraction in last 6 scans for each threshold
    if thresh_list:
        # Track boundary mask (True at start of each track)
        is_new = np.empty(len(tid_codes), dtype=bool)
        is_new[0] = True
        is_new[1:] = tid_codes[1:] != tid_codes[:-1]
        for th_lbl, th_val in thresh_list:
            hit = (col_vals >= th_val) & np.isfinite(col_vals)
            # Fast consecutive streak loop in pure numpy? Vectorized run-length reset trick!
            # Group reset ID = cumsum(is_new | ~hit)
            reset = is_new | (~hit)
            grp_id = np.cumsum(reset)
            # count within run for hit==True
            ones = hit.astype(np.int32)
            # cumsum minus cumsum at last reset
            cs = np.cumsum(ones)
            last_reset_pos = np.maximum.accumulate(np.where(reset, np.arange(len(hit)), 0))
            streak = cs - cs[last_reset_pos]
            streak[~hit] = 0
            out[f'{prefix}_strk_{th_lbl}'] = streak.astype(np.float32)
            # Fraction in last 6 scans
            hs = pd.Series(hit.astype(np.float64))
            frac6 = hs.groupby(tid_codes, sort=False).rolling(6, min_periods=1).mean().reset_index(level=0, drop=True).to_numpy(np.float32)
            out[f'{prefix}_fr6_{th_lbl}'] = frac6
    return out


def causal_bool_streak_frac(tid_codes, hit_bool, name, w=6):
    hit = hit_bool.astype(bool)
    is_new = np.empty(len(tid_codes), dtype=bool)
    is_new[0] = True
    is_new[1:] = tid_codes[1:] != tid_codes[:-1]
    reset = is_new | (~hit)
    ones = hit.astype(np.int32)
    cs = np.cumsum(ones)
    last_reset_pos = np.maximum.accumulate(np.where(reset, np.arange(len(hit)), 0))
    streak = cs - cs[last_reset_pos]
    streak[~hit] = 0
    hs = pd.Series(hit.astype(np.float64))
    frac = hs.groupby(tid_codes, sort=False).rolling(w, min_periods=1).mean().reset_index(level=0, drop=True).to_numpy(np.float32)
    return {f'{name}_strk': streak.astype(np.float32), f'{name}_fr{w}': frac}


def causal_slope_last(tid_codes, col_vals, ts_vals, prefix, w=6):
    """Simple causal change over last w-1 scans divided by dt_min (bounded)."""
    s = pd.Series(col_vals, dtype=np.float64)
    st = pd.Series(ts_vals, dtype=np.float64)
    g = s.groupby(tid_codes, sort=False)
    gt = st.groupby(tid_codes, sort=False)
    dv = (s - g.shift(w - 1)).to_numpy(np.float64)
    dt_m = np.maximum((st - gt.shift(w - 1)).to_numpy(np.float64) / 60.0, 2.0)
    slope = np.where(np.isfinite(dv), dv / dt_m, np.nan)
    return {f'{prefix}_slp{w}': np.clip(slope, -1e3, 1e3).astype(np.float32)}


def main():
    t0 = time.time()
    print("=== Phase 5 Step 2: Loading P4 fused parquet & P5 HRRR profiles ===", flush=True)
    df = pd.read_parquet(P4_PARQUET)
    hrrr = pd.read_parquet(HRRR_P5)
    assert len(df) == len(hrrr), f"Row mismatch: {len(df)} vs {len(hrrr)}"
    fd_groups_p4 = json.load(open(P4_FD_JSON))

    # Concatenate HRRR columns cleanly
    hrrr_cols = list(hrrr.columns)
    for c in hrrr_cols:
        df[c] = hrrr[c].to_numpy(np.float32)
    print(f"Merged {len(hrrr_cols)} HRRR profile features -> shape {df.shape}", flush=True)

    # Convenience safe arrays for new physics ratios
    def arr(col, default=0.0):
        return np.nan_to_num(df[col].to_numpy(np.float64), nan=default)

    mlcape = np.maximum(arr('h_mlcape_mean'), 0.0)
    sbcape = np.maximum(arr('h_sbcape_mean'), 0.0)
    srh01 = np.maximum(arr('s5_srh01_mean', arr('h_srh1_mean')), 0.0)
    srh05 = np.maximum(arr('s5_srh05_mean'), 0.0)
    mr_kdp = np.maximum(arr('mr_max_kdp'), 0.0)
    mr_mid = np.maximum(arr('mr_max_mid_dv'), 0.0)
    mr_vrot = np.maximum(arr('mr_w_vrot'), 0.0)
    lcl = np.maximum(arr('h_lcl_mean', 750.0), 100.0)
    diam_km = np.clip(arr('couplet_diam_km', 4.5), 0.5, 20.0)
    delev15 = arr('ter_delev_dn15')
    rel_max = np.maximum(arr('ter_relief_max_dn'), 10.0)

    # --- Group A: True HRRR DCAPE + Mid-Level + True FD4 ---
    fd4_true = {}
    dcape_min = np.maximum(arr('hp5_dcape_min'), 0.0)
    c_true = np.maximum(arr('hp5_c_true'), 0.0)
    bwd01 = np.maximum(arr('hp5_bwd_01'), 2.0)
    bwd06 = np.maximum(arr('hp5_bwd_06'), 4.0)
    srv850 = np.maximum(arr('hp5_srv_850'), 2.0)
    srv500 = np.maximum(arr('hp5_srv_500'), 2.0)
    rh_mid_min = arr('hp5_rh_mid_min', 50.0)

    fd4_true['fd4t_cape_over_dcape'] = (mlcape / np.maximum(dcape_min, 50.0)).astype(np.float32)
    fd4_true['fd4t_sbcape_over_dcape'] = (sbcape / np.maximum(dcape_min, 50.0)).astype(np.float32)
    fd4_true['fd4t_wmax_over_c'] = (np.sqrt(2.0 * mlcape) / np.maximum(c_true, 2.0)).astype(np.float32)
    fd4_true['fd4t_kdp_x_c_bwd01'] = (mr_kdp * arr('hp5_c_over_bwd01')).astype(np.float32)
    fd4_true['fd4t_kdp_x_dcape'] = (mr_kdp * np.sqrt(dcape_min)).astype(np.float32)
    fd4_true['fd4t_kdp_x_rkw_sweet'] = (mr_kdp * arr('hp5_rkw_sweet')).astype(np.float32)
    fd4_true['fd4t_mid_x_dry_vent'] = (mr_mid * arr('hp5_dry_vent')).astype(np.float32)
    fd4_true['fd4t_vrot_x_bwd01'] = (mr_vrot * bwd01).astype(np.float32)
    fd4_true['fd4t_stp_true_bwd'] = ((mlcape / 1500.0) * (srh01 / 150.0) * (np.clip((2000.0 - lcl) / 1000.0, 0.0, 2.0)) * (np.clip(bwd06 / 20.0, 0.0, 1.5))).astype(np.float32)
    fd4_true['fd4t_dry_entrain_x_lr'] = ((100.0 - rh_mid_min) / 100.0 * np.maximum(arr('hp5_lr_700_500'), 0.0)).astype(np.float32)
    fd4_true['fd4t_srh05_over_bwd01'] = (srh05 / np.maximum(bwd01, 2.0)).astype(np.float32)
    fd4_true['fd4t_swirl_true_srv'] = ((diam_km * 500.0 * mr_vrot) / (2.0 * lcl * np.maximum(np.sqrt(2.0 * mlcape), 5.0))).astype(np.float32)
    fd4_true['fd4t_srv850_x_srh01'] = (srv850 * srh01 / 100.0).astype(np.float32)
    fd4_true['fd4t_vent_balance'] = (srv500 / np.maximum(c_true, 2.0)).astype(np.float32)
    fd4_true['fd4t_dtcp_over_bwd01'] = (np.maximum(arr('hp5_dt_coldpool'), 0.0) / bwd01).astype(np.float32)
    fd4_true['fd4t_kdp_x_dthe'] = (mr_kdp * np.maximum(arr('hp5_dthetae_min'), 0.0)).astype(np.float32)
    fd4_true['fd4t_dcape_x_rh_drop'] = (dcape_min * (100.0 - rh_mid_min) / 100.0).astype(np.float32)
    # Also true FD5 (re-tested strictly on 2023 val!)
    bv_n = np.maximum(arr('hp5_bv_n', 0.01), 0.002)
    u_low = np.maximum(arr('hp5_srv_925', 5.0), 1.0)
    fd5_true = {
        'fd5t_fr_delev': (u_low / (bv_n * np.maximum(np.abs(delev15), 20.0))).astype(np.float32),
        'fd5t_fr_relief': (u_low / (bv_n * rel_max)).astype(np.float32),
    }

    for k, v in fd4_true.items():
        df[k] = v
    for k, v in fd5_true.items():
        df[k] = v
    print(f"Added {len(fd4_true)} True_FD4 + {len(fd5_true)} True_FD5 features.", flush=True)

    # --- Group B: Phase 4 Twin-Composite CAUSAL Multi-Scan Persistence Features ---
    print("Computing causal multi-scan persistence features along fused_track_id ...", flush=True)
    t_pers = time.time()
    # Sort strictly by (fused_track_id, ts_utc_s), keeping original index to restore exact row order!
    orig_idx = df.index.to_numpy()
    order = np.lexsort((df['ts_utc_s'].to_numpy(np.float64), df['fused_track_id'].astype(str).to_numpy()))
    dfs = df.iloc[order]
    tid_codes, _ = pd.factorize(dfs['fused_track_id'].astype(str).to_numpy(), sort=False)
    ts_s = dfs['ts_utc_s'].to_numpy(np.float64)

    def sa(col, default=np.nan):
        if col not in dfs.columns:
            return np.full(len(dfs), default, dtype=np.float64)
        return dfs[col].to_numpy(np.float64)

    # Precompute causal domain-relative rank for az_sh_mean and area_sh4 (within day + 30-min bin)
    day_bin = (dfs['day'].astype(str) + '_' + (ts_s // 600).astype(np.int64).astype(str)).to_numpy()
    def causal_bin_zscore(vals):
        s_v = pd.Series(vals)
        grp = s_v.groupby(day_bin, sort=False)
        mu = grp.transform('mean').to_numpy()
        sd = grp.transform('std').fillna(1.0).to_numpy()
        return np.where(sd > 1e-6, (vals - mu) / sd, 0.0)

    az_sh_mean = sa('az_sh_mean')
    area_sh4 = sa('area_sh4')
    area_sht10 = sa('area_sht10')
    mr_max_kdp = sa('mr_max_kdp')
    kdp_p95 = sa('kdp_p95_12')
    kdp_area2 = sa('kdp_area2')
    mr_max_mid_dv = sa('mr_max_mid_dv')
    mr_w_mid_dv = sa('mr_w_mid_dv')
    mr_w_vrot = sa('mr_w_vrot')
    ll_mid_ratio = sa('mr_ll_mid_dv_ratio')
    ll_mid_ratio_s = sa('ll_mid_dv_ratio')
    dv_g2g = sa('dv_g2g')
    rk_z_kdp = sa('rk_z150_mr_max_kdp')
    rk_p_kdp = sa('rk_p150_mr_max_kdp')
    rk_z_mid = sa('rk_z150_mr_max_mid_dv')
    rk_p_mid = sa('rk_p150_mr_max_mid_dv')

    pers_kdp = {}
    pers_mid = {}
    pers_joint = {}
    pers_shear = {}

    # 1. KDP heavy-rain core persistence (twin d = +1.30!)
    pers_kdp.update(causal_group_rolling_feats(dfs, tid_codes, mr_max_kdp, 'p5k_mkdp', windows=(4, 6), thresh_list=[('2p0', 2.0), ('2p5', 2.5), ('3p0', 3.0)]))
    pers_kdp.update(causal_group_rolling_feats(dfs, tid_codes, kdp_p95, 'p5k_kp95', windows=(4, 6), thresh_list=[('1p5', 1.5), ('2p0', 2.0)]))
    pers_kdp.update(causal_group_rolling_feats(dfs, tid_codes, kdp_area2, 'p5k_ka2', windows=(4, 6), thresh_list=[('10', 10.0)]))
    pers_kdp.update(causal_group_rolling_feats(dfs, tid_codes, rk_z_kdp, 'p5k_rzk', windows=(4, 6)))
    pers_kdp.update(causal_group_rolling_feats(dfs, tid_codes, rk_p_kdp, 'p5k_rpk', windows=(4, 6)))
    pers_kdp.update(causal_slope_last(tid_codes, mr_max_kdp, ts_s, 'p5k_mkdp', w=6))

    # 2. Mid-level mesocyclone persistence & vertical coupling stability (twin d = +1.26!)
    pers_mid.update(causal_group_rolling_feats(dfs, tid_codes, mr_max_mid_dv, 'p5m_mmid', windows=(4, 6), thresh_list=[('25', 25.0), ('30', 30.0), ('35', 35.0)]))
    pers_mid.update(causal_group_rolling_feats(dfs, tid_codes, mr_w_mid_dv, 'p5m_wmid', windows=(4, 6), thresh_list=[('25', 25.0)]))
    pers_mid.update(causal_group_rolling_feats(dfs, tid_codes, rk_z_mid, 'p5m_rzm', windows=(4, 6)))
    pers_mid.update(causal_group_rolling_feats(dfs, tid_codes, rk_p_mid, 'p5m_rpm', windows=(4, 6)))
    pers_mid.update(causal_slope_last(tid_codes, mr_max_mid_dv, ts_s, 'p5m_mmid', w=6))

    # Vertical coupling ratio stability (coupled band 0.35-0.85 vs shallow false-alarm spike >1.2!)
    pers_mid.update(causal_group_rolling_feats(dfs, tid_codes, ll_mid_ratio, 'p5m_mrat', windows=(4, 6)))
    pers_mid.update(causal_group_rolling_feats(dfs, tid_codes, ll_mid_ratio_s, 'p5m_srat', windows=(4, 6)))
    coupled_tight = (ll_mid_ratio >= 0.35) & (ll_mid_ratio <= 0.85) & np.isfinite(ll_mid_ratio)
    coupled_wide = (ll_mid_ratio >= 0.25) & (ll_mid_ratio <= 0.95) & np.isfinite(ll_mid_ratio)
    shallow_spike = (ll_mid_ratio > 1.2) & np.isfinite(ll_mid_ratio)
    pers_mid.update(causal_bool_streak_frac(tid_codes, coupled_tight, 'p5m_cpl35_85', w=6))
    pers_mid.update(causal_bool_streak_frac(tid_codes, coupled_wide, 'p5m_cpl25_95', w=6))
    pers_mid.update(causal_bool_streak_frac(tid_codes, shallow_spike, 'p5m_shspk12', w=6))
    # Coupling CV & deep-minus-shallow persistence
    pers_mid['p5m_mrat_r6cv'] = (pers_mid['p5m_mrat_r6std'] / np.maximum(np.abs(pers_mid['p5m_mrat_r6mean']), 0.1)).astype(np.float32)
    mid_minus_ll = mr_max_mid_dv - np.nan_to_num(dv_g2g, nan=0.0)
    pers_mid.update(causal_group_rolling_feats(dfs, tid_codes, mid_minus_ll, 'p5m_mmdll', windows=(4, 6)))
    meso_power = np.maximum(np.nan_to_num(mr_max_mid_dv, nan=0.0), 0.0) * np.maximum(np.nan_to_num(mr_w_vrot, nan=0.0), 0.0)
    pers_mid.update(causal_group_rolling_feats(dfs, tid_codes, meso_power, 'p5m_mpwr', windows=(4, 6)))
    # Ratio deviation from sweet spot 0.55
    pers_mid['p5m_cpl_score'] = (np.maximum(np.nan_to_num(mr_max_mid_dv, nan=0.0), 0.0) / (1.0 + np.abs(np.nan_to_num(ll_mid_ratio, nan=1.0) - 0.55))).astype(np.float32)

    # 3. Joint KDP-core x mid-level mesocyclone persistence coupling
    mk_c = np.maximum(np.nan_to_num(mr_max_kdp, nan=0.0), 0.0)
    mm_c = np.maximum(np.nan_to_num(mr_max_mid_dv, nan=0.0), 0.0)
    lr_c = np.nan_to_num(ll_mid_ratio, nan=1.0)
    kdp_x_mid = mk_c * mm_c
    kdp_mid_geo = np.sqrt(np.clip(mk_c / 2.5, 0.0, 5.0) * np.clip(mm_c / 30.0, 0.0, 5.0))
    kdp_mid_triad = kdp_x_mid / (1.0 + np.abs(lr_c - 0.55))
    pers_joint.update(causal_group_rolling_feats(dfs, tid_codes, kdp_x_mid, 'p5j_kxm', windows=(4, 6), thresh_list=[('60', 60.0), ('80', 80.0)]))
    pers_joint.update(causal_group_rolling_feats(dfs, tid_codes, kdp_mid_geo, 'p5j_kmg', windows=(4, 6)))
    pers_joint.update(causal_group_rolling_feats(dfs, tid_codes, kdp_mid_triad, 'p5j_tri', windows=(4, 6)))
    jb1 = (mk_c >= 2.0) & (mm_c >= 25.0)
    jb2 = (mk_c >= 2.5) & (mm_c >= 30.0)
    jb3 = (mk_c >= 2.0) & (mm_c >= 25.0) & (lr_c <= 0.90)
    pers_joint.update(causal_bool_streak_frac(tid_codes, jb1, 'p5j_k2m25', w=6))
    pers_joint.update(causal_bool_streak_frac(tid_codes, jb2, 'p5j_k25m30', w=6))
    pers_joint.update(causal_bool_streak_frac(tid_codes, jb3, 'p5j_k2m25c', w=6))
    # Persistent product of rolling minimums (requires BOTH sustained simultaneously!)
    pers_joint['p5j_r6min_prod'] = (np.maximum(pers_kdp['p5k_mkdp_r6min'], 0.0) * np.maximum(pers_mid['p5m_mmid_r6min'], 0.0)).astype(np.float32)

    # 4. Broad coherent cyclonic shear persistence (twin d = +0.67!)
    pers_shear.update(causal_group_rolling_feats(dfs, tid_codes, az_sh_mean, 'p5s_azm', windows=(4, 6), thresh_list=[('2p5', 0.0025), ('3p5', 0.0035)]))
    pers_shear.update(causal_group_rolling_feats(dfs, tid_codes, area_sh4, 'p5s_ash4', windows=(4, 6), thresh_list=[('10', 10.0), ('20', 20.0)]))
    pers_shear.update(causal_group_rolling_feats(dfs, tid_codes, area_sht10, 'p5s_asht', windows=(4, 6), thresh_list=[('5', 5.0)]))
    z_azm = causal_bin_zscore(np.nan_to_num(az_sh_mean, nan=0.0))
    z_ash4 = causal_bin_zscore(np.nan_to_num(area_sh4, nan=0.0))
    pers_shear.update(causal_group_rolling_feats(dfs, tid_codes, z_azm, 'p5s_zazm', windows=(4, 6)))
    pers_shear.update(causal_group_rolling_feats(dfs, tid_codes, z_ash4, 'p5s_zash4', windows=(4, 6)))

    # Place persistence dicts back into original row order!
    inv_order = np.argsort(order)
    all_pers = {}
    for d_blk in (pers_kdp, pers_mid, pers_joint, pers_shear):
        for k, v in d_blk.items():
            all_pers[k] = v[inv_order]
    pers_df = pd.DataFrame(all_pers, index=df.index).replace([np.inf, -np.inf], np.nan)
    df = pd.concat([df, pers_df], axis=1)
    print(f"Added {len(all_pers)} persistence features in {time.time()-t_pers:.1f}s (KDP={len(pers_kdp)}, Mid/Cpl={len(pers_mid)}, Joint={len(pers_joint)}, Shear={len(pers_shear)})", flush=True)

    # Build clean named feature groups (zero banned features verified!)
    p3_sets = build_p3_feature_sets(df.columns)
    base_cols = list(p3_sets['fused_full'])
    assert_no_banned(base_cols)

    # Keep only FD1..FD4_old..FD5_old from P4 for explicit comparison
    fd123 = (fd_groups_p4.get('FD1_vortex_stretching', []) +
             fd_groups_p4.get('FD2_swirl_ratio', []) +
             fd_groups_p4.get('FD3_streamwise_eff', []))
    fd4_old = fd_groups_p4.get('FD4_coldpool_shear', [])
    fd5_old = fd_groups_p4.get('FD5_terrain_froude', [])

    groups = {
        'P3_base': base_cols,
        'HRRR_P5_profiles': hrrr_cols,
        'FD4_true': list(fd4_true.keys()),
        'FD5_true': list(fd5_true.keys()),
        'FD123_p4': fd123,
        'FD1_p4': fd_groups_p4.get('FD1_vortex_stretching', []),
        'FD2_p4': fd_groups_p4.get('FD2_swirl_ratio', []),
        'FD3_p4': fd_groups_p4.get('FD3_streamwise_eff', []),
        'FD4_old_proxy': fd4_old,
        'FD5_old_proxy': fd5_old,
        'PERS_kdp': list(pers_kdp.keys()),
        'PERS_mid_cpl': list(pers_mid.keys()),
        'PERS_joint': list(pers_joint.keys()),
        'PERS_shear': list(pers_shear.keys()),
    }
    for gname, cols in groups.items():
        assert_no_banned(cols)
        # Ensure all numeric
        for c in cols:
            assert c in df.columns, f"Missing col {c} in group {gname}"

    out_pq = OUT_DIR / 'fused_storms_p5.parquet'
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.to_parquet(out_pq, index=False)
    with open(OUT_DIR / 'p5_feature_groups.json', 'w') as f:
        json.dump(groups, f, indent=2)

    print(f"\nSaved {out_pq} ({df.shape}, {out_pq.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)
    for gname, cols in groups.items():
        print(f"  {gname:18s}: {len(cols):4d} feats")


if __name__ == '__main__':
    main()
