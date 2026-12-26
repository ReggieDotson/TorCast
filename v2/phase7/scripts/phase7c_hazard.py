"""
TorCast v2 -- Phase 7C: Low-Capacity Causal Storm-Track Hazard Modeling
+ Causal Anti-Blip Policy + Location-Uncertainty Cones (STRICTLY 2021-2023 NESTED LOYO!)
ZERO 2024-2025 data loaded, touched, tuned, or evaluated.
"""
import json, math, pickle, sys, time, warnings
from pathlib import Path
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.ops import unary_union
from scipy.special import logit, expit
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, log_loss
import lightgbm as lgb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, '/workspace/tornado-research/torcast_v2_phase3/scripts')
import step4_policy_eval_bootstrap as s4
sys.path.insert(0, '/workspace/tornado-research/torcast_v2_phase5/scripts')
from step4_svs_policy_p5 import apply_hysteresis_mask
sys.path.insert(0, '/workspace/tornado-research/torcast_v2_phase6/scripts')
import step2_loyo_policy_p6 as p6

P2_CACHE = Path('/workspace/tornado-research/torcast_v2_phase2/cache')
P5_CACHE = Path('/workspace/tornado-research/torcast_v2_phase5/cache')
P6_CACHE = Path('/workspace/tornado-research/torcast_v2_phase6/cache')
P7_DIR = Path('/workspace/tornado-research/torcast_v2_phase7')

def csi_of(pod, far):
    if pod <= 0 or far >= 1: return 0.0
    return float(1.0 / (1.0 / pod + 1.0 / (1.0 - far) - 1.0))

def safe_logit(p):
    return logit(np.clip(np.asarray(p, dtype=np.float64), 1e-4, 1.0 - 1e-4))

def build_causal_track_features(df):
    """Strictly causal per-track trajectory state (uses ONLY scans <= t_k inside fused_track_id)."""
    n = len(df)
    tids = df['fused_track_id'].to_numpy()
    tss = df['ts_utc_s'].to_numpy(np.float64)
    ux = np.nan_to_num(df['ux'].to_numpy(np.float64), nan=0.8)
    uy = np.nan_to_num(df['uy'].to_numpy(np.float64), nan=0.6)
    spd = np.nan_to_num(df['fused_spd_ms'].to_numpy(np.float64), nan=17.5)
    p_cal = df['p_cal'].to_numpy(np.float64)
    p_pre30 = df['p_pre30'].to_numpy(np.float64)
    p_pre45 = df['p_pre45'].to_numpy(np.float64)
    lp_cal = safe_logit(p_cal)
    lp_pre30 = safe_logit(p_pre30)
    lp_pre45 = safe_logit(p_pre45)
    mdv = np.nan_to_num(df['mid_dv_max'].to_numpy(np.float64), nan=0.0)
    r50 = np.nan_to_num(df['ref_area50'].to_numpy(np.float64), nan=0.0)
    kdp = np.nan_to_num(df['kdp_p95_12'].to_numpy(np.float64), nan=0.0)
    azs = np.nan_to_num(df['az_sh_max'].to_numpy(np.float64), nan=0.0)
    dvg = np.nan_to_num(df['dv_g2g'].to_numpy(np.float64), nan=0.0)
    mht = np.nan_to_num(df['mid_ht_km'].to_numpy(np.float64), nan=2.5)

    # Output arrays
    out = {k: np.zeros(n, dtype=np.float32) for k in [
        'trk_age_min', 'trk_idx', 'dt_prev_min',
        'lp_ewma_f', 'lp_ewma_s', 'lp_trend', 'lp_max_15m', 'p_cnt_ge14_15m', 'p_streak_ge12', 'dp_dt_m',
        'lp30_ewma_f', 'lp30_trend', 'lp45_ewma_f',
        'mdv_ewma_f', 'mdv_trend', 'mdv_peak_so_far',
        'r50_ewma_f', 'r50_trend', 'kdp_ewma_f', 'kdp_trend',
        'azs_ewma_f', 'dvg_ewma_f',
        'mid_is_low_lt2p5', 'll_strength_proxy', 'dir_jitter_rad', 'spd_std_ms', 'motion_unc_idx',
    ]}
    out['mid_is_low_lt2p5'] = (mht < 2.5).astype(np.float32)
    # Range-robust low-level convective strength proxy (helps <50 km where mid_ht < 2.5 km!)
    out['ll_strength_proxy'] = (np.clip(r50 / 40.0, 0, 4) + np.clip(kdp / 2.0, 0, 4) + np.clip(azs / 15.0, 0, 4)).astype(np.float32)

    order = np.lexsort((tss, tids))
    start = 0
    while start < n:
        tid = tids[order[start]]
        end = start + 1
        while end < n and tids[order[end]] == tid:
            end += 1
        idxs = order[start:end]
        t_a = tss[idxs]
        L = len(idxs)
        ef_lp = es_lp = lp_cal[idxs[0]]
        ef_30 = lp_pre30[idxs[0]]
        ef_45 = lp_pre45[idxs[0]]
        ef_md = mdv[idxs[0]]; pk_md = mdv[idxs[0]]
        ef_r5 = r50[idxs[0]]; es_r5 = r50[idxs[0]]
        ef_kd = kdp[idxs[0]]; es_kd = kdp[idxs[0]]
        ef_az = azs[idxs[0]]; ef_dv = dvg[idxs[0]]
        es_md = mdv[idxs[0]]
        streak = 0
        for k in range(L):
            i = idxs[k]
            tk = t_a[k]
            out['trk_age_min'][i] = (tk - t_a[0]) / 60.0
            out['trk_idx'][i] = k + 1
            if k == 0:
                out['dt_prev_min'][i] = 5.0
                dp_dt = 0.0
            else:
                dt_m = max((tk - t_a[k - 1]) / 60.0, 1.0)
                out['dt_prev_min'][i] = min(dt_m, 30.0)
                # Time-aware EWMA decay (tau_fast ~ 4.5 min, tau_slow ~ 11 min)
                af = 1.0 - math.exp(-dt_m / 4.5)
                as_ = 1.0 - math.exp(-dt_m / 11.0)
                ef_lp = (1.0 - af) * ef_lp + af * lp_cal[i]
                es_lp = (1.0 - as_) * es_lp + as_ * lp_cal[i]
                ef_30 = (1.0 - af) * ef_30 + af * lp_pre30[i]
                ef_45 = (1.0 - af) * ef_45 + af * lp_pre45[i]
                ef_md = (1.0 - af) * ef_md + af * mdv[i]
                es_md = (1.0 - as_) * es_md + as_ * mdv[i]
                if mdv[i] > pk_md: pk_md = mdv[i]
                ef_r5 = (1.0 - af) * ef_r5 + af * r50[i]
                es_r5 = (1.0 - as_) * es_r5 + as_ * r50[i]
                ef_kd = (1.0 - af) * ef_kd + af * kdp[i]
                es_kd = (1.0 - as_) * es_kd + as_ * kdp[i]
                ef_az = (1.0 - af) * ef_az + af * azs[i]
                ef_dv = (1.0 - af) * ef_dv + af * dvg[i]
                dp_dt = (p_cal[i] - p_cal[idxs[k - 1]]) / dt_m
            # 15-min strictly causal window
            j0 = k
            while j0 > 0 and (tk - t_a[j0 - 1]) <= 900.0:
                j0 -= 1
            w_idx = idxs[j0:k + 1]
            out['lp_ewma_f'][i] = ef_lp
            out['lp_ewma_s'][i] = es_lp
            out['lp_trend'][i] = ef_lp - es_lp
            out['lp_max_15m'][i] = lp_cal[w_idx].max()
            out['p_cnt_ge14_15m'][i] = float((p_cal[w_idx] >= 0.14).sum())
            if p_cal[i] >= 0.12:
                streak = streak + 1 if (k > 0 and (tk - t_a[k - 1]) <= 660.0) else 1
            else:
                streak = 0
            out['p_streak_ge12'][i] = float(streak)
            out['dp_dt_m'][i] = float(np.clip(dp_dt, -0.2, 0.2))
            out['lp30_ewma_f'][i] = ef_30
            out['lp30_trend'][i] = lp_pre30[i] - ef_30
            out['lp45_ewma_f'][i] = ef_45
            out['mdv_ewma_f'][i] = ef_md
            out['mdv_trend'][i] = ef_md - es_md
            out['mdv_peak_so_far'][i] = pk_md
            out['r50_ewma_f'][i] = ef_r5
            out['r50_trend'][i] = ef_r5 - es_r5
            out['kdp_ewma_f'][i] = ef_kd
            out['kdp_trend'][i] = ef_kd - es_kd
            out['azs_ewma_f'][i] = ef_az
            out['dvg_ewma_f'][i] = ef_dv
            # Causal motion uncertainty over last up to 5 scans
            m0 = max(0, k - 4)
            mi = idxs[m0:k + 1]
            if len(mi) >= 2:
                ang = np.arctan2(uy[mi], ux[mi])
                R = math.hypot(float(np.mean(np.cos(ang))), float(np.mean(np.sin(ang))))
                cstd = math.sqrt(max(0.0, -2.0 * math.log(max(R, 1e-6))))
                sstd = float(np.std(spd[mi]))
            else:
                cstd = 0.28  # immature track prior uncertainty
                sstd = 4.0
            out['dir_jitter_rad'][i] = min(cstd, 1.2)
            out['spd_std_ms'][i] = min(sstd, 12.0)
            out['motion_unc_idx'][i] = min(2.0, cstd / 0.25 + sstd / 6.0)
        start = end
    return out

def apply_causal_antiblip_mask(df, probs, tid_col, thr_e, thr_c, thr_i, k_req=2,
                               use_fast_mature=False, trend_arr=None, age_arr=None, r50_arr=None,
                               cancel_drop=False, max_hyst_gap_s=660.0):
    """Strictly causal state-machine trigger replacing unconditional 2-scan persistence."""
    if not use_fast_mature and not cancel_drop:
        return apply_hysteresis_mask(df, probs, tid_col, thr_e, thr_c, thr_i,
                                     k_req=k_req, max_hyst_gap_s=max_hyst_gap_s, nms_km=0.0)
    t_lo = min(thr_e, thr_c)
    cand = probs >= t_lo
    if not cand.any(): return np.zeros(len(df), dtype=bool)
    c_idx = np.where(cand)[0]
    tids = df[tid_col].to_numpy()[c_idx]
    tss = df['ts_utc_s'].to_numpy(np.float64)[c_idx]
    ps = probs[c_idx]
    tr_c = trend_arr[c_idx] if trend_arr is not None else np.zeros(len(c_idx))
    ag_c = age_arr[c_idx] if age_arr is not None else np.zeros(len(c_idx))
    r5_c = r50_arr[c_idx] if r50_arr is not None else np.zeros(len(c_idx))
    ord_i = np.lexsort((tss, tids))
    fire = np.zeros(len(df), dtype=bool)
    prev_tid = None; last_fire_ts = -1e18; last_entry_ts = -1e18; entry_streak = 0
    for j in ord_i:
        tid = tids[j]; ts = tss[j]; p = ps[j]
        if tid != prev_tid:
            prev_tid = tid; last_fire_ts = -1e18; last_entry_ts = -1e18; entry_streak = 0
        is_active = (ts - last_fire_ts) <= max_hyst_gap_s
        if p >= thr_e:
            entry_streak = (entry_streak + 1) if (ts - last_entry_ts) <= max_hyst_gap_s else 1
            last_entry_ts = ts
        do_fire = False
        if p >= thr_i:
            do_fire = True
        elif is_active and p >= thr_c:
            if cancel_drop and (p < thr_e) and (tr_c[j] < -0.15):
                do_fire = False
            else:
                do_fire = True
        elif p >= thr_e:
            if entry_streak >= k_req:
                do_fire = True
            elif use_fast_mature and (ag_c[j] >= 12.0) and (tr_c[j] > 0.05) and (r5_c[j] >= 25.0):
                # Mature, strengthening, organized storm -> immediate causal onset without 1-scan delay
                do_fire = True
        if do_fire:
            fire[c_idx[j]] = True
            last_fire_ts = ts
    return fire

def build_uncertainty_cone_4326(lat, lon, ux, uy, L_base, w0, w1, back_km,
                                  unc_idx, n_rad, spd_ms, mode="fixed"):
    """Causal cone geometry: fixed vs location-uncertainty adaptive."""
    if mode == "fixed":
        return s4.build_cone_4326(lat, lon, ux, uy, float(L_base), w0, w1, back_km)
    # Location-uncertainty mode (median area matched closely to fixed cone!)
    # High uncertainty (erratic turn / immature / MR1) -> slightly wider lateral & back pad
    # Low uncertainty (steady track + MR2) -> slightly tighter lateral & slightly trimmed reach
    u_norm = float(np.clip(unc_idx, 0.0, 2.0))
    mr_adj = -0.10 if n_rad >= 2.0 else 0.04
    w_mult = float(np.clip(0.86 + 0.17 * u_norm + mr_adj, 0.80, 1.32))
    L_mult = float(np.clip(1.06 - 0.08 * u_norm, 0.86, 1.08))
    b_eff = float(np.clip(back_km * (0.95 + 0.25 * u_norm), 3.0, 6.5))
    if spd_ms < 12.0:
        L_eff = min(float(L_base) * L_mult, 34.0)
    else:
        L_eff = float(np.clip(float(L_base) * L_mult, 18.0, 62.0))
    return s4.build_cone_4326(lat, lon, ux, uy, L_eff, w0 * w_mult, w1 * w_mult, b_eff)

def evaluate_causal_p7(df_sub, fire_mask, tor_target_gdf, spc_all_gdf, hour_cov_union,
                       w0=4.5, w1=7.5, back_km=3.5, cone_mode="fixed",
                       ep_dur_min=90.0, max_life_min=90.0, ep_gap_min=15.0,
                       merge_ovl=0.22, merge_km=32.0, merge_qlcs_mult=1.2, compute_km2hr=True,
                       precomp_geom=None):
    """Strictly causal evaluator (fixes Bugs 2 & 3 from Phase 7A!)."""
    horizon_min = 30; tid_col = "fused_track_id"
    iss = df_sub[fire_mask].copy().sort_values([tid_col, 'ts_utc_s']).reset_index(drop=True)
    if len(iss) == 0:
        return dict(n_cones=0, n_episodes=0, pod_pt=0.0, pod_pre=0.0, pod_trk=0.0, pod_ef2=0.0,
                    far_ep_pt=1.0, far_ep_trk=1.0, csi_ep_pt=0.0, csi_ep_trk=0.0, km2_hr=0.0,
                    med_area_km2=0.0, med_union_km2=0.0, med_lead_pre_min=0.0,
                    yr_stats={}, eps=[], tor_hit_pt=np.zeros(len(tor_target_gdf), bool),
                    tor_lead_pre=np.full(len(tor_target_gdf), np.nan), km_by_day={})
    if precomp_geom is not None:
        orig_idx = df_sub.index[fire_mask].to_numpy()
        # re-align to sorted order
        iss_s = df_sub[fire_mask].copy(); iss_s['_o'] = orig_idx
        iss = iss_s.sort_values([tid_col, 'ts_utc_s']).reset_index(drop=True)
        polys_5070 = precomp_geom[iss['_o'].to_numpy()]
    else:
        la = iss['lat'].to_numpy(np.float64); lo = iss['lon'].to_numpy(np.float64)
        ux = iss['ux'].to_numpy(np.float64); uy = iss['uy'].to_numpy(np.float64)
        Lb = iss['L_30'].to_numpy(np.float64)
        sp = np.nan_to_num(iss['fused_spd_ms'].to_numpy(np.float64), nan=17.5)
        nr = np.nan_to_num(iss['mr_n_radars'].to_numpy(np.float64), nan=1.0)
        kd = np.nan_to_num(iss['mr_max_kdp'].to_numpy(np.float64), nan=0.0)
        mv = np.nan_to_num(iss['mr_max_mid_dv'].to_numpy(np.float64), nan=0.0)
        un = iss['motion_unc_idx'].to_numpy(np.float64) if 'motion_unc_idx' in iss.columns else np.full(len(iss), 0.7)
        if cone_mode == "p6_adaptive":
            g4 = [p6.build_adaptive_cone_4326(la[i], lo[i], ux[i], uy[i], Lb[i], w0, w1, back_km,
                  sp[i], nr[i], kd[i], mv[i], 0.95, 28.0, 0.88, True) for i in range(len(iss))]
        else:
            g4 = [build_uncertainty_cone_4326(la[i], lo[i], ux[i], uy[i], Lb[i], w0, w1, back_km,
                  un[i], nr[i], sp[i], cone_mode) for i in range(len(iss))]
        polys_5070 = gpd.GeoSeries(g4, crs='EPSG:4326').to_crs('EPSG:5070').values
    iss['poly'] = polys_5070
    iss['cone_idx'] = np.arange(len(iss))
    med_area = float(np.median([p.area / 1e6 for p in polys_5070]))

    iss_t = iss['ts_utc_s'].to_numpy(np.float64); iss_p = polys_5070
    all_t0 = spc_all_gdf['t0_s'].to_numpy(); all_t1 = spc_all_gdf['t1_s'].to_numpy()
    all_pt = spc_all_gdf['pt_5070'].values; all_trk = spc_all_gdf['trk_5070'].values
    cone_hit_pt = np.zeros(len(iss), bool); cone_hit_trk = np.zeros(len(iss), bool)
    for ci in range(len(iss)):
        tc = iss_t[ci]
        cand = np.where((all_t1 >= tc) & (all_t0 <= tc + horizon_min * 60.0))[0]
        if len(cand):
            pc = iss_p[ci]
            for k in cand:
                if pc.intersects(all_trk[k]):
                    cone_hit_trk[ci] = True
                    if pc.intersects(all_pt[k]): cone_hit_pt[ci] = True; break
            if cone_hit_trk[ci] and not cone_hit_pt[ci]:
                for k in cand:
                    if pc.intersects(all_pt[k]): cone_hit_pt[ci] = True; break

    ep_rows = []; gap_lim = ep_gap_min * 60.0; dur_lim = min(ep_dur_min, max_life_min) * 60.0; life_cap = max_life_min * 60.0
    for tid, g in iss.groupby(tid_col, sort=False):
        ts_a = g['ts_utc_s'].to_numpy(np.float64); pl_a = g['poly'].values; ci_a = g['cone_idx'].to_numpy()
        la_a = g['lat'].to_numpy(np.float64); lo_a = g['lon'].to_numpy(np.float64)
        dy_a = g['day'].to_numpy(); ql_a = g['sm_qlcs_lin'].to_numpy(np.float64)
        es = 0
        for i in range(1, len(g) + 1):
            if i == len(g) or (ts_a[i] - ts_a[i - 1]) > gap_lim or (ts_a[i] - ts_a[es]) > dur_lim:
                t_iss = float(ts_a[es]); t_exp = min(float(ts_a[i - 1]) + horizon_min * 60.0, t_iss + life_cap)
                u_p = unary_union(pl_a[es:i])
                ep_rows.append({'track_id': str(tid), 'day': str(dy_a[es]), 'yr': str(dy_a[es])[:4],
                                't_iss': t_iss, 't_exp': t_exp, 'n_cones': i - es,
                                'lat': float(la_a[es]), 'lon': float(lo_a[es]),
                                'qlcs': float(np.mean(ql_a[es:i])), 'union_poly': u_p, 'cone_idxs': ci_a[es:i].tolist()})
                es = i
    ep_rows.sort(key=lambda d: d['t_iss'])
    kept_eps = []
    for e in ep_rows:
        merged = False
        c_lon = 111.32 * math.cos(math.radians(e['lat']))
        eff_km = max(15.0, merge_km) * (merge_qlcs_mult if e['qlcs'] >= 0.72 else 1.0)
        eff_km2 = eff_km * eff_km
        ea = max(e['union_poly'].area, 1.0)
        for k in reversed(kept_eps[-80:]):
            if e['t_iss'] > k['t_exp'] or k['day'] != e['day']: continue
            if (e['t_iss'] - k['t_iss']) > life_cap - 300.0: continue
            dx = (e['lon'] - k['lon']) * c_lon; dy = (e['lat'] - k['lat']) * 111.132
            do_m = (dx * dx + dy * dy) <= eff_km2
            if (not do_m) and merge_ovl > 0.0 and e['union_poly'].intersects(k['union_poly']):
                if (e['union_poly'].intersection(k['union_poly']).area / min(ea, max(k['union_poly'].area, 1.0))) >= merge_ovl: do_m = True
            if do_m:
                k['t_exp'] = min(max(k['t_exp'], e['t_exp']), k['t_iss'] + life_cap)
                k['union_poly'] = k['union_poly'].union(e['union_poly'])
                k['n_cones'] += e['n_cones']; k['cone_idxs'].extend(e['cone_idxs'])
                merged = True; break
        if not merged: kept_eps.append(e)

    km2_hr = 0.0; km_by_day = {}
    if compute_km2hr and hour_cov_union:
        bins = {}
        iss_days = iss['day'].to_numpy().astype(str)
        for ci in range(len(iss)):
            tc = iss_t[ci]; dy_s = iss_days[ci]
            for s in range(int(tc // 600) * 600, int((tc + horizon_min * 60.0 - 1) // 600) * 600 + 600, 600):
                if tc <= s + 300.0 <= tc + horizon_min * 60.0:
                    bins.setdefault(s, (dy_s, []))[1].append(ci)
        for s, (dy_s, cis) in bins.items():
            hg = hour_cov_union.get(pd.Timestamp((s // 3600) * 3600, unit='s', tz='UTC'))
            if hg is None: continue
            dk = (unary_union([iss_p[ci] for ci in cis]).intersection(hg).area / 1e6) * (10.0 / 60.0)
            km2_hr += dk; km_by_day[dy_s] = km_by_day.get(dy_s, 0.0) + dk

    ep_hit_pt = np.zeros(len(kept_eps), bool); ep_hit_trk = np.zeros(len(kept_eps), bool)
    for ei, e in enumerate(kept_eps):
        ep_hit_pt[ei] = bool(cone_hit_pt[e['cone_idxs']].any())
        ep_hit_trk[ei] = bool(cone_hit_trk[e['cone_idxs']].any())
        e['hit_pt'] = bool(ep_hit_pt[ei]); e['hit_trk'] = bool(ep_hit_trk[ei])

    n_tor = len(tor_target_gdf)
    tor_hit_pt = np.zeros(n_tor, bool); tor_hit_pre = np.zeros(n_tor, bool); tor_hit_trk = np.zeros(n_tor, bool)
    leads_pre = []; tor_lead_pre = np.full(n_tor, np.nan)
    te_t0 = tor_target_gdf['t0_s'].to_numpy(); te_t1 = tor_target_gdf['t1_s'].to_numpy()
    te_pt = tor_target_gdf['pt_5070'].values; te_trk = tor_target_gdf['trk_5070'].values
    te_mag = tor_target_gdf['mag'].to_numpy(); te_yr = tor_target_gdf['yr'].to_numpy().astype(int)
    for ti in range(n_tor):
        cand_c = np.where((iss_t <= te_t1[ti]) & (iss_t + horizon_min * 60.0 >= te_t0[ti]))[0]
        if len(cand_c) == 0: continue
        best_ld = None; h_trk = False
        for ci in cand_c:
            p = iss_p[ci]
            if p.intersects(te_trk[ti]):
                h_trk = True
                if p.intersects(te_pt[ti]):
                    ld = (te_t0[ti] - iss_t[ci]) / 60.0
                    if best_ld is None or ld > best_ld: best_ld = ld
        tor_hit_trk[ti] = h_trk
        if best_ld is not None:
            tor_hit_pt[ti] = True
            if best_ld > 0: tor_hit_pre[ti] = True; leads_pre.append(best_ld); tor_lead_pre[ti] = best_ld

    pod_pt = float(tor_hit_pt.mean()); pod_pre = float(tor_hit_pre.mean()); pod_trk = float(tor_hit_trk.mean())
    pod_ef2 = float(tor_hit_pt[te_mag >= 2].mean()) if (te_mag >= 2).any() else 0.0
    far_ep_pt = float(1.0 - ep_hit_pt.mean()) if kept_eps else 1.0
    far_ep_trk = float(1.0 - ep_hit_trk.mean()) if kept_eps else 1.0
    ep_yrs = np.array([int(e['yr']) for e in kept_eps]) if kept_eps else np.array([], dtype=int)
    yr_stats = {}
    for yr in sorted(np.unique(te_yr)):
        tm = (te_yr == yr); em = (ep_yrs == yr) if len(ep_yrs) else np.zeros(0, bool)
        py = float(tor_hit_pt[tm].mean()) if tm.any() else 0.0
        fy = float(1.0 - ep_hit_pt[em].mean()) if em.any() else 1.0
        yr_stats[str(yr)] = {'pod': py, 'far': fy, 'csi': csi_of(py, fy), 'n_ep': int(em.sum()), 'n_tor': int(tm.sum())}
    return dict(
        n_cones=int(len(iss)), n_episodes=int(len(kept_eps)), n_ep_hit_pt=int(ep_hit_pt.sum()),
        n_tor_hit_pt=int(tor_hit_pt.sum()), n_tor_hit_pre=int(tor_hit_pre.sum()),
        pod_pt=pod_pt, pod_pre=pod_pre, pod_trk=pod_trk, pod_ef2=pod_ef2,
        far_ep_pt=far_ep_pt, far_ep_trk=far_ep_trk,
        csi_ep_pt=csi_of(pod_pt, far_ep_pt), csi_ep_pre=csi_of(pod_pre, far_ep_pt), csi_ep_trk=csi_of(pod_trk, far_ep_trk),
        km2_hr=float(km2_hr), med_area_km2=med_area,
        med_union_km2=float(np.median([e['union_poly'].area / 1e6 for e in kept_eps])) if kept_eps else 0.0,
        med_lead_pre_min=float(np.median(leads_pre)) if leads_pre else 0.0,
        yr_stats=yr_stats, eps=kept_eps, tor_hit_pt=tor_hit_pt, tor_lead_pre=tor_lead_pre, km_by_day=km_by_day,
    )

def paired_day_boot(days_all, tor_days, tor_mag, A, B_ev, B=2000, seed=42):
    rng = np.random.default_rng(seed)
    uniq = np.array(sorted(days_all))
    t_idx = {d: np.where(tor_days == d)[0] for d in uniq}
    t2_idx = {d: np.where((tor_days == d) & (tor_mag >= 2))[0] for d in uniq}
    ea = {d: [int(e['hit_pt']) for e in A['eps'] if e['day'] == d] for d in uniq}
    eb = {d: [int(e['hit_pt']) for e in B_ev['eps'] if e['day'] == d] for d in uniq}
    def calc(sd, th, em, ld, km):
        nt = sum(len(t_idx[d]) for d in sd); nh = sum(int(th[t_idx[d]].sum()) for d in sd)
        nt2 = sum(len(t2_idx[d]) for d in sd); nh2 = sum(int(th[t2_idx[d]].sum()) for d in sd)
        ne = sum(len(em[d]) for d in sd); nv = sum(sum(em[d]) for d in sd)
        pod = nh / nt if nt > 0 else 0.0; pod2 = nh2 / nt2 if nt2 > 0 else np.nan
        far = 1.0 - nv / ne if ne > 0 else 1.0; csi = csi_of(pod, far)
        all_ld = np.concatenate([ld[t_idx[d]] for d in sd]) if nt > 0 else np.array([])
        all_ld = all_ld[np.isfinite(all_ld)]
        return csi, far, pod, pod2, (float(np.median(all_ld)) if len(all_ld) else 0.0), float(sum(km.get(d, 0.0) for d in sd))
    oa = calc(uniq, A['tor_hit_pt'], ea, A['tor_lead_pre'], A['km_by_day'])
    ob = calc(uniq, B_ev['tor_hit_pt'], eb, B_ev['tor_lead_pre'], B_ev['km_by_day'])
    od = [ob[k] - oa[k] for k in range(6)]
    boots = np.zeros((B, 6), np.float64)
    for b in range(B):
        sd = rng.choice(uniq, size=len(uniq), replace=True)
        a = calc(sd, A['tor_hit_pt'], ea, A['tor_lead_pre'], A['km_by_day'])
        bv = calc(sd, B_ev['tor_hit_pt'], eb, B_ev['tor_lead_pre'], B_ev['km_by_day'])
        for k in range(6): boots[b, k] = bv[k] - a[k]
    out = {}
    for k, nm in enumerate(['csi','far','pod','ef2_pod','med_lead_pre_min','km2_hr']):
        arr = boots[:, k]; arr = arr[np.isfinite(arr)]
        pp = float((arr > 0).mean()); pn = float((arr < 0).mean())
        cent = arr - od[k]
        out[nm] = {'obs_a': float(oa[k]), 'obs_b': float(ob[k]), 'obs_diff': float(od[k]),
                   'boot_mean': float(arr.mean()), 'boot_bias': float(arr.mean() - od[k]),
                   'ci95': [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
                   'boot_frac_gt0': pp, 'p_two_sided_perc': float(min(1.0, 2.0 * min(pp, pn))),
                   'p_two_sided_centered': float((np.abs(cent) >= abs(od[k])).mean())}
    out['_csi_boots'] = boots[:, 0]
    return out

def lodo_influence(days_all, tor_days, A, B_ev):
    """Leave-one-day-out influence on dCSI."""
    diffs = {}
    for drop_d in days_all:
        def sub_csi(ev):
            m = (tor_days != drop_d)
            pod = float(ev['tor_hit_pt'][m].mean())
            eps = [e['hit_pt'] for e in ev['eps'] if e['day'] != drop_d]
            far = 1.0 - float(np.mean(eps)) if eps else 1.0
            return csi_of(pod, far)
        diffs[drop_d] = sub_csi(B_ev) - sub_csi(A)
    vals = list(diffs.values())
    worst_d = min(diffs, key=diffs.get); best_d = max(diffs, key=diffs.get)
    return {'min_dcsi': float(min(vals)), 'worst_drop_day': worst_d,
            'max_dcsi': float(max(vals)), 'best_drop_day': best_d,
            'median_dcsi': float(np.median(vals)), 'frac_positive': float(np.mean(np.array(vals) > 0))}

def nested_select_policy(df, probs, tor_pre, spc_pre, pre_hcov, cone_mode="fixed",
                         use_fast_mature=False, trend_arr=None, age_arr=None, r50_arr=None,
                         cancel_drop=False, thr_grid=None, nt_days=None):
    """Strictly nested LOYO policy selection: outer fold yr sees ONLY inner 2 years for threshold choice!"""
    if thr_grid is None:
        thr_grid = [
            (0.11, 0.09, 0.30, 2), (0.12, 0.10, 0.32, 2), (0.13, 0.10, 0.34, 2),
            (0.14, 0.11, 0.34, 2), (0.14, 0.11, 0.36, 2), (0.15, 0.12, 0.36, 2),
            (0.15, 0.12, 0.38, 2), (0.16, 0.12, 0.38, 2), (0.16, 0.13, 0.40, 2),
            (0.17, 0.13, 0.40, 2), (0.18, 0.14, 0.42, 2), (0.19, 0.15, 0.44, 2),
            (0.20, 0.16, 0.46, 2), (0.22, 0.17, 0.48, 2), (0.15, 0.12, 0.34, 2),
            (0.17, 0.14, 0.38, 2), (0.18, 0.13, 0.38, 2), (0.20, 0.15, 0.42, 2),
        ]
    # Precompute fire masks for all grid configs ONCE (huge speedup!)
    yrs = df['yr'].to_numpy()
    tor_yrs = tor_pre['yr'].to_numpy().astype(int)
    inner_scores = {}
    fire_by_cfg = {}
    for cfg in thr_grid:
        te, tc, ti, kq = cfg
        fm = apply_causal_antiblip_mask(df, probs, 'fused_track_id', te, tc, ti, kq,
                                        use_fast_mature, trend_arr, age_arr, r50_arr, cancel_drop)
        fire_by_cfg[cfg] = fm
        # Evaluate once across 3 years without km2_hr to get exact per-year POD/FAR/CSI
        ev_all = evaluate_causal_p7(df, fm, tor_pre, spc_pre, None, cone_mode=cone_mode, compute_km2hr=False)
        inner_scores[cfg] = ev_all['yr_stats']
    # For each outer year, choose cfg maximizing mean CSI of the OTHER 2 years (strictly nested!)
    chosen_by_yr = {}
    outer_fire = np.zeros(len(df), dtype=bool)
    for out_yr in [2021, 2022, 2023]:
        in_yrs = [str(y) for y in [2021, 2022, 2023] if y != out_yr]
        best_cfg = None; best_sc = -1.0
        for cfg in thr_grid:
            ys = inner_scores[cfg]
            # Balanced inner score: 0.65 * mean + 0.35 * min across the 2 inner years
            sc_v = [ys[y]['csi'] for y in in_yrs]
            sc = 0.65 * float(np.mean(sc_v)) + 0.35 * float(np.min(sc_v))
            if sc > best_sc:
                best_sc = sc; best_cfg = cfg
        chosen_by_yr[str(out_yr)] = best_cfg
        m_out = (yrs == out_yr)
        outer_fire[m_out] = fire_by_cfg[best_cfg][m_out]
    # Final exact causal evaluation with km2_hr using ONLY outer-fold fire decisions!
    ev_out = evaluate_causal_p7(df, outer_fire, tor_pre, spc_pre, pre_hcov, cone_mode=cone_mode, compute_km2hr=True)
    ev_out['chosen_by_yr'] = {k: list(v) for k, v in chosen_by_yr.items()}
    return ev_out, outer_fire

def eval_range_pod(tor_rbin, tor_hit_pt):
    out = {}
    for rb in ['<50km', '50-100km', '>=100km']:
        m = (tor_rbin == rb)
        out[rb] = float(tor_hit_pt[m].mean()) if m.any() else None
    return out

def main():
    t0 = time.time()
    print("=== TorCast v2 Phase 7C: Causal Storm-Track Hazard + Probabilistic Cones (2021-2023 Nested LOYO) ===", flush=True)
    man = json.load(open(P2_CACHE / 'dataset_manifest.json'))
    grid_gdf = gpd.read_file('/workspace/tornado-research/phase1/data/grid_cells.geojson').to_crs('EPSG:5070')
    dom_5070 = grid_gdf.geometry.union_all()
    pre_hcov = {**s4.build_hour_cov(man, 'train', dom_5070), **s4.build_hour_cov(man, 'val', dom_5070)}
    pre_days = sorted(set(w['day'] for w in man['windows'] if w['split'] in ('train', 'val')))
    assert all(d[:4] in ('2021', '2022', '2023') for d in pre_days)

    spc_all = pd.read_parquet('/workspace/tornado-research/torcast_v2/cache/spc_domain_2020_2025.parquet')
    spc_pre = s4.prep_tor_gdf(spc_all[spc_all['yr'].isin([2021, 2022, 2023])])
    D = pickle.load(open(P7_DIR / 'diagnostics' / 'loyo_headline_eval.pkl', 'rb'))
    tor_pre = D['tor_pre'].copy().reset_index(drop=True)
    assert tor_pre['yr'].isin([2021, 2022, 2023]).all()
    tor_days = tor_pre['day_utc'].to_numpy().astype(str); tor_mag = tor_pre['mag'].to_numpy()

    df = pd.read_parquet(P5_CACHE / 'fused_storms_p5.parquet')
    df = df[df['split'].isin(['train', 'val'])].copy().reset_index(drop=True)
    assert df['day'].str.slice(0, 4).isin(['2021', '2022', '2023']).all()
    z = np.load(P6_CACHE / 'preds_p6.npz', allow_pickle=True)
    assert np.array_equal(df['day'].to_numpy().astype(str), z['pre_days'])
    df['p_cal'] = z['p6_y_any30_oof_cal'].astype(np.float64)
    df['p_pre30'] = z['p6_y_pre30_oof_cal'].astype(np.float64)
    df['p_pre45'] = z['p6_y_pre45_oof_cal'].astype(np.float64)
    df['yr'] = df['day'].str.slice(0, 4).astype(int)
    pol_hl = json.load(open(P6_CACHE / 'step2_results.json'))['loyo_policies_frozen']['P6_Headline']

    # Build strictly causal track-history state features
    print("Building strictly causal track-history state features...", flush=True)
    ct = build_causal_track_features(df)
    for k, v in ct.items(): df[k] = v

    # Assign each tornado a retrospective range bin purely for reporting <50km recall impact
    pts_df = gpd.GeoSeries(gpd.points_from_xy(df['lon'], df['lat']), crs='EPSG:4326').to_crs('EPSG:5070')
    ox, oy = pts_df.x.to_numpy(), pts_df.y.to_numpy(); ots = df['ts_utc_s'].to_numpy(np.float64)
    odist = df['dist_km'].to_numpy(np.float64)
    tor_rbin = np.full(len(tor_pre), '50-100km', dtype=object)
    for ti in range(len(tor_pre)):
        tr = tor_pre.iloc[ti]; t0s = float(tr['t0_s'])
        m = (ots >= t0s - 1800) & (ots <= t0s + 300)
        if m.any():
            cand = np.where(m)[0]
            ds = np.hypot(ox[cand] - tr['pt_5070'].x, oy[cand] - tr['pt_5070'].y)
            dk = odist[cand[np.argmin(ds)]]
            tor_rbin[ti] = '<50km' if dk < 50 else ('50-100km' if dk < 100 else '>=100km')

    # ------------------------------------------------------------------
    # 1. REPRODUCE BASELINES UNDER AUDITED CAUSAL EVALUATOR
    # ------------------------------------------------------------------
    print("--- 1. Audited Causal Baselines (2021-2023) ---", flush=True)
    fm_hl = apply_hysteresis_mask(df, df['p_cal'].to_numpy(), 'fused_track_id',
                                  pol_hl['thr_e'], pol_hl['thr_c'], pol_hl['thr_i'], k_req=int(pol_hl['k_req']), max_hyst_gap_s=660.0)
    ev_hl = evaluate_causal_p7(df, fm_hl, tor_pre, spc_pre, pre_hcov, cone_mode="p6_adaptive")
    ev_fx = evaluate_causal_p7(df, fm_hl, tor_pre, spc_pre, pre_hcov, cone_mode="fixed")
    ev_fx_nest, fm_fx_nest = nested_select_policy(df, df["p_cal"].to_numpy(), tor_pre, spc_pre, pre_hcov, cone_mode="fixed")

    print(f"P6_Headline (causal):          CSI={ev_hl['csi_ep_pt']:.4f} POD={ev_hl['pod_pt']:.3f} EF2={ev_hl['pod_ef2']:.3f} FAR={ev_hl['far_ep_pt']:.3f} km2hr={ev_hl['km2_hr']:,.0f}")
    print(f"P6_FixedCone (causal):         CSI={ev_fx['csi_ep_pt']:.4f} POD={ev_fx['pod_pt']:.3f} EF2={ev_fx['pod_ef2']:.3f} FAR={ev_fx['far_ep_pt']:.3f} km2hr={ev_fx['km2_hr']:,.0f}")
    print(f"P6_FixedCone_NestedLOYO:       CSI={ev_fx_nest['csi_ep_pt']:.4f} POD={ev_fx_nest['pod_pt']:.3f} EF2={ev_fx_nest['pod_ef2']:.3f} FAR={ev_fx_nest['far_ep_pt']:.3f} km2hr={ev_fx_nest['km2_hr']:,.0f}")

    # ------------------------------------------------------------------
    # 2. LOW-CAPACITY CAUSAL STORM-TRACK HAZARD MODELS (STRICT NESTED LOYO)
    # ------------------------------------------------------------------
    print("--- 2. Low-Capacity Causal Hazard Models (Nested LOYO, ZERO outer early stopping!) ---", flush=True)
    phys_feats = [
        'ref_area50', 'ref_max_4', 'ref_area40', 'kdp_area2', 'kdp_p95_12', 'zdr_area35', 'zdr_p95_12',
        'mid_dv_max', 'mr_max_mid_dv', 'dv_g2g', 'mr_max_dv', 'az_sh_max', 'conv_max', 'couplet_diam_km',
        'll_mid_dv_ratio', 'll_mid_dv_diff', 'cc_min_3', 'tds_score', 'sw_max',
        'h_stp_max', 'h_mlcape_mean', 'h_srh1_max', 'h_lcl_min',
        'dist_km', 'mid_ht_km', 'mid_is_low_lt2p5', 'll_strength_proxy', 'mr_n_radars', 'sm_qlcs_lin',
        'fused_spd_ms', 'glm_dfrdt_2m',
        # Causal trajectory state
        'trk_age_min', 'fused_n_scans', 'mdv_ewma_f', 'mdv_trend', 'mdv_peak_so_far',
        'r50_ewma_f', 'r50_trend', 'kdp_ewma_f', 'kdp_trend', 'azs_ewma_f', 'dvg_ewma_f',
    ]
    phys_feats = [c for c in phys_feats if c in df.columns]

    stack_feats = [
        'lp_ewma_f', 'lp_ewma_s', 'lp_trend', 'lp_max_15m', 'p_cnt_ge14_15m', 'p_streak_ge12', 'dp_dt_m',
        'lp30_ewma_f', 'lp30_trend', 'lp45_ewma_f',
        'trk_age_min', 'fused_n_scans', 'dist_km', 'mid_ht_km', 'mid_is_low_lt2p5', 'mr_n_radars',
        'll_strength_proxy', 'ref_area50', 'kdp_p95_12', 'h_stp_max', 'll_mid_dv_ratio', 'sm_qlcs_lin',
    ]
    # Add raw current-scan logit of p_cal
    df['lp_cal_now'] = safe_logit(df['p_cal'].to_numpy())
    df['lp_pre30_now'] = safe_logit(df['p_pre30'].to_numpy())
    stack_feats = ['lp_cal_now', 'lp_pre30_now'] + [c for c in stack_feats if c in df.columns]

    y_any = df['y_any30'].to_numpy(np.int32)
    y_pre = df['y_pre30'].to_numpy(np.int32)
    yrs = df['yr'].to_numpy()

    def run_loyo_logreg(feat_list, y_tgt, C=0.2):
        X = df[feat_list].to_numpy(np.float64)
        oof = np.zeros(len(df), np.float64)
        for out_yr in [2021, 2022, 2023]:
            tr = (yrs != out_yr); va = (yrs == out_yr)
            imp = SimpleImputer(strategy="median"); sc = StandardScaler()
            Xtr = sc.fit_transform(imp.fit_transform(X[tr]))
            Xva = sc.transform(imp.transform(X[va]))
            m = LogisticRegression(C=C, max_iter=500, solver="lbfgs")
            m.fit(Xtr, y_tgt[tr])
            oof[va] = m.predict_proba(Xva)[:, 1]
        return oof

    def run_loyo_shallow_lgb(feat_list, y_tgt):
        X = df[feat_list].to_numpy(np.float32)
        oof = np.zeros(len(df), np.float64)
        for out_yr in [2021, 2022, 2023]:
            tr = (yrs != out_yr); va = (yrs == out_yr)
            # STRICTLY FIXED iterations -- ZERO outer-fold early stopping!
            m = lgb.LGBMClassifier(
                n_estimators=220, learning_rate=0.04, max_depth=3, num_leaves=7,
                min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
                reg_alpha=2.0, reg_lambda=10.0, random_state=42, n_jobs=4, verbose=-1,
            )
            m.fit(X[tr], y_tgt[tr])
            oof[va] = m.predict_proba(X[va])[:, 1]
        return oof

    p_c1_any = run_loyo_logreg(phys_feats, y_any, C=0.25)
    p_c1_pre = run_loyo_logreg(phys_feats, y_pre, C=0.25)
    p_c2_any = run_loyo_shallow_lgb(phys_feats, y_any)
    p_c2_pre = run_loyo_shallow_lgb(phys_feats, y_pre)
    p_c3_any = run_loyo_logreg(stack_feats, y_any, C=0.08)
    p_c3_pre = run_loyo_logreg(stack_feats, y_pre, C=0.08)
    # Smooth equal blend of standalone shallow causal GBDT + causal stack hazard
    p_c3b_any = expit(0.55 * safe_logit(p_c3_any) + 0.45 * safe_logit(p_c2_any))
    # Pure causal EWMA smoothing of P6 p_cal (simplest possible temporal state ablation!)
    p_ewma_only = expit(0.5 * df['lp_cal_now'].to_numpy() + 0.5 * df['lp_ewma_f'].to_numpy())

    scan_metrics = {}
    for nm, pr, yt in [
        ('P6_p_cal (y_any30)', df['p_cal'].to_numpy(), y_any),
        ('P6_p_pre30 (y_pre30)', df['p_pre30'].to_numpy(), y_pre),
        ('C0_CausalEWMA_P6 (y_any30)', p_ewma_only, y_any),
        ('C1_Hazard_LogReg_Phys (y_any30)', p_c1_any, y_any),
        ('C1_Hazard_LogReg_Phys (y_pre30)', p_c1_pre, y_pre),
        ('C2_Hazard_ShallowLGB_Phys (y_any30)', p_c2_any, y_any),
        ('C2_Hazard_ShallowLGB_Phys (y_pre30)', p_c2_pre, y_pre),
        ('C3_Hazard_Stack_LogReg (y_any30)', p_c3_any, y_any),
        ('C3_Hazard_Stack_LogReg (y_pre30)', p_c3_pre, y_pre),
        ('C3b_Blend_Stack_ShallowLGB (y_any30)', p_c3b_any, y_any),
    ]:
        ap = float(average_precision_score(yt, pr))
        roc = float(roc_auc_score(yt, pr))
        ll = float(log_loss(yt, np.clip(pr, 1e-6, 1 - 1e-6)))
        br = float(brier_score_loss(yt, pr))
        scan_metrics[nm] = {'pr_auc': ap, 'roc_auc': roc, 'log_loss': ll, 'brier': br}
        print(f"  {nm:38s} PR-AUC={ap:.4f} ROC={roc:.4f} LogLoss={ll:.4f} Brier={br:.5f}")

    # Weak-rotation (<40 m/s) conditional PR-AUC check (Astra Q2.2 kill test!)
    wk_m = (df['mr_max_mid_dv'].fillna(0).to_numpy() < 40.0)
    weak_ap = {
        'P6_p_cal': float(average_precision_score(y_any[wk_m], df['p_cal'].to_numpy()[wk_m])),
        "C1_LogReg_Phys": float(average_precision_score(y_any[wk_m], p_c1_any[wk_m])),
        "C2_ShallowLGB_Phys": float(average_precision_score(y_any[wk_m], p_c2_any[wk_m])),
        "C3_Stack_LogReg": float(average_precision_score(y_any[wk_m], p_c3_any[wk_m])),
        "C3b_Blend": float(average_precision_score(y_any[wk_m], p_c3b_any[wk_m])),
    }
    print("Weak-rotation (<40 m/s) PR-AUC:", {k: round(v, 4) for k, v in weak_ap.items()})

    # ------------------------------------------------------------------
    # 3. NESTED-LOYO END-TO-END WARNING EVALUATIONS (ALL ABLATIONS)
    # ------------------------------------------------------------------
    print("--- 3. End-to-End Nested-LOYO Warning Policy Evaluations ---", flush=True)
    tr_arr = df['lp_trend'].to_numpy(); ag_arr = df['trk_age_min'].to_numpy(); r5_arr = np.nan_to_num(df['ref_area50'].to_numpy(), nan=0.0)

    ev_c0, _ = nested_select_policy(df, p_ewma_only, tor_pre, spc_pre, pre_hcov, cone_mode="fixed")
    ev_c1, _ = nested_select_policy(df, p_c1_any, tor_pre, spc_pre, pre_hcov, cone_mode="fixed")
    ev_c2, _ = nested_select_policy(df, p_c2_any, tor_pre, spc_pre, pre_hcov, cone_mode="fixed")
    ev_c3, fm_c3 = nested_select_policy(df, p_c3_any, tor_pre, spc_pre, pre_hcov, cone_mode="fixed")
    ev_c3_pre, _ = nested_select_policy(df, p_c3_pre, tor_pre, spc_pre, pre_hcov, cone_mode="fixed")
    ev_c3b, _ = nested_select_policy(df, p_c3b_any, tor_pre, spc_pre, pre_hcov, cone_mode="fixed")

    # C4: Causal Anti-Blip State-Machine Policy (mature strengthening fast entry + sharp-drop cancel)
    ev_c4_fx, _ = nested_select_policy(df, df["p_cal"].to_numpy(), tor_pre, spc_pre, pre_hcov, cone_mode="fixed",
                                       use_fast_mature=True, trend_arr=tr_arr, age_arr=ag_arr, r50_arr=r5_arr, cancel_drop=True)
    ev_c4_c3, _ = nested_select_policy(df, p_c3_any, tor_pre, spc_pre, pre_hcov, cone_mode="fixed",
                                       use_fast_mature=True, trend_arr=tr_arr, age_arr=ag_arr, r50_arr=r5_arr, cancel_drop=True)

    # C5: Location-Uncertainty Adaptive Warning Cones (on P6_FixedCone probs & on C3 hazard!)
    ev_c5_p6, _ = nested_select_policy(df, df["p_cal"].to_numpy(), tor_pre, spc_pre, pre_hcov, cone_mode="uncertainty")
    ev_c5_c3, _ = nested_select_policy(df, p_c3_any, tor_pre, spc_pre, pre_hcov, cone_mode="uncertainty",
                                       use_fast_mature=True, trend_arr=tr_arr, age_arr=ag_arr, r50_arr=r5_arr, cancel_drop=True)

    models = {
        'P6_Headline': ev_hl,
        'P6_FixedCone': ev_fx,
        'P6_FixedCone_NestedLOYO': ev_fx_nest,
        'C0_CausalEWMA_P6': ev_c0,
        'C1_Hazard_LogReg_Phys': ev_c1,
        'C2_Hazard_ShallowLGB_Phys': ev_c2,
        'C3_Hazard_Stack_LogReg': ev_c3,
        'C3_Hazard_Stack_Pre30': ev_c3_pre,
        'C3b_Blend_Stack_ShallowLGB': ev_c3b,
        'C4_AntiBlip_on_P6': ev_c4_fx,
        'C4_AntiBlip_on_C3': ev_c4_c3,
        'C5_UncCone_on_P6': ev_c5_p6,
        'C5_UncCone_AntiBlip_on_C3': ev_c5_c3,
    }

    print("\n=== 2021-2023 AUDITED CAUSAL NESTED-LOYO TABLE ===")
    print(f"{'Model':28s} {'Eps':>4s} {'POD':>6s} {'EF2+':>6s} {'FAR':>6s} {'CSI':>7s} {'TrkCSI':>7s} {'Lead':>5s} {'Area':>5s} {'km2-hr':>8s}")
    for nm, ev in models.items():
        print(f"{nm:28s} {ev['n_episodes']:4d} {ev['pod_pt']:6.3f} {ev['pod_ef2']:6.3f} {ev['far_ep_pt']:6.3f} {ev['csi_ep_pt']:7.4f} {ev['csi_ep_trk']:7.4f} {ev['med_lead_pre_min']:5.1f} {ev['med_area_km2']:5.0f} {ev['km2_hr']:8,.0f}")

    # ------------------------------------------------------------------
    # 4. PAIRED DAY-BLOCK BOOTSTRAP (B=2000) & KILL TEST
    # ------------------------------------------------------------------
    print("\n--- 4. Paired Day-Block Bootstrap (B=2000, seed=42) ---", flush=True)
    boots_vs_fx = {}; boots_vs_fxn = {}; lodo_vs_fx = {}; range_pods = {}
    for nm, ev in models.items():
        range_pods[nm] = eval_range_pod(tor_rbin, ev["tor_hit_pt"])
        if nm in ("P6_FixedCone",): continue
        bf = paired_day_boot(pre_days, tor_days, tor_mag, ev_fx, ev, B=2000, seed=42)
        bn = paired_day_boot(pre_days, tor_days, tor_mag, ev_fx_nest, ev, B=2000, seed=42)
        boots_vs_fx[nm] = {k: v for k, v in bf.items() if k != "_csi_boots"}
        boots_vs_fxn[nm] = {k: v for k, v in bn.items() if k != "_csi_boots"}
        lodo_vs_fx[nm] = lodo_influence(pre_days, tor_days, ev_fx, ev)
        c = bf["csi"]
        print(f"  {nm:28s} vs FX: obs={c['obs_diff']:+.4f} bmean={c['boot_mean']:+.4f} CI=[{c['ci95'][0]:+.4f},{c['ci95'][1]:+.4f}] P>0={c['boot_frac_gt0']:.3f} p2={c['p_two_sided_perc']:.3f} p2c={c['p_two_sided_centered']:.3f}")

    # Identify best Phase 7C candidate strictly by nested-LOYO CSI (with note on multiple comparisons!)
    c_names = [k for k in models if k.startswith('C')]
    best_c = max(c_names, key=lambda k: models[k]['csi_ep_pt'])
    best_ev = models[best_c]; best_bt = boots_vs_fx[best_c]["csi"]; best_btn = boots_vs_fxn[best_c]["csi"]
    print(f"\nBest Phase 7C candidate: {best_c} (CSI={best_ev['csi_ep_pt']:.4f}, dCSI vs P6_FixedCone={best_bt['obs_diff']:+.4f}, vs NestedFX={best_btn['obs_diff']:+.4f})")
    gate_pass_020 = (best_bt["obs_diff"] >= 0.020) and (best_bt["ci95"][0] > 0.0)
    gate_pass_020_nested = (best_btn["obs_diff"] >= 0.020) and (best_btn["ci95"][0] > 0.0)
    print(f"Astra +0.020 & CI_lo>0 kill gate vs P6_FixedCone: {'PASS' if gate_pass_020 else 'FAIL'}")
    print(f"Astra +0.020 & CI_lo>0 kill gate vs P6_FixedCone_NestedLOYO: {'PASS' if gate_pass_020_nested else 'FAIL'}")

    # ------------------------------------------------------------------
    # 5. SAVE JSON, REPORT & 2x2 PUBLICATION FIGURE
    # ------------------------------------------------------------------
    strip = lambda e: {k: v for k, v in e.items() if k not in ("eps", "tor_hit_pt", "tor_lead_pre", "km_by_day")}
    res = {
        "scope": "STRICTLY 2021-2023 ONLY (21 days, 299 tornadoes, 67 EF2+) under audited causal evaluator & nested LOYO. ZERO 2024-2025 access.",
        "runtime_s": round(time.time() - t0, 1),
        "scan_level_metrics": scan_metrics,
        "weak_rotation_pr_auc": weak_ap,
        "models": {k: strip(v) for k, v in models.items()},
        "range_bin_pod": range_pods,
        "paired_boot_vs_P6_FixedCone_B2000": boots_vs_fx,
        "paired_boot_vs_P6_FixedCone_NestedLOYO_B2000": boots_vs_fxn,
        "lodo_influence_vs_P6_FixedCone": lodo_vs_fx,
        "best_candidate": best_c,
        "astra_kill_gate_020_vs_P6_FixedCone": bool(gate_pass_020),
        "astra_kill_gate_020_vs_NestedFX": bool(gate_pass_020_nested),
        "n_phys_feats": len(phys_feats), "n_stack_feats": len(stack_feats),
    }
    with open(P7_DIR / 'phase7c_results.json', 'w') as f: json.dump(res, f, indent=2)

    # Markdown report
    md = [
        "# TorCast v2 -- Phase 7C: Causal Storm-Track Hazard & Probabilistic Cones Report", "",
        "**Scope:** Strictly 2021-2023 nested LOYO (21 days, 299 tornadoes, 67 EF2+), audited causal evaluator. **ZERO 2024-2025 access.**",
        f"**Runtime:** {res['runtime_s']} s | **Best 7C candidate:** {best_c}",
        f"**Astra +0.020 & CI_lo>0 Kill Gate:** vs P6_FixedCone = **{'PASS' if gate_pass_020 else 'FAIL'}** | vs P6_FixedCone_NestedLOYO = **{'PASS' if gate_pass_020_nested else 'FAIL'}**", "",
        "## 1. Audited Causal Nested-LOYO Comparison Table (2021-2023)", "",
        "| Model | Eps | POD | Pre-TD POD | EF2+ POD | FAR | Ep CSI | Trk CSI | Lead (m) | Area (km2) | km2-hr | dCSI vs FX | 95% CI | p (2-sided) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for nm, ev in models.items():
        if nm == "P6_FixedCone":
            ds = "ref"; cis = "--"; pv = "--"
        else:
            c = boots_vs_fx[nm]["csi"]
            ds = f"{c['obs_diff']:+.4f}"; cis = f"[{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}]"; pv = f"{c['p_two_sided_perc']:.3f}"
        md.append(f"| {nm} | {ev['n_episodes']} | {ev['pod_pt']:.3f} | {ev['pod_pre']:.3f} | {ev['pod_ef2']:.3f} | {ev['far_ep_pt']:.3f} | {ev['csi_ep_pt']:.4f} | {ev['csi_ep_trk']:.4f} | {ev['med_lead_pre_min']:.1f} | {ev['med_area_km2']:.0f} | {ev['km2_hr']:,.0f} | {ds} | {cis} | {pv} |")
    md += ["", "## 2. Scan-Level Metrics & Weak-Rotation (<40 m/s) PR-AUC", "",
           "| Model | PR-AUC | ROC-AUC | LogLoss | Brier |", "|---|---:|---:|---:|---:|"]
    for nm, sm in scan_metrics.items():
        md.append(f"| {nm} | {sm['pr_auc']:.4f} | {sm['roc_auc']:.4f} | {sm['log_loss']:.4f} | {sm['brier']:.5f} |")
    md += ["", f"Weak-rotation (<40 m/s) PR-AUC: { {k: round(v, 4) for k, v in weak_ap.items()} }", "",
           "## 3. Range-Stratified POD (<50 / 50-100 / >=100 km)", "",
           "| Model | <50km | 50-100km | >=100km |", "|---|---:|---:|---:|"]
    for nm in ["P6_Headline", "P6_FixedCone", "P6_FixedCone_NestedLOYO", "C1_Hazard_LogReg_Phys", "C2_Hazard_ShallowLGB_Phys", "C3_Hazard_Stack_LogReg", "C4_AntiBlip_on_C3", "C5_UncCone_AntiBlip_on_C3"]:
        rp = range_pods[nm]
        md.append(f"| {nm} | {rp['<50km']:.3f} | {rp['50-100km']:.3f} | {rp['>=100km']:.3f} |")
    md += ["", f"## 4. Leave-One-Day-Out Influence ({best_c} vs P6_FixedCone)",
           f"- {lodo_vs_fx[best_c]}", "",
           "## 5. Honest Methodological Note",
           "- C1_Hazard_LogReg_Phys and C2_Hazard_ShallowLGB_Phys are 100% standalone (zero Phase 6 OOF stacking, fixed iterations, zero outer-fold early stopping).",
           "- C3_Hazard_Stack_LogReg builds strictly causal EWMA/trend/state features over Phase 6 p_cal/p_pre30/p_pre45 (which carry Phase 6 minor outer-fold early-stopping risk flagged in Phase 7A).",
           "- All policy threshold searches (thr_e, thr_c, thr_i) were executed strictly inside the inner 2 years of each LOYO outer fold.",
           "- Warning: Multiple candidate ablations (10) were compared on 21 days; treat unadjusted CIs as exploratory development evidence, NOT confirmatory proof."]
    with open(P7_DIR / 'phase7c_report.md', 'w') as f: f.write('\n'.join(md) + '\n')

    # Plot 2x2 scientific comparison figure
    print("Generating phase7c_comparison.png...", flush=True)
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.2), dpi=160)
    fig.patch.set_facecolor("white")

    # Panel A: POD vs (1-FAR) iso-CSI diagram
    ax = axes[0, 0]
    sr_g = np.linspace(0.25, 0.72, 100); pod_g = np.linspace(0.35, 0.90, 100)
    SR, PD = np.meshgrid(sr_g, pod_g)
    CSI_g = 1.0 / (1.0 / PD + 1.0 / SR - 1.0)
    cs = ax.contour(SR, PD, CSI_g, levels=[0.30, 0.35, 0.40, 0.456], colors=["#cbd5e1","#cbd5e1","#94a3b8","#ef4444"],
                    linestyles=["-","-","--","--"], linewidths=[1,1,1.2,1.6])
    ax.clabel(cs, fmt={0.30:"0.30", 0.35:"0.35", 0.40:"0.40", 0.456:"Union 0.456*"}, fontsize=7.5)
    plot_list = [
        ("P6_Headline", "#64748b", "o", 80),
        ("P6_FixedCone", "#0f172a", "s", 95),
        ("P6_FixedCone_NestedLOYO", "#475569", "D", 70),
        ("C1_Hazard_LogReg_Phys", "#f59e0b", "^", 80),
        ("C2_Hazard_ShallowLGB_Phys", "#d97706", "v", 80),
        ("C3_Hazard_Stack_LogReg", "#2563eb", "o", 95),
        ("C4_AntiBlip_on_C3", "#0891b2", "P", 105),
        ("C5_UncCone_AntiBlip_on_C3", "#059669", "*", 150),
    ]
    for nm, col, mk, sz in plot_list:
        ev = models[nm]
        ax.scatter(1.0 - ev["far_ep_pt"], ev["pod_pt"], c=col, marker=mk, s=sz, zorder=5,
                   edgecolors="white", linewidths=0.7, label=f"{nm} ({ev['csi_ep_pt']:.3f})")
    ax.set_xlabel("Success Ratio (1 - Episode FAR)")
    ax.set_ylabel("Tornado Point POD")
    ax.set_xlim(0.32, 0.62); ax.set_ylim(0.45, 0.82)
    ax.set_title("A. Audited Causal Performance Diagram (2021-2023 LOYO)", fontweight="bold")
    ax.legend(fontsize=6.8, loc="lower left", frameon=True, facecolor="white", framealpha=0.9)

    # Panel B: Paired Day-Block Bootstrap dCSI vs P6_FixedCone
    ax = axes[0, 1]
    b_keys = ["P6_Headline", "P6_FixedCone_NestedLOYO", "C0_CausalEWMA_P6", "C1_Hazard_LogReg_Phys",
              "C2_Hazard_ShallowLGB_Phys", "C3_Hazard_Stack_LogReg", "C4_AntiBlip_on_C3", "C5_UncCone_AntiBlip_on_C3"]
    yp = np.arange(len(b_keys))
    for i, nm in enumerate(b_keys):
        c = boots_vs_fx[nm]["csi"]
        col = "#059669" if c["obs_diff"] > 0 and c["ci95"][0] > 0 else ("#2563eb" if c["obs_diff"] > 0 else "#dc2626")
        ax.plot([c["ci95"][0], c["ci95"][1]], [i, i], color=col, lw=2.6, solid_capstyle="round")
        ax.scatter(c["obs_diff"], i, color=col, s=55, zorder=5, edgecolors="white")
        ax.scatter(c["boot_mean"], i, color="none", edgecolors=col, s=45, marker="d", zorder=4)
    ax.axvline(0.0, color="#334155", lw=1.2, ls="-")
    ax.axvline(0.020, color="#dc2626", lw=1.3, ls="--", label="Astra +0.020 Gate")
    ax.set_yticks(yp); ax.set_yticklabels([k.replace("_", " ") for k in b_keys], fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlabel("dCSI vs P6_FixedCone (obs=dot, boot mean=diamond, 95% CI)")
    ax.set_title("B. Paired Day-Block Bootstrap (B=2000, 21 days)", fontweight="bold")
    ax.legend(fontsize=7.5, loc="lower left")

    # Panel C: Close-range (<50 km) vs 50-100 vs >=100 km POD
    ax = axes[1, 0]
    rbs = ["<50km", "50-100km", ">=100km"]
    x = np.arange(3); bw = 0.20
    for j, (nm, col) in enumerate([("P6_Headline","#64748b"), ("P6_FixedCone","#0f172a"),
                                   ("C3_Hazard_Stack_LogReg","#2563eb"), ("C5_UncCone_AntiBlip_on_C3","#059669")]):
        vals = [range_pods[nm][rb] for rb in rbs]
        ax.bar(x + (j - 1.5) * bw, vals, width=bw, color=col, label=nm, alpha=0.92)
    ax.set_xticks(x); ax.set_xticklabels(["<50 km\n(mid_ht=1.16 km, MR2=8%)", "50-100 km\n(mid_ht=2.49 km, MR2=26%)", ">=100 km\n(mid_ht=4.58 km, MR2=19%)"], fontsize=8)
    ax.set_ylabel("Tornado Point POD"); ax.set_ylim(0, 0.95)
    ax.set_title("C. Range-Stratified Recall (7A Diagnosis + 7C Effect)", fontweight="bold")
    ax.legend(fontsize=7.2, loc="upper right")

    # Panel D: Fixed-lead miss decomposition stacked bars from Phase 7A
    ax = axes[1, 1]
    p7a = json.load(open(P7_DIR / 'phase7a_audit_summary.json'))
    ht = p7a['fixed_lead_miss_decomposition']['by_horizon']
    hs = ["H_30m", "H_20m", "H_15m", "H_10m", "H_05m", "H_00m"]
    hlbls = ["T-30", "T-20", "T-15", "T-10", "T-5", "T0"]
    cats = [
        ("d_low_classifier_score", "Low classifier score", "#ef4444"),
        ("b_tracking_loss_id_switch", "Tracking loss / ID switch", "#f59e0b"),
        ("a_unobserved_or_unextracted", "Unobserved / unextracted", "#64748b"),
        ("c_persistence_suppressed", "Persistence suppressed", "#2563eb"),
        ("e_issued_spatial_displacement", "Spatial displacement", "#8b5cf6"),
    ]
    bot = np.zeros(len(hs))
    for ck, clbl, col in cats:
        vv = np.array([ht[h]["misses_111"][ck] for h in hs], float)
        ax.bar(np.arange(len(hs)), vv, bottom=bot, color=col, label=clbl, width=0.68)
        bot += vv
    ax.set_xticks(np.arange(len(hs))); ax.set_xticklabels(hlbls)
    ax.set_ylabel("Count of 111 Headline Misses")
    ax.set_title("D. Phase 7A Fixed-Lead Miss Decomposition (2021-2023)", fontweight="bold")
    ax.legend(fontsize=7.2, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.14))

    fig.suptitle("TorCast v2 -- Phase 7A & 7C Forensic Audit + Causal Hazard (Strictly 2021-2023 Nested LOYO, ZERO 2024-2025)",
                 fontsize=12.5, fontweight="bold", y=0.985)
    plt.tight_layout(rect=[0, 0.04, 1, 0.96])
    fig.savefig(P7_DIR / 'phase7c_comparison.png', dpi=160)
    plt.close(fig)
    print(f"Phase 7C COMPLETE in {time.time() - t0:.1f}s", flush=True)

if __name__ == '__main__': main()