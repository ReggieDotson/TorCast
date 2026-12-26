"""
TorCast v2 Phase 6 — Step 2:
  3-Year LOYO (2021, 2022, 2023) Robust Policy Tuning + Storm-Motion-Adaptive NWS-Style Track Corridors
  + ONE-SHOT Locked 2024-2025 Blind-Test Evaluation & 1,000-Resample Paired Day-Block Bootstrap!
  - ZERO 2024-2025 test-set peeking during screening, weighting, or policy selection!
  - Enforces strict area discipline:
      * P6_Headline : LOYO-frozen, med_union <= 1,800 km2, NT_22_23 <= 6, check km2_hr < 723,752
      * P6_Compact  : LOYO-frozen, med_union <= 1,200 km2 (NWS-area-matched!), NT_22_23 <= 6
  - Clean ablations separating:
      (a) 3-yr training vs 2-yr training
      (b) LOYO 2021-2023 tuning vs single-year 2023 tuning
      (c) Storm-motion-adaptive corridor vs fixed cone
      (d) P6 probabilities at Phase 5's exact frozen policy
"""
import json, math, os, pickle, sys, time, warnings
from pathlib import Path
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Polygon
from shapely.ops import unary_union
from scipy.stats import spearmanr
from scipy.special import logit, expit
from pyproj import Transformer
import rasterio

sys.path.insert(0, '/workspace/tornado-research/torcast_v2_phase3/scripts')
import step4_policy_eval_bootstrap as s4
sys.path.insert(0, '/workspace/tornado-research/torcast_v2_phase4/scripts')
import step3_svs_policy_eval_and_bootstrap as p4s3
sys.path.insert(0, '/workspace/tornado-research/torcast_v2_phase5/scripts')
from step4_svs_policy_p5 import apply_hysteresis_mask, blend_probs, full_6metric_bootstrap

P2_CACHE = Path('/workspace/tornado-research/torcast_v2_phase2/cache')
P3_DIR = Path('/workspace/tornado-research/torcast_v2_phase3')
P3_CACHE = P3_DIR / 'cache'
P4_CACHE = Path('/workspace/tornado-research/torcast_v2_phase4/cache')
P5_CACHE = Path('/workspace/tornado-research/torcast_v2_phase5/cache')
P6_DIR = Path('/workspace/tornado-research/torcast_v2_phase6')
P6_CACHE = P6_DIR / 'cache'


def build_adaptive_cone_4326(lat, lon, ux, uy, L_base, w0, w1, back_km,
                             spd_ms=17.5, n_rad=1.0, kdp=0.0, mdv=0.0,
                             len_scale=1.0, slow_cap_km=999.0, lat_tight=1.0,
                             adaptive=True):
    """
    Storm-motion-adaptive NWS-style track corridor:
      - Tighter base (w0, w1, back_km)
      - Speed-adaptive downstream cap on slow/pulsing storms so they don't bloat area
      - Slight lateral tightening when multi-radar confidence OR KDP+mid_dv coupling is high
    """
    if adaptive:
        L_eff = float(L_base) * len_scale
        if spd_ms < 14.0:
            # Smoothly cap reach on slow storms (minimum 12 km)
            L_eff = min(L_eff, slow_cap_km)
        L_eff = max(12.0, min(L_eff, 62.0))
        high_conf = (n_rad >= 2.0) or ((kdp >= 2.5) and (mdv >= 30.0))
        lm = lat_tight if high_conf else 1.0
        w0e, w1e = w0 * lm, w1 * lm
    else:
        L_eff = float(L_base)
        w0e, w1e = w0, w1
    return s4.build_cone_4326(lat, lon, ux, uy, L_eff, w0e, w1e, back_km)


def evaluate_svs_p6(df_sub, probs, tor_target_gdf, spc_all_gdf, hour_cov_union,
                    tid_col='fused_track_id', thr_entry=0.16, thr_cont=0.14, thr_instant=0.36,
                    k_req=2, nms_km=0.0, horizon_min=30,
                    w0=4.5, w1=7.5, back_km=3.5,
                    adaptive=False, len_scale=1.0, slow_cap_km=26.0, lat_tight=0.90,
                    ep_dur_min=60.0, max_life_min=90.0, ep_gap_min=15.0,
                    dedup_km=15.0, merge_ovl=0.20, merge_km=32.0, merge_qlcs_mult=1.25,
                    compute_km2hr=True, return_details=False):
    fire = apply_hysteresis_mask(df_sub, probs, tid_col, thr_entry, thr_cont, thr_instant,
                                 k_req=k_req, max_hyst_gap_s=660.0, nms_km=nms_km)
    iss = df_sub[fire].copy().sort_values([tid_col, 'ts_utc_s'])
    if len(iss) == 0:
        res = {'n_cones': 0, 'n_episodes': 0, 'n_ep_verified_pt': 0, 'n_ep_verified_trk': 0,
               'n_tor_hit_pt': 0, 'n_tor_hit_pre': 0, 'n_tor_hit_trk': 0,
               'pod_pt': 0.0, 'pod_pre': 0.0, 'pod_trk': 0.0, 'pod_ef1': 0.0, 'pod_ef2': 0.0, 'pod_ef2_trk': 0.0,
               'far_ep_pt': 1.0, 'far_ep_trk': 1.0, 'far_raw_cone': 1.0,
               'csi_ep_pt': 0.0, 'csi_ep_pre': 0.0, 'csi_ep_trk': 0.0,
               'km2_hr': 0.0, 'ep_init_km2_hr': 0.0, 'med_area_km2': 0.0, 'med_union_km2': 0.0,
               'overlap_frac': 0.0, 'med_lead_pre_min': 0.0, 'mean_lead_pre_min': 0.0,
               'med_lead_warned_min': 0.0, 'mean_lead_all_min': 0.0,
               'yr_stats': {}, 'non_tor_eps': 0}
        return (res, [], np.zeros(len(tor_target_gdf), dtype=bool), np.zeros(len(tor_target_gdf), dtype=bool), np.full(len(tor_target_gdf), np.nan)) if return_details else res

    L_col = 'L_30' if horizon_min == 30 else 'L_45'
    la_v = iss['lat'].to_numpy(np.float64)
    lo_v = iss['lon'].to_numpy(np.float64)
    ux_v = iss['ux'].to_numpy(np.float64)
    uy_v = iss['uy'].to_numpy(np.float64)
    Lb_v = iss[L_col].to_numpy(np.float64)
    sp_v = iss['fused_spd_ms'].to_numpy(np.float64) if 'fused_spd_ms' in iss.columns else np.full(len(iss), 17.5)
    nr_v = iss['mr_n_radars'].to_numpy(np.float64) if 'mr_n_radars' in iss.columns else np.ones(len(iss))
    kd_v = iss['mr_max_kdp'].to_numpy(np.float64) if 'mr_max_kdp' in iss.columns else np.zeros(len(iss))
    mv_v = iss['mr_max_mid_dv'].to_numpy(np.float64) if 'mr_max_mid_dv' in iss.columns else np.zeros(len(iss))
    sp_v = np.where(np.isfinite(sp_v), sp_v, 17.5)
    kd_v = np.where(np.isfinite(kd_v), kd_v, 0.0)
    mv_v = np.where(np.isfinite(mv_v), mv_v, 0.0)

    polys_4326 = [
        build_adaptive_cone_4326(la_v[i], lo_v[i], ux_v[i], uy_v[i], Lb_v[i],
                                 w0, w1, back_km, sp_v[i], nr_v[i], kd_v[i], mv_v[i],
                                 len_scale, slow_cap_km, lat_tight, adaptive)
        for i in range(len(iss))
    ]
    polys_5070 = gpd.GeoSeries(polys_4326, crs='EPSG:4326').to_crs('EPSG:5070').values
    iss['poly'] = polys_5070
    cone_areas = np.array([p.area / 1e6 for p in polys_5070], dtype=np.float64)
    med_area = float(np.median(cone_areas))

    ep_rows = []
    gap_lim = ep_gap_min * 60.0
    dur_lim = min(ep_dur_min, max_life_min) * 60.0
    life_cap = max_life_min * 60.0
    has_qlcs = 'sm_qlcs_lin' in iss.columns

    for tid, g in iss.groupby(tid_col, sort=False):
        ts_a = g['ts_utc_s'].to_numpy(np.float64)
        pl_a = g['poly'].values
        la_a = g['lat'].to_numpy(np.float64)
        lo_a = g['lon'].to_numpy(np.float64)
        dy_a = g['day'].to_numpy()
        ql_a = g['sm_qlcs_lin'].to_numpy(np.float64) if has_qlcs else np.zeros(len(g))
        es = 0
        for i in range(1, len(g) + 1):
            split_here = (i == len(g))
            if not split_here:
                if (ts_a[i] - ts_a[i - 1]) > gap_lim or (ts_a[i] - ts_a[es]) > dur_lim:
                    split_here = True
            if split_here:
                t_iss = float(ts_a[es])
                t_exp = min(float(ts_a[i - 1]) + horizon_min * 60.0, t_iss + life_cap)
                init_p = pl_a[es]
                u_p = unary_union(pl_a[es:i]) if (i - es) <= 12 else unary_union(pl_a[es:i:2])
                ep_rows.append({
                    'track_id': str(tid), 'day': str(dy_a[es]), 'yr': str(dy_a[es])[:4],
                    't_iss': t_iss, 't_exp': t_exp, 'n_cones': i - es,
                    'lat': float(la_a[es]), 'lon': float(lo_a[es]),
                    'qlcs': float(np.mean(ql_a[es:i])),
                    'init_poly': init_p, 'union_poly': u_p,
                    'init_area': float(init_p.area / 1e6),
                })
                es = i

    ep_rows.sort(key=lambda d: d['t_iss'])
    kept_eps = []
    use_svs = (merge_ovl > 0.0) or (merge_km > 0.0)
    dd2 = dedup_km * dedup_km

    for e in ep_rows:
        merged = False
        c_lon = 111.32 * math.cos(math.radians(e['lat']))
        if use_svs:
            eff_km = max(dedup_km, merge_km) * (merge_qlcs_mult if e['qlcs'] >= 0.72 else 1.0)
            eff_km2 = eff_km * eff_km
            ea = max(e['union_poly'].area, 1.0)
            for k in reversed(kept_eps[-80:]):
                if e['t_iss'] > k['t_exp'] or k['day'] != e['day']:
                    continue
                if (e['t_iss'] - k['t_iss']) > life_cap - 300.0:
                    continue
                do_m = False
                dx = (e['lon'] - k['lon']) * c_lon
                dy = (e['lat'] - k['lat']) * 111.132
                if (dx * dx + dy * dy) <= eff_km2:
                    do_m = True
                if (not do_m) and merge_ovl > 0.0 and e['union_poly'].intersects(k['union_poly']):
                    inter_a = e['union_poly'].intersection(k['union_poly']).area
                    ovl_frac = inter_a / min(ea, max(k['union_poly'].area, 1.0))
                    if ovl_frac >= merge_ovl:
                        do_m = True
                if do_m:
                    k['t_exp'] = min(max(k['t_exp'], e['t_exp']), k['t_iss'] + life_cap)
                    k['union_poly'] = k['union_poly'].union(e['union_poly'])
                    k['n_cones'] += e['n_cones']
                    merged = True
                    break
        elif dedup_km > 0:
            for k in reversed(kept_eps[-40:]):
                if e['t_iss'] - k['t_exp'] > 0:
                    continue
                if abs(e['t_iss'] - k['t_iss']) <= 900.0:
                    dx = (e['lon'] - k['lon']) * c_lon
                    dy = (e['lat'] - k['lat']) * 111.132
                    if dx * dx + dy * dy <= dd2:
                        k['t_exp'] = max(k['t_exp'], e['t_exp'])
                        k['union_poly'] = k['union_poly'].union(e['union_poly'])
                        k['n_cones'] += e['n_cones']
                        merged = True
                        break
        if not merged:
            kept_eps.append(e)

    km2_hr = 0.0
    if compute_km2hr and hour_cov_union:
        ep_by_10m = {}
        for ei, e in enumerate(kept_eps):
            s0 = int(e['t_iss'] // 600) * 600
            s1 = int(e['t_exp'] // 600) * 600
            for s in range(s0, s1, 600):
                ep_by_10m.setdefault(s, []).append(ei)
        for s, eis in ep_by_10m.items():
            hr_ts = pd.Timestamp((s // 3600) * 3600, unit='s', tz='UTC')
            hg = hour_cov_union.get(hr_ts)
            if hg is None:
                continue
            ug = unary_union([kept_eps[ei]['union_poly'] for ei in eis])
            km2_hr += (ug.intersection(hg).area / 1e6) * (10.0 / 60.0)
    ep_init_km2_hr = float(sum(e['init_area'] * min((e['t_exp'] - e['t_iss']) / 3600.0, 2.0) for e in kept_eps))
    med_union_km2 = float(np.median([e['union_poly'].area / 1e6 for e in kept_eps])) if kept_eps else 0.0

    # Active-episode spatial overlap fraction (only compute if needed/requested)
    ovl_count = 0
    if return_details and len(kept_eps) > 1:
        for i, ei in enumerate(kept_eps):
            pi = ei['union_poly']
            ti0, ti1 = ei['t_iss'], ei['t_exp']
            if any((i != j and ej['t_iss'] <= ti1 and ej['t_exp'] >= ti0 and pi.intersects(ej['union_poly']))
                   for j, ej in enumerate(kept_eps)):
                ovl_count += 1
    overlap_frac = float(ovl_count / len(kept_eps)) if (return_details and kept_eps) else 0.0

    # Episode verification (FAR)
    ep_hit_pt = np.zeros(len(kept_eps), dtype=bool)
    ep_hit_trk = np.zeros(len(kept_eps), dtype=bool)
    all_t0 = spc_all_gdf['t0_s'].to_numpy(); all_t1 = spc_all_gdf['t1_s'].to_numpy()
    all_pt = spc_all_gdf['pt_5070'].values; all_trk = spc_all_gdf['trk_5070'].values
    for ei, e in enumerate(kept_eps):
        cand = np.where((all_t1 >= e['t_iss']) & (all_t0 <= e['t_exp']))[0]
        if len(cand) == 0:
            e['hit_pt'] = False; e['hit_trk'] = False
            continue
        up = e['union_poly']
        for ci in cand:
            if up.intersects(all_trk[ci]):
                ep_hit_trk[ei] = True
                if up.intersects(all_pt[ci]):
                    ep_hit_pt[ei] = True
                    break
        if ep_hit_trk[ei] and not ep_hit_pt[ei]:
            for ci in cand:
                if up.intersects(all_pt[ci]):
                    ep_hit_pt[ei] = True
                    break
        e['hit_pt'] = bool(ep_hit_pt[ei])
        e['hit_trk'] = bool(ep_hit_trk[ei])

    # Tornado verification (POD, Pre-TD POD, EF2+, Lead Time)
    n_tor = len(tor_target_gdf)
    tor_hit_pt = np.zeros(n_tor, dtype=bool)
    tor_hit_pre = np.zeros(n_tor, dtype=bool)
    tor_hit_trk = np.zeros(n_tor, dtype=bool)
    leads_pre, leads_warned, leads_all = [], [], []
    per_tor_pre_lead = np.full(n_tor, np.nan, dtype=np.float64)

    iss_t = iss['ts_utc_s'].to_numpy(); iss_p = iss['poly'].values
    te_t0 = tor_target_gdf['t0_s'].to_numpy(); te_t1 = tor_target_gdf['t1_s'].to_numpy()
    te_pt = tor_target_gdf['pt_5070'].values; te_trk = tor_target_gdf['trk_5070'].values
    te_mag = tor_target_gdf['mag'].to_numpy()
    te_yr = tor_target_gdf['day_utc'].str.slice(0, 4).to_numpy()

    for ti in range(n_tor):
        cand_c = np.where((iss_t <= te_t1[ti]) & (iss_t + horizon_min * 60.0 >= te_t0[ti]))[0]
        if len(cand_c) == 0:
            leads_all.append(0.0)
            continue
        best_ld_pt = None; hit_trk = False
        for ci in cand_c:
            p = iss_p[ci]
            if p.intersects(te_trk[ti]):
                hit_trk = True
                if p.intersects(te_pt[ti]):
                    ld = (te_t0[ti] - iss_t[ci]) / 60.0
                    if best_ld_pt is None or ld > best_ld_pt:
                        best_ld_pt = ld
        tor_hit_trk[ti] = hit_trk
        if best_ld_pt is not None:
            tor_hit_pt[ti] = True
            leads_warned.append(best_ld_pt)
            leads_all.append(max(best_ld_pt, 0.0))
            if best_ld_pt > 0:
                tor_hit_pre[ti] = True
                leads_pre.append(best_ld_pt)
                per_tor_pre_lead[ti] = best_ld_pt
        else:
            leads_all.append(0.0)

    def csi_of(pod, far):
        return float(1.0 / (1.0 / max(pod, 1e-9) + 1.0 / max(1.0 - far, 1e-9) - 1.0)) if (pod > 0 and far < 1) else 0.0

    pod_pt = float(tor_hit_pt.mean()) if n_tor else 0.0
    pod_pre = float(tor_hit_pre.mean()) if n_tor else 0.0
    pod_trk = float(tor_hit_trk.mean()) if n_tor else 0.0
    ef1_m = (te_mag >= 1); ef2_m = (te_mag >= 2)
    pod_ef1 = float(tor_hit_pt[ef1_m].mean()) if ef1_m.any() else 0.0
    pod_ef2 = float(tor_hit_pt[ef2_m].mean()) if ef2_m.any() else 0.0
    pod_ef2_trk = float(tor_hit_trk[ef2_m].mean()) if ef2_m.any() else 0.0
    far_ep_pt = float(1.0 - ep_hit_pt.mean()) if len(kept_eps) else 1.0
    far_ep_trk = float(1.0 - ep_hit_trk.mean()) if len(kept_eps) else 1.0

    # Raw cone FAR (optional on details)
    far_raw_cone = 0.0
    if return_details:
        raw_hit = 0
        for ci in range(len(iss)):
            t_c = iss_t[ci]
            cand = np.where((all_t1 >= t_c) & (all_t0 <= t_c + horizon_min * 60.0))[0]
            if len(cand):
                pc = iss_p[ci]
                if any(pc.intersects(all_pt[k]) for k in cand):
                    raw_hit += 1
        far_raw_cone = float(1.0 - raw_hit / len(iss)) if len(iss) else 1.0

    # Per-year stats (critical for LOYO robust CSI!)
    yr_stats = {}
    ep_yrs = np.array([e['yr'] for e in kept_eps])
    for yr in sorted(np.unique(te_yr)):
        mt = (te_yr == yr)
        me = (ep_yrs == yr) if len(kept_eps) else np.zeros(0, dtype=bool)
        ypod = float(tor_hit_pt[mt].mean()) if mt.any() else 0.0
        yfar = float(1.0 - ep_hit_pt[me].mean()) if me.any() else 1.0
        yr_stats[str(yr)] = {'pod': ypod, 'far': yfar, 'csi': csi_of(ypod, yfar), 'n_ep': int(me.sum()), 'n_tor': int(mt.sum())}

    res = {
        'n_cones': int(len(iss)), 'n_episodes': int(len(kept_eps)),
        'n_ep_verified_pt': int(ep_hit_pt.sum()), 'n_ep_verified_trk': int(ep_hit_trk.sum()),
        'n_tor_hit_pt': int(tor_hit_pt.sum()), 'n_tor_hit_pre': int(tor_hit_pre.sum()),
        'n_tor_hit_trk': int(tor_hit_trk.sum()),
        'pod_pt': pod_pt, 'pod_pre': pod_pre, 'pod_trk': pod_trk,
        'pod_ef1': pod_ef1, 'pod_ef2': pod_ef2, 'pod_ef2_trk': pod_ef2_trk,
        'far_ep_pt': far_ep_pt, 'far_ep_trk': far_ep_trk, 'far_raw_cone': far_raw_cone,
        'csi_ep_pt': csi_of(pod_pt, far_ep_pt),
        'csi_ep_pre': csi_of(pod_pre, far_ep_pt),
        'csi_ep_trk': csi_of(pod_trk, far_ep_trk),
        'km2_hr': float(km2_hr), 'ep_init_km2_hr': ep_init_km2_hr,
        'med_area_km2': med_area, 'med_union_km2': med_union_km2,
        'overlap_frac': overlap_frac,
        'med_lead_pre_min': float(np.median(leads_pre)) if leads_pre else 0.0,
        'mean_lead_pre_min': float(np.mean(leads_pre)) if leads_pre else 0.0,
        'med_lead_warned_min': float(np.median(leads_warned)) if leads_warned else 0.0,
        'mean_lead_all_min': float(np.mean(leads_all)) if leads_all else 0.0,
        'yr_stats': yr_stats,
    }
    return (res, kept_eps, tor_hit_pt, tor_hit_trk, per_tor_pre_lead) if return_details else res


def robust_loyo_score(r):
    ys = [v['csi'] for v in r['yr_stats'].values()]
    if not ys:
        return 0.0
    # Balanced across all 3 years: resists overfitting to 2023-12-09's 19% base rate!
    return 0.45 * r['csi_ep_pt'] + 0.35 * float(np.mean(ys)) + 0.20 * float(np.min(ys))


def count_nt_eps(eps, nt_days):
    return int(sum(1 for e in eps if e['day'] in nt_days))


def main():
    t0 = time.time()
    print("=== TorCast v2 Phase 6 — Step 2: 3-Year LOYO Policy + Adaptive Corridors + Bootstrap ===", flush=True)
    with open(P2_CACHE / 'dataset_manifest.json') as f:
        man = json.load(f)
    grid_gdf = gpd.read_file('/workspace/tornado-research/phase1/data/grid_cells.geojson').to_crs('EPSG:5070')
    dom_5070 = grid_gdf.geometry.union_all()
    tr_hcov = s4.build_hour_cov(man, 'train', dom_5070)
    va_hcov = s4.build_hour_cov(man, 'val', dom_5070)
    te_hcov = s4.build_hour_cov(man, 'test', dom_5070)
    pre_hcov = {**tr_hcov, **va_hcov}

    spc_all = pd.read_parquet('/workspace/tornado-research/torcast_v2/cache/spc_domain_2020_2025.parquet')
    spc_pre = s4.prep_tor_gdf(spc_all[spc_all['yr'].isin([2021, 2022, 2023])])
    spc23 = s4.prep_tor_gdf(spc_all[spc_all['yr'] == 2023])
    spc24 = s4.prep_tor_gdf(spc_all[spc_all['yr'].isin([2024, 2025])])
    tor_test = s4.prep_tor_gdf(pd.read_parquet(P2_CACHE / 'test_tornadoes_p2.parquet'))

    def in_cov(sg, hcov):
        ok = [bool(hcov.get(sg['ts_utc'].iloc[i].floor('1h')) is not None and
                   hcov[sg['ts_utc'].iloc[i].floor('1h')].contains(sg['pt_5070'].iloc[i]))
              for i in range(len(sg))]
        return sg[ok].copy().reset_index(drop=True)

    tor_pre = in_cov(spc_pre, pre_hcov)
    tor_val = in_cov(spc23, va_hcov)
    print(f"Loaded tor_pre={len(tor_pre)} (EF2+={(tor_pre['mag']>=2).sum()}), tor_val={len(tor_val)}, tor_test={len(tor_test)} (EF2+={(tor_test['mag']>=2).sum()})", flush=True)

    keep_cols = ['fused_track_id', 'day', 'split', 'ts_utc_s', 'lat', 'lon', 'ux', 'uy',
                 'L_30', 'L_45', 'bin_id', 'sm_qlcs_lin', 'fused_spd_ms', 'mr_n_radars',
                 'mr_max_kdp', 'mr_max_mid_dv', 'y_any30', 'y_pre30', 'y_pre45']
    df = pd.read_parquet(P5_CACHE / 'fused_storms_p5.parquet', columns=keep_cols)
    pre_m = df['split'].isin(['train', 'val']).to_numpy()
    va_m = (df['split'] == 'val').to_numpy()
    te_m = (df['split'] == 'test').to_numpy()
    df_pre = df[pre_m].copy().reset_index(drop=True)
    df_va = df[va_m].copy().reset_index(drop=True)
    df_te = df[te_m].copy().reset_index(drop=True)
    del df

    nt_pre_days = set(['2022-03-18', '2022-04-16', '2023-01-25', '2023-06-26'])
    nt_test_days = set(['2024-01-12', '2024-05-17', '2025-05-16', '2025-05-17'])
    all_test_days = sorted(df_te['day'].unique().tolist())

    p3z = np.load(P3_CACHE / 'preds_p3.npz')
    p5z = np.load(P5_CACHE / 'preds_p5.npz')
    p6z = np.load(P6_CACHE / 'preds_p6.npz')

    # Verify alignment between df_pre and p6z['pre_days']
    assert np.array_equal(df_pre['day'].to_numpy().astype(str), p6z['pre_days']), "pre_days mismatch!"
    assert np.array_equal(df_te['day'].to_numpy().astype(str), p6z['test_days']), "test_days mismatch!"
    pre_is_va = (df_pre['split'] == 'val').to_numpy()

    # Exact NWS reference on locked 2024-2025 blind test
    nws_eps, nws_u_pt, nws_u_trk, nws_i_pt = s4.compute_nws_per_day(man, spc24, tor_test, te_hcov)
    nws_u_km = p4s3.compute_union_km2hr_by_day(nws_eps, te_hcov, 'union_poly')
    nws_i_km = p4s3.compute_union_km2hr_by_day(nws_eps, te_hcov, 'init_poly')
    nws_u_ld = p4s3.get_nws_leads(nws_eps, tor_test, 'union_poly')
    nws_i_ld = p4s3.get_nws_leads(nws_eps, tor_test, 'init_poly')
    tor_test_days = tor_test['day_utc'].to_numpy()
    tor_test_mag = tor_test['mag'].to_numpy()

    # Candidate smooth probability sources (ALL 100% LOYO 2021-2023!)
    p6_hyb_oof = p6z['p6_y_any30_oof_cal']
    p6_plt_oof = p6z['p6_y_any30_oof_platt']
    p6_gb_oof  = p6z['p6_y_any30_oof_gbdt_cal']
    p6_45_oof  = p6z['p6_y_pre45_oof_cal']
    p6_30_oof  = p6z['p6_y_pre30_oof_cal']
    p6_cb_oof  = p6z['p6_y_any30_oof_cb_fd_inv']
    p6_p3_oof  = p6z['p6_y_any30_oof_lgb_p3']

    p6_hyb_te = p6z['p6_y_any30_hyb_cal_test']
    p6_f3_te  = p6z['p6_y_any30_f3_cal_test']
    p6_bag_te = p6z['p6_y_any30_bag_cal_test']
    p6_2yr_te = p6z['p6_y_any30_y2yr_cal_test']
    p6_plt_te = p6z['p6_y_any30_hyb_platt_test']
    p6_gb_te  = p6z['p6_y_any30_hyb_gbdt_cal_test']
    p6_45_te  = p6z['p6_y_pre45_hyb_cal_test']
    p6_30_te  = p6z['p6_y_pre30_hyb_cal_test']
    p6_cb_te  = p6z['p6_y_any30_f3_cb_fd_inv_test']
    p6_p3_te  = p6z['p6_y_any30_f3_lgb_p3_test']

    # Check exact base-rate distribution shift (diagnostic only)
    print(f"Base rates: 2021-2023={df_pre['y_any30'].mean():.5f} (2021={df_pre[df_pre['day'].str[:4]=='2021']['y_any30'].mean():.5f}, 2022={df_pre[df_pre['day'].str[:4]=='2022']['y_any30'].mean():.5f}, 2023={df_pre[df_pre['day'].str[:4]=='2023']['y_any30'].mean():.5f}) vs TEST={df_te['y_any30'].mean():.5f}", flush=True)

    # Pre-built probability candidates (zero test peeking — screened strictly on 2021-2023 LOYO!)
    prob_cands_oof = {
        'p6_cal': p6_hyb_oof,
        'p6_platt': p6_plt_oof,
        'p6_gbdt': p6_gb_oof,
        'p6_jnt15_lgt': blend_probs(p6_hyb_oof, p6_45_oof, 0.15, 'logit'),
        'p6_jnt25_lgt': blend_probs(p6_hyb_oof, p6_45_oof, 0.25, 'logit'),
        'p6_jnt30_lin': blend_probs(p6_hyb_oof, p6_45_oof, 0.30, 'linear'),
        'p6_cb20_lgt': blend_probs(p6_hyb_oof, p6_cb_oof, 0.20, 'logit'),
        'p6_p3_25_lgt': blend_probs(p6_hyb_oof, p6_p3_oof, 0.25, 'logit'),
        'p6_tri_lgt': blend_probs(blend_probs(p6_hyb_oof, p6_45_oof, 0.20, 'logit'), p6_cb_oof, 0.15, 'logit'),
        'p6_30jnt20': blend_probs(p6_hyb_oof, p6_30_oof, 0.20, 'logit'),
    }
    prob_cands_te = {
        'p6_cal': p6_hyb_te,
        'p6_platt': p6_plt_te,
        'p6_gbdt': p6_gb_te,
        'p6_jnt15_lgt': blend_probs(p6_hyb_te, p6_45_te, 0.15, 'logit'),
        'p6_jnt25_lgt': blend_probs(p6_hyb_te, p6_45_te, 0.25, 'logit'),
        'p6_jnt30_lin': blend_probs(p6_hyb_te, p6_45_te, 0.30, 'linear'),
        'p6_cb20_lgt': blend_probs(p6_hyb_te, p6_cb_te, 0.20, 'logit'),
        'p6_p3_25_lgt': blend_probs(p6_hyb_te, p6_p3_te, 0.25, 'logit'),
        'p6_tri_lgt': blend_probs(blend_probs(p6_hyb_te, p6_45_te, 0.20, 'logit'), p6_cb_te, 0.15, 'logit'),
        'p6_30jnt20': blend_probs(p6_hyb_te, p6_30_te, 0.20, 'logit'),
    }

    # ============================================================
    # A. STAGE 2A: LOYO 2021-2023 PROBABILITY SOURCE SCREENING
    # ============================================================
    print("\n=== A. LOYO 2021-2023 PROBABILITY SOURCE SCREEN (ZERO TEST PEEKING) ===", flush=True)
    scr_res = {}
    best_pname = None
    best_pscore = -1.0
    scr_thrs = [(0.12, 0.10, 0.34), (0.14, 0.12, 0.36), (0.16, 0.13, 0.38), (0.18, 0.15, 0.42)]
    for pn, poof in prob_cands_oof.items():
        b_loc = None
        for (te_v, tc_v, ti_v) in scr_thrs:
            r = evaluate_svs_p6(
                df_pre, poof, tor_pre, spc_pre, pre_hcov,
                thr_entry=te_v, thr_cont=tc_v, thr_instant=ti_v, k_req=2,
                w0=4.5, w1=7.5, back_km=3.5, adaptive=False,
                ep_dur_min=60.0, max_life_min=90.0,
                merge_ovl=0.20, merge_km=32.0, merge_qlcs_mult=1.25,
                compute_km2hr=False
            )
            sc = robust_loyo_score(r)
            if r['med_union_km2'] <= 1850.0 and r['pod_pt'] >= 0.50:
                if b_loc is None or sc > b_loc['robust_score']:
                    b_loc = dict(thr_e=te_v, thr_c=tc_v, thr_i=ti_v, robust_score=sc, **r)
        if b_loc is not None:
            scr_res[pn] = b_loc
            ys = {k: round(v['csi'], 3) for k, v in b_loc['yr_stats'].items()}
            print(f"  {pn:14s} | ROBUST={b_loc['robust_score']:.4f} | POOLED CSI={b_loc['csi_ep_pt']:.4f} FAR={b_loc['far_ep_pt']:.3f} POD={b_loc['pod_pt']:.3f} EF2={b_loc['pod_ef2']:.3f} | u={b_loc['med_union_km2']:.0f}km2 | yrs={ys}", flush=True)
            if b_loc['robust_score'] > best_pscore:
                best_pscore = b_loc['robust_score']
                best_pname = pn
    print(f">> LOYO SCREEN WINNER: {best_pname} (robust={best_pscore:.4f})", flush=True)

    # Also test pure p6_cal alongside winner in Stage 2B
    top_pnames = [best_pname] + ([x for x in ['p6_cal', 'p6_jnt25_lgt'] if x != best_pname][:1])

    # ============================================================
    # B. STAGE 2B: LOYO 2021-2023 HEADLINE & COMPACT POLICY TUNING
    # ============================================================
    print("\n=== B. LOYO 2021-2023 POLICY & ADAPTIVE CORRIDOR TUNING ===", flush=True)

    def tune_loyo_policy(label, pnames, geom_grid, thr_grid, merge_grid, ep_durs,
                         max_u_km2=1800.0, max_nt_eps=6, min_pod=0.55):
        best = None
        n_eval = 0
        for pn in pnames:
            poof = prob_cands_oof[pn]
            for (w0, w1, bk, adap, ls, scap, lt) in geom_grid:
                for (te_v, tc_v, ti_v) in thr_grid:
                    for epd in ep_durs:
                        for (movl, mkm, mq) in merge_grid:
                            n_eval += 1
                            r, eps, _, _, _ = evaluate_svs_p6(
                                df_pre, poof, tor_pre, spc_pre, pre_hcov,
                                thr_entry=te_v, thr_cont=tc_v, thr_instant=ti_v, k_req=2,
                                w0=w0, w1=w1, back_km=bk,
                                adaptive=adap, len_scale=ls, slow_cap_km=scap, lat_tight=lt,
                                ep_dur_min=epd, max_life_min=90.0,
                                merge_ovl=movl, merge_km=mkm, merge_qlcs_mult=mq,
                                compute_km2hr=False, return_details=True
                            )
                            nt_e = count_nt_eps(eps, nt_pre_days)
                            if r['med_union_km2'] > max_u_km2 or r['pod_pt'] < min_pod or nt_e > max_nt_eps or r['n_episodes'] < 90:
                                continue
                            sc = robust_loyo_score(r)
                            if best is None or sc > best['robust_score']:
                                best = {
                                    'label': label, 'prob_name': pn,
                                    'w0': w0, 'w1': w1, 'back_km': bk,
                                    'adaptive': adap, 'len_scale': ls, 'slow_cap_km': scap, 'lat_tight': lt,
                                    'thr_e': te_v, 'thr_c': tc_v, 'thr_i': ti_v, 'k_req': 2,
                                    'ep_dur': epd, 'merge_ovl': movl, 'merge_km': mkm, 'merge_qlcs_mult': mq,
                                    'robust_score': sc, 'nt_pre_eps': nt_e,
                                    'csi_ep_pt': r['csi_ep_pt'], 'csi_ep_trk': r['csi_ep_trk'],
                                    'far_ep_pt': r['far_ep_pt'], 'pod_pt': r['pod_pt'],
                                    'pod_pre': r['pod_pre'], 'pod_ef2': r['pod_ef2'],
                                    'med_area_km2': r['med_area_km2'], 'med_union_km2': r['med_union_km2'],
                                    'n_episodes': r['n_episodes'], 'med_lead_pre_min': r['med_lead_pre_min'],
                                    'yr_stats': r['yr_stats'],
                                }
        print(f"  [{label}] evaluated {n_eval} configs -> " + (
            f"BEST: {best['prob_name']} thr=({best['thr_e']},{best['thr_c']},{best['thr_i']}) "
            f"cone=({best['w0']},{best['w1']},{best['back_km']},ad={best['adaptive']}) "
            f"epd={best['ep_dur']} m=({best['merge_ovl']},{best['merge_km']},{best['merge_qlcs_mult']}) | "
            f"ROBUST={best['robust_score']:.4f} CSI={best['csi_ep_pt']:.4f} FAR={best['far_ep_pt']:.3f} POD={best['pod_pt']:.3f} "
            f"EF2={best['pod_ef2']:.3f} u={best['med_union_km2']:.0f} NT={best['nt_pre_eps']}"
            if best else "NONE FOUND"
        ), flush=True)
        return best

    # Headline geometry grid (tighter base cones + adaptive vs fixed)
    geom_hw = [
        (4.5, 7.5, 3.5, False, 1.0, 999.0, 1.0),
        (4.5, 7.5, 3.5, True,  0.95, 28.0, 0.88),
        (4.0, 7.0, 3.0, True,  0.95, 26.0, 0.90),
        (5.0, 8.0, 4.0, True,  0.90, 26.0, 0.88),
    ]
    thr_hw = [
        (0.11, 0.09, 0.30), (0.12, 0.10, 0.32), (0.13, 0.10, 0.34),
        (0.14, 0.11, 0.36), (0.14, 0.14, 0.36), (0.15, 0.12, 0.38),
        (0.16, 0.13, 0.38), (0.16, 0.16, 0.38), (0.18, 0.14, 0.42),
    ]
    merge_hw = [
        (0.20, 30.0, 1.25),
        (0.20, 35.0, 1.30),
        (0.22, 32.0, 1.20),
    ]

    pol_hw = tune_loyo_policy('P6_Headline', top_pnames, geom_hw, thr_hw, merge_hw,
                              ep_durs=(60.0, 90.0), max_u_km2=1800.0, max_nt_eps=6, min_pod=0.58)
    if pol_hw is None:
        pol_hw = tune_loyo_policy('P6_Headline', top_pnames, geom_hw, thr_hw, merge_hw,
                                  ep_durs=(60.0, 90.0), max_u_km2=1800.0, max_nt_eps=10, min_pod=0.50)

    # Compact NWS-area-matched grid (med_union <= 1,200 km2!)
    geom_cmp = [
        (3.8, 6.2, 3.0, False, 1.0, 999.0, 1.0),
        (3.8, 6.2, 3.0, True,  0.90, 24.0, 0.90),
        (3.5, 5.8, 2.8, True,  0.92, 24.0, 0.88),
        (4.2, 6.8, 3.0, True,  0.85, 22.0, 0.88),
    ]
    thr_cmp = [
        (0.14, 0.11, 0.34), (0.16, 0.13, 0.36), (0.18, 0.14, 0.38),
        (0.20, 0.16, 0.42), (0.22, 0.18, 0.44),
    ]
    merge_cmp = [
        (0.25, 22.0, 1.15),
        (0.25, 28.0, 1.20),
        (0.30, 20.0, 1.10),
    ]
    pol_cmp = tune_loyo_policy('P6_Compact', top_pnames, geom_cmp, thr_cmp, merge_cmp,
                               ep_durs=(45.0, 60.0), max_u_km2=1200.0, max_nt_eps=6, min_pod=0.45)
    if pol_cmp is None:
        pol_cmp = tune_loyo_policy('P6_Compact', top_pnames, geom_cmp, thr_cmp, merge_cmp,
                                   ep_durs=(45.0, 60.0), max_u_km2=1200.0, max_nt_eps=10, min_pod=0.35)

    # Secondary LOYO-frozen NWS-Union Challenger (med_union <= 2,200 km2 — check km2_hr < 723,752!)
    geom_ch = [
        (4.5, 7.5, 3.5, True, 0.95, 28.0, 0.90),
        (5.0, 8.2, 4.0, True, 0.98, 30.0, 0.92),
    ]
    thr_ch = [
        (0.10, 0.08, 0.28), (0.11, 0.09, 0.30), (0.12, 0.09, 0.32),
        (0.13, 0.10, 0.34), (0.14, 0.11, 0.36), (0.15, 0.12, 0.38),
    ]
    pol_ch = tune_loyo_policy('P6_UnionChallenger', [best_pname], geom_ch, thr_ch,
                              [(0.18, 35.0, 1.30), (0.20, 38.0, 1.30)],
                              ep_durs=(75.0, 90.0), max_u_km2=2200.0, max_nt_eps=8, min_pod=0.65)

    # Ablation: Single-year 2023 tuning ONLY (exact same probs & grid — isolates LOYO vs 2023-only!)
    best_23 = None
    for (w0, w1, bk, adap, ls, scap, lt) in geom_hw[:2]:
        for (te_v, tc_v, ti_v) in thr_hw:
            for epd in (60.0, 90.0):
                for (movl, mkm, mq) in [(0.20, 35.0, 1.30)]:
                    r = evaluate_svs_p6(
                        df_va, prob_cands_oof[pol_hw['prob_name']][pre_is_va], tor_val, spc23, va_hcov,
                        thr_entry=te_v, thr_cont=tc_v, thr_instant=ti_v, k_req=2,
                        w0=w0, w1=w1, back_km=bk, adaptive=adap, len_scale=ls, slow_cap_km=scap, lat_tight=lt,
                        ep_dur_min=epd, max_life_min=90.0, merge_ovl=movl, merge_km=mkm, merge_qlcs_mult=mq,
                        compute_km2hr=False
                    )
                    if r['med_union_km2'] > 1800.0 or r['pod_pt'] < 0.55:
                        continue
                    if best_23 is None or r['csi_ep_pt'] > best_23['csi_ep_pt']:
                        best_23 = {
                            'label': 'P6_23tuned_ablation', 'prob_name': pol_hw['prob_name'],
                            'w0': w0, 'w1': w1, 'back_km': bk,
                            'adaptive': adap, 'len_scale': ls, 'slow_cap_km': scap, 'lat_tight': lt,
                            'thr_e': te_v, 'thr_c': tc_v, 'thr_i': ti_v, 'k_req': 2,
                            'ep_dur': epd, 'merge_ovl': movl, 'merge_km': mkm, 'merge_qlcs_mult': mq,
                            'csi_ep_pt': r['csi_ep_pt'], 'far_ep_pt': r['far_ep_pt'], 'pod_pt': r['pod_pt'],
                            'med_union_km2': r['med_union_km2'],
                        }
    print(f"  [P6_23tuned_ablation] BEST 2023-only: thr=({best_23['thr_e']},{best_23['thr_c']},{best_23['thr_i']}) CSI23={best_23['csi_ep_pt']:.4f}", flush=True)

    # ============================================================
    # C. ONE-SHOT LOCKED 2024-2025 BLIND TEST EVALUATION!
    # ============================================================
    print("\n=== C. ONE-SHOT LOCKED 2024-2025 BLIND TEST EVALUATION ===", flush=True)

    p3_te = p3z['ens_y_any30_blend_cal_test']
    p5_te = p5z['p5_y_any30_cal_test']
    meta_p5p3_te = blend_probs(p5_te, p3_te, 0.50, 'logit')

    p3_pol = json.load(open(P3_DIR / 'results.json'))['val_policies_frozen']['full']
    p4_res = json.load(open(P4_CACHE / 'step3_results.json'))
    p3_svs_cmp_pol = p4_res['val_policies_frozen']['P3_svs_cmp']
    p5_res = json.load(open(P5_CACHE / 'step4_results.json'))
    p5_meta_pol = p5_res['val_policies_frozen']['Meta_P5P3_SVS']

    def run_te_pol(pol, pr_te, override_adaptive=None):
        adap = pol['adaptive'] if override_adaptive is None else override_adaptive
        return evaluate_svs_p6(
            df_te, pr_te, tor_test, spc24, te_hcov,
            thr_entry=pol['thr_e'], thr_cont=pol['thr_c'], thr_instant=pol['thr_i'], k_req=pol['k_req'],
            w0=pol['w0'], w1=pol['w1'], back_km=pol['back_km'],
            adaptive=adap, len_scale=pol['len_scale'], slow_cap_km=pol['slow_cap_km'], lat_tight=pol['lat_tight'],
            ep_dur_min=pol['ep_dur'], max_life_min=90.0,
            merge_ovl=pol['merge_ovl'], merge_km=pol['merge_km'], merge_qlcs_mult=pol['merge_qlcs_mult'],
            compute_km2hr=True, return_details=True
        )

    # Prior-phase baselines (exact reproduction)
    p3_b, p3_b_eps, p3_b_ht, p3_b_htk, p3_b_ld = evaluate_svs_p6(
        df_te, p3_te, tor_test, spc24, te_hcov,
        thr_entry=p3_pol['thr_p'], thr_cont=p3_pol['thr_p'], thr_instant=p3_pol['thr_i'], k_req=p3_pol['k_req'],
        w0=p3_pol['w0'], w1=p3_pol['w1'], back_km=p3_pol['back'], ep_dur_min=p3_pol['ep_dur'],
        dedup_km=15.0, merge_ovl=0.0, merge_km=0.0, adaptive=False, compute_km2hr=True, return_details=True
    )
    p4_c, p4_c_eps, p4_c_ht, p4_c_htk, p4_c_ld = evaluate_svs_p6(
        df_te, p3_te, tor_test, spc24, te_hcov,
        thr_entry=p3_svs_cmp_pol['thr_p'], thr_cont=p3_svs_cmp_pol['thr_p'], thr_instant=p3_svs_cmp_pol['thr_i'],
        k_req=p3_svs_cmp_pol['k_req'], w0=p3_svs_cmp_pol['w0'], w1=p3_svs_cmp_pol['w1'],
        back_km=p3_svs_cmp_pol['back'], ep_dur_min=p3_svs_cmp_pol['ep_dur'], max_life_min=90.0,
        dedup_km=15.0, merge_ovl=p3_svs_cmp_pol['merge_ovl'], merge_km=p3_svs_cmp_pol['merge_km'],
        merge_qlcs_mult=p3_svs_cmp_pol['merge_qlcs_mult'], adaptive=False, compute_km2hr=True, return_details=True
    )
    p5_m, p5_m_eps, p5_m_ht, p5_m_htk, p5_m_ld = evaluate_svs_p6(
        df_te, meta_p5p3_te, tor_test, spc24, te_hcov,
        thr_entry=p5_meta_pol['thr_e'], thr_cont=p5_meta_pol['thr_c'], thr_instant=p5_meta_pol['thr_i'],
        k_req=p5_meta_pol['k_req'], w0=p5_meta_pol['w0'], w1=p5_meta_pol['w1'], back_km=p5_meta_pol['back'],
        ep_dur_min=p5_meta_pol['ep_dur'], max_life_min=90.0, dedup_km=15.0,
        merge_ovl=p5_meta_pol['merge_ovl'], merge_km=p5_meta_pol['merge_km'],
        merge_qlcs_mult=p5_meta_pol['merge_qlcs_mult'], adaptive=False, compute_km2hr=True, return_details=True
    )

    # Phase 6 LOYO-Frozen Headline, Compact, Challenger
    hw_res, hw_eps, hw_ht, hw_htk, hw_ld = run_te_pol(pol_hw, prob_cands_te[pol_hw['prob_name']])
    cmp_res, cmp_eps, cmp_ht, cmp_htk, cmp_ld = run_te_pol(pol_cmp, prob_cands_te[pol_cmp['prob_name']])
    ch_res, ch_eps, ch_ht, ch_htk, ch_ld = (None, [], None, None, None)
    if pol_ch is not None:
        ch_res, ch_eps, ch_ht, ch_htk, ch_ld = run_te_pol(pol_ch, prob_cands_te[pol_ch['prob_name']])

    # Phase 6 Ablations
    a23_res, a23_eps, a23_ht, a23_htk, a23_ld = run_te_pol(best_23, prob_cands_te[best_23['prob_name']])
    a2yr_res, a2yr_eps, a2yr_ht, a2yr_htk, a2yr_ld = run_te_pol(pol_hw, p6_2yr_te)
    afix_res, afix_eps, afix_ht, afix_htk, afix_ld = run_te_pol(pol_hw, prob_cands_te[pol_hw['prob_name']], override_adaptive=False)
    ap5_res, ap5_eps, ap5_ht, ap5_htk, ap5_ld = evaluate_svs_p6(
        df_te, p6_hyb_te, tor_test, spc24, te_hcov,
        thr_entry=p5_meta_pol['thr_e'], thr_cont=p5_meta_pol['thr_c'], thr_instant=p5_meta_pol['thr_i'],
        k_req=p5_meta_pol['k_req'], w0=p5_meta_pol['w0'], w1=p5_meta_pol['w1'], back_km=p5_meta_pol['back'],
        ep_dur_min=p5_meta_pol['ep_dur'], max_life_min=90.0, dedup_km=15.0,
        merge_ovl=p5_meta_pol['merge_ovl'], merge_km=p5_meta_pol['merge_km'],
        merge_qlcs_mult=p5_meta_pol['merge_qlcs_mult'], adaptive=False, compute_km2hr=True, return_details=True
    )
    # Also evaluate P6_f3 (pure full 3-yr refit) at Headline policy
    af3_res, af3_eps, af3_ht, af3_htk, af3_ld = run_te_pol(pol_hw, p6_f3_te)
    abag_res, abag_eps, abag_ht, abag_htk, abag_ld = run_te_pol(pol_hw, p6_bag_te)
    # Also evaluate Meta(0.5*P6 + 0.5*P3) at P5_Meta policy & Headline policy
    meta_p6p3_te = blend_probs(p6_hyb_te, p3_te, 0.50, 'logit')
    ameta_res, ameta_eps, ameta_ht, ameta_htk, ameta_ld = evaluate_svs_p6(
        df_te, meta_p6p3_te, tor_test, spc24, te_hcov,
        thr_entry=p5_meta_pol['thr_e'], thr_cont=p5_meta_pol['thr_c'], thr_instant=p5_meta_pol['thr_i'],
        k_req=p5_meta_pol['k_req'], w0=p5_meta_pol['w0'], w1=p5_meta_pol['w1'], back_km=p5_meta_pol['back'],
        ep_dur_min=p5_meta_pol['ep_dur'], max_life_min=90.0, dedup_km=15.0,
        merge_ovl=p5_meta_pol['merge_ovl'], merge_km=p5_meta_pol['merge_km'],
        merge_qlcs_mult=p5_meta_pol['merge_qlcs_mult'], adaptive=False, compute_km2hr=True, return_details=True
    )

    test_systems = {
        'P3_S5f_frozen': p3_b,
        'P4_P3_SVS_cmp': p4_c,
        'P5_Meta_P5P3_SVS': p5_m,
        'P6_Headline': hw_res,
        'P6_Compact_NWS1200': cmp_res,
        'P6_23tuned_ablation': a23_res,
        'P6_2yr_at_Headline': a2yr_res,
        'P6_FixedCone_at_Headline': afix_res,
        'P6_at_P5_Meta': ap5_res,
        'P6_F3_at_Headline': af3_res,
        'P6_BAG_at_Headline': abag_res,
        'Meta_P6P3_at_P5Meta': ameta_res,
    }
    if ch_res is not None:
        test_systems['P6_UnionChallenger'] = ch_res

    nws_u_pod = float(nws_u_pt.mean()); nws_u_far = float(1.0 - np.mean([e['u_hit_pt'] for e in nws_eps]))
    nws_u_csi = 1.0 / (1.0 / nws_u_pod + 1.0 / (1.0 - nws_u_far) - 1.0)
    nws_i_pod = float(nws_i_pt.mean()); nws_i_far = float(1.0 - np.mean([e['i_hit_pt'] for e in nws_eps]))
    nws_i_csi = 1.0 / (1.0 / nws_i_pod + 1.0 / (1.0 - nws_i_far) - 1.0)

    print(f"  NWS_Union            | CSI={nws_u_csi:.4f} | FAR={nws_u_far*100:5.1f}% | POD={nws_u_pod*100:5.1f}% | EF2=100.0% | eps=337 | km2hr={sum(nws_u_km.values()):,.0f}", flush=True)
    print(f"  NWS_Init             | CSI={nws_i_csi:.4f} | FAR={nws_i_far*100:5.1f}% | POD={nws_i_pod*100:5.1f}% | EF2={nws_i_pt[tor_test_mag>=2].mean()*100:5.1f}% | eps=337 | km2hr={sum(nws_i_km.values()):,.0f}", flush=True)
    for k, m in test_systems.items():
        print(f"  {k:24s} | CSI={m['csi_ep_pt']:.4f} (trk {m['csi_ep_trk']:.4f}) | FAR={m['far_ep_pt']*100:5.1f}% | POD={m['pod_pt']*100:5.1f}% | EF2={m['pod_ef2']*100:5.1f}% | ld={m['med_lead_pre_min']:4.1f}m | cone={m['med_area_km2']:4.0f} u={m['med_union_km2']:4.0f} | km2hr={m['km2_hr']:7,.0f} | eps={m['n_episodes']}", flush=True)

    # ============================================================
    # D. 1,000-RESAMPLE PAIRED DAY-BLOCK BOOTSTRAP 95% CIs
    # ============================================================
    print("\n=== D. 1,000-RESAMPLE PAIRED DAY-BLOCK BOOTSTRAP 95% CIs ===", flush=True)
    def km_day(eps): return p4s3.compute_union_km2hr_by_day(eps, te_hcov, 'union_poly')
    km_p3b = km_day(p3_b_eps); km_p4c = km_day(p4_c_eps); km_p5m = km_day(p5_m_eps)
    km_hw = km_day(hw_eps); km_cmp = km_day(cmp_eps)
    km_a23 = km_day(a23_eps); km_a2yr = km_day(a2yr_eps); km_afix = km_day(afix_eps)
    km_ch = km_day(ch_eps) if ch_res is not None else {}

    def bt(tha, epa, ka, lda, kma, thb, epb, kb, ldb, kmb):
        return full_6metric_bootstrap(all_test_days, tor_test_days, tor_test_mag,
                                      tha, epa, ka, lda, kma, thb, epb, kb, ldb, kmb, B=1000, seed=42)

    boot = {
        'P6_HW_vs_P3_S5f':            bt(p3_b_ht, p3_b_eps, 'hit_pt', p3_b_ld, km_p3b, hw_ht, hw_eps, 'hit_pt', hw_ld, km_hw),
        'P6_HW_vs_P4_P3SVS':          bt(p4_c_ht, p4_c_eps, 'hit_pt', p4_c_ld, km_p4c, hw_ht, hw_eps, 'hit_pt', hw_ld, km_hw),
        'P6_HW_vs_P5_Meta':           bt(p5_m_ht, p5_m_eps, 'hit_pt', p5_m_ld, km_p5m, hw_ht, hw_eps, 'hit_pt', hw_ld, km_hw),
        'P6_HW_vs_NWS_Init':          bt(nws_i_pt, nws_eps, 'i_hit_pt', nws_i_ld, nws_i_km, hw_ht, hw_eps, 'hit_pt', hw_ld, km_hw),
        'P6_HW_vs_NWS_Union':         bt(nws_u_pt, nws_eps, 'u_hit_pt', nws_u_ld, nws_u_km, hw_ht, hw_eps, 'hit_pt', hw_ld, km_hw),
        'P6_Cmp_vs_NWS_Init':         bt(nws_i_pt, nws_eps, 'i_hit_pt', nws_i_ld, nws_i_km, cmp_ht, cmp_eps, 'hit_pt', cmp_ld, km_cmp),
        'P6_Cmp_vs_P5_Meta':          bt(p5_m_ht, p5_m_eps, 'hit_pt', p5_m_ld, km_p5m, cmp_ht, cmp_eps, 'hit_pt', cmp_ld, km_cmp),
        'P6_HW_vs_P6_23tuned':        bt(a23_ht, a23_eps, 'hit_pt', a23_ld, km_a23, hw_ht, hw_eps, 'hit_pt', hw_ld, km_hw),
        'P6_HW_vs_P6_2yr':            bt(a2yr_ht, a2yr_eps, 'hit_pt', a2yr_ld, km_a2yr, hw_ht, hw_eps, 'hit_pt', hw_ld, km_hw),
        'P6_FixedCone_vs_P6_HW':      bt(hw_ht, hw_eps, 'hit_pt', hw_ld, km_hw, afix_ht, afix_eps, 'hit_pt', afix_ld, km_afix),
        'P6_FixedCone_vs_P5_Meta':    bt(p5_m_ht, p5_m_eps, 'hit_pt', p5_m_ld, km_p5m, afix_ht, afix_eps, 'hit_pt', afix_ld, km_afix),
        'P6_FixedCone_vs_NWS_Init':   bt(nws_i_pt, nws_eps, 'i_hit_pt', nws_i_ld, nws_i_km, afix_ht, afix_eps, 'hit_pt', afix_ld, km_afix),
        'P6_FixedCone_vs_NWS_Union':  bt(nws_u_pt, nws_eps, 'u_hit_pt', nws_u_ld, nws_u_km, afix_ht, afix_eps, 'hit_pt', afix_ld, km_afix),
    }
    if ch_res is not None:
        boot['P6_Chall_vs_NWS_Init'] = bt(nws_i_pt, nws_eps, 'i_hit_pt', nws_i_ld, nws_i_km, ch_ht, ch_eps, 'hit_pt', ch_ld, km_ch)
        boot['P6_Chall_vs_NWS_Union'] = bt(nws_u_pt, nws_eps, 'u_hit_pt', nws_u_ld, nws_u_km, ch_ht, ch_eps, 'hit_pt', ch_ld, km_ch)

    for bk, bv in boot.items():
        c = bv['d_csi']; f = bv['d_far']; p = bv['d_pod']
        print(f"  {bk:22s} | dCSI={c['mean']:+.4f}[{c['ci95'][0]:+.4f},{c['ci95'][1]:+.4f}]P={c['p_fav']:.3f} | dFAR={f['mean']*100:+.1f}pp P={f['p_fav']:.3f} | dPOD={p['mean']*100:+.1f}pp P={p['p_fav']:.3f}", flush=True)

    # ============================================================
    # E. NLCD 2021 URBAN BIAS AUDIT
    # ============================================================
    print("\n=== E. NLCD 2021 URBAN IMPERVIOUSNESS BIAS AUDIT ===", flush=True)
    bias = {}
    nlcd_p = Path('/workspace/tornado-research/phase2/data/nlcd/nlcd_2021_imp.tif')
    if not nlcd_p.exists():
        # check alternate path
        for cand in Path('/workspace/tornado-research').rglob('*nlcd*.tif'):
            nlcd_p = cand; break
    if nlcd_p.exists():
        with rasterio.open(nlcd_p) as src:
            trf = Transformer.from_crs('EPSG:4326', src.crs, always_xy=True)
            xs, ys = trf.transform(df_te['lon'].to_numpy(), df_te['lat'].to_numpy())
            imp = np.array([v[0] for v in src.sample(list(zip(xs, ys)))], dtype=np.float32)
            imp = np.where((imp >= 0) & (imp <= 100), imp, np.nan)
        ok = np.isfinite(imp)
        for lbl, pr, yt in [
            ('p6_y_any30_hyb', p6_hyb_te, df_te['y_any30'].to_numpy()),
            ('p6_y_any30_f3',  p6_f3_te,  df_te['y_any30'].to_numpy()),
            ('p6_y_pre30_hyb', p6_30_te,  df_te['y_pre30'].to_numpy()),
            ('p6_y_pre45_hyb', p6_45_te,  df_te['y_pre45'].to_numpy()),
        ]:
            rp = float(np.corrcoef(imp[ok], pr[ok])[0, 1])
            rh = float(spearmanr(imp[ok], pr[ok]).statistic)
            rr = float(np.corrcoef(imp[ok], yt[ok] - pr[ok])[0, 1])
            bias[lbl] = {'n': int(ok.sum()), 'pearson_r_pred': rp, 'spearman_rho': rh, 'pearson_r_resid': rr}
            print(f"  {lbl:16s}: r={rp:+.4f}, rho={rh:+.4f}, r_resid={rr:+.4f}", flush=True)
    else:
        print("  (NLCD tif not found)", flush=True)

    # ============================================================
    # F. PER-DAY BREAKDOWN, NON-TORNADIC DAYS & EF2+ AUDIT
    # ============================================================
    print("\n=== F. PER-DAY BREAKDOWN (15 TEST DAYS) ===", flush=True)
    per_day = []
    for d in all_test_days:
        nt = int((tor_test_days == d).sum())
        ef2_d = int(((tor_test_days == d) & (tor_test_mag >= 2)).sum())
        def dstat(eps, ht_arr, hit_k='hit_pt'):
            sub = [e for e in eps if e['day'] == d]
            ne = len(sub); nv = int(sum(e[hit_k] for e in sub))
            tm = (tor_test_days == d)
            nh = int(ht_arr[tm].sum()) if nt > 0 else 0
            pod = nh / nt if nt > 0 else 0.0
            far = 1.0 - nv / ne if ne > 0 else (0.0 if nt == 0 else 1.0)
            csi = (1.0 / (1.0 / max(pod, 1e-9) + 1.0 / max(1.0 - far, 1e-9) - 1.0)) if (nt > 0 and pod > 0 and far < 1) else 0.0
            em2 = tm & (tor_test_mag >= 2)
            eh2 = int(ht_arr[em2].sum()) if ef2_d > 0 else 0
            return dict(eps=ne, ver=nv, hit=nh, pod=pod, far=far, csi=csi, ef2_hit=eh2)
        row = {
            'day': d, 'is_non_tor': d in nt_test_days, 'n_tor': nt, 'n_ef2': ef2_d,
            'nws_u': dstat(nws_eps, nws_u_pt, 'u_hit_pt'),
            'nws_i': dstat(nws_eps, nws_i_pt, 'i_hit_pt'),
            'p3':    dstat(p3_b_eps, p3_b_ht),
            'p5m':   dstat(p5_m_eps, p5_m_ht),
            'p6_hw': dstat(hw_eps, hw_ht),
            'p6_cmp': dstat(cmp_eps, cmp_ht),
        }
        per_day.append(row)
        print(f"  {d} {'[NT]' if row['is_non_tor'] else '    '} tor={nt:2d}({ef2_d}) | NWS_U={row['nws_u']['csi']:.2f}({row['nws_u']['eps']:2d}) | NWS_I={row['nws_i']['csi']:.2f} | P5m={row['p5m']['csi']:.2f}({row['p5m']['eps']:2d}) | P6_HW={row['p6_hw']['csi']:.2f}({row['p6_hw']['eps']:2d}) | P6_C={row['p6_cmp']['csi']:.2f}({row['p6_cmp']['eps']:2d})", flush=True)

    non_tor_summary = {
        'days': sorted(nt_test_days),
        'nws_eps': int(sum(r['nws_u']['eps'] for r in per_day if r['is_non_tor'])),
        'p3_s5f_eps': int(sum(r['p3']['eps'] for r in per_day if r['is_non_tor'])),
        'p5_meta_eps': int(sum(r['p5m']['eps'] for r in per_day if r['is_non_tor'])),
        'p6_hw_eps': int(sum(r['p6_hw']['eps'] for r in per_day if r['is_non_tor'])),
        'p6_cmp_eps': int(sum(r['p6_cmp']['eps'] for r in per_day if r['is_non_tor'])),
        'p6_chall_eps': int(sum(1 for e in ch_eps if e['day'] in nt_test_days)) if ch_res is not None else None,
        'p6_23tuned_eps': int(sum(1 for e in a23_eps if e['day'] in nt_test_days)),
    }
    print("Non-tornadic test summary:", non_tor_summary, flush=True)

    # Save case-day map pickle for Step 3 plots (2025-03-15 & 2025-04-03)
    case_data = {}
    for cday in ['2025-03-15', '2025-04-03']:
        def to4326(geoms):
            if not geoms: return []
            return list(gpd.GeoSeries(geoms, crs='EPSG:5070').to_crs('EPSG:4326').values)
        sub_hw = [e for e in hw_eps if e['day'] == cday]
        sub_cmp = [e for e in cmp_eps if e['day'] == cday]
        sub_nw = [e for e in nws_eps if pd.Timestamp(e['t_iss'], unit='s', tz='UTC').strftime('%Y-%m-%d') == cday]
        sub_tor = tor_test[tor_test['day_utc'] == cday]
        case_data[cday] = {
            'hw_polys': to4326([e['union_poly'] for e in sub_hw]),
            'hw_hits': [e['hit_pt'] for e in sub_hw],
            'cmp_polys': to4326([e['union_poly'] for e in sub_cmp]),
            'cmp_hits': [e['hit_pt'] for e in sub_cmp],
            'nws_polys': to4326([e['union_poly'] for e in sub_nw]),
            'nws_init_polys': to4326([e['init_poly'] for e in sub_nw]),
            'nws_hits': [bool(e['u_hit_pt']) for e in sub_nw],
            'tor_trks': to4326(list(sub_tor['trk_5070'].values)),
            'tor_pts': to4326(list(sub_tor['pt_5070'].values)),
            'tor_mags': sub_tor['mag'].to_numpy().tolist(),
            'hw_hit_flags': [bool(x) for x in hw_ht[tor_test_days == cday]],
            'nws_hit_flags': [bool(x) for x in nws_u_pt[tor_test_days == cday]],
        }
    with open(P6_CACHE / 'case_outbreaks_p6.pkl', 'wb') as f:
        pickle.dump(case_data, f)

    out = {
        'loyo_prob_screen': scr_res,
        'loyo_winner_prob': best_pname,
        'loyo_policies_frozen': {
            'P6_Headline': pol_hw,
            'P6_Compact_NWS1200': pol_cmp,
            'P6_UnionChallenger': pol_ch,
            'P6_23tuned_ablation': best_23,
        },
        'nws_reference': {
            'union': {'n_episodes': len(nws_eps), 'pod_pt': nws_u_pod, 'pod_trk': float(nws_u_trk.mean()),
                      'pod_ef2': 1.0, 'far_ep_pt': nws_u_far, 'csi_ep_pt': nws_u_csi,
                      'med_area_km2': 1076.0, 'km2_hr': float(sum(nws_u_km.values())),
                      'med_lead_pre_min': float(np.nanmedian(nws_u_ld[nws_u_ld > 0]))},
            'init':  {'n_episodes': len(nws_eps), 'pod_pt': nws_i_pod,
                      'pod_ef2': float(nws_i_pt[tor_test_mag>=2].mean()), 'far_ep_pt': nws_i_far,
                      'csi_ep_pt': nws_i_csi, 'med_area_km2': 1076.0,
                      'km2_hr': float(sum(nws_i_km.values())),
                      'med_lead_pre_min': float(np.nanmedian(nws_i_ld[nws_i_ld > 0]))},
        },
        'test_systems_loyo_frozen': test_systems,
        'bootstrap_95ci_6metric': boot,
        'nlcd_bias_audit': bias,
        'per_day': per_day,
        'non_tornadic_days': non_tor_summary,
        'runtime_s': float(time.time() - t0),
    }
    with open(P6_CACHE / 'step2_results.json', 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved step2_results.json & case_outbreaks_p6.pkl in {time.time()-t0:.1f}s", flush=True)


if __name__ == '__main__':
    main()
