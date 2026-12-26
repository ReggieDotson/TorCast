"""
TorCast v2 Phase 4 — Step 3 (Exact P3 Reproduction + Apples-to-Apples SVS Merging + 5-Metric Bootstrap):
  - Reproduces Phase 3 EXACTLY (including dedup_km=15.0 baseline!)
  - Tests SVS-Style Dynamic Episode Merging & Storm-Mode-Aware Consolidation
    (strictly capped at NWS's exact 90-min max warning lifetime!)
  - Tuned STRICTLY on 2023 Validation (with zero test-set peeking!), frozen ONCE on locked 2024-2025 blind test!
  - Reports BOTH Init/Cone Area AND Union Polygon Area AND exact 10-min Union km^2-hr AND Raw Cone FAR
    so ZERO FAR gaming is possible!
"""
import json, math, os, sys, time, warnings
from pathlib import Path
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.ops import unary_union
from scipy.stats import spearmanr
from pyproj import Transformer
import rasterio

sys.path.insert(0, '/workspace/tornado-research/torcast_v2_phase3/scripts')
import step4_policy_eval_bootstrap as s4

P2_CACHE = Path('/workspace/tornado-research/torcast_v2_phase2/cache')
P3_CACHE = Path('/workspace/tornado-research/torcast_v2_phase3/cache')
P3_DIR = Path('/workspace/tornado-research/torcast_v2_phase3')
P4_DIR = Path('/workspace/tornado-research/torcast_v2_phase4')
P4_CACHE = P4_DIR / 'cache'


def compute_union_km2hr_by_day(eps, hour_cov_union, poly_key='union_poly'):
    ep_by_10m = {}
    for ei, e in enumerate(eps):
        s0 = int(e['t_iss'] // 600) * 600
        s1 = int(e['t_exp'] // 600) * 600
        for s in range(s0, s1, 600):
            ep_by_10m.setdefault(s, []).append(ei)
    by_day = {}
    for s, eis in ep_by_10m.items():
        hr_ts = pd.Timestamp((s // 3600) * 3600, unit='s', tz='UTC')
        hg = hour_cov_union.get(hr_ts)
        if hg is None:
            continue
        ug = unary_union([eps[ei][poly_key] for ei in eis])
        area_hr = (ug.intersection(hg).area / 1e6) * (10.0 / 60.0)
        d = hr_ts.strftime('%Y-%m-%d')
        by_day[d] = by_day.get(d, 0.0) + area_hr
    return by_day


def evaluate_svs_policy(df_sub, probs, tor_target_gdf, spc_all_gdf, hour_cov_union,
                        tid_col='fused_track_id', thr_persist=0.16, thr_instant=0.31, k_req=2,
                        horizon_min=30, w0=8.0, w1=13.5, back_km=5.0,
                        ep_dur_min=30.0, max_life_min=90.0, ep_gap_min=15.0,
                        dedup_km=15.0, merge_ovl=0.0, merge_km=0.0, merge_qlcs_mult=1.0,
                        compute_km2hr=True, return_details=False):
    """
    When merge_ovl==0 and merge_km==0, reproduces Phase 3's EXACT dedup_km=15.0 logic.
    When merge_ovl>0 or merge_km>0, activates NWS-style SVS dynamic episode merging
    strictly capped at max_life_min=90.0 (EXACT NWS TO.W lifetime cap!).
    """
    fire = s4.apply_policy_mask(df_sub, probs, tid_col, thr_persist, thr_instant, k_req,
                                max_hyst_gap_s=660.0, nms_km=0.0)
    iss = df_sub[fire].copy().sort_values([tid_col, 'ts_utc_s'])
    if len(iss) == 0:
        res = {'n_cones': 0, 'n_episodes': 0, 'n_ep_verified_pt': 0, 'n_ep_verified_trk': 0,
               'n_tor_hit_pt': 0, 'n_tor_hit_pre': 0, 'n_tor_hit_trk': 0,
               'pod_pt': 0.0, 'pod_pre': 0.0, 'pod_trk': 0.0, 'pod_ef1': 0.0, 'pod_ef2': 0.0,
               'far_ep_pt': 0.0, 'far_ep_trk': 0.0, 'far_raw_cone': 0.0,
               'csi_ep_pt': 0.0, 'csi_ep_pre': 0.0, 'csi_ep_trk': 0.0,
               'km2_hr': 0.0, 'ep_init_km2_hr': 0.0, 'med_area_km2': 0.0, 'med_union_km2': 0.0,
               'overlap_frac': 0.0, 'med_lead_pre_min': 0.0, 'mean_lead_pre_min': 0.0,
               'med_lead_warned_min': 0.0, 'mean_lead_all_min': 0.0}
        return (res, [], None, None, None) if return_details else res

    L_col = 'L_30' if horizon_min == 30 else 'L_45'
    polys_4326 = [s4.build_cone_4326(r.lat, r.lon, r.ux, r.uy, float(getattr(r, L_col)), w0, w1, back_km)
                  for r in iss.itertuples()]
    polys_5070 = gpd.GeoSeries(polys_4326, crs='EPSG:4326').to_crs('EPSG:5070').values
    iss['poly'] = polys_5070
    iss['cone_area'] = [p.area / 1e6 for p in polys_5070]
    med_area = float(np.median(iss['cone_area']))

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
                    'track_id': str(tid), 'day': str(dy_a[es]), 't_iss': t_iss, 't_exp': t_exp,
                    'n_cones': i - es, 'lat': float(la_a[es]), 'lon': float(lo_a[es]),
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

    # Active-episode spatial overlap fraction
    ovl_count = 0
    if len(kept_eps) > 1:
        for i, ei in enumerate(kept_eps):
            pi = ei['union_poly']
            ti0, ti1 = ei['t_iss'], ei['t_exp']
            if any((i != j and ej['t_iss'] <= ti1 and ej['t_exp'] >= ti0 and pi.intersects(ej['union_poly']))
                   for j, ej in enumerate(kept_eps)):
                ovl_count += 1
    overlap_frac = float(ovl_count / len(kept_eps)) if kept_eps else 0.0

    # Episode verification (FAR)
    ep_hit_pt = np.zeros(len(kept_eps), dtype=bool)
    ep_hit_trk = np.zeros(len(kept_eps), dtype=bool)
    all_t0 = spc_all_gdf['t0_s'].to_numpy(); all_t1 = spc_all_gdf['t1_s'].to_numpy()
    all_pt = spc_all_gdf['pt_5070'].values; all_trk = spc_all_gdf['trk_5070'].values
    for ei, e in enumerate(kept_eps):
        cand = np.where((all_t1 >= e['t_iss']) & (all_t0 <= e['t_exp']))[0]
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

    for ti in range(n_tor):
        cand_c = np.where((iss_t <= te_t1[ti]) & (iss_t + horizon_min * 60.0 >= te_t0[ti]))[0]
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
            leads_warned.append(max(0.0, best_ld_pt))
            leads_all.append(max(0.0, best_ld_pt))
            if best_ld_pt > 0.0:
                tor_hit_pre[ti] = True
                leads_pre.append(best_ld_pt)
                per_tor_pre_lead[ti] = best_ld_pt
        else:
            leads_all.append(0.0)

    pod_pt = float(tor_hit_pt.mean()); pod_pre = float(tor_hit_pre.mean()); pod_trk = float(tor_hit_trk.mean())
    far_pt = float(1.0 - ep_hit_pt.mean()) if kept_eps else 0.0
    far_trk = float(1.0 - ep_hit_trk.mean()) if kept_eps else 0.0
    csi_pt = 1.0 / (1.0 / max(pod_pt, 1e-9) + 1.0 / max(1.0 - far_pt, 1e-9) - 1.0) if (pod_pt > 0 and far_pt < 1) else 0.0
    csi_trk = 1.0 / (1.0 / max(pod_trk, 1e-9) + 1.0 / max(1.0 - far_trk, 1e-9) - 1.0) if (pod_trk > 0 and far_trk < 1) else 0.0
    csi_pre = 1.0 / (1.0 / max(pod_pre, 1e-9) + 1.0 / max(1.0 - far_pt, 1e-9) - 1.0) if (pod_pre > 0 and far_pt < 1) else 0.0

    raw_hit = np.zeros(len(iss), dtype=bool)
    for ci in range(len(iss)):
        cand = np.where((all_t1 >= iss_t[ci]) & (all_t0 <= iss_t[ci] + horizon_min * 60.0))[0]
        p = iss_p[ci]
        for ti in cand:
            if p.intersects(all_pt[ti]):
                raw_hit[ci] = True; break
    far_raw = float(1.0 - raw_hit.mean())

    res = {
        'n_cones': int(len(iss)), 'n_episodes': int(len(kept_eps)),
        'n_ep_verified_pt': int(ep_hit_pt.sum()), 'n_ep_verified_trk': int(ep_hit_trk.sum()),
        'n_tor_hit_pt': int(tor_hit_pt.sum()), 'n_tor_hit_pre': int(tor_hit_pre.sum()), 'n_tor_hit_trk': int(tor_hit_trk.sum()),
        'pod_pt': pod_pt, 'pod_pre': pod_pre, 'pod_trk': pod_trk,
        'pod_ef1': float(tor_hit_pt[te_mag >= 1].mean()) if (te_mag >= 1).any() else 0.0,
        'pod_ef2': float(tor_hit_pt[te_mag >= 2].mean()) if (te_mag >= 2).any() else 0.0,
        'pod_ef2_trk': float(tor_hit_trk[te_mag >= 2].mean()) if (te_mag >= 2).any() else 0.0,
        'far_ep_pt': far_pt, 'far_ep_trk': far_trk, 'far_raw_cone': far_raw,
        'csi_ep_pt': csi_pt, 'csi_ep_pre': csi_pre, 'csi_ep_trk': csi_trk,
        'km2_hr': float(km2_hr), 'ep_init_km2_hr': ep_init_km2_hr,
        'med_area_km2': med_area, 'med_union_km2': med_union_km2,
        'overlap_frac': overlap_frac,
        'med_lead_pre_min': float(np.median(leads_pre)) if leads_pre else 0.0,
        'mean_lead_pre_min': float(np.mean(leads_pre)) if leads_pre else 0.0,
        'med_lead_warned_min': float(np.median(leads_warned)) if leads_warned else 0.0,
        'mean_lead_all_min': float(np.mean(leads_all)) if leads_all else 0.0,
    }
    if return_details:
        return res, kept_eps, tor_hit_pt, tor_hit_trk, per_tor_pre_lead
    return res


def get_nws_leads(nws_eps, tor_test, poly_key='union_poly'):
    leads = np.full(len(tor_test), np.nan, dtype=np.float64)
    te_t0 = tor_test['t0_s'].to_numpy(); te_t1 = tor_test['t1_s'].to_numpy()
    te_pt = tor_test['pt_5070'].values
    for ti in range(len(tor_test)):
        best = None
        for e in nws_eps:
            if e['t_iss'] <= te_t1[ti] and e['t_exp'] >= te_t0[ti]:
                if e[poly_key].intersects(te_pt[ti]):
                    ld = (te_t0[ti] - e['t_iss']) / 60.0
                    if best is None or ld > best:
                        best = ld
        if best is not None and best > 0.0:
            leads[ti] = best
    return leads


def full_5metric_bootstrap(days_all, tor_days, th_a, ep_a, key_a, ld_a, km_a,
                           th_b, ep_b, key_b, ld_b, km_b, B=1000, seed=42):
    rng = np.random.default_rng(seed)
    uniq = np.array(sorted(days_all))
    t_idx = {d: np.where(tor_days == d)[0] for d in uniq}
    ea = {d: [int(e[key_a]) for e in ep_a if e['day'] == d] for d in uniq}
    eb = {d: [int(e[key_b]) for e in ep_b if e['day'] == d] for d in uniq}

    def calc(sd, th, em, ld, km):
        nt = sum(len(t_idx[d]) for d in sd)
        nh = sum(int(th[t_idx[d]].sum()) for d in sd)
        ne = sum(len(em[d]) for d in sd)
        nv = sum(sum(em[d]) for d in sd)
        pod = nh / nt if nt > 0 else 0.0
        far = 1.0 - nv / ne if ne > 0 else 1.0
        csi = 1.0 / (1.0 / max(pod, 1e-9) + 1.0 / max(1.0 - far, 1e-9) - 1.0) if (pod > 0 and far < 1) else 0.0
        all_ld = np.concatenate([ld[t_idx[d]] for d in sd]) if nt > 0 else np.array([])
        all_ld = all_ld[np.isfinite(all_ld)]
        med_ld = float(np.median(all_ld)) if len(all_ld) else 0.0
        tot_km = float(sum(km.get(d, 0.0) for d in sd))
        return csi, far, pod, med_ld, tot_km

    d_csi, d_far, d_pod, d_ld, d_km = [], [], [], [], []
    for _ in range(B):
        sd = rng.choice(uniq, size=len(uniq), replace=True)
        a = calc(sd, th_a, ea, ld_a, km_a)
        b = calc(sd, th_b, eb, ld_b, km_b)
        d_csi.append(b[0] - a[0]); d_far.append(b[1] - a[1]); d_pod.append(b[2] - a[2])
        d_ld.append(b[3] - a[3]); d_km.append(b[4] - a[4])

    def summ(arr, neg_good=False):
        a = np.array(arr)
        return {'mean': float(a.mean()), 'ci95': [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))],
                'p_fav': float((a < 0).mean() if neg_good else (a > 0).mean())}

    return {'d_csi': summ(d_csi, False), 'd_far': summ(d_far, True), 'd_pod': summ(d_pod, False),
            'd_med_lead_pre_min': summ(d_ld, False), 'd_union_km2hr': summ(d_km, True)}


def main():
    t0 = time.time()
    with open(P2_CACHE / 'dataset_manifest.json') as f:
        man = json.load(f)
    grid_gdf = gpd.read_file('/workspace/tornado-research/phase1/data/grid_cells.geojson').to_crs('EPSG:5070')
    dom_5070 = grid_gdf.geometry.union_all()
    val_hcov = s4.build_hour_cov(man, 'val', dom_5070)
    test_hcov = s4.build_hour_cov(man, 'test', dom_5070)

    spc_all = pd.read_parquet('/workspace/tornado-research/torcast_v2/cache/spc_domain_2020_2025.parquet')
    spc23 = s4.prep_tor_gdf(spc_all[spc_all['yr'] == 2023])
    spc24 = s4.prep_tor_gdf(spc_all[spc_all['yr'].isin([2024, 2025])])
    tor_test = s4.prep_tor_gdf(pd.read_parquet(P2_CACHE / 'test_tornadoes_p2.parquet'))
    in_val = [bool(val_hcov.get(spc23['ts_utc'].iloc[i].floor('1h')) is not None and
                   val_hcov[spc23['ts_utc'].iloc[i].floor('1h')].contains(spc23['pt_5070'].iloc[i]))
              for i in range(len(spc23))]
    tor_val = spc23[in_val].copy().reset_index(drop=True)

    df = pd.read_parquet(P4_CACHE / 'fused_storms_p4.parquet')
    df_va = df[df['split'] == 'val'].copy().reset_index(drop=True)
    df_te = df[df['split'] == 'test'].copy().reset_index(drop=True)
    del df

    p3z = np.load(P3_CACHE / 'preds_p3.npz')
    p4z = np.load(P4_CACHE / 'preds_p4.npz')
    p3_va, p3_te = p3z['ens_y_any30_blend_cal_val'], p3z['ens_y_any30_blend_cal_test']
    p4_va, p4_te = p4z['ens_y_any30_blend_cal_val'], p4z['ens_y_any30_blend_cal_test']
    pm_va, pm_te = 0.5 * p3_va + 0.5 * p4_va, 0.5 * p3_te + 0.5 * p4_te

    nws_eps, nws_u_pt, nws_u_trk, nws_i_pt = s4.compute_nws_per_day(man, spc24, tor_test, test_hcov)
    nws_u_km = compute_union_km2hr_by_day(nws_eps, test_hcov, 'union_poly')
    nws_i_km = compute_union_km2hr_by_day(nws_eps, test_hcov, 'init_poly')
    nws_u_ld = get_nws_leads(nws_eps, tor_test, 'union_poly')
    nws_i_ld = get_nws_leads(nws_eps, tor_test, 'init_poly')
    all_test_days = sorted(df_te['day'].unique().tolist())
    tor_test_days = tor_test['day_utc'].to_numpy()

    p2_preds = pd.read_parquet(P2_CACHE / 'test_preds_p2.parquet').reset_index(drop=True)
    p2_raw = pd.read_parquet(P2_CACHE / 'tracked_couplets_p2.parquet')
    p2_te = p2_raw[(p2_raw['in_domain']) & (p2_raw['split'] == 'test')].reset_index(drop=True)
    p2_prob = p2_preds['p_y_any30_m6_iso'].to_numpy()
    del p2_raw

    p3_res_json = json.load(open(P3_DIR / 'results.json'))
    p3_pol = p3_res_json['val_policies_frozen']['full']

    # Verify EXACT Phase 3 reproduction on 2023 val!
    p3_val_repro = evaluate_svs_policy(
        df_va, p3_va, tor_val, spc23, val_hcov,
        thr_persist=p3_pol['thr_p'], thr_instant=p3_pol['thr_i'], k_req=p3_pol['k_req'],
        w0=p3_pol['w0'], w1=p3_pol['w1'], back_km=p3_pol['back'], ep_dur_min=p3_pol['ep_dur'],
        dedup_km=15.0, merge_ovl=0.0, merge_km=0.0, compute_km2hr=False
    )
    print(f"EXACT P3 VAL REPRO: csi={p3_val_repro['csi_ep_pt']:.4f} (expected 0.4509), eps={p3_val_repro['n_episodes']} (expected 249), ovl={p3_val_repro['overlap_frac']*100:.1f}%", flush=True)

    # ============================================================
    # A. STRICT 2023-VAL POLICY SELECTION (Compact 5/8km & Full 8/13.5km!)
    #    Guardrail: max union polygon <= 1,800 km2 (conservative vs NWS multi-update swaths!)
    # ============================================================
    print("\n=== A. TUNING SVS DYNAMIC MERGING STRICTLY ON 2023 VAL ===", flush=True)

    def tune_svs(label, pr_va, w_choices, allow_svs=True, max_u_km2=1800.0):
        best = None
        for (w0, w1, bk) in w_choices:
            ep_durs = [30.0, 60.0, 90.0] if allow_svs else [30.0]
            mgrid = [(0.0, 0.0, 1.0)] if not allow_svs else [
                (0.0, 0.0, 1.0),
                (0.25, 0.0, 1.0),
                (0.25, 20.0, 1.0),
                (0.25, 25.0, 1.25),
                (0.30, 28.0, 1.25),
                (0.20, 32.0, 1.25),
            ]
            for ep_dur in ep_durs:
                for (m_ovl, m_km, m_qm) in mgrid:
                    for thr_p in np.linspace(0.12, 0.28, 9):
                        thr_i = min(0.85, thr_p + 0.15)
                        r = evaluate_svs_policy(
                            df_va, pr_va, tor_val, spc23, val_hcov,
                            thr_persist=float(thr_p), thr_instant=float(thr_i), k_req=2,
                            w0=w0, w1=w1, back_km=bk, ep_dur_min=ep_dur, max_life_min=90.0,
                            dedup_km=15.0, merge_ovl=m_ovl, merge_km=m_km, merge_qlcs_mult=m_qm,
                            compute_km2hr=False
                        )
                        if r['n_episodes'] < 40 or r['med_union_km2'] > max_u_km2:
                            continue
                        row = dict(w0=w0, w1=w1, back=bk, k_req=2, ep_dur=ep_dur,
                                   thr_p=float(thr_p), thr_i=float(thr_i),
                                   merge_ovl=m_ovl, merge_km=m_km, merge_qlcs_mult=m_qm, **r)
                        if best is None or row['csi_ep_pt'] > best['csi_ep_pt']:
                            best = row
        print(f"  VAL BEST [{label:14s}]: csi={best['csi_ep_pt']:.4f} trk={best['csi_ep_trk']:.4f} pod={best['pod_pt']:.3f} "
              f"far={best['far_ep_pt']:.3f} eps={best['n_episodes']:3d} ovl={best['overlap_frac']*100:4.1f}% "
              f"cone={best['med_area_km2']:.0f} u_poly={best['med_union_km2']:.0f} | "
              f"(w={best['w0']}/{best['w1']}, thr={best['thr_p']:.2f}, dur={best['ep_dur']:.0f}, ovl={best['merge_ovl']}, km={best['merge_km']}, qm={best['merge_qlcs_mult']})", flush=True)
        return best

    pol_p3_svs   = tune_svs('P3+SVS_full',   p3_va, [(8.0, 13.5, 5.0)], allow_svs=True)
    pol_p3_cmp   = tune_svs('P3+SVS_cmp',    p3_va, [(5.0, 8.0, 4.0)],  allow_svs=True)
    pol_p4_nosvs = tune_svs('P4_noSVS_full', p4_va, [(8.0, 13.5, 5.0)], allow_svs=False)
    pol_p4_svs   = tune_svs('P4+SVS_full',   p4_va, [(8.0, 13.5, 5.0)], allow_svs=True)
    pol_p4_cmp   = tune_svs('P4+SVS_cmp',    p4_va, [(5.0, 8.0, 4.0)],  allow_svs=True)
    pol_pm_svs   = tune_svs('Meta+SVS_full', pm_va, [(8.0, 13.5, 5.0)], allow_svs=True)
    pol_pm_cmp   = tune_svs('Meta+SVS_cmp',  pm_va, [(5.0, 8.0, 4.0)],  allow_svs=True)

    # Also tune a strict tight-union policy (median union poly <= 1,200 km2 — close to NWS's 1,076 km2 median!)
    pol_p4_tight = tune_svs('P4+SVS_tight',  p4_va, [(5.0, 8.0, 4.0)],  allow_svs=True, max_u_km2=1200.0)

    # Tune P4 0-45m Bridge safely (max_u_km2=2600 for longer 45-min cones)
    p4_pre45_va = p4z['ens_y_pre45_blend_cal_val']
    p4_pre45_te = p4z['ens_y_pre45_blend_cal_test']
    best_p45 = None
    for thr_p in np.linspace(0.06, 0.22, 9):
        r = evaluate_svs_policy(df_va, p4_pre45_va, tor_val, spc23, val_hcov,
                                thr_persist=float(thr_p), thr_instant=float(min(0.8, thr_p+0.12)), k_req=2,
                                horizon_min=45, w0=5.5, w1=10.0, back_km=4.0, ep_dur_min=60.0,
                                dedup_km=15.0, merge_ovl=0.25, merge_km=20.0, compute_km2hr=False)
        if r['n_episodes'] < 30 or r['med_union_km2'] > 2600.0:
            continue
        if best_p45 is None or r['csi_ep_pt'] > best_p45['csi_ep_pt']:
            best_p45 = dict(w0=5.5, w1=10.0, back=4.0, k_req=2, ep_dur=60.0,
                            thr_p=float(thr_p), thr_i=float(min(0.8, thr_p+0.12)),
                            merge_ovl=0.25, merge_km=20.0, merge_qlcs_mult=1.0, **r)

    # ============================================================
    # B. ONE-SHOT LOCKED 2024-2025 BLIND TEST (ALL 2023-FROZEN!)
    # ============================================================
    print("\n=== B. LOCKED 2024-2025 BLIND TEST (2023-FROZEN!) ===", flush=True)

    def run_te(pr, pol, tid='fused_track_id', h=30, df_t=df_te):
        return evaluate_svs_policy(
            df_t, pr, tor_test, spc24, test_hcov, tid_col=tid,
            thr_persist=pol['thr_p'], thr_instant=pol['thr_i'], k_req=pol['k_req'],
            horizon_min=h, w0=pol['w0'], w1=pol['w1'], back_km=pol['back'],
            ep_dur_min=pol['ep_dur'], max_life_min=90.0, dedup_km=15.0,
            merge_ovl=pol.get('merge_ovl', 0.0), merge_km=pol.get('merge_km', 0.0),
            merge_qlcs_mult=pol.get('merge_qlcs_mult', 1.0),
            compute_km2hr=True, return_details=True
        )

    p2_res, p2_eps, p2_ht, p2_htrk, p2_ld = evaluate_svs_policy(
        p2_te, p2_prob, tor_test, spc24, test_hcov, tid_col='track_id',
        thr_persist=0.19, thr_instant=999.0, k_req=1, w0=5.0, w1=8.0, back_km=4.0,
        ep_dur_min=30.0, dedup_km=15.0, compute_km2hr=True, return_details=True
    )
    p3_base_res, p3_base_eps, p3_base_ht, p3_base_htrk, p3_base_ld = run_te(
        p3_te, dict(p3_pol, merge_ovl=0.0, merge_km=0.0, merge_qlcs_mult=1.0))
    p3_svs_res, p3_svs_eps, p3_svs_ht, p3_svs_htrk, p3_svs_ld = run_te(p3_te, pol_p3_svs)
    p3_cmp_res, p3_cmp_eps, p3_cmp_ht, p3_cmp_htrk, p3_cmp_ld = run_te(p3_te, pol_p3_cmp)
    p4_p3pol_res, p4_p3pol_eps, p4_p3pol_ht, p4_p3pol_htrk, p4_p3pol_ld = run_te(
        p4_te, dict(p3_pol, merge_ovl=0.0, merge_km=0.0, merge_qlcs_mult=1.0))
    p4_nosvs_res, p4_nosvs_eps, p4_nosvs_ht, p4_nosvs_htrk, p4_nosvs_ld = run_te(p4_te, pol_p4_nosvs)
    p4_svs_res, p4_svs_eps, p4_svs_ht, p4_svs_htrk, p4_svs_ld = run_te(p4_te, pol_p4_svs)
    p4_cmp_res, p4_cmp_eps, p4_cmp_ht, p4_cmp_htrk, p4_cmp_ld = run_te(p4_te, pol_p4_cmp)
    p4_tight_res, p4_tight_eps, p4_tight_ht, p4_tight_htrk, p4_tight_ld = run_te(p4_te, pol_p4_tight)
    pm_svs_res, pm_svs_eps, pm_svs_ht, pm_svs_htrk, pm_svs_ld = run_te(pm_te, pol_pm_svs)
    pm_cmp_res, pm_cmp_eps, pm_cmp_ht, pm_cmp_htrk, pm_cmp_ld = run_te(pm_te, pol_pm_cmp)
    p4_45_res, p4_45_eps, _, _, _ = run_te(p4_pre45_te, best_p45, h=45)

    rows_print = [
        ('P2_S0_baseline', p2_res),
        ('P3_S5f_frozen', p3_base_res),
        ('P3_SVS_full', p3_svs_res),
        ('P3_SVS_cmp', p3_cmp_res),
        ('P4_at_P3_policy', p4_p3pol_res),
        ('P4_noSVS_full', p4_nosvs_res),
        ('P4_SVS_full', p4_svs_res),
        ('P4_SVS_cmp', p4_cmp_res),
        ('P4_SVS_tight', p4_tight_res),
        ('Meta_SVS_full', pm_svs_res),
        ('Meta_SVS_cmp', pm_cmp_res),
        ('P4_pre45_SVS', p4_45_res),
    ]
    for nm, r in rows_print:
        print(f"  {nm:18s} | CSI={r['csi_ep_pt']:.4f} (trk {r['csi_ep_trk']:.4f}) | FAR={r['far_ep_pt']*100:5.1f}% (raw {r['far_raw_cone']*100:4.1f}%) | "
              f"POD={r['pod_pt']*100:5.1f}% (pre {r['pod_pre']*100:4.1f}%, EF2+ {r['pod_ef2']*100:5.1f}%) | "
              f"Ld={r['med_lead_pre_min']:4.1f}m | Cone={r['med_area_km2']:4.0f} U={r['med_union_km2']:4.0f} | "
              f"km2hr={r['km2_hr']:7,.0f} | Ep={r['n_episodes']:3d} ovl={r['overlap_frac']*100:4.1f}%", flush=True)

    # Headline P4 system chosen strictly by 2023 val CSI!
    # Compare P4_SVS_full vs P4_SVS_cmp vs P4_noSVS_full on 2023 val
    val_cands = [('P4_SVS_full', pol_p4_svs, p4_svs_res, p4_svs_eps, p4_svs_ht, p4_svs_ld),
                 ('P4_SVS_cmp',  pol_p4_cmp, p4_cmp_res, p4_cmp_eps, p4_cmp_ht, p4_cmp_ld),
                 ('P4_noSVS_full', pol_p4_nosvs, p4_nosvs_res, p4_nosvs_eps, p4_nosvs_ht, p4_nosvs_ld)]
    val_winner = max(val_cands, key=lambda x: x[1]['csi_ep_pt'])
    hw_name, hw_pol, hw_res, hw_eps, hw_ht, hw_ld = val_winner
    print(f"\n>>> 2023-VAL HEADLINE P4 WINNER: {hw_name} (VAL CSI={hw_pol['csi_ep_pt']:.4f} -> TEST CSI={hw_res['csi_ep_pt']:.4f}, FAR={hw_res['far_ep_pt']*100:.1f}%, POD={hw_res['pod_pt']*100:.1f}%, Ep={hw_res['n_episodes']})", flush=True)

    # ============================================================
    # C. PAIRED DAY-BLOCK BOOTSTRAP 95% CIs (B=1,000, ALL 5 METRICS!)
    # ============================================================
    print("\n=== C. PAIRED DAY-BLOCK BOOTSTRAP 95% CIs (B=1,000, 15 Test Days) ===", flush=True)
    km_p2 = compute_union_km2hr_by_day(p2_eps, test_hcov)
    km_p3b = compute_union_km2hr_by_day(p3_base_eps, test_hcov)
    km_p3c = compute_union_km2hr_by_day(p3_cmp_eps, test_hcov)
    km_p4p3 = compute_union_km2hr_by_day(p4_p3pol_eps, test_hcov)
    km_p4c = compute_union_km2hr_by_day(p4_cmp_eps, test_hcov)
    km_p4f = compute_union_km2hr_by_day(p4_svs_eps, test_hcov)
    km_p4t = compute_union_km2hr_by_day(p4_tight_eps, test_hcov)
    km_pmc = compute_union_km2hr_by_day(pm_cmp_eps, test_hcov)
    km_hw = compute_union_km2hr_by_day(hw_eps, test_hcov)

    comps = {
        f'{hw_name} - P3_S5f': full_5metric_bootstrap(all_test_days, tor_test_days, p3_base_ht, p3_base_eps, 'hit_pt', p3_base_ld, km_p3b, hw_ht, hw_eps, 'hit_pt', hw_ld, km_hw),
        'P4_P3pol - P3_S5f': full_5metric_bootstrap(all_test_days, tor_test_days, p3_base_ht, p3_base_eps, 'hit_pt', p3_base_ld, km_p3b, p4_p3pol_ht, p4_p3pol_eps, 'hit_pt', p4_p3pol_ld, km_p4p3),
        'P3_SVS_cmp - P3_S5f': full_5metric_bootstrap(all_test_days, tor_test_days, p3_base_ht, p3_base_eps, 'hit_pt', p3_base_ld, km_p3b, p3_cmp_ht, p3_cmp_eps, 'hit_pt', p3_cmp_ld, km_p3c),
        'P4_SVS_cmp - P3_SVS_cmp': full_5metric_bootstrap(all_test_days, tor_test_days, p3_cmp_ht, p3_cmp_eps, 'hit_pt', p3_cmp_ld, km_p3c, p4_cmp_ht, p4_cmp_eps, 'hit_pt', p4_cmp_ld, km_p4c),
        'P4_SVS_full - P3_S5f': full_5metric_bootstrap(all_test_days, tor_test_days, p3_base_ht, p3_base_eps, 'hit_pt', p3_base_ld, km_p3b, p4_svs_ht, p4_svs_eps, 'hit_pt', p4_svs_ld, km_p4f),
        'P4_SVS_tight - P3_S5f': full_5metric_bootstrap(all_test_days, tor_test_days, p3_base_ht, p3_base_eps, 'hit_pt', p3_base_ld, km_p3b, p4_tight_ht, p4_tight_eps, 'hit_pt', p4_tight_ld, km_p4t),
        'Meta_SVS_cmp - P3_S5f': full_5metric_bootstrap(all_test_days, tor_test_days, p3_base_ht, p3_base_eps, 'hit_pt', p3_base_ld, km_p3b, pm_cmp_ht, pm_cmp_eps, 'hit_pt', pm_cmp_ld, km_pmc),
        f'{hw_name} - P2_S0': full_5metric_bootstrap(all_test_days, tor_test_days, p2_ht, p2_eps, 'hit_pt', p2_ld, km_p2, hw_ht, hw_eps, 'hit_pt', hw_ld, km_hw),
        f'{hw_name} - NWS_Init': full_5metric_bootstrap(all_test_days, tor_test_days, nws_i_pt, nws_eps, 'i_hit_pt', nws_i_ld, nws_i_km, hw_ht, hw_eps, 'hit_pt', hw_ld, km_hw),
        f'{hw_name} - NWS_Union': full_5metric_bootstrap(all_test_days, tor_test_days, nws_u_pt, nws_eps, 'u_hit_pt', nws_u_ld, nws_u_km, hw_ht, hw_eps, 'hit_pt', hw_ld, km_hw),
        'P4_SVS_tight - NWS_Init': full_5metric_bootstrap(all_test_days, tor_test_days, nws_i_pt, nws_eps, 'i_hit_pt', nws_i_ld, nws_i_km, p4_tight_ht, p4_tight_eps, 'hit_pt', p4_tight_ld, km_p4t),
        'P4_SVS_tight - NWS_Union': full_5metric_bootstrap(all_test_days, tor_test_days, nws_u_pt, nws_eps, 'u_hit_pt', nws_u_ld, nws_u_km, p4_tight_ht, p4_tight_eps, 'hit_pt', p4_tight_ld, km_p4t),
    }
    for k, v in comps.items():
        print(f"  {k:24s} | dCSI={v['d_csi']['mean']:+.4f} [{v['d_csi']['ci95'][0]:+.4f},{v['d_csi']['ci95'][1]:+.4f}] P={v['d_csi']['p_fav']:.3f} | "
              f"dFAR={v['d_far']['mean']*100:+5.1f}pp [{v['d_far']['ci95'][0]*100:+5.1f},{v['d_far']['ci95'][1]*100:+5.1f}] P={v['d_far']['p_fav']:.3f} | "
              f"dPOD={v['d_pod']['mean']*100:+5.1f}pp | dLd={v['d_med_lead_pre_min']['mean']:+4.1f}m | dKm={v['d_union_km2hr']['mean']:+9,.0f}", flush=True)

    # ============================================================
    # D. NLCD 2021 URBAN BIAS AUDIT
    # ============================================================
    print("\n=== D. NLCD 2021 URBAN BIAS AUDIT ===", flush=True)
    nlcd_p = '/workspace/tornado-research/phase2/data/nlcd/nlcd_2021_imp.tif'
    bias = {}
    if os.path.exists(nlcd_p):
        with rasterio.open(nlcd_p) as src:
            trf = Transformer.from_crs('EPSG:4326', src.crs, always_xy=True)
            xs, ys = trf.transform(df_te['lon'].to_numpy(), df_te['lat'].to_numpy())
            imp = np.array([v[0] for v in src.sample(list(zip(xs, ys)))], dtype=np.float32)
            imp = np.where((imp >= 0) & (imp <= 100), imp, np.nan)
        ok = np.isfinite(imp)
        for lbl, pr, yt in [
            ('p4_y_any30_cal', p4_te, df_te['y_any30'].to_numpy()),
            ('p4_y_pre30_cal', p4z['ens_y_pre30_blend_cal_test'], df_te['y_pre30'].to_numpy()),
            ('p4_y_pre45_cal', p4_pre45_te, df_te['y_pre45'].to_numpy()),
            ('meta_y_any30', pm_te, df_te['y_any30'].to_numpy()),
        ]:
            rp = float(np.corrcoef(imp[ok], pr[ok])[0, 1])
            rh = float(spearmanr(imp[ok], pr[ok]).statistic)
            rr = float(np.corrcoef(imp[ok], yt[ok] - pr[ok])[0, 1])
            bias[lbl] = {'n': int(ok.sum()), 'pearson_r_pred': rp, 'spearman_rho': rh, 'pearson_r_resid': rr}
            print(f"  {lbl:18s}: r={rp:+.4f}, rho={rh:+.4f}, r_resid={rr:+.4f}")

    # ============================================================
    # E. PER-DAY BREAKDOWN & NON-TORNADIC DAYS
    # ============================================================
    print("\n=== E. PER-DAY BREAKDOWN ===", flush=True)
    non_tor_days = ['2024-01-12', '2024-05-17', '2025-05-16', '2025-05-17']
    per_day = []
    for d in all_test_days:
        nt = int((tor_test_days == d).sum())
        def cnt(eps, k='hit_pt'):
            sub = [e for e in eps if e['day'] == d]
            return len(sub), int(sum(e[k] for e in sub))
        nw = cnt(nws_eps, 'u_hit_pt'); p3b = cnt(p3_base_eps); p3c = cnt(p3_cmp_eps)
        p4c = cnt(p4_cmp_eps); p4t = cnt(p4_tight_eps)
        row = {'day': d, 'is_non_tor': d in non_tor_days, 'n_tor': nt,
               'nws_eps': nw[0], 'nws_ver': nw[1], 'p3_eps': p3b[0], 'p3_ver': p3b[1],
               'p3_cmp_eps': p3c[0], 'p3_cmp_ver': p3c[1],
               'p4_cmp_eps': p4c[0], 'p4_cmp_ver': p4c[1],
               'p4_tight_eps': p4t[0], 'p4_tight_ver': p4t[1]}
        per_day.append(row)
        print(f"  {d} {'[NT]' if row['is_non_tor'] else '    '} tor={nt:2d} | NWS={nw[0]:2d}({nw[1]:2d}) | P3={p3b[0]:3d}({p3b[1]:2d}) | P3s={p3c[0]:3d}({p3c[1]:2d}) | P4s={p4c[0]:3d}({p4c[1]:2d}) | P4t={p4t[0]:3d}({p4t[1]:2d})")

    nws_ref = {
        'union': {'n_episodes': len(nws_eps), 'pod_pt': float(nws_u_pt.mean()), 'pod_trk': float(nws_u_trk.mean()),
                  'far_ep_pt': float(1.0 - np.mean([e['u_hit_pt'] for e in nws_eps])),
                  'csi_ep_pt': p3_res_json['nws_reference']['union']['csi_ep_pt'],
                  'med_area_km2': 1076.0, 'km2_hr': float(sum(nws_u_km.values())),
                  'med_lead_pre_min': float(np.median(nws_u_ld[np.isfinite(nws_u_ld)]))},
        'init': {'n_episodes': len(nws_eps), 'pod_pt': float(nws_i_pt.mean()),
                 'far_ep_pt': float(1.0 - np.mean([e['i_hit_pt'] for e in nws_eps])),
                 'csi_ep_pt': p3_res_json['nws_reference']['init_poly']['csi_ep_pt'],
                 'med_area_km2': 1076.0, 'km2_hr': float(sum(nws_i_km.values())),
                 'med_lead_pre_min': float(np.median(nws_i_ld[np.isfinite(nws_i_ld)]))},
    }

    out = {
        'headline_winner_name': hw_name,
        'val_policies_frozen': {
            'P3_svs_full': pol_p3_svs, 'P3_svs_cmp': pol_p3_cmp,
            'P4_noSVS_full': pol_p4_nosvs, 'P4_svs_full': pol_p4_svs,
            'P4_svs_cmp': pol_p4_cmp, 'P4_svs_tight': pol_p4_tight,
            'Meta_svs_full': pol_pm_svs, 'Meta_svs_cmp': pol_pm_cmp,
            'P4_pre45_svs': best_p45,
        },
        'headline_test_2023frozen': {
            'P2_S0_baseline': p2_res,
            'P3_S5f_frozen': p3_base_res,
            'P3_SVS_full': p3_svs_res,
            'P3_SVS_cmp': p3_cmp_res,
            'P4_at_P3_policy': p4_p3pol_res,
            'P4_noSVS_full': p4_nosvs_res,
            'P4_SVS_full': p4_svs_res,
            'P4_SVS_cmp': p4_cmp_res,
            'P4_SVS_tight': p4_tight_res,
            'Meta_SVS_full': pm_svs_res,
            'Meta_SVS_cmp': pm_cmp_res,
            'P4_pre45_SVS': p4_45_res,
        },
        'nws_reference': nws_ref,
        'bootstrap_95ci_5metric': comps,
        'nlcd_bias_audit': bias,
        'per_day': per_day,
        'non_tornadic_days': {
            'nws_eps': int(sum(r['nws_eps'] for r in per_day if r['is_non_tor'])),
            'p3_eps': int(sum(r['p3_eps'] for r in per_day if r['is_non_tor'])),
            'p3_cmp_eps': int(sum(r['p3_cmp_eps'] for r in per_day if r['is_non_tor'])),
            'p4_cmp_eps': int(sum(r['p4_cmp_eps'] for r in per_day if r['is_non_tor'])),
            'p4_tight_eps': int(sum(r['p4_tight_eps'] for r in per_day if r['is_non_tor'])),
        },
        'ef2_summary': {
            'n_ef2': int((tor_test['mag'].to_numpy() >= 2).sum()),
            'p4_cmp_ef2_hit': int(p4_cmp_ht[tor_test['mag'].to_numpy() >= 2].sum()),
            'p4_tight_ef2_hit': int(p4_tight_ht[tor_test['mag'].to_numpy() >= 2].sum()),
            'p3_cmp_ef2_hit': int(p3_cmp_ht[tor_test['mag'].to_numpy() >= 2].sum()),
        },
        'runtime_s': float(time.time() - t0),
    }
    with open(P4_CACHE / 'step3_results.json', 'w') as fout:
        json.dump(out, fout, indent=2)
    print(f"\nSaved step3_results.json in {time.time()-t0:.1f}s!", flush=True)


if __name__ == '__main__':
    main()
