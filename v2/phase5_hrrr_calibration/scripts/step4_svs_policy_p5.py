"""
TorCast v2 Phase 5 — Step 4:
  - Refined 2023-Frozen SVS Dynamic Episode Merging & Area-Disciplined Warning Policy
  - Reuses exact verified NWS & Phase 3/4 evaluation harness (90-min NWS lifetime cap,
    205 blind-test tornadoes, 30 EF2+, 15 test days, 4 non-tornadic days).
  - Strictly causal entry + continuation hysteresis (thr_entry >= thr_cont)
  - Optional joint y_any30 + y_pre45 smooth-calibrated probability blend (tuned strictly on 2023 val)
  - Evaluates BOTH Area-Disciplined Headline Policy AND Compact/NWS-Area-Matched Policy (med_union <= 1,200 km2)
  - 1,000-resample paired day-block bootstrap 95% CIs across CSI, FAR, POD, EF2+ POD, Med Pre-TD Lead, Union km2-hr
  - Post-hoc NLCD 2021 urban imperviousness bias audit + 4 non-tornadic test days audit
  - Saves lightweight case-day geometry pickle for Step 5 plotting (2025-03-15 & 2025-04-03).
"""
import json, math, os, pickle, sys, time, warnings
from pathlib import Path
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.ops import unary_union
from scipy.stats import spearmanr
from scipy.special import logit, expit
from pyproj import Transformer
import rasterio

sys.path.insert(0, '/workspace/tornado-research/torcast_v2_phase3/scripts')
import step4_policy_eval_bootstrap as s4
sys.path.insert(0, '/workspace/tornado-research/torcast_v2_phase4/scripts')
import step3_svs_policy_eval_and_bootstrap as p4s3

P2_CACHE = Path('/workspace/tornado-research/torcast_v2_phase2/cache')
P3_CACHE = Path('/workspace/tornado-research/torcast_v2_phase3/cache')
P3_DIR = Path('/workspace/tornado-research/torcast_v2_phase3')
P4_CACHE = Path('/workspace/tornado-research/torcast_v2_phase4/cache')
P4_DIR = Path('/workspace/tornado-research/torcast_v2_phase4')
P5_DIR = Path('/workspace/tornado-research/torcast_v2_phase5')
P5_CACHE = P5_DIR / 'cache'


def apply_hysteresis_mask(df_sub, probs, tid_col='fused_track_id',
                          thr_entry=0.18, thr_cont=0.14, thr_instant=0.32,
                          k_req=2, max_hyst_gap_s=660.0, nms_km=0.0, bin_col='bin_id'):
    """
    Strictly causal entry + continuation hysteresis trigger mask:
      - If thr_cont >= thr_entry (or k_req <= 1 and thr_cont == thr_entry), identical to P3/P4 apply_policy_mask.
      - Entry trigger (when track is NOT currently active):
          fires if p >= thr_instant OR >= k_req scans within max_hyst_gap_s have p >= thr_entry.
      - Continuation trigger (when track IS active, i.e., within max_hyst_gap_s of previous fire):
          stays ON as long as p >= thr_cont (prevents pulsing mesocyclone from splitting one tornado into 2 episodes!).
    """
    t_lo = min(thr_entry, thr_cont)
    cand = (probs >= t_lo)
    if not cand.any():
        return np.zeros(len(df_sub), dtype=bool)

    if thr_cont >= thr_entry:
        return s4.apply_policy_mask(df_sub, probs, tid_col, thr_entry, thr_instant, k_req,
                                    max_hyst_gap_s=max_hyst_gap_s, nms_km=nms_km, bin_col=bin_col)

    c_idx = np.where(cand)[0]
    tids = df_sub[tid_col].to_numpy()[c_idx]
    tss = df_sub['ts_utc_s'].to_numpy()[c_idx]
    ps = probs[c_idx]

    ord_i = np.lexsort((tss, tids))
    c_s = c_idx[ord_i]
    tid_s = tids[ord_i]
    ts_s = tss[ord_i]
    p_s = ps[ord_i]

    fire_s = np.zeros(len(c_s), dtype=bool)
    prev_tid = None
    last_fire_ts = -1e18
    last_entry_ts = -1e18
    entry_streak = 0

    for i in range(len(c_s)):
        tid = tid_s[i]
        ts = ts_s[i]
        p = p_s[i]
        if tid != prev_tid:
            prev_tid = tid
            last_fire_ts = -1e18
            last_entry_ts = -1e18
            entry_streak = 0

        is_active = (ts - last_fire_ts) <= max_hyst_gap_s
        if p >= thr_entry:
            if (ts - last_entry_ts) <= max_hyst_gap_s:
                entry_streak += 1
            else:
                entry_streak = 1
            last_entry_ts = ts
        else:
            if (ts - last_entry_ts) > max_hyst_gap_s:
                entry_streak = 0

        if is_active:
            if p >= thr_cont:
                fire_s[i] = True
                last_fire_ts = ts
        else:
            if p >= thr_instant or (p >= thr_entry and entry_streak >= k_req):
                fire_s[i] = True
                last_fire_ts = ts

    fire = np.zeros(len(df_sub), dtype=bool)
    fire[c_s[fire_s]] = True

    if nms_km > 0.0 and fire.any():
        f_idx = np.where(fire)[0]
        bins = df_sub[bin_col].to_numpy()[f_idx] if bin_col in df_sub.columns else np.floor(df_sub['ts_utc_s'].to_numpy()[f_idx] / 210.0).astype(np.int64)
        lats = df_sub['lat'].to_numpy()[f_idx]
        lons = df_sub['lon'].to_numpy()[f_idx]
        pf = probs[f_idx]
        nms2 = nms_km * nms_km
        keep_mask = np.ones(len(f_idx), dtype=bool)
        ord_b = np.argsort(bins, kind='mergesort')
        bs = bins[ord_b]
        ub, sp = np.unique(bs, return_index=True)
        en = np.append(sp[1:], len(ord_b))
        for s, e in zip(sp, en):
            if e - s <= 1:
                continue
            loc = ord_b[s:e]
            loc = loc[np.argsort(-pf[loc])]
            kept_xy = []
            for li in loc:
                la, lo = lats[li], lons[li]
                c_lon = 111.320 * math.cos(math.radians(la))
                suppress = False
                for kla, klo in kept_xy:
                    dx = (lo - klo) * c_lon
                    dy = (la - kla) * 111.132
                    if dx * dx + dy * dy <= nms2:
                        suppress = True
                        break
                if suppress:
                    keep_mask[li] = False
                else:
                    kept_xy.append((la, lo))
        new_fire = np.zeros(len(df_sub), dtype=bool)
        new_fire[f_idx[keep_mask]] = True
        fire = new_fire
    return fire


def evaluate_svs_hyst(df_sub, probs, tor_target_gdf, spc_all_gdf, hour_cov_union,
                      tid_col='fused_track_id', thr_entry=0.18, thr_cont=0.14, thr_instant=0.32,
                      k_req=2, nms_km=0.0, horizon_min=30, w0=8.0, w1=13.5, back_km=5.0,
                      ep_dur_min=30.0, max_life_min=90.0, ep_gap_min=15.0,
                      dedup_km=15.0, merge_ovl=0.0, merge_km=0.0, merge_qlcs_mult=1.0,
                      compute_km2hr=True, return_details=False):
    """Exact Phase 4 evaluate_svs_policy logic with entry+continuation hysteresis trigger."""
    fire = apply_hysteresis_mask(df_sub, probs, tid_col, thr_entry, thr_cont, thr_instant,
                                 k_req=k_req, max_hyst_gap_s=660.0, nms_km=nms_km)
    iss = df_sub[fire].copy().sort_values([tid_col, 'ts_utc_s'])
    if len(iss) == 0:
        res = {'n_cones': 0, 'n_episodes': 0, 'n_ep_verified_pt': 0, 'n_ep_verified_trk': 0,
               'n_tor_hit_pt': 0, 'n_tor_hit_pre': 0, 'n_tor_hit_trk': 0,
               'pod_pt': 0.0, 'pod_pre': 0.0, 'pod_trk': 0.0, 'pod_ef1': 0.0, 'pod_ef2': 0.0, 'pod_ef2_trk': 0.0,
               'far_ep_pt': 0.0, 'far_ep_trk': 0.0, 'far_raw_cone': 0.0,
               'csi_ep_pt': 0.0, 'csi_ep_pre': 0.0, 'csi_ep_trk': 0.0,
               'km2_hr': 0.0, 'ep_init_km2_hr': 0.0, 'med_area_km2': 0.0, 'med_union_km2': 0.0,
               'overlap_frac': 0.0, 'med_lead_pre_min': 0.0, 'mean_lead_pre_min': 0.0,
               'med_lead_warned_min': 0.0, 'mean_lead_all_min': 0.0}
        return (res, [], np.zeros(len(tor_target_gdf), dtype=bool), np.zeros(len(tor_target_gdf), dtype=bool), np.full(len(tor_target_gdf), np.nan)) if return_details else res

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

    ovl_count = 0
    if len(kept_eps) > 1:
        for i, ei in enumerate(kept_eps):
            pi = ei['union_poly']
            ti0, ti1 = ei['t_iss'], ei['t_exp']
            if any((i != j and ej['t_iss'] <= ti1 and ej['t_exp'] >= ti0 and pi.intersects(ej['union_poly']))
                   for j, ej in enumerate(kept_eps)):
                ovl_count += 1
    overlap_frac = float(ovl_count / len(kept_eps)) if kept_eps else 0.0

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


def full_6metric_bootstrap(days_all, tor_days, tor_mag, th_a, ep_a, key_a, ld_a, km_a,
                           th_b, ep_b, key_b, ld_b, km_b, B=1000, seed=42):
    rng = np.random.default_rng(seed)
    uniq = np.array(sorted(days_all))
    t_idx = {d: np.where(tor_days == d)[0] for d in uniq}
    ef2_mask = (tor_mag >= 2)
    t2_idx = {d: np.where((tor_days == d) & ef2_mask)[0] for d in uniq}
    ea = {d: [int(e[key_a]) for e in ep_a if e['day'] == d] for d in uniq}
    eb = {d: [int(e[key_b]) for e in ep_b if e['day'] == d] for d in uniq}

    def calc(sd, th, em, ld, km):
        nt = sum(len(t_idx[d]) for d in sd)
        nh = sum(int(th[t_idx[d]].sum()) for d in sd)
        nt2 = sum(len(t2_idx[d]) for d in sd)
        nh2 = sum(int(th[t2_idx[d]].sum()) for d in sd)
        ne = sum(len(em[d]) for d in sd)
        nv = sum(sum(em[d]) for d in sd)
        pod = nh / nt if nt > 0 else 0.0
        pod2 = nh2 / nt2 if nt2 > 0 else np.nan
        far = 1.0 - nv / ne if ne > 0 else 1.0
        csi = 1.0 / (1.0 / max(pod, 1e-9) + 1.0 / max(1.0 - far, 1e-9) - 1.0) if (pod > 0 and far < 1) else 0.0
        all_ld = np.concatenate([ld[t_idx[d]] for d in sd]) if nt > 0 else np.array([])
        all_ld = all_ld[np.isfinite(all_ld)]
        med_ld = float(np.median(all_ld)) if len(all_ld) else 0.0
        tot_km = float(sum(km.get(d, 0.0) for d in sd))
        return csi, far, pod, pod2, med_ld, tot_km

    d_csi, d_far, d_pod, d_ef2, d_ld, d_km = [], [], [], [], [], []
    for _ in range(B):
        sd = rng.choice(uniq, size=len(uniq), replace=True)
        a = calc(sd, th_a, ea, ld_a, km_a)
        b = calc(sd, th_b, eb, ld_b, km_b)
        d_csi.append(b[0] - a[0]); d_far.append(b[1] - a[1]); d_pod.append(b[2] - a[2])
        if np.isfinite(a[3]) and np.isfinite(b[3]):
            d_ef2.append(b[3] - a[3])
        d_ld.append(b[4] - a[4]); d_km.append(b[5] - a[5])

    def summ(arr, neg_good=False):
        a = np.array(arr)
        return {'mean': float(a.mean()), 'ci95': [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))],
                'p_fav': float((a < 0).mean() if neg_good else (a > 0).mean())}

    return {
        'd_csi': summ(d_csi, False), 'd_far': summ(d_far, True), 'd_pod': summ(d_pod, False),
        'd_ef2_pod': summ(d_ef2, False), 'd_med_lead_pre_min': summ(d_ld, False),
        'd_union_km2hr': summ(d_km, True),
    }


def blend_probs(p_a, p_b, w_b, mode='logit'):
    if w_b <= 0.0:
        return p_a.copy()
    if mode == 'linear':
        return (1.0 - w_b) * p_a + w_b * p_b
    za = logit(np.clip(p_a, 1e-5, 1.0 - 1e-5))
    zb = logit(np.clip(p_b, 1e-5, 1.0 - 1e-5))
    return expit((1.0 - w_b) * za + w_b * zb)


def main():
    t0 = time.time()
    print("=== TorCast v2 Phase 5 — Step 4: 2023-Frozen SVS + Hysteresis Policy & Bootstrap ===", flush=True)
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
    print(f"Loaded tor_val={len(tor_val)}, tor_test={len(tor_test)} (EF2+={(tor_test['mag']>=2).sum()})", flush=True)

    # Load fused storm objects (keep only needed columns to save RAM)
    keep_cols = ['fused_track_id', 'day', 'split', 'ts_utc_s', 'lat', 'lon', 'ux', 'uy',
                 'L_30', 'L_45', 'bin_id', 'sm_qlcs_lin', 'y_any30', 'y_pre30', 'y_pre45']
    df = pd.read_parquet(P5_CACHE / 'fused_storms_p5.parquet', columns=keep_cols)
    df_va = df[df['split'] == 'val'].copy().reset_index(drop=True)
    df_te = df[df['split'] == 'test'].copy().reset_index(drop=True)
    del df
    print(f"df_va={len(df_va)}, df_te={len(df_te)}, test_days={df_te['day'].nunique()}", flush=True)

    p3z = np.load(P3_CACHE / 'preds_p3.npz')
    p4z = np.load(P4_CACHE / 'preds_p4.npz')
    p5z = np.load(P5_CACHE / 'preds_p5.npz')
    s3b = json.load(open(P5_CACHE / 'step3b_ensemble.json'))

    print("p5z keys:", p5z.files, flush=True)
    p3_va, p3_te = p3z['ens_y_any30_blend_cal_val'], p3z['ens_y_any30_blend_cal_test']
    p4_va, p4_te = p4z['ens_y_any30_blend_cal_val'], p4z['ens_y_any30_blend_cal_test']
    p5_va, p5_te = p5z['p5_y_any30_cal_val'], p5z['p5_y_any30_cal_test']
    p5_pl_va, p5_pl_te = p5z['p5_y_any30_platt_val'], p5z['p5_y_any30_platt_test']
    p5_iso_va, p5_iso_te = p5z['p5_y_any30_iso_val'], p5z['p5_y_any30_iso_test']
    p5_gb_va, p5_gb_te = p5z['p5_y_any30_gbdt_platt_val'], p5z['p5_y_any30_gbdt_platt_test']
    p5_45_va, p5_45_te = p5z['p5_y_pre45_platt_val'], p5z['p5_y_pre45_platt_test']
    p5_45_cal_va, p5_45_cal_te = p5z['p5_y_pre45_cal_val'], p5z['p5_y_pre45_cal_test']
    p5_30_va, p5_30_te = p5z['p5_y_pre30_cal_val'], p5z['p5_y_pre30_cal_test']

    # NWS exact reference
    nws_eps, nws_u_pt, nws_u_trk, nws_i_pt = s4.compute_nws_per_day(man, spc24, tor_test, test_hcov)
    nws_u_km = p4s3.compute_union_km2hr_by_day(nws_eps, test_hcov, 'union_poly')
    nws_i_km = p4s3.compute_union_km2hr_by_day(nws_eps, test_hcov, 'init_poly')
    nws_u_ld = p4s3.get_nws_leads(nws_eps, tor_test, 'union_poly')
    nws_i_ld = p4s3.get_nws_leads(nws_eps, tor_test, 'init_poly')
    all_test_days = sorted(df_te['day'].unique().tolist())
    tor_test_days = tor_test['day_utc'].to_numpy()
    tor_test_mag = tor_test['mag'].to_numpy()

    # Exact Phase 3 & Phase 4 frozen policies
    p3_res_json = json.load(open(P3_DIR / 'results.json'))
    p3_pol = p3_res_json['val_policies_frozen']['full']
    p4_res_json = json.load(open(P4_CACHE / 'step3_results.json'))
    p3_svs_cmp_pol = p4_res_json['val_policies_frozen']['P3_svs_cmp']
    p4_svs_cmp_pol = p4_res_json['val_policies_frozen']['P4_svs_cmp']
    p4_svs_tight_pol = p4_res_json['val_policies_frozen']['P4_svs_tight']

    # Verify EXACT Phase 3 reproduction on 2023 val
    repro = evaluate_svs_hyst(
        df_va, p3_va, tor_val, spc23, val_hcov,
        thr_entry=p3_pol['thr_p'], thr_cont=p3_pol['thr_p'], thr_instant=p3_pol['thr_i'], k_req=p3_pol['k_req'],
        w0=p3_pol['w0'], w1=p3_pol['w1'], back_km=p3_pol['back'], ep_dur_min=p3_pol['ep_dur'],
        dedup_km=15.0, merge_ovl=0.0, merge_km=0.0, compute_km2hr=False
    )
    print(f"EXACT P3 VAL REPRO: CSI={repro['csi_ep_pt']:.4f} (exp 0.4509), eps={repro['n_episodes']} (exp 249), ovl={repro['overlap_frac']*100:.1f}%", flush=True)

    # Check Phase 2 baseline on test
    p2_preds = pd.read_parquet(P2_CACHE / 'test_preds_p2.parquet').reset_index(drop=True)
    p2_raw = pd.read_parquet(P2_CACHE / 'tracked_couplets_p2.parquet')
    p2_te = p2_raw[(p2_raw['in_domain']) & (p2_raw['split'] == 'test')].reset_index(drop=True)
    p2_prob = p2_preds['p_y_any30_m6_iso'].to_numpy()
    del p2_raw

    # ============================================================
    # A. STRICT 2023-VAL TUNING (ZERO TEST-SET PEEKING!)
    # ============================================================
    print("\n=== A. STRICT 2023-VAL POLICY & BLEND TUNING ===", flush=True)

    def tune_hyst_svs(label, pr_va, w_choices, thr_pairs, merge_grid, ep_durs=(30.0, 60.0, 90.0),
                      k_reqs=(2,), max_u_km2=1800.0, min_pod_val=0.45):
        best = None
        for (w0, w1, bk) in w_choices:
            for (te_v, tc_v, ti_v) in thr_pairs:
                for kr in k_reqs:
                    for epd in ep_durs:
                        for (movl, mkm, mq) in merge_grid:
                            r = evaluate_svs_hyst(
                                df_va, pr_va, tor_val, spc23, val_hcov,
                                thr_entry=te_v, thr_cont=tc_v, thr_instant=ti_v, k_req=kr,
                                w0=w0, w1=w1, back_km=bk, ep_dur_min=epd, max_life_min=90.0,
                                dedup_km=15.0, merge_ovl=movl, merge_km=mkm, merge_qlcs_mult=mq,
                                compute_km2hr=False
                            )
                            if r['med_union_km2'] > max_u_km2 or r['pod_pt'] < min_pod_val or r['n_episodes'] < 30:
                                continue
                            sc = r['csi_ep_pt']
                            if best is None or sc > best['csi_ep_pt']:
                                best = {
                                    'label': label, 'w0': w0, 'w1': w1, 'back': bk,
                                    'thr_e': te_v, 'thr_c': tc_v, 'thr_i': ti_v, 'k_req': kr,
                                    'ep_dur': epd, 'merge_ovl': movl, 'merge_km': mkm, 'merge_qlcs_mult': mq,
                                    'csi_ep_pt': r['csi_ep_pt'], 'csi_ep_trk': r['csi_ep_trk'],
                                    'far_ep_pt': r['far_ep_pt'], 'pod_pt': r['pod_pt'],
                                    'pod_pre': r['pod_pre'], 'pod_ef2': r['pod_ef2'],
                                    'med_area_km2': r['med_area_km2'], 'med_union_km2': r['med_union_km2'],
                                    'n_episodes': r['n_episodes'], 'overlap_frac': r['overlap_frac'],
                                    'med_lead_pre_min': r['med_lead_pre_min'],
                                }
        if best is None:
            print(f"  [{label}] NO CONFIG MET CONSTRAINTS!", flush=True)
        else:
            print(f"  [{label:22s}] VAL CSI={best['csi_ep_pt']:.4f} (trk {best['csi_ep_trk']:.4f}) | "
                  f"FAR={best['far_ep_pt']*100:4.1f}% POD={best['pod_pt']*100:4.1f}% EF2={best['pod_ef2']*100:4.1f}% | "
                  f"e={best['thr_e']:.2f}/c={best['thr_c']:.2f}/i={best['thr_i']:.2f} k={best['k_req']} "
                  f"({best['w0']}/{best['w1']}) dur={best['ep_dur']:.0f} m=({best['merge_ovl']:.2f},{best['merge_km']:.0f},{best['merge_qlcs_mult']:.2f}) | "
                  f"Cone={best['med_area_km2']:.0f} U={best['med_union_km2']:.0f} Ep={best['n_episodes']}", flush=True)
        return best

    # Step A1: Compare smooth probability sources strictly on 2023 val using fixed quick SVS_cmp screen
    print("--- A1. Screen Probability Sources on 2023 Val (fixed compact cone 5/8, SVS merge) ---", flush=True)
    prob_cands = {
        'p5_cal': (p5_va, p5_te),
        'p5_platt': (p5_pl_va, p5_pl_te),
        'p5_gbdt_platt': (p5_gb_va, p5_gb_te),
        'p5_jnt15_lin': (blend_probs(p5_va, p5_45_va, 0.15, 'linear'), blend_probs(p5_te, p5_45_te, 0.15, 'linear')),
        'p5_jnt25_lin': (blend_probs(p5_va, p5_45_va, 0.25, 'linear'), blend_probs(p5_te, p5_45_te, 0.25, 'linear')),
        'p5_jnt20_lgt': (blend_probs(p5_va, p5_45_va, 0.20, 'logit'), blend_probs(p5_te, p5_45_te, 0.20, 'logit')),
        'p5_jnt30_lgt': (blend_probs(p5_va, p5_45_va, 0.30, 'logit'), blend_probs(p5_te, p5_45_te, 0.30, 'logit')),
        'p5_pre30_20_lgt': (blend_probs(p5_va, p5_30_va, 0.20, 'logit'), blend_probs(p5_te, p5_30_te, 0.20, 'logit')),
        'meta_p5_p3': (0.5 * p5_va + 0.5 * p3_va, 0.5 * p5_te + 0.5 * p3_te),
    }

    screen_thr = [(te_v, te_v, ti_v) for te_v in [0.16, 0.20, 0.24, 0.28, 0.32, 0.36] for ti_v in [0.40, 0.55, 0.70]]
    screen_merge = [(0.25, 25.0, 1.25), (0.20, 32.0, 1.25)]
    prob_screen = {}
    for nm, (pva, _) in prob_cands.items():
        b = tune_hyst_svs(f"scr_{nm}", pva, [(5.0, 8.0, 4.0)], screen_thr, screen_merge,
                          ep_durs=(60.0, 90.0), k_reqs=(2,), max_u_km2=1900.0, min_pod_val=0.45)
        prob_screen[nm] = b

    # Pick best pure-P5 y_any30 smooth source AND best P5 joint source strictly by 2023 val CSI!
    pure_p5_names = ['p5_cal', 'p5_platt', 'p5_gbdt_platt']
    best_pure_name = max(pure_p5_names, key=lambda n: prob_screen[n]['csi_ep_pt'] if prob_screen[n] else -1.0)
    jnt_names = ['p5_jnt15_lin', 'p5_jnt25_lin', 'p5_jnt20_lgt', 'p5_jnt30_lgt', 'p5_pre30_20_lgt']
    best_jnt_name = max(jnt_names, key=lambda n: prob_screen[n]['csi_ep_pt'] if prob_screen[n] else -1.0)
    print(f">>> 2023-VAL BEST PURE P5 PROB: {best_pure_name} (CSI={prob_screen[best_pure_name]['csi_ep_pt']:.4f})", flush=True)
    print(f">>> 2023-VAL BEST JOINT P5 PROB: {best_jnt_name} (CSI={prob_screen[best_jnt_name]['csi_ep_pt']:.4f})", flush=True)

    p_pure_va, p_pure_te = prob_cands[best_pure_name]
    p_jnt_va, p_jnt_te = prob_cands[best_jnt_name]
    p_meta_va, p_meta_te = prob_cands['meta_p5_p3']

    # Step A2: Full fine-grained 2023-val tuning grids
    print("\n--- A2. Fine-Grained 2023-Val Policy Search (Entry+Cont Hysteresis + SVS Merge) ---", flush=True)
    merge_svs = [
        (0.0, 0.0, 1.0),
        (0.25, 20.0, 1.0),
        (0.25, 25.0, 1.25),
        (0.25, 30.0, 1.25),
        (0.20, 32.0, 1.25),
        (0.20, 35.0, 1.30),
    ]
    merge_compact = [
        (0.0, 0.0, 1.0),
        (0.30, 18.0, 1.0),
        (0.25, 22.0, 1.15),
        (0.25, 28.0, 1.25),
        (0.20, 32.0, 1.25),
    ]

    # Hysteresis pairs: (thr_entry, thr_cont, thr_instant)
    hyst_thr = []
    for te_v in [0.16, 0.20, 0.24, 0.28, 0.32, 0.36]:
        for dc in [0.0, 0.05, 0.10]:
            tc_v = round(max(0.08, te_v - dc), 3)
            for ti_v in [0.36, 0.50, 0.66]:
                if ti_v > te_v:
                    hyst_thr.append((te_v, tc_v, ti_v))

    sym_thr = [(te_v, te_v, ti_v) for te_v in [0.16, 0.20, 0.24, 0.28, 0.32] for ti_v in [0.36, 0.48, 0.64]]

    # 1. P5 Pure no-SVS hysteresis (isolating hysteresis!)
    pol_p5_nosvs = tune_hyst_svs('P5_noSVS_hyst', p_pure_va, [(8.0, 13.5, 5.0), (5.0, 8.0, 4.0)],
                                 hyst_thr, [(0.0, 0.0, 1.0)], ep_durs=(30.0, 60.0), k_reqs=(2,), max_u_km2=1800.0)

    # 2. P5 Pure SVS Full (symmetric hysteresis, max_u<=1800, matches P4_SVS_full rule)
    pol_p5_full = tune_hyst_svs('P5_SVS_full', p_pure_va, [(8.0, 13.5, 5.0), (6.5, 10.5, 4.5)],
                                sym_thr, merge_svs, ep_durs=(30.0, 60.0, 90.0), k_reqs=(2,), max_u_km2=1800.0)

    # 3. P5 Pure SVS Compact (5/8km cone, max_u<=1800, matches P3/P4_SVS_cmp rule)
    pol_p5_cmp = tune_hyst_svs('P5_SVS_cmp', p_pure_va, [(5.0, 8.0, 4.0)],
                               hyst_thr, merge_svs, ep_durs=(30.0, 60.0, 90.0), k_reqs=(2,), max_u_km2=1800.0)

    # 4. P5 Joint (y_any30 + y_pre45/30) SVS Hysteresis (max_u<=1800)
    pol_p5_jnt = tune_hyst_svs('P5_SVS_joint', p_jnt_va, [(5.0, 8.0, 4.0), (6.5, 10.5, 4.5)],
                               hyst_thr, merge_svs, ep_durs=(30.0, 60.0, 90.0), k_reqs=(2,), max_u_km2=1800.0)

    # 5. P5 Area-Disciplined (allows up to 2,100 km2 med union on val if val CSI jumps, still < NWS 723k km2-hr)
    pol_p5_area = tune_hyst_svs('P5_SVS_hyst_u2100', p_jnt_va if prob_screen[best_jnt_name]['csi_ep_pt'] >= prob_screen[best_pure_name]['csi_ep_pt'] else p_pure_va,
                                [(5.0, 8.0, 4.0), (6.5, 10.5, 4.5)],
                                hyst_thr, merge_svs, ep_durs=(60.0, 90.0), k_reqs=(2,), max_u_km2=2100.0)

    # 6. P5 Compact / NWS-Area-Matched (strictly med_union_km2 <= 1,200 km2 on 2023 val!)
    pol_p5_nws_cmp = tune_hyst_svs('P5_Compact_NWS1200', p_pure_va, [(4.0, 6.5, 3.5), (5.0, 8.0, 4.0)],
                                   hyst_thr, merge_compact, ep_durs=(30.0, 45.0, 60.0), k_reqs=(2,),
                                   max_u_km2=1200.0, min_pod_val=0.35)

    # 7. Meta (0.5*P5 + 0.5*P3) SVS Compact
    pol_meta = tune_hyst_svs('Meta_P5P3_SVS', p_meta_va, [(5.0, 8.0, 4.0)],
                             hyst_thr, merge_svs, ep_durs=(30.0, 60.0, 90.0), k_reqs=(2,), max_u_km2=1800.0)

    # Pick HEADLINE Phase 5 winner strictly on 2023 val CSI among area-disciplined policies (<= 1,800 km2)!
    # (And we ALSO report P5_SVS_hyst_u2100 and P5_Compact_NWS1200 separately!)
    val_headline_cands = [
        ('P5_SVS_full', pol_p5_full, p_pure_te, best_pure_name),
        ('P5_SVS_cmp', pol_p5_cmp, p_pure_te, best_pure_name),
        ('P5_SVS_joint', pol_p5_jnt, p_jnt_te, best_jnt_name),
        ('P5_noSVS_hyst', pol_p5_nosvs, p_pure_te, best_pure_name),
    ]
    val_headline_cands = [c for c in val_headline_cands if c[1] is not None]
    hw_name, hw_pol, hw_pte, hw_pname = max(val_headline_cands, key=lambda x: x[1]['csi_ep_pt'])
    print(f"\n>>> STRICT 2023-VAL HEADLINE WINNER: {hw_name} (prob={hw_pname}, VAL CSI={hw_pol['csi_ep_pt']:.4f}, VAL FAR={hw_pol['far_ep_pt']*100:.1f}%, VAL POD={hw_pol['pod_pt']*100:.1f}%, U={hw_pol['med_union_km2']:.0f} km2)", flush=True)

    # ============================================================
    # B. ONE-SHOT LOCKED 2024-2025 BLIND-TEST EVALUATION
    # ============================================================
    print("\n=== B. ONE-SHOT LOCKED 2024-2025 BLIND-TEST EVALUATION ===", flush=True)

    def ev_te(probs_te, pol, horizon_min=30, df_t=df_te):
        return evaluate_svs_hyst(
            df_t, probs_te, tor_test, spc24, test_hcov,
            thr_entry=pol['thr_e'], thr_cont=pol['thr_c'], thr_instant=pol['thr_i'], k_req=pol['k_req'],
            horizon_min=horizon_min, w0=pol['w0'], w1=pol['w1'], back_km=pol['back'],
            ep_dur_min=pol['ep_dur'], max_life_min=90.0,
            dedup_km=15.0, merge_ovl=pol['merge_ovl'], merge_km=pol['merge_km'],
            merge_qlcs_mult=pol['merge_qlcs_mult'], compute_km2hr=True, return_details=True
        )

    def pol_from_p4(d):
        return {'w0': d['w0'], 'w1': d['w1'], 'back': d['back'], 'thr_e': d['thr_p'], 'thr_c': d['thr_p'],
                'thr_i': d['thr_i'], 'k_req': d['k_req'], 'ep_dur': d['ep_dur'],
                'merge_ovl': d.get('merge_ovl', 0.0), 'merge_km': d.get('merge_km', 0.0),
                'merge_qlcs_mult': d.get('merge_qlcs_mult', 1.0)}

    p3_s5f_pol = pol_from_p4(p3_pol)
    p3_cmp_p = pol_from_p4(p3_svs_cmp_pol)
    p4_cmp_p = pol_from_p4(p4_svs_cmp_pol)
    p4_tht_p = pol_from_p4(p4_svs_tight_pol)

    # Baselines
    p2_pol = p3_res_json['val_policies_frozen'].get('p2_s0', {'thr_p': 0.20, 'thr_i': 999.0, 'k_req': 1, 'w0': 5.0, 'w1': 8.0, 'back': 4.0, 'ep_dur': 30.0})
    p2_res, p2_eps, p2_ht, p2_htrk, p2_ld = evaluate_svs_hyst(
        p2_te, p2_prob, tor_test, spc24, test_hcov, tid_col='track_id',
        thr_entry=0.20, thr_cont=0.20, thr_instant=999.0, k_req=1, w0=5.0, w1=8.0, back_km=4.0,
        ep_dur_min=30.0, dedup_km=15.0, compute_km2hr=True, return_details=True
    )
    p3_b_res, p3_b_eps, p3_b_ht, _, p3_b_ld = ev_te(p3_te, p3_s5f_pol)
    p3_c_res, p3_c_eps, p3_c_ht, _, p3_c_ld = ev_te(p3_te, p3_cmp_p)
    p4_c_res, p4_c_eps, p4_c_ht, _, p4_c_ld = ev_te(p4_te, p4_cmp_p)
    p4_t_res, p4_t_eps, p4_t_ht, _, p4_t_ld = ev_te(p4_te, p4_tht_p)

    # Phase 5 controlled apples-to-apples + tuned policies
    p5_at_p3s5f_res, p5_at_p3s5f_eps, p5_at_p3s5f_ht, _, p5_at_p3s5f_ld = ev_te(p5_te, p3_s5f_pol)
    p5_at_p3cmp_res, p5_at_p3cmp_eps, p5_at_p3cmp_ht, _, p5_at_p3cmp_ld = ev_te(p5_te, p3_cmp_p)
    p5_nosvs_res, p5_nosvs_eps, p5_nosvs_ht, _, p5_nosvs_ld = ev_te(p_pure_te, pol_p5_nosvs)
    p5_full_res, p5_full_eps, p5_full_ht, _, p5_full_ld = ev_te(p_pure_te, pol_p5_full)
    p5_cmp_res, p5_cmp_eps, p5_cmp_ht, _, p5_cmp_ld = ev_te(p_pure_te, pol_p5_cmp)
    p5_jnt_res, p5_jnt_eps, p5_jnt_ht, _, p5_jnt_ld = ev_te(p_jnt_te, pol_p5_jnt)
    p5_u2100_res, p5_u2100_eps, p5_u2100_ht, _, p5_u2100_ld = ev_te(
        p_jnt_te if prob_screen[best_jnt_name]['csi_ep_pt'] >= prob_screen[best_pure_name]['csi_ep_pt'] else p_pure_te,
        pol_p5_area
    )
    p5_nws_res, p5_nws_eps, p5_nws_ht, _, p5_nws_ld = ev_te(p_pure_te, pol_p5_nws_cmp)
    meta_res, meta_eps, meta_ht, _, meta_ld = ev_te(p_meta_te, pol_meta)

    # Calibration diagnostic: exact headline policy with isotonic vs smooth calibration!
    p5_iso_hw_res, _, _, _, _ = ev_te(p5_iso_te, hw_pol)

    # 45-min diagnostic (clearly labeled — may exceed NWS Union km2-hr)
    pol_45 = tune_hyst_svs('P5_pre45_SVS', p5_45_va, [(5.0, 8.0, 4.0)],
                           [(te_v, te_v, ti_v) for te_v in [0.16, 0.22, 0.28, 0.34] for ti_v in [0.45, 0.65]],
                           [(0.25, 25.0, 1.25)], ep_durs=(60.0, 90.0), k_reqs=(2,), max_u_km2=3200.0)
    p5_45_res, _, _, _, _ = ev_te(p5_45_te, pol_45, horizon_min=45)

    # Map headline winner outputs
    hw_map = {
        'P5_SVS_full': (p5_full_res, p5_full_eps, p5_full_ht, p5_full_ld),
        'P5_SVS_cmp': (p5_cmp_res, p5_cmp_eps, p5_cmp_ht, p5_cmp_ld),
        'P5_SVS_joint': (p5_jnt_res, p5_jnt_eps, p5_jnt_ht, p5_jnt_ld),
        'P5_noSVS_hyst': (p5_nosvs_res, p5_nosvs_eps, p5_nosvs_ht, p5_nosvs_ld),
    }
    hw_res, hw_eps, hw_ht, hw_ld = hw_map[hw_name]

    nws_ref = {
        'union': {'n_episodes': len(nws_eps), 'pod_pt': float(nws_u_pt.mean()), 'pod_trk': float(nws_u_trk.mean()),
                  'pod_ef2': float(nws_u_pt[tor_test_mag >= 2].mean()),
                  'far_ep_pt': float(1.0 - np.mean([e['u_hit_pt'] for e in nws_eps])),
                  'csi_ep_pt': p3_res_json['nws_reference']['union']['csi_ep_pt'],
                  'med_area_km2': 1076.0, 'km2_hr': float(sum(nws_u_km.values())),
                  'med_lead_pre_min': float(np.median(nws_u_ld[np.isfinite(nws_u_ld)]))},
        'init': {'n_episodes': len(nws_eps), 'pod_pt': float(nws_i_pt.mean()),
                 'pod_ef2': float(nws_i_pt[tor_test_mag >= 2].mean()),
                 'far_ep_pt': float(1.0 - np.mean([e['i_hit_pt'] for e in nws_eps])),
                 'csi_ep_pt': p3_res_json['nws_reference']['init_poly']['csi_ep_pt'],
                 'med_area_km2': 1076.0, 'km2_hr': float(sum(nws_i_km.values())),
                 'med_lead_pre_min': float(np.median(nws_i_ld[np.isfinite(nws_i_ld)]))},
    }

    print(f"  {'NWS_TOW_Union':20s} | CSI={nws_ref['union']['csi_ep_pt']:.4f} | FAR={nws_ref['union']['far_ep_pt']*100:5.1f}% | POD={nws_ref['union']['pod_pt']*100:5.1f}% (EF2+ {nws_ref['union']['pod_ef2']*100:5.1f}%) | Ld={nws_ref['union']['med_lead_pre_min']:4.1f}m | U=1076 | km2hr={nws_ref['union']['km2_hr']:9,.0f} | Ep=337")
    print(f"  {'NWS_TOW_Init':20s} | CSI={nws_ref['init']['csi_ep_pt']:.4f} | FAR={nws_ref['init']['far_ep_pt']*100:5.1f}% | POD={nws_ref['init']['pod_pt']*100:5.1f}% (EF2+ {nws_ref['init']['pod_ef2']*100:5.1f}%) | Ld={nws_ref['init']['med_lead_pre_min']:4.1f}m | U=1076 | km2hr={nws_ref['init']['km2_hr']:9,.0f} | Ep=337")

    all_sys = [
        ('P2_S0_baseline', p2_res),
        ('P3_S5f_frozen', p3_b_res),
        ('P3_SVS_cmp', p3_c_res),
        ('P4_SVS_cmp', p4_c_res),
        ('P4_SVS_tight', p4_t_res),
        ('P5_at_P3_S5f', p5_at_p3s5f_res),
        ('P5_at_P3_SVS_cmp', p5_at_p3cmp_res),
        ('P5_noSVS_hyst', p5_nosvs_res),
        ('P5_SVS_full', p5_full_res),
        ('P5_SVS_cmp', p5_cmp_res),
        ('P5_SVS_joint', p5_jnt_res),
        ('P5_SVS_hyst_u2100', p5_u2100_res),
        ('P5_Compact_NWS1200', p5_nws_res),
        ('Meta_P5P3_SVS', meta_res),
        ('P5_iso_at_HW', p5_iso_hw_res),
        ('P5_pre45_SVS', p5_45_res),
    ]
    for nm, r in all_sys:
        star = ' *HW*' if nm == hw_name else ''
        print(f"  {nm+star:20s} | CSI={r['csi_ep_pt']:.4f} (trk {r['csi_ep_trk']:.4f}) | FAR={r['far_ep_pt']*100:5.1f}% (raw {r['far_raw_cone']*100:4.1f}%) | "
              f"POD={r['pod_pt']*100:5.1f}% (pre {r['pod_pre']*100:4.1f}%, EF2+ {r['pod_ef2']*100:5.1f}%) | "
              f"Ld={r['med_lead_pre_min']:4.1f}m | Cone={r['med_area_km2']:4.0f} U={r['med_union_km2']:4.0f} | "
              f"km2hr={r['km2_hr']:9,.0f} | Ep={r['n_episodes']:3d} ovl={r['overlap_frac']*100:4.1f}%", flush=True)

    # ============================================================
    # C. 1,000-RESAMPLE PAIRED DAY-BLOCK BOOTSTRAP 95% CIs (6 METRICS!)
    # ============================================================
    print("\n=== C. PAIRED DAY-BLOCK BOOTSTRAP 95% CIs (B=1,000, 15 Test Days) ===", flush=True)
    km = {
        'p2': p4s3.compute_union_km2hr_by_day(p2_eps, test_hcov),
        'p3b': p4s3.compute_union_km2hr_by_day(p3_b_eps, test_hcov),
        'p3c': p4s3.compute_union_km2hr_by_day(p3_c_eps, test_hcov),
        'p4c': p4s3.compute_union_km2hr_by_day(p4_c_eps, test_hcov),
        'p4t': p4s3.compute_union_km2hr_by_day(p4_t_eps, test_hcov),
        'p5_hw': p4s3.compute_union_km2hr_by_day(hw_eps, test_hcov),
        'p5_cmp': p4s3.compute_union_km2hr_by_day(p5_cmp_eps, test_hcov),
        'p5_jnt': p4s3.compute_union_km2hr_by_day(p5_jnt_eps, test_hcov),
        'p5_nws': p4s3.compute_union_km2hr_by_day(p5_nws_eps, test_hcov),
        'p5_p3c': p4s3.compute_union_km2hr_by_day(p5_at_p3cmp_eps, test_hcov),
        'meta': p4s3.compute_union_km2hr_by_day(meta_eps, test_hcov),
    }

    def bt(tha, epa, ka, lda, kma, thb, epb, kb, ldb, kmb):
        return full_6metric_bootstrap(all_test_days, tor_test_days, tor_test_mag,
                                      tha, epa, ka, lda, kma, thb, epb, kb, ldb, kmb, B=1000, seed=42)

    comps = {
        f'{hw_name} - P3_S5f': bt(p3_b_ht, p3_b_eps, 'hit_pt', p3_b_ld, km['p3b'], hw_ht, hw_eps, 'hit_pt', hw_ld, km['p5_hw']),
        f'{hw_name} - P3_SVS_cmp': bt(p3_c_ht, p3_c_eps, 'hit_pt', p3_c_ld, km['p3c'], hw_ht, hw_eps, 'hit_pt', hw_ld, km['p5_hw']),
        f'{hw_name} - P4_SVS_cmp': bt(p4_c_ht, p4_c_eps, 'hit_pt', p4_c_ld, km['p4c'], hw_ht, hw_eps, 'hit_pt', hw_ld, km['p5_hw']),
        f'{hw_name} - NWS_Init': bt(nws_i_pt, nws_eps, 'i_hit_pt', nws_i_ld, nws_i_km, hw_ht, hw_eps, 'hit_pt', hw_ld, km['p5_hw']),
        f'{hw_name} - NWS_Union': bt(nws_u_pt, nws_eps, 'u_hit_pt', nws_u_ld, nws_u_km, hw_ht, hw_eps, 'hit_pt', hw_ld, km['p5_hw']),
        f'{hw_name} - P2_S0': bt(p2_ht, p2_eps, 'hit_pt', p2_ld, km['p2'], hw_ht, hw_eps, 'hit_pt', hw_ld, km['p5_hw']),
        'P5_at_P3_SVS_cmp - P3_SVS_cmp': bt(p3_c_ht, p3_c_eps, 'hit_pt', p3_c_ld, km['p3c'], p5_at_p3cmp_ht, p5_at_p3cmp_eps, 'hit_pt', p5_at_p3cmp_ld, km['p5_p3c']),
        'P5_Compact_NWS1200 - P4_SVS_tight': bt(p4_t_ht, p4_t_eps, 'hit_pt', p4_t_ld, km['p4t'], p5_nws_ht, p5_nws_eps, 'hit_pt', p5_nws_ld, km['p5_nws']),
        'P5_Compact_NWS1200 - NWS_Init': bt(nws_i_pt, nws_eps, 'i_hit_pt', nws_i_ld, nws_i_km, p5_nws_ht, p5_nws_eps, 'hit_pt', p5_nws_ld, km['p5_nws']),
        'Meta_P5P3_SVS - P3_SVS_cmp': bt(p3_c_ht, p3_c_eps, 'hit_pt', p3_c_ld, km['p3c'], meta_ht, meta_eps, 'hit_pt', meta_ld, km['meta']),
    }
    for k, v in comps.items():
        print(f"  {k:34s} | dCSI={v['d_csi']['mean']:+.4f}[{v['d_csi']['ci95'][0]:+.4f},{v['d_csi']['ci95'][1]:+.4f}]P={v['d_csi']['p_fav']:.3f} | "
              f"dFAR={v['d_far']['mean']*100:+5.1f}pp P={v['d_far']['p_fav']:.3f} | "
              f"dPOD={v['d_pod']['mean']*100:+5.1f}pp | dEF2={v['d_ef2_pod']['mean']*100:+5.1f}pp | "
              f"dLd={v['d_med_lead_pre_min']['mean']:+4.1f}m | dKm={v['d_union_km2hr']['mean']:+9,.0f}", flush=True)

    # ============================================================
    # D. NLCD 2021 URBAN IMPERVIOUSNESS BIAS AUDIT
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
            ('p5_y_any30_cal', p5_te, df_te['y_any30'].to_numpy()),
            ('p5_y_pre30_cal', p5_30_te, df_te['y_pre30'].to_numpy()),
            ('p5_y_pre45_cal', p5_45_te, df_te['y_pre45'].to_numpy()),
            ('meta_p5_p3', p_meta_te, df_te['y_any30'].to_numpy()),
        ]:
            rp = float(np.corrcoef(imp[ok], pr[ok])[0, 1])
            rh = float(spearmanr(imp[ok], pr[ok]).statistic)
            rr = float(np.corrcoef(imp[ok], yt[ok] - pr[ok])[0, 1])
            bias[lbl] = {'n': int(ok.sum()), 'pearson_r_pred': rp, 'spearman_rho': rh, 'pearson_r_resid': rr}
            print(f"  {lbl:18s}: r={rp:+.4f}, rho={rh:+.4f}, r_resid={rr:+.4f}")

    # ============================================================
    # E. PER-DAY BREAKDOWN, NON-TORNADIC DAYS & EF2+ AUDIT
    # ============================================================
    print("\n=== E. PER-DAY BREAKDOWN ===", flush=True)
    non_tor_days = ['2024-01-12', '2024-05-17', '2025-05-16', '2025-05-17']
    per_day = []
    for d in all_test_days:
        nt = int((tor_test_days == d).sum())
        def cnt(eps, k='hit_pt'):
            sub = [e for e in eps if e['day'] == d]
            return len(sub), int(sum(e[k] for e in sub))
        nw = cnt(nws_eps, 'u_hit_pt')
        p3b = cnt(p3_b_eps); p3c = cnt(p3_c_eps); p4c = cnt(p4_c_eps)
        p5h = cnt(hw_eps); p5n = cnt(p5_nws_eps)
        row = {
            'day': d, 'is_non_tor': d in non_tor_days, 'n_tor': nt,
            'nws_eps': nw[0], 'nws_ver': nw[1],
            'p3_eps': p3b[0], 'p3_ver': p3b[1],
            'p3c_eps': p3c[0], 'p3c_ver': p3c[1],
            'p4c_eps': p4c[0], 'p4c_ver': p4c[1],
            'p5_hw_eps': p5h[0], 'p5_hw_ver': p5h[1],
            'p5_nws_eps': p5n[0], 'p5_nws_ver': p5n[1],
        }
        per_day.append(row)
        print(f"  {d} {'[NT]' if row['is_non_tor'] else '    '} tor={nt:2d} | NWS={nw[0]:2d}({nw[1]:2d}) | P3={p3b[0]:2d}({p3b[1]:2d}) | P3s={p3c[0]:2d}({p3c[1]:2d}) | P4s={p4c[0]:2d}({p4c[1]:2d}) | P5hw={p5h[0]:2d}({p5h[1]:2d}) | P5nw={p5n[0]:2d}({p5n[1]:2d})")

    non_tor_summary = {
        'days': non_tor_days,
        'nws_eps': int(sum(r['nws_eps'] for r in per_day if r['is_non_tor'])),
        'p3_s5f_eps': int(sum(r['p3_eps'] for r in per_day if r['is_non_tor'])),
        'p3_svs_cmp_eps': int(sum(r['p3c_eps'] for r in per_day if r['is_non_tor'])),
        'p4_svs_cmp_eps': int(sum(r['p4c_eps'] for r in per_day if r['is_non_tor'])),
        'p5_hw_eps': int(sum(r['p5_hw_eps'] for r in per_day if r['is_non_tor'])),
        'p5_compact_nws_eps': int(sum(r['p5_nws_eps'] for r in per_day if r['is_non_tor'])),
    }
    print("Non-tornadic summary:", non_tor_summary, flush=True)

    ef2_mask = (tor_test_mag >= 2)
    ef2_summary = {
        'n_ef2': int(ef2_mask.sum()),
        'nws_union_hit': int(nws_u_pt[ef2_mask].sum()),
        'nws_init_hit': int(nws_i_pt[ef2_mask].sum()),
        'p3_s5f_hit': int(p3_b_ht[ef2_mask].sum()),
        'p3_svs_cmp_hit': int(p3_c_ht[ef2_mask].sum()),
        'p4_svs_cmp_hit': int(p4_c_ht[ef2_mask].sum()),
        'p5_hw_hit': int(hw_ht[ef2_mask].sum()),
        'p5_compact_nws_hit': int(p5_nws_ht[ef2_mask].sum()),
        'p5_hw_missed_days': sorted(tor_test[ef2_mask & (~hw_ht)]['day_utc'].value_counts().to_dict().items()),
    }
    print("EF2+ summary:", ef2_summary, flush=True)

    # Save lightweight geometry pickle for Step 5 case-comparison plots
    case_days = ['2025-03-15', '2025-04-03']
    def strip_eps(eps, d, poly_k='union_poly', hit_k='hit_pt'):
        out = []
        for e in eps:
            if e.get('day') == d:
                out.append({
                    'poly_wkb': e[poly_k].wkb,
                    'init_wkb': e['init_poly'].wkb if 'init_poly' in e else e[poly_k].wkb,
                    'hit': bool(e.get(hit_k, False)),
                    't_iss': float(e['t_iss']), 't_exp': float(e['t_exp']),
                    'n_cones': int(e.get('n_cones', 1)),
                })
        return out

    case_data = {}
    for d in case_days:
        td = tor_test[tor_test['day_utc'] == d]
        case_data[d] = {
            'nws': strip_eps(nws_eps, d, 'union_poly', 'u_hit_pt'),
            'nws_init': strip_eps(nws_eps, d, 'init_poly', 'i_hit_pt'),
            'p3_s5f': strip_eps(p3_b_eps, d, 'union_poly', 'hit_pt'),
            'p5_hw': strip_eps(hw_eps, d, 'union_poly', 'hit_pt'),
            'p5_nws': strip_eps(p5_nws_eps, d, 'union_poly', 'hit_pt'),
            'tors': [{'slat': float(r.slat), 'slon': float(r.slon), 'elat': float(r.elat), 'elon': float(r.elon), 'mag': int(r.mag)} for r in td.itertuples()],
            'p5_hw_hit_mask': [bool(x) for x in hw_ht[tor_test['day_utc'].to_numpy() == d]],
            'p3_s5f_hit_mask': [bool(x) for x in p3_b_ht[tor_test['day_utc'].to_numpy() == d]],
        }
    with open(P5_CACHE / 'case_plot_data.pkl', 'wb') as f:
        pickle.dump(case_data, f)

    out = {
        'headline_winner_name': hw_name,
        'headline_prob_source': hw_pname,
        'best_pure_prob_name': best_pure_name,
        'best_joint_prob_name': best_jnt_name,
        'prob_screen_val': prob_screen,
        'val_policies_frozen': {
            'P5_noSVS_hyst': pol_p5_nosvs,
            'P5_SVS_full': pol_p5_full,
            'P5_SVS_cmp': pol_p5_cmp,
            'P5_SVS_joint': pol_p5_jnt,
            'P5_SVS_hyst_u2100': pol_p5_area,
            'P5_Compact_NWS1200': pol_p5_nws_cmp,
            'Meta_P5P3_SVS': pol_meta,
            'P5_pre45_SVS': pol_45,
        },
        'test_systems_2023frozen': dict(all_sys),
        'nws_reference': nws_ref,
        'bootstrap_95ci_6metric': comps,
        'nlcd_bias_audit': bias,
        'per_day': per_day,
        'non_tornadic_days': non_tor_summary,
        'ef2_summary': ef2_summary,
        'runtime_s': float(time.time() - t0),
    }
    with open(P5_CACHE / 'step4_results.json', 'w') as fout:
        json.dump(out, fout, indent=2)
    print(f"\nSaved step4_results.json & case_plot_data.pkl in {time.time()-t0:.1f}s!", flush=True)


if __name__ == '__main__':
    main()
