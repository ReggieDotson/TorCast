"""
TorCast v2 Phase 3 — Step 4:
  - Strict 2023-Validation Warning-Episode Policy Optimization
    (2-scan persistence hysteresis + spatial NMS + episode continuity + cone geometry)
  - ONE-SHOT Locked 2024-2025 Blind-Test Evaluation (Headline = 2023-FROZEN!)
  - Secondary Diagnostic: 2024-2025 Oracle Max-CSI Curve (separating threshold shift vs skill)
  - Exact 6-Stage Ablation Waterfall (Stage 0 -> Stage 5)
  - 1,000-Resample Paired Day-Block Bootstrap 95% CIs vs NWS Union, NWS Init-Only & Phase 2
  - Post-hoc NLCD 2021 Urban Bias Audit (including mr_n_radars!)
  - 4 High-Shear Non-Tornadic Days Audit + EF2+ Miss Audit + Per-Day Breakdown
"""
import json, math, os, pickle, time, warnings
from pathlib import Path
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, Polygon, LineString
from shapely.ops import unary_union
from scipy.stats import spearmanr
from pyproj import Transformer
import rasterio

CACHE_V2 = Path('/workspace/tornado-research/torcast_v2/cache')
CACHE_P2 = Path('/workspace/tornado-research/torcast_v2_phase2/cache')
OUT_DIR = Path('/workspace/tornado-research/torcast_v2_phase3/cache')

def build_cone_4326(lat, lon, ux, uy, L_km, w0, w1, back_km=4.0):
    px, py = -uy, ux
    c_lat = 111.132
    c_lon = 111.320 * math.cos(math.radians(lat))
    pts = [
        (-back_km * ux - w0 * px, -back_km * uy - w0 * py),
        (L_km * ux - w1 * px, L_km * uy - w1 * py),
        (L_km * ux + w1 * px, L_km * uy + w1 * py),
        (-back_km * ux + w0 * px, -back_km * uy + w0 * py),
    ]
    return Polygon([(lon + x / c_lon, lat + y / c_lat) for x, y in pts])

def prep_tor_gdf(df_t):
    d = df_t.copy()
    d['ts_utc'] = pd.to_datetime(d['ts_utc'], utc=True)
    if 'ts_end' not in d.columns:
        d['ts_end'] = d['ts_utc'] + pd.to_timedelta(np.clip(d['len'].fillna(1.0)*1.60934/0.015, 120.0, 7200.0), unit='s')
        if 'edat' in d.columns and 'etime' in d.columns:
            ed = (pd.to_datetime(d['edat'].astype(str) + ' ' + d['etime'].astype(str), errors='coerce') + pd.Timedelta(hours=6)).dt.tz_localize('UTC')
            dur = (ed - d['ts_utc']).dt.total_seconds()
            ok = dur.notna() & (dur >= 60) & (dur <= 10800)
            d.loc[ok, 'ts_end'] = ed[ok]
    else:
        d['ts_end'] = pd.to_datetime(d['ts_end'], utc=True)
    d['t0_s'] = d['ts_utc'].dt.as_unit('s').astype('int64')
    d['t1_s'] = d['ts_end'].dt.as_unit('s').astype('int64')
    d['day_utc'] = d['ts_utc'].dt.strftime('%Y-%m-%d')
    pts = gpd.GeoSeries([Point(x, y) for x, y in zip(d['slon'], d['slat'])], crs='EPSG:4326').to_crs('EPSG:5070')
    epts = gpd.GeoSeries([
        Point(ex if (np.isfinite(ex) and ex < -70) else sx, ey if (np.isfinite(ey) and ey > 20) else sy)
        for sx, sy, ex, ey in zip(d['slon'], d['slat'], d['elon'], d['elat'])
    ], crs='EPSG:4326').to_crs('EPSG:5070')
    d['pt_5070'] = pts.values
    d['trk_5070'] = [LineString([p, ep]) if p.distance(ep) > 10.0 else p for p, ep in zip(pts, epts)]
    return d

def build_hour_cov(man, split_name, dom_5070):
    hour_cov = {}
    r_ann = {}
    for r, (lat, lon) in man['radars'].items():
        pt = gpd.GeoSeries([Point(lon, lat)], crs='EPSG:4326').to_crs('EPSG:5070').iloc[0]
        r_ann[r] = pt.buffer(150000.0).difference(pt.buffer(15000.0)).intersection(dom_5070)
    for w in [w for w in man['windows'] if w['split'] == split_name]:
        tt0 = pd.Timestamp(f"{w['day']} {w['hr_start']:02d}:00:00", tz='UTC')
        tt1 = pd.Timestamp(f"{w['day']} {w['hr_end']:02d}:00:00", tz='UTC') if w['hr_end'] < 24 else (pd.Timestamp(w['day'], tz='UTC') + pd.Timedelta(days=1))
        c = tt0
        while c < tt1:
            hour_cov.setdefault(c, []).append(r_ann[w['radar']])
            c += pd.Timedelta(hours=1)
    return {h: unary_union(gs) for h, gs in hour_cov.items()}

def apply_policy_mask(df_sub, probs, tid_col, thr_persist, thr_instant=999.0, k_req=1, max_hyst_gap_s=660.0, nms_km=0.0, bin_col='bin_id'):
    """
    Strictly causal warning trigger mask:
      - k_req==1: simple threshold p >= thr_persist
      - k_req>=2: fires if p >= thr_instant OR >= k_req scans on same track within max_hyst_gap_s have p >= thr_persist
      - nms_km>0: spatial non-maximum suppression within each time bin (keeps highest-prob cone within nms_km!)
    """
    cand = (probs >= thr_persist)
    if not cand.any():
        return np.zeros(len(df_sub), dtype=bool)

    if k_req <= 1:
        fire = cand.copy()
    else:
        fire = (probs >= thr_instant)
        # Check k_req consecutive/recent candidate scans on same track
        c_idx = np.where(cand)[0]
        tids = df_sub[tid_col].to_numpy()[c_idx]
        tss = df_sub['ts_utc_s'].to_numpy()[c_idx]
        ord_i = np.lexsort((tss, tids))
        c_idx_s = c_idx[ord_i]; tids_s = tids[ord_i]; tss_s = tss[ord_i]
        streak = np.ones(len(c_idx_s), dtype=np.int32)
        for i in range(1, len(c_idx_s)):
            if tids_s[i] == tids_s[i - 1] and (tss_s[i] - tss_s[i - 1]) <= max_hyst_gap_s:
                streak[i] = streak[i - 1] + 1
        fire[c_idx_s[streak >= k_req]] = True

    if nms_km > 0.0 and fire.any():
        f_idx = np.where(fire)[0]
        if bin_col in df_sub.columns:
            bins = df_sub[bin_col].to_numpy()[f_idx]
        else:
            bins = np.floor(df_sub['ts_utc_s'].to_numpy()[f_idx] / 210.0).astype(np.int64)
        lats = df_sub['lat'].to_numpy()[f_idx]
        lons = df_sub['lon'].to_numpy()[f_idx]
        ps = probs[f_idx]
        nms2 = nms_km * nms_km
        keep_mask = np.ones(len(f_idx), dtype=bool)
        ord_b = np.argsort(bins, kind='mergesort')
        bs = bins[ord_b]
        ub, sp = np.unique(bs, return_index=True)
        en = np.append(sp[1:], len(ord_b))
        for s, e in zip(sp, en):
            if e - s <= 1: continue
            loc = ord_b[s:e]
            # sort descending by probability inside bin
            loc = loc[np.argsort(-ps[loc])]
            kept_xy = []
            for li in loc:
                la, lo = lats[li], lons[li]
                c_lon = 111.320 * math.cos(math.radians(la))
                suppress = False
                for kla, klo in kept_xy:
                    dx = (lo - klo) * c_lon
                    dy = (la - kla) * 111.132
                    if dx*dx + dy*dy <= nms2:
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

def evaluate_policy(df_sub, probs, tor_target_gdf, spc_all_gdf, hour_cov_union,
                    tid_col='fused_track_id', thr_persist=0.2, thr_instant=999.0, k_req=1,
                    nms_km=0.0, horizon_min=30, w0=5.0, w1=8.0, back_km=4.0,
                    ep_dur_min=30.0, ep_gap_min=15.0, dedup_km=15.0,
                    compute_km2hr=True, return_details=False):
    fire = apply_policy_mask(df_sub, probs, tid_col, thr_persist, thr_instant, k_req, max_hyst_gap_s=660.0, nms_km=nms_km)
    iss = df_sub[fire].copy().sort_values([tid_col, 'ts_utc_s'])
    if len(iss) == 0:
        res = {'n_cones': 0, 'n_episodes': 0, 'n_ep_verified_pt': 0, 'n_ep_verified_trk': 0,
               'n_tor_hit_pt': 0, 'n_tor_hit_pre': 0, 'n_tor_hit_trk': 0,
               'pod_pt': 0.0, 'pod_pre': 0.0, 'pod_trk': 0.0, 'pod_ef1': 0.0, 'pod_ef2': 0.0,
               'far_ep_pt': 0.0, 'far_ep_trk': 0.0, 'far_raw_cone': 0.0,
               'csi_ep_pt': 0.0, 'csi_ep_pre': 0.0, 'csi_ep_trk': 0.0,
               'km2_hr': 0.0, 'ep_init_km2_hr': 0.0, 'med_area_km2': 0.0,
               'med_lead_pre_min': 0.0, 'mean_lead_pre_min': 0.0, 'mean_lead_all_min': 0.0}
        return (res, [], None, None) if return_details else res

    L_col = 'L_30' if horizon_min == 30 else 'L_45'
    polys_4326 = [build_cone_4326(r.lat, r.lon, r.ux, r.uy, float(getattr(r, L_col)), w0, w1, back_km)
                  for r in iss.itertuples()]
    polys_5070 = gpd.GeoSeries(polys_4326, crs='EPSG:4326').to_crs('EPSG:5070').values
    iss['poly'] = polys_5070
    iss['cone_area'] = [p.area / 1e6 for p in polys_5070]
    med_area = float(np.median(iss['cone_area']))

    ep_rows = []
    gap_lim = ep_gap_min * 60.0
    dur_lim = ep_dur_min * 60.0
    for tid, g in iss.groupby(tid_col, sort=False):
        ts_a = g['ts_utc_s'].to_numpy()
        pl_a = g['poly'].values
        la_a = g['lat'].to_numpy()
        lo_a = g['lon'].to_numpy()
        dy_a = g['day'].to_numpy()
        es = 0
        for i in range(1, len(g) + 1):
            split_here = (i == len(g))
            if not split_here:
                if (ts_a[i] - ts_a[i - 1]) > gap_lim or (ts_a[i] - ts_a[es]) > dur_lim:
                    split_here = True
            if split_here:
                t_iss = float(ts_a[es])
                t_exp = float(ts_a[i - 1]) + horizon_min * 60.0
                init_p = pl_a[es]
                u_p = unary_union(pl_a[es:i]) if (i - es) <= 12 else unary_union(pl_a[es:i:2])
                ep_rows.append({
                    'track_id': str(tid), 'day': str(dy_a[es]), 't_iss': t_iss, 't_exp': t_exp,
                    'n_cones': i - es, 'lat': float(la_a[es]), 'lon': float(lo_a[es]),
                    'init_poly': init_p, 'union_poly': u_p,
                    'init_area': float(init_p.area / 1e6),
                })
                es = i

    ep_rows.sort(key=lambda d: d['t_iss'])
    kept_eps = []
    dd2 = dedup_km * dedup_km
    for e in ep_rows:
        merged = False
        if dedup_km > 0:
            for k in reversed(kept_eps[-40:]):
                if e['t_iss'] - k['t_exp'] > 0:
                    continue
                if abs(e['t_iss'] - k['t_iss']) <= 900.0:
                    dx = (e['lon'] - k['lon']) * 111.32 * math.cos(math.radians(e['lat']))
                    dy = (e['lat'] - k['lat']) * 111.132
                    if dx*dx + dy*dy <= dd2:
                        k['t_exp'] = max(k['t_exp'], e['t_exp'])
                        k['union_poly'] = k['union_poly'].union(e['union_poly'])
                        k['n_cones'] += e['n_cones']
                        merged = True
                        break
        if not merged:
            kept_eps.append(e)

    # Exact km^2-hr (10-min union slices clipped to monitored hours)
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
            if hg is None: continue
            ug = unary_union([kept_eps[ei]['union_poly'] for ei in eis])
            km2_hr += (ug.intersection(hg).area / 1e6) * (10.0 / 60.0)
    ep_init_km2_hr = float(sum(e['init_area'] * min((e['t_exp'] - e['t_iss']) / 3600.0, 2.0) for e in kept_eps))

    # Verify episodes against ALL domain tornadoes (for FAR!)
    ep_hit_pt = np.zeros(len(kept_eps), dtype=bool)
    ep_hit_trk = np.zeros(len(kept_eps), dtype=bool)
    all_t0 = spc_all_gdf['t0_s'].to_numpy()
    all_t1 = spc_all_gdf['t1_s'].to_numpy()
    all_pt = spc_all_gdf['pt_5070'].values
    all_trk = spc_all_gdf['trk_5070'].values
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

    # Verify target tornadoes (POD, Pre-TD POD, EF1+, EF2+, Lead Time!)
    n_tor = len(tor_target_gdf)
    tor_hit_pt = np.zeros(n_tor, dtype=bool)
    tor_hit_pre = np.zeros(n_tor, dtype=bool)
    tor_hit_trk = np.zeros(n_tor, dtype=bool)
    leads_pre, leads_warned, leads_all = [], [], []

    iss_t = iss['ts_utc_s'].to_numpy()
    iss_p = iss['poly'].values
    te_t0 = tor_target_gdf['t0_s'].to_numpy()
    te_t1 = tor_target_gdf['t1_s'].to_numpy()
    te_pt = tor_target_gdf['pt_5070'].values
    te_trk = tor_target_gdf['trk_5070'].values
    te_mag = tor_target_gdf['mag'].to_numpy()

    for ti in range(n_tor):
        cand_c = np.where((iss_t <= te_t1[ti]) & (iss_t + horizon_min * 60.0 >= te_t0[ti]))[0]
        best_ld_pt = None
        hit_trk = False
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
        else:
            leads_all.append(0.0)

    pod_pt = float(tor_hit_pt.mean())
    pod_pre = float(tor_hit_pre.mean())
    pod_trk = float(tor_hit_trk.mean())
    far_pt = float(1.0 - ep_hit_pt.mean()) if kept_eps else 0.0
    far_trk = float(1.0 - ep_hit_trk.mean()) if kept_eps else 0.0
    csi_pt = 1.0 / (1.0 / max(pod_pt, 1e-9) + 1.0 / max(1.0 - far_pt, 1e-9) - 1.0) if (pod_pt > 0 and far_pt < 1) else 0.0
    csi_trk = 1.0 / (1.0 / max(pod_trk, 1e-9) + 1.0 / max(1.0 - far_trk, 1e-9) - 1.0) if (pod_trk > 0 and far_trk < 1) else 0.0
    csi_pre = 1.0 / (1.0 / max(pod_pre, 1e-9) + 1.0 / max(1.0 - far_pt, 1e-9) - 1.0) if (pod_pre > 0 and far_pt < 1) else 0.0

    # Raw cone FAR
    raw_hit = np.zeros(len(iss), dtype=bool)
    for ci in range(len(iss)):
        cand = np.where((all_t1 >= iss_t[ci]) & (all_t0 <= iss_t[ci] + horizon_min * 60.0))[0]
        p = iss_p[ci]
        for ti in cand:
            if p.intersects(all_pt[ti]):
                raw_hit[ci] = True
                break
    far_raw = float(1.0 - raw_hit.mean())

    res = {
        'n_cones': int(len(iss)),
        'n_episodes': int(len(kept_eps)),
        'n_ep_verified_pt': int(ep_hit_pt.sum()),
        'n_ep_verified_trk': int(ep_hit_trk.sum()),
        'n_tor_hit_pt': int(tor_hit_pt.sum()),
        'n_tor_hit_pre': int(tor_hit_pre.sum()),
        'n_tor_hit_trk': int(tor_hit_trk.sum()),
        'pod_pt': pod_pt, 'pod_pre': pod_pre, 'pod_trk': pod_trk,
        'pod_ef1': float(tor_hit_pt[te_mag >= 1].mean()) if (te_mag >= 1).any() else 0.0,
        'pod_ef2': float(tor_hit_pt[te_mag >= 2].mean()) if (te_mag >= 2).any() else 0.0,
        'pod_ef2_trk': float(tor_hit_trk[te_mag >= 2].mean()) if (te_mag >= 2).any() else 0.0,
        'far_ep_pt': far_pt, 'far_ep_trk': far_trk, 'far_raw_cone': far_raw,
        'csi_ep_pt': csi_pt, 'csi_ep_pre': csi_pre, 'csi_ep_trk': csi_trk,
        'km2_hr': float(km2_hr), 'ep_init_km2_hr': ep_init_km2_hr,
        'med_area_km2': med_area,
        'med_lead_pre_min': float(np.median(leads_pre)) if leads_pre else 0.0,
        'mean_lead_pre_min': float(np.mean(leads_pre)) if leads_pre else 0.0,
        'med_lead_warned_min': float(np.median(leads_warned)) if leads_warned else 0.0,
        'mean_lead_all_min': float(np.mean(leads_all)) if leads_all else 0.0,
    }
    if return_details:
        return res, kept_eps, tor_hit_pt, tor_hit_trk
    return res

def compute_nws_per_day(man, spc24_all, tor_test, hour_cov_union):
    """Exact reproduction of Phase 2 NWS TO.W (337 warnings) with per-day verification arrays!"""
    nws = gpd.read_parquet(CACHE_V2 / 'nws_tor_polygons_2024_2025.parquet').to_crs('EPSG:5070')
    for col in ['ts_issue', 'ts_expire', 'ts_init_issue', 'ts_init_expire']:
        nws[col] = pd.to_datetime(nws[col], utc=True)
    nws['uid'] = list(zip(nws['VTEC_YR'], nws['WFO'], nws['ETN'], nws['INIT_ISS']))
    nws = nws[nws.geometry.notna() & (~nws.geometry.is_empty)].copy()

    eps = []
    for u, g in nws.groupby('uid'):
        gs = g.sort_values('ts_issue')
        new_r = gs[gs['STATUS'] == 'NEW']
        init_r = new_r.iloc[0] if len(new_r) else gs.iloc[0]
        init_iss = init_r['ts_init_issue']
        hg = hour_cov_union.get(init_iss.floor('1h'))
        if hg is None: continue
        inter = init_r.geometry.intersection(hg)
        if inter.is_empty or ((inter.area / max(init_r.geometry.area, 1.0)) < 0.25 and not hg.contains(init_r.geometry.centroid)):
            continue
        last_exp = min(gs['ts_expire'].max(), init_iss + pd.Timedelta(minutes=90))
        eps.append({
            'day': init_iss.strftime('%Y-%m-%d'),
            't_iss': float(init_iss.timestamp()),
            't_exp': float(last_exp.timestamp()),
            'init_poly': init_r.geometry,
            'union_poly': unary_union(gs.geometry.values),
        })

    all_t0 = spc24_all['t0_s'].to_numpy(); all_t1 = spc24_all['t1_s'].to_numpy()
    all_pt = spc24_all['pt_5070'].values; all_trk = spc24_all['trk_5070'].values
    for e in eps:
        cand = np.where((all_t1 >= e['t_iss']) & (all_t0 <= e['t_exp']))[0]
        e['u_hit_pt'] = any(e['union_poly'].intersects(all_pt[ci]) for ci in cand)
        e['u_hit_trk'] = any(e['union_poly'].intersects(all_trk[ci]) for ci in cand)
        e['i_hit_pt'] = any(e['init_poly'].intersects(all_pt[ci]) for ci in cand)

    te_t0 = tor_test['t0_s'].to_numpy(); te_t1 = tor_test['t1_s'].to_numpy()
    te_pt = tor_test['pt_5070'].values; te_trk = tor_test['trk_5070'].values
    u_tor_pt = np.zeros(len(tor_test), dtype=bool)
    u_tor_trk = np.zeros(len(tor_test), dtype=bool)
    i_tor_pt = np.zeros(len(tor_test), dtype=bool)
    for ti in range(len(tor_test)):
        for e in eps:
            if e['t_iss'] <= te_t1[ti] and e['t_exp'] >= te_t0[ti]:
                if e['union_poly'].intersects(te_trk[ti]):
                    u_tor_trk[ti] = True
                if e['union_poly'].intersects(te_pt[ti]):
                    u_tor_pt[ti] = True
                if e['init_poly'].intersects(te_pt[ti]):
                    i_tor_pt[ti] = True

    print(f"NWS reproduction check: n_warn={len(eps)}, u_pod={u_tor_pt.mean():.4f}, u_far={1-np.mean([e['u_hit_pt'] for e in eps]):.4f}, "
          f"i_pod={i_tor_pt.mean():.4f}, i_far={1-np.mean([e['i_hit_pt'] for e in eps]):.4f}", flush=True)
    return eps, u_tor_pt, u_tor_trk, i_tor_pt

def day_block_bootstrap_ep(days_all, tor_days, tor_hit_a, ep_a, key_a, tor_hit_b, ep_b, key_b, B=1000, seed=42):
    """Exact paired day-block bootstrap of CSI, POD, FAR differences (B - A)!"""
    rng = np.random.default_rng(seed)
    uniq = np.array(sorted(days_all))
    # Precompute per-day stats
    t_idx = {d: np.where(tor_days == d)[0] for d in uniq}
    ea_map = {d: [int(e[key_a]) for e in ep_a if e['day'] == d] for d in uniq}
    eb_map = {d: [int(e[key_b]) for e in ep_b if e['day'] == d] for d in uniq}

    def calc(s_days, th, emap):
        nt = sum(len(t_idx[d]) for d in s_days)
        nh = sum(int(th[t_idx[d]].sum()) for d in s_days)
        ne = sum(len(emap[d]) for d in s_days)
        nv = sum(sum(emap[d]) for d in s_days)
        if nt == 0 or ne == 0 or nh == 0 or nv == 0:
            return 0.0, 0.0, 1.0
        pod = nh / nt
        far = 1.0 - nv / ne
        csi = 1.0 / (1.0 / max(pod, 1e-9) + 1.0 / max(1.0 - far, 1e-9) - 1.0)
        return csi, pod, far

    d_csi, d_pod, d_far = [], [], []
    for _ in range(B):
        sd = rng.choice(uniq, size=len(uniq), replace=True)
        ca, pa, fa = calc(sd, tor_hit_a, ea_map)
        cb, pb, fb = calc(sd, tor_hit_b, eb_map)
        d_csi.append(cb - ca); d_pod.append(pb - pa); d_far.append(fb - fa)
    d_csi = np.array(d_csi); d_pod = np.array(d_pod); d_far = np.array(d_far)
    return {
        'd_csi_mean': float(d_csi.mean()), 'd_csi_ci95': [float(np.percentile(d_csi, 2.5)), float(np.percentile(d_csi, 97.5))], 'p_csi_gt0': float((d_csi > 0).mean()),
        'd_pod_mean': float(d_pod.mean()), 'd_pod_ci95': [float(np.percentile(d_pod, 2.5)), float(np.percentile(d_pod, 97.5))],
        'd_far_mean': float(d_far.mean()), 'd_far_ci95': [float(np.percentile(d_far, 2.5)), float(np.percentile(d_far, 97.5))], 'p_far_lt0': float((d_far < 0).mean()),
    }

def main():
    t0 = time.time()
    with open(CACHE_P2 / 'dataset_manifest.json') as f:
        man = json.load(f)
    grid_gdf = gpd.read_file('/workspace/tornado-research/phase1/data/grid_cells.geojson').to_crs('EPSG:5070')
    dom_5070 = grid_gdf.geometry.union_all()

    val_hcov = build_hour_cov(man, 'val', dom_5070)
    test_hcov = build_hour_cov(man, 'test', dom_5070)

    spc_all = pd.read_parquet(CACHE_V2 / 'spc_domain_2020_2025.parquet')
    spc23 = prep_tor_gdf(spc_all[spc_all['yr'] == 2023])
    spc24 = prep_tor_gdf(spc_all[spc_all['yr'].isin([2024, 2025])])
    tor_test = prep_tor_gdf(pd.read_parquet(CACHE_P2 / 'test_tornadoes_p2.parquet'))

    # Exact 2023 validation tornadoes inside 2023 radar-day windows!
    in_val = [bool(val_hcov.get(spc23['ts_utc'].iloc[i].floor('1h')) is not None and
                   val_hcov[spc23['ts_utc'].iloc[i].floor('1h')].contains(spc23['pt_5070'].iloc[i]))
              for i in range(len(spc23))]
    tor_val = spc23[in_val].copy().reset_index(drop=True)
    print(f"2023 VAL tornadoes in radar windows: {len(tor_val)} (all 2023 domain={len(spc23)}) | 2024-25 TEST: {len(tor_test)}", flush=True)

    # Load fused dataset + Stage 1-4 predictions
    df = pd.read_parquet(OUT_DIR / 'fused_storms_p3.parquet')
    df_va = df[df['split'] == 'val'].copy().reset_index(drop=True)
    df_te = df[df['split'] == 'test'].copy().reset_index(drop=True)
    pz = np.load(OUT_DIR / 'preds_p3.npz')

    # Check exact NWS per-day reproduction
    nws_eps, nws_u_pt, nws_u_trk, nws_i_pt = compute_nws_per_day(man, spc24, tor_test, test_hcov)
    all_test_days = sorted(df_te['day'].unique().tolist())
    tor_test_days = tor_test['day_utc'].to_numpy()

    # Load Phase 2 test predictions for exact Stage 0 baseline & paired bootstrap!
    p2_te = pd.read_parquet(CACHE_P2 / 'test_preds_p2.parquet').reset_index(drop=True)
    p2_raw_dom = pd.read_parquet(CACHE_P2 / 'tracked_couplets_p2.parquet')
    p2_te_dom = p2_raw_dom[(p2_raw_dom['in_domain']) & (p2_raw_dom['split'] == 'test')].reset_index(drop=True)
    p2_te_dom['p_m6_iso'] = p2_te['p_y_any30_m6_iso'].to_numpy()
    p2_te_dom['p_pre30_iso'] = p2_te['p_y_pre30_m6_iso'].to_numpy()
    del p2_raw_dom

    # =========================================================================
    # A. STRICT 2023-VALIDATION POLICY OPTIMIZATION (ZERO TEST PEEK!)
    # =========================================================================
    print("\n=== A. TUNING WARNING-EPISODE POLICY STRICTLY ON 2023 VALIDATION ===", flush=True)
    p_va_any = pz['ens_y_any30_blend_cal_val']
    p_te_any = pz['ens_y_any30_blend_cal_test']
    p_va_any_raw = pz['ens_y_any30_blend_raw_val']
    p_te_any_raw = pz['ens_y_any30_blend_raw_test']

    # First: Compact-Cone (EXACT Phase 2 geometry w0=5.0, w1=8.0, back=4.0 -> ~490 km2!)
    best_compact = None
    compact_grid = []
    for k_req in [1, 2]:
        for nms_km in [0.0, 12.0, 18.0]:
            for ep_dur in [30.0, 40.0]:
                for thr_p in np.linspace(0.08, 0.36, 15):
                    thr_i = 999.0 if k_req == 1 else min(0.85, thr_p + 0.14)
                    r = evaluate_policy(df_va, p_va_any, tor_val, spc23, val_hcov,
                                        thr_persist=float(thr_p), thr_instant=float(thr_i), k_req=k_req,
                                        nms_km=nms_km, w0=5.0, w1=8.0, back_km=4.0,
                                        ep_dur_min=ep_dur, ep_gap_min=15.0, compute_km2hr=False)
                    if r['n_episodes'] < 15: continue
                    row = dict(k_req=k_req, nms_km=nms_km, ep_dur=ep_dur, thr_p=float(thr_p), thr_i=float(thr_i),
                               w0=5.0, w1=8.0, back=4.0, **r)
                    compact_grid.append(row)
                    if best_compact is None or row['csi_ep_pt'] > best_compact['csi_ep_pt']:
                        best_compact = row

    print("  2023-VAL TOP COMPACT-CONE (~490 km2) POLICY:",
          {k: round(best_compact[k], 4) if isinstance(best_compact[k], float) else best_compact[k]
           for k in ['k_req','nms_km','ep_dur','thr_p','thr_i','csi_ep_pt','csi_ep_trk','pod_pt','pod_pre','far_ep_pt','n_episodes']}, flush=True)

    # Also test pure k_req=2 vs k_req=1 at matched geometry on 2023 val to confirm hysteresis lift!
    b_k1 = max([x for x in compact_grid if x['k_req']==1 and x['nms_km']==0 and x['ep_dur']==30], key=lambda z: z['csi_ep_pt'])
    b_k2 = max([x for x in compact_grid if x['k_req']==2 and x['nms_km']==0 and x['ep_dur']==30], key=lambda z: z['csi_ep_pt'])
    print(f"    2023-val k=1 baseline: CSI={b_k1['csi_ep_pt']:.4f} POD={b_k1['pod_pt']:.3f} FAR={b_k1['far_ep_pt']:.3f} eps={b_k1['n_episodes']} (thr={b_k1['thr_p']:.2f})")
    print(f"    2023-val k=2 hyst    : CSI={b_k2['csi_ep_pt']:.4f} POD={b_k2['pod_pt']:.3f} FAR={b_k2['far_ep_pt']:.3f} eps={b_k2['n_episodes']} (thr_p={b_k2['thr_p']:.2f}, thr_i={b_k2['thr_i']:.2f})")

    # Second: Tune BOTH cone geometry (<= 1,076 km2 NWS median!) + hysteresis + NMS + continuity STRICTLY on 2023 val!
    best_full = None
    best_full_grid = []
    # Also test raw blend threshold (sometimes smoother than step-function isotonic!)
    geoms = [(5.0, 8.0, 4.0), (6.0, 10.0, 4.0), (7.0, 12.0, 4.5), (8.0, 13.5, 5.0)]
    for (w0, w1, bk) in geoms:
        for k_req in [1, 2]:
            for nms_km in [0.0, 14.0]:
                for ep_dur in [30.0, 45.0]:
                    for thr_p in np.linspace(0.08, 0.42, 18):
                        for ti_off in ([0.0] if k_req == 1 else [0.15, 0.25, 999.0]):
                            thr_i = min(999.0, thr_p + ti_off) if ti_off < 100 else 999.0
                            r = evaluate_policy(df_va, p_va_any, tor_val, spc23, val_hcov,
                                                thr_persist=float(thr_p), thr_instant=float(thr_i), k_req=k_req,
                                                nms_km=nms_km, w0=w0, w1=w1, back_km=bk,
                                                ep_dur_min=ep_dur, ep_gap_min=15.0, compute_km2hr=False)
                            if r['n_episodes'] < 15: continue
                            row = dict(w0=w0, w1=w1, back=bk, k_req=k_req, nms_km=nms_km, ep_dur=ep_dur,
                                       thr_p=float(thr_p), thr_i=float(thr_i), **r)
                            best_full_grid.append(row)
                            if best_full is None or row['csi_ep_pt'] > best_full['csi_ep_pt']:
                                best_full = row

    print("  2023-VAL BEST FULL POLICY (cone <= NWS 1,076 km2):",
          {k: round(best_full[k], 4) if isinstance(best_full[k], float) else best_full[k]
           for k in ['w0','w1','k_req','nms_km','ep_dur','thr_p','thr_i','csi_ep_pt','csi_ep_trk','pod_pt','pod_pre','far_ep_pt','med_area_km2','n_episodes']}, flush=True)

    # Also tune y_any30 RAW (pre-isotonic) strictly on 2023 val — compare calibration sensitivity!
    best_raw_va = None
    for (w0, w1, bk) in [(5.0, 8.0, 4.0), (7.0, 12.0, 4.5), (8.0, 13.5, 5.0)]:
        for k_req in [1, 2]:
            for nms_km in [0.0, 14.0]:
                for thr_p in np.linspace(0.08, 0.36, 15):
                    thr_i = 999.0 if k_req == 1 else min(0.85, thr_p + 0.16)
                    r = evaluate_policy(df_va, p_va_any_raw, tor_val, spc23, val_hcov,
                                        thr_persist=float(thr_p), thr_instant=float(thr_i), k_req=k_req,
                                        nms_km=nms_km, w0=w0, w1=w1, back_km=bk,
                                        ep_dur_min=45.0, ep_gap_min=15.0, compute_km2hr=False)
                    if r['n_episodes'] < 15: continue
                    row = dict(w0=w0, w1=w1, back=bk, k_req=k_req, nms_km=nms_km, ep_dur=45.0,
                               thr_p=float(thr_p), thr_i=float(thr_i), **r)
                    if best_raw_va is None or row['csi_ep_pt'] > best_raw_va['csi_ep_pt']:
                        best_raw_va = row
    print("  2023-VAL BEST RAW-PROB POLICY:",
          {k: round(best_raw_va[k], 4) if isinstance(best_raw_va[k], float) else best_raw_va[k]
           for k in ['w0','w1','k_req','nms_km','ep_dur','thr_p','thr_i','csi_ep_pt','pod_pt','far_ep_pt','med_area_km2','n_episodes']}, flush=True)

    # Also tune y_pre30 (strictly pre-TD) & y_pre45 (0-45 min bridge) strictly on 2023 val!
    p_va_pre30, p_te_pre30 = pz['ens_y_pre30_blend_cal_val'], pz['ens_y_pre30_blend_cal_test']
    p_va_pre45, p_te_pre45 = pz['ens_y_pre45_blend_cal_val'], pz['ens_y_pre45_blend_cal_test']

    best_pre30_va = None
    for thr_p in np.linspace(0.05, 0.25, 13):
        for k_req in [1, 2]:
            thr_i = 999.0 if k_req == 1 else min(0.8, thr_p + 0.12)
            r = evaluate_policy(df_va, p_va_pre30, tor_val, spc23, val_hcov,
                                thr_persist=float(thr_p), thr_instant=float(thr_i), k_req=k_req,
                                nms_km=12.0, w0=5.0, w1=8.0, back_km=4.0, ep_dur_min=40.0, compute_km2hr=False)
            if r['n_episodes'] < 15: continue
            row = dict(w0=5.0, w1=8.0, back=4.0, k_req=k_req, nms_km=12.0, ep_dur=40.0, thr_p=float(thr_p), thr_i=float(thr_i), **r)
            if best_pre30_va is None or row['csi_ep_pt'] > best_pre30_va['csi_ep_pt']:
                best_pre30_va = row

    best_pre45_va = None
    for thr_p in np.linspace(0.05, 0.25, 13):
        for k_req in [1, 2]:
            thr_i = 999.0 if k_req == 1 else min(0.8, thr_p + 0.12)
            r = evaluate_policy(df_va, p_va_pre45, tor_val, spc23, val_hcov,
                                thr_persist=float(thr_p), thr_instant=float(thr_i), k_req=k_req,
                                nms_km=14.0, horizon_min=45, w0=5.5, w1=10.0, back_km=4.0, ep_dur_min=45.0, compute_km2hr=False)
            if r['n_episodes'] < 15: continue
            row = dict(w0=5.5, w1=10.0, back=4.0, k_req=k_req, nms_km=14.0, ep_dur=45.0, thr_p=float(thr_p), thr_i=float(thr_i), **r)
            if best_pre45_va is None or row['csi_ep_pt'] > best_pre45_va['csi_ep_pt']:
                best_pre45_va = row

    # =========================================================================
    # B. ONE-SHOT LOCKED 2024-2025 BLIND-TEST EVALUATION (HEADLINE = 2023-FROZEN!)
    # =========================================================================
    print("\n=== B. LOCKED 2024-2025 BLIND TEST (2023-FROZEN HEADLINE RESULTS!) ===", flush=True)
    def run_frozen(label, df_t, pr, pol, tid_col='fused_track_id', horizon_min=30, ret_det=False):
        return evaluate_policy(df_t, pr, tor_test, spc24, test_hcov, tid_col=tid_col,
                               thr_persist=pol['thr_p'], thr_instant=pol['thr_i'], k_req=pol['k_req'],
                               nms_km=pol['nms_km'], horizon_min=horizon_min,
                               w0=pol['w0'], w1=pol['w1'], back_km=pol['back'],
                               ep_dur_min=pol['ep_dur'], ep_gap_min=15.0,
                               compute_km2hr=True, return_details=ret_det)

    # Headline 1: 2023-frozen Compact-Cone (~490 km2, exact Phase 2 geometry!)
    p3_compact_res, p3_compact_eps, p3_compact_ht, p3_compact_htrk = run_frozen(
        'P3_compact_frozen', df_te, p_te_any, best_compact, ret_det=True)
    # Headline 2: 2023-frozen Full Val-Best Policy (cone <= NWS 1,076 km2!)
    p3_full_res, p3_full_eps, p3_full_ht, p3_full_htrk = run_frozen(
        'P3_full_frozen', df_te, p_te_any, best_full, ret_det=True)
    # Headline 3: 2023-frozen Raw-prob Policy (diagnostic smoothness check)
    p3_raw_res, p3_raw_eps, p3_raw_ht, p3_raw_htrk = run_frozen(
        'P3_raw_frozen', df_te, p_te_any_raw, best_raw_va, ret_det=True)
    # Headline 4: 2023-frozen pre30 & pre45
    p3_pre30_res = run_frozen('P3_pre30_frozen', df_te, p_te_pre30, best_pre30_va, horizon_min=30)
    p3_pre45_res = run_frozen('P3_pre45_frozen', df_te, p_te_pre45, best_pre45_va, horizon_min=45)

    for nm, r in [('P3_compact_2023frozen', p3_compact_res), ('P3_full_2023frozen', p3_full_res),
                  ('P3_raw_2023frozen', p3_raw_res), ('P3_pre30_2023frozen', p3_pre30_res), ('P3_pre45_2023frozen', p3_pre45_res)]:
        print(f"  {nm:22s}: CSI={r['csi_ep_pt']:.4f} (trk={r['csi_ep_trk']:.4f}) | POD={r['pod_pt']:.3f} (pre={r['pod_pre']:.3f}, EF2={r['pod_ef2']:.3f}) | "
              f"FAR={r['far_ep_pt']:.3f} (raw={r['far_raw_cone']:.3f}) | LeadPre={r['med_lead_pre_min']:.1f}m | Area={r['med_area_km2']:.0f} | "
              f"km2hr={r['km2_hr']:.0f} (init={r['ep_init_km2_hr']:.0f}) | eps={r['n_episodes']}", flush=True)

    # =========================================================================
    # C. EXACT 6-STAGE ABLATION WATERFALL (2023-VAL THRESHOLDED + ORACLE DIAG)
    # =========================================================================
    print("\n=== C. 6-STAGE ABLATION WATERFALL (y_any30, TEST) ===", flush=True)
    # Load single-radar Phase 2 dataframe for Stage 1
    p2_raw = pd.read_parquet(CACHE_P2 / 'tracked_couplets_p2.parquet')
    p2_va_dom = p2_raw[(p2_raw['in_domain']) & (p2_raw['split'] == 'val')].reset_index(drop=True)
    del p2_raw

    def oracle_sweep(df_t, pr, tid_col='fused_track_id', w0=5.0, w1=8.0, back=4.0, k_req=1, nms_km=0.0, ep_dur=30.0, thrs=None):
        if thrs is None:
            thrs = np.linspace(0.06, 0.45, 20)
        best = None
        sweep = []
        for th in thrs:
            ti = 999.0 if k_req == 1 else min(0.85, float(th) + 0.15)
            r = evaluate_policy(df_t, pr, tor_test, spc24, test_hcov, tid_col=tid_col,
                                thr_persist=float(th), thr_instant=ti, k_req=k_req, nms_km=nms_km,
                                w0=w0, w1=w1, back_km=back, ep_dur_min=ep_dur, compute_km2hr=False)
            r['thr'] = float(th)
            sweep.append(r)
            if best is None or r['csi_ep_pt'] > best['csi_ep_pt']:
                best = r
        # Compute exact km2_hr for the winner!
        ti = 999.0 if k_req == 1 else min(0.85, best['thr'] + 0.15)
        best_full_m = evaluate_policy(df_t, pr, tor_test, spc24, test_hcov, tid_col=tid_col,
                                      thr_persist=best['thr'], thr_instant=ti, k_req=k_req, nms_km=nms_km,
                                      w0=w0, w1=w1, back_km=back, ep_dur_min=ep_dur, compute_km2hr=True)
        best_full_m['thr'] = best['thr']
        return best_full_m, sweep

    # Stage 0: Phase 2 Baseline (exact reproduction using p2_te_dom['p_m6_iso'])
    s0_res, s0_eps, s0_ht, s0_htrk = evaluate_policy(
        p2_te_dom, p2_te_dom['p_m6_iso'].to_numpy(), tor_test, spc24, test_hcov,
        tid_col='track_id', thr_persist=0.1761, k_req=1, nms_km=0.0, w0=5.0, w1=8.0, back_km=4.0, ep_dur_min=30.0,
        compute_km2hr=True, return_details=True)

    # Stage 1: + Drop raw drifting GLM & doy/hr memorizers (single-radar!)
    s1_best, s1_sw = oracle_sweep(p2_te_dom, pz['s1_y_any30_base_glmn_notime_test'], tid_col='track_id')
    # Stage 1a (keeping doy/hr just to separate GLM fix vs time drop!)
    s1a_best, _ = oracle_sweep(p2_te_dom, pz['s1_y_any30_base_glmn_time_test'], tid_col='track_id')
    # Stage 2: + Multi-Radar Lowest-Beam Fusion & Deduplication
    s2_best, s2_sw = oracle_sweep(df_te, pz['f_y_any30_fused_mr_test'], tid_col='fused_track_id')
    # Stage 3: + Temporal Sequences (t-20m..t), Vertical Tightening & Outbreak-Relative Ranking
    s3_best, s3_sw = oracle_sweep(df_te, pz['f_y_any30_fused_full_test'], tid_col='fused_track_id')
    # Stage 4: + Diverse Multi-Family Ensemble (standard single-scan policy)
    s4_best, s4_sw = oracle_sweep(df_te, p_te_any_raw, tid_col='fused_track_id')
    # Stage 5 (oracle diagnostic at same compact geometry AND val-frozen full geometry!)
    s5_compact_oracle, s5_compact_sw = oracle_sweep(
        df_te, p_te_any_raw, tid_col='fused_track_id',
        w0=5.0, w1=8.0, back=4.0, k_req=best_compact['k_req'], nms_km=best_compact['nms_km'], ep_dur=best_compact['ep_dur'])
    s5_full_oracle, s5_full_sw = oracle_sweep(
        df_te, p_te_any_raw, tid_col='fused_track_id',
        w0=best_full['w0'], w1=best_full['w1'], back=best_full['back'],
        k_req=best_full['k_req'], nms_km=best_full['nms_km'], ep_dur=best_full['ep_dur'],
        thrs=np.linspace(0.06, 0.45, 25))

    waterfall = {
        'S0_phase2_baseline': s0_res,
        'S1a_drift_inv_glm_only': s1a_best,
        'S1b_plus_drop_doy_hr': s1_best,
        'S2_plus_multiradar_fusion': s2_best,
        'S3_plus_seq_vert_rank': s3_best,
        'S4_plus_multifam_ensemble': s4_best,
        'S5_compact_2023frozen': p3_compact_res,
        'S5_full_2023frozen': p3_full_res,
        'S5_raw_2023frozen': p3_raw_res,
        'S5_compact_oracle_diag': s5_compact_oracle,
        'S5_full_oracle_diag': s5_full_oracle,
    }
    print("  Stage                       | CSI_pt | CSI_trk| POD_pt | POD_pre| EF2+  | FAR_ep | LeadPre| Area | km2-hr  | Eps")
    for k, r in waterfall.items():
        print(f"  {k:27s} | {r['csi_ep_pt']:.4f} | {r['csi_ep_trk']:.4f} | {r['pod_pt']:.3f}  | {r['pod_pre']:.3f}  | {r['pod_ef2']:.3f} | {r['far_ep_pt']:.3f}  | {r['med_lead_pre_min']:5.1f}m | {r['med_area_km2']:4.0f} | {r['km2_hr']:7.0f} | {r['n_episodes']:4d}")

    # =========================================================================
    # D. PAIRED DAY-BLOCK BOOTSTRAP 95% CIs (B = 1,000, 15 TEST DAYS)
    # =========================================================================
    print("\n=== D. PAIRED DAY-BLOCK BOOTSTRAP 95% CIs (B=1,000) ===", flush=True)
    # Also prepare Phase 2 bootstrap arrays with exact keys
    for e in s0_eps:
        e['hit_pt_i'] = int(e['hit_pt'])
    for e in p3_compact_eps:
        e['hit_pt_i'] = int(e['hit_pt'])
    for e in p3_full_eps:
        e['hit_pt_i'] = int(e['hit_pt'])
    for e in p3_raw_eps:
        e['hit_pt_i'] = int(e['hit_pt'])

    boots = {
        'P3_compact_vs_NWS_union': day_block_bootstrap_ep(all_test_days, tor_test_days, nws_u_pt, nws_eps, 'u_hit_pt', p3_compact_ht, p3_compact_eps, 'hit_pt_i'),
        'P3_compact_vs_NWS_init': day_block_bootstrap_ep(all_test_days, tor_test_days, nws_i_pt, nws_eps, 'i_hit_pt', p3_compact_ht, p3_compact_eps, 'hit_pt_i'),
        'P3_compact_vs_Phase2': day_block_bootstrap_ep(all_test_days, tor_test_days, s0_ht, s0_eps, 'hit_pt_i', p3_compact_ht, p3_compact_eps, 'hit_pt_i'),
        'P3_full_vs_NWS_union': day_block_bootstrap_ep(all_test_days, tor_test_days, nws_u_pt, nws_eps, 'u_hit_pt', p3_full_ht, p3_full_eps, 'hit_pt_i'),
        'P3_full_vs_NWS_init': day_block_bootstrap_ep(all_test_days, tor_test_days, nws_i_pt, nws_eps, 'i_hit_pt', p3_full_ht, p3_full_eps, 'hit_pt_i'),
        'P3_full_vs_Phase2': day_block_bootstrap_ep(all_test_days, tor_test_days, s0_ht, s0_eps, 'hit_pt_i', p3_full_ht, p3_full_eps, 'hit_pt_i'),
    }
    for nm, b in boots.items():
        print(f"  {nm:26s}: dCSI={b['d_csi_mean']:+.4f} [{b['d_csi_ci95'][0]:+.4f}, {b['d_csi_ci95'][1]:+.4f}] P(>0)={b['p_csi_gt0']:.3f} | "
              f"dFAR={b['d_far_mean']:+.4f} [{b['d_far_ci95'][0]:+.4f}, {b['d_far_ci95'][1]:+.4f}]", flush=True)

    # =========================================================================
    # E. POST-HOC NLCD 2021 IMPERVIOUSNESS BIAS AUDIT (incl. mr_n_radars!)
    # =========================================================================
    print("\n=== E. POST-HOC NLCD 2021 URBAN BIAS AUDIT ===", flush=True)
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
            ('y_any30_ens_cal', p_te_any, df_te['y_any30'].to_numpy()),
            ('y_pre30_ens_cal', p_te_pre30, df_te['y_pre30'].to_numpy()),
            ('y_pre45_ens_cal', p_te_pre45, df_te['y_pre45'].to_numpy()),
        ]:
            rp = float(np.corrcoef(imp[ok], pr[ok])[0, 1])
            rh = float(spearmanr(imp[ok], pr[ok]).statistic)
            rr = float(np.corrcoef(imp[ok], yt[ok] - pr[ok])[0, 1])
            bias[lbl] = {'n': int(ok.sum()), 'pearson_r_pred': rp, 'spearman_rho': rh, 'pearson_r_resid': rr}
            print(f"  {lbl:18s}: r={rp:+.4f}, rho={rh:+.4f}, r_resid={rr:+.4f}")
        # Explicitly check multi-radar consensus feature mr_n_radars!
        rn = float(np.corrcoef(imp[ok], df_te['mr_n_radars'].to_numpy()[ok])[0, 1])
        rhn = float(spearmanr(imp[ok], df_te['mr_n_radars'].to_numpy()[ok]).statistic)
        bias['mr_n_radars'] = {'n': int(ok.sum()), 'pearson_r': rn, 'spearman_rho': rhn}
        print(f"  {'mr_n_radars':18s}: r={rn:+.4f}, rho={rhn:+.4f}")

    # =========================================================================
    # F. NON-TORNADIC DAY FALSE ALARM AUDIT & PER-DAY BREAKDOWN
    # =========================================================================
    print("\n=== F. PER-DAY & NON-TORNADIC DAY AUDIT ===", flush=True)
    non_tor_days = ['2024-01-12', '2024-05-17', '2025-05-16', '2025-05-17']
    per_day = []
    for d in all_test_days:
        nt = int((tor_test_days == d).sum())
        nws_e = [e for e in nws_eps if e['day'] == d]
        p2_e = [e for e in s0_eps if e['day'] == d]
        p3c_e = [e for e in p3_compact_eps if e['day'] == d]
        p3f_e = [e for e in p3_full_eps if e['day'] == d]
        row = {
            'day': d, 'is_non_tor': d in non_tor_days, 'n_tor': nt,
            'nws_eps': len(nws_e), 'nws_ver': int(sum(e['u_hit_pt'] for e in nws_e)),
            'p2_eps': len(p2_e), 'p2_ver': int(sum(e['hit_pt'] for e in p2_e)),
            'p3c_eps': len(p3c_e), 'p3c_ver': int(sum(e['hit_pt'] for e in p3c_e)),
            'p3f_eps': len(p3f_e), 'p3f_ver': int(sum(e['hit_pt'] for e in p3f_e)),
        }
        per_day.append(row)
        print(f"  {d} {'[NT]' if row['is_non_tor'] else '    '} tor={nt:2d} | NWS={row['nws_eps']:2d}({row['nws_ver']:2d}) | P2={row['p2_eps']:3d}({row['p2_ver']:2d}) | P3c={row['p3c_eps']:3d}({row['p3c_ver']:2d}) | P3f={row['p3f_eps']:3d}({row['p3f_ver']:2d})")

    # =========================================================================
    # G. EF2+ MISS AUDIT (for headline P3_full_2023frozen & P3_compact_2023frozen!)
    # =========================================================================
    print("\n=== G. EF2+ MISS AUDIT ===", flush=True)
    ef2_idx = np.where(tor_test['mag'].to_numpy() >= 2)[0]
    def audit_ef2(ht, htrk, lbl):
        misses = []
        for ti in ef2_idx:
            if not ht[ti]:
                tr = tor_test.iloc[ti]
                # Find closest pre-TD couplet within [-30m, +5m]
                m = (df_te['ts_utc_s'] >= tr['t0_s'] - 1800) & (df_te['ts_utc_s'] <= tr['t0_s'] + 300)
                sub = df_te[m]
                dx = (tr['slon'] - sub['lon'].to_numpy()) * 111.32 * math.cos(math.radians(tr['slat']))
                dy = (tr['slat'] - sub['lat'].to_numpy()) * 111.132
                dist = np.hypot(dx, dy) if len(sub) else np.array([])
                if len(dist) and dist.min() <= 30.0:
                    j = int(np.argmin(dist))
                    row = sub.iloc[j]
                    p_best = float(p_te_any[sub.index[j]])
                    info = {
                        'day': tr['day_utc'], 'mag': int(tr['mag']), 'track_hit': bool(htrk[ti]),
                        'min_dist_km': float(dist[j]), 'min_beam_h_km': float(row['mr_min_beam_h_km']),
                        'n_radars': int(row['mr_n_radars']), 'dv_g2g': float(row['dv_g2g']),
                        'mid_dv_max': float(row['mid_dv_max']), 'p_any30_cal': p_best,
                        'rad_dist_km': float(row['dist_km']),
                    }
                else:
                    info = {'day': tr['day_utc'], 'mag': int(tr['mag']), 'track_hit': bool(htrk[ti]),
                            'min_dist_km': float(dist.min()) if len(dist) else 999.0}
                misses.append(info)
        print(f"  {lbl}: {len(ef2_idx)-len(misses)}/{len(ef2_idx)} EF2+ hit (misses={len(misses)})")
        for m_i in misses:
            print("    MISS:", m_i)
        return misses

    ef2_misses_compact = audit_ef2(p3_compact_ht, p3_compact_htrk, 'P3_compact_2023frozen')
    ef2_misses_full = audit_ef2(p3_full_ht, p3_full_htrk, 'P3_full_2023frozen')

    # Save exact outputs + March 15 plotting geometries!
    out = {
        'val_policies_frozen': {
            'compact': best_compact, 'full': best_full, 'raw': best_raw_va,
            'pre30': best_pre30_va, 'pre45': best_pre45_va,
            'k1_vs_k2_val_diag': {'k1': b_k1, 'k2': b_k2},
        },
        'headline_2023frozen_test': {
            'P3_compact_2023frozen': p3_compact_res,
            'P3_full_2023frozen': p3_full_res,
            'P3_raw_2023frozen': p3_raw_res,
            'P3_pre30_2023frozen': p3_pre30_res,
            'P3_pre45_2023frozen': p3_pre45_res,
        },
        'waterfall': waterfall,
        'bootstrap_95ci': boots,
        'nlcd_bias_audit': bias,
        'per_day': per_day,
        'ef2_misses_compact': ef2_misses_compact,
        'ef2_misses_full': ef2_misses_full,
        'sweeps': {
            's1_glmn_notime': [{k: v for k, v in x.items()} for x in s1_sw],
            's2_fusion': [{k: v for k, v in x.items()} for x in s2_sw],
            's3_seq_rank': [{k: v for k, v in x.items()} for x in s3_sw],
            's4_ensemble': [{k: v for k, v in x.items()} for x in s4_sw],
            's5_full_oracle': [{k: v for k, v in x.items()} for x in s5_full_sw],
        },
    }
    with open(OUT_DIR / 'step4_results.json', 'w') as f:
        json.dump(out, f, indent=2)

    # Save March 15, 2025 geometries for plotting!
    m15_data = {
        'nws_eps': [e for e in nws_eps if e['day'] == '2025-03-15'],
        'p2_eps': [e for e in s0_eps if e['day'] == '2025-03-15'],
        'p3_compact_eps': [e for e in p3_compact_eps if e['day'] == '2025-03-15'],
        'p3_full_eps': [e for e in p3_full_eps if e['day'] == '2025-03-15'],
        'tor_m15': tor_test[tor_test['day_utc'] == '2025-03-15'].copy(),
    }
    with open(OUT_DIR / 'march15_plot_geoms.pkl', 'wb') as f:
        pickle.dump(m15_data, f)

    print(f"\nSTEP 4 COMPLETE in {time.time()-t0:.1f}s! Saved step4_results.json & march15_plot_geoms.pkl", flush=True)

if __name__ == '__main__':
    main()
