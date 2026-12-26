"""
TorCast v2 -- Phase 7A: Forensic Audit & Diagnostics (STRICTLY 2021-2023 ONLY!)
ZERO 2024-2025 data loaded, touched, tuned, or evaluated.
"""
import json, math, pickle, sys, time, warnings
from pathlib import Path
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.ops import unary_union
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, '/workspace/tornado-research/torcast_v2_phase3/scripts')
import step4_policy_eval_bootstrap as s4
sys.path.insert(0, '/workspace/tornado-research/torcast_v2_phase5/scripts')
from step4_svs_policy_p5 import apply_hysteresis_mask, full_6metric_bootstrap
sys.path.insert(0, '/workspace/tornado-research/torcast_v2_phase6/scripts')
import step2_loyo_policy_p6 as p6

P2_CACHE = Path('/workspace/tornado-research/torcast_v2_phase2/cache')
P5_CACHE = Path('/workspace/tornado-research/torcast_v2_phase5/cache')
P6_CACHE = Path('/workspace/tornado-research/torcast_v2_phase6/cache')
P7_DIR = Path('/workspace/tornado-research/torcast_v2_phase7')

def csi_of(pod, far):
    if pod <= 0 or far >= 1: return 0.0
    return float(1.0 / (1.0 / pod + 1.0 / (1.0 - far) - 1.0))

def evaluate_audited(df_sub, probs, tor_target_gdf, spc_all_gdf, hour_cov_union, pol,
                     adaptive=True, fix_stride=True, causal_ep_verify=True,
                     causal_km2hr=True, merge_km_override=None, merge_ovl_override=None,
                     ep_dur_override=None):
    horizon_min = 30
    tid_col = 'fused_track_id'
    thr_e, thr_c, thr_i = pol['thr_e'], pol['thr_c'], pol['thr_i']
    k_req = int(pol['k_req'])
    w0, w1, back_km = pol['w0'], pol['w1'], pol['back_km']
    len_scale = pol['len_scale']; slow_cap_km = pol['slow_cap_km']; lat_tight = pol['lat_tight']
    ep_dur_min = float(ep_dur_override if ep_dur_override is not None else pol['ep_dur'])
    max_life_min = 90.0; ep_gap_min = 15.0; dedup_km = 15.0
    merge_ovl = float(merge_ovl_override if merge_ovl_override is not None else pol['merge_ovl'])
    merge_km = float(merge_km_override if merge_km_override is not None else pol['merge_km'])
    merge_qlcs_mult = float(pol['merge_qlcs_mult'])

    fire = apply_hysteresis_mask(df_sub, probs, tid_col, thr_e, thr_c, thr_i,
                                 k_req=k_req, max_hyst_gap_s=660.0, nms_km=0.0)
    iss = df_sub[fire].copy().sort_values([tid_col, 'ts_utc_s']).reset_index(drop=True)
    if len(iss) == 0:
        return dict(n_cones=0, n_episodes=0, pod_pt=0.0, pod_pre=0.0, pod_trk=0.0, pod_ef2=0.0,
                    far_ep_pt=1.0, far_ep_trk=1.0, csi_ep_pt=0.0, csi_ep_trk=0.0, km2_hr=0.0,
                    med_area_km2=0.0, med_union_km2=0.0, med_lead_pre_min=0.0,
                    eps=[], tor_hit_pt=np.zeros(len(tor_target_gdf), bool),
                    tor_lead_pre=np.full(len(tor_target_gdf), np.nan), km_by_day={})

    la_v = iss['lat'].to_numpy(np.float64); lo_v = iss['lon'].to_numpy(np.float64)
    ux_v = iss['ux'].to_numpy(np.float64); uy_v = iss['uy'].to_numpy(np.float64)
    Lb_v = iss['L_30'].to_numpy(np.float64)
    sp_v = np.nan_to_num(iss['fused_spd_ms'].to_numpy(np.float64), nan=17.5)
    nr_v = np.nan_to_num(iss['mr_n_radars'].to_numpy(np.float64), nan=1.0)
    kd_v = np.nan_to_num(iss['mr_max_kdp'].to_numpy(np.float64), nan=0.0)
    mv_v = np.nan_to_num(iss['mr_max_mid_dv'].to_numpy(np.float64), nan=0.0)

    polys_4326 = [
        p6.build_adaptive_cone_4326(la_v[i], lo_v[i], ux_v[i], uy_v[i], Lb_v[i],
                                    w0, w1, back_km, sp_v[i], nr_v[i], kd_v[i], mv_v[i],
                                    len_scale, slow_cap_km, lat_tight, adaptive)
        for i in range(len(iss))
    ]
    polys_5070 = gpd.GeoSeries(polys_4326, crs='EPSG:4326').to_crs('EPSG:5070').values
    iss['poly'] = polys_5070
    iss['cone_idx'] = np.arange(len(iss))
    med_area = float(np.median([p.area / 1e6 for p in polys_5070]))

    iss_t = iss['ts_utc_s'].to_numpy(np.float64)
    iss_p = polys_5070
    all_t0 = spc_all_gdf['t0_s'].to_numpy(); all_t1 = spc_all_gdf['t1_s'].to_numpy()
    all_pt = spc_all_gdf['pt_5070'].values; all_trk = spc_all_gdf['trk_5070'].values

    cone_hit_pt = np.zeros(len(iss), dtype=bool)
    cone_hit_trk = np.zeros(len(iss), dtype=bool)
    for ci in range(len(iss)):
        tc = iss_t[ci]
        cand = np.where((all_t1 >= tc) & (all_t0 <= tc + horizon_min * 60.0))[0]
        if len(cand):
            pc = iss_p[ci]
            for k in cand:
                if pc.intersects(all_trk[k]):
                    cone_hit_trk[ci] = True
                    if pc.intersects(all_pt[k]):
                        cone_hit_pt[ci] = True
                        break
            if cone_hit_trk[ci] and not cone_hit_pt[ci]:
                for k in cand:
                    if pc.intersects(all_pt[k]):
                        cone_hit_pt[ci] = True
                        break

    ep_rows = []
    gap_lim = ep_gap_min * 60.0
    dur_lim = min(ep_dur_min, max_life_min) * 60.0
    life_cap = max_life_min * 60.0
    for tid, g in iss.groupby(tid_col, sort=False):
        ts_a = g['ts_utc_s'].to_numpy(np.float64)
        pl_a = g['poly'].values
        ci_a = g['cone_idx'].to_numpy()
        la_a = g['lat'].to_numpy(np.float64); lo_a = g['lon'].to_numpy(np.float64)
        dy_a = g['day'].to_numpy()
        ql_a = g['sm_qlcs_lin'].to_numpy(np.float64)
        es = 0
        for i in range(1, len(g) + 1):
            split_here = (i == len(g))
            if not split_here:
                if (ts_a[i] - ts_a[i - 1]) > gap_lim or (ts_a[i] - ts_a[es]) > dur_lim:
                    split_here = True
            if split_here:
                t_iss = float(ts_a[es])
                t_exp = min(float(ts_a[i - 1]) + horizon_min * 60.0, t_iss + life_cap)
                u_p = unary_union(pl_a[es:i]) if (fix_stride or (i - es) <= 12) else unary_union(pl_a[es:i:2])
                ep_rows.append({
                    'track_id': str(tid), 'day': str(dy_a[es]), 'yr': str(dy_a[es])[:4],
                    't_iss': t_iss, 't_exp': t_exp, 'n_cones': i - es,
                    'lat': float(la_a[es]), 'lon': float(lo_a[es]),
                    'qlcs': float(np.mean(ql_a[es:i])),
                    'union_poly': u_p, 'cone_idxs': ci_a[es:i].tolist(),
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
                if e['t_iss'] > k['t_exp'] or k['day'] != e['day']: continue
                if (e['t_iss'] - k['t_iss']) > life_cap - 300.0: continue
                do_m = False
                dx = (e['lon'] - k['lon']) * c_lon
                dy = (e['lat'] - k['lat']) * 111.132
                if (dx * dx + dy * dy) <= eff_km2: do_m = True
                if (not do_m) and merge_ovl > 0.0 and e['union_poly'].intersects(k['union_poly']):
                    inter_a = e['union_poly'].intersection(k['union_poly']).area
                    if (inter_a / min(ea, max(k['union_poly'].area, 1.0))) >= merge_ovl: do_m = True
                if do_m:
                    k['t_exp'] = min(max(k['t_exp'], e['t_exp']), k['t_iss'] + life_cap)
                    k['union_poly'] = k['union_poly'].union(e['union_poly'])
                    k['n_cones'] += e['n_cones']
                    k['cone_idxs'].extend(e['cone_idxs'])
                    merged = True; break
        elif dedup_km > 0:
            for k in reversed(kept_eps[-40:]):
                if e['t_iss'] - k['t_exp'] > 0: continue
                if abs(e['t_iss'] - k['t_iss']) <= 900.0:
                    dx = (e['lon'] - k['lon']) * c_lon; dy = (e['lat'] - k['lat']) * 111.132
                    if dx * dx + dy * dy <= dd2:
                        k['t_exp'] = max(k['t_exp'], e['t_exp'])
                        k['union_poly'] = k['union_poly'].union(e['union_poly'])
                        k['n_cones'] += e['n_cones']
                        k['cone_idxs'].extend(e['cone_idxs'])
                        merged = True; break
        if not merged: kept_eps.append(e)

    km2_hr = 0.0; km_by_day = {}
    if hour_cov_union:
        if causal_km2hr:
            bins = {}
            iss_days = iss['day'].to_numpy().astype(str)
            for ci in range(len(iss)):
                tc = iss_t[ci]
                s0 = int(tc // 600) * 600
                s1 = int((tc + horizon_min * 60.0 - 1) // 600) * 600 + 600
                dy_s = iss_days[ci]
                for s in range(s0, s1, 600):
                    if tc <= s + 300.0 <= tc + horizon_min * 60.0:
                        bins.setdefault(s, (dy_s, []))[1].append(ci)
            for s, (dy_s, cis) in bins.items():
                hg = hour_cov_union.get(pd.Timestamp((s // 3600) * 3600, unit='s', tz='UTC'))
                if hg is None: continue
                ug = unary_union([iss_p[ci] for ci in cis])
                dk = (ug.intersection(hg).area / 1e6) * (10.0 / 60.0)
                km2_hr += dk; km_by_day[dy_s] = km_by_day.get(dy_s, 0.0) + dk
        else:
            ep_by_10m = {}
            for ei, e in enumerate(kept_eps):
                for s in range(int(e['t_iss'] // 600) * 600, int(e['t_exp'] // 600) * 600, 600):
                    ep_by_10m.setdefault(s, (e['day'], []))[1].append(ei)
            for s, (dy_s, eis) in ep_by_10m.items():
                hg = hour_cov_union.get(pd.Timestamp((s // 3600) * 3600, unit='s', tz='UTC'))
                if hg is None: continue
                ug = unary_union([kept_eps[ei]['union_poly'] for ei in eis])
                dk = (ug.intersection(hg).area / 1e6) * (10.0 / 60.0)
                km2_hr += dk; km_by_day[dy_s] = km_by_day.get(dy_s, 0.0) + dk

    ep_hit_pt = np.zeros(len(kept_eps), dtype=bool)
    ep_hit_trk = np.zeros(len(kept_eps), dtype=bool)
    ep_retro_only = 0
    for ei, e in enumerate(kept_eps):
        cand = np.where((all_t1 >= e['t_iss']) & (all_t0 <= e['t_exp']))[0]
        leg_pt = False; leg_trk = False
        if len(cand):
            up = e['union_poly']
            for k in cand:
                if up.intersects(all_trk[k]):
                    leg_trk = True
                    if up.intersects(all_pt[k]):
                        leg_pt = True; break
            if leg_trk and not leg_pt:
                for k in cand:
                    if up.intersects(all_pt[k]):
                        leg_pt = True; break
        c_idxs = e['cone_idxs']
        c_pt = bool(cone_hit_pt[c_idxs].any())
        c_trk = bool(cone_hit_trk[c_idxs].any())
        if leg_pt and not c_pt: ep_retro_only += 1
        ep_hit_pt[ei] = c_pt if causal_ep_verify else leg_pt
        ep_hit_trk[ei] = c_trk if causal_ep_verify else leg_trk
        e['hit_pt'] = bool(ep_hit_pt[ei]); e['hit_trk'] = bool(ep_hit_trk[ei])
        e['leg_hit_pt'] = bool(leg_pt); e['causal_hit_pt'] = bool(c_pt)

    n_tor = len(tor_target_gdf)
    tor_hit_pt = np.zeros(n_tor, dtype=bool); tor_hit_pre = np.zeros(n_tor, dtype=bool); tor_hit_trk = np.zeros(n_tor, dtype=bool)
    leads_pre = []; tor_lead_pre = np.full(n_tor, np.nan, dtype=np.float64)
    te_t0 = tor_target_gdf['t0_s'].to_numpy(); te_t1 = tor_target_gdf['t1_s'].to_numpy()
    te_pt = tor_target_gdf['pt_5070'].values; te_trk = tor_target_gdf['trk_5070'].values
    te_mag = tor_target_gdf['mag'].to_numpy()
    for ti in range(n_tor):
        cand_c = np.where((iss_t <= te_t1[ti]) & (iss_t + horizon_min * 60.0 >= te_t0[ti]))[0]
        if len(cand_c) == 0: continue
        best_ld_pt = None; hit_trk = False
        for ci in cand_c:
            p = iss_p[ci]
            if p.intersects(te_trk[ti]):
                hit_trk = True
                if p.intersects(te_pt[ti]):
                    ld = (te_t0[ti] - iss_t[ci]) / 60.0
                    if best_ld_pt is None or ld > best_ld_pt: best_ld_pt = ld
        tor_hit_trk[ti] = hit_trk
        if best_ld_pt is not None:
            tor_hit_pt[ti] = True
            if best_ld_pt > 0:
                tor_hit_pre[ti] = True; leads_pre.append(best_ld_pt); tor_lead_pre[ti] = best_ld_pt

    pod_pt = float(tor_hit_pt.mean()); pod_pre = float(tor_hit_pre.mean()); pod_trk = float(tor_hit_trk.mean())
    pod_ef2 = float(tor_hit_pt[te_mag >= 2].mean()) if (te_mag >= 2).any() else 0.0
    far_ep_pt = float(1.0 - ep_hit_pt.mean()) if kept_eps else 1.0
    far_ep_trk = float(1.0 - ep_hit_trk.mean()) if kept_eps else 1.0
    n_cones_gt12 = sum(1 for e in ep_rows if e['n_cones'] > 12)
    return dict(
        n_cones=int(len(iss)), n_episodes=int(len(kept_eps)),
        n_ep_hit_pt=int(ep_hit_pt.sum()), n_ep_retro_only=int(ep_retro_only),
        n_ep_gt12_cones=int(n_cones_gt12),
        n_tor_hit_pt=int(tor_hit_pt.sum()), n_tor_hit_pre=int(tor_hit_pre.sum()),
        n_tor_hit_trk=int(tor_hit_trk.sum()),
        pod_pt=pod_pt, pod_pre=pod_pre, pod_trk=pod_trk, pod_ef2=pod_ef2,
        far_ep_pt=far_ep_pt, far_ep_trk=far_ep_trk,
        csi_ep_pt=csi_of(pod_pt, far_ep_pt), csi_ep_pre=csi_of(pod_pre, far_ep_pt),
        csi_ep_trk=csi_of(pod_trk, far_ep_trk),
        km2_hr=float(km2_hr), med_area_km2=med_area,
        med_union_km2=float(np.median([e['union_poly'].area / 1e6 for e in kept_eps])) if kept_eps else 0.0,
        med_lead_pre_min=float(np.median(leads_pre)) if leads_pre else 0.0,
        eps=kept_eps, tor_hit_pt=tor_hit_pt, tor_lead_pre=tor_lead_pre, km_by_day=km_by_day,
    )

def paired_day_bootstrap_full(days_all, tor_days, tor_mag, th_a, ep_a, ld_a, km_a,
                              th_b, ep_b, ld_b, km_b, B=2000, seed=42):
    rng = np.random.default_rng(seed)
    uniq = np.array(sorted(days_all))
    t_idx = {d: np.where(tor_days == d)[0] for d in uniq}
    ef2_mask = (tor_mag >= 2)
    t2_idx = {d: np.where((tor_days == d) & ef2_mask)[0] for d in uniq}
    ea = {d: [int(e['hit_pt']) for e in ep_a if e['day'] == d] for d in uniq}
    eb = {d: [int(e['hit_pt']) for e in ep_b if e['day'] == d] for d in uniq}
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
        csi = csi_of(pod, far)
        all_ld = np.concatenate([ld[t_idx[d]] for d in sd]) if nt > 0 else np.array([])
        all_ld = all_ld[np.isfinite(all_ld)]
        med_ld = float(np.median(all_ld)) if len(all_ld) else 0.0
        tot_km = float(sum(km.get(d, 0.0) for d in sd))
        return csi, far, pod, pod2, med_ld, tot_km
    obs_a = calc(uniq, th_a, ea, ld_a, km_a)
    obs_b = calc(uniq, th_b, eb, ld_b, km_b)
    obs_diff = [obs_b[k] - obs_a[k] for k in range(6)]
    boots = np.zeros((B, 6), dtype=np.float64)
    for b in range(B):
        sd = rng.choice(uniq, size=len(uniq), replace=True)
        a = calc(sd, th_a, ea, ld_a, km_a); bv = calc(sd, th_b, eb, ld_b, km_b)
        for k in range(6): boots[b, k] = bv[k] - a[k]
    names = ['csi', 'far', 'pod', 'ef2_pod', 'med_lead_pre_min', 'km2_hr']
    out = {}
    for k, nm in enumerate(names):
        arr = boots[:, k]; arr = arr[np.isfinite(arr)]
        p_pos = float((arr > 0).mean()); p_neg = float((arr < 0).mean())
        p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))
        centered = arr - obs_diff[k]
        p_two_centered = float((np.abs(centered) >= abs(obs_diff[k])).mean())
        out[nm] = {
            'obs_a': float(obs_a[k]), 'obs_b': float(obs_b[k]),
            'obs_diff': float(obs_diff[k]), 'boot_mean': float(arr.mean()),
            'boot_bias': float(arr.mean() - obs_diff[k]),
            'ci95': [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
            'boot_frac_gt0': p_pos, 'p_two_sided_perc': p_two,
            'p_two_sided_centered': p_two_centered,
        }
    return out

def cohen_d_and_boot_auc(x_pos, x_neg, d_pos, d_neg, B=1000, seed=42):
    m1 = np.isfinite(x_pos); m0 = np.isfinite(x_neg)
    xp, xn = x_pos[m1], x_neg[m0]; dp, dn = d_pos[m1], d_neg[m0]
    if len(xp) < 10 or len(xn) < 10: return None
    sp = math.sqrt(0.5 * (np.var(xp, ddof=1) + np.var(xn, ddof=1)))
    cd = float((np.mean(xp) - np.mean(xn)) / sp) if sp > 1e-12 else 0.0
    y = np.concatenate([np.ones(len(xp)), np.zeros(len(xn))]); x = np.concatenate([xp, xn])
    try: auc = float(roc_auc_score(y, x))
    except Exception: return None
    rng = np.random.default_rng(seed)
    ud = np.unique(np.concatenate([dp, dn]))
    p_by_d = {d: xp[dp == d] for d in ud}; n_by_d = {d: xn[dn == d] for d in ud}
    aucs, cds = [], []
    for _ in range(B):
        sd = rng.choice(ud, size=len(ud), replace=True)
        bp = np.concatenate([p_by_d[d] for d in sd if len(p_by_d[d])])
        bn = np.concatenate([n_by_d[d] for d in sd if len(n_by_d[d])])
        if len(bp) < 5 or len(bn) < 5: continue
        aucs.append(roc_auc_score(np.concatenate([np.ones(len(bp)), np.zeros(len(bn))]), np.concatenate([bp, bn])))
        bsp = math.sqrt(0.5 * (np.var(bp, ddof=1) + np.var(bn, ddof=1)))
        cds.append((np.mean(bp) - np.mean(bn)) / bsp if bsp > 1e-12 else 0.0)
    if len(aucs) < 50: return None
    return {
        'n_pos': int(len(xp)), 'n_neg': int(len(xn)),
        'med_pos': float(np.median(xp)), 'med_neg': float(np.median(xn)),
        'cohen_d': cd, 'cd_ci95': [float(np.percentile(cds, 2.5)), float(np.percentile(cds, 97.5))],
        'auc': auc, 'auc_ci95': [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))],
    }

def main():
    t0 = time.time()
    print("=== TorCast v2 Phase 7A: Forensic Audit & Diagnostics (2021-2023 ONLY) ===", flush=True)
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
    print(f"Loaded {len(pre_days)} days, {len(tor_pre)} tornadoes (EF2+={(tor_pre['mag']>=2).sum()})", flush=True)

    df = pd.read_parquet(P5_CACHE / 'fused_storms_p5.parquet')
    df = df[df['split'].isin(['train', 'val'])].copy().reset_index(drop=True)
    assert df['day'].str.slice(0, 4).isin(['2021', '2022', '2023']).all()
    z = np.load(P6_CACHE / 'preds_p6.npz', allow_pickle=True)
    assert np.array_equal(df['day'].to_numpy().astype(str), z['pre_days'])
    p_cal = z['p6_y_any30_oof_cal'].astype(np.float64)
    df['p_cal'] = p_cal
    df['p_pre30'] = z['p6_y_pre30_oof_cal'].astype(np.float64)
    df['p_pre45'] = z['p6_y_pre45_oof_cal'].astype(np.float64)
    df['yr'] = df['day'].str.slice(0, 4).astype(int)
    pol_hl = json.load(open(P6_CACHE / 'step2_results.json'))['loyo_policies_frozen']['P6_Headline']

    # 1. EVALUATOR & BOOTSTRAP AUDIT
    print("--- 1. Evaluator & Bootstrap Audit ---", flush=True)
    ev_legacy = evaluate_audited(df, p_cal, tor_pre, spc_pre, pre_hcov, pol_hl, True, False, False, False)
    ev_stride = evaluate_audited(df, p_cal, tor_pre, spc_pre, pre_hcov, pol_hl, True, True, False, False)
    ev_causal = evaluate_audited(df, p_cal, tor_pre, spc_pre, pre_hcov, pol_hl, True, True, True, True)
    ev_fx_legacy = evaluate_audited(df, p_cal, tor_pre, spc_pre, pre_hcov, pol_hl, False, False, False, False)
    ev_fx_causal = evaluate_audited(df, p_cal, tor_pre, spc_pre, pre_hcov, pol_hl, False, True, True, True)

    agg_sens = []
    for mkm, movl in [(0.0, 0.0), (15.0, 0.0), (25.0, 0.22), (32.0, 0.22), (40.0, 0.22)]:
        e_m = evaluate_audited(df, p_cal, tor_pre, spc_pre, pre_hcov, pol_hl, False, True, True, True,
                               merge_km_override=mkm, merge_ovl_override=movl)
        agg_sens.append({'merge_km': mkm, 'merge_ovl': movl, 'n_episodes': e_m['n_episodes'],
                         'pod_pt': e_m['pod_pt'], 'far_ep_pt': e_m['far_ep_pt'],
                         'csi_ep_pt': e_m['csi_ep_pt'], 'csi_ep_trk': e_m['csi_ep_trk'], 'km2_hr': e_m['km2_hr']})

    tor_days = tor_pre['day_utc'].to_numpy().astype(str); tor_mag = tor_pre['mag'].to_numpy()
    boot_rec = paired_day_bootstrap_full(
        pre_days, tor_days, tor_mag, ev_causal['tor_hit_pt'], ev_causal['eps'], ev_causal['tor_lead_pre'], ev_causal['km_by_day'],
        ev_fx_causal['tor_hit_pt'], ev_fx_causal['eps'], ev_fx_causal['tor_lead_pre'], ev_fx_causal['km_by_day'], B=2000, seed=42)
    boot_leg = full_6metric_bootstrap(
        pre_days, tor_days, tor_mag, ev_legacy['tor_hit_pt'], ev_legacy['eps'], 'hit_pt', ev_legacy['tor_lead_pre'], ev_legacy['km_by_day'],
        ev_fx_legacy['tor_hit_pt'], ev_fx_legacy['eps'], 'hit_pt', ev_fx_legacy['tor_lead_pre'], ev_fx_legacy['km_by_day'], B=2000, seed=42)
    strip_ev = lambda e: {k: v for k, v in e.items() if k not in ('eps', 'tor_hit_pt', 'tor_lead_pre', 'km_by_day')}

    print("Legacy HL:", f"CSI={ev_legacy['csi_ep_pt']:.4f} POD={ev_legacy['pod_pt']:.4f} FAR={ev_legacy['far_ep_pt']:.4f} km2hr={ev_legacy['km2_hr']:,.0f} retro={ev_legacy['n_ep_retro_only']} gt12={ev_legacy['n_ep_gt12_cones']}")
    print("Stride HL:", f"CSI={ev_stride['csi_ep_pt']:.4f} POD={ev_stride['pod_pt']:.4f} FAR={ev_stride['far_ep_pt']:.4f} km2hr={ev_stride['km2_hr']:,.0f} retro={ev_stride['n_ep_retro_only']}")
    print("Causal HL:", f"CSI={ev_causal['csi_ep_pt']:.4f} POD={ev_causal['pod_pt']:.4f} FAR={ev_causal['far_ep_pt']:.4f} km2hr={ev_causal['km2_hr']:,.0f}")
    print("Legacy FX:", f"CSI={ev_fx_legacy['csi_ep_pt']:.4f} POD={ev_fx_legacy['pod_pt']:.4f} FAR={ev_fx_legacy['far_ep_pt']:.4f} km2hr={ev_fx_legacy['km2_hr']:,.0f} retro={ev_fx_legacy['n_ep_retro_only']}")
    print("Causal FX:", f"CSI={ev_fx_causal['csi_ep_pt']:.4f} POD={ev_fx_causal['pod_pt']:.4f} FAR={ev_fx_causal['far_ep_pt']:.4f} km2hr={ev_fx_causal['km2_hr']:,.0f}")
    print('Boot rec (FX-HL causal CSI):', boot_rec['csi'])
    print('Boot leg (FX-HL legacy d_csi):', boot_leg['d_csi'])

    # 2. FIXED-LEAD PARENT-STORM MISS DECOMPOSITION
    print("--- 2. Fixed-Lead Parent-Storm Miss Decomposition ---", flush=True)
    fire_hl = apply_hysteresis_mask(df, p_cal, 'fused_track_id', pol_hl['thr_e'], pol_hl['thr_c'], pol_hl['thr_i'],
                                    k_req=pol_hl['k_req'], max_hyst_gap_s=660.0, nms_km=0.0)
    pts_5070 = gpd.GeoSeries(gpd.points_from_xy(df['lon'], df['lat']), crs='EPSG:4326').to_crs('EPSG:5070')
    ox = pts_5070.x.to_numpy(); oy = pts_5070.y.to_numpy()
    ots = df['ts_utc_s'].to_numpy(np.float64); otids = df['fused_track_id'].to_numpy()
    oux = np.nan_to_num(df['ux'].to_numpy(np.float64), nan=0.8)
    ouy = np.nan_to_num(df['uy'].to_numpy(np.float64), nan=0.6)
    ospd = np.nan_to_num(df['fused_spd_ms'].to_numpy(np.float64), nan=17.5)

    iss_idx = np.where(fire_hl)[0]; iss_ts = ots[iss_idx]
    la_i = df['lat'].to_numpy()[iss_idx]; lo_i = df['lon'].to_numpy()[iss_idx]
    ux_i = df['ux'].to_numpy()[iss_idx]; uy_i = df['uy'].to_numpy()[iss_idx]
    Lb_i = df['L_30'].to_numpy()[iss_idx]; sp_i = np.nan_to_num(df['fused_spd_ms'].to_numpy()[iss_idx], nan=17.5)
    nr_i = np.nan_to_num(df['mr_n_radars'].to_numpy()[iss_idx], nan=1.0)
    kd_i = np.nan_to_num(df['mr_max_kdp'].to_numpy()[iss_idx], nan=0.0)
    mv_i = np.nan_to_num(df['mr_max_mid_dv'].to_numpy()[iss_idx], nan=0.0)
    g_hl = [p6.build_adaptive_cone_4326(la_i[i], lo_i[i], ux_i[i], uy_i[i], Lb_i[i],
            pol_hl['w0'], pol_hl['w1'], pol_hl['back_km'], sp_i[i], nr_i[i], kd_i[i], mv_i[i],
            pol_hl['len_scale'], pol_hl['slow_cap_km'], pol_hl['lat_tight'], True) for i in range(len(iss_idx))]
    cones_hl = gpd.GeoSeries(g_hl, crs='EPSG:4326').to_crs('EPSG:5070').values

    idx_by_day = {d: np.where(df['day'].to_numpy() == d)[0] for d in pre_days}
    idx_by_tid = {}
    for i, tid in enumerate(otids): idx_by_tid.setdefault(tid, []).append(i)
    for tid in idx_by_tid:
        arr = np.array(idx_by_tid[tid], dtype=np.int64)
        idx_by_tid[tid] = arr[np.argsort(ots[arr])]

    parent_info = []
    for ti in range(len(tor_pre)):
        tr = tor_pre.iloc[ti]; t0_s = float(tr['t0_s'])
        px, py = tr['pt_5070'].x, tr['pt_5070'].y; day_s = str(tr['day_utc'])
        didx = idx_by_day.get(day_s, np.array([], dtype=np.int64))
        parent_tid = None; parent_anchor_idx = None; anchor_d_km = np.nan
        for (a, b, rlim) in [(t0_s - 600, t0_s + 300, 20.0), (t0_s - 1800, t0_s + 300, 25.0)]:
            if len(didx) == 0: break
            m = (ots[didx] >= a) & (ots[didx] <= b)
            if not m.any(): continue
            cand = didx[m]; ds = np.hypot(ox[cand] - px, oy[cand] - py) / 1000.0; j = np.argmin(ds)
            if ds[j] <= rlim:
                parent_anchor_idx = int(cand[j]); parent_tid = otids[parent_anchor_idx]; anchor_d_km = float(ds[j]); break
        if parent_tid is not None:
            tarr = idx_by_tid[parent_tid]; pre_t = tarr[ots[tarr] <= t0_s + 300]
            if len(pre_t) >= 2:
                mv_x = float(np.nanmedian(oux[pre_t])); mv_y = float(np.nanmedian(ouy[pre_t]))
                nm = math.hypot(mv_x, mv_y)
                if nm > 1e-3: mv_x /= nm; mv_y /= nm
                mv_spd = float(np.clip(np.nanmedian(ospd[pre_t]), 5.0, 35.0))
            else:
                mv_x, mv_y = float(oux[parent_anchor_idx]), float(ouy[parent_anchor_idx])
                mv_spd = float(np.clip(ospd[parent_anchor_idx], 5.0, 35.0))
        else:
            mv_x, mv_y, mv_spd = 0.8, 0.6, 17.5
        parent_info.append({'ti': ti, 'parent_tid': parent_tid, 'anchor_idx': parent_anchor_idx,
                            'anchor_d_km': anchor_d_km, 'mv_x': mv_x, 'mv_y': mv_y, 'mv_spd': mv_spd,
                            'hit_hl': bool(ev_causal['tor_hit_pt'][ti]), 'hit_fx': bool(ev_fx_causal['tor_hit_pt'][ti])})

    horizons = [30, 20, 15, 10, 5, 0]
    hl_miss_tis = [pi['ti'] for pi in parent_info if not pi['hit_hl']]
    horizon_tables = {}
    for H in horizons:
        counts = {'a_unobserved_or_unextracted': 0, 'b_tracking_loss_id_switch': 0,
                  'c_persistence_suppressed': 0, 'd_low_classifier_score': 0, 'e_issued_spatial_displacement': 0}
        counts_all = {k: 0 for k in counts}
        counts_all['f_issued_and_would_hit_pt'] = 0
        for pi in parent_info:
            ti = pi['ti']; tr = tor_pre.iloc[ti]; t0_s = float(tr['t0_s']); t_eval = t0_s - H * 60.0
            px, py = tr['pt_5070'].x, tr['pt_5070'].y; day_s = str(tr['day_utc'])
            exp_x = px - pi['mv_x'] * pi['mv_spd'] * (H * 60.0)
            exp_y = py - pi['mv_y'] * pi['mv_spd'] * (H * 60.0)
            pt_idx = None
            if pi['parent_tid'] is not None:
                tarr = idx_by_tid[pi['parent_tid']]
                mw = (ots[tarr] >= t_eval - 180.0) & (ots[tarr] <= t_eval + 180.0)
                if mw.any():
                    cand = tarr[mw]; pt_idx = int(cand[np.argmin(np.abs(ots[cand] - t_eval))])
            if pt_idx is not None:
                if fire_hl[pt_idx]:
                    pos_i = np.searchsorted(iss_idx, pt_idx)
                    if pos_i < len(iss_idx) and iss_idx[pos_i] == pt_idx and cones_hl[pos_i].intersects(tr['pt_5070']):
                        cat = 'f_issued_and_would_hit_pt'
                    else:
                        cat = 'e_issued_spatial_displacement'
                elif p_cal[pt_idx] >= pol_hl['thr_e']:
                    cat = 'c_persistence_suppressed'
                else:
                    cat = 'd_low_classifier_score'
            else:
                didx = idx_by_day.get(day_s, np.array([], dtype=np.int64))
                other_found = False
                if len(didx):
                    mw = (ots[didx] >= t_eval - 180.0) & (ots[didx] <= t_eval + 180.0)
                    if mw.any():
                        cand = didx[mw]
                        if (np.hypot(ox[cand] - exp_x, oy[cand] - exp_y) / 1000.0).min() <= 15.0:
                            other_found = True
                cat = 'b_tracking_loss_id_switch' if other_found else 'a_unobserved_or_unextracted'
            counts_all[cat] += 1
            if not pi['hit_hl']:
                counts[cat if cat in counts else 'e_issued_spatial_displacement'] += 1
        horizon_tables[f'H_{H:02d}m'] = {'misses_111': counts, 'all_299': counts_all}

    pretd_miss_modes = {'a_no_parent_in_pre30': 0, 'b_tracking_fragmented_only': 0,
                        'c_persistence_suppressed_only': 0, 'd_low_classifier_score': 0,
                        'e_spatial_displacement_track_hit': 0, 'e_spatial_displacement_off_path': 0,
                        'e_hit_only_after_td': 0}
    for pi in parent_info:
        if pi['hit_hl']: continue
        ti = pi['ti']; tr = tor_pre.iloc[ti]; t0_s = float(tr['t0_s']); t1_s = float(tr['t1_s'])
        c_any_pre = np.where((iss_ts >= t0_s - 1800.0) & (iss_ts <= t0_s))[0]
        c_any_dur = np.where((iss_ts > t0_s) & (iss_ts <= t1_s))[0]
        hit_trk_pre = any(cones_hl[ci].intersects(tr['trk_5070']) for ci in c_any_pre)
        hit_pt_post = any(cones_hl[ci].intersects(tr['pt_5070']) for ci in c_any_dur)
        near_cone_pre = any(cones_hl[ci].distance(tr['pt_5070']) <= 15000.0 for ci in c_any_pre)
        if pi['parent_tid'] is None: mode = 'a_no_parent_in_pre30'
        else:
            tarr = idx_by_tid[pi['parent_tid']]
            pre_rows = tarr[(ots[tarr] >= t0_s - 1800.0) & (ots[tarr] <= t0_s)]
            if len(pre_rows) == 0: mode = 'b_tracking_fragmented_only'
            elif fire_hl[pre_rows].any(): mode = 'e_spatial_displacement_track_hit' if hit_trk_pre else 'e_spatial_displacement_off_path'
            elif near_cone_pre: mode = 'e_spatial_displacement_track_hit' if hit_trk_pre else 'e_spatial_displacement_off_path'
            elif (p_cal[pre_rows] >= pol_hl['thr_e']).any(): mode = 'c_persistence_suppressed_only'
            elif hit_pt_post: mode = 'e_hit_only_after_td'
            else: mode = 'd_low_classifier_score'
        pretd_miss_modes[mode] += 1
    for hk, hv in horizon_tables.items():
        print(f'  {hk}:', hv['misses_111'])
    print('Overall pre-TD miss modes:', pretd_miss_modes)

    # 3. CLOSE-RANGE (<50 km) RECALL DROP DIAGNOSIS
    print("--- 3. Close-Range (<50 km) Recall Drop Diagnosis ---", flush=True)
    t_diag_rows = []
    for pi in parent_info:
        ti = pi['ti']; tr = tor_pre.iloc[ti]; t0_s = float(tr['t0_s'])
        rec = {'ti': ti, 'day': str(tr['day_utc']), 'yr': int(tr['yr']), 'mag': int(tr['mag']),
               'hit_hl': int(pi['hit_hl']), 'hit_fx': int(pi['hit_fx']), 'has_parent': int(pi['parent_tid'] is not None)}
        k_idx = None
        if pi['parent_tid'] is not None:
            tarr = idx_by_tid[pi['parent_tid']]
            pre_r = tarr[(ots[tarr] >= t0_s - 1800.0) & (ots[tarr] <= t0_s)]
            if len(pre_r):
                k_idx = int(pre_r[-1])
                rec['max_p_pre'] = float(p_cal[pre_r].max())
                rec['n_pre_scans'] = int(len(pre_r))
                rec['fire_any_pre'] = int(fire_hl[pre_r].any())
                rec['entry_any_pre'] = int((p_cal[pre_r] >= pol_hl['thr_e']).any())
        if k_idx is not None:
            r = df.iloc[k_idx]
            for c in ['dist_km','beam_ht_km','mid_ht_km','mid_el_deg','nyq_ms','dv_g2g','v_rot_cyc',
                      'az_sh_max','couplet_diam_km','mid_dv_max','mid_sh_max','ll_mid_dv_ratio',
                      'mr_n_radars','mr_max_mid_dv','mr_max_dv','sm_qlcs_lin','sm_isolated_flag',
                      'cc_mean_3','rf_frac','sw_mean','kdp_p95_12','zdr_p95_12','fused_n_scans','ref_max_4','tds_score']:
                rec[c] = float(r[c]) if c in df.columns and pd.notna(r[c]) else np.nan
        t_diag_rows.append(rec)
    tdf = pd.DataFrame(t_diag_rows)
    tdf['rbin'] = pd.cut(tdf['dist_km'], bins=[0, 50, 100, 200], labels=['<50km', '50-100km', '>=100km'])
    df_rbin = pd.cut(df['dist_km'], bins=[0, 50, 100, 200], labels=['<50km', '50-100km', '>=100km'])

    range_diag = {}
    for rb in ['<50km', '50-100km', '>=100km']:
        sub = tdf[tdf['rbin'] == rb]; dsub = df[df_rbin == rb]
        ef0 = sub[sub['mag'] == 0]; ef1 = sub[sub['mag'] == 1]; ef2 = sub[sub['mag'] >= 2]
        tr_lens = dsub.groupby('fused_track_id').size()
        range_diag[rb] = {
            'n_tornadoes': int(len(sub)), 'pod_hl': float(sub['hit_hl'].mean()), 'pod_fx': float(sub['hit_fx'].mean()),
            'pod_ef0': float(ef0['hit_hl'].mean()) if len(ef0) else None,
            'pod_ef1': float(ef1['hit_hl'].mean()) if len(ef1) else None,
            'pod_ef2': float(ef2['hit_hl'].mean()) if len(ef2) else None,
            'n_ef0_ef1_ef2': [int(len(ef0)), int(len(ef1)), int(len(ef2))],
            'frac_qlcs': float((sub['sm_qlcs_lin'] >= 0.72).mean()),
            'frac_multi_radar': float((sub['mr_n_radars'] >= 2).mean()),
            'beam_ht_km_med': float(sub['beam_ht_km'].median()),
            'mid_ht_km_med': float(sub['mid_ht_km'].median()),
            'mid_ht_lt_2p5km_frac': float((sub['mid_ht_km'] < 2.5).mean()),
            'mid_el_deg_med': float(sub['mid_el_deg'].median()),
            'mid_dv_nan_frac_tor': float(sub['mid_dv_max'].isna().mean()),
            'mid_dv_nan_frac_allrows': float(dsub['mid_dv_max'].isna().mean()),
            'dv_g2g_med_tor': float(sub['dv_g2g'].median()),
            'mid_dv_med_tor': float(sub['mid_dv_max'].median()),
            'll_mid_ratio_med_tor': float(sub['ll_mid_dv_ratio'].median()),
            'couplet_diam_km_med': float(sub['couplet_diam_km'].median()),
            'az_sh_max_med_tor': float(sub['az_sh_max'].median()),
            'cc_mean_3_med': float(sub['cc_mean_3'].median()),
            'rf_frac_med': float(sub['rf_frac'].median()),
            'nyq_ms_med': float(sub['nyq_ms'].median()),
            'dv_g2g_med_allrows': float(dsub['dv_g2g'].median()),
            'mid_dv_med_allrows': float(dsub['mid_dv_max'].median()),
            'base_rate_y_any30': float(dsub['y_any30'].mean()),
            'mean_p_cal_allrows': float(dsub['p_cal'].mean()),
            'mean_p_cal_pos': float(dsub.loc[dsub['y_any30'] == 1, 'p_cal'].mean()),
            'n_allrows': int(len(dsub)),
            'med_track_scans': float(tr_lens.median()),
            'frac_tracks_le3': float((tr_lens <= 3).mean()),
            'entry_any_pre_rate': float(sub['entry_any_pre'].mean()),
            'fire_any_pre_rate': float(sub['fire_any_pre'].mean()),
            'max_p_pre_med': float(sub['max_p_pre'].median()),
        }
    sub_lt25 = tdf[tdf['dist_km'] < 25]; sub_25_50 = tdf[(tdf['dist_km'] >= 25) & (tdf['dist_km'] < 50)]
    range_diag['sub_lt25km'] = {'n': int(len(sub_lt25)), 'pod_hl': float(sub_lt25['hit_hl'].mean()) if len(sub_lt25) else None,
                                'mid_ht_km_med': float(sub_lt25['mid_ht_km'].median()) if len(sub_lt25) else None,
                                'mid_dv_nan_frac': float(sub_lt25['mid_dv_max'].isna().mean()) if len(sub_lt25) else None}
    range_diag['sub_25_50km'] = {'n': int(len(sub_25_50)), 'pod_hl': float(sub_25_50['hit_hl'].mean()) if len(sub_25_50) else None,
                                 'mid_ht_km_med': float(sub_25_50['mid_ht_km'].median()) if len(sub_25_50) else None,
                                 'mid_dv_nan_frac': float(sub_25_50['mid_dv_max'].isna().mean()) if len(sub_25_50) else None}

    tc = tdf.dropna(subset=['dist_km', 'sm_qlcs_lin', 'mr_n_radars']).copy()
    tc['is_lt50'] = (tc['dist_km'] < 50).astype(float); tc['is_gt100'] = (tc['dist_km'] >= 100).astype(float)
    tc['is_ef2'] = (tc['mag'] >= 2).astype(float); tc['is_ef1'] = (tc['mag'] == 1).astype(float)
    tc['is_mr2'] = (tc['mr_n_radars'] >= 2).astype(float); tc['is_qlcs'] = (tc['sm_qlcs_lin'] >= 0.72).astype(float)
    tc['yr_22'] = (tc['yr'] == 2022).astype(float); tc['yr_23'] = (tc['yr'] == 2023).astype(float)
    Xcols = ['is_lt50', 'is_gt100', 'is_ef1', 'is_ef2', 'is_mr2', 'is_qlcs', 'yr_22', 'yr_23']
    lr_cm = LogisticRegression(C=10.0, max_iter=500).fit(tc[Xcols].to_numpy(), tc['hit_hl'].to_numpy())
    rng = np.random.default_rng(42); b_coefs = []; ud_t = tc["day"].unique()
    for _ in range(1000):
        sd = rng.choice(ud_t, size=len(ud_t), replace=True)
        idx_l = np.concatenate([np.where(tc['day'].to_numpy() == d)[0] for d in sd])
        yt = tc['hit_hl'].to_numpy()[idx_l]
        if yt.min() == yt.max(): continue
        b_coefs.append(LogisticRegression(C=10.0, max_iter=300).fit(tc[Xcols].to_numpy()[idx_l], yt).coef_[0][0])
    range_diag['casemix_adj_logreg_lt50_vs_50_100'] = {
        'coef_is_lt50': float(lr_cm.coef_[0][0]), 'odds_ratio_lt50': float(np.exp(lr_cm.coef_[0][0])),
        'ci95_coef': [float(np.percentile(b_coefs, 2.5)), float(np.percentile(b_coefs, 97.5))],
        'all_coefs': {c: float(v) for c, v in zip(Xcols, lr_cm.coef_[0])},
    }
    for rb in ['<50km', '50-100km', '>=100km']:
        r = range_diag[rb]
        print(f"  {rb}: n={r['n_tornadoes']} POD={r['pod_hl']:.3f} EF0={r['pod_ef0']:.3f} EF1={r['pod_ef1']:.3f} EF2={r['pod_ef2']:.3f} mid_ht={r['mid_ht_km_med']:.2f}km (<2.5:{r['mid_ht_lt_2p5km_frac']:.2f}) NaN={r['mid_dv_nan_frac_tor']:.2f} MR2={r['frac_multi_radar']:.2f} base_y={r['base_rate_y_any30']:.4f} mean_p={r['mean_p_cal_allrows']:.4f}")

    # 4. MATCHED WEAK-ROTATION (<40 m/s) STUDY
    print("--- 4. Matched Weak-Rotation (<40 m/s) Study ---", flush=True)
    df['rbin_id'] = np.digitize(df['dist_km'].fillna(75.0).to_numpy(), [50.0, 100.0])
    df['mode_id'] = np.where(df['sm_qlcs_lin'].fillna(0.0) >= 0.72, 1, np.where(df['sm_isolated_flag'].fillna(0.0) >= 0.5, 2, 0))
    trk_y_max = df.groupby('fused_track_id')['y_any30'].max()
    neg_tids = set(trk_y_max[trk_y_max == 0].index)
    pos_pre_df = df[(df['y_pre30'] == 1) & (df['mr_max_mid_dv'].fillna(0) < 40.0)].copy()
    pos_mid_idx = [g.index[len(g) // 2] for _, g in pos_pre_df.sort_values('ts_utc_s').groupby('fused_track_id', sort=False)]
    pos_rep = df.loc[pos_mid_idx].copy().reset_index(drop=True)
    neg_pool = df[(df['fused_track_id'].isin(neg_tids)) & (df['mr_max_mid_dv'].fillna(0) < 40.0) & (df['dv_g2g'].fillna(0) >= 12.0)].copy()
    neg_mid_idx = [g.index[len(g) // 2] for _, g in neg_pool.sort_values('ts_utc_s').groupby('fused_track_id', sort=False)]
    neg_rep = df.loc[neg_mid_idx].copy().reset_index(drop=True)

    rng_m = np.random.default_rng(42); matched_neg_idx, matched_pos_idx, used_neg = [], [], set()
    neg_by_str = {}
    for idx, r in neg_rep.iterrows():
        neg_by_str.setdefault((int(r['rbin_id']), int(r['mode_id']), int(r['yr'])), []).append(idx)
    for idx, r in pos_rep.iterrows():
        key = (int(r['rbin_id']), int(r['mode_id']), int(r['yr']))
        cands = [i for i in neg_by_str.get(key, []) if i not in used_neg]
        if not cands: cands = [i for k2, v2 in neg_by_str.items() if k2[:2] == key[:2] for i in v2 if i not in used_neg]
        if cands:
            take = rng_m.choice(cands, size=min(3, len(cands)), replace=False)
            used_neg.update(take.tolist()); matched_neg_idx.extend(take.tolist()); matched_pos_idx.append(idx)
    m_pos = pos_rep.loc[matched_pos_idx].copy(); m_neg = neg_rep.loc[matched_neg_idx].copy()
    print(f"Matched weak-rot (<40 m/s): {len(m_pos)} tor tracks vs {len(m_neg)} non-tor tracks")

    cand_signals = ['p_cal','p_pre30','dv_g2g','v_rot_cyc','az_sh_max','az_sh_tight_max','conv_max','couplet_diam_km',
                    'area_sh8','mr_max_dv','mr_cross_dv_agree','mr_n_radars','mid_dv_max','mr_max_mid_dv','ll_mid_dv_ratio',
                    'll_mid_dv_diff','mid_ht_km','tilt_km','ref_max_4','ref_area50','ref_notch_frac','zdr_p95_12',
                    'zdr_area35','kdp_p95_12','kdp_area2','kdp_zdr_sep_km','zdr_arc_align','cc_min_3','cc_area85_35',
                    'tds_score','sw_max','fused_n_scans','pers_dv18','d5_dv_g2g','d12_dv_g2g','pk_dv_g2g',
                    'sq4s_dv_g2g','sq6s_dv_g2g','sq4s_ll_mid_dv_ratio','sq6s_kdp_p95_12','d5_ll_mid_dv_ratio',
                    'd12_ll_mid_dv_ratio','d5_zdr_p95_12','d12_kdp_p95_12','h_stp_max','h_mlcape_mean','h_srh1_max',
                    'h_lcl_min','glm_dfrdt_2m','glm_dfrdt_6m','glmn_z_2m','ter_delev_dn15']
    for extra in [c for c in df.columns if c.startswith('hp5_') and any(k in c for k in ('srh05','srh500','mlcin','dcape','shear01','cape03','inv'))]:
        if extra not in cand_signals: cand_signals.append(extra)
    cand_signals = [c for c in cand_signals if c in df.columns]
    dp = m_pos['day'].to_numpy().astype(str); dn = m_neg['day'].to_numpy().astype(str)
    weak_results = []
    for col in cand_signals:
        res = cohen_d_and_boot_auc(m_pos[col].to_numpy(np.float64), m_neg[col].to_numpy(np.float64), dp, dn, B=1000, seed=42)
        if res is not None: res['feature'] = col; weak_results.append(res)
    weak_results.sort(key=lambda r: abs(r['auc'] - 0.5), reverse=True)
    for r in weak_results[:15]:
        print(f"  {r['feature']:24s} AUC={r['auc']:.3f} [{r['auc_ci95'][0]:.3f},{r['auc_ci95'][1]:.3f}] d={r['cohen_d']:+.3f}")

    # 5. SUPPLEMENTAL LOW-LEVEL SWEEP INVENTORY
    print("--- 5. Supplemental Low-Level Radar Sweep Inventory (train/val ONLY) ---", flush=True)
    sr_files = sorted([p for p in (P2_CACHE / 'scans_raw').glob('*.parquet') if not p.name.startswith('test_')])
    assert all(p.name.startswith(('train_', 'val_')) for p in sr_files)
    vol_cuts, inter_vol_dts, inter_cut_dts, low_els, mid_els, nyqs = [], [], [], [], [], []
    n_total_cuts = 0; n_total_vols = 0; n_total_rows = 0; n_mid_missing = 0
    for fp in sr_files:
        sdf = pd.read_parquet(fp, columns=['scan_key','ts_utc_s','el_deg','mid_el_deg','nyq_ms'])
        if len(sdf) == 0: continue
        n_total_rows += len(sdf)
        n_mid_missing += int(sdf['mid_el_deg'].isna().sum())
        low_els.extend(sdf['el_deg'].dropna().tolist())
        mid_els.extend(sdf['mid_el_deg'].dropna().tolist())
        nyqs.extend(sdf['nyq_ms'].dropna().tolist())
        sdf['ts_r'] = np.round(sdf['ts_utc_s'].to_numpy(np.float64) / 5.0) * 5.0
        cuts_df = sdf[['scan_key','ts_r']].drop_duplicates().sort_values('ts_r')
        n_total_cuts += len(cuts_df)
        for sk, g in cuts_df.groupby('scan_key', sort=False):
            n_total_vols += 1; nc = len(g); vol_cuts.append(nc)
            if nc >= 2: inter_cut_dts.extend(np.diff(np.sort(g['ts_r'].to_numpy())).tolist())
        ts_all_c = np.sort(cuts_df['ts_r'].unique())
        if len(ts_all_c) >= 2:
            dts_w = np.diff(ts_all_c); inter_vol_dts.extend(dts_w[(dts_w > 30) & (dts_w < 900)].tolist())

    vc_s = pd.Series(vol_cuts).value_counts().sort_index().to_dict()
    sails_inv = {
        'n_windows_2021_2023': int(len(sr_files)), 'n_total_volumes': int(n_total_vols),
        'n_total_extracted_cuts': int(n_total_cuts), 'cuts_per_volume_dist': {str(k): int(v) for k, v in vc_s.items()},
        'pct_volumes_with_sails_ge2': float(np.mean(np.array(vol_cuts) >= 2) * 100.0),
        'pct_volumes_with_ge3_cuts': float(np.mean(np.array(vol_cuts) >= 3) * 100.0),
        'intra_volume_cut_dt_sec_median': float(np.median(inter_cut_dts)) if inter_cut_dts else None,
        'effective_window_cut_dt_sec_p25_p50_p75': [float(np.percentile(inter_vol_dts, q)) for q in (25, 50, 75)] if inter_vol_dts else None,
        'low_el_deg_p05_p50_p95': [float(np.percentile(low_els, q)) for q in (5, 50, 95)],
        'mid_el_deg_p05_p50_p95': [float(np.percentile(mid_els, q)) for q in (5, 50, 95)],
        'mid_el_missing_pct': float(n_mid_missing / max(n_total_rows, 1) * 100.0),
        'nyq_ms_p05_p50_p95': [float(np.percentile(nyqs, q)) for q in (5, 50, 95)],
        'extractor_audit_notes': [
            'step2a_extract_nexrad.py DOES enable SAILS/MESO-SAILS by default (use_sails=True, up to 3 cuts >=140s apart).',
            'Timestamps use sweep-exact midpoint cut_ts = 0.5*(ts_start + ts_end), NOT volume-start timestamp.',
            'CRITICAL TRUNCATION: parse_msg31_sweeps(..., max_elev=2.7) discards ALL tilts >2.7 deg -- so <50 km storms have NO true 3-6 km mid-level mesocyclone observation.',
            'MINOR INTRA-VOLUME LOOKAHEAD: mid_sw (1.5-2.7 deg) is picked ONCE per volume and attached to sweep 1 (~60-120s later in VCP 212/215) and reused for SAILS cuts.',
            'MINOR DUAL-POL PAIRING: dp_sw allows abs(dt) <= 120s (can pair a slightly later split-cut dual-pol sweep with VEL).',
            'Raw Archive-II binary files are NOT cached locally; Phase 7B should archive native multi-tilt patches.',
        ],
    }
    print('SAILS inv:', {k: v for k, v in sails_inv.items() if k != 'extractor_audit_notes'})

    summary = {
        'scope': 'STRICTLY 2021-2023 ONLY (21 days, 55 radar-windows, 299 tornadoes, 67 EF2+). ZERO 2024-2025 access.',
        'runtime_s': round(time.time() - t0, 1),
        'evaluator_audit': {
            'code_bugs_and_risks': [
                'BUG 1 (NWS Union non-causal lead & verification, step3a_nws_benchmark_p2.py): union_g merges ALL future SVS polygons across [init_issue, last_exp] and credits lead time from ORIGINAL init_issue even when the covering polygon was issued in a later SVS update.',
                'BUG 2 (TorCast episode FAR & km2-hr non-causal union, step2_loyo_policy_p6.py): ep_hit_pt verifies union_poly across entire [t_iss, t_exp] (allows retroactive hits from non-coincident cones); km2_hr integrates full future-merged union_poly over entire [t_iss, t_exp] instead of active-at-time-s cones.',
                'BUG 3 (Stride-2 cone skipping, step2_loyo_policy_p6.py line 128): unary_union(pl_a[es:i:2]) silently drops every second cone for episodes with >12 cones.',
                'REPORTING BUG 4 (Bootstrap estimator labeling, step4_svs_policy_p5.py full_6metric_bootstrap): reports bootstrap mean instead of observed point diff, and directional bootstrap superiority fraction (p_fav) instead of formal two-sided p-value.',
                'LEAKAGE RISK 5 (Outer-fold early stopping & feature selection, step1_loyo_ensemble_p6.py): LGB/XGB/CB early stopping uses outer validation fold val_yr; 643-feature subset and calibrator choice evaluated across pooled 2021-2023.',
                'LEAKAGE RISK 6 (Policy tuning, step2_loyo_policy_p6.py): P6_Headline thresholds/geometry selected on pooled 2021-2023 LOYO OOF scores rather than strictly nested inner folds.',
                'MINOR RISK 7 (Feature extractor, step2a_extract_nexrad.py): max_elev=2.7 truncates 3-6 km coverage at <50 km; mid_sw reused volume-wide (~60-120s intra-volume lookahead on sweep 1); dp_sw paired with abs(dt)<=120s.',
            ],
            'legacy_headline': strip_ev(ev_legacy), 'fixed_stride_headline': strip_ev(ev_stride),
            'causal_headline': strip_ev(ev_causal), 'legacy_fixedcone': strip_ev(ev_fx_legacy),
            'causal_fixedcone': strip_ev(ev_fx_causal), 'episode_aggregation_sensitivity': agg_sens,
            'bootstrap_reconcile_causal_fx_minus_hl': boot_rec,
            'bootstrap_p6_legacy_fn_fx_minus_hl': boot_leg,
        },
        'fixed_lead_miss_decomposition': {
            'n_parent_matched_of_299': int(sum(1 for pi in parent_info if pi['parent_tid'] is not None)),
            'n_headline_misses': len(hl_miss_tis), 'by_horizon': horizon_tables,
            'overall_strictly_pretd_miss_modes': pretd_miss_modes,
        },
        'close_range_lt50km_diagnosis': range_diag,
        'weak_rotation_lt40ms_study': {
            'n_pos_tracks': int(len(m_pos)), 'n_neg_tracks': int(len(m_neg)),
            'matching_rule': 'Exact match on (range_bin, storm_mode, year), up to 3:1 without replacement; fallback (range_bin, storm_mode)',
            'top_signals': weak_results[:30], 'all_signals': weak_results,
        },
        'sails_sweep_inventory': sails_inv,
    }
    with open(P7_DIR / 'phase7a_audit_summary.json', 'w') as f: json.dump(summary, f, indent=2)

    lines = ['# TorCast v2 -- Phase 7A Forensic Audit & Diagnostics Report', '',
             f'**Scope:** Strictly 2021-2023 development data (21 days, 55 radar-windows, {len(tor_pre)} tornadoes, {int((tor_pre["mag"]>=2).sum())} EF2+). ZERO 2024-2025 access.',
             f'**Runtime:** {summary["runtime_s"]} s', '', '## 1. Evaluator, Causality & Bootstrap Audit', '']
    for b in summary['evaluator_audit']['code_bugs_and_risks']: lines.append('- ' + b)
    lines += ['', '| Variant | Episodes | POD | Pre-TD POD | EF2+ POD | Ep FAR | Ep CSI | Track CSI | km2-hr | Retro-only | >12-cone |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for lbl, e in [('P6_Headline (legacy)', ev_legacy), ('P6_Headline (fix stride)', ev_stride),
                   ('P6_Headline (CAUSAL)', ev_causal), ('P6_FixedCone (legacy)', ev_fx_legacy),
                   ('P6_FixedCone (CAUSAL)', ev_fx_causal)]:
        lines.append(f"| {lbl} | {e['n_episodes']} | {e['pod_pt']:.3f} | {e['pod_pre']:.3f} | {e['pod_ef2']:.3f} | {e['far_ep_pt']:.3f} | {e['csi_ep_pt']:.4f} | {e['csi_ep_trk']:.4f} | {e['km2_hr']:,.0f} | {e['n_ep_retro_only']} | {e['n_ep_gt12_cones']} |")
    bc = boot_rec['csi']
    lines += ['', '### Bootstrap Reconciliation (P6_FixedCone - P6_Headline, Causal, B=2000, seed=42)',
              f"- Observed point dCSI: {bc['obs_diff']:+.4f} ({bc['obs_b']:.4f} - {bc['obs_a']:.4f})",
              f"- Bootstrap mean dCSI: {bc['boot_mean']:+.4f} (bias {bc['boot_bias']:+.4f})",
              f"- 95% CI: [{bc['ci95'][0]:+.4f}, {bc['ci95'][1]:+.4f}]",
              f"- Directional bootstrap fraction P(d>0): {bc['boot_frac_gt0']:.3f}",
              f"- Two-sided p-value (percentile / centered): {bc['p_two_sided_perc']:.3f} / {bc['p_two_sided_centered']:.3f}",
              '', '### Episode Aggregation Sensitivity (P6_FixedCone, Causal)',
              '| merge_km | merge_ovl | Episodes | POD | FAR | Ep CSI | Track CSI | km2-hr |',
              '|---:|---:|---:|---:|---:|---:|---:|---:|']
    for a in agg_sens:
        lines.append(f"| {a['merge_km']:.0f} | {a['merge_ovl']:.2f} | {a['n_episodes']} | {a['pod_pt']:.3f} | {a['far_ep_pt']:.3f} | {a['csi_ep_pt']:.4f} | {a['csi_ep_trk']:.4f} | {a['km2_hr']:,.0f} |")
    lines += ['', f'## 2. Fixed-Lead Parent-Storm Miss Decomposition ({len(hl_miss_tis)} Causal Headline Misses)',
              f"- Parent matched: {summary['fixed_lead_miss_decomposition']['n_parent_matched_of_299']}/299 tornadoes.", '',
              '| Horizon | (a) Unobs/Unext | (b) Track Loss | (c) Persist Supp | (d) Low Score | (e) Spatial Disp |',
              '|---|---:|---:|---:|---:|---:|']
    for H in horizons:
        c = horizon_tables[f'H_{H:02d}m']['misses_111']
        lines.append(f"| T-{H:02d} min | {c['a_unobserved_or_unextracted']} | {c['b_tracking_loss_id_switch']} | {c['c_persistence_suppressed']} | {c['d_low_classifier_score']} | {c['e_issued_spatial_displacement']} |")
    lines += ['', f'Overall strictly pre-TD miss modes: {pretd_miss_modes}', '',
              '## 3. Close-Range (<50 km) Recall Drop Diagnosis',
              '| Range Bin | N | POD_hl | EF0 | EF1 | EF2+ | mid_ht | <2.5km | mid_dv NaN | MR2 | base y | mean p |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for rb in ['<50km', '50-100km', '>=100km']:
        r = range_diag[rb]
        lines.append(f"| {rb} | {r['n_tornadoes']} | {r['pod_hl']:.3f} | {r['pod_ef0']:.3f} | {r['pod_ef1']:.3f} | {r['pod_ef2']:.3f} | {r['mid_ht_km_med']:.2f} | {r['mid_ht_lt_2p5km_frac']:.1%} | {r['mid_dv_nan_frac_tor']:.1%} | {r['frac_multi_radar']:.1%} | {r['base_rate_y_any30']:.4f} | {r['mean_p_cal_allrows']:.4f} |")
    cm = range_diag['casemix_adj_logreg_lt50_vs_50_100']
    lines += ['', f"- Case-mix adj OR (<50 vs 50-100): {cm['odds_ratio_lt50']:.2f} (coef {cm['coef_is_lt50']:+.3f}, 95% CI [{cm['ci95_coef'][0]:+.3f}, {cm['ci95_coef'][1]:+.3f}])",
              f"- Sub-bins: <25 km (n={range_diag['sub_lt25km']['n']}, POD={range_diag['sub_lt25km']['pod_hl']:.3f}, mid_ht={range_diag['sub_lt25km']['mid_ht_km_med']:.2f} km) vs 25-50 km (n={range_diag['sub_25_50km']['n']}, POD={range_diag['sub_25_50km']['pod_hl']:.3f}, mid_ht={range_diag['sub_25_50km']['mid_ht_km_med']:.2f} km).",
              '', '## 4. Matched Weak-Rotation (<40 m/s) Study',
              f'- Matched: {len(m_pos)} tornadic vs {len(m_neg)} non-tornadic tracks.', '',
              '| Feature | AUC | 95% CI | Cohen d | Med+ | Med- |', '|---|---:|---|---:|---:|---:|']
    for r in weak_results[:20]:
        lines.append(f"| {r['feature']} | {r['auc']:.3f} | [{r['auc_ci95'][0]:.3f}, {r['auc_ci95'][1]:.3f}] | {r['cohen_d']:+.3f} | {r['med_pos']:.2f} | {r['med_neg']:.2f} |")
    lines += ['', '## 5. Supplemental Low-Level Radar Sweep Inventory (2021-2023)',
              f"- Windows: {sails_inv['n_windows_2021_2023']}, Volumes: {sails_inv['n_total_volumes']:,}, Cuts: {sails_inv['n_total_extracted_cuts']:,}",
              f"- Cuts/vol: {sails_inv['cuts_per_volume_dist']} ({sails_inv['pct_volumes_with_sails_ge2']:.1f}% >=2, {sails_inv['pct_volumes_with_ge3_cuts']:.1f}% >=3)",
              f"- Effective inter-cut dt (p25/p50/p75): {[round(x,1) for x in sails_inv['effective_window_cut_dt_sec_p25_p50_p75']]} s",
              f"- Low el p5/p50/p95: {[round(x,2) for x in sails_inv['low_el_deg_p05_p50_p95']]} deg; Mid el p5/p50/p95: {[round(x,2) for x in sails_inv['mid_el_deg_p05_p50_p95']]} deg (missing {sails_inv['mid_el_missing_pct']:.1f}%)", '']
    for note in sails_inv['extractor_audit_notes']: lines.append('- ' + note)
    with open(P7_DIR / 'phase7a_report.md', 'w') as f: f.write('\n'.join(lines) + '\n')
    print(f"Phase 7A COMPLETE in {time.time() - t0:.1f}s", flush=True)

if __name__ == '__main__': main()