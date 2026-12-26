"""TorCast v2 Phase 7D Step 3 -- Strictly Causal Low-DOF Fusion + Burden-Controlled Nested LOYO.

STRICTLY Tier 1 (2017-2023, 54 days, 137 windows, 656 covered tornadoes, 135 EF2+).
ZERO access to Tier 2 (2024-2025) or Tier 3 (2025-2026).

Fixes Phase 7B's CSI metric mixing permanently:
  Every model AND NWS Initial AND NWS Union are evaluated apples-to-apples on:
    - Rate Episode CSI (point FAR)  = 1 / (1/POD_pt + 1/(1-FAR_pt) - 1)   [PRIMARY NWS standard!]
    - Rate Track CSI   (track FAR)  = 1 / (1/POD_trk + 1/(1-FAR_trk) - 1)
    - Count Episode CSI (pt/pt)     = TP_pt / (TP_pt + FN_pt + FP_pt)
    - Count Episode CSI (pt/trk)    = TP_pt / (TP_pt + FN_pt + FP_trk)
    - True point-in-time union km2-hr
    - Paired day-block bootstrap (B=2000, seed=42) on ALL 54 days simultaneously!
"""
import json, sys, time, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.special import logit, expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

BASE7B = Path('/workspace/tornado-research/torcast_v2_phase7b')
CACHE7B = BASE7B / 'cache'
OUT7D = Path('/workspace/tornado-research/torcast_v2_phase7d')
sys.path.insert(0, str(BASE7B))
sys.path.insert(0, '/workspace/tornado-research/torcast_v2_phase7')
import eval_verify_v7b as ev7
from phase7c_hazard import evaluate_causal_p7, apply_causal_antiblip_mask

YEARS = [2017, 2018, 2019, 2020, 2021, 2022, 2023]

# 14-point grid spanning high-recall (unconstrained) through tight-burden (<= NWS Init km2-hr)
THR_GRID = [
    (0.11, 0.09, 0.30, 2), (0.12, 0.10, 0.32, 2), (0.13, 0.10, 0.34, 2),
    (0.14, 0.11, 0.36, 2), (0.15, 0.12, 0.38, 2), (0.17, 0.14, 0.41, 2),
    (0.19, 0.15, 0.44, 2), (0.21, 0.17, 0.47, 2), (0.24, 0.19, 0.50, 2),
    (0.27, 0.21, 0.54, 2), (0.30, 0.24, 0.58, 2), (0.34, 0.27, 0.62, 2),
    (0.38, 0.30, 0.66, 2), (0.43, 0.34, 0.70, 2),
]

def csi_rate(pod, far):
    return float(1.0 / (1.0 / pod + 1.0 / (1.0 - far) - 1.0)) if (pod > 0 and far < 1) else 0.0

def csi_count(tp, fn, fp):
    d = tp + fn + fp
    return float(tp / d) if d > 0 else 0.0

def prep_eval_df(df):
    d = df.copy().reset_index(drop=True)
    d['fused_track_id'] = d['track_id'].astype(str)
    d['fused_spd_ms'] = d['motion_spd_ms'].astype(float)
    d['mr_n_radars'] = 1.0
    d['mr_max_kdp'] = d['kdp_p95_12'].astype(float)
    d['mr_max_mid_dv'] = d['mid_dv_max'].astype(float)
    d['sm_qlcs_lin'] = 0.0
    d['day'] = d['day'].astype(str)
    d['yr'] = d['day'].str[:4].astype(int)
    assert d['yr'].between(2017, 2023).all(), 'TIER LEAK'
    return d

def prep_tor(t):
    t = t.copy().reset_index(drop=True)
    t['t0_s'] = t['ts_utc'].dt.as_unit('s').astype('int64')
    t['t1_s'] = t['ts_end'].dt.as_unit('s').astype('int64')
    t['yr'] = t['ts_utc'].dt.year.astype(int)
    t['day_utc'] = t['ts_utc'].dt.strftime('%Y-%m-%d')
    if 'pt_5070' not in t.columns or 'trk_5070' not in t.columns:
        from shapely.geometry import Point, LineString
        pts = gpd.GeoSeries([Point(x, y) for x, y in zip(t['slon'], t['slat'])], crs='EPSG:4326').to_crs('EPSG:5070')
        elat = np.where(np.isfinite(t['elat']) & (t['elat'] > 20), t['elat'], t['slat'])
        elon = np.where(np.isfinite(t['elon']) & (t['elon'] < -70), t['elon'], t['slon'])
        epts = gpd.GeoSeries([Point(x, y) for x, y in zip(elon, elat)], crs='EPSG:4326').to_crs('EPSG:5070')
        t['pt_5070'] = pts.values
        t['trk_5070'] = [LineString([a, b]) if a.distance(b) > 10 else a for a, b in zip(pts, epts)]
    assert t['yr'].between(2017, 2023).all(), 'TIER LEAK'
    return t

def assign_range(tor, df):
    pts = gpd.GeoSeries(gpd.points_from_xy(df['lon'], df['lat']), crs='EPSG:4326').to_crs('EPSG:5070')
    ox, oy = pts.x.to_numpy(), pts.y.to_numpy()
    ots = df['ts_utc_s'].to_numpy(np.float64); od = df['dist_km'].to_numpy(np.float64)
    out = np.full(len(tor), np.nan)
    for ti in range(len(tor)):
        tr = tor.iloc[ti]; t0s = float(tr['t0_s'])
        m = (ots >= t0s - 1800) & (ots <= t0s + 300)
        if m.any():
            c = np.where(m)[0]
            ds = np.hypot(ox[c] - tr['pt_5070'].x, oy[c] - tr['pt_5070'].y)
            out[ti] = od[c[np.argmin(ds)]]
    if 'dist_min_km' in tor.columns:
        out = np.where(np.isfinite(out), out, tor['dist_min_km'].to_numpy())
    return out

def range_pod(tor, hit, rng):
    res = {}
    for lbl, a, b in [('<25km', 0, 25), ('25-50km', 25, 50), ('<50km', 0, 50), ('50-100km', 50, 100), ('>=100km', 100, 1e9)]:
        m = (rng >= a) & (rng < b)
        res[lbl] = {'n': int(m.sum()), 'hits': int(hit[m].sum()), 'pod': round(float(hit[m].mean()), 4) if m.any() else None}
    return res

def eval_nws_compatible(nws_raw, spc_all, tor_cov, hcov):
    """Exact same day-level format as TorCast so paired day-block bootstrap is 100% apples-to-apples."""
    nws = nws_raw.copy()
    nws["uid"] = list(zip(nws["VTEC_YR"], nws["WFO"], nws["ETN"], nws["INIT_ISS"]))
    ev_rows = []
    for uid, g in nws.groupby("uid"):
        gs = g.sort_values("ts_issue").reset_index(drop=True)
        nr = gs[gs["STATUS"] == "NEW"]
        init_r = nr.iloc[0] if len(nr) else gs.iloc[0]
        init_iss = init_r["ts_init_issue"]
        if pd.isna(init_iss): init_iss = init_r["ts_issue"]
        hg = hcov.get(init_iss.floor("1h"))
        if hg is None: continue
        inter = init_r.geometry.intersection(hg)
        if inter.is_empty or ((inter.area / max(init_r.geometry.area, 1.0)) < 0.25 and not hg.contains(init_r.geometry.centroid)):
            continue
        last_exp = min(gs["ts_expire"].max(), init_iss + pd.Timedelta(minutes=90))
        segs = []
        for k, sr in gs.iterrows():
            ta, tb = sr["ts_issue"], sr["ts_expire"]
            if pd.isna(ta) or pd.isna(tb) or tb <= ta: continue
            tb = min(tb, last_exp)
            if k + 1 < len(gs) and pd.notna(gs.loc[k+1, "ts_issue"]) and gs.loc[k+1, "ts_issue"] > ta:
                tb = min(tb, gs.loc[k+1, "ts_issue"])
            if tb > ta:
                segs.append((ta, tb, sr.geometry))
        if not segs:
            segs = [(init_iss, last_exp, init_r.geometry)]
        def seg_kh(seg_list):
            kh = 0.0
            for ta, tb, gm in seg_list:
                c = ta.floor("1h")
                while c < tb:
                    cg = hcov.get(c)
                    if cg is not None:
                        ov = (min(tb, c + pd.Timedelta(hours=1)) - max(ta, c)).total_seconds() / 3600.0
                        if ov > 0: kh += (gm.intersection(cg).area / 1e6) * ov
                    c += pd.Timedelta(hours=1)
            return kh
        ev_rows.append({
            "uid": uid, "day": init_iss.strftime("%Y-%m-%d"), "yr": int(init_iss.year),
            "init_issue": init_iss, "last_exp": last_exp, "init_geom": init_r.geometry, "segs": segs,
            "init_area": float(init_r.geometry.area / 1e6),
            "init_kh": float(seg_kh([(init_iss, last_exp, init_r.geometry)])),
            "union_kh": float(seg_kh(segs)),
        })
    ev_df = pd.DataFrame(ev_rows)
    out = {}
    for mode in ["init", "union"]:
        thit_pt = np.zeros(len(tor_cov), bool); thit_pre = np.zeros(len(tor_cov), bool); thit_trk = np.zeros(len(tor_cov), bool)
        t_lead = np.full(len(tor_cov), np.nan)
        eps_out = []
        km_by_day = {}
        for wi, w in enumerate(ev_df.itertuples()):
            segs = [(w.init_issue, w.last_exp, w.init_geom)] if mode == "init" else w.segs
            kh = w.init_kh if mode == "init" else w.union_kh
            km_by_day[w.day] = km_by_day.get(w.day, 0.0) + kh
            h_pt = False; h_trk = False
            cand_all = spc_all[(spc_all["ts_end"] >= w.init_issue) & (spc_all["ts_utc"] <= w.last_exp)]
            for cr in cand_all.itertuples():
                for ta, tb, gm in segs:
                    if cr.ts_end >= ta and cr.ts_utc <= tb:
                        if not h_trk and gm.intersects(cr.trk_5070): h_trk = True
                        if not h_pt and gm.intersects(cr.pt_5070): h_pt = True
                        if h_trk and h_pt: break
                if h_trk and h_pt: break
            eps_out.append({'day': w.day, 'yr': w.yr, 'hit_pt': h_pt, 'hit_trk': h_trk})
            for ti, tr in enumerate(tor_cov.itertuples()):
                if tr.ts_end < w.init_issue or tr.ts_utc > w.last_exp: continue
                for ta, tb, gm in segs:
                    if tr.ts_end >= ta and tr.ts_utc <= tb:
                        if gm.intersects(tr.trk_5070): thit_trk[ti] = True
                        if gm.intersects(tr.pt_5070):
                            thit_pt[ti] = True
                            ld = (tr.ts_utc - ta).total_seconds() / 60.0
                            if np.isnan(t_lead[ti]) or ld > t_lead[ti]: t_lead[ti] = ld
                            if ta < tr.ts_utc: thit_pre[ti] = True
        leads_pre = t_lead[np.isfinite(t_lead) & (t_lead > 0)]
        out[mode] = {
            'n_episodes': int(len(eps_out)), 'n_cones': int(len(eps_out)),
            'tor_hit_pt': thit_pt, 'tor_hit_pre': thit_pre,
            'pod_trk': float(thit_trk.mean()), 'pod_pre': float(thit_pre.mean()),
            'tor_lead_pre': np.where(t_lead > 0, t_lead, np.nan),
            'eps': eps_out, 'km_by_day': km_by_day,
            'km2_hr': float(sum(km_by_day.values())),
            'med_area_km2': float(ev_df['init_area'].median()),
            'med_lead_pre_min': float(np.median(leads_pre)) if len(leads_pre) else 0.0,
        }
    return out['init'], out['union']

def normalize_torcast_ev(ev):
    eps = [{'day': e['day'], 'yr': int(e['yr']), 'hit_pt': bool(e['hit_pt']), 'hit_trk': bool(e['hit_trk'])} for e in ev['eps']]
    return {
        'n_episodes': int(ev['n_episodes']), 'n_cones': int(ev['n_cones']),
        'tor_hit_pt': ev['tor_hit_pt'],
        'tor_hit_pre': np.isfinite(ev['tor_lead_pre']),
        'tor_lead_pre': ev['tor_lead_pre'],
        'eps': eps, 'km_by_day': ev['km_by_day'],
        'km2_hr': float(ev['km2_hr']),
        'med_area_km2': float(ev['med_area_km2']),
        'med_lead_pre_min': float(ev['med_lead_pre_min']),
        'pod_pre': float(ev['pod_pre']),
        'pod_trk': float(ev['pod_trk']),
        'far_ep_trk': float(ev['far_ep_trk']),
        'chosen_by_yr': ev.get('chosen_by_yr'),
    }

def summarize_unified(ev, tor, rng):
    th = ev['tor_hit_pt']; mag = tor['mag'].to_numpy(); yrs_t = tor['yr'].to_numpy()
    eps = ev['eps']
    tp = int(th.sum()); fn = int(len(th) - tp)
    ep_h_pt = np.array([e['hit_pt'] for e in eps], bool)
    ep_h_trk = np.array([e['hit_trk'] for e in eps], bool)
    fp_pt = int((~ep_h_pt).sum()); fp_trk = int((~ep_h_trk).sum())
    pod_pt = float(th.mean())
    pod_trk = float(ev['pod_trk'])
    pod_pre = float(ev['pod_pre'])
    pod_ef2 = float(th[mag >= 2].mean()) if (mag >= 2).any() else 0.0
    far_pt = float(1.0 - ep_h_pt.mean()) if len(eps) else 1.0
    far_trk = float(1.0 - ep_h_trk.mean()) if len(eps) else 1.0
    ep_yrs = np.array([e['yr'] for e in eps], int) if eps else np.array([], int)
    yr_stats = {}
    for y in YEARS:
        tm = yrs_t == y; em = ep_yrs == y
        py = float(th[tm].mean()) if tm.any() else 0.0
        fy = float(1.0 - ep_h_pt[em].mean()) if em.any() else 1.0
        fy_trk = float(1.0 - ep_h_trk[em].mean()) if em.any() else 1.0
        yr_stats[str(y)] = {
            'n_tor': int(tm.sum()), 'n_ep': int(em.sum()),
            'pod': round(py, 4), 'far_pt': round(fy, 4), 'far_trk': round(fy_trk, 4),
            'ep_csi_rate': round(csi_rate(py, fy), 4),
            'ep_csi_count_pt': round(csi_count(int(th[tm].sum()), int((~th[tm]).sum()), int((~ep_h_pt[em]).sum())), 4),
            'km2_hr': round(float(sum(v for d, v in ev['km_by_day'].items() if d.startswith(str(y)))), 0),
        }
    return {
        'n_episodes': int(len(eps)), 'n_cones': int(ev['n_cones']),
        'tp_pt': tp, 'fn_pt': fn, 'fp_pt': fp_pt, 'fp_trk': fp_trk,
        'pod_pt': round(pod_pt, 4), 'pod_pre': round(pod_pre, 4), 'pod_trk': round(pod_trk, 4),
        'ef2_pod': round(pod_ef2, 4),
        'far_pt': round(far_pt, 4), 'far_trk': round(far_trk, 4),
        'csi_rate_pt': round(csi_rate(pod_pt, far_pt), 4),
        'csi_rate_trk': round(csi_rate(pod_trk, far_trk), 4),
        'csi_count_pt': round(csi_count(tp, fn, fp_pt), 4),
        'csi_count_pt_trkfar': round(csi_count(tp, fn, fp_trk), 4),
        'lead_min': round(float(ev['med_lead_pre_min']), 2),
        'area_km2': round(float(ev['med_area_km2']), 1),
        'km2_hr': round(float(ev['km2_hr']), 0),
        'pod_by_range': range_pod(tor, th, rng),
        'yr_stats': yr_stats,
        'chosen_by_yr': ev.get('chosen_by_yr'),
    }

def paired_boot_unified(days_all, tor_days, tor_mag, A, B_ev, B=2000, seed=42):
    """Apples-to-apples paired day-block bootstrap (B=2000) across ALL metrics simultaneously."""
    rng = np.random.default_rng(seed)
    uniq = np.array(sorted(days_all))
    t_idx = {d: np.where(tor_days == d)[0] for d in uniq}
    t2_idx = {d: np.where((tor_days == d) & (tor_mag >= 2))[0] for d in uniq}
    ea_pt = {d: [int(e['hit_pt']) for e in A['eps'] if e['day'] == d] for d in uniq}
    eb_pt = {d: [int(e['hit_pt']) for e in B_ev['eps'] if e['day'] == d] for d in uniq}

    def calc(sd, ev, e_pt):
        nt = sum(len(t_idx[d]) for d in sd)
        nh = sum(int(ev['tor_hit_pt'][t_idx[d]].sum()) for d in sd)
        nt2 = sum(len(t2_idx[d]) for d in sd)
        nh2 = sum(int(ev['tor_hit_pt'][t2_idx[d]].sum()) for d in sd)
        ne = sum(len(e_pt[d]) for d in sd)
        nv_pt = sum(sum(e_pt[d]) for d in sd)
        fp_pt = ne - nv_pt
        pod = nh / nt if nt > 0 else 0.0
        pod2 = nh2 / nt2 if nt2 > 0 else np.nan
        far = fp_pt / ne if ne > 0 else 1.0
        csi_r = csi_rate(pod, far)
        csi_c = csi_count(nh, nt - nh, fp_pt)
        all_ld = np.concatenate([ev['tor_lead_pre'][t_idx[d]] for d in sd]) if nt > 0 else np.array([])
        all_ld = all_ld[np.isfinite(all_ld)]
        ld_med = float(np.median(all_ld)) if len(all_ld) else 0.0
        kh = float(sum(ev['km_by_day'].get(d, 0.0) for d in sd))
        return np.array([csi_r, csi_c, pod, pod2, far, ld_med, kh], dtype=np.float64)

    names = ['csi_rate_pt', 'csi_count_pt', 'pod_pt', 'ef2_pod', 'far_pt', 'lead_min', 'km2_hr']
    oa = calc(uniq, A, ea_pt); ob = calc(uniq, B_ev, eb_pt); od = ob - oa
    boots = np.empty((B, len(names)), dtype=np.float64)
    for b in range(B):
        sd = rng.choice(uniq, size=len(uniq), replace=True)
        boots[b] = calc(sd, B_ev, eb_pt) - calc(sd, A, ea_pt)
    out = {}
    for k, nm in enumerate(names):
        arr = boots[:, k]; arr = arr[np.isfinite(arr)]
        pp = float((arr > 0).mean()); pn = float((arr < 0).mean())
        cent = arr - od[k]
        out[nm] = {
            'obs_a': round(float(oa[k]), 4), 'obs_b': round(float(ob[k]), 4),
            'diff_b_minus_a': round(float(od[k]), 4),
            'ci95': [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)],
            'p_two_sided_centered': round(float((np.abs(cent) >= abs(od[k])).mean()), 4),
            'p_two_sided_perc': round(float(min(1.0, 2.0 * min(pp, pn))), 4),
        }
    return out

def fit_fusion_loyo(df, z_tab, z_sp, y, yrs, C=1.0, apply_ewma=True):
    """Strictly causal 2-feature (3-DOF) logistic fusion fitted on the 6 training years per outer fold."""
    oof_raw = np.full(len(df), np.nan, dtype=np.float64)
    coefs = {}
    X = np.column_stack([z_tab, z_sp])
    for vy in YEARS:
        tr = yrs != vy; va = yrs == vy
        lr = LogisticRegression(C=C, solver='lbfgs', max_iter=500)
        lr.fit(X[tr], y[tr])
        oof_raw[va] = lr.predict_proba(X[va])[:, 1]
        coefs[str(vy)] = {'w_tab': round(float(lr.coef_[0, 0]), 4), 'w_sp': round(float(lr.coef_[0, 1]), 4),
                          'intercept': round(float(lr.intercept_[0]), 4)}
    assert np.isfinite(oof_raw).all()
    oof_p = ev7.apply_causal_ewma(df, oof_raw, halflife_s=270.0) if apply_ewma else oof_raw
    return oof_p, coefs

def eval_grid_once_and_select(df, probs, tor, spc, hcov, label, max_km_per_day):
    """Evaluates THR_GRID ONCE with exact km_by_day, then returns BOTH:
       (ev_unconstrained, ev_matched_burden, grid_curve)."""
    yrs = df['yr'].to_numpy()
    inner = {}; fires = {}; km_yr = {}; n_days_yr = {}; curve = []
    for y in YEARS:
        n_days_yr[str(y)] = int(df.loc[yrs == y, 'day'].nunique())
    t0 = time.time()
    for cfg in THR_GRID:
        te, tc, ti, kq = cfg
        fm = apply_causal_antiblip_mask(df, probs, 'fused_track_id', te, tc, ti, kq)
        fires[cfg] = fm
        e = evaluate_causal_p7(df, fm, tor, spc, hcov, cone_mode='fixed', compute_km2hr=True)
        inner[cfg] = e['yr_stats']
        km_yr[cfg] = {str(y): float(sum(v for d, v in e['km_by_day'].items() if d.startswith(str(y)))) for y in YEARS}
        curve.append({
            'cfg': list(cfg), 'eps': int(e['n_episodes']),
            'pod': round(e['pod_pt'], 4), 'far_pt': round(e['far_ep_pt'], 4),
            'csi_rate': round(e['csi_ep_pt'], 4), 'km2_hr': round(e['km2_hr'], 0),
        })
        print(f'  [{label}] {cfg}: eps={e["n_episodes"]:3d} POD={e["pod_pt"]:.3f} FAR={e["far_ep_pt"]:.3f} '
              f'CSI_r={e["csi_ep_pt"]:.4f} km2hr={e["km2_hr"]:,.0f}', flush=True)

    def select_nested(cap_per_day):
        chosen = {}; outer = np.zeros(len(df), bool)
        for oy in YEARS:
            best, bsc = None, -1.0
            o_yrs = [y for y in YEARS if y != oy]
            for cfg in THR_GRID:
                if cap_per_day is not None:
                    tot_km = sum(km_yr[cfg][str(y)] for y in o_yrs)
                    tot_d = sum(n_days_yr[str(y)] for y in o_yrs)
                    if (tot_km / max(tot_d, 1)) > cap_per_day:
                        continue
                sc_v = [inner[cfg][str(y)]['csi'] for y in o_yrs if str(y) in inner[cfg]]
                sc = 0.65 * float(np.mean(sc_v)) + 0.35 * float(np.min(sc_v))
                if sc > bsc:
                    bsc, best = sc, cfg
            if best is None:
                best = min(THR_GRID, key=lambda c: sum(km_yr[c][str(y)] for y in o_yrs))
            chosen[str(oy)] = list(best)
            m = yrs == oy
            outer[m] = fires[best][m]
        ev = evaluate_causal_p7(df, outer, tor, spc, hcov, cone_mode='fixed', compute_km2hr=True)
        ev['chosen_by_yr'] = chosen
        return normalize_torcast_ev(ev)

    ev_u = select_nested(None)
    ev_m = select_nested(max_km_per_day)
    print(f'  => [{label}] DONE ({time.time()-t0:.1f}s) | '
          f'UNCON: CSI_r={csi_rate(ev_u["tor_hit_pt"].mean(), 1-np.mean([e["hit_pt"] for e in ev_u["eps"]])):.4f} km2hr={ev_u["km2_hr"]:,.0f} | '
          f'MATCH: CSI_r={csi_rate(ev_m["tor_hit_pt"].mean(), 1-np.mean([e["hit_pt"] for e in ev_m["eps"]])):.4f} km2hr={ev_m["km2_hr"]:,.0f}', flush=True)
    return ev_u, ev_m, curve

def main():
    T0 = time.time()
    man = json.load(open(BASE7B / 'archive_manifest_v7b.json'))
    radars = man['radars']
    t1 = [w for w in man['tier1_windows'] if w['tier'] == 'tier1']
    all_days = sorted(set(w['day'] for w in t1))
    grid_gdf = gpd.read_file('/workspace/tornado-research/phase1/data/grid_cells.geojson').to_crs('EPSG:5070')
    dom = grid_gdf.geometry.union_all()
    hcov_all = ev7.build_domain_cov(t1, radars, dom)

    spc = pd.read_parquet(CACHE7B / 'spc_tier1_2017_2023.parquet')
    spc['ts_utc'] = pd.to_datetime(spc['ts_utc'], utc=True); spc['ts_end'] = pd.to_datetime(spc['ts_end'], utc=True)
    spc = prep_tor(spc)
    tor_all = prep_tor(ev7.add_dist_min(ev7.load_covered_tornadoes(spc, hcov_all), t1, radars))
    all_days = sorted(set(all_days) | set(tor_all['day_utc']))
    print(f'Tier-1: {len(all_days)} days, {len(t1)} windows, {len(tor_all)} tornadoes ({int((tor_all.mag>=2).sum())} EF2+)', flush=True)

    df = prep_eval_df(pd.read_parquet(CACHE7B / 'tracked_tier1_v7b.parquet'))
    oof7b = np.load(CACHE7B / 'oof_preds_tier1_v7b.npz')
    oof7d = np.load(OUT7D / 'oof_spatial_tier1_v7d.npz')
    assert (df['yr'].to_numpy() == oof7b['yr']).all() and (df['yr'].to_numpy() == oof7d['yr']).all()
    assert len(df) == 559012 and np.isfinite(oof7d['logit_sp']).all()

    p_p6 = oof7b['p_p6'].astype(np.float64)
    p_c0 = oof7b['p_c0'].astype(np.float64)
    z_tab_p6 = logit(np.clip(p_p6, 1e-5, 1.0 - 1e-5))
    z_tab_c0 = logit(np.clip(p_c0, 1e-5, 1.0 - 1e-5))
    z_sp = oof7d['logit_sp'].astype(np.float64)
    y = df['y_any30'].to_numpy(np.int8)
    yrs = df['yr'].to_numpy(np.int32)
    rng_all = assign_range(tor_all, df)

    nws = gpd.read_parquet(CACHE7B / 'nws_tor_polygons_2017_2023.parquet')
    for c in ['ts_issue', 'ts_expire', 'ts_init_issue', 'ts_init_expire']:
        nws[c] = pd.to_datetime(nws[c], utc=True)
    ev_nws_i, ev_nws_u = eval_nws_compatible(nws, spc, tor_all, hcov_all)
    nws_i_km_per_day = ev_nws_i['km2_hr'] / len(all_days)
    print(f'NWS Init: eps={ev_nws_i["n_episodes"]} km2hr={ev_nws_i["km2_hr"]:,.0f} ({nws_i_km_per_day:,.1f}/day)', flush=True)
    print(f'NWS Union: eps={ev_nws_u["n_episodes"]} km2hr={ev_nws_u["km2_hr"]:,.0f}', flush=True)

    # Low-DOF fusion (3 params per outer fold: w_tab, w_sp, intercept)
    p_fus_raw, coefs_raw = fit_fusion_loyo(df, z_tab_p6, z_sp, y, yrs, C=1.0, apply_ewma=False)
    p_fus_ewma, _ = fit_fusion_loyo(df, z_tab_p6, z_sp, y, yrs, C=1.0, apply_ewma=True)
    p_sp_raw = expit(z_sp)
    p_sp_ewma = ev7.apply_causal_ewma(df, p_sp_raw, halflife_s=270.0)
    p_fus_c0, coefs_c0 = fit_fusion_loyo(df, z_tab_c0, z_sp, y, yrs, C=1.0, apply_ewma=False)

    scan = {}
    dv = df['dv_g2g'].to_numpy(np.float64); dist = df['dist_km'].to_numpy(np.float64)
    for nm, pr in [('7B_P6_raw', p_p6), ('7B_C0_ewma', p_c0),
                   ('7D_Spatial_raw', p_sp_raw), ('7D_Spatial_ewma', p_sp_ewma),
                   ('7D_Fusion_raw', p_fus_raw), ('7D_Fusion_ewma', p_fus_ewma), ('7D_Fusion_C0raw', p_fus_c0)]:
        d = {}
        for sn, m in [('all', np.ones(len(df), bool)), ('weak_dv_lt40', dv < 40),
                      ('strong_dv_ge40', dv >= 40), ('close_lt50km', dist < 50), ('yr_2018', yrs == 2018)]:
            d[sn] = {
                'roc_auc': round(float(roc_auc_score(y[m], pr[m])), 4),
                'pr_auc': round(float(average_precision_score(y[m], pr[m])), 4),
                'brier': round(float(brier_score_loss(y[m], pr[m])), 5),
            }
        scan[nm] = d
        print(f"SCAN {nm:16s}: ALL={d['all']['roc_auc']:.4f}/{d['all']['pr_auc']:.4f} (Br {d['all']['brier']:.5f}) | "
              f"weak<40={d['weak_dv_lt40']['pr_auc']:.4f} | <50km={d['close_lt50km']['pr_auc']:.4f} | 2018={d['yr_2018']['pr_auc']:.4f}", flush=True)

    # Fit ALL-Tier-1 frozen fusion coefs (Step 4)
    lr_all = LogisticRegression(C=1.0, solver='lbfgs', max_iter=500)
    lr_all.fit(np.column_stack([z_tab_p6, z_sp]), y)
    frozen_fusion_coefs = {
        'input': 'logit(p_tab_p6), logit_sp_cnn -> logistic -> causal_ewma(halflife_s=270)',
        'w_tab': round(float(lr_all.coef_[0, 0]), 6),
        'w_sp': round(float(lr_all.coef_[0, 1]), 6),
        'intercept': round(float(lr_all.intercept_[0]), 6),
        'C': 1.0,
    }
    print(f'Fusion LOYO coefs (z_tab_p6, z_sp): {coefs_raw}', flush=True)
    print(f'Frozen ALL-Tier-1 fusion coefs: {frozen_fusion_coefs}', flush=True)

    np.savez_compressed(
        OUT7D / 'oof_fusion_tier1_v7d.npz',
        p_fus_raw=p_fus_raw.astype(np.float32), p_fus_ewma=p_fus_ewma.astype(np.float32),
        p_sp_ewma=p_sp_ewma.astype(np.float32), yr=yrs, day=df['day'].to_numpy(),
    )

    print('\n=== EPISODE NESTED LOYO (SHARED GRID EVAL -> UNCON + MATCHED-BURDEN) ===', flush=True)
    curves = {}
    ev_7b_u, ev_7b_m, curves['7B_Tab_C0'] = eval_grid_once_and_select(df, p_c0, tor_all, spc, hcov_all, '7B_Tab_C0', nws_i_km_per_day)
    ev_sp_u, ev_sp_m, curves['7D_Sp_EWMA'] = eval_grid_once_and_select(df, p_sp_ewma, tor_all, spc, hcov_all, '7D_Sp_EWMA', nws_i_km_per_day)
    ev_fu_u, ev_fu_m, curves['7D_Fus_EWMA'] = eval_grid_once_and_select(df, p_fus_ewma, tor_all, spc, hcov_all, '7D_Fus_EWMA', nws_i_km_per_day)
    ev_fr_u, ev_fr_m, curves['7D_Fus_Raw'] = eval_grid_once_and_select(df, p_fus_raw, tor_all, spc, hcov_all, '7D_Fus_Raw', nws_i_km_per_day)

    models_ev = {
        'NWS_Initial_Audited': ev_nws_i,
        'NWS_Union_Audited': ev_nws_u,
        '7B_Tab_C0_Uncon': ev_7b_u,
        '7D_Sp_EWMA_Uncon': ev_sp_u,
        '7D_Fus_EWMA_Uncon': ev_fu_u,
        '7D_Fus_Raw_Uncon': ev_fr_u,
        '7B_Tab_C0_MatchB': ev_7b_m,
        '7D_Sp_EWMA_MatchB': ev_sp_m,
        '7D_Fus_EWMA_MatchB': ev_fu_m,
        '7D_Fus_Raw_MatchB': ev_fr_m,
    }
    summaries = {nm: summarize_unified(ev, tor_all, rng_all) for nm, ev in models_ev.items()}

    td = tor_all['day_utc'].to_numpy(); tm = tor_all['mag'].to_numpy()
    boots = {
        '7D_Fus_EWMA_Uncon_vs_7B_C0_Uncon': paired_boot_unified(all_days, td, tm, ev_7b_u, ev_fu_u),
        '7D_Fus_EWMA_Uncon_vs_NWS_Initial': paired_boot_unified(all_days, td, tm, ev_nws_i, ev_fu_u),
        '7D_Fus_EWMA_Uncon_vs_NWS_Union': paired_boot_unified(all_days, td, tm, ev_nws_u, ev_fu_u),
        '7D_Fus_Raw_Uncon_vs_7B_C0_Uncon': paired_boot_unified(all_days, td, tm, ev_7b_u, ev_fr_u),
        '7D_Sp_EWMA_Uncon_vs_7B_C0_Uncon': paired_boot_unified(all_days, td, tm, ev_7b_u, ev_sp_u),
        '7D_Fus_EWMA_MatchB_vs_7B_C0_MatchB': paired_boot_unified(all_days, td, tm, ev_7b_m, ev_fu_m),
        '7D_Fus_EWMA_MatchB_vs_NWS_Initial': paired_boot_unified(all_days, td, tm, ev_nws_i, ev_fu_m),
        '7D_Fus_EWMA_MatchB_vs_NWS_Union': paired_boot_unified(all_days, td, tm, ev_nws_u, ev_fu_m),
        '7D_Fus_Raw_MatchB_vs_NWS_Initial': paired_boot_unified(all_days, td, tm, ev_nws_i, ev_fr_m),
        '7B_C0_Uncon_vs_NWS_Initial': paired_boot_unified(all_days, td, tm, ev_nws_i, ev_7b_u),
        '7B_C0_MatchB_vs_NWS_Initial': paired_boot_unified(all_days, td, tm, ev_nws_i, ev_7b_m),
    }

    print('\n=== UNIFIED APPLES-TO-APPLES TIER-1 SUMMARY (54 days, 656 tor, 135 EF2+) ===')
    print(f"{'Model':20s} {'Eps':>4s} {'POD':>6s} {'EF2+':>6s} {'<50km':>6s} {'FAR_p':>6s} {'CSI_r':>6s} {'CSI_c':>6s} {'TrkCSI':>6s} {'Lead':>5s} {'Area':>5s} {'km2-hr':>10s}")
    for nm, s in summaries.items():
        p50 = s['pod_by_range']['<50km']['pod']
        print(f"{nm:20s} {s['n_episodes']:4d} {s['pod_pt']:6.3f} {s['ef2_pod']:6.3f} {p50:6.3f} {s['far_pt']:6.3f} "
              f"{s['csi_rate_pt']:6.4f} {s['csi_count_pt']:6.4f} {s['csi_rate_trk']:6.4f} {s['lead_min']:5.1f} {s['area_km2']:5.0f} {s['km2_hr']:10,.0f}")

    res = {
        'scope': 'STRICTLY_TIER1_2017_2023_ZERO_TIER2_TIER3_ACCESS',
        'n_days': len(all_days), 'n_windows': len(t1),
        'n_tor': int(len(tor_all)), 'n_ef2': int((tor_all.mag >= 2).sum()),
        'nws_init_km2hr_per_day': round(nws_i_km_per_day, 2),
        'scan_metrics': scan,
        'fusion_coefs_loyo': coefs_raw,
        'fusion_coefs_c0_loyo': coefs_c0,
        'frozen_fusion_coefs_all_tier1': frozen_fusion_coefs,
        'grid_curves': curves,
        'summaries': summaries,
        'bootstraps_B2000': boots,
        'runtime_s': round(time.time() - T0, 1),
    }
    (OUT7D / 'phase7d_results.json').write_text(json.dumps(res, indent=2))
    print(f'\nDONE phase7d_fusion_loyo in {res["runtime_s"]}s -> phase7d_results.json', flush=True)

if __name__ == '__main__':
    main()
