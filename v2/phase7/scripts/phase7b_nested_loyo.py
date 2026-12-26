"""
TorCast v2 Phase 7B -- Audited strictly causal Nested LOYO on the expanded Tier-1 archive (2017-2023 ONLY).
ZERO Tier 2 (2024-2025) / Tier 3 (2025-2026) radar or outcomes.

Uses the Phase 7A/7C audited causal evaluator (phase7c_hazard.evaluate_causal_p7):
  no stride-2 skipping, cone-by-cone causal hits (no retroactive union credit), point-in-time union km2-hr.
Policy thresholds (thr_e, thr_c, thr_i) chosen per outer year using ONLY the other 6 Tier-1 years.
"""
import json, sys, time, math, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
from scipy.special import logit, expit
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss

BASE = Path('/workspace/tornado-research/torcast_v2_phase7b')
CACHE = BASE / 'cache'
sys.path.insert(0, str(BASE))
sys.path.insert(0, '/workspace/tornado-research/torcast_v2_phase7')
import eval_verify_v7b as ev7
import phase7c_hazard as p7c
from phase7c_hazard import evaluate_causal_p7, paired_day_boot, apply_causal_antiblip_mask

YEARS = [2017, 2018, 2019, 2020, 2021, 2022, 2023]
THR_GRID = [
    (0.11, 0.09, 0.30, 2), (0.12, 0.10, 0.32, 2), (0.13, 0.10, 0.34, 2),
    (0.14, 0.11, 0.34, 2), (0.14, 0.11, 0.36, 2), (0.15, 0.12, 0.36, 2),
    (0.15, 0.12, 0.38, 2), (0.16, 0.12, 0.38, 2), (0.16, 0.13, 0.40, 2),
    (0.17, 0.13, 0.40, 2), (0.18, 0.14, 0.42, 2), (0.19, 0.15, 0.44, 2),
    (0.20, 0.16, 0.46, 2), (0.22, 0.17, 0.48, 2), (0.15, 0.12, 0.34, 2),
    (0.17, 0.14, 0.38, 2), (0.18, 0.13, 0.38, 2), (0.20, 0.15, 0.42, 2),
]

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
    """Retrospective range bin: radar range of the storm object nearest the tornado start within [t0-30m, t0+5m]."""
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
    # fallback: nearest covering radar distance
    if 'dist_min_km' in tor.columns:
        out = np.where(np.isfinite(out), out, tor['dist_min_km'].to_numpy())
    return out

def range_pod(tor, hit, rng):
    res = {}
    for lbl, a, b in [('<25km', 0, 25), ('25-50km', 25, 50), ('<50km', 0, 50), ('50-100km', 50, 100), ('>=100km', 100, 1e9)]:
        m = (rng >= a) & (rng < b)
        res[lbl] = {'n': int(m.sum()), 'hits': int(hit[m].sum()), 'pod': round(float(hit[m].mean()), 4) if m.any() else None}
    return res

def day_stats_csi(ev, tor):
    td = tor['day_utc'].to_numpy(); hit = ev['tor_hit_pt']
    ds = {}
    for d in sorted(set(td) | set(e['day'] for e in ev['eps'])):
        mt = td == d
        eps = [e for e in ev['eps'] if e['day'] == d]
        ds[d] = (int(hit[mt].sum()), int(mt.sum() - hit[mt].sum()), int(sum(1 for e in eps if not e['hit_pt'])))
    return ds

def nested_policy(df, probs, tor, spc, hcov, years, label):
    yrs = df['yr'].to_numpy()
    inner = {}; fires = {}
    for cfg in THR_GRID:
        te, tc, ti, kq = cfg
        fm = apply_causal_antiblip_mask(df, probs, 'fused_track_id', te, tc, ti, kq)
        fires[cfg] = fm
        e = evaluate_causal_p7(df, fm, tor, spc, None, cone_mode='fixed', compute_km2hr=False)
        inner[cfg] = e['yr_stats']
        print(f'  [{label}] grid {cfg}: eps={e["n_episodes"]} POD={e["pod_pt"]:.3f} FAR={e["far_ep_pt"]:.3f} CSI={e["csi_ep_pt"]:.4f}', flush=True)
    chosen = {}; outer = np.zeros(len(df), bool)
    for oy in years:
        best, bsc = None, -1.0
        for cfg in THR_GRID:
            sc_v = [inner[cfg][str(y)]['csi'] for y in years if y != oy and str(y) in inner[cfg]]
            sc = 0.65 * float(np.mean(sc_v)) + 0.35 * float(np.min(sc_v))
            if sc > bsc: bsc, best = sc, cfg
        chosen[str(oy)] = list(best)
        m = yrs == oy
        outer[m] = fires[best][m]
    ev = evaluate_causal_p7(df, outer, tor, spc, hcov, cone_mode='fixed', compute_km2hr=True)
    ev['chosen_by_yr'] = chosen
    ev['fire_mask'] = outer
    return ev

def fixed_policy(df, probs, tor, spc, hcov, cfg=(0.15, 0.12, 0.38, 2)):
    fm = apply_causal_antiblip_mask(df, probs, 'fused_track_id', *cfg)
    ev = evaluate_causal_p7(df, fm, tor, spc, hcov, cone_mode='fixed', compute_km2hr=True)
    ev['fire_mask'] = fm
    return ev

def summarize(ev, tor, rng):
    return {
        'n_episodes': ev['n_episodes'], 'n_cones': ev['n_cones'],
        'pod': round(ev['pod_pt'], 4), 'pre_td_pod': round(ev['pod_pre'], 4), 'pod_trk': round(ev['pod_trk'], 4),
        'ef2_pod': round(ev['pod_ef2'], 4), 'far': round(ev['far_ep_pt'], 4), 'far_trk': round(ev['far_ep_trk'], 4),
        'ep_csi': round(ev['csi_ep_pt'], 4), 'track_csi': round(ev['csi_ep_trk'], 4),
        'lead_min': round(ev['med_lead_pre_min'], 2), 'area_km2': round(ev['med_area_km2'], 1),
        'km2_hr': round(ev['km2_hr'], 0),
        'yr_stats': {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in ev['yr_stats'].items()},
        'pod_by_range': range_pod(tor, ev['tor_hit_pt'], rng),
        'chosen_by_yr': ev.get('chosen_by_yr'),
    }

def boot(ev_b, ev_a, tor):
    days = sorted(set(tor['day_utc']) | set(w['day'] for w in man_windows))
    b = paired_day_boot(days, tor['day_utc'].to_numpy(), tor['mag'].to_numpy(), ev_a, ev_b, B=2000, seed=42)
    out = {}
    for k in ['csi', 'far', 'pod', 'ef2_pod', 'med_lead_pre_min', 'km2_hr']:
        v = b[k]
        out[k] = {'diff_b_minus_a': round(v['obs_diff'], 4), 'ci95': [round(v['ci95'][0], 4), round(v['ci95'][1], 4)],
                  'p_two_sided_centered': round(v['p_two_sided_centered'], 4), 'p_two_sided_perc': round(v['p_two_sided_perc'], 4)}
    return out

def scan_metrics(y, p):
    ok = np.isfinite(p)
    return {'pr_auc': round(float(average_precision_score(y[ok], p[ok])), 4), 'roc_auc': round(float(roc_auc_score(y[ok], p[ok])), 4),
            'brier': round(float(brier_score_loss(y[ok], p[ok])), 5)}

def loyo_fixed_iters(df, feats, years, label_col='y_any30'):
    return ev7.run_loyo_oof(df, feats, years, label_col=label_col)

man_windows = None

def main():
    global man_windows
    T0 = time.time()
    man = json.load(open(BASE / 'archive_manifest_v7b.json'))
    radars = man['radars']
    t1 = [w for w in man['tier1_windows'] if w['tier'] == 'tier1']
    man_windows = t1
    orig = [w for w in t1 if w.get('is_orig_p2')]
    grid_gdf = gpd.read_file('/workspace/tornado-research/phase1/data/grid_cells.geojson').to_crs('EPSG:5070')
    dom = grid_gdf.geometry.union_all()
    hcov_all = ev7.build_domain_cov(t1, radars, dom)
    hcov_orig = ev7.build_domain_cov(orig, radars, dom)

    spc = pd.read_parquet(CACHE / 'spc_tier1_2017_2023.parquet')
    spc['ts_utc'] = pd.to_datetime(spc['ts_utc'], utc=True); spc['ts_end'] = pd.to_datetime(spc['ts_end'], utc=True)
    assert spc['ts_utc'].dt.year.between(2017, 2023).all()
    spc_e = prep_tor(spc)
    spc = spc_e  # carries pt_5070 / trk_5070 for the NWS audited evaluator
    tor_all = prep_tor(ev7.add_dist_min(ev7.load_covered_tornadoes(spc, hcov_all), t1, radars))
    tor_orig = prep_tor(ev7.add_dist_min(ev7.load_covered_tornadoes(spc, hcov_orig), orig, radars))
    print(f'Covered tornadoes Tier-1={len(tor_all)} (EF2+ {int((tor_all.mag>=2).sum())}) | orig21d={len(tor_orig)} (EF2+ {int((tor_orig.mag>=2).sum())})', flush=True)

    df = prep_eval_df(pd.read_parquet(CACHE / 'tracked_tier1_v7b.parquet'))
    # Legacy <=2.7 deg archive: read ONLY train/val split (2021-2023); test split (2024-2025) never materialized
    old = pd.read_parquet('/workspace/tornado-research/torcast_v2_phase2/cache/tracked_couplets_p2.parquet',
                          filters=[('split', 'in', ['train', 'val'])])
    old = old[old['day'].str[:4].isin(['2021', '2022', '2023'])].reset_index(drop=True)
    old = prep_eval_df(old)
    dfo = df[df['is_orig_p2']].copy().reset_index(drop=True)
    print(f'rows: tier1={len(df)} orig21_new={len(dfo)} legacy21={len(old)}', flush=True)

    shared = [c for c in ev7.SHARED_FEATS if c in df.columns and c in old.columns]
    feats = shared + [c for c in ev7.V7B_EXTRA_FEATS if c in df.columns]
    print(f'features shared={len(shared)} v7b={len(feats)}', flush=True)

    rng_all = assign_range(tor_all, df)
    rng_orig = assign_range(tor_orig, dfo)

    R = {'scope': 'STRICTLY_TIER1_2017_2023_ZERO_TIER2_TIER3_ACCESS',
         'n_tor_tier1': int(len(tor_all)), 'n_ef2_tier1': int((tor_all.mag >= 2).sum()),
         'n_tor_orig21': int(len(tor_orig)), 'n_ef2_orig21': int((tor_orig.mag >= 2).sum()),
         'n_features_shared': len(shared), 'n_features_v7b': len(feats)}

    # ---------- Exp A: tilt fix on the original 21 days (2021-2023 LOYO) ----------
    print('--- Exp A: legacy <=2.7deg vs 7B causal >2.7deg on original 21 days ---', flush=True)
    cA = CACHE / 'oof_expA_orig21_v7b.npz'
    if cA.exists():
        zA = np.load(cA); p_old, p_new_o, p_new_o_sh = zA['p_old'], zA['p_new_o'], zA['p_new_o_sh']
    else:
        p_old = loyo_fixed_iters(old, shared, [2021, 2022, 2023])
        p_new_o = loyo_fixed_iters(dfo, feats, [2021, 2022, 2023])
        p_new_o_sh = loyo_fixed_iters(dfo, shared, [2021, 2022, 2023])
        np.savez_compressed(cA, p_old=p_old, p_new_o=p_new_o, p_new_o_sh=p_new_o_sh)
    A = {}
    evalsA = {}
    for nm, d_, p_ in [('Legacy_2p7_P6Fixed', old, p_old), ('Legacy_2p7_C0', old, expit(0.5*logit(np.clip(p_old,1e-4,1-1e-4)) + 0.5*logit(np.clip(ev7.apply_causal_ewma(old, p_old),1e-4,1-1e-4)))),
                       ('V7B_orig21_P6Fixed', dfo, p_new_o), ('V7B_orig21_C0', dfo, expit(0.5*logit(np.clip(p_new_o,1e-4,1-1e-4)) + 0.5*logit(np.clip(ev7.apply_causal_ewma(dfo, p_new_o),1e-4,1-1e-4)))),
                       ('V7B_orig21_sharedFeats_P6Fixed', dfo, p_new_o_sh), ('V7B_orig21_sharedFeats_C0', dfo, expit(0.5*logit(np.clip(p_new_o_sh,1e-4,1-1e-4)) + 0.5*logit(np.clip(ev7.apply_causal_ewma(dfo, p_new_o_sh),1e-4,1-1e-4))))]:
        e = nested_policy(d_, np.asarray(p_, float), tor_orig, spc_e, hcov_orig, [2021, 2022, 2023], nm)
        evalsA[nm] = e; A[nm] = summarize(e, tor_orig, rng_orig)
        print(nm, json.dumps({k: A[nm][k] for k in ['n_episodes','pod','ef2_pod','far','ep_csi','track_csi','lead_min','km2_hr']}), A[nm]['pod_by_range'], flush=True)
    A['scan'] = {'legacy': scan_metrics(old['y_any30'].to_numpy(), p_old), 'v7b': scan_metrics(dfo['y_any30'].to_numpy(), p_new_o),
                 'v7b_shared': scan_metrics(dfo['y_any30'].to_numpy(), p_new_o_sh)}
    A['boot_v7bC0_vs_legacyC0'] = boot(evalsA['V7B_orig21_C0'], evalsA['Legacy_2p7_C0'], tor_orig)
    A['boot_v7bP6_vs_legacyP6'] = boot(evalsA['V7B_orig21_P6Fixed'], evalsA['Legacy_2p7_P6Fixed'], tor_orig)
    A['boot_v7bSharedC0_vs_legacyC0'] = boot(evalsA['V7B_orig21_sharedFeats_C0'], evalsA['Legacy_2p7_C0'], tor_orig)
    R['expA_tilt_fix_orig21'] = A

    # ---------- Exp B: full 54-day Tier-1 nested LOYO ----------
    print('--- Exp B: full 54-day Tier-1 nested LOYO 2017-2023 ---', flush=True)
    cB = CACHE / 'oof_expB_raw_v7b.npz'
    if cB.exists():
        p_all = np.load(cB)['p_all']
    else:
        p_all = loyo_fixed_iters(df, feats, YEARS)
        np.savez_compressed(cB, p_all=p_all)
    lp = logit(np.clip(p_all, 1e-4, 1 - 1e-4))
    e_lp = logit(np.clip(ev7.apply_causal_ewma(df, p_all), 1e-4, 1 - 1e-4))
    p_c0 = expit(0.5 * lp + 0.5 * e_lp).astype(np.float32)
    np.savez_compressed(CACHE / 'oof_preds_tier1_v7b.npz', p_p6=p_all, p_c0=p_c0, yr=df['yr'].to_numpy(), day=df['day'].to_numpy().astype(str))
    eP6 = nested_policy(df, p_all.astype(float), tor_all, spc_e, hcov_all, YEARS, 'P6_FixedCone')
    eC0 = nested_policy(df, p_c0.astype(float), tor_all, spc_e, hcov_all, YEARS, 'C0_CausalEWMA')
    eP6f = fixed_policy(df, p_all.astype(float), tor_all, spc_e, hcov_all)
    eC0f = fixed_policy(df, p_c0.astype(float), tor_all, spc_e, hcov_all)
    B = {
        'P6_FixedCone_NestedLOYO': summarize(eP6, tor_all, rng_all),
        'C0_CausalEWMA_NestedLOYO': summarize(eC0, tor_all, rng_all),
        'P6_FixedCone_FrozenP6Thr_0.15_0.12_0.38': summarize(eP6f, tor_all, rng_all),
        'C0_CausalEWMA_FrozenP6Thr_0.15_0.12_0.38': summarize(eC0f, tor_all, rng_all),
        'scan': {'P6': scan_metrics(df['y_any30'].to_numpy(), p_all), 'C0': scan_metrics(df['y_any30'].to_numpy(), p_c0)},
        'boot_C0_vs_P6_nested': boot(eC0, eP6, tor_all),
    }
    # NWS audited reference on the same 54 days
    nws = gpd.read_parquet(CACHE / 'nws_tor_polygons_2017_2023.parquet')
    for c in ['ts_issue', 'ts_expire', 'ts_init_issue', 'ts_init_expire']:
        nws[c] = pd.to_datetime(nws[c], utc=True)
    ni, nu = ev7.eval_nws_audited(nws, spc, tor_all, hcov_all)
    B['NWS_Init_Audited'] = {k: v for k, v in ni.items() if k != 'day_stats'}
    B['NWS_Union_Audited_causal'] = {k: v for k, v in nu.items() if k != 'day_stats'}
    bs = {}
    for nm, e in [('P6_FixedCone_NestedLOYO', eP6), ('C0_CausalEWMA_NestedLOYO', eC0)]:
        ds = day_stats_csi(e, tor_all)
        for nn, n in [('NWS_Init', ni), ('NWS_Union', nu)]:
            bs[f'{nm}_vs_{nn}'] = ev7.paired_day_bootstrap({'day_stats': ds}, n)
    B['boot_vs_nws_epcsi'] = bs
    R['expB_full_54d_nested_loyo'] = B
    R['runtime_s'] = round(time.time() - T0, 1)
    (BASE / 'phase7b_nested_results.json').write_text(json.dumps(R, indent=2, default=float))
    print('DONE nested', R['runtime_s'], flush=True)

if __name__ == '__main__':
    main()
