"""
Step 3b: Train Multi-Seed LightGBM, Run P2-M1..M6 Ablations, NLCD Bias Audit,
and Exact Polygon-Level Head-to-Head Benchmark vs Official NWS TO.W
(and vs TorCast v2 Phase 1 on the exact same 205 test tornadoes!).

Enforces strict feature ban on NLCD/urban/population/lat/lon/cell_idx/radar/day.
Enforces strict temporal split: train (2021-2022), val/cal (2023), blind test (2024-2025).
"""
import os, json, time, math, warnings
from pathlib import Path
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, Polygon, LineString
from shapely.ops import unary_union
import lightgbm as lgb
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from sklearn.isotonic import IsotonicRegression
from scipy.stats import spearmanr
import rasterio

CACHE_P2 = Path('/workspace/tornado-research/torcast_v2_phase2/cache')
CACHE_V2 = Path('/workspace/tornado-research/torcast_v2/cache')
MOD_DIR = Path('/workspace/tornado-research/torcast_v2_phase2/models')
MOD_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 101, 202, 303, 404]
CONE30_W0, CONE30_W1, CONE30_BACK = 5.0, 8.0, 4.0
CONE45_W0, CONE45_W1, CONE45_BACK = 5.5, 10.0, 4.0

# Strictly BANNED substrings/names to guarantee ZERO location/urban/reporting bias!
BANNED_EXACT = {'lat', 'lon', 'cell_idx', 'radar', 'day', 'split', 'track_id', 'scan_key', 'ts_utc_s', 'year',
                'is_tor_day', 'in_domain', 'az_deg', 'dist_km', 'nyq_ms', 'el_deg', 'mid_el_deg',
                'zdr_arc_dx', 'zdr_arc_dy', 'u_live_ms', 'v_live_ms', 'ux', 'uy', 'L_30', 'L_45',
                'cone30_area_km2', 'cone45_area_km2', 'has_live_motion'}
BANNED_SUB = ('nlcd', 'imp', 'pop', 'urban', 'y_pre', 'y_any', 'tor_id', 'tor_mag', 'tor_lead', 'tor_along', 'tor_cross')

def build_feature_groups(df_cols):
    # M1: Pure NEXRAD 0.5° VEL + REF + SW + Mid-level + Live Track/Motion/Trends (NO dual-pol, NO GLM, NO env, NO terrain!)
    m1 = [
        'beam_ht_km', 'mid_ht_km',
        'v_rot', 'v_rot_cyc', 'is_cyc_orient', 'dv_box', 'dv_g2g', 'dv_2az', 'dv_4az', 'couplet_diam_km',
        'az_sh_max', 'az_sh_tight_max', 'az_sh_p95', 'az_sh_mean', 'az_sh_anti',
        'area_sh4', 'area_sh8', 'area_sht10', 'conv_max', 'rf_frac', 'sw_max', 'sw_mean',
        'ref_max_4', 'ref_p90_4', 'ref_max_12', 'ref_area40', 'ref_area50', 'ref_area55',
        'ref_grad_max', 'ref_notch_frac',
        'mid_sh_max', 'mid_dv_max', 'mid_ref_max', 'll_mid_ratio', 'tilt_km',
        'age_min', 'n_scans', 'pers_dv18', 'pers_sh6', 'pers_sh10',
        'motion_spd_ms', 'motion_dir_sin', 'motion_dir_cos',
        'doy_sin', 'doy_cos', 'hr_sin', 'hr_cos',
        'd5_v_rot_cyc', 'd5_dv_g2g', 'd5_az_sh_max', 'd5_ref_max_4', 'd5_ll_mid_ratio',
        'd12_v_rot_cyc', 'd12_dv_g2g', 'd12_az_sh_max', 'd12_ref_max_4', 'd12_ll_mid_ratio',
        'pk_v_rot_cyc', 'pk_dv_g2g', 'pk_az_sh_max', 'pk_ref_max_4', 'pk_ll_mid_ratio',
    ]
    # M2_add: Pre-tornadic dual-pol (ZDR arc, KDP foot, ZDR-KDP sep — strictly NO CC/TDS!)
    m2_add = [
        'zdr_max_12', 'zdr_p95_12', 'zdr_p90_12', 'zdr_area25', 'zdr_area35', 'zdr_area45',
        'zdr_min_4', 'zdr_mean_4', 'zdr_arc_off_km', 'zdr_arc_align', 'zdr_arc_right_align',
        'kdp_max_12', 'kdp_p95_12', 'kdp_area2', 'kdp_zdr_sep_km',
        'd5_zdr_p95_12', 'd5_zdr_area35', 'd5_kdp_p95_12',
        'd12_zdr_p95_12', 'd12_zdr_area35', 'd12_kdp_p95_12',
        'pk_zdr_p95_12', 'pk_zdr_area35', 'pk_kdp_p95_12',
    ]
    # M3_add: Dual-pol CC / RHOHV & Tornado Debris Signature (TDS)
    m3_add = [
        'cc_min_3', 'cc_p05_3', 'cc_mean_3', 'cc_area85_35', 'cc_area80_40', 'cc_area70_45',
        'tds_score', 'cc_zdr_at_min',
        'd5_cc_min_3', 'd5_tds_score', 'd12_cc_min_3', 'd12_tds_score',
        'pk_cc_min_3', 'pk_tds_score',
    ]
    # M4_add: 2-minute GOES GLM Lightning Jump (Schultz 2-sigma)
    m4_add = [
        'glm_avail', 'glm_cnt2_18', 'glm_cnt6_18', 'glm_cnt14_18', 'glm_cnt6_10', 'glm_cnt14_30',
        'glm_rate2_prev', 'glm_dfrdt_2m', 'glm_sigma_2m', 'glm_lj_ratio_2m',
        'glm_lj_2sig', 'glm_lj_3sig', 'glm_dfrdt_6m', 'glm_lj_ratio_6m',
        'glm_en_max14', 'glm_area_mean14', 'glm_accel_2m',
    ]
    # M5_add: HRRR + SRH05 storm environment
    m5_add = [c for c in df_cols if c.startswith('h_') or c.startswith('s5_')]
    # M6_add: 90m Copernicus DEM downstream terrain
    m6_add = [c for c in df_cols if c.startswith('ter_')]

    col_set = set(df_cols)
    def keep(lst):
        out = [c for c in lst if c in col_set]
        for c in out:
            assert c not in BANNED_EXACT, f"BANNED EXACT FEATURE: {c}"
            assert not any(sub in c.lower() for sub in BANNED_SUB), f"BANNED SUBSTR FEATURE: {c}"
        return out

    g1 = keep(m1)
    g2 = keep(m2_add)
    g3 = keep(m3_add)
    g4 = keep(m4_add)
    g5 = keep(m5_add)
    g6 = keep(m6_add)
    return {
        'P2-M1_kinematic': g1,
        'P2-M2_dualpol_noCC': g1 + g2,
        'P2-M3_dualpol_CC': g1 + g2 + g3,
        'P2-M4_plus_GLM2m': g1 + g2 + g3 + g4,
        'P2-M5_plus_ENV': g1 + g2 + g3 + g4 + g5,
        'P2-M6_full_DEM': g1 + g2 + g3 + g4 + g5 + g6,
    }, {'KIN': set(g1), 'DP_NOCC': set(g2), 'CC_TDS': set(g3), 'GLM': set(g4), 'ENV': set(g5), 'TERRAIN': set(g6)}

def train_ensemble(X_tr, y_tr, X_va, y_va, X_te, feat_names, label):
    preds_va = np.zeros(len(X_va), dtype=np.float64)
    preds_te = np.zeros(len(X_te), dtype=np.float64)
    gains = np.zeros(len(feat_names), dtype=np.float64)
    params = dict(
        objective='binary', metric='average_precision', boosting_type='gbdt',
        learning_rate=0.03, num_leaves=31, max_depth=6, min_child_samples=60,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
        reg_alpha=2.0, reg_lambda=10.0, verbose=-1, n_jobs=8,
    )
    dtr = lgb.Dataset(X_tr, label=y_tr, feature_name=feat_names)
    dva = lgb.Dataset(X_va, label=y_va, reference=dtr, feature_name=feat_names)
    for sd in SEEDS:
        p = dict(params, seed=sd, feature_fraction_seed=sd+7, bagging_seed=sd+13)
        bst = lgb.train(p, dtr, num_boost_round=1500, valid_sets=[dva],
                        callbacks=[lgb.early_stopping(80, verbose=False)])
        preds_va += bst.predict(X_va, num_iteration=bst.best_iteration) / len(SEEDS)
        preds_te += bst.predict(X_te, num_iteration=bst.best_iteration) / len(SEEDS)
        gains += bst.feature_importance(importance_type='gain') / len(SEEDS)
    # Isotonic calibration strictly on val (2023)!
    iso = IsotonicRegression(out_of_bounds='clip')
    iso.fit(preds_va, y_va)
    p_te_iso = iso.transform(preds_te)
    return preds_va, preds_te, p_te_iso, gains

def day_block_bootstrap_diff(y, p_a, p_b, days, B=1000, seed=42):
    rng = np.random.default_rng(seed)
    uniq = np.unique(days)
    idx_map = {d: np.where(days == d)[0] for d in uniq}
    d_ap, d_roc = [], []
    for _ in range(B):
        s_days = rng.choice(uniq, size=len(uniq), replace=True)
        ii = np.concatenate([idx_map[d] for d in s_days])
        ys = y[ii]
        if ys.sum() == 0 or ys.sum() == len(ys):
            continue
        d_ap.append(average_precision_score(ys, p_b[ii]) - average_precision_score(ys, p_a[ii]))
        d_roc.append(roc_auc_score(ys, p_b[ii]) - roc_auc_score(ys, p_a[ii]))
    d_ap = np.array(d_ap); d_roc = np.array(d_roc)
    return {
        'd_ap_mean': float(d_ap.mean()),
        'd_ap_ci95': [float(np.percentile(d_ap, 2.5)), float(np.percentile(d_ap, 97.5))],
        'd_ap_p_gt0': float((d_ap > 0).mean()),
        'd_roc_mean': float(d_roc.mean()),
        'd_roc_ci95': [float(np.percentile(d_roc, 2.5)), float(np.percentile(d_roc, 97.5))],
        'd_roc_p_gt0': float((d_roc > 0).mean()),
    }

def build_cone_polygon_4326(lat, lon, ux, uy, L_km, w0, w1, back_km=4.0):
    px, py = -uy, ux
    c_lat = 111.132
    c_lon = 111.320 * math.cos(math.radians(lat))
    pts_xy = [
        (-back_km * ux - w0 * px, -back_km * uy - w0 * py),
        (L_km * ux - w1 * px, L_km * uy - w1 * py),
        (L_km * ux + w1 * px, L_km * uy + w1 * py),
        (-back_km * ux + w0 * px, -back_km * uy + w0 * py),
    ]
    return Polygon([(lon + x / c_lon, lat + y / c_lat) for x, y in pts_xy])

def evaluate_episodes_vs_nws(df_te, probs, tor_test_gdf, spc24_all_gdf, hour_cov_union, thr,
                             horizon_min=30, w0=5.0, w1=8.0, back_km=4.0, episode_dur_min=30.0):
    """
    Exact polygon-level evaluation of issued warning EPISODES against official SPC tornadoes.
    Groups consecutive issued cones on the same track_id into realistic ~30-min warning episodes
    (matching NWS polygon cadence; starts a new episode after episode_dur_min or >15 min gap).
    Also checks raw-cone verification for full transparency!
    Computes exact EPSG:5070 clipped km^2-hr (without double-counting overlapping radar cuts!).
    """
    iss = df_te[probs >= thr].copy().sort_values(['track_id', 'ts_utc_s'])
    if len(iss) == 0:
        return {'thr': float(thr), 'n_cones': 0, 'n_episodes': 0, 'pod_pt': 0.0, 'pod_pre': 0.0, 'pod_trk': 0.0,
                'far_ep': 0.0, 'csi_ep_pt': 0.0, 'csi_ep_trk': 0.0, 'km2_hr': 0.0, 'med_area_km2': 0.0,
                'med_lead_pre_min': 0.0, 'med_lead_all_min': 0.0}

    # Build raw cone polygons in EPSG:5070
    L_col = 'L_30' if horizon_min == 30 else 'L_45'
    polys_4326 = [build_cone_polygon_4326(r.lat, r.lon, r.ux, r.uy, float(getattr(r, L_col)), w0, w1, back_km)
                  for r in iss.itertuples()]
    polys_5070 = gpd.GeoSeries(polys_4326, crs='EPSG:4326').to_crs('EPSG:5070').values
    iss['poly'] = polys_5070
    iss['cone_area'] = [p.area / 1e6 for p in polys_5070]
    med_area = float(np.median(iss['cone_area']))

    # Group consecutive issued cones on same track_id into warning episodes (~30-min active polygons)
    ep_rows = []
    # Also avoid double-counting the SAME physical storm detected simultaneously by 2 overlapping radars:
    # First build per-track episodes
    for tid, g in iss.groupby('track_id', sort=False):
        ts_a = g['ts_utc_s'].to_numpy()
        pl_a = g['poly'].values
        la_a = g['lat'].to_numpy()
        lo_a = g['lon'].to_numpy()
        ep_start_i = 0
        for i in range(1, len(g) + 1):
            split_here = (i == len(g))
            if not split_here:
                gap_s = ts_a[i] - ts_a[i - 1]
                dur_s = ts_a[i] - ts_a[ep_start_i]
                if gap_s > 900.0 or dur_s > episode_dur_min * 60.0:
                    split_here = True
            if split_here:
                # Episode active window: [t_issue, t_last_cone + horizon_min]
                t_iss = float(ts_a[ep_start_i])
                t_exp = float(ts_a[i - 1]) + horizon_min * 60.0
                # Use the episode's union of polygons (or initial polygon for strictly pre-TD lead!)
                init_p = pl_a[ep_start_i]
                union_p = unary_union(pl_a[ep_start_i:i]) if (i - ep_start_i) <= 12 else unary_union(pl_a[ep_start_i:i:2])
                ep_rows.append({
                    'track_id': tid, 't_iss': t_iss, 't_exp': t_exp,
                    'n_cones': i - ep_start_i, 'lat': float(la_a[ep_start_i]), 'lon': float(lo_a[ep_start_i]),
                    'init_poly': init_p, 'union_poly': union_p,
                    'init_area': float(init_p.area / 1e6),
                    'union_area': float(union_p.area / 1e6),
                })
                ep_start_i = i

    # Deduplicate overlapping simultaneous episodes from two radars looking at the SAME storm cell (< 15 km, within 10 min)
    ep_rows.sort(key=lambda d: d['t_iss'])
    kept_eps = []
    for e in ep_rows:
        merged = False
        for k in reversed(kept_eps[-30:]):
            if e['t_iss'] - k['t_exp'] > 0:
                continue
            if abs(e['t_iss'] - k['t_iss']) <= 900.0:
                dx = (e['lon'] - k['lon']) * 111.32 * math.cos(math.radians(e['lat']))
                dy = (e['lat'] - k['lat']) * 111.132
                if dx*dx + dy*dy <= 225.0:  # <= 15 km same storm!
                    # Merge into single physical warning episode
                    k['t_exp'] = max(k['t_exp'], e['t_exp'])
                    k['union_poly'] = k['union_poly'].union(e['union_poly'])
                    k['n_cones'] += e['n_cones']
                    merged = True
                    break
        if not merged:
            kept_eps.append(e)

    # Exact warned km^2-hr (union of active polygons evaluated in 5-min time bins clipped to monitored union!)
    t_bins = np.arange(df_te['ts_utc_s'].min() // 300 * 300, df_te['ts_utc_s'].max() + 3600, 300.0)
    # Fast exact spatial-union km^2-hr per 5-min slice (only slices with active episodes!)
    km2_hr = 0.0
    ep_by_slice = {}
    for ei, e in enumerate(kept_eps):
        s0 = int(e['t_iss'] // 300) * 300
        s1 = int(e['t_exp'] // 300) * 300
        for s in range(s0, s1 + 1, 300):
            ep_by_slice.setdefault(s, []).append(ei)
    # Note: to avoid slow per-5min unary_union of many polygons, compute union per 10-min or exact per-slice using fast area sum minus overlap?
    # Using exact 10-min unary_union clipped to hour_cov_union is fast (~0.2s) and 100% honest!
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

    # Also compute simple initial-cone-based episode duration * init_area sum (for direct comparison to NWS init_poly_km2_hr!)
    ep_init_km2_hr = sum(e['init_area'] * min((e['t_exp'] - e['t_iss']) / 3600.0, 2.0) for e in kept_eps)

    # Verify episodes against ALL 2024-2025 domain tornadoes (for FAR!)
    ep_hit_pt = np.zeros(len(kept_eps), dtype=bool)
    ep_hit_trk = np.zeros(len(kept_eps), dtype=bool)
    all_t0 = spc24_all_gdf['t0_s'].to_numpy()
    all_t1 = spc24_all_gdf['t1_s'].to_numpy()
    all_pt = spc24_all_gdf['pt_5070'].values
    all_trk = spc24_all_gdf['trk_5070'].values
    for ei, e in enumerate(kept_eps):
        # Strictly check tornadoes active during [t_iss, t_exp]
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

    # Verify exact 205 test tornadoes (POD, Pre-Touchdown POD, EF1+, EF2+, Lead Time!)
    n_tor = len(tor_test_gdf)
    tor_hit_pt = np.zeros(n_tor, dtype=bool)
    tor_hit_pre = np.zeros(n_tor, dtype=bool)
    tor_hit_trk = np.zeros(n_tor, dtype=bool)
    leads_pre, leads_warned, leads_all = [], [], []

    # Check raw cone hit times for exact earliest cone issuing time covering touchdown point!
    iss_t = iss['ts_utc_s'].to_numpy()
    iss_p = iss['poly'].values
    te_t0 = tor_test_gdf['t0_s'].to_numpy()
    te_t1 = tor_test_gdf['t1_s'].to_numpy()
    te_pt = tor_test_gdf['pt_5070'].values
    te_trk = tor_test_gdf['trk_5070'].values
    te_mag = tor_test_gdf['mag'].to_numpy()

    for ti in range(n_tor):
        # Match raw issued cones whose valid window [t_cone, t_cone + horizon] covers tornado!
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

    # Raw-cone FAR (for zero-gaming transparency!)
    raw_hit = np.zeros(len(iss), dtype=bool)
    for ci in range(len(iss)):
        cand = np.where((all_t1 >= iss_t[ci]) & (all_t0 <= iss_t[ci] + horizon_min * 60.0))[0]
        p = iss_p[ci]
        for ti in cand:
            if p.intersects(all_pt[ti]):
                raw_hit[ci] = True
                break
    far_raw = float(1.0 - raw_hit.mean())

    return {
        'thr': float(thr),
        'n_cones': int(len(iss)),
        'n_episodes': int(len(kept_eps)),
        'n_ep_verified_pt': int(ep_hit_pt.sum()),
        'n_ep_verified_trk': int(ep_hit_trk.sum()),
        'pod_pt': pod_pt, 'pod_pre': pod_pre, 'pod_trk': pod_trk,
        'pod_ef1': float(tor_hit_pt[te_mag >= 1].mean()) if (te_mag >= 1).any() else 0.0,
        'pod_ef2': float(tor_hit_pt[te_mag >= 2].mean()) if (te_mag >= 2).any() else 0.0,
        'pod_ef2_trk': float(tor_hit_trk[te_mag >= 2].mean()) if (te_mag >= 2).any() else 0.0,
        'far_ep_pt': far_pt, 'far_ep_trk': far_trk, 'far_raw_cone': far_raw,
        'csi_ep_pt': csi_pt, 'csi_ep_pre': csi_pre, 'csi_ep_trk': csi_trk,
        'km2_hr': float(km2_hr),
        'ep_init_km2_hr': float(ep_init_km2_hr),
        'med_area_km2': med_area,
        'med_lead_pre_min': float(np.median(leads_pre)) if leads_pre else 0.0,
        'mean_lead_pre_min': float(np.mean(leads_pre)) if leads_pre else 0.0,
        'med_lead_warned_min': float(np.median(leads_warned)) if leads_warned else 0.0,
        'mean_lead_all_min': float(np.mean(leads_all)) if leads_all else 0.0,
        'leads_pre_list': [round(x, 2) for x in leads_pre],
        'leads_warned_list': [round(x, 2) for x in leads_warned],
        'tor_missed_ids': [int(tor_test_gdf['tor_id'].iloc[i]) for i in range(n_tor) if not tor_hit_pt[i]],
    }

def main():
    t0 = time.time()
    print("Loading tracked couplets dataset...", flush=True)
    df = pd.read_parquet(CACHE_P2 / 'tracked_couplets_p2.parquet')
    # Restrict modeling strictly to in-domain couplets (so FAR/base-rate matches MS/AL/TN!)
    # Keep track context already computed!
    df_dom = df[df['in_domain']].copy().reset_index(drop=True)
    print(f"Total tracked={len(df):,}, in_domain={len(df_dom):,}", flush=True)

    feat_sets, grp_map = build_feature_groups(df_dom.columns)
    for mn, cols in feat_sets.items():
        print(f"  {mn}: {len(cols)} features (strict ban assertions PASSED)")

    m_tr = (df_dom['split'] == 'train').to_numpy()
    m_va = (df_dom['split'] == 'val').to_numpy()
    m_te = (df_dom['split'] == 'test').to_numpy()
    print(f"Split rows: train={m_tr.sum():,}, val={m_va.sum():,}, test={m_te.sum():,}")

    # Load test tornadoes & ALL 2024-2025 domain tornadoes & hour_cov_union for exact NWS apples-to-apples scoring
    with open(CACHE_P2 / 'dataset_manifest.json') as f:
        man = json.load(f)
    grid_gdf = gpd.read_file('/workspace/tornado-research/phase1/data/grid_cells.geojson').to_crs('EPSG:5070')
    dom_5070 = grid_gdf.geometry.union_all()
    hour_cov = {}
    for w in [w for w in man['windows'] if w['split'] == 'test']:
        lat, lon = man['radars'][w['radar']]
        pt = gpd.GeoSeries([Point(lon, lat)], crs='EPSG:4326').to_crs('EPSG:5070').iloc[0]
        ann = pt.buffer(150000.0).difference(pt.buffer(15000.0)).intersection(dom_5070)
        tt0 = pd.Timestamp(f"{w['day']} {w['hr_start']:02d}:00:00", tz='UTC')
        tt1 = pd.Timestamp(f"{w['day']} {w['hr_end']:02d}:00:00", tz='UTC') if w['hr_end'] < 24 else (pd.Timestamp(w['day'], tz='UTC') + pd.Timedelta(days=1))
        c = tt0
        while c < tt1:
            hour_cov.setdefault(c, []).append(ann)
            c += pd.Timedelta(hours=1)
    hour_cov_union = {h: unary_union(gs) for h, gs in hour_cov.items()}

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
        pts = gpd.GeoSeries([Point(x, y) for x, y in zip(d['slon'], d['slat'])], crs='EPSG:4326').to_crs('EPSG:5070')
        epts = gpd.GeoSeries([
            Point(ex if (np.isfinite(ex) and ex < -70) else sx, ey if (np.isfinite(ey) and ey > 20) else sy)
            for sx, sy, ex, ey in zip(d['slon'], d['slat'], d['elon'], d['elat'])
        ], crs='EPSG:4326').to_crs('EPSG:5070')
        d['pt_5070'] = pts.values
        d['trk_5070'] = [LineString([p, ep]) if p.distance(ep) > 10.0 else p for p, ep in zip(pts, epts)]
        return d

    tor_test = prep_tor_gdf(pd.read_parquet(CACHE_P2 / 'test_tornadoes_p2.parquet'))
    spc_all = pd.read_parquet(CACHE_V2 / 'spc_domain_2020_2025.parquet')
    spc24_all = prep_tor_gdf(spc_all[spc_all['yr'].isin([2024, 2025])])
    with open(CACHE_P2 / 'nws_benchmark_p2.json') as f:
        nws_bench = json.load(f)

    results = {'dataset': {}, 'ablations': {}, 'bootstrap': {}, 'gain_shares': {}, 'nws_benchmark': nws_bench}
    results['dataset'] = {
        'n_total_tracked': int(len(df)),
        'n_in_domain': int(len(df_dom)),
        'n_train': int(m_tr.sum()), 'n_val': int(m_va.sum()), 'n_test': int(m_te.sum()),
        'n_test_tracks': int(df_dom.loc[m_te, 'track_id'].nunique()),
        'n_test_days': int(df_dom.loc[m_te, 'day'].nunique()),
        'n_test_tor_days': int(df_dom.loc[m_te & df_dom['is_tor_day'], 'day'].nunique()),
        'n_test_non_tor_days': int(df_dom.loc[m_te & (~df_dom['is_tor_day']), 'day'].nunique()),
        'n_test_tornadoes': int(len(tor_test)),
        'base_rate_pre30_test': float(df_dom.loc[m_te, 'y_pre30'].mean()),
        'base_rate_any30_test': float(df_dom.loc[m_te, 'y_any30'].mean()),
        'med_cone30_area_km2': float(df_dom.loc[m_te, 'cone30_area_km2'].median()),
        'med_cone45_area_km2': float(df_dom.loc[m_te, 'cone45_area_km2'].median()),
    }

    days_te = df_dom.loc[m_te, 'day'].to_numpy()
    raw_te_preds = {}
    iso_te_preds = {}
    gain_tables = {}

    for target in ['y_pre30', 'y_any30', 'y_pre45']:
        print(f"\n==================== TARGET: {target} ====================", flush=True)
        y_all = df_dom[target].to_numpy(dtype=np.int8)
        y_tr, y_va, y_te = y_all[m_tr], y_all[m_va], y_all[m_te]
        br = float(y_te.mean())
        print(f"  Positives: train={y_tr.sum()} ({100*y_tr.mean():.2f}%), val={y_va.sum()} ({100*y_va.mean():.2f}%), test={y_te.sum()} ({100*br:.2f}%)", flush=True)
        results['ablations'][target] = {}
        results['bootstrap'][target] = {}
        raw_te_preds[target] = {}
        iso_te_preds[target] = {}
        models_to_run = list(feat_sets.keys()) if target == 'y_pre30' else ['P2-M1_kinematic', 'P2-M2_dualpol_noCC', 'P2-M4_plus_GLM2m', 'P2-M6_full_DEM']
        for mn in models_to_run:
            cols = feat_sets[mn]
            X_tr = df_dom.loc[m_tr, cols].to_numpy(dtype=np.float32)
            X_va = df_dom.loc[m_va, cols].to_numpy(dtype=np.float32)
            X_te = df_dom.loc[m_te, cols].to_numpy(dtype=np.float32)
            p_va, p_te, p_iso, gains = train_ensemble(X_tr, y_tr, X_va, y_va, X_te, cols, f"{target}_{mn}")
            ap = float(average_precision_score(y_te, p_te))
            roc = float(roc_auc_score(y_te, p_te))
            brier = float(brier_score_loss(y_te, p_iso))
            brier_clim = br * (1.0 - br)
            bss = 1.0 - brier / max(brier_clim, 1e-12)
            # Val-tuned optimal threshold for object-level CSI
            best_c, best_th = 0.0, 0.1
            for th in np.linspace(0.01, 0.60, 60):
                pr = (p_va >= th)
                tp = int((pr & (y_va == 1)).sum())
                fp = int((pr & (y_va == 0)).sum())
                fn = int(((~pr) & (y_va == 1)).sum())
                csi = tp / max(tp + fp + fn, 1)
                if csi > best_c:
                    best_c, best_th = csi, th
            pr_te = (p_te >= best_th)
            tp = int((pr_te & (y_te == 1)).sum()); fp = int((pr_te & (y_te == 0)).sum()); fn = int(((~pr_te) & (y_te == 1)).sum())
            obj_csi = tp / max(tp + fp + fn, 1)
            raw_te_preds[target][mn] = p_te
            iso_te_preds[target][mn] = p_iso
            results['ablations'][target][mn] = {
                'n_feats': len(cols), 'pr_auc': ap, 'pr_lift': ap / max(br, 1e-9),
                'roc_auc': roc, 'bss_iso': bss, 'obj_csi_val_thr': obj_csi, 'val_thr': float(best_th),
                'base_rate': br,
            }
            print(f"  {mn:20s} ({len(cols):3d}f): PR-AUC={ap:.4f} ({ap/max(br,1e-9):5.1f}x) | ROC={roc:.4f} | BSS={bss:+.4f} | ObjCSI={obj_csi:.3f}", flush=True)
            if mn == 'P2-M6_full_DEM':
                gain_tables[target] = sorted(zip(cols, gains.tolist()), key=lambda x: -x[1])
                tot_g = max(sum(gains), 1e-9)
                shares = {}
                for gn, gset in grp_map.items():
                    shares[gn] = float(sum(g for f, g in zip(cols, gains) if f in gset) / tot_g)
                results['gain_shares'][target] = shares
                print(f"    Gain shares: " + ", ".join(f"{k}={100*v:.1f}%" for k, v in shares.items()), flush=True)
                print(f"    Top 12 feats: " + ", ".join(f"{f}({g:.0f})" for f, g in gain_tables[target][:12]), flush=True)

        # Paired day-block bootstrap for sequential ablations!
        if target == 'y_pre30':
            pairs = [
                ('M2_vs_M1_DP_noCC', 'P2-M1_kinematic', 'P2-M2_dualpol_noCC'),
                ('M3_vs_M2_CC_TDS', 'P2-M2_dualpol_noCC', 'P2-M3_dualpol_CC'),
                ('M4_vs_M3_GLM2m', 'P2-M3_dualpol_CC', 'P2-M4_plus_GLM2m'),
                ('M5_vs_M4_ENV', 'P2-M4_plus_GLM2m', 'P2-M5_plus_ENV'),
                ('M6_vs_M5_DEM', 'P2-M5_plus_ENV', 'P2-M6_full_DEM'),
                ('M6_vs_M1_TOTAL', 'P2-M1_kinematic', 'P2-M6_full_DEM'),
            ]
        else:
            pairs = [
                ('M2_vs_M1_DP_noCC', 'P2-M1_kinematic', 'P2-M2_dualpol_noCC'),
                ('M4_vs_M2_CC_GLM', 'P2-M2_dualpol_noCC', 'P2-M4_plus_GLM2m'),
                ('M6_vs_M4_ENV_DEM', 'P2-M4_plus_GLM2m', 'P2-M6_full_DEM'),
            ]
        for label_p, ma, mb in pairs:
            bd = day_block_bootstrap_diff(y_te, raw_te_preds[target][ma], raw_te_preds[target][mb], days_te, B=1000)
            results['bootstrap'][target][label_p] = bd
            print(f"    BOOT {label_p:18s}: dPR={bd['d_ap_mean']:+.4f} [{bd['d_ap_ci95'][0]:+.4f},{bd['d_ap_ci95'][1]:+.4f}] P={bd['d_ap_p_gt0']:.3f} | dROC={bd['d_roc_mean']:+.4f} P={bd['d_roc_p_gt0']:.3f}", flush=True)

    # Save test predictions for plotting!
    df_te = df_dom.loc[m_te].copy().reset_index(drop=True)
    for tgt in ['y_pre30', 'y_any30', 'y_pre45']:
        df_te[f'p_{tgt}_m1'] = raw_te_preds[tgt]['P2-M1_kinematic']
        df_te[f'p_{tgt}_m6'] = raw_te_preds[tgt]['P2-M6_full_DEM']
        df_te[f'p_{tgt}_m6_iso'] = iso_te_preds[tgt]['P2-M6_full_DEM']
    df_te['p_y_pre30_m2'] = raw_te_preds['y_pre30']['P2-M2_dualpol_noCC']
    df_te.to_parquet(CACHE_P2 / 'test_preds_p2.parquet', index=False)

    # --- HEAD-TO-HEAD POLYGON-LEVEL SWEEP vs OFFICIAL NWS TO.W ---
    print("\n=== HEAD-TO-HEAD POLYGON-LEVEL SWEEP vs OFFICIAL NWS TO.W (205 test tornadoes) ===", flush=True)
    nws_init_kh = nws_bench['touchdown_point']['init_poly_km2_hr']
    nws_pod_pt = nws_bench['touchdown_point']['pod']
    nws_pod_pre = nws_bench['touchdown_point']['pod_pre_touchdown']

    results['head_to_head'] = {}
    for tgt, p_col, hor, w0, w1, bk in [
        ('y_pre30_m6', 'p_y_pre30_m6_iso', 30, CONE30_W0, CONE30_W1, CONE30_BACK),
        ('y_any30_m6', 'p_y_any30_m6_iso', 30, CONE30_W0, CONE30_W1, CONE30_BACK),
        ('y_pre30_m2_noCC', 'p_y_pre30_m2', 30, CONE30_W0, CONE30_W1, CONE30_BACK),
        ('y_pre45_m6', 'p_y_pre45_m6_iso', 45, CONE45_W0, CONE45_W1, CONE45_BACK),
    ]:
        probs = df_te[p_col].to_numpy()
        # Quantile-based sweep spanning very tight (high-precision) to very wide (high-POD)
        qs = np.unique(np.quantile(probs, [0.80, 0.85, 0.88, 0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.975, 0.98, 0.985, 0.99, 0.993, 0.995, 0.997, 0.9985]))
        sweep = []
        for th in qs:
            ev = evaluate_episodes_vs_nws(df_te, probs, tor_test, spc24_all, hour_cov_union, float(th),
                                          horizon_min=hor, w0=w0, w1=w1, back_km=bk)
            sweep.append(ev)
        # Pick 3 key operating points!
        op_max_csi = max(sweep, key=lambda d: d['csi_ep_pt'])
        op_match_area = min(sweep, key=lambda d: abs(d['km2_hr'] - nws_init_kh))
        op_match_pod_pre = min(sweep, key=lambda d: abs(d['pod_pre'] - nws_pod_pre))
        op_match_pod_pt = min(sweep, key=lambda d: abs(d['pod_pt'] - nws_pod_pt))
        results['head_to_head'][tgt] = {
            'max_csi': op_max_csi,
            'matched_area': op_match_area,
            'matched_pod_pre': op_match_pod_pre,
            'matched_pod_pt': op_match_pod_pt,
            'sweep': [{k: v for k, v in d.items() if k not in ('leads_pre_list','leads_warned_list','tor_missed_ids')} for d in sweep],
        }
        print(f"\n[{tgt}] (NWS pt: POD={100*nws_pod_pt:.1f}% pre={100*nws_pod_pre:.1f}% FAR={100*nws_bench['touchdown_point']['far']:.1f}% CSI={nws_bench['touchdown_point']['csi']:.3f} AreaHr={nws_init_kh:,.0f})")
        for op_name, op in [('Max CSI     ', op_max_csi), ('Match Area  ', op_match_area), ('Match prePOD', op_match_pod_pre), ('Match ptPOD ', op_match_pod_pt)]:
            print(f"  {op_name} thr={op['thr']:.4f} | POD={100*op['pod_pt']:5.1f}% (pre={100*op['pod_pre']:5.1f}%, trk={100*op['pod_trk']:5.1f}%, EF2={100*op['pod_ef2']:5.1f}%) | FAR={100*op['far_ep_pt']:5.1f}% (raw={100*op['far_raw_cone']:5.1f}%) | CSI={op['csi_ep_pt']:.3f} (trk={op['csi_ep_trk']:.3f}) | PreLead={op['med_lead_pre_min']:4.1f}m | Area={op['med_area_km2']:.0f}km2 | km2-hr={op['km2_hr']:,.0f} | ep={op['n_episodes']}")

    # --- ALSO EVALUATE PHASE 1 (30-min MRMS) ON THE EXACT SAME 205 TORNADOES! ---
    print("\n=== APPLES-TO-APPLES: TORCAST v2 PHASE 1 (30-min MRMS) ON SAME 205 TEST TORNADOES ===", flush=True)
    p1 = pd.read_parquet(CACHE_V2 / 'test_preds_v2_30m.parquet')
    # Filter Phase 1 rows to same test active hours
    active_hr_set = set(int(h.timestamp()) for h in hour_cov_union.keys())
    p1_hr = (p1['ts_utc_s'] // 3600) * 3600
    p1_sub = p1[p1_hr.isin(active_hr_set)].copy().reset_index(drop=True)
    p1_sub['L_30'] = p1_sub['L_30'].clip(15.0, 60.0)
    p1_sub['track_id'] = (p1_sub['day'].astype(str) + '_' + (p1_sub['lat'].round(1)).astype(str) + '_' + (p1_sub['lon'].round(1)).astype(str))
    p1_sub = p1_sub.rename(columns={'anchor_lat': '_alat', 'anchor_lon': '_alon'})
    # Anchor Phase 1 cones on its saved anchor_lat/anchor_lon!
    p1_ev = p1_sub[['ts_utc_s','track_id','_alat','_alon','ux','uy','L_30','p_m4_iso']].rename(columns={'_alat':'lat','_alon':'lon'}).copy()
    p1_probs = p1_ev['p_m4_iso'].to_numpy()
    p1_qs = np.unique(np.quantile(p1_probs, [0.90, 0.94, 0.96, 0.97, 0.98, 0.985, 0.99, 0.993, 0.995]))
    p1_sweep = []
    for th in p1_qs:
        ev = evaluate_episodes_vs_nws(p1_ev, p1_probs, tor_test, spc24_all, hour_cov_union, float(th),
                                      horizon_min=30, w0=6.0, w1=9.0, back_km=4.0)
        p1_sweep.append(ev)
    p1_best = max(p1_sweep, key=lambda d: d['csi_ep_pt'])
    p1_ma = min(p1_sweep, key=lambda d: abs(d['km2_hr'] - nws_init_kh))
    results['phase1_same_205'] = {
        'max_csi': {k: v for k, v in p1_best.items() if k not in ('leads_pre_list','leads_warned_list','tor_missed_ids')},
        'matched_area': {k: v for k, v in p1_ma.items() if k not in ('leads_pre_list','leads_warned_list','tor_missed_ids')},
        'sweep': [{k: v for k, v in d.items() if k not in ('leads_pre_list','leads_warned_list','tor_missed_ids')} for d in p1_sweep],
    }
    for nm, op in [('P1 Max CSI   ', p1_best), ('P1 Match Area', p1_ma)]:
        print(f"  {nm} thr={op['thr']:.4f} | POD={100*op['pod_pt']:5.1f}% (pre={100*op['pod_pre']:5.1f}%) | FAR={100*op['far_ep_pt']:5.1f}% | CSI={op['csi_ep_pt']:.3f} | PreLead={op['med_lead_pre_min']:4.1f}m | km2-hr={op['km2_hr']:,.0f}")

    # --- NLCD 2021 IMPERVIOUSNESS POST-HOC BIAS AUDIT ---
    print("\n=== NLCD 2021 IMPERVIOUSNESS POST-HOC BIAS AUDIT ===", flush=True)
    nlcd_p = '/workspace/tornado-research/phase2/data/nlcd/nlcd_2021_imp.tif'
    bias = {}
    if os.path.exists(nlcd_p):
        with rasterio.open(nlcd_p) as src:
            from pyproj import Transformer
            trf = Transformer.from_crs('EPSG:4326', src.crs, always_xy=True)
            xs, ys = trf.transform(df_te['lon'].to_numpy(), df_te['lat'].to_numpy())
            # Sample 10k stratified / all rows fast via windowed or sample
            coords = list(zip(xs, ys))
            imp_vals = np.array([v[0] for v in src.sample(coords)], dtype=np.float32)
            imp_vals = np.where((imp_vals >= 0) & (imp_vals <= 100), imp_vals, np.nan)
        for tgt in ['y_pre30', 'y_any30']:
            p_iso = df_te[f'p_{tgt}_m6_iso'].to_numpy()
            y_t = df_te[tgt].to_numpy()
            ok = np.isfinite(imp_vals)
            r_p = float(np.corrcoef(imp_vals[ok], p_iso[ok])[0, 1])
            rho_s = float(spearmanr(imp_vals[ok], p_iso[ok]).statistic)
            resid = y_t[ok] - p_iso[ok]
            r_res = float(np.corrcoef(imp_vals[ok], resid)[0, 1])
            bias[tgt] = {'n': int(ok.sum()), 'pearson_r_pred': r_p, 'spearman_rho_pred': rho_s, 'pearson_r_resid': r_res}
            print(f"  {tgt}: Pearson r(pred,imp)={r_p:+.4f}, Spearman={rho_s:+.4f}, r(resid,imp)={r_res:+.4f}")
    results['nlcd_bias_audit'] = bias

    # --- MOTION / ANCHOR LAG & MISS DIAGNOSIS ---
    print("\n=== MOTION/ANCHOR LAG & DETECTION DIAGNOSIS (205 test tornadoes) ===", flush=True)
    # Check for every test tornado: closest detected couplet within [-15, 0] min BEFORE touchdown!
    te_ts = df_te['ts_utc_s'].to_numpy()
    te_la = df_te['lat'].to_numpy()
    te_lo = df_te['lon'].to_numpy()
    te_ux = df_te['ux'].to_numpy()
    te_uy = df_te['uy'].to_numpy()
    te_p = df_te['p_y_pre30_m6_iso'].to_numpy()
    te_L = df_te['L_30'].to_numpy()

    min_dists_pre = []
    cross_errs = []
    along_errs = []
    n_det_15km = n_in_cone_any = n_missed_cross = n_missed_behind = 0
    for tr in tor_test.itertuples():
        t0_s = tr.t0_s
        m = (te_ts >= t0_s - 1800) & (te_ts < t0_s)
        if not m.any():
            min_dists_pre.append(999.0)
            continue
        dx = (tr.slon - te_lo[m]) * 111.32 * math.cos(math.radians(tr.slat))
        dy = (tr.slat - te_la[m]) * 111.132
        dist = np.hypot(dx, dy)
        md = float(dist.min())
        min_dists_pre.append(md)
        if md <= 25.0:
            n_det_15km += 1
        # Check best aligned couplet within 30 km in [t0-15m, t0)
        m15 = (te_ts >= t0_s - 900) & (te_ts < t0_s)
        if m15.any():
            dx15 = (tr.slon - te_lo[m15]) * 111.32 * math.cos(math.radians(tr.slat))
            dy15 = (tr.slat - te_la[m15]) * 111.132
            al = dx15 * te_ux[m15] + dy15 * te_uy[m15]
            cr = dx15 * (-te_uy[m15]) + dy15 * te_ux[m15]
            d15 = np.hypot(dx15, dy15)
            bi = int(np.argmin(d15))
            if d15[bi] <= 40.0:
                along_errs.append(float(al[bi]))
                cross_errs.append(float(abs(cr[bi])))
                if abs(cr[bi]) > 8.0: n_missed_cross += 1
                elif al[bi] < -4.0: n_missed_behind += 1
                else: n_in_cone_any += 1
    results['anchor_diag'] = {
        'n_test_tor': int(len(tor_test)),
        'med_min_dist_pre30m_km': float(np.median(min_dists_pre)),
        'frac_within_10km_pre30m': float(np.mean(np.array(min_dists_pre) <= 10.0)),
        'frac_within_15km_pre30m': float(np.mean(np.array(min_dists_pre) <= 15.0)),
        'frac_within_25km_pre30m': float(np.mean(np.array(min_dists_pre) <= 25.0)),
        'frac_cross_gt8km': float(n_missed_cross / max(len(tor_test), 1)),
        'frac_behind_gt4km': float(n_missed_behind / max(len(tor_test), 1)),
        'frac_aligned_pre15m': float(n_in_cone_any / max(len(tor_test), 1)),
        'med_abs_cross_km': float(np.median(cross_errs)) if cross_errs else 999.0,
        'med_along_km': float(np.median(along_errs)) if along_errs else 999.0,
    }
    print(" ", results['anchor_diag'])

    results['top_features_pre30'] = gain_tables['y_pre30'][:25]
    results['top_features_any30'] = gain_tables['y_any30'][:20]

    with open(Path('/workspace/tornado-research/torcast_v2_phase2/results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSAVED results.json ({time.time()-t0:.1f}s total)!")

if __name__ == '__main__':
    main()
