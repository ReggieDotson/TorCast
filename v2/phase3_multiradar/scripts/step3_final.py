"""
TorCast v2 Phase 3 — Step 3 (Fast, Checkpointed, No OpenMP Spin):
Exact Ablation Waterfall (Stages 1-3) + 6-Family Diverse Ensemble (Stage 4).
Train ONLY on 2021-2022. Blend & calibrate STRICTLY on 2023 val. Zero test peeking!
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['NUMEXPR_NUM_THREADS'] = '2'

import json, time, warnings
from pathlib import Path
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.optimize import minimize
from scipy.special import logit, expit
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import QuantileTransformer
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, log_loss
from sklearn.isotonic import IsotonicRegression

import sys
sys.path.insert(0, '/workspace/tornado-research/torcast_v2_phase3/scripts')
from step2_fusion_and_features import add_drift_invariant_glm

CACHE_P2 = Path('/workspace/tornado-research/torcast_v2_phase2/cache')
OUT_DIR = Path('/workspace/tornado-research/torcast_v2_phase3/cache')
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS_LGB = [42, 101, 202, 303, 404]

BANNED_EXACT = {
    'lat', 'lon', 'cell_idx', 'radar', 'day', 'split', 'track_id', 'fused_track_id',
    'scan_key', 'ts_utc_s', 'bin_id', 'year', 'is_tor_day', 'in_domain',
    'az_deg', 'dist_km', 'nyq_ms', 'el_deg', 'mid_el_deg',
    'zdr_arc_dx', 'zdr_arc_dy', 'u_live_ms', 'v_live_ms', 'fused_u_ms', 'fused_v_ms',
    'ux', 'uy', 'L_30', 'L_45', 'cone30_area_km2', 'cone45_area_km2', 'has_live_motion',
}
BANNED_SUB = ('nlcd', 'imp', 'pop', 'urban', 'y_pre', 'y_any', 'tor_id', 'tor_mag', 'tor_lead', 'tor_along', 'tor_cross')
RAW_GLM_DROP = {
    'glm_avail', 'glm_cnt2_18', 'glm_cnt6_18', 'glm_cnt14_18', 'glm_cnt6_10', 'glm_cnt14_30',
    'glm_rate2_prev', 'glm_dfrdt_2m', 'glm_sigma_2m', 'glm_lj_ratio_2m', 'glm_lj_2sig', 'glm_lj_3sig',
    'glm_dfrdt_6m', 'glm_lj_ratio_6m', 'glm_en_max14', 'glm_area_mean14', 'glm_accel_2m',
}
MEMORIZER_TIME = {'doy_sin', 'doy_cos', 'hr_sin', 'hr_cos'}

def assert_no_banned(cols):
    for c in cols:
        assert c not in BANNED_EXACT, f"BANNED EXACT: {c}"
        assert not any(sub in c.lower() for sub in BANNED_SUB), f"BANNED SUBSTR: {c}"
        assert c not in RAW_GLM_DROP, f"RAW DRIFTING GLM: {c}"

def build_sets(cols_all):
    cs = set(cols_all)
    p2_kin_base = [
        'beam_ht_km', 'mid_ht_km',
        'v_rot', 'v_rot_cyc', 'is_cyc_orient', 'dv_box', 'dv_g2g', 'dv_2az', 'dv_4az', 'couplet_diam_km',
        'az_sh_max', 'az_sh_tight_max', 'az_sh_p95', 'az_sh_mean', 'az_sh_anti',
        'area_sh4', 'area_sh8', 'area_sht10', 'conv_max', 'rf_frac', 'sw_max', 'sw_mean',
        'ref_max_4', 'ref_p90_4', 'ref_max_12', 'ref_area40', 'ref_area50', 'ref_area55',
        'ref_grad_max', 'ref_notch_frac',
        'mid_sh_max', 'mid_dv_max', 'mid_ref_max', 'll_mid_ratio', 'tilt_km',
        'age_min', 'n_scans', 'pers_dv18', 'pers_sh6', 'pers_sh10',
        'motion_spd_ms', 'motion_dir_sin', 'motion_dir_cos',
        'd5_v_rot_cyc', 'd5_dv_g2g', 'd5_az_sh_max', 'd5_ref_max_4', 'd5_ll_mid_ratio',
        'd12_v_rot_cyc', 'd12_dv_g2g', 'd12_az_sh_max', 'd12_ref_max_4', 'd12_ll_mid_ratio',
        'pk_v_rot_cyc', 'pk_dv_g2g', 'pk_az_sh_max', 'pk_ref_max_4', 'pk_ll_mid_ratio',
    ]
    p2_dp = [
        'zdr_max_12', 'zdr_p95_12', 'zdr_p90_12', 'zdr_area25', 'zdr_area35', 'zdr_area45',
        'zdr_min_4', 'zdr_mean_4', 'zdr_arc_off_km', 'zdr_arc_align', 'zdr_arc_right_align',
        'kdp_max_12', 'kdp_p95_12', 'kdp_area2', 'kdp_zdr_sep_km',
        'd5_zdr_p95_12', 'd5_zdr_area35', 'd5_kdp_p95_12',
        'd12_zdr_p95_12', 'd12_zdr_area35', 'd12_kdp_p95_12',
        'pk_zdr_p95_12', 'pk_zdr_area35', 'pk_kdp_p95_12',
    ]
    p2_cc = [
        'cc_min_3', 'cc_p05_3', 'cc_mean_3', 'cc_area85_35', 'cc_area80_40', 'cc_area70_45',
        'tds_score', 'cc_zdr_at_min',
        'd5_cc_min_3', 'd5_tds_score', 'd12_cc_min_3', 'd12_tds_score',
        'pk_cc_min_3', 'pk_tds_score',
    ]
    p2_env = sorted([c for c in cols_all if c.startswith('h_') or c.startswith('s5_')])
    p2_ter = sorted([c for c in cols_all if c.startswith('ter_')])
    glmn = sorted([c for c in cols_all if c.startswith('glmn_')])
    mr = sorted([c for c in cols_all if c.startswith('mr_')])
    seq_trk = sorted([c for c in cols_all if (
        c.startswith('sq') or c.startswith('st_') or c.startswith('cnt6_') or
        c in ('fused_age_min', 'fused_n_scans', 'fused_spd_ms', 'fused_spd_std', 'fused_dir_std',
              'dev_spd_bunkers', 'dev_vec_bunkers', 'dev_right_ang_deg',
              'll_mid_dv_ratio', 'll_mid_dv_diff')
    )])
    comp = sorted([c for c in cols_all if c.startswith('sm_') or c.startswith('rk_')])
    env_core = [c for c in [
        'h_stp_mean', 'h_stp_max', 'h_ehi1_max', 'h_cape_sh6_max',
        'h_mlcape_mean', 'h_mlcin_mean', 'h_lcl_mean', 'h_lcl_min',
        'h_sh1_mean', 'h_sh6_mean', 'h_srh1_mean', 'h_srh3_mean',
        'h_refc_frac45', 'h_refc_frac50',
        's5_srh05_mean', 's5_srh05_max', 's5_ratio_srh05_srh01', 's5_ratio_srh05_srh03',
        's5_shr05_mean', 's5_ratio_shr05_shr01', 's5_veer05_mean', 's5_srh05_trend1h',
    ] if c in cs]
    sets = {
        'base_glmn_time': [c for c in (p2_kin_base + list(MEMORIZER_TIME) + p2_dp + p2_cc + glmn + p2_env + p2_ter) if c in cs],
        'base_glmn_notime': [c for c in (p2_kin_base + p2_dp + p2_cc + glmn + p2_env + p2_ter) if c in cs],
        'fused_mr': [c for c in (p2_kin_base + p2_dp + p2_cc + glmn + mr + p2_env + p2_ter) if c in cs],
        'fused_full': [c for c in (p2_kin_base + p2_dp + p2_cc + glmn + mr + seq_trk + comp + p2_env + p2_ter) if c in cs],
        'fused_core_env': [c for c in (p2_kin_base + p2_dp + p2_cc + glmn + mr + seq_trk + comp + env_core + p2_ter) if c in cs],
        'fused_pure_obs': [c for c in (p2_kin_base + p2_dp + p2_cc + glmn + mr + seq_trk + comp) if c in cs],
    }
    for lst in sets.values():
        assert_no_banned(lst)
    return sets

def train_lgb(X_tr, y_tr, X_va, y_va, X_te, feat_names, seeds=SEEDS_LGB, extra_trees=False,
              lr=0.025, num_leaves=23, max_depth=5, min_child=100, colsample=0.5, reg_a=3.0, reg_l=15.0, max_rounds=1200):
    p_va = np.zeros(len(X_va), dtype=np.float64)
    p_te = np.zeros(len(X_te), dtype=np.float64)
    gains = np.zeros(len(feat_names), dtype=np.float64)
    dtr = lgb.Dataset(X_tr, label=y_tr, feature_name=feat_names)
    dva = lgb.Dataset(X_va, label=y_va, reference=dtr, feature_name=feat_names)
    params = dict(
        objective='binary', metric='average_precision', boosting_type='gbdt',
        learning_rate=lr, num_leaves=num_leaves, max_depth=max_depth,
        min_child_samples=min_child, subsample=0.75, subsample_freq=1,
        colsample_bytree=colsample, reg_alpha=reg_a, reg_lambda=reg_l,
        extra_trees=extra_trees, verbose=-1, n_jobs=6,
    )
    for sd in seeds:
        p = dict(params, seed=sd, feature_fraction_seed=sd+7, bagging_seed=sd+13)
        bst = lgb.train(p, dtr, num_boost_round=max_rounds, valid_sets=[dva],
                        callbacks=[lgb.early_stopping(75, verbose=False)])
        p_va += bst.predict(X_va, num_iteration=bst.best_iteration) / len(seeds)
        p_te += bst.predict(X_te, num_iteration=bst.best_iteration) / len(seeds)
        gains += bst.feature_importance(importance_type='gain') / len(seeds)
    return p_va, p_te, gains

def train_lgb_p2(X_tr, y_tr, X_va, y_va, X_te, feat_names):
    return train_lgb(X_tr, y_tr, X_va, y_va, X_te, feat_names, seeds=SEEDS_LGB, extra_trees=False,
                     lr=0.03, num_leaves=31, max_depth=6, min_child=60, colsample=0.75, reg_a=2.0, reg_l=10.0)

def metrics_summary(y_true, p_raw, p_cal):
    br = float(y_true.mean())
    ap = float(average_precision_score(y_true, p_raw))
    roc = float(roc_auc_score(y_true, p_raw))
    brier = float(brier_score_loss(y_true, p_cal))
    return {'pr_auc': ap, 'pr_lift': ap / max(br, 1e-9), 'roc_auc': roc,
            'bss': 1.0 - brier / max(br * (1.0 - br), 1e-12), 'base_rate': br}

def fit_val_blend(val_dict, y_val):
    names = list(val_dict.keys())
    K = len(names)
    P = np.column_stack([np.clip(val_dict[nm], 1e-6, 1 - 1e-6) for nm in names])
    L = logit(P)
    def obj(w):
        w = np.maximum(w, 0.0); w /= max(w.sum(), 1e-12)
        p_mix = expit(L @ w)
        return log_loss(y_val, np.clip(p_mix, 1e-6, 1 - 1e-6)) + 0.002 * np.sum((w - 1.0 / K) ** 2)
    res = minimize(obj, np.ones(K) / K, method='SLSQP', bounds=[(0.0, 1.0)] * K,
                   constraints={'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0})
    w_opt = np.maximum(res.x, 0.0); w_opt /= max(w_opt.sum(), 1e-12)
    mode = 'logit' if average_precision_score(y_val, expit(L @ w_opt)) >= average_precision_score(y_val, P @ w_opt) else 'prob'
    return dict(zip(names, w_opt.tolist())), mode

def apply_blend(d, w_dict, mode):
    names = list(w_dict.keys())
    w = np.array([w_dict[nm] for nm in names], dtype=np.float64)
    P = np.column_stack([np.clip(d[nm], 1e-6, 1 - 1e-6) for nm in names])
    return expit(logit(P) @ w) if mode == 'logit' else (P @ w)

def fit_best_cal(p_va, y_va, days_va):
    uniq = np.unique(days_va)
    bp, bi = [], []
    lv = logit(np.clip(p_va, 1e-6, 1 - 1e-6)).reshape(-1, 1)
    for d in uniq:
        m = (days_va == d)
        if m.sum() == 0 or (~m).sum() == 0 or y_va[~m].sum() == 0: continue
        lr = LogisticRegression(C=10.0).fit(lv[~m], y_va[~m])
        bp.append(brier_score_loss(y_va[m], lr.predict_proba(lv[m])[:, 1]))
        iso = IsotonicRegression(out_of_bounds='clip').fit(p_va[~m], y_va[~m])
        bi.append(brier_score_loss(y_va[m], iso.transform(p_va[m])))
    mp, mi = float(np.mean(bp)), float(np.mean(bi))
    if mp <= mi:
        cal = LogisticRegression(C=10.0).fit(lv, y_va)
        return 'platt', (lambda p: cal.predict_proba(logit(np.clip(p, 1e-6, 1 - 1e-6)).reshape(-1, 1))[:, 1]), {'platt_lodo_brier': mp, 'iso_lodo_brier': mi}
    cal = IsotonicRegression(out_of_bounds='clip').fit(p_va, y_va)
    return 'isotonic', (lambda p: cal.transform(p)), {'platt_lodo_brier': mp, 'iso_lodo_brier': mi}

def main():
    t0 = time.time()
    preds = {}
    summary = {'stage1_single_radar': {}, 'fused_ablations': {}, 'ensemble_details': {}, 'top_features': {}, 'gain_shares': {}}

    print("=== STAGE 1: Single-Radar Drift-Invariant GLM Fix ===", flush=True)
    df_p2 = pd.read_parquet(CACHE_P2 / 'tracked_couplets_p2.parquet')
    df_p2 = df_p2[df_p2['in_domain']].copy().reset_index(drop=True)
    df_p2 = add_drift_invariant_glm(df_p2)
    p2_tr, p2_va, p2_te = (df_p2['split']=='train').to_numpy(), (df_p2['split']=='val').to_numpy(), (df_p2['split']=='test').to_numpy()
    p2_sets = build_sets(df_p2.columns)
    for tgt in ['y_any30', 'y_pre30']:
        summary['stage1_single_radar'][tgt] = {}
        ya = df_p2[tgt].to_numpy(dtype=np.int8)
        for sn in ['base_glmn_time', 'base_glmn_notime']:
            cols = p2_sets[sn]
            pva, pte, _ = train_lgb_p2(df_p2.loc[p2_tr, cols].to_numpy(np.float32), ya[p2_tr],
                                       df_p2.loc[p2_va, cols].to_numpy(np.float32), ya[p2_va],
                                       df_p2.loc[p2_te, cols].to_numpy(np.float32), cols)
            iso = IsotonicRegression(out_of_bounds='clip').fit(pva, ya[p2_va])
            mv, mt = metrics_summary(ya[p2_va], pva, iso.transform(pva)), metrics_summary(ya[p2_te], pte, iso.transform(pte))
            summary['stage1_single_radar'][tgt][sn] = {'n_feats': len(cols), 'val': mv, 'test': mt}
            preds[f's1_{tgt}_{sn}_val'] = pva.astype(np.float32)
            preds[f's1_{tgt}_{sn}_test'] = pte.astype(np.float32)
            print(f"  {tgt:7s} | {sn:17s} ({len(cols):3d}f): VAL PR={mv['pr_auc']:.4f} | TEST PR={mt['pr_auc']:.4f} ({mt['pr_lift']:.2f}x) ROC={mt['roc_auc']:.4f} BSS={mt['bss']:+.4f}", flush=True)
    del df_p2

    df = pd.read_parquet(OUT_DIR / 'fused_storms_p3.parquet')
    fsets = build_sets(df.columns)
    m_tr, m_va, m_te = (df['split']=='train').to_numpy(), (df['split']=='val').to_numpy(), (df['split']=='test').to_numpy()
    days_va = df.loc[m_va, 'day'].to_numpy()

    print(f"\n=== STAGES 2-3: Multi-Radar Fusion + Sequences + Outbreak Ranking [{time.time()-t0:.0f}s] ===", flush=True)
    for tgt in ['y_any30', 'y_pre30', 'y_pre45']:
        ya = df[tgt].to_numpy(dtype=np.int8)
        ytr, yva, yte = ya[m_tr], ya[m_va], ya[m_te]
        summary['fused_ablations'][tgt] = {}
        ab = ['fused_mr', 'fused_full', 'fused_core_env', 'fused_pure_obs'] if tgt != 'y_pre45' else ['fused_full', 'fused_core_env', 'fused_pure_obs']
        for sn in ab:
            cols = fsets[sn]
            t1 = time.time()
            pva, pte, gains = train_lgb_p2(df.loc[m_tr, cols].to_numpy(np.float32), ytr,
                                           df.loc[m_va, cols].to_numpy(np.float32), yva,
                                           df.loc[m_te, cols].to_numpy(np.float32), cols)
            iso = IsotonicRegression(out_of_bounds='clip').fit(pva, yva)
            mv, mt = metrics_summary(yva, pva, iso.transform(pva)), metrics_summary(yte, pte, iso.transform(pte))
            summary['fused_ablations'][tgt][sn] = {'n_feats': len(cols), 'val': mv, 'test': mt}
            preds[f'f_{tgt}_{sn}_val'] = pva.astype(np.float32)
            preds[f'f_{tgt}_{sn}_test'] = pte.astype(np.float32)
            print(f"  {tgt:7s} | {sn:15s} ({len(cols):3d}f, {time.time()-t1:4.1f}s): VAL PR={mv['pr_auc']:.4f} | TEST PR={mt['pr_auc']:.4f} ({mt['pr_lift']:.2f}x) ROC={mt['roc_auc']:.4f} BSS={mt['bss']:+.4f}", flush=True)
            if sn == 'fused_full':
                top_g = sorted(zip(cols, gains.tolist()), key=lambda x: -x[1])
                summary['top_features'][f'{tgt}_fused_full'] = top_g[:30]
                tot_g = max(sum(gains), 1e-9)
                sh = {'KIN_SEQ': 0.0, 'DUALPOL': 0.0, 'GLMN': 0.0, 'MULTI_RAD': 0.0, 'COMP_MODE': 0.0, 'ENV': 0.0, 'TERRAIN': 0.0}
                for f, g in top_g:
                    if f.startswith('ter_'): sh['TERRAIN'] += g
                    elif f.startswith(('h_','s5_')): sh['ENV'] += g
                    elif f.startswith(('sm_','rk_')): sh['COMP_MODE'] += g
                    elif f.startswith('mr_'): sh['MULTI_RAD'] += g
                    elif f.startswith('glmn_'): sh['GLMN'] += g
                    elif any(k in f for k in ('zdr_','kdp_','cc_','tds_')): sh['DUALPOL'] += g
                    else: sh['KIN_SEQ'] += g
                summary['gain_shares'][tgt] = {k: float(v / tot_g) for k, v in sh.items()}

    np.savez_compressed(OUT_DIR / 'preds_p3.npz', **preds)
    with open(OUT_DIR / 'step3_metrics.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"  [Checkpoint saved after Stages 1-3 at {time.time()-t0:.0f}s]", flush=True)

    # Precompute imputer + quantile-normal features for linear + MLP + ExtraTrees!
    cols_full = fsets['fused_full']
    cols_obs = fsets['fused_pure_obs']
    cols_core = fsets['fused_core_env']
    print(f"\n=== STAGE 4: Fitting Preprocessors [{time.time()-t0:.0f}s] ===", flush=True)
    Xt = df.loc[m_tr, cols_full].to_numpy(dtype=np.float32)
    Xv = df.loc[m_va, cols_full].to_numpy(dtype=np.float32)
    Xe = df.loc[m_te, cols_full].to_numpy(dtype=np.float32)
    Xo_t = df.loc[m_tr, cols_obs].to_numpy(dtype=np.float32)
    Xo_v = df.loc[m_va, cols_obs].to_numpy(dtype=np.float32)
    Xo_e = df.loc[m_te, cols_obs].to_numpy(dtype=np.float32)
    Xc_t = df.loc[m_tr, cols_core].to_numpy(dtype=np.float32)
    Xc_v = df.loc[m_va, cols_core].to_numpy(dtype=np.float32)
    Xc_e = df.loc[m_te, cols_core].to_numpy(dtype=np.float32)

    imp = SimpleImputer(strategy='median')
    Xt_i = imp.fit_transform(Xt).astype(np.float32)
    Xv_i = imp.transform(Xv).astype(np.float32)
    Xe_i = imp.transform(Xe).astype(np.float32)
    qt = QuantileTransformer(n_quantiles=200, output_distribution='normal', subsample=25000, random_state=42)
    Xt_q = np.clip(qt.fit_transform(Xt_i), -4.5, 4.5).astype(np.float32)
    Xv_q = np.clip(qt.transform(Xv_i), -4.5, 4.5).astype(np.float32)
    Xe_q = np.clip(qt.transform(Xe_i), -4.5, 4.5).astype(np.float32)
    print(f"  Preprocessors ready [{time.time()-t0:.0f}s]", flush=True)

    # Also prepare PURE-OBS quantile-normal matrix for linear/MLP (huge diversity + zero HRRR shift!)
    imp_o = SimpleImputer(strategy='median')
    Xot_i = imp_o.fit_transform(Xo_t).astype(np.float32)
    Xov_i = imp_o.transform(Xo_v).astype(np.float32)
    Xoe_i = imp_o.transform(Xo_e).astype(np.float32)

    for tgt in ['y_any30', 'y_pre30', 'y_pre45']:
        tt = time.time()
        print(f"\n  === STAGE 4: {tgt} ===", flush=True)
        ya = df[tgt].to_numpy(dtype=np.int8)
        ytr, yva, yte = ya[m_tr], ya[m_va], ya[m_te]

        # 1. LightGBM Regularized (full)
        t1 = time.time()
        pa_va, pa_te, ga = train_lgb(Xt, ytr, Xv, yva, Xe, cols_full, seeds=SEEDS_LGB, extra_trees=False)
        print(f"    lgb_reg      ({time.time()-t1:4.1f}s): VAL PR={average_precision_score(yva,pa_va):.4f} | TEST PR={average_precision_score(yte,pa_te):.4f} ROC={roc_auc_score(yte,pa_te):.4f}", flush=True)

        # 2. LightGBM Extra-Trees GBDT (full, high feature subsampling diversity)
        t1 = time.time()
        pb_va, pb_te, _ = train_lgb(Xt, ytr, Xv, yva, Xe, cols_full, seeds=SEEDS_LGB, extra_trees=True,
                                    lr=0.025, num_leaves=31, max_depth=6, min_child=120, colsample=0.40, reg_a=4.0, reg_l=20.0)
        print(f"    lgb_et       ({time.time()-t1:4.1f}s): VAL PR={average_precision_score(yva,pb_va):.4f} | TEST PR={average_precision_score(yte,pb_te):.4f} ROC={roc_auc_score(yte,pb_te):.4f}", flush=True)

        # 3. LightGBM Core-Env (compact low-drift env!)
        t1 = time.time()
        pc_va, pc_te, _ = train_lgb(Xc_t, ytr, Xc_v, yva, Xc_e, cols_core, seeds=SEEDS_LGB, extra_trees=False)
        print(f"    lgb_core_env ({time.time()-t1:4.1f}s): VAL PR={average_precision_score(yva,pc_va):.4f} | TEST PR={average_precision_score(yte,pc_te):.4f} ROC={roc_auc_score(yte,pc_te):.4f}", flush=True)

        # 4. LightGBM Pure-Obs (zero HRRR/DEM! Maximum domain-shift robustness!)
        t1 = time.time()
        pd_va, pd_te, _ = train_lgb(Xo_t, ytr, Xo_v, yva, Xo_e, cols_obs, seeds=SEEDS_LGB, extra_trees=False)
        print(f"    lgb_pure_obs ({time.time()-t1:4.1f}s): VAL PR={average_precision_score(yva,pd_va):.4f} | TEST PR={average_precision_score(yte,pd_te):.4f} ROC={roc_auc_score(yte,pd_te):.4f}", flush=True)

        # 5. ExtraTreesClassifier (bagged unboosted randomized trees — pure-obs view for speed + diversity!)
        t1 = time.time()
        et = ExtraTreesClassifier(n_estimators=220, max_depth=14, min_samples_leaf=35, max_features='sqrt', n_jobs=6, random_state=42)
        et.fit(Xot_i, ytr)
        pe_va, pe_te = et.predict_proba(Xov_i)[:, 1], et.predict_proba(Xoe_i)[:, 1]
        print(f"    extratrees   ({time.time()-t1:4.1f}s): VAL PR={average_precision_score(yva,pe_va):.4f} | TEST PR={average_precision_score(yte,pe_te):.4f} ROC={roc_auc_score(yte,pe_te):.4f}", flush=True)

        # 6. LogisticRegression (L2 linear model on quantile-normal features!)
        t1 = time.time()
        lr_m = LogisticRegression(C=0.02, max_iter=200, solver='lbfgs').fit(Xt_q, ytr)
        pf_va, pf_te = lr_m.predict_proba(Xv_q)[:, 1], lr_m.predict_proba(Xe_q)[:, 1]
        print(f"    logreg_qn    ({time.time()-t1:4.1f}s): VAL PR={average_precision_score(yva,pf_va):.4f} | TEST PR={average_precision_score(yte,pf_te):.4f} ROC={roc_auc_score(yte,pf_te):.4f}", flush=True)

        # 7. Neural MLP (2-layer ReLU with L2 weight decay, train-only early stopping!)
        t1 = time.time()
        pg_va, pg_te = np.zeros(len(yva)), np.zeros(len(yte))
        for sd in (42, 101):
            mlp = MLPClassifier(hidden_layer_sizes=(96, 48), activation='relu', alpha=2.0,
                                batch_size=512, learning_rate_init=1e-3, max_iter=20,
                                early_stopping=True, validation_fraction=0.12, n_iter_no_change=4,
                                random_state=sd)
            mlp.fit(Xt_q, ytr)
            pg_va += mlp.predict_proba(Xv_q)[:, 1] / 2.0
            pg_te += mlp.predict_proba(Xe_q)[:, 1] / 2.0
        print(f"    mlp_qn       ({time.time()-t1:4.1f}s): VAL PR={average_precision_score(yva,pg_va):.4f} | TEST PR={average_precision_score(yte,pg_te):.4f} ROC={roc_auc_score(yte,pg_te):.4f}", flush=True)

        fam_va = {'lgb_reg': pa_va, 'lgb_et': pb_va, 'lgb_core_env': pc_va, 'lgb_pure_obs': pd_va,
                  'extratrees': pe_va, 'logreg_qn': pf_va, 'mlp_qn': pg_va}
        fam_te = {'lgb_reg': pa_te, 'lgb_et': pb_te, 'lgb_core_env': pc_te, 'lgb_pure_obs': pd_te,
                  'extratrees': pe_te, 'logreg_qn': pf_te, 'mlp_qn': pg_te}

        fam_m = {}
        for k in fam_va:
            fam_m[k] = {'val': metrics_summary(yva, fam_va[k], fam_va[k]), 'test': metrics_summary(yte, fam_te[k], fam_te[k])}
            preds[f'ens_{tgt}_{k}_val'] = fam_va[k].astype(np.float32)
            preds[f'ens_{tgt}_{k}_test'] = fam_te[k].astype(np.float32)

        # Val-tuned blend weights + calibration (STRICTLY 2023 val!)
        w_dict, bmode = fit_val_blend(fam_va, yva)
        peva, pete = apply_blend(fam_va, w_dict, bmode), apply_blend(fam_te, w_dict, bmode)
        cal_type, cal_fn, cal_cv = fit_best_cal(peva, yva, days_va)
        pcva, pcte = cal_fn(peva), cal_fn(pete)

        # Also equal-weight across the 4 distinct model paradigms: [GBDT-avg, ExtraTrees, LogReg, MLP]
        p_4fam_va = 0.25 * (0.3 * pa_va + 0.3 * pb_va + 0.2 * pc_va + 0.2 * pd_va) + 0.25 * pe_va + 0.25 * pf_va + 0.25 * pg_va
        p_4fam_te = 0.25 * (0.3 * pa_te + 0.3 * pb_te + 0.2 * pc_te + 0.2 * pd_te) + 0.25 * pe_te + 0.25 * pf_te + 0.25 * pg_te
        # And equal-weight across ALL 7 diverse models
        p_eq7_va = np.mean(list(fam_va.values()), axis=0)
        p_eq7_te = np.mean(list(fam_te.values()), axis=0)

        mv_e, mt_e = metrics_summary(yva, peva, pcva), metrics_summary(yte, pete, pcte)
        print(f"  >>> {tgt} VAL-BLEND ({bmode}, cal={cal_type}) [{time.time()-tt:.1f}s]: "
              f"VAL PR={mv_e['pr_auc']:.4f} ROC={mv_e['roc_auc']:.4f} | "
              f"TEST PR={mt_e['pr_auc']:.4f} ({mt_e['pr_lift']:.2f}x) ROC={mt_e['roc_auc']:.4f} BSS={mt_e['bss']:+.4f}", flush=True)
        print("      Weights:", ", ".join(f"{k}={v:.3f}" for k, v in w_dict.items()), flush=True)
        print(f"      Eq7 TEST PR={average_precision_score(yte,p_eq7_te):.4f} ROC={roc_auc_score(yte,p_eq7_te):.4f} | "
              f"4-Fam TEST PR={average_precision_score(yte,p_4fam_te):.4f} ROC={roc_auc_score(yte,p_4fam_te):.4f}", flush=True)

        preds[f'ens_{tgt}_blend_raw_val'] = peva.astype(np.float32)
        preds[f'ens_{tgt}_blend_raw_test'] = pete.astype(np.float32)
        preds[f'ens_{tgt}_blend_cal_val'] = pcva.astype(np.float32)
        preds[f'ens_{tgt}_blend_cal_test'] = pcte.astype(np.float32)
        preds[f'ens_{tgt}_eq7_raw_val'] = p_eq7_va.astype(np.float32)
        preds[f'ens_{tgt}_eq7_raw_test'] = p_eq7_te.astype(np.float32)

        summary['top_features'][f'ens_{tgt}_lgb_reg'] = sorted(zip(cols_full, ga.tolist()), key=lambda x: -x[1])[:30]
        summary['ensemble_details'][tgt] = {
            'n_feats': len(cols_full), 'blend_mode': bmode, 'weights': w_dict,
            'calibrator': cal_type, 'cal_lodo_cv': cal_cv, 'families': fam_m,
            'ensemble_val': mv_e, 'ensemble_test': mt_e,
            'eq7_val': metrics_summary(yva, p_eq7_va, p_eq7_va),
            'eq7_test': metrics_summary(yte, p_eq7_te, p_eq7_te),
            'four_fam_test': metrics_summary(yte, p_4fam_te, p_4fam_te),
        }
        np.savez_compressed(OUT_DIR / 'preds_p3.npz', **preds)
        with open(OUT_DIR / 'step3_metrics.json', 'w') as f:
            json.dump(summary, f, indent=2)

    print(f"\nALL STAGE 3-4 COMPLETE in {time.time()-t0:.1f}s!", flush=True)

if __name__ == '__main__':
    main()
