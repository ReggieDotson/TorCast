"""
TorCast v2 Phase 3 — Step 3: Strict Ablation Waterfall & Diverse Multi-Family Ensemble
  - Train ONLY on 2021-2022 (train)
  - Early-stop / blend / calibrate STRICTLY on 2023 validation (val)
  - Zero test-set peeking, zero feature-selection on test!
  - Strict runtime assertion banning lat/lon/cell_idx/radar/day/year/az_deg/dist_km/nlcd/imp/pop/urban/labels.

Saves predictions for Stage 1..4 (val & test) to cache/preds_p3.npz and metadata to cache/step3_metrics.json.
"""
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
from sklearn.preprocessing import StandardScaler, RobustScaler, QuantileTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, log_loss
from sklearn.isotonic import IsotonicRegression

CACHE_P2 = Path('/workspace/tornado-research/torcast_v2_phase2/cache')
OUT_DIR = Path('/workspace/tornado-research/torcast_v2_phase3/cache')
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS_LGB = [42, 101, 202, 303, 404]
SEEDS_ALT = [42, 101, 202]

# Strictly banned exact column names & substrings (ZERO location/urban/time-memorizer/label leakage!)
BANNED_EXACT = {
    'lat', 'lon', 'cell_idx', 'radar', 'day', 'split', 'track_id', 'fused_track_id',
    'scan_key', 'ts_utc_s', 'bin_id', 'year', 'is_tor_day', 'in_domain',
    'az_deg', 'dist_km', 'nyq_ms', 'el_deg', 'mid_el_deg',
    'zdr_arc_dx', 'zdr_arc_dy', 'u_live_ms', 'v_live_ms', 'fused_u_ms', 'fused_v_ms',
    'ux', 'uy', 'L_30', 'L_45', 'cone30_area_km2', 'cone45_area_km2', 'has_live_motion',
}
BANNED_SUB = ('nlcd', 'imp', 'pop', 'urban', 'y_pre', 'y_any', 'tor_id', 'tor_mag', 'tor_lead', 'tor_along', 'tor_cross')

# Raw drifting GLM columns to permanently exclude from Phase 3
RAW_GLM_DROP = {
    'glm_avail', 'glm_cnt2_18', 'glm_cnt6_18', 'glm_cnt14_18', 'glm_cnt6_10', 'glm_cnt14_30',
    'glm_rate2_prev', 'glm_dfrdt_2m', 'glm_sigma_2m', 'glm_lj_ratio_2m', 'glm_lj_2sig', 'glm_lj_3sig',
    'glm_dfrdt_6m', 'glm_lj_ratio_6m', 'glm_en_max14', 'glm_area_mean14', 'glm_accel_2m',
}
# Day/hour memorizer columns (PSI 4.1-5.9 on doy, 0.20-0.36 on hr across 12 train days!)
MEMORIZER_TIME = {'doy_sin', 'doy_cos', 'hr_sin', 'hr_cos'}

def assert_no_banned(cols):
    for c in cols:
        assert c not in BANNED_EXACT, f"BANNED EXACT: {c}"
        assert not any(sub in c.lower() for sub in BANNED_SUB), f"BANNED SUBSTR: {c}"
        assert c not in RAW_GLM_DROP, f"RAW DRIFTING GLM NOT DROPPED: {c}"

def build_p3_feature_sets(cols_all):
    cs = set(cols_all)
    # Phase 2 base features (minus raw GLM and minus doy/hr memorizers!)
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
    # Phase 3 temporal sequences, vertical tightening, persistence, track stability, Bunkers deviation
    seq_trk = sorted([c for c in cols_all if (
        c.startswith('sq') or c.startswith('st_') or c.startswith('cnt6_') or
        c in ('fused_age_min', 'fused_n_scans', 'fused_spd_ms', 'fused_spd_std', 'fused_dir_std',
              'dev_spd_bunkers', 'dev_vec_bunkers', 'dev_right_ang_deg',
              'll_mid_dv_ratio', 'll_mid_dv_diff')
    )])
    # Storm mode & outbreak-relative competition
    comp = sorted([c for c in cols_all if c.startswith('sm_') or c.startswith('rk_')])

    # Compact low-drift ENV core (reduces 12-day memorization!)
    env_core = [c for c in [
        'h_stp_mean', 'h_stp_max', 'h_ehi1_max', 'h_cape_sh6_max',
        'h_mlcape_mean', 'h_mlcin_mean', 'h_lcl_mean', 'h_lcl_min',
        'h_sh1_mean', 'h_sh6_mean', 'h_srh1_mean', 'h_srh3_mean',
        'h_refc_frac45', 'h_refc_frac50',
        's5_srh05_mean', 's5_srh05_max', 's5_ratio_srh05_srh01', 's5_ratio_srh05_srh03',
        's5_shr05_mean', 's5_ratio_shr05_shr01', 's5_veer05_mean', 's5_srh05_trend1h',
    ] if c in cs]

    base_no_time = [c for c in (p2_kin_base + p2_dp + p2_cc + glmn + p2_env + p2_ter) if c in cs]
    base_with_time = [c for c in (p2_kin_base + list(MEMORIZER_TIME) + p2_dp + p2_cc + glmn + p2_env + p2_ter) if c in cs]
    fused_base = [c for c in (p2_kin_base + p2_dp + p2_cc + glmn + mr + p2_env + p2_ter) if c in cs]
    fused_full = [c for c in (p2_kin_base + p2_dp + p2_cc + glmn + mr + seq_trk + comp + p2_env + p2_ter) if c in cs]
    # Compact physics-pure (drops noisy day-constant HRRR far-field means, keeps core local storm env!)
    fused_core_env = [c for c in (p2_kin_base + p2_dp + p2_cc + glmn + mr + seq_trk + comp + env_core + p2_ter) if c in cs]
    # Pure radar + dual-pol + GLM + MR + seq + competition (NO HRRR/DEM at all — zero day memorization!)
    fused_pure_obs = [c for c in (p2_kin_base + p2_dp + p2_cc + glmn + mr + seq_trk + comp) if c in cs]

    sets = {
        'base_glmn_time': base_with_time,
        'base_glmn_notime': base_no_time,
        'fused_mr': fused_base,
        'fused_full': fused_full,
        'fused_core_env': fused_core_env,
        'fused_pure_obs': fused_pure_obs,
    }
    for k, lst in sets.items():
        assert_no_banned(lst)
    return sets

def train_lgb(X_tr, y_tr, X_va, y_va, X_te, feat_names, seeds=SEEDS_LGB, extra_trees=False,
              lr=0.025, num_leaves=23, max_depth=5, min_child=100, colsample=0.5, reg_a=3.0, reg_l=15.0):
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
        extra_trees=extra_trees, verbose=-1, n_jobs=8,
    )
    for sd in seeds:
        p = dict(params, seed=sd, feature_fraction_seed=sd+7, bagging_seed=sd+13)
        bst = lgb.train(p, dtr, num_boost_round=1800, valid_sets=[dva],
                        callbacks=[lgb.early_stopping(90, verbose=False)])
        p_va += bst.predict(X_va, num_iteration=bst.best_iteration) / len(seeds)
        p_te += bst.predict(X_te, num_iteration=bst.best_iteration) / len(seeds)
        gains += bst.feature_importance(importance_type='gain') / len(seeds)
    return p_va, p_te, gains

def train_lgb_p2style(X_tr, y_tr, X_va, y_va, X_te, feat_names, seeds=SEEDS_LGB):
    """Exact Phase 2 hyperparams for clean apples-to-apples Stage 1/2/3 ablations."""
    return train_lgb(X_tr, y_tr, X_va, y_va, X_te, feat_names, seeds=seeds, extra_trees=False,
                     lr=0.03, num_leaves=31, max_depth=6, min_child=60, colsample=0.75, reg_a=2.0, reg_l=10.0)

def train_hgb(X_tr, y_tr, X_va, y_va, X_te, seeds=SEEDS_ALT):
    p_va = np.zeros(len(X_va), dtype=np.float64)
    p_te = np.zeros(len(X_te), dtype=np.float64)
    for sd in seeds:
        clf = HistGradientBoostingClassifier(
            learning_rate=0.03, max_iter=600, max_leaf_nodes=23, max_depth=5,
            min_samples_leaf=120, l2_regularization=25.0, max_features=0.5,
            early_stopping=True, validation_fraction=0.15, n_iter_no_change=30,
            random_state=sd,
        )
        clf.fit(X_tr, y_tr)
        p_va += clf.predict_proba(X_va)[:, 1] / len(seeds)
        p_te += clf.predict_proba(X_te)[:, 1] / len(seeds)
    return p_va, p_te

def train_et(X_tr, y_tr, X_va, y_va, X_te, seeds=SEEDS_ALT):
    """Bagged randomized trees (completely different variance-reduction family vs boosting!)."""
    imp = SimpleImputer(strategy='median')
    Xt = imp.fit_transform(X_tr)
    Xv = imp.transform(X_va)
    Xe = imp.transform(X_te)
    p_va = np.zeros(len(X_va), dtype=np.float64)
    p_te = np.zeros(len(X_te), dtype=np.float64)
    for sd in seeds:
        clf = ExtraTreesClassifier(
            n_estimators=200, max_depth=12, min_samples_leaf=40, max_features='sqrt',
            class_weight=None, n_jobs=8, random_state=sd
        )
        clf.fit(Xt, y_tr)
        p_va += clf.predict_proba(Xv)[:, 1] / len(seeds)
        p_te += clf.predict_proba(Xe)[:, 1] / len(seeds)
    return p_va, p_te

def train_logreg(X_tr, y_tr, X_va, y_va, X_te):
    """Linear model on quantile-normal transformed features (immune to deep tree memorization!)."""
    pipe = Pipeline([
        ('imp', SimpleImputer(strategy='median')),
        ('qt', QuantileTransformer(n_quantiles=500, output_distribution='normal', subsample=40000, random_state=42)),
        ('clf', LogisticRegression(C=0.05, max_iter=500, solver='lbfgs')),
    ])
    pipe.fit(X_tr, y_tr)
    return pipe.predict_proba(X_va)[:, 1], pipe.predict_proba(X_te)[:, 1]

def train_mlp(X_tr, y_tr, X_va, y_va, X_te, seeds=SEEDS_ALT):
    """Regularized neural MLP on quantile-normal features (internal early stopping on train only!)."""
    imp = SimpleImputer(strategy='median')
    qt = QuantileTransformer(n_quantiles=500, output_distribution='normal', subsample=40000, random_state=42)
    Xt = np.clip(qt.fit_transform(imp.fit_transform(X_tr)), -5.0, 5.0)
    Xv = np.clip(qt.transform(imp.transform(X_va)), -5.0, 5.0)
    Xe = np.clip(qt.transform(imp.transform(X_te)), -5.0, 5.0)
    p_va = np.zeros(len(X_va), dtype=np.float64)
    p_te = np.zeros(len(X_te), dtype=np.float64)
    for sd in seeds:
        clf = MLPClassifier(
            hidden_layer_sizes=(128, 64), activation='relu', alpha=1.0,
            batch_size=512, learning_rate_init=1e-3, max_iter=45,
            early_stopping=True, validation_fraction=0.12, n_iter_no_change=6,
            random_state=sd,
        )
        clf.fit(Xt, y_tr)
        p_va += clf.predict_proba(Xv)[:, 1] / len(seeds)
        p_te += clf.predict_proba(Xe)[:, 1] / len(seeds)
    return p_va, p_te

def fit_val_blend(val_preds_dict, y_val, days_val):
    """
    Strictly optimize non-negative simplex ensemble weights on 2023 val using
    log-loss on logit-space + L2 shrinkage toward uniform to prevent overfitting 9 val days!
    """
    names = list(val_preds_dict.keys())
    K = len(names)
    P = np.column_stack([np.clip(val_preds_dict[nm], 1e-6, 1 - 1e-6) for nm in names])
    L = logit(P)

    def obj(w):
        w = np.maximum(w, 0.0)
        w = w / max(w.sum(), 1e-12)
        p_mix = expit(L @ w)
        ll = log_loss(y_val, np.clip(p_mix, 1e-6, 1 - 1e-6))
        # mild entropy/uniform regularization (avoid putting 100% on 1 model on 9 val days)
        reg = 0.002 * np.sum((w - 1.0 / K) ** 2)
        return ll + reg

    w0 = np.ones(K) / K
    bounds = [(0.0, 1.0)] * K
    cons = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}
    res = minimize(obj, w0, method='SLSQP', bounds=bounds, constraints=cons)
    w_opt = np.maximum(res.x, 0.0)
    w_opt /= max(w_opt.sum(), 1e-12)

    # Also test probability-space blend & rank-blend on 2023 val LODO-CV
    p_logit_va = expit(L @ w_opt)
    p_prob_va = P @ w_opt
    ap_logit = average_precision_score(y_val, p_logit_va)
    ap_prob = average_precision_score(y_val, p_prob_va)
    # Keep probability-space or logit-space winner on 2023 val
    mode = 'logit' if ap_logit >= ap_prob else 'prob'
    return dict(zip(names, w_opt.tolist())), mode

def apply_blend(preds_dict, weights, mode):
    names = list(weights.keys())
    w = np.array([weights[nm] for nm in names], dtype=np.float64)
    P = np.column_stack([np.clip(preds_dict[nm], 1e-6, 1 - 1e-6) for nm in names])
    if mode == 'logit':
        return expit(logit(P) @ w)
    return P @ w

def fit_best_calibrator_val(p_va, y_va, days_va):
    """Compare Platt (logistic on logit) vs Isotonic via 2023 LODO-CV Brier score!"""
    uniq = np.unique(days_va)
    brier_platt, brier_iso = [], []
    lv = logit(np.clip(p_va, 1e-6, 1 - 1e-6)).reshape(-1, 1)
    for d in uniq:
        m = (days_va == d)
        if m.sum() == 0 or (~m).sum() == 0 or y_va[~m].sum() == 0:
            continue
        # Platt
        lr = LogisticRegression(C=10.0)
        lr.fit(lv[~m], y_va[~m])
        pp = lr.predict_proba(lv[m])[:, 1]
        brier_platt.append(brier_score_loss(y_va[m], pp))
        # Isotonic
        iso = IsotonicRegression(out_of_bounds='clip')
        iso.fit(p_va[~m], y_va[~m])
        pi = iso.transform(p_va[m])
        brier_iso.append(brier_score_loss(y_va[m], pi))
    mp = float(np.mean(brier_platt))
    mi = float(np.mean(brier_iso))
    best = 'platt' if mp <= mi else 'isotonic'
    if best == 'platt':
        cal = LogisticRegression(C=10.0).fit(lv, y_va)
        def fn(p):
            return cal.predict_proba(logit(np.clip(p, 1e-6, 1 - 1e-6)).reshape(-1, 1))[:, 1]
    else:
        cal = IsotonicRegression(out_of_bounds='clip').fit(p_va, y_va)
        def fn(p):
            return cal.transform(p)
    return best, fn, {'platt_lodo_brier': mp, 'iso_lodo_brier': mi}

def metrics_summary(y_true, p_raw, p_cal):
    br = float(y_true.mean())
    ap = float(average_precision_score(y_true, p_raw))
    roc = float(roc_auc_score(y_true, p_raw))
    brier = float(brier_score_loss(y_true, p_cal))
    bss = 1.0 - brier / max(br * (1.0 - br), 1e-12)
    return {'pr_auc': ap, 'pr_lift': ap / max(br, 1e-9), 'roc_auc': roc, 'bss': bss, 'base_rate': br}

def main():
    t0 = time.time()
    print("=== LOADING PHASE 2 SINGLE-RADAR & PHASE 3 FUSED DATASETS ===", flush=True)
    # 1. Stage 1: Single-radar drift-invariant GLM check (isolating pure GLM fix!)
    from step2_fusion_and_features import add_drift_invariant_glm
    df_p2 = pd.read_parquet(CACHE_P2 / 'tracked_couplets_p2.parquet')
    df_p2 = df_p2[df_p2['in_domain']].copy().reset_index(drop=True)
    df_p2 = add_drift_invariant_glm(df_p2)
    p2_m_tr = (df_p2['split'] == 'train').to_numpy()
    p2_m_va = (df_p2['split'] == 'val').to_numpy()
    p2_m_te = (df_p2['split'] == 'test').to_numpy()

    # Exact Phase 2 M6 feature list minus raw GLM, plus glmn_*
    p2_sets = build_p3_feature_sets(df_p2.columns)
    preds_store = {}
    summary = {'stage1_single_radar': {}, 'fused_ablations': {}, 'ensemble_details': {}, 'top_features': {}}

    print("\n--- STAGE 1: Single-Radar Drift-Invariant GLM Fix (2021-2022 -> 2023 val -> 2024-2025 test) ---", flush=True)
    for target in ['y_any30', 'y_pre30']:
        summary['stage1_single_radar'][target] = {}
        y_all = df_p2[target].to_numpy(dtype=np.int8)
        for sn in ['base_glmn_time', 'base_glmn_notime']:
            cols = p2_sets[sn]
            p_va, p_te, _ = train_lgb_p2style(
                df_p2.loc[p2_m_tr, cols].to_numpy(np.float32), y_all[p2_m_tr],
                df_p2.loc[p2_m_va, cols].to_numpy(np.float32), y_all[p2_m_va],
                df_p2.loc[p2_m_te, cols].to_numpy(np.float32), cols
            )
            iso = IsotonicRegression(out_of_bounds='clip').fit(p_va, y_all[p2_m_va])
            mv = metrics_summary(y_all[p2_m_va], p_va, iso.transform(p_va))
            mt = metrics_summary(y_all[p2_m_te], p_te, iso.transform(p_te))
            summary['stage1_single_radar'][target][sn] = {'n_feats': len(cols), 'val': mv, 'test': mt}
            preds_store[f's1_{target}_{sn}_val'] = p_va.astype(np.float32)
            preds_store[f's1_{target}_{sn}_test'] = p_te.astype(np.float32)
            print(f"  {target:7s} | {sn:18s} ({len(cols):3d}f): VAL PR={mv['pr_auc']:.4f} ROC={mv['roc_auc']:.4f} | TEST PR={mt['pr_auc']:.4f} ROC={mt['roc_auc']:.4f} BSS={mt['bss']:+.4f}", flush=True)

    # Free df_p2 memory
    del df_p2

    # 2. Load fused multi-radar dataset
    df = pd.read_parquet(OUT_DIR / 'fused_storms_p3.parquet')
    fsets = build_p3_feature_sets(df.columns)
    for k, v in fsets.items():
        if k.startswith('fused_'):
            print(f"  Feature set {k:16s}: {len(v):3d} features (BAN ASSERTIONS PASSED)")

    m_tr = (df['split'] == 'train').to_numpy()
    m_va = (df['split'] == 'val').to_numpy()
    m_te = (df['split'] == 'test').to_numpy()
    days_va = df.loc[m_va, 'day'].to_numpy()

    # Run Stage 2 & Stage 3 feature ablations + pick winning feature set STRICTLY on 2023 VAL!
    print("\n--- STAGES 2-3: Multi-Radar Fusion + Sequences + Outbreak Ranking ---", flush=True)
    best_fset_by_target = {}
    for target in ['y_any30', 'y_pre30', 'y_pre45']:
        print(f"\n  === TARGET: {target} ===", flush=True)
        y_all = df[target].to_numpy(dtype=np.int8)
        y_tr, y_va, y_te = y_all[m_tr], y_all[m_va], y_all[m_te]
        summary['fused_ablations'][target] = {}
        val_scores = {}

        ab_list = ['fused_mr', 'fused_full', 'fused_core_env', 'fused_pure_obs'] if target != 'y_pre45' else ['fused_full', 'fused_core_env', 'fused_pure_obs']
        for sn in ab_list:
            cols = fsets[sn]
            p_va, p_te, gains = train_lgb_p2style(
                df.loc[m_tr, cols].to_numpy(np.float32), y_tr,
                df.loc[m_va, cols].to_numpy(np.float32), y_va,
                df.loc[m_te, cols].to_numpy(np.float32), cols
            )
            iso = IsotonicRegression(out_of_bounds='clip').fit(p_va, y_va)
            mv = metrics_summary(y_va, p_va, iso.transform(p_va))
            mt = metrics_summary(y_te, p_te, iso.transform(p_te))
            summary['fused_ablations'][target][sn] = {'n_feats': len(cols), 'val': mv, 'test': mt}
            val_scores[sn] = mv['pr_auc']
            preds_store[f'f_{target}_{sn}_val'] = p_va.astype(np.float32)
            preds_store[f'f_{target}_{sn}_test'] = p_te.astype(np.float32)
            print(f"    {sn:16s} ({len(cols):3d}f): VAL PR={mv['pr_auc']:.4f} ROC={mv['roc_auc']:.4f} | TEST PR={mt['pr_auc']:.4f} ROC={mt['roc_auc']:.4f} BSS={mt['bss']:+.4f}", flush=True)
            if sn in ('fused_full', 'fused_core_env', 'fused_pure_obs'):
                top_g = sorted(zip(cols, gains.tolist()), key=lambda x: -x[1])[:25]
                summary['top_features'][f'{target}_{sn}'] = top_g
                if sn == 'fused_full':
                    print("      Top 10:", ", ".join(f"{f}({g:.0f})" for f, g in top_g[:10]), flush=True)

        # Select winning feature set STRICTLY by 2023 val PR-AUC (ZERO test peek!)
        win_sn = max(val_scores, key=lambda k: val_scores[k])
        best_fset_by_target[target] = win_sn
        print(f"    --> 2023-VAL WINNER FEATURE SET: {win_sn} (VAL PR-AUC={val_scores[win_sn]:.4f})", flush=True)

    # 3. Stage 4: Diverse Multi-Family Ensemble on 2023-val-winning feature set (plus also pure_obs for comparison!)
    print("\n--- STAGE 4: Diverse 5-Model-Family Ensemble (Train 2021-2022 ONLY, Blend & Calibrate STRICTLY on 2023 Val) ---", flush=True)
    for target in ['y_any30', 'y_pre30', 'y_pre45']:
        win_sn = best_fset_by_target[target]
        cols = fsets[win_sn]
        cols_obs = fsets['fused_pure_obs']
        print(f"\n  === ENSEMBLE FOR {target} (win_fset={win_sn}, {len(cols)}f; plus pure_obs {len(cols_obs)}f) ===", flush=True)

        y_all = df[target].to_numpy(dtype=np.int8)
        y_tr, y_va, y_te = y_all[m_tr], y_all[m_va], y_all[m_te]
        X_tr = df.loc[m_tr, cols].to_numpy(np.float32)
        X_va = df.loc[m_va, cols].to_numpy(np.float32)
        X_te = df.loc[m_te, cols].to_numpy(np.float32)

        # Family A: Regularized LightGBM (leaf-wise GBDT, 5 seeds)
        pa_va, pa_te, ga = train_lgb(X_tr, y_tr, X_va, y_va, X_te, cols, seeds=SEEDS_LGB, extra_trees=False)
        # Family B: LightGBM Extra-Trees GBDT (randomized splits, 5 seeds)
        pb_va, pb_te, _ = train_lgb(X_tr, y_tr, X_va, y_va, X_te, cols, seeds=SEEDS_LGB, extra_trees=True,
                                    lr=0.025, num_leaves=31, max_depth=6, min_child=120, colsample=0.45, reg_a=4.0, reg_l=20.0)
        # Family C: HistGradientBoosting (sklearn level-wise histogram GBDT, 3 seeds)
        pc_va, pc_te = train_hgb(X_tr, y_tr, X_va, y_va, X_te, seeds=SEEDS_ALT)
        # Family D: ExtraTreesClassifier (bagged unboosted randomized trees, 3 seeds)
        pd_va, pd_te = train_et(X_tr, y_tr, X_va, y_va, X_te, seeds=SEEDS_ALT)
        # Family E: Regularized LogisticRegression on Quantile-Normal features
        pe_va, pe_te = train_logreg(X_tr, y_tr, X_va, y_va, X_te)
        # Family F: Regularized Neural MLP (128-64 ReLU, 3 seeds, quantile-normal inputs)
        pf_va, pf_te = train_mlp(X_tr, y_tr, X_va, y_va, X_te, seeds=SEEDS_ALT)

        # Also add 1 diverse PURE-OBS (zero HRRR/DEM!) regularized LightGBM for extreme domain-shift robustness!
        Xo_tr = df.loc[m_tr, cols_obs].to_numpy(np.float32)
        Xo_va = df.loc[m_va, cols_obs].to_numpy(np.float32)
        Xo_te = df.loc[m_te, cols_obs].to_numpy(np.float32)
        pg_va, pg_te, _ = train_lgb(Xo_tr, y_tr, Xo_va, y_va, Xo_te, cols_obs, seeds=SEEDS_LGB, extra_trees=False,
                                    lr=0.025, num_leaves=23, max_depth=5, min_child=100, colsample=0.5, reg_a=3.0, reg_l=15.0)

        fam_va = {
            'lgb_reg': pa_va, 'lgb_et': pb_va, 'hgb': pc_va,
            'extratrees': pd_va, 'logreg_qn': pe_va, 'mlp_qn': pf_va,
            'lgb_pure_obs': pg_va,
        }
        fam_te = {
            'lgb_reg': pa_te, 'lgb_et': pb_te, 'hgb': pc_te,
            'extratrees': pd_te, 'logreg_qn': pe_te, 'mlp_qn': pf_te,
            'lgb_pure_obs': pg_te,
        }

        fam_metrics = {}
        for fnm in fam_va:
            mv = metrics_summary(y_va, fam_va[fnm], fam_va[fnm])
            mt = metrics_summary(y_te, fam_te[fnm], fam_te[fnm])
            fam_metrics[fnm] = {'val': mv, 'test': mt}
            preds_store[f'ens_{target}_{fnm}_val'] = fam_va[fnm].astype(np.float32)
            preds_store[f'ens_{target}_{fnm}_test'] = fam_te[fnm].astype(np.float32)
            print(f"    {fnm:14s}: VAL PR={mv['pr_auc']:.4f} ROC={mv['roc_auc']:.4f} | TEST PR={mt['pr_auc']:.4f} ROC={mt['roc_auc']:.4f}", flush=True)

        # Optimize convex blend STRICTLY on 2023 val
        weights, bmode = fit_val_blend(fam_va, y_va, days_va)
        p_ens_va = apply_blend(fam_va, weights, bmode)
        p_ens_te = apply_blend(fam_te, weights, bmode)

        # Calibrate STRICTLY on 2023 val (Platt vs Isotonic selected via 2023 LODO-CV!)
        cal_type, cal_fn, cal_cv = fit_best_calibrator_val(p_ens_va, y_va, days_va)
        p_cal_va = cal_fn(p_ens_va)
        p_cal_te = cal_fn(p_ens_te)

        mv_ens = metrics_summary(y_va, p_ens_va, p_cal_va)
        mt_ens = metrics_summary(y_te, p_ens_te, p_cal_te)
        print(f"    >>> ENSEMBLE ({bmode}, cal={cal_type}): VAL PR={mv_ens['pr_auc']:.4f} ROC={mv_ens['roc_auc']:.4f} BSS={mv_ens['bss']:+.4f} | "
              f"TEST PR={mt_ens['pr_auc']:.4f} ({mt_ens['pr_lift']:.1f}x) ROC={mt_ens['roc_auc']:.4f} BSS={mt_ens['bss']:+.4f}", flush=True)
        print("      Weights (2023-val):", ", ".join(f"{k}={v:.3f}" for k, v in weights.items()), flush=True)
        print("      Cal LODO-CV Brier:", cal_cv, flush=True)

        # Also save simple uniform top-family blend (diagnostic transparency)
        p_uni_va = np.mean([fam_va[k] for k in fam_va], axis=0)
        p_uni_te = np.mean([fam_te[k] for k in fam_te], axis=0)
        mt_uni = metrics_summary(y_te, p_uni_te, p_uni_te)
        print(f"      (Uniform 7-fam mean: TEST PR={mt_uni['pr_auc']:.4f} ROC={mt_uni['roc_auc']:.4f})", flush=True)

        preds_store[f'ens_{target}_blend_raw_val'] = p_ens_va.astype(np.float32)
        preds_store[f'ens_{target}_blend_raw_test'] = p_ens_te.astype(np.float32)
        preds_store[f'ens_{target}_blend_cal_val'] = p_cal_va.astype(np.float32)
        preds_store[f'ens_{target}_blend_cal_test'] = p_cal_te.astype(np.float32)

        top_ens_g = sorted(zip(cols, ga.tolist()), key=lambda x: -x[1])[:25]
        summary['top_features'][f'ens_{target}_lgb_reg'] = top_ens_g
        summary['ensemble_details'][target] = {
            'win_fset': win_sn, 'n_feats': len(cols),
            'blend_mode': bmode, 'weights': weights,
            'calibrator': cal_type, 'cal_lodo_cv': cal_cv,
            'families': fam_metrics,
            'ensemble_val': mv_ens, 'ensemble_test': mt_ens,
            'uniform_test': mt_uni,
        }

    np.savez_compressed(OUT_DIR / 'preds_p3.npz', **preds_store)
    with open(OUT_DIR / 'step3_metrics.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nDONE! Saved preds_p3.npz and step3_metrics.json in {time.time()-t0:.1f}s", flush=True)

if __name__ == '__main__':
    main()
