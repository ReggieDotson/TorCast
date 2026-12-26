"""
TorCast v2 Phase 3 — Step 3 (Fast + Checkpointed):
Exact Ablation Waterfall (Stages 1-3) + 6-Family Diverse Ensemble (Stage 4).
Train ONLY on 2021-2022. Blend & calibrate STRICTLY on 2023 val. Zero test peeking!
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
from sklearn.preprocessing import QuantileTransformer
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, log_loss
from sklearn.isotonic import IsotonicRegression

import sys
sys.path.insert(0, '/workspace/tornado-research/torcast_v2_phase3/scripts')
from step3_train_ablation_ensemble import (
    assert_no_banned, build_p3_feature_sets, train_lgb, train_lgb_p2style,
    fit_val_blend, apply_blend, fit_best_calibrator_val, metrics_summary,
    SEEDS_LGB, CACHE_P2, OUT_DIR
)
from step2_fusion_and_features import add_drift_invariant_glm

def train_hgb_fast(X_tr, y_tr, X_va, X_te, seeds=(42, 101)):
    p_va = np.zeros(len(X_va), dtype=np.float64)
    p_te = np.zeros(len(X_te), dtype=np.float64)
    for sd in seeds:
        clf = HistGradientBoostingClassifier(
            learning_rate=0.04, max_iter=350, max_leaf_nodes=23, max_depth=5,
            min_samples_leaf=120, l2_regularization=25.0, max_features=0.45,
            early_stopping=True, validation_fraction=0.15, n_iter_no_change=25,
            random_state=sd,
        )
        clf.fit(X_tr, y_tr)
        p_va += clf.predict_proba(X_va)[:, 1] / len(seeds)
        p_te += clf.predict_proba(X_te)[:, 1] / len(seeds)
    return p_va, p_te

def train_et_fast(Xt, y_tr, Xv, Xe, seeds=(42, 101)):
    p_va = np.zeros(len(Xv), dtype=np.float64)
    p_te = np.zeros(len(Xe), dtype=np.float64)
    for sd in seeds:
        clf = ExtraTreesClassifier(
            n_estimators=180, max_depth=12, min_samples_leaf=45, max_features='sqrt',
            n_jobs=8, random_state=sd,
        )
        clf.fit(Xt, y_tr)
        p_va += clf.predict_proba(Xv)[:, 1] / len(seeds)
        p_te += clf.predict_proba(Xe)[:, 1] / len(seeds)
    return p_va, p_te

def train_logreg_qt(Xt_q, y_tr, Xv_q, Xe_q):
    clf = LogisticRegression(C=0.03, max_iter=300, solver='lbfgs')
    clf.fit(Xt_q, y_tr)
    return clf.predict_proba(Xv_q)[:, 1], clf.predict_proba(Xe_q)[:, 1]

def train_mlp_qt(Xt_q, y_tr, Xv_q, Xe_q, seeds=(42, 101)):
    p_va = np.zeros(len(Xv_q), dtype=np.float64)
    p_te = np.zeros(len(Xe_q), dtype=np.float64)
    for sd in seeds:
        clf = MLPClassifier(
            hidden_layer_sizes=(96, 48), activation='relu', alpha=1.5,
            batch_size=512, learning_rate_init=1e-3, max_iter=30,
            early_stopping=True, validation_fraction=0.12, n_iter_no_change=5,
            random_state=sd,
        )
        clf.fit(Xt_q, y_tr)
        p_va += clf.predict_proba(Xv_q)[:, 1] / len(seeds)
        p_te += clf.predict_proba(Xe_q)[:, 1] / len(seeds)
    return p_va, p_te

def main():
    t0 = time.time()
    preds_store = {}
    summary = {'stage1_single_radar': {}, 'fused_ablations': {}, 'ensemble_details': {}, 'top_features': {}, 'gain_shares': {}}

    # Stage 1: Single-radar drift-invariant GLM fix (+ drop doy/hr check)
    print("=== STAGE 1: Single-Radar Drift-Invariant GLM Fix ===", flush=True)
    df_p2 = pd.read_parquet(CACHE_P2 / 'tracked_couplets_p2.parquet')
    df_p2 = df_p2[df_p2['in_domain']].copy().reset_index(drop=True)
    df_p2 = add_drift_invariant_glm(df_p2)
    p2_tr = (df_p2['split'] == 'train').to_numpy()
    p2_va = (df_p2['split'] == 'val').to_numpy()
    p2_te = (df_p2['split'] == 'test').to_numpy()
    p2_sets = build_p3_feature_sets(df_p2.columns)

    for target in ['y_any30', 'y_pre30']:
        summary['stage1_single_radar'][target] = {}
        y_all = df_p2[target].to_numpy(dtype=np.int8)
        for sn in ['base_glmn_time', 'base_glmn_notime']:
            cols = p2_sets[sn]
            p_va, p_te, _ = train_lgb_p2style(
                df_p2.loc[p2_tr, cols].to_numpy(np.float32), y_all[p2_tr],
                df_p2.loc[p2_va, cols].to_numpy(np.float32), y_all[p2_va],
                df_p2.loc[p2_te, cols].to_numpy(np.float32), cols
            )
            iso = IsotonicRegression(out_of_bounds='clip').fit(p_va, y_all[p2_va])
            mv = metrics_summary(y_all[p2_va], p_va, iso.transform(p_va))
            mt = metrics_summary(y_all[p2_te], p_te, iso.transform(p_te))
            summary['stage1_single_radar'][target][sn] = {'n_feats': len(cols), 'val': mv, 'test': mt}
            preds_store[f's1_{target}_{sn}_val'] = p_va.astype(np.float32)
            preds_store[f's1_{target}_{sn}_test'] = p_te.astype(np.float32)
            print(f"  {target:7s} | {sn:18s} ({len(cols):3d}f): VAL PR={mv['pr_auc']:.4f} | TEST PR={mt['pr_auc']:.4f} ({mt['pr_lift']:.2f}x) ROC={mt['roc_auc']:.4f} BSS={mt['bss']:+.4f}", flush=True)
    del df_p2

    # Load fused multi-radar dataset
    df = pd.read_parquet(OUT_DIR / 'fused_storms_p3.parquet')
    fsets = build_p3_feature_sets(df.columns)
    m_tr = (df['split'] == 'train').to_numpy()
    m_va = (df['split'] == 'val').to_numpy()
    m_te = (df['split'] == 'test').to_numpy()
    days_va = df.loc[m_va, 'day'].to_numpy()

    # Stages 2-3: Multi-radar fusion + temporal sequences + outbreak-relative ranking
    print(f"\n=== STAGES 2-3: Fused Ablations [{time.time()-t0:.0f}s] ===", flush=True)
    best_fset = {}
    for target in ['y_any30', 'y_pre30', 'y_pre45']:
        y_all = df[target].to_numpy(dtype=np.int8)
        y_tr, y_va, y_te = y_all[m_tr], y_all[m_va], y_all[m_te]
        summary['fused_ablations'][target] = {}
        val_sc = {}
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
            val_sc[sn] = mv['pr_auc']
            preds_store[f'f_{target}_{sn}_val'] = p_va.astype(np.float32)
            preds_store[f'f_{target}_{sn}_test'] = p_te.astype(np.float32)
            print(f"  {target:7s} | {sn:15s} ({len(cols):3d}f): VAL PR={mv['pr_auc']:.4f} ROC={mv['roc_auc']:.4f} | TEST PR={mt['pr_auc']:.4f} ({mt['pr_lift']:.2f}x) ROC={mt['roc_auc']:.4f} BSS={mt['bss']:+.4f}", flush=True)
            if sn == 'fused_full':
                top_g = sorted(zip(cols, gains.tolist()), key=lambda x: -x[1])
                summary['top_features'][f'{target}_fused_full'] = top_g[:30]
                tot_g = max(sum(gains), 1e-9)
                sh = {
                    'KIN_SEQ': sum(g for f, g in top_g if not (f.startswith(('zdr_','kdp_','cc_','tds_','glmn_','mr_','h_','s5_','ter_','sm_','rk_','d5_zdr','d12_zdr','pk_zdr','d5_kdp','d12_kdp','pk_kdp','d5_cc','d12_cc','pk_cc','d5_tds','d12_tds','pk_tds')))),
                    'DUALPOL': sum(g for f, g in top_g if any(k in f for k in ('zdr_','kdp_','cc_','tds_')) and not f.startswith(('mr_','rk_','sm_'))),
                    'GLMN': sum(g for f, g in top_g if f.startswith('glmn_')),
                    'MULTI_RAD': sum(g for f, g in top_g if f.startswith('mr_')),
                    'COMP_MODE': sum(g for f, g in top_g if f.startswith(('sm_','rk_'))),
                    'ENV': sum(g for f, g in top_g if f.startswith(('h_','s5_'))),
                    'TERRAIN': sum(g for f, g in top_g if f.startswith('ter_')),
                }
                summary['gain_shares'][target] = {k: float(v / tot_g) for k, v in sh.items()}
        best_fset[target] = max(val_sc, key=lambda k: val_sc[k])
        print(f"  --> {target} 2023-VAL winner: {best_fset[target]}", flush=True)

    # Checkpoint after Stages 1-3!
    np.savez_compressed(OUT_DIR / 'preds_p3.npz', **preds_store)

    # Stage 4: Precompute QuantileTransformer ONCE on fused_full train (fit strictly on train!)
    # (Reused across all 3 targets for logreg & MLP -> saves huge time!)
    cols_full = fsets['fused_full']
    cols_obs = fsets['fused_pure_obs']
    print(f"\n=== STAGE 4: Fitting imputer + QuantileTransformer on train [{time.time()-t0:.0f}s] ===", flush=True)
    tq = time.time()
    X_tr_raw = df.loc[m_tr, cols_full].to_numpy(dtype=np.float32)
    X_va_raw = df.loc[m_va, cols_full].to_numpy(dtype=np.float32)
    X_te_raw = df.loc[m_te, cols_full].to_numpy(dtype=np.float32)
    imp = SimpleImputer(strategy='median')
    Xt_i = imp.fit_transform(X_tr_raw).astype(np.float32)
    Xv_i = imp.transform(X_va_raw).astype(np.float32)
    Xe_i = imp.transform(X_te_raw).astype(np.float32)
    qt = QuantileTransformer(n_quantiles=250, output_distribution='normal', subsample=30000, random_state=42)
    Xt_q = np.clip(qt.fit_transform(Xt_i), -5.0, 5.0).astype(np.float32)
    Xv_q = np.clip(qt.transform(Xv_i), -5.0, 5.0).astype(np.float32)
    Xe_q = np.clip(qt.transform(Xe_i), -5.0, 5.0).astype(np.float32)
    print(f"  Preprocessor ready in {time.time()-tq:.1f}s", flush=True)

    Xo_tr = df.loc[m_tr, cols_obs].to_numpy(dtype=np.float32)
    Xo_va = df.loc[m_va, cols_obs].to_numpy(dtype=np.float32)
    Xo_te = df.loc[m_te, cols_obs].to_numpy(dtype=np.float32)

    for target in ['y_any30', 'y_pre30', 'y_pre45']:
        tt = time.time()
        print(f"\n  === STAGE 4 ENSEMBLE: {target} ===", flush=True)
        y_all = df[target].to_numpy(dtype=np.int8)
        y_tr, y_va, y_te = y_all[m_tr], y_all[m_va], y_all[m_te]

        # 1. Regularized LightGBM (leaf-wise GBDT, 5 seeds)
        t1 = time.time()
        pa_va, pa_te, ga = train_lgb(X_tr_raw, y_tr, X_va_raw, y_va, X_te_raw, cols_full, seeds=SEEDS_LGB, extra_trees=False)
        print(f"    lgb_reg      ({time.time()-t1:4.1f}s): VAL PR={average_precision_score(y_va, pa_va):.4f} | TEST PR={average_precision_score(y_te, pa_te):.4f} ROC={roc_auc_score(y_te, pa_te):.4f}", flush=True)

        # 2. LightGBM Extra-Trees GBDT (randomized splits, 5 seeds)
        t1 = time.time()
        pb_va, pb_te, _ = train_lgb(X_tr_raw, y_tr, X_va_raw, y_va, X_te_raw, cols_full, seeds=SEEDS_LGB, extra_trees=True,
                                    lr=0.025, num_leaves=31, max_depth=6, min_child=120, colsample=0.45, reg_a=4.0, reg_l=20.0)
        print(f"    lgb_et       ({time.time()-t1:4.1f}s): VAL PR={average_precision_score(y_va, pb_va):.4f} | TEST PR={average_precision_score(y_te, pb_te):.4f} ROC={roc_auc_score(y_te, pb_te):.4f}", flush=True)

        # 3. LightGBM Pure-Obs (zero HRRR/DEM! Immune to day-constant env shift!)
        t1 = time.time()
        pg_va, pg_te, _ = train_lgb(Xo_tr, y_tr, Xo_va, y_va, Xo_te, cols_obs, seeds=SEEDS_LGB, extra_trees=False)
        print(f"    lgb_pure_obs ({time.time()-t1:4.1f}s): VAL PR={average_precision_score(y_va, pg_va):.4f} | TEST PR={average_precision_score(y_te, pg_te):.4f} ROC={roc_auc_score(y_te, pg_te):.4f}", flush=True)

        # 4. HistGradientBoosting (level-wise sklearn GBDT, 2 seeds)
        t1 = time.time()
        pc_va, pc_te = train_hgb_fast(X_tr_raw, y_tr, X_va_raw, X_te_raw)
        print(f"    hgb          ({time.time()-t1:4.1f}s): VAL PR={average_precision_score(y_va, pc_va):.4f} | TEST PR={average_precision_score(y_te, pc_te):.4f} ROC={roc_auc_score(y_te, pc_te):.4f}", flush=True)

        # 5. ExtraTreesClassifier (bagged unboosted randomized trees, 2 seeds)
        t1 = time.time()
        pd_va, pd_te = train_et_fast(Xt_i, y_tr, Xv_i, Xe_i)
        print(f"    extratrees   ({time.time()-t1:4.1f}s): VAL PR={average_precision_score(y_va, pd_va):.4f} | TEST PR={average_precision_score(y_te, pd_te):.4f} ROC={roc_auc_score(y_te, pd_te):.4f}", flush=True)

        # 6. LogisticRegression on Quantile-Normal features
        t1 = time.time()
        pe_va, pe_te = train_logreg_qt(Xt_q, y_tr, Xv_q, Xe_q)
        print(f"    logreg_qn    ({time.time()-t1:4.1f}s): VAL PR={average_precision_score(y_va, pe_va):.4f} | TEST PR={average_precision_score(y_te, pe_te):.4f} ROC={roc_auc_score(y_te, pe_te):.4f}", flush=True)

        # 7. Neural MLP on Quantile-Normal features
        t1 = time.time()
        pf_va, pf_te = train_mlp_qt(Xt_q, y_tr, Xv_q, Xe_q)
        print(f"    mlp_qn       ({time.time()-t1:4.1f}s): VAL PR={average_precision_score(y_va, pf_va):.4f} | TEST PR={average_precision_score(y_te, pf_te):.4f} ROC={roc_auc_score(y_te, pf_te):.4f}", flush=True)

        fam_va = {'lgb_reg': pa_va, 'lgb_et': pb_va, 'lgb_pure_obs': pg_va, 'hgb': pc_va, 'extratrees': pd_va, 'logreg_qn': pe_va, 'mlp_qn': pf_va}
        fam_te = {'lgb_reg': pa_te, 'lgb_et': pb_te, 'lgb_pure_obs': pg_te, 'hgb': pc_te, 'extratrees': pd_te, 'logreg_qn': pe_te, 'mlp_qn': pf_te}

        fam_metrics = {}
        for fnm in fam_va:
            fam_metrics[fnm] = {'val': metrics_summary(y_va, fam_va[fnm], fam_va[fnm]),
                                'test': metrics_summary(y_te, fam_te[fnm], fam_te[fnm])}
            preds_store[f'ens_{target}_{fnm}_val'] = fam_va[fnm].astype(np.float32)
            preds_store[f'ens_{target}_{fnm}_test'] = fam_te[fnm].astype(np.float32)

        # Strictly 2023-val convex blend + LODO-CV Platt-vs-Isotonic calibration!
        weights, bmode = fit_val_blend(fam_va, y_va, days_va)
        p_ens_va = apply_blend(fam_va, weights, bmode)
        p_ens_te = apply_blend(fam_te, weights, bmode)
        cal_type, cal_fn, cal_cv = fit_best_calibrator_val(p_ens_va, y_va, days_va)
        p_cal_va = cal_fn(p_ens_va)
        p_cal_te = cal_fn(p_ens_te)

        # Also compare simple equal-weight blend of top diverse families (diagnostic)
        p_eq_va = np.mean([fam_va[k] for k in ['lgb_reg', 'lgb_et', 'lgb_pure_obs', 'hgb', 'extratrees', 'logreg_qn', 'mlp_qn']], axis=0)
        p_eq_te = np.mean([fam_te[k] for k in ['lgb_reg', 'lgb_et', 'lgb_pure_obs', 'hgb', 'extratrees', 'logreg_qn', 'mlp_qn']], axis=0)
        _, cal_eq_fn, _ = fit_best_calibrator_val(p_eq_va, y_va, days_va)

        mv_ens = metrics_summary(y_va, p_ens_va, p_cal_va)
        mt_ens = metrics_summary(y_te, p_ens_te, p_cal_te)
        mt_eq = metrics_summary(y_te, p_eq_te, cal_eq_fn(p_eq_te))

        print(f"  >>> {target} ENSEMBLE ({bmode}, cal={cal_type}) [{time.time()-tt:.1f}s]: "
              f"VAL PR={mv_ens['pr_auc']:.4f} ROC={mv_ens['roc_auc']:.4f} | "
              f"TEST PR={mt_ens['pr_auc']:.4f} ({mt_ens['pr_lift']:.2f}x) ROC={mt_ens['roc_auc']:.4f} BSS={mt_ens['bss']:+.4f}", flush=True)
        print("      Weights:", ", ".join(f"{k}={v:.3f}" for k, v in weights.items()), flush=True)
        print(f"      Cal CV: {cal_cv} | Eq7 TEST PR={mt_eq['pr_auc']:.4f} ROC={mt_eq['roc_auc']:.4f}", flush=True)

        preds_store[f'ens_{target}_blend_raw_val'] = p_ens_va.astype(np.float32)
        preds_store[f'ens_{target}_blend_raw_test'] = p_ens_te.astype(np.float32)
        preds_store[f'ens_{target}_blend_cal_val'] = p_cal_va.astype(np.float32)
        preds_store[f'ens_{target}_blend_cal_test'] = p_cal_te.astype(np.float32)
        preds_store[f'ens_{target}_eq7_raw_val'] = p_eq_va.astype(np.float32)
        preds_store[f'ens_{target}_eq7_raw_test'] = p_eq_te.astype(np.float32)

        summary['top_features'][f'ens_{target}_lgb_reg'] = sorted(zip(cols_full, ga.tolist()), key=lambda x: -x[1])[:30]
        summary['ensemble_details'][target] = {
            'n_feats': len(cols_full), 'blend_mode': bmode, 'weights': weights,
            'calibrator': cal_type, 'cal_lodo_cv': cal_cv, 'families': fam_metrics,
            'ensemble_val': mv_ens, 'ensemble_test': mt_ens, 'eq7_test': mt_eq,
        }
        # Checkpoint after every target!
        np.savez_compressed(OUT_DIR / 'preds_p3.npz', **preds_store)
        with open(OUT_DIR / 'step3_metrics.json', 'w') as f:
            json.dump(summary, f, indent=2)

    print(f"\nALL DONE in {time.time()-t0:.1f}s!", flush=True)

if __name__ == '__main__':
    main()
