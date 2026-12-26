"""
TorCast v2 Phase 4 — Step 2 (Fast Exact Day-Block Bootstrap + Checkpointed):
  1. Add 5 Composite-Discovered Non-Linear Fluid Invariants (discovered STRICTLY on 2021-2023; zero test leakage!).
  2. Enforce strict runtime assertion banning location/urban/time-memorizer/raw-GLM/label features.
  3. Exact controlled Single-Ratio Ablations (exact Phase 3 lgb_reg 5-seed config, train 2021-22 ONLY,
     early-stop on 2023 val ONLY, evaluate ONCE on locked 2024-25 blind test) with exact paired day-block
     bootstrap 95% CIs (B=1,000) for (Ratio - P3_base) on PR-AUC and ROC-AUC!
  4. Train full Phase 4 Multi-Family Diverse Ensemble (matching Phase 3's 7-model 4-paradigm architecture)
     for y_any30 (primary), y_pre30, and y_pre45 bridge — strictly blended & calibrated on 2023 val!
"""
import json, sys, time, warnings
from pathlib import Path
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import QuantileTransformer
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, '/workspace/tornado-research/torcast_v2_phase3/scripts')
from step3_train_ablation_ensemble import (
    assert_no_banned, build_p3_feature_sets,
    fit_val_blend, apply_blend, fit_best_calibrator_val, metrics_summary,
    SEEDS_LGB
)

P3_CACHE = Path('/workspace/tornado-research/torcast_v2_phase3/cache')
P4_CACHE = Path('/workspace/tornado-research/torcast_v2_phase4/cache')
P4_CACHE.mkdir(parents=True, exist_ok=True)


def add_composite_invariants(df):
    inv = {}
    mr_mid = np.maximum(np.nan_to_num(df['mr_max_mid_dv'].to_numpy(np.float64), nan=0.0), 0.0)
    mr_kdp = np.maximum(np.nan_to_num(df['mr_max_kdp'].to_numpy(np.float64), nan=0.0), 0.0)
    area_sh4 = np.maximum(np.nan_to_num(df['area_sh4'].to_numpy(np.float64), nan=0.0), 0.0)
    st_sh6 = np.maximum(np.nan_to_num(df['st_sh6'].to_numpy(np.float64), nan=0.0), 0.0)
    az_sh_m = np.maximum(np.nan_to_num(df['az_sh_mean'].to_numpy(np.float64), nan=0.0), 0.0)
    rk_ra50 = np.clip(np.nan_to_num(df['rk_drmx_ref_area50'].to_numpy(np.float64), nan=0.0), 0.0, 2.0)
    rk_zv = np.clip(np.nan_to_num(df['rk_z150_mr_w_vrot'].to_numpy(np.float64), nan=0.0), -2.0, 5.0)
    circ = np.maximum(np.nan_to_num(df['fd_circ_gamma'].to_numpy(np.float64), nan=0.0), 0.0)
    cp_kdp = np.maximum(np.nan_to_num(df['fd_cp_kdp_over_sh01'].to_numpy(np.float64), nan=0.0), 0.0)
    st_zdr = np.maximum(np.nan_to_num(df['st_zdr'].to_numpy(np.float64), nan=0.0), 0.0)
    st_mdv = np.maximum(np.nan_to_num(df['st_mdv35'].to_numpy(np.float64), nan=0.0), 0.0)
    mr_vrot = np.maximum(np.nan_to_num(df['mr_w_vrot'].to_numpy(np.float64), nan=0.0), 0.0)

    inv['fd_inv_meso_kdp_power'] = (mr_mid * mr_kdp).astype(np.float32)
    inv['fd_inv_shear_persist_area'] = (np.log1p(area_sh4) * np.log1p(st_sh6) * az_sh_m).astype(np.float32)
    inv['fd_inv_dom_meso'] = (rk_ra50 * mr_mid * (1.0 + rk_zv / 3.0)).astype(np.float32)
    inv['fd_inv_circ_x_kdp_sh'] = (circ * np.sqrt(cp_kdp)).astype(np.float32)
    inv['fd_inv_vert_zdr_persist'] = (np.sqrt(st_zdr * st_mdv) * mr_vrot).astype(np.float32)
    inv_df = pd.DataFrame(inv, index=df.index).replace([np.inf, -np.inf], np.nan)
    return pd.concat([df, inv_df], axis=1), list(inv.keys())


def _fast_weighted_ap_roc(y, ord_idx, day_ids, day_w):
    """Exact weighted AP & ROC-AUC using a pre-sorted order of scores (100x faster!)."""
    ys = y[ord_idx]
    ws = day_w[day_ids[ord_idx]]
    pos_w = ws * ys
    tot_pos = pos_w.sum()
    tot_neg = (ws - pos_w).sum()
    if tot_pos <= 0 or tot_neg <= 0:
        return np.nan, np.nan
    cum_w = np.cumsum(ws)
    cum_pos = np.cumsum(pos_w)
    # AP = sum((pos_w_i / tot_pos) * (cum_pos_i / cum_w_i))
    ap = float(np.sum(pos_w * (cum_pos / np.maximum(cum_w, 1e-12))) / tot_pos)
    # ROC-AUC = sum(neg_w_i * cum_pos_i) / (tot_pos * tot_neg)  (descending scores!)
    neg_w = ws - pos_w
    roc = float(np.sum(neg_w * cum_pos) / (tot_pos * tot_neg))
    return ap, roc


def paired_day_boot_auc(days, y, p_a, p_b, B=1000, seed=42):
    """Exact paired day-block bootstrap of (PR-AUC_b - PR-AUC_a) and (ROC_b - ROC_a) — blazing fast!"""
    uniq, inv = np.unique(days, return_inverse=True)
    n_d = len(uniq)
    y_i = y.astype(np.float64)
    ord_a = np.argsort(-p_a, kind='mergesort')
    ord_b = np.argsort(-p_b, kind='mergesort')
    # Pre-slice only needed arrays in descending score order
    ya_s, ida_s = y_i[ord_a], inv[ord_a]
    yb_s, idb_s = y_i[ord_b], inv[ord_b]

    rng = np.random.default_rng(seed)
    dpr = np.empty(B, dtype=np.float64)
    droc = np.empty(B, dtype=np.float64)
    valid = 0
    for _ in range(B):
        draw = rng.integers(0, n_d, size=n_d)
        dw = np.bincount(draw, minlength=n_d).astype(np.float64)
        wa = dw[ida_s]; pa = wa * ya_s; tp = pa.sum(); tn = (wa - pa).sum()
        if tp <= 0 or tn <= 0:
            continue
        ca = np.cumsum(pa); cw = np.cumsum(wa)
        ap_a = np.sum(pa * (ca / np.maximum(cw, 1e-12))) / tp
        roc_a = np.sum((wa - pa) * ca) / (tp * tn)

        wb = dw[idb_s]; pb = wb * yb_s
        cb = np.cumsum(pb); cwb = np.cumsum(wb)
        ap_b = np.sum(pb * (cb / np.maximum(cwb, 1e-12))) / tp
        roc_b = np.sum((wb - pb) * cb) / (tp * tn)

        dpr[valid] = ap_b - ap_a
        droc[valid] = roc_b - roc_a
        valid += 1
    dpr = dpr[:valid]; droc = droc[:valid]
    return {
        'd_pr_mean': float(dpr.mean()),
        'd_pr_lo95': float(np.quantile(dpr, 0.025)),
        'd_pr_hi95': float(np.quantile(dpr, 0.975)),
        'p_pr_gt0': float((dpr > 0).mean()),
        'd_roc_mean': float(droc.mean()),
        'd_roc_lo95': float(np.quantile(droc, 0.025)),
        'd_roc_hi95': float(np.quantile(droc, 0.975)),
        'p_roc_gt0': float((droc > 0).mean()),
    }


def train_lgb_reg_p3(X_tr, y_tr, X_va, y_va, X_te, feat_names, seeds=SEEDS_LGB):
    params = dict(
        objective='binary', metric='average_precision', learning_rate=0.03,
        num_leaves=31, max_depth=5, min_child_samples=140,
        subsample=0.75, subsample_freq=1, colsample_bytree=0.45,
        reg_alpha=8.0, reg_lambda=25.0, n_jobs=8, verbose=-1,
    )
    p_va = np.zeros(len(X_va), dtype=np.float64)
    p_te = np.zeros(len(X_te), dtype=np.float64)
    gains = np.zeros(len(feat_names), dtype=np.float64)
    for sd in seeds:
        p = dict(params, random_state=sd)
        dtr = lgb.Dataset(X_tr, label=y_tr, feature_name=feat_names)
        dva = lgb.Dataset(X_va, label=y_va, reference=dtr, feature_name=feat_names)
        bst = lgb.train(p, dtr, num_boost_round=1800, valid_sets=[dva],
                        callbacks=[lgb.early_stopping(80, verbose=False)])
        p_va += bst.predict(X_va, num_iteration=bst.best_iteration) / len(seeds)
        p_te += bst.predict(X_te, num_iteration=bst.best_iteration) / len(seeds)
        gains += bst.feature_importance(importance_type='gain') / len(seeds)
    return p_va, p_te, gains


def train_lgb_et_p3(X_tr, y_tr, X_va, y_va, X_te, feat_names, seeds=(42, 101, 202)):
    params = dict(
        objective='binary', metric='average_precision', learning_rate=0.03,
        num_leaves=31, max_depth=6, min_child_samples=180, extra_trees=True,
        subsample=0.75, subsample_freq=1, colsample_bytree=0.45,
        reg_alpha=10.0, reg_lambda=35.0, n_jobs=8, verbose=-1,
    )
    p_va = np.zeros(len(X_va), dtype=np.float64)
    p_te = np.zeros(len(X_te), dtype=np.float64)
    for sd in seeds:
        p = dict(params, random_state=sd)
        dtr = lgb.Dataset(X_tr, label=y_tr, feature_name=feat_names)
        dva = lgb.Dataset(X_va, label=y_va, reference=dtr, feature_name=feat_names)
        bst = lgb.train(p, dtr, num_boost_round=1800, valid_sets=[dva],
                        callbacks=[lgb.early_stopping(80, verbose=False)])
        p_va += bst.predict(X_va, num_iteration=bst.best_iteration) / len(seeds)
        p_te += bst.predict(X_te, num_iteration=bst.best_iteration) / len(seeds)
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
    print("=== STEP 2: Loading fused_storms_p4 & adding 5 composite invariants ===", flush=True)
    df = pd.read_parquet(P4_CACHE / 'fused_storms_p4.parquet')
    fd_groups = json.load(open(P4_CACHE / 'fd_groups.json'))
    df, inv_cols = add_composite_invariants(df)
    fd_groups['FD6_composite_invariants'] = inv_cols

    tr_m = (df['split'] == 'train').to_numpy()
    va_m = (df['split'] == 'val').to_numpy()
    te_m = (df['split'] == 'test').to_numpy()
    days_va = df.loc[va_m, 'day'].to_numpy()
    days_te = df.loc[te_m, 'day'].to_numpy()

    p3_sets = build_p3_feature_sets(df.columns)
    base_cols = list(p3_sets['fused_full'])
    assert_no_banned(base_cols)
    for g, cols in fd_groups.items():
        assert_no_banned(cols)
    print(f"Verified ZERO banned features across base ({len(base_cols)}f) + {sum(len(v) for v in fd_groups.values())} FD feats.", flush=True)

    # PART A: Controlled Single-Ratio Ablation
    print("\n=== PART A: Controlled Single-Ratio Ablation (y_any30, 5-seed lgb_reg) ===", flush=True)
    y_all = df['y_any30'].to_numpy(dtype=np.int8)
    y_tr, y_va, y_te = y_all[tr_m], y_all[va_m], y_all[te_m]

    ablation_configs = [
        ('P3_base', base_cols),
        ('+FD1_stretching', base_cols + fd_groups['FD1_vortex_stretching']),
        ('+FD2_swirl', base_cols + fd_groups['FD2_swirl_ratio']),
        ('+FD3_streamwise', base_cols + fd_groups['FD3_streamwise_eff']),
        ('+FD4_coldpool', base_cols + fd_groups['FD4_coldpool_shear']),
        ('+FD5_froude', base_cols + fd_groups['FD5_terrain_froude']),
        ('+FD6_invariants', base_cols + fd_groups['FD6_composite_invariants']),
        ('+ALL5_FD', base_cols + sum([fd_groups[k] for k in ['FD1_vortex_stretching', 'FD2_swirl_ratio', 'FD3_streamwise_eff', 'FD4_coldpool_shear', 'FD5_terrain_froude']], [])),
        ('+ALL6_FD_INV', base_cols + sum([fd_groups[k] for k in fd_groups], [])),
    ]

    preds_store = {}
    abl_results = {}
    base_va = base_te = None
    gain_tables = {}

    for name, cols in ablation_configs:
        assert_no_banned(cols)
        t1 = time.time()
        X_tr = df.loc[tr_m, cols].to_numpy(np.float32)
        X_va = df.loc[va_m, cols].to_numpy(np.float32)
        X_te = df.loc[te_m, cols].to_numpy(np.float32)
        p_va, p_te, gains = train_lgb_reg_p3(X_tr, y_tr, X_va, y_va, X_te, cols, seeds=SEEDS_LGB)
        iso = IsotonicRegression(out_of_bounds='clip').fit(p_va, y_va)
        mv = metrics_summary(y_va, p_va, iso.transform(p_va))
        mt = metrics_summary(y_te, p_te, iso.transform(p_te))
        preds_store[f'abl_{name}_val'] = p_va.astype(np.float32)
        preds_store[f'abl_{name}_test'] = p_te.astype(np.float32)

        if name == 'P3_base':
            base_va, base_te = p_va, p_te
            boot_te = None
            dval_pr = 0.0; dval_roc = 0.0
        else:
            boot_te = paired_day_boot_auc(days_te, y_te, base_te, p_te, B=1000, seed=42)
            dval_pr = mv['pr_auc'] - abl_results['P3_base']['val']['pr_auc']
            dval_roc = mv['roc_auc'] - abl_results['P3_base']['val']['roc_auc']

        tot_g = float(gains.sum()) + 1e-12
        fd_only_share = sum(float(gains[i]) for i, c in enumerate(cols) if c.startswith(('fd_', 'd2_fd_'))) / tot_g
        top_fd = sorted([(c, float(gains[i]) / tot_g) for i, c in enumerate(cols) if c.startswith(('fd_', 'd2_fd_'))],
                        key=lambda x: -x[1])[:8]
        gain_tables[name] = {'fd_gain_share': fd_only_share, 'top_fd': top_fd}

        abl_results[name] = {
            'n_feats': len(cols), 'val': mv, 'test': mt,
            'dval_pr': float(dval_pr), 'dval_roc': float(dval_roc),
            'boot_test_vs_base': boot_te, 'fd_gain_share': fd_only_share,
        }
        ci_str = f"dPR={boot_te['d_pr_mean']:+.4f} [{boot_te['d_pr_lo95']:+.4f},{boot_te['d_pr_hi95']:+.4f}] P={boot_te['p_pr_gt0']:.3f} | dROC={boot_te['d_roc_mean']:+.4f} [{boot_te['d_roc_lo95']:+.4f},{boot_te['d_roc_hi95']:+.4f}] P={boot_te['p_roc_gt0']:.3f}" if boot_te else "BASELINE"
        print(f"  {name:18s} ({len(cols):3d}f, {time.time()-t1:4.1f}s) | VAL PR={mv['pr_auc']:.4f} ROC={mv['roc_auc']:.4f} ({dval_pr:+.4f}) | "
              f"TEST PR={mt['pr_auc']:.4f} ROC={mt['roc_auc']:.4f} | {ci_str} | FDgain={fd_only_share*100:.1f}%", flush=True)

    # STRICT 2023-Val Selected FD Subset (keep ONLY groups that improved 2023 val PR-AUC!)
    gmap = {
        '+FD1_stretching': 'FD1_vortex_stretching',
        '+FD2_swirl': 'FD2_swirl_ratio',
        '+FD3_streamwise': 'FD3_streamwise_eff',
        '+FD4_coldpool': 'FD4_coldpool_shear',
        '+FD5_froude': 'FD5_terrain_froude',
        '+FD6_invariants': 'FD6_composite_invariants',
    }
    strict_val_pos = [k for k in gmap if abl_results[k]['dval_pr'] > 0.0]
    strict_fd_cols = sum([fd_groups[gmap[k]] for k in strict_val_pos], [])
    print(f"\nSTRICT 2023-Val Selected FD Groups (dVAL_PR > 0): {strict_val_pos} ({len(strict_fd_cols)} feats)", flush=True)

    if len(strict_val_pos) > 0:
        cols_sel = base_cols + strict_fd_cols
        t1 = time.time()
        p_va, p_te, gains = train_lgb_reg_p3(
            df.loc[tr_m, cols_sel].to_numpy(np.float32), y_tr,
            df.loc[va_m, cols_sel].to_numpy(np.float32), y_va,
            df.loc[te_m, cols_sel].to_numpy(np.float32), cols_sel, seeds=SEEDS_LGB
        )
        iso = IsotonicRegression(out_of_bounds='clip').fit(p_va, y_va)
        mv, mt = metrics_summary(y_va, p_va, iso.transform(p_va)), metrics_summary(y_te, p_te, iso.transform(p_te))
        boot_te = paired_day_boot_auc(days_te, y_te, base_te, p_te, B=1000, seed=42)
        tot_g = float(gains.sum()) + 1e-12
        fd_sh = sum(float(gains[i]) for i, c in enumerate(cols_sel) if c.startswith(('fd_', 'd2_fd_'))) / tot_g
        abl_results['+VAL_SELECTED_FD'] = {
            'n_feats': len(cols_sel), 'groups': strict_val_pos,
            'val': mv, 'test': mt,
            'dval_pr': float(mv['pr_auc'] - abl_results['P3_base']['val']['pr_auc']),
            'dval_roc': float(mv['roc_auc'] - abl_results['P3_base']['val']['roc_auc']),
            'boot_test_vs_base': boot_te, 'fd_gain_share': fd_sh,
        }
        preds_store['abl_+VAL_SELECTED_FD_val'] = p_va.astype(np.float32)
        preds_store['abl_+VAL_SELECTED_FD_test'] = p_te.astype(np.float32)
        print(f"  +VAL_SELECTED_FD   ({len(cols_sel):3d}f, {time.time()-t1:4.1f}s) | VAL PR={mv['pr_auc']:.4f} ROC={mv['roc_auc']:.4f} | "
              f"TEST PR={mt['pr_auc']:.4f} ROC={mt['roc_auc']:.4f} | dPR={boot_te['d_pr_mean']:+.4f} [{boot_te['d_pr_lo95']:+.4f},{boot_te['d_pr_hi95']:+.4f}] P={boot_te['p_pr_gt0']:.3f} | dROC={boot_te['d_roc_mean']:+.4f} P={boot_te['p_roc_gt0']:.3f} | FDgain={fd_sh*100:.1f}%", flush=True)

    # Pick winning P4 feature set STRICTLY by 2023 val PR-AUC (preferring VAL_SELECTED_FD if positive)
    cand_ens = [k for k in ['+VAL_SELECTED_FD', '+ALL5_FD', '+ALL6_FD_INV', '+FD1_stretching', '+FD2_swirl', '+FD3_streamwise', '+FD6_invariants'] if k in abl_results]
    best_fd_val = max(cand_ens, key=lambda k: abl_results[k]['val']['pr_auc'])
    print(f"\n>>> WINNING 2023-VAL FD SET FOR PHASE 4 ENSEMBLE: {best_fd_val} "
          f"(VAL PR={abl_results[best_fd_val]['val']['pr_auc']:.4f} vs P3_base {abl_results['P3_base']['val']['pr_auc']:.4f})", flush=True)

    if best_fd_val == '+VAL_SELECTED_FD':
        ens_fd_cols = strict_fd_cols
    elif best_fd_val in gmap:
        ens_fd_cols = fd_groups[gmap[best_fd_val]]
    elif best_fd_val == '+ALL5_FD':
        ens_fd_cols = sum([fd_groups[k] for k in ['FD1_vortex_stretching', 'FD2_swirl_ratio', 'FD3_streamwise_eff', 'FD4_coldpool_shear', 'FD5_terrain_froude']], [])
    else:
        ens_fd_cols = sum([fd_groups[k] for k in fd_groups], [])

    full_p4_cols = base_cols + ens_fd_cols
    core_p4_cols = list(p3_sets['fused_core_env']) + ens_fd_cols
    pure_fd = [c for c in ens_fd_cols if c in (fd_groups['FD1_vortex_stretching'] + ['fd_swirl_radar_only'] + fd_groups['FD6_composite_invariants'])]
    pure_p4_cols = list(p3_sets['fused_pure_obs']) + pure_fd
    for cs in (full_p4_cols, core_p4_cols, pure_p4_cols):
        assert_no_banned(cs)

    # PART B: Full 7-Model Diverse Phase 4 Ensemble (y_any30, y_pre30, y_pre45)
    ens_details = {}
    p3_npz = np.load(P3_CACHE / 'preds_p3.npz')

    for target in ['y_any30', 'y_pre30', 'y_pre45']:
        print(f"\n=== PART B: Phase 4 7-Model Diverse Ensemble ({target}, {len(full_p4_cols)}f) ===", flush=True)
        yt_all = df[target].to_numpy(dtype=np.int8)
        yt_tr, yt_va, yt_te = yt_all[tr_m], yt_all[va_m], yt_all[te_m]

        Xt = df.loc[tr_m, full_p4_cols].to_numpy(np.float32)
        Xv = df.loc[va_m, full_p4_cols].to_numpy(np.float32)
        Xe = df.loc[te_m, full_p4_cols].to_numpy(np.float32)

        t1 = time.time()
        pa_va, pa_te, ga = train_lgb_reg_p3(Xt, yt_tr, Xv, yt_va, Xe, full_p4_cols, seeds=SEEDS_LGB)
        print(f"  lgb_reg       ({time.time()-t1:4.1f}s): VAL PR={average_precision_score(yt_va, pa_va):.4f} | TEST PR={average_precision_score(yt_te, pa_te):.4f} ROC={roc_auc_score(yt_te, pa_te):.4f}", flush=True)

        t1 = time.time()
        pb_va, pb_te = train_lgb_et_p3(Xt, yt_tr, Xv, yt_va, Xe, full_p4_cols)
        print(f"  lgb_et        ({time.time()-t1:4.1f}s): VAL PR={average_precision_score(yt_va, pb_va):.4f} | TEST PR={average_precision_score(yt_te, pb_te):.4f} ROC={roc_auc_score(yt_te, pb_te):.4f}", flush=True)

        t1 = time.time()
        pc_va, pc_te, _ = train_lgb_reg_p3(
            df.loc[tr_m, core_p4_cols].to_numpy(np.float32), yt_tr,
            df.loc[va_m, core_p4_cols].to_numpy(np.float32), yt_va,
            df.loc[te_m, core_p4_cols].to_numpy(np.float32), core_p4_cols, seeds=(42, 101, 202)
        )
        print(f"  lgb_core_env  ({time.time()-t1:4.1f}s): VAL PR={average_precision_score(yt_va, pc_va):.4f} | TEST PR={average_precision_score(yt_te, pc_te):.4f} ROC={roc_auc_score(yt_te, pc_te):.4f}", flush=True)

        t1 = time.time()
        pg_va, pg_te, _ = train_lgb_reg_p3(
            df.loc[tr_m, pure_p4_cols].to_numpy(np.float32), yt_tr,
            df.loc[va_m, pure_p4_cols].to_numpy(np.float32), yt_va,
            df.loc[te_m, pure_p4_cols].to_numpy(np.float32), pure_p4_cols, seeds=(42, 101, 202)
        )
        print(f"  lgb_pure_obs  ({time.time()-t1:4.1f}s): VAL PR={average_precision_score(yt_va, pg_va):.4f} | TEST PR={average_precision_score(yt_te, pg_te):.4f} ROC={roc_auc_score(yt_te, pg_te):.4f}", flush=True)

        imp = SimpleImputer(strategy='median')
        Xt_i = imp.fit_transform(Xt).astype(np.float32)
        Xv_i = imp.transform(Xv).astype(np.float32)
        Xe_i = imp.transform(Xe).astype(np.float32)

        t1 = time.time()
        pd_va, pd_te = train_et_fast(Xt_i, yt_tr, Xv_i, Xe_i)
        print(f"  extratrees    ({time.time()-t1:4.1f}s): VAL PR={average_precision_score(yt_va, pd_va):.4f} | TEST PR={average_precision_score(yt_te, pd_te):.4f} ROC={roc_auc_score(yt_te, pd_te):.4f}", flush=True)

        qt = QuantileTransformer(n_quantiles=500, output_distribution='normal', subsample=40000, random_state=42)
        Xt_q = np.clip(qt.fit_transform(Xt_i), -4.5, 4.5).astype(np.float32)
        Xv_q = np.clip(qt.transform(Xv_i), -4.5, 4.5).astype(np.float32)
        Xe_q = np.clip(qt.transform(Xe_i), -4.5, 4.5).astype(np.float32)

        t1 = time.time()
        pe_va, pe_te = train_logreg_qt(Xt_q, yt_tr, Xv_q, Xe_q)
        print(f"  logreg_qn     ({time.time()-t1:4.1f}s): VAL PR={average_precision_score(yt_va, pe_va):.4f} | TEST PR={average_precision_score(yt_te, pe_te):.4f} ROC={roc_auc_score(yt_te, pe_te):.4f}", flush=True)

        t1 = time.time()
        pf_va, pf_te = train_mlp_qt(Xt_q, yt_tr, Xv_q, Xe_q)
        print(f"  mlp_qn        ({time.time()-t1:4.1f}s): VAL PR={average_precision_score(yt_va, pf_va):.4f} | TEST PR={average_precision_score(yt_te, pf_te):.4f} ROC={roc_auc_score(yt_te, pf_te):.4f}", flush=True)

        fam_va = {'lgb_reg': pa_va, 'lgb_et': pb_va, 'lgb_core_env': pc_va, 'lgb_pure_obs': pg_va,
                  'extratrees': pd_va, 'logreg_qn': pe_va, 'mlp_qn': pf_va}
        fam_te = {'lgb_reg': pa_te, 'lgb_et': pb_te, 'lgb_core_env': pc_te, 'lgb_pure_obs': pg_te,
                  'extratrees': pd_te, 'logreg_qn': pe_te, 'mlp_qn': pf_te}

        for fnm in fam_va:
            preds_store[f'ens_{target}_{fnm}_val'] = fam_va[fnm].astype(np.float32)
            preds_store[f'ens_{target}_{fnm}_test'] = fam_te[fnm].astype(np.float32)

        weights, bmode = fit_val_blend(fam_va, yt_va, days_va)
        p_raw_va = apply_blend(fam_va, weights, bmode)
        p_raw_te = apply_blend(fam_te, weights, bmode)
        cal_name, cal_fn, cal_info = fit_best_calibrator_val(p_raw_va, yt_va, days_va)
        p_cal_va = cal_fn(p_raw_va)
        p_cal_te = cal_fn(p_raw_te)

        preds_store[f'ens_{target}_blend_raw_val'] = p_raw_va.astype(np.float32)
        preds_store[f'ens_{target}_blend_raw_test'] = p_raw_te.astype(np.float32)
        preds_store[f'ens_{target}_blend_cal_val'] = p_cal_va.astype(np.float32)
        preds_store[f'ens_{target}_blend_cal_test'] = p_cal_te.astype(np.float32)

        p3_b_va = p3_npz[f'ens_{target}_blend_cal_val']
        p3_b_te = p3_npz[f'ens_{target}_blend_cal_test']
        boot_vs_p3 = paired_day_boot_auc(days_te, yt_te, p3_b_te, p_cal_te, B=1000, seed=42)

        m_v = metrics_summary(yt_va, p_raw_va, p_cal_va)
        m_t = metrics_summary(yt_te, p_raw_te, p_cal_te)
        m_p3v = metrics_summary(yt_va, p3_b_va, p3_b_va)
        m_p3t = metrics_summary(yt_te, p3_b_te, p3_b_te)

        tot_ga = float(ga.sum()) + 1e-12
        top20 = sorted([(c, float(ga[i]) / tot_ga) for i, c in enumerate(full_p4_cols)], key=lambda x: -x[1])[:20]
        top_fd = sorted([(c, float(ga[i]) / tot_ga) for i, c in enumerate(full_p4_cols) if c.startswith(('fd_', 'd2_fd_'))], key=lambda x: -x[1])[:12]
        fd_share = sum(float(ga[i]) for i, c in enumerate(full_p4_cols) if c.startswith(('fd_', 'd2_fd_'))) / tot_ga

        print(f"  >>> P4 ENS ({bmode}/{cal_name}) weights={ {k:round(v,2) for k,v in weights.items() if v>0.01} }", flush=True)
        print(f"      VAL : PR={m_v['pr_auc']:.4f} (P3={m_p3v['pr_auc']:.4f}) | ROC={m_v['roc_auc']:.4f} (P3={m_p3v['roc_auc']:.4f}) | BSS={m_v['bss']:.4f}", flush=True)
        print(f"      TEST: PR={m_t['pr_auc']:.4f} (P3={m_p3t['pr_auc']:.4f}) | ROC={m_t['roc_auc']:.4f} (P3={m_p3t['roc_auc']:.4f}) | BSS={m_t['bss']:.4f}", flush=True)
        print(f"      P4 - P3 TEST 95% CI: dPR={boot_vs_p3['d_pr_mean']:+.4f} [{boot_vs_p3['d_pr_lo95']:+.4f},{boot_vs_p3['d_pr_hi95']:+.4f}] P={boot_vs_p3['p_pr_gt0']:.3f} | "
              f"dROC={boot_vs_p3['d_roc_mean']:+.4f} [{boot_vs_p3['d_roc_lo95']:+.4f},{boot_vs_p3['d_roc_hi95']:+.4f}] P={boot_vs_p3['p_roc_gt0']:.3f} | FDgain={fd_share*100:.1f}%", flush=True)

        ens_details[target] = {
            'n_feats': len(full_p4_cols), 'fd_feat_set': best_fd_val,
            'blend_mode': bmode, 'cal_method': cal_name, 'cal_info': cal_info,
            'weights': {k: float(v) for k, v in weights.items()},
            'family_val_pr': {k: float(average_precision_score(yt_va, v)) for k, v in fam_va.items()},
            'family_test_pr': {k: float(average_precision_score(yt_te, v)) for k, v in fam_te.items()},
            'p4_val': m_v, 'p4_test': m_t, 'p3_val': m_p3v, 'p3_test': m_p3t,
            'boot_test_p4_minus_p3': boot_vs_p3, 'fd_gain_share': fd_share,
            'top20_features': top20, 'top12_fd_features': top_fd,
        }

        # Checkpoint after each target!
        np.savez_compressed(P4_CACHE / 'preds_p4.npz', **preds_store)

    out = {
        'fd_groups': fd_groups,
        'ablation_y_any30': abl_results,
        'gain_tables': gain_tables,
        'val_selected_winner_single_lgb': best_fd_val,
        'val_selected_fd_groups': strict_val_pos,
        'ensemble_details': ens_details,
        'runtime_s': float(time.time() - t0),
    }
    with open(P4_CACHE / 'step2_metrics.json', 'w') as fout:
        json.dump(out, fout, indent=2)
    print(f"\nSaved preds_p4.npz & step2_metrics.json in {time.time()-t0:.1f}s!", flush=True)


if __name__ == '__main__':
    main()
