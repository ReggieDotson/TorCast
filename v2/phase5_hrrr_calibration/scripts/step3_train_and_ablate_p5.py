"""
TorCast v2 Phase 5 — Step 3: Controlled Ablations, True Multi-Family Ensemble & Smooth Calibration
  - STRICTLY trains on 2021-2022 (train)
  - STRICTLY early-stops, selects features, optimizes blend weights, and fits calibration on 2023 (val)
  - Evaluates ONCE on locked 2024-2025 blind test (test)
  - Paired day-block bootstrap 95% CIs (B=1,000) for every ablation vs P3_base
  - Multi-family ensemble: LightGBM (extra_trees + standard) + XGBoost (hist) + CatBoost (oblivious) +
    ExtraTrees + LogisticRegression (QT) + MLP (QT)
  - Smooth monotone calibration benchmark (LODO-val CV + test): raw vs isotonic vs Platt logit vs Beta vs temp-scale
Saves cache/preds_p5.npz and cache/step3_metrics.json.
"""
import json, sys, time, warnings
from pathlib import Path
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import logit, expit
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import QuantileTransformer
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, log_loss

sys.path.insert(0, '/workspace/tornado-research/torcast_v2_phase3/scripts')
from step3_train_ablation_ensemble import assert_no_banned, SEEDS_LGB

P3_CACHE = Path('/workspace/tornado-research/torcast_v2_phase3/cache')
P5_CACHE = Path('/workspace/tornado-research/torcast_v2_phase5/cache')


def paired_day_boot_auc(days, y, p_ref, p_new, B=1000, seed=42):
    """Exact fast paired day-block bootstrap for (p_new - p_ref) on PR-AUC and ROC-AUC."""
    rng = np.random.default_rng(seed)
    udays = np.unique(days)
    nd = len(udays)
    day_idx = [np.where(days == d)[0] for d in udays]
    d_pr = np.empty(B, dtype=np.float64)
    d_roc = np.empty(B, dtype=np.float64)
    ok = 0
    for b in range(B):
        draw = rng.integers(0, nd, size=nd)
        idx = np.concatenate([day_idx[i] for i in draw])
        yb = y[idx]
        if yb.sum() < 5 or yb.sum() == len(yb):
            continue
        pr0 = average_precision_score(yb, p_ref[idx])
        pr1 = average_precision_score(yb, p_new[idx])
        ro0 = roc_auc_score(yb, p_ref[idx])
        ro1 = roc_auc_score(yb, p_new[idx])
        d_pr[ok] = pr1 - pr0
        d_roc[ok] = ro1 - ro0
        ok += 1
    d_pr = d_pr[:ok]; d_roc = d_roc[:ok]
    return {
        'd_pr_mean': float(d_pr.mean()),
        'd_pr_lo95': float(np.percentile(d_pr, 2.5)),
        'd_pr_hi95': float(np.percentile(d_pr, 97.5)),
        'p_pr_gt0': float((d_pr > 0).mean()),
        'd_roc_mean': float(d_roc.mean()),
        'd_roc_lo95': float(np.percentile(d_roc, 2.5)),
        'd_roc_hi95': float(np.percentile(d_roc, 97.5)),
        'p_roc_gt0': float((d_roc > 0).mean()),
        'n_valid': int(ok),
    }


def metrics_basic(y, p):
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return {
        'pr_auc': float(average_precision_score(y, pc)),
        'roc_auc': float(roc_auc_score(y, pc)),
        'brier': float(brier_score_loss(y, pc)),
        'log_loss': float(log_loss(y, pc)),
        'mean_p': float(pc.mean()),
        'base_rate': float(y.mean()),
    }


# --- Calibration Families (Strictly Monotone vs Isotonic) ---
def fit_platt_logit(p_va, y_va):
    z = logit(np.clip(p_va, 1e-5, 1 - 1e-5)).reshape(-1, 1)
    lr = LogisticRegression(C=10.0, solver='lbfgs').fit(z, y_va)
    return ('platt', lr)

def fit_temp_scale(p_va, y_va):
    z = logit(np.clip(p_va, 1e-5, 1 - 1e-5))
    def obj(params):
        a, b = params
        p = expit(np.exp(a) * z + b)
        return log_loss(y_va, np.clip(p, 1e-6, 1 - 1e-6))
    res = minimize(obj, [0.0, 0.0], method='BFGS')
    return ('temp', res.x)

def fit_beta_cal(p_va, y_va):
    pc = np.clip(p_va, 1e-5, 1 - 1e-5)
    X = np.column_stack([np.log(pc), -np.log(1.0 - pc)])
    def obj(params):
        a, b, c = params  # a, b >= 0 guarantees strict monotonicity!
        p = expit(a * X[:, 0] + b * X[:, 1] + c)
        return log_loss(y_va, np.clip(p, 1e-6, 1 - 1e-6)) + 1e-4 * (a**2 + b**2)
    res = minimize(obj, [1.0, 1.0, 0.0], method='L-BFGS-B', bounds=[(0.05, 5.0), (0.05, 5.0), (-5.0, 5.0)])
    return ('beta', res.x)

def apply_cal(cal, p):
    kind, obj = cal
    pc = np.clip(p, 1e-5, 1 - 1e-5)
    if kind == 'raw':
        return pc
    if kind == 'isotonic':
        return np.clip(obj.transform(pc), 1e-6, 1 - 1e-6)
    if kind == 'platt':
        return np.clip(obj.predict_proba(logit(pc).reshape(-1, 1))[:, 1], 1e-6, 1 - 1e-6)
    if kind == 'temp':
        a, b = obj
        return np.clip(expit(np.exp(a) * logit(pc) + b), 1e-6, 1 - 1e-6)
    if kind == 'beta':
        a, b, c = obj
        return np.clip(expit(a * np.log(pc) - b * np.log(1.0 - pc) + c), 1e-6, 1 - 1e-6)
    raise ValueError(kind)

def benchmark_calibrators_lodo(days_va, y_va, p_va, y_te, p_te):
    """Leave-One-Day-Out CV on 2023 val + locked test metrics for calibration choice."""
    udays = np.unique(days_va)
    res = {}
    for kind in ('raw', 'isotonic', 'platt', 'temp', 'beta'):
        oof = np.zeros_like(p_va, dtype=np.float64)
        for d in udays:
            m = (days_va != d)
            if kind == 'raw':
                c = ('raw', None)
            elif kind == 'isotonic':
                c = ('isotonic', IsotonicRegression(out_of_bounds='clip').fit(p_va[m], y_va[m]))
            elif kind == 'platt':
                c = fit_platt_logit(p_va[m], y_va[m])
            elif kind == 'temp':
                c = fit_temp_scale(p_va[m], y_va[m])
            elif kind == 'beta':
                c = fit_beta_cal(p_va[m], y_va[m])
            oof[~m] = apply_cal(c, p_va[~m])
        # Fit full on val for test
        if kind == 'raw':
            cfull = ('raw', None)
        elif kind == 'isotonic':
            cfull = ('isotonic', IsotonicRegression(out_of_bounds='clip').fit(p_va, y_va))
        elif kind == 'platt':
            cfull = fit_platt_logit(p_va, y_va)
        elif kind == 'temp':
            cfull = fit_temp_scale(p_va, y_va)
        elif kind == 'beta':
            cfull = fit_beta_cal(p_va, y_va)
        pte_c = apply_cal(cfull, p_te)
        res[kind] = {
            'lodo_val': metrics_basic(y_va, oof),
            'test': metrics_basic(y_te, pte_c),
        }
    return res, best_smooth_cal(res)

def best_smooth_cal(cal_res):
    # Choose calibrator strictly minimizing LODO-val log_loss (tie-break: PR-AUC preserving!)
    cands = ['platt', 'temp', 'beta', 'isotonic']
    best = min(cands, key=lambda k: (cal_res[k]['lodo_val']['log_loss'], -cal_res[k]['lodo_val']['pr_auc']))
    return best


# --- Model Trainers ---
def train_lgb_reg(X_tr, y_tr, X_va, y_va, X_te, cols, seeds=SEEDS_LGB,
                  colsample=0.45, reg_lambda=35.0, reg_alpha=10.0, extra_trees=True,
                  min_child=180, num_leaves=31, max_depth=6, lr=0.03):
    params = dict(
        objective='binary', metric='average_precision', learning_rate=lr,
        num_leaves=num_leaves, max_depth=max_depth, min_child_samples=min_child,
        extra_trees=extra_trees, subsample=0.75, subsample_freq=1,
        colsample_bytree=colsample, reg_alpha=reg_alpha, reg_lambda=reg_lambda,
        n_jobs=8, verbose=-1,
    )
    p_va = np.zeros(len(X_va), dtype=np.float64)
    p_te = np.zeros(len(X_te), dtype=np.float64)
    gains = np.zeros(len(cols), dtype=np.float64)
    for sd in seeds:
        dtr = lgb.Dataset(X_tr, label=y_tr, feature_name=cols)
        dva = lgb.Dataset(X_va, label=y_va, reference=dtr, feature_name=cols)
        bst = lgb.train(dict(params, random_state=sd), dtr, num_boost_round=1800,
                        valid_sets=[dva], callbacks=[lgb.early_stopping(80, verbose=False)])
        p_va += bst.predict(X_va, num_iteration=bst.best_iteration) / len(seeds)
        p_te += bst.predict(X_te, num_iteration=bst.best_iteration) / len(seeds)
        gains += bst.feature_importance(importance_type='gain') / len(seeds)
    return p_va, p_te, gains


def train_xgb_hist(X_tr, y_tr, X_va, y_va, X_te, seeds=(42, 101, 202), colsample=0.35, reg_lambda=50.0):
    p_va = np.zeros(len(X_va), dtype=np.float64)
    p_te = np.zeros(len(X_te), dtype=np.float64)
    for sd in seeds:
        clf = xgb.XGBClassifier(
            n_estimators=1600, learning_rate=0.025, max_depth=5, min_child_weight=80,
            subsample=0.75, colsample_bytree=colsample, reg_alpha=10.0, reg_lambda=reg_lambda,
            tree_method='hist', eval_metric='aucpr', early_stopping_rounds=80,
            n_jobs=8, random_state=sd,
        )
        clf.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        p_va += clf.predict_proba(X_va)[:, 1] / len(seeds)
        p_te += clf.predict_proba(X_te)[:, 1] / len(seeds)
    return p_va, p_te


def train_catboost(X_tr, y_tr, X_va, y_va, X_te, seeds=(42, 101), depth=6, l2=20.0):
    p_va = np.zeros(len(X_va), dtype=np.float64)
    p_te = np.zeros(len(X_te), dtype=np.float64)
    for sd in seeds:
        clf = CatBoostClassifier(
            iterations=1800, learning_rate=0.03, depth=depth, l2_leaf_reg=l2,
            random_strength=1.5, subsample=0.75, bootstrap_type='Bernoulli',
            rsm=0.35, eval_metric='PRAUC', early_stopping_rounds=100,
            thread_count=8, random_seed=sd, verbose=0,
        )
        clf.fit(X_tr, y_tr, eval_set=(X_va, y_va), verbose=False)
        p_va += clf.predict_proba(X_va)[:, 1] / len(seeds)
        p_te += clf.predict_proba(X_te)[:, 1] / len(seeds)
    return p_va, p_te


def train_et(Xt, y_tr, Xv, Xe, seeds=(42, 101)):
    p_va = np.zeros(len(Xv), dtype=np.float64)
    p_te = np.zeros(len(Xe), dtype=np.float64)
    for sd in seeds:
        clf = ExtraTreesClassifier(
            n_estimators=220, max_depth=13, min_samples_leaf=45, max_features='sqrt',
            n_jobs=8, random_state=sd,
        )
        clf.fit(Xt, y_tr)
        p_va += clf.predict_proba(Xv)[:, 1] / len(seeds)
        p_te += clf.predict_proba(Xe)[:, 1] / len(seeds)
    return p_va, p_te


def train_logreg(Xt_q, y_tr, Xv_q, Xe_q):
    clf = LogisticRegression(C=0.025, max_iter=300, solver='lbfgs')
    clf.fit(Xt_q, y_tr)
    return clf.predict_proba(Xv_q)[:, 1], clf.predict_proba(Xe_q)[:, 1]


def train_mlp(Xt_q, y_tr, Xv_q, Xe_q, seeds=(42, 101)):
    p_va = np.zeros(len(Xv_q), dtype=np.float64)
    p_te = np.zeros(len(Xe_q), dtype=np.float64)
    for sd in seeds:
        clf = MLPClassifier(
            hidden_layer_sizes=(128, 48), activation='relu', alpha=2.0,
            batch_size=512, learning_rate_init=1e-3, max_iter=30,
            early_stopping=True, validation_fraction=0.12, n_iter_no_change=5,
            random_state=sd,
        )
        clf.fit(Xt_q, y_tr)
        p_va += clf.predict_proba(Xv_q)[:, 1] / len(seeds)
        p_te += clf.predict_proba(Xe_q)[:, 1] / len(seeds)
    return p_va, p_te


def fit_logit_blend_val(preds_va_dict, y_va, l2_to_uniform=0.02):
    """Optimize simplex weights on logit-space predictions minimizing val log-loss with shrinkage to uniform."""
    names = list(preds_va_dict.keys())
    M = len(names)
    Z = np.column_stack([logit(np.clip(preds_va_dict[n], 1e-5, 1 - 1e-5)) for n in names])
    w0 = np.full(M, 1.0 / M)
    def obj(w):
        w = np.maximum(w, 0.0)
        ws = w.sum()
        if ws <= 0:
            return 1e9
        w = w / ws
        p = expit(Z @ w)
        return log_loss(y_va, np.clip(p, 1e-6, 1 - 1e-6)) + l2_to_uniform * np.sum((w - w0) ** 2)
    cons = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}]
    bounds = [(0.0, 0.65)] * M
    res = minimize(obj, w0, method='SLSQP', bounds=bounds, constraints=cons)
    w = np.maximum(res.x, 0.0)
    w /= w.sum()
    return dict(zip(names, [float(x) for x in w]))


def apply_logit_blend(preds_dict, weights):
    z = np.zeros(len(next(iter(preds_dict.values()))), dtype=np.float64)
    for k, w in weights.items():
        if w > 0:
            z += w * logit(np.clip(preds_dict[k], 1e-5, 1 - 1e-5))
    return expit(z)


def main():
    t0 = time.time()
    print("=== Phase 5 Step 3: Loading fused_storms_p5.parquet ===", flush=True)
    df = pd.read_parquet(P5_CACHE / 'fused_storms_p5.parquet')
    groups = json.load(open(P5_CACHE / 'p5_feature_groups.json'))
    for g, cs in groups.items():
        assert_no_banned(cs)

    tr_m = (df['split'] == 'train').to_numpy()
    va_m = (df['split'] == 'val').to_numpy()
    te_m = (df['split'] == 'test').to_numpy()
    days_va = df.loc[va_m, 'day'].to_numpy()
    days_te = df.loc[te_m, 'day'].to_numpy()
    y_any = df['y_any30'].to_numpy(np.int32)
    y_tr, y_va, y_te = y_any[tr_m], y_any[va_m], y_any[te_m]

    base = groups['P3_base']
    def uniq(seq):
        seen = set(); out = []
        for x in seq:
            if x not in seen:
                seen.add(x); out.append(x)
        return out

    # --- PART A: Controlled Single-Group Ablations (y_any30, 5-seed lgb_reg) ---
    print("\n=== PART A: Controlled Ablations (y_any30, 5-seed lgb_reg, RAW ranking metrics) ===", flush=True)
    abl_specs = [
        ('P3_base', base, 0.45, 35.0),
        ('+HRRR_P5_raw', uniq(base + groups['HRRR_P5_profiles']), 0.40, 40.0),
        ('+True_HRRR_DCAPE_MidLevel', uniq(base + groups['HRRR_P5_profiles'] + groups['FD4_true']), 0.40, 40.0),
        ('+True_FD5_Froude', uniq(base + groups['HRRR_P5_profiles'] + groups['FD4_true'] + groups['FD5_true']), 0.40, 40.0),
        ('+PERS_kdp', uniq(base + groups['PERS_kdp']), 0.42, 35.0),
        ('+PERS_mid_cpl', uniq(base + groups['PERS_mid_cpl']), 0.40, 40.0),
        ('+PERS_joint', uniq(base + groups['PERS_joint']), 0.42, 35.0),
        ('+PERS_shear', uniq(base + groups['PERS_shear']), 0.42, 35.0),
        ('+KDP_MidLvl_Persistence', uniq(base + groups['PERS_kdp'] + groups['PERS_mid_cpl'] + groups['PERS_joint'] + groups['PERS_shear']), 0.35, 50.0),
        ('+ALL5_FD_with_True_FD4', uniq(base + groups['FD123_p4'] + groups['HRRR_P5_profiles'] + groups['FD4_true']), 0.35, 50.0),
        ('+ALL5_FD_TrueFD4_plus_PERS', uniq(base + groups['FD123_p4'] + groups['HRRR_P5_profiles'] + groups['FD4_true'] + groups['PERS_kdp'] + groups['PERS_mid_cpl'] + groups['PERS_joint'] + groups['PERS_shear']), 0.30, 60.0),
    ]

    preds_store = {}
    abl_res = {}
    gain_top = {}
    base_va = base_te = None

    for name, cols, cs, rl in abl_specs:
        assert_no_banned(cols)
        t1 = time.time()
        X_tr = df.loc[tr_m, cols].to_numpy(np.float32)
        X_va = df.loc[va_m, cols].to_numpy(np.float32)
        X_te = df.loc[te_m, cols].to_numpy(np.float32)
        p_va, p_te, gains = train_lgb_reg(X_tr, y_tr, X_va, y_va, X_te, cols, colsample=cs, reg_lambda=rl)
        mv = metrics_basic(y_va, p_va)
        mt = metrics_basic(y_te, p_te)
        preds_store[f'abl_{name}_val'] = p_va.astype(np.float32)
        preds_store[f'abl_{name}_test'] = p_te.astype(np.float32)
        tot_g = float(gains.sum()) + 1e-12
        new_pref = ('hp5_', 'fd4t_', 'fd5t_', 'p5k_', 'p5m_', 'p5j_', 'p5s_', 'fd_')
        new_share = sum(float(gains[i]) for i, c in enumerate(cols) if c.startswith(new_pref)) / tot_g
        top_new = sorted([(c, float(gains[i]) / tot_g) for i, c in enumerate(cols) if c.startswith(new_pref)], key=lambda x: -x[1])[:8]
        gain_top[name] = {'new_gain_share': new_share, 'top_new': top_new}

        if name == 'P3_base':
            base_va, base_te = p_va, p_te
            boot_te = None; dval_pr = 0.0; dval_roc = 0.0
        else:
            boot_te = paired_day_boot_auc(days_te, y_te, base_te, p_te, B=1000, seed=42)
            dval_pr = mv['pr_auc'] - abl_res['P3_base']['val']['pr_auc']
            dval_roc = mv['roc_auc'] - abl_res['P3_base']['val']['roc_auc']

        abl_res[name] = {
            'n_feats': len(cols), 'colsample': cs, 'reg_lambda': rl,
            'val': mv, 'test': mt, 'dval_pr': float(dval_pr), 'dval_roc': float(dval_roc),
            'boot_test_vs_base': boot_te, 'new_gain_share': new_share,
        }
        ci = f"dPR={boot_te['d_pr_mean']:+.4f} [{boot_te['d_pr_lo95']:+.4f},{boot_te['d_pr_hi95']:+.4f}] P={boot_te['p_pr_gt0']:.3f} | dROC={boot_te['d_roc_mean']:+.4f} P={boot_te['p_roc_gt0']:.3f}" if boot_te else "BASELINE"
        print(f"  {name:27s} ({len(cols):3d}f,{time.time()-t1:4.1f}s) | VAL PR={mv['pr_auc']:.4f}({dval_pr:+.4f}) ROC={mv['roc_auc']:.4f} | TEST PR={mt['pr_auc']:.4f} ROC={mt['roc_auc']:.4f} | {ci} | newGain={new_share*100:4.1f}%", flush=True)

    # STRICT 2023-Val Selection: pick individual feature blocks with dVAL_PR > 0!
    cand_groups = {
        '+HRRR_P5_raw': groups['HRRR_P5_profiles'],
        '+True_HRRR_DCAPE_MidLevel': groups['HRRR_P5_profiles'] + groups['FD4_true'],
        '+PERS_kdp': groups['PERS_kdp'],
        '+PERS_mid_cpl': groups['PERS_mid_cpl'],
        '+PERS_joint': groups['PERS_joint'],
        '+PERS_shear': groups['PERS_shear'],
    }
    # Check FD1, FD2, FD3 from P4 on val too? Reuse P4's finding (+FD1, +FD2 passed val!)
    pos_keys = [k for k in ['+PERS_kdp', '+PERS_mid_cpl', '+PERS_joint', '+PERS_shear'] if abl_res[k]['dval_pr'] > 0.0]
    if abl_res['+True_HRRR_DCAPE_MidLevel']['dval_pr'] > 0.0:
        pos_keys.append('+True_HRRR_DCAPE_MidLevel')
    elif abl_res['+HRRR_P5_raw']['dval_pr'] > 0.0:
        pos_keys.append('+HRRR_P5_raw')

    val_sel_cols = list(base)
    for k in pos_keys:
        val_sel_cols = uniq(val_sel_cols + cand_groups[k])
    # Also test adding P4's val-passed FD1+FD2
    val_sel_with_fd12 = uniq(val_sel_cols + groups['FD1_p4'] + groups['FD2_p4'])
    # Evaluate +P5_VAL_SELECTED and pick best single-model feature set strictly on 2023 VAL PR-AUC!
    print(f"\n2023-Val positive single groups: {pos_keys} ({len(val_sel_cols)} feats; +FD1+2 = {len(val_sel_with_fd12)} feats)", flush=True)

    for nm_sel, cols_sel in [('+P5_VAL_SELECTED', val_sel_cols), ('+P5_VAL_SEL_FD12', val_sel_with_fd12)]:
        if len(cols_sel) == len(base):
            continue
        t1 = time.time()
        p_va, p_te, gains = train_lgb_reg(
            df.loc[tr_m, cols_sel].to_numpy(np.float32), y_tr,
            df.loc[va_m, cols_sel].to_numpy(np.float32), y_va,
            df.loc[te_m, cols_sel].to_numpy(np.float32), cols_sel, colsample=0.35, reg_lambda=50.0
        )
        mv, mt = metrics_basic(y_va, p_va), metrics_basic(y_te, p_te)
        boot_te = paired_day_boot_auc(days_te, y_te, base_te, p_te, B=1000, seed=42)
        dval_pr = mv['pr_auc'] - abl_res['P3_base']['val']['pr_auc']
        dval_roc = mv['roc_auc'] - abl_res['P3_base']['val']['roc_auc']
        abl_res[nm_sel] = {'n_feats': len(cols_sel), 'colsample': 0.35, 'reg_lambda': 50.0,
                           'val': mv, 'test': mt, 'dval_pr': float(dval_pr), 'dval_roc': float(dval_roc),
                           'boot_test_vs_base': boot_te, 'new_gain_share': float(sum(gains[i] for i, c in enumerate(cols_sel) if c not in base) / (gains.sum() + 1e-12))}
        preds_store[f'abl_{nm_sel}_val'] = p_va.astype(np.float32)
        preds_store[f'abl_{nm_sel}_test'] = p_te.astype(np.float32)
        print(f"  {nm_sel:27s} ({len(cols_sel):3d}f,{time.time()-t1:4.1f}s) | VAL PR={mv['pr_auc']:.4f}({dval_pr:+.4f}) ROC={mv['roc_auc']:.4f} | TEST PR={mt['pr_auc']:.4f} ROC={mt['roc_auc']:.4f} | dPR={boot_te['d_pr_mean']:+.4f} [{boot_te['d_pr_lo95']:+.4f},{boot_te['d_pr_hi95']:+.4f}] P={boot_te['p_pr_gt0']:.3f}", flush=True)

    # Also test feature-pruned top-300 strictly from 2021-22/2023 full model gain? No, avoid val-leakage in gain ranking!
    # Pick winner feature set STRICTLY by 2023 val PR-AUC among all tested clean configs
    feat_map = {name: cols for name, cols, _, _ in abl_specs}
    feat_map['+P5_VAL_SELECTED'] = val_sel_cols
    feat_map['+P5_VAL_SEL_FD12'] = val_sel_with_fd12
    # Select strictly on 2023 val PR-AUC!
    winner_name = max([k for k in abl_res if k != 'P3_base'], key=lambda k: abl_res[k]['val']['pr_auc'])
    ens_cols = feat_map[winner_name]
    print(f"\n>>> STRICT 2023-VAL WINNER FEATURE SET FOR ENSEMBLE: {winner_name} ({len(ens_cols)} feats, VAL PR={abl_res[winner_name]['val']['pr_auc']:.4f})", flush=True)

    # --- PART B: Also keep a clean regularized full-physics set if different for diversity ---
    # Train FULL 7-Model Multi-Family Ensemble on ens_cols for y_any30, y_pre30, y_pre45!
    # Shared imputed + quantile-transformed matrices for ET / LogReg / MLP (fit STRICTLY on train!)
    print("\n=== PART B: Multi-Family Ensemble Training (LightGBM x2 + XGB + CatBoost + ET + LogReg + MLP) ===", flush=True)
    Xtr_raw = df.loc[tr_m, ens_cols].to_numpy(np.float32)
    Xva_raw = df.loc[va_m, ens_cols].to_numpy(np.float32)
    Xte_raw = df.loc[te_m, ens_cols].to_numpy(np.float32)

    t_prep = time.time()
    imp = SimpleImputer(strategy='median')
    Xtr_i = imp.fit_transform(Xtr_raw).astype(np.float32)
    Xva_i = imp.transform(Xva_raw).astype(np.float32)
    Xte_i = imp.transform(Xte_raw).astype(np.float32)

    qt = QuantileTransformer(n_quantiles=500, output_distribution='normal', subsample=60000, random_state=42)
    Xtr_q = np.clip(qt.fit_transform(Xtr_i), -5.0, 5.0).astype(np.float32)
    Xva_q = np.clip(qt.transform(Xva_i), -5.0, 5.0).astype(np.float32)
    Xte_q = np.clip(qt.transform(Xte_i), -5.0, 5.0).astype(np.float32)
    print(f"Preprocessed imputed+QT matrices ({ens_cols and len(ens_cols)}f) in {time.time()-t_prep:.1f}s", flush=True)

    ens_details = {}
    # Load P3 ensemble predictions for direct paired comparison
    p3_npz = np.load(P3_CACHE / 'preds_p3.npz')

    # Full physics+persistence feature set for extra diversity branch (only if different from ens_cols)
    alt_cols = uniq(base + groups['FD123_p4'] + groups['HRRR_P5_profiles'] + groups['FD4_true'] +
                    groups['PERS_kdp'] + groups['PERS_mid_cpl'] + groups['PERS_joint'] + groups['PERS_shear'])
    use_alt = (set(alt_cols) != set(ens_cols))
    if use_alt:
        Xtr_a = df.loc[tr_m, alt_cols].to_numpy(np.float32)
        Xva_a = df.loc[va_m, alt_cols].to_numpy(np.float32)
        Xte_a = df.loc[te_m, alt_cols].to_numpy(np.float32)

    for target in ['y_any30', 'y_pre30', 'y_pre45']:
        t_tgt = time.time()
        print(f"\n--- Target: {target} ---", flush=True)
        yt_all = df[target].to_numpy(np.int32)
        yt_tr, yt_va, yt_te = yt_all[tr_m], yt_all[va_m], yt_all[te_m]

        m_va = {}; m_te = {}
        # 1. LGB extra_trees regularized (winner set)
        t1 = time.time()
        m_va['lgb_et'], m_te['lgb_et'], _ = train_lgb_reg(Xtr_raw, yt_tr, Xva_raw, yt_va, Xte_raw, ens_cols,
                                                          seeds=SEEDS_LGB, colsample=0.35, reg_lambda=50.0, extra_trees=True)
        print(f"  lgb_et      ({time.time()-t1:4.1f}s) | VAL PR={average_precision_score(yt_va, m_va['lgb_et']):.4f} ROC={roc_auc_score(yt_va, m_va['lgb_et']):.4f} | TEST PR={average_precision_score(yt_te, m_te['lgb_et']):.4f} ROC={roc_auc_score(yt_te, m_te['lgb_et']):.4f}", flush=True)

        # 2. LGB standard shallow leaf-wise (higher interaction power)
        t1 = time.time()
        m_va['lgb_std'], m_te['lgb_std'], _ = train_lgb_reg(Xtr_raw, yt_tr, Xva_raw, yt_va, Xte_raw, ens_cols,
                                                            seeds=(42, 101, 202), colsample=0.30, reg_lambda=60.0,
                                                            reg_alpha=15.0, extra_trees=False, num_leaves=23, max_depth=5, min_child=250, lr=0.025)
        print(f"  lgb_std     ({time.time()-t1:4.1f}s) | VAL PR={average_precision_score(yt_va, m_va['lgb_std']):.4f} ROC={roc_auc_score(yt_va, m_va['lgb_std']):.4f} | TEST PR={average_precision_score(yt_te, m_te['lgb_std']):.4f} ROC={roc_auc_score(yt_te, m_te['lgb_std']):.4f}", flush=True)

        # 3. XGBoost Hist (depth-wise regularized)
        t1 = time.time()
        m_va['xgb_hist'], m_te['xgb_hist'] = train_xgb_hist(Xtr_raw, yt_tr, Xva_raw, yt_va, Xte_raw, seeds=(42, 101, 202), colsample=0.30, reg_lambda=60.0)
        print(f"  xgb_hist    ({time.time()-t1:4.1f}s) | VAL PR={average_precision_score(yt_va, m_va['xgb_hist']):.4f} ROC={roc_auc_score(yt_va, m_va['xgb_hist']):.4f} | TEST PR={average_precision_score(yt_te, m_te['xgb_hist']):.4f} ROC={roc_auc_score(yt_te, m_te['xgb_hist']):.4f}", flush=True)

        # 4. CatBoost Oblivious Trees
        t1 = time.time()
        m_va['catboost'], m_te['catboost'] = train_catboost(Xtr_raw, yt_tr, Xva_raw, yt_va, Xte_raw, seeds=(42, 101), depth=6, l2=25.0)
        print(f"  catboost    ({time.time()-t1:4.1f}s) | VAL PR={average_precision_score(yt_va, m_va['catboost']):.4f} ROC={roc_auc_score(yt_va, m_va['catboost']):.4f} | TEST PR={average_precision_score(yt_te, m_te['catboost']):.4f} ROC={roc_auc_score(yt_te, m_te['catboost']):.4f}", flush=True)

        # 5. ExtraTrees (pure bagging)
        t1 = time.time()
        m_va['extra_trees'], m_te['extra_trees'] = train_et(Xtr_i, yt_tr, Xva_i, Xte_i, seeds=(42, 101))
        print(f"  extra_trees ({time.time()-t1:4.1f}s) | VAL PR={average_precision_score(yt_va, m_va['extra_trees']):.4f} ROC={roc_auc_score(yt_va, m_va['extra_trees']):.4f} | TEST PR={average_precision_score(yt_te, m_te['extra_trees']):.4f} ROC={roc_auc_score(yt_te, m_te['extra_trees']):.4f}", flush=True)

        # 6. LogisticRegression (QT)
        t1 = time.time()
        m_va['logreg_qt'], m_te['logreg_qt'] = train_logreg(Xtr_q, yt_tr, Xva_q, Xte_q)
        print(f"  logreg_qt   ({time.time()-t1:4.1f}s) | VAL PR={average_precision_score(yt_va, m_va['logreg_qt']):.4f} ROC={roc_auc_score(yt_va, m_va['logreg_qt']):.4f} | TEST PR={average_precision_score(yt_te, m_te['logreg_qt']):.4f} ROC={roc_auc_score(yt_te, m_te['logreg_qt']):.4f}", flush=True)

        # 7. MLP (QT)
        t1 = time.time()
        m_va['mlp_qt'], m_te['mlp_qt'] = train_mlp(Xtr_q, yt_tr, Xva_q, Xte_q, seeds=(42, 101))
        print(f"  mlp_qt      ({time.time()-t1:4.1f}s) | VAL PR={average_precision_score(yt_va, m_va['mlp_qt']):.4f} ROC={roc_auc_score(yt_va, m_va['mlp_qt']):.4f} | TEST PR={average_precision_score(yt_te, m_te['mlp_qt']):.4f} ROC={roc_auc_score(yt_te, m_te['mlp_qt']):.4f}", flush=True)

        # 8. Optional LGB on full physics+persistence set if different from ens_cols (adds FD123 + HRRR + PERS diversity!)
        if use_alt:
            t1 = time.time()
            m_va['lgb_full'], m_te['lgb_full'], _ = train_lgb_reg(Xtr_a, yt_tr, Xva_a, yt_va, Xte_a, alt_cols,
                                                                  seeds=(42, 101, 202), colsample=0.28, reg_lambda=65.0, extra_trees=True)
            print(f"  lgb_full    ({time.time()-t1:4.1f}s) | VAL PR={average_precision_score(yt_va, m_va['lgb_full']):.4f} ROC={roc_auc_score(yt_va, m_va['lgb_full']):.4f} | TEST PR={average_precision_score(yt_te, m_te['lgb_full']):.4f} ROC={roc_auc_score(yt_te, m_te['lgb_full']):.4f}", flush=True)

        # Save all individual model preds
        for mk in m_va:
            preds_store[f'p5_{target}_{mk}_val'] = m_va[mk].astype(np.float32)
            preds_store[f'p5_{target}_{mk}_test'] = m_te[mk].astype(np.float32)

        # Fit logit-space blend weights strictly on 2023 val
        weights = fit_logit_blend_val(m_va, yt_va, l2_to_uniform=0.03)
        raw_va = apply_logit_blend(m_va, weights)
        raw_te = apply_logit_blend(m_te, weights)

        # Also compare GBDT-only equal blend vs full optimized blend on val
        gbdt_keys = [k for k in ['lgb_et', 'lgb_std', 'xgb_hist', 'catboost', 'lgb_full'] if k in m_va]
        gbdt_w = {k: 1.0 / len(gbdt_keys) for k in gbdt_keys}
        gbdt_va = apply_logit_blend(m_va, gbdt_w)
        gbdt_te = apply_logit_blend(m_te, gbdt_w)

        # Benchmark smooth vs isotonic calibration via LODO-val CV!
        cal_bench, best_cal_name = benchmark_calibrators_lodo(days_va, yt_va, raw_va, yt_te, raw_te)
        # Fit best calibrator on full 2023 val
        if best_cal_name == 'isotonic':
            cal_obj = ('isotonic', IsotonicRegression(out_of_bounds='clip').fit(raw_va, yt_va))
        elif best_cal_name == 'platt':
            cal_obj = fit_platt_logit(raw_va, yt_va)
        elif best_cal_name == 'temp':
            cal_obj = fit_temp_scale(raw_va, yt_va)
        elif best_cal_name == 'beta':
            cal_obj = fit_beta_cal(raw_va, yt_va)
        else:
            cal_obj = ('raw', None)

        cal_va = apply_cal(cal_obj, raw_va)
        cal_te = apply_cal(cal_obj, raw_te)

        # Also store Platt-calibrated regardless (strictly monotone!) for SVS comparison
        platt_obj = fit_platt_logit(raw_va, yt_va)
        platt_va = apply_cal(platt_obj, raw_va)
        platt_te = apply_cal(platt_obj, raw_te)
        iso_obj = ('isotonic', IsotonicRegression(out_of_bounds='clip').fit(raw_va, yt_va))
        iso_va = apply_cal(iso_obj, raw_va)
        iso_te = apply_cal(iso_obj, raw_te)

        preds_store[f'p5_{target}_raw_val'] = raw_va.astype(np.float32)
        preds_store[f'p5_{target}_raw_test'] = raw_te.astype(np.float32)
        preds_store[f'p5_{target}_cal_val'] = cal_va.astype(np.float32)
        preds_store[f'p5_{target}_cal_test'] = cal_te.astype(np.float32)
        preds_store[f'p5_{target}_platt_val'] = platt_va.astype(np.float32)
        preds_store[f'p5_{target}_platt_test'] = platt_te.astype(np.float32)
        preds_store[f'p5_{target}_iso_val'] = iso_va.astype(np.float32)
        preds_store[f'p5_{target}_iso_test'] = iso_te.astype(np.float32)
        preds_store[f'p5_{target}_gbdt_val'] = gbdt_va.astype(np.float32)
        preds_store[f'p5_{target}_gbdt_test'] = gbdt_te.astype(np.float32)

        # Compare P5 raw vs P3 ensemble (from preds_p3.npz)
        p3_key_t = f'ens_{target}_cal_test' if f'ens_{target}_cal_test' in p3_npz.files else (f's4_{target}_test' if f's4_{target}_test' in p3_npz.files else None)
        p3_comp = None
        if p3_key_t is None:
            # Find matching key
            cand = [k for k in p3_npz.files if target in k and 'test' in k]
            p3_key_t = cand[0] if cand else None
        if p3_key_t and len(p3_npz[p3_key_t]) == len(yt_te):
            p3_comp = {
                'p3_key': p3_key_t,
                'p3_test': metrics_basic(yt_te, p3_npz[p3_key_t]),
                'boot_p5_raw_vs_p3': paired_day_boot_auc(days_te, yt_te, p3_npz[p3_key_t], raw_te, B=1000, seed=42),
            }

        ens_details[target] = {
            'indiv': {mk: {'val': metrics_basic(yt_va, m_va[mk]), 'test': metrics_basic(yt_te, m_te[mk])} for mk in m_va},
            'weights': weights,
            'raw_val': metrics_basic(yt_va, raw_va),
            'raw_test': metrics_basic(yt_te, raw_te),
            'gbdt_eq_val': metrics_basic(yt_va, gbdt_va),
            'gbdt_eq_test': metrics_basic(yt_te, gbdt_te),
            'calibration_bench': cal_bench,
            'selected_cal': best_cal_name,
            'cal_val': metrics_basic(yt_va, cal_va),
            'cal_test': metrics_basic(yt_te, cal_te),
            'p3_comparison': p3_comp,
            'runtime_s': float(time.time() - t_tgt),
        }
        print(f"  >> ENSEMBLE ({target}): weights={ {k:round(v,3) for k,v in weights.items() if v>0.01} }", flush=True)
        print(f"     RAW   | VAL PR={ens_details[target]['raw_val']['pr_auc']:.4f} ROC={ens_details[target]['raw_val']['roc_auc']:.4f} | TEST PR={ens_details[target]['raw_test']['pr_auc']:.4f} ROC={ens_details[target]['raw_test']['roc_auc']:.4f}", flush=True)
        print(f"     CAL({best_cal_name:8s}) | LODO LL={cal_bench[best_cal_name]['lodo_val']['log_loss']:.5f} PR={cal_bench[best_cal_name]['lodo_val']['pr_auc']:.4f} | TEST PR={cal_bench[best_cal_name]['test']['pr_auc']:.4f} LL={cal_bench[best_cal_name]['test']['log_loss']:.5f} (vs iso TEST PR={cal_bench['isotonic']['test']['pr_auc']:.4f})", flush=True)
        if p3_comp:
            bp = p3_comp['boot_p5_raw_vs_p3']
            print(f"     vs P3({p3_key_t}): P3 PR={p3_comp['p3_test']['pr_auc']:.4f} | dPR={bp['d_pr_mean']:+.4f} [{bp['d_pr_lo95']:+.4f},{bp['d_pr_hi95']:+.4f}] P={bp['p_pr_gt0']:.3f} | dROC={bp['d_roc_mean']:+.4f} P={bp['p_roc_gt0']:.3f}", flush=True)

    np.savez_compressed(P5_CACHE / 'preds_p5.npz', **preds_store)
    metrics_out = {
        'ablation_y_any30': abl_res,
        'gain_top': gain_top,
        'val_selected_pos_keys': pos_keys,
        'ensemble_winner_set_name': winner_name,
        'ensemble_n_feats': len(ens_cols),
        'ensemble_details': ens_details,
        'p3_npz_keys': list(p3_npz.files),
        'runtime_s': float(time.time() - t0),
    }
    with open(P5_CACHE / 'step3_metrics.json', 'w') as f:
        json.dump(metrics_out, f, indent=2)
    print(f"\nSaved preds_p5.npz & step3_metrics.json in {time.time()-t0:.1f}s", flush=True)


if __name__ == '__main__':
    main()
