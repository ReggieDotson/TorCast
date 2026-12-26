"""
TorCast v2 Phase 5 — Step 3B: True Multi-Family Diverse Ensemble & Smooth Calibration Benchmark
  - Trains strictly on 2021-2022, early-stops / blends / calibrates strictly on 2023 val.
  - Evaluates ONCE on locked 2024-2025 blind test.
  - 10 diverse learners spanning 6 model paradigms & 4 complementary physics views:
      1. lgb_et      (LightGBM extra_trees, +P5_VAL_SELECTED 643f)
      2. lgb_std     (LightGBM leaf-wise shallow, +P5_VAL_SELECTED 643f)
      3. xgb_hist    (XGBoost depth-wise hist, +P5_VAL_SELECTED 643f)
      4. catboost    (CatBoost oblivious symmetric trees, +P5_VAL_SELECTED 643f)
      5. extra_trees (sklearn ExtraTrees bagging, +P5_VAL_SELECTED 643f)
      6. logreg_qt   (QuantileTransformer + L2 LogisticRegression, +P5_VAL_SELECTED 643f)
      7. mlp_qt      (QuantileTransformer + regularized 2-layer MLP, +P5_VAL_SELECTED 643f)
      8. lgb_lean    (LightGBM extra_trees, leanest top-val view: P3_base + PERS_kdp + FD12_p4 527f)
      9. xgb_fd4t    (XGBoost hist, True-FD4 DCAPE + PERS_joint triad view 507f)
     10. cb_fd_inv   (CatBoost oblivious, ALL5 low-PSI fluid dynamics + HRRR inv grad view 517f)
  - Smooth monotone calibration benchmark via Leave-One-Day-Out CV on 2023 val:
      raw vs isotonic vs Platt-logit vs temperature-scaling vs monotone Beta calibration!
Saves cache/preds_p5.npz and cache/step3b_ensemble.json.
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
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import QuantileTransformer
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, log_loss

sys.path.insert(0, '/workspace/tornado-research/torcast_v2_phase3/scripts')
from step3_train_ablation_ensemble import assert_no_banned, SEEDS_LGB
sys.path.insert(0, '/workspace/tornado-research/torcast_v2_phase5/scripts')
from step3a_ablation_p5 import paired_day_boot_fast

P3_CACHE = Path('/workspace/tornado-research/torcast_v2_phase3/cache')
P5_CACHE = Path('/workspace/tornado-research/torcast_v2_phase5/cache')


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


def fit_platt(p, y):
    z = logit(np.clip(p, 1e-5, 1 - 1e-5)).reshape(-1, 1)
    lr = LogisticRegression(C=10.0, solver='lbfgs').fit(z, y)
    return ('platt', lr)

def fit_temp(p, y):
    z = logit(np.clip(p, 1e-5, 1 - 1e-5))
    def obj(th):
        a, b = th
        return log_loss(y, np.clip(expit(np.exp(a) * z + b), 1e-6, 1 - 1e-6))
    r = minimize(obj, [0.0, 0.0], method='BFGS')
    return ('temp', r.x)

def fit_beta(p, y):
    pc = np.clip(p, 1e-5, 1 - 1e-5)
    lp0, lp1 = np.log(pc), -np.log(1.0 - pc)
    def obj(th):
        a, b, c = th
        return log_loss(y, np.clip(expit(a * lp0 + b * lp1 + c), 1e-6, 1 - 1e-6)) + 1e-4 * (a**2 + b**2)
    r = minimize(obj, [1.0, 1.0, 0.0], method='L-BFGS-B', bounds=[(0.05, 5.0), (0.05, 5.0), (-5.0, 5.0)])
    return ('beta', r.x)

def fit_cal(kind, p, y):
    if kind == 'raw': return ('raw', None)
    if kind == 'isotonic': return ('isotonic', IsotonicRegression(out_of_bounds='clip').fit(p, y))
    if kind == 'platt': return fit_platt(p, y)
    if kind == 'temp': return fit_temp(p, y)
    if kind == 'beta': return fit_beta(p, y)
    raise ValueError(kind)

def apply_cal(cal, p):
    kind, obj = cal
    pc = np.clip(p, 1e-5, 1 - 1e-5)
    if kind == 'raw': return pc
    if kind == 'isotonic': return np.clip(obj.transform(pc), 1e-6, 1 - 1e-6)
    if kind == 'platt': return np.clip(obj.predict_proba(logit(pc).reshape(-1, 1))[:, 1], 1e-6, 1 - 1e-6)
    if kind == 'temp':
        a, b = obj
        return np.clip(expit(np.exp(a) * logit(pc) + b), 1e-6, 1 - 1e-6)
    if kind == 'beta':
        a, b, c = obj
        return np.clip(expit(a * np.log(pc) - b * np.log(1.0 - pc) + c), 1e-6, 1 - 1e-6)
    raise ValueError(kind)

def bench_cals_lodo(days_va, y_va, p_va, y_te, p_te):
    udays = np.unique(days_va)
    res = {}
    for kind in ('raw', 'isotonic', 'platt', 'temp', 'beta'):
        oof = np.zeros_like(p_va, dtype=np.float64)
        for d in udays:
            m = (days_va != d)
            oof[~m] = apply_cal(fit_cal(kind, p_va[m], y_va[m]), p_va[~m])
        cfull = fit_cal(kind, p_va, y_va)
        pte_c = apply_cal(cfull, p_te)
        res[kind] = {'lodo_val': metrics_basic(y_va, oof), 'test': metrics_basic(y_te, pte_c)}
    best = min(['platt', 'temp', 'beta', 'isotonic'],
               key=lambda k: (res[k]['lodo_val']['log_loss'], -res[k]['lodo_val']['pr_auc']))
    return res, best


def train_lgb(X_tr, y_tr, X_va, y_va, X_te, cols, seeds, colsample=0.35, reg_lambda=50.0,
              reg_alpha=10.0, extra_trees=True, num_leaves=31, max_depth=6, min_child=180, lr=0.03):
    params = dict(objective='binary', metric='average_precision', learning_rate=lr,
                  num_leaves=num_leaves, max_depth=max_depth, min_child_samples=min_child,
                  extra_trees=extra_trees, subsample=0.75, subsample_freq=1,
                  colsample_bytree=colsample, reg_alpha=reg_alpha, reg_lambda=reg_lambda,
                  n_jobs=8, verbose=-1)
    pv = np.zeros(len(X_va)); pe = np.zeros(len(X_te))
    for sd in seeds:
        dtr = lgb.Dataset(X_tr, label=y_tr, feature_name=cols)
        dva = lgb.Dataset(X_va, label=y_va, reference=dtr, feature_name=cols)
        bst = lgb.train(dict(params, random_state=sd), dtr, num_boost_round=1800,
                        valid_sets=[dva], callbacks=[lgb.early_stopping(80, verbose=False)])
        pv += bst.predict(X_va, num_iteration=bst.best_iteration) / len(seeds)
        pe += bst.predict(X_te, num_iteration=bst.best_iteration) / len(seeds)
    return pv, pe

def train_xgb(X_tr, y_tr, X_va, y_va, X_te, seeds=(42, 101, 202), colsample=0.30, reg_lambda=60.0):
    pv = np.zeros(len(X_va)); pe = np.zeros(len(X_te))
    for sd in seeds:
        clf = xgb.XGBClassifier(n_estimators=1600, learning_rate=0.025, max_depth=5, min_child_weight=80,
                                subsample=0.75, colsample_bytree=colsample, reg_alpha=10.0, reg_lambda=reg_lambda,
                                tree_method='hist', eval_metric='aucpr', early_stopping_rounds=80,
                                n_jobs=8, random_state=sd)
        clf.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        pv += clf.predict_proba(X_va)[:, 1] / len(seeds)
        pe += clf.predict_proba(X_te)[:, 1] / len(seeds)
    return pv, pe

def train_cb(X_tr, y_tr, X_va, y_va, X_te, seeds=(42, 101), depth=6, l2=25.0):
    pv = np.zeros(len(X_va)); pe = np.zeros(len(X_te))
    for sd in seeds:
        clf = CatBoostClassifier(iterations=1800, learning_rate=0.03, depth=depth, l2_leaf_reg=l2,
                                 random_strength=1.5, subsample=0.75, bootstrap_type='Bernoulli',
                                 rsm=0.30, eval_metric='PRAUC', early_stopping_rounds=100,
                                 thread_count=8, random_seed=sd, verbose=0)
        clf.fit(X_tr, y_tr, eval_set=(X_va, y_va), verbose=False)
        pv += clf.predict_proba(X_va)[:, 1] / len(seeds)
        pe += clf.predict_proba(X_te)[:, 1] / len(seeds)
    return pv, pe

def fit_logit_blend_val(pv_dict, y_va, l2_unif=0.04):
    names = list(pv_dict.keys())
    M = len(names)
    Z = np.column_stack([logit(np.clip(pv_dict[n], 1e-5, 1 - 1e-5)) for n in names])
    w0 = np.full(M, 1.0 / M)
    def obj(w):
        w = np.maximum(w, 0.0); ws = w.sum()
        if ws <= 0: return 1e9
        w = w / ws
        return log_loss(y_va, np.clip(expit(Z @ w), 1e-6, 1 - 1e-6)) + l2_unif * np.sum((w - w0) ** 2)
    r = minimize(obj, w0, method='SLSQP', bounds=[(0.0, 0.45)] * M,
                 constraints=[{'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}])
    w = np.maximum(r.x, 0.0); w /= w.sum()
    return dict(zip(names, [float(x) for x in w]))

def apply_logit_blend(p_dict, w):
    z = np.zeros(len(next(iter(p_dict.values()))), dtype=np.float64)
    for k, wt in w.items():
        if wt > 0:
            z += wt * logit(np.clip(p_dict[k], 1e-5, 1 - 1e-5))
    return expit(z)


def main():
    t0 = time.time()
    print("=== Phase 5 Step 3B: True 10-Model Multi-Family Ensemble & Smooth Calibration ===", flush=True)
    df = pd.read_parquet(P5_CACHE / 'fused_storms_p5.parquet')
    groups = json.load(open(P5_CACHE / 'p5_feature_groups.json'))
    s3a = json.load(open(P5_CACHE / 'step3a_ablation.json'))

    def uniq(seq):
        s=set(); o=[]
        for x in seq:
            if x not in s: s.add(x); o.append(x)
        return o

    base = groups['P3_base']
    cols_sel = s3a['p5_val_selected_cols'] # 643f: P3_base + PERS_kdp + PERS_mid_cpl + PERS_joint + FD12_p4
    cols_lean = uniq(base + groups['PERS_kdp'] + groups['FD1_p4'] + groups['FD2_p4'])
    cols_fd4t = uniq(base + s3a['fd4_true_low_psi'] + groups['PERS_joint'])
    cols_fd_inv = uniq(base + groups['FD123_p4'] + s3a['fd4_true_low_psi'] + s3a['hrrr_inv_grad'])
    for nm, cs in [('sel', cols_sel), ('lean', cols_lean), ('fd4t', cols_fd4t), ('fd_inv', cols_fd_inv)]:
        assert_no_banned(cs)
        print(f"  View {nm:7s}: {len(cs)} feats (0 banned)", flush=True)

    tr_m = (df['split'] == 'train').to_numpy()
    va_m = (df['split'] == 'val').to_numpy()
    te_m = (df['split'] == 'test').to_numpy()
    days_va = df.loc[va_m, 'day'].to_numpy()
    days_te = df.loc[te_m, 'day'].to_numpy()

    # Pre-extract feature matrices
    Xtr_s = df.loc[tr_m, cols_sel].to_numpy(np.float32)
    Xva_s = df.loc[va_m, cols_sel].to_numpy(np.float32)
    Xte_s = df.loc[te_m, cols_sel].to_numpy(np.float32)

    Xtr_l = df.loc[tr_m, cols_lean].to_numpy(np.float32)
    Xva_l = df.loc[va_m, cols_lean].to_numpy(np.float32)
    Xte_l = df.loc[te_m, cols_lean].to_numpy(np.float32)

    Xtr_f = df.loc[tr_m, cols_fd4t].to_numpy(np.float32)
    Xva_f = df.loc[va_m, cols_fd4t].to_numpy(np.float32)
    Xte_f = df.loc[te_m, cols_fd4t].to_numpy(np.float32)

    Xtr_i5 = df.loc[tr_m, cols_fd_inv].to_numpy(np.float32)
    Xva_i5 = df.loc[va_m, cols_fd_inv].to_numpy(np.float32)
    Xte_i5 = df.loc[te_m, cols_fd_inv].to_numpy(np.float32)

    t_p = time.time()
    imp = SimpleImputer(strategy='median')
    Xtr_imp = imp.fit_transform(Xtr_s).astype(np.float32)
    Xva_imp = imp.transform(Xva_s).astype(np.float32)
    Xte_imp = imp.transform(Xte_s).astype(np.float32)
    qt = QuantileTransformer(n_quantiles=500, output_distribution='normal', subsample=60000, random_state=42)
    Xtr_q = np.clip(qt.fit_transform(Xtr_imp), -5.0, 5.0).astype(np.float32)
    Xva_q = np.clip(qt.transform(Xva_imp), -5.0, 5.0).astype(np.float32)
    Xte_q = np.clip(qt.transform(Xte_imp), -5.0, 5.0).astype(np.float32)
    print(f"Preprocessed imputed+QT matrices in {time.time()-t_p:.1f}s", flush=True)

    p3_npz = np.load(P3_CACHE / 'preds_p3.npz')
    preds_store = {}
    ens_details = {}

    for target in ['y_any30', 'y_pre30', 'y_pre45']:
        tt = time.time()
        print(f"\n--- Target: {target} ---", flush=True)
        ya = df[target].to_numpy(np.int32)
        ytr, yva, yte = ya[tr_m], ya[va_m], ya[te_m]
        mv, me = {}, {}

        # 1. lgb_et (sel)
        t1 = time.time()
        mv['lgb_et'], me['lgb_et'] = train_lgb(Xtr_s, ytr, Xva_s, yva, Xte_s, cols_sel, SEEDS_LGB, colsample=0.35, reg_lambda=50.0, extra_trees=True)
        print(f"  lgb_et      ({time.time()-t1:4.1f}s) | VAL PR={average_precision_score(yva, mv['lgb_et']):.4f} ROC={roc_auc_score(yva, mv['lgb_et']):.4f} | TEST PR={average_precision_score(yte, me['lgb_et']):.4f} ROC={roc_auc_score(yte, me['lgb_et']):.4f}", flush=True)

        # 2. lgb_std (sel)
        t1 = time.time()
        mv['lgb_std'], me['lgb_std'] = train_lgb(Xtr_s, ytr, Xva_s, yva, Xte_s, cols_sel, (42, 101, 202), colsample=0.28, reg_lambda=65.0, reg_alpha=15.0, extra_trees=False, num_leaves=23, max_depth=5, min_child=250, lr=0.025)
        print(f"  lgb_std     ({time.time()-t1:4.1f}s) | VAL PR={average_precision_score(yva, mv['lgb_std']):.4f} ROC={roc_auc_score(yva, mv['lgb_std']):.4f} | TEST PR={average_precision_score(yte, me['lgb_std']):.4f} ROC={roc_auc_score(yte, me['lgb_std']):.4f}", flush=True)

        # 3. xgb_hist (sel)
        t1 = time.time()
        mv['xgb_hist'], me['xgb_hist'] = train_xgb(Xtr_s, ytr, Xva_s, yva, Xte_s, (42, 101, 202), colsample=0.30, reg_lambda=60.0)
        print(f"  xgb_hist    ({time.time()-t1:4.1f}s) | VAL PR={average_precision_score(yva, mv['xgb_hist']):.4f} ROC={roc_auc_score(yva, mv['xgb_hist']):.4f} | TEST PR={average_precision_score(yte, me['xgb_hist']):.4f} ROC={roc_auc_score(yte, me['xgb_hist']):.4f}", flush=True)

        # 4. catboost (sel)
        t1 = time.time()
        mv['catboost'], me['catboost'] = train_cb(Xtr_s, ytr, Xva_s, yva, Xte_s, (42, 101), depth=6, l2=25.0)
        print(f"  catboost    ({time.time()-t1:4.1f}s) | VAL PR={average_precision_score(yva, mv['catboost']):.4f} ROC={roc_auc_score(yva, mv['catboost']):.4f} | TEST PR={average_precision_score(yte, me['catboost']):.4f} ROC={roc_auc_score(yte, me['catboost']):.4f}", flush=True)

        # 5. extra_trees (sel)
        t1 = time.time()
        etv = np.zeros(len(Xva_imp)); ete = np.zeros(len(Xte_imp))
        for sd in (42, 101):
            c = ExtraTreesClassifier(n_estimators=220, max_depth=13, min_samples_leaf=45, max_features='sqrt', n_jobs=8, random_state=sd).fit(Xtr_imp, ytr)
            etv += c.predict_proba(Xva_imp)[:, 1] / 2; ete += c.predict_proba(Xte_imp)[:, 1] / 2
        mv['extra_trees'], me['extra_trees'] = etv, ete
        print(f"  extra_trees ({time.time()-t1:4.1f}s) | VAL PR={average_precision_score(yva, mv['extra_trees']):.4f} ROC={roc_auc_score(yva, mv['extra_trees']):.4f} | TEST PR={average_precision_score(yte, me['extra_trees']):.4f} ROC={roc_auc_score(yte, me['extra_trees']):.4f}", flush=True)

        # 6. logreg_qt (sel)
        t1 = time.time()
        lr_c = LogisticRegression(C=0.025, max_iter=300, solver='lbfgs').fit(Xtr_q, ytr)
        mv['logreg_qt'], me['logreg_qt'] = lr_c.predict_proba(Xva_q)[:, 1], lr_c.predict_proba(Xte_q)[:, 1]
        print(f"  logreg_qt   ({time.time()-t1:4.1f}s) | VAL PR={average_precision_score(yva, mv['logreg_qt']):.4f} ROC={roc_auc_score(yva, mv['logreg_qt']):.4f} | TEST PR={average_precision_score(yte, me['logreg_qt']):.4f} ROC={roc_auc_score(yte, me['logreg_qt']):.4f}", flush=True)

        # 7. mlp_qt (sel)
        t1 = time.time()
        mpv = np.zeros(len(Xva_q)); mpe = np.zeros(len(Xte_q))
        for sd in (42, 101):
            c = MLPClassifier(hidden_layer_sizes=(128, 48), activation='relu', alpha=2.0, batch_size=512,
                              learning_rate_init=1e-3, max_iter=30, early_stopping=True,
                              validation_fraction=0.12, n_iter_no_change=5, random_state=sd).fit(Xtr_q, ytr)
            mpv += c.predict_proba(Xva_q)[:, 1] / 2; mpe += c.predict_proba(Xte_q)[:, 1] / 2
        mv['mlp_qt'], me['mlp_qt'] = mpv, mpe
        print(f"  mlp_qt      ({time.time()-t1:4.1f}s) | VAL PR={average_precision_score(yva, mv['mlp_qt']):.4f} ROC={roc_auc_score(yva, mv['mlp_qt']):.4f} | TEST PR={average_precision_score(yte, me['mlp_qt']):.4f} ROC={roc_auc_score(yte, me['mlp_qt']):.4f}", flush=True)

        # 8. lgb_lean (P3_base + PERS_kdp + FD12_p4, 527f)
        t1 = time.time()
        mv['lgb_lean'], me['lgb_lean'] = train_lgb(Xtr_l, ytr, Xva_l, yva, Xte_l, cols_lean, SEEDS_LGB, colsample=0.40, reg_lambda=40.0, extra_trees=True)
        print(f"  lgb_lean    ({time.time()-t1:4.1f}s) | VAL PR={average_precision_score(yva, mv['lgb_lean']):.4f} ROC={roc_auc_score(yva, mv['lgb_lean']):.4f} | TEST PR={average_precision_score(yte, me['lgb_lean']):.4f} ROC={roc_auc_score(yte, me['lgb_lean']):.4f}", flush=True)

        # 9. xgb_fd4t (P3_base + True_FD4_lowPSI + PERS_joint, 507f)
        t1 = time.time()
        mv['xgb_fd4t'], me['xgb_fd4t'] = train_xgb(Xtr_f, ytr, Xva_f, yva, Xte_f, (42, 101, 202), colsample=0.35, reg_lambda=55.0)
        print(f"  xgb_fd4t    ({time.time()-t1:4.1f}s) | VAL PR={average_precision_score(yva, mv['xgb_fd4t']):.4f} ROC={roc_auc_score(yva, mv['xgb_fd4t']):.4f} | TEST PR={average_precision_score(yte, me['xgb_fd4t']):.4f} ROC={roc_auc_score(yte, me['xgb_fd4t']):.4f}", flush=True)

        # 10. cb_fd_inv (CatBoost oblivious on ALL5 low-PSI FD + HRRR inv grad, 517f)
        t1 = time.time()
        mv['cb_fd_inv'], me['cb_fd_inv'] = train_cb(Xtr_i5, ytr, Xva_i5, yva, Xte_i5, (42, 101), depth=6, l2=25.0)
        print(f"  cb_fd_inv   ({time.time()-t1:4.1f}s) | VAL PR={average_precision_score(yva, mv['cb_fd_inv']):.4f} ROC={roc_auc_score(yva, mv['cb_fd_inv']):.4f} | TEST PR={average_precision_score(yte, me['cb_fd_inv']):.4f} ROC={roc_auc_score(yte, me['cb_fd_inv']):.4f}", flush=True)

        for mk in mv:
            preds_store[f'p5_{target}_{mk}_val'] = mv[mk].astype(np.float32)
            preds_store[f'p5_{target}_{mk}_test'] = me[mk].astype(np.float32)

        # Simplex blend on 2023 val (logit space)
        w_opt = fit_logit_blend_val(mv, yva, l2_unif=0.05)
        raw_va = apply_logit_blend(mv, w_opt)
        raw_te = apply_logit_blend(me, w_opt)

        # Equal GBDT blend (for comparison)
        gk = ['lgb_et', 'lgb_std', 'xgb_hist', 'catboost', 'lgb_lean', 'xgb_fd4t', 'cb_fd_inv']
        gw = {k: 1.0 / len(gk) for k in gk}
        gbdt_va = apply_logit_blend(mv, gw)
        gbdt_te = apply_logit_blend(me, gw)

        # Smooth vs isotonic calibration benchmark via LODO-val CV!
        cal_bench, best_cal = bench_cals_lodo(days_va, yva, raw_va, yte, raw_te)
        cal_va = apply_cal(fit_cal(best_cal, raw_va, yva), raw_va)
        cal_te = apply_cal(fit_cal(best_cal, raw_va, yva), raw_te)
        platt_va = apply_cal(fit_cal('platt', raw_va, yva), raw_va)
        platt_te = apply_cal(fit_cal('platt', raw_va, yva), raw_te)
        iso_va = apply_cal(fit_cal('isotonic', raw_va, yva), raw_va)
        iso_te = apply_cal(fit_cal('isotonic', raw_va, yva), raw_te)

        # Also Platt-calibrated equal GBDT blend
        gbdt_pl_va = apply_cal(fit_cal('platt', gbdt_va, yva), gbdt_va)
        gbdt_pl_te = apply_cal(fit_cal('platt', gbdt_va, yva), gbdt_te)

        preds_store[f'p5_{target}_raw_val'] = raw_va.astype(np.float32)
        preds_store[f'p5_{target}_raw_test'] = raw_te.astype(np.float32)
        preds_store[f'p5_{target}_cal_val'] = cal_va.astype(np.float32)
        preds_store[f'p5_{target}_cal_test'] = cal_te.astype(np.float32)
        preds_store[f'p5_{target}_platt_val'] = platt_va.astype(np.float32)
        preds_store[f'p5_{target}_platt_test'] = platt_te.astype(np.float32)
        preds_store[f'p5_{target}_iso_val'] = iso_va.astype(np.float32)
        preds_store[f'p5_{target}_iso_test'] = iso_te.astype(np.float32)
        preds_store[f'p5_{target}_gbdt_platt_val'] = gbdt_pl_va.astype(np.float32)
        preds_store[f'p5_{target}_gbdt_platt_test'] = gbdt_pl_te.astype(np.float32)

        # Compare against P3 ensemble
        p3_cand = [k for k in p3_npz.files if target in k and 'test' in k and ('ens' in k or 's4' in k)]
        p3_k = sorted(p3_cand)[0] if p3_cand else None
        p3_comp = None
        if p3_k and len(p3_npz[p3_k]) == len(yte):
            p3_t = p3_npz[p3_k]
            p3_comp = {
                'p3_key': p3_k,
                'p3_test': metrics_basic(yte, p3_t),
                'boot_p5_raw_vs_p3': paired_day_boot_fast(days_te, yte, p3_t, raw_te, B=1000, seed=42),
                'boot_p5_gbdt_vs_p3': paired_day_boot_fast(days_te, yte, p3_t, gbdt_te, B=1000, seed=42),
            }

        ens_details[target] = {
            'indiv': {mk: {'val': metrics_basic(yva, mv[mk]), 'test': metrics_basic(yte, me[mk])} for mk in mv},
            'weights': w_opt,
            'raw_val': metrics_basic(yva, raw_va), 'raw_test': metrics_basic(yte, raw_te),
            'gbdt_val': metrics_basic(yva, gbdt_va), 'gbdt_test': metrics_basic(yte, gbdt_te),
            'cal_bench': cal_bench, 'selected_cal': best_cal,
            'cal_val': metrics_basic(yva, cal_va), 'cal_test': metrics_basic(yte, cal_te),
            'p3_comparison': p3_comp, 'runtime_s': float(time.time() - tt),
        }
        print(f"  >> OPT WEIGHTS: { {k:round(v,3) for k,v in w_opt.items() if v>0.01} }", flush=True)
        print(f"     RAW       | VAL PR={ens_details[target]['raw_val']['pr_auc']:.4f} ROC={ens_details[target]['raw_val']['roc_auc']:.4f} | TEST PR={ens_details[target]['raw_test']['pr_auc']:.4f} ROC={ens_details[target]['raw_test']['roc_auc']:.4f}", flush=True)
        print(f"     GBDT_EQ   | VAL PR={ens_details[target]['gbdt_val']['pr_auc']:.4f} ROC={ens_details[target]['gbdt_val']['roc_auc']:.4f} | TEST PR={ens_details[target]['gbdt_test']['pr_auc']:.4f} ROC={ens_details[target]['gbdt_test']['roc_auc']:.4f}", flush=True)
        print(f"     CAL({best_cal:8s}) | LODO LL={cal_bench[best_cal]['lodo_val']['log_loss']:.5f} PR={cal_bench[best_cal]['lodo_val']['pr_auc']:.4f} | TEST PR={cal_bench[best_cal]['test']['pr_auc']:.4f} vs ISO TEST PR={cal_bench['isotonic']['test']['pr_auc']:.4f}", flush=True)
        if p3_comp:
            bp = p3_comp['boot_p5_raw_vs_p3']
            print(f"     vs P3({p3_k}): P3={p3_comp['p3_test']['pr_auc']:.4f}/{p3_comp['p3_test']['roc_auc']:.4f} | dPR={bp['d_pr_mean']:+.4f}[{bp['d_pr_lo95']:+.4f},{bp['d_pr_hi95']:+.4f}]P={bp['p_pr_gt0']:.3f} | dROC={bp['d_roc_mean']:+.4f}P={bp['p_roc_gt0']:.3f}", flush=True)

    np.savez_compressed(P5_CACHE / 'preds_p5.npz', **preds_store)
    out = {
        'views': {'sel': len(cols_sel), 'lean': len(cols_lean), 'fd4t': len(cols_fd4t), 'fd_inv': len(cols_fd_inv)},
        'ensemble_details': ens_details,
        'p3_npz_keys': list(p3_npz.files),
        'runtime_s': float(time.time() - t0),
    }
    with open(P5_CACHE / 'step3b_ensemble.json', 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved preds_p5.npz & step3b_ensemble.json in {time.time()-t0:.1f}s", flush=True)


if __name__ == '__main__':
    main()
