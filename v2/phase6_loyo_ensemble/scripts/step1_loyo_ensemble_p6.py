"""
TorCast v2 Phase 6 — Step 1:
  3-Year Leave-One-Year-Out (LOYO: 2021, 2022, 2023) Out-of-Fold Ensemble
  + Full 3-Year (2021-2023) Refit with ZERO 2024-2025 Test Leakage!
  - 11 diverse learners spanning 6 model paradigms & 5 strictly non-banned physics views:
      1. lgb_et      (LightGBM extra_trees, sel 643f)
      2. lgb_std     (LightGBM shallow leaf-wise, sel 643f)
      3. lgb_lean    (LightGBM extra_trees, lean 527f)
      4. lgb_p3      (LightGBM extra_trees, P3_base 448f — native 3-yr LOYO P3 view)
      5. xgb_hist    (XGBoost depth-wise hist, sel 643f)
      6. xgb_fd4t    (XGBoost hist, True-FD4 DCAPE + PERS_joint 495f)
      7. catboost    (CatBoost oblivious trees, sel 643f)
      8. cb_fd_inv   (CatBoost oblivious, ALL5 low-PSI fluid ratios + HRRR inv grad 517f)
      9. extra_trees (sklearn ExtraTrees bagging, sel 643f)
     10. logreg_qt   (QuantileTransformer + L2 LogisticRegression, sel 643f)
     11. mlp_qt      (QuantileTransformer + regularized 2-layer MLP, sel 643f)
  - Smooth monotone calibration ONLY (raw, platt, temp, beta — ZERO isotonic regression!)
    selected strictly via LOYO/LODO CV on 2021-2023.
  - Also saves 2-yr-trained (2021-2022, i.e. fold_yr=2023) ablation predictions on test
    to quantify exact (3yr vs 2yr) data gain.
  - Checkpoints per target to cache/ckpt_target_*.npz so runs are 100% resumable.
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
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, log_loss

sys.path.insert(0, '/workspace/tornado-research/torcast_v2_phase3/scripts')
from step3_train_ablation_ensemble import assert_no_banned
def tie_grouped_boot(days, y, p0, p1, B=1000, seed=42):
    rng = np.random.default_rng(seed)
    udays, dc = np.unique(days, return_inverse=True)
    nd = len(udays)
    ap0_f = average_precision_score(y, p0); ap1_f = average_precision_score(y, p1)
    r0_f = roc_auc_score(y, p0); r1_f = roc_auc_score(y, p1)
    def prep(p):
        u, inv = np.unique(p, return_inverse=True)
        return len(u), (len(u) - 1) - inv
    m0, i0 = prep(p0); m1, i1 = prep(p1)
    def calc(m, inv, w):
        pw = np.bincount(inv, weights=y*w, minlength=m)
        nw = np.bincount(inv, weights=(1-y)*w, minlength=m)
        tp = np.cumsum(pw); fp = np.cumsum(nw)
        if tp[-1] <= 0 or fp[-1] <= 0: return np.nan, np.nan
        rec = tp / tp[-1]
        prec = tp / np.maximum(tp + fp, 1e-12)
        return float(np.sum(np.diff(rec, prepend=0.0) * prec)), float(np.trapezoid(rec, fp / fp[-1]))
    dpr, droc = [], []
    for _ in range(B):
        dw = np.bincount(rng.integers(0, nd, size=nd), minlength=nd).astype(np.float64)[dc]
        a0, rc0 = calc(m0, i0, dw); a1, rc1 = calc(m1, i1, dw)
        if np.isfinite(a0) and np.isfinite(a1):
            dpr.append(a1 - a0); droc.append(rc1 - rc0)
    dpr, droc = np.array(dpr), np.array(droc)
    return dict(p0_ap=float(ap0_f), p1_ap=float(ap1_f), dap=float(ap1_f-ap0_f),
                bm=float(dpr.mean()), lo=float(np.percentile(dpr,2.5)), hi=float(np.percentile(dpr,97.5)), p=float((dpr>0).mean()),
                r0=float(r0_f), r1=float(r1_f), rm=float(droc.mean()), rlo=float(np.percentile(droc,2.5)), rhi=float(np.percentile(droc,97.5)), rp=float((droc>0).mean()))

P3_CACHE = Path('/workspace/tornado-research/torcast_v2_phase3/cache')
P5_CACHE = Path('/workspace/tornado-research/torcast_v2_phase5/cache')
P6_CACHE = Path('/workspace/tornado-research/torcast_v2_phase6/cache')
P6_CACHE.mkdir(parents=True, exist_ok=True)

MODEL_NAMES = [
    'lgb_et', 'lgb_std', 'lgb_lean', 'lgb_p3',
    'xgb_hist', 'xgb_fd4t',
    'catboost', 'cb_fd_inv',
    'extra_trees', 'logreg_qt', 'mlp_qt',
]


def metrics_basic(y, p):
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return {
        'pr_auc': float(average_precision_score(y, pc)),
        'roc_auc': float(roc_auc_score(y, pc)),
        'brier': float(brier_score_loss(y, pc)),
        'log_loss': float(log_loss(y, pc)),
        'mean_p': float(pc.mean()),
        'base_rate': float(y.mean()),
        'n_unique': int(len(np.unique(np.round(pc, 7)))),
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
    if kind == 'platt': return fit_platt(p, y)
    if kind == 'temp': return fit_temp(p, y)
    if kind == 'beta': return fit_beta(p, y)
    raise ValueError(kind)


def apply_cal(cal, p):
    kind, obj = cal
    pc = np.clip(p, 1e-5, 1 - 1e-5)
    if kind == 'raw': return pc
    if kind == 'platt': return np.clip(obj.predict_proba(logit(pc).reshape(-1, 1))[:, 1], 1e-6, 1 - 1e-6)
    if kind == 'temp':
        a, b = obj
        return np.clip(expit(np.exp(a) * logit(pc) + b), 1e-6, 1 - 1e-6)
    if kind == 'beta':
        a, b, c = obj
        return np.clip(expit(a * np.log(pc) - b * np.log(1.0 - pc) + c), 1e-6, 1 - 1e-6)
    raise ValueError(kind)


def bench_smooth_cals_loyo(yrs_oof, days_oof, y_oof, p_oof, y_te, p_te):
    """Benchmark strictly smooth monotone calibrators (NO isotonic!) via LOYO & LODO on 2021-2023."""
    uyrs = np.unique(yrs_oof)
    res = {}
    best_kind = None
    best_key = None
    oof_cal_map = {}
    te_cal_map = {}
    for kind in ('raw', 'platt', 'temp', 'beta'):
        oof_loyo = np.zeros_like(p_oof, dtype=np.float64)
        for yr in uyrs:
            m = (yrs_oof != yr)
            oof_loyo[~m] = apply_cal(fit_cal(kind, p_oof[m], y_oof[m]), p_oof[~m])
        # Full 2021-2023 fit for blind test
        cfull = fit_cal(kind, p_oof, y_oof)
        pte_c = apply_cal(cfull, p_te)
        oof_cal_map[kind] = oof_loyo
        te_cal_map[kind] = pte_c
        res[kind] = {
            'loyo_oof': metrics_basic(y_oof, oof_loyo),
            'test_eval_only': metrics_basic(y_te, pte_c),
        }
        if kind != 'raw':
            key = (res[kind]['loyo_oof']['log_loss'], -res[kind]['loyo_oof']['pr_auc'])
            if best_key is None or key < best_key:
                best_key = key
                best_kind = kind
    return res, best_kind, oof_cal_map, te_cal_map


def fit_logit_blend_oof(p_dict, y, yrs=None, l2_unif=0.05):
    names = list(p_dict.keys())
    M = len(names)
    Z = np.column_stack([logit(np.clip(p_dict[n], 1e-5, 1 - 1e-5)) for n in names])
    w0 = np.full(M, 1.0 / M)
    def solve(Zm, ym):
        def obj(w):
            w = np.maximum(w, 0.0); ws = w.sum()
            if ws <= 0: return 1e9
            w = w / ws
            return log_loss(ym, np.clip(expit(Zm @ w), 1e-6, 1 - 1e-6)) + l2_unif * np.sum((w - w0) ** 2)
        r = minimize(obj, w0, method='SLSQP', bounds=[(0.0, 0.35)] * M,
                     constraints=[{'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}])
        w = np.maximum(r.x, 0.0); w /= w.sum()
        return w
    w_full = solve(Z, y)
    p_oof_nested = None
    if yrs is not None:
        p_oof_nested = np.zeros(len(y), dtype=np.float64)
        for yr in np.unique(yrs):
            m = (yrs != yr)
            wy = solve(Z[m], y[m])
            p_oof_nested[~m] = expit(Z[~m] @ wy)
    return dict(zip(names, [float(x) for x in w_full])), p_oof_nested


def apply_logit_blend(p_dict, w):
    z = np.zeros(len(next(iter(p_dict.values()))), dtype=np.float64)
    for k, wt in w.items():
        if wt > 0:
            z += wt * logit(np.clip(p_dict[k], 1e-5, 1 - 1e-5))
    return expit(z)


def lgb_fit_pred(X_tr, y_tr, X_va, y_va, X_te, cols, seeds, fixed_iters=None,
                 colsample=0.35, reg_lambda=50.0, reg_alpha=10.0, extra_trees=True,
                 num_leaves=31, max_depth=6, min_child=180, lr=0.03):
    params = dict(objective='binary', metric='average_precision', learning_rate=lr,
                  num_leaves=num_leaves, max_depth=max_depth, min_child_samples=min_child,
                  extra_trees=extra_trees, subsample=0.75, subsample_freq=1,
                  colsample_bytree=colsample, reg_alpha=reg_alpha, reg_lambda=reg_lambda,
                  n_jobs=8, verbose=-1)
    pv = np.zeros(len(X_va)) if X_va is not None else None
    pe = np.zeros(len(X_te))
    iters = []
    for sd in seeds:
        dtr = lgb.Dataset(X_tr, label=y_tr, feature_name=cols)
        if fixed_iters is not None:
            bst = lgb.train(dict(params, random_state=sd), dtr, num_boost_round=max(int(fixed_iters), 50))
            iters.append(int(fixed_iters))
        else:
            dva = lgb.Dataset(X_va, label=y_va, reference=dtr, feature_name=cols)
            bst = lgb.train(dict(params, random_state=sd), dtr, num_boost_round=1600,
                            valid_sets=[dva], callbacks=[lgb.early_stopping(70, verbose=False)])
            iters.append(int(bst.best_iteration))
        if X_va is not None:
            pv += bst.predict(X_va, num_iteration=iters[-1]) / len(seeds)
        pe += bst.predict(X_te, num_iteration=iters[-1]) / len(seeds)
    return pv, pe, float(np.mean(iters))


def xgb_fit_pred(X_tr, y_tr, X_va, y_va, X_te, seeds, fixed_iters=None,
                 colsample=0.30, reg_lambda=60.0, lr=0.03):
    pv = np.zeros(len(X_va)) if X_va is not None else None
    pe = np.zeros(len(X_te))
    iters = []
    for sd in seeds:
        kw = dict(max_depth=5, min_child_weight=80, learning_rate=lr,
                  subsample=0.75, colsample_bytree=colsample, reg_alpha=10.0, reg_lambda=reg_lambda,
                  tree_method='hist', eval_metric='aucpr', n_jobs=8, random_state=sd)
        if fixed_iters is not None:
            clf = xgb.XGBClassifier(n_estimators=max(int(fixed_iters), 50), **kw)
            clf.fit(X_tr, y_tr, verbose=False)
            iters.append(int(fixed_iters))
        else:
            clf = xgb.XGBClassifier(n_estimators=1400, early_stopping_rounds=65, **kw)
            clf.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
            iters.append(int(clf.best_iteration + 1))
        if X_va is not None:
            pv += clf.predict_proba(X_va)[:, 1] / len(seeds)
        pe += clf.predict_proba(X_te)[:, 1] / len(seeds)
    return pv, pe, float(np.mean(iters))


def cb_fit_pred(X_tr, y_tr, X_va, y_va, X_te, seeds, fixed_iters=None, depth=6, l2=25.0, lr=0.035):
    pv = np.zeros(len(X_va)) if X_va is not None else None
    pe = np.zeros(len(X_te))
    iters = []
    for sd in seeds:
        kw = dict(learning_rate=lr, depth=depth, l2_leaf_reg=l2, random_strength=1.5,
                  subsample=0.75, bootstrap_type='Bernoulli', rsm=0.25, border_count=128,
                  eval_metric='PRAUC', thread_count=8, random_seed=sd, verbose=0)
        if fixed_iters is not None:
            clf = CatBoostClassifier(iterations=max(int(fixed_iters), 80), **kw)
            clf.fit(X_tr, y_tr, verbose=False)
            iters.append(int(fixed_iters))
        else:
            clf = CatBoostClassifier(iterations=1500, early_stopping_rounds=85, **kw)
            clf.fit(X_tr, y_tr, eval_set=(X_va, y_va), verbose=False)
            iters.append(int(clf.get_best_iteration() + 1))
        if X_va is not None:
            pv += clf.predict_proba(X_va)[:, 1] / len(seeds)
        pe += clf.predict_proba(X_te)[:, 1] / len(seeds)
    return pv, pe, float(np.mean(iters))


def prep_imp_qt(X_tr, X_va, X_te):
    imp = SimpleImputer(strategy='median')
    ti = imp.fit_transform(X_tr).astype(np.float32)
    vi = imp.transform(X_va).astype(np.float32) if X_va is not None else None
    ei = imp.transform(X_te).astype(np.float32)
    qt = QuantileTransformer(n_quantiles=500, output_distribution='normal', subsample=55000, random_state=42)
    tq = np.clip(qt.fit_transform(ti), -5.0, 5.0).astype(np.float32)
    vq = np.clip(qt.transform(vi), -5.0, 5.0).astype(np.float32) if vi is not None else None
    eq = np.clip(qt.transform(ei), -5.0, 5.0).astype(np.float32)
    return ti, vi, ei, tq, vq, eq


def fit_all_models_fold(views_mat, y_tr, y_va, idx_tr, idx_va, idx_te, cols_map,
                        fixed_iters=None, is_full_refit=False):
    """Fit all 11 diverse models on one fold (LOYO or full 2021-2023 refit)."""
    out_va = {} if idx_va is not None else None
    out_te = {}
    out_it = {}

    seeds_lgb = (42, 101, 202) if is_full_refit else (42, 101)
    seeds_xgb = (42, 101, 202) if is_full_refit else (42, 101)
    seeds_cb = (42, 101) if is_full_refit else (42,)
    seeds_et = (42, 101) if is_full_refit else (42,)
    seeds_mlp = (42, 101)

    def get_m(v):
        X = views_mat[v]
        return X[idx_tr], (X[idx_va] if idx_va is not None else None), X[idx_te]

    def fi(name):
        return int(round(fixed_iters[name])) if fixed_iters is not None else None

    # 1. lgb_et (sel)
    Xt, Xv, Xe = get_m('sel')
    pv, pe, it = lgb_fit_pred(Xt, y_tr, Xv, y_va, Xe, cols_map['sel'], seeds_lgb, fi('lgb_et'),
                              colsample=0.35, reg_lambda=50.0, extra_trees=True)
    if out_va is not None: out_va['lgb_et'] = pv
    out_te['lgb_et'] = pe; out_it['lgb_et'] = it

    # 2. lgb_std (sel)
    pv, pe, it = lgb_fit_pred(Xt, y_tr, Xv, y_va, Xe, cols_map['sel'], seeds_lgb, fi('lgb_std'),
                              colsample=0.28, reg_lambda=65.0, reg_alpha=15.0, extra_trees=False,
                              num_leaves=23, max_depth=5, min_child=250, lr=0.028)
    if out_va is not None: out_va['lgb_std'] = pv
    out_te['lgb_std'] = pe; out_it['lgb_std'] = it

    # 3. xgb_hist (sel)
    pv, pe, it = xgb_fit_pred(Xt, y_tr, Xv, y_va, Xe, seeds_xgb, fi('xgb_hist'),
                              colsample=0.30, reg_lambda=60.0, lr=0.03)
    if out_va is not None: out_va['xgb_hist'] = pv
    out_te['xgb_hist'] = pe; out_it['xgb_hist'] = it

    # 4. catboost (sel)
    pv, pe, it = cb_fit_pred(Xt, y_tr, Xv, y_va, Xe, seeds_cb, fi('catboost'), depth=6, l2=25.0, lr=0.035)
    if out_va is not None: out_va['catboost'] = pv
    out_te['catboost'] = pe; out_it['catboost'] = it

    # 5-7. non-GBDT models on sel (imputed + QT)
    ti, vi, ei, tq, vq, eq = prep_imp_qt(Xt, Xv, Xe)
    etv = np.zeros(len(vi)) if vi is not None else None
    ete = np.zeros(len(ei))
    for sd in seeds_et:
        c = ExtraTreesClassifier(n_estimators=220, max_depth=13, min_samples_leaf=45,
                                 max_features='sqrt', n_jobs=8, random_state=sd).fit(ti, y_tr)
        if etv is not None: etv += c.predict_proba(vi)[:, 1] / len(seeds_et)
        ete += c.predict_proba(ei)[:, 1] / len(seeds_et)
    if out_va is not None: out_va['extra_trees'] = etv
    out_te['extra_trees'] = ete; out_it['extra_trees'] = 220.0

    lr_c = LogisticRegression(C=0.025, max_iter=250, solver='lbfgs').fit(tq, y_tr)
    if out_va is not None: out_va['logreg_qt'] = lr_c.predict_proba(vq)[:, 1]
    out_te['logreg_qt'] = lr_c.predict_proba(eq)[:, 1]; out_it['logreg_qt'] = 1.0

    mpv = np.zeros(len(vq)) if vq is not None else None
    mpe = np.zeros(len(eq))
    for sd in seeds_mlp:
        c = MLPClassifier(hidden_layer_sizes=(128, 48), activation='relu', alpha=2.0, batch_size=512,
                          learning_rate_init=1e-3, max_iter=28, early_stopping=True,
                          validation_fraction=0.12, n_iter_no_change=5, random_state=sd).fit(tq, y_tr)
        if mpv is not None: mpv += c.predict_proba(vq)[:, 1] / len(seeds_mlp)
        mpe += c.predict_proba(eq)[:, 1] / len(seeds_mlp)
    if out_va is not None: out_va['mlp_qt'] = mpv
    out_te['mlp_qt'] = mpe; out_it['mlp_qt'] = 28.0

    # 8. lgb_lean (lean)
    Xt_l, Xv_l, Xe_l = get_m('lean')
    pv, pe, it = lgb_fit_pred(Xt_l, y_tr, Xv_l, y_va, Xe_l, cols_map['lean'], seeds_lgb, fi('lgb_lean'),
                              colsample=0.40, reg_lambda=40.0, extra_trees=True)
    if out_va is not None: out_va['lgb_lean'] = pv
    out_te['lgb_lean'] = pe; out_it['lgb_lean'] = it

    # 9. lgb_p3 (p3)
    Xt_p, Xv_p, Xe_p = get_m('p3')
    pv, pe, it = lgb_fit_pred(Xt_p, y_tr, Xv_p, y_va, Xe_p, cols_map['p3'], seeds_lgb, fi('lgb_p3'),
                              colsample=0.40, reg_lambda=45.0, extra_trees=True)
    if out_va is not None: out_va['lgb_p3'] = pv
    out_te['lgb_p3'] = pe; out_it['lgb_p3'] = it

    # 10. xgb_fd4t (fd4t)
    Xt_f, Xv_f, Xe_f = get_m('fd4t')
    pv, pe, it = xgb_fit_pred(Xt_f, y_tr, Xv_f, y_va, Xe_f, seeds_xgb, fi('xgb_fd4t'),
                              colsample=0.35, reg_lambda=55.0, lr=0.03)
    if out_va is not None: out_va['xgb_fd4t'] = pv
    out_te['xgb_fd4t'] = pe; out_it['xgb_fd4t'] = it

    # 11. cb_fd_inv (fd_inv)
    Xt_i, Xv_i, Xe_i = get_m('fd_inv')
    pv, pe, it = cb_fit_pred(Xt_i, y_tr, Xv_i, y_va, Xe_i, seeds_cb, fi('cb_fd_inv'),
                             depth=6, l2=25.0, lr=0.035)
    if out_va is not None: out_va['cb_fd_inv'] = pv
    out_te['cb_fd_inv'] = pe; out_it['cb_fd_inv'] = it

    return out_va, out_te, out_it


def main():
    t0 = time.time()
    print("=== TorCast v2 Phase 6 — Step 1: 3-Year LOYO + Full 2021-2023 Refit ===", flush=True)
    df = pd.read_parquet(P5_CACHE / 'fused_storms_p5.parquet')
    groups = json.load(open(P5_CACHE / 'p5_feature_groups.json'))
    s3a = json.load(open(P5_CACHE / 'step3a_ablation.json'))

    def uniq(seq):
        s = set(); o = []
        for x in seq:
            if x not in s: s.add(x); o.append(x)
        return o

    base = groups['P3_base']
    cols_map = {
        'p3': uniq(base),
        'sel': uniq(s3a['p5_val_selected_cols']),
        'lean': uniq(base + groups['PERS_kdp'] + groups['FD1_p4'] + groups['FD2_p4']),
        'fd4t': uniq(base + s3a['fd4_true_low_psi'] + groups['PERS_joint']),
        'fd_inv': uniq(base + groups['FD123_p4'] + s3a['fd4_true_low_psi'] + s3a['hrrr_inv_grad']),
    }
    for nm, cs in cols_map.items():
        assert_no_banned(cs)
        assert not any(c in {'doy_sin', 'doy_cos', 'hr_sin', 'hr_cos'} for c in cs), f"Time memorizer in {nm}"
        print(f"  View {nm:7s}: {len(cs)} feats (0 banned, 0 time memorizers)", flush=True)

    # Derive exact year from day string
    years = df['day'].str.slice(0, 4).astype(int).to_numpy()
    splits = df['split'].to_numpy()
    days = df['day'].to_numpy()

    pre_m = np.isin(splits, ['train', 'val'])
    te_m = (splits == 'test')
    assert np.all(np.isin(years[pre_m], [2021, 2022, 2023]))
    assert np.all(np.isin(years[te_m], [2024, 2025]))
    pre_idx = np.where(pre_m)[0]
    te_idx = np.where(te_m)[0]
    yrs_pre = years[pre_idx]
    days_pre = days[pre_idx]
    days_te = days[te_idx]
    n_pre = len(pre_idx)
    n_te = len(te_idx)
    print(f"Pre-test 2021-2023: {n_pre} rows ({len(np.unique(days_pre))} days) | Locked Test 2024-2025: {n_te} rows ({len(np.unique(days_te))} days)", flush=True)

    # Pre-extract numpy float32 matrices once (free df early!)
    views_mat = {nm: df[cs].to_numpy(np.float32) for nm, cs in cols_map.items()}
    targets_all = {t: df[t].to_numpy(np.int32) for t in ['y_any30', 'y_pre30', 'y_pre45']}
    del df

    p3z = np.load(P3_CACHE / 'preds_p3.npz')
    p5z = np.load(P5_CACHE / 'preds_p5.npz')

    preds_store = {}
    # Save pre-test index alignment metadata
    preds_store['pre_yrs'] = yrs_pre.astype(np.int32)
    preds_store['pre_days'] = days_pre.astype(str)
    preds_store['test_days'] = days_te.astype(str)

    summary = {'views': {k: len(v) for k, v in cols_map.items()}, 'targets': {}}

    for target in ['y_any30', 'y_pre30', 'y_pre45']:
        tt = time.time()
        print(f"\n==================== TARGET: {target} ====================", flush=True)
        ckpt_p = P6_CACHE / f'ckpt_{target}.npz'
        y_all = targets_all[target]
        y_pre = y_all[pre_idx]
        y_te = y_all[te_idx]

        if ckpt_p.exists():
            print(f"  Loading checkpoint {ckpt_p.name}", flush=True)
            ck = np.load(ckpt_p, allow_pickle=False)
            oof_m = {m: ck[f'oof_{m}'] for m in MODEL_NAMES}
            bag_te_m = {m: ck[f'bag_te_{m}'] for m in MODEL_NAMES}
            f3_te_m = {m: ck[f'f3_te_{m}'] for m in MODEL_NAMES}
            y2yr_te_m = {m: ck[f'y2yr_te_{m}'] for m in MODEL_NAMES}
            fold_iters = json.loads(str(ck['fold_iters_json']))
        else:
            oof_m = {m: np.zeros(n_pre, dtype=np.float64) for m in MODEL_NAMES}
            bag_te_m = {m: np.zeros(n_te, dtype=np.float64) for m in MODEL_NAMES}
            y2yr_te_m = {}
            fold_iters = {}

            for val_yr in [2021, 2022, 2023]:
                tf = time.time()
                ftr_m = (yrs_pre != val_yr)
                fva_m = (yrs_pre == val_yr)
                idx_tr = pre_idx[ftr_m]
                idx_va = pre_idx[fva_m]
                print(f"  [LOYO fold={val_yr}] tr={len(idx_tr)} (pos={int(y_pre[ftr_m].sum())}), va={len(idx_va)} (pos={int(y_pre[fva_m].sum())})", flush=True)
                pva, pte, its = fit_all_models_fold(
                    views_mat, y_pre[ftr_m], y_pre[fva_m], idx_tr, idx_va, te_idx, cols_map,
                    fixed_iters=None, is_full_refit=False
                )
                fold_iters[str(val_yr)] = its
                for m in MODEL_NAMES:
                    oof_m[m][fva_m] = pva[m]
                    # Average in logit space for bagging
                    bag_te_m[m] += logit(np.clip(pte[m], 1e-5, 1 - 1e-5)) / 3.0
                    if val_yr == 2023:
                        y2yr_te_m[m] = pte[m].copy()
                msg = " | ".join([f"{m}={average_precision_score(y_pre[fva_m], pva[m]):.4f}" for m in ['lgb_et','xgb_hist','catboost','cb_fd_inv','lgb_p3']])
                print(f"    done ({time.time()-tf:.1f}s) | VAL PR: {msg}", flush=True)

            bag_te_m = {m: expit(v) for m, v in bag_te_m.items()}

            # Full 3-year 2021-2023 refit using mean LOYO best_iteration * 1.12 (ZERO test peeking!)
            refit_iters = {m: max(1, int(round(np.mean([fold_iters[str(y)][m] for y in [2021, 2022, 2023]]) * 1.12)))
                           for m in MODEL_NAMES}
            print(f"  [FULL 2021-2023 REFIT] tr={n_pre} (pos={int(y_pre.sum())}) | iters={ {k:refit_iters[k] for k in ['lgb_et','lgb_std','xgb_hist','catboost','cb_fd_inv','lgb_p3']} }", flush=True)
            tfr = time.time()
            _, f3_te_m, _ = fit_all_models_fold(
                views_mat, y_pre, None, pre_idx, None, te_idx, cols_map,
                fixed_iters=refit_iters, is_full_refit=True
            )
            print(f"    full refit done ({time.time()-tfr:.1f}s)", flush=True)
            fold_iters['full_refit'] = refit_iters

            save_d = {'fold_iters_json': np.array(json.dumps(fold_iters))}
            for m in MODEL_NAMES:
                save_d[f'oof_{m}'] = oof_m[m]
                save_d[f'bag_te_{m}'] = bag_te_m[m]
                save_d[f'f3_te_{m}'] = f3_te_m[m]
                save_d[f'y2yr_te_{m}'] = y2yr_te_m[m]
            np.savez_compressed(ckpt_p, **save_d)

        # Print per-model 3-yr LOYO OOF & locked test diagnostics
        per_model = {}
        print(f"  --- Per-Model Summary ({target}) ---", flush=True)
        for m in MODEL_NAMES:
            lo_pr = average_precision_score(y_pre, oof_m[m])
            lo_roc = roc_auc_score(y_pre, oof_m[m])
            y2_pr = average_precision_score(y_te, y2yr_te_m[m])
            bg_pr = average_precision_score(y_te, bag_te_m[m])
            f3_pr = average_precision_score(y_te, f3_te_m[m])
            f3_roc = roc_auc_score(y_te, f3_te_m[m])
            per_model[m] = {
                'loyo_oof': metrics_basic(y_pre, oof_m[m]),
                'y2yr_test': metrics_basic(y_te, y2yr_te_m[m]),
                'bag_test': metrics_basic(y_te, bag_te_m[m]),
                'f3_test': metrics_basic(y_te, f3_te_m[m]),
            }
            print(f"    {m:12s} | LOYO={lo_pr:.4f}/{lo_roc:.4f} | 2yrTE={y2_pr:.4f} | BAG_TE={bg_pr:.4f} | F3_TE={f3_pr:.4f}/{f3_roc:.4f}", flush=True)

        # Fit regularized logit blend weights STRICTLY on 3-yr LOYO OOF (2021-2023)!
        w_opt, oof_nested = fit_logit_blend_oof(oof_m, y_pre, yrs=yrs_pre, l2_unif=0.05)
        w_gbdt = {m: (1.0/8.0 if m not in ('extra_trees','logreg_qt','mlp_qt') else 0.0) for m in MODEL_NAMES}

        oof_raw = apply_logit_blend(oof_m, w_opt)
        te_f3_raw = apply_logit_blend(f3_te_m, w_opt)
        te_bag_raw = apply_logit_blend(bag_te_m, w_opt)
        # Hybrid: 0.5 logit full-3yr-refit + 0.5 logit LOYO-bagged (both 100% 2021-2023!)
        te_hyb_raw = expit(0.5 * logit(np.clip(te_f3_raw, 1e-5, 1-1e-5)) + 0.5 * logit(np.clip(te_bag_raw, 1e-5, 1-1e-5)))
        te_2yr_raw = apply_logit_blend(y2yr_te_m, w_opt)
        oof_gbdt = apply_logit_blend(oof_m, w_gbdt)
        te_hyb_gbdt = expit(0.5 * logit(np.clip(apply_logit_blend(f3_te_m, w_gbdt), 1e-5, 1-1e-5)) +
                            0.5 * logit(np.clip(apply_logit_blend(bag_te_m, w_gbdt), 1e-5, 1-1e-5)))

        # Strictly smooth monotone calibration (NO isotonic!) chosen on LOYO 2021-2023
        cal_bench_f3, best_cal, oof_cal_map, te_f3_cal_map = bench_smooth_cals_loyo(yrs_pre, days_pre, y_pre, oof_raw, y_te, te_f3_raw)
        # Apply SAME LOYO-fitted calibrator to bag, hyb, 2yr
        c_best = fit_cal(best_cal, oof_raw, y_pre)
        te_bag_cal = apply_cal(c_best, te_bag_raw)
        te_hyb_cal = apply_cal(c_best, te_hyb_raw)
        te_f3_cal = te_f3_cal_map[best_cal]
        te_f3_platt = te_f3_cal_map['platt']
        te_hyb_platt = apply_cal(fit_cal('platt', oof_raw, y_pre), te_hyb_raw)
        oof_cal = oof_cal_map[best_cal]
        oof_platt = oof_cal_map['platt']
        # 2yr-only calibration (fitted strictly on 2023 val — mirrors P5 ablation!)
        m23 = (yrs_pre == 2023)
        c23 = fit_cal(best_cal, oof_raw[m23], y_pre[m23])
        te_2yr_cal = apply_cal(c23, te_2yr_raw)
        # Also smooth-calibrate hyb_gbdt
        c_gb = fit_cal('platt', oof_gbdt, y_pre)
        oof_gbdt_cal = apply_cal(c_gb, oof_gbdt)
        te_hyb_gbdt_cal = apply_cal(c_gb, te_hyb_gbdt)

        # Store predictions
        preds_store[f'p6_{target}_oof_raw'] = oof_raw
        preds_store[f'p6_{target}_oof_nested'] = oof_nested
        preds_store[f'p6_{target}_oof_cal'] = oof_cal
        preds_store[f'p6_{target}_oof_platt'] = oof_platt
        preds_store[f'p6_{target}_oof_gbdt_cal'] = oof_gbdt_cal
        preds_store[f'p6_{target}_oof_cb_fd_inv'] = oof_m['cb_fd_inv']
        preds_store[f'p6_{target}_oof_lgb_p3'] = oof_m['lgb_p3']

        preds_store[f'p6_{target}_f3_raw_test'] = te_f3_raw
        preds_store[f'p6_{target}_f3_cal_test'] = te_f3_cal
        preds_store[f'p6_{target}_f3_platt_test'] = te_f3_platt
        preds_store[f'p6_{target}_bag_cal_test'] = te_bag_cal
        preds_store[f'p6_{target}_hyb_raw_test'] = te_hyb_raw
        preds_store[f'p6_{target}_hyb_cal_test'] = te_hyb_cal
        preds_store[f'p6_{target}_hyb_platt_test'] = te_hyb_platt
        preds_store[f'p6_{target}_hyb_gbdt_cal_test'] = te_hyb_gbdt_cal
        preds_store[f'p6_{target}_y2yr_cal_test'] = te_2yr_cal
        preds_store[f'p6_{target}_f3_cb_fd_inv_test'] = f3_te_m['cb_fd_inv']
        preds_store[f'p6_{target}_f3_lgb_p3_test'] = f3_te_m['lgb_p3']

        # Exact tie-grouped paired day-block bootstrap on locked 2024-2025 blind test
        p3_k = f'ens_{target}_blend_cal_test'
        p5_k = f'p5_{target}_cal_test' if target != 'y_pre45' else 'p5_y_pre45_platt_test'
        p3_te = p3z[p3_k]
        p5_te = p5z[p5_k]
        boot_comps = {
            'P6_hyb_cal_vs_P3_cal': tie_grouped_boot(days_te, y_te, p3_te, te_hyb_cal, B=1000, seed=42),
            'P6_f3_cal_vs_P3_cal': tie_grouped_boot(days_te, y_te, p3_te, te_f3_cal, B=1000, seed=42),
            'P6_bag_cal_vs_P3_cal': tie_grouped_boot(days_te, y_te, p3_te, te_bag_cal, B=1000, seed=42),
            'P6_hyb_cal_vs_P5_cal': tie_grouped_boot(days_te, y_te, p5_te, te_hyb_cal, B=1000, seed=42),
            'P6_f3_cal_vs_P5_cal': tie_grouped_boot(days_te, y_te, p5_te, te_f3_cal, B=1000, seed=42),
            'P6_hyb_cal_vs_P6_2yr': tie_grouped_boot(days_te, y_te, te_2yr_cal, te_hyb_cal, B=1000, seed=42),
            'P6_f3_cal_vs_P6_2yr': tie_grouped_boot(days_te, y_te, te_2yr_cal, te_f3_cal, B=1000, seed=42),
        }
        # Per-year LOYO breakdown
        per_yr = {}
        for yr in [2021, 2022, 2023]:
            my = (yrs_pre == yr)
            per_yr[str(yr)] = metrics_basic(y_pre[my], oof_cal[my])

        summary['targets'][target] = {
            'opt_weights': w_opt,
            'best_smooth_cal': best_cal,
            'fold_iters': fold_iters,
            'per_model': per_model,
            'loyo_per_year': per_yr,
            'cal_bench': cal_bench_f3,
            'oof_metrics': {
                'raw': metrics_basic(y_pre, oof_raw),
                'nested_raw': metrics_basic(y_pre, oof_nested),
                'cal': metrics_basic(y_pre, oof_cal),
                'platt': metrics_basic(y_pre, oof_platt),
                'gbdt_cal': metrics_basic(y_pre, oof_gbdt_cal),
            },
            'test_metrics': {
                'p3_cal': metrics_basic(y_te, p3_te),
                'p5_cal': metrics_basic(y_te, p5_te),
                'p6_2yr_cal': metrics_basic(y_te, te_2yr_cal),
                'p6_bag_cal': metrics_basic(y_te, te_bag_cal),
                'p6_f3_cal': metrics_basic(y_te, te_f3_cal),
                'p6_hyb_cal': metrics_basic(y_te, te_hyb_cal),
                'p6_hyb_platt': metrics_basic(y_te, te_hyb_platt),
                'p6_hyb_gbdt_cal': metrics_basic(y_te, te_hyb_gbdt_cal),
            },
            'boot_exact_tie_grouped': boot_comps,
            'runtime_s': float(time.time() - tt),
        }

        print(f"  >> OPT W: { {k: round(v, 3) for k, v in w_opt.items()} }", flush=True)
        print(f"  >> BEST SMOOTH CAL (LOYO 2021-2023): {best_cal} | OOF LL={cal_bench_f3[best_cal]['loyo_oof']['log_loss']:.5f} PR={cal_bench_f3[best_cal]['loyo_oof']['pr_auc']:.4f}", flush=True)
        print(f"  >> TEST PR/ROC/LL: P3={average_precision_score(y_te,p3_te):.4f} | P5={average_precision_score(y_te,p5_te):.4f} | P6_2yr={average_precision_score(y_te,te_2yr_cal):.4f} | P6_BAG={average_precision_score(y_te,te_bag_cal):.4f} | P6_F3={average_precision_score(y_te,te_f3_cal):.4f} | P6_HYB={average_precision_score(y_te,te_hyb_cal):.4f}/{roc_auc_score(y_te,te_hyb_cal):.4f}/{log_loss(y_te,te_hyb_cal):.5f}", flush=True)
        for ck, bv in boot_comps.items():
            if ck in ('P6_hyb_cal_vs_P3_cal', 'P6_hyb_cal_vs_P5_cal', 'P6_hyb_cal_vs_P6_2yr'):
                print(f"     {ck:22s}: dPR={bv['bm']:+.4f} [{bv['lo']:+.4f}, {bv['hi']:+.4f}] P={bv['p']:.3f} | dROC={bv['rm']:+.4f} P={bv['rp']:.3f}", flush=True)

    np.savez_compressed(P6_CACHE / 'preds_p6.npz', **preds_store)
    summary['runtime_s'] = float(time.time() - t0)
    with open(P6_CACHE / 'step1_loyo_ensemble.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved preds_p6.npz & step1_loyo_ensemble.json in {time.time()-t0:.1f}s", flush=True)


if __name__ == '__main__':
    main()
