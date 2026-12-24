"""Focused MRMS Radar Rotation Experiment (Oct 15 2020 - Dec 31 2021 -> 2022-2023 y_1_2h validation).

Evaluates strictly apples-to-apples on the 2022-2023 active-hour overlap (all 204 y_1_2h-positive hours +
200 stratified random non-y_1_2h active hours), reporting BOTH:
  - Inverse-probability-weighted (IPW) metrics matching the full 3,349-hour active validation population
  - Raw unweighted subset metrics

Strictly keeps 2024-2025 LOCKED.
"""
import os
import importlib, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, os.environ.get("TORCAST_WORKSPACE", ".") + "/phase1/scripts")
from feature_builder import SurfaceFeatureStore
sys.path.insert(0, os.environ.get("TORCAST_WORKSPACE", ".") + "/phase1b/scripts")
p1b = importlib.import_module("06_train_and_validate_1b")

P1_DATA = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1/data"
CACHE = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1b/cache"
METRIC_DIR = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1b/metrics"
OUT_JSON = METRIC_DIR / "metrics_mrms_focused_2022_2023.json"
RNG_SEED = 42

def weighted_pod_at_top_pct(p, y, w, pct=1.0):
    order = np.argsort(-p)
    w_ord = w[order]
    cum_w = np.cumsum(w_ord)
    cutoff = (pct / 100.0) * w_ord.sum()
    k = int(np.searchsorted(cum_w, cutoff, side="right"))
    k = max(k, 1)
    tp = float(np.sum(y[order[:k]] * w[order[:k]]))
    tot_pos = float(np.sum(y * w))
    return tp / max(tot_pos, 1e-12)

def eval_block(name, p, y, w):
    ap_w = float(average_precision_score(y, p, sample_weight=w))
    roc_w = float(roc_auc_score(y, p, sample_weight=w))
    base_w = float(np.sum(y * w) / np.sum(w))
    pod1_w = weighted_pod_at_top_pct(p, y, w, 1.0)
    pod05_w = weighted_pod_at_top_pct(p, y, w, 0.5)
    ap_u = float(average_precision_score(y, p))
    roc_u = float(roc_auc_score(y, p))
    return {
        "model": name,
        "ipw_pr_auc": round(ap_w, 6),
        "ipw_pr_auc_lift": round(ap_w / max(base_w, 1e-12), 2),
        "ipw_roc_auc": round(roc_w, 5),
        "ipw_pod_top0_5pct": round(100.0 * pod05_w, 2),
        "ipw_pod_top1_0pct": round(100.0 * pod1_w, 2),
        "unweighted_pr_auc": round(ap_u, 6),
        "unweighted_roc_auc": round(roc_u, 5),
    }

def main():
    t0 = time.time()
    lab = np.load(P1_DATA / "labels_matrix_2015_2025.npz")
    y12_all = lab["y_1_2h"]
    hours = pd.date_range("2015-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz="UTC")
    years = hours.year.to_numpy()
    val_h_all = np.where((years >= 2022) & (years <= 2023))[0]
    assert int(hours[val_h_all].year.max()) <= 2023, "LOCKED TEST SET VIOLATION!"

    vp1a = np.load(P1_DATA / "val_predictions_2022_2023.npz")
    vp1b = np.load(CACHE / "val_predictions_1b_2022_2023.npz")
    hr = np.load(CACHE / "hrrr_features_7k.npz", allow_pickle=True)
    mr = np.load(CACHE / "mrms_focused_2020_2023.npz", allow_pickle=True)
    mr_cov = json.loads((CACHE / "mrms_focused_coverage.json").read_text())

    h_map = {int(h): i for i, h in enumerate(hr["hour_idx"])}
    h_ok = hr["ok_mask"]
    m_map = {int(h): i for i, h in enumerate(mr["hour_idx"])}
    m_ok = mr["ok_mask"]

    H_raw = hr["features"]
    E_raw, e_names = p1b.engineer_hrrr_extras(H_raw, hr["feature_names"].tolist())
    H_full = np.concatenate([H_raw, E_raw], axis=-1).astype(np.float32)
    M_raw = mr["features"].astype(np.float32)
    m_names = mr["feature_names"].tolist()
    del H_raw, E_raw

    # Check coverage by split
    def ok_both(arr):
        return np.array([int(h) for h in arr if int(h) in m_map and m_ok[m_map[int(h)]] and int(h) in h_map and h_ok[h_map[int(h)]]], dtype=np.int32)

    tr_pos = ok_both(mr["tr_pos_hours"])
    tr_neg = ok_both(mr["tr_neg_hours"])
    tr_hrs = np.sort(np.concatenate([tr_pos, tr_neg]))

    va_pos = ok_both(mr["val_y12_pos_hours"])
    va_neg_22 = ok_both(mr["val_neg_samp_2022"])
    va_neg_23 = ok_both(mr["val_neg_samp_2023"])
    va_hrs = np.sort(np.concatenate([va_pos, va_neg_22, va_neg_23]))

    pop_neg_22 = int(mr["pop_neg_2022"][0])
    pop_neg_23 = int(mr["pop_neg_2023"][0])
    w_neg_22 = pop_neg_22 / len(va_neg_22)
    w_neg_23 = pop_neg_23 / len(va_neg_23)

    va_pos_set = set(va_pos.tolist())
    va_n22_set = set(va_neg_22.tolist())
    va_h_weights = np.array([
        1.0 if int(h) in va_pos_set else (w_neg_22 if int(h) in va_n22_set else w_neg_23)
        for h in va_hrs
    ], dtype=np.float64)
    va_w = np.repeat(va_h_weights, 263)

    # Train weights (pos=1.0, neg=~5.18 matching active-hour sampling manifest)
    tr_pos_set = set(tr_pos.tolist())
    tr_w = np.repeat(np.array([1.0 if int(h) in tr_pos_set else 5.18 for h in tr_hrs], dtype=np.float64), 263)

    print(f"MRMS+HRRR overlap: train={len(tr_hrs)} hrs (pos={len(tr_pos)}, neg={len(tr_neg)}) | val={len(va_hrs)} hrs (pos={len(va_pos)}, neg22={len(va_neg_22)}, neg23={len(va_neg_23)})", flush=True)
    print(f"IPW weights: pos=1.0, neg22={w_neg_22:.3f} (pop={pop_neg_22}), neg23={w_neg_23:.3f} (pop={pop_neg_23}) -> eff pop hrs={va_h_weights.sum():.1f}", flush=True)

    # Build feature matrices
    store = SurfaceFeatureStore(P1_DATA)
    a_names = store.feature_names
    n_a, n_h, n_m = len(a_names), H_full.shape[-1], M_raw.shape[-1]
    all_names = a_names + hr["feature_names"].tolist() + e_names + m_names

    def build_mat(hrs_arr):
        X = np.empty((len(hrs_arr), 263, n_a + n_h + n_m), dtype=np.float32)
        for ti, h in enumerate(hrs_arr):
            hi = int(h)
            X[ti, :, :n_a] = store.build_block_for_hours(hi, hi + 1)[0]
            X[ti, :, n_a:n_a+n_h] = H_full[h_map[hi]]
            X[ti, :, n_a+n_h:] = M_raw[m_map[hi]]
        return X.reshape(-1, n_a + n_h + n_m)

    X_tr = build_mat(tr_hrs)
    X_va = build_mat(va_hrs)
    y_tr = y12_all[tr_hrs].reshape(-1).astype(np.uint8)
    y_va = y12_all[va_hrs].reshape(-1).astype(np.uint8)
    ipw_base = float(np.sum(y_va * va_w) / np.sum(va_w))
    print(f"y_1_2h: train_pos={int(y_tr.sum())}/{len(y_tr)} | val_pos={int(y_va.sum())}/{len(y_va)} (IPW active base rate={ipw_base:.6f})", flush=True)

    # Slice indices
    idx_asos = np.arange(0, n_a)
    idx_ah = np.arange(0, n_a + n_h)
    idx_am = np.concatenate([np.arange(0, n_a), np.arange(n_a + n_h, n_a + n_h + n_m)])
    idx_ahm = np.arange(0, n_a + n_h + n_m)

    lgb_params = dict(
        objective="binary", metric="average_precision", n_estimators=220,
        learning_rate=0.04, num_leaves=23, min_child_samples=60,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.6,
        reg_alpha=2.0, reg_lambda=10.0, random_state=RNG_SEED, n_jobs=8, verbose=-1,
    )

    def fit_pred(cols, label):
        clf = lgb.LGBMClassifier(**lgb_params)
        clf.fit(X_tr[:, cols], y_tr, sample_weight=tr_w)
        p = clf.predict_proba(X_va[:, cols])[:, 1]
        gain = clf.booster_.feature_importance(importance_type="gain")
        tot_g = max(float(gain.sum()), 1e-12)
        names_sub = [all_names[i] for i in cols]
        imp = sorted(
            [{"feature": nm, "gain_pct": round(100.0 * float(g) / tot_g, 3)} for nm, g in zip(names_sub, gain)],
            key=lambda x: -x["gain_pct"]
        )
        return p, imp, clf

    # Reference full-7yr models on the EXACT same va_hrs
    v_loc = va_hrs - val_h_all[0]
    p_1a_7yr = vp1a["y_1_2h_lgb"][v_loc].reshape(-1).astype(np.float64)
    p_1b_7yr = vp1b["y_1_2h_1b"][v_loc].reshape(-1).astype(np.float64)

    # 14.5-month apples-to-apples models
    p_a_14m, imp_a, _ = fit_pred(idx_asos, "ASOS_only_14m")
    p_am_14m, imp_am, _ = fit_pred(idx_am, "ASOS_MRMS_14m")
    p_ah_14m, imp_ah, _ = fit_pred(idx_ah, "ASOS_HRRR_14m")
    p_ahm_14m, imp_ahm, _ = fit_pred(idx_ahm, "ASOS_HRRR_MRMS_14m")

    # Also test MRMS-only (pure radar rotation + reflectivity + upstream)
    idx_m_only = np.arange(n_a + n_h, n_a + n_h + n_m)
    p_m_14m, imp_m, _ = fit_pred(idx_m_only, "MRMS_only_14m")

    # Also test quick raw unweighted-fit sensitivity for AH vs AHM (checking robustness)
    clf_ah_u = lgb.LGBMClassifier(**lgb_params); clf_ah_u.fit(X_tr[:, idx_ah], y_tr)
    p_ah_u = clf_ah_u.predict_proba(X_va[:, idx_ah])[:, 1]
    clf_ahm_u = lgb.LGBMClassifier(**lgb_params); clf_ahm_u.fit(X_tr[:, idx_ahm], y_tr)
    p_ahm_u = clf_ahm_u.predict_proba(X_va[:, idx_ahm])[:, 1]

    # Simple rank/logit blend sanity check: 7-yr Phase 1b + 14m MRMS-only or AHM?
    def logit(p):
        pc = np.clip(p, 1e-6, 1.0 - 1e-6)
        return np.log(pc / (1.0 - pc))
    # Just evaluate MRMS signal correlations cleanly without tuning weights on val
    results = [
        eval_block("Phase1a_7yr_ASOS_ref", p_1a_7yr, y_va, va_w),
        eval_block("Phase1b_7yr_HRRR_iso_ref", p_1b_7yr, y_va, va_w),
        eval_block("ASOS_only_14mo", p_a_14m, y_va, va_w),
        eval_block("MRMS_only_14mo", p_m_14m, y_va, va_w),
        eval_block("ASOS_plus_MRMS_14mo", p_am_14m, y_va, va_w),
        eval_block("ASOS_plus_HRRR_14mo", p_ah_14m, y_va, va_w),
        eval_block("ASOS_plus_HRRR_plus_MRMS_14mo", p_ahm_14m, y_va, va_w),
    ]
    unw_sens = {
        "ASOS_plus_HRRR_14mo_unwfit": eval_block("AH_unwfit", p_ah_u, y_va, va_w),
        "ASOS_plus_HRRR_plus_MRMS_14mo_unwfit": eval_block("AHM_unwfit", p_ahm_u, y_va, va_w),
    }

    ap_ah = next(r["ipw_pr_auc"] for r in results if r["model"] == "ASOS_plus_HRRR_14mo")
    ap_ahm = next(r["ipw_pr_auc"] for r in results if r["model"] == "ASOS_plus_HRRR_plus_MRMS_14mo")
    ap_a = next(r["ipw_pr_auc"] for r in results if r["model"] == "ASOS_only_14mo")
    ap_am = next(r["ipw_pr_auc"] for r in results if r["model"] == "ASOS_plus_MRMS_14mo")

    # Feature importance summary for AHM
    mrms_set = set(m_names)
    mrms_total_gain = sum(x["gain_pct"] for x in imp_ahm if x["feature"] in mrms_set)
    top_mrms = [x for x in imp_ahm if x["feature"] in mrms_set][:10]

    # Rolling Fork MRMS diagnostic snapshot (2023-03-24 23Z, 2023-03-25 00Z, 01Z)
    grid = pd.read_parquet(P1_DATA / "grid_cells.parquet").sort_values("cell_id").reset_index(drop=True)
    rf_idx = int(grid.index[grid["cell_id"] == "G_07_01"][0])
    rf_mrms = {}
    for h_rf in mr["rf_case_hours"]:
        hi = int(h_rf)
        ts_s = str(hours[hi])
        if hi in m_map and m_ok[m_map[hi]]:
            vec = M_raw[m_map[hi], rf_idx]
            rf_mrms[ts_s] = {
                "G_07_01_rot02_max": round(float(vec[0]), 2),
                "G_07_01_rotml_max": round(float(vec[4]), 2),
                "G_07_01_refc_max": round(float(vec[7]), 2),
                "W120_rot02_max": round(float(vec[12]), 2),
                "W120_refc_max": round(float(vec[14]), 2),
                "SW120_rot02_max": round(float(vec[16]), 2),
                "SW120_refc_max": round(float(vec[18]), 2),
                "domain_max_rot02": round(float(np.nanmax(M_raw[m_map[hi], :, 0])), 2),
                "domain_max_refc": round(float(np.nanmax(M_raw[m_map[hi], :, 7])), 2),
            }

    # Check data quality (fraction of MRMS features that are NaN or <= -10)
    m_sub = M_raw[np.array([m_map[int(h)] for h in va_hrs])]
    refc_all_neg10_hrs = int(np.sum(np.nanmax(m_sub[:, :, 7], axis=1) <= -9.9))
    rot02_nan_pct = round(100.0 * float(np.isnan(m_sub[:, :, 0]).mean()), 2)

    out = {
        "mrms_fetch_coverage": {k: v for k, v in mr_cov.items() if k != "feature_names"},
        "overlap_train_hrs": int(len(tr_hrs)),
        "overlap_train_pos_hrs": int(len(tr_pos)),
        "overlap_train_neg_hrs": int(len(tr_neg)),
        "overlap_val_hrs": int(len(va_hrs)),
        "overlap_val_pos_hrs": int(len(va_pos)),
        "overlap_val_neg22_hrs": int(len(va_neg_22)),
        "overlap_val_neg23_hrs": int(len(va_neg_23)),
        "ipw_weights": {"pos": 1.0, "neg_2022": round(w_neg_22, 3), "neg_2023": round(w_neg_23, 3), "eff_pop_active_hrs": round(float(va_h_weights.sum()), 1)},
        "val_y12_pos_cell_hours": int(y_va.sum()),
        "val_total_cell_hours": int(len(y_va)),
        "ipw_active_base_rate": round(ipw_base, 6),
        "data_quality_val": {"refc_all_neg10_hrs": refc_all_neg10_hrs, "rot02_cell_nan_pct": rot02_nan_pct},
        "results_y_1_2h": results,
        "unweighted_fit_sensitivity": unw_sens,
        "deltas_ipw_pr_auc": {
            "mrms_over_asos_pct": round(100.0 * (ap_am - ap_a) / max(ap_a, 1e-12), 2),
            "mrms_over_asos_hrrr_pct": round(100.0 * (ap_ahm - ap_ah) / max(ap_ah, 1e-12), 2),
        },
        "mrms_total_gain_pct_in_ahm": round(mrms_total_gain, 2),
        "top_mrms_features_in_ahm": top_mrms,
        "top_15_features_in_ahm": imp_ahm[:15],
        "rolling_fork_mrms_snapshot": rf_mrms,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print("\n=== MRMS FOCUSED y_1_2h RESULTS (IPW active-hour population) ===")
    for r in results:
        print(f"  {r['model']:30s} | IPW PR-AUC={r['ipw_pr_auc']:.5f} ({r['ipw_pr_auc_lift']:6.1f}x) | ROC={r['ipw_roc_auc']:.4f} | POD@1%={r['ipw_pod_top1_0pct']:5.1f}% | Unw AP={r['unweighted_pr_auc']:.5f}")
    print(f"  MRMS over ASOS (14mo):      {out['deltas_ipw_pr_auc']['mrms_over_asos_pct']:+.2f}%")
    print(f"  MRMS over ASOS+HRRR (14mo): {out['deltas_ipw_pr_auc']['mrms_over_asos_hrrr_pct']:+.2f}%")
    print(f"  MRMS total gain share in ASOS+HRRR+MRMS: {mrms_total_gain:.2f}%")
    print("  Top MRMS feats:", [(x['feature'], x['gain_pct']) for x in top_mrms[:6]])
    print(f"  Data quality: refc_all_neg10_hrs={refc_all_neg10_hrs}/{len(va_hrs)}, rot02_cell_nan_pct={rot02_nan_pct}%")
    print("  Unweighted-fit sensitivity:", json.dumps(unw_sens))
    print("  Rolling Fork MRMS:", json.dumps(rf_mrms, indent=2))
    print(f"Saved {OUT_JSON} in {out['elapsed_sec']}s")

if __name__ == "__main__":
    main()
