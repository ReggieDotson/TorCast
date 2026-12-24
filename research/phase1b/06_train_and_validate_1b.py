"""Phase 1b Training, Calibration Fix, Full 4.6M-Cell-Hour Validation (2022-2023), Ablation & SHAP.

Evaluates strictly on the EXACT same 4,607,760 unmodified 2022-2023 validation cell-hours as Phase 1a.
2024-2025 test set remains STRICTLY LOCKED and is NEVER touched.
"""
import os
import sys, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import lightgbm as lgb
import shap
from scipy.optimize import minimize, brentq
from scipy.special import expit, logit as sp_logit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, log_loss

sys.path.insert(0, os.environ.get("TORCAST_WORKSPACE", ".") + "/phase1/scripts")
from feature_builder import SurfaceFeatureStore

P1_DATA = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1/data"
P1_MODELS = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1/models"
P1B = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1b"
CACHE = P1B / "cache"
MODEL_DIR = P1B / "models"
METRIC_DIR = P1B / "metrics"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRIC_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = ["y_1_2h", "y_2_6h", "y_1_6h"]
RNG_SEED = 42

# ---- Feature engineering on top of 100 raw HRRR features ----
def engineer_hrrr_extras(H: np.ndarray, h_names: list[str]) -> tuple[np.ndarray, list[str]]:
    """Add 22 leak-free current-hour HRRR upstream gradients & max-upstream summaries.
    No lagged t-1/t-3 HRRR features (avoids positive-hour adjacency sampling artifact!).
    """
    idx = {n: i for i, n in enumerate(h_names)}
    def col(n):
        return H[:, :, idx[n]]
    extras = []
    enames = []
    def add(name, arr):
        extras.append(arr.astype(np.float32))
        enames.append(name)

    # Local minus upstream (positive = stronger locally; negative = stronger waiting upstream!)
    for p in ("W120", "SW120", "S120"):
        add(f"hg_stp_{p}",    col("h_stp_max")    - col(f"h_{p}_stp_max"))
        add(f"hg_mlcape_{p}", col("h_mlcape_mean") - col(f"h_{p}_mlcape_mean"))
        add(f"hg_srh1_{p}",   col("h_srh1_max")   - col(f"h_{p}_srh1_max"))
        add(f"hg_sh6_{p}",    col("h_sh6_mean")   - col(f"h_{p}_sh6_mean"))
        add(f"hg_refc_{p}",   col("h_refc_max")   - col(f"h_{p}_refc_max"))
    add("hg_refc_W240",  col("h_refc_max")   - col("h_W240_refc_max"))
    add("hg_refc_SW240", col("h_refc_max")   - col("h_SW240_refc_max"))
    add("hg_pwat_S120",  col("h_pwat_mean")  - col("h_S120_pwat_mean"))
    add("hg_mlcin_W120", col("h_mlcin_max")  - col("h_W120_mlcin_max"))
    # Max across near upstream sector (W120, SW120, S120)
    add("h_up_max_refc", np.fmax(np.fmax(col("h_W120_refc_max"), col("h_SW120_refc_max")), col("h_S120_refc_max")))
    add("h_up_max_stp",  np.fmax(np.fmax(col("h_W120_stp_max"),  col("h_SW120_stp_max")),  col("h_S120_stp_max")))
    add("h_up_max_srh1", np.fmax(np.fmax(col("h_W120_srh1_max"), col("h_SW120_srh1_max")), col("h_S120_srh1_max")))

    E = np.stack(extras, axis=-1)
    return E, enames


# ---- Calibration Suite (weighted, zero validation leakage) ----
def _w_logloss(y, p, w):
    p = np.clip(p, 1e-7, 1.0 - 1e-7)
    return float(np.sum(w * (-(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))) / np.sum(w))

def _w_brier(y, p, w):
    return float(np.sum(w * (y - p) ** 2) / np.sum(w))

def fit_calibrator(method: str, p_raw: np.ndarray, y: np.ndarray, w: np.ndarray):
    p = np.clip(p_raw.astype(np.float64), 1e-7, 1.0 - 1e-7)
    y = y.astype(np.float64)
    w = w.astype(np.float64)
    wn = w / np.sum(w)
    z = sp_logit(p)
    base = float(np.sum(wn * y))

    if method == "platt_free":
        def obj(th):
            q = expit(np.clip(th[0] * z + th[1], -30, 30))
            q = np.clip(q, 1e-9, 1.0 - 1e-9)
            return -np.sum(wn * (y * np.log(q) + (1.0 - y) * np.log(1.0 - q)))
        res = minimize(obj, [1.0, np.log(max(base, 1e-6)) - np.mean(z)], method="BFGS")
        return {"method": method, "a": float(res.x[0]), "b": float(res.x[1])}

    if method == "platt_temp":
        # Slope-capped (0.2 <= a <= 1.0) Platt scaling — prevents rare-event tail overshoot!
        def obj(th):
            a, b = th
            q = expit(np.clip(a * z + b, -30, 30))
            q = np.clip(q, 1e-9, 1.0 - 1e-9)
            # Mild L2 penalty pulling slope slightly toward 0.9 if underdetermined
            return -np.sum(wn * (y * np.log(q) + (1.0 - y) * np.log(1.0 - q))) + 1e-6 * (a - 0.9) ** 2
        res = minimize(obj, [0.9, -2.0], method="L-BFGS-B", bounds=[(0.2, 1.0), (-15.0, 5.0)])
        return {"method": method, "a": float(res.x[0]), "b": float(res.x[1])}

    if method == "prior_shift":
        # Exact analytical intercept shift keeping slope=1.0 so weighted mean matches exact base rate
        b = brentq(lambda bb: float(np.sum(wn * expit(np.clip(z + bb, -30, 30)))) - base, -20.0, 10.0)
        return {"method": method, "a": 1.0, "b": float(b)}

    if method == "beta_cal":
        # Beta calibration: a*log(p) - b*log(1-p) + c, with a,b in [0.2, 1.25] & mild L2 reg
        lp = np.log(p)
        l1p = np.log(1.0 - p)
        def obj(th):
            a, b, c = th
            q = expit(np.clip(a * lp - b * l1p + c, -30, 30))
            q = np.clip(q, 1e-9, 1.0 - 1e-9)
            reg = 1e-5 * ((a - 1.0) ** 2 + (b - 1.0) ** 2)
            return -np.sum(wn * (y * np.log(q) + (1.0 - y) * np.log(1.0 - q))) + reg
        res = minimize(obj, [0.85, 0.85, -2.0], method="L-BFGS-B", bounds=[(0.2, 1.25), (0.05, 1.25), (-15.0, 5.0)])
        return {"method": method, "a": float(res.x[0]), "b": float(res.x[1]), "c": float(res.x[2])}

    if method == "platt_reg":
        # L2-regularized Platt around a=0.9 (smooth compromise between free and capped)
        def obj(th):
            a, b = th
            q = expit(np.clip(a * z + b, -30, 30))
            q = np.clip(q, 1e-9, 1.0 - 1e-9)
            return -np.sum(wn * (y * np.log(q) + (1.0 - y) * np.log(1.0 - q))) + 2e-5 * (a - 0.85) ** 2
        res = minimize(obj, [0.9, -2.0], method="L-BFGS-B", bounds=[(0.3, 1.5), (-15.0, 5.0)])
        return {"method": method, "a": float(res.x[0]), "b": float(res.x[1])}

    if method == "isotonic":
        iso = IsotonicRegression(y_min=1e-6, y_max=0.55, out_of_bounds="clip")
        iso.fit(p, y, sample_weight=w)
        return {"method": method, "iso": iso}

    raise ValueError(method)

def apply_calibrator(cal: dict, p_raw: np.ndarray) -> np.ndarray:
    m = cal["method"]
    p = np.clip(p_raw.astype(np.float64), 1e-7, 1.0 - 1e-7)
    if m in ("platt_free", "platt_temp", "prior_shift", "platt_reg"):
        return expit(np.clip(cal["a"] * sp_logit(p) + cal["b"], -30, 30)).astype(np.float32)
    if m == "beta_cal":
        return expit(np.clip(cal["a"] * np.log(p) - cal["b"] * np.log(1.0 - p) + cal["c"], -30, 30)).astype(np.float32)
    if m == "isotonic":
        return np.clip(cal["iso"].predict(p), 1e-6, 0.55).astype(np.float32)
    raise ValueError(m)


def evaluate_full_grid(y_true: np.ndarray, p_pred: np.ndarray, brier_climo: float) -> dict:
    y = y_true.ravel().astype(np.uint8)
    p = np.clip(p_pred.ravel().astype(np.float64), 1e-9, 1.0 - 1e-9)
    n = len(y)
    n_pos = int(y.sum())
    base = n_pos / n
    ap = float(average_precision_score(y, p))
    roc = float(roc_auc_score(y, p))
    brier = float(np.mean((y - p) ** 2))
    bss_climo = 1.0 - brier / brier_climo
    mean_p = float(p.mean())
    cal_ratio = mean_p / max(base, 1e-12)
    ll = float(log_loss(y, p))

    # Thresholds at top 0.1%, 0.5%, 1.0%, 2.0%, 5.0%
    thresholds = {}
    for pct in [0.1, 0.5, 1.0, 2.0, 5.0]:
        k = max(1, int(round(n * pct / 100.0)))
        thr = float(np.partition(p, -k)[-k])
        fl = p >= thr
        tp = int(y[fl].sum())
        nf = int(fl.sum())
        pod = tp / max(n_pos, 1)
        prec = tp / max(nf, 1)
        thresholds[f"top_{pct:.1f}pct"] = {
            "threshold": round(thr, 6), "flagged": nf, "tp": tp,
            "recall_pod": round(pod, 4), "precision": round(prec, 5),
            "far": round(1.0 - prec, 4), "lift_vs_random": round(prec / max(base, 1e-12), 2),
        }

    # Quantile reliability bins (10 log-spaced / quantile-tail bins for plot)
    edges = np.array([0.0, 1e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2, 0.1, 1.01])
    bins = []
    for i in range(len(edges) - 1):
        mk = (p >= edges[i]) & (p < edges[i + 1])
        if mk.any():
            bins.append({
                "lo": float(edges[i]), "hi": float(edges[i + 1]),
                "n": int(mk.sum()), "mean_pred": float(p[mk].mean()),
                "obs_rate": float(y[mk].mean()), "n_pos": int(y[mk].sum()),
            })
    return {
        "n_rows": n, "n_pos": n_pos, "base_rate": round(base, 8),
        "pr_auc": round(ap, 6), "pr_auc_lift": round(ap / base, 2),
        "roc_auc": round(roc, 5), "brier": round(brier, 8),
        "log_loss": round(ll, 6), "bss_vs_climo": round(bss_climo, 5),
        "mean_pred": round(mean_p, 8), "calib_ratio": round(cal_ratio, 3),
        "thresholds": thresholds, "reliability_bins": bins,
    }


def main():
    t0 = time.time()
    print("=== LOADING PHASE 1a + PHASE 1b DATA (2024-2025 STRICTLY LOCKED!) ===", flush=True)
    lab = np.load(P1_DATA / "labels_matrix_2015_2025.npz")
    hours = pd.date_range("2015-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz="UTC")
    years = hours.year.to_numpy()
    valid_h = lab["valid_horizon"].astype(bool)
    val_h_all = np.where((years >= 2022) & (years <= 2023) & valid_h)[0]
    assert len(val_h_all) == 17520

    vp = np.load(P1_DATA / "val_predictions_2022_2023.npz")
    man = np.load(CACHE / "active_hours_manifest.npz")
    man_meta = json.loads((CACHE / "active_hours_manifest.json").read_text())
    hr = np.load(CACHE / "hrrr_features_7k.npz", allow_pickle=True)
    h_idx_map = {int(h): i for i, h in enumerate(hr["hour_idx"])}
    h_ok = hr["ok_mask"]
    h_names = hr["feature_names"].tolist()
    H_raw = hr["features"]  # (7113, 263, 100)
    assert int(hours[hr["hour_idx"]].year.max()) <= 2023, "LOCKED TEST VIOLATION!"

    # Engineer 22 HRRR physics / upstream-gradient features
    E_raw, e_names = engineer_hrrr_extras(H_raw, h_names)
    H_full = np.concatenate([H_raw, E_raw], axis=-1).astype(np.float32)  # (7113, 263, 122)
    del H_raw, E_raw

    # Map train pull hours & val active hours
    tr_pos_hrs = man["tr_active_pos_hours"]
    tr_neg_hrs = man["tr_sampled_neg_hours"]
    tr_neg_pop_hrs = man["tr_active_neg_pop_hours"]
    val_act_hrs = man["val_active_hours"]

    # Filter train to hours with valid HRRR fetch & recompute exact year-wise neg weights
    tr_pos_ok = np.array([int(h) for h in tr_pos_hrs if h_ok[h_idx_map[int(h)]]], dtype=np.int32)
    tr_neg_ok = np.array([int(h) for h in tr_neg_hrs if h_ok[h_idx_map[int(h)]]], dtype=np.int32)
    val_act_ok = np.array([int(h) for h in val_act_hrs if h_ok[h_idx_map[int(h)]]], dtype=np.int32)
    val_act_miss = np.array([int(h) for h in val_act_hrs if not h_ok[h_idx_map[int(h)]]], dtype=np.int32)

    print(f"  Train active pos hours: {len(tr_pos_ok)}/{len(tr_pos_hrs)} ok ({100*len(tr_pos_ok)/len(tr_pos_hrs):.2f}%)")
    print(f"  Train active neg hours: {len(tr_neg_ok)}/{len(tr_neg_hrs)} ok ({100*len(tr_neg_ok)/len(tr_neg_hrs):.2f}%)")
    print(f"  Val active hours:       {len(val_act_ok)}/{len(val_act_hrs)} ok ({100*len(val_act_ok)/len(val_act_hrs):.2f}%), fallback to 1a: {len(val_act_miss)} hrs")

    # Estimate population active-neg hours with valid HRRR per year (for unbiased weights!)
    neg_w_by_yr = {}
    for y in range(2015, 2022):
        pop_y = int((years[tr_neg_pop_hrs] == y).sum())
        samp_tot_y = int((years[tr_neg_hrs] == y).sum())
        samp_ok_y = int((years[tr_neg_ok] == y).sum())
        # Unbiased HT weight assuming missing HRRR is MCAR within year:
        neg_w_by_yr[y] = float(pop_y) / float(samp_ok_y)
    tr_hrs_ok = np.sort(np.concatenate([tr_pos_ok, tr_neg_ok]))
    pos_set = set(int(h) for h in tr_pos_ok)
    tr_hw = np.array([1.0 if int(h) in pos_set else neg_w_by_yr[int(years[int(h)])] for h in tr_hrs_ok], dtype=np.float32)

    # Build Phase 1a ASOS surface features for all tr_hrs_ok & val_act_ok
    print("Building Phase 1a + HRRR combined tensors...", flush=True)
    store = SurfaceFeatureStore(P1_DATA)
    a_names = store.feature_names
    n_a = len(a_names)
    n_h = len(h_names)
    n_e = len(e_names)
    all_names = a_names + h_names + e_names
    print(f"  Features: Phase1a={n_a}, HRRR_raw={n_h}, HRRR_grad={n_e}, TOTAL={len(all_names)}", flush=True)

    def build_matrix(hrs_arr):
        T = len(hrs_arr)
        X = np.empty((T, 263, len(all_names)), dtype=np.float32)
        for ti, h in enumerate(hrs_arr):
            hi = int(h)
            X[ti, :, :n_a] = store.build_block_for_hours(hi, hi + 1)[0]
            X[ti, :, n_a:] = H_full[h_idx_map[hi]]
        return X

    t1 = time.time()
    X_tr_3d = build_matrix(tr_hrs_ok)
    X_tr = X_tr_3d.reshape(-1, len(all_names))
    tr_yr_row = np.repeat(years[tr_hrs_ok], 263)
    tr_w_row = np.repeat(tr_hw, 263).astype(np.float64)
    y_tr = {hz: lab[hz][tr_hrs_ok].reshape(-1).astype(np.uint8) for hz in HORIZONS}
    print(f"  X_tr: {X_tr.shape} (mem={X_tr.nbytes/1e9:.2f} GB) in {time.time()-t1:.1f}s", flush=True)
    del X_tr_3d

    t2 = time.time()
    X_va_3d = build_matrix(val_act_ok)
    X_va = X_va_3d.reshape(-1, len(all_names))
    print(f"  X_va: {X_va.shape} (mem={X_va.nbytes/1e9:.2f} GB) in {time.time()-t2:.1f}s", flush=True)
    del X_va_3d

    # Index masks for ablation
    idx_1a_only = np.arange(0, n_a)
    idx_1b_local = np.arange(0, n_a + 34)  # ASOS + local 34 HRRR features (no upstream HRRR)
    idx_1b_full = np.arange(0, len(all_names))

    # Ground-truth full 2022-2023 validation matrices (4,607,760 cell-hours)
    y_va_full = {hz: lab[hz][val_h_all] for hz in HORIZONS}
    val_act_ok_local = val_act_ok - val_h_all[0]
    val_act_miss_local = val_act_miss - val_h_all[0]

    # Save exact Phase 1a baseline metrics for apples-to-apples comparison
    p1a_metrics = {}
    brier_climo = {}
    for hz in HORIZONS:
        bc = float(np.mean((y_va_full[hz].ravel() - vp[f"{hz}_climo"].ravel()) ** 2))
        brier_climo[hz] = bc
        p1a_metrics[hz] = evaluate_full_grid(y_va_full[hz], vp[f"{hz}_lgb"], bc)
        p1a_metrics[f"{hz}_climo"] = evaluate_full_grid(y_va_full[hz], vp[f"{hz}_climo"], bc)
        print(f"  [Check 1a] {hz}: PR-AUC={p1a_metrics[hz]['pr_auc']:.6f} BSS={p1a_metrics[hz]['bss_vs_climo']:+.5f} cal={p1a_metrics[hz]['calib_ratio']:.3f}")

    # LightGBM config (slightly deeper regularization for 328 features on ~950k rows)
    lgb_params = dict(
        objective="binary",
        metric="average_precision",
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=100,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.6,
        reg_alpha=1.5,
        reg_lambda=8.0,
        random_state=RNG_SEED,
        n_jobs=8,
        verbose=-1,
    )

    CAL_METHODS = ["platt_free", "platt_temp", "prior_shift", "platt_reg", "beta_cal", "isotonic"]

    results_1b = {}
    cal_diag = {}
    oof_store = {}
    va_preds_save = {"val_hours_utc": vp["val_hours_utc"]}
    gain_tops = {}
    shap_top_y16 = None
    shap_top_y12 = None

    # ---- Step A: Also check fixing Phase 1a calibration strictly via 2015-2021 OOF! ----
    print("\n=== STEP A: RECALIBRATING PHASE 1a (isolating calibration fix vs HRRR gain) ===", flush=True)
    p1a_recal_metrics = {}
    p1a_recal_cal = {}
    for hz in HORIZONS:
        # Load Phase 1a trained model & OOF-style re-score? Better: use year-blocked OOF on our exact active-gate train hours!
        y = y_tr[hz]
        uniq_yrs = sorted(np.unique(tr_yr_row))
        oof_1a = np.zeros(len(y), dtype=np.float64)
        for vy in uniq_yrs:
            m_va = tr_yr_row == vy
            m_tr = ~m_va
            # Use original Phase 1a hyperparameters so it's faithful
            c = lgb.LGBMClassifier(
                objective="binary", metric="average_precision", n_estimators=600,
                learning_rate=0.04, num_leaves=31, min_child_samples=80,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                reg_alpha=1.0, reg_lambda=5.0, random_state=RNG_SEED, n_jobs=8, verbose=-1
            )
            c.fit(X_tr[m_tr][:, idx_1a_only], y[m_tr], eval_set=[(X_tr[m_va][:, idx_1a_only], y[m_va])],
                  callbacks=[lgb.early_stopping(40, verbose=False)])
            oof_1a[m_va] = c.predict_proba(X_tr[m_va][:, idx_1a_only])[:, 1]
        # Score original Phase 1a model's raw uncalibrated prob on val? We only saved calibrated y_*_lgb;
        # we can invert Phase 1a's known Platt(a,b) cleanly to get exact raw Phase 1a probability!
        p1m = json.loads((P1_MODELS / "metrics_2022_2023.json").read_text())
        oa = p1m["oof_train"][hz]["platt_a"]
        ob = p1m["oof_train"][hz]["platt_b"]
        # Pick best calibrator strictly via nested LOYO CV on 2015-2021 OOF oof_1a!
        best_m, best_brier = None, 1e9
        for cm in CAL_METHODS:
            pb_list, yb_list, wb_list = [], [], []
            for vy in uniq_yrs:
                mv = tr_yr_row == vy
                mt = ~mv
                cc = fit_calibrator(cm, oof_1a[mt], y[mt], tr_w_row[mt])
                pb_list.append(apply_calibrator(cc, oof_1a[mv]))
                yb_list.append(y[mv]); wb_list.append(tr_w_row[mv])
            b_oof = _w_brier(np.concatenate(yb_list), np.concatenate(pb_list), np.concatenate(wb_list))
            if b_oof < best_brier:
                best_brier = b_oof; best_m = cm
        cal_obj = fit_calibrator(best_m, oof_1a, y, tr_w_row)
        p1a_recal_cal[hz] = best_m
        # Invert Phase 1a Platt on val -> apply new calibrator fit on exact Phase 1a's own OOF logit scale?
        # Even cleaner: load saved Phase 1a model directly for exact raw prob on val active hours, recalibrate with Phase 1a active-gate OOF!
        p1_bundle = joblib.load(P1_MODELS / f"models_{hz}.joblib")
        p1_raw_va_act = p1_bundle["lgb"].predict_proba(X_va[:, idx_1a_only])[:, 1]
        # Keep non-active hours unchanged (tiny probs < 0.0012)
        p_full = vp[f"{hz}_lgb"].copy()
        p_full[val_act_ok_local] = apply_calibrator(cal_obj, p1_raw_va_act).reshape(len(val_act_ok_local), 263)
        p1a_recal_metrics[hz] = evaluate_full_grid(y_va_full[hz], p_full, brier_climo[hz])
        print(f"  Phase 1a recal [{hz}] (LOYO best={best_m}): PR-AUC={p1a_recal_metrics[hz]['pr_auc']:.6f} BSS={p1a_recal_metrics[hz]['bss_vs_climo']:+.5f} cal={p1a_recal_metrics[hz]['calib_ratio']:.3f}", flush=True)

    # ---- Step B: Train Phase 1b FULL models (328 features) for all 3 horizons ----
    for hz in HORIZONS:
        print(f"\n=== STEP B: TRAINING PHASE 1b FULL [{hz}] (328 features, pos={int(y_tr[hz].sum())}) ===", flush=True)
        y = y_tr[hz]
        uniq_yrs = sorted(np.unique(tr_yr_row))
        oof_raw = np.zeros(len(y), dtype=np.float64)
        best_iters = []
        for vy in uniq_yrs:
            m_va = tr_yr_row == vy
            m_tr = ~m_va
            clf_cv = lgb.LGBMClassifier(**{**lgb_params, "n_estimators": 900})
            clf_cv.fit(
                X_tr[m_tr], y[m_tr],
                eval_set=[(X_tr[m_va], y[m_va])],
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
            oof_raw[m_va] = clf_cv.predict_proba(X_tr[m_va])[:, 1]
            best_iters.append(int(clf_cv.best_iteration_ or 200))

        n_trees = max(120, min(700, int(np.median(best_iters))))
        oof_ap = float(average_precision_score(y, oof_raw, sample_weight=tr_w_row))
        print(f"  7-yr OOF weighted PR-AUC={oof_ap:.5f} | trees={n_trees} (cv={best_iters})", flush=True)

        # Nested LOYO CV comparison of all 6 calibrators (STRICTLY on 2015-2021!)
        cal_cv_rows = {}
        for cm in CAL_METHODS:
            pb_list, yb_list, wb_list = [], [], []
            for vy in uniq_yrs:
                mv = tr_yr_row == vy
                mt = ~mv
                cc = fit_calibrator(cm, oof_raw[mt], y[mt], tr_w_row[mt])
                pb_list.append(apply_calibrator(cc, oof_raw[mv]))
                yb_list.append(y[mv]); wb_list.append(tr_w_row[mv])
            p_cat = np.concatenate(pb_list)
            y_cat = np.concatenate(yb_list)
            w_cat = np.concatenate(wb_list)
            b_oof = _w_brier(y_cat, p_cat, w_cat)
            ll_oof = _w_logloss(y_cat, p_cat, w_cat)
            cal_r = float(np.sum(w_cat * p_cat) / max(np.sum(w_cat * y_cat), 1e-12))
            cal_cv_rows[cm] = {"oof_brier": b_oof, "oof_logloss": ll_oof, "oof_cal_ratio": round(cal_r, 3)}
            print(f"    Calibrator {cm:12s}: OOF_Brier={b_oof:.8f}  OOF_LL={ll_oof:.6f}  OOF_cal={cal_r:.3f}")

        # Pick calibrator with lowest OOF Brier (tie-break: OOF log-loss)
        best_cal_name = min(cal_cv_rows.keys(), key=lambda k: (cal_cv_rows[k]["oof_brier"], cal_cv_rows[k]["oof_logloss"]))
        best_cal = fit_calibrator(best_cal_name, oof_raw, y, tr_w_row)
        print(f"  -> SELECTED CALIBRATOR (from 2015-2021 LOYO OOF): {best_cal_name}  params={ {k: round(v,5) for k,v in best_cal.items() if isinstance(v, float)} }", flush=True)

        # Final LightGBM fit on all 2015-2021 active hours
        clf = lgb.LGBMClassifier(**{**lgb_params, "n_estimators": n_trees})
        clf.fit(X_tr, y)
        p_va_raw = clf.predict_proba(X_va)[:, 1]

        # Score ALL calibrators on full 2022-2023 val for diagnostic table (selected one is official!)
        cal_val_diag = {}
        for cm in CAL_METHODS:
            cc = fit_calibrator(cm, oof_raw, y, tr_w_row)
            pf = vp[f"{hz}_lgb"].copy()
            pf[val_act_ok_local] = apply_calibrator(cc, p_va_raw).reshape(len(val_act_ok_local), 263)
            ev = evaluate_full_grid(y_va_full[hz], pf, brier_climo[hz])
            cal_val_diag[cm] = {
                "oof_brier": cal_cv_rows[cm]["oof_brier"],
                "oof_logloss": cal_cv_rows[cm]["oof_logloss"],
                "oof_cal_ratio": cal_cv_rows[cm]["oof_cal_ratio"],
                "val_brier": ev["brier"], "val_bss": ev["bss_vs_climo"],
                "val_logloss": ev["log_loss"], "val_cal_ratio": ev["calib_ratio"],
                "val_pr_auc": ev["pr_auc"],
            }
        cal_diag[hz] = {"selected": best_cal_name, "methods": cal_val_diag}

        # Official Phase 1b full-grid prediction (retain Phase 1a for non-gated & missing-HRRR hours)
        p_va_full = vp[f"{hz}_lgb"].copy()
        p_va_full[val_act_ok_local] = apply_calibrator(best_cal, p_va_raw).reshape(len(val_act_ok_local), 263)
        ev_full = evaluate_full_grid(y_va_full[hz], p_va_full, brier_climo[hz])
        results_1b[hz] = ev_full
        va_preds_save[f"{hz}_1b"] = p_va_full.astype(np.float32)
        va_preds_save[f"{hz}_1b_raw_active"] = p_va_raw.astype(np.float32)
        oof_store[hz] = {"oof_weighted_pr_auc": round(oof_ap, 6), "n_trees": n_trees, "cv_iters": best_iters, "selected_calibrator": best_cal_name}

        t1p = ev_full["thresholds"]["top_1.0pct"]
        print(f"  [OFFICIAL 1b VAL {hz}] PR-AUC={ev_full['pr_auc']:.6f} ({ev_full['pr_auc_lift']:.1f}x)  ROC={ev_full['roc_auc']:.5f}  BSS={ev_full['bss_vs_climo']:+.5f}  cal={ev_full['calib_ratio']:.3f}  POD@1%={100*t1p['recall_pod']:.1f}%  FAR@1%={100*t1p['far']:.1f}%", flush=True)

        # Save gain importance
        gain_imp = clf.booster_.feature_importance(importance_type="gain")
        split_imp = clf.booster_.feature_importance(importance_type="split")
        imp_df = pd.DataFrame({"feature": all_names, "gain": gain_imp, "split": split_imp}).sort_values("gain", ascending=False)
        imp_df["gain_pct"] = 100.0 * imp_df["gain"] / np.maximum(imp_df["gain"].sum(), 1e-12)
        imp_df.to_csv(MODEL_DIR / f"lgb_1b_importance_{hz}.csv", index=False)
        gain_tops[hz] = imp_df.head(20).to_dict("records")

        # Save model bundle
        joblib.dump({"lgb": clf, "calibrator": best_cal, "feature_names": all_names, "gate_thr": float(man_meta["gate_thr"])}, MODEL_DIR / f"model_1b_{hz}.joblib")

        # SHAP values on validation sample (all positives + 15k random active negatives) for y_1_6h and y_1_2h
        if hz in ("y_1_6h", "y_1_2h"):
            rng_s = np.random.default_rng(RNG_SEED)
            yva_act = y_va_full[hz][val_act_ok_local].reshape(-1)
            pos_i = np.where(yva_act > 0)[0]
            neg_i = np.where(yva_act == 0)[0]
            pick_neg = rng_s.choice(neg_i, size=min(15000, len(neg_i)), replace=False)
            s_idx = np.concatenate([pos_i, pick_neg])
            expl = shap.TreeExplainer(clf)
            sv = expl.shap_values(X_va[s_idx])
            if isinstance(sv, list):
                sv = sv[1]
            abs_all = np.mean(np.abs(sv), axis=0)
            abs_pos = np.mean(np.abs(sv[:len(pos_i)]), axis=0)
            sgn_pos = np.mean(sv[:len(pos_i)], axis=0)
            sdf = pd.DataFrame({
                "feature": all_names,
                "mean_abs_shap": abs_all,
                "mean_abs_shap_pos": abs_pos,
                "mean_shap_pos": sgn_pos,
            }).sort_values("mean_abs_shap", ascending=False)
            sdf.to_csv(MODEL_DIR / f"lgb_1b_shap_{hz}_val.csv", index=False)
            if hz == "y_1_6h":
                shap_top_y16 = sdf.head(25).to_dict("records")
            else:
                shap_top_y12 = sdf.head(25).to_dict("records")

    # ---- Step C: Clean Ablation (ASOS+HRRR local only, no upstream HRRR) on y_1_6h and y_1_2h ----
    print("\n=== STEP C: ABLATION (Phase 1b-local = ASOS + HRRR local 34 only, NO upstream HRRR) ===", flush=True)
    ablation = {}
    for hz in ("y_1_2h", "y_1_6h"):
        y = y_tr[hz]
        uniq_yrs = sorted(np.unique(tr_yr_row))
        oof_loc = np.zeros(len(y), dtype=np.float64)
        best_iters = []
        for vy in uniq_yrs:
            mv = tr_yr_row == vy
            mt = ~mv
            cc = lgb.LGBMClassifier(**{**lgb_params, "n_estimators": 900})
            cc.fit(X_tr[mt][:, idx_1b_local], y[mt], eval_set=[(X_tr[mv][:, idx_1b_local], y[mv])],
                   callbacks=[lgb.early_stopping(50, verbose=False)])
            oof_loc[mv] = cc.predict_proba(X_tr[mv][:, idx_1b_local])[:, 1]
            best_iters.append(int(cc.best_iteration_ or 200))
        nt = max(120, min(700, int(np.median(best_iters))))
        cal_name = oof_store[hz]["selected_calibrator"]
        cal_loc = fit_calibrator(cal_name, oof_loc, y, tr_w_row)
        c_full = lgb.LGBMClassifier(**{**lgb_params, "n_estimators": nt})
        c_full.fit(X_tr[:, idx_1b_local], y)
        p_va_loc = vp[f"{hz}_lgb"].copy()
        p_va_loc[val_act_ok_local] = apply_calibrator(cal_loc, c_full.predict_proba(X_va[:, idx_1b_local])[:, 1]).reshape(len(val_act_ok_local), 263)
        ev_loc = evaluate_full_grid(y_va_full[hz], p_va_loc, brier_climo[hz])
        ablation[hz] = {
            "phase1a_original": {k: p1a_metrics[hz][k] for k in ("pr_auc", "pr_auc_lift", "roc_auc", "brier", "bss_vs_climo", "calib_ratio")},
            "phase1a_recalibrated": {k: p1a_recal_metrics[hz][k] for k in ("pr_auc", "pr_auc_lift", "roc_auc", "brier", "bss_vs_climo", "calib_ratio")},
            "phase1b_local_hrrr_only": {k: ev_loc[k] for k in ("pr_auc", "pr_auc_lift", "roc_auc", "brier", "bss_vs_climo", "calib_ratio")},
            "phase1b_full_with_upstream_hrrr": {k: results_1b[hz][k] for k in ("pr_auc", "pr_auc_lift", "roc_auc", "brier", "bss_vs_climo", "calib_ratio")},
        }
        print(f"  [{hz}] 1a_orig={p1a_metrics[hz]['pr_auc']:.5f} -> 1b_local={ev_loc['pr_auc']:.5f} -> 1b_full={results_1b[hz]['pr_auc']:.5f}")

    # Save full validation predictions for plots & case study
    va_preds_save["val_active_ok_local"] = val_act_ok_local.astype(np.int32)
    np.savez_compressed(CACHE / "val_predictions_1b_2022_2023.npz", **va_preds_save)

    # Save Rolling Fork Mar 24, 2023 23:00 UTC case comparison stats
    grid = pd.read_parquet(P1_DATA / "grid_cells.parquet").sort_values("cell_id").reset_index(drop=True)
    vh = pd.to_datetime(vp["val_hours_utc"], unit="ns", utc=True)
    rf_i = int(np.where(vh == pd.Timestamp("2023-03-24 23:00:00+00:00"))[0][0])
    p1a_rf = vp["y_1_6h_lgb"][rf_i]
    p1b_rf = va_preds_save["y_1_6h_1b"][rf_i]
    y_rf = y_va_full["y_1_6h"][rf_i]
    torn = pd.read_parquet(P1_DATA / "tornado_events_2015_2025.parquet")
    t_col = "time_utc" if "time_utc" in torn.columns else [c for c in torn.columns if "utc" in c.lower() or "time" in c.lower()][0]
    torn_win = torn[(pd.to_datetime(torn["ts_utc"], utc=True) > pd.Timestamp("2023-03-25 00:00:00+00:00")) &
                    (pd.to_datetime(torn["ts_utc"], utc=True) <= pd.Timestamp("2023-03-25 05:00:00+00:00"))]
    # Find Rolling Fork cell (32.91N, -90.88W), Amory/Monroe MS (~33.98N, -88.49W), North AL (~34.6N, -86.6W), West TN (~35.1N, -88.3W)
    def nearest_cell(lat, lon):
        d = (grid["center_lat"] - lat)**2 + (grid["center_lon"] - lon)**2
        return int(d.idxmin())
    spots = {
        "Rolling_Fork_MS_EF4": nearest_cell(32.91, -90.88),
        "Amory_MS_EF3": nearest_cell(33.98, -88.49),
        "Fayetteville_TN_area": nearest_cell(35.15, -86.57),
        "Hartselle_NorthAL": nearest_cell(34.44, -86.93),
        "Adamsville_WestTN": nearest_cell(35.23, -88.39),
        "SW_MS_warm_sector": nearest_cell(31.50, -90.50),
    }
    rk_1a = (-p1a_rf).argsort().argsort() + 1
    rk_1b = (-p1b_rf).argsort().argsort() + 1
    rf_case = {
        "issue_utc": "2023-03-24 23:00:00+00:00",
        "issue_cdt": "2023-03-24 18:00:00 CDT (UTC-5)",
        "n_pos_cells_1_6h": int(y_rf.sum()),
        "n_tornadoes_in_window": int(len(torn_win)),
        "mean_p_pos_1a": round(float(p1a_rf[y_rf > 0].mean()), 5),
        "mean_p_pos_1b": round(float(p1b_rf[y_rf > 0].mean()), 5),
        "median_rank_pos_1a": int(np.median(rk_1a[y_rf > 0])),
        "median_rank_pos_1b": int(np.median(rk_1b[y_rf > 0])),
        "top20_hits_1a": int(((rk_1a <= 20) & (y_rf > 0)).sum()),
        "top20_hits_1b": int(((rk_1b <= 20) & (y_rf > 0)).sum()),
        "top40_hits_1a": int(((rk_1a <= 40) & (y_rf > 0)).sum()),
        "top40_hits_1b": int(((rk_1b <= 40) & (y_rf > 0)).sum()),
        "spots": {
            name: {
                "cell_id": str(grid.loc[ci, "cell_id"]),
                "lat": round(float(grid.loc[ci, "center_lat"]), 3),
                "lon": round(float(grid.loc[ci, "center_lon"]), 3),
                "y_1_6h": int(y_rf[ci]),
                "p1a": round(float(p1a_rf[ci]), 5), "rank_1a": int(rk_1a[ci]),
                "p1b": round(float(p1b_rf[ci]), 5), "rank_1b": int(rk_1b[ci]),
            } for name, ci in spots.items()
        }
    }
    print("\n=== ROLLING FORK CASE (Mar 24 2023 23:00 UTC / 6:00 PM CDT, y_1_6h) ===")
    print(f"  Pos cells={rf_case['n_pos_cells_1_6h']} | median rank: 1a={rf_case['median_rank_pos_1a']} -> 1b={rf_case['median_rank_pos_1b']} | top20 hits: 1a={rf_case['top20_hits_1a']} -> 1b={rf_case['top20_hits_1b']}")
    for name, s in rf_case["spots"].items():
        print(f"    {name:22s} (y={s['y_1_6h']}): 1a={100*s['p1a']:5.2f}% (#{s['rank_1a']:3d}) -> 1b={100*s['p1b']:5.2f}% (#{s['rank_1b']:3d})")

    # Save master JSON metrics
    out_json = {
        "gate": man_meta,
        "feature_counts": {"phase1a": n_a, "hrrr_raw": n_h, "hrrr_grad": n_e, "phase1b_total": len(all_names)},
        "val_hrrr_ok_hours": int(len(val_act_ok)),
        "val_hrrr_fallback_hours": int(len(val_act_miss)),
        "oof_train_1b": oof_store,
        "calibration_diagnostics": cal_diag,
        "phase1a_recal_selected": p1a_recal_cal,
        "phase1a_validation_2022_2023": {hz: p1a_metrics[hz] for hz in HORIZONS},
        "phase1a_climo_2022_2023": {hz: p1a_metrics[f"{hz}_climo"] for hz in HORIZONS},
        "phase1a_recal_validation_2022_2023": p1a_recal_metrics,
        "phase1b_validation_2022_2023": results_1b,
        "ablation": ablation,
        "top_features_gain": gain_tops,
        "top_features_shap_y_1_6h": shap_top_y16,
        "top_features_shap_y_1_2h": shap_top_y12,
        "rolling_fork_case_20230324_23z": rf_case,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (METRIC_DIR / "metrics_1b_2022_2023.json").write_text(json.dumps(out_json, indent=2))
    print(f"\nALL DONE in {time.time()-t0:.1f}s -> {METRIC_DIR / 'metrics_1b_2022_2023.json'}")


if __name__ == "__main__":
    main()
