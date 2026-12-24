"""Phase 2 Clean Champion Selection (NO overfitting Macro D!), y_1_2h Full Ablation,
LightGBM Hyperparameter Tuning, 3-Seed Bagging, LGB+ExtraTrees Blend & SHAP.

2024-2025 test set remains STRICTLY LOCKED and is NEVER loaded, scored, tuned, or inspected.
"""
import os
import sys, json, time, warnings, importlib.util
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import lightgbm as lgb
import shap
from sklearn.metrics import average_precision_score

sys.path.insert(0, os.environ.get("TORCAST_WORKSPACE", ".") + "/phase1/scripts")
sys.path.insert(0, os.environ.get("TORCAST_WORKSPACE", ".") + "/phase1b/scripts")
from feature_builder import SurfaceFeatureStore

spec = importlib.util.spec_from_file_location(
    "p1b_mod", os.environ.get("TORCAST_WORKSPACE", ".") + "/phase1b/scripts/06_train_and_validate_1b.py"
)
p1b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p1b)

spec_a = importlib.util.spec_from_file_location(
    "p2_04", os.environ.get("TORCAST_WORKSPACE", ".") + "/phase2/scripts/04_phase2_ablation_and_tuning.py"
)
p2_04 = importlib.util.module_from_spec(spec_a)
spec_a.loader.exec_module(p2_04)

P1_DATA = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1/data"
P1B_CACHE = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1b/cache"
P2 = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase2"
CACHE2 = P2 / "cache"
MOD2 = P2 / "models"
MET2 = P2 / "metrics"
RNG_SEED = 42

# Exact completed y_1_6h single-block ablation results from 04_phase2_ablation_and_tuning.py (verbatim from log)
PRIOR_Y16_ABLATION = [
    {"name": "0_phase1b_base", "n_features": 328, "oof_weighted_pr_auc": 0.04791, "n_trees": 170,
     "isotonic": {"pr_auc": 0.06210, "pr_auc_lift": 165.1, "bss_vs_climo": 0.03907, "calib_ratio": 0.973, "top_1pct_pod": 0.778},
     "beta_cal": {"pr_auc": 0.06612, "pr_auc_lift": 175.8, "bss_vs_climo": 0.03408, "calib_ratio": 0.900}},
    {"name": "1_plus_blockA_ratios", "n_features": 356, "oof_weighted_pr_auc": 0.04734, "n_trees": 199,
     "isotonic": {"pr_auc": 0.06308, "pr_auc_lift": 167.7, "bss_vs_climo": 0.03942, "calib_ratio": 0.928, "top_1pct_pod": 0.754},
     "beta_cal": {"pr_auc": 0.06842, "pr_auc_lift": 181.9, "bss_vs_climo": 0.03809, "calib_ratio": 0.921}},
    {"name": "2_plus_blockB_bayes_all", "n_features": 350, "oof_weighted_pr_auc": 0.04861, "n_trees": 60,
     "isotonic": {"pr_auc": 0.06703, "pr_auc_lift": 178.2, "bss_vs_climo": 0.04040, "calib_ratio": 0.921, "top_1pct_pod": 0.778},
     "beta_cal": {"pr_auc": 0.07074, "pr_auc_lift": 188.1, "bss_vs_climo": 0.03894, "calib_ratio": 0.897}},
    {"name": "2b_plus_blockB_priors_only", "n_features": 345, "oof_weighted_pr_auc": 0.04861, "n_trees": 60,
     "isotonic": {"pr_auc": 0.06703, "pr_auc_lift": 178.2, "bss_vs_climo": 0.04040, "calib_ratio": 0.921, "top_1pct_pod": 0.778},
     "beta_cal": {"pr_auc": 0.07074, "pr_auc_lift": 188.1, "bss_vs_climo": 0.03894, "calib_ratio": 0.897}},
    {"name": "3_plus_blockC_urban_water", "n_features": 352, "oof_weighted_pr_auc": 0.05077, "n_trees": 60,
     "isotonic": {"pr_auc": 0.06363, "pr_auc_lift": 169.2, "bss_vs_climo": 0.04009, "calib_ratio": 0.991, "top_1pct_pod": 0.790},
     "beta_cal": {"pr_auc": 0.06732, "pr_auc_lift": 179.0, "bss_vs_climo": 0.03715, "calib_ratio": 0.859}},
    {"name": "4_plus_blockD_macro", "n_features": 370, "oof_weighted_pr_auc": 0.04989, "n_trees": 137,
     "isotonic": {"pr_auc": 0.06116, "pr_auc_lift": 162.6, "bss_vs_climo": 0.03751, "calib_ratio": 1.208, "top_1pct_pod": 0.758},
     "beta_cal": {"pr_auc": 0.06318, "pr_auc_lift": 168.0, "bss_vs_climo": 0.02840, "calib_ratio": 1.071}},
    {"name": "5_all_blocks_combined", "n_features": 444, "oof_weighted_pr_auc": 0.04936, "n_trees": 140,
     "isotonic": {"pr_auc": 0.06269, "pr_auc_lift": 166.7, "bss_vs_climo": 0.03879, "calib_ratio": 0.836, "top_1pct_pod": 0.777},
     "beta_cal": {"pr_auc": 0.06489, "pr_auc_lift": 172.5, "bss_vs_climo": 0.03304, "calib_ratio": 0.828}},
]


def run_cfg(name, cols, X_tr, y_tr, tr_yr_row, tr_w_row, X_va, y_va_full, vp, val_act_ok_local, brier_climo, hz, params, seeds=(42,), return_preds=False):
    t0 = time.time()
    Xtr = X_tr[:, cols]
    Xva = X_va[:, cols]
    uniq_yrs = sorted(np.unique(tr_yr_row))
    oof_raw = np.zeros(len(y_tr), dtype=np.float64)
    cv_iters = []
    for vy in uniq_yrs:
        m_va = tr_yr_row == vy
        m_tr = ~m_va
        clf_cv = lgb.LGBMClassifier(**{**params, "n_estimators": 850, "random_state": seeds[0]})
        clf_cv.fit(
            Xtr[m_tr], y_tr[m_tr],
            eval_set=[(Xtr[m_va], y_tr[m_va])],
            callbacks=[lgb.early_stopping(35, verbose=False)],
        )
        oof_raw[m_va] = clf_cv.predict_proba(Xtr[m_va])[:, 1]
        cv_iters.append(int(clf_cv.best_iteration_ or 80))

    oof_ap = float(average_precision_score(y_tr, oof_raw, sample_weight=tr_w_row))
    n_trees = int(np.clip(np.median(cv_iters), 60, 800))
    models = []
    va_raw = np.zeros(len(Xva), dtype=np.float64)
    for sd in seeds:
        clf = lgb.LGBMClassifier(**{**params, "n_estimators": n_trees, "random_state": sd})
        clf.fit(Xtr, y_tr)
        models.append(clf)
        va_raw += clf.predict_proba(Xva)[:, 1] / len(seeds)

    out_cal = {}
    cals = {}
    p_fulls = {}
    for cm in ("isotonic", "beta_cal"):
        cal = p1b.fit_calibrator(cm, oof_raw, y_tr, tr_w_row)
        p_full = vp[f"{hz}_lgb"].copy()
        p_full[val_act_ok_local] = p1b.apply_calibrator(cal, va_raw).reshape(len(val_act_ok_local), 263)
        met = p1b.evaluate_full_grid(y_va_full[hz], p_full, brier_climo[hz])
        out_cal[cm] = {
            "pr_auc": met["pr_auc"], "pr_auc_lift": met["pr_auc_lift"],
            "roc_auc": met["roc_auc"], "brier": met["brier"], "log_loss": met["log_loss"],
            "bss_vs_climo": met["bss_vs_climo"], "calib_ratio": met["calib_ratio"],
            "top_1pct_pod": met["thresholds"].get("top_1.0pct", {}).get("recall_pod", 0.0),
            "top_0.5pct_pod": met["thresholds"].get("top_0.5pct", {}).get("recall_pod", 0.0),
        }
        cals[cm] = cal
        p_fulls[cm] = p_full

    dt = time.time() - t0
    print(
        f"  [{hz}] {name:28s} (p={len(cols):3d}, tr={n_trees:3d}): "
        f"OOF={oof_ap:.5f} | "
        f"ISO PR={out_cal['isotonic']['pr_auc']:.5f} ({out_cal['isotonic']['pr_auc_lift']:5.1f}x) BSS={out_cal['isotonic']['bss_vs_climo']:+.5f} cal={out_cal['isotonic']['calib_ratio']:.3f} POD1={100*out_cal['isotonic']['top_1pct_pod']:.1f}% | "
        f"BETA PR={out_cal['beta_cal']['pr_auc']:.5f} ({out_cal['beta_cal']['pr_auc_lift']:5.1f}x) BSS={out_cal['beta_cal']['bss_vs_climo']:+.5f} cal={out_cal['beta_cal']['calib_ratio']:.3f} ({dt:.1f}s)",
        flush=True,
    )
    res = {
        "name": name, "n_features": int(len(cols)),
        "oof_weighted_pr_auc": round(oof_ap, 6),
        "n_trees": n_trees, "cv_iters": cv_iters,
        "seeds": list(seeds), "elapsed_sec": round(dt, 1),
        "isotonic": out_cal["isotonic"], "beta_cal": out_cal["beta_cal"],
    }
    if return_preds:
        return res, models, cals, p_fulls, oof_raw, va_raw
    return res


def eval_blend(name, oof_a, va_a, oof_b, va_b, w_a, y_tr, tr_w_row, y_va_full, vp, val_act_ok_local, brier_climo, hz):
    oof_bl = w_a * oof_a + (1.0 - w_a) * oof_b
    va_bl = w_a * va_a + (1.0 - w_a) * va_b
    oof_ap = float(average_precision_score(y_tr, oof_bl, sample_weight=tr_w_row))
    out_cal = {}
    p_fulls = {}
    for cm in ("isotonic", "beta_cal"):
        cal = p1b.fit_calibrator(cm, oof_bl, y_tr, tr_w_row)
        p_full = vp[f"{hz}_lgb"].copy()
        p_full[val_act_ok_local] = p1b.apply_calibrator(cal, va_bl).reshape(len(val_act_ok_local), 263)
        met = p1b.evaluate_full_grid(y_va_full[hz], p_full, brier_climo[hz])
        out_cal[cm] = {
            "pr_auc": met["pr_auc"], "pr_auc_lift": met["pr_auc_lift"],
            "roc_auc": met["roc_auc"], "brier": met["brier"], "log_loss": met["log_loss"],
            "bss_vs_climo": met["bss_vs_climo"], "calib_ratio": met["calib_ratio"],
            "top_1pct_pod": met["thresholds"].get("top_1.0pct", {}).get("recall_pod", 0.0),
            "top_0.5pct_pod": met["thresholds"].get("top_0.5pct", {}).get("recall_pod", 0.0),
        }
        p_fulls[cm] = p_full
    print(
        f"  [{hz}] {name:28s} (blend w={w_a:.2f}): OOF={oof_ap:.5f} | "
        f"ISO PR={out_cal['isotonic']['pr_auc']:.5f} ({out_cal['isotonic']['pr_auc_lift']:5.1f}x) BSS={out_cal['isotonic']['bss_vs_climo']:+.5f} cal={out_cal['isotonic']['calib_ratio']:.3f} POD1={100*out_cal['isotonic']['top_1pct_pod']:.1f}% | "
        f"BETA PR={out_cal['beta_cal']['pr_auc']:.5f} ({out_cal['beta_cal']['pr_auc_lift']:5.1f}x) BSS={out_cal['beta_cal']['bss_vs_climo']:+.5f} cal={out_cal['beta_cal']['calib_ratio']:.3f}",
        flush=True,
    )
    return {"name": name, "oof_weighted_pr_auc": round(oof_ap, 6), "isotonic": out_cal["isotonic"], "beta_cal": out_cal["beta_cal"]}, p_fulls


def main():
    t_start = time.time()
    print("=== PHASE 2 CLEAN CHAMPION & TUNING (2024-2025 STRICTLY LOCKED!) ===", flush=True)
    lab = np.load(P1_DATA / "labels_matrix_2015_2025.npz")
    hours = pd.date_range("2015-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz="UTC")
    years = hours.year.to_numpy()
    valid_h = lab["valid_horizon"].astype(bool)
    val_h_all = np.where((years >= 2022) & (years <= 2023) & valid_h)[0]
    vp = np.load(P1_DATA / "val_predictions_2022_2023.npz")
    man = np.load(P1B_CACHE / "active_hours_manifest.npz")
    hr = np.load(P1B_CACHE / "hrrr_features_7k.npz", allow_pickle=True)
    h_idx_map = {int(h): i for i, h in enumerate(hr["hour_idx"])}
    h_ok = hr["ok_mask"]
    h_names = hr["feature_names"].tolist()
    H_raw = hr["features"]
    assert int(hours[hr["hour_idx"]].year.max()) <= 2023
    E_raw, e_names = p1b.engineer_hrrr_extras(H_raw, h_names)
    H_full = np.concatenate([H_raw, E_raw], axis=-1).astype(np.float32)
    del H_raw, E_raw

    bb = np.load(CACHE2 / "block_b_bayes.npz", allow_pickle=True)
    B_full = bb["features"]; b_names = bb["feature_names"].tolist()
    df_c = pd.read_parquet(CACHE2 / "block_c_nlcd_water.parquet")
    grid_df = pd.read_parquet(P1_DATA / "grid_cells.parquet")
    df_c = df_c.set_index("cell_id").reindex(grid_df["cell_id"].astype(str)).reset_index()
    c_names = [col for col in df_c.columns if col != "cell_id" and df_c[col].std() > 0]
    C_mat = df_c[c_names].to_numpy(dtype=np.float32)
    df_d = pd.read_parquet(CACHE2 / "block_d_macro_daily_2015_2023.parquet")
    assert int(df_d["yr"].max()) <= 2023
    d_names = [col for col in df_d.columns if col.startswith("d_")]
    df_d["date_key"] = df_d["date"].dt.strftime("%Y-%m-%d")
    d_map = {k: row for k, row in zip(df_d["date_key"], df_d[d_names].to_numpy(dtype=np.float32))}

    tr_pos_ok = np.array([int(h) for h in man["tr_active_pos_hours"] if h_ok[h_idx_map[int(h)]]], dtype=np.int32)
    tr_neg_ok = np.array([int(h) for h in man["tr_sampled_neg_hours"] if h_ok[h_idx_map[int(h)]]], dtype=np.int32)
    val_act_ok = np.array([int(h) for h in man["val_active_hours"] if h_ok[h_idx_map[int(h)]]], dtype=np.int32)
    neg_w_by_yr = {y: float((years[man["tr_active_neg_pop_hours"]] == y).sum()) / float((years[tr_neg_ok] == y).sum()) for y in range(2015, 2022)}
    tr_hrs_ok = np.sort(np.concatenate([tr_pos_ok, tr_neg_ok]))
    pos_set = set(int(h) for h in tr_pos_ok)
    tr_hw = np.array([1.0 if int(h) in pos_set else neg_w_by_yr[int(years[int(h)])] for h in tr_hrs_ok], dtype=np.float32)

    store = SurfaceFeatureStore(P1_DATA)
    a1_names = store.feature_names
    n_p1a = len(a1_names)
    base_names = a1_names + h_names + e_names
    n_base, n_b, n_c, n_d = len(base_names), len(b_names), len(c_names), len(d_names)

    def build_all(hrs_arr):
        T = len(hrs_arr)
        Xb = np.empty((T, 263, n_base), dtype=np.float32)
        B = np.empty((T, 263, n_b), dtype=np.float32)
        D = np.empty((T, 263, n_d), dtype=np.float32)
        for ti, h in enumerate(hrs_arr):
            hi = int(h); idx_h = h_idx_map[hi]
            Xb[ti, :, :n_p1a] = store.build_block_for_hours(hi, hi + 1)[0]
            Xb[ti, :, n_p1a:] = H_full[idx_h]
            B[ti] = B_full[idx_h]
            D[ti] = d_map[hours[hi].strftime("%Y-%m-%d")][None, :]
        C = np.broadcast_to(C_mat[None, :, :], (T, 263, n_c)).copy()
        Xb2 = Xb.reshape(-1, n_base); del Xb
        Xa, r_names = p2_04.build_block_a_ratios(Xb2, base_names)
        return np.concatenate([Xb2, Xa, B.reshape(-1, n_b), C.reshape(-1, n_c), D.reshape(-1, n_d)], axis=1).astype(np.float32), r_names

    X_tr, ratio_names = build_all(tr_hrs_ok)
    X_va, _ = build_all(val_act_ok)
    all_names = base_names + ratio_names + b_names + c_names + d_names
    n_a = len(ratio_names)
    tr_yr_row = np.repeat(years[tr_hrs_ok], 263)
    tr_w_row = np.repeat(tr_hw, 263).astype(np.float64)
    y_tr = {hz: lab[hz][tr_hrs_ok].reshape(-1).astype(np.uint8) for hz in ("y_1_6h", "y_1_2h")}
    y_va_full = {hz: lab[hz][val_h_all] for hz in ("y_1_6h", "y_1_2h")}
    val_act_ok_local = val_act_ok - val_h_all[0]
    brier_climo = {hz: float(np.mean((y_va_full[hz].ravel() - vp[f"{hz}_climo"].ravel()) ** 2)) for hz in ("y_1_6h", "y_1_2h")}

    idx_base = np.arange(0, n_base)
    idx_A = np.arange(n_base, n_base + n_a)
    idx_B = np.arange(n_base + n_a, n_base + n_a + n_b)
    b_prior_mask = np.array([not any(k in nm for k in ("_torn_cnt_", "_ef2_cnt_", "dist_nearest_torn")) for nm in b_names])
    idx_Bp = idx_B[b_prior_mask]
    idx_C = np.arange(n_base + n_a + n_b, n_base + n_a + n_b + n_c)
    idx_D = np.arange(n_base + n_a + n_b + n_c, len(all_names))

    idx_BC = np.concatenate([idx_base, idx_Bp, idx_C])
    idx_ABC = np.concatenate([idx_base, idx_A, idx_Bp, idx_C])
    print(f"  Built matrices ({X_tr.shape}, {X_va.shape}); Core BC={len(idx_BC)}, Core ABC={len(idx_ABC)}", flush=True)

    base_params = dict(
        objective="binary", metric="average_precision",
        learning_rate=0.04, num_leaves=31, min_child_samples=100,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.6,
        reg_alpha=1.5, reg_lambda=8.0, n_jobs=8, verbose=-1, force_col_wise=True,
    )

    master = {
        "feature_block_counts": {
            "base_phase1b": n_base, "block_a_ratios": n_a, "block_b_bayes": n_b,
            "block_b_priors_only": int(len(idx_Bp)), "block_c_nlcd_water": n_c,
            "block_d_macro": n_d, "core_bc": int(len(idx_BC)), "core_abc": int(len(idx_ABC)),
            "total_candidate": len(all_names),
        },
        "ablation": {"y_1_6h": list(PRIOR_Y16_ABLATION), "y_1_2h": []},
        "tuning": {},
        "winning_info": {},
        "shap_top20": {},
        "test_set_status": "2024-2025 STRICTLY LOCKED — never loaded, scored, or tuned",
    }
    va_save = {"val_hours_utc": vp["val_hours_utc"]}

    def save_ckpt():
        (MET2 / "phase2_ablation_2022_2023.json").write_text(json.dumps(master, indent=2))

    # ==================== HORIZON 1: y_1_6h ====================
    print("\n==================== y_1_6h: CLEAN CORE (NO MACRO D!) & TUNING ====================", flush=True)
    hz = "y_1_6h"
    rBC, mBC, cBC, pBC, oof_BC, va_BC = run_cfg("6_core_BC_no_macro", idx_BC, X_tr, y_tr[hz], tr_yr_row, tr_w_row, X_va, y_va_full, vp, val_act_ok_local, brier_climo, hz, base_params, return_preds=True)
    master["ablation"][hz].append(rBC); save_ckpt()
    rABC, mABC, cABC, pABC, oof_ABC, va_ABC = run_cfg("7_core_ABC_no_macro", idx_ABC, X_tr, y_tr[hz], tr_yr_row, tr_w_row, X_va, y_va_full, vp, val_act_ok_local, brier_climo, hz, base_params, return_preds=True)
    master["ablation"][hz].append(rABC); save_ckpt()

    # Select cleaner core strictly by 2015-2021 OOF AP (BC vs ABC)
    if rBC["oof_weighted_pr_auc"] >= rABC["oof_weighted_pr_auc"]:
        win_idx, win_name = idx_BC, "Base+B_priors+C"
        t0_res, t0_oof, t0_va = rBC, oof_BC, va_BC
    else:
        win_idx, win_name = idx_ABC, "Base+A+B_priors+C"
        t0_res, t0_oof, t0_va = rABC, oof_ABC, va_ABC
    print(f"  -> y_1_6h OOF-winner core: {win_name} ({len(win_idx)} feats, OOF={t0_res['oof_weighted_pr_auc']:.5f})", flush=True)

    tune_list = [t0_res]
    best_name, best_params, best_oof = "t0_default", base_params, t0_res["oof_weighted_pr_auc"]
    et_oof, et_va = None, None
    for cname, cp in [
        ("t1_deep_highreg",  {**base_params, "learning_rate": 0.03, "num_leaves": 63, "min_child_samples": 180, "colsample_bytree": 0.45, "reg_alpha": 3.0, "reg_lambda": 18.0}),
        ("t2_shallow_reg",   {**base_params, "learning_rate": 0.035, "num_leaves": 15, "min_child_samples": 120, "colsample_bytree": 0.5, "reg_alpha": 2.0, "reg_lambda": 12.0}),
        ("t3_heavy_reg_mc",  {**base_params, "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 250, "colsample_bytree": 0.45, "subsample": 0.75, "reg_alpha": 5.0, "reg_lambda": 25.0}),
        ("t4_extratrees",    {**base_params, "learning_rate": 0.035, "num_leaves": 31, "min_child_samples": 150, "colsample_bytree": 0.5, "extra_trees": True, "reg_alpha": 2.5, "reg_lambda": 12.0}),
    ]:
        if cname == "t4_extratrees":
            rc, _, _, _, et_oof, et_va = run_cfg(cname, win_idx, X_tr, y_tr[hz], tr_yr_row, tr_w_row, X_va, y_va_full, vp, val_act_ok_local, brier_climo, hz, cp, return_preds=True)
        else:
            rc = run_cfg(cname, win_idx, X_tr, y_tr[hz], tr_yr_row, tr_w_row, X_va, y_va_full, vp, val_act_ok_local, brier_climo, hz, cp)
        tune_list.append(rc)
        if rc["oof_weighted_pr_auc"] > best_oof:
            best_oof = rc["oof_weighted_pr_auc"]; best_name, best_params = cname, cp
        master["tuning"][hz] = tune_list; save_ckpt()

    print(f"  -> Fitting y_1_6h 3-seed bag for OOF-best [{best_name}] ({win_name})...", flush=True)
    rBag, mBag, cBag, pBag, oof_Bag, va_Bag = run_cfg(f"8_tuned_3seed_{best_name}", win_idx, X_tr, y_tr[hz], tr_yr_row, tr_w_row, X_va, y_va_full, vp, val_act_ok_local, brier_climo, hz, best_params, seeds=(42, 123, 777), return_preds=True)
    tune_list.append(rBag)

    # Also test 50/50 blend of 3-seed GBDT + ExtraTrees (model diversity!)
    if et_oof is not None:
        rBl, pBl = eval_blend("9_blend_gbdt_extratrees", oof_Bag, va_Bag, et_oof, et_va, 0.55, y_tr[hz], tr_w_row, y_va_full, vp, val_act_ok_local, brier_climo, hz)
        tune_list.append(rBl)
        va_save[f"{hz}_p2_blend_iso"] = pBl["isotonic"].astype(np.float32)
        va_save[f"{hz}_p2_blend_beta"] = pBl["beta_cal"].astype(np.float32)

    master["tuning"][hz] = tune_list
    master["winning_info"][hz] = {"core": win_name, "n_features": int(len(win_idx)), "best_config": best_name, "oof_weighted_pr_auc": rBag["oof_weighted_pr_auc"]}
    sel_names = [all_names[i] for i in win_idx]
    joblib.dump({"models": mBag, "cals": cBag, "feature_names": sel_names, "win_idx": win_idx, "params": best_params}, MOD2 / f"model_p2_tuned_{hz}.joblib")
    va_save[f"{hz}_p2_iso"] = pBag["isotonic"].astype(np.float32)
    va_save[f"{hz}_p2_beta"] = pBag["beta_cal"].astype(np.float32)

    # SHAP top 20
    pos_m = lab[hz][val_act_ok].reshape(-1) > 0
    rng = np.random.default_rng(RNG_SEED)
    neg_idx = np.where(~pos_m)[0]
    sub_idx = np.concatenate([np.where(pos_m)[0], rng.choice(neg_idx, size=min(15000, len(neg_idx)), replace=False)])
    sv = shap.TreeExplainer(mBag[0]).shap_values(X_va[sub_idx][:, win_idx])
    if isinstance(sv, list): sv = sv[1]
    ma = np.abs(sv).mean(axis=0); ord_s = np.argsort(ma)[::-1]
    sdf = pd.DataFrame({"feature": [sel_names[i] for i in ord_s], "mean_abs_shap": ma[ord_s], "gain": mBag[0].booster_.feature_importance("gain")[ord_s]})
    sdf.to_csv(MOD2 / f"shap_p2_tuned_{hz}.csv", index=False)
    master["shap_top20"][hz] = sdf.head(20).to_dict(orient="records")
    print("  Top 10 SHAP y_1_6h: " + ", ".join(f"{r['feature']}({r['mean_abs_shap']:.3f})" for r in master["shap_top20"][hz][:10]), flush=True)
    save_ckpt()

    # ==================== HORIZON 2: y_1_2h ====================
    print("\n==================== y_1_2h: FULL ABLATION & TUNING ====================", flush=True)
    hz = "y_1_2h"
    for rname, cols in [
        ("0_phase1b_base", idx_base),
        ("1_plus_blockA_ratios", np.concatenate([idx_base, idx_A])),
        ("2b_plus_blockB_priors_only", np.concatenate([idx_base, idx_Bp])),
        ("3_plus_blockC_urban_water", np.concatenate([idx_base, idx_C])),
        ("4_plus_blockD_macro", np.concatenate([idx_base, idx_D])),
    ]:
        rr = run_cfg(rname, cols, X_tr, y_tr[hz], tr_yr_row, tr_w_row, X_va, y_va_full, vp, val_act_ok_local, brier_climo, hz, base_params)
        master["ablation"][hz].append(rr); save_ckpt()

    rBC2, _, _, _, oof_BC2, va_BC2 = run_cfg("6_core_BC_no_macro", idx_BC, X_tr, y_tr[hz], tr_yr_row, tr_w_row, X_va, y_va_full, vp, val_act_ok_local, brier_climo, hz, base_params, return_preds=True)
    master["ablation"][hz].append(rBC2); save_ckpt()
    rABC2, _, _, _, oof_ABC2, va_ABC2 = run_cfg("7_core_ABC_no_macro", idx_ABC, X_tr, y_tr[hz], tr_yr_row, tr_w_row, X_va, y_va_full, vp, val_act_ok_local, brier_climo, hz, base_params, return_preds=True)
    master["ablation"][hz].append(rABC2); save_ckpt()

    if rBC2["oof_weighted_pr_auc"] >= rABC2["oof_weighted_pr_auc"]:
        widx2, wname2, t0r2 = idx_BC, "Base+B_priors+C", rBC2
    else:
        widx2, wname2, t0r2 = idx_ABC, "Base+A+B_priors+C", rABC2
    print(f"  -> y_1_2h OOF-winner core: {wname2} ({len(widx2)} feats, OOF={t0r2['oof_weighted_pr_auc']:.5f})", flush=True)

    tl2 = [t0r2]
    bname2, bp2, boof2 = "t0_default", base_params, t0r2["oof_weighted_pr_auc"]
    et2_oof, et2_va = None, None
    for cname, cp in [
        ("t1_heavy_reg_mc", {**base_params, "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 220, "colsample_bytree": 0.45, "subsample": 0.75, "reg_alpha": 4.0, "reg_lambda": 20.0}),
        ("t2_extratrees",   {**base_params, "learning_rate": 0.035, "num_leaves": 31, "min_child_samples": 150, "colsample_bytree": 0.5, "extra_trees": True, "reg_alpha": 2.5, "reg_lambda": 12.0}),
    ]:
        if cname == "t2_extratrees":
            rc, _, _, _, et2_oof, et2_va = run_cfg(cname, widx2, X_tr, y_tr[hz], tr_yr_row, tr_w_row, X_va, y_va_full, vp, val_act_ok_local, brier_climo, hz, cp, return_preds=True)
        else:
            rc = run_cfg(cname, widx2, X_tr, y_tr[hz], tr_yr_row, tr_w_row, X_va, y_va_full, vp, val_act_ok_local, brier_climo, hz, cp)
        tl2.append(rc)
        if rc["oof_weighted_pr_auc"] > boof2:
            boof2 = rc["oof_weighted_pr_auc"]; bname2, bp2 = cname, cp
        master["tuning"][hz] = tl2; save_ckpt()

    rBag2, mBag2, cBag2, pBag2, oof_Bag2, va_Bag2 = run_cfg(f"8_tuned_3seed_{bname2}", widx2, X_tr, y_tr[hz], tr_yr_row, tr_w_row, X_va, y_va_full, vp, val_act_ok_local, brier_climo, hz, bp2, seeds=(42, 123, 777), return_preds=True)
    tl2.append(rBag2)
    if et2_oof is not None:
        rBl2, pBl2 = eval_blend("9_blend_gbdt_extratrees", oof_Bag2, va_Bag2, et2_oof, et2_va, 0.55, y_tr[hz], tr_w_row, y_va_full, vp, val_act_ok_local, brier_climo, hz)
        tl2.append(rBl2)
        va_save[f"{hz}_p2_blend_iso"] = pBl2["isotonic"].astype(np.float32)
        va_save[f"{hz}_p2_blend_beta"] = pBl2["beta_cal"].astype(np.float32)

    master["tuning"][hz] = tl2
    master["winning_info"][hz] = {"core": wname2, "n_features": int(len(widx2)), "best_config": bname2, "oof_weighted_pr_auc": rBag2["oof_weighted_pr_auc"]}
    sel2 = [all_names[i] for i in widx2]
    joblib.dump({"models": mBag2, "cals": cBag2, "feature_names": sel2, "win_idx": widx2, "params": bp2}, MOD2 / f"model_p2_tuned_{hz}.joblib")
    va_save[f"{hz}_p2_iso"] = pBag2["isotonic"].astype(np.float32)
    va_save[f"{hz}_p2_beta"] = pBag2["beta_cal"].astype(np.float32)

    pos_m2 = lab[hz][val_act_ok].reshape(-1) > 0
    neg_idx2 = np.where(~pos_m2)[0]
    sub_idx2 = np.concatenate([np.where(pos_m2)[0], rng.choice(neg_idx2, size=min(15000, len(neg_idx2)), replace=False)])
    sv2 = shap.TreeExplainer(mBag2[0]).shap_values(X_va[sub_idx2][:, widx2])
    if isinstance(sv2, list): sv2 = sv2[1]
    ma2 = np.abs(sv2).mean(axis=0); ord2 = np.argsort(ma2)[::-1]
    sdf2 = pd.DataFrame({"feature": [sel2[i] for i in ord2], "mean_abs_shap": ma2[ord2], "gain": mBag2[0].booster_.feature_importance("gain")[ord2]})
    sdf2.to_csv(MOD2 / f"shap_p2_tuned_{hz}.csv", index=False)
    master["shap_top20"][hz] = sdf2.head(20).to_dict(orient="records")
    print("  Top 10 SHAP y_1_2h: " + ", ".join(f"{r['feature']}({r['mean_abs_shap']:.3f})" for r in master["shap_top20"][hz][:10]), flush=True)

    np.savez_compressed(CACHE2 / "val_predictions_p2_2022_2023.npz", **va_save)

    # Rolling Fork Case study (Mar 24 2023 23Z / 6 PM CDT, y_1_6h)
    rf_ts = pd.Timestamp("2023-03-24 23:00:00", tz="UTC")
    rf_local = int(np.where(hours[val_h_all] == rf_ts)[0][0])
    p1b_vp = np.load(P1B_CACHE / "val_predictions_1b_2022_2023.npz")
    p1b_rf = p1b_vp["y_1_6h_1b"][rf_local]
    p2_rf = va_save["y_1_6h_p2_iso"][rf_local]
    y_rf = y_va_full["y_1_6h"][rf_local]
    rk_1b = np.argsort(np.argsort(-p1b_rf)) + 1
    rk_p2 = np.argsort(np.argsort(-p2_rf)) + 1
    master["rolling_fork_case_20230324_23z"] = {
        "n_pos_cells": int(y_rf.sum()),
        "mean_p_pos_1b": round(float(p1b_rf[y_rf > 0].mean()), 5),
        "mean_p_pos_p2": round(float(p2_rf[y_rf > 0].mean()), 5),
        "median_rank_pos_1b": int(np.median(rk_1b[y_rf > 0])),
        "median_rank_pos_p2": int(np.median(rk_p2[y_rf > 0])),
        "top20_hits_1b": int(((rk_1b <= 20) & (y_rf > 0)).sum()),
        "top20_hits_p2": int(((rk_p2 <= 20) & (y_rf > 0)).sum()),
    }
    master["elapsed_sec"] = round(time.time() - t_start, 1)
    save_ckpt()
    print(f"\n=== ALL DONE in {master['elapsed_sec']:.1f}s! ===", flush=True)


if __name__ == "__main__":
    main()
