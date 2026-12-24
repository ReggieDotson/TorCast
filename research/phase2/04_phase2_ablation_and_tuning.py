"""Phase 2 Block-by-Block Ablation, Winning Feature Selection (strictly via 2015-2021 OOF CV),
and LightGBM Hyperparameter Tuning on the EXACT unmodified 4,607,760 cell-hour 2022-2023 validation grid.

2024-2025 test set remains STRICTLY LOCKED and is NEVER loaded, scored, tuned, or inspected.
"""
import os
import sys, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import warnings; warnings.filterwarnings("ignore")
import lightgbm as lgb
import shap
from sklearn.metrics import average_precision_score

sys.path.insert(0, os.environ.get("TORCAST_WORKSPACE", ".") + "/phase1/scripts")
sys.path.insert(0, os.environ.get("TORCAST_WORKSPACE", ".") + "/phase1b/scripts")
from feature_builder import SurfaceFeatureStore

# Import exact helpers from Phase 1b so every single number is 100% apples-to-apples!
import importlib.util
spec = importlib.util.spec_from_file_location(
    "p1b_mod", os.environ.get("TORCAST_WORKSPACE", ".") + "/phase1b/scripts/06_train_and_validate_1b.py"
)
p1b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p1b)

P1_DATA = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1/data"
P1B_CACHE = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1b/cache"
P2 = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase2"
CACHE2 = P2 / "cache"
MOD2 = P2 / "models"
MET2 = P2 / "metrics"

HORIZONS = ["y_1_6h", "y_1_2h"]
RNG_SEED = 42


def build_block_a_ratios(X_base: np.ndarray, names: list[str]) -> tuple[np.ndarray, list[str]]:
    """Block A: 28 physically grounded, epsilon-safe meteorological ratios & nonlinear interactions."""
    idx = {n: i for i, n in enumerate(names)}
    def c(n):
        return X_base[:, idx[n]].astype(np.float32)

    mlcape = np.clip(c("h_mlcape_mean"), 0, 10000)
    sbcape = np.clip(c("h_sbcape_mean"), 0, 10000)
    mlcin = np.abs(np.clip(c("h_mlcin_mean"), -1000, 0))
    sbcin = np.abs(np.clip(c("h_sbcin_mean"), -1000, 0))
    sh1 = np.clip(c("h_sh1_mean"), 0, 80)
    sh6 = np.clip(c("h_sh6_mean"), 0, 100)
    srh1_m = np.clip(c("h_srh1_mean"), -500, 1500)
    srh1_x = np.clip(c("h_srh1_max"), 0, 2000)
    srh3_x = np.clip(np.abs(c("h_srh3_max")), 0, 2500)
    lcl_min = np.clip(c("h_lcl_min"), 10, 6000)
    pwat = np.clip(c("h_pwat_mean"), 0, 90)
    refc = np.clip(c("h_refc_max"), 0, 80)
    up_refc = np.clip(c("h_up_max_refc"), 0, 80)
    stp = np.clip(c("h_stp_max"), 0, 25)
    up_stp = np.clip(c("h_up_max_stp"), 0, 25)
    up_srh1 = np.clip(c("h_up_max_srh1"), 0, 2000)
    up_mlcape = np.fmax(np.fmax(c("h_W120_mlcape_mean"), c("h_SW120_mlcape_mean")), c("h_S120_mlcape_mean"))
    up_mlcape = np.clip(up_mlcape, 0, 10000)
    up_pwat = np.fmax(np.fmax(c("h_W120_pwat_mean"), c("h_SW120_pwat_mean")), c("h_S120_pwat_mean"))
    dwp = c("loc_L0_dwp_c")
    thetae = c("loc_L0_theta_e_k")
    s120_v = c("S120_L0_v_ms")
    dp3 = -c("loc_d3h_pres_hpa")  # positive = falling pressure
    dp6 = -c("loc_d6h_pres_hpa")
    depress = np.clip(c("loc_L0_depress_c"), 0, 35)
    wspd = np.clip(c("loc_L0_wspd_ms"), 0, 50)

    feats = []
    fnames = []
    def add(name, arr):
        feats.append(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32))
        fnames.append(name)

    add("a_cape_to_cin_ratio",       mlcape / (mlcin + 10.0))
    add("a_sbcape_to_cin_ratio",     sbcape / (sbcin + 10.0))
    add("a_low_to_deep_shear_ratio", sh1 / (sh6 + 1.0))
    add("a_srh1_to_srh3_ratio",      srh1_x / (srh3_x + 10.0))
    add("a_cape_x_shear6",           mlcape * sh6 / 1000.0)
    add("a_cape_x_srh1",             mlcape * srh1_x / 10000.0)
    add("a_moisture_to_lcl_ratio",   dwp / (lcl_min / 100.0 + 1.0))
    add("a_thetae_x_inflow_S120",    thetae * s120_v / 100.0)
    add("a_up_to_local_stp_ratio",   up_stp / (stp + 0.1))
    add("a_up_minus_local_stp",      up_stp - stp)
    add("a_up_to_local_cape_ratio",  up_mlcape / (mlcape + 50.0))
    add("a_up_to_local_srh1_ratio",  up_srh1 / (srh1_x + 20.0))
    add("a_up_to_local_refc_ratio",  up_refc / (refc + 5.0))
    add("a_refc_x_stp",              refc * stp / 50.0)
    add("a_up_refc_x_up_stp",        up_refc * up_stp / 50.0)
    add("a_refc_x_srh1",             refc * srh1_x / 1000.0)
    add("a_stp_x_pwat",              stp * pwat / 30.0)
    add("a_pdrop3h_x_shear6",        dp3 * sh6 / 10.0)
    add("a_pdrop6h_x_srh1",          dp6 * srh1_x / 100.0)
    add("a_srh1_x_inflow",           srh1_x * s120_v / 100.0)
    add("a_lcl_x_depress",           lcl_min * depress / 1000.0)
    add("a_ehi_proxy",               (sbcape * srh1_m) / 160000.0)
    add("a_stp_eff_proxy",           (mlcape / 1500.0) * ((2000.0 - np.clip(lcl_min, 1000.0, 2000.0)) / 1000.0) * (srh1_x / 150.0) * np.clip(sh6 / 20.0, 0.0, 1.5))
    add("a_cape_diff_sb_ml",         sbcape - mlcape)
    add("a_cin_diff_sb_ml",          mlcin - sbcin)
    add("a_up_pwat_grad",            up_pwat - pwat)
    add("a_wspd_x_pdrop3h",          wspd * dp3)
    add("a_up_stp_x_local_uncap",    up_stp / (mlcin + 15.0))

    return np.stack(feats, axis=1), fnames


def eval_config(name, cols, X_tr, y_tr, tr_yr_row, tr_w_row, X_va, y_va_full, vp, val_act_ok_local, brier_climo, hz, params, seeds=(42,), save_bundle=False):
    t0 = time.time()
    Xtr = X_tr[:, cols]
    Xva = X_va[:, cols]
    uniq_yrs = sorted(np.unique(tr_yr_row))
    oof_raw = np.zeros(len(y_tr), dtype=np.float64)
    cv_iters = []
    for vy in uniq_yrs:
        m_va = tr_yr_row == vy
        m_tr = ~m_va
        clf_cv = lgb.LGBMClassifier(**{**params, "n_estimators": 1000, "random_state": seeds[0]})
        clf_cv.fit(
            Xtr[m_tr], y_tr[m_tr],
            eval_set=[(Xtr[m_va], y_tr[m_va])],
            callbacks=[lgb.early_stopping(35, verbose=False)],
        )
        oof_raw[m_va] = clf_cv.predict_proba(Xtr[m_va])[:, 1]
        cv_iters.append(int(clf_cv.best_iteration_ or 100))

    oof_ap = float(average_precision_score(y_tr, oof_raw, sample_weight=tr_w_row))
    n_trees = int(np.clip(np.median(cv_iters), 60, 900))

    # Refit final model (or multi-seed bag) on full 2015-2021
    models = []
    va_raw = np.zeros(len(Xva), dtype=np.float64)
    for sd in seeds:
        clf = lgb.LGBMClassifier(**{**params, "n_estimators": n_trees, "random_state": sd})
        clf.fit(Xtr, y_tr)
        models.append(clf)
        va_raw += clf.predict_proba(Xva)[:, 1] / len(seeds)

    # Fit BOTH isotonic and beta_cal strictly on 2015-2021 OOF!
    out_cal = {}
    p_full_iso = None
    p_full_beta = None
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
        if cm == "isotonic":
            p_full_iso = p_full
            cal_iso = cal
        else:
            p_full_beta = p_full
            cal_beta = cal

    dt = time.time() - t0
    print(
        f"  [{hz}] {name:30s} (p={len(cols):3d}, tr={n_trees:3d}): "
        f"OOF_AP={oof_ap:.5f} | "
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
    if save_bundle:
        return res, models, cal_iso, cal_beta, p_full_iso, p_full_beta, oof_raw, va_raw
    return res


def main():
    t_start = time.time()
    print("=== PHASE 2 ABLATION & TUNING (2024-2025 STRICTLY LOCKED!) ===", flush=True)
    lab = np.load(P1_DATA / "labels_matrix_2015_2025.npz")
    hours = pd.date_range("2015-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz="UTC")
    years = hours.year.to_numpy()
    valid_h = lab["valid_horizon"].astype(bool)
    val_h_all = np.where((years >= 2022) & (years <= 2023) & valid_h)[0]
    assert len(val_h_all) == 17520

    vp = np.load(P1_DATA / "val_predictions_2022_2023.npz")
    man = np.load(P1B_CACHE / "active_hours_manifest.npz")
    hr = np.load(P1B_CACHE / "hrrr_features_7k.npz", allow_pickle=True)
    h_idx_map = {int(h): i for i, h in enumerate(hr["hour_idx"])}
    h_ok = hr["ok_mask"]
    h_names = hr["feature_names"].tolist()
    H_raw = hr["features"]
    assert int(hours[hr["hour_idx"]].year.max()) <= 2023, "LOCKED TEST VIOLATION!"

    E_raw, e_names = p1b.engineer_hrrr_extras(H_raw, h_names)
    H_full = np.concatenate([H_raw, E_raw], axis=-1).astype(np.float32)
    del H_raw, E_raw

    # Load Block B (Bayesian spatial + recency)
    bb = np.load(CACHE2 / "block_b_bayes.npz", allow_pickle=True)
    assert np.array_equal(bb["hour_idx"], hr["hour_idx"])
    B_full = bb["features"]
    b_names = bb["feature_names"].tolist()

    # Load Block C (NLCD 240m urban/impervious, ag, large water — drop constant col)
    df_c = pd.read_parquet(CACHE2 / "block_c_nlcd_water.parquet")
    grid_df = pd.read_parquet(P1_DATA / "grid_cells.parquet")
    df_c = df_c.set_index("cell_id").reindex(grid_df["cell_id"].astype(str)).reset_index()
    c_names = [col for col in df_c.columns if col != "cell_id" and df_c[col].std() > 0]
    C_mat = df_c[c_names].to_numpy(dtype=np.float32)  # (263, 25)
    assert np.isfinite(C_mat).all()

    # Load Block D (Macro daily 2015-2023)
    df_d = pd.read_parquet(CACHE2 / "block_d_macro_daily_2015_2023.parquet")
    assert int(df_d["yr"].max()) <= 2023, "LOCKED TEST VIOLATION!"
    d_names = [col for col in df_d.columns if col.startswith("d_")]
    df_d["date_key"] = df_d["date"].dt.strftime("%Y-%m-%d")
    d_map = {k: row for k, row in zip(df_d["date_key"], df_d[d_names].to_numpy(dtype=np.float32))}

    # Exact Phase 1b train/val active hour splits
    tr_pos_hrs = man["tr_active_pos_hours"]
    tr_neg_hrs = man["tr_sampled_neg_hours"]
    tr_neg_pop_hrs = man["tr_active_neg_pop_hours"]
    val_act_hrs = man["val_active_hours"]

    tr_pos_ok = np.array([int(h) for h in tr_pos_hrs if h_ok[h_idx_map[int(h)]]], dtype=np.int32)
    tr_neg_ok = np.array([int(h) for h in tr_neg_hrs if h_ok[h_idx_map[int(h)]]], dtype=np.int32)
    val_act_ok = np.array([int(h) for h in val_act_hrs if h_ok[h_idx_map[int(h)]]], dtype=np.int32)

    neg_w_by_yr = {}
    for y in range(2015, 2022):
        pop_y = int((years[tr_neg_pop_hrs] == y).sum())
        samp_ok_y = int((years[tr_neg_ok] == y).sum())
        neg_w_by_yr[y] = float(pop_y) / float(samp_ok_y)
    tr_hrs_ok = np.sort(np.concatenate([tr_pos_ok, tr_neg_ok]))
    pos_set = set(int(h) for h in tr_pos_ok)
    tr_hw = np.array([1.0 if int(h) in pos_set else neg_w_by_yr[int(years[int(h)])] for h in tr_hrs_ok], dtype=np.float32)

    # Build Phase 1b base matrix
    store = SurfaceFeatureStore(P1_DATA)
    a1_names = store.feature_names
    n_p1a = len(a1_names)
    base_names = a1_names + h_names + e_names
    n_base = len(base_names)
    n_b = len(b_names)
    n_c = len(c_names)
    n_d = len(d_names)
    assert n_base == 328, f"Expected 328 Phase 1b features, got {n_base}"

    def build_base_and_bcd(hrs_arr):
        T = len(hrs_arr)
        Xb = np.empty((T, 263, n_base), dtype=np.float32)
        B = np.empty((T, 263, n_b), dtype=np.float32)
        D = np.empty((T, 263, n_d), dtype=np.float32)
        for ti, h in enumerate(hrs_arr):
            hi = int(h)
            idx_h = h_idx_map[hi]
            Xb[ti, :, :n_p1a] = store.build_block_for_hours(hi, hi + 1)[0]
            Xb[ti, :, n_p1a:] = H_full[idx_h]
            B[ti] = B_full[idx_h]
            dk = hours[hi].strftime("%Y-%m-%d")
            D[ti] = d_map[dk][None, :]
        C = np.broadcast_to(C_mat[None, :, :], (T, 263, n_c)).copy()
        Xb2 = Xb.reshape(-1, n_base)
        del Xb
        Xa, a_names = build_block_a_ratios(Xb2, base_names)
        X_all = np.concatenate([
            Xb2,
            Xa,
            B.reshape(-1, n_b),
            C.reshape(-1, n_c),
            D.reshape(-1, n_d),
        ], axis=1).astype(np.float32)
        return X_all, a_names

    t1 = time.time()
    X_tr, ratio_names = build_base_and_bcd(tr_hrs_ok)
    tr_yr_row = np.repeat(years[tr_hrs_ok], 263)
    tr_w_row = np.repeat(tr_hw, 263).astype(np.float64)
    y_tr = {hz: lab[hz][tr_hrs_ok].reshape(-1).astype(np.uint8) for hz in HORIZONS}
    print(f"  X_tr: {X_tr.shape} ({X_tr.nbytes/1e9:.2f} GB) built in {time.time()-t1:.1f}s", flush=True)

    t2 = time.time()
    X_va, _ = build_base_and_bcd(val_act_ok)
    print(f"  X_va: {X_va.shape} ({X_va.nbytes/1e9:.2f} GB) built in {time.time()-t2:.1f}s", flush=True)

    all_names = base_names + ratio_names + b_names + c_names + d_names
    n_a = len(ratio_names)
    print(f"  Blocks: Base={n_base}, A(ratios)={n_a}, B(bayes)={n_b}, C(nlcd/water)={n_c}, D(macro)={n_d}, TOTAL={len(all_names)}", flush=True)

    # Column indices for each block
    idx_base = np.arange(0, n_base)
    idx_A = np.arange(n_base, n_base + n_a)
    idx_B = np.arange(n_base + n_a, n_base + n_a + n_b)
    b_prior_only_mask = np.array([not any(k in nm for k in ("_torn_cnt_", "_ef2_cnt_", "dist_nearest_torn")) for nm in b_names])
    idx_B_priors = idx_B[b_prior_only_mask]
    idx_C = np.arange(n_base + n_a + n_b, n_base + n_a + n_b + n_c)
    idx_D = np.arange(n_base + n_a + n_b + n_c, len(all_names))

    # Ground-truth full 2022-2023 validation matrices (4,607,760 cell-hours)
    y_va_full = {hz: lab[hz][val_h_all] for hz in HORIZONS}
    val_act_ok_local = val_act_ok - val_h_all[0]
    brier_climo = {hz: float(np.mean((y_va_full[hz].ravel() - vp[f"{hz}_climo"].ravel()) ** 2)) for hz in HORIZONS}

    # Exact Phase 1b LightGBM hyperparameters
    base_params = dict(
        objective="binary", metric="average_precision",
        learning_rate=0.04, num_leaves=31, min_child_samples=100,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.6,
        reg_alpha=1.5, reg_lambda=8.0, n_jobs=8, verbose=-1, force_col_wise=True,
    )

    ablation_results = {}
    tuning_results = {}
    winning_info = {}
    shap_tops = {}
    va_preds_save = {"val_hours_utc": vp["val_hours_utc"]}

    for hz in HORIZONS:
        print(f"\n==================== HORIZON: {hz} ====================", flush=True)
        ab_list = []
        r0 = eval_config("0_phase1b_base", idx_base, X_tr, y_tr[hz], tr_yr_row, tr_w_row, X_va, y_va_full, vp, val_act_ok_local, brier_climo, hz, base_params)
        ab_list.append(r0)
        rA = eval_config("1_plus_blockA_ratios", np.concatenate([idx_base, idx_A]), X_tr, y_tr[hz], tr_yr_row, tr_w_row, X_va, y_va_full, vp, val_act_ok_local, brier_climo, hz, base_params)
        ab_list.append(rA)
        rB = eval_config("2_plus_blockB_bayes_all", np.concatenate([idx_base, idx_B]), X_tr, y_tr[hz], tr_yr_row, tr_w_row, X_va, y_va_full, vp, val_act_ok_local, brier_climo, hz, base_params)
        ab_list.append(rB)
        rBp = eval_config("2b_plus_blockB_priors_only", np.concatenate([idx_base, idx_B_priors]), X_tr, y_tr[hz], tr_yr_row, tr_w_row, X_va, y_va_full, vp, val_act_ok_local, brier_climo, hz, base_params)
        ab_list.append(rBp)
        rC = eval_config("3_plus_blockC_urban_water", np.concatenate([idx_base, idx_C]), X_tr, y_tr[hz], tr_yr_row, tr_w_row, X_va, y_va_full, vp, val_act_ok_local, brier_climo, hz, base_params)
        ab_list.append(rC)
        rD = eval_config("4_plus_blockD_macro", np.concatenate([idx_base, idx_D]), X_tr, y_tr[hz], tr_yr_row, tr_w_row, X_va, y_va_full, vp, val_act_ok_local, brier_climo, hz, base_params)
        ab_list.append(rD)
        rAll = eval_config("5_all_blocks_combined", np.arange(len(all_names)), X_tr, y_tr[hz], tr_yr_row, tr_w_row, X_va, y_va_full, vp, val_act_ok_local, brier_climo, hz, base_params)
        ab_list.append(rAll)

        # STRICTLY leak-free feature-block selection using 2015-2021 year-blocked OOF AP!
        oof0 = r0["oof_weighted_pr_auc"]
        win_cols = [idx_base]
        kept = ["base(328)"]
        if rA["oof_weighted_pr_auc"] > oof0:
            win_cols.append(idx_A); kept.append(f"A_ratios({n_a})")
        # Pick better of B_all vs B_priors_only if > oof0
        if max(rB["oof_weighted_pr_auc"], rBp["oof_weighted_pr_auc"]) > oof0:
            if rB["oof_weighted_pr_auc"] >= rBp["oof_weighted_pr_auc"]:
                win_cols.append(idx_B); kept.append(f"B_bayes_all({n_b})")
            else:
                win_cols.append(idx_B_priors); kept.append(f"B_priors_only({len(idx_B_priors)})")
        if rC["oof_weighted_pr_auc"] > oof0:
            win_cols.append(idx_C); kept.append(f"C_urban_water({n_c})")
        if rD["oof_weighted_pr_auc"] > oof0:
            win_cols.append(idx_D); kept.append(f"D_macro({n_d})")

        win_idx = np.concatenate(win_cols)
        print(f"  -> OOF-selected winning blocks for {hz}: {', '.join(kept)} (total={len(win_idx)} feats)", flush=True)
        rWin = eval_config("6_oof_winning_subset", win_idx, X_tr, y_tr[hz], tr_yr_row, tr_w_row, X_va, y_va_full, vp, val_act_ok_local, brier_climo, hz, base_params)
        ab_list.append(rWin)
        ablation_results[hz] = ab_list

        # Hyperparameter tuning strictly on 2015-2021 OOF AP over win_idx!
        print(f"  --- Hyperparameter Tuning ({hz}, {len(win_idx)} feats, selected by 2015-2021 OOF AP) ---", flush=True)
        grid_cfgs = [
            ("t0_default",     base_params),
            ("t1_deep_reg",    {**base_params, "learning_rate": 0.03, "num_leaves": 63, "min_child_samples": 180, "colsample_bytree": 0.5, "reg_alpha": 3.0, "reg_lambda": 15.0}),
            ("t2_shallow_reg", {**base_params, "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 120, "colsample_bytree": 0.55, "reg_alpha": 2.0, "reg_lambda": 12.0}),
            ("t3_high_reg_mc", {**base_params, "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 250, "colsample_bytree": 0.45, "subsample": 0.75, "reg_alpha": 5.0, "reg_lambda": 25.0}),
            ("t4_extratrees",  {**base_params, "learning_rate": 0.035, "num_leaves": 31, "min_child_samples": 150, "colsample_bytree": 0.5, "extra_trees": True, "reg_alpha": 2.0, "reg_lambda": 10.0}),
        ]
        t_list = []
        best_cfg = None
        best_oof = -1.0
        for cname, cparams in grid_cfgs:
            rc = eval_config(cname, win_idx, X_tr, y_tr[hz], tr_yr_row, tr_w_row, X_va, y_va_full, vp, val_act_ok_local, brier_climo, hz, cparams)
            t_list.append({**rc, "params": {k: v for k, v in cparams.items() if k not in ("n_jobs", "verbose")}})
            if rc["oof_weighted_pr_auc"] > best_oof:
                best_oof = rc["oof_weighted_pr_auc"]
                best_cfg = (cname, cparams)

        # Final 3-seed bagged model using best OOF-selected config!
        print(f"  -> Best OOF tuned config for {hz}: {best_cfg[0]} (OOF_AP={best_oof:.6f}); fitting 3-seed bag...", flush=True)
        rBag, bag_models, cal_iso, cal_beta, p_iso, p_beta, oof_raw, va_raw = eval_config(
            f"7_tuned_3seed_{best_cfg[0]}", win_idx, X_tr, y_tr[hz], tr_yr_row, tr_w_row,
            X_va, y_va_full, vp, val_act_ok_local, brier_climo, hz, best_cfg[1],
            seeds=(42, 123, 777), save_bundle=True
        )
        t_list.append({**rBag, "params": {k: v for k, v in best_cfg[1].items() if k not in ("n_jobs", "verbose")}})
        tuning_results[hz] = t_list
        winning_info[hz] = {"kept_blocks": kept, "n_features": int(len(win_idx)), "best_config": best_cfg[0], "oof_weighted_pr_auc": rBag["oof_weighted_pr_auc"]}

        # Save winning model bundle & val predictions
        sel_names = [all_names[i] for i in win_idx]
        joblib.dump({"models": bag_models, "cal_iso": cal_iso, "cal_beta": cal_beta, "feature_names": sel_names, "win_idx": win_idx, "params": best_cfg[1]}, MOD2 / f"model_p2_tuned_{hz}.joblib")
        va_preds_save[f"{hz}_p2_iso"] = p_iso.astype(np.float32)
        va_preds_save[f"{hz}_p2_beta"] = p_beta.astype(np.float32)

        # Compute SHAP top-25 on validation subset (positives + 15k random active rows)
        pos_m = lab[hz][val_act_ok].reshape(-1) > 0
        rng = np.random.default_rng(RNG_SEED)
        neg_idx = np.where(~pos_m)[0]
        sub_idx = np.concatenate([np.where(pos_m)[0], rng.choice(neg_idx, size=min(15000, len(neg_idx)), replace=False)])
        expl = shap.TreeExplainer(bag_models[0])
        sv = expl.shap_values(X_va[sub_idx][:, win_idx])
        if isinstance(sv, list):
            sv = sv[1]
        mean_abs = np.abs(sv).mean(axis=0)
        order = np.argsort(mean_abs)[::-1]
        shap_df = pd.DataFrame({
            "feature": [sel_names[i] for i in order],
            "mean_abs_shap": mean_abs[order],
            "gain": bag_models[0].booster_.feature_importance(importance_type="gain")[order],
        })
        shap_df.to_csv(MOD2 / f"shap_p2_tuned_{hz}.csv", index=False)
        shap_tops[hz] = shap_df.head(20).to_dict(orient="records")
        (MET2 / f"checkpoint_{hz}.json").write_text(json.dumps({"ablation": ablation_results[hz], "tuning": tuning_results[hz], "winning_info": winning_info[hz], "shap_top20": shap_tops[hz]}, indent=2))
        print(f"  Top 10 SHAP ({hz}): " + ", ".join(f"{r['feature']}({r['mean_abs_shap']:.3f})" for r in shap_tops[hz][:10]), flush=True)

    np.savez_compressed(CACHE2 / "val_predictions_p2_2022_2023.npz", **va_preds_save)

    # Quick Rolling Fork Case comparison (Mar 24 2023 23:00 UTC / 6:00 PM CDT, y_1_6h)
    rf_ts = pd.Timestamp("2023-03-24 23:00:00", tz="UTC")
    rf_local = int(np.where(hours[val_h_all] == rf_ts)[0][0])
    p1b_vp = np.load(P1B_CACHE / "val_predictions_1b_2022_2023.npz")
    p1b_rf = p1b_vp["y_1_6h_1b"][rf_local]
    p2_rf = va_preds_save["y_1_6h_p2_iso"][rf_local]
    y_rf = y_va_full["y_1_6h"][rf_local]
    rk_1b = np.argsort(np.argsort(-p1b_rf)) + 1
    rk_p2 = np.argsort(np.argsort(-p2_rf)) + 1
    rf_summary = {
        "n_pos_cells": int(y_rf.sum()),
        "mean_p_pos_1b": round(float(p1b_rf[y_rf > 0].mean()), 5),
        "mean_p_pos_p2": round(float(p2_rf[y_rf > 0].mean()), 5),
        "median_rank_pos_1b": int(np.median(rk_1b[y_rf > 0])),
        "median_rank_pos_p2": int(np.median(rk_p2[y_rf > 0])),
    }
    print(f"\n=== ROLLING FORK CASE (Mar 24 2023 23Z, y_1_6h): mean p(pos) 1b={100*rf_summary['mean_p_pos_1b']:.2f}% -> p2={100*rf_summary['mean_p_pos_p2']:.2f}%, median rank {rf_summary['median_rank_pos_1b']} -> {rf_summary['median_rank_pos_p2']}", flush=True)

    out = {
        "feature_block_counts": {
            "base_phase1b": n_base, "block_a_ratios": n_a, "block_b_bayes": n_b,
            "block_c_nlcd_water": n_c, "block_d_macro": n_d, "total_candidate": len(all_names),
        },
        "ablation": ablation_results,
        "tuning": tuning_results,
        "winning_info": winning_info,
        "shap_top20": shap_tops,
        "rolling_fork_case_20230324_23z": rf_summary,
        "elapsed_sec": round(time.time() - t_start, 1),
        "test_set_status": "2024-2025 STRICTLY LOCKED — never loaded, scored, or tuned",
    }
    (MET2 / "phase2_ablation_2022_2023.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved {MET2 / 'phase2_ablation_2022_2023.json'} in {time.time()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
