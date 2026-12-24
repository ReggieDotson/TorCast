"""Stage 3: Complete Phase 3 Phase 3 Ablation, Two-Stage Occurrence x Location,
Clean Post-Blend Calibration, Multi-Lead Monotonicity, Block Bootstrap & Champion Saving.

STRICT SCIENTIFIC RULES:
  - 2024-2025 test set is STRICTLY LOCKED (never loaded, scored, tuned, or inspected).
  - Every model selects hyperparameters/early stopping/blend weights strictly on 2015-2021 OOF.
  - Every model is evaluated on FULL 2022-2023 validation set (4,607,760 cell-hours).
  - Incremental JSON checkpointing after every single step!
"""
import os
import sys, json, time, gc, warnings, importlib.util
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import lightgbm as lgb
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.environ.get("TORCAST_WORKSPACE", ".") + "/phase1/scripts")
sys.path.insert(0, os.environ.get("TORCAST_WORKSPACE", ".") + "/phase1b/scripts")
sys.path.insert(0, os.environ.get("TORCAST_WORKSPACE", ".") + "/phase3/scripts")
from feature_builder import SurfaceFeatureStore
import eval_utils as eu

spec = importlib.util.spec_from_file_location("p1b_mod", os.environ.get("TORCAST_WORKSPACE", ".") + "/phase1b/scripts/06_train_and_validate_1b.py")
p1b = importlib.util.module_from_spec(spec); spec.loader.exec_module(p1b)

spec_a = importlib.util.spec_from_file_location("p2_04", os.environ.get("TORCAST_WORKSPACE", ".") + "/phase2/scripts/04_phase2_ablation_and_tuning.py")
p2_04 = importlib.util.module_from_spec(spec_a); spec_a.loader.exec_module(p2_04)

P1_DATA = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1/data"
P1B_CACHE = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1b/cache"
P2_CACHE = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase2/cache"
P3 = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase3"
CACHE3 = P3 / "cache"
MOD3 = P3 / "models"
MET3 = P3 / "metrics"
MOD3.mkdir(parents=True, exist_ok=True)
MET3.mkdir(parents=True, exist_ok=True)

SEEDS = (42, 1337, 2025)

def era_oof_breakdown(yrs_row, y_tr, oof_raw, tr_w_row):
    """Report 2015-2021 OOF weighted PR-AUC by HRRR era (diagnostic check)."""
    out = {}
    for label, m in [
        ("v1_v2_2015_2017", yrs_row <= 2017),
        ("v2_v3_2018_2020", (yrs_row >= 2018) & (yrs_row <= 2020)),
        ("v4_2021", yrs_row == 2021),
    ]:
        if y_tr[m].sum() >= 5:
            out[label] = round(float(average_precision_score(y_tr[m], oof_raw[m], sample_weight=tr_w_row[m])), 5)
    return out

def year_blocks_for(yrs_arr):
    """3 non-overlapping multi-year blocks aligned to HRRR eras (2015-17 v1/v2, 2018-19 v2/v3, 2020-21 v3/v4)."""
    u = sorted(np.unique(yrs_arr))
    if len(u) <= 3:
        return [yrs_arr == y for y in u]
    b0 = yrs_arr <= 2017
    b1 = (yrs_arr >= 2018) & (yrs_arr <= 2019)
    b2 = yrs_arr >= 2020
    return [m for m in (b0, b1, b2) if m.any()]

def fit_lgb_bag(cols, X_tr, y_tr, tr_yr_row, tr_w_row, X_va, params, seeds=SEEDS, use_sample_weight=False, max_est=450):
    Xtr = np.ascontiguousarray(X_tr[:, cols], dtype=np.float32)
    Xva = np.ascontiguousarray(X_va[:, cols], dtype=np.float32)
    blocks = year_blocks_for(tr_yr_row)
    oof_raw = np.zeros(len(y_tr), dtype=np.float64)
    cv_iters = []
    for m_va in blocks:
        m_tr = ~m_va
        clf_cv = lgb.LGBMClassifier(**{**params, "n_estimators": max_est, "random_state": seeds[0]})
        kw = {"sample_weight": tr_w_row[m_tr]} if use_sample_weight else {}
        clf_cv.fit(
            Xtr[m_tr], y_tr[m_tr],
            eval_set=[(Xtr[m_va], y_tr[m_va])],
            callbacks=[lgb.early_stopping(30, verbose=False)],
            **kw,
        )
        oof_raw[m_va] = clf_cv.predict_proba(Xtr[m_va])[:, 1]
        cv_iters.append(int(clf_cv.best_iteration_ or 80))
        del clf_cv
    n_trees = int(np.clip(np.median(cv_iters), 60, max_est))
    models = []
    va_raw = np.zeros(len(Xva), dtype=np.float64)
    for sd in seeds:
        clf = lgb.LGBMClassifier(**{**params, "n_estimators": n_trees, "random_state": sd})
        if use_sample_weight:
            clf.fit(Xtr, y_tr, sample_weight=tr_w_row)
        else:
            clf.fit(Xtr, y_tr)
        models.append(clf)
        va_raw += clf.predict_proba(Xva)[:, 1] / len(seeds)
    del Xtr, Xva; gc.collect()
    return oof_raw, va_raw, models, n_trees, cv_iters

def calibrate_and_eval(name, oof_raw, va_raw, y_tr, tr_w_row, tr_yr_row, y_va_full, vp_hz, val_act_ok_local, brier_climo_hz, val_hours_utc, hz):
    oof_ap = float(average_precision_score(y_tr, oof_raw, sample_weight=tr_w_row))
    era = era_oof_breakdown(tr_yr_row, y_tr, oof_raw, tr_w_row)
    res_cal = {}
    p_fulls = {}
    cals = {}
    for cm in ("isotonic", "beta_cal"):
        cal = p1b.fit_calibrator(cm, oof_raw, y_tr, tr_w_row)
        p_full = vp_hz.copy()
        p_full[val_act_ok_local] = p1b.apply_calibrator(cal, va_raw).reshape(len(val_act_ok_local), 263)
        met = eu.evaluate_model_full(y_va_full, p_full, brier_climo_hz, val_hours_utc)
        res_cal[cm] = met
        p_fulls[cm] = p_full
        cals[cm] = cal
    iso = res_cal["isotonic"]; bet = res_cal["beta_cal"]
    print(
        f"  [{hz}] {name:30s} | OOF={oof_ap:.5f} | "
        f"ISO PR={iso['pr_auc']:.5f} ({iso['pr_auc_lift']:5.1f}x) BSS={iso['bss_vs_climo']:+.5f} cal={iso['calib_ratio']:.3f} POD1={100*iso['top_1pct_pod']:.1f}% R@20={100*iso['recall_at_20']:.1f}% RF={iso['rolling_fork']['top20_hits']}/12(r={iso['rolling_fork']['median_rank']}) | "
        f"BETA PR={bet['pr_auc']:.5f} ({bet['pr_auc_lift']:5.1f}x) BSS={bet['bss_vs_climo']:+.5f}",
        flush=True,
    )
    return {
        "name": name, "oof_weighted_pr_auc": round(oof_ap, 6), "oof_by_hrrr_era": era,
        "isotonic": iso, "beta_cal": bet,
    }, p_fulls, cals

def run_blend_exp(name, cols, X_tr, y_tr, tr_yr_row, tr_w_row, X_va, y_va_full, vp_hz, val_act_ok_local, brier_climo_hz, val_hours_utc, hz, params_gbdt, params_et, w_gbdt=0.55, save_models=False, seeds=(42,)):
    t0 = time.time()
    oof_g, va_g, m_g, nt_g, it_g = fit_lgb_bag(cols, X_tr, y_tr, tr_yr_row, tr_w_row, X_va, params_gbdt, seeds=seeds)
    oof_e, va_e, m_e, nt_e, it_e = fit_lgb_bag(cols, X_tr, y_tr, tr_yr_row, tr_w_row, X_va, params_et, seeds=seeds)
    # Blend in probability space (same as Phase 2), calibrate ONCE after blend!
    oof_bl = w_gbdt * oof_g + (1.0 - w_gbdt) * oof_e
    va_bl = w_gbdt * va_g + (1.0 - w_gbdt) * va_e
    rec, p_fulls, cals = calibrate_and_eval(name, oof_bl, va_bl, y_tr, tr_w_row, tr_yr_row, y_va_full, vp_hz, val_act_ok_local, brier_climo_hz, val_hours_utc, hz)
    rec["n_features"] = int(len(cols))
    rec["n_trees_gbdt"] = nt_g; rec["n_trees_et"] = nt_e
    rec["w_gbdt"] = w_gbdt; rec["elapsed_sec"] = round(time.time() - t0, 1)
    rec["gbdt_only_oof"] = round(float(average_precision_score(y_tr, oof_g, sample_weight=tr_w_row)), 6)
    rec["et_only_oof"] = round(float(average_precision_score(y_tr, oof_e, sample_weight=tr_w_row)), 6)
    bundle = {"models_gbdt": m_g, "models_et": m_e, "cals": cals, "w_gbdt": w_gbdt, "cols": cols} if save_models else None
    return rec, p_fulls, oof_bl, va_bl, oof_g, va_g, oof_e, va_e, bundle

def build_hour_summary(X_3d, feat_names, hrs_idx, hours_dt):
    """Build compact hour-level regional summary matrix (T, ~58) for Stage 1 Occurrence model."""
    wanted = [
        ("h_stp_max", [2.0, 4.0]),
        ("h_srh1_max", [150.0, 300.0]),
        ("h_srh3_max", [200.0, 400.0]),
        ("h_mlcape_mean", [1000.0, 2000.0]),
        ("h_refc_max", [45.0, 55.0]),
        ("h_sh6_max", [20.0]),
        ("uh25_f04_max", [25.0, 75.0]),
        ("uh02_f04_max", [10.0, 30.0]),
        ("uh25_16_max", [25.0, 75.0]),
        ("uvv_f04_max", [10.0]),
        ("w_to_active_cell", [1.0]),
        ("w_to_cnt_3h_cell", [1.0]),
        ("w_sv_active_cell", [1.0]),
        ("w_sv_cnt_3h_cell", [1.0]),
    ]
    feats = []
    names = []
    for nm, thrs in wanted:
        if nm not in feat_names:
            continue
        j = feat_names.index(nm)
        mat = X_3d[:, :, j].astype(np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            feats.append(np.nanmax(mat, axis=1)); names.append(f"reg_{nm}_max")
            feats.append(np.nanpercentile(mat, 95, axis=1)); names.append(f"reg_{nm}_p95")
            feats.append(np.nanmean(mat, axis=1)); names.append(f"reg_{nm}_mean")
            for th in thrs:
                feats.append(np.nansum(mat >= th, axis=1)); names.append(f"reg_{nm}_cnt_ge{th:g}")
    # Also add diurnal & seasonal cyclical features
    ts = hours_dt[hrs_idx]
    doy = ts.dayofyear.to_numpy()
    hod = ts.hour.to_numpy()
    feats.extend([
        np.sin(2*np.pi*doy/365.25), np.cos(2*np.pi*doy/365.25),
        np.sin(2*np.pi*hod/24.0), np.cos(2*np.pi*hod/24.0),
    ])
    names.extend(["reg_sin_doy", "reg_cos_doy", "reg_sin_hod", "reg_cos_hod"])
    S = np.column_stack(feats).astype(np.float32)
    return S, names

def main():
    t_start = time.time()
    print("=== PHASE 3 (RESUME after OOM): Phase 3 Ablation BENCHMARK (2024-2025 STRICTLY LOCKED!) ===", flush=True)

    lab = np.load(P1_DATA / "labels_matrix_2015_2025.npz")
    hours = pd.date_range("2015-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz="UTC")
    years = hours.year.to_numpy()
    valid_h = lab["valid_horizon"].astype(bool)
    val_h_all = np.where((years >= 2022) & (years <= 2023) & valid_h)[0]
    assert int(years[val_h_all].max()) == 2023, "LOCKED TEST VIOLATION!"

    vp = np.load(P1_DATA / "val_predictions_2022_2023.npz")
    vp1b = np.load(Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1b/cache/val_predictions_1b_2022_2023.npz")
    man = np.load(P1B_CACHE / "active_hours_manifest.npz")
    val_hours_utc = vp["val_hours_utc"]

    # Load HRRR F00 + extras
    hr = np.load(P1B_CACHE / "hrrr_features_7k.npz", allow_pickle=True)
    h_idx_map = {int(h): i for i, h in enumerate(hr["hour_idx"])}
    h_ok = hr["ok_mask"]
    h_names = hr["feature_names"].tolist()
    H_raw = hr["features"]
    assert int(hours[hr["hour_idx"]].year.max()) <= 2023
    E_raw, e_names = p1b.engineer_hrrr_extras(H_raw, h_names)
    H_full = np.concatenate([H_raw, E_raw], axis=-1).astype(np.float32)
    del H_raw, E_raw

    # Load Phase 2 old Block B (for exact P2_clean_baseline reproduction)
    bb_old = np.load(P2_CACHE / "block_b_bayes.npz", allow_pickle=True)
    B_old = bb_old["features"]; b_old_names = bb_old["feature_names"].tolist()
    # Load Phase 3 fixed Block B (delayed 30d + R1 fixed)
    bb_fix = np.load(CACHE3 / "block_b_fixed_delayed.npz", allow_pickle=True)
    B_fix = bb_fix["features"]; b_fix_names = bb_fix["feature_names"].tolist()
    # Load Phase 2 Block C (NLCD urban/water)
    df_c = pd.read_parquet(P2_CACHE / "block_c_nlcd_water.parquet")
    grid_df = pd.read_parquet(P1_DATA / "grid_cells.parquet")
    df_c = df_c.set_index("cell_id").reindex(grid_df["cell_id"].astype(str)).reset_index()
    c_names = [col for col in df_c.columns if col != "cell_id" and df_c[col].std() > 0]
    C_mat = df_c[c_names].to_numpy(dtype=np.float32)
    # Load Phase 3 NWS warnings (strictly utc_issue <= t!)
    nw = np.load(CACHE3 / "nws_warnings_7k.npz", allow_pickle=True)
    W_full = nw["features"]; w_names = nw["feature_names"].tolist()
    # Drop constant columns (e.g. w_to_obs_active_cell)
    keep_w = [i for i, nm in enumerate(w_names) if W_full[:, :, i].std() > 0]
    W_full = W_full[:, :, keep_w]; w_names = [w_names[i] for i in keep_w]
    # Load Phase 3 earlier-run HRRR UH (t-2h)
    uh = np.load(CACHE3 / "hrrr_uh_earlier_run.npz", allow_pickle=True)
    U_full = uh["features"]; u_names = uh["feature_names"].tolist()
    # Load Phase 3 Block B_doy (custom Bayesian seasonal circular DOY + 2nd harmonic + cell x season x DN + seasonal anomalies!)
    bdoy = np.load(CACHE3 / "block_b_doy.npz", allow_pickle=True)
    Bdoy_full = bdoy["features"]; bdoy_names = bdoy["feature_names"].tolist()
    assert np.array_equal(bdoy["hour_idx"], hr["hour_idx"])
    # Load Phase 3 Stage 2 advective + relative + UH interactions
    s2 = np.load(CACHE3 / "stage2_adv_rel_7k.npz", allow_pickle=True)
    S2_full = s2["features"]; s2_names = s2["feature_names"].tolist()
    n_uh_int = int(s2["uh_int_count"]); n_adv = int(s2["adv_count"]); n_rel = int(s2["rel_count"])
    assert np.array_equal(uh["hour_idx"], hr["hour_idx"])
    assert np.array_equal(nw["hour_idx"], hr["hour_idx"])
    assert np.array_equal(s2["hour_idx"], hr["hour_idx"])

    tr_pos_ok = np.array([int(h) for h in man["tr_active_pos_hours"] if h_ok[h_idx_map[int(h)]]], dtype=np.int32)
    tr_neg_ok = np.array([int(h) for h in man["tr_sampled_neg_hours"] if h_ok[h_idx_map[int(h)]]], dtype=np.int32)
    val_act_ok = np.array([int(h) for h in man["val_active_hours"] if h_ok[h_idx_map[int(h)]]], dtype=np.int32)
    neg_w_by_yr = {y: float((years[man["tr_active_neg_pop_hours"]] == y).sum()) / float((years[tr_neg_ok] == y).sum()) for y in range(2015, 2022)}
    tr_hrs_ok = np.sort(np.concatenate([tr_pos_ok, tr_neg_ok]))
    pos_set = set(int(h) for h in tr_pos_ok)
    tr_hw = np.array([1.0 if int(h) in pos_set else neg_w_by_yr[int(years[int(h)])] for h in tr_hrs_ok], dtype=np.float32)

    store = SurfaceFeatureStore(P1_DATA)
    a1_names = store.feature_names; n_p1a = len(a1_names)
    base_names = a1_names + h_names + e_names
    n_base = len(base_names)

    # Assemble single contiguous feature matrix X_tr (T_tr*263, P) and X_va (T_va*263, P)
    def build_matrix(hrs_arr):
        T = len(hrs_arr)
        Xb = np.empty((T, 263, n_base), dtype=np.float32)
        Bo = np.empty((T, 263, len(b_old_names)), dtype=np.float32)
        Bf = np.empty((T, 263, len(b_fix_names)), dtype=np.float32)
        Ww = np.empty((T, 263, len(w_names)), dtype=np.float32)
        Uu = np.empty((T, 263, len(u_names)), dtype=np.float32)
        S2 = np.empty((T, 263, len(s2_names)), dtype=np.float32)
        Bd = np.empty((T, 263, len(bdoy_names)), dtype=np.float32)
        for ti, h in enumerate(hrs_arr):
            hi = int(h); ih = h_idx_map[hi]
            Xb[ti, :, :n_p1a] = store.build_block_for_hours(hi, hi + 1)[0]
            Xb[ti, :, n_p1a:] = H_full[ih]
            Bo[ti] = B_old[ih]
            Bf[ti] = B_fix[ih]
            Ww[ti] = W_full[ih]
            Uu[ti] = U_full[ih]
            S2[ti] = S2_full[ih]
            Bd[ti] = Bdoy_full[ih]
        Cc = np.broadcast_to(C_mat[None, :, :], (T, 263, len(c_names))).copy()
        Xb2 = Xb.reshape(-1, n_base); del Xb
        Xa, r_names = p2_04.build_block_a_ratios(Xb2, base_names)
        X = np.concatenate([
            Xb2, Xa,
            Bo.reshape(-1, len(b_old_names)),
            Bf.reshape(-1, len(b_fix_names)),
            Cc.reshape(-1, len(c_names)),
            Ww.reshape(-1, len(w_names)),
            Uu.reshape(-1, len(u_names)),
            S2.reshape(-1, len(s2_names)),
            Bd.reshape(-1, len(bdoy_names)),
        ], axis=1).astype(np.float32)
        return X, r_names

    print("  Building unified feature matrices...", flush=True)
    X_tr, r_names = build_matrix(tr_hrs_ok)
    X_va, _ = build_matrix(val_act_ok)
    del H_full, B_old, B_fix, W_full, U_full, S2_full, Bdoy_full, store, hr, bb_old, bb_fix, nw, uh, s2, bdoy
    gc.collect()
    n_a = len(r_names); n_bo = len(b_old_names); n_bf = len(b_fix_names)
    n_c = len(c_names); n_w = len(w_names); n_u = len(u_names); n_s2 = len(s2_names); n_bd = len(bdoy_names)
    all_names = base_names + r_names + b_old_names + b_fix_names + c_names + w_names + u_names + s2_names + bdoy_names
    print(f"  X_tr={X_tr.shape}, X_va={X_va.shape}, total candidate cols={len(all_names)}", flush=True)

    # Column index slices
    o = 0
    idx_base = np.arange(o, o + n_base); o += n_base
    idx_A = np.arange(o, o + n_a); o += n_a
    idx_Bo = np.arange(o, o + n_bo); o += n_bo
    idx_Bf = np.arange(o, o + n_bf); o += n_bf
    idx_C = np.arange(o, o + n_c); o += n_c
    idx_W = np.arange(o, o + n_w); o += n_w
    idx_U = np.arange(o, o + n_u); o += n_u
    idx_UhInt = np.arange(o, o + n_uh_int); o += n_uh_int
    idx_Adv = np.arange(o, o + n_adv); o += n_adv
    idx_Rel = np.arange(o, o + n_rel); o += n_rel
    idx_Bdoy = np.arange(o, o + n_bd); o += n_bd

    # Old Phase 2 B_priors (17 cols, incl. buggy 1981 log_days_since)
    bo_p_mask = np.array([not any(k in nm for k in ("_torn_cnt_", "_ef2_cnt_", "dist_nearest_torn")) for nm in b_old_names])
    idx_Bo_priors = idx_Bo[bo_p_mask]
    # Fixed B slices
    idx_Bf_static = idx_Bf[:15]          # 15 strictly yr<=Y-1 EB priors & counts (R0!)
    idx_Bf_lag30  = idx_Bf[15:17]        # fixed >=30d delayed recency (R4!)
    idx_Bf_lag0   = idx_Bf[21:23]        # fixed 0d retrospective recency (R1 diag!)
    idx_Bf_r1up   = idx_Bf[23:28]        # fixed 0d retrospective up/local 6h/24h (R1 diag!)

    tr_yr_row = np.repeat(years[tr_hrs_ok], 263)
    tr_w_row = np.repeat(tr_hw, 263).astype(np.float64)
    y_tr = {hz: lab[hz][tr_hrs_ok].reshape(-1).astype(np.uint8) for hz in ("y_1_6h", "y_1_2h")}
    y_va_full = {hz: lab[hz][val_h_all] for hz in ("y_1_6h", "y_1_2h")}
    val_act_ok_local = val_act_ok - val_h_all[0]
    brier_climo = {hz: float(np.mean((y_va_full[hz].ravel() - vp[f"{hz}_climo"].ravel()) ** 2)) for hz in ("y_1_6h", "y_1_2h")}

    # Phase 2 winning tuned hyperparams per horizon
    p2_params = {
        "y_1_6h": (
            dict(objective="binary", metric="average_precision", learning_rate=0.035, num_leaves=15, min_child_samples=120, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_alpha=2.0, reg_lambda=12.0, n_jobs=8, verbose=-1, force_col_wise=True),
            dict(objective="binary", metric="average_precision", learning_rate=0.035, num_leaves=31, min_child_samples=150, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, extra_trees=True, reg_alpha=2.5, reg_lambda=12.0, n_jobs=8, verbose=-1, force_col_wise=True),
        ),
        "y_1_2h": (
            dict(objective="binary", metric="average_precision", learning_rate=0.04, num_leaves=31, min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_alpha=1.5, reg_lambda=8.0, n_jobs=8, verbose=-1, force_col_wise=True),
            dict(objective="binary", metric="average_precision", learning_rate=0.035, num_leaves=31, min_child_samples=150, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, extra_trees=True, reg_alpha=2.5, reg_lambda=12.0, n_jobs=8, verbose=-1, force_col_wise=True),
        ),
    }

    # Build Stage 1 hour-level summary matrices
    X_tr_3d = X_tr.reshape(len(tr_hrs_ok), 263, len(all_names))
    X_va_3d = X_va.reshape(len(val_act_ok), 263, len(all_names))
    S1_tr, s1_names = build_hour_summary(X_tr_3d, all_names, tr_hrs_ok, hours)
    S1_va, _ = build_hour_summary(X_va_3d, all_names, val_act_ok, hours)
    # Also save S1 matrices without UH/W? Keep full S1 for Stage 1!
    print(f"  Stage 1 hour summary matrices: S1_tr={S1_tr.shape}, S1_va={S1_va.shape}", flush=True)
    del X_tr_3d, X_va_3d

    uh_cov = json.loads((CACHE3 / "hrrr_uh_coverage.json").read_text()) if (CACHE3 / "hrrr_uh_coverage.json").exists() else {}
    nlcd_audit = json.loads((MET3 / "nlcd_bias_audit.json").read_text()) if (MET3 / "nlcd_bias_audit.json").exists() else {}

    RESUME_CKPT = MET3 / "phase3_ablation_2022_2023.partial_oom_1759.json"
    resume_prev = json.loads(RESUME_CKPT.read_text()) if RESUME_CKPT.exists() else {"experiments": {}}
    resume_done = {hz: {e["name"]: e for e in resume_prev["experiments"].get(hz, [])} for hz in ("y_1_6h", "y_1_2h")}
    print(f"  RESUME MODE: reusing completed metrics from {RESUME_CKPT.name}: "
          f"y_1_6h={[n for n in resume_done['y_1_6h']]} y_1_2h={[n for n in resume_done['y_1_2h']]}", flush=True)

    master = {
        "test_set_status": "2024-2025 STRICTLY LOCKED — never loaded, scored, or tuned",
        "hrrr_uh_coverage": uh_cov,
        "feature_counts": {
            "base": n_base, "block_a": n_a, "block_b_old_priors": int(len(idx_Bo_priors)),
            "block_b_fixed_static": int(len(idx_Bf_static)), "block_b_lag30d": 2,
            "block_c_nlcd_water": n_c, "nws_warnings": n_w, "hrrr_uh_earlier_run": n_u,
            "uh_interactions_trend": n_uh_int, "storm_motion_advective": n_adv, "within_hour_relative": n_rel, "block_b_doy": n_bd,
        },
        "experiments": {"y_1_6h": [], "y_1_2h": []},
        "stage1_hour_metrics": {},
        "two_stage_blend_weights": {},
        "monotonicity": {},
        "bootstrap_vs_p2_clean": {},
        "bootstrap_vs_p3_0_realtime": {},
        "champion": {},
    }

    def save_ckpt():
        master["elapsed_sec"] = round(time.time() - t_start, 1)
        (MET3 / "phase3_ablation_2022_2023.json").write_text(json.dumps(master, indent=2))

    # Store final prediction grids per horizon for monotonicity & bootstrap
    champ_preds_iso = {}
    champ_preds_bet = {}
    p2_preds_iso = {}
    p30_preds_iso = {}
    val_save = {"val_hours_utc": val_hours_utc}

    def resume_skip(hz, name, append=True):
        """Return saved record if this experiment already completed before the OOM kill."""
        rec = resume_done.get(hz, {}).get(name)
        if rec is None:
            return None
        if append:
            master["experiments"][hz].append(rec)
        iso = rec["isotonic"]; bet = rec["beta_cal"]
        print(f"  [{hz}] {name:30s} | REUSED from checkpoint | ISO PR={iso['pr_auc']:.5f} ({iso['pr_auc_lift']:5.1f}x) | BETA PR={bet['pr_auc']:.5f} ({bet['pr_auc_lift']:5.1f}x)", flush=True)
        return rec

    def resume_check(hz, name, rec):
        """Compare a retrained experiment against its pre-OOM checkpoint (determinism check)."""
        old = resume_done.get(hz, {}).get(name)
        if old is None:
            return
        d_iso = rec["isotonic"]["pr_auc"] - old["isotonic"]["pr_auc"]
        d_oof = rec.get("oof_weighted_pr_auc", 0) - old.get("oof_weighted_pr_auc", 0)
        master.setdefault("resume_determinism_check", {}).setdefault(hz, {})[name] = {
            "old_iso_pr_auc": old["isotonic"]["pr_auc"], "new_iso_pr_auc": rec["isotonic"]["pr_auc"],
            "delta_iso_pr_auc": round(d_iso, 6), "delta_oof": round(d_oof, 6)}
        print(f"    [resume-check {hz} {name}] dISO_PR={d_iso:+.6f} dOOF={d_oof:+.6f}", flush=True)

    for hz in ("y_1_6h", "y_1_2h"):
        print(f"\n==================== HORIZON: {hz} ====================", flush=True)
        pg, pe = p2_params[hz]
        use_a = (hz == "y_1_2h")
        core_base = np.concatenate([idx_base, idx_A]) if use_a else idx_base
        vp_hz = vp[f"{hz}_lgb"]

        # 0. Phase 1b reference
        p1b_met_iso = eu.evaluate_model_full(y_va_full[hz], vp1b[f"{hz}_1b"], brier_climo[hz], val_hours_utc)
        p1b_json = json.loads(Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1b/metrics/metrics_1b_2022_2023.json".read_text())
        p1b_bet_ref = p1b_json.get("calibration_diagnostics", {}).get(hz, {}).get("beta_cal", {})
        p1b_met_bet = {**p1b_met_iso, "pr_auc": p1b_bet_ref.get("pr_auc", p1b_met_iso["pr_auc"]), "pr_auc_lift": p1b_bet_ref.get("pr_auc_lift", p1b_met_iso["pr_auc_lift"]), "bss_vs_climo": p1b_bet_ref.get("bss_vs_climo", p1b_met_iso["bss_vs_climo"])}
        print(
            f"  [{hz}] {'0_P1b_reference':30s} |            | "
            f"ISO PR={p1b_met_iso['pr_auc']:.5f} ({p1b_met_iso['pr_auc_lift']:5.1f}x) BSS={p1b_met_iso['bss_vs_climo']:+.5f} cal={p1b_met_iso['calib_ratio']:.3f} POD1={100*p1b_met_iso['top_1pct_pod']:.1f}% R@20={100*p1b_met_iso['recall_at_20']:.1f}% RF={p1b_met_iso['rolling_fork']['top20_hits']}/12(r={p1b_met_iso['rolling_fork']['median_rank']}) | "
            f"BETA PR={p1b_met_bet['pr_auc']:.5f} ({p1b_met_bet['pr_auc_lift']:5.1f}x)",
            flush=True,
        )
        if resume_skip(hz, "0_P1b_reference") is None:
            master["experiments"][hz].append({"name": "0_P1b_reference", "isotonic": p1b_met_iso, "beta_cal": p1b_met_bet})
        save_ckpt()

        # 1. P2 clean baseline (3-seed LGB + 3-seed ET, BOTH halves saved!)
        c_p2 = np.concatenate([core_base, idx_Bo_priors, idx_C])
        p2_path = MOD3 / f"p2_clean_baseline_{hz}.joblib"
        if hz in resume_done and "1_P2_clean_baseline" in resume_done[hz] and p2_path.exists():
            b_p2 = joblib.load(p2_path)
            def _blend_pred(b, X):
                Xc = np.ascontiguousarray(X[:, b["cols"]], dtype=np.float32)
                g = np.mean([m.predict_proba(Xc)[:, 1] for m in b["models_gbdt"]], axis=0)
                e = np.mean([m.predict_proba(Xc)[:, 1] for m in b["models_et"]], axis=0)
                return b["w_gbdt"] * g + (1.0 - b["w_gbdt"]) * e
            va_p2 = _blend_pred(b_p2, X_va)
            pf_p2 = {}
            for cm in ("isotonic", "beta_cal"):
                p_full = vp_hz.copy()
                p_full[val_act_ok_local] = p1b.apply_calibrator(b_p2["cals"][cm], va_p2).reshape(len(val_act_ok_local), 263)
                pf_p2[cm] = p_full
            r_p2 = dict(resume_done[hz]["1_P2_clean_baseline"])
            repro = {cm: eu.evaluate_model_full(y_va_full[hz], pf_p2[cm], brier_climo[hz], val_hours_utc)["pr_auc"] for cm in ("isotonic", "beta_cal")}
            master.setdefault("resume_determinism_check", {}).setdefault(hz, {})["1_P2_clean_baseline_saved_bundle_reproduction"] = {
                "saved_iso_pr_auc": r_p2["isotonic"]["pr_auc"], "reproduced_iso_pr_auc": repro["isotonic"],
                "saved_beta_pr_auc": r_p2["beta_cal"]["pr_auc"], "reproduced_beta_pr_auc": repro["beta_cal"]}
            print(f"  [{hz}] 1_P2_clean_baseline            | REUSED saved bundle | repro ISO PR={repro['isotonic']:.5f} (saved {r_p2['isotonic']['pr_auc']:.5f}) BETA={repro['beta_cal']:.5f} (saved {r_p2['beta_cal']['pr_auc']:.5f})", flush=True)
        else:
            r_p2, pf_p2, oof_p2, va_p2, _, _, _, _, b_p2 = run_blend_exp(
                "1_P2_clean_baseline", c_p2, X_tr, y_tr[hz], tr_yr_row, tr_w_row, X_va,
                y_va_full[hz], vp_hz, val_act_ok_local, brier_climo[hz], val_hours_utc, hz, pg, pe, save_models=True, seeds=SEEDS
            )
            joblib.dump({**b_p2, "feature_names": [all_names[i] for i in c_p2]}, p2_path)
        master["experiments"][hz].append(r_p2); save_ckpt()
        p2_preds_iso[hz] = pf_p2["isotonic"]
        val_save[f"{hz}_p2_iso"] = pf_p2["isotonic"].astype(np.float32)

        # 2. Priority Zero Recency Audit (R0 no recency, R4 delayed 30d, R1 fixed retro diagnostic!)
        c_r0 = np.concatenate([core_base, idx_Bf_static, idx_C])
        if resume_skip(hz, "2a_R0_no_recency", append=False) is None:
            r_r0, _, _, _, _, _, _, _, _ = run_blend_exp(
                "2a_R0_no_recency", c_r0, X_tr, y_tr[hz], tr_yr_row, tr_w_row, X_va,
                y_va_full[hz], vp_hz, val_act_ok_local, brier_climo[hz], val_hours_utc, hz, pg, pe
            )
        if resume_skip(hz, "2a_R0_no_recency", append=False) is not None:
            r_r0 = resume_done[hz]["2a_R0_no_recency"]
        master["experiments"][hz].append(r_r0); save_ckpt()

        c_r4 = np.concatenate([core_base, idx_Bf_static, idx_Bf_lag30, idx_C])
        if resume_skip(hz, "2b_R4_delayed_30d_SPC", append=False) is None:
            r_r4, _, _, _, _, _, _, _, _ = run_blend_exp(
                "2b_R4_delayed_30d_SPC", c_r4, X_tr, y_tr[hz], tr_yr_row, tr_w_row, X_va,
                y_va_full[hz], vp_hz, val_act_ok_local, brier_climo[hz], val_hours_utc, hz, pg, pe
            )
        if resume_skip(hz, "2b_R4_delayed_30d_SPC", append=False) is not None:
            r_r4 = resume_done[hz]["2b_R4_delayed_30d_SPC"]
        master["experiments"][hz].append(r_r4); save_ckpt()

        c_r1 = np.concatenate([core_base, idx_Bf_static, idx_Bf_lag0, idx_Bf_r1up, idx_C])
        if resume_skip(hz, "2c_R1_retro_SPC_DIAG_ONLY", append=False) is None:
            r_r1, _, _, _, _, _, _, _, _ = run_blend_exp(
                "2c_R1_retro_SPC_DIAG_ONLY", c_r1, X_tr, y_tr[hz], tr_yr_row, tr_w_row, X_va,
                y_va_full[hz], vp_hz, val_act_ok_local, brier_climo[hz], val_hours_utc, hz, pg, pe
            )
        if resume_skip(hz, "2c_R1_retro_SPC_DIAG_ONLY", append=False) is not None:
            r_r1 = resume_done[hz]["2c_R1_retro_SPC_DIAG_ONLY"]
        master["experiments"][hz].append(r_r1); save_ckpt()

        # 3. P3_0 real-time honest (R4 delayed 30d SPC + R6 real-time NWS warnings!)
        c_p30 = np.concatenate([c_r4, idx_W])
        r_p30, pf_p30, oof_p30, va_p30, _, _, _, _, _ = run_blend_exp(
            "3_P3_0_realtime_honest", c_p30, X_tr, y_tr[hz], tr_yr_row, tr_w_row, X_va,
            y_va_full[hz], vp_hz, val_act_ok_local, brier_climo[hz], val_hours_utc, hz, pg, pe
        )
        resume_check(hz, "3_P3_0_realtime_honest", r_p30)
        master["experiments"][hz].append(r_p30); save_ckpt()
        p30_preds_iso[hz] = pf_p30["isotonic"]
        val_save[f"{hz}_p30_iso"] = pf_p30["isotonic"].astype(np.float32)

        # 3b. P3_0b + Block B_doy (isolated test of custom smooth DOY + 2nd harmonic + DN + seasonal anomalies!)
        c_p30b = np.concatenate([c_p30, idx_Bdoy])
        if resume_skip(hz, "3b_P3_0b_plus_Block_B_doy", append=False) is not None:
            r_p30b = resume_done[hz]["3b_P3_0b_plus_Block_B_doy"]
        else:
            r_p30b, pf_p30b, oof_p30b, va_p30b, _, _, _, _, _ = run_blend_exp(
                "3b_P3_0b_plus_Block_B_doy", c_p30b, X_tr, y_tr[hz], tr_yr_row, tr_w_row, X_va,
                y_va_full[hz], vp_hz, val_act_ok_local, brier_climo[hz], val_hours_utc, hz, pg, pe
            )
        master["experiments"][hz].append(r_p30b); save_ckpt()

        # 4. P3_1 + earlier-run HRRR Updraft Helicity (t-2h MXUPHL f04/f06/f08 + MAXUVV + REFC + USTM/VSTM + interactions)
        c_p31 = np.concatenate([c_p30, idx_U, idx_UhInt])
        r_p31, pf_p31, oof_p31, va_p31, _, _, _, _, b_p31 = run_blend_exp(
            "4_P3_1_plus_earlier_HRRR_UH", c_p31, X_tr, y_tr[hz], tr_yr_row, tr_w_row, X_va,
            y_va_full[hz], vp_hz, val_act_ok_local, brier_climo[hz], val_hours_utc, hz, pg, pe, save_models=True
        )
        resume_check(hz, "4_P3_1_plus_earlier_HRRR_UH", r_p31)
        master["experiments"][hz].append(r_p31); save_ckpt()
        val_save[f"{hz}_p31_iso"] = pf_p31["isotonic"].astype(np.float32)

        # 5. P3_2 + storm-motion-aligned upstream advection + within-hour relative features
        c_p32 = np.concatenate([c_p31, idx_Adv, idx_Rel])
        r_p32, pf_p32, oof_p32, va_p32, oof_p32_g, va_p32_g, oof_p32_e, va_p32_e, b_p32 = run_blend_exp(
            "5_P3_2_plus_storm_motion_adv", c_p32, X_tr, y_tr[hz], tr_yr_row, tr_w_row, X_va,
            y_va_full[hz], vp_hz, val_act_ok_local, brier_climo[hz], val_hours_utc, hz, pg, pe, save_models=True
        )
        resume_check(hz, "5_P3_2_plus_storm_motion_adv", r_p32)
        master["experiments"][hz].append(r_p32); save_ckpt()
        val_save[f"{hz}_p32_iso"] = pf_p32["isotonic"].astype(np.float32)

        # 5b. P3_2b + Block B_doy (isolated test of Block B_doy on top of FULL real-time + UH + advective!)
        c_p32b = np.concatenate([c_p32, idx_Bdoy])
        r_p32b, pf_p32b, oof_p32b, va_p32b, oof_p32b_g, va_p32b_g, oof_p32b_e, va_p32b_e, b_p32b = run_blend_exp(
            "5b_P3_2b_plus_Block_B_doy", c_p32b, X_tr, y_tr[hz], tr_yr_row, tr_w_row, X_va,
            y_va_full[hz], vp_hz, val_act_ok_local, brier_climo[hz], val_hours_utc, hz, pg, pe, save_models=True, seeds=SEEDS
        )
        resume_check(hz, "5b_P3_2b_plus_Block_B_doy", r_p32b)
        master["experiments"][hz].append(r_p32b); save_ckpt()
        val_save[f"{hz}_p32b_iso"] = pf_p32b["isotonic"].astype(np.float32)

        # Select winning single-stage feature set for Two-Stage & Hybrid strictly by 2015-2021 OOF AP!
        if r_p32b["oof_weighted_pr_auc"] >= r_p32["oof_weighted_pr_auc"]:
            c_best_s, r_best_s, pf_best_s, oof_best_s, va_best_s, b_best_s, best_s_nm = c_p32b, r_p32b, pf_p32b, oof_p32b, va_p32b, b_p32b, "5b_P3_2b_plus_Block_B_doy"
        else:
            c_best_s, r_best_s, pf_best_s, oof_best_s, va_best_s, b_best_s, best_s_nm = c_p32, r_p32, pf_p32, oof_p32, va_p32, b_p32, "5_P3_2_plus_storm_motion_adv"
        print(f"    -> Using {best_s_nm} ({len(c_best_s)} feats, OOF={r_best_s['oof_weighted_pr_auc']:.5f}) for Two-Stage & Hybrid!", flush=True)

        # 6. P3_3 Two-Stage Occurrence x Location (two-stage design)
        print(f"  -- Training Two-Stage Occurrence x Location ({hz}) --", flush=True)
        y_h_tr = (lab[hz][tr_hrs_ok].sum(axis=1) > 0).astype(np.uint8)
        y_h_va = (lab[hz][val_act_ok].sum(axis=1) > 0).astype(np.uint8)
        yr_h_tr = years[tr_hrs_ok]
        hw_tr = tr_hw.astype(np.float64)

        # Stage 1: Hour-level regional occurrence (LGB + ET + LogReg blend, year-blocked CV)
        s1_params_g = dict(objective="binary", metric="average_precision", learning_rate=0.03, num_leaves=7, min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_alpha=2.0, reg_lambda=10.0, n_jobs=8, verbose=-1, force_col_wise=True)
        s1_params_e = dict(objective="binary", metric="average_precision", learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.6, extra_trees=True, reg_alpha=2.0, reg_lambda=10.0, n_jobs=8, verbose=-1, force_col_wise=True)
        all_s1_cols = np.arange(S1_tr.shape[1])
        oof_s1_g, va_s1_g, m_s1_g, nt_s1g, _ = fit_lgb_bag(all_s1_cols, S1_tr, y_h_tr, yr_h_tr, hw_tr, S1_va, s1_params_g, seeds=SEEDS, use_sample_weight=True)
        oof_s1_e, va_s1_e, m_s1_e, nt_s1e, _ = fit_lgb_bag(all_s1_cols, S1_tr, y_h_tr, yr_h_tr, hw_tr, S1_va, s1_params_e, seeds=SEEDS, use_sample_weight=True)
        # Logistic regression on standardized regional summary (strong smooth baseline!)
        oof_s1_lr = np.zeros(len(y_h_tr), dtype=np.float64)
        S1_tr_imp = np.nan_to_num(S1_tr, nan=0.0)
        S1_va_imp = np.nan_to_num(S1_va, nan=0.0)
        for vy in sorted(np.unique(yr_h_tr)):
            mv = yr_h_tr == vy; mt = ~mv
            sc = StandardScaler().fit(S1_tr_imp[mt])
            lr = LogisticRegression(C=0.05, max_iter=500).fit(sc.transform(S1_tr_imp[mt]), y_h_tr[mt], sample_weight=hw_tr[mt])
            oof_s1_lr[mv] = lr.predict_proba(sc.transform(S1_tr_imp[mv]))[:, 1]
        sc_full = StandardScaler().fit(S1_tr_imp)
        lr_full = LogisticRegression(C=0.05, max_iter=500).fit(sc_full.transform(S1_tr_imp), y_h_tr, sample_weight=hw_tr)
        va_s1_lr = lr_full.predict_proba(sc_full.transform(S1_va_imp))[:, 1]

        oof_s1 = 0.4 * oof_s1_g + 0.35 * oof_s1_e + 0.25 * oof_s1_lr
        va_s1 = 0.4 * va_s1_g + 0.35 * va_s1_e + 0.25 * va_s1_lr
        s1_oof_ap = float(average_precision_score(y_h_tr, oof_s1, sample_weight=hw_tr))
        s1_va_ap = float(average_precision_score(y_h_va, va_s1))
        s1_va_roc = float(roc_auc_score(y_h_va, va_s1))
        master["stage1_hour_metrics"][hz] = {
            "n_tr_hrs": int(len(y_h_tr)), "n_tr_pos_hrs": int(y_h_tr.sum()),
            "n_va_hrs": int(len(y_h_va)), "n_va_pos_hrs": int(y_h_va.sum()),
            "oof_weighted_ap": round(s1_oof_ap, 5),
            "val_ap": round(s1_va_ap, 5), "val_roc_auc": round(s1_va_roc, 5),
            "val_ap_lgb": round(float(average_precision_score(y_h_va, va_s1_g)), 5),
            "val_ap_et": round(float(average_precision_score(y_h_va, va_s1_e)), 5),
            "val_ap_lr": round(float(average_precision_score(y_h_va, va_s1_lr)), 5),
        }
        print(f"    Stage 1 hour-level ({hz}): OOF wAP={s1_oof_ap:.4f} | Val AP={s1_va_ap:.4f} ROC={s1_va_roc:.4f}", flush=True)

        # Stage 2: Conditional spatial localization STRICTLY on positive hours!
        pos_hr_mask = y_h_tr == 1
        pos_row_mask = np.repeat(pos_hr_mask, 263)
        X_s2_tr = X_tr[pos_row_mask][:, c_best_s]
        y_s2_tr = y_tr[hz][pos_row_mask]
        yr_s2_tr = tr_yr_row[pos_row_mask]
        n_pos_hrs = int(pos_hr_mask.sum())
        mean_hits_pos = float(y_s2_tr.sum() / max(n_pos_hrs, 1))
        X_s2_va = X_va[:, c_best_s]

        s2_params_g = {**pg, "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 60, "reg_alpha": 2.0, "reg_lambda": 12.0}
        s2_params_e = {**pe, "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 60, "reg_alpha": 2.0, "reg_lambda": 12.0}
        all_s2_cols = np.arange(len(c_p32))
        w_ones = np.ones(len(y_s2_tr), dtype=np.float64)
        oof_s2_g, va_s2_g, m_s2_g, nt_s2g, _ = fit_lgb_bag(all_s2_cols, X_s2_tr, y_s2_tr, yr_s2_tr, w_ones, X_s2_va, s2_params_g, seeds=SEEDS)
        oof_s2_e, va_s2_e, m_s2_e, nt_s2e, _ = fit_lgb_bag(all_s2_cols, X_s2_tr, y_s2_tr, yr_s2_tr, w_ones, X_s2_va, s2_params_e, seeds=SEEDS)
        oof_s2_pos = 0.5 * oof_s2_g + 0.5 * oof_s2_e
        va_s2 = 0.5 * va_s2_g + 0.5 * va_s2_e

        # Also train LightGBM LambdaRank (grouped by hour!) strictly on positive hours!
        s2_blocks = year_blocks_for(yr_s2_tr)
        all_blocks = year_blocks_for(tr_yr_row)
        oof_rk_pos = np.zeros(len(y_s2_tr), dtype=np.float64)
        rk_iters = []
        rk_params = dict(objective="lambdarank", metric="ndcg", ndcg_eval_at=[10, 20], learning_rate=0.035, num_leaves=15, min_child_samples=60, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_alpha=2.0, reg_lambda=12.0, n_jobs=8, verbose=-1, force_col_wise=True)
        for mv in s2_blocks:
            mt = ~mv
            g_tr = [263] * (int(mt.sum()) // 263)
            g_va = [263] * (int(mv.sum()) // 263)
            rk_cv = lgb.LGBMRanker(**{**rk_params, "n_estimators": 350, "random_state": 42})
            rk_cv.fit(X_s2_tr[mt], y_s2_tr[mt], group=g_tr, eval_set=[(X_s2_tr[mv], y_s2_tr[mv])], eval_group=[g_va], callbacks=[lgb.early_stopping(30, verbose=False)])
            oof_rk_pos[mv] = rk_cv.predict(X_s2_tr[mv])
            rk_iters.append(int(rk_cv.best_iteration_ or 60))
        nt_rk = int(np.clip(np.median(rk_iters), 50, 500))
        m_rk = lgb.LGBMRanker(**{**rk_params, "n_estimators": nt_rk, "random_state": 42})
        m_rk.fit(X_s2_tr, y_s2_tr, group=[263] * n_pos_hrs)
        va_rk = m_rk.predict(X_s2_va)
        # Convert rank scores to within-hour softmax share!
        def within_hr_norm(arr_flat):
            M = arr_flat.reshape(-1, 263)
            return (M / np.maximum(M.sum(axis=1, keepdims=True), 1e-8)).ravel()
        def within_hr_softmax(arr_flat, temp=1.0):
            M = arr_flat.reshape(-1, 263) / temp
            M = M - M.max(axis=1, keepdims=True)
            E = np.exp(M)
            return (E / np.maximum(E.sum(axis=1, keepdims=True), 1e-12)).ravel()

        # Construct full OOF Stage 2 predictions (on ALL tr_hrs_ok!) using single-stage OOF only? No — predict on neg hours with full S2 models?
        # Wait: negative hours MUST NOT leak, so use each fold's S2 model to score its held-out year's neg hours!
        oof_s2_full = np.zeros(len(y_tr[hz]), dtype=np.float64)
        oof_s2_full[pos_row_mask] = oof_s2_pos
        oof_rk_full = np.zeros(len(y_tr[hz]), dtype=np.float64)
        oof_rk_full[pos_row_mask] = oof_rk_pos
        for mb_all, mb_p in zip(all_blocks, s2_blocks):
            mv_all = mb_all & (~pos_row_mask)
            if not mv_all.any(): continue
            mt_p = ~mb_p
            # Quick single fold LGB+ET to score neg hours out-of-fold honestly
            cg = lgb.LGBMClassifier(**{**s2_params_g, "n_estimators": nt_s2g, "random_state": 42}).fit(X_s2_tr[mt_p], y_s2_tr[mt_p])
            ce = lgb.LGBMClassifier(**{**s2_params_e, "n_estimators": nt_s2e, "random_state": 42}).fit(X_s2_tr[mt_p], y_s2_tr[mt_p])
            X_neg_vy = X_tr[mv_all][:, c_best_s]
            oof_s2_full[mv_all] = 0.5 * cg.predict_proba(X_neg_vy)[:, 1] + 0.5 * ce.predict_proba(X_neg_vy)[:, 1]
            cr = lgb.LGBMRanker(**{**rk_params, "n_estimators": nt_rk, "random_state": 42}).fit(X_s2_tr[mt_p], y_s2_tr[mt_p], group=[263] * (int(mt_p.sum()) // 263))
            oof_rk_full[mv_all] = cr.predict(X_neg_vy)

        # Combine Stage 1 x Stage 2 (unnormalized BCE AND within-hour normalized share!)
        oof_s1_row = np.repeat(oof_s1, 263)
        va_s1_row = np.repeat(va_s1, 263)
        # Raw product: P(any hit) * (within-hour share * mean_hits_pos) — calibrated ONCE via ISO/Beta!
        oof_ts_raw = oof_s1_row * (within_hr_norm(oof_s2_full) * mean_hits_pos)
        va_ts_raw  = va_s1_row  * (within_hr_norm(va_s2) * mean_hits_pos)
        r_ts, pf_ts, _ = calibrate_and_eval("6a_P3_3_two_stage_occ_x_loc", oof_ts_raw, va_ts_raw, y_tr[hz], tr_w_row, tr_yr_row, y_va_full[hz], vp_hz, val_act_ok_local, brier_climo[hz], val_hours_utc, hz)
        r_ts["s2_n_pos_hrs"] = n_pos_hrs; r_ts["mean_hits_per_pos_hr"] = round(mean_hits_pos, 3)
        master["experiments"][hz].append(r_ts); save_ckpt()

        # Also test Stage 1 x LambdaRank softmax share!
        oof_tsrk_raw = oof_s1_row * (within_hr_softmax(oof_rk_full, temp=1.0) * mean_hits_pos)
        va_tsrk_raw  = va_s1_row  * (within_hr_softmax(va_rk, temp=1.0) * mean_hits_pos)
        r_tsrk, pf_tsrk, _ = calibrate_and_eval("6b_P3_3_two_stage_lambdarank", oof_tsrk_raw, va_tsrk_raw, y_tr[hz], tr_w_row, tr_yr_row, y_va_full[hz], vp_hz, val_act_ok_local, brier_climo[hz], val_hours_utc, hz)
        master["experiments"][hz].append(r_tsrk); save_ckpt()

        # Raw (unnormalized) S1 * S2_bce product (often cleaner than forced sum=mean_hits because outbreak hours have more hits!)
        oof_ts_prod = oof_s1_row * oof_s2_full
        va_ts_prod  = va_s1_row  * va_s2
        r_tsp, pf_tsp, _ = calibrate_and_eval("6c_P3_3_two_stage_S1xS2raw", oof_ts_prod, va_ts_prod, y_tr[hz], tr_w_row, tr_yr_row, y_va_full[hz], vp_hz, val_act_ok_local, brier_climo[hz], val_hours_utc, hz)
        master["experiments"][hz].append(r_tsp); save_ckpt()

        # 7. Hybrid Ensemble: Single-Stage P3_2 (LGB+ET) + Two-Stage (S1*S2_raw) — weight tuned STRICTLY on 2015-2021 OOF!
        # Also normalize scales via rank/logit-free OOF isotonic? No — protocol recommends calibrate ONCE after final blend!
        # Scale oof_ts_prod to match oof_p32 mean (strictly using OOF stats!) before weighted average
        sc_ts = float(np.average(oof_best_s, weights=tr_w_row) / max(np.average(oof_ts_prod, weights=tr_w_row), 1e-12))
        sc_rk = float(np.average(oof_best_s, weights=tr_w_row) / max(np.average(oof_tsrk_raw, weights=tr_w_row), 1e-12))
        best_hyb_w = (1.0, 0.0, 0.0); best_hyb_ap = -1.0
        for w1 in np.linspace(0.3, 0.9, 13):
            for w_rk in (0.0, 0.05, 0.10):
                w2 = 1.0 - w1 - w_rk
                if w2 < 0: continue
                cand_oof = w1 * oof_best_s + w2 * (sc_ts * oof_ts_prod) + w_rk * (sc_rk * oof_tsrk_raw)
                ap_c = float(average_precision_score(y_tr[hz], cand_oof, sample_weight=tr_w_row))
                if ap_c > best_hyb_ap:
                    best_hyb_ap = ap_c
                    best_hyb_w = (float(w1), float(w2), float(w_rk))
        w1, w2, wr = best_hyb_w
        oof_hyb = w1 * oof_best_s + w2 * (sc_ts * oof_ts_prod) + wr * (sc_rk * oof_tsrk_raw)
        va_hyb  = w1 * va_best_s  + w2 * (sc_ts * va_ts_prod)  + wr * (sc_rk * va_tsrk_raw)
        r_hyb, pf_hyb, cals_hyb = calibrate_and_eval(
            f"7_P3_3_hybrid_champion", oof_hyb, va_hyb, y_tr[hz], tr_w_row, tr_yr_row,
            y_va_full[hz], vp_hz, val_act_ok_local, brier_climo[hz], val_hours_utc, hz
        )
        r_hyb["blend_weights_p32_ts_rk"] = [round(w1, 3), round(w2, 3), round(wr, 3)]
        r_hyb["scale_ts"] = round(sc_ts, 4); r_hyb["scale_rk"] = round(sc_rk, 4)
        master["experiments"][hz].append(r_hyb)
        master["two_stage_blend_weights"][hz] = {"w_p32": round(w1, 3), "w_two_stage": round(w2, 3), "w_lambdarank": round(wr, 3), "scale_ts": round(sc_ts, 4), "scale_rk": round(sc_rk, 4)}
        save_ckpt()

        # Pick champion strictly among real-time-honest Phase 3 models by 2015-2021 OOF AP!
        cands = [
            ("3_P3_0_realtime_honest", r_p30, pf_p30, None),
            ("4_P3_1_plus_earlier_HRRR_UH", r_p31, pf_p31, {"kind": "single", **b_p31, "feature_names": [all_names[i] for i in c_p31]}),
            ("5_P3_2_plus_storm_motion_adv", r_p32, pf_p32, {"kind": "single", **b_p32, "feature_names": [all_names[i] for i in c_p32]}),
            ("5b_P3_2b_plus_Block_B_doy", r_p32b, pf_p32b, {"kind": "single", **b_p32b, "feature_names": [all_names[i] for i in c_p32b]}),
            ("7_P3_3_hybrid_champion", r_hyb, pf_hyb, {
                "kind": "hybrid", "single_best": {**b_best_s, "name": best_s_nm, "feature_names": [all_names[i] for i in c_best_s]},
                "stage1": {"models_gbdt": m_s1_g, "models_et": m_s1_e, "scaler": sc_full, "lr": lr_full, "feature_names": s1_names},
                "stage2": {"models_gbdt": m_s2_g, "models_et": m_s2_e, "model_rank": m_rk, "feature_names": [all_names[i] for i in c_best_s]},
                "blend_weights": {"w_p32": w1, "w_ts": w2, "w_rk": wr, "scale_ts": sc_ts, "scale_rk": sc_rk},
                "cals": cals_hyb,
            }),
        ]
        # Champion chosen strictly on 2015-2021 OOF AP!
        champ_name, champ_rec, champ_pf, champ_bundle = max(cands, key=lambda x: x[1]["oof_weighted_pr_auc"])
        master["champion"][hz] = {"name": champ_name, "oof_weighted_pr_auc": champ_rec["oof_weighted_pr_auc"], "isotonic_pr_auc": champ_rec["isotonic"]["pr_auc"], "beta_pr_auc": champ_rec["beta_cal"]["pr_auc"], "recall_at_20": champ_rec["isotonic"]["recall_at_20"]}
        champ_preds_iso[hz] = champ_pf["isotonic"]
        champ_preds_bet[hz] = champ_pf["beta_cal"]
        val_save[f"{hz}_champ_iso"] = champ_pf["isotonic"].astype(np.float32)
        val_save[f"{hz}_champ_beta"] = champ_pf["beta_cal"].astype(np.float32)
        val_save[f"{hz}_hyb_iso"] = pf_hyb["isotonic"].astype(np.float32)
        val_save[f"{hz}_hyb_beta"] = pf_hyb["beta_cal"].astype(np.float32)
        # Always save complete hybrid bundle (contains P3_2 single-stage + Stage 1 + Stage 2 + Ranker + calibrators!)
        joblib.dump(cands[-1][3], MOD3 / f"champion_phase3_{hz}.joblib")
        joblib.dump(cands[1][3], MOD3 / f"p3_1_hrrr_uh_{hz}.joblib")
        print(f"  >>> CHAMPION ({hz}, by OOF AP): {champ_name} (OOF={champ_rec['oof_weighted_pr_auc']:.5f}, ISO PR={champ_rec['isotonic']['pr_auc']:.5f}, R@20={100*champ_rec['isotonic']['recall_at_20']:.1f}%)", flush=True)

        # Block bootstrap (5-day blocks, 500 resamples) vs P2 clean baseline AND vs P3_0 realtime honest!
        print(f"  Running 5-day block bootstrap (500 resamples) for {hz}...", flush=True)
        bs_vs_p2 = eu.block_bootstrap_paired(y_va_full[hz], champ_pf["isotonic"], pf_p2["isotonic"], val_hours_utc, block_days=5, n_boot=500, seed=42)
        bs_vs_p30 = eu.block_bootstrap_paired(y_va_full[hz], champ_pf["isotonic"], pf_p30["isotonic"], val_hours_utc, block_days=5, n_boot=500, seed=42)
        # Also bootstrap P3_1 vs P3_0 directly to test Phase 3's >= +7% HRRR UH hypothesis!
        bs_p31_vs_p30 = eu.block_bootstrap_paired(y_va_full[hz], pf_p31["isotonic"], pf_p30["isotonic"], val_hours_utc, block_days=5, n_boot=500, seed=42)
        master["bootstrap_vs_p2_clean"][hz] = bs_vs_p2
        master["bootstrap_vs_p3_0_realtime"][hz] = bs_vs_p30
        master.setdefault("bootstrap_p31_vs_p30", {})[hz] = bs_p31_vs_p30
        print(f"    vs P2_clean: dPR={bs_vs_p2['delta_pr_auc']:+.5f} CI95={bs_vs_p2['delta_pr_auc_ci95']} p={bs_vs_p2['delta_pr_auc_p_twosided']} | dR@20={100*bs_vs_p2['delta_recall20']:+.2f}pp p={bs_vs_p2['delta_recall20_p_twosided']}", flush=True)
        print(f"    vs P3_0_rt : dPR={bs_vs_p30['delta_pr_auc']:+.5f} CI95={bs_vs_p30['delta_pr_auc_ci95']} p={bs_vs_p30['delta_pr_auc_p_twosided']} | dR@20={100*bs_vs_p30['delta_recall20']:+.2f}pp p={bs_vs_p30['delta_recall20_p_twosided']}", flush=True)
        print(f"    UH vs P3_0 : dPR={bs_p31_vs_p30['delta_pr_auc']:+.5f} CI95={bs_p31_vs_p30['delta_pr_auc_ci95']} p={bs_p31_vs_p30['delta_pr_auc_p_twosided']}", flush=True)
        save_ckpt()
        np.savez_compressed(CACHE3 / "val_predictions_p3_2022_2023.npz", **val_save)
        gc.collect()

    # Multi-lead monotonicity audit: P(1-2 hr) <= P(1-6 hr)!
    print("\n=== MULTI-LEAD MONOTONICITY AUDIT (P(1-2h) <= P(1-6h)) ===", flush=True)
    for cm_tag, d_p in [("isotonic", champ_preds_iso), ("beta_cal", champ_preds_bet)]:
        p12, p16 = d_p["y_1_2h"], d_p["y_1_6h"]
        before = eu.check_monotonicity(p12, p16)
        p12_clip = np.minimum(p12, p16)
        p16_max = np.maximum(p16, p12)
        after_clip12 = eu.check_monotonicity(p12_clip, p16)
        after_max16 = eu.check_monotonicity(p12, p16_max)
        m12_orig = eu.evaluate_model_full(y_va_full["y_1_2h"], p12, brier_climo["y_1_2h"], val_hours_utc)
        m12_clip = eu.evaluate_model_full(y_va_full["y_1_2h"], p12_clip, brier_climo["y_1_2h"], val_hours_utc)
        m16_orig = eu.evaluate_model_full(y_va_full["y_1_6h"], p16, brier_climo["y_1_6h"], val_hours_utc)
        m16_max  = eu.evaluate_model_full(y_va_full["y_1_6h"], p16_max, brier_climo["y_1_6h"], val_hours_utc)
        master["monotonicity"][cm_tag] = {
            "before": before,
            "after_clip_p12_le_p16": after_clip12,
            "after_raise_p16_ge_p12": after_max16,
            "p12_orig_pr_bss": [m12_orig["pr_auc"], m12_orig["bss_vs_climo"]],
            "p12_clipped_pr_bss": [m12_clip["pr_auc"], m12_clip["bss_vs_climo"]],
            "p16_orig_pr_bss": [m16_orig["pr_auc"], m16_orig["bss_vs_climo"]],
            "p16_raised_pr_bss": [m16_max["pr_auc"], m16_max["bss_vs_climo"]],
        }
        print(f"  [{cm_tag}] BEFORE: {before['violation_rate_pct']:.3f}% ({before['n_violations']}/{before['n_total']}, max_excess={before['max_excess']:.4f}) -> AFTER clip p12<=p16: {after_clip12['violation_rate_pct']:.3f}% | p12 PR {m12_orig['pr_auc']:.5f}->{m12_clip['pr_auc']:.5f} BSS {m12_orig['bss_vs_climo']:+.5f}->{m12_clip['bss_vs_climo']:+.5f} | p16 PR {m16_orig['pr_auc']:.5f}->{m16_max['pr_auc']:.5f}", flush=True)

    np.savez_compressed(CACHE3 / "val_predictions_p3_2022_2023.npz", **val_save)
    save_ckpt()
    print(f"\nDONE! Total runtime: {time.time()-t_start:.1f}s. Saved {MET3 / 'phase3_ablation_2022_2023.json'}", flush=True)

if __name__ == "__main__":
    main()
