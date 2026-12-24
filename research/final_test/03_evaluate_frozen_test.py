"""STRICTLY FROZEN ONE-SHOT FINAL EVALUATION ON LOCKED 2024-2025 TEST SET (4,612,494 cell-hours).

ZERO retraining, ZERO hyperparameter tuning, ZERO feature changes, ZERO threshold tuning, ZERO recalibration!
Loads exact frozen joblib bundles + frozen 2015-2021 OOF isotonic & beta calibrators.
"""
import os
import gc, importlib.util, json, sys, time, warnings
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, os.environ.get("TORCAST_WORKSPACE", ".") + "/phase1/scripts")
sys.path.insert(0, os.environ.get("TORCAST_WORKSPACE", ".") + "/phase3/scripts")
from feature_builder import SurfaceFeatureStore
import eval_utils as eu

spec_p1b = importlib.util.spec_from_file_location("p1b", os.environ.get("TORCAST_WORKSPACE", ".") + "/phase1b/scripts/06_train_and_validate_1b.py")
p1b = importlib.util.module_from_spec(spec_p1b); spec_p1b.loader.exec_module(p1b)

spec_p2 = importlib.util.spec_from_file_location("p2_04", os.environ.get("TORCAST_WORKSPACE", ".") + "/phase2/scripts/04_phase2_ablation_and_tuning.py")
p2_04 = importlib.util.module_from_spec(spec_p2); spec_p2.loader.exec_module(p2_04)

spec_p3 = importlib.util.spec_from_file_location("p3r", os.environ.get("TORCAST_WORKSPACE", ".") + "/phase3/scripts/03r_resume_phase3_ablation.py")
p3 = importlib.util.module_from_spec(spec_p3); spec_p3.loader.exec_module(p3)

P1_DATA = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1/data"
P2_CACHE = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase2/cache"
P3_MOD = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase3/models"
P4_MOD = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase4/models"
OUT = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "final_test_2024_2025"
TC = OUT / "cache"; MET = OUT / "metrics"
MET.mkdir(parents=True, exist_ok=True)

def build_test_feature_dict(act_ok_h):
    """Assemble full dict of name -> (N_rows,) float32 arrays for exact lookup by any frozen model bundle!"""
    hr = np.load(TC / "hrrr_features_test.npz", allow_pickle=True)
    h_idx_map = {int(h): i for i, h in enumerate(hr["hour_idx"])}
    ih = np.array([h_idx_map[int(h)] for h in act_ok_h], dtype=np.int32)
    h_names = hr["feature_names"].tolist()
    H_raw = hr["features"][ih]
    E_raw, e_names = p1b.engineer_hrrr_extras(H_raw, h_names)
    H_full = np.concatenate([H_raw, E_raw], axis=-1).astype(np.float32)

    store = SurfaceFeatureStore(P1_DATA)
    a1_names = store.feature_names; n_p1a = len(a1_names)
    T = len(act_ok_h)
    base_names = a1_names + h_names + e_names
    Xb = np.empty((T, 263, len(base_names)), dtype=np.float32)
    for ti, h in enumerate(act_ok_h):
        Xb[ti, :, :n_p1a] = store.build_block_for_hours(int(h), int(h) + 1)[0]
        Xb[ti, :, n_p1a:] = H_full[ti]
    Xb2 = Xb.reshape(-1, len(base_names)); del Xb, H_raw, E_raw, H_full
    Xa, r_names = p2_04.build_block_a_ratios(Xb2, base_names)

    # Load all other cached test blocks
    bf = np.load(TC / "block_b_frozen_test.npz", allow_pickle=True)
    bd = np.load(TC / "block_b_doy_frozen_test.npz", allow_pickle=True)
    nw = np.load(TC / "nws_warnings_test.npz", allow_pickle=True)
    uh = np.load(TC / "hrrr_uh_earlier_run_test.npz", allow_pickle=True)
    s2 = np.load(TC / "stage2_adv_rel_test.npz", allow_pickle=True)
    s5 = np.load(TC / "srh05_hrrr_test.npz", allow_pickle=True)
    gl = np.load(TC / "glm_features_test.npz", allow_pickle=True)
    mr = np.load(TC / "mrms_rot_features_test.npz", allow_pickle=True)
    for z in (bf, bd, nw, uh, s2, s5, gl, mr):
        assert np.array_equal(z["hour_idx"], hr["hour_idx"])

    df_c = pd.read_parquet(P2_CACHE / "block_c_nlcd_water.parquet")
    grid_df = pd.read_parquet(P1_DATA / "grid_cells.parquet")
    df_c = df_c.set_index("cell_id").reindex(grid_df["cell_id"].astype(str)).reset_index()
    c_names = [col for col in df_c.columns if col != "cell_id" and df_c[col].std() > 0]
    C_mat = np.broadcast_to(df_c[c_names].to_numpy(dtype=np.float32)[None, :, :], (T, 263, len(c_names))).reshape(-1, len(c_names)).copy()

    # Cross interactions (exact match to 04_train_phase4_ablation.py)
    S_flat = s5["features"][ih].reshape(-1, s5["features"].shape[-1])
    sn = s5["feature_names"].tolist()
    G_flat = gl["features"][ih].reshape(-1, gl["features"].shape[-1])
    gn = gl["feature_names"].tolist()
    R_flat = mr["features"][ih].reshape(-1, mr["features"].shape[-1])
    rn = mr["feature_names"].tolist()
    mlc = Xb2[:, base_names.index("h_mlcape_mean")]
    s05 = S_flat[:, sn.index("s5_srh05_mean")]
    gj = G_flat[:, gn.index("g_jump60")]; gc60 = G_flat[:, gn.index("g_cnt60")]
    rll = R_flat[:, rn.index("r_ll60_max")]; rml = R_flat[:, rn.index("r_ml60_max")]
    I_flat = np.column_stack([
        gj * np.maximum(s05, 0.0) / 100.0,
        np.where(np.isnan(gc60), np.nan, ((gc60 > 0) & (mlc < 500.0)).astype(np.float32)),
        np.where(np.isnan(gc60), np.nan, np.where(mlc < 500.0, np.log1p(gc60), 0.0)),
        rll * np.maximum(s05, 0.0) / 100.0,
        rml * np.maximum(s05, 0.0) / 100.0,
        np.log1p(np.maximum(rll, 0.0)) * np.sign(gj) * np.log1p(np.abs(gj)),
        rll * np.log1p(np.maximum(gc60, 0.0)),
    ]).astype(np.float32)
    i_names = ["x_glmjump60_x_srh05", "x_lowcape_flash_flag", "x_lowcape_flash_cnt",
               "x_rotll60_x_srh05", "x_rotml60_x_srh05", "x_rotll60_x_glmjump60", "x_rotll60_x_glmcnt60"]

    blocks = [
        (Xb2, base_names),
        (Xa, r_names),
        (bf["features"][ih].reshape(-1, len(bf["feature_names"])), bf["feature_names"].tolist()),
        (C_mat, c_names),
        (nw["features"][ih].reshape(-1, len(nw["feature_names"])), nw["feature_names"].tolist()),
        (uh["features"][ih].reshape(-1, len(uh["feature_names"])), uh["feature_names"].tolist()),
        (s2["features"][ih].reshape(-1, len(s2["feature_names"])), s2["feature_names"].tolist()),
        (bd["features"][ih].reshape(-1, len(bd["feature_names"])), bd["feature_names"].tolist()),
        (S_flat, sn), (G_flat, gn), (R_flat, rn), (I_flat, i_names),
    ]
    X_all = np.concatenate([b[0] for b in blocks], axis=1).astype(np.float32)
    col_map = {}
    off = 0
    for mat, names in blocks:
        for nm in names:
            if nm not in col_map:
                col_map[nm] = off
            off += 1
    # Historical P2 clean baseline mapping: b_log_days_since_* -> frozen b_lag30d_log_days_* (zero leakage!)
    col_map_alias = dict(col_map)
    col_map_alias["b_log_days_since_cell"] = col_map["b_lag30d_log_days_cell"]
    col_map_alias["b_log_days_since_3x3"] = col_map["b_lag30d_log_days_3x3"]

    all_p3_names = (base_names + r_names + bf["feature_names"].tolist() + c_names + nw["feature_names"].tolist() +
                    uh["feature_names"].tolist() + s2["feature_names"].tolist() + bd["feature_names"].tolist())
    n_p3 = len(all_p3_names)
    hours = pd.date_range("2015-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz="UTC")
    # Build Stage 1 hour summary from exact same Phase 3 columns (using base/H/U/W)
    S1_mat = X_all[:, :n_p3].reshape(T, 263, n_p3)
    S1_test, s1_names = p3.build_hour_summary(S1_mat, all_p3_names, act_ok_h, hours)
    s1_map = {nm: i for i, nm in enumerate(s1_names)}
    del S1_mat; gc.collect()
    return X_all, col_map, col_map_alias, S1_test, s1_map

def score_hybrid_p4(bundle, X_all, col_map, S1_test, s1_map, T):
    fnames = bundle["feature_names"]
    idxs = np.array([col_map[n] for n in fnames], dtype=np.int32)
    X_sub = X_all[:, idxs]
    # Single-stage blend
    sb = bundle["single_stage"]
    wg = float(sb["w_gbdt"])
    pg = sum(m.predict_proba(X_sub)[:, 1] for m in sb["models_gbdt"]) / len(sb["models_gbdt"])
    pe = sum(m.predict_proba(X_sub)[:, 1] for m in sb["models_et"]) / len(sb["models_et"])
    p_single = wg * pg + (1.0 - wg) * pe
    # Stage 1 hour probability
    s1 = bundle["stage1"]
    s1_idxs = np.array([s1_map[n] for n in s1["feature_names"]], dtype=np.int32)
    S1_sub = S1_test[:, s1_idxs]
    s1_g = sum(m.predict_proba(S1_sub)[:, 1] for m in s1["models_gbdt"]) / len(s1["models_gbdt"])
    s1_e = sum(m.predict_proba(S1_sub)[:, 1] for m in s1["models_et"]) / len(s1["models_et"])
    s1_lr = s1["lr"].predict_proba(s1["scaler"].transform(np.nan_to_num(S1_sub, nan=0.0)))[:, 1]
    p_s1_hr = 0.45 * s1_g + 0.35 * s1_e + 0.20 * s1_lr
    p_s1_row = np.repeat(p_s1_hr, 263)
    # Stage 2 conditional location probability (exclude the 11 trailing B_doy cols, exact parity!)
    s2 = bundle["stage2"]
    n_s2_in = s2["models_gbdt"][0].n_features_in_
    bdoy_set = {"bdoy_eb_cell","bdoy_eb_3x3","bdoy_eb_regional","bdoy_eb_cell_ef2","bdoy_sin2","bdoy_cos2",
                "bdoy_eb_cell_dn","bdoy_eb_reg_dn","bdoy_dn_night_frac","bdoy_anom_stp","bdoy_anom_srh1"}
    s2_idxs = np.array([col_map[n] for n in fnames if n not in bdoy_set], dtype=np.int32)
    assert len(s2_idxs) == n_s2_in, f"S2 mismatch: {len(s2_idxs)} vs {n_s2_in}"
    X_s2 = X_all[:, s2_idxs]
    p_s2_g = sum(m.predict_proba(X_s2)[:, 1] for m in s2["models_gbdt"]) / len(s2["models_gbdt"])
    p_s2_e = sum(m.predict_proba(X_s2)[:, 1] for m in s2["models_et"]) / len(s2["models_et"])
    p_s2 = 0.5 * p_s2_g + 0.5 * p_s2_e
    # Hybrid blend
    w_s = float(bundle["blend"]["w_single"]); sc_ts = float(bundle["blend"]["scale_ts"])
    p_raw = w_s * p_single + (1.0 - w_s) * sc_ts * (p_s1_row * p_s2)
    p_iso = p1b.apply_calibrator(bundle["cals"]["isotonic"], p_raw).reshape(T, 263)
    p_beta = p1b.apply_calibrator(bundle["cals"]["beta_cal"], p_raw).reshape(T, 263)
    return p_raw.reshape(T, 263), p_iso, p_beta

def score_single_p2(bundle, X_all, col_map_alias, T):
    idxs = np.array([col_map_alias[n] for n in bundle["feature_names"]], dtype=np.int32)
    X_sub = X_all[:, idxs]
    wg = float(bundle["w_gbdt"])
    pg = sum(m.predict_proba(X_sub)[:, 1] for m in bundle["models_gbdt"]) / len(bundle["models_gbdt"])
    pe = sum(m.predict_proba(X_sub)[:, 1] for m in bundle["models_et"]) / len(bundle["models_et"])
    p_raw = wg * pg + (1.0 - wg) * pe
    p_iso = p1b.apply_calibrator(bundle["cals"]["isotonic"], p_raw).reshape(T, 263)
    p_beta = p1b.apply_calibrator(bundle["cals"]["beta_cal"], p_raw).reshape(T, 263)
    return p_raw.reshape(T, 263), p_iso, p_beta

def reliability_bins(y, p, n_bins=10):
    y = y.ravel().astype(np.float64); p = p.ravel().astype(np.float64)
    edges = [0.0, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 1.01]
    bins = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p >= a) & (p < b)
        if m.sum() == 0: continue
        bins.append({"lo": a, "hi": b, "n": int(m.sum()), "pos": int(y[m].sum()),
                     "mean_pred": round(float(p[m].mean()), 6), "obs_rate": round(float(y[m].mean()), 6)})
    return bins

def outbreak_case_studies(y_16, p_dict, test_hours, grid_df):
    """Find top 3 tornado outbreak UTC days in 2024-2025 MS/AL/TN from actual SPC ground truth."""
    days = pd.to_datetime(test_hours, utc=True).strftime("%Y-%m-%d")
    day_cnt = pd.Series(y_16.sum(axis=1)).groupby(days).sum().sort_values(ascending=False)
    top_days = day_cnt.head(5).index.tolist()
    cases = []
    for d_str in top_days[:3]:
        h_idx = np.where(days == d_str)[0]
        # Peak tornado hour inside day (or window of hours with pos > 0)
        pos_hrs = [i for i in h_idx if y_16[i].sum() > 0]
        ev = {"date_utc": d_str, "n_pos_cell_hours": int(y_16[h_idx].sum()), "n_active_tornado_hours": len(pos_hrs), "models": {}}
        for nm, p in p_dict.items():
            ranks = []; hits20 = 0; tot = 0; max_p = 0.0; mean_p_pos = []
            for i in pos_hrs:
                yi = y_16[i]; pi = p[i]
                order = np.argsort(-pi)
                rk = np.empty(len(pi), dtype=int); rk[order] = np.arange(1, len(pi) + 1)
                pos_c = np.where(yi == 1)[0]
                ranks.extend(rk[pos_c].tolist())
                hits20 += int((rk[pos_c] <= 20).sum())
                tot += len(pos_c)
                max_p = max(max_p, float(pi.max()))
                mean_p_pos.extend(pi[pos_c].tolist())
            ev["models"][nm] = {
                "top20_hits": hits20, "total_pos": tot,
                "recall_at_20": round(hits20 / max(1, tot), 4),
                "median_rank": round(float(np.median(ranks)), 1) if ranks else None,
                "mean_prob_at_hit": round(float(np.mean(mean_p_pos)), 5) if mean_p_pos else None,
                "max_prob": round(max_p, 5),
            }
        cases.append(ev)
    return cases

def bss_bootstrap_paired(y, pa, pb, brier_climo, n_boot=500, seed=42):
    yv = y.astype(np.float64)
    T = yv.shape[0]; nb = (T + 119) // 120; blk = np.arange(T) // 120
    rng = np.random.default_rng(seed); bidx = rng.integers(0, nb, size=(n_boot, nb))
    sa = np.bincount(blk, weights=((yv - pa.astype(np.float64)) ** 2).sum(axis=1), minlength=nb)
    sb = np.bincount(blk, weights=((yv - pb.astype(np.float64)) ** 2).sum(axis=1), minlength=nb)
    n_b = np.bincount(blk, minlength=nb) * yv.shape[1]
    d = (sb[bidx].sum(1) - sa[bidx].sum(1)) / n_b[bidx].sum(1) / brier_climo
    return {"delta_bss": round(float((sb.sum() - sa.sum()) / n_b.sum() / brier_climo), 5),
            "delta_bss_ci95": [round(float(np.percentile(d, 2.5)), 5), round(float(np.percentile(d, 97.5)), 5)],
            "delta_bss_p_twosided": round(float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))), 4)}

def main():
    t0 = time.time()
    print("=== ONE-SHOT FROZEN FINAL EVALUATION ON LOCKED 2024-2025 TEST SET ===", flush=True)
    lab = np.load(P1_DATA / "labels_matrix_2015_2025.npz")
    hours = pd.date_range("2015-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz="UTC")
    years = hours.year.to_numpy()
    p1a = np.load(TC / "test_phase1a_2024_2025.npz")
    test_h = p1a["test_h_global"].astype(np.int32)
    test_hours_utc = p1a["test_hours_utc"]
    act_global = p1a["test_active_global"].astype(np.int32)
    hr = np.load(TC / "hrrr_features_test.npz", allow_pickle=True)
    ok_mask = hr["ok_mask"].astype(bool)
    act_ok_h = hr["hour_idx"][ok_mask].astype(np.int32)
    act_ok_local = act_ok_h - test_h[0]
    T_ok = len(act_ok_h)
    print(f"Test grid: {len(test_h)} hrs x 263 cells = {len(test_h)*263:,d} | active={len(act_global)} | hrrr_ok={T_ok} ({100*T_ok/len(act_global):.2f}%)", flush=True)

    y_full = {hz: lab[hz][test_h] for hz in ("y_1_6h", "y_1_2h", "y_2_6h")}
    brier_climo = {hz: float(np.mean((y_full[hz].ravel() - p1a[f"{hz}_climo"].ravel()) ** 2)) for hz in ("y_1_6h", "y_1_2h")}
    base_rate = {hz: float(y_full[hz].mean()) for hz in ("y_1_6h", "y_1_2h", "y_2_6h")}
    test_yrs = years[test_h]
    grid_df = pd.read_parquet(P1_DATA / "grid_cells.parquet").sort_values("cell_id").reset_index(drop=True)

    print("Building unified test feature matrix...", flush=True)
    X_all, col_map, col_map_alias, S1_test, s1_map = build_test_feature_dict(act_ok_h)
    print(f"X_all={X_all.shape} S1_test={S1_test.shape} in {time.time()-t0:.1f}s", flush=True)

    models_spec = [
        ("P2_clean_baseline", "p2", P3_MOD / "p2_clean_baseline_{hz}.joblib"),
        ("P4_0_repro_P3_champion", "p4", P4_MOD / "P4_0_repro_P3_champion_{hz}.joblib"),
        ("P4_2_plus_GLM", "p4", P4_MOD / "P4_2_plus_GLM_{hz}.joblib"),
        ("P4_4_plus_ALL_raw_physics", "p4", P4_MOD / "P4_4_plus_ALL_raw_physics_{hz}.joblib"),
    ]

    results = {
        "evaluation_timestamp_utc": pd.Timestamp.now("UTC").isoformat(),
        "test_set": {
            "years": [2024, 2025], "total_hours": int(len(test_h)), "total_cell_hours": int(len(test_h) * 263),
            "active_hours_gate": int(len(act_global)), "active_hours_hrrr_ok": int(T_ok),
            "positives": {hz: int(y_full[hz].sum()) for hz in ("y_1_2h", "y_2_6h", "y_1_6h")},
            "base_rates": {hz: round(base_rate[hz], 8) for hz in ("y_1_2h", "y_2_6h", "y_1_6h")},
        },
        "anti_leakage": {
            "retraining": False, "hyperparam_tuning": False, "recalibration": False,
            "spc_priors_max_year": 2021, "doy_weather_climo_years": [2015, 2021],
            "active_gate_thr": 0.0012,
        },
        "metrics_full": {"y_1_6h": {}, "y_1_2h": {}},
        "monotonicity": {},
        "bootstrap_vs_p3_champion": {"y_1_6h": {}, "y_1_2h_raw": {}, "y_1_2h_clipped": {}},
        "year_by_year_test": {},
        "reliability_curves": {"y_1_6h": {}, "y_1_2h_clipped": {}},
        "outbreak_case_studies": {},
        "feature_importance_top25": {},
    }

    preds = {}
    for hz in ("y_1_6h", "y_1_2h"):
        vp_hz = p1a[f"{hz}_lgb"]
        # Also record Phase 1a baseline on full 2024-2025!
        m_p1a = eu.evaluate_model_full(y_full[hz], vp_hz, brier_climo[hz], test_hours_utc)
        results["metrics_full"][hz]["Phase1a_surface_only"] = {"isotonic": m_p1a}
        print(f"\n[{hz}] Phase1a_surface_only | PR={m_p1a['pr_auc']:.5f} ({m_p1a['pr_auc_lift']:.1f}x) BSS={m_p1a['bss_vs_climo']:+.5f} R@20={100*m_p1a['recall_at_20']:.1f}%", flush=True)

        for name, kind, pat in models_spec:
            bundle = joblib.load(str(pat).format(hz=hz))
            if kind == "p4":
                p_raw_a, p_iso_a, p_beta_a = score_hybrid_p4(bundle, X_all, col_map, S1_test, s1_map, T_ok)
                # Top 25 gain importance (single-stage models)
                sb = bundle["single_stage"]; imp = np.zeros(len(bundle["feature_names"]))
                for m in sb["models_gbdt"] + sb["models_et"]:
                    imp += m.booster_.feature_importance(importance_type="gain")
                ord_i = np.argsort(-imp)
                results["feature_importance_top25"][f"{hz}_{name}"] = [
                    [bundle["feature_names"][j], round(float(imp[j] / imp.sum()), 5)] for j in ord_i[:25]
                ]
            else:
                p_raw_a, p_iso_a, p_beta_a = score_single_p2(bundle, X_all, col_map_alias, T_ok)

            p_iso_f = vp_hz.copy(); p_iso_f[act_ok_local] = p_iso_a
            p_beta_f = vp_hz.copy(); p_beta_f[act_ok_local] = p_beta_a
            preds[f"{hz}_{name}_iso"] = p_iso_f
            preds[f"{hz}_{name}_beta"] = p_beta_f
            mi = eu.evaluate_model_full(y_full[hz], p_iso_f, brier_climo[hz], test_hours_utc)
            mb = eu.evaluate_model_full(y_full[hz], p_beta_f, brier_climo[hz], test_hours_utc)
            results["metrics_full"][hz][name] = {"isotonic": mi, "beta_cal": mb}
            print(f"[{hz}] {name:28s} | ISO PR={mi['pr_auc']:.5f} ({mi['pr_auc_lift']:5.1f}x) BSS={mi['bss_vs_climo']:+.5f} cal={mi['calib_ratio']:.3f} POD1={100*mi['top_1pct_pod']:.1f}% R@20={100*mi['recall_at_20']:.1f}% | BETA PR={mb['pr_auc']:.5f} ({mb['pr_auc_lift']:5.1f}x) BSS={mb['bss_vs_climo']:+.5f}", flush=True)

    # Monotonicity clipping for y_1_2h <= y_1_6h
    print("\n=== MONOTONICITY CLIPPING (P(1-2h) <= P(1-6h)) ===", flush=True)
    for name, _, _ in models_spec:
        results["monotonicity"][name] = {}
        for cm in ("iso", "beta"):
            p12 = preds[f"y_1_2h_{name}_{cm}"]; p16 = preds[f"y_1_6h_{name}_{cm}"]
            before = eu.check_monotonicity(p12, p16)
            p12c = np.minimum(p12, p16)
            preds[f"y_1_2h_{name}_{cm}_clipped"] = p12c
            mc = eu.evaluate_model_full(y_full["y_1_2h"], p12c, brier_climo["y_1_2h"], test_hours_utc)
            results["monotonicity"][name][cm] = {"before": before, "clipped": mc}
            print(f"  [{cm}] {name:28s} viol={before['violation_rate_pct']:.3f}% | clipped PR={mc['pr_auc']:.5f} ({mc['pr_auc_lift']:.1f}x) BSS={mc['bss_vs_climo']:+.5f} R@20={100*mc['recall_at_20']:.1f}%", flush=True)

    # 5-day block bootstrap vs Phase 3 champion (P4_0_repro_P3_champion)
    print("\n=== 5-DAY BLOCK BOOTSTRAP VS PHASE 3 CHAMPION ===", flush=True)
    for comp in ("P4_2_plus_GLM", "P4_4_plus_ALL_raw_physics", "P2_clean_baseline"):
        for tag, hz, p_a, p_b in [
            ("y_1_6h", "y_1_6h", preds[f"y_1_6h_{comp}_iso"], preds["y_1_6h_P4_0_repro_P3_champion_iso"]),
            ("y_1_2h_raw", "y_1_2h", preds[f"y_1_2h_{comp}_iso"], preds["y_1_2h_P4_0_repro_P3_champion_iso"]),
            ("y_1_2h_clipped", "y_1_2h", preds[f"y_1_2h_{comp}_iso_clipped"], preds["y_1_2h_P4_0_repro_P3_champion_iso_clipped"]),
        ]:
            bs = eu.block_bootstrap_paired(y_full[hz], p_a, p_b, test_hours_utc, block_days=5, n_boot=500, seed=42)
            bss_b = bss_bootstrap_paired(y_full[hz], p_a, p_b, brier_climo[hz], n_boot=500, seed=42)
            bs.update(bss_b)
            results["bootstrap_vs_p3_champion"][tag][comp] = bs
            print(f"  [{tag:14s}] {comp:26s} vs P3: dPR={bs['delta_pr_auc']:+.5f} CI={bs['delta_pr_auc_ci95']} p={bs['delta_pr_auc_p_twosided']} | dBSS={bs['delta_bss']:+.5f} p={bs['delta_bss_p_twosided']} | dR@20={100*bs['delta_recall20']:+.2f}pp", flush=True)

    # Year-by-year 2024 vs 2025 stability
    for yr in (2024, 2025):
        m = test_yrs == yr
        results["year_by_year_test"][str(yr)] = {"y_1_6h": {}, "y_1_2h_clipped": {}}
        for name, _, _ in models_spec:
            bc16 = float(np.mean((y_full["y_1_6h"][m].ravel() - p1a["y_1_6h_climo"][m].ravel()) ** 2))
            bc12 = float(np.mean((y_full["y_1_2h"][m].ravel() - p1a["y_1_2h_climo"][m].ravel()) ** 2))
            results["year_by_year_test"][str(yr)]["y_1_6h"][name] = eu.evaluate_model_full(y_full["y_1_6h"][m], preds[f"y_1_6h_{name}_iso"][m], bc16, test_hours_utc[m])
            results["year_by_year_test"][str(yr)]["y_1_2h_clipped"][name] = eu.evaluate_model_full(y_full["y_1_2h"][m], preds[f"y_1_2h_{name}_iso_clipped"][m], bc12, test_hours_utc[m])

    # Reliability curves
    for name, _, _ in models_spec:
        results["reliability_curves"]["y_1_6h"][name] = reliability_bins(y_full["y_1_6h"], preds[f"y_1_6h_{name}_iso"])
        results["reliability_curves"]["y_1_2h_clipped"][name] = reliability_bins(y_full["y_1_2h"], preds[f"y_1_2h_{name}_iso_clipped"])

    # Outbreak case studies (top 3 MS/AL/TN tornado days in 2024-2025)
    p16_dict = {nm: preds[f"y_1_6h_{nm}_iso"] for nm, _, _ in models_spec}
    p12_dict = {nm: preds[f"y_1_2h_{nm}_iso_clipped"] for nm, _, _ in models_spec}
    results["outbreak_case_studies"]["y_1_6h"] = outbreak_case_studies(y_full["y_1_6h"], p16_dict, test_hours_utc, grid_df)
    results["outbreak_case_studies"]["y_1_2h_clipped"] = outbreak_case_studies(y_full["y_1_2h"], p12_dict, test_hours_utc, grid_df)

    # Save predictions compactly for plotting
    np.savez_compressed(
        TC / "test_predictions_2024_2025.npz",
        test_hours_utc=test_hours_utc,
        **{k: v.astype(np.float32) for k, v in preds.items()},
    )
    (MET / "test_2024_2025_results.json").write_text(json.dumps(results, indent=2))
    print(f"\nSAVED {MET / 'test_2024_2025_results.json'} in {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
