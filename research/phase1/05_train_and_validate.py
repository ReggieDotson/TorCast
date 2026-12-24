"""Train Phase 1a baseline models (2015-2021) and evaluate on FULL unmodified 2022-2023 validation grid.

2024-2025 is STRICTLY LOCKED and never scored, tuned, or inspected here.
"""
from __future__ import annotations
import os

import json
import sys
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from scipy.special import logit, expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

BASE = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1"
DATA_DIR = BASE / "data"
MODEL_DIR = BASE / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(BASE / "scripts"))

from feature_builder import SurfaceFeatureStore, TERRAIN_COLS

HORIZONS = ["y_1_2h", "y_2_6h", "y_1_6h"]
CLIMO_FEATURES = ["doy_sin", "doy_cos", "hour_sin", "hour_cos", "center_lat", "center_lon"]
RNG_SEED = 42
NEG_PER_STRATUM = 150_000


def safe_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(p, 1e-7, 1.0 - 1e-7))


def fit_weighted_platt(raw_oof_p: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    """Fit Platt scaling (a * logit(p) + b) minimizing exact population-weighted log-loss."""
    z = safe_logit(raw_oof_p).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500)
    lr.fit(z, y, sample_weight=w)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def apply_platt(raw_p: np.ndarray, a: float, b: float) -> np.ndarray:
    return expit(a * safe_logit(raw_p) + b).astype(np.float32)


def compute_threshold_table(y_true: np.ndarray, p: np.ndarray, base_rate: float, horizon: str) -> dict:
    n = len(y_true)
    n_pos = int(y_true.sum())
    res = {}
    # Top-K percentile thresholds
    for pct in (0.1, 0.5, 1.0, 2.0):
        thr = float(np.quantile(p, 1.0 - pct / 100.0))
        flag = p >= thr
        tp = int((flag & (y_true == 1)).sum())
        n_flag = int(flag.sum())
        prec = tp / n_flag if n_flag else 0.0
        rec = tp / n_pos if n_pos else 0.0
        res[f"top_{pct:.1f}pct"] = {
            "threshold": round(thr, 6),
            "flagged_cell_hours": n_flag,
            "flagged_frac_pct": round(100.0 * n_flag / n, 3),
            "tp": tp,
            "recall_pod": round(rec, 4),
            "precision": round(prec, 5),
            "far": round(1.0 - prec, 4),
            "lift_vs_random": round(prec / base_rate, 2) if base_rate > 0 else 0.0,
        }
    # Fixed practical probability thresholds
    prob_thrs = [0.001, 0.005, 0.01, 0.02] if horizon == "y_1_6h" else [0.0005, 0.002, 0.005, 0.01]
    for thr in prob_thrs:
        flag = p >= thr
        tp = int((flag & (y_true == 1)).sum())
        n_flag = int(flag.sum())
        prec = tp / n_flag if n_flag else 0.0
        rec = tp / n_pos if n_pos else 0.0
        res[f"p_ge_{thr:g}"] = {
            "threshold": thr,
            "flagged_cell_hours": n_flag,
            "flagged_frac_pct": round(100.0 * n_flag / n, 4),
            "tp": tp,
            "recall_pod": round(rec, 4),
            "precision": round(prec, 5),
            "far": round(1.0 - prec, 4) if n_flag else None,
            "lift_vs_random": round(prec / base_rate, 2) if (base_rate > 0 and n_flag) else None,
        }
    return res


def sample_training_pairs(
    years: np.ndarray,
    valid_horizon: np.ndarray,
    y_1_6h: np.ndarray,
    is_torn_day: np.ndarray,
    is_hw_only_day: np.ndarray,
    is_conv_day: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Stratified train sample (2015-2021): 100% of y_1_6h positives + stratified negatives with exact importance weights."""
    n_cells = y_1_6h.shape[1]
    tr_h = np.where((years <= 2021) & valid_horizon)[0]
    n_tr_total = len(tr_h) * n_cells

    # Positives: 100% of y_1_6h == 1
    pos_h_rel, pos_c = np.where(y_1_6h[tr_h] == 1)
    pos_h = tr_h[pos_h_rel]
    n_pos = len(pos_h)

    # Stratum masks over train hours
    torn_neg_h = tr_h[is_torn_day[tr_h] == 1]
    hw_neg_h = tr_h[is_hw_only_day[tr_h] == 1]
    quiet_neg_h = tr_h[is_conv_day[tr_h] == 0]

    def _sample_from_hours(h_pool: np.ndarray, target_k: int) -> tuple[np.ndarray, np.ndarray, int]:
        # Count total negatives in this hour pool
        sub_y = y_1_6h[h_pool]
        total_neg = int((sub_y == 0).sum())
        k = min(target_k, total_neg)
        # Draw random (h_rel, c) oversampled slightly and drop any positives
        sel_h, sel_c = [], []
        need = k
        used = set()
        while need > 0:
            batch = int(need * 1.15) + 1024
            rh = rng.integers(0, len(h_pool), size=batch)
            rc = rng.integers(0, n_cells, size=batch)
            ok = sub_y[rh, rc] == 0
            rh, rc = rh[ok], rc[ok]
            keys = rh.astype(np.int64) * n_cells + rc.astype(np.int64)
            # Deduplicate within batch and against used
            _, uniq_idx = np.unique(keys, return_index=True)
            for idx in uniq_idx:
                key = int(keys[idx])
                if key not in used:
                    used.add(key)
                    sel_h.append(int(h_pool[rh[idx]]))
                    sel_c.append(int(rc[idx]))
                    need -= 1
                    if need == 0:
                        break
        return np.array(sel_h, dtype=np.int32), np.array(sel_c, dtype=np.int32), total_neg

    ta_h, ta_c, ta_tot = _sample_from_hours(torn_neg_h, NEG_PER_STRATUM)
    tb_h, tb_c, tb_tot = _sample_from_hours(hw_neg_h, NEG_PER_STRATUM)
    tc_h, tc_c, tc_tot = _sample_from_hours(quiet_neg_h, NEG_PER_STRATUM)

    assert n_pos + ta_tot + tb_tot + tc_tot == n_tr_total, (
        f"Stratum sum mismatch: {n_pos}+{ta_tot}+{tb_tot}+{tc_tot} != {n_tr_total}"
    )

    h_idx = np.concatenate([pos_h, ta_h, tb_h, tc_h]).astype(np.int32)
    c_idx = np.concatenate([pos_c, ta_c, tb_c, tc_c]).astype(np.int32)
    weights = np.concatenate([
        np.ones(n_pos, dtype=np.float64),
        np.full(len(ta_h), ta_tot / len(ta_h), dtype=np.float64),
        np.full(len(tb_h), tb_tot / len(tb_h), dtype=np.float64),
        np.full(len(tc_h), tc_tot / len(tc_h), dtype=np.float64),
    ])

    info = {
        "train_total_cell_hours": int(n_tr_total),
        "sample_rows": int(len(h_idx)),
        "weight_sum": round(float(weights.sum()), 1),
        "strata": {
            "positives_y_1_6h": {"pop": int(n_pos), "sampled": int(n_pos), "weight": 1.0},
            "torn_day_neg": {"pop": int(ta_tot), "sampled": int(len(ta_h)), "weight": round(ta_tot / len(ta_h), 4)},
            "hw_only_day_neg": {"pop": int(tb_tot), "sampled": int(len(tb_h)), "weight": round(tb_tot / len(tb_h), 4)},
            "quiet_day_neg": {"pop": int(tc_tot), "sampled": int(len(tc_h)), "weight": round(tc_tot / len(tc_h), 4)},
        },
    }
    return h_idx, c_idx, weights, info


def main():
    t0 = time.time()
    rng = np.random.default_rng(RNG_SEED)

    # Load labels
    lab = np.load(DATA_DIR / "labels_matrix_2015_2025.npz")
    hours = pd.date_range("2015-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz="UTC")
    assert len(hours) == len(lab["hours_utc"]), f"Hour length mismatch: {len(hours)} != {len(lab['hours_utc'])}"
    years = hours.year.to_numpy()
    valid_horizon = lab["valid_horizon"].astype(bool)
    is_torn_day = lab["is_torn_day"]
    is_hw_only_day = lab["is_hw_only_day"]
    is_conv_day = lab["is_conv_day"]
    ys = {h: lab[h] for h in HORIZONS}

    # Verify strict temporal split manifest & LOCK 2024-2025
    tr_hours = np.where((years <= 2021) & valid_horizon)[0]
    va_hours = np.where((years >= 2022) & (years <= 2023) & valid_horizon)[0]
    te_hours = np.where((years >= 2024) & valid_horizon)[0]
    manifest = {
        "train": {"years": [2015, 2021], "hours": int(len(tr_hours)), "start_utc": str(hours[tr_hours[0]]), "end_utc": str(hours[tr_hours[-1]])},
        "validation": {"years": [2022, 2023], "hours": int(len(va_hours)), "start_utc": str(hours[va_hours[0]]), "end_utc": str(hours[va_hours[-1]])},
        "test_locked": {"years": [2024, 2025], "hours": int(len(te_hours)), "start_utc": str(hours[te_hours[0]]), "end_utc": str(hours[te_hours[-1]]), "status": "LOCKED_DO_NOT_EVALUATE"},
    }
    (DATA_DIR / "splits_manifest.json").write_text(json.dumps(manifest, indent=2))
    print("Split manifest written. TEST (2024-2025) is strictly LOCKED.")

    # Build stratified training sample
    print("\nSampling 2015-2021 training set...")
    tr_h_idx, tr_c_idx, tr_w, sample_info = sample_training_pairs(
        years, valid_horizon, ys["y_1_6h"], is_torn_day, is_hw_only_day, is_conv_day, rng
    )
    tr_years = years[tr_h_idx]
    print(json.dumps(sample_info, indent=2))

    # Build features for training sample
    store = SurfaceFeatureStore(DATA_DIR)
    feat_names = store.feature_names
    climo_idx = [feat_names.index(c) for c in CLIMO_FEATURES]
    loc_only_idx = [i for i, n in enumerate(feat_names) if n.startswith(("doy_", "hour_", "loc_"))]
    loc_terrain_idx = [i for i, n in enumerate(feat_names) if n.startswith(("doy_", "hour_", "loc_")) or n in TERRAIN_COLS]
    print(f"\nFeature counts: full={len(feat_names)}, local_only={len(loc_only_idx)}, local+terrain={len(loc_terrain_idx)}, climo={len(climo_idx)}")

    t1 = time.time()
    X_tr = store.build_for_pairs(tr_h_idx, tr_c_idx)
    print(f"Built X_tr {X_tr.shape} in {time.time()-t1:.2f}s")

    # Save exact training labels & sample IDs
    y_tr = {h: ys[h][tr_h_idx, tr_c_idx].astype(np.uint8) for h in HORIZONS}
    np.savez_compressed(
        DATA_DIR / "train_sample_2015_2021.npz",
        hour_idx=tr_h_idx, cell_idx=tr_c_idx, weights=tr_w,
        y_1_2h=y_tr["y_1_2h"], y_2_6h=y_tr["y_2_6h"], y_1_6h=y_tr["y_1_6h"],
    )

    # Fit models per horizon (Climatology, LogReg, LightGBM + year-blocked OOF Platt calibration)
    models = {}
    calibs = {}
    lgb_params = dict(
        objective="binary",
        metric="average_precision",
        n_estimators=450,
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=80,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=RNG_SEED,
        n_jobs=8,
        verbose=-1,
    )

    oof_summary = {}
    feature_importances = {}
    for h in HORIZONS:
        print(f"\n=== Training {h} (train positives={int(y_tr[h].sum())}) ===")
        y = y_tr[h]

        # Baseline 0: Climatology (exact population-weighted LogReg on DOY + hour + lat/lon)
        climo = Pipeline([
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(C=1.0, max_iter=500)),
        ])
        climo.fit(X_tr[:, climo_idx], y, lr__sample_weight=tr_w)

        # Baseline 1: Logistic Regression (full feature set, exact population-weighted)
        logreg = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(C=0.2, max_iter=500)),
        ])
        logreg.fit(X_tr, y, lr__sample_weight=tr_w)

        # Baseline 2: LightGBM (unweighted for crisp rare-event splits + year-blocked OOF weighted Platt calibration!)
        uniq_yrs = sorted(np.unique(tr_years))
        oof_raw = np.zeros(len(y), dtype=np.float64)
        best_iters = []
        for vy in uniq_yrs:
            m_va = tr_years == vy
            m_tr = ~m_va
            clf_cv = lgb.LGBMClassifier(**{**lgb_params, "n_estimators": 800})
            clf_cv.fit(
                X_tr[m_tr], y[m_tr],
                eval_set=[(X_tr[m_va], y[m_va])],
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
            oof_raw[m_va] = clf_cv.predict_proba(X_tr[m_va])[:, 1]
            best_iters.append(int(clf_cv.best_iteration_ or 200))

        # Calibrate via exact 2015-2021 population-weighted Platt scaling on OOF predictions
        a, b = fit_weighted_platt(oof_raw, y, tr_w)
        oof_cal = apply_platt(oof_raw, a, b)
        oof_ap = float(average_precision_score(y, oof_raw, sample_weight=tr_w))
        oof_brier = float(brier_score_loss(y, oof_cal, sample_weight=tr_w))
        med_iter = int(np.median(best_iters))
        # Clamp refit trees modestly around CV median
        n_trees = max(120, min(600, med_iter))
        print(f"  7-yr OOF weighted PR-AUC={oof_ap:.5f} | OOF Brier={oof_brier:.7f} | Platt(a={a:.4f}, b={b:.4f}) | trees={n_trees} (cv={best_iters})")
        oof_summary[h] = {"oof_weighted_pr_auc": round(oof_ap, 6), "oof_weighted_brier": round(oof_brier, 8), "platt_a": round(a, 5), "platt_b": round(b, 5), "n_trees": n_trees}

        # Final LightGBM fit on all 2015-2021
        clf = lgb.LGBMClassifier(**{**lgb_params, "n_estimators": n_trees})
        clf.fit(X_tr, y)

        # Save feature importances (gain)
        gain_imp = clf.booster_.feature_importance(importance_type="gain")
        split_imp = clf.booster_.feature_importance(importance_type="split")
        imp_df = pd.DataFrame({"feature": feat_names, "gain": gain_imp, "split": split_imp}).sort_values("gain", ascending=False)
        imp_df["gain_pct"] = 100.0 * imp_df["gain"] / np.maximum(imp_df["gain"].sum(), 1e-12)
        feature_importances[h] = imp_df.head(20).to_dict("records")
        imp_df.to_csv(MODEL_DIR / f"lgb_importance_{h}.csv", index=False)

        models[h] = {"climo": climo, "logreg": logreg, "lgb": clf}
        calibs[h] = (a, b)
        joblib.dump({"climo": climo, "logreg": logreg, "lgb": clf, "platt": (a, b), "feature_names": feat_names}, MODEL_DIR / f"models_{h}.joblib")

    # Quick ablation inside 2015-2021 -> 2022-2023 for y_1_6h: local-only vs local+terrain vs full
    print("\n=== Training Ablation LightGBM models for y_1_6h (Local-only & Local+Terrain) ===")
    abl_models = {}
    for label, idxs in [("local_only", loc_only_idx), ("local_plus_terrain", loc_terrain_idx)]:
        # Match 7-yr OOF Platt calibration identically
        oof_raw = np.zeros(len(y_tr["y_1_6h"]), dtype=np.float64)
        best_iters = []
        for vy in sorted(np.unique(tr_years)):
            m_va = tr_years == vy
            m_tr = ~m_va
            c_cv = lgb.LGBMClassifier(**{**lgb_params, "n_estimators": 800})
            c_cv.fit(
                X_tr[m_tr][:, idxs], y_tr["y_1_6h"][m_tr],
                eval_set=[(X_tr[m_va][:, idxs], y_tr["y_1_6h"][m_va])],
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
            oof_raw[m_va] = c_cv.predict_proba(X_tr[m_va][:, idxs])[:, 1]
            best_iters.append(int(c_cv.best_iteration_ or 200))
        a, b = fit_weighted_platt(oof_raw, y_tr["y_1_6h"], tr_w)
        n_trees = max(120, min(600, int(np.median(best_iters))))
        c_full = lgb.LGBMClassifier(**{**lgb_params, "n_estimators": n_trees})
        c_full.fit(X_tr[:, idxs], y_tr["y_1_6h"])
        abl_models[label] = (c_full, (a, b), idxs, n_trees)
        print(f"  {label:20s}: features={len(idxs)}, trees={n_trees}, Platt(a={a:.4f}, b={b:.4f})")

    # Free X_tr slightly before full 2022-2023 validation sweep
    del X_tr

    # === FULL UNMODIFIED 2022-2023 VALIDATION SWEEP ===
    n_va_h = len(va_hours)
    n_cells = store.n_cells
    n_va_tot = n_va_h * n_cells
    print(f"\n=== Scoring FULL unmodified 2022-2023 Validation grid: {n_va_h} hrs x {n_cells} cells = {n_va_tot:,d} rows ===")

    va_preds = {h: {m: np.empty((n_va_h, n_cells), dtype=np.float32) for m in ("climo", "logreg", "lgb")} for h in HORIZONS}
    va_abl = {label: np.empty((n_va_h, n_cells), dtype=np.float32) for label in abl_models}

    h0_va = int(va_hours[0])
    h1_va = int(va_hours[-1]) + 1
    assert h1_va - h0_va == n_va_h, "Validation hours should be contiguous!"
    chunk_h = 1500
    t_val = time.time()
    for start in range(0, n_va_h, chunk_h):
        end = min(start + chunk_h, n_va_h)
        blk = store.build_block_for_hours(h0_va + start, h0_va + end)  # (T, C, F)
        T_c = end - start
        X_flat = blk.reshape(T_c * n_cells, -1)
        for h in HORIZONS:
            va_preds[h]["climo"][start:end] = models[h]["climo"].predict_proba(X_flat[:, climo_idx])[:, 1].reshape(T_c, n_cells)
            va_preds[h]["logreg"][start:end] = models[h]["logreg"].predict_proba(X_flat)[:, 1].reshape(T_c, n_cells)
            raw_p = models[h]["lgb"].predict_proba(X_flat)[:, 1]
            a, b = calibs[h]
            va_preds[h]["lgb"][start:end] = apply_platt(raw_p, a, b).reshape(T_c, n_cells)
        for label, (c_full, (a, b), idxs, _) in abl_models.items():
            raw_p = c_full.predict_proba(X_flat[:, idxs])[:, 1]
            va_abl[label][start:end] = apply_platt(raw_p, a, b).reshape(T_c, n_cells)
        print(f"  Scored validation hours {start:>5d}..{end:>5d}/{n_va_h} ({time.time()-t_val:.1f}s)")

    # Compute exact metrics
    metrics = {"sample_info": sample_info, "oof_train": oof_summary, "validation_2022_2023": {}, "ablation_y_1_6h": {}, "top_features_gain": feature_importances}
    for h in HORIZONS:
        y_va = ys[h][va_hours].ravel().astype(np.uint8)
        base_rate = float(y_va.mean())
        brier_const = float(brier_score_loss(y_va, np.full_like(y_va, base_rate, dtype=np.float64)))
        brier_climo = float(brier_score_loss(y_va, va_preds[h]["climo"].ravel()))
        print(f"\n--- Validation 2022-2023 | {h} | n={n_va_tot:,d} | pos={int(y_va.sum())} ({100*base_rate:.4f}%) ---")
        h_res = {"base_rate": base_rate, "n_rows": n_va_tot, "n_pos": int(y_va.sum()), "brier_const": brier_const, "models": {}}
        for m in ("climo", "logreg", "lgb"):
            p = va_preds[h][m].ravel().astype(np.float64)
            ap = float(average_precision_score(y_va, p))
            roc = float(roc_auc_score(y_va, p))
            brier = float(brier_score_loss(y_va, p))
            bss_climo = 1.0 - brier / brier_climo
            bss_const = 1.0 - brier / brier_const
            mean_p = float(p.mean())
            thr = compute_threshold_table(y_va, p, base_rate, h)
            h_res["models"][m] = {
                "pr_auc": round(ap, 6),
                "pr_auc_lift": round(ap / base_rate, 2),
                "roc_auc": round(roc, 5),
                "brier": round(brier, 8),
                "bss_vs_climo": round(bss_climo, 5),
                "bss_vs_const": round(bss_const, 5),
                "mean_pred": round(mean_p, 6),
                "calib_ratio": round(mean_p / base_rate, 3),
                "thresholds": thr,
            }
            t1 = thr["top_1.0pct"]
            t05 = thr["top_0.5pct"]
            t01 = thr["top_0.1pct"]
            print(f"  {m:6s} | PR-AUC={ap:.5f} ({ap/base_rate:5.1f}x) | ROC={roc:.4f} | Brier={brier:.7f} | BSS_climo={bss_climo:+.4f} | cal={mean_p/base_rate:.2f} | top1%_POD={t1['recall_pod']:.3f} FAR={t1['far']:.4f} | top0.5%_POD={t05['recall_pod']:.3f} | top0.1%_POD={t01['recall_pod']:.3f}")
        metrics["validation_2022_2023"][h] = h_res

    # Ablation metrics on y_1_6h
    y_va_16 = ys["y_1_6h"][va_hours].ravel().astype(np.uint8)
    br_16 = float(y_va_16.mean())
    bc_16 = float(brier_score_loss(y_va_16, va_preds["y_1_6h"]["climo"].ravel()))
    print("\n--- Ablation 2022-2023 | y_1_6h ---")
    for label, p_mat in [("local_only", va_abl["local_only"]), ("local_plus_terrain", va_abl["local_plus_terrain"]), ("full_with_upstream", va_preds["y_1_6h"]["lgb"])]:
        p = p_mat.ravel().astype(np.float64)
        ap = float(average_precision_score(y_va_16, p))
        roc = float(roc_auc_score(y_va_16, p))
        brier = float(brier_score_loss(y_va_16, p))
        bss = 1.0 - brier / bc_16
        metrics["ablation_y_1_6h"][label] = {"pr_auc": round(ap, 6), "pr_auc_lift": round(ap / br_16, 2), "roc_auc": round(roc, 5), "brier": round(brier, 8), "bss_vs_climo": round(bss, 5)}
        print(f"  {label:20s} | PR-AUC={ap:.5f} ({ap/br_16:5.1f}x) | ROC={roc:.4f} | Brier={brier:.7f} | BSS_climo={bss:+.4f}")

    # Save full validation prediction arrays for plotting/analysis
    np.savez_compressed(
        DATA_DIR / "val_predictions_2022_2023.npz",
        val_hours_utc=hours[va_hours].astype("datetime64[ns, UTC]").asi8,
        y_1_2h_climo=va_preds["y_1_2h"]["climo"], y_1_2h_logreg=va_preds["y_1_2h"]["logreg"], y_1_2h_lgb=va_preds["y_1_2h"]["lgb"],
        y_2_6h_climo=va_preds["y_2_6h"]["climo"], y_2_6h_logreg=va_preds["y_2_6h"]["logreg"], y_2_6h_lgb=va_preds["y_2_6h"]["lgb"],
        y_1_6h_climo=va_preds["y_1_6h"]["climo"], y_1_6h_logreg=va_preds["y_1_6h"]["logreg"], y_1_6h_lgb=va_preds["y_1_6h"]["lgb"],
    )

    # SHAP on a representative 2022-2023 validation sample (1,733 positives + 5,000 random non-positives for y_1_6h)
    print("\nComputing SHAP values for LightGBM y_1_6h on 2022-2023 validation sample (all 1,733 positives + 5,000 random negs)...")
    pos_rel_h, pos_rel_c = np.where(ys["y_1_6h"][va_hours] == 1)
    neg_rel_h = rng.integers(0, n_va_h, size=5500)
    neg_rel_c = rng.integers(0, n_cells, size=5500)
    ok_neg = ys["y_1_6h"][va_hours[neg_rel_h], neg_rel_c] == 0
    neg_rel_h, neg_rel_c = neg_rel_h[ok_neg][:5000], neg_rel_c[ok_neg][:5000]
    sh_h = np.concatenate([va_hours[pos_rel_h], va_hours[neg_rel_h]])
    sh_c = np.concatenate([pos_rel_c, neg_rel_c])
    X_sh = store.build_for_pairs(sh_h, sh_c)
    explainer = shap.TreeExplainer(models["y_1_6h"]["lgb"])
    sv = explainer.shap_values(X_sh)
    if isinstance(sv, list):
        sv = sv[1]
    mean_abs_shap = np.abs(sv).mean(axis=0)
    shap_df = pd.DataFrame({
        "feature": feat_names,
        "mean_abs_shap": mean_abs_shap,
        "mean_abs_shap_pos": np.abs(sv[:len(pos_rel_h)]).mean(axis=0),
        "mean_shap_pos": sv[:len(pos_rel_h)].mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False)
    shap_df.to_csv(MODEL_DIR / "lgb_shap_y_1_6h_val.csv", index=False)
    metrics["top_features_shap_y_1_6h"] = shap_df.head(20).to_dict("records")

    print("\nTop 15 Gain features (y_1_6h):")
    for r in feature_importances["y_1_6h"][:15]:
        print(f"  {r['feature']:32s} gain={r['gain']:10.1f} ({r['gain_pct']:5.2f}%)")
    print("\nTop 15 SHAP features (y_1_6h, val pos + 5k neg):")
    for r in metrics["top_features_shap_y_1_6h"][:15]:
        print(f"  {r['feature']:32s} |SHAP|={r['mean_abs_shap']:.4f}  pos_mean_SHAP={r['mean_shap_pos']:+.4f}")

    (MODEL_DIR / "metrics_2022_2023.json").write_text(json.dumps(metrics, indent=2))
    print(f"\nSaved all models, predictions, and metrics_2022_2023.json in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
