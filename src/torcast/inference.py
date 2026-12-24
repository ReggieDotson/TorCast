"""Frozen dual-champion TorCast inference, calibration, and monotonicity enforcement."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit as sp_logit

from .grid import default_repo_root

EXPECTED_GRID_CELLS = 263
GATE_THRESHOLD = 0.0012

# The 11 trailing Bayesian seasonal/DOY columns excluded from Stage 2 conditional models (exact training parity).
BDOY_FEATURES = frozenset({
    "bdoy_eb_cell",
    "bdoy_eb_3x3",
    "bdoy_eb_regional",
    "bdoy_eb_cell_ef2",
    "bdoy_sin2",
    "bdoy_cos2",
    "bdoy_eb_cell_dn",
    "bdoy_eb_reg_dn",
    "bdoy_dn_night_frac",
    "bdoy_anom_stp",
    "bdoy_anom_srh1",
})

STAGE1_SUMMARY_SPEC: list[tuple[str, list[float]]] = [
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


def load_models(models_dir: str | Path | None = None, load_gate: bool = True) -> dict[str, Any]:
    """Load both frozen TorCast champion bundles (and optional Stage 1 active-hour gate) and validate schemas."""
    mdir = Path(models_dir) if models_dir is not None else default_repo_root() / "models"
    p_1_6h = mdir / "torcast_1_6h_p4_4.joblib"
    p_1_2h = mdir / "torcast_1_2h_p4_0.joblib"
    if not p_1_6h.exists() or not p_1_2h.exists():
        raise FileNotFoundError(
            f"Expected frozen model files in {mdir}: torcast_1_6h_p4_4.joblib and torcast_1_2h_p4_0.joblib"
        )
    bundle_1_6h = joblib.load(p_1_6h)
    bundle_1_2h = joblib.load(p_1_2h)

    _validate_bundle(bundle_1_6h, expected_n_features=622, expected_label="1-6 hr (P4_4)")
    _validate_bundle(bundle_1_2h, expected_n_features=577, expected_label="1-2 hr (P4_0)")

    models: dict[str, Any] = {
        "y_1_6h": bundle_1_6h,
        "y_1_2h": bundle_1_2h,
    }
    p_gate = mdir / "stage1_gate_p1a_y16.joblib"
    if load_gate and p_gate.exists():
        models["gate"] = joblib.load(p_gate)
    return models


def _validate_bundle(bundle: dict[str, Any], expected_n_features: int, expected_label: str) -> None:
    required = {"single_stage", "stage1", "stage2", "blend", "cals", "feature_names"}
    missing = required - set(bundle.keys())
    if missing:
        raise ValueError(f"Model bundle {expected_label} missing required keys: {sorted(missing)}")
    n_feat = len(bundle["feature_names"])
    if n_feat != expected_n_features:
        raise ValueError(
            f"Model bundle {expected_label} expected {expected_n_features} features, found {n_feat}"
        )


def apply_calibrator(cal: dict[str, Any], p_raw: np.ndarray) -> np.ndarray:
    """Apply a frozen 2015-2021 OOF calibrator (isotonic, beta_cal, or Platt)."""
    method = cal["method"]
    p = np.clip(np.asarray(p_raw, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    if method in ("platt_free", "platt_temp", "prior_shift", "platt_reg"):
        return expit(np.clip(cal["a"] * sp_logit(p) + cal["b"], -30.0, 30.0)).astype(np.float32)
    if method == "beta_cal":
        return expit(np.clip(cal["a"] * np.log(p) - cal["b"] * np.log(1.0 - p) + cal["c"], -30.0, 30.0)).astype(np.float32)
    if method == "isotonic":
        return np.clip(cal["iso"].predict(p), 1e-6, 0.55).astype(np.float32)
    raise ValueError(f"Unsupported calibrator method: {method}")


def build_hour_summary(
    X_3d: np.ndarray,
    feature_names: list[str],
    timestamps_utc: pd.DatetimeIndex | list[str] | np.ndarray,
) -> pd.DataFrame:
    """Compute the 68 regional hour-summary features consumed by the Stage 1 occurrence model.

    Parameters
    ----------
    X_3d : np.ndarray of shape (T, 263, F)
        Cell-level features ordered across T hours and 263 cells per hour.
    feature_names : list[str]
        Names for the last axis of X_3d.
    timestamps_utc : array-like of length T
        UTC timestamps for each hour.
    """
    ts = pd.to_datetime(timestamps_utc, utc=True)
    name_to_idx = {nm: i for i, nm in enumerate(feature_names)}
    cols: dict[str, np.ndarray] = {}

    for nm, thrs in STAGE1_SUMMARY_SPEC:
        if nm not in name_to_idx:
            raise KeyError(f"Required Stage 1 summary base feature missing: {nm}")
        mat = X_3d[:, :, name_to_idx[nm]].astype(np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            cols[f"reg_{nm}_max"] = np.nanmax(mat, axis=1).astype(np.float32)
            cols[f"reg_{nm}_p95"] = np.nanpercentile(mat, 95, axis=1).astype(np.float32)
            cols[f"reg_{nm}_mean"] = np.nanmean(mat, axis=1).astype(np.float32)
            for th in thrs:
                cols[f"reg_{nm}_cnt_ge{th:g}"] = np.nansum(mat >= th, axis=1).astype(np.float32)

    doy = ts.dayofyear.to_numpy(dtype=np.float64)
    hod = ts.hour.to_numpy(dtype=np.float64)
    cols["reg_sin_doy"] = np.sin(2.0 * np.pi * doy / 365.25).astype(np.float32)
    cols["reg_cos_doy"] = np.cos(2.0 * np.pi * doy / 365.25).astype(np.float32)
    cols["reg_sin_hod"] = np.sin(2.0 * np.pi * hod / 24.0).astype(np.float32)
    cols["reg_cos_hod"] = np.cos(2.0 * np.pi * hod / 24.0).astype(np.float32)
    return pd.DataFrame(cols)


def _score_single_bundle(
    bundle: dict[str, Any],
    df: pd.DataFrame,
    s1_df: pd.DataFrame,
    n_cells: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    fnames = list(bundle["feature_names"])
    missing = [c for c in fnames if c not in df.columns]
    if missing:
        raise ValueError(f"Input DataFrame missing {len(missing)} required feature(s); first 5: {missing[:5]}")

    X_sub = df[fnames].to_numpy(dtype=np.float32)

    # 1. Single-stage LightGBM + ExtraTrees blend
    sb = bundle["single_stage"]
    wg = float(sb["w_gbdt"])
    pg = sum(m.predict_proba(X_sub)[:, 1] for m in sb["models_gbdt"]) / len(sb["models_gbdt"])
    pe = sum(m.predict_proba(X_sub)[:, 1] for m in sb["models_et"]) / len(sb["models_et"])
    p_single = wg * pg + (1.0 - wg) * pe

    # 2. Stage 1 regional occurrence probability (per hour, broadcast to 263 cells)
    s1 = bundle["stage1"]
    s1_names = list(s1["feature_names"])
    s1_missing = [c for c in s1_names if c not in s1_df.columns]
    if s1_missing:
        raise ValueError(f"Stage 1 DataFrame missing {len(s1_missing)} feature(s); first 5: {s1_missing[:5]}")
    S1_sub = s1_df[s1_names].to_numpy(dtype=np.float32)
    s1_g = sum(m.predict_proba(S1_sub)[:, 1] for m in s1["models_gbdt"]) / len(s1["models_gbdt"])
    s1_e = sum(m.predict_proba(S1_sub)[:, 1] for m in s1["models_et"]) / len(s1["models_et"])
    s1_lr = s1["lr"].predict_proba(s1["scaler"].transform(np.nan_to_num(S1_sub, nan=0.0)))[:, 1]
    p_s1_hr = 0.45 * s1_g + 0.35 * s1_e + 0.20 * s1_lr
    p_s1_row = np.repeat(p_s1_hr, n_cells)

    # 3. Stage 2 conditional location probability (excludes 11 trailing B_doy columns for exact parity)
    s2 = bundle["stage2"]
    s2_cols = [c for c in fnames if c not in BDOY_FEATURES]
    n_s2_in = s2["models_gbdt"][0].n_features_in_
    if len(s2_cols) != n_s2_in:
        raise ValueError(f"Stage 2 schema mismatch: got {len(s2_cols)} cols, model expects {n_s2_in}")
    X_s2 = df[s2_cols].to_numpy(dtype=np.float32)
    p_s2_g = sum(m.predict_proba(X_s2)[:, 1] for m in s2["models_gbdt"]) / len(s2["models_gbdt"])
    p_s2_e = sum(m.predict_proba(X_s2)[:, 1] for m in s2["models_et"]) / len(s2["models_et"])
    p_s2 = 0.5 * p_s2_g + 0.5 * p_s2_e

    # 4. Hybrid blend + frozen OOF calibrators
    w_s = float(bundle["blend"]["w_single"])
    scale_ts = float(bundle["blend"]["scale_ts"])
    p_raw = (w_s * p_single + (1.0 - w_s) * scale_ts * (p_s1_row * p_s2)).astype(np.float32)
    p_iso = apply_calibrator(bundle["cals"]["isotonic"], p_raw)
    p_beta = apply_calibrator(bundle["cals"]["beta_cal"], p_raw)
    return p_raw, p_iso, p_beta, p_s1_row.astype(np.float32)


def enforce_monotonicity(p_1_2h: np.ndarray, p_1_6h: np.ndarray) -> np.ndarray:
    """Clip 1-2 hr probabilities so P(1-2 hr) <= P(1-6 hr) everywhere."""
    return np.minimum(p_1_2h, p_1_6h).astype(np.float32)


def predict_from_features(
    df: pd.DataFrame,
    stage1_df: pd.DataFrame | None = None,
    models: dict[str, Any] | None = None,
    n_cells: int = EXPECTED_GRID_CELLS,
    clip_monotonic: bool = True,
) -> pd.DataFrame:
    """Run both frozen TorCast champions on a cell-hour feature DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Cell-hour feature matrix with rows grouped in contiguous blocks of n_cells (263) per hour.
        May include metadata columns such as valid_time_utc, scenario, cell_id, state, lat, lon.
    stage1_df : pd.DataFrame or None
        Optional pre-computed 68-feature Stage 1 regional hour summary (one row per hour).
        If omitted, it is computed directly from df and valid_time_utc.
    models : dict or None
        Loaded model dict from load_models(). Loaded automatically if omitted.
    n_cells : int
        Number of grid cells per hour (default 263).
    clip_monotonic : bool
        If True (default), include monotonicity-clipped p_1_2h_*_clipped columns satisfying P(1-2h) <= P(1-6h).
    """
    if len(df) % n_cells != 0:
        raise ValueError(f"Expected row count divisible by {n_cells} grid cells, got {len(df)}")
    n_hours = len(df) // n_cells

    if models is None:
        models = load_models(load_gate=False)

    if stage1_df is None:
        if "valid_time_utc" not in df.columns:
            raise ValueError("Provide stage1_df or include 'valid_time_utc' column in df to build Stage 1 features.")
        ts = pd.to_datetime(df["valid_time_utc"].iloc[::n_cells].tolist(), utc=True)
        needed = [nm for nm, _ in STAGE1_SUMMARY_SPEC]
        X_3d = df[needed].to_numpy(dtype=np.float32).reshape(n_hours, n_cells, len(needed))
        stage1_df = build_hour_summary(X_3d, needed, ts)
    elif len(stage1_df) != n_hours:
        raise ValueError(f"stage1_df has {len(stage1_df)} rows, expected {n_hours} hours.")

    p16_raw, p16_iso, p16_beta, s1_p16 = _score_single_bundle(models["y_1_6h"], df, stage1_df, n_cells)
    p12_raw, p12_iso, p12_beta, s1_p12 = _score_single_bundle(models["y_1_2h"], df, stage1_df, n_cells)

    out_cols: dict[str, Any] = {}
    for meta in ("valid_time_utc", "scenario", "cell_id", "state", "lat", "lon"):
        if meta in df.columns:
            out_cols[meta] = df[meta].to_numpy()

    out_cols.update({
        "p_1_6h_raw": p16_raw,
        "p_1_6h_iso": p16_iso,
        "p_1_6h_beta": p16_beta,
        "p_1_2h_raw": p12_raw,
        "p_1_2h_iso": p12_iso,
        "p_1_2h_beta": p12_beta,
        "stage1_p_1_6h": s1_p16,
        "stage1_p_1_2h": s1_p12,
    })
    if clip_monotonic:
        out_cols["p_1_2h_iso_clipped"] = enforce_monotonicity(p12_iso, p16_iso)
        out_cols["p_1_2h_beta_clipped"] = enforce_monotonicity(p12_beta, p16_beta)

    result = pd.DataFrame(out_cols)
    rank_col = "p_1_6h_iso"
    r16 = np.empty(len(result), dtype=np.int32)
    r12 = np.empty(len(result), dtype=np.int32)
    col12 = "p_1_2h_iso_clipped" if clip_monotonic else "p_1_2h_iso"
    for h in range(n_hours):
        s, e = h * n_cells, (h + 1) * n_cells
        o16 = np.argsort(-result[rank_col].to_numpy()[s:e])
        rk = np.empty(n_cells, dtype=np.int32)
        rk[o16] = np.arange(1, n_cells + 1)
        r16[s:e] = rk
        o12 = np.argsort(-result[col12].to_numpy()[s:e])
        rk2 = np.empty(n_cells, dtype=np.int32)
        rk2[o12] = np.arange(1, n_cells + 1)
        r12[s:e] = rk2
    result["rank_1_6h"] = r16
    result["rank_1_2h"] = r12
    return result
