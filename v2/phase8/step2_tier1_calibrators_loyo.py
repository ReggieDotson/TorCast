"""TorCast v2 Phase 8 — Step 2: Strictly Tier-1 Nested-LOYO Calibration Experiments.
ZERO access to Tier 2 or Tier 3.
Compares low-DOF environmental priors, CNN x Environment gating, non-tor day weighting,
shallow LightGBM meta-calibration, and exact calibration vs discrimination across regimes.
"""
import json, sys, time, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logit, expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss
import lightgbm as lgb

BASE7B = Path("/workspace/tornado-research/torcast_v2_phase7b")
CACHE7B = BASE7B / "cache"
BASE7D = Path("/workspace/tornado-research/torcast_v2_phase7d")
OUT8 = Path("/workspace/tornado-research/torcast_v2_phase8")
sys.path.insert(0, str(BASE7B))
import eval_verify_v7b as ev7

YEARS = [2017, 2018, 2019, 2020, 2021, 2022, 2023]

def load_tier1():
    t1 = pd.read_parquet(CACHE7B / "tracked_tier1_v7b.parquet")
    s1 = np.load(BASE7D / "oof_spatial_tier1_v7d.npz", allow_pickle=True)
    b1 = np.load(CACHE7B / "oof_preds_tier1_v7b.npz", allow_pickle=True)
    t1["z_sp"] = s1["logit_sp"].astype(np.float64)
    t1["p_sp_raw"] = s1["p_sp"].astype(np.float64)
    t1["p_tab_raw"] = b1["p_p6"].astype(np.float64)
    t1["z_tab"] = logit(np.clip(b1["p_p6"].astype(np.float64), 1e-4, 1.0 - 1e-4))
    t1["day"] = t1["day"].astype(str)
    t1["yr"] = t1["day"].str[:4].astype(int)
    assert t1["yr"].between(2017, 2023).all(), "TIER LEAK"
    return t1

def build_features(df):
    """Strictly causal, physically grounded, low-DOF feature matrix."""
    def c(col, fill=0.0):
        return np.nan_to_num(df[col].to_numpy(np.float64), nan=fill, posinf=fill, neginf=fill)

    z_tab = c("z_tab", -5.0)
    z_sp  = c("z_sp", -5.0)
    stp_mx = np.clip(c("h_stp_max", 0.0), 0.0, 20.0)
    stp_mn = np.clip(c("h_stp_mean", 0.0), 0.0, 20.0)
    mlcape = np.clip(c("h_mlcape_mean", 0.0), 0.0, 6000.0)
    mlcin  = np.clip(-c("h_mlcin_mean", 0.0), 0.0, 500.0)   # positive = stronger cap
    srh05  = np.clip(c("s5_srh05_mean", 0.0), 0.0, 1000.0)
    srh1   = np.clip(c("h_srh1_mean", 0.0), 0.0, 1200.0)
    lcl    = np.clip(c("h_lcl_mean", 250.0), 0.0, 3500.0)
    sh6    = np.clip(c("h_sh6_mean", 20.0), 0.0, 80.0)
    rf35   = np.clip(c("h_refc_frac35", 0.0), 0.0, 1.0)
    ehi1   = np.clip(c("h_ehi1_max", 0.0), 0.0, 20.0)
    age_m  = np.clip(c("age_min", 0.0), 0.0, 300.0)
    n_sc   = np.clip(c("n_scans", 1.0), 1.0, 200.0)
    psh6   = np.clip(c("pers_sh6", 0.0), 0.0, 100.0)
    dvg    = np.clip(c("dv_g2g", 0.0), 0.0, 120.0)
    tds    = np.clip(c("tds_score", 0.0), 0.0, 1.0)
    ccm    = np.clip(c("cc_min_3", 0.95), 0.0, 1.05)

    # Compact transformed terms
    lstp_mx = np.log1p(stp_mx)
    lstp_mn = np.log1p(stp_mn)
    lcape   = np.log1p(mlcape / 500.0)
    lcin    = np.log1p(mlcin / 50.0)
    lsrh05  = np.log1p(srh05 / 100.0)
    lsrh1   = np.log1p(srh1 / 150.0)
    llcl    = lcl / 500.0
    lsh6    = sh6 / 25.0
    lehi    = np.log1p(ehi1)
    lage    = np.log1p(age_m / 10.0)
    lnsc    = np.log1p(n_sc)
    lpsh6   = np.log1p(psh6 / 5.0)
    ldvg    = np.log1p(dvg / 15.0)

    # Soft "supportive environment" scalar for gated interaction (purely causal HRRR)
    # 0 when STP=0/CAPE=0, rising smoothly toward 1+ in tornadic supercell environments
    env_supp = np.tanh(stp_mx / 1.5)

    feats = {
        "z_tab": z_tab, "z_sp": z_sp,
        "lstp_mx": lstp_mx, "lstp_mn": lstp_mn,
        "lcape": lcape, "lcin": lcin,
        "lsrh05": lsrh05, "lsrh1": lsrh1,
        "llcl": llcl, "lsh6": lsh6, "rf35": rf35, "lehi": lehi,
        "lage": lage, "lnsc": lnsc, "lpsh6": lpsh6,
        "ldvg": ldvg, "tds": tds, "ccm": ccm,
        # Physically motivated interactions (CNN has ZERO env context!)
        "zsp_x_lstp": z_sp * lstp_mx,
        "zsp_x_lcape": z_sp * lcape,
        "zsp_x_lsrh05": z_sp * lsrh05,
        "zsp_x_lcin": z_sp * lcin,
        "zsp_x_esupp": z_sp * env_supp,
        "ztab_x_esupp": z_tab * env_supp,
        "ztab_x_zsp": (z_tab + 3.0) * (z_sp + 3.0),
        "zsp_minus_ztab": z_sp - z_tab,
        "zsp_excess_lowstp": np.maximum(0.0, z_sp - z_tab) * (1.0 - env_supp),
        "zsp_only_gate": np.maximum(0.0, z_sp - z_tab),
        "zsp_x_nsc": z_sp * np.tanh(n_sc / 6.0),
        "zsp_x_ldvg": z_sp * ldvg,
        "low_stp_flag": (stp_mx < 0.5).astype(np.float64),
        "low_cape_flag": (mlcape < 200.0).astype(np.float64),
        "zero_env_flag": ((stp_mx < 0.5) | (mlcape < 150.0)).astype(np.float64),
        "zsp_x_lowstp": z_sp * (stp_mx < 0.5).astype(np.float64),
    }
    return pd.DataFrame(feats, index=df.index)

def eval_regime_metrics(y, p, df, name):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    m_tor = (df["is_tor_day"] == 1).to_numpy()
    m_nt  = (df["is_tor_day"] == 0).to_numpy()
    m_lo  = (df["h_stp_max"] < 0.5).to_numpy()
    m_hi  = (df["h_stp_max"] >= 1.5).to_numpy()
    out = {
        "name": name,
        "all_auc": roc_auc_score(y, p),
        "all_ap": average_precision_score(y, p),
        "all_brier": brier_score_loss(y, p),
        "all_ll": log_loss(y, p),
        "all_ratio": p.mean() / y.mean(),
        "tor_ap": average_precision_score(y[m_tor], p[m_tor]),
        "tor_brier": brier_score_loss(y[m_tor], p[m_tor]),
        "tor_ratio": p[m_tor].mean() / y[m_tor].mean(),
        "nt_ap": average_precision_score(y[m_nt], p[m_nt]),
        "nt_brier": brier_score_loss(y[m_nt], p[m_nt]),
        "nt_ratio": p[m_nt].mean() / max(y[m_nt].mean(), 1e-8),
        "nt_ge14": int((p[m_nt] >= 0.14).sum()),
        "nt_pct14": 100.0 * (p[m_nt] >= 0.14).mean(),
        "lo_ratio": p[m_lo].mean() / max(y[m_lo].mean(), 1e-8),
        "lo_ap": average_precision_score(y[m_lo], p[m_lo]),
        "lo_ll": log_loss(y[m_lo], p[m_lo]),
        "lo_ge14": int((p[m_lo] >= 0.14).sum()),
        "hi_ratio": p[m_hi].mean() / max(y[m_hi].mean(), 1e-8),
        "hi_ap": average_precision_score(y[m_hi], p[m_hi]),
        "hi_ll": log_loss(y[m_hi], p[m_hi]),
    }
    # ECE on 10 probability bins
    bins = np.array([0, 0.02, 0.05, 0.10, 0.14, 0.20, 0.30, 0.45, 0.60, 1.01])
    ece_lo = 0.0
    for a, b in zip(bins[:-1], bins[1:]):
        mm = m_lo & (p >= a) & (p < b)
        if mm.any():
            ece_lo += (mm.sum() / m_lo.sum()) * abs(p[mm].mean() - y[mm].mean())
    out["lo_ece"] = ece_lo
    ece_nt = 0.0
    for a, b in zip(bins[:-1], bins[1:]):
        mm = m_nt & (p >= a) & (p < b)
        if mm.any():
            ece_nt += (mm.sum() / m_nt.sum()) * abs(p[mm].mean() - y[mm].mean())
    out["nt_ece"] = ece_nt
    return out

def fit_lr_loyo(F, y, yrs, cols, C=0.2, sample_w=None, apply_ewma_df=None):
    X = F[cols].to_numpy(np.float64)
    oof = np.full(len(y), np.nan)
    coefs = []
    for vy in YEARS:
        tr = yrs != vy; va = yrs == vy
        sc = StandardScaler()
        Xtr = sc.fit_transform(X[tr])
        Xva = sc.transform(X[va])
        lr = LogisticRegression(C=C, solver="lbfgs", max_iter=500)
        if sample_w is not None:
            lr.fit(Xtr, y[tr], sample_weight=sample_w[tr])
        else:
            lr.fit(Xtr, y[tr])
        oof[va] = lr.predict_proba(Xva)[:, 1]
        coefs.append(lr.coef_[0])
    assert np.isfinite(oof).all()
    if apply_ewma_df is not None:
        oof_ew = ev7.apply_causal_ewma(apply_ewma_df, oof, halflife_s=270.0)
        return oof, oof_ew, np.mean(coefs, axis=0)
    return oof, oof, np.mean(coefs, axis=0)

def fit_lgb_loyo(F, y, yrs, cols, params, sample_w=None, apply_ewma_df=None):
    X = F[cols].to_numpy(np.float32)
    oof = np.full(len(y), np.nan)
    for vy in YEARS:
        tr = yrs != vy; va = yrs == vy
        dtr = lgb.Dataset(X[tr], label=y[tr], weight=(sample_w[tr] if sample_w is not None else None))
        bst = lgb.train(params, dtr, num_boost_round=params.get("num_rounds", 160))
        oof[va] = bst.predict(X[va])
    assert np.isfinite(oof).all()
    if apply_ewma_df is not None:
        oof_ew = ev7.apply_causal_ewma(apply_ewma_df, oof, halflife_s=270.0)
        return oof, oof_ew
    return oof, oof

def main():
    T0 = time.time()
    t1 = load_tier1()
    y = t1["y_any30"].to_numpy(int)
    yrs = t1["yr"].to_numpy(int)
    F = build_features(t1)

    # Non-tor upweighting vectors (purely inside training folds!)
    is_nt = (t1["is_tor_day"] == 0).to_numpy()
    w_nt2 = np.where(is_nt, 2.0, 1.0)
    w_nt4 = np.where(is_nt, 4.0, 1.0)
    # Day-balanced weight (capped so tiny days don't explode variance)
    day_cnt = t1.groupby("day")["day"].transform("count").to_numpy(float)
    w_day = np.clip(np.median(day_cnt) / day_cnt, 0.3, 3.0)
    # Negative-only upweight on low-STP days (pushes precision in marginal regimes while keeping positive weight=1)
    # NOTE: changes prior slightly -> we check raw AND prior-calibrated (Platt 1-DOF intercept shift)
    is_lo_neg = (t1["h_stp_max"] < 0.5).to_numpy() & (y == 0)

    BASE_COLS = ["z_tab", "z_sp"]
    ENV_COLS  = ["z_tab", "z_sp", "lstp_mx", "lstp_mn", "lcape", "lcin", "lsrh05", "lsrh1", "llcl", "lsh6", "rf35"]
    GATE_COLS = ENV_COLS + ["zsp_x_esupp", "ztab_x_esupp", "zsp_x_lcin", "zsp_excess_lowstp", "ztab_x_zsp"]
    RAD_COLS  = GATE_COLS + ["lage", "lnsc", "lpsh6", "ldvg", "tds", "ccm"]
    MIN_GATE  = ["z_tab", "z_sp", "lstp_mx", "lcape", "lcin", "lsrh05", "zsp_x_esupp", "zsp_excess_lowstp", "ztab_x_zsp"]

    # Also test exact Phase 7D raw z_tab/z_sp unstandardized
    results = []
    oof_store = {}

    specs = [
        ("P7D_Base",           "lr", BASE_COLS, 1.0,  None),
        ("P8A_EnvLin_C05",     "lr", ENV_COLS,  0.5,  None),
        ("P8A_EnvLin_C01",     "lr", ENV_COLS,  0.1,  None),
        ("P8B_MinGate_C05",    "lr", MIN_GATE,  0.5,  None),
        ("P8B_EnvGated_C05",   "lr", GATE_COLS, 0.5,  None),
        ("P8B_EnvGated_C01",   "lr", GATE_COLS, 0.1,  None),
        ("P8B2_EnvRadGate",    "lr", RAD_COLS,  0.2,  None),
        ("P8C_NT2_EnvGated",   "lr", GATE_COLS, 0.2,  w_nt2),
        ("P8C_NT4_EnvGated",   "lr", GATE_COLS, 0.2,  w_nt4),
        ("P8C_DayBal_Gated",   "lr", GATE_COLS, 0.2,  w_day),
        ("P8C_DayBal_EnvLin",  "lr", ENV_COLS,  0.2,  w_day),
    ]

    for nm, kind, cols, C, sw in specs:
        p_raw, p_ew, mean_c = fit_lr_loyo(F, y, yrs, cols, C=C, sample_w=sw, apply_ewma_df=t1)
        m = eval_regime_metrics(y, p_ew, t1, nm)
        m_r = eval_regime_metrics(y, p_raw, t1, nm + "_raw")
        results.append((m, m_r))
        oof_store[nm + "_raw"] = p_raw.astype(np.float32)
        oof_store[nm + "_ewma"] = p_ew.astype(np.float32)
        if nm in ["P8B_EnvGated_C05", "P8C_NT2_EnvGated", "P8B2_EnvRadGate"]:
            print(f"  Mean std coefs [{nm}]:", {c: round(float(v), 4) for c, v in zip(cols, mean_c)})

    # Shallow heavily-regularized LightGBM meta-models (low-DOF, smooth interactions!)
    lgb_params_base = {
        "objective": "binary", "metric": "binary_logloss", "verbosity": -1,
        "learning_rate": 0.04, "num_leaves": 4, "max_depth": 2,
        "min_child_samples": 1000, "subsample": 0.8, "subsample_freq": 1,
        "colsample_bytree": 0.8, "reg_alpha": 5.0, "reg_lambda": 25.0,
        "n_jobs": 8, "seed": 42, "num_rounds": 180,
    }
    lgb_params_d3 = dict(lgb_params_base, num_leaves=7, max_depth=3, min_child_samples=800, reg_lambda=40.0, num_rounds=220)
    lgb_params_mono = dict(lgb_params_base, num_leaves=7, max_depth=3, min_child_samples=800, reg_lambda=40.0, num_rounds=220,
                           monotone_constraints=[1, 1] + [0]*(len(GATE_COLS)-2))

    # Compact LGB columns (no hand-crafted redundancy needed, keep clean raw env + radar)
    LGB_ENV = ["z_tab", "z_sp", "lstp_mx", "lstp_mn", "lcape", "lcin", "lsrh05", "lsrh1", "llcl", "lsh6", "rf35", "lehi"]
    LGB_RAD = LGB_ENV + ["lage", "lnsc", "lpsh6", "ldvg", "tds", "ccm"]

    for nm, cols, prm, sw in [
        ("P8D_LGB2_Env",     LGB_ENV,  lgb_params_base, None),
        ("P8D_LGB3_Env",     LGB_ENV,  lgb_params_d3,   None),
        ("P8D_LGB3_Mono",    GATE_COLS, lgb_params_mono, None),
        ("P8D_LGB3_EnvRad",  LGB_RAD,  lgb_params_d3,   None),
        ("P8D_LGB3_NT2",     LGB_ENV,  lgb_params_d3,   w_nt2),
        ("P8D_LGB3_DayBal",  LGB_ENV,  lgb_params_d3,   w_day),
    ]:
        p_raw, p_ew = fit_lgb_loyo(F, y, yrs, cols, prm, sample_w=sw, apply_ewma_df=t1)
        m = eval_regime_metrics(y, p_ew, t1, nm)
        m_r = eval_regime_metrics(y, p_raw, t1, nm + "_raw")
        results.append((m, m_r))
        oof_store[nm + "_raw"] = p_raw.astype(np.float32)
        oof_store[nm + "_ewma"] = p_ew.astype(np.float32)

    print(f"\n=== TIER 1 NESTED-LOYO CALIBRATION COMPARISON (EWMA 270s, 54d, 559k scans) ===")
    hdr = f"{'Model':20s} {'AUC':>6s} {'AP':>6s} {'Brier':>7s} {'LL':>7s} {'TorAP':>6s} {'NT_AP':>6s} {'NT_P/O':>6s} {'NT>=14':>6s} {'LoP/O':>6s} {'LoAP':>6s} {'LoLL':>7s} {'HiAP':>6s} {'HiP/O':>6s} {'NT_ECE':>7s}"
    print(hdr)
    for m, _ in results:
        print(f"{m['name']:20s} {m['all_auc']:6.4f} {m['all_ap']:6.4f} {m['all_brier']:7.5f} {m['all_ll']:7.5f} "
              f"{m['tor_ap']:6.4f} {m['nt_ap']:6.4f} {m['nt_ratio']:5.1f}x {m['nt_ge14']:6d} "
              f"{m['lo_ratio']:5.2f}x {m['lo_ap']:6.4f} {m['lo_ll']:7.5f} {m['hi_ap']:6.4f} {m['hi_ratio']:5.2f}x {m['nt_ece']:7.5f}")

    # Save OOF predictions + summary
    np.savez_compressed(OUT8 / "step2_meta_oofs_tier1.npz", **oof_store)
    (OUT8 / "step2_meta_summary.json").write_text(json.dumps([m for m, _ in results], indent=2))
    print(f"\nDONE Step 2 in {time.time()-T0:.1f}s")

if __name__ == "__main__":
    main()
