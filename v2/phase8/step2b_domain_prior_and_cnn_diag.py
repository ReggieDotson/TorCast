"""TorCast v2 Phase 8 — Step 2B: Why EnvLin Hurt Tier-1 LOYO + Clean Bayesian Prior & CNN-Override Tests.
STRICTLY Tier 1 (2017-2023) Nested LOYO. ZERO Tier 2 or Tier 3 access.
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

BASE7B = Path("/workspace/tornado-research/torcast_v2_phase7b")
CACHE7B = BASE7B / "cache"
BASE7D = Path("/workspace/tornado-research/torcast_v2_phase7d")
OUT8 = Path("/workspace/tornado-research/torcast_v2_phase8")
sys.path.insert(0, str(BASE7B))
import eval_verify_v7b as ev7

YEARS = [2017, 2018, 2019, 2020, 2021, 2022, 2023]

t1 = pd.read_parquet(CACHE7B / "tracked_tier1_v7b.parquet")
s1 = np.load(BASE7D / "oof_spatial_tier1_v7d.npz", allow_pickle=True)
b1 = np.load(CACHE7B / "oof_preds_tier1_v7b.npz", allow_pickle=True)
t1["z_sp"] = s1["logit_sp"].astype(np.float64)
t1["p_sp_raw"] = s1["p_sp"].astype(np.float64)
t1["p_tab_raw"] = b1["p_p6"].astype(np.float64)
t1["z_tab"] = logit(np.clip(b1["p_p6"].astype(np.float64), 1e-4, 1.0 - 1e-4))
t1["day"] = t1["day"].astype(str)
t1["yr"] = t1["day"].str[:4].astype(int)
y = t1["y_any30"].to_numpy(int)
yrs = t1["yr"].to_numpy(int)

# Compute STRICTLY CAUSAL HRRR-only prior model inside LOYO (just to inspect its standalone skill!)
def get_col(df, c, fill=0.0):
    return np.nan_to_num(df[c].to_numpy(np.float64), nan=fill, posinf=fill, neginf=fill)

lstp_mx = np.log1p(np.clip(get_col(t1, "h_stp_max"), 0, 20))
lstp_mn = np.log1p(np.clip(get_col(t1, "h_stp_mean"), 0, 20))
lcape   = np.log1p(np.clip(get_col(t1, "h_mlcape_mean"), 0, 6000) / 500.0)
lcin    = np.log1p(np.clip(-get_col(t1, "h_mlcin_mean"), 0, 500) / 50.0)
lsrh05  = np.log1p(np.clip(get_col(t1, "s5_srh05_mean"), 0, 1000) / 100.0)
lsrh1   = np.log1p(np.clip(get_col(t1, "h_srh1_mean"), 0, 1200) / 150.0)
llcl    = np.clip(get_col(t1, "h_lcl_mean", 250.0), 0, 3500) / 500.0
lsh6    = np.clip(get_col(t1, "h_sh6_mean", 20.0), 0, 80) / 25.0
lehi    = np.log1p(np.clip(get_col(t1, "h_ehi1_max"), 0, 20))
rf35    = np.clip(get_col(t1, "h_refc_frac35"), 0, 1)
z_tab   = t1["z_tab"].to_numpy(np.float64)
z_sp    = t1["z_sp"].to_numpy(np.float64)

# 1. Check standalone HRRR-only prior (LOYO)
X_env = np.column_stack([lstp_mx, lstp_mn, lcape, lcin, lsrh05, lsrh1, llcl, lsh6, lehi, rf35])
oof_env = np.zeros(len(y))
for vy in YEARS:
    tr = yrs != vy; va = yrs == vy
    sc = StandardScaler()
    lr = LogisticRegression(C=0.1, max_iter=500).fit(sc.fit_transform(X_env[tr]), y[tr])
    oof_env[va] = lr.predict_proba(sc.transform(X_env[va]))[:, 1]
z_env = logit(np.clip(oof_env, 1e-4, 1 - 1e-4))
print(f"HRRR-only LOYO: AUC={roc_auc_score(y,oof_env):.4f} AP={average_precision_score(y,oof_env):.4f} LL={log_loss(y,oof_env):.5f} base={y.mean():.4f} pred={oof_env.mean():.4f}")
for lbl, m in [("TOR", t1["is_tor_day"]==1), ("NON-TOR", t1["is_tor_day"]==0), ("STP<.5", t1["h_stp_max"]<0.5), ("STP>=1.5", t1["h_stp_max"]>=1.5)]:
    m = m.to_numpy()
    print(f"  HRRR-only [{lbl:8s}]: obs={100*y[m].mean():.3f}% pred={100*oof_env[m].mean():.3f}% ratio={oof_env[m].mean()/max(y[m].mean(),1e-6):.2f}x")

# 2. Check causal storm-window base-rate & STP context (strictly backward 60 min per window_id!)
t1_ord = t1.sort_values(["window_id", "ts_utc_s"]).reset_index()
wid = t1_ord["window_id"].to_numpy()
ts  = t1_ord["ts_utc_s"].to_numpy(np.float64)
stpa = np.nan_to_num(t1_ord["h_stp_max"].to_numpy(np.float64), nan=0.0)
ptab_a = t1_ord["p_tab_raw"].to_numpy(np.float64)
# Group by 15-min bucket within each window for super-fast causal trailing 60-min stats
win_stp_past = np.zeros(len(t1))
win_cnt_past = np.zeros(len(t1))
win_pt_max_past = np.zeros(len(t1))
for w, g in t1_ord.groupby("window_id", sort=False):
    idx = g.index.to_numpy()
    tt = ts[idx]; ss = stpa[idx]; pp = ptab_a[idx]
    # rolling pointer over strictly past scans [t-3600, t]
    j = 0
    for k in range(len(idx)):
        while tt[k] - tt[j] > 3600.0:
            j += 1
        win_stp_past[idx[k]] = ss[j:k+1].mean()
        win_cnt_past[idx[k]] = float(k - j + 1)
        win_pt_max_past[idx[k]] = (pp[j:k+1] >= 0.14).mean()
orig_idx = t1_ord["index"].to_numpy()
w_stp_p = np.zeros(len(t1)); w_cnt_p = np.zeros(len(t1)); w_frac14_p = np.zeros(len(t1))
w_stp_p[orig_idx] = win_stp_past
w_cnt_p[orig_idx] = win_cnt_past
w_frac14_p[orig_idx] = win_pt_max_past
print(f"Causal past-1h window stats corr with y_any30: win_stp={np.corrcoef(w_stp_p,y)[0,1]:.4f}, win_frac14={np.corrcoef(w_frac14_p,y)[0,1]:.4f}, win_cnt={np.corrcoef(w_cnt_p,y)[0,1]:.4f}")

# 3. Clean LOYO comparison of:
#   - P7D_Base (z_tab, z_sp)
#   - Tab_Only (z_tab)
#   - Sp_Only (z_sp)
#   - Sp_Env_Bayes: fuse z_sp WITH HRRR-only prior first (so CNN gets environment!), then fuse with z_tab!
#   - Capped_Sp: z_tab + w_sp * min(z_sp, z_tab + delta)  (prevents environment-blind CNN from overriding low tab!)
#   - WinPrior: z_tab, z_sp, log1p(win_stp_past), log1p(win_frac14_past*100)
#   - Raw-unstd check for P8A_EnvLin (check if scaling caused weirdness or if STP truly drops AP!)
#   - Direct Bayesian base-rate shift per-day using causal past-1h HRRR prior
p_base = y.mean()
z_base = logit(p_base)
def eval_m(name, p_raw):
    p_ew = ev7.apply_causal_ewma(t1, p_raw, halflife_s=270.0)
    m_tor = (t1["is_tor_day"] == 1).to_numpy()
    m_nt  = (t1["is_tor_day"] == 0).to_numpy()
    m_lo  = (t1["h_stp_max"] < 0.5).to_numpy()
    m_hi  = (t1["h_stp_max"] >= 1.5).to_numpy()
    yr_aps = [round(average_precision_score(y[yrs==vy], p_ew[yrs==vy]), 4) for vy in YEARS]
    print(f"{name:22s} AUC={roc_auc_score(y,p_ew):.4f} AP={average_precision_score(y,p_ew):.4f} LL={log_loss(y,p_ew):.5f} "
          f"NT={p_ew[m_nt].mean()/y[m_nt].mean():4.1f}x({(p_ew[m_nt]>=.14).sum():3d}) "
          f"Lo={p_ew[m_lo].mean()/y[m_lo].mean():.2f}x({(p_ew[m_lo]>=.14).sum():4d}) "
          f"HiAP={average_precision_score(y[m_hi],p_ew[m_hi]):.4f} | yrs={yr_aps}")
    return p_ew

print("\n=== CLEAN COMPARISON (EWMA 270s, Tier 1 LOYO) ===")
def loyo_lr(X, C=1.0, std=False, sw=None):
    oof = np.zeros(len(y))
    cs = []
    for vy in YEARS:
        tr = yrs != vy; va = yrs == vy
        Xtr, Xva = X[tr], X[va]
        if std:
            sc = StandardScaler(); Xtr = sc.fit_transform(Xtr); Xva = sc.transform(Xva)
        lr = LogisticRegression(C=C, max_iter=500)
        lr.fit(Xtr, y[tr], sample_weight=(sw[tr] if sw is not None else None))
        oof[va] = lr.predict_proba(Xva)[:, 1]
        cs.append(lr.coef_[0])
    return oof, np.mean(cs, axis=0)

p_p7d, c_p7d = loyo_lr(np.column_stack([z_tab, z_sp]), C=1.0, std=False)
eval_m("P7D_Base(zT,zS)", p_p7d)
print("  coefs:", c_p7d)

p_tab_cal, _ = loyo_lr(z_tab[:, None], C=1.0, std=False)
eval_m("Tab_Only", p_tab_cal)

p_sp_cal, _ = loyo_lr(z_sp[:, None], C=1.0, std=False)
eval_m("Sp_Only", p_sp_cal)

# Two-stage Bayes: first calibrate CNN with HRRR-only prior (gives Sp its missing env context!)
oof_sp_env = np.zeros(len(y))
for vy in YEARS:
    tr = yrs != vy; va = yrs == vy
    Xtr = np.column_stack([z_sp[tr], X_env[tr]])
    Xva = np.column_stack([z_sp[va], X_env[va]])
    sc = StandardScaler()
    lr = LogisticRegression(C=0.2, max_iter=500).fit(sc.fit_transform(Xtr), y[tr])
    oof_sp_env[va] = lr.predict_proba(sc.transform(Xva)[:, :18] if False else sc.transform(Xva))[:, 1]
eval_m("Sp+Env_Only", oof_sp_env)
z_sp_env = logit(np.clip(oof_sp_env, 1e-4, 1 - 1e-4))

p_2stg, c_2stg = loyo_lr(np.column_stack([z_tab, z_sp_env]), C=1.0, std=False)
eval_m("2Stg(zT,zSpEnv)", p_2stg)
print("  2stg coefs:", c_2stg)

# Single-feature compact env priors added to P7D
for fn, fv in [
    ("P7D+lstp_mx",    lstp_mx),
    ("P7D+lstp_mn",    lstp_mn),
    ("P7D+lcape",      lcape),
    ("P7D+lcin",       lcin),
    ("P7D+lsrh05",     lsrh05),
    ("P7D+llcl",       llcl),
    ("P7D+lsh6",       lsh6),
    ("P7D+z_env",      z_env),
    ("P7D+win_stp_1h", np.log1p(w_stp_p)),
    ("P7D+win_fr14",   np.log1p(100.0 * w_frac14_p)),
]:
    pr, cc = loyo_lr(np.column_stack([z_tab, z_sp, fv]), C=0.5, std=False)
    eval_m(fn, pr)

# CNN override cap (prevents environment-blind CNN from pulling very low tab scores up!)
for delta in [0.5, 1.0, 1.5, 2.0]:
    z_sp_cap = np.minimum(z_sp, z_tab + delta)
    pr, cc = loyo_lr(np.column_stack([z_tab, z_sp_cap]), C=1.0, std=False)
    eval_m(f"CapSp(d={delta})", pr)

# Also test win_fr14 + win_stp + P7D
pr_wc, cc_wc = loyo_lr(np.column_stack([z_tab, z_sp, np.log1p(w_stp_p), np.log1p(100.0 * w_frac14_p)]), C=0.5, std=False)
eval_m("P7D+winSTP+fr14", pr_wc)
print("  win coefs:", cc_wc)

# Check probability-space blend: alpha * p_tab + (1-alpha) * p_sp  (note: linear prob blend heavily suppresses SP-only spikes vs logit blend? Actually opposite — check!)
# Geometric mean of probs = logit average; check Harmonic / Min-weighted / Power blend
for nm, zmix in [
    ("P7D+zT*zS_raw", None),
    ("Logit_SpEnv_min", None),
]:
    pass
pr_int, cc_int = loyo_lr(np.column_stack([z_tab, z_sp, (z_tab+3.0)*(z_sp+3.0)]), C=0.5, std=False)
eval_m("P7D+zT*zS", pr_int)

# Check exact Brier/AP of P7D_Base vs Tab_Only vs 2Stg vs P7D+win_fr14 vs CapSp
print("\n=== CHECK PER-YEAR TABULAR VS SPATIAL OVER-CONFIDENCE ON MARGINAL ===")
for fn, fv in [("P7D_Base", p_p7d), ("2Stg(zT,zSpEnv)", p_2stg), ("P7D+win_fr14", loyo_lr(np.column_stack([z_tab, z_sp, np.log1p(100.0*w_frac14_p)]), C=0.5)[0]), ("P7D+winSTP+fr14", pr_wc)]:
    # Compare ratio of mean pred in lowest-STP decile vs highest-STP decile
    p_ew = ev7.apply_causal_ewma(t1, fv, halflife_s=270.0)
    q10 = np.percentile(t1["h_stp_max"], 20); q90 = np.percentile(t1["h_stp_max"], 80)
    m1 = (t1["h_stp_max"] <= q10).to_numpy(); m9 = (t1["h_stp_max"] >= q90).to_numpy()
    print(f"  {fn:20s}: Q20_STP obs={100*y[m1].mean():.3f}% pred={100*p_ew[m1].mean():.3f}% ({p_ew[m1].mean()/max(y[m1].mean(),1e-6):.2f}x) | "
          f"Q80_STP obs={100*y[m9].mean():.3f}% pred={100*p_ew[m9].mean():.3f}% ({p_ew[m9].mean()/max(y[m9].mean(),1e-6):.2f}x)")

# Check z_tab bias across years!
print("\n=== CHECK YEARLY CALIBRATION OF p_tab_raw vs p_sp_raw IN TIER 1 ===")
for vy in YEARS:
    m = yrs == vy
    print(f"  {vy}: base={100*y[m].mean():.2f}% tab={100*t1['p_tab_raw'].to_numpy()[m].mean():.2f}% sp={100*t1['p_sp_raw'].to_numpy()[m].mean():.2f}% | "
          f"AP_tab={average_precision_score(y[m],t1['p_tab_raw'].to_numpy()[m]):.4f} AP_sp={average_precision_score(y[m],t1['p_sp_raw'].to_numpy()[m]):.4f}")
print("DONE Step 2B.")
