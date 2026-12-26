"""TorCast v2 Phase 8 — Step 1: Forensic Error Diagnosis.
Read-only diagnosis of marginal-day vs outbreak-day calibration and false alarms.
Tier 1 (2017-2023) is our ONLY fitting cohort; Tier 2 & Tier 3 are strictly inspected
diagnostically to understand regime differences (NO training or tuning on Tier 2/3).
"""
import json, sys, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.special import logit, expit
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

BASE7B = Path("/workspace/tornado-research/torcast_v2_phase7b")
CACHE7B = BASE7B / "cache"
BASE7D = Path("/workspace/tornado-research/torcast_v2_phase7d")
BASE7E = Path("/workspace/tornado-research/torcast_v2_phase7e")
CACHE7E = BASE7E / "cache"
OUT8 = Path("/workspace/tornado-research/torcast_v2_phase8")
sys.path.insert(0, str(BASE7B))
sys.path.insert(0, "/workspace/tornado-research/torcast_v2_phase7")
import eval_verify_v7b as ev7
from phase7c_hazard import apply_causal_antiblip_mask, evaluate_causal_p7

def load_all():
    t1 = pd.read_parquet(CACHE7B / "tracked_tier1_v7b.parquet")
    f1 = np.load(BASE7D / "oof_fusion_tier1_v7d.npz", allow_pickle=True)
    s1 = np.load(BASE7D / "oof_spatial_tier1_v7d.npz", allow_pickle=True)
    b1 = np.load(CACHE7B / "oof_preds_tier1_v7b.npz", allow_pickle=True)
    t1["p_fus_raw"] = f1["p_fus_raw"]
    t1["p_fus_ewma"] = f1["p_fus_ewma"]
    t1["p_sp_ewma"] = f1["p_sp_ewma"]
    t1["z_sp"] = s1["logit_sp"]
    t1["p_sp_raw"] = s1["p_sp"]
    t1["p_tab_raw"] = b1["p_p6"]
    t1["p_tab_c0"] = b1["p_c0"]
    t1["z_tab"] = logit(np.clip(b1["p_p6"].astype(np.float64), 1e-4, 1 - 1e-4))
    t1["fused_track_id"] = t1["track_id"].astype(str)
    t1["day"] = t1["day"].astype(str)
    t1["yr"] = t1["day"].str[:4].astype(int)

    t2 = pd.read_parquet(CACHE7E / "tracked_tier2_v7e.parquet")
    p2 = np.load(CACHE7E / "preds_tier2_v7e.npz", allow_pickle=True)
    for k in ["p_tab_raw", "p_tab_ewma", "z_sp", "p_sp_raw", "p_fus_raw", "p_fus_ewma"]:
        t2[k] = p2[k]
    t2["z_tab"] = logit(np.clip(p2["p_tab_raw"].astype(np.float64), 1e-4, 1 - 1e-4))
    t2["fused_track_id"] = t2["track_id"].astype(str)
    t2["day"] = t2["day"].astype(str)
    t2["yr"] = t2["day"].str[:4].astype(int)

    t3 = pd.read_parquet(CACHE7E / "tracked_tier3_v7e.parquet")
    p3 = np.load(CACHE7E / "preds_tier3_v7e.npz", allow_pickle=True)
    for k in ["p_tab_raw", "p_tab_ewma", "z_sp", "p_sp_raw", "p_fus_raw", "p_fus_ewma"]:
        t3[k] = p3[k]
    t3["z_tab"] = logit(np.clip(p3["p_tab_raw"].astype(np.float64), 1e-4, 1 - 1e-4))
    t3["fused_track_id"] = t3["track_id"].astype(str)
    t3["day"] = t3["day"].astype(str)
    t3["yr"] = t3["day"].str[:4].astype(int)
    return t1, t2, t3

def summarize_cohort_env(df, name):
    y = df["y_any30"].to_numpy(int)
    pf = df["p_fus_ewma"].to_numpy(float)
    pfr = df["p_fus_raw"].to_numpy(float)
    pt = df["p_tab_raw"].to_numpy(float)
    ps = df["p_sp_raw"].to_numpy(float)
    print(f"\n=== COHORT: {name} (n={len(df):,}, days={df['day'].nunique()}, pos={y.sum():,}, base={100*y.mean():.3f}%) ===")
    print(f"  Mean pred: fus_raw={100*pfr.mean():.3f}% fus_ewma={100*pf.mean():.3f}% tab_raw={100*pt.mean():.3f}% sp_raw={100*ps.mean():.3f}% | ratio fus_ewma/base={pf.mean()/max(y.mean(),1e-6):.2f}x")
    if y.sum() > 0 and y.sum() < len(y):
        print(f"  ROC-AUC: fus_raw={roc_auc_score(y,pfr):.4f} fus_ewma={roc_auc_score(y,pf):.4f} tab_raw={roc_auc_score(y,pt):.4f} sp_raw={roc_auc_score(y,ps):.4f}")
        print(f"  PR-AUC : fus_raw={average_precision_score(y,pfr):.4f} fus_ewma={average_precision_score(y,pf):.4f} tab_raw={average_precision_score(y,pt):.4f} sp_raw={average_precision_score(y,ps):.4f}")
        print(f"  Brier  : fus_raw={brier_score_loss(y,pfr):.5f} fus_ewma={brier_score_loss(y,pf):.5f} tab_raw={brier_score_loss(y,pt):.5f} sp_raw={brier_score_loss(y,ps):.5f}")
    print(f"  Frac >= 0.14 (fus_ewma): {100*(pf>=0.14).mean():.2f}% | >= 0.25: {100*(pf>=0.25).mean():.2f}% | >= 0.36: {100*(pf>=0.36).mean():.2f}%")
    env_cols = ["h_stp_mean","h_stp_max","h_mlcape_mean","h_mlcin_mean","h_srh1_mean","s5_srh05_mean","h_sh6_mean","h_lcl_mean","h_ehi1_max","h_refc_frac35","age_min","n_scans","dv_g2g","az_sh_max","dist_km"]
    print(f"  {'Feature':16s} {'p25':>8s} {'med':>8s} {'p75':>8s} {'mean':>8s}")
    for c in env_cols:
        v = df[c].to_numpy(float)
        v = v[np.isfinite(v)]
        if len(v):
            print(f"  {c:16s} {np.percentile(v,25):8.2f} {np.median(v):8.2f} {np.percentile(v,75):8.2f} {v.mean():8.2f}")

def calib_by_bin(df, col, bins, name, pcol="p_fus_raw"):
    print(f"\n--- Calibration in {name} by {col} ({pcol}) ---")
    v = df[col].to_numpy(float)
    y = df["y_any30"].to_numpy(float)
    p = df[pcol].to_numpy(float)
    pt = df["p_tab_raw"].to_numpy(float)
    ps = df["p_sp_raw"].to_numpy(float)
    print(f"  {'Bin':20s} {'N':>8s} {'Pos':>6s} {'Obs%':>7s} {'Fus%':>7s} {'Tab%':>7s} {'Sp%':>7s} {'Fus/Obs':>8s} {'AUC':>6s} {'AP':>6s}")
    for a, b in zip(bins[:-1], bins[1:]):
        m = np.isfinite(v) & (v >= a) & (v < b)
        if m.sum() == 0: continue
        obs = y[m].mean(); fp = p[m].mean(); tp = pt[m].mean(); sp = ps[m].mean()
        ratio = fp / obs if obs > 0 else np.inf
        auc = roc_auc_score(y[m], p[m]) if 0 < y[m].sum() < m.sum() else np.nan
        ap = average_precision_score(y[m], p[m]) if 0 < y[m].sum() < m.sum() else np.nan
        print(f"  [{a:6.1f},{b:7.1f})   {m.sum():8d} {int(y[m].sum()):6d} {100*obs:6.3f}% {100*fp:6.3f}% {100*tp:6.3f}% {100*sp:6.3f}% {ratio:7.2f}x {auc:6.3f} {ap:6.3f}")

def calib_by_prob_bin(df, name, pcol="p_fus_ewma"):
    bins = [0.0, 0.05, 0.10, 0.14, 0.20, 0.30, 0.40, 0.55, 0.70, 1.01]
    y = df["y_any30"].to_numpy(float)
    p = df[pcol].to_numpy(float)
    print(f"\n--- Reliability table: {name} ({pcol}) ---")
    print(f"  {'Prob bin':14s} {'N':>8s} {'Pos':>6s} {'MeanP%':>8s} {'Obs%':>8s} {'Ratio P/O':>10s}")
    for a, b in zip(bins[:-1], bins[1:]):
        m = (p >= a) & (p < b)
        if m.sum() == 0: continue
        mp = p[m].mean(); obs = y[m].mean()
        r = mp / obs if obs > 0 else np.inf
        print(f"  [{a:.2f},{b:.2f})    {m.sum():8d} {int(y[m].sum()):6d} {100*mp:7.2f}% {100*obs:7.2f}% {r:9.2f}x")

def day_level_table(df, spc_path, name):
    spc = pd.read_parquet(spc_path)
    spc["day_utc"] = pd.to_datetime(spc["ts_utc"], utc=True).dt.strftime("%Y-%m-%d")
    tc = spc.groupby("day_utc").size().to_dict()
    rows = []
    for d, g in df.groupby("day"):
        y = g["y_any30"].to_numpy(int)
        pf = g["p_fus_ewma"].to_numpy(float)
        rows.append({
            "day": d, "n": len(g), "pos": int(y.sum()), "base_pct": 100*y.mean(),
            "pred_pct": 100*pf.mean(), "n_ge14": int((pf>=0.14).sum()),
            "stp_max_p90": float(np.nanpercentile(g["h_stp_max"], 90)),
            "stp_mean_med": float(np.nanmedian(g["h_stp_mean"])),
            "srh05_med": float(np.nanmedian(g["s5_srh05_mean"])),
            "mlcape_med": float(np.nanmedian(g["h_mlcape_mean"])),
            "is_tor_day": int(g["is_tor_day"].max()) if "is_tor_day" in g.columns else int(tc.get(d,0)>0),
            "spc_tor_day": int(tc.get(d, 0)),
        })
    dd = pd.DataFrame(rows).sort_values("stp_max_p90")
    print(f"\n=== DAY-LEVEL SUMMARY: {name} ({len(dd)} days) ===")
    print(f"  is_tor_day==0: {(dd['pos']==0).sum()} zero-pos days | is_tor_day==1: {(dd['is_tor_day']==1).sum()}")
    print(f"  Quantiles of day pos rate (%): {np.round(np.percentile(dd['base_pct'], [0,10,25,50,75,90,100]), 3)}")
    print(f"  Quantiles of day stp_max_p90 : {np.round(np.percentile(dd['stp_max_p90'], [0,10,25,50,75,90,100]), 2)}")
    print(f"  Days with stp_max_p90 < 1.5  : {(dd['stp_max_p90']<1.5).sum()} | 1.5-3.0: {((dd['stp_max_p90']>=1.5)&(dd['stp_max_p90']<3.0)).sum()} | >=3.0: {(dd['stp_max_p90']>=3.0).sum()}")
    print(f"  Top-5 false-alarm-burden low-pos days (pos<=5):")
    lo = dd[dd["pos"] <= 5].sort_values("n_ge14", ascending=False).head(8)
    print(lo[["day","n","pos","base_pct","pred_pct","n_ge14","stp_mean_med","stp_max_p90","srh05_med","mlcape_med","is_tor_day"]].to_string(index=False))
    return dd

def compare_tp_vs_fp(df, name, thr=(0.14, 0.11, 0.36, 2)):
    fm = apply_causal_antiblip_mask(df, df["p_fus_ewma"].to_numpy(float), "fused_track_id", *thr)
    # Scan-level trigger analysis: TP scan (fires & y_any30==1) vs FP scan (fires & y_any30==0) vs FN scan (not fire & y_any30==1)
    y = df["y_any30"].to_numpy(int)
    tp = fm & (y == 1); fp = fm & (y == 0); fn = (~fm) & (y == 1)
    print(f"\n=== TRIGGERED SCAN PROFILE: {name} thr={thr} (TP={tp.sum():,}, FP={fp.sum():,}, FN={fn.sum():,}, fire={fm.sum():,}) ===")
    feats = ["p_fus_ewma","p_fus_raw","p_tab_raw","p_sp_raw","z_tab","z_sp",
             "h_stp_mean","h_stp_max","h_mlcape_mean","h_mlcin_mean","h_srh1_mean","s5_srh05_mean","s5_srh05_max",
             "h_sh6_mean","h_lcl_mean","h_ehi1_max","h_refc_frac35","h_refc_frac45",
             "age_min","n_scans","pers_dv18","pers_sh6","pers_sh10",
             "dv_g2g","v_rot_cyc","az_sh_max","az_sh_tight_max","mid_dv_max","ll_mid_ratio",
             "ref_max_4","ref_area50","zdr_p95_12","kdp_p95_12","cc_min_3","tds_score",
             "dist_km","beam_ht_km","motion_spd_ms"]
    print(f"  {'Feature':18s} {'TP_med':>8s} {'FP_med':>8s} {'FN_med':>8s} {'FP-TP':>8s} {'AUC_tp_fp':>10s}")
    for f in feats:
        v = df[f].to_numpy(float)
        vt = v[tp & np.isfinite(v)]; vf = v[fp & np.isfinite(v)]; vn = v[fn & np.isfinite(v)]
        if len(vt) < 5 or len(vf) < 5: continue
        mt, mf, mn = np.median(vt), np.median(vf), np.median(vn) if len(vn) else np.nan
        ytf = np.concatenate([np.ones(len(vt)), np.zeros(len(vf))])
        vtf = np.concatenate([vt, vf])
        auc = roc_auc_score(ytf, vtf)
        print(f"  {f:18s} {mt:8.3f} {mf:8.3f} {mn:8.3f} {mf-mt:+8.3f} {auc:10.3f}")

def main():
    t1, t2, t3 = load_all()

    summarize_cohort_env(t1, "Tier 1 ALL (2017-2023)")
    summarize_cohort_env(t1[t1["is_tor_day"]==1], "Tier 1 TOR-DAYS (40d)")
    summarize_cohort_env(t1[t1["is_tor_day"]==0], "Tier 1 NON-TOR HIGH-SHEAR DAYS (14d)")
    summarize_cohort_env(t2, "Tier 2 OOS (2024-2025, 15d)")
    summarize_cohort_env(t3, "Tier 3 DIAGNOSTIC (2025-2026, 43d)")

    dd1 = day_level_table(t1, CACHE7B / "spc_tier1_2017_2023.parquet", "Tier 1")
    dd2 = day_level_table(t2, CACHE7E / "spc_official_2024_2025.parquet", "Tier 2")
    dd3 = day_level_table(t3, CACHE7E / "spc_tier3_2025_2026.parquet", "Tier 3 (diag)")

    # Print Tier-1 days sorted by pos count to see exact outbreak vs marginal vs non-tor structure
    print("\n--- Tier 1 Day Distribution by Tornado Count ---")
    print("  pos==0:", (dd1["pos"]==0).sum(), "| 1<=pos<50:", ((dd1["pos"]>=1)&(dd1["pos"]<50)).sum(),
          "| 50<=pos<200:", ((dd1["pos"]>=50)&(dd1["pos"]<200)).sum(), "| pos>=200:", (dd1["pos"]>=200).sum())
    print("  spc_tor_day==0:", (dd1["spc_tor_day"]==0).sum(),
          "| 1..4:", ((dd1["spc_tor_day"]>=1)&(dd1["spc_tor_day"]<=4)).sum(),
          "| 5..9:", ((dd1["spc_tor_day"]>=5)&(dd1["spc_tor_day"]<=9)).sum(),
          "| >=10:", (dd1["spc_tor_day"]>=10).sum())
    print("  Tier 1 Marginal (0<spc<=4 or pos==0) days:", dd1[(dd1["spc_tor_day"]<=4)]["day"].tolist())
    print("  Tier 1 ALL 54 days (day, tor, pos, stp_max_p90, stp_med, base%, pred%, n_ge14):")
    for r in dd1.sort_values("spc_tor_day").itertuples():
        print(f"    {r.day} isT={r.is_tor_day} spcT={r.spc_tor_day:2d} pos={r.pos:4d} n={r.n:5d} stpP90={r.stp_max_p90:5.2f} stpMed={r.stp_mean_med:4.2f} base={r.base_pct:5.2f}% pred={r.pred_pct:5.2f}% >=.14:{r.n_ge14:4d}")

    # Calibration by environmental regime inside Tier 1 and diagnostic Tier 3
    for col, bins in [
        ("h_stp_mean", [-1, 0.25, 0.75, 1.5, 3.0, 5.0, 100.0]),
        ("h_stp_max",  [-1, 0.5, 1.5, 3.0, 5.0, 8.0, 100.0]),
        ("s5_srh05_mean", [-100, 50, 100, 175, 250, 400, 2000]),
        ("h_mlcape_mean", [-10, 250, 500, 1000, 1500, 2500, 10000]),
        ("h_lcl_mean", [0, 500, 750, 1000, 1300, 1700, 10000]),
        ("h_sh6_mean", [0, 15, 20, 25, 30, 35, 100]),
        ("h_refc_frac35", [0, 0.05, 0.12, 0.22, 0.35, 1.01]),
        ("age_min", [0, 5, 15, 30, 60, 1000]),
        ("n_scans", [1, 2, 4, 8, 16, 1000]),
        ("dist_km", [0, 50, 100, 150, 200, 300]),
    ]:
        calib_by_bin(t1, col, bins, "Tier 1", "p_fus_ewma")
        calib_by_bin(t3, col, bins, "Tier 3 (diag)", "p_fus_ewma")

    calib_by_prob_bin(t1, "Tier 1 ALL", "p_fus_ewma")
    calib_by_prob_bin(t1[t1["is_tor_day"]==0], "Tier 1 NON-TOR (14d)", "p_fus_ewma")
    calib_by_prob_bin(t2, "Tier 2 OOS", "p_fus_ewma")
    calib_by_prob_bin(t3, "Tier 3 DIAGNOSTIC", "p_fus_ewma")

    compare_tp_vs_fp(t1, "Tier 1 ALL")
    compare_tp_vs_fp(t3, "Tier 3 DIAGNOSTIC")

    # Save day tables for plotting/downstream
    dd1.to_csv(OUT8 / "diag_tier1_days.csv", index=False)
    dd2.to_csv(OUT8 / "diag_tier2_days.csv", index=False)
    dd3.to_csv(OUT8 / "diag_tier3_days_diag.csv", index=False)

    # Save quick JSON summary of calibration diagnostics
    out = {
        "tier1_n": int(len(t1)), "tier1_pos": int(t1["y_any30"].sum()),
        "tier1_base_rate": round(float(t1["y_any30"].mean()), 5),
        "tier1_pred_fus_ewma": round(float(t1["p_fus_ewma"].mean()), 5),
        "tier2_base_rate": round(float(t2["y_any30"].mean()), 5),
        "tier2_pred_fus_ewma": round(float(t2["p_fus_ewma"].mean()), 5),
        "tier3_diag_base_rate": round(float(t3["y_any30"].mean()), 5),
        "tier3_diag_pred_fus_ewma": round(float(t3["p_fus_ewma"].mean()), 5),
    }
    (OUT8 / "step1_diag_summary.json").write_text(json.dumps(out, indent=2))
    print("\nDONE Step 1 Forensic Diagnosis.")

if __name__ == "__main__":
    main()
