"""TorCast v2 Phase 8 — Step 2C (FAST, FLUSHED): Strictly Tier-1 Nested-LOYO Episode Comparison.
ZERO access to Tier 2 or Tier 3.
Compares clean low-DOF causal calibration upgrades & burden-aware / regime-adaptive hysteresis
policies inside Tier 1 (2017-2023, 54d: 41 outbreak vs 13 marginal/non-tor).
"""
import json, sys, time, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

BASE7B = Path("/workspace/tornado-research/torcast_v2_phase7b")
CACHE7B = BASE7B / "cache"
BASE7D = Path("/workspace/tornado-research/torcast_v2_phase7d")
OUT8 = Path("/workspace/tornado-research/torcast_v2_phase8")
sys.path.insert(0, str(BASE7B))
sys.path.insert(0, str(BASE7D))
sys.path.insert(0, "/workspace/tornado-research/torcast_v2_phase7")
import eval_verify_v7b as ev7
import phase7d_fusion_loyo as p7d
from phase7c_hazard import apply_causal_antiblip_mask, evaluate_causal_p7

YEARS = [2017, 2018, 2019, 2020, 2021, 2022, 2023]

def csi_r(pod, far):
    return float(1.0 / (1.0 / pod + 1.0 / (1.0 - far) - 1.0)) if (pod > 0 and far < 1) else 0.0

def csi_c(tp, fn, fp):
    d = tp + fn + fp
    return float(tp / d) if d > 0 else 0.0

def compute_causal_past1h_context(df, p_tab_col="p_tab_raw"):
    ord_df = df[["window_id", "ts_utc_s", "h_stp_max", p_tab_col]].sort_values(["window_id", "ts_utc_s"]).reset_index()
    idx_orig = ord_df["index"].to_numpy()
    ts = ord_df["ts_utc_s"].to_numpy(np.float64)
    stp = np.nan_to_num(ord_df["h_stp_max"].to_numpy(np.float64), nan=0.0)
    pt = ord_df[p_tab_col].to_numpy(np.float64)
    ge14 = (pt >= 0.14).astype(np.float64)
    w_stp_mean = np.zeros(len(df)); w_fr14 = np.zeros(len(df))
    for _, g in ord_df.groupby("window_id", sort=False):
        gi = g.index.to_numpy()
        tt = ts[gi]
        cs_stp = np.concatenate([[0.0], np.cumsum(stp[gi])])
        cs_g14 = np.concatenate([[0.0], np.cumsum(ge14[gi])])
        j = 0
        for k in range(len(gi)):
            while tt[k] - tt[j] > 3600.0:
                j += 1
            cnt = float(k - j + 1)
            w_stp_mean[gi[k]] = (cs_stp[k + 1] - cs_stp[j]) / cnt
            w_fr14[gi[k]]     = (cs_g14[k + 1] - cs_g14[j]) / cnt
    out_stp = np.zeros(len(df)); out_fr = np.zeros(len(df))
    out_stp[idx_orig] = w_stp_mean
    out_fr[idx_orig]  = w_fr14
    return out_stp, out_fr

def summarize_split(ev, tor, spc_cnt, all_days):
    m_days = set(d for d in all_days if spc_cnt.get(d, 0) <= 4)
    o_days = set(all_days) - m_days
    ep_days = np.array([e["day"] for e in ev["eps"]])
    ep_h = np.array([e["hit_pt"] for e in ev["eps"]], bool)
    t_days = tor["day_utc"].to_numpy()
    t_hit = ev["tor_hit_pt"]
    t_mag = tor["mag"].to_numpy()
    res = {}
    for lbl, dset in [("ALL", set(all_days)), ("OUTB", o_days), ("MARG", m_days)]:
        tm = np.array([d in dset for d in t_days], bool)
        em = np.array([d in dset for d in ep_days], bool)
        tp = int(t_hit[tm].sum()) if tm.any() else 0
        fn = int(tm.sum() - tp)
        fp = int((~ep_h[em]).sum()) if em.any() else 0
        pod = float(t_hit[tm].mean()) if tm.any() else 0.0
        far = float(1.0 - ep_h[em].mean()) if em.any() else 0.0
        ef2 = float(t_hit[tm & (t_mag >= 2)].mean()) if (tm & (t_mag >= 2)).any() else None
        kh = sum(v for d, v in ev["km_by_day"].items() if d in dset)
        res[lbl] = {
            "n_d": len(dset), "n_tor": int(tm.sum()), "n_ep": int(em.sum()),
            "tp": tp, "fp": fp, "pod": round(pod, 4), "ef2": round(ef2, 4) if ef2 is not None else None,
            "far": round(far, 4), "csi_r": round(csi_r(pod, far), 4), "csi_c": round(csi_c(tp, fn, fp), 4),
            "km2_hr": round(kh, 0),
        }
    return res

def apply_regime_hyst(df, probs, env_gate, cfg_lo, cfg_hi, tid_col="fused_track_id", max_hyst_gap_s=660.0):
    te_h, tc_h, ti_h, kq_h = cfg_hi
    te_l, tc_l, ti_l, kq_l = cfg_lo
    t_min = min(te_h, tc_h, te_l, tc_l)
    cand = probs >= t_min
    if not cand.any():
        return np.zeros(len(df), dtype=bool)
    c_idx = np.where(cand)[0]
    tids = df[tid_col].to_numpy()[c_idx]
    tss = df["ts_utc_s"].to_numpy(np.float64)[c_idx]
    ps = probs[c_idx]; gs = env_gate[c_idx]
    ord_i = np.lexsort((tss, tids))
    fire = np.zeros(len(df), dtype=bool)
    prev_tid = None; last_fire_ts = -1e18; last_entry_ts = -1e18; entry_streak = 0
    for j in ord_i:
        tid = tids[j]; ts = tss[j]; p = ps[j]
        te, tc, ti, kq = (te_h, tc_h, ti_h, kq_h) if bool(gs[j]) else (te_l, tc_l, ti_l, kq_l)
        if tid != prev_tid:
            prev_tid = tid; last_fire_ts = -1e18; last_entry_ts = -1e18; entry_streak = 0
        is_active = (ts - last_fire_ts) <= max_hyst_gap_s
        if p >= te:
            entry_streak = (entry_streak + 1) if (ts - last_entry_ts) <= max_hyst_gap_s else 1
            last_entry_ts = ts
        do_fire = False
        if p >= ti:
            do_fire = True
        elif is_active and p >= tc:
            do_fire = True
        elif p >= te and entry_streak >= kq:
            do_fire = True
        if do_fire:
            fire[c_idx[j]] = True
            last_fire_ts = ts
    return fire

def main():
    T0 = time.time()
    man = json.loads((BASE7B / "archive_manifest_v7b.json").read_text())
    radars = man["radars"]
    grid_gdf = gpd.read_file("/workspace/tornado-research/phase1/data/grid_cells.geojson").to_crs("EPSG:5070")
    dom = grid_gdf.geometry.union_all()
    hcov = ev7.build_domain_cov(man["tier1_windows"], radars, dom)

    t1 = p7d.prep_eval_df(pd.read_parquet(CACHE7B / "tracked_tier1_v7b.parquet"))
    s1 = np.load(BASE7D / "oof_spatial_tier1_v7d.npz", allow_pickle=True)
    b1 = np.load(CACHE7B / "oof_preds_tier1_v7b.npz", allow_pickle=True)
    t1["z_sp"] = s1["logit_sp"].astype(np.float64)
    t1["p_sp_raw"] = s1["p_sp"].astype(np.float64)
    t1["p_tab_raw"] = b1["p_p6"].astype(np.float64)
    t1["z_tab"] = logit(np.clip(b1["p_p6"].astype(np.float64), 1e-4, 1.0 - 1e-4))
    y = t1["y_any30"].to_numpy(int); yrs = t1["yr"].to_numpy(int)
    all_days = sorted(t1["day"].unique())

    spc = p7d.prep_tor(pd.read_parquet(CACHE7B / "spc_tier1_2017_2023.parquet"))
    spc_cnt = spc.groupby("day_utc").size().to_dict()
    tor = ev7.load_covered_tornadoes(spc, hcov)
    nws_raw = gpd.read_parquet(CACHE7B / "nws_tor_polygons_2017_2023.parquet")
    for c in ["ts_issue", "ts_expire", "ts_init_issue", "ts_init_expire"]:
        nws_raw[c] = pd.to_datetime(nws_raw[c], utc=True)
    ev_nws_i, ev_nws_u = p7d.eval_nws_compatible(nws_raw, spc, tor, hcov)

    print("=== NWS BASELINES ON TIER 1 (OUTB 41d vs MARG 13d) ===", flush=True)
    for nm, ev in [("NWS_Initial", ev_nws_i), ("NWS_Union", ev_nws_u)]:
        sp = summarize_split(ev, tor, spc_cnt, all_days)
        print(f"  {nm:20s} | ALL: eps={sp['ALL']['n_ep']:3d} POD={sp['ALL']['pod']:.3f} EF2={sp['ALL']['ef2']:.3f} FAR={sp['ALL']['far']:.3f} CSI_r={sp['ALL']['csi_r']:.4f} CSI_c={sp['ALL']['csi_c']:.4f} kh={sp['ALL']['km2_hr']:9,.0f}"
              f" | OUTB: CSI_r={sp['OUTB']['csi_r']:.4f} FAR={sp['OUTB']['far']:.3f} | MARG: eps={sp['MARG']['n_ep']:2d} FP={sp['MARG']['fp']:2d} FAR={sp['MARG']['far']:.3f} kh={sp['MARG']['km2_hr']:7,.0f}", flush=True)

    w_stp_p, w_fr14_p = compute_causal_past1h_context(t1, "p_tab_raw")
    z_tab = t1["z_tab"].to_numpy(np.float64); z_sp = t1["z_sp"].to_numpy(np.float64)
    l_wstp = np.log1p(np.clip(w_stp_p, 0, 20))
    l_wfr  = np.log1p(np.clip(100.0 * w_fr14_p, 0, 100))

    def gc(c, fill=0.0):
        return np.nan_to_num(t1[c].to_numpy(np.float64), nan=fill, posinf=fill, neginf=fill)
    X_env = np.column_stack([
        np.log1p(np.clip(gc("h_stp_max"), 0, 20)),
        np.log1p(np.clip(gc("h_stp_mean"), 0, 20)),
        np.log1p(np.clip(gc("h_mlcape_mean"), 0, 6000) / 500.0),
        np.log1p(np.clip(-gc("h_mlcin_mean"), 0, 500) / 50.0),
        np.log1p(np.clip(gc("s5_srh05_mean"), 0, 1000) / 100.0),
        np.log1p(np.clip(gc("h_srh1_mean"), 0, 1200) / 150.0),
        np.clip(gc("h_lcl_mean", 250.0), 0, 3500) / 500.0,
        np.clip(gc("h_sh6_mean", 20.0), 0, 80) / 25.0,
        np.log1p(np.clip(gc("h_ehi1_max"), 0, 20)),
        np.clip(gc("h_refc_frac35"), 0, 1),
    ])

    def loyo_lr(X, C=1.0):
        oof = np.zeros(len(y))
        for vy in YEARS:
            tr = yrs != vy; va = yrs == vy
            lr = LogisticRegression(C=C, max_iter=500).fit(X[tr], y[tr])
            oof[va] = lr.predict_proba(X[va])[:, 1]
        return ev7.apply_causal_ewma(t1, oof, halflife_s=270.0)

    p_p7d = loyo_lr(np.column_stack([z_tab, z_sp]), C=1.0)
    p_cap10 = loyo_lr(np.column_stack([z_tab, np.minimum(z_sp, z_tab + 1.0)]), C=1.0)
    p_win_fr = loyo_lr(np.column_stack([z_tab, z_sp, l_wfr]), C=0.5)
    p_win_2 = loyo_lr(np.column_stack([z_tab, z_sp, l_wfr, l_wstp]), C=0.5)
    oof_sp_env = np.zeros(len(y))
    for vy in YEARS:
        tr = yrs != vy; va = yrs == vy
        sc = StandardScaler()
        lr = LogisticRegression(C=0.2, max_iter=500).fit(sc.fit_transform(np.column_stack([z_sp[tr], X_env[tr]])), y[tr])
        oof_sp_env[va] = lr.predict_proba(sc.transform(np.column_stack([z_sp[va], X_env[va]])))[:, 1]
    z_sp_env = logit(np.clip(oof_sp_env, 1e-4, 1 - 1e-4))
    p_2stg = loyo_lr(np.column_stack([z_tab, z_sp_env]), C=1.0)
    p_2stg_win = loyo_lr(np.column_stack([z_tab, z_sp_env, l_wfr]), C=0.5)
    p_tab = ev7.apply_causal_ewma(t1, t1["p_tab_raw"].to_numpy(np.float64), halflife_s=270.0)

    def eval_one(nm, fm):
        ev = p7d.normalize_torcast_ev(evaluate_causal_p7(t1, fm, tor, spc, hcov, cone_mode="fixed", compute_km2hr=True))
        sp = summarize_split(ev, tor, spc_cnt, all_days)
        print(f"  {nm:30s} | ALL: eps={sp['ALL']['n_ep']:3d} POD={sp['ALL']['pod']:.3f} EF2={sp['ALL']['ef2']:.3f} FAR={sp['ALL']['far']:.3f} CSI_r={sp['ALL']['csi_r']:.4f} CSI_c={sp['ALL']['csi_c']:.4f} ld={ev['med_lead_pre_min']:4.1f} kh={sp['ALL']['km2_hr']:9,.0f}"
              f" | OUTB: CSI_r={sp['OUTB']['csi_r']:.4f} | MARG: eps={sp['MARG']['n_ep']:2d} FP={sp['MARG']['fp']:2d} FAR={sp['MARG']['far']:.3f} kh={sp['MARG']['km2_hr']:6,.0f}", flush=True)
        return sp

    print("\n=== A. SINGLE-CFG FIXED APPLES-TO-APPLES (0.14, 0.11, 0.36, 2) ===", flush=True)
    c0 = (0.14, 0.11, 0.36, 2)
    streams = [
        ("P7D_Base", p_p7d),
        ("Tab_Only", p_tab),
        ("P8_CapSp10", p_cap10),
        ("P8_WinFr14", p_win_fr),
        ("P8_Win2", p_win_2),
        ("P8_2Stg_SpEnv", p_2stg),
        ("P8_2Stg+WinFr", p_2stg_win),
    ]
    for nm, pr in streams:
        eval_one(nm + "_0.14", apply_causal_antiblip_mask(t1, pr, "fused_track_id", *c0))

    print("\n=== B. BURDEN / TAIL / QUORUM SWEEP ON P7D_Base & P8_WinFr14 & P8_2Stg_SpEnv ===", flush=True)
    t_cfgs = [
        (0.14, 0.13, 0.36, 2),
        (0.15, 0.13, 0.38, 2),
        (0.16, 0.14, 0.38, 2),
        (0.17, 0.15, 0.41, 2),
        (0.14, 0.12, 0.36, 3),
        (0.16, 0.14, 0.38, 3),
        (0.18, 0.16, 0.42, 2),
        (0.20, 0.17, 0.45, 2),
    ]
    for nm, pr in [("P7D", p_p7d), ("WinFr", p_win_fr), ("2Stg", p_2stg)]:
        for cfg in t_cfgs:
            eval_one(f"{nm}_{cfg}", apply_causal_antiblip_mask(t1, pr, "fused_track_id", *cfg))

    print("\n=== C. 2-REGIME CAUSAL HYSTERESIS (OUTBREAK=base, MARGINAL=stricter) ===", flush=True)
    stp_mx = np.nan_to_num(t1["h_stp_max"].to_numpy(np.float64), nan=0.0)
    gates = [
        ("wfr>=.02", w_fr14_p >= 0.02),
        ("wfr>=.03", w_fr14_p >= 0.03),
        ("wfr>=.02|stp>=1.5", (w_fr14_p >= 0.02) | (stp_mx >= 1.5)),
        ("wstp>=1.0", w_stp_p >= 1.0),
    ]
    for pnm, pr in [("P7D", p_p7d), ("WinFr", p_win_fr), ("2Stg", p_2stg)]:
        for gnm, gm in gates:
            for cfg_lo in [(0.20, 0.17, 0.42, 2), (0.18, 0.15, 0.40, 3), (0.24, 0.20, 0.48, 3)]:
                eval_one(f"{pnm}_{gnm}_lo{cfg_lo}", apply_regime_hyst(t1, pr, gm, cfg_lo, c0))

    print(f"\nDONE Step 2C-Fast in {time.time()-T0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
