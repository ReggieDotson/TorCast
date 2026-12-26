"""TorCast v2 Phase 8 — Step 2C: Episode-Level Strictly Tier-1 Nested-LOYO Comparison.
ZERO access to Tier 2 or Tier 3.
Evaluates clean low-DOF causal calibration upgrades + burden-aware / regime-adaptive
hysteresis policies inside Tier 1 (2017-2023, 54d: 41 outbreak vs 13 marginal/non-tor).
"""
import json, sys, time, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.special import logit, expit
from shapely.geometry import Point, LineString
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss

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
    """Strictly backward-looking 60-min radar-window context (ZERO future leakage!)."""
    ord_df = df[["window_id", "ts_utc_s", "h_stp_max", p_tab_col]].sort_values(["window_id", "ts_utc_s"]).reset_index()
    idx_orig = ord_df["index"].to_numpy()
    ts = ord_df["ts_utc_s"].to_numpy(np.float64)
    stp = np.nan_to_num(ord_df["h_stp_max"].to_numpy(np.float64), nan=0.0)
    pt = ord_df[p_tab_col].to_numpy(np.float64)
    ge14 = (pt >= 0.14).astype(np.float64)

    w_stp_mean = np.zeros(len(df))
    w_fr14 = np.zeros(len(df))
    w_pt_mean = np.zeros(len(df))
    # Prefix sums per window for O(n) exact calculation
    for _, g in ord_df.groupby("window_id", sort=False):
        gi = g.index.to_numpy()
        tt = ts[gi]
        cs_stp = np.concatenate([[0.0], np.cumsum(stp[gi])])
        cs_g14 = np.concatenate([[0.0], np.cumsum(ge14[gi])])
        cs_pt  = np.concatenate([[0.0], np.cumsum(pt[gi])])
        j = 0
        for k in range(len(gi)):
            while tt[k] - tt[j] > 3600.0:
                j += 1
            cnt = float(k - j + 1)
            w_stp_mean[gi[k]] = (cs_stp[k + 1] - cs_stp[j]) / cnt
            w_fr14[gi[k]]     = (cs_g14[k + 1] - cs_g14[j]) / cnt
            w_pt_mean[gi[k]]  = (cs_pt[k + 1]  - cs_pt[j])  / cnt
    out_stp = np.zeros(len(df)); out_fr = np.zeros(len(df)); out_pt = np.zeros(len(df))
    out_stp[idx_orig] = w_stp_mean
    out_fr[idx_orig]  = w_fr14
    out_pt[idx_orig]  = w_pt_mean
    return out_stp, out_fr, out_pt

def summarize_split(ev, tor, spc_cnt, all_days, name):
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
    """Strictly causal 2-regime hysteresis state machine.
    env_gate == True  -> 'active/supportive' regime -> uses cfg_hi (te, tc, ti, kq)
    env_gate == False -> 'marginal/quiet'    regime -> uses cfg_lo (te, tc, ti, kq)
    """
    te_h, tc_h, ti_h, kq_h = cfg_hi
    te_l, tc_l, ti_l, kq_l = cfg_lo
    t_min = min(te_h, tc_h, te_l, tc_l)
    cand = probs >= t_min
    if not cand.any():
        return np.zeros(len(df), dtype=bool)
    c_idx = np.where(cand)[0]
    tids = df[tid_col].to_numpy()[c_idx]
    tss = df["ts_utc_s"].to_numpy(np.float64)[c_idx]
    ps = probs[c_idx]
    gs = env_gate[c_idx]
    ord_i = np.lexsort((tss, tids))
    fire = np.zeros(len(df), dtype=bool)
    prev_tid = None; last_fire_ts = -1e18; last_entry_ts = -1e18; entry_streak = 0
    for j in ord_i:
        tid = tids[j]; ts = tss[j]; p = ps[j]; hi = bool(gs[j])
        if hi:
            te, tc, ti, kq = te_h, tc_h, ti_h, kq_h
        else:
            te, tc, ti, kq = te_l, tc_l, ti_l, kq_l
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
    y = t1["y_any30"].to_numpy(int)
    yrs = t1["yr"].to_numpy(int)
    all_days = sorted(t1["day"].unique())

    spc = p7d.prep_tor(pd.read_parquet(CACHE7B / "spc_tier1_2017_2023.parquet"))
    spc_cnt = spc.groupby("day_utc").size().to_dict()
    tor = ev7.load_covered_tornadoes(spc, hcov)
    nws_raw = gpd.read_parquet(CACHE7B / "nws_tor_polygons_2017_2023.parquet")
    for c in ["ts_issue", "ts_expire", "ts_init_issue", "ts_init_expire"]:
        nws_raw[c] = pd.to_datetime(nws_raw[c], utc=True)
    ev_nws_i, ev_nws_u = p7d.eval_nws_compatible(nws_raw, spc, tor, hcov)

    print("=== NWS BASELINES ON TIER 1 (OUTB 41d vs MARG 13d) ===")
    for nm, ev in [("NWS_Initial", ev_nws_i), ("NWS_Union", ev_nws_u)]:
        sp = summarize_split(ev, tor, spc_cnt, all_days, nm)
        print(f"  {nm:16s} | ALL: eps={sp['ALL']['n_ep']:3d} POD={sp['ALL']['pod']:.3f} FAR={sp['ALL']['far']:.3f} CSI_r={sp['ALL']['csi_r']:.4f} CSI_c={sp['ALL']['csi_c']:.4f} kh={sp['ALL']['km2_hr']:9,.0f}"
              f" | OUTB: FAR={sp['OUTB']['far']:.3f} CSI_r={sp['OUTB']['csi_r']:.4f} | MARG: eps={sp['MARG']['n_ep']:2d} TP={sp['MARG']['tp']} FP={sp['MARG']['fp']} FAR={sp['MARG']['far']:.3f} kh={sp['MARG']['km2_hr']:7,.0f}")

    # Strictly causal past-1h domain context
    w_stp_p, w_fr14_p, w_pt_p = compute_causal_past1h_context(t1, "p_tab_raw")
    t1["w_stp_p"] = w_stp_p
    t1["w_fr14_p"] = w_fr14_p
    t1["w_pt_p"] = w_pt_p

    # Helper: fit low-DOF LR strictly in LOYO
    z_tab = t1["z_tab"].to_numpy(np.float64)
    z_sp = t1["z_sp"].to_numpy(np.float64)
    l_wstp = np.log1p(np.clip(w_stp_p, 0, 20))
    l_wfr = np.log1p(np.clip(100.0 * w_fr14_p, 0, 100))

    # Build 2-stage HRRR-only env prior for CNN (strictly LOYO)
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

    def loyo_lr(X, C=1.0, std=False):
        oof = np.zeros(len(y))
        for vy in YEARS:
            tr = yrs != vy; va = yrs == vy
            Xtr, Xva = X[tr], X[va]
            if std:
                sc = StandardScaler(); Xtr = sc.fit_transform(Xtr); Xva = sc.transform(Xva)
            lr = LogisticRegression(C=C, max_iter=500).fit(Xtr, y[tr])
            oof[va] = lr.predict_proba(Xva)[:, 1]
        return ev7.apply_causal_ewma(t1, oof, halflife_s=270.0)

    # Candidate probability streams (all 100% strictly LOYO!)
    p_p7d = loyo_lr(np.column_stack([z_tab, z_sp]), C=1.0)
    p_cap10 = loyo_lr(np.column_stack([z_tab, np.minimum(z_sp, z_tab + 1.0)]), C=1.0)
    p_win_fr = loyo_lr(np.column_stack([z_tab, z_sp, l_wfr]), C=0.5)
    p_win_2 = loyo_lr(np.column_stack([z_tab, z_sp, l_wfr, l_wstp]), C=0.5)
    # 2-stage Bayes: CNN calibrated with HRRR environment first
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
    p_cap_win = loyo_lr(np.column_stack([z_tab, np.minimum(z_sp, z_tab + 1.0), l_wfr]), C=0.5)

    # Also test a simple compact causal "low-weight CNN" blend (fixed Tab-heavy = [0.80, 0.20] via logistic? test z_tab + 0.5*z_sp_env)
    # Wait: test ALL on the EXACT same standard nested LOYO threshold grid AND burden-matched grid!
    THR_STD = [
        (0.12, 0.10, 0.32, 2), (0.14, 0.11, 0.36, 2), (0.15, 0.12, 0.38, 2),
        (0.17, 0.14, 0.41, 2), (0.19, 0.15, 0.44, 2), (0.21, 0.17, 0.47, 2),
        (0.24, 0.19, 0.50, 2), (0.27, 0.21, 0.54, 2),
    ]
    # Tight-tail / stronger-quorum grid to test burden (km2-hr) & marginal FAR suppression
    THR_TIGHT = [
        (0.14, 0.13, 0.36, 2), (0.15, 0.14, 0.38, 2), (0.17, 0.16, 0.41, 2),
        (0.14, 0.12, 0.36, 3), (0.15, 0.13, 0.38, 3), (0.17, 0.15, 0.41, 3),
        (0.16, 0.14, 0.36, 3), (0.18, 0.16, 0.38, 3), (0.19, 0.17, 0.44, 2),
        (0.14, 0.14, 0.36, 2), (0.16, 0.15, 0.38, 2),
    ]
    # Check 1-shot fixed grid comparison first (all strictly nested LOYO selection!)
    nws_i_kh_day = ev_nws_i["km2_hr"] / len(all_days)
    print(f"NWS Initial Tier 1 km2-hr/day = {nws_i_kh_day:,.0f} (total {ev_nws_i['km2_hr']:,.0f})")

    def eval_stream_nested(name, probs, grid, obj="csi", max_kh_day=None):
        inner = {}; fires = {}; km_yr = {}; nd_yr = {str(yy): int(t1.loc[yrs==yy, "day"].nunique()) for yy in YEARS}
        for cfg in grid:
            fm = apply_causal_antiblip_mask(t1, probs, "fused_track_id", *cfg)
            fires[cfg] = fm
            ev = evaluate_causal_p7(t1, fm, tor, spc, hcov, cone_mode="fixed", compute_km2hr=True)
            inner[cfg] = ev["yr_stats"]
            km_yr[cfg] = {str(yy): float(sum(v for d, v in ev["km_by_day"].items() if d.startswith(str(yy)))) for yy in YEARS}
        chosen = {}; outer = np.zeros(len(t1), bool)
        for oy in YEARS:
            o_yrs = [yy for yy in YEARS if yy != oy]
            best, bsc = None, -1e9
            for cfg in grid:
                if max_kh_day is not None:
                    tk = sum(km_yr[cfg][str(yy)] for yy in o_yrs)
                    td = sum(nd_yr[str(yy)] for yy in o_yrs)
                    if (tk / max(td, 1)) > max_kh_day:
                        continue
                sv = [inner[cfg][str(yy)]["csi"] for yy in o_yrs if str(yy) in inner[cfg]]
                sc = 0.65 * float(np.mean(sv)) + 0.35 * float(np.min(sv))
                if sc > bsc:
                    bsc, best = sc, cfg
            if best is None:
                best = min(grid, key=lambda c: sum(km_yr[c][str(yy)] for yy in o_yrs))
            chosen[str(oy)] = list(best)
            m = yrs == oy
            outer[m] = fires[best][m]
        ev = evaluate_causal_p7(t1, outer, tor, spc, hcov, cone_mode="fixed", compute_km2hr=True)
        ev = p7d.normalize_torcast_ev(ev)
        sp = summarize_split(ev, tor, spc_cnt, all_days, name)
        print(f"  {name:24s} | ALL: eps={sp['ALL']['n_ep']:3d} POD={sp['ALL']['pod']:.3f} EF2={sp['ALL']['ef2']:.3f} FAR={sp['ALL']['far']:.3f} CSI_r={sp['ALL']['csi_r']:.4f} CSI_c={sp['ALL']['csi_c']:.4f} kh={sp['ALL']['km2_hr']:9,.0f}"
              f" | OUTB: CSI_r={sp['OUTB']['csi_r']:.4f} FAR={sp['OUTB']['far']:.3f}"
              f" | MARG: eps={sp['MARG']['n_ep']:2d} FP={sp['MARG']['fp']:2d} FAR={sp['MARG']['far']:.3f} | med={np.median(list(chosen.values()), axis=0).tolist()}")
        return sp, chosen

    print("\n=== TIER 1 NESTED-LOYO: STANDARD GRID (k=2, Uncon) ===")
    all_res = {}
    for nm, pr in [
        ("P7D_Base",       p_p7d),
        ("Tab_Only",       p_tab),
        ("P8_CapSp10",     p_cap10),
        ("P8_WinFr14",     p_win_fr),
        ("P8_Win2",        p_win_2),
        ("P8_2Stg_SpEnv",  p_2stg),
        ("P8_2Stg+WinFr",  p_2stg_win),
        ("P8_Cap10+WinFr", p_cap_win),
    ]:
        all_res[nm + "_std"] = eval_stream_nested(nm + "_std", pr, THR_STD)

    print("\n=== TIER 1 NESTED-LOYO: TIGHT-TAIL / k=3 GRID ===")
    for nm, pr in [
        ("P7D_Base",       p_p7d),
        ("P8_WinFr14",     p_win_fr),
        ("P8_2Stg_SpEnv",  p_2stg),
        ("P8_2Stg+WinFr",  p_2stg_win),
    ]:
        all_res[nm + "_tight"] = eval_stream_nested(nm + "_tight", pr, THR_TIGHT)

    # Now test 2-REGIME CAUSAL HYSTERESIS strictly on Tier 1 LOYO!
    # Gate: 'active/supportive' vs 'marginal/quiet' using ONLY strictly causal inputs!
    print("\n=== TIER 1: 2-REGIME CAUSAL ENVIRONMENT-SCALED HYSTERESIS (LOYO FIXED COMPARE) ===")
    gates = {
        "wfr>=0.02":        (w_fr14_p >= 0.02),
        "wfr>=0.03":        (w_fr14_p >= 0.03),
        "wfr>=0.02|stp>=1.5": ((w_fr14_p >= 0.02) | (np.nan_to_num(t1["h_stp_max"].to_numpy(), nan=0.0) >= 1.5)),
        "wstp>=1.2":        (w_stp_p >= 1.2),
        "wstp>=1.0":        (w_stp_p >= 1.0),
        "stp>=1.0|wfr>=.03": ((np.nan_to_num(t1["h_stp_max"].to_numpy(), nan=0.0) >= 1.0) | (w_fr14_p >= 0.03)),
    }
    base_hi = (0.14, 0.11, 0.36, 2)
    # Test gentle & firmer marginal gates on P7D_Base and P8_WinFr14
    for pnm, pr in [("P7D", p_p7d), ("WinFr", p_win_fr)]:
        for gnm, gm in gates.items():
            for cfg_lo in [(0.18, 0.15, 0.40, 2), (0.20, 0.17, 0.42, 2), (0.18, 0.15, 0.40, 3), (0.22, 0.19, 0.45, 3)]:
                fm = apply_regime_hyst(t1, pr, gm, cfg_lo, base_hi)
                ev = p7d.normalize_torcast_ev(evaluate_causal_p7(t1, fm, tor, spc, hcov, cone_mode="fixed", compute_km2hr=True))
                sp = summarize_split(ev, tor, spc_cnt, all_days, f"{pnm}_{gnm}_{cfg_lo}")
                print(f"  {pnm:5s} {gnm:19s} lo={str(cfg_lo):22s} | ALL: eps={sp['ALL']['n_ep']:3d} POD={sp['ALL']['pod']:.3f} EF2={sp['ALL']['ef2']:.3f} FAR={sp['ALL']['far']:.3f} CSI_r={sp['ALL']['csi_r']:.4f} CSI_c={sp['ALL']['csi_c']:.4f} kh={sp['ALL']['km2_hr']:9,.0f}"
                      f" | OUTB: CSI_r={sp['OUTB']['csi_r']:.4f} | MARG: eps={sp['MARG']['n_ep']:2d} FP={sp['MARG']['fp']:2d} FAR={sp['MARG']['far']:.3f} kh={sp['MARG']['km2_hr']:6,.0f}")

    print(f"\nDONE Step 2C in {time.time()-T0:.1f}s")

if __name__ == "__main__":
    main()
