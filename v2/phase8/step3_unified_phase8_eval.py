"""TorCast v2 Phase 8 — Step 3: Frozen Tier-1-Only Unified Apples-to-Apples Evaluation.

STRICT SCIENTIFIC INTEGRITY:
  - ALL model weights, causal priors, and thresholds are fit/selected STRICTLY on Tier 1 (2017-2023).
  - ZERO retraining and ZERO threshold tuning on Tier 2 (2024-2025) or Tier 3 (2025-2026).
  - Tier 3 (2025-2026) is explicitly labeled NOW-SEEN DIAGNOSTIC REFERENCE (unlocked in Phase 7E).
  - Unified audited causal evaluator + B=5000 paired day-block bootstrap across ALL cohorts.
"""
import hashlib, json, sys, time, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.special import logit, expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE7B = Path("/workspace/tornado-research/torcast_v2_phase7b")
CACHE7B = BASE7B / "cache"
BASE7D = Path("/workspace/tornado-research/torcast_v2_phase7d")
BASE7E = Path("/workspace/tornado-research/torcast_v2_phase7e")
CACHE7E = BASE7E / "cache"
OUT8 = Path("/workspace/tornado-research/torcast_v2_phase8")
sys.path.insert(0, str(BASE7B))
sys.path.insert(0, str(BASE7E))
sys.path.insert(0, "/workspace/tornado-research/torcast_v2_phase7")
import eval_verify_v7b as ev7
from phase7c_hazard import apply_causal_antiblip_mask, evaluate_causal_p7
import run_phase7e_eval as r7e

YEARS_T1 = [2017, 2018, 2019, 2020, 2021, 2022, 2023]
BT = chr(96)
FENCE = BT * 3

def csi_rate(pod, far):
    return float(1.0 / (1.0 / pod + 1.0 / (1.0 - far) - 1.0)) if (pod > 0 and far < 1) else 0.0

def csi_count(tp, fn, fp):
    d = tp + fn + fp
    return float(tp / d) if d > 0 else 0.0

def compute_causal_past1h_wfr(df, p_tab_col="p_tab_raw", thr=0.14, lookback_s=3600.0):
    """Strictly causal trailing-60-min fraction of active radar-window storm objects with p_tab >= thr."""
    ord_df = df[["window_id", "ts_utc_s", p_tab_col]].sort_values(["window_id", "ts_utc_s"]).reset_index()
    idx_orig = ord_df["index"].to_numpy()
    ts = ord_df["ts_utc_s"].to_numpy(np.float64)
    ge = (ord_df[p_tab_col].to_numpy(np.float64) >= thr).astype(np.float64)
    w_fr = np.zeros(len(df), dtype=np.float64)
    for _, g in ord_df.groupby("window_id", sort=False):
        gi = g.index.to_numpy()
        tt = ts[gi]
        cs = np.concatenate([[0.0], np.cumsum(ge[gi])])
        j = 0
        for k in range(len(gi)):
            while tt[k] - tt[j] > lookback_s:
                j += 1
            w_fr[gi[k]] = (cs[k + 1] - cs[j]) / float(k - j + 1)
    out = np.zeros(len(df), dtype=np.float64)
    out[idx_orig] = w_fr
    return out

def apply_regime_hyst(df, probs, active_mask, cfg_lo, cfg_hi, tid_col="fused_track_id", max_hyst_gap_s=660.0):
    """Strictly causal 2-regime hysteresis state machine."""
    te_h, tc_h, ti_h, kq_h = cfg_hi
    te_l, tc_l, ti_l, kq_l = cfg_lo
    t_min = min(te_h, tc_h, te_l, tc_l)
    cand = probs >= t_min
    if not cand.any():
        return np.zeros(len(df), dtype=bool)
    c_idx = np.where(cand)[0]
    tids = df[tid_col].to_numpy()[c_idx]
    tss = df["ts_utc_s"].to_numpy(np.float64)[c_idx]
    ps = probs[c_idx]; gs = active_mask[c_idx]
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

def prep_df(df):
    d = df.copy().reset_index(drop=True)
    d["fused_track_id"] = d["track_id"].astype(str)
    d["fused_spd_ms"] = d["motion_spd_ms"].astype(float)
    d["mr_n_radars"] = 1.0
    d["mr_max_kdp"] = d["kdp_p95_12"].astype(float)
    d["mr_max_mid_dv"] = d["mid_dv_max"].astype(float)
    d["sm_qlcs_lin"] = 0.0
    d["day"] = d["day"].astype(str)
    d["yr"] = d["day"].str[:4].astype(int)
    return d

def summarize_day_split(ev, tor, day_set):
    ep_h = np.array([e["hit_pt"] for e in ev["eps"] if e["day"] in day_set], bool)
    tm = tor["day_utc"].isin(day_set).to_numpy()
    th = ev["tor_hit_pt"][tm]
    mag = tor["mag"].to_numpy()[tm]
    tp = int(th.sum()); fn = int(tm.sum() - tp); fp = int((~ep_h).sum())
    pod = float(th.mean()) if tm.any() else 0.0
    ef2 = float(th[mag >= 2].mean()) if (mag >= 2).any() else None
    far = float(1.0 - ep_h.mean()) if len(ep_h) else 0.0
    kh = float(sum(v for d, v in ev["km_by_day"].items() if d in day_set))
    leads = ev["tor_lead_pre"][tm]
    leads = leads[np.isfinite(leads) & (leads > 0)]
    return {
        "n_days": len(day_set), "n_tor": int(tm.sum()), "n_ef2": int((mag >= 2).sum()),
        "n_episodes": int(len(ep_h)), "tp_pt": tp, "fp_pt": fp,
        "pod_pt": round(pod, 4), "ef2_pod": round(ef2, 4) if ef2 is not None else None,
        "far_pt": round(far, 4),
        "csi_rate_pt": round(csi_rate(pod, far), 4),
        "csi_count_pt": round(csi_count(tp, fn, fp), 4),
        "lead_min": round(float(np.median(leads)), 2) if len(leads) else 0.0,
        "km2_hr": round(kh, 0),
    }

def paired_boot_fast(days_all, tor_days, tor_mag, A, B_ev, B=5000, seed=42):
    rng = np.random.default_rng(seed)
    uniq = sorted(days_all)
    D = len(uniq)
    d2i = {d: i for i, d in enumerate(uniq)}

    def day_vecs(ev):
        nt = np.zeros(D); nh = np.zeros(D); ne = np.zeros(D); nv = np.zeros(D); kh = np.zeros(D)
        for ti, d in enumerate(tor_days):
            i = d2i.get(d)
            if i is None: continue
            nt[i] += 1; nh[i] += int(ev["tor_hit_pt"][ti])
        for e in ev["eps"]:
            i = d2i.get(e["day"])
            if i is None: continue
            ne[i] += 1; nv[i] += int(e["hit_pt"])
        for d, v in ev["km_by_day"].items():
            i = d2i.get(d)
            if i is not None: kh[i] += float(v)
        return nt, nh, ne, nv, kh

    def stats(nt, nh, ne, nv, kh):
        pod = np.where(nt > 0, nh / np.maximum(nt, 1), 0.0)
        far = np.where(ne > 0, (ne - nv) / np.maximum(ne, 1), 0.0)
        csi_r = np.where((pod > 0) & (far < 1), 1.0 / (1.0 / np.maximum(pod, 1e-12) + 1.0 / np.maximum(1.0 - far, 1e-12) - 1.0), 0.0)
        csi_c = np.where((nt + ne - nv) > 0, nh / np.maximum(nt + ne - nv, 1), 0.0)
        return {"pod_pt": pod, "far_pt": far, "csi_rate_pt": csi_r, "csi_count_pt": csi_c, "km2_hr": kh}

    va = day_vecs(A); vb = day_vecs(B_ev)
    obs_a = stats(*[x.sum() for x in va])
    obs_b = stats(*[x.sum() for x in vb])

    idx = rng.integers(0, D, size=(B, D))
    W = np.zeros((B, D), dtype=np.float64)
    for b in range(B):
        np.add.at(W[b], idx[b], 1.0)
    ba = stats(*[W @ x for x in va])
    bb = stats(*[W @ x for x in vb])

    out = {}
    for k in ["csi_rate_pt", "csi_count_pt", "pod_pt", "far_pt", "km2_hr"]:
        oa = float(obs_a[k]); ob = float(obs_b[k]); od = ob - oa
        diffs = bb[k] - ba[k]
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        dc = diffs - diffs.mean()
        pc = float(np.mean(np.abs(dc) >= abs(od)))
        pp = float(min(1.0, 2.0 * min(np.mean(diffs >= 0), np.mean(diffs <= 0))))
        dec = 4 if k != "km2_hr" else 0
        out[k] = {
            "obs_a": round(oa, dec), "obs_b": round(ob, dec),
            "diff_b_minus_a": round(od, dec),
            "ci95": [round(float(lo), dec), round(float(hi), dec)],
            "p_two_sided_centered": round(pc, 4),
            "p_two_sided_perc": round(pp, 4),
        }
    return out

def evaluate_model_suite(name, df, p_tab_ewma, p_fus_ewma, p_winfr_ewma, w_fr14, wins, radars, spc, nws_raw, dom,
                       bundle_ft, winfr_thr_uncon, B=5000):
    print(f"\n=== EVALUATING COHORT: {name} ===", flush=True)
    hcov = ev7.build_domain_cov(wins, radars, dom)
    tor_all = ev7.load_covered_tornadoes(spc, hcov)
    rng_all = r7e.assign_range(tor_all, df)
    all_days = sorted(df["day"].unique())
    y = df["y_any30"].to_numpy(int)

    scan = {}
    for sn, pr in [("7B_Tab", p_tab_ewma), ("7D_Fus", p_fus_ewma), ("P8A_WinFr14", p_winfr_ewma)]:
        scan[sn] = {
            "roc_auc": round(float(roc_auc_score(y, pr)), 4),
            "pr_auc": round(float(average_precision_score(y, pr)), 4),
            "brier": round(float(brier_score_loss(y, pr)), 5),
            "mean_pred_pct": round(100.0 * float(pr.mean()), 3),
            "base_rate_pct": round(100.0 * float(y.mean()), 3),
            "ratio_p_over_base": round(float(pr.mean() / max(y.mean(), 1e-8)), 2),
        }

    ev_nws_i, ev_nws_u = r7e.eval_nws_compatible(nws_raw, spc, tor_all, hcov)
    stp_mx = np.nan_to_num(df["h_stp_max"].to_numpy(np.float64), nan=0.0)

    c_7d_u = tuple(bundle_ft["7D_Fus_EWMA_Uncon"]["frozen_median"])
    c_7d_m = tuple(bundle_ft["7D_Fus_EWMA_MatchB"]["frozen_median"])
    c_7b_u = tuple(bundle_ft["7B_Tab_C0_Uncon"]["frozen_median"])

    masks = {
        "7B_Tab_C0_Uncon":    apply_causal_antiblip_mask(df, p_tab_ewma,   "fused_track_id", c_7b_u[0], c_7b_u[1], c_7b_u[2], int(c_7b_u[3])),
        "7D_Fus_EWMA_Uncon":  apply_causal_antiblip_mask(df, p_fus_ewma,   "fused_track_id", c_7d_u[0], c_7d_u[1], c_7d_u[2], int(c_7d_u[3])),
        "7D_Fus_EWMA_MatchB": apply_causal_antiblip_mask(df, p_fus_ewma,   "fused_track_id", c_7d_m[0], c_7d_m[1], c_7d_m[2], int(c_7d_m[3])),
        "P8A_WinFr14_Uncon":  apply_causal_antiblip_mask(df, p_winfr_ewma, "fused_track_id", winfr_thr_uncon[0], winfr_thr_uncon[1], winfr_thr_uncon[2], int(winfr_thr_uncon[3])),
        "P7D_Regime_Bal":     apply_regime_hyst(df, p_fus_ewma,   w_fr14 >= 0.02,                     (0.20, 0.17, 0.42, 2), (0.14, 0.11, 0.36, 2)),
        "P8B_Regime_Bal":     apply_regime_hyst(df, p_winfr_ewma, w_fr14 >= 0.02,                     (0.20, 0.17, 0.42, 2), (0.14, 0.11, 0.36, 2)),
        "P8C_Regime_SafeV":   apply_regime_hyst(df, p_winfr_ewma, (w_fr14 >= 0.02) | (stp_mx >= 1.5), (0.22, 0.18, 0.38, 3), (0.14, 0.11, 0.36, 2)),
        "P8D_Regime_Strict":  apply_regime_hyst(df, p_winfr_ewma, w_fr14 >= 0.03,                     (0.24, 0.20, 0.40, 3), (0.14, 0.11, 0.36, 2)),
    }

    models_ev = {"NWS_Initial_Audited": ev_nws_i, "NWS_Union_Audited": ev_nws_u}
    for mnm, fm in masks.items():
        ev = evaluate_causal_p7(df, fm, tor_all, spc, hcov, cone_mode="fixed", compute_km2hr=True)
        models_ev[mnm] = r7e.normalize_torcast_ev(ev)

    summaries = {nm: r7e.summarize_unified(ev, tor_all, rng_all) for nm, ev in models_ev.items()}
    print(f"  {'Model':20s} {'Eps':>4s} {'POD':>6s} {'EF2+':>6s} {'<50km':>6s} {'FAR_p':>6s} {'CSI_r':>6s} {'CSI_c':>6s} {'TrkCSI':>6s} {'Lead':>5s} {'Area':>5s} {'km2-hr':>10s}", flush=True)
    for nm, s in summaries.items():
        ef2 = f"{s['ef2_pod']:6.3f}" if s["ef2_pod"] is not None else "   N/A"
        p50 = f"{s['pod_by_range']['<50km']['pod']:6.3f}" if s["pod_by_range"]["<50km"]["pod"] is not None else "   N/A"
        print(f"  {nm:20s} {s['n_episodes']:4d} {s['pod_pt']:6.3f} {ef2} {p50} {s['far_pt']:6.3f} "
              f"{s['csi_rate_pt']:6.4f} {s['csi_count_pt']:6.4f} {s['csi_rate_trk']:6.4f} {s['lead_min']:5.1f} {s['area_km2']:5.0f} {s['km2_hr']:10,.0f}", flush=True)

    td = tor_all["day_utc"].to_numpy(); tm = tor_all["mag"].to_numpy()
    boots = {}
    for mnm in ["P8A_WinFr14_Uncon", "P8B_Regime_Bal", "P8C_Regime_SafeV", "P8D_Regime_Strict", "P7D_Regime_Bal"]:
        boots[f"{mnm}_vs_NWS_Initial"] = paired_boot_fast(all_days, td, tm, ev_nws_i, models_ev[mnm], B=B, seed=42)
        boots[f"{mnm}_vs_7D_Fus_Uncon"]  = paired_boot_fast(all_days, td, tm, models_ev["7D_Fus_EWMA_Uncon"], models_ev[mnm], B=B, seed=42)
    boots["7D_Fus_Uncon_vs_NWS_Initial"] = paired_boot_fast(all_days, td, tm, ev_nws_i, models_ev["7D_Fus_EWMA_Uncon"], B=B, seed=42)

    return {
        "name": name, "n_days": len(all_days), "n_windows": len(wins), "n_rows": int(len(df)),
        "n_tor": int(len(tor_all)), "n_ef2": int((tor_all["mag"] >= 2).sum()),
        "scan_metrics": scan, "summaries": summaries, "bootstraps_B5000": boots,
        "_ev": models_ev, "_tor": tor_all, "_days": all_days,
    }

def make_chart(t1_outb, t1_marg, t2_res, t3_res, comb_res, out_path):
    fig, axes = plt.subplots(2, 2, figsize=(15.2, 10.5))
    fig.patch.set_facecolor("white")
    cohorts = [
        ("Tier 1 Outb\n(41d)", t1_outb),
        ("Tier 1 Marg\n(13d)", t1_marg),
        ("Tier 2 OOS\n(15d)", t2_res["summaries"]),
        ("Tier 3 Diag*\n(43d)", t3_res["summaries"]),
        ("Comb OOS\n(58d)", comb_res["summaries"]),
    ]
    models = [
        ("NWS_Initial_Audited", "NWS Initial", "#5c6bc0"),
        ("7D_Fus_EWMA_Uncon",   "7D Frozen",   "#94a3b8"),
        ("P8A_WinFr14_Uncon",   "P8A WinFr",   "#38bdf8"),
        ("P8B_Regime_Bal",      "P8B RegBal",  "#10b981"),
        ("P8C_Regime_SafeV",    "P8C SafeV",   "#059669"),
        ("P8D_Regime_Strict",   "P8D Strict",  "#047857"),
    ]
    x = np.arange(len(cohorts)); w = 0.135
    panels = [
        (axes[0, 0], "csi_rate_pt", "A. Primary CSI_r (Point-FAR Rate CSI — higher better)", (0, 0.58)),
        (axes[0, 1], "csi_count_pt", "B. CSI_c (Point-FAR Count CSI — higher better)", (0, 0.65)),
        (axes[1, 0], "far_pt", "C. False Alarm Ratio (FAR_p — lower better)", (0, 1.08)),
        (axes[1, 1], "km2_hr", "D. Integrated Burden vs NWS Initial (ratio km²-hr)", (0, 3.0)),
    ]
    for ax, key, title, ylim in panels:
        for i, (mk, ml, col) in enumerate(models):
            if key == "km2_hr":
                vals = [cs[mk]["km2_hr"] / max(cs["NWS_Initial_Audited"]["km2_hr"], 1.0) for _, cs in cohorts]
            else:
                vals = [cs[mk][key] if cs[mk][key] is not None else 0.0 for _, cs in cohorts]
            bars = ax.bar(x + (i - 2.5) * w, vals, w, label=ml, color=col, edgecolor="white", linewidth=0.5)
            for b, v in zip(bars, vals):
                lbl = f"{v:.2f}x" if key == "km2_hr" else f"{v:.2f}"
                ax.text(b.get_x() + b.get_width()/2, v + ylim[1]*0.015, lbl, ha="center", va="bottom", fontsize=5.6, rotation=90)
        if key == "km2_hr":
            ax.axhline(1.0, color="#5c6bc0", linestyle="--", linewidth=1.0, alpha=0.8)
        ax.set_xticks(x); ax.set_xticklabels([c[0] for c in cohorts], fontsize=9, fontweight="bold")
        ax.set_ylim(*ylim); ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
    axes[0, 0].legend(loc="upper right", fontsize=7.5, ncol=2)
    fig.suptitle("TorCast v2 Phase 8 — Causal Marginal-Day Base-Rate & Regime Calibration vs Official NWS Initial", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.025, 1, 0.95])
    fig.text(0.5, 0.006, "ALL models & policies fit/specified STRICTLY on Tier 1 (2017–2023) | ZERO training or tuning on Tier 2 or Tier 3 | *Tier 3 = now-seen diagnostic reference (unlocked Phase 7E)",
             ha="center", fontsize=8, color="#475569")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)

def fmt_table(summaries):
    lines = [
        "| Model | Eps | POD | EF2+ | <50km | FAR_p | CSI_r | CSI_c | TrkCSI | Lead (m) | Area (km²) | km²-hr |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for nm, s in summaries.items():
        ef2 = f"{s['ef2_pod']:.3f}" if s["ef2_pod"] is not None else "N/A"
        p50 = f"{s['pod_by_range']['<50km']['pod']:.3f}" if s["pod_by_range"]["<50km"]["pod"] is not None else "N/A"
        lines.append(f"| {BT}{nm}{BT} | {s['n_episodes']} | {s['pod_pt']:.3f} | {ef2} | {p50} | {s['far_pt']:.3f} | **{s['csi_rate_pt']:.4f}** | {s['csi_count_pt']:.4f} | {s['csi_rate_trk']:.4f} | {s['lead_min']:.1f} | {s['area_km2']:.0f} | {s['km2_hr']:,.0f} |")
    return "\n".join(lines)

def fmt_split_table(sd):
    lines = [
        "| Model | Eps | TP/FP | POD | EF2+ | FAR_p | CSI_r | CSI_c | Lead (m) | km²-hr |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for nm, s in sd.items():
        ef2 = f"{s['ef2_pod']:.3f}" if s["ef2_pod"] is not None else "N/A"
        lines.append(f"| {BT}{nm}{BT} | {s['n_episodes']} | {s['tp_pt']}/{s['fp_pt']} | {s['pod_pt']:.3f} | {ef2} | {s['far_pt']:.3f} | **{s['csi_rate_pt']:.4f}** | {s['csi_count_pt']:.4f} | {s['lead_min']:.1f} | {s['km2_hr']:,.0f} |")
    return "\n".join(lines)

def fmt_boot(boots, keys):
    lines = [
        "| Comparison | Metric | Obs A | Obs B | Diff (B-A) | 95% CI | p (centered) |",
        "|---|---|---:|---:|---:|---|---:|",
    ]
    for ck in keys:
        bd = boots[ck]
        for mk in ["csi_rate_pt", "csi_count_pt", "pod_pt", "far_pt", "km2_hr"]:
            d = bd[mk]
            lines.append(f"| {BT}{ck}{BT} | {mk} | {d['obs_a']} | {d['obs_b']} | {d['diff_b_minus_a']:+} | {d['ci95']} | {d['p_two_sided_centered']} |")
    return "\n".join(lines)

def main():
    T0 = time.time()
    B = 5000
    bundle = json.loads((BASE7E / "frozen_bundle_manifest.json").read_text())
    man7b = json.loads((BASE7B / "archive_manifest_v7b.json").read_text())
    mt3 = json.loads((BASE7E / "tier3_windows_manifest.json").read_text())
    radars = man7b["radars"]
    grid_gdf = gpd.read_file("/workspace/tornado-research/phase1/data/grid_cells.geojson").to_crs("EPSG:5070")
    dom = grid_gdf.geometry.union_all()

    print("Loading Tier 1 (fitting cohort ONLY)...", flush=True)
    df1 = prep_df(pd.read_parquet(CACHE7B / "tracked_tier1_v7b.parquet"))
    f1 = np.load(BASE7D / "oof_fusion_tier1_v7d.npz", allow_pickle=True)
    s1 = np.load(BASE7D / "oof_spatial_tier1_v7d.npz", allow_pickle=True)
    b1 = np.load(CACHE7B / "oof_preds_tier1_v7b.npz", allow_pickle=True)
    p_tab1_raw = b1["p_p6"].astype(np.float64)
    p_tab1_ew  = b1["p_c0"].astype(np.float64)
    p_fus1_ew  = f1["p_fus_ewma"].astype(np.float64)
    z_tab1 = logit(np.clip(p_tab1_raw, 1e-4, 1.0 - 1e-4))
    z_sp1  = s1["logit_sp"].astype(np.float64)
    df1["p_tab_raw"] = p_tab1_raw
    w_fr1 = compute_causal_past1h_wfr(df1, "p_tab_raw", thr=0.14, lookback_s=3600.0)
    l_wfr1 = np.log1p(np.clip(100.0 * w_fr1, 0.0, 100.0))

    y1 = df1["y_any30"].to_numpy(int)
    yrs1 = df1["yr"].to_numpy(int)
    X1 = np.column_stack([z_tab1, z_sp1, l_wfr1])

    p_winfr1_raw = np.zeros(len(df1), dtype=np.float64)
    coefs_loyo = {}
    for vy in YEARS_T1:
        tr = yrs1 != vy; va = yrs1 == vy
        lr = LogisticRegression(C=0.5, solver="lbfgs", max_iter=500).fit(X1[tr], y1[tr])
        p_winfr1_raw[va] = lr.predict_proba(X1[va])[:, 1]
        coefs_loyo[str(vy)] = {
            "w_tab": round(float(lr.coef_[0, 0]), 5),
            "w_sp": round(float(lr.coef_[0, 1]), 5),
            "w_lfr14": round(float(lr.coef_[0, 2]), 5),
            "intercept": round(float(lr.intercept_[0]), 5),
        }
    p_winfr1_ew = ev7.apply_causal_ewma(df1, p_winfr1_raw, halflife_s=270.0)

    lr_frozen = LogisticRegression(C=0.5, solver="lbfgs", max_iter=500).fit(X1, y1)
    fc_p8 = {
        "features": ["logit(p_tab_raw)", "logit_sp_cnn", "log1p(100 * w_fr14_past1h)"],
        "w_tab": round(float(lr_frozen.coef_[0, 0]), 6),
        "w_sp": round(float(lr_frozen.coef_[0, 1]), 6),
        "w_lfr14": round(float(lr_frozen.coef_[0, 2]), 6),
        "intercept": round(float(lr_frozen.intercept_[0]), 6),
        "C": 0.5, "lookback_s": 3600, "ewma_halflife_s": 270,
    }
    print("Frozen P8A_WinFr14 coefficients (ALL Tier 1):", fc_p8, flush=True)
    WINFR_THR_UNCON = (0.15, 0.13, 0.38, 2)

    p8_manifest = {
        "protocol": "TorCast v2 Phase 8 — Strictly Causal Marginal-Day Base-Rate & Regime Calibration",
        "fit_cohort": "STRICTLY_TIER1_2017_2023_54d_ZERO_TIER2_TIER3",
        "frozen_winfr14_coefs": fc_p8,
        "loyo_winfr14_coefs": coefs_loyo,
        "policies": {
            "P8A_WinFr14_Uncon": {"stream": "p_winfr_ewma", "uniform_cfg": list(WINFR_THR_UNCON)},
            "P7D_Regime_Bal":    {"stream": "p_fus_ewma",   "gate": "w_fr14_1h >= 0.02", "cfg_hi": [0.14,0.11,0.36,2], "cfg_lo": [0.20,0.17,0.42,2]},
            "P8B_Regime_Bal":    {"stream": "p_winfr_ewma", "gate": "w_fr14_1h >= 0.02", "cfg_hi": [0.14,0.11,0.36,2], "cfg_lo": [0.20,0.17,0.42,2]},
            "P8C_Regime_SafeV":  {"stream": "p_winfr_ewma", "gate": "(w_fr14_1h >= 0.02) | (h_stp_max >= 1.5)", "cfg_hi": [0.14,0.11,0.36,2], "cfg_lo": [0.22,0.18,0.38,3]},
            "P8D_Regime_Strict": {"stream": "p_winfr_ewma", "gate": "w_fr14_1h >= 0.03", "cfg_hi": [0.14,0.11,0.36,2], "cfg_lo": [0.24,0.20,0.40,3]},
        },
        "tier3_status": "NOW_SEEN_DIAGNOSTIC_REFERENCE_UNLOCKED_PHASE_7E",
    }
    p8_man_txt = json.dumps(p8_manifest, indent=2)
    (OUT8 / "phase8_frozen_manifest.json").write_text(p8_man_txt)
    p8_sha = hashlib.sha256(p8_man_txt.encode()).hexdigest()

    spc1 = r7e.prep_tor(pd.read_parquet(CACHE7B / "spc_tier1_2017_2023.parquet"))
    nws1 = gpd.read_parquet(CACHE7B / "nws_tor_polygons_2017_2023.parquet")
    for c in ["ts_issue", "ts_expire", "ts_init_issue", "ts_init_expire"]:
        nws1[c] = pd.to_datetime(nws1[c], utc=True)

    res1 = evaluate_model_suite("Tier 1 Nested LOYO (2017-2023, 54d)", df1, p_tab1_ew, p_fus1_ew, p_winfr1_ew, w_fr1,
                                man7b["tier1_windows"], radars, spc1, nws1, dom, bundle["frozen_thresholds"], WINFR_THR_UNCON, B=B)

    spc1_cnt = spc1.groupby("day_utc").size().to_dict()
    t1_marg_days = set(d for d in res1["_days"] if spc1_cnt.get(d, 0) <= 4)
    t1_outb_days = set(res1["_days"]) - t1_marg_days
    t1_outb_sum = {nm: summarize_day_split(ev, res1["_tor"], t1_outb_days) for nm, ev in res1["_ev"].items()}
    t1_marg_sum = {nm: summarize_day_split(ev, res1["_tor"], t1_marg_days) for nm, ev in res1["_ev"].items()}

    print("\n--- Tier 1 OUTBREAK (41d, 656 tor) ---", flush=True)
    for nm, s in t1_outb_sum.items():
        print(f"  {nm:20s}: eps={s['n_episodes']:3d} TP/FP={s['tp_pt']:3d}/{s['fp_pt']:3d} POD={s['pod_pt']:.3f} EF2={s['ef2_pod']:.3f} FAR={s['far_pt']:.3f} CSI_r={s['csi_rate_pt']:.4f} kh={s['km2_hr']:9,.0f}", flush=True)
    print("\n--- Tier 1 MARGINAL/NON-TOR (13d, spc<=4) ---", flush=True)
    for nm, s in t1_marg_sum.items():
        print(f"  {nm:20s}: eps={s['n_episodes']:2d} TP/FP={s['tp_pt']:2d}/{s['fp_pt']:2d} FAR={s['far_pt']:.3f} kh={s['km2_hr']:7,.0f}", flush=True)

    def apply_frozen_p8(df, preds):
        p_tr = preds["p_tab_raw"].astype(np.float64)
        z_t = logit(np.clip(p_tr, 1e-4, 1.0 - 1e-4))
        z_s = preds["z_sp"].astype(np.float64)
        tmp = df[["window_id", "ts_utc_s"]].copy()
        tmp["p_tab_raw"] = p_tr
        wfr = compute_causal_past1h_wfr(tmp, "p_tab_raw", thr=0.14, lookback_s=3600.0)
        lwfr = np.log1p(np.clip(100.0 * wfr, 0.0, 100.0))
        lin = fc_p8["w_tab"] * z_t + fc_p8["w_sp"] * z_s + fc_p8["w_lfr14"] * lwfr + fc_p8["intercept"]
        pr = expit(lin)
        pew = ev7.apply_causal_ewma(df, pr, halflife_s=270.0)
        return pew, wfr

    nws_all = gpd.read_parquet(CACHE7E / "nws" / "nws_tor_polygons_2024_2026.parquet")
    for c in ["ts_issue", "ts_expire", "ts_init_issue", "ts_init_expire"]:
        nws_all[c] = pd.to_datetime(nws_all[c], utc=True)

    print("\nLoading Tier 2 OOS (2024-2025, 15d)...", flush=True)
    df2 = prep_df(pd.read_parquet(CACHE7E / "tracked_tier2_v7e.parquet"))
    p2 = np.load(CACHE7E / "preds_tier2_v7e.npz", allow_pickle=True)
    p2_w_ew, wfr2 = apply_frozen_p8(df2, p2)
    spc2 = r7e.prep_tor(pd.read_parquet(CACHE7E / "spc_official_2024_2025.parquet"))
    nws2 = nws_all[nws_all["year_q"].isin([2024, 2025])].copy()
    res2 = evaluate_model_suite("Tier 2 OOS (2024-2025, 15d)", df2, p2["p_tab_ewma"], p2["p_fus_ewma"], p2_w_ew, wfr2,
                                man7b["tier2_windows"], radars, spc2, nws2, dom, bundle["frozen_thresholds"], WINFR_THR_UNCON, B=B)

    print("\nLoading Tier 3 NOW-SEEN DIAGNOSTIC (2025-2026, 43d)...", flush=True)
    df3 = prep_df(pd.read_parquet(CACHE7E / "tracked_tier3_v7e.parquet"))
    p3 = np.load(CACHE7E / "preds_tier3_v7e.npz", allow_pickle=True)
    p3_w_ew, wfr3 = apply_frozen_p8(df3, p3)
    spc3 = r7e.prep_tor(pd.read_parquet(CACHE7E / "spc_tier3_2025_2026.parquet"))
    nws3 = nws_all[nws_all["year_q"].isin([2025, 2026])].copy()
    res3 = evaluate_model_suite("Tier 3 DIAGNOSTIC (2025-2026, 43d)", df3, p3["p_tab_ewma"], p3["p_fus_ewma"], p3_w_ew, wfr3,
                                mt3["tier3_windows"], radars, spc3, nws3, dom, bundle["frozen_thresholds"], WINFR_THR_UNCON, B=B)

    t3_sub = {}
    for lbl, yrs in [("tier3_2025_official", [2025]), ("tier3_2026_prelim", [2026])]:
        wm = [w for w in mt3["tier3_windows"] if w["yr"] in yrs]
        dm = df3["yr"].isin(yrs).to_numpy()
        sr = evaluate_model_suite(f"Tier 3 Sub: {lbl}", df3.loc[dm].reset_index(drop=True),
                                  p3["p_tab_ewma"][dm], p3["p_fus_ewma"][dm], p3_w_ew[dm], wfr3[dm],
                                  wm, radars, spc3[spc3["yr"].isin(yrs)].copy(), nws3[nws3["year_q"].isin(yrs)].copy(),
                                  dom, bundle["frozen_thresholds"], WINFR_THR_UNCON, B=1000)
        t3_sub[lbl] = {k: v for k, v in sr.items() if not k.startswith("_")}

    print("\nRunning Combined OOS (Tier 2 + Tier 3, 58d)...", flush=True)
    df_c = pd.concat([df2, df3], ignore_index=True)
    pt_c = np.concatenate([p2["p_tab_ewma"], p3["p_tab_ewma"]])
    pf_c = np.concatenate([p2["p_fus_ewma"], p3["p_fus_ewma"]])
    pw_c = np.concatenate([p2_w_ew, p3_w_ew])
    wfr_c = np.concatenate([wfr2, wfr3])
    spc_c = pd.concat([spc2[spc2["yr"] == 2024], spc3], ignore_index=True)
    res_c = evaluate_model_suite("Combined OOS (Tier 2 + Tier 3, 58d)", df_c, pt_c, pf_c, pw_c, wfr_c,
                                 man7b["tier2_windows"] + mt3["tier3_windows"], radars, spc_c, nws_all, dom,
                                 bundle["frozen_thresholds"], WINFR_THR_UNCON, B=B)

    make_chart(t1_outb_sum, t1_marg_sum, res2, res3, res_c, OUT8 / "phase8_marginal_calibration.png")

    def strip(r): return {k: v for k, v in r.items() if not k.startswith("_")}
    out_json = {
        "phase8_manifest_sha256": p8_sha,
        "frozen_winfr14_coefs": fc_p8,
        "tier1_all": strip(res1),
        "tier1_outbreak_41d": t1_outb_sum,
        "tier1_marginal_13d": t1_marg_sum,
        "tier2_oos": strip(res2),
        "tier3_diagnostic_now_seen": strip(res3),
        "tier3_sub_diagnostic": t3_sub,
        "combined_oos": strip(res_c),
        "runtime_s": round(time.time() - T0, 1),
    }
    (OUT8 / "phase8_results.json").write_text(json.dumps(out_json, indent=2))

    bkeys_nws = ["7D_Fus_Uncon_vs_NWS_Initial", "P8A_WinFr14_Uncon_vs_NWS_Initial", "P8B_Regime_Bal_vs_NWS_Initial", "P8C_Regime_SafeV_vs_NWS_Initial", "P8D_Regime_Strict_vs_NWS_Initial"]
    bkeys_7d  = ["P8A_WinFr14_Uncon_vs_7D_Fus_Uncon", "P8B_Regime_Bal_vs_7D_Fus_Uncon", "P8C_Regime_SafeV_vs_7D_Fus_Uncon", "P8D_Regime_Strict_vs_7D_Fus_Uncon"]

    md = [
        "# TorCast v2 Phase 8 — Marginal-Day Base-Rate & Environmental-Regime Calibration Report",
        "",
        f"**Frozen Manifest SHA-256:** {BT}{p8_sha}{BT}",
        f"**Fitting Scope:** STRICTLY Tier 1 (2017–2023, 54 UTC days, 559,012 storm objects). **ZERO training or threshold tuning on Tier 2 or Tier 3.**",
        f"**Tier 3 Disclosure:** Because Tier 3 (2025–2026) was unlocked in Phase 7E, all Tier 3 numbers below are explicitly treated as a **now-seen diagnostic reference**, NOT an untouched confirmatory test.",
        f"**Frozen Causal Prior ({BT}P8A_WinFr14{BT}):** {BT}w_tab={fc_p8['w_tab']}, w_sp={fc_p8['w_sp']}, w_lfr14={fc_p8['w_lfr14']}, intercept={fc_p8['intercept']}{BT} where {BT}w_fr14_1h{BT} is the strictly backward-looking 60-minute fraction of active radar-window storm objects with {BT}p_tab_raw >= 0.14{BT}, followed by {BT}causal_ewma(halflife_s=270){BT}.",
        "",
        "## 1. Tier 1 Nested LOYO (2017–2023, 54 days, 656 tor, 135 EF2+)",
        fmt_table(res1["summaries"]),
        "",
        "### Tier 1 Outbreak Days (41 days, 656 tor)",
        fmt_split_table(t1_outb_sum),
        "",
        f"### Tier 1 Marginal / Non-Tornadic Days (13 days, {BT}spc <= 4{BT})",
        fmt_split_table(t1_marg_sum),
        "",
        "## 2. Tier 2 Out-of-Sample Outbreak Cohort (2024–2025, 15 days, 205 tor, 30 EF2+)",
        fmt_table(res2["summaries"]),
        "",
        "### Tier 2 Paired Day-Block Bootstrap (B=5000) vs NWS Initial",
        fmt_boot(res2["bootstraps_B5000"], bkeys_nws),
        "",
        "## 3. Tier 3 Now-Seen Diagnostic Reference (2025–2026, 43 days, 101 tor, 4 EF2+)",
        fmt_table(res3["summaries"]),
        "",
        "### Tier 3 Paired Day-Block Bootstrap (B=5000) vs NWS Initial & vs 7D Frozen",
        fmt_boot(res3["bootstraps_B5000"], bkeys_nws + bkeys_7d),
        "",
        "## 4. Combined Out-of-Sample (Tier 2 + Tier 3, 58 days, 306 tor, 34 EF2+)",
        fmt_table(res_c["summaries"]),
        "",
        "### Combined Paired Day-Block Bootstrap (B=5000) vs NWS Initial",
        fmt_boot(res_c["bootstraps_B5000"], bkeys_nws),
        "",
        "## 5. Scan-Level Calibration Shift Summary",
        f"{FENCE}json",
        json.dumps({"tier1": res1["scan_metrics"], "tier2": res2["scan_metrics"], "tier3_diag": res3["scan_metrics"]}, indent=2),
        FENCE,
    ]
    (OUT8 / "phase8_report.md").write_text("\n".join(md) + "\n")
    print(f"\nDONE Phase 8 Step 3 Unified Eval in {time.time()-T0:.1f}s!", flush=True)

if __name__ == "__main__":
    main()
