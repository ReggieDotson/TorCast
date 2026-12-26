"""TorCast v2 Phase 8 — Exact Missed-Tornado Size & EF-Rating Forensic Audit.

Computes exact hit vs. miss counts by EF rating (EFU/-9, EF0, EF1, EF2, EF3, EF4+, EF2+)
and exact finalized SPC path length (mi) and path width (yd) statistics (median, IQR)
for:
  - NWS_Initial_Audited
  - 7D_Fus_EWMA_Uncon
  - P8A_WinFr14_Uncon
across:
  - Tier 1 Nested LOYO (2017-2023, 54d, 656 covered tornadoes, 135 EF2+)
  - Tier 2 OOS Outbreaks (2024-2025, 15d, 205 covered tornadoes, 30 EF2+)
  - Tier 3 Diagnostic Now-Seen (2025-2026, 43d, 101 covered tornadoes, 4 EF2+)
  - Combined OOS (Tier 2 + Tier 3, 58d, 306 covered tornadoes, 34 EF2+)

Data provenance note:
  - 2017-2023 uses finalized SPC historical archive (spc_tier1_2017_2023.parquet) with len (mi) & wid (yd).
  - 2024-2025 uses finalized SPC historical archive (spc_official_2024_2025.parquet) with len (mi) & wid (yd).
  - Tier 3 2025 rows are joined by tor_id to spc_official_2024_2025.parquet for exact len/wid.
  - Tier 3 2026 rows come from official SPC filtered daily storm reports (filtered_torn.csv),
    which DO NOT include finalized surveyed path length or width. Those rows are counted in EF
    rating totals (from NWS survey comments) and explicitly excluded from median/IQR length & width
    so ZERO measurements are ever fabricated.
"""
import json, sys, time, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.special import logit, expit
from sklearn.linear_model import LogisticRegression

BASE7B = Path("/workspace/tornado-research/torcast_v2_phase7b")
CACHE7B = BASE7B / "cache"
BASE7D = Path("/workspace/tornado-research/torcast_v2_phase7d")
BASE7E = Path("/workspace/tornado-research/torcast_v2_phase7e")
CACHE7E = BASE7E / "cache"
OUT8 = Path("/workspace/tornado-research/torcast_v2_phase8")

sys.path.insert(0, str(BASE7B))
sys.path.insert(0, str(BASE7E))
sys.path.insert(0, str(OUT8))
sys.path.insert(0, "/workspace/tornado-research/torcast_v2_phase7")
import eval_verify_v7b as ev7
from phase7c_hazard import apply_causal_antiblip_mask, evaluate_causal_p7
import run_phase7e_eval as r7e
import step3_unified_phase8_eval as s3

YEARS_T1 = [2017, 2018, 2019, 2020, 2021, 2022, 2023]
MODELS = ["NWS_Initial_Audited", "7D_Fus_EWMA_Uncon", "P8A_WinFr14_Uncon"]

def ef_bucket(m):
    mi = int(m)
    if mi < 0:
        return "EFU"
    if mi == 0:
        return "EF0"
    if mi == 1:
        return "EF1"
    if mi == 2:
        return "EF2"
    if mi == 3:
        return "EF3"
    return "EF4+"

EF_ORDER = ["EFU", "EF0", "EF1", "EF2", "EF3", "EF4+"]

def size_stats(arr):
    a = np.asarray(arr, dtype=np.float64)
    a = a[np.isfinite(a) & (a > 0)]
    if len(a) == 0:
        return {"n": 0, "median": None, "p25": None, "p75": None, "min": None, "max": None}
    return {
        "n": int(len(a)),
        "median": round(float(np.median(a)), 2),
        "p25": round(float(np.percentile(a, 25)), 2),
        "p75": round(float(np.percentile(a, 75)), 2),
        "min": round(float(np.min(a)), 2),
        "max": round(float(np.max(a)), 2),
    }

def attach_spc_sizes(tor_all, spc_size_lookup):
    t = tor_all.copy()
    if "len" not in t.columns:
        t["len"] = np.nan
    if "wid" not in t.columns:
        t["wid"] = np.nan
    t["len_mi"] = pd.to_numeric(t["len"], errors="coerce")
    t["wid_yd"] = pd.to_numeric(t["wid"], errors="coerce")
    # Backfill from official lookup via tor_id where missing (handles Tier 3 2025 subset)
    miss_len = t["len_mi"].isna() | (t["len_mi"] <= 0)
    if miss_len.any() and "tor_id" in t.columns:
        t.loc[miss_len, "len_mi"] = t.loc[miss_len, "tor_id"].map(spc_size_lookup["len"])
        t.loc[miss_len, "wid_yd"] = t.loc[miss_len, "tor_id"].map(spc_size_lookup["wid"])
    t["ef_label"] = [ef_bucket(m) for m in t["mag"].to_numpy()]
    t["has_path_data"] = t["len_mi"].notna() & (t["len_mi"] > 0) & t["wid_yd"].notna() & (t["wid_yd"] > 0)
    t["is_2026_prelim"] = (t["yr"].astype(int) == 2026)
    return t

def build_breakdown(tor_df, hit_mask):
    hit_mask = np.asarray(hit_mask, dtype=bool)
    assert len(hit_mask) == len(tor_df)
    ef_labels = tor_df["ef_label"].to_numpy()
    mags = tor_df["mag"].to_numpy(int)
    lens = tor_df["len_mi"].to_numpy(np.float64)
    wids = tor_df["wid_yd"].to_numpy(np.float64)
    has_p = tor_df["has_path_data"].to_numpy(bool)
    is_26 = tor_df["is_2026_prelim"].to_numpy(bool)

    by_ef = {}
    for ef in EF_ORDER:
        sel = (ef_labels == ef)
        n_tot = int(sel.sum())
        n_hit = int((sel & hit_mask).sum())
        n_miss = n_tot - n_hit
        by_ef[ef] = {
            "total": n_tot,
            "hits": n_hit,
            "misses": n_miss,
            "pod": round(n_hit / n_tot, 4) if n_tot > 0 else None,
            "hit_len_mi": size_stats(lens[sel & hit_mask & has_p]),
            "miss_len_mi": size_stats(lens[sel & (~hit_mask) & has_p]),
            "hit_wid_yd": size_stats(wids[sel & hit_mask & has_p]),
            "miss_wid_yd": size_stats(wids[sel & (~hit_mask) & has_p]),
            "miss_n_2026_no_path_data": int((sel & (~hit_mask) & is_26).sum()),
        }

    sel_ef2 = (mags >= 2)
    sel_weak = (mags <= 1)  # EFU, EF0, EF1
    n_tot_all = int(len(tor_df))
    n_hit_all = int(hit_mask.sum())
    n_miss_all = n_tot_all - n_hit_all

    # Record any missed EF2+ tornadoes (useful for forensic transparency)
    missed_ef2_records = []
    for i in np.where(sel_ef2 & (~hit_mask))[0]:
        r = tor_df.iloc[i]
        missed_ef2_records.append({
            "tor_id": str(r["tor_id"]),
            "day_utc": str(r["day_utc"]),
            "ef": str(r["ef_label"]),
            "len_mi": round(float(r["len_mi"]), 2) if np.isfinite(r["len_mi"]) and r["len_mi"] > 0 else None,
            "wid_yd": round(float(r["wid_yd"]), 0) if np.isfinite(r["wid_yd"]) and r["wid_yd"] > 0 else None,
            "is_2026_prelim": bool(r["is_2026_prelim"]),
        })

    return {
        "total": n_tot_all,
        "hits": n_hit_all,
        "misses": n_miss_all,
        "pod": round(n_hit_all / n_tot_all, 4) if n_tot_all > 0 else None,
        "ef2_plus": {
            "total": int(sel_ef2.sum()),
            "hits": int((sel_ef2 & hit_mask).sum()),
            "misses": int((sel_ef2 & (~hit_mask)).sum()),
            "pod": round(int((sel_ef2 & hit_mask).sum()) / int(sel_ef2.sum()), 4) if sel_ef2.any() else None,
            "missed_events": missed_ef2_records,
        },
        "weak_efu_ef0_ef1": {
            "total": int(sel_weak.sum()),
            "hits": int((sel_weak & hit_mask).sum()),
            "misses": int((sel_weak & (~hit_mask)).sum()),
            "share_of_all_misses": round(int((sel_weak & (~hit_mask)).sum()) / n_miss_all, 4) if n_miss_all > 0 else None,
        },
        "path_size_coverage": {
            "hits_with_path_data": int((hit_mask & has_p).sum()),
            "hits_2026_no_path_data": int((hit_mask & is_26).sum()),
            "misses_with_path_data": int(((~hit_mask) & has_p).sum()),
            "misses_2026_no_path_data": int(((~hit_mask) & is_26).sum()),
        },
        "all_hits_len_mi": size_stats(lens[hit_mask & has_p]),
        "all_misses_len_mi": size_stats(lens[(~hit_mask) & has_p]),
        "all_hits_wid_yd": size_stats(wids[hit_mask & has_p]),
        "all_misses_wid_yd": size_stats(wids[(~hit_mask) & has_p]),
        "by_ef": by_ef,
    }

def evaluate_cohort_hits(df, p_fus_ewma, p_winfr_ewma, wins, radars, spc_raw, nws_raw, dom, bundle_ft, winfr_thr_uncon):
    hcov = ev7.build_domain_cov(wins, radars, dom)
    tor_all = ev7.load_covered_tornadoes(spc_raw, hcov)
    ev_nws_i, _ = r7e.eval_nws_compatible(nws_raw, spc_raw, tor_all, hcov)
    c_7d_u = tuple(bundle_ft["7D_Fus_EWMA_Uncon"]["frozen_median"])
    fm_7d = apply_causal_antiblip_mask(df, p_fus_ewma, "fused_track_id", c_7d_u[0], c_7d_u[1], c_7d_u[2], int(c_7d_u[3]))
    fm_p8 = apply_causal_antiblip_mask(df, p_winfr_ewma, "fused_track_id", winfr_thr_uncon[0], winfr_thr_uncon[1], winfr_thr_uncon[2], int(winfr_thr_uncon[3]))
    ev_7d = r7e.normalize_torcast_ev(evaluate_causal_p7(df, fm_7d, tor_all, spc_raw, hcov, cone_mode="fixed", compute_km2hr=False))
    ev_p8 = r7e.normalize_torcast_ev(evaluate_causal_p7(df, fm_p8, tor_all, spc_raw, hcov, cone_mode="fixed", compute_km2hr=False))
    return tor_all, {
        "NWS_Initial_Audited": ev_nws_i["tor_hit_pt"],
        "7D_Fus_EWMA_Uncon": ev_7d["tor_hit_pt"],
        "P8A_WinFr14_Uncon": ev_p8["tor_hit_pt"],
    }

def main():
    t0 = time.time()
    bundle = json.loads((BASE7E / "frozen_bundle_manifest.json").read_text())
    man7b = json.loads((BASE7B / "archive_manifest_v7b.json").read_text())
    mt3 = json.loads((BASE7E / "tier3_windows_manifest.json").read_text())
    p8_man = json.loads((OUT8 / "phase8_frozen_manifest.json").read_text())
    p8_res = json.loads((OUT8 / "phase8_results.json").read_text())

    radars = man7b["radars"]
    grid_gdf = gpd.read_file("/workspace/tornado-research/phase1/data/grid_cells.geojson").to_crs("EPSG:5070")
    dom = grid_gdf.geometry.union_all()

    fc_p8 = p8_man["frozen_winfr14_coefs"]
    WINFR_THR_UNCON = tuple(p8_man["policies"]["P8A_WinFr14_Uncon"]["uniform_cfg"])

    # Build finalized SPC size lookup from 2017-2025 official files
    spc1_raw = pd.read_parquet(CACHE7B / "spc_tier1_2017_2023.parquet")
    spc2_raw = pd.read_parquet(CACHE7E / "spc_official_2024_2025.parquet")
    spc_off = pd.concat([spc1_raw[["tor_id", "mag", "len", "wid", "yr"]], spc2_raw[["tor_id", "mag", "len", "wid", "yr"]]], ignore_index=True)
    spc_off = spc_off.drop_duplicates(subset=["tor_id"])
    spc_size_lookup = {
        "len": spc_off.set_index("tor_id")["len"].to_dict(),
        "wid": spc_off.set_index("tor_id")["wid"].to_dict(),
    }

    # Regional baseline physical sizes across ALL finalized 2017-2025 MS/AL/TN SPC tornadoes
    regional_baseline = {}
    spc_off["ef_label"] = [ef_bucket(m) for m in spc_off["mag"].to_numpy()]
    for ef in EF_ORDER:
        sub = spc_off[spc_off["ef_label"] == ef]
        regional_baseline[ef] = {
            "n_tornadoes": int(len(sub)),
            "len_mi": size_stats(sub["len"].to_numpy()),
            "wid_yd": size_stats(sub["wid"].to_numpy()),
        }

    # Tier 1 LOYO predictions (exact same code as step3_unified_phase8_eval.py)
    print("Loading Tier 1...", flush=True)
    df1 = s3.prep_df(pd.read_parquet(CACHE7B / "tracked_tier1_v7b.parquet"))
    f1 = np.load(BASE7D / "oof_fusion_tier1_v7d.npz", allow_pickle=True)
    s1_oof = np.load(BASE7D / "oof_spatial_tier1_v7d.npz", allow_pickle=True)
    b1 = np.load(CACHE7B / "oof_preds_tier1_v7b.npz", allow_pickle=True)
    p_tab1_raw = b1["p_p6"].astype(np.float64)
    p_fus1_ew = f1["p_fus_ewma"].astype(np.float64)
    z_tab1 = logit(np.clip(p_tab1_raw, 1e-4, 1.0 - 1e-4))
    z_sp1 = s1_oof["logit_sp"].astype(np.float64)
    df1["p_tab_raw"] = p_tab1_raw
    w_fr1 = s3.compute_causal_past1h_wfr(df1, "p_tab_raw", thr=0.14, lookback_s=3600.0)
    l_wfr1 = np.log1p(np.clip(100.0 * w_fr1, 0.0, 100.0))
    y1 = df1["y_any30"].to_numpy(int)
    yrs1 = df1["yr"].to_numpy(int)
    X1 = np.column_stack([z_tab1, z_sp1, l_wfr1])
    p_winfr1_raw = np.zeros(len(df1), dtype=np.float64)
    for vy in YEARS_T1:
        tr = yrs1 != vy; va = yrs1 == vy
        lr = LogisticRegression(C=0.5, solver="lbfgs", max_iter=500).fit(X1[tr], y1[tr])
        p_winfr1_raw[va] = lr.predict_proba(X1[va])[:, 1]
    p_winfr1_ew = ev7.apply_causal_ewma(df1, p_winfr1_raw, halflife_s=270.0)

    def apply_frozen_p8(df, preds):
        p_tr = preds["p_tab_raw"].astype(np.float64)
        z_t = logit(np.clip(p_tr, 1e-4, 1.0 - 1e-4))
        z_s = preds["z_sp"].astype(np.float64)
        tmp = df[["window_id", "ts_utc_s"]].copy()
        tmp["p_tab_raw"] = p_tr
        wfr = s3.compute_causal_past1h_wfr(tmp, "p_tab_raw", thr=0.14, lookback_s=3600.0)
        lwfr = np.log1p(np.clip(100.0 * wfr, 0.0, 100.0))
        lin = fc_p8["w_tab"] * z_t + fc_p8["w_sp"] * z_s + fc_p8["w_lfr14"] * lwfr + fc_p8["intercept"]
        return ev7.apply_causal_ewma(df, expit(lin), halflife_s=270.0)

    spc1 = r7e.prep_tor(spc1_raw)
    nws1 = gpd.read_parquet(CACHE7B / "nws_tor_polygons_2017_2023.parquet")
    for c in ["ts_issue", "ts_expire", "ts_init_issue", "ts_init_expire"]:
        nws1[c] = pd.to_datetime(nws1[c], utc=True)

    nws_all = gpd.read_parquet(CACHE7E / "nws" / "nws_tor_polygons_2024_2026.parquet")
    for c in ["ts_issue", "ts_expire", "ts_init_issue", "ts_init_expire"]:
        nws_all[c] = pd.to_datetime(nws_all[c], utc=True)

    print("Evaluating Tier 1 hits...", flush=True)
    tor1, hits1 = evaluate_cohort_hits(df1, p_fus1_ew, p_winfr1_ew, man7b["tier1_windows"], radars, spc1, nws1, dom, bundle["frozen_thresholds"], WINFR_THR_UNCON)
    tor1 = attach_spc_sizes(tor1, spc_size_lookup)

    print("Evaluating Tier 2 hits...", flush=True)
    df2 = s3.prep_df(pd.read_parquet(CACHE7E / "tracked_tier2_v7e.parquet"))
    p2 = np.load(CACHE7E / "preds_tier2_v7e.npz", allow_pickle=True)
    p2_w_ew = apply_frozen_p8(df2, p2)
    spc2 = r7e.prep_tor(spc2_raw)
    nws2 = nws_all[nws_all["year_q"].isin([2024, 2025])].copy()
    tor2, hits2 = evaluate_cohort_hits(df2, p2["p_fus_ewma"], p2_w_ew, man7b["tier2_windows"], radars, spc2, nws2, dom, bundle["frozen_thresholds"], WINFR_THR_UNCON)
    tor2 = attach_spc_sizes(tor2, spc_size_lookup)

    print("Evaluating Tier 3 hits...", flush=True)
    df3 = s3.prep_df(pd.read_parquet(CACHE7E / "tracked_tier3_v7e.parquet"))
    p3 = np.load(CACHE7E / "preds_tier3_v7e.npz", allow_pickle=True)
    p3_w_ew = apply_frozen_p8(df3, p3)
    spc3 = r7e.prep_tor(pd.read_parquet(CACHE7E / "spc_tier3_2025_2026.parquet"))
    nws3 = nws_all[nws_all["year_q"].isin([2025, 2026])].copy()
    tor3, hits3 = evaluate_cohort_hits(df3, p3["p_fus_ewma"], p3_w_ew, mt3["tier3_windows"], radars, spc3, nws3, dom, bundle["frozen_thresholds"], WINFR_THR_UNCON)
    tor3 = attach_spc_sizes(tor3, spc_size_lookup)

    print("Evaluating Combined OOS (Tier 2 + Tier 3) hits...", flush=True)
    df_c = pd.concat([df2, df3], ignore_index=True)
    pf_c = np.concatenate([p2["p_fus_ewma"], p3["p_fus_ewma"]])
    pw_c = np.concatenate([p2_w_ew, p3_w_ew])
    spc_c = pd.concat([spc2[spc2["yr"] == 2024], spc3], ignore_index=True)
    tor_c, hits_c = evaluate_cohort_hits(df_c, pf_c, pw_c, man7b["tier2_windows"] + mt3["tier3_windows"], radars, spc_c, nws_all, dom, bundle["frozen_thresholds"], WINFR_THR_UNCON)
    tor_c = attach_spc_sizes(tor_c, spc_size_lookup)

    # Cross-check exact POD / EF2+ POD against phase8_results.json!
    checks = []
    cohort_map = [
        ("tier1_all", "Tier 1 Nested LOYO (2017-2023, 54d)", tor1, hits1),
        ("tier2_oos", "Tier 2 OOS Outbreaks (2024-2025, 15d)", tor2, hits2),
        ("tier3_diagnostic_now_seen", "Tier 3 Diagnostic Now-Seen (2025-2026, 43d)", tor3, hits3),
        ("combined_oos", "Combined OOS (Tier 2 + Tier 3, 58d)", tor_c, hits_c),
    ]
    out_cohorts = {}
    for p8_key, label, tor_df, hits_d in cohort_map:
        ref = p8_res[p8_key]["summaries"]
        models_out = {}
        for mn in MODELS:
            bd = build_breakdown(tor_df, hits_d[mn])
            models_out[mn] = bd
            ref_pod = ref[mn]["pod_pt"]
            ref_ef2 = ref[mn]["ef2_pod"]
            pod_diff = abs(bd["pod"] - ref_pod)
            ef2_diff = abs(bd["ef2_plus"]["pod"] - ref_ef2) if ref_ef2 is not None else 0.0
            checks.append({
                "cohort": p8_key, "model": mn,
                "computed_pod": bd["pod"], "phase8_pod": ref_pod, "pod_diff": round(pod_diff, 5),
                "computed_ef2": bd["ef2_plus"]["pod"], "phase8_ef2": ref_ef2, "ef2_diff": round(ef2_diff, 5),
                "exact_match": (pod_diff <= 0.0005 and ef2_diff <= 0.0005),
            })
            assert pod_diff <= 0.0005, f"POD mismatch on {p8_key} {mn}: {bd['pod']} vs {ref_pod}"
            assert ef2_diff <= 0.0005, f"EF2+ mismatch on {p8_key} {mn}: {bd['ef2_plus']['pod']} vs {ref_ef2}"
        out_cohorts[p8_key] = {
            "label": label,
            "n_tornadoes": int(len(tor_df)),
            "n_ef2_plus": int((tor_df["mag"] >= 2).sum()),
            "n_with_path_data": int(tor_df["has_path_data"].sum()),
            "n_2026_prelim_no_path_data": int(tor_df["is_2026_prelim"].sum()),
            "ef_distribution": {ef: int((tor_df["ef_label"] == ef).sum()) for ef in EF_ORDER},
            "models": models_out,
        }

    # Tier 3 year split (2025 finalized vs 2026 prelim)
    t3_yr_split = {}
    for yr in [2025, 2026]:
        sel = (tor3["yr"].to_numpy(int) == yr)
        t3_yr_split[str(yr)] = {
            "n_tornadoes": int(sel.sum()),
            "has_finalized_path_data": bool(yr == 2025),
            "models": {mn: build_breakdown(tor3.loc[sel].reset_index(drop=True), hits3[mn][sel]) for mn in MODELS},
        }

    audit = {
        "generated_by": "torcast_v2_phase8/compute_missed_tornado_sizes.py",
        "phase8_manifest_sha256": p8_res["phase8_manifest_sha256"],
        "models_audited": MODELS,
        "path_data_provenance": {
            "2017_2023": "spc_tier1_2017_2023.parquet (finalized SPC archive, len in miles, wid in yards)",
            "2024_2025": "spc_official_2024_2025.parquet (finalized SPC archive, len in miles, wid in yards)",
            "tier3_2025": "Joined by tor_id to spc_official_2024_2025.parquet (finalized len/wid)",
            "tier3_2026": "Official SPC filtered daily storm reports (filtered_torn.csv); preliminary EF ratings parsed from survey comments; NO finalized len/wid available — excluded from median/IQR statistics",
        },
        "verification_vs_phase8_results_json": checks,
        "regional_spc_2017_2025_baseline": regional_baseline,
        "cohorts": out_cohorts,
        "tier3_year_split": t3_yr_split,
        "runtime_s": round(time.time() - t0, 1),
    }

    out_path = OUT8 / "missed_tornado_size_audit.json"
    out_path.write_text(json.dumps(audit, indent=2) + "\n")
    print(f"WROTE {out_path} in {audit['runtime_s']}s (ALL {len(checks)} POD/EF2+ checks PASSED!)", flush=True)

    for ck, cv in out_cohorts.items():
        print(f"\n=== {cv['label']} (n={cv['n_tornadoes']}, EF2+={cv['n_ef2_plus']}, path_data={cv['n_with_path_data']}, 2026_no_path={cv['n_2026_prelim_no_path_data']}) ===")
        for mn in MODELS:
            m = cv["models"][mn]
            ef_str = " | ".join(f"{ef}:{m['by_ef'][ef]['hits']}/{m['by_ef'][ef]['total']}(miss={m['by_ef'][ef]['misses']})" for ef in EF_ORDER if m['by_ef'][ef]['total'] > 0)
            ml = m["all_misses_len_mi"]
            mw = m["all_misses_wid_yd"]
            print(f"  {mn:20s} HIT={m['hits']:3d} MISS={m['misses']:3d} POD={m['pod']:.3f} EF2+={m['ef2_plus']['hits']}/{m['ef2_plus']['total']} | {ef_str}")
            print(f"                       MissLen(n={ml['n']}): med={ml['median']} mi (IQR {ml['p25']}-{ml['p75']}) | MissWid(n={mw['n']}): med={mw['median']} yd (IQR {mw['p25']}-{mw['p75']})")

if __name__ == "__main__":
    main()
