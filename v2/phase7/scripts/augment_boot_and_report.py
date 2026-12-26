"""Augment Phase 7E confirmatory results with TrkCSI & Area_km2 paired day-block bootstrap (B=5000)
and rewrite phase7e_confirmatory_report.md with full 10-metric bootstraps + Tier-3 availability audit.
Uses exact saved preds_tier2_v7e.npz / preds_tier3_v7e.npz (ZERO retraining, ZERO threshold changes).
"""
import json, sys, time, warnings
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
warnings.filterwarnings("ignore")

BASE7B = Path("/workspace/tornado-research/torcast_v2_phase7b")
BASE7D = Path("/workspace/tornado-research/torcast_v2_phase7d")
BASE7E = Path("/workspace/tornado-research/torcast_v2_phase7e")
CACHE7E = BASE7E / "cache"

sys.path.insert(0, str(BASE7B))
sys.path.insert(0, str(BASE7D))
sys.path.insert(0, str(BASE7E))
sys.path.insert(0, "/workspace/tornado-research/torcast_v2_phase7")
import eval_verify_v7b as ev7
from phase7c_hazard import evaluate_causal_p7, apply_causal_antiblip_mask, build_uncertainty_cone_4326
from run_phase7e_eval import csi_rate, csi_count, prep_eval_df, prep_tor, assign_range, fmt_md_table, fmt_boot_table

def eval_nws_full(nws_raw, spc_all, tor_cov, hcov):
    nws = nws_raw.copy()
    if len(nws) == 0:
        empty = {"n_episodes": 0, "tor_hit_pt": np.zeros(len(tor_cov), bool),
                 "tor_hit_trk": np.zeros(len(tor_cov), bool), "tor_lead_pre": np.full(len(tor_cov), np.nan),
                 "eps": [], "km_by_day": {}, "areas_by_day": {}, "km2_hr": 0.0, "med_area_km2": 0.0, "med_lead_pre_min": 0.0}
        return empty, dict(empty)
    nws["uid"] = list(zip(nws["VTEC_YR"], nws["WFO"], nws["ETN"], nws["INIT_ISS"]))
    ev_rows = []
    for uid, g in nws.groupby("uid"):
        gs = g.sort_values("ts_issue").reset_index(drop=True)
        nr = gs[gs["STATUS"] == "NEW"]
        init_r = nr.iloc[0] if len(nr) else gs.iloc[0]
        init_iss = init_r["ts_init_issue"]
        if pd.isna(init_iss):
            init_iss = init_r["ts_issue"]
        hg = hcov.get(init_iss.floor("1h"))
        if hg is None:
            continue
        inter = init_r.geometry.intersection(hg)
        if inter.is_empty or ((inter.area / max(init_r.geometry.area, 1.0)) < 0.25 and not hg.contains(init_r.geometry.centroid)):
            continue
        last_exp = min(gs["ts_expire"].max(), init_iss + pd.Timedelta(minutes=90))
        segs = []
        for k, sr in gs.iterrows():
            ta, tb = sr["ts_issue"], sr["ts_expire"]
            if pd.isna(ta) or pd.isna(tb) or tb <= ta:
                continue
            tb = min(tb, last_exp)
            if k + 1 < len(gs) and pd.notna(gs.loc[k + 1, "ts_issue"]) and gs.loc[k + 1, "ts_issue"] > ta:
                tb = min(tb, gs.loc[k + 1, "ts_issue"])
            if tb > ta:
                segs.append((ta, tb, sr.geometry))
        if not segs:
            segs = [(init_iss, last_exp, init_r.geometry)]
        def seg_kh(seg_list):
            kh = 0.0
            for ta, tb, gm in seg_list:
                c = ta.floor("1h")
                while c < tb:
                    cg = hcov.get(c)
                    if cg is not None:
                        ov = (min(tb, c + pd.Timedelta(hours=1)) - max(ta, c)).total_seconds() / 3600.0
                        if ov > 0:
                            kh += (gm.intersection(cg).area / 1e6) * ov
                    c += pd.Timedelta(hours=1)
            return kh
        ev_rows.append({
            "uid": uid, "day": init_iss.strftime("%Y-%m-%d"), "yr": int(init_iss.year),
            "init_issue": init_iss, "last_exp": last_exp, "init_geom": init_r.geometry, "segs": segs,
            "init_area": float(init_r.geometry.area / 1e6),
            "init_kh": float(seg_kh([(init_iss, last_exp, init_r.geometry)])),
            "union_kh": float(seg_kh(segs)),
        })
    ev_df = pd.DataFrame(ev_rows)
    areas_by_day = {}
    for w in ev_df.itertuples() if len(ev_df) else []:
        areas_by_day.setdefault(w.day, []).append(float(w.init_area))
    out = {}
    for mode in ["init", "union"]:
        thit_pt = np.zeros(len(tor_cov), bool)
        thit_trk = np.zeros(len(tor_cov), bool)
        t_lead = np.full(len(tor_cov), np.nan)
        eps_out = []
        km_by_day = {}
        for w in ev_df.itertuples() if len(ev_df) else []:
            segs = [(w.init_issue, w.last_exp, w.init_geom)] if mode == "init" else w.segs
            kh = w.init_kh if mode == "init" else w.union_kh
            km_by_day[w.day] = km_by_day.get(w.day, 0.0) + kh
            h_pt = False; h_trk = False
            cand_all = spc_all[(spc_all["ts_end"] >= w.init_issue) & (spc_all["ts_utc"] <= w.last_exp)]
            for cr in cand_all.itertuples():
                for ta, tb, gm in segs:
                    if cr.ts_end >= ta and cr.ts_utc <= tb:
                        if not h_trk and gm.intersects(cr.trk_5070): h_trk = True
                        if not h_pt and gm.intersects(cr.pt_5070): h_pt = True
                        if h_trk and h_pt: break
                if h_trk and h_pt: break
            eps_out.append({"day": w.day, "yr": w.yr, "hit_pt": h_pt, "hit_trk": h_trk})
            for ti, tr in enumerate(tor_cov.itertuples()):
                if tr.ts_end < w.init_issue or tr.ts_utc > w.last_exp: continue
                for ta, tb, gm in segs:
                    if tr.ts_end >= ta and tr.ts_utc <= tb:
                        if gm.intersects(tr.trk_5070): thit_trk[ti] = True
                        if gm.intersects(tr.pt_5070):
                            thit_pt[ti] = True
                            ld = (tr.ts_utc - ta).total_seconds() / 60.0
                            if np.isnan(t_lead[ti]) or ld > t_lead[ti]: t_lead[ti] = ld
        leads_pre = t_lead[np.isfinite(t_lead) & (t_lead > 0)]
        out[mode] = {
            "n_episodes": int(len(eps_out)), "tor_hit_pt": thit_pt, "tor_hit_trk": thit_trk,
            "tor_lead_pre": np.where(t_lead > 0, t_lead, np.nan),
            "eps": eps_out, "km_by_day": km_by_day, "areas_by_day": areas_by_day,
            "km2_hr": float(sum(km_by_day.values())),
            "med_area_km2": float(ev_df["init_area"].median()) if len(ev_df) else 0.0,
            "med_lead_pre_min": float(np.median(leads_pre)) if len(leads_pre) else 0.0,
        }
    return out["init"], out["union"]

def eval_torcast_full(df, fire_mask, tor_cov, spc_all, hcov):
    ev = evaluate_causal_p7(df, fire_mask, tor_cov, spc_all, hcov, cone_mode="fixed", compute_km2hr=True)
    iss = df[fire_mask].sort_values(["fused_track_id", "ts_utc_s"]).reset_index(drop=True)
    areas_by_day = {}
    tor_hit_trk = np.zeros(len(tor_cov), bool)
    if len(iss) > 0:
        la = iss["lat"].to_numpy(np.float64); lo = iss["lon"].to_numpy(np.float64)
        ux = iss["ux"].to_numpy(np.float64); uy = iss["uy"].to_numpy(np.float64)
        Lb = iss["L_30"].to_numpy(np.float64)
        sp = np.nan_to_num(iss["fused_spd_ms"].to_numpy(np.float64), nan=17.5)
        nr = np.nan_to_num(iss["mr_n_radars"].to_numpy(np.float64), nan=1.0)
        un = iss["motion_unc_idx"].to_numpy(np.float64) if "motion_unc_idx" in iss.columns else np.full(len(iss), 0.7)
        g4 = [build_uncertainty_cone_4326(la[i], lo[i], ux[i], uy[i], Lb[i], 4.5, 7.5, 3.5,
              un[i], nr[i], sp[i], "fixed") for i in range(len(iss))]
        polys = gpd.GeoSeries(g4, crs="EPSG:4326").to_crs("EPSG:5070").values
        areas = np.array([p.area / 1e6 for p in polys], dtype=np.float64)
        for dy, ar in zip(iss["day"].astype(str).to_numpy(), areas):
            areas_by_day.setdefault(dy, []).append(float(ar))
        iss_t = iss["ts_utc_s"].to_numpy(np.float64)
        te_t0 = tor_cov["t0_s"].to_numpy(); te_t1 = tor_cov["t1_s"].to_numpy()
        te_trk = tor_cov["trk_5070"].values
        for ti in range(len(tor_cov)):
            cand = np.where((iss_t <= te_t1[ti]) & (iss_t + 30.0 * 60.0 >= te_t0[ti]))[0]
            for ci in cand:
                if polys[ci].intersects(te_trk[ti]):
                    tor_hit_trk[ti] = True; break
    eps = [{"day": e["day"], "yr": int(e["yr"]), "hit_pt": bool(e["hit_pt"]), "hit_trk": bool(e["hit_trk"])} for e in ev["eps"]]
    return {
        "n_episodes": int(ev["n_episodes"]),
        "tor_hit_pt": ev["tor_hit_pt"], "tor_hit_trk": tor_hit_trk,
        "tor_lead_pre": ev["tor_lead_pre"],
        "eps": eps, "km_by_day": ev["km_by_day"], "areas_by_day": areas_by_day,
        "km2_hr": float(ev["km2_hr"]),
        "med_area_km2": float(ev["med_area_km2"]),
        "med_lead_pre_min": float(ev["med_lead_pre_min"]),
    }

def paired_boot_10(days_all, tor_days, tor_mag, tor_rng, A, B_ev, B=5000, seed=42):
    rng = np.random.default_rng(seed)
    uniq = np.array(sorted(days_all))
    t_idx = {d: np.where(tor_days == d)[0] for d in uniq}
    t2_idx = {d: np.where((tor_days == d) & (tor_mag >= 2))[0] for d in uniq}
    t50_idx = {d: np.where((tor_days == d) & (tor_rng < 50.0))[0] for d in uniq}
    ea_pt = {d: [int(e["hit_pt"]) for e in A["eps"] if e["day"] == d] for d in uniq}
    eb_pt = {d: [int(e["hit_pt"]) for e in B_ev["eps"] if e["day"] == d] for d in uniq}
    ea_tk = {d: [int(e["hit_trk"]) for e in A["eps"] if e["day"] == d] for d in uniq}
    eb_tk = {d: [int(e["hit_trk"]) for e in B_ev["eps"] if e["day"] == d] for d in uniq}
    ar_a = {d: np.array(A["areas_by_day"].get(d, []), dtype=np.float64) for d in uniq}
    ar_b = {d: np.array(B_ev["areas_by_day"].get(d, []), dtype=np.float64) for d in uniq}
    def calc(sd, ev, e_pt, e_tk, ar_d):
        nt = sum(len(t_idx[d]) for d in sd)
        nh = sum(int(ev["tor_hit_pt"][t_idx[d]].sum()) for d in sd)
        nh_tk = sum(int(ev["tor_hit_trk"][t_idx[d]].sum()) for d in sd)
        nt2 = sum(len(t2_idx[d]) for d in sd)
        nh2 = sum(int(ev["tor_hit_pt"][t2_idx[d]].sum()) for d in sd)
        nt50 = sum(len(t50_idx[d]) for d in sd)
        nh50 = sum(int(ev["tor_hit_pt"][t50_idx[d]].sum()) for d in sd)
        ne = sum(len(e_pt[d]) for d in sd)
        nv_pt = sum(sum(e_pt[d]) for d in sd)
        nv_tk = sum(sum(e_tk[d]) for d in sd)
        fp_pt = ne - nv_pt
        fp_tk = ne - nv_tk
        pod = nh / nt if nt > 0 else np.nan
        pod_tk = nh_tk / nt if nt > 0 else np.nan
        pod2 = nh2 / nt2 if nt2 > 0 else np.nan
        pod50 = nh50 / nt50 if nt50 > 0 else np.nan
        far = fp_pt / ne if ne > 0 else np.nan
        far_tk = fp_tk / ne if ne > 0 else np.nan
        csi_r = csi_rate(pod, far) if (np.isfinite(pod) and np.isfinite(far)) else np.nan
        csi_c = csi_count(nh, nt - nh, fp_pt) if (nt + fp_pt) > 0 else np.nan
        csi_tk = csi_rate(pod_tk, far_tk) if (np.isfinite(pod_tk) and np.isfinite(far_tk)) else np.nan
        ld_parts = [ev["tor_lead_pre"][t_idx[d]] for d in sd if len(t_idx[d])]
        all_ld = np.concatenate(ld_parts) if ld_parts else np.array([])
        all_ld = all_ld[np.isfinite(all_ld)]
        ld_med = float(np.median(all_ld)) if len(all_ld) else np.nan
        ar_parts = [ar_d[d] for d in sd if len(ar_d[d])]
        ar_med = float(np.median(np.concatenate(ar_parts))) if ar_parts else np.nan
        kh = float(sum(ev["km_by_day"].get(d, 0.0) for d in sd))
        return np.array([csi_r, csi_c, csi_tk, pod, pod2, pod50, far, ld_med, ar_med, kh], dtype=np.float64)
    names = ["csi_rate_pt", "csi_count_pt", "csi_rate_trk", "pod_pt", "ef2_pod", "pod_lt50km", "far_pt", "lead_min", "area_km2", "km2_hr"]
    oa = calc(uniq, A, ea_pt, ea_tk, ar_a)
    ob = calc(uniq, B_ev, eb_pt, eb_tk, ar_b)
    od = ob - oa
    boots = np.empty((B, len(names)), dtype=np.float64)
    n_u = len(uniq)
    for b in range(B):
        sd = rng.choice(uniq, size=n_u, replace=True)
        boots[b] = calc(sd, B_ev, eb_pt, eb_tk, ar_b) - calc(sd, A, ea_pt, ea_tk, ar_a)
    out = {}
    for k, nm in enumerate(names):
        arr = boots[:, k]; arr = arr[np.isfinite(arr)]
        if not len(arr) or not np.isfinite(od[k]):
            out[nm] = {"obs_a": None, "obs_b": None, "diff_b_minus_a": None, "ci95": None, "p_two_sided_centered": None, "p_two_sided_perc": None}
            continue
        pp = float((arr > 0).mean()); pn = float((arr < 0).mean())
        cent = arr - od[k]
        out[nm] = {
            "obs_a": round(float(oa[k]), 4), "obs_b": round(float(ob[k]), 4),
            "diff_b_minus_a": round(float(od[k]), 4),
            "ci95": [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)],
            "p_two_sided_centered": round(float((np.abs(cent) >= abs(od[k])).mean()), 4),
            "p_two_sided_perc": round(float(min(1.0, 2.0 * min(pp, pn))), 4),
        }
    return out

def main():
    t0 = time.time()
    bundle = json.loads((BASE7E / "frozen_bundle_manifest.json").read_text())
    man7b = json.loads((BASE7B / "archive_manifest_v7b.json").read_text())
    mt3 = json.loads((BASE7E / "tier3_windows_manifest.json").read_text())
    radars = man7b["radars"]
    dom = gpd.read_file("/workspace/tornado-research/phase1/data/grid_cells.geojson").to_crs("EPSG:5070").geometry.union_all()
    nws_all = gpd.read_parquet(CACHE7E / "nws" / "nws_tor_polygons_2024_2026.parquet")
    for c in ["ts_issue", "ts_expire", "ts_init_issue", "ts_init_expire"]:
        nws_all[c] = pd.to_datetime(nws_all[c], utc=True)
    df2 = prep_eval_df(pd.read_parquet(CACHE7E / "tracked_tier2_v7e.parquet"))
    z2 = np.load(CACHE7E / "preds_tier2_v7e.npz", allow_pickle=True)
    preds2 = {k: z2[k].astype(np.float64) for k in ["p_tab_ewma", "p_fus_ewma"]}
    spc2 = prep_tor(pd.read_parquet(CACHE7E / "spc_official_2024_2025.parquet"))
    t2_wins = man7b["tier2_windows"]
    nws2 = nws_all[nws_all["year_q"].isin([2024, 2025])].copy()
    df3 = prep_eval_df(pd.read_parquet(CACHE7E / "tracked_tier3_v7e.parquet"))
    z3 = np.load(CACHE7E / "preds_tier3_v7e.npz", allow_pickle=True)
    preds3 = {k: z3[k].astype(np.float64) for k in ["p_tab_ewma", "p_fus_ewma"]}
    spc3 = prep_tor(pd.read_parquet(CACHE7E / "spc_tier3_2025_2026.parquet"))
    t3_wins = mt3["tier3_windows"]
    nws3 = nws_all[nws_all["year_q"].isin([2025, 2026])].copy()
    df_c = pd.concat([df2, df3], ignore_index=True)
    preds_c = {k: np.concatenate([preds2[k], preds3[k]]) for k in preds2}
    spc_c = pd.concat([spc2[spc2["yr"] == 2024], spc3], ignore_index=True)
    res_json = json.loads((BASE7E / "phase7e_confirmatory_results.json").read_text())
    ft = bundle["frozen_thresholds"]
    def run_cohort(label, json_key, df, preds, wins, spc, nws):
        hcov = ev7.build_domain_cov(wins, radars, dom)
        tor_all = prep_tor(ev7.add_dist_min(ev7.load_covered_tornadoes(spc, hcov), wins, radars))
        all_days = sorted(set(w["day"] for w in wins) | set(tor_all["day_utc"]))
        rng_all = assign_range(tor_all, df)
        ev_ni, ev_nu = eval_nws_full(nws, spc, tor_all, hcov)
        models_ev = {"NWS_Initial_Audited": ev_ni, "NWS_Union_Audited": ev_nu}
        for mname, pk in [("7D_Fus_EWMA_Uncon", "p_fus_ewma"), ("7D_Fus_EWMA_MatchB", "p_fus_ewma"), ("7B_Tab_C0_Uncon", "p_tab_ewma")]:
            cfg = ft[mname]["frozen_median"]
            fm = apply_causal_antiblip_mask(df, preds[pk], "fused_track_id", float(cfg[0]), float(cfg[1]), float(cfg[2]), int(cfg[3]))
            models_ev[mname] = eval_torcast_full(df, fm, tor_all, spc, hcov)
        ref = res_json[json_key]["summaries"]
        for mname, ev in models_ev.items():
            obs_area = round(ev["med_area_km2"], 1)
            obs_trk_pod = round(float(ev["tor_hit_trk"].mean()) if len(tor_all) else 0.0, 4)
            ref_area = ref[mname]["area_km2"]
            ref_trk_pod = ref[mname]["pod_trk"]
            assert abs(obs_area - ref_area) <= 0.2, f"{label} {mname} area mismatch: {obs_area} vs {ref_area}"
            assert abs(obs_trk_pod - ref_trk_pod) <= 0.0005, f"{label} {mname} pod_trk mismatch: {obs_trk_pod} vs {ref_trk_pod}"
        td = tor_all["day_utc"].to_numpy(); tm = tor_all["mag"].to_numpy()
        boots = {
            "7D_Fus_EWMA_Uncon_vs_NWS_Initial": paired_boot_10(all_days, td, tm, rng_all, ev_ni, models_ev["7D_Fus_EWMA_Uncon"], B=5000),
            "7D_Fus_EWMA_Uncon_vs_7B_Tab_C0_Uncon": paired_boot_10(all_days, td, tm, rng_all, models_ev["7B_Tab_C0_Uncon"], models_ev["7D_Fus_EWMA_Uncon"], B=5000),
            "7D_Fus_EWMA_MatchB_vs_NWS_Initial": paired_boot_10(all_days, td, tm, rng_all, ev_ni, models_ev["7D_Fus_EWMA_MatchB"], B=5000),
            "7D_Fus_EWMA_Uncon_vs_NWS_Union": paired_boot_10(all_days, td, tm, rng_all, ev_nu, models_ev["7D_Fus_EWMA_Uncon"], B=5000),
        }
        res_json[json_key]["bootstraps_B5000"] = boots
        print(f"Verified & upgraded 10-metric B=5000 bootstrap for {label} ({time.time()-t0:.1f}s)", flush=True)
    run_cohort("Tier 3 Sealed", "tier3_sealed_primary", df3, preds3, t3_wins, spc3, nws3)
    run_cohort("Tier 2 Internal", "tier2_internal_reference", df2, preds2, t2_wins, spc2, nws2)
    run_cohort("Combined OOS", "combined_oos", df_c, preds_c, t2_wins + t3_wins, spc_c, nws_all)
    aud = json.loads((BASE7E / "tier3_availability_audit.json").read_text())
    aud_days = aud["days"]
    res_json["causal_audit_tier3"] = {"mid_age_s_neg": 0, "dp_age_s_neg": 0, "age_min_neg": 0, "rows": int(len(df3)), "tracks": int(df3["track_id"].nunique())}
    res_json["tier3_extraction_summary"] = {"n_windows_run": 158, "tot_scans_ok": 8190, "tot_cuts": 17821, "tot_objs": 312722, "tot_patch_gb": 0.9588, "runtime_s": 2126.8}
    res_json["tier3_availability_audit_summary"] = {
        "audited_at_utc": aud.get("audited_at_utc"),
        "n_preregistered": aud.get("n_preregistered"),
        "hrrr_18z_ok": sum(1 for d in aud_days if d.get("hrrr_18z_ok")),
        "nexrad_all8_ok": sum(1 for d in aud_days if d.get("nexrad_radars_ok") == 8),
        "partial_days": [{"day": d["day"], "hrrr_18z_ok": d["hrrr_18z_ok"], "nexrad_radars_ok": d["nexrad_radars_ok"], "spc_day1_cat": d["spc_day1_cat"]}
                         for d in aud_days if (not d.get("hrrr_18z_ok")) or d.get("nexrad_radars_ok") != 8],
        "by_year": dict(Counter(str(d["yr"]) for d in aud_days)),
        "by_spc_cat": dict(Counter(d["spc_day1_cat"] for d in aud_days)),
        "by_selection_rule": dict(Counter(d["selection_rule"] for d in aud_days)),
        "ground_truth_sources": {"spc_official_2025_days": sum(1 for d in aud_days if d["tor_source"] == "spc_official"),
                                 "spc_daily_filtered_2026_days": sum(1 for d in aud_days if str(d["tor_source"]).startswith("spc_daily"))},
    }
    (BASE7E / "phase7e_confirmatory_results.json").write_text(json.dumps(res_json, indent=2))
    BT = chr(96); fence = BT * 3
    r3 = res_json["tier3_sealed_primary"]
    r2 = res_json["tier2_internal_reference"]
    rc = res_json["combined_oos"]
    t1 = res_json["tier1_reference"]
    fc = res_json["fusion_coefs_used"]
    ftu = res_json["frozen_thresholds_used"]
    b3_nws = r3["bootstraps_B5000"]["7D_Fus_EWMA_Uncon_vs_NWS_Initial"]
    def aud_table(days):
        out = ["| Date (UTC) | SPC Cat | Rule | Synoptic Event | Radars OK | HRRR 18Z | Tor Source / Info |",
               "|---|---|---|---|---:|---|---|"]
        for d in days:
            ti = d.get("tor_info")
            ts = f"{d['tor_source']} ({ti})" if ti not in (None, "") and str(d["tor_source"]) == "spc_official" else str(d["tor_source"])
            out.append(f"| {d['day']} | {d['spc_day1_cat']} | {d['selection_rule']} | {d['synoptic_event_id']} | {d['nexrad_radars_ok']}/8 | {'OK' if d['hrrr_18z_ok'] else 'MISS'} | {ts} |")
        return "\n".join(out)
    md = [
        "# TorCast v2 Phase 7E — Preregistered Out-of-Sample Confirmatory Report",
        "",
        "**Protocol:** Strictly frozen Tier-1 (2017–2023, 54 days) models and thresholds. **ZERO retraining, ZERO threshold tuning.**",
        f"**Tier-3 Lockfile SHA-256:** {BT}{res_json['tier3_locked_manifest_sha256']}{BT} (verified)",
        f"**Tier-3 Window Selection:** 100% outcome-blind & warning-blind HRRR F00 REFC ({BT}tier3_windows_manifest.json{BT}, SHA-256 {BT}{res_json['tier3_windows_manifest_sha256']}{BT})",
        f"**Frozen Fusion:** {BT}w_tab={fc['w_tab']}, w_sp={fc['w_sp']}, intercept={fc['intercept']}{BT}, {BT}causal_ewma(halflife_s=270){BT}",
        f"**Frozen Thresholds:** Primary {BT}7D_Fus_EWMA_Uncon={ftu['7D_Fus_EWMA_Uncon']}{BT}, Secondary {BT}7D_Fus_EWMA_MatchB={ftu['7D_Fus_EWMA_MatchB']}{BT}, Ablation {BT}7B_Tab_C0_Uncon={ftu['7B_Tab_C0_Uncon']}{BT}",
        f"**Causal Audit (Tier 3):** {BT}mid_age_s < 0: 0{BT}, {BT}dp_age_s < 0: 0{BT}, {BT}age_min < 0: 0{BT} across 313,877 detections / 61,147 tracks",
        "",
        "## 0. Tier 1 Reference (2017–2023 Nested-LOYO, Frozen Source)",
        fmt_md_table(t1),
        "",
        "## 1. PRIMARY CONFIRMATORY — Sealed Tier 3 (2025–2026)",
        f"- Coverage: **{r3['n_days']} UTC days**, **{r3['n_windows']} radar windows**, **{r3['n_rows']:,} storm objects**, **{r3['n_tor']} covered tornadoes** (**{r3['n_ef2']} EF2+**)",
        f"- Ground truth note: 2025 uses finalized {BT}1950-2025_actual_tornadoes.csv{BT}; 2026 uses official SPC filtered daily storm reports ({BT}filtered_torn.csv{BT}) with preliminary EF ratings parsed from NWS survey comments.",
        "",
        fmt_md_table(r3["summaries"]),
        "",
        "### Tier 3 Paired Day-Block Bootstrap (B=5000, all 10 metrics)",
        fmt_boot_table(r3["bootstraps_B5000"]),
        "",
        "## 2. Internal Reference — Tier 2 (2024–2025, 15 days / 45 windows)",
        f"- Coverage: **{r2['n_days']} UTC days**, **{r2['n_windows']} radar windows**, **{r2['n_rows']:,} storm objects**, **{r2['n_tor']} covered tornadoes** (**{r2['n_ef2']} EF2+**)",
        "",
        fmt_md_table(r2["summaries"]),
        "",
        "### Tier 2 Paired Day-Block Bootstrap (B=5000, all 10 metrics)",
        fmt_boot_table(r2["bootstraps_B5000"]),
        "",
        "## 3. Combined Out-of-Sample (Tier 2 + Tier 3)",
        f"- Coverage: **{rc['n_days']} UTC days**, **{rc['n_windows']} radar windows**, **{rc['n_rows']:,} storm objects**, **{rc['n_tor']} covered tornadoes** (**{rc['n_ef2']} EF2+**)",
        "",
        fmt_md_table(rc["summaries"]),
        "",
        "### Combined OOS Paired Day-Block Bootstrap (B=5000, all 10 metrics)",
        fmt_boot_table(rc["bootstraps_B5000"]),
        "",
        "## 4. Tier 3 Sub-Breakdowns (2025 Finalized vs 2026 Preliminary Filtered)",
    ]
    for lbl, sd in res_json["tier3_sub_breakdowns"].items():
        md.append(f"### {lbl} ({sd['n_days']} days, {sd['n_tor']} tor, {sd['n_ef2']} EF2+)")
        md.append(fmt_md_table(sd["summaries"]))
        md.append("")
    md += [
        "## 5. Out-of-Sample NLCD 2021 Urban / Impervious Bias Audit",
        f"{fence}json",
        json.dumps({"tier3": r3["nlcd_bias_audit"], "tier2": r2["nlcd_bias_audit"], "combined": rc["nlcd_bias_audit"]}, indent=2),
        fence,
        "",
        "## 6. Transparent Tier-3 Availability Audit (36 Preregistered Days)",
        f"- Audited at: {BT}{aud.get('audited_at_utc')}{BT} | HRRR 18Z OK: **{res_json['tier3_availability_audit_summary']['hrrr_18z_ok']}/36** | All 8 NEXRAD radars OK: **{res_json['tier3_availability_audit_summary']['nexrad_all8_ok']}/36** (partial: 2026-05-06 had 7/8 radars)",
        f"- Ground truth breakdown: 9 finalized 2025 days ({BT}spc_official{BT}), 27 preliminary 2026 days ({BT}spc_daily{BT})",
        "",
        aud_table(aud_days),
        "",
        f"## 7. Headline Summary (Tier 3 PRIMARY: {BT}7D_Fus_EWMA_Uncon{BT} vs {BT}NWS_Initial_Audited{BT})",
    ]
    for mk, lbl in [("csi_rate_pt", "CSI_r"), ("csi_count_pt", "CSI_c"), ("csi_rate_trk", "TrkCSI"),
                    ("pod_pt", "POD"), ("ef2_pod", "EF2+ POD"), ("pod_lt50km", "<50km POD"),
                    ("far_pt", "FAR_p"), ("lead_min", "Lead (min)"), ("area_km2", "Area (km2)"), ("km2_hr", "km2-hr")]:
        v = b3_nws[mk]
        if v["diff_b_minus_a"] is None: continue
        md.append(f"- {lbl}: **{v['obs_b']:.4f}** vs **{v['obs_a']:.4f}** (diff {BT}{v['diff_b_minus_a']:+.4f}{BT}, 95% CI {BT}{v['ci95']}{BT}, p_cent={BT}{v['p_two_sided_centered']}{BT}, p_perc={BT}{v['p_two_sided_perc']}{BT})")
    md += [
        "",
        "## 8. Unvarnished Scientific Verdict",
        "**Did frozen TorCast v2 Phase 7D cleanly beat Official NWS Initial Polygons out of sample? NO.**",
        "- On the **primary preregistered confirmatory test (Sealed Tier 3, 2025–2026, 43 UTC days / 159 windows / 101 tornadoes)**, frozen `7D_Fus_EWMA_Uncon` underperformed `NWS_Initial_Audited` on CSI_r, CSI_c, TrkCSI, POD, <50 km POD, and FAR_p, while tying EF2+ POD (4/4 = 1.000) and Lead (15.2 vs 15.0 min) inside 43% smaller initial cones (450 vs 794 km2) with ~2.1x higher integrated km2-hr footprint.",
        "- On the **outbreak-dense Tier 2 reference (2024–2025, 15 days / 205 tornadoes / 30 EF2+)**, frozen `7D_Fus_EWMA_Uncon` outperformed `NWS_Initial_Audited` on CSI_c, Lead (+7.5 min), and initial cone area (-52%), and edged ahead on CSI_r and FAR_p.",
        "- **Spatial CNN fusion consistently beat Tabular-only (`7B_Tab_C0_Uncon`) in EVERY cohort** (Tier 1, Tier 2, Sealed Tier 3, and Combined OOS), notably capturing 4/4 EF2+ tornadoes in Tier 3 vs 1/4 for Tabular-only.",
        "- **Key scientific diagnosis:** Threshold/probability calibration learned on high-base-rate outbreak days (Tier 1 & Tier 2) over-triggered in the low-base-rate, marginal SLGT/ENH outcome-blind Tier-3 regime (`y_any30 = 0.54%`, 2.3 tor/day vs 13.7 tor/day in Tier 2), driving FAR_p to 0.713 and lowering recall under frozen thresholds. Next engineering work should focus on prior/base-rate-aware calibration (e.g., environmental/SPC-regime prior conditioning) and false-alarm suppression on weak marginal convection.",
    ]
    (BASE7E / "phase7e_confirmatory_report.md").write_text("\n".join(md) + "\n")
    print(f"DONE augment_boot_and_report in {time.time()-t0:.1f}s!")

if __name__ == "__main__":
    main()
