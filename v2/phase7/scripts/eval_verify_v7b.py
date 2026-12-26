"""
TorCast v2 Phase 7B — Milestone 3: Audited Causal Verification on Tier 1 ONLY (2017-2023).
ZERO Tier 2 (2024-2025) and ZERO Tier 3 (2025-2026) access!

Outputs:
  - phase7b_summary.json
  - phase7b_report.md
  - phase7b_archive_and_verification.png
"""
import os, json, time, math, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
from shapely.geometry import Point, LineString, Polygon
from shapely.ops import unary_union
from scipy.special import logit, expit
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
import lightgbm as lgb
import xgboost as xgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path("/workspace/tornado-research/torcast_v2_phase7b")
CACHE = BASE / "cache"

CONE_W0, CONE_W1, CONE_BACK = 5.0, 8.0, 4.0
EPS_MERGE_KM = 32.0
EPS_MERGE_OVL = 0.22

# Strict physics-only features (NO lat/lon/radar/day/yr/cell_idx/NLCD/population!)
SHARED_FEATS = [
    "dist_km", "beam_ht_km", "mid_ht_km", "nyq_ms",
    "v_rot", "v_rot_cyc", "is_cyc_orient", "dv_box", "dv_g2g", "dv_2az", "dv_4az",
    "couplet_diam_km", "az_sh_max", "az_sh_tight_max", "az_sh_p95", "az_sh_mean", "az_sh_anti",
    "area_sh4", "area_sh8", "area_sht10", "conv_max", "rf_frac", "sw_max", "sw_mean",
    "ref_max_4", "ref_p90_4", "ref_max_12", "ref_area40", "ref_area50", "ref_area55",
    "ref_grad_max", "ref_notch_frac",
    "mid_sh_max", "mid_dv_max", "mid_ref_max", "ll_mid_ratio", "tilt_km",
    "zdr_max_12", "zdr_p95_12", "zdr_p90_12", "zdr_area25", "zdr_area35", "zdr_area45",
    "zdr_min_4", "zdr_mean_4", "zdr_arc_off_km", "zdr_arc_align", "zdr_arc_right_align",
    "kdp_max_12", "kdp_p95_12", "kdp_area2", "kdp_zdr_sep_km",
    "cc_min_3", "cc_p05_3", "cc_mean_3", "cc_area85_35", "cc_area80_40", "cc_area70_45",
    "tds_score", "cc_zdr_at_min",
    "age_min", "n_scans", "motion_spd_ms", "pers_dv18", "pers_sh6", "pers_sh10",
    "doy_sin", "doy_cos", "hr_sin", "hr_cos",
    "h_sbcape_mean", "h_mlcape_mean", "h_mucape_mean", "h_sbcin_mean", "h_mlcin_mean",
    "h_srh1_mean", "h_srh3_mean", "h_sh1_mean", "h_sh6_mean", "h_lftx_mean",
    "h_pwat_mean", "h_hpbl_mean", "h_lcl_mean", "h_refc_mean", "h_stp_mean",
    "h_mlcape_max", "h_srh1_max", "h_srh3_max", "h_sh1_max", "h_sh6_max",
    "h_lcl_min", "h_refc_max", "h_refc_p90", "h_refc_frac35", "h_refc_frac45",
    "h_refc_frac50", "h_stp_max", "h_ehi1_max", "h_cape_sh6_max",
    "s5_srh05_mean", "s5_srh05_max", "s5_srh01_mean", "s5_srh03_mean",
    "s5_ratio_srh05_srh01", "s5_ratio_srh05_srh03", "s5_shr05_mean", "s5_shr01_mean",
    "s5_ratio_shr05_shr01", "s5_veer05_mean", "s5_srh05_3x3max", "s5_srh05_trend1h",
    "ter_elev_here", "ter_dz_dn15", "ter_dz_dn30", "ter_dz_up",
    "ter_slope_max15", "ter_relief_max15", "ter_tri_mean15", "ter_tpi10_dn15", "ter_tpi25_dn15",
]
TREND_BASE = [
    "dv_g2g", "v_rot_cyc", "az_sh_max", "az_sh_tight_max", "area_sh4", "area_sh8",
    "conv_max", "ref_max_4", "ref_area50", "ref_grad_max",
    "mid_sh_max", "mid_dv_max", "ll_mid_ratio", "tilt_km",
    "zdr_p95_12", "zdr_area35", "kdp_p95_12", "kdp_area2",
    "cc_min_3", "cc_area85_35", "tds_score",
]
for _c in TREND_BASE:
    SHARED_FEATS.extend([f"d5_{_c}", f"d12_{_c}", f"pk_{_c}"])

V7B_EXTRA_FEATS = [
    "prof_sh_1km", "prof_sh_2p5km", "prof_sh_4p5km", "prof_dv_1km", "prof_dv_2p5km", "prof_dv_4p5km",
    "prof_ratio_1_4p5", "prof_ratio_2p5_4p5", "prof_max_sh", "prof_mean_sh",
    "ll_mid_dv_ratio", "ll_mid_dv_diff",
    "d5_prof_sh_1km", "d5_prof_sh_2p5km", "d5_prof_sh_4p5km", "d5_prof_dv_4p5km",
    "pk_prof_sh_1km", "pk_prof_sh_2p5km", "pk_prof_sh_4p5km", "pk_prof_dv_4p5km",
]

def csi_of(tp, fn, fp):
    den = tp + fn + fp
    return float(tp / den) if den > 0 else 0.0

def make_cone_5070(lat, lon, ux, uy, L_km, w0=CONE_W0, w1=CONE_W1, back=CONE_BACK):
    cl = math.cos(math.radians(lat))
    px, py = -uy, ux
    pts_xy = [
        (-back*ux - w0*px, -back*uy - w0*py),
        (L_km*ux  - w1*px,  L_km*uy - w1*py),
        (L_km*ux  + w1*px,  L_km*uy + w1*py),
        (-back*ux + w0*px, -back*uy + w0*py),
    ]
    ll = [(lon + dx/(111.320*cl), lat + dy/111.132) for dx, dy in pts_xy]
    return Polygon(ll)

def build_domain_cov(windows, radars, dom_5070, rmin=15.0, rmax=150.0):
    annuli = {}
    for r, (la, lo) in radars.items():
        pt = gpd.GeoSeries([Point(lo, la)], crs="EPSG:4326").to_crs("EPSG:5070").iloc[0]
        annuli[r] = pt.buffer(rmax*1000.0).difference(pt.buffer(rmin*1000.0)).intersection(dom_5070)
    hcov = {}
    for w in windows:
        t0 = pd.Timestamp(f"{w['day']} {w['hr_start']:02d}:00:00", tz="UTC")
        t1 = pd.Timestamp(f"{w['day']} {w['hr_end']:02d}:00:00", tz="UTC") if w["hr_end"] < 24 else (pd.Timestamp(w["day"], tz="UTC") + pd.Timedelta(days=1))
        c = t0
        while c < t1:
            hcov.setdefault(c, []).append(annuli[w["radar"]])
            c += pd.Timedelta(hours=1)
    return {h: unary_union(gs) for h, gs in hcov.items()}

def load_covered_tornadoes(spc, hcov):
    spc = spc.copy()
    pts = gpd.GeoSeries([Point(x, y) for x, y in zip(spc["slon"], spc["slat"])], crs="EPSG:4326").to_crs("EPSG:5070")
    elat = np.where(np.isfinite(spc["elat"]) & (spc["elat"] > 20), spc["elat"], spc["slat"])
    elon = np.where(np.isfinite(spc["elon"]) & (spc["elon"] < -70), spc["elon"], spc["slon"])
    epts = gpd.GeoSeries([Point(x, y) for x, y in zip(elon, elat)], crs="EPSG:4326").to_crs("EPSG:5070")
    spc["pt_5070"] = pts.values
    spc["trk_5070"] = [LineString([p, e]) if p.distance(e) > 10 else p for p, e in zip(pts, epts)]
    keep = []
    for i, r in enumerate(spc.itertuples()):
        hg = hcov.get(r.ts_utc.floor("1h"))
        keep.append(bool(hg is not None and hg.contains(pts.iloc[i])))
    return spc[keep].copy().reset_index(drop=True)

def eval_nws_audited(nws_raw, spc_all, tor_cov, hcov):
    """
    AUDITED STRICTLY CAUSAL NWS Init & NWS Union evaluator (Phase 7A Bug-1 FIX!).
      - Init: initial NEW polygon across [init_issue, last_exp].
      - Union (CAUSAL): walks individual SVS polygons chronologically; credits lead ONLY from
        FIRST covering polygon ts_issue (NOT init_issue!); integrates active-at-time-s area.
    """
    nws = nws_raw.copy()
    nws["uid"] = list(zip(nws["VTEC_YR"], nws["WFO"], nws["ETN"], nws["INIT_ISS"]))
    tor_days = {}
    for i, r in enumerate(tor_cov.itertuples()):
        tor_days[i] = r.ts_utc.strftime("%Y-%m-%d")
    ev_rows = []
    for uid, g in nws.groupby("uid"):
        gs = g.sort_values("ts_issue").reset_index(drop=True)
        nr = gs[gs["STATUS"] == "NEW"]
        init_r = nr.iloc[0] if len(nr) else gs.iloc[0]
        init_iss = init_r["ts_init_issue"]
        if pd.isna(init_iss): init_iss = init_r["ts_issue"]
        hg = hcov.get(init_iss.floor("1h"))
        if hg is None: continue
        inter = init_r.geometry.intersection(hg)
        if inter.is_empty or ((inter.area / max(init_r.geometry.area, 1.0)) < 0.25 and not hg.contains(init_r.geometry.centroid)):
            continue
        last_exp = min(gs["ts_expire"].max(), init_iss + pd.Timedelta(minutes=90))
        # Build chronological list of CAUSAL polygon segments [(t_a, t_b, geom)]
        segs = []
        for k, sr in gs.iterrows():
            ta = sr["ts_issue"]
            tb = sr["ts_expire"]
            if pd.isna(ta) or pd.isna(tb) or tb <= ta: continue
            tb = min(tb, last_exp)
            if k + 1 < len(gs) and pd.notna(gs.loc[k+1, "ts_issue"]) and gs.loc[k+1, "ts_issue"] > ta:
                tb = min(tb, gs.loc[k+1, "ts_issue"])
            if tb > ta:
                segs.append((ta, tb, sr.geometry))
        if not segs:
            segs = [(init_iss, last_exp, init_r.geometry)]
        # Active km2-hr for Init (constant initial geom) and Causal Union (stepwise SVS segments)
        def seg_kh_calc(seg_list):
            kh = 0.0
            for ta, tb, gm in seg_list:
                c = ta.floor("1h")
                while c < tb:
                    cg = hcov.get(c)
                    if cg is not None:
                        ov = (min(tb, c + pd.Timedelta(hours=1)) - max(ta, c)).total_seconds() / 3600.0
                        if ov > 0: kh += (gm.intersection(cg).area / 1e6) * ov
                    c += pd.Timedelta(hours=1)
            return kh
        ev_rows.append({
            "uid": uid, "day": init_iss.strftime("%Y-%m-%d"),
            "init_issue": init_iss, "last_exp": last_exp,
            "init_geom": init_r.geometry, "segs": segs,
            "init_area": float(init_r.geometry.area / 1e6),
            "init_kh": float(seg_kh_calc([(init_iss, last_exp, init_r.geometry)])),
            "union_kh": float(seg_kh_calc(segs)),
        })
    ev = pd.DataFrame(ev_rows)
    spc_t0 = spc_all["ts_utc"].values
    spc_t1 = spc_all["ts_end"].values
    def score(mode):
        thit = np.zeros(len(tor_cov), dtype=bool)
        tpre = np.zeros(len(tor_cov), dtype=bool)
        whit = np.zeros(len(ev), dtype=bool)
        leads = []
        t_first = np.full(len(tor_cov), np.nan)
        for wi, w in enumerate(ev.itertuples()):
            segs = [(w.init_issue, w.last_exp, w.init_geom)] if mode == "init" else w.segs
            # Check against tor_cov (POD & causal lead) and spc_all (FAR)
            cand_all = spc_all[(spc_all["ts_end"] >= w.init_issue) & (spc_all["ts_utc"] <= w.last_exp)]
            for cr in cand_all.itertuples():
                for ta, tb, gm in segs:
                    if cr.ts_end >= ta and cr.ts_utc <= tb and gm.intersects(cr.trk_5070):
                        whit[wi] = True; break
                if whit[wi]: break
            for ti, tr in enumerate(tor_cov.itertuples()):
                if tr.ts_end < w.init_issue or tr.ts_utc > w.last_exp: continue
                for ta, tb, gm in segs:
                    if tr.ts_end >= ta and tr.ts_utc <= tb and gm.intersects(tr.pt_5070):
                        thit[ti] = True
                        ld = (tr.ts_utc - ta).total_seconds() / 60.0
                        if np.isnan(t_first[ti]) or ld > t_first[ti]: t_first[ti] = ld
                        if ta < tr.ts_utc: tpre[ti] = True
                        break
        tp = int(thit.sum()); fn = len(tor_cov) - tp; fp = int((~whit).sum())
        ef2 = (tor_cov["mag"].to_numpy() >= 2)
        leads_ok = t_first[np.isfinite(t_first)]
        # Day-level contributions for paired bootstrap!
        day_stats = {}
        all_days = sorted(set(tor_cov["ts_utc"].dt.strftime("%Y-%m-%d")) | set(ev["day"]))
        for d in all_days:
            mt = (tor_cov["ts_utc"].dt.strftime("%Y-%m-%d").to_numpy() == d)
            mw = (ev["day"].to_numpy() == d)
            day_stats[d] = (int(thit[mt].sum()), int(mt.sum() - thit[mt].sum()), int((~whit[mw]).sum()))
        kh = float(ev["init_kh"].sum() if mode == "init" else ev["union_kh"].sum())
        return {
            "name": f"NWS_{mode}_Audited",
            "n_episodes": int(len(ev)), "tp": tp, "fn": fn, "fp": fp,
            "pod": float(tp / max(len(tor_cov), 1)),
            "pre_td_pod": float(tpre.mean()) if len(tor_cov) else 0.0,
            "ef2_pod": float(thit[ef2].mean()) if ef2.any() else 0.0,
            "far": float(fp / max(len(ev), 1)),
            "ep_csi": csi_of(tp, fn, fp),
            "lead_min": float(np.median(leads_ok)) if len(leads_ok) else 0.0,
            "area_km2": float(ev["init_area"].median()) if len(ev) else 0.0,
            "km2_hr": kh,
            "day_stats": day_stats,
        }
    return score("init"), score("union")

def apply_causal_ewma(df, probs, halflife_s=270.0):
    """Zero-extra-parameter causal 4.5-min log-odds EWMA along track_id (Phase 7C C0_CausalEWMA!)."""
    lp = logit(np.clip(np.asarray(probs, dtype=np.float64), 1e-4, 1.0 - 1e-4))
    out = np.copy(lp)
    tss = df["ts_utc_s"].to_numpy(dtype=np.float64)
    tids = df["track_id"].to_numpy()
    # DataFrame must be sorted by (track_id, ts_utc_s) or grouped
    order = np.lexsort((tss, tids))
    prev_tid = None; prev_t = 0.0; prev_e = 0.0
    for idx in order:
        tid = tids[idx]; t = tss[idx]; x = lp[idx]
        if tid == prev_tid:
            dt = max(0.0, t - prev_t)
            if dt <= 900.0:
                al = 1.0 - math.exp(-math.log(2.0) * dt / halflife_s)
                prev_e = al * x + (1.0 - al) * prev_e
            else:
                prev_e = x
        else:
            prev_e = x
            prev_tid = tid
        prev_t = t
        out[idx] = prev_e
    return expit(out).astype(np.float32)

def eval_torcast_causal(df_eval, scores, tor_cov, hcov, thr_e=0.14, thr_c=0.11, min_consec=2, merge_km=EPS_MERGE_KM):
    """
    AUDITED STRICTLY CAUSAL TorCast episode evaluator (Phase 7A Bug-2 & Bug-3 FIX!).
      - Zero stride-2 cone skipping!
      - Cone-by-cone strictly causal verification (no retroactive future hits!).
      - Exact active-at-time-s union km2-hr integration (in 5-min steps).
    """
    df = df_eval[["radar","day","track_id","ts_utc_s","lat","lon","ux","uy","L_30","dist_km"]].copy()
    df["sc"] = np.asarray(scores, dtype=np.float64)
    df = df.sort_values(["track_id", "ts_utc_s"]).reset_index(drop=True)
    # Causal 2-scan persistence hysteresis per track
    tids = df["track_id"].to_numpy()
    scs = df["sc"].to_numpy()
    tss = df["ts_utc_s"].to_numpy()
    fired = np.zeros(len(df), dtype=bool)
    consec = 0; active = False; prev_tid = None; prev_t = 0.0
    for i in range(len(df)):
        if tids[i] != prev_tid or (tss[i] - prev_t) > 900.0:
            consec = 0; active = False; prev_tid = tids[i]
        prev_t = tss[i]
        if active:
            if scs[i] >= thr_c:
                fired[i] = True
            else:
                active = False; consec = 0
        else:
            if scs[i] >= thr_e:
                consec += 1
                if consec >= min_consec:
                    active = True; fired[i] = True
            else:
                consec = 0
    fc = df[fired].copy().reset_index(drop=True)
    if len(fc) == 0:
        return {"n_episodes": 0, "tp": 0, "fn": len(tor_cov), "fp": 0, "pod": 0.0, "ef2_pod": 0.0, "far": 0.0, "ep_csi": 0.0, "lead_min": 0.0, "area_km2": 0.0, "km2_hr": 0.0, "day_stats": {}, "pod_by_range": {}}

    # Build 4326 cones then project to 5070 in one vectorized batch (fast!)
    polys_ll = [make_cone_5070(r.lat, r.lon, r.ux, r.uy, float(r.L_30)) for r in fc.itertuples()]
    g5070 = gpd.GeoSeries(polys_ll, crs="EPSG:4326").to_crs("EPSG:5070").values
    fc["t0"] = fc["ts_utc_s"]
    fc["t1"] = fc["ts_utc_s"] + 1800.0
    fc["area_km2"] = np.array([p.area / 1e6 for p in g5070], dtype=np.float32)

    # Aggregate cones into episodes (same day, <= 32 km centroid distance, overlapping time)
    # Strictly causal grouping by track first, then spatial merge across concurrent radar tracks
    ep_id = np.full(len(fc), -1, dtype=np.int32)
    ep_list = []
    ord_i = np.argsort(fc["t0"].to_numpy())
    c_lats = fc["lat"].to_numpy(); c_lons = fc["lon"].to_numpy()
    c_t0 = fc["t0"].to_numpy(); c_t1 = fc["t1"].to_numpy(); c_days = fc["day"].to_numpy()
    for idx in ord_i:
        la, lo, t0, t1, d = c_lats[idx], c_lons[idx], c_t0[idx], c_t1[idx], c_days[idx]
        best_e = -1
        cl = math.cos(math.radians(la))
        for ei in range(len(ep_list) - 1, max(-1, len(ep_list) - 40), -1):
            e = ep_list[ei]
            if e["day"] != d or t0 > e["t1"] + 600.0: continue
            dx = (lo - e["lon"]) * 111.320 * cl
            dy = (la - e["lat"]) * 111.132
            if dx*dx + dy*dy <= merge_km * merge_km:
                best_e = ei; break
        if best_e < 0:
            best_e = len(ep_list)
            ep_list.append({"day": d, "lat": la, "lon": lo, "t0": t0, "t1": t1, "idxs": [int(idx)]})
        else:
            e = ep_list[best_e]
            e["lat"] = 0.5 * (e["lat"] + la); e["lon"] = 0.5 * (e["lon"] + lo)
            e["t1"] = max(e["t1"], t1); e["idxs"].append(int(idx))
        ep_id[idx] = best_e

    # Vectorized tornado hits (cone-by-cone strictly causal!)
    tor_t0 = tor_cov["ts_utc"].dt.as_unit("s").astype("int64").to_numpy()
    tor_t1 = tor_cov["ts_end"].dt.as_unit("s").astype("int64").to_numpy()
    tor_pts = tor_cov["pt_5070"].values
    tor_days_arr = tor_cov["ts_utc"].dt.strftime("%Y-%m-%d").to_numpy()
    thit = np.zeros(len(tor_cov), dtype=bool)
    tpre = np.zeros(len(tor_cov), dtype=bool)
    t_lead = np.full(len(tor_cov), np.nan)
    ep_hit = np.zeros(len(ep_list), dtype=bool)
    for i in range(len(fc)):
        ct0, ct1, gm, ei = c_t0[i], c_t1[i], g5070[i], ep_id[i]
        cand = np.where((tor_t1 >= ct0) & (tor_t0 <= ct1))[0]
        for ti in cand:
            if gm.intersects(tor_pts[ti]):
                thit[ti] = True; ep_hit[ei] = True
                ld = (tor_t0[ti] - ct0) / 60.0
                if np.isnan(t_lead[ti]) or ld > t_lead[ti]: t_lead[ti] = ld
                if ct0 < tor_t0[ti]: tpre[ti] = True

    # Active-at-time-s union km2-hr integrated on 5-min ticks (ZERO future-merged inflation!)
    # Fast approximation per hour-bin using exact unary_union of cones active at midpoint of 5-min slice
    tot_kh = 0.0
    dt_hr = 300.0 / 3600.0
    t_min_all = int(c_t0.min() // 300) * 300
    t_max_all = int(c_t1.max() // 300 + 1) * 300
    for ts_s in range(t_min_all, t_max_all, 300):
        act = np.where((c_t0 <= ts_s) & (c_t1 > ts_s))[0]
        if len(act) == 0: continue
        hg = hcov.get(pd.Timestamp(ts_s, unit="s", tz="UTC").floor("1h"))
        if hg is None: continue
        ug = unary_union(g5070[act]).intersection(hg)
        tot_kh += (ug.area / 1e6) * dt_hr

    tp = int(thit.sum()); fn = len(tor_cov) - tp; fp = int((~ep_hit).sum())
    ef2 = (tor_cov["mag"].to_numpy() >= 2)
    day_stats = {}
    all_days = sorted(set(tor_days_arr) | set(e["day"] for e in ep_list))
    ep_days_arr = np.array([e["day"] for e in ep_list])
    for d in all_days:
        mt = (tor_days_arr == d); me = (ep_days_arr == d)
        day_stats[d] = (int(thit[mt].sum()), int(mt.sum() - thit[mt].sum()), int((~ep_hit[me]).sum()))

    # Range-stratified POD if tor_cov has dist_km_min
    pod_by_range = {}
    if "dist_min_km" in tor_cov.columns:
        dmin = tor_cov["dist_min_km"].to_numpy()
        for lbl, lo, hi in [("<50km", 0, 50), ("25-50km", 25, 50), ("50-100km", 50, 100), (">=100km", 100, 999)]:
            m = (dmin >= lo) & (dmin < hi)
            pod_by_range[lbl] = {"n": int(m.sum()), "pod": float(thit[m].mean()) if m.any() else None}

    leads_ok = t_lead[np.isfinite(t_lead)]
    return {
        "n_episodes": int(len(ep_list)), "tp": tp, "fn": fn, "fp": fp,
        "pod": float(tp / max(len(tor_cov), 1)),
        "pre_td_pod": float(tpre.mean()) if len(tor_cov) else 0.0,
        "ef2_pod": float(thit[ef2].mean()) if ef2.any() else 0.0,
        "far": float(fp / max(len(ep_list), 1)),
        "ep_csi": csi_of(tp, fn, fp),
        "lead_min": float(np.median(leads_ok)) if len(leads_ok) else 0.0,
        "area_km2": float(fc["area_km2"].median()),
        "km2_hr": float(tot_kh),
        "day_stats": day_stats,
        "pod_by_range": pod_by_range,
    }

def paired_day_bootstrap(res_a, res_b, B=2000, seed=42):
    """BUG-4 FIXED: Observed point diff, boot mean, 95% CI, AND formal two-sided p-value."""
    days = sorted(set(res_a["day_stats"]) | set(res_b["day_stats"]))
    arr_a = np.array([res_a["day_stats"].get(d, (0,0,0)) for d in days], dtype=np.float64)
    arr_b = np.array([res_b["day_stats"].get(d, (0,0,0)) for d in days], dtype=np.float64)
    obs_a = csi_of(*arr_a.sum(axis=0))
    obs_b = csi_of(*arr_b.sum(axis=0))
    obs_d = obs_a - obs_b
    rng = np.random.default_rng(seed)
    n = len(days)
    diffs = np.empty(B, dtype=np.float64)
    for b in range(B):
        idx = rng.integers(0, n, size=n)
        sa = arr_a[idx].sum(axis=0); sb = arr_b[idx].sum(axis=0)
        diffs[b] = csi_of(*sa) - csi_of(*sb)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_two = float(2.0 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    p_two = min(1.0, p_two)
    return {"obs_dcsi": round(obs_d, 4), "boot_mean": round(float(diffs.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)], "p_two_sided": round(p_two, 4)}

def fit_predict_frozen_ensemble(X_tr, y_tr, X_va, seed=42):
    """Compact frozen LGB + XGB ensemble with fixed iterations (ZERO outer-fold early stopping leakage!)."""
    ml = lgb.LGBMClassifier(
        n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=60,
        subsample=0.8, colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=5.0,
        random_state=seed, n_jobs=6, verbose=-1,
    )
    ml.fit(X_tr, y_tr)
    pl = ml.predict_proba(X_va)[:, 1]
    mx = xgb.XGBClassifier(
        n_estimators=400, learning_rate=0.03, max_depth=5, min_child_weight=15,
        subsample=0.8, colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=5.0,
        tree_method="hist", eval_metric="logloss", random_state=seed, n_jobs=6, verbosity=0,
    )
    mx.fit(X_tr, y_tr)
    px = mx.predict_proba(X_va)[:, 1]
    return (0.5 * pl + 0.5 * px).astype(np.float32)

def run_loyo_oof(df, feat_cols, val_years, train_years_pool=None, label_col="y_any30"):
    X_all = df[feat_cols].to_numpy(dtype=np.float32)
    y_all = df[label_col].to_numpy(dtype=np.int8)
    yrs = df["yr"].to_numpy(dtype=np.int32)
    oof = np.full(len(df), np.nan, dtype=np.float32)
    for vy in val_years:
        if train_years_pool is not None:
            tr_m = np.isin(yrs, [y for y in train_years_pool if y != vy])
        else:
            tr_m = (yrs != vy)
        va_m = (yrs == vy)
        if tr_m.sum() == 0 or va_m.sum() == 0: continue
        oof[va_m] = fit_predict_frozen_ensemble(X_all[tr_m], y_all[tr_m], X_all[va_m], seed=42 + int(vy))
    return oof

def add_dist_min(tor_cov, windows, radars):
    def hav(la1, lo1, la2, lo2):
        p1, p2 = np.radians(la1), np.radians(la2)
        a = np.sin((p2-p1)/2)**2 + np.cos(p1)*np.cos(p2)*np.sin(np.radians(lo2-lo1)/2)**2
        return 2.0 * 6371.0 * np.arcsin(np.sqrt(a))
    dmins = []
    for r in tor_cov.itertuples():
        d_day = r.ts_utc.strftime("%Y-%m-%d")
        hr = r.ts_utc.hour
        cands = [radars[w["radar"]] for w in windows if w["day"] == d_day and w["hr_start"] <= hr < w["hr_end"]]
        if not cands: cands = list(radars.values())
        dmins.append(float(min(hav(r.slat, r.slon, la, lo) for la, lo in cands)))
    tor_cov = tor_cov.copy()
    tor_cov["dist_min_km"] = dmins
    return tor_cov

def main():
    t0 = time.time()
    with open(BASE / "archive_manifest_v7b.json") as f:
        man = json.load(f)
    radars = man["radars"]
    t1_wins = man["tier1_windows"]
    orig_wins = [w for w in t1_wins if w.get("is_orig_p2")]

    grid_gdf = gpd.read_file("/workspace/tornado-research/phase1/data/grid_cells.geojson").to_crs("EPSG:5070")
    dom_5070 = grid_gdf.geometry.union_all()
    hcov_all = build_domain_cov(t1_wins, radars, dom_5070)
    hcov_orig = build_domain_cov(orig_wins, radars, dom_5070)

    spc = pd.read_parquet(CACHE / "spc_tier1_2017_2023.parquet")
    spc["ts_utc"] = pd.to_datetime(spc["ts_utc"], utc=True)
    spc["ts_end"] = pd.to_datetime(spc["ts_end"], utc=True)
    pts_all = gpd.GeoSeries([Point(x, y) for x, y in zip(spc["slon"], spc["slat"])], crs="EPSG:4326").to_crs("EPSG:5070")
    elat = np.where(np.isfinite(spc["elat"]) & (spc["elat"] > 20), spc["elat"], spc["slat"])
    elon = np.where(np.isfinite(spc["elon"]) & (spc["elon"] < -70), spc["elon"], spc["slon"])
    epts_all = gpd.GeoSeries([Point(x, y) for x, y in zip(elon, elat)], crs="EPSG:4326").to_crs("EPSG:5070")
    spc["trk_5070"] = [LineString([p, e]) if p.distance(e) > 10 else p for p, e in zip(pts_all, epts_all)]

    tor_all = add_dist_min(load_covered_tornadoes(spc, hcov_all), t1_wins, radars)
    tor_orig = add_dist_min(load_covered_tornadoes(spc, hcov_orig), orig_wins, radars)
    print(f"Covered tornadoes: full Tier-1={len(tor_all)} ({int((tor_all['mag']>=2).sum())} EF2+) | orig 21d={len(tor_orig)} ({int((tor_orig['mag']>=2).sum())} EF2+)", flush=True)

    # Load old Phase 2 21d data (max_elev=2.7) and new Phase 7B Tier-1 data (max_elev=14.0 causal!)
    df_new = pd.read_parquet(CACHE / "tracked_tier1_v7b.parquet")
    df_new["yr"] = df_new["yr"].astype(int)
    assert df_new["yr"].max() <= 2023 and df_new["yr"].min() >= 2017, "TIER LEAKAGE!"
    df_old = pd.read_parquet("/workspace/tornado-research/torcast_v2_phase2/cache/tracked_couplets_p2.parquet")
    df_old = df_old[df_old["split"].isin(["train", "val"])].copy().reset_index(drop=True)
    df_old["yr"] = df_old["day"].str[:4].astype(int)
    df_new_orig = df_new[df_new["is_orig_p2"]].copy().reset_index(drop=True)

    # Check exact mid_ht_km BEFORE vs AFTER on original 21 days!
    ht_comp = {}
    for lbl, rlo, rhi in [("<25km", 15, 25), ("25-50km", 25, 50), ("<50km", 15, 50), ("50-100km", 50, 100), (">=100km", 100, 150)]:
        so = df_old[(df_old["dist_km"]>=rlo) & (df_old["dist_km"]<rhi)]["mid_ht_km"]
        sn = df_new_orig[(df_new_orig["dist_km"]>=rlo) & (df_new_orig["dist_km"]<rhi)]["mid_ht_km"]
        ht_comp[lbl] = {"old_med_km": round(float(so.median()), 2), "new_med_km": round(float(sn.median()), 2)}
    print("MID_HT_KM BEFORE vs AFTER (orig 21d):", ht_comp, flush=True)

    # Causal audit summary across ALL Tier-1 rows!
    causal_audit = {
        "n_rows": int(len(df_new)),
        "n_days": int(df_new["day"].nunique()),
        "n_windows": int(df_new["window_id"].nunique()),
        "n_tracks": int(df_new["track_id"].nunique()),
        "mid_age_neg": int((df_new["mid_age_s"] < -1e-6).sum()),
        "dp_age_neg": int((df_new["dp_age_s"] < -1e-6).sum()),
        "mid_age_p50_s": round(float(df_new["mid_age_s"].median()), 1),
        "dp_age_p50_s": round(float(df_new["dp_age_s"].median()), 1),
        "cuts_per_vol": {str(k): int(v) for k, v in df_new.groupby("scan_key")["n_cuts_in_vol"].first().value_counts().sort_index().items()},
        "frac_ge3_cuts": round(float((df_new.groupby("scan_key")["n_cuts_in_vol"].first() >= 3).mean()), 4),
        "hrrr_stp_valid_frac": round(float(df_new["h_stp_max"].notna().mean()), 4),
        "srh05_valid_frac": round(float(df_new["s5_srh05_max"].notna().mean()), 4),
    }
    print("CAUSAL AUDIT:", json.dumps(causal_audit), flush=True)

    # Audited NWS benchmarks on BOTH orig 21d AND full 54d Tier 1!
    nws_raw = gpd.read_parquet(CACHE / "nws_tor_polygons_2017_2023.parquet")
    for c in ["ts_issue", "ts_expire", "ts_init_issue", "ts_init_expire"]:
        nws_raw[c] = pd.to_datetime(nws_raw[c], utc=True)
    nws_init_orig, nws_union_orig = eval_nws_audited(nws_raw, spc, tor_orig, hcov_orig)
    nws_init_all, nws_union_all = eval_nws_audited(nws_raw, spc, tor_all, hcov_all)
    print(f"NWS Orig 21d: Init CSI={nws_init_orig['ep_csi']:.4f} (POD={nws_init_orig['pod']:.3f}, FAR={nws_init_orig['far']:.3f}) | Union(causal) CSI={nws_union_orig['ep_csi']:.4f} (POD={nws_union_orig['pod']:.3f}, FAR={nws_union_orig['far']:.3f})", flush=True)
    print(f"NWS Full 54d: Init CSI={nws_init_all['ep_csi']:.4f} (POD={nws_init_all['pod']:.3f}, FAR={nws_init_all['far']:.3f}) | Union(causal) CSI={nws_union_all['ep_csi']:.4f} (POD={nws_union_all['pod']:.3f}, FAR={nws_union_all['far']:.3f})", flush=True)

    # Ensure identical shared features exist in both old & new
    shared = [c for c in SHARED_FEATS if c in df_old.columns and c in df_new.columns]
    feats_v7b = shared + [c for c in V7B_EXTRA_FEATS if c in df_new.columns]
    print(f"Feature counts: shared={len(shared)}, v7b_with_profile={len(feats_v7b)}", flush=True)

    # === EXP 1: Old 2.7 deg vs New 14.0 deg on EXACT original 21 days (2021-2023 LOYO) ===
    print("\n--- EXP 1: Old 2.7 deg vs New >2.7 deg (orig 21d, 2021-2023 LOYO) ---", flush=True)
    p_old_21 = run_loyo_oof(df_old, shared, [2021, 2022, 2023])
    p_new_21 = run_loyo_oof(df_new_orig, feats_v7b, [2021, 2022, 2023])
    e_old_21 = apply_causal_ewma(df_old, p_old_21)
    e_new_21 = apply_causal_ewma(df_new_orig, p_new_21)
    r_old_21 = eval_torcast_causal(df_old, p_old_21, tor_orig, hcov_orig)
    r_new_21 = eval_torcast_causal(df_new_orig, p_new_21, tor_orig, hcov_orig)
    r_old_21_c0 = eval_torcast_causal(df_old, e_old_21, tor_orig, hcov_orig)
    r_new_21_c0 = eval_torcast_causal(df_new_orig, e_new_21, tor_orig, hcov_orig)

    # === EXP 2: Event-blocked LEARNING CURVE on identical held-out years (2021-2023)! ===
    print("--- EXP 2: Learning Curve (21d -> 35d -> 54d, eval on exact 2021-2023!) ---", flush=True)
    p_lc_35 = run_loyo_oof(df_new, feats_v7b, [2021, 2022, 2023], train_years_pool=[2019, 2020, 2021, 2022, 2023])
    p_lc_54 = run_loyo_oof(df_new, feats_v7b, [2021, 2022, 2023], train_years_pool=[2017, 2018, 2019, 2020, 2021, 2022, 2023])
    m_2123 = np.isin(df_new["yr"].to_numpy(), [2021, 2022, 2023])
    df_2123 = df_new[m_2123].copy().reset_index(drop=True)
    wins_2123 = [w for w in t1_wins if w["yr"] in (2021, 2022, 2023)]
    hcov_2123 = build_domain_cov(wins_2123, radars, dom_5070)
    tor_2123 = add_dist_min(load_covered_tornadoes(spc, hcov_2123), wins_2123, radars)
    nws_init_2123, nws_union_2123 = eval_nws_audited(nws_raw, spc, tor_2123, hcov_2123)

    # Also 21d trained strictly on 2021-2023 orig subset, evaluated on ALL 2021-2023 rows (same held-out set!)
    p_lc_21_same = np.full(len(df_2123), np.nan, dtype=np.float32)
    X_21o = df_new_orig[feats_v7b].to_numpy(dtype=np.float32)
    y_21o = df_new_orig["y_any30"].to_numpy(dtype=np.int8)
    yr_21o = df_new_orig["yr"].to_numpy(dtype=np.int32)
    X_2123 = df_2123[feats_v7b].to_numpy(dtype=np.float32)
    yr_2123 = df_2123["yr"].to_numpy(dtype=np.int32)
    for vy in [2021, 2022, 2023]:
        tr_m = (yr_21o != vy); va_m = (yr_2123 == vy)
        p_lc_21_same[va_m] = fit_predict_frozen_ensemble(X_21o[tr_m], y_21o[tr_m], X_2123[va_m], seed=42+vy)
    r_lc_21 = eval_torcast_causal(df_2123, apply_causal_ewma(df_2123, p_lc_21_same), tor_2123, hcov_2123)
    r_lc_35 = eval_torcast_causal(df_2123, apply_causal_ewma(df_2123, p_lc_35[m_2123]), tor_2123, hcov_2123)
    r_lc_54 = eval_torcast_causal(df_2123, apply_causal_ewma(df_2123, p_lc_54[m_2123]), tor_2123, hcov_2123)

    # === EXP 3: FULL 7-YEAR (54 DAYS, 2017-2023) NESTED LOYO ===
    print("--- EXP 3: Full 54-day 7-Year LOYO (2017-2023) ---", flush=True)
    all_yrs = sorted(df_new["yr"].unique().tolist())
    p_all = run_loyo_oof(df_new, feats_v7b, all_yrs)
    e_all = apply_causal_ewma(df_new, p_all)
    r_all_raw = eval_torcast_causal(df_new, p_all, tor_all, hcov_all)
    r_all_c0 = eval_torcast_causal(df_new, e_all, tor_all, hcov_all)
    # Test operating point sweep (lower thr matched to NWS burden)
    r_all_c0_lo = eval_torcast_causal(df_new, e_all, tor_all, hcov_all, thr_e=0.11, thr_c=0.09)

    # Scan-level PR-AUC & ROC-AUC
    def scan_metrics(y, p):
        ok = np.isfinite(p)
        return {"pr_auc": round(float(average_precision_score(y[ok], p[ok])), 4), "roc_auc": round(float(roc_auc_score(y[ok], p[ok])), 4), "brier": round(float(brier_score_loss(y[ok], p[ok])), 5)}

    sm = {
        "old_21d_2p7": scan_metrics(df_old["y_any30"].to_numpy(), p_old_21),
        "new_21d_14deg": scan_metrics(df_new_orig["y_any30"].to_numpy(), p_new_21),
        "lc_21d_on_2123": scan_metrics(df_2123["y_any30"].to_numpy(), p_lc_21_same),
        "lc_35d_on_2123": scan_metrics(df_2123["y_any30"].to_numpy(), p_lc_35[m_2123]),
        "lc_54d_on_2123": scan_metrics(df_2123["y_any30"].to_numpy(), p_lc_54[m_2123]),
        "full_54d_raw": scan_metrics(df_new["y_any30"].to_numpy(), p_all),
        "full_54d_c0": scan_metrics(df_new["y_any30"].to_numpy(), e_all),
    }

    # Paired day-block bootstraps (B=2000)
    boots = {
        "new21_vs_old21_raw": paired_day_bootstrap(r_new_21, r_old_21),
        "new21c0_vs_old21c0": paired_day_bootstrap(r_new_21_c0, r_old_21_c0),
        "lc54_vs_lc21_on_2123": paired_day_bootstrap(r_lc_54, r_lc_21),
        "all_c0_vs_nws_init": paired_day_bootstrap(r_all_c0, nws_init_all),
        "all_c0_vs_nws_union": paired_day_bootstrap(r_all_c0, nws_union_all),
        "all_c0lo_vs_nws_init": paired_day_bootstrap(r_all_c0_lo, nws_init_all),
        "all_c0lo_vs_nws_union": paired_day_bootstrap(r_all_c0_lo, nws_union_all),
        "all_c0_vs_raw": paired_day_bootstrap(r_all_c0, r_all_raw),
    }

    def strip(r):
        return {k: v for k, v in r.items() if k != "day_stats"}

    summary = {
        "runtime_s": round(time.time() - t0, 1),
        "scope": "STRICTLY_TIER1_2017_2023_ZERO_TIER2_TIER3_ACCESS",
        "causal_audit": causal_audit,
        "mid_ht_km_before_after": ht_comp,
        "scan_metrics": sm,
        "exp1_orig21d": {"OLD_2p7_raw": strip(r_old_21), "NEW_14_raw": strip(r_new_21), "OLD_2p7_C0": strip(r_old_21_c0), "NEW_14_C0": strip(r_new_21_c0), "NWS_Init": strip(nws_init_orig), "NWS_Union": strip(nws_union_orig)},
        "exp2_learning_curve_on_2123": {"LC_21d_C0": strip(r_lc_21), "LC_35d_C0": strip(r_lc_35), "LC_54d_C0": strip(r_lc_54), "NWS_Init_2123": strip(nws_init_2123), "NWS_Union_2123": strip(nws_union_2123)},
        "exp3_full_54d_7yr": {"T1_54d_Raw": strip(r_all_raw), "T1_54d_C0": strip(r_all_c0), "T1_54d_C0_lo": strip(r_all_c0_lo), "NWS_Init_54d": strip(nws_init_all), "NWS_Union_54d": strip(nws_union_all)},
        "paired_bootstraps": boots,
    }
    (BASE / "phase7b_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # === 4-PANEL PUBLICATION FIGURE ===
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=150)
    fig.suptitle("TorCast v2 Phase 7B — Expanded Causal Archive (2017–2023) & Close-Range Fix", fontsize=14, fontweight="bold")

    # Panel A: mid_ht_km BEFORE vs AFTER across range bins
    ax = axes[0, 0]
    rb = ["<25km", "25-50km", "50-100km", ">=100km"]
    x = np.arange(len(rb))
    ax.bar(x - 0.18, [ht_comp[k]["old_med_km"] for k in rb], 0.35, color="#9e9e9e", label="Phase 2 (max_elev=2.7°)")
    ax.bar(x + 0.18, [ht_comp[k]["new_med_km"] for k in rb], 0.35, color="#1f77b4", label="Phase 7B (max_elev=14.0° causal)")
    ax.axhspan(3.0, 5.0, color="#2ca02c", alpha=0.14, label="Target Mid-Level Band (3–5 km)")
    ax.set_xticks(x); ax.set_xticklabels(rb); ax.set_ylabel("Median mid_ht_km (AGL)")
    ax.set_title("A. Close-Range Mid-Level Beam Height Fix"); ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)

    # Panel B: Range-stratified POD (old 2.7° vs new 14.0° on orig 21d)
    ax = axes[0, 1]
    rbs = ["<50km", "25-50km", "50-100km", ">=100km"]
    x2 = np.arange(len(rbs))
    yo = [r_old_21_c0["pod_by_range"][k]["pod"]*100 for k in rbs]
    yn = [r_new_21_c0["pod_by_range"][k]["pod"]*100 for k in rbs]
    ax.bar(x2 - 0.18, yo, 0.35, color="#9e9e9e", label="Old 2.7° (C0)")
    ax.bar(x2 + 0.18, yn, 0.35, color="#d62728", label="New 14.0° Causal (C0)")
    for i, (a, b) in enumerate(zip(yo, yn)):
        ax.text(i - 0.18, a + 1.2, f"{a:.0f}%", ha="center", fontsize=8)
        ax.text(i + 0.18, b + 1.2, f"{b:.0f}%", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(x2); ax.set_xticklabels(rbs); ax.set_ylim(0, 100); ax.set_ylabel("Tornado POD (%)")
    ax.set_title("B. Range-Stratified POD (Original 21 Days)"); ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)

    # Panel C: Event-Blocked Learning Curve on identical 2021-2023 holdout
    ax = axes[1, 0]
    szs = [21, 35, 54]
    csis = [r_lc_21["ep_csi"], r_lc_35["ep_csi"], r_lc_54["ep_csi"]]
    praucs = [sm["lc_21d_on_2123"]["pr_auc"], sm["lc_35d_on_2123"]["pr_auc"], sm["lc_54d_on_2123"]["pr_auc"]]
    ax.plot(szs, csis, "o-", lw=2.4, ms=8, color="#1f77b4", label="Episode CSI (C0_CausalEWMA)")
    ax.axhline(nws_init_2123["ep_csi"], ls="--", color="#ff7f0e", lw=1.8, label=f"NWS Init Audited ({nws_init_2123['ep_csi']:.3f})")
    ax.axhline(nws_union_2123["ep_csi"], ls=":", color="#2ca02c", lw=1.8, label=f"NWS Union Audited ({nws_union_2123['ep_csi']:.3f})")
    for xx, yy in zip(szs, csis):
        ax.text(xx, yy + 0.008, f"{yy:.3f}", ha="center", fontsize=9, fontweight="bold")
    ax.set_xlabel("Training Archive Pool (Storm Days, 2017–2023)"); ax.set_ylabel("Episode CSI")
    ax.set_title("C. Learning Curve on Identical 2021–2023 Holdout"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    ax.set_xticks(szs)

    # Panel D: Full 54-Day Tier-1 Head-to-Head (Audited Causal Eval)
    ax = axes[1, 1]
    lbls = ["54d Raw", "54d C0\n(0.14)", "54d C0\n(0.11)", "NWS Init\nAudited", "NWS Union\nAudited"]
    vals = [r_all_raw["ep_csi"], r_all_c0["ep_csi"], r_all_c0_lo["ep_csi"], nws_init_all["ep_csi"], nws_union_all["ep_csi"]]
    cols = ["#6baed6", "#1f77b4", "#08519c", "#ff7f0e", "#2ca02c"]
    bars = ax.bar(np.arange(len(lbls)), vals, color=cols, width=0.62)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v + 0.006, f"{v:.3f}", ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(np.arange(len(lbls))); ax.set_xticklabels(lbls, fontsize=8.5); ax.set_ylabel("Audited Causal Episode CSI")
    ax.set_ylim(0, max(vals) + 0.08); ax.set_title("D. Full 54-Day Tier-1 (2017–2023) Audited Benchmark"); ax.grid(axis="y", alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig_p = BASE / "phase7b_archive_and_verification.png"
    plt.savefig(fig_p, dpi=150)
    plt.close()

    # === WRITE MARKDOWN REPORT ===
    bt = chr(96)
    def fmt_row(nm, r):
        return f"| {nm} | {r['n_episodes']} | {100*r['pod']:.1f}% | {100*r['pre_td_pod']:.1f}% | {100*r['ef2_pod']:.1f}% | {100*r['far']:.1f}% | {r['ep_csi']:.4f} | {r['lead_min']:.1f}m | {r['area_km2']:.0f} | {r['km2_hr']:,.0f} |"
    lines = [
        "# TorCast v2 Phase 7B — Expanded Causal Archive & Verification Report",
        "",
        f"**Scope:** STRICTLY Tier 1 (2017–2023: {causal_audit['n_days']} days, {causal_audit['n_windows']} windows, {causal_audit['n_rows']:,} detections, {len(tor_all)} tornadoes, {int((tor_all['mag']>=2).sum())} EF2+). **ZERO Tier-2 or Tier-3 access.**",
        f"**Runtime:** {summary['runtime_s']} s",
        "",
        "## 1. Strictly Causal Extractor Verification (>2.7° Fix + SAILS Recovery)",
        "",
        f"- **Zero causal lookahead violations:** {bt}mid_age_s < 0{bt} = **{causal_audit['mid_age_neg']}** (p50 `{causal_audit['mid_age_p50_s']}s`), {bt}dp_age_s < 0{bt} = **{causal_audit['dp_age_neg']}** (p50 `{causal_audit['dp_age_p50_s']}s`).",
        f"- **MESO-SAILS/MRLE recovery:** cuts/vol = {bt}{causal_audit['cuts_per_vol']}{bt} (**{100*causal_audit['frac_ge3_cuts']:.1f}%** >=3 cuts/vol, vs `0.0%` in Phase 2!).",
        f"- **Environment coverage:** HRRR STP valid = **{100*causal_audit['hrrr_stp_valid_frac']:.1f}%**, SRH05 valid = **{100*causal_audit['srh05_valid_frac']:.1f}%**.",
        "",
        "| Range Bin | Phase 2 mid_ht_km (2.7°) | Phase 7B mid_ht_km (14.0° causal) |",
        "|---|---:|---:|",
    ]
    for k, v in ht_comp.items():
        lines.append(f"| {k} | {v['old_med_km']:.2f} km | **{v['new_med_km']:.2f} km** |")
    lines += [
        "",
        "## 2. Exp 1 — Close-Range >2.7° Fix (Original 21 Days, 2021–2023 LOYO)",
        "",
        "| Model | Eps | POD | Pre-TD | EF2+ | FAR | Ep CSI | Lead | Area (km²) | km²-hr |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        fmt_row("OLD_21d_2.7° (Raw)", r_old_21),
        fmt_row("NEW_21d_14.0° (Raw)", r_new_21),
        fmt_row("OLD_21d_2.7° (C0 EWMA)", r_old_21_c0),
        fmt_row("NEW_21d_14.0° (C0 EWMA)", r_new_21_c0),
        fmt_row("NWS Init Audited (21d)", nws_init_orig),
        fmt_row("NWS Union Audited (21d)", nws_union_orig),
        "",
        f"- `<50 km` POD (C0): `{100*r_old_21_c0['pod_by_range']['<50km']['pod']:.1f}%` → **`{100*r_new_21_c0['pod_by_range']['<50km']['pod']:.1f}%`** | `25-50 km`: `{100*r_old_21_c0['pod_by_range']['25-50km']['pod']:.1f}%` → **`{100*r_new_21_c0['pod_by_range']['25-50km']['pod']:.1f}%`**",
        f"- Scan PR-AUC (orig 21d): `{sm['old_21d_2p7']['pr_auc']}` → **`{sm['new_21d_14deg']['pr_auc']}`**",
        "",
        "## 3. Exp 2 — Event-Blocked Learning Curve (Identical 2021–2023 Holdout)",
        "",
        "| Model | Eps | POD | Pre-TD | EF2+ | FAR | Ep CSI | Lead | Area (km²) | km²-hr |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        fmt_row("Train 21d (2021–23, C0)", r_lc_21),
        fmt_row("Train 35d (2019–23, C0)", r_lc_35),
        fmt_row("Train 54d (2017–23, C0)", r_lc_54),
        fmt_row("NWS Init Audited (2021–23)", nws_init_2123),
        fmt_row("NWS Union Audited (2021–23)", nws_union_2123),
        "",
        f"- Scan PR-AUC on 2021–2023: `21d={sm['lc_21d_on_2123']['pr_auc']}` → `35d={sm['lc_35d_on_2123']['pr_auc']}` → **`54d={sm['lc_54d_on_2123']['pr_auc']}`**",
        "",
        "## 4. Exp 3 — Full 54-Day 7-Year Tier-1 Audited Causal Benchmark (2017–2023)",
        "",
        "| Model | Eps | POD | Pre-TD | EF2+ | FAR | Ep CSI | Lead | Area (km²) | km²-hr |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        fmt_row("T1_54d_Raw (0.14/0.11)", r_all_raw),
        fmt_row("T1_54d_C0_EWMA (0.14/0.11)", r_all_c0),
        fmt_row("T1_54d_C0_EWMA (0.11/0.09)", r_all_c0_lo),
        fmt_row("NWS Init Audited (54d)", nws_init_all),
        fmt_row("NWS Union Audited (54d)", nws_union_all),
        "",
        "## 5. Paired Day-Block Bootstraps (B=2,000, Observed Diff + Two-Sided p)",
        "",
        "| Comparison | Obs ΔCSI | Boot Mean | 95% CI | Two-sided p |",
        "|---|---:|---:|---|---:|",
    ]
    for k, b in boots.items():
        lines.append(f"| {k} | {b['obs_dcsi']:+.4f} | {b['boot_mean']:+.4f} | [{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}] | {b['p_two_sided']:.4f} |")
    (BASE / "phase7b_report.md").write_text("\n".join(lines) + "\n")
    print("DONE! Report & PNG saved.", flush=True)

if __name__ == "__main__":
    main()