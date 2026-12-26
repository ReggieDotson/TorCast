"""TorCast v2 Phase 1 - Step 3a: Official 2024-2025 NWS Tornado Warning (TO.W) benchmark.

Computes exact polygon POD, FAR, CSI, median/mean lead time (min), median polygon area (km2),
and exact time-integrated warned area (km2-hours) clipped to the MS/AL/TN 263-cell domain.
Also saves NWS active polygon summary for the March 15, 2025 comparison map!
"""
import json, time
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.ops import unary_union

CACHE = Path("/workspace/tornado-research/torcast_v2/cache")
t0 = time.time()

# 1. Domain polygon (EPSG:5070)
dom_gdf = gpd.read_file("/workspace/tornado-research/phase1/data/grid_cells.geojson").to_crs("EPSG:5070")
dom_5070 = dom_gdf.geometry.union_all()
print(f"Domain area: {dom_5070.area/1e6:,.1f} km2")

# 2. SPC 2024-2025 domain tornadoes
spc = pd.read_parquet(CACHE / "spc_domain_2020_2025.parquet")
spc["ts_utc"] = pd.to_datetime(spc["ts_utc"], utc=True)
spc2425 = spc[spc["yr"].isin([2024, 2025])].copy().reset_index(drop=True)
spc_pts = gpd.GeoDataFrame(
    spc2425, geometry=gpd.points_from_xy(spc2425["slon"], spc2425["slat"]), crs="EPSG:4326"
).to_crs("EPSG:5070")

# Also load cached MRMS active test hours (to report BOTH all-384 and active-hours-367!)
hours = pd.date_range("2015-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz="UTC")
idx_te = np.load("/workspace/tornado-research/final_test_2024_2025/cache/mrms_rot_index_test.npz", allow_pickle=True)
active_30m_ts = set()
for i, h in enumerate(idx_te["hour_idx"]):
    ts = hours[int(h)]
    if idx_te["ll30_t"][i]: active_30m_ts.add(int(ts.timestamp()))
    if idx_te["ll30_m30"][i]: active_30m_ts.add(int((ts - pd.Timedelta(minutes=30)).timestamp()))
spc_ts_s = (spc_pts["ts_utc"].dt.as_unit("s").astype("int64")).to_numpy()
in_active = np.array([int((t // 1800) * 1800) in active_30m_ts for t in spc_ts_s])
print(f"2024-2025 domain tornadoes: {len(spc_pts)} total, {int(in_active.sum())} inside cached MRMS 30-min frames")

# 3. Load NWS 2024-2025 TO.W polygons
nws = gpd.read_parquet(CACHE / "nws_tor_polygons_2024_2025.parquet")
def parse_ts(s):
    st = s.astype(str).str.strip()
    return pd.to_datetime(st, format="%Y%m%d%H%M", utc=True, errors="coerce")
nws["poly_beg"] = parse_ts(nws["POLY_BEG"])
nws["poly_end"] = parse_ts(nws["POLY_END"])
nws["ts_init_iss"] = parse_ts(nws["INIT_ISS"]) if "INIT_ISS" in nws.columns else nws["ts_issue"]
nws["ts_init_exp"] = parse_ts(nws["INIT_EXP"]) if "INIT_EXP" in nws.columns else nws["ts_expire"]
nws["wid"] = nws["VTEC_YR"].astype(str) + "_" + nws["WFO"].astype(str) + "_" + nws["ETN"].astype(str)
nws = nws[nws.geometry.notna() & (~nws.geometry.is_empty) & nws["poly_beg"].notna() & nws["poly_end"].notna()].copy()

# Clip-area inside domain for exact km2-hours accounting
nws_in_dom_mask = nws.geometry.intersects(dom_5070)
nws_dom = nws[nws_in_dom_mask].copy()
nws_dom["dom_area_km2"] = nws_dom.geometry.intersection(dom_5070).area / 1e6
# Filter out degenerate <1 km2 border slivers for warning-count fairness (but keep all area for km2-hr)
nws_dom["full_area_km2"] = nws_dom.geometry.area / 1e6
nws_dom["dur_hr"] = np.clip((nws_dom["poly_end"] - nws_dom["poly_beg"]).dt.total_seconds() / 3600.0, 0.0, 3.0)

# Build unique warnings intersecting domain (>= 50% OR >= 10 km2 inside domain? Keep ALL >= 1 km2; report >= 20% too!)
grp_rows = []
for wid, g in nws_dom.groupby("wid"):
    g_s = g.sort_values("poly_beg")
    new_rows = g_s[g_s["STATUS"] == "NEW"]
    init_row = new_rows.iloc[0] if len(new_rows) else g_s.iloc[0]
    init_iss = init_row["ts_init_iss"] if pd.notna(init_row["ts_init_iss"]) else init_row["poly_beg"]
    last_end = g_s["poly_end"].max()
    union_geom = unary_union(g_s.geometry.values)
    # Time-integrated area inside domain (each non-overlapping POLY_BEG..POLY_END segment)
    # IEM limitps=yes produces sequential non-overlapping POLY_BEG..POLY_END updates!
    seg_km2_hr = float((g_s["dom_area_km2"] * g_s["dur_hr"]).sum())
    grp_rows.append({
        "wid": wid,
        "year": int(init_iss.year),
        "init_issue": init_iss,
        "last_end": last_end,
        "init_area_km2": float(init_row["full_area_km2"]),
        "init_dom_area_km2": float(init_row["dom_area_km2"]),
        "seg_km2_hr": seg_km2_hr,
        "init_dur_min": float((init_row["ts_init_exp"] - init_iss).total_seconds() / 60.0) if pd.notna(init_row["ts_init_exp"]) else np.nan,
        "total_dur_min": float((last_end - init_iss).total_seconds() / 60.0),
        "is_emerg": int(g_s["EMERGENC"].astype(str).str.lower().isin(["true", "1", "yes"]).any()) if "EMERGENC" in g_s.columns else 0,
        "is_obs": int((g_s["TORNTAG"].astype(str).str.upper() == "OBSERVED").any()) if "TORNTAG" in g_s.columns else 0,
        "geometry": union_geom,
    })

warn_gdf = gpd.GeoDataFrame(grp_rows, crs="EPSG:5070")
# Keep warnings with at least 10 km2 inside domain (avoid tiny border vertex touches inflating FAR artificially)
warn_sig = warn_gdf[warn_gdf["init_dom_area_km2"] >= 10.0].copy().reset_index(drop=True)
warn_maj = warn_gdf[warn_gdf["init_dom_area_km2"] / warn_gdf["init_area_km2"] >= 0.5].copy().reset_index(drop=True)
print(f"Unique NWS TO.W touching domain: {len(warn_gdf)} | >=10km2 inside: {len(warn_sig)} | >=50% inside: {len(warn_maj)}")

# 4. Verify each SPC tornado against NWS active polygon updates (time-exact AND warning-union)
def eval_nws(warn_sub, tor_gdf, label):
    # Spatial index on warning segments
    sidx_w = warn_sub.sindex
    tor_hit = np.zeros(len(tor_gdf), dtype=bool)
    tor_lead_min = np.full(len(tor_gdf), np.nan)
    tor_lead_raw = np.full(len(tor_gdf), np.nan)
    tor_hit_warn = np.full(len(tor_gdf), -1, dtype=np.int32)
    warn_hit = np.zeros(len(warn_sub), dtype=bool)

    for ti, trow in tor_gdf.iterrows():
        pt = trow.geometry
        tt = trow["ts_utc"]
        cand = list(sidx_w.intersection(pt.bounds))
        best_lead = None
        best_wi = None
        for wi in cand:
            wrow = warn_sub.iloc[wi]
            # Standard NWS tolerance: [-2 min, +2 min]
            if (tt >= wrow["init_issue"] - pd.Timedelta(minutes=2)) and (tt <= wrow["last_end"] + pd.Timedelta(minutes=2)):
                if wrow.geometry.contains(pt):
                    warn_hit[wi] = True
                    lead = (tt - wrow["init_issue"]).total_seconds() / 60.0
                    if best_lead is None or lead > best_lead:
                        best_lead = lead
                        best_wi = wi
        if best_lead is not None:
            tor_hit[ti] = True
            tor_lead_raw[ti] = best_lead
            tor_lead_min[ti] = max(0.0, best_lead)
            tor_hit_warn[ti] = best_wi

    # Also verify warning-union hits against ALL SPC tornadoes? Wait: to be strictly fair to warnings whose outer edge extends outside domain,
    # check if a tornado from the FULL 2024-2025 US SPC file hit inside the warning polygon!
    spc_all = pd.read_csv("/workspace/tornado-research/1950-2025_actual_tornadoes.csv", low_memory=False)
    spc_all = spc_all[spc_all["yr"].isin([2024, 2025])].copy()
    spc_all["ts_utc"] = (pd.to_datetime(spc_all["date"] + " " + spc_all["time"], errors="coerce") + pd.Timedelta(hours=6)).dt.tz_localize("UTC")
    spc_all = spc_all[spc_all["ts_utc"].notna()].copy()
    spc_all_g = gpd.GeoDataFrame(spc_all, geometry=gpd.points_from_xy(spc_all["slon"], spc_all["slat"]), crs="EPSG:4326").to_crs("EPSG:5070")
    sidx_t = spc_all_g.sindex
    warn_hit_full = np.zeros(len(warn_sub), dtype=bool)
    for wi, wrow in warn_sub.iterrows():
        cand = list(sidx_t.intersection(wrow.geometry.bounds))
        for ti in cand:
            tr = spc_all_g.iloc[ti]
            if (tr["ts_utc"] >= wrow["init_issue"] - pd.Timedelta(minutes=2)) and (tr["ts_utc"] <= wrow["last_end"] + pd.Timedelta(minutes=2)):
                if wrow.geometry.contains(tr.geometry):
                    warn_hit_full[wi] = True
                    break

    pod = float(tor_hit.mean())
    far = float(1.0 - warn_hit_full.mean())
    csi = 1.0 / (1.0 / max(pod, 1e-9) + 1.0 / max(1.0 - far, 1e-9) - 1.0) if (pod > 0 and far < 1) else 0.0
    hits_lead = tor_lead_min[tor_hit]
    hits_raw = tor_lead_raw[tor_hit]
    # Include unwarned tornadoes as 0-min lead time (official NWS avg lead time convention reports BOTH warned-only & all-tornadoes!)
    all_lead = np.where(tor_hit, tor_lead_min, 0.0)
    tot_km2_hr = float(warn_sub["seg_km2_hr"].sum())
    res = {
        "label": label,
        "n_tornadoes": int(len(tor_gdf)),
        "n_tor_warned": int(tor_hit.sum()),
        "n_warnings": int(len(warn_sub)),
        "n_warn_verified": int(warn_hit_full.sum()),
        "pod": pod,
        "far": far,
        "csi": float(csi),
        "lead_warned_median_min": float(np.median(hits_lead)) if len(hits_lead) else np.nan,
        "lead_warned_mean_min": float(np.mean(hits_lead)) if len(hits_lead) else np.nan,
        "lead_warned_p25_p75_min": [float(np.percentile(hits_lead, 25)), float(np.percentile(hits_lead, 75))] if len(hits_lead) else [None, None],
        "lead_all_mean_min": float(np.mean(all_lead)),
        "lead_raw_median_min": float(np.median(hits_raw)) if len(hits_raw) else np.nan,
        "init_area_km2_median": float(warn_sub["init_area_km2"].median()),
        "init_area_km2_mean": float(warn_sub["init_area_km2"].mean()),
        "init_area_km2_p25_p75": [float(warn_sub["init_area_km2"].quantile(0.25)), float(warn_sub["init_area_km2"].quantile(0.75))],
        "total_warned_km2_hr_in_domain": tot_km2_hr,
        "warned_km2_hr_per_tornado": float(tot_km2_hr / len(tor_gdf)),
        "total_dur_min_median": float(warn_sub["total_dur_min"].median()),
    }
    return res

res_all = eval_nws(warn_sig, spc_pts, "NWS_2024_2025_all_384_tor_ge10km2_dom")
res_act = eval_nws(warn_sig, spc_pts[in_active].reset_index(drop=True), "NWS_2024_2025_active_367_tor_ge10km2_dom")
# Exact total km2-hr across ALL segments inside domain (even <10km2 slivers)
tot_seg_km2_hr_exact = float((nws_dom["dom_area_km2"] * nws_dom["dur_hr"]).sum())
# By year (2024 vs 2025)
res_2024 = eval_nws(warn_sig[warn_sig["year"]==2024].reset_index(drop=True), spc_pts[spc_pts["yr"]==2024].reset_index(drop=True), "NWS_2024")
res_2025 = eval_nws(warn_sig[warn_sig["year"]==2025].reset_index(drop=True), spc_pts[spc_pts["yr"]==2025].reset_index(drop=True), "NWS_2025")

# EF1+ tornadoes check
ef1_pts = spc_pts[spc_pts["mag"] >= 1].reset_index(drop=True)
res_ef1 = eval_nws(warn_sig, ef1_pts, "NWS_2024_2025_EF1plus")

# March 15 2025 exact check (peak hour UTC 20:00-21:00 = 3:00-4:00 PM CDT)
m15_nws = nws_dom[(nws_dom["poly_beg"] >= "2025-03-15 00:00:00+00:00") & (nws_dom["poly_beg"] < "2025-03-16 00:00:00+00:00")]
print(f"March 15 2025 NWS polygon updates in domain: {len(m15_nws)}, unique warnings: {m15_nws['wid'].nunique()}")
m15_nws.to_parquet(CACHE / "nws_tor_m15_2025.parquet")

out = {
    "all_384": res_all,
    "active_367": res_act,
    "ef1_plus": res_ef1,
    "by_year": {"2024": res_2024, "2025": res_2025},
    "total_domain_warned_km2_hr_all_segments": tot_seg_km2_hr_exact,
    "total_domain_warned_km2_hr_mrms_active_only": None,
}
# Also compute NWS km2-hr STRICTLY during the 3,737 active MRMS test hours for apples-to-apples comparison!
act_hr_set = set(int(hours[int(h)].timestamp()) for h in idx_te["hour_idx"])
nws_act_km2_hr = 0.0
for _, r in nws_dom.iterrows():
    # clip segment to overlapping active 1-hour bins
    s_t = r["poly_beg"].floor("1h")
    e_t = r["poly_end"]
    while s_t < e_t:
        if int(s_t.timestamp()) in act_hr_set:
            ov_s = max(r["poly_beg"], s_t)
            ov_e = min(e_t, s_t + pd.Timedelta(hours=1))
            if ov_e > ov_s:
                nws_act_km2_hr += float(r["dom_area_km2"]) * (ov_e - ov_s).total_seconds() / 3600.0
        s_t += pd.Timedelta(hours=1)
out["total_domain_warned_km2_hr_mrms_active_only"] = nws_act_km2_hr

with open(CACHE / "nws_benchmark_2024_2025.json", "w") as f:
    json.dump(out, f, indent=2)

print(f"\n=== OFFICIAL NWS TORNADO WARNING BENCHMARK (2024-2025, DONE IN {time.time()-t0:.1f}s) ===")
for k, r in [("ALL 384", res_all), ("ACTIVE 367", res_act), ("EF1+ (" + str(len(ef1_pts)) + ")", res_ef1), ("2024", res_2024), ("2025", res_2025)]:
    print(f"  {k:14s}: POD={r['pod']*100:.1f}% ({r['n_tor_warned']}/{r['n_tornadoes']}) | "
          f"FAR={r['far']*100:.1f}% ({r['n_warnings']-r['n_warn_verified']}/{r['n_warnings']}) | "
          f"CSI={r['csi']:.3f} | Lead med={r['lead_warned_median_min']:.1f}m (mean {r['lead_warned_mean_min']:.1f}m, all {r['lead_all_mean_min']:.1f}m) | "
          f"InitArea med={r['init_area_km2_median']:.0f} km2 | Tot={r['total_warned_km2_hr_in_domain']:,.0f} km2-hr")
print(f"  Exact all-segment domain warned area: {tot_seg_km2_hr_exact:,.0f} km2-hr (MRMS-active hours only: {nws_act_km2_hr:,.0f} km2-hr)")
