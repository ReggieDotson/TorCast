"""TorCast v2 Phase 1 - Step 3a (v2): Official 2024-2025 NWS Tornado Warning (TO.W) benchmark.

Fixes:
  1. Groups unique warnings by (VTEC_YR, WFO, ETN, INIT_ISS) so NWS ETN resets (like LIX 2025) NEVER merge warnings across weeks!
  2. Uses BOTH touchdown point (slat,slon) AND full SPC track LineString (slat,slon -> elat,elon) for standard NWS verification!
  3. Checks distance of missed tornadoes to nearest polygon to diagnose any IEM missingness.
  4. Handles IEM rows where POLY_BEG/POLY_END are missing by falling back to ISSUED/EXPIRED.
"""
import json, time
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import LineString, Point
from shapely.ops import unary_union

CACHE = Path("/workspace/tornado-research/torcast_v2/cache")
t0 = time.time()

dom_gdf = gpd.read_file("/workspace/tornado-research/phase1/data/grid_cells.geojson").to_crs("EPSG:5070")
dom_5070 = dom_gdf.geometry.union_all()

spc = pd.read_parquet(CACHE / "spc_domain_2020_2025.parquet")
spc["ts_utc"] = pd.to_datetime(spc["ts_utc"], utc=True)
spc2425 = spc[spc["yr"].isin([2024, 2025])].copy().reset_index(drop=True)

# Touchdown points & track lines (EPSG:5070)
spc_pts = gpd.GeoDataFrame(spc2425, geometry=gpd.points_from_xy(spc2425["slon"], spc2425["slat"]), crs="EPSG:4326").to_crs("EPSG:5070")
track_geoms = []
for _, r in spc2425.iterrows():
    if pd.notna(r["elat"]) and pd.notna(r["elon"]) and r["elat"] != 0 and r["elon"] != 0 and (abs(r["elat"]-r["slat"])>1e-5 or abs(r["elon"]-r["slon"])>1e-5):
        track_geoms.append(LineString([(r["slon"], r["slat"]), (r["elon"], r["elat"])]))
    else:
        track_geoms.append(Point(r["slon"], r["slat"]))
spc_tracks = gpd.GeoDataFrame(spc2425, geometry=track_geoms, crs="EPSG:4326").to_crs("EPSG:5070")

# Check active MRMS 30-min frames
hours = pd.date_range("2015-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz="UTC")
idx_te = np.load("/workspace/tornado-research/final_test_2024_2025/cache/mrms_rot_index_test.npz", allow_pickle=True)
active_30m_ts = set()
act_hr_set = set()
for i, h in enumerate(idx_te["hour_idx"]):
    ts = hours[int(h)]
    act_hr_set.add(int(ts.timestamp()))
    if idx_te["ll30_t"][i]: active_30m_ts.add(int(ts.timestamp()))
    if idx_te["ll30_m30"][i]: active_30m_ts.add(int((ts - pd.Timedelta(minutes=30)).timestamp()))
spc_ts_s = spc_pts["ts_utc"].dt.as_unit("s").astype("int64").to_numpy()
in_active = np.array([int((t // 1800) * 1800) in active_30m_ts for t in spc_ts_s])

# Load NWS polygons & fix timestamps
nws = gpd.read_parquet(CACHE / "nws_tor_polygons_2024_2025.parquet")
def parse_ts(s):
    return pd.to_datetime(s.astype(str).str.strip(), format="%Y%m%d%H%M", utc=True, errors="coerce")
nws["ts_iss"] = parse_ts(nws["ISSUED"])
nws["ts_exp"] = parse_ts(nws["EXPIRED"])
nws["ts_init_iss"] = parse_ts(nws["INIT_ISS"])
nws["ts_init_exp"] = parse_ts(nws["INIT_EXP"])
nws["poly_beg"] = parse_ts(nws["POLY_BEG"]).fillna(nws["ts_iss"])
nws["poly_end"] = parse_ts(nws["POLY_END"]).fillna(nws["ts_exp"])
# EXACT unique warning key including INIT_ISS (immune to NWS ETN resets!)
nws["wid"] = nws["VTEC_YR"].astype(str) + "_" + nws["WFO"].astype(str) + "_" + nws["ETN"].astype(str) + "_" + nws["INIT_ISS"].astype(str)
nws = nws[nws.geometry.notna() & (~nws.geometry.is_empty) & nws["ts_init_iss"].notna()].copy()

# Intersect domain
nws_dom = nws[nws.geometry.intersects(dom_5070)].copy()
nws_dom["dom_area_km2"] = nws_dom.geometry.intersection(dom_5070).area / 1e6
nws_dom["full_area_km2"] = nws_dom.geometry.area / 1e6
# Only rows with POLY_BEG present represent active polygon revisions (avoid double counting CAN/EXP duplicating NEW!)
nws_has_pb = nws_dom[nws_dom["POLY_BEG"].notna() & (nws_dom["POLY_BEG"].astype(str) != "None")].copy()
nws_has_pb["pb"] = parse_ts(nws_has_pb["POLY_BEG"])
nws_has_pb["pe"] = parse_ts(nws_has_pb["POLY_END"])
nws_has_pb["dur_hr"] = np.clip((nws_has_pb["pe"] - nws_has_pb["pb"]).dt.total_seconds() / 3600.0, 0.0, 2.0)

print(f"NWS rows intersecting domain: {len(nws_dom)} | rows with POLY_BEG/END: {len(nws_has_pb)} | unique warnings (w/ INIT_ISS): {nws_dom['wid'].nunique()}")
# Check how many warnings have STATUS==NEW in nws_dom
print("STATUS in nws_dom:", nws_dom["STATUS"].value_counts().to_dict())

# Group unique warnings
grp_rows = []
for wid, g in nws_dom.groupby("wid"):
    g_s = g.sort_values("ts_iss")
    new_r = g_s[g_s["STATUS"] == "NEW"]
    init_row = new_r.iloc[0] if len(new_r) else g_s.iloc[0]
    init_iss = init_row["ts_init_iss"]
    init_exp = init_row["ts_init_exp"]
    # Max end time capped at init_iss + 90 min (safety check against any malformed record)
    raw_end = g_s["poly_end"].max()
    last_end = min(raw_end, init_iss + pd.Timedelta(minutes=90)) if pd.notna(raw_end) else init_exp
    union_geom = unary_union(g_s.geometry.values)
    # Time-integrated area from POLY_BEG..POLY_END rows if available, else initial polygon * (init_exp - init_iss)
    gp = nws_has_pb[nws_has_pb["wid"] == wid]
    if len(gp):
        seg_km2_hr = float((gp["dom_area_km2"] * gp["dur_hr"]).sum())
    else:
        seg_km2_hr = float(init_row["dom_area_km2"] * np.clip((last_end - init_iss).total_seconds()/3600.0, 0.0, 2.0))
    grp_rows.append({
        "wid": wid, "year": int(init_iss.year), "wfo": str(init_row["WFO"]),
        "init_issue": init_iss, "last_end": last_end,
        "init_area_km2": float(init_row["full_area_km2"]),
        "init_dom_area_km2": float(init_row["dom_area_km2"]),
        "seg_km2_hr": seg_km2_hr,
        "total_dur_min": float((last_end - init_iss).total_seconds() / 60.0),
        "is_obs": int((g_s["TORNTAG"].astype(str).str.upper() == "OBSERVED").any()),
        "geometry": union_geom,
    })

warn_gdf = gpd.GeoDataFrame(grp_rows, crs="EPSG:5070")
warn_sig = warn_gdf[warn_gdf["init_dom_area_km2"] >= 10.0].copy().reset_index(drop=True)
print(f"Unique warnings >=10km2 in domain: {len(warn_sig)} | max span={warn_sig['total_dur_min'].max():.0f}m, med span={warn_sig['total_dur_min'].median():.0f}m")

# Full US 2024-2025 SPC tracks for fair warning-verification (don't penalize border warnings whose tornado touched down just across state line)
spc_all = pd.read_csv("/workspace/tornado-research/1950-2025_actual_tornadoes.csv", low_memory=False)
spc_all = spc_all[spc_all["yr"].isin([2024, 2025])].copy()
spc_all["ts_utc"] = (pd.to_datetime(spc_all["date"] + " " + spc_all["time"], errors="coerce") + pd.Timedelta(hours=6)).dt.tz_localize("UTC")
spc_all = spc_all[spc_all["ts_utc"].notna()].copy().reset_index(drop=True)
all_geoms = [
    LineString([(r["slon"], r["slat"]), (r["elon"], r["elat"])]) if (pd.notna(r["elat"]) and r["elat"]!=0 and (abs(r["elat"]-r["slat"])>1e-5 or abs(r["elon"]-r["slon"])>1e-5))
    else Point(r["slon"], r["slat"])
    for _, r in spc_all.iterrows()
]
spc_all_t = gpd.GeoDataFrame(spc_all, geometry=all_geoms, crs="EPSG:4326").to_crs("EPSG:5070")

def eval_nws(warn_sub, tor_gdf, label, use_track=False):
    sidx_w = warn_sub.sindex
    tor_hit = np.zeros(len(tor_gdf), dtype=bool)
    tor_lead = np.full(len(tor_gdf), np.nan)
    tor_lead_raw = np.full(len(tor_gdf), np.nan)
    for ti, trow in tor_gdf.iterrows():
        geom = trow.geometry
        tt = trow["ts_utc"]
        cand = list(sidx_w.intersection(geom.bounds))
        best = None
        for wi in cand:
            wrow = warn_sub.iloc[wi]
            if (tt >= wrow["init_issue"] - pd.Timedelta(minutes=2)) and (tt <= wrow["last_end"] + pd.Timedelta(minutes=2)):
                if wrow.geometry.intersects(geom):
                    lead = (tt - wrow["init_issue"]).total_seconds() / 60.0
                    if best is None or lead > best:
                        best = lead
        if best is not None:
            tor_hit[ti] = True
            tor_lead_raw[ti] = best
            tor_lead[ti] = max(0.0, best)

    # Verify each warning against FULL US SPC tracks (fair FAR!)
    sidx_t = spc_all_t.sindex
    warn_hit = np.zeros(len(warn_sub), dtype=bool)
    for wi, wrow in warn_sub.iterrows():
        cand = list(sidx_t.intersection(wrow.geometry.bounds))
        for ti in cand:
            tr = spc_all_t.iloc[ti]
            if (tr["ts_utc"] >= wrow["init_issue"] - pd.Timedelta(minutes=2)) and (tr["ts_utc"] <= wrow["last_end"] + pd.Timedelta(minutes=2)):
                if wrow.geometry.intersects(tr.geometry):
                    warn_hit[wi] = True
                    break

    pod = float(tor_hit.mean())
    far = float(1.0 - warn_hit.mean())
    csi = 1.0 / (1.0 / max(pod, 1e-9) + 1.0 / max(1.0 - far, 1e-9) - 1.0) if (pod > 0 and far < 1) else 0.0
    hl = tor_lead[tor_hit]
    hr = tor_lead_raw[tor_hit]
    all_l = np.where(tor_hit, tor_lead, 0.0)
    tot_km2_hr = float(warn_sub["seg_km2_hr"].sum())
    return {
        "label": label, "n_tornadoes": int(len(tor_gdf)), "n_tor_warned": int(tor_hit.sum()),
        "n_warnings": int(len(warn_sub)), "n_warn_verified": int(warn_hit.sum()),
        "pod": pod, "far": far, "csi": float(csi),
        "lead_warned_median_min": float(np.median(hl)) if len(hl) else np.nan,
        "lead_warned_mean_min": float(np.mean(hl)) if len(hl) else np.nan,
        "lead_warned_p25_p75_min": [float(np.percentile(hl, 25)), float(np.percentile(hl, 75))] if len(hl) else [None, None],
        "lead_all_mean_min": float(np.mean(all_l)),
        "lead_raw_median_min": float(np.median(hr)) if len(hr) else np.nan,
        "init_area_km2_median": float(warn_sub["init_area_km2"].median()),
        "init_area_km2_mean": float(warn_sub["init_area_km2"].mean()),
        "init_area_km2_p25_p75": [float(warn_sub["init_area_km2"].quantile(0.25)), float(warn_sub["init_area_km2"].quantile(0.75))],
        "total_warned_km2_hr_in_domain": tot_km2_hr,
        "warned_km2_hr_per_tornado": float(tot_km2_hr / len(tor_gdf)),
        "total_dur_min_median": float(warn_sub["total_dur_min"].median()),
    }, tor_hit

# Also diagnose distance of the missed March 15 2025 EF4 LA / EF2 MS to nearest warning polygon at that time!
r_pt_all, hit_pt = eval_nws(warn_sig, spc_pts, "NWS_touchdown_point_all_384")
r_tr_all, hit_tr = eval_nws(warn_sig, spc_tracks, "NWS_full_track_all_384", use_track=True)
r_pt_act, _ = eval_nws(warn_sig, spc_pts[in_active].reset_index(drop=True), "NWS_touchdown_point_active_363")
r_tr_act, _ = eval_nws(warn_sig, spc_tracks[in_active].reset_index(drop=True), "NWS_full_track_active_363", use_track=True)
r_ef1_tr, _ = eval_nws(warn_sig, spc_tracks[spc_tracks["mag"]>=1].reset_index(drop=True), "NWS_full_track_EF1plus_258", use_track=True)
r_24, _ = eval_nws(warn_sig[warn_sig["year"]==2024].reset_index(drop=True), spc_tracks[spc_tracks["yr"]==2024].reset_index(drop=True), "NWS_2024_track")
r_25, _ = eval_nws(warn_sig[warn_sig["year"]==2025].reset_index(drop=True), spc_tracks[spc_tracks["yr"]==2025].reset_index(drop=True), "NWS_2025_track")

# Diagnose missed March 15 2025 tornadoes
m15_idx = spc_tracks[(spc_tracks["yr"]==2025)&(spc_tracks["mo"]==3)&(spc_tracks["dy"]==15)].index
print("\nMissed March 15 2025 tornadoes (full track check):")
for ti in m15_idx:
    if not hit_tr[ti]:
        row = spc_tracks.loc[ti]
        tt = row["ts_utc"]
        act_w = warn_sig[(warn_sig["init_issue"] <= tt + pd.Timedelta(minutes=15)) & (warn_sig["last_end"] >= tt - pd.Timedelta(minutes=15))]
        dmin = float(act_w.geometry.distance(row.geometry).min() / 1000.0) if len(act_w) else 999.0
        print(f"  {tt} {row['st']} EF{row['mag']} ({row['slat']:.2f},{row['slon']:.2f}) -> nearest active TO.W = {dmin:.1f} km")

# Exact km2-hr inside domain during MRMS active hours
tot_all_km2_hr = float(warn_gdf["seg_km2_hr"].sum())
nws_act_km2_hr = 0.0
for _, r in nws_has_pb.iterrows():
    s_t = r["pb"].floor("1h")
    e_t = r["pe"]
    while s_t < e_t:
        if int(s_t.timestamp()) in act_hr_set:
            ov_s = max(r["pb"], s_t)
            ov_e = min(e_t, s_t + pd.Timedelta(hours=1))
            if ov_e > ov_s:
                nws_act_km2_hr += float(r["dom_area_km2"]) * (ov_e - ov_s).total_seconds() / 3600.0
        s_t += pd.Timedelta(hours=1)

# Save March 15 2025 NWS polygons for plotting (full unique warnings with valid timestamps!)
m15_plot = nws_dom[(nws_dom["ts_init_iss"] >= "2025-03-15 00:00:00+00:00") & (nws_dom["ts_init_iss"] < "2025-03-16 00:00:00+00:00")].copy()
m15_plot.to_parquet(CACHE / "nws_tor_m15_2025.parquet")

out = {
    "point_all_384": r_pt_all, "track_all_384": r_tr_all,
    "point_active_363": r_pt_act, "track_active_363": r_tr_act,
    "track_ef1_plus": r_ef1_tr,
    "by_year_track": {"2024": r_24, "2025": r_25},
    "total_domain_warned_km2_hr_all": tot_all_km2_hr,
    "total_domain_warned_km2_hr_mrms_active_only": nws_act_km2_hr,
}
with open(CACHE / "nws_benchmark_2024_2025.json", "w") as f:
    json.dump(out, f, indent=2)

print(f"\n=== OFFICIAL NWS TO.W BENCHMARK (2024-2025, FIXED, {time.time()-t0:.1f}s) ===")
for k, r in [("PT ALL 384", r_pt_all), ("TRK ALL 384", r_tr_all), ("PT ACT 363", r_pt_act), ("TRK ACT 363", r_tr_act), ("TRK EF1+", r_ef1_tr), ("2024 TRK", r_24), ("2025 TRK", r_25)]:
    print(f"  {k:12s}: POD={r['pod']*100:.1f}% ({r['n_tor_warned']}/{r['n_tornadoes']}) | "
          f"FAR={r['far']*100:.1f}% ({r['n_warnings']-r['n_warn_verified']}/{r['n_warnings']}) | "
          f"CSI={r['csi']:.3f} | Lead med={r['lead_warned_median_min']:.1f}m (mean {r['lead_warned_mean_min']:.1f}m, all {r['lead_all_mean_min']:.1f}m) | "
          f"InitArea med={r['init_area_km2_median']:.0f} km2 | Tot={r['total_warned_km2_hr_in_domain']:,.0f} km2-hr")
print(f"  Exact total domain warned area: {tot_all_km2_hr:,.0f} km2-hr (MRMS-active hours: {nws_act_km2_hr:,.0f} km2-hr)")
