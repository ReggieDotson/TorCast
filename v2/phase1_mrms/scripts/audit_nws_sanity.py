import numpy as np, pandas as pd, geopandas as gpd
from pathlib import Path

CACHE = Path("/workspace/tornado-research/torcast_v2/cache")
nws = gpd.read_parquet(CACHE / "nws_tor_polygons_2024_2025.parquet")
print("Columns:", list(nws.columns))
print("VTEC_YR value_counts:", nws["VTEC_YR"].value_counts(dropna=False).to_dict())
print("STATUS value_counts:", nws["STATUS"].value_counts(dropna=False).to_dict())
for c in ["ISSUED", "EXPIRED", "INIT_ISS", "INIT_EXP", "POLY_BEG", "POLY_END"]:
    s = nws[c].astype(str).str.strip()
    dt = pd.to_datetime(s, format="%Y%m%d%H%M", utc=True, errors="coerce")
    print(f"  {c}: na={dt.isna().sum()}, min={dt.min()}, max={dt.max()}")

# Check wid duration anomalies
def parse_ts(s): return pd.to_datetime(s.astype(str).str.strip(), format="%Y%m%d%H%M", utc=True, errors="coerce")
nws["pb"] = parse_ts(nws["POLY_BEG"])
nws["pe"] = parse_ts(nws["POLY_END"])
nws["ii"] = parse_ts(nws["INIT_ISS"])
nws["wid"] = nws["VTEC_YR"].astype(str) + "_" + nws["WFO"].astype(str) + "_" + nws["ETN"].astype(str)
dur = nws.groupby("wid").agg(min_pb=("pb","min"), max_pe=("pe","max"), n=("pb","size"))
dur["span_min"] = (dur["max_pe"] - dur["min_pb"]).dt.total_seconds()/60.0
print("\nTop 10 longest warning spans (min):")
print(dur.sort_values("span_min", ascending=False).head(10).to_string())

# Check why POD was 49%: compare tornado ts_utc vs nearest NWS warning in space & time!
dom_5070 = gpd.read_file("/workspace/tornado-research/phase1/data/grid_cells.geojson").to_crs("EPSG:5070").geometry.union_all()
spc = pd.read_parquet(CACHE / "spc_domain_2020_2025.parquet")
spc["ts_utc"] = pd.to_datetime(spc["ts_utc"], utc=True)
spc2425 = spc[spc["yr"].isin([2024, 2025])].copy().reset_index(drop=True)
spc_pts = gpd.GeoDataFrame(spc2425, geometry=gpd.points_from_xy(spc2425["slon"], spc2425["slat"]), crs="EPSG:4326").to_crs("EPSG:5070")

nws_dom = nws[nws.geometry.intersects(dom_5070)].copy()
sidx = nws_dom.sindex
best_dt = []
for _, r in spc_pts.iterrows():
    cands = list(sidx.intersection(r.geometry.bounds))
    dts = []
    for ci in cands:
        wr = nws_dom.iloc[ci]
        if wr.geometry.contains(r.geometry):
            dts.append((r["ts_utc"] - wr["pb"]).total_seconds()/60.0)
    if dts:
        # closest absolute
        best_dt.append(min(dts, key=lambda x: abs(x)))
    else:
        best_dt.append(np.nan)
b = np.array(best_dt, dtype=float)
fin = b[np.isfinite(b)]
print(f"\nSPC 2024-2025 tornadoes inside ANY 2024-2025 polygon spatially: {len(fin)}/{len(b)} ({len(fin)/len(b)*100:.1f}%)")
print("Signed time diff (tor_utc - poly_beg) for closest spatial match:")
print(f"  within [-15, +90] min: {((fin >= -15) & (fin <= 90)).sum()}/{len(b)} ({((fin >= -15) & (fin <= 90)).mean()*100:.1f}%)")
print(f"  within [40, 90] min (DST check!!): {((fin >= 40) & (fin <= 90)).sum()}")
print(f"  within [-90, -40] min (DST check!!): {((fin >= -90) & (fin <= -40)).sum()}")
print(f"  within [-60, -5] min: {((fin >= -60) & (fin <= -5)).sum()}")
print(f"  within [0, 60] min: {((fin >= 0) & (fin <= 60)).sum()}")
print("  Percentiles [5,10,25,50,75,90,95] of fin:", np.percentile(fin, [5,10,25,50,75,90,95]).round(1).tolist())

# Inspect 10 missed tornadoes during March 15 2025 or 2024
print("\nSample missed/offset tornadoes (|dt| > 45 min or NaN):")
spc_pts["best_dt"] = b
m15 = spc_pts[(spc_pts["yr"]==2025)&(spc_pts["mo"]==3)&(spc_pts["dy"]==15)]
print(f"March 15 2025: {len(m15)} tornadoes, dt median={m15['best_dt'].median():.1f}, in [-10,60]: {((m15['best_dt']>=-10)&(m15['best_dt']<=60)).sum()}/{len(m15)}")
print(m15[["date","time","ts_utc","st","mag","slat","slon","best_dt"]].head(12).to_string())
