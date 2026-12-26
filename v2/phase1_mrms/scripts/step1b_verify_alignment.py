import os, json, numpy as np, pandas as pd, geopandas as gpd
from pathlib import Path

hours = pd.date_range("2015-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz="UTC")

# 1. Domain polygon (263 cells in EPSG:5070 and EPSG:4326)
gdf = gpd.read_file("/workspace/tornado-research/phase1/data/grid_cells.geojson")
gdf_5070 = gdf.to_crs("EPSG:5070")
dom_5070 = gdf_5070.geometry.union_all()
dom_4326 = gdf.geometry.union_all()
print(f"Domain: {len(gdf)} cells, total area = {dom_5070.area/1e6:.1f} km2")
print(f"Domain 4326 bounds: {dom_4326.bounds}")

# 2. Check MRMS harmonized (>=3) distribution across years
print("\n=== MRMS HARMONIZED (>=3) PIXEL COUNTS BY YEAR ===")
for yr in ["2020", "2021", "2022", "2023", "2024", "2025"]:
    d = Path("/workspace/tornado-research/phase4/cache/mrms_pix") if int(yr) <= 2023 else Path("/workspace/tornado-research/final_test_2024_2025/cache/mrms_pix")
    fs = sorted([f for f in os.listdir(d) if f.startswith(f"MRMS_RotationTrack30min_00.50_{yr}")])
    sample = fs[::max(1, len(fs)//25)][:25]
    counts = {th: [] for th in [3, 4, 5, 6, 8, 10, 12]}
    for f in sample:
        a = np.load(d / f)["crop"]
        for th in counts:
            counts[th].append(int((a >= th).sum()))
    print(f"  {yr} (n={len(sample)}): " + ", ".join(f">={th}:{np.mean(counts[th]):.0f}" for th in [3,4,5,6,8,10,12]))

# 3. Check MRMS index files vs actual files on disk
idx_tr = np.load("/workspace/tornado-research/phase4/cache/mrms_rot_index.npz", allow_pickle=True)
idx_te = np.load("/workspace/tornado-research/final_test_2024_2025/cache/mrms_rot_index_test.npz", allow_pickle=True)
print("\nMRMS index train/val:", len(idx_tr["hour_idx"]),
      "years:", pd.Series(hours[idx_tr["hour_idx"]].year).value_counts().sort_index().to_dict())
print("MRMS index train/val non-empty:", {k: int((idx_tr[k] != "").sum()) for k in ["ll30_t","ll60_t","ml30_t","ml60_t","ll30_m30","ml30_m30"]})
print("MRMS index test:", len(idx_te["hour_idx"]),
      "years:", pd.Series(hours[idx_te["hour_idx"]].year).value_counts().sort_index().to_dict())
print("MRMS index test non-empty:", {k: int((idx_te[k] != "").sum()) for k in ["ll30_t","ll60_t","ml30_t","ml60_t","ll30_m30","ml30_m30"]})

# 4. Check HRRR feature caches for 2020-2023 vs 2024-2025
print("\n=== HRRR / ASOS CACHES ===")
p1b = Path("/workspace/tornado-research/phase1b/cache")
for f in sorted(os.listdir(p1b)):
    if f.endswith(".npz"):
        z = np.load(p1b / f, allow_pickle=True)
        print(f"  phase1b/{f}: {list(z.keys())[:10]}")
        for k in list(z.keys())[:4]:
            print(f"    {k}: {z[k].shape} {z[k].dtype}")

# 5. Check GLM coverage for 2020-2025
glm_tr = set(f[4:14] for f in os.listdir("/workspace/tornado-research/phase4/cache/glm_hours") if f.endswith(".npz"))
glm_te = set(f[4:14] for f in os.listdir("/workspace/tornado-research/final_test_2024_2025/cache/glm_hours") if f.endswith(".npz"))
print(f"\nGLM hours: train/val={len(glm_tr)}, test={len(glm_te)}")
ok_tr_t = sum(1 for h in idx_tr["hour_idx"] if (hours[int(h)] - pd.Timedelta(hours=1)).strftime("%Y%m%d%H") in glm_tr)
ok_tr_m1 = sum(1 for h in idx_tr["hour_idx"] if (hours[int(h)] - pd.Timedelta(hours=2)).strftime("%Y%m%d%H") in glm_tr)
ok_te_t = sum(1 for h in idx_te["hour_idx"] if (hours[int(h)] - pd.Timedelta(hours=1)).strftime("%Y%m%d%H") in glm_te)
ok_te_m1 = sum(1 for h in idx_te["hour_idx"] if (hours[int(h)] - pd.Timedelta(hours=2)).strftime("%Y%m%d%H") in glm_te)
print(f"GLM coverage at t-1h: tr={ok_tr_t}/{len(idx_tr['hour_idx'])}, te={ok_te_t}/{len(idx_te['hour_idx'])}")
print(f"GLM coverage at t-2h: tr={ok_tr_m1}/{len(idx_tr['hour_idx'])}, te={ok_te_m1}/{len(idx_te['hour_idx'])}")

# 6. Check NWS TOR polygons STATUS & coverage inside domain
nws = gpd.read_parquet("/workspace/tornado-research/torcast_v2/cache/nws_tor_polygons_2024_2025.parquet")
print("\n=== NWS 2024-2025 POLYGONS ===")
print("STATUS counts:", nws["STATUS"].value_counts().to_dict())
print("TORNTAG counts:", nws["TORNTAG"].value_counts(dropna=False).to_dict())
nws_dom = nws[nws.geometry.intersects(dom_5070)].copy()
print(f"Polygons intersecting 263-cell domain: {len(nws_dom)} rows, {nws_dom.groupby(['VTEC_YR','WFO','ETN']).ngroups} unique warnings")
new_dom = nws_dom[nws_dom["STATUS"] == "NEW"]
print(f"  STATUS=='NEW' intersecting domain: {len(new_dom)}, area_km2 p25/p50/p75/mean = {np.percentile(new_dom['area_km2'], [25,50,75]).round(1).tolist()} / {new_dom['area_km2'].mean():.1f}")
print(f"  Years of NEW in domain: {new_dom['ts_issue'].dt.year.value_counts().sort_index().to_dict()}")

# 7. Check SPC tornadoes in 2020-2025 intersecting our 263-cell domain
spc = pd.read_csv("/workspace/tornado-research/1950-2025_actual_tornadoes.csv", low_memory=False)
spc = spc[spc["yr"] >= 2020].copy()
# SPC tz==3 is CST (UTC-6), constant year-round per SPC spec! Let's verify.
spc["ts_utc"] = pd.to_datetime(spc["date"] + " " + spc["time"], errors="coerce") + pd.Timedelta(hours=6)
spc["ts_utc"] = spc["ts_utc"].dt.tz_localize("UTC")
spc_pts = gpd.GeoDataFrame(spc, geometry=gpd.points_from_xy(spc["slon"], spc["slat"]), crs="EPSG:4326").to_crs("EPSG:5070")
spc_dom = spc_pts[spc_pts.geometry.within(dom_5070)].copy()
print("\n=== SPC TORNADOES INSIDE 263-CELL DOMAIN ===")
print("By year:", spc_dom["yr"].value_counts().sort_index().to_dict())
# Check how many 2024-2025 SPC tornadoes fall during cached MRMS test hours
te_hrs = set(hours[idx_te["hour_idx"]])
in_te_hr = spc_dom[(spc_dom["yr"] >= 2024)]["ts_utc"].dt.floor("h").isin(te_hrs)
print(f"2024-2025 SPC tornadoes in domain: {len(spc_dom[spc_dom['yr']>=2024])}, falling in cached MRMS hours: {in_te_hr.sum()}")
tr_hrs = set(hours[idx_tr["hour_idx"]])
in_tr_hr = spc_dom[(spc_dom["yr"] <= 2023) & (spc_dom["ts_utc"] >= '2020-10-14')]["ts_utc"].dt.floor("h").isin(tr_hrs)
print(f"2020-10..2023 SPC tornadoes in domain: {len(spc_dom[(spc_dom['yr']<=2023)&(spc_dom['ts_utc']>='2020-10-14')])}, falling in cached MRMS hours: {in_tr_hr.sum()}")

# Verify March 15 2025 peak UTC hour
m15 = spc_dom[(spc_dom["yr"]==2025)&(spc_dom["mo"]==3)&(spc_dom["dy"]==15)]
print("\nMarch 15 2025 domain tornadoes by UTC hour:")
print(m15["ts_utc"].dt.hour.value_counts().sort_index().to_dict())
