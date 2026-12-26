import io, json, time, zipfile, tempfile, os
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import requests

CACHE = Path("/workspace/tornado-research/torcast_v2/cache")
CACHE.mkdir(parents=True, exist_ok=True)

# 1. Fetch official 2024-2025 NWS Tornado Warning polygons (TO.W) from IEM
STATES = ["MS", "AL", "TN", "LA", "AR", "MO", "KY", "GA", "FL"]
ST_QS = "&".join(f"states={s}" for s in STATES)

parts = []
for yr in (2024, 2025):
    url = (
        f"https://mesonet.agron.iastate.edu/cgi-bin/request/gis/watchwarn.py"
        f"?location_group=states&{ST_QS}&sts={yr}-01-01T00:00Z&ets={yr+1}-01-01T00:00Z"
        f"&accept=shapefile&limitps=yes&phenomena=TO&significance=W"
    )
    print(f"Fetching {yr} TO.W from IEM...", flush=True)
    r = requests.get(url, timeout=90)
    r.raise_for_status()
    print(f"  {yr}: {len(r.content)/1e6:.2f} MB", flush=True)
    with tempfile.TemporaryDirectory() as td:
        zf = zipfile.ZipFile(io.BytesIO(r.content))
        zf.extractall(td)
        shp = list(Path(td).glob("*.shp"))[0]
        g = gpd.read_file(shp)
        g["year_q"] = yr
        parts.append(g)

wwa = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=parts[0].crs)
print("Raw 2024-2025 TO.W count:", len(wwa))
print("Columns:", list(wwa.columns))
print(wwa.drop(columns="geometry").head(3).to_string())

# Parse timestamps
def parse_ts(s):
    st = s.astype(str).str.strip()
    ts = pd.to_datetime(st, format="%Y%m%d%H%M", utc=True, errors="coerce")
    if ts.isna().mean() > 0.2:
        ts = pd.to_datetime(st, utc=True, errors="coerce")
    return ts

iss_col = "ISSUED" if "ISSUED" in wwa.columns else "INIT_ISS"
exp_col = "EXPIRED" if "EXPIRED" in wwa.columns else "INIT_EXP"
wwa["ts_issue"] = parse_ts(wwa[iss_col])
wwa["ts_expire"] = parse_ts(wwa[exp_col])
if "INIT_ISS" in wwa.columns:
    wwa["ts_init_issue"] = parse_ts(wwa["INIT_ISS"])
if "INIT_EXP" in wwa.columns:
    wwa["ts_init_expire"] = parse_ts(wwa["INIT_EXP"])

# Deduplicate exact polygon+event (IEM returns one row per unique WFO+ETN+polygon when limitps=yes)
wwa_5070 = wwa.to_crs("EPSG:5070")
wwa["area_km2"] = wwa_5070.geometry.area / 1e6
# Check if WFO/ETN duplicates exist (multi-state or SVS updates)
if {"WFO", "ETN"}.issubset(wwa.columns):
    print("Unique (year, WFO, ETN):", wwa.groupby([wwa["ts_issue"].dt.year, "WFO", "ETN"]).ngroups)
    print("Sample dupes? count per (yr, WFO, ETN) value_counts:", wwa.groupby([wwa["ts_issue"].dt.year, "WFO", "ETN"]).size().value_counts().head(5).to_dict())

# Save full polygons in EPSG:5070 (parquet)
wwa_5070["area_km2"] = wwa["area_km2"]
wwa_5070["ts_issue"] = wwa["ts_issue"]
wwa_5070["ts_expire"] = wwa["ts_expire"]
if "ts_init_issue" in wwa.columns:
    wwa_5070["ts_init_issue"] = wwa["ts_init_issue"]
if "ts_init_expire" in wwa.columns:
    wwa_5070["ts_init_expire"] = wwa["ts_init_expire"]
out_pq = CACHE / "nws_tor_polygons_2024_2025.parquet"
wwa_5070.to_parquet(out_pq)
print(f"Saved {len(wwa_5070)} polygons to {out_pq}")
print("Area km2 percentiles [10,25,50,75,90,99]:", np.percentile(wwa["area_km2"].dropna(), [10,25,50,75,90,99]).round(1).tolist())

# 2. Check MRMS min/max/quantiles by year across 2020-2025!
print("\n=== MRMS VALUE DISTRIBUTION BY YEAR (harmonization audit) ===")
for yr in ["2020", "2021", "2022", "2023", "2024", "2025"]:
    d = Path("/workspace/tornado-research/phase4/cache/mrms_pix") if int(yr) <= 2023 else Path("/workspace/tornado-research/final_test_2024_2025/cache/mrms_pix")
    fs = sorted([f for f in os.listdir(d) if f.startswith(f"MRMS_RotationTrack30min_00.50_{yr}")])
    if not fs: continue
    sample = fs[::max(1, len(fs)//8)][:8]
    mins, maxs, npos, nneg, nlt3 = [], [], [], [], []
    for f in sample:
        a = np.load(d / f)["crop"]
        mins.append(float(a.min()))
        maxs.append(float(a.max()))
        npos.append(int((a > 0).sum()))
        nneg.append(int((a < 0).sum()))
        nlt3.append(int(((a > 0) & (a < 3)).sum()))
    print(f"  {yr} ({len(fs)} files): min={min(mins):.1f}, max={max(maxs):.1f}, mean_n>0={np.mean(npos):.0f}, mean_0<a<3={np.mean(nlt3):.0f}, mean_n<0={np.mean(nneg):.0f}")

# 3. Also check MRMS ML30min by year
print("\n=== MRMS ML30min VALUE DISTRIBUTION BY YEAR ===")
for yr in ["2020", "2021", "2022", "2023", "2024", "2025"]:
    d = Path("/workspace/tornado-research/phase4/cache/mrms_pix") if int(yr) <= 2023 else Path("/workspace/tornado-research/final_test_2024_2025/cache/mrms_pix")
    fs = sorted([f for f in os.listdir(d) if f.startswith(f"MRMS_RotationTrackML30min_00.50_{yr}")])
    if not fs: continue
    sample = fs[::max(1, len(fs)//8)][:8]
    mins, maxs, npos, nneg, nlt3 = [], [], [], [], []
    for f in sample:
        a = np.load(d / f)["crop"]
        mins.append(float(a.min()))
        maxs.append(float(a.max()))
        npos.append(int((a > 0).sum()))
        nneg.append(int((a < 0).sum()))
        nlt3.append(int(((a > 0) & (a < 3)).sum()))
    print(f"  {yr} ({len(fs)} files): min={min(mins):.1f}, max={max(maxs):.1f}, mean_n>0={np.mean(npos):.0f}, mean_0<a<3={np.mean(nlt3):.0f}, mean_n<0={np.mean(nneg):.0f}")
