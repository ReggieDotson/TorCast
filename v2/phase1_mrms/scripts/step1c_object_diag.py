import os, numpy as np, pandas as pd, geopandas as gpd
from pathlib import Path
from scipy import ndimage

hours = pd.date_range("2015-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz="UTC")
gdf = gpd.read_file("/workspace/tornado-research/phase1/data/grid_cells.geojson").to_crs("EPSG:5070")
dom_5070 = gdf.geometry.union_all()
dom_4326 = gpd.read_file("/workspace/tornado-research/phase1/data/grid_cells.geojson").geometry.union_all()

# Check GLM coverage for clock-hour h itself (needed for :30 snapshots)
idx_tr = np.load("/workspace/tornado-research/phase4/cache/mrms_rot_index.npz", allow_pickle=True)
idx_te = np.load("/workspace/tornado-research/final_test_2024_2025/cache/mrms_rot_index_test.npz", allow_pickle=True)
glm_tr = set(f[4:14] for f in os.listdir("/workspace/tornado-research/phase4/cache/glm_hours") if f.endswith(".npz"))
glm_te = set(f[4:14] for f in os.listdir("/workspace/tornado-research/final_test_2024_2025/cache/glm_hours") if f.endswith(".npz"))
print("GLM coverage at clock-hour h (for :30 frames):")
print("  tr:", sum(1 for h in idx_tr["hour_idx"] if hours[int(h)].strftime("%Y%m%d%H") in glm_tr), "/", len(idx_tr["hour_idx"]))
print("  te:", sum(1 for h in idx_te["hour_idx"] if hours[int(h)].strftime("%Y%m%d%H") in glm_te), "/", len(idx_te["hour_idx"]))

# Check March 15 2025 + a few 2023 storm hours for object counts & tornado capture at thresh 4, 5, 6
spc = pd.read_csv("/workspace/tornado-research/1950-2025_actual_tornadoes.csv", low_memory=False)
spc = spc[spc["yr"] == 2023].copy()
spc["ts_utc"] = (pd.to_datetime(spc["date"] + " " + spc["time"], errors="coerce") + pd.Timedelta(hours=6)).dt.tz_localize("UTC")
spcg = gpd.GeoDataFrame(spc, geometry=gpd.points_from_xy(spc["slon"], spc["slat"]), crs="EPSG:4326").to_crs("EPSG:5070")
spcg = spcg[spcg.geometry.within(dom_5070)].copy()

# Inspect a sample MRMS file to get exact crop indices for domain + 1.0 deg buffer
sample_f = idx_tr["ll30_t"][idx_tr["ll30_t"] != ""][0]
z = np.load(sample_f)
lat0, lon0, di, dj = float(z["lat0"]), float(z["lon0"]), float(z["di"]), float(z["dj"])
lon0_w = lon0 - 360.0
ny, nx = z["crop"].shape
print(f"MRMS grid: shape=({ny},{nx}), lat=[{lat0-(ny-1)*dj:.4f},{lat0:.4f}], lon=[{lon0_w:.4f},{lon0_w+(nx-1)*di:.4f}], di={di}, dj={dj}")

# Domain bbox + 0.8 deg upstream margin (for detecting approaching storms!)
LAT_MIN, LAT_MAX = 29.1, 37.6
LON_MIN, LON_MAX = -92.8, -80.8
r0 = max(0, int(np.floor((lat0 - LAT_MAX) / dj)))
r1 = min(ny, int(np.ceil((lat0 - LAT_MIN) / dj)))
c0 = max(0, int(np.floor((LON_MIN - lon0_w) / di)))
c1 = min(nx, int(np.ceil((LON_MAX - lon0_w) / di)))
print(f"Sub-crop: r=[{r0}:{r1}] ({r1-r0}), c=[{c0}:{c1}] ({c1-c0}) -> {(r1-r0)*(c1-c0)/1e6:.2f}M px")

# Test connected components on 2023 tornadoes using MRMS frame <= tornado_time
# Map hour_idx -> ll30_t, ll30_m30
hmap = {}
for i, h in enumerate(idx_tr["hour_idx"]):
    ts = hours[int(h)]
    if ts.year == 2023:
        if idx_tr["ll30_t"][i]: hmap[ts] = idx_tr["ll30_t"][i]
        if idx_tr["ll30_m30"][i]: hmap[ts - pd.Timedelta(minutes=30)] = idx_tr["ll30_m30"][i]

print(f"2023 30-min MRMS frames indexed: {len(hmap)}")
# Check object counts on 30 random active frames & tornado distance to nearest object
import time
t0 = time.time()
rng = np.random.default_rng(42)
keys = sorted(hmap.keys())
samp_keys = [keys[i] for i in rng.choice(len(keys), min(40, len(keys)), replace=False)]
for th in [4.0, 5.0, 6.0]:
    n_objs = []
    for k in samp_keys:
        a = np.load(hmap[k])["crop"][r0:r1, c0:c1]
        a = np.where(a >= 3.0, a, 0.0)
        m = ndimage.binary_dilation(a >= th, iterations=3)
        lbl, n = ndimage.label(m)
        sizes = np.bincount(lbl.ravel())[1:]
        n_objs.append(int((sizes >= 12).sum())) # ~12 dilated px
    print(f"  thresh={th:.1f} (dil=3, min_sz=12): mean={np.mean(n_objs):.1f}, median={np.median(n_objs):.1f}, p90={np.percentile(n_objs,90):.1f}, max={max(n_objs)} ({time.time()-t0:.1f}s)")

# Check how close each 2023 tornado is to nearest MRMS ll30 peak >= th in frame just <= touchdown
print("\n=== 2023 TORNADO RECALL CEILING vs MRMS THRESHOLD (frame <= tornado_time) ===")
tor_dists = {th: [] for th in [3.0, 4.0, 5.0, 6.0, 7.0]}
tor_max_rot = []
checked = 0
for _, row in spcg.iterrows():
    # find latest 30-min frame <= ts_utc (and not older than 35 min)
    ft = row["ts_utc"].floor("30min")
    if ft not in hmap:
        continue
    a = np.load(hmap[ft])["crop"][r0:r1, c0:c1]
    a = np.where(a >= 3.0, a, 0.0)
    # pixel coord of tornado
    tr = int(round((lat0 - r0 * dj - row["slat"]) / dj))
    tc = int(round((row["slon"] - (lon0_w + c0 * di)) / di))
    # check max rotation within ~40 km (~80 px) and ~20 km (~40 px)
    rr0, rr1 = max(0, tr-100), min(a.shape[0], tr+100)
    cc0, cc1 = max(0, tc-120), min(a.shape[1], tc+120)
    sub = a[rr0:rr1, cc0:cc1]
    # distance grid in km (approx: 1 deg lat = 111.1 km, 1 deg lon = 93 km at 33N)
    yy, xx = np.ogrid[rr0-tr:rr1-tr, cc0-tc:cc1-tc]
    dist_km = np.sqrt((yy * dj * 111.1)**2 + (xx * di * 93.0)**2)
    tor_max_rot.append(float(sub[dist_km <= 40].max()) if (dist_km <= 40).any() else 0.0)
    for th in tor_dists:
        m = (sub >= th) & (dist_km <= 60)
        tor_dists[th].append(float(dist_km[m].min()) if m.any() else 999.0)
    checked += 1

print(f"Checked {checked}/{len(spcg)} 2023 domain tornadoes:")
mr = np.array(tor_max_rot)
print(f"  max ll30 within 40 km at t<=touchdown: p10={np.percentile(mr,10):.1f}, p25={np.percentile(mr,25):.1f}, p50={np.percentile(mr,50):.1f}, p90={np.percentile(mr,90):.1f}")
for th in [3.0, 4.0, 5.0, 6.0, 7.0]:
    d = np.array(tor_dists[th])
    print(f"  ll30 >= {th:.1f}: <=15km {(d<=15).mean()*100:.1f}%, <=25km {(d<=25).mean()*100:.1f}%, <=40km {(d<=40).mean()*100:.1f}%, <=60km {(d<=60).mean()*100:.1f}%, med={np.median(d):.1f}km")
