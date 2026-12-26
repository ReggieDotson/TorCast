import time, os, numpy as np, pandas as pd, geopandas as gpd, rasterio
from pathlib import Path
from scipy import ndimage
from rasterio.warp import reproject, Resampling

CACHE = Path("/workspace/tornado-research/torcast_v2/cache")
CACHE.mkdir(parents=True, exist_ok=True)

# Exact MRMS sub-crop grid (from step1c_object_diag.py)
# MRMS full crop: lat0=39.5025, lon0_w=-97.0025, di=0.005, dj=0.005, shape=(2602,3802)
R0, R1 = 380, 2081   # 1701 rows: lat 37.6025 down to 29.1025
C0, C1 = 840, 3241   # 2401 cols: lon -92.8025 to -80.8025
DI, DJ = 0.005, 0.005
LAT0_SUB = 39.5025 - R0 * DJ
LON0_SUB = (262.9975 - 360.0) + C0 * DI
NY, NX = R1 - R0, C1 - C0

t0 = time.time()
print(f"Building terrain features on exact MRMS sub-grid: ({NY}, {NX}), lat=[{LAT0_SUB-(NY-1)*DJ:.4f},{LAT0_SUB:.4f}], lon=[{LON0_SUB:.4f},{LON0_SUB+(NX-1)*DI:.4f}]", flush=True)

# 1. Reproject 90m DEM onto exact MRMS sub-grid (mean, plus compute slope/TRI/TPI from 0.5km grid)
dem_path = "/workspace/tornado-research/phase1/terrain/cop_dem_90m_ms_al_tn_mosaic.tif"
dst_transform = rasterio.transform.from_origin(LON0_SUB - DI/2, LAT0_SUB + DJ/2, DI, DJ)

elev_mean = np.full((NY, NX), np.nan, dtype=np.float32)
elev_max = np.full((NY, NX), np.nan, dtype=np.float32)
elev_min = np.full((NY, NX), np.nan, dtype=np.float32)
with rasterio.open(dem_path) as src:
    reproject(
        source=rasterio.band(src, 1), destination=elev_mean,
        src_transform=src.transform, src_crs=src.crs, src_nodata=src.nodata,
        dst_transform=dst_transform, dst_crs="EPSG:4326", dst_nodata=np.nan,
        resampling=Resampling.average
    )
    reproject(
        source=rasterio.band(src, 1), destination=elev_max,
        src_transform=src.transform, src_crs=src.crs, src_nodata=src.nodata,
        dst_transform=dst_transform, dst_crs="EPSG:4326", dst_nodata=np.nan,
        resampling=Resampling.max
    )
    reproject(
        source=rasterio.band(src, 1), destination=elev_min,
        src_transform=src.transform, src_crs=src.crs, src_nodata=src.nodata,
        dst_transform=dst_transform, dst_crs="EPSG:4326", dst_nodata=np.nan,
        resampling=Resampling.min
    )

# Compute metric cell spacings (m) for gradient & slope
lats_1d = LAT0_SUB - np.arange(NY, dtype=np.float32) * DJ
dy_m = DJ * 111132.0
dx_m = DI * 111320.0 * np.cos(np.deg2rad(lats_1d))[:, None]

# Fill tiny nodata borders for gradient ops while keeping valid mask
valid = np.isfinite(elev_mean)
e_fill = np.where(valid, elev_mean, 0.0)
# dz/dx (eastward), dz/dy (northward! row increases southward so negate gradient axis 0)
dz_dy = -np.gradient(e_fill, axis=0) / dy_m
dz_dx = np.gradient(e_fill, axis=1) / dx_m
slope_deg = np.rad2deg(np.arctan(np.sqrt(dz_dx**2 + dz_dy**2))).astype(np.float32)
slope_deg[~valid] = np.nan

# Local relief within 0.5km pixel from 90m DEM (captures steep bluffs/escarpments/canyons!)
local_relief = (elev_max - elev_min).astype(np.float32)
local_relief[~valid] = np.nan

# Terrain Ruggedness Index (TRI): RMS diff with 3x3 neighbors (~1.5km window)
k_mean = ndimage.uniform_filter(e_fill, size=5, mode="nearest")
k_sq = ndimage.uniform_filter(e_fill**2, size=5, mode="nearest")
tri_2km = np.sqrt(np.maximum(k_sq - k_mean**2, 0.0)).astype(np.float32)
tri_2km[~valid] = np.nan

# Topographic Position Index (TPI) at ~10km (21 px) and ~25km (51 px) — valley (<0) vs ridge/plateau (>0)
mean_10km = ndimage.uniform_filter(e_fill, size=21, mode="nearest")
mean_25km = ndimage.uniform_filter(e_fill, size=51, mode="nearest")
tpi_10km = (e_fill - mean_10km).astype(np.float32); tpi_10km[~valid] = np.nan
tpi_25km = (e_fill - mean_25km).astype(np.float32); tpi_25km[~valid] = np.nan

# Smooth elevation gradient over ~5km (11 px) for robust valley/escarpment alignment with storm motion
e_smooth = ndimage.gaussian_filter(e_fill, sigma=5.0, mode="nearest")
grad_y_5km = (-np.gradient(e_smooth, axis=0) / dy_m).astype(np.float32)
grad_x_5km = (np.gradient(e_smooth, axis=1) / dx_m).astype(np.float32)
grad_y_5km[~valid] = np.nan; grad_x_5km[~valid] = np.nan

np.savez_compressed(
    CACHE / "terrain_mrms_grid.npz",
    elev=elev_mean, slope_deg=slope_deg, local_relief=local_relief,
    tri_2km=tri_2km, tpi_10km=tpi_10km, tpi_25km=tpi_25km,
    grad_x_5km=grad_x_5km, grad_y_5km=grad_y_5km,
    lat0=LAT0_SUB, lon0=LON0_SUB, di=DI, dj=DJ, r0=R0, r1=R1, c0=C0, c1=C1,
)
print(f"Saved terrain_mrms_grid.npz in {time.time()-t0:.1f}s | valid={valid.mean()*100:.1f}%, elev=[{np.nanmin(elev_mean):.0f},{np.nanmax(elev_mean):.0f}] m, slope p95={np.nanpercentile(slope_deg,95):.2f} deg", flush=True)

# 2. Quick benchmark of refined mesocyclone candidate detector (raw core area filter + peak-first merge)
idx_tr = np.load("/workspace/tornado-research/phase4/cache/mrms_rot_index.npz", allow_pickle=True)
hours = pd.date_range("2015-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz="UTC")
hmap = {}
for i, h in enumerate(idx_tr["hour_idx"]):
    ts = hours[int(h)]
    if ts.year == 2023 and idx_tr["ll30_t"][i]:
        hmap[ts] = idx_tr["ll30_t"][i]

keys = sorted(hmap.keys())
rng = np.random.default_rng(7)
samp = [keys[i] for i in rng.choice(len(keys), 40, replace=False)]

spc = pd.read_csv("/workspace/tornado-research/1950-2025_actual_tornadoes.csv", low_memory=False)
spc = spc[spc["yr"] == 2023].copy()
spc["ts_utc"] = (pd.to_datetime(spc["date"] + " " + spc["time"], errors="coerce") + pd.Timedelta(hours=6)).dt.tz_localize("UTC")
dom_5070 = gpd.read_file("/workspace/tornado-research/phase1/data/grid_cells.geojson").to_crs("EPSG:5070").geometry.union_all()
spcg = gpd.GeoDataFrame(spc, geometry=gpd.points_from_xy(spc["slon"], spc["slat"]), crs="EPSG:4326").to_crs("EPSG:5070")
spcg = spcg[spcg.geometry.within(dom_5070)].copy()

def detect_objects(arr, seed_th=6.0, core_th=5.0, min_core_px=4, peak_th=7.0, merge_km=12.0):
    # arr is already >= 3.0 zeroed
    # Dilate seed_th slightly (2 px ~ 1 km) to join fractured track segments
    m = ndimage.binary_dilation(arr >= seed_th, iterations=2)
    lbl, n = ndimage.label(m)
    if n == 0:
        return []
    # For each component, compute peak & core pixel count (where arr >= core_th)
    objs = []
    slices = ndimage.find_objects(lbl)
    for cid, sl in enumerate(slices, start=1):
        if sl is None: continue
        sub_lbl = lbl[sl] == cid
        sub_arr = arr[sl]
        vals = sub_arr[sub_lbl]
        mx = float(vals.max())
        if mx < peak_th: continue
        ncore = int((vals >= core_th).sum())
        if ncore < min_core_px: continue
        # Weighted peak location (use pixels >= 0.7 * max for leading/core position)
        rs, cs = np.where(sub_lbl & (sub_arr >= max(core_th, 0.7 * mx)))
        w = sub_arr[rs, cs]
        rr = sl[0].start + float(np.average(rs, weights=w))
        cc = sl[1].start + float(np.average(cs, weights=w))
        lat = LAT0_SUB - rr * DJ
        lon = LON0_SUB + cc * DI
        objs.append((mx, lat, lon, ncore))
    # Greedy peak-first NMS within merge_km
    objs.sort(reverse=True, key=lambda x: x[0])
    kept = []
    cos_lat = 0.838 # cos(33 deg)
    for mx, lat, lon, ncore in objs:
        too_close = False
        for _, klat, klon, _ in kept:
            dlat = (lat - klat) * 111.1
            dlon = (lon - klon) * 111.3 * cos_lat
            if dlat*dlat + dlon*dlon <= merge_km*merge_km:
                too_close = True; break
        if not too_close:
            kept.append((mx, lat, lon, ncore))
    return kept

print("\n=== REFINED OBJECT DETECTOR TEST (40 random 2023 frames) ===")
for cfg in [
    dict(seed_th=5.0, core_th=5.0, min_core_px=6, peak_th=7.0, merge_km=12.0),
    dict(seed_th=6.0, core_th=5.0, min_core_px=5, peak_th=7.0, merge_km=12.0),
    dict(seed_th=6.0, core_th=6.0, min_core_px=4, peak_th=8.0, merge_km=12.0),
]:
    counts = []
    t1 = time.time()
    for k in samp:
        a = np.where(np.load(hmap[k])["crop"][R0:R1, C0:C1] >= 3.0, np.load(hmap[k])["crop"][R0:R1, C0:C1], 0.0)
        counts.append(len(detect_objects(a, **cfg)))
    print(f"  {cfg}: mean={np.mean(counts):.1f}, med={np.median(counts):.1f}, p90={np.percentile(counts,90):.1f}, max={max(counts)} ({time.time()-t1:.1f}s)")
