"""Build 40km x 40km MS/AL/TN equal-area grid (EPSG:5070) and compute static terrain & water features."""
from __future__ import annotations

import math
import os
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
from rasterio.mask import mask as rio_mask
from rasterio.merge import merge as rio_merge
from shapely.geometry import box
from shapely.ops import unary_union

BASE = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1"
DATA_DIR = BASE / "data"
TERRAIN_DIR = BASE / "terrain"
DEM_DIR = TERRAIN_DIR / "cop_dem_90m"
NE_DIR = TERRAIN_DIR / "natural_earth"
for d in (DATA_DIR, TERRAIN_DIR, DEM_DIR, NE_DIR):
    d.mkdir(parents=True, exist_ok=True)

TARGET_FIPS = {"28": "MS", "01": "AL", "47": "TN"}
CONTEXT_FIPS = {"28", "01", "47", "22", "05", "29", "17", "21", "51", "37", "13", "12"}
CELL_SIZE_M = 40_000.0
MIN_OVERLAP_FRAC = 0.05  # avoid 0.1% boundary sliver cells while keeping coastal/border cities


def download_file(url: str, dest: Path, allow_404: bool = False) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    try:
        r = requests.get(url, timeout=60, stream=True)
        if allow_404 and r.status_code == 404:
            return False
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 16):
                if chunk:
                    f.write(chunk)
        tmp.replace(dest)
        return True
    except Exception as e:
        if allow_404:
            return False
        raise RuntimeError(f"Failed downloading {url}: {e}") from e


def unzip_if_needed(zip_path: Path, out_dir: Path) -> Path:
    stem_dir = out_dir / zip_path.stem
    if stem_dir.exists() and any(stem_dir.glob("*.shp")):
        return next(stem_dir.glob("*.shp"))
    stem_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(stem_dir)
    return next(stem_dir.glob("*.shp"))


def cop_tile_name(lat_sw: int, lon_sw: int) -> str:
    ns = "N" if lat_sw >= 0 else "S"
    ew = "E" if lon_sw >= 0 else "W"
    return f"Copernicus_DSM_COG_30_{ns}{abs(lat_sw):02d}_00_{ew}{abs(lon_sw):03d}_00_DEM"


def build_grid() -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    states_shp = unzip_if_needed(TERRAIN_DIR / "cb_2023_us_state_500k.zip", TERRAIN_DIR)
    states = gpd.read_file(states_shp)
    states_ctx = states[states["STATEFP"].isin(CONTEXT_FIPS)].copy().to_crs("EPSG:5070")
    states_ctx.to_file(DATA_DIR / "context_states_5070.geojson", driver="GeoJSON")
    states_target = states[states["STATEFP"].isin(TARGET_FIPS)].copy().to_crs("EPSG:5070")
    states_target["abbr"] = states_target["STATEFP"].map(TARGET_FIPS)
    states_target.to_file(DATA_DIR / "target_states_5070.geojson", driver="GeoJSON")

    union_geom = unary_union(states_target.geometry)
    minx, miny, maxx, maxy = union_geom.bounds
    # Snap outward to clean 40 km grid multiples
    x0 = math.floor(minx / CELL_SIZE_M) * CELL_SIZE_M
    y0 = math.floor(miny / CELL_SIZE_M) * CELL_SIZE_M
    x1 = math.ceil(maxx / CELL_SIZE_M) * CELL_SIZE_M
    y1 = math.ceil(maxy / CELL_SIZE_M) * CELL_SIZE_M

    rows = []
    idx = 0
    nx = int(round((x1 - x0) / CELL_SIZE_M))
    ny = int(round((y1 - y0) / CELL_SIZE_M))
    for iy in range(ny):
        cy0 = y0 + iy * CELL_SIZE_M
        cy1 = cy0 + CELL_SIZE_M
        for ix in range(nx):
            cx0 = x0 + ix * CELL_SIZE_M
            cx1 = cx0 + CELL_SIZE_M
            poly = box(cx0, cy0, cx1, cy1)
            if not poly.intersects(union_geom):
                continue
            inter_area = poly.intersection(union_geom).area
            frac = inter_area / (CELL_SIZE_M * CELL_SIZE_M)
            if frac < MIN_OVERLAP_FRAC:
                continue
            # Determine primary state by largest overlap area
            best_st, best_a = None, -1.0
            for _, srow in states_target.iterrows():
                a = poly.intersection(srow.geometry).area
                if a > best_a:
                    best_a = a
                    best_st = srow["abbr"]
            rows.append({
                "cell_id": f"G_{iy:02d}_{ix:02d}",
                "row_idx": iy,
                "col_idx": ix,
                "x_center_m": 0.5 * (cx0 + cx1),
                "y_center_m": 0.5 * (cy0 + cy1),
                "state_primary": best_st,
                "ms_al_tn_frac": round(float(frac), 4),
                "geometry": poly,
            })
            idx += 1

    grid = gpd.GeoDataFrame(rows, crs="EPSG:5070")
    # Save exact cell center lon/lat in EPSG:4326
    centers_4326 = gpd.GeoSeries(
        gpd.points_from_xy(grid["x_center_m"], grid["y_center_m"]), crs="EPSG:5070"
    ).to_crs("EPSG:4326")
    grid["center_lon"] = centers_4326.x.values
    grid["center_lat"] = centers_4326.y.values
    # Bounding box check count of intersects vs >=5%
    print(f"Grid origin (EPSG:5070): x=[{x0:.0f}, {x1:.0f}] ({nx} cols), y=[{y0:.0f}, {y1:.0f}] ({ny} rows)")
    print(f"Retained cells (overlap >= {MIN_OVERLAP_FRAC:.0%}): {len(grid)}")
    print("Cells by primary state:", grid["state_primary"].value_counts().to_dict())
    return grid, states_target


def fetch_natural_earth() -> dict[str, Path]:
    urls = {
        "rivers_global": "https://naciscdn.org/naturalearth/10m/physical/ne_10m_rivers_lake_centerlines.zip",
        "rivers_na": "https://naciscdn.org/naturalearth/10m/physical/ne_10m_rivers_north_america.zip",
        "lakes_global": "https://naciscdn.org/naturalearth/10m/physical/ne_10m_lakes.zip",
        "lakes_na": "https://naciscdn.org/naturalearth/10m/physical/ne_10m_lakes_north_america.zip",
        "coastline": "https://naciscdn.org/naturalearth/10m/physical/ne_10m_coastline.zip",
        "ocean": "https://naciscdn.org/naturalearth/10m/physical/ne_10m_ocean.zip",
    }
    out = {}
    for k, url in urls.items():
        zp = NE_DIR / Path(url).name
        download_file(url, zp)
        out[k] = unzip_if_needed(zp, NE_DIR)
    print("Natural Earth 10m hydro/coast files ready.")
    return out


def fetch_dem_tiles(grid_4326: gpd.GeoDataFrame) -> list[Path]:
    minx, miny, maxx, maxy = grid_4326.total_bounds
    lon_min = int(math.floor(minx - 0.1))
    lon_max = int(math.floor(maxx + 0.1))
    lat_min = int(math.floor(miny - 0.1))
    lat_max = int(math.floor(maxy + 0.1))

    jobs = []
    for lat in range(lat_min, lat_max + 1):
        for lon in range(lon_min, lon_max + 1):
            tname = cop_tile_name(lat, lon)
            url = f"https://copernicus-dem-90m.s3.amazonaws.com/{tname}/{tname}.tif"
            dest = DEM_DIR / f"{tname}.tif"
            jobs.append((url, dest))

    def _get(job):
        url, dest = job
        ok = download_file(url, dest, allow_404=True)
        return dest if ok else None

    tiles = []
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(_get, j) for j in jobs]
        for fut in as_completed(futs):
            res = fut.result()
            if res is not None:
                tiles.append(res)
    tiles.sort()
    total_mb = sum(p.stat().st_size for p in tiles) / (1024 * 1024)
    print(f"Copernicus DEM 90m tiles: {len(tiles)}/{len(jobs)} present ({total_mb:.1f} MB total)")
    return tiles


def compute_dem_features(grid: gpd.GeoDataFrame, tile_paths: list[Path]) -> pd.DataFrame:
    # Build merged mosaic in memory (or write virtual? With ~55 tiles, mosaic at native 90m is ~4000x8000 float32 ~128 MB)
    # Better: use gdalbuildvrt? We don't assume gdal CLI; write a merged mosaic tif once so rasterio.mask is instant.
    mosaic_path = TERRAIN_DIR / "cop_dem_90m_ms_al_tn_mosaic.tif"
    if not mosaic_path.exists():
        srcs = [rasterio.open(p) for p in tile_paths]
        mosaic, out_trans = rio_merge(srcs, nodata=-9999.0)
        meta = srcs[0].meta.copy()
        meta.update({
            "driver": "GTiff",
            "height": mosaic.shape[1],
            "width": mosaic.shape[2],
            "transform": out_trans,
            "nodata": -9999.0,
            "compress": "deflate",
            "dtype": "float32",
        })
        with rasterio.open(mosaic_path, "w", **meta) as dst:
            dst.write(mosaic.astype("float32"))
        for s in srcs:
            s.close()
        print(f"Wrote mosaic {mosaic_path} ({mosaic_path.stat().st_size/1e6:.1f} MB, shape={mosaic.shape})")

    grid_4326 = grid.to_crs("EPSG:4326")
    feats = []
    with rasterio.open(mosaic_path) as src:
        res_lon = abs(src.transform.a)  # degrees
        res_lat = abs(src.transform.e)  # degrees
        for (_, row), (_, row_ll) in zip(grid.iterrows(), grid_4326.iterrows()):
            arr, _ = rio_mask(src, [row_ll.geometry], crop=True, nodata=-9999.0, filled=True)
            z = arr[0].astype("float64")
            valid = z != -9999.0
            vals = z[valid]
            if vals.size == 0:
                feats.append({
                    "cell_id": row["cell_id"],
                    "elev_mean_m": np.nan, "elev_std_m": np.nan,
                    "elev_min_m": np.nan, "elev_max_m": np.nan,
                    "elev_relief_m": np.nan, "slope_mean_deg": np.nan,
                    "slope_p90_deg": np.nan, "elev_p90_minus_p10_m": np.nan,
                })
                continue
            # Metric pixel spacing at cell latitude
            lat_rad = math.radians(row["center_lat"])
            dy_m = res_lat * 111_320.0
            dx_m = res_lon * 111_320.0 * math.cos(lat_rad)
            # Compute slope only where both neighbors are valid
            z_nan = np.where(valid, z, np.nan)
            dz_dy, dz_dx = np.gradient(z_nan, dy_m, dx_m)
            slope_deg = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy)))
            s_valid = slope_deg[np.isfinite(slope_deg)]

            feats.append({
                "cell_id": row["cell_id"],
                "elev_mean_m": float(np.mean(vals)),
                "elev_std_m": float(np.std(vals)),
                "elev_min_m": float(np.min(vals)),
                "elev_max_m": float(np.max(vals)),
                "elev_relief_m": float(np.max(vals) - np.min(vals)),
                "elev_p90_minus_p10_m": float(np.percentile(vals, 90) - np.percentile(vals, 10)),
                "slope_mean_deg": float(np.mean(s_valid)) if s_valid.size else 0.0,
                "slope_p90_deg": float(np.percentile(s_valid, 90)) if s_valid.size else 0.0,
            })
    return pd.DataFrame(feats)


def compute_water_features(grid: gpd.GeoDataFrame, ne_shps: dict[str, Path]) -> pd.DataFrame:
    # Clip NE layers generously in 4326 before reprojecting to EPSG:5070
    minx, miny, maxx, maxy = grid.to_crs("EPSG:4326").total_bounds
    clip_bbox = (minx - 3.0, miny - 3.0, maxx + 3.0, maxy + 3.0)

    clip_poly_4326 = box(*clip_bbox)
    def _load(key):
        g = gpd.read_file(ne_shps[key], bbox=clip_bbox)
        if not len(g):
            return gpd.GeoDataFrame(geometry=[], crs="EPSG:5070")
        g["geometry"] = g.geometry.make_valid()
        g = gpd.clip(g, clip_poly_4326)
        g = g[g.geometry.notna() & ~g.geometry.is_empty].to_crs("EPSG:5070")
        g["geometry"] = g.geometry.make_valid()
        return g

    rivers = pd.concat([_load("rivers_global")[["geometry"]], _load("rivers_na")[["geometry"]]], ignore_index=True)
    rivers = gpd.GeoDataFrame(rivers, crs="EPSG:5070")
    rivers = rivers[rivers.geometry.notna() & ~rivers.geometry.is_empty]
    rivers_union = unary_union(rivers.geometry)

    lakes = pd.concat([_load("lakes_global")[["geometry"]], _load("lakes_na")[["geometry"]]], ignore_index=True)
    lakes = gpd.GeoDataFrame(lakes, crs="EPSG:5070")
    lakes = lakes[lakes.geometry.notna() & ~lakes.geometry.is_empty]
    lakes_union = unary_union(lakes.geometry) if len(lakes) else None

    ocean = _load("ocean")
    ocean_union = unary_union(ocean.geometry) if len(ocean) else None

    coast = _load("coastline")
    coast_union = unary_union(coast.geometry) if len(coast) else None

    centroids = gpd.GeoSeries(gpd.points_from_xy(grid["x_center_m"], grid["y_center_m"]), crs="EPSG:5070")
    cell_area = CELL_SIZE_M * CELL_SIZE_M

    out = []
    for idx, row in grid.iterrows():
        c = centroids.iloc[idx]
        poly = row.geometry
        d_river = float(c.distance(rivers_union) / 1000.0) if rivers_union and not rivers_union.is_empty else np.nan
        d_lake = float(c.distance(lakes_union) / 1000.0) if lakes_union and not lakes_union.is_empty else np.nan
        d_coast = float(c.distance(coast_union) / 1000.0) if coast_union and not coast_union.is_empty else np.nan
        d_any = float(np.nanmin([d_river, d_lake]))

        # Water area fraction inside cell (lakes + ocean)
        w_area = 0.0
        if lakes_union and poly.intersects(lakes_union):
            w_area += poly.intersection(lakes_union).area
        if ocean_union and poly.intersects(ocean_union):
            w_area += poly.intersection(ocean_union).area
        water_frac = min(1.0, float(w_area / cell_area))

        riv_len_km = 0.0
        if rivers_union and poly.intersects(rivers_union):
            riv_len_km = float(poly.intersection(rivers_union).length / 1000.0)

        out.append({
            "cell_id": row["cell_id"],
            "dist_river_km": round(d_river, 3),
            "dist_lake_km": round(d_lake, 3),
            "dist_water_km": round(d_any, 3),
            "dist_coast_km": round(d_coast, 3),
            "water_area_frac": round(water_frac, 5),
            "river_length_km": round(riv_len_km, 3),
        })
    print(f"Computed water features using {len(rivers)} river segs, {len(lakes)} lake polys, {len(coast)} coast segs.")
    return pd.DataFrame(out)


def main():
    grid, _ = build_grid()
    ne_shps = fetch_natural_earth()
    grid_4326 = grid.to_crs("EPSG:4326")
    tiles = fetch_dem_tiles(grid_4326)
    dem_df = compute_dem_features(grid, tiles)
    water_df = compute_water_features(grid, ne_shps)

    grid_full = grid.merge(dem_df, on="cell_id", how="left").merge(water_df, on="cell_id", how="left")
    # Also compute neighbor-cell local elevation anomaly (cell mean - 3x3 neighborhood mean) for plateau/valley context
    elev_map = {(r.row_idx, r.col_idx): r.elev_mean_m for r in grid_full.itertuples()}
    local_anom = []
    for r in grid_full.itertuples():
        nbrs = [elev_map[(r.row_idx + dr, r.col_idx + dc)]
                for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                if (r.row_idx + dr, r.col_idx + dc) in elev_map and not (dr == 0 and dc == 0)]
        local_anom.append(r.elev_mean_m - float(np.mean(nbrs)) if nbrs else 0.0)
    grid_full["elev_local_anom_m"] = local_anom

    # Save GeoJSON (EPSG:4326 for web/plotting friendliness) and Parquet (tabular without geometry + WKT)
    grid_full.to_crs("EPSG:4326").to_file(DATA_DIR / "grid_cells.geojson", driver="GeoJSON")
    grid_tab = pd.DataFrame(grid_full.drop(columns=["geometry"]))
    grid_tab.to_parquet(DATA_DIR / "grid_cells.parquet", index=False)

    print("Saved grid_cells.parquet and grid_cells.geojson")
    print(grid_tab[[
        "elev_mean_m", "elev_std_m", "elev_relief_m", "slope_mean_deg",
        "elev_local_anom_m", "dist_river_km", "dist_lake_km", "water_area_frac", "dist_coast_km"
    ]].describe().round(2).to_string())


if __name__ == "__main__":
    main()
