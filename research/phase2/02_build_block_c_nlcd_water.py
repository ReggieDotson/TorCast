"""Phase 2 Block C: High-Resolution USGS NLCD Urban/Impervious (Roofs/Roads/Subdivisions),
Agriculture & Large Water Bodies (240 m resolution, EPSG:5070).

Verified source: USGS MRLC GeoServer WCS (mrlc_download):
- NLCD_2021_Impervious_L48 (0-100% impervious surfaces, roofs/roads/parking)
- NLCD_2011_Impervious_L48 (2011 baseline for 10-yr growth delta)
- NLCD_2001_Impervious_L48 (2001 baseline for 20-yr growth delta)
- NLCD_2021_Land_Cover_L48 (class 11=open water, 21-24=developed, 31=barren, 41-43=forest, 81=pasture, 82=cropland, 90/95=wetlands)
"""
import os
import json, time
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
from scipy import ndimage, stats

P1_DATA = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1/data"
P2 = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase2"
NLCD_DIR = P2 / "data" / "nlcd"
SPC_CSV = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "1950-2025_actual_tornadoes.csv"

def main():
    t0 = time.time()
    print("=== PHASE 2 BLOCK C: NLCD 240m URBAN/ROOFS/ROADS, AG & LARGE WATER ===", flush=True)
    grid_gdf = gpd.read_file(P1_DATA / "grid_cells.geojson").to_crs("EPSG:5070")
    n_cells = len(grid_gdf)
    assert n_cells == 263

    with rasterio.open(NLCD_DIR / "nlcd_2021_imp.tif") as src:
        imp21 = src.read(1)
        transform = src.transform
        crs = src.crs
        res_x, res_y = abs(transform.a), abs(transform.e)
    with rasterio.open(NLCD_DIR / "nlcd_2011_imp.tif") as src:
        imp11 = src.read(1)
    with rasterio.open(NLCD_DIR / "nlcd_2001_imp.tif") as src:
        imp01 = src.read(1)
    with rasterio.open(NLCD_DIR / "nlcd_2021_lc.tif") as src:
        lc21 = src.read(1)

    H, W = imp21.shape
    px_area_km2 = (res_x * res_y) / 1e6
    print(f"  Raster: {H} x {W}, pixel={res_x:.1f}m x {res_y:.1f}m ({px_area_km2:.4f} km2/px), CRS={crs}", flush=True)

    # Identify large connected water bodies (>= 5 km2) from NLCD 2021 Open Water (class 11)
    is_water = (lc21 == 11)
    lbl, n_comp = ndimage.label(is_water, structure=np.ones((3, 3)))
    comp_sizes = np.bincount(lbl.ravel())
    min_px_5km2 = int(np.ceil(5.0 / px_area_km2))
    large_water_mask = (comp_sizes >= min_px_5km2)
    large_water_mask[0] = False
    is_large_water = large_water_mask[lbl]
    print(f"  Water components: {n_comp} total, {int(large_water_mask.sum())} >= 5 km2 (min_px={min_px_5km2})", flush=True)

    # Distance transform (in km) from every pixel to nearest large water body (>= 5 km2)
    dist_large_water_km_grid = ndimage.distance_transform_edt(~is_large_water, sampling=(res_y, res_x)) / 1000.0
    # Water-land edge mask (any water pixel touching a non-water pixel, 4-neighbor)
    water_edge = is_water & ~ndimage.binary_erosion(is_water)

    # Rasterize the 263 40 km cells onto the exact same grid (value = 1..263, 0 = outside)
    shapes = [(geom, i + 1) for i, geom in enumerate(grid_gdf.geometry)]
    cell_mask = rasterize(shapes, out_shape=(H, W), transform=transform, fill=0, dtype=np.int32)

    # Valid pixel masks (NLCD impervious nodata = 127; LC nodata = 0)
    imp_valid = (imp21 <= 100) & (imp11 <= 100) & (imp01 <= 100)
    lc_valid = (lc21 > 0)

    # Coordinate grids (in km, EPSG:5070) for upstream sector fetch
    xs = (transform.c + (np.arange(W) + 0.5) * transform.a) / 1000.0
    ys = (transform.f + (np.arange(H) + 0.5) * transform.e) / 1000.0

    # Pre-downsample water & impervious to ~2.4 km (10x block) for super fast 120 km upstream fetch stats
    ds = 10
    H2, W2 = H // ds, W // ds
    w_ds = is_water[:H2*ds, :W2*ds].reshape(H2, ds, W2, ds).mean(axis=(1, 3))
    imp_clean = np.where(imp21 <= 100, imp21, np.nan).astype(np.float32)
    imp_ds = np.nanmean(imp_clean[:H2*ds, :W2*ds].reshape(H2, ds, W2, ds), axis=(1, 3))
    xs_ds = xs[:W2*ds].reshape(W2, ds).mean(axis=1)
    ys_ds = ys[:H2*ds].reshape(H2, ds).mean(axis=1)

    rows = []
    for ci in range(n_cells):
        cm = (cell_mask == (ci + 1))
        m_imp = cm & imp_valid
        m_lc = cm & lc_valid
        assert m_imp.sum() > 100 and m_lc.sum() > 100, f"Low pixel count in cell {ci}"

        v21 = imp21[m_imp].astype(np.float64)
        v11 = imp11[m_imp].astype(np.float64)
        v01 = imp01[m_imp].astype(np.float64)
        d11_21 = v21 - v11
        d01_21 = v21 - v01

        lv = lc21[m_lc]
        n_lc = float(len(lv))
        dev_open_low = float(np.isin(lv, [21, 22]).sum()) / n_lc
        dev_med_high = float(np.isin(lv, [23, 24]).sum()) / n_lc
        dev_all = dev_open_low + dev_med_high
        barren = float((lv == 31).sum()) / n_lc
        forest = float(np.isin(lv, [41, 42, 43]).sum()) / n_lc
        pasture = float((lv == 81).sum()) / n_lc
        cropland = float((lv == 82).sum()) / n_lc
        wetland = float(np.isin(lv, [90, 95]).sum()) / n_lc
        water_nlcd = float((lv == 11).sum()) / n_lc
        large_w_frac = float(is_large_water[m_lc].sum()) / n_lc
        edge_dens = float(water_edge[m_lc].sum()) / (n_lc * px_area_km2)  # edge px per km2

        # Cell center distance to nearest large water body (>=5 km2)
        cx = float(grid_gdf.geometry.centroid.iloc[ci].x) / 1000.0
        cy = float(grid_gdf.geometry.centroid.iloc[ci].y) / 1000.0
        ix = int(np.clip(np.argmin(np.abs(xs - cx)), 0, W - 1))
        iy = int(np.clip(np.argmin(np.abs(ys - cy)), 0, H - 1))
        dist_lw = float(dist_large_water_km_grid[iy, ix])

        # Upstream S/SW/W 120 km fetch (40..160 km away, S/SW/W sector: dx in [-160, 40], dy in [-160, 20])
        dx = xs_ds[None, :] - cx
        dy = ys_ds[:, None] - cy
        d_km = np.hypot(dx, dy)
        up_m = (d_km >= 30.0) & (d_km <= 160.0) & (dx <= 40.0) & (dy <= 20.0)
        up_water = float(np.nanmean(w_ds[up_m])) if up_m.any() else 0.0
        up_imp = float(np.nanmean(imp_ds[up_m])) if up_m.any() else 0.0

        rows.append({
            "cell_id": str(grid_gdf.iloc[ci]["cell_id"]),
            "c_imp21_mean": float(v21.mean()),
            "c_imp21_p90": float(np.percentile(v21, 90)),
            "c_imp21_p99": float(np.percentile(v21, 99)),
            "c_imp21_gt20_frac": float((v21 >= 20).mean()),
            "c_imp21_gt50_frac": float((v21 >= 50).mean()),
            "c_imp_growth_11_21": float(d11_21.mean()),
            "c_imp_growth_01_21": float(d01_21.mean()),
            "c_imp_growth_01_21_p90": float(np.percentile(d01_21, 90)),
            "c_dev_open_low_frac": dev_open_low,
            "c_dev_med_high_frac": dev_med_high,
            "c_non_green_frac": dev_all + barren,
            "c_forest_green_frac": forest,
            "c_pasture_hay_frac": pasture,
            "c_cropland_frac": cropland,
            "c_ag_total_frac": pasture + cropland,
            "c_wetland_frac": wetland,
            "c_water_nlcd_frac": water_nlcd,
            "c_large_water_frac": large_w_frac,
            "c_dist_large_water_km": dist_lw,
            "c_log_dist_large_water": float(np.log1p(dist_lw)),
            "c_water_edge_density": edge_dens,
            "c_upstream_water_SW120": up_water,
            "c_upstream_imp_SW120": up_imp,
        })

    df = pd.DataFrame(rows)
    # Add 3x3 urban-rural contrast (cell impervious minus 3x3 neighbors mean)
    rc_map = {(int(r), int(c)): i for i, (r, c) in enumerate(zip(grid_gdf["row_idx"], grid_gdf["col_idx"]))}
    contrasts = []
    ng_contrasts = []
    for i, (r, c) in enumerate(zip(grid_gdf["row_idx"], grid_gdf["col_idx"])):
        nb = [rc_map[(int(r)+dr, int(c)+dc)] for dr in (-1,0,1) for dc in (-1,0,1) if (int(r)+dr, int(c)+dc) in rc_map and not (dr==0 and dc==0)]
        contrasts.append(float(df.loc[i, "c_imp21_mean"] - df.loc[nb, "c_imp21_mean"].mean()))
        ng_contrasts.append(float(df.loc[i, "c_non_green_frac"] - df.loc[nb, "c_non_green_frac"].mean()))
    df["c_urban_rural_imp_contrast"] = contrasts
    df["c_urban_rural_ng_contrast"] = ng_contrasts

    out_pq = P2 / "cache" / "block_c_nlcd_water.parquet"
    df.to_parquet(out_pq, index=False)
    print(f"Saved {out_pq}: shape={df.shape} in {time.time()-t0:.1f}s", flush=True)

    # Spatial correlation check vs SPC tornado counts (1990-2023 modern era & 2001-2023 post-NLCD-2001!)
    spc = pd.read_csv(SPC_CSV, low_memory=False)
    spc = spc[(spc["yr"] >= 2001) & (spc["yr"] <= 2023)].copy()  # 2024-2025 locked!
    spc = spc.reset_index(drop=True)
    spc["ev_uid"] = np.arange(len(spc))
    spc = spc[(spc["slat"] >= 29.5) & (spc["slat"] <= 37.5) & (spc["slon"] >= -92.5) & (spc["slon"] <= -81.0)]
    pts = gpd.GeoDataFrame(spc[["ev_uid", "mag"]], geometry=gpd.points_from_xy(spc["slon"], spc["slat"]), crs="EPSG:4326").to_crs("EPSG:5070")
    j = gpd.sjoin(pts, grid_gdf[["cell_id", "geometry"]], how="inner", predicate="within").drop_duplicates("ev_uid")
    cnt_all = j.groupby("cell_id").size().reindex(df["cell_id"]).fillna(0).to_numpy()
    cnt_ef2 = j[j["mag"] >= 2].groupby("cell_id").size().reindex(df["cell_id"]).fillna(0).to_numpy()

    lat = grid_gdf["center_lat"].to_numpy()
    lon = grid_gdf["center_lon"].to_numpy()
    Z = np.column_stack([np.ones(n_cells), lat, lon])
    def partial_r(x, y):
        rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
        ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
        return stats.pearsonr(rx, ry)

    feat_cols = [c for c in df.columns if c != "cell_id"]
    corr_out = []
    for col in feat_cols:
        x = df[col].to_numpy()
        r_raw, p_raw = stats.spearmanr(x, cnt_all)
        r_part, p_part = partial_r(x, np.log1p(cnt_all))
        r_ef2, p_ef2 = stats.spearmanr(x, cnt_ef2)
        corr_out.append({
            "feature": col,
            "mean": round(float(x.mean()), 4), "max": round(float(x.max()), 4),
            "spearman_r_all": round(float(r_raw), 3), "spearman_p_all": float(p_raw),
            "partial_r_latlon_logcnt": round(float(r_part), 3), "partial_p_latlon": float(p_part),
            "spearman_r_ef2": round(float(r_ef2), 3), "spearman_p_ef2": float(p_ef2),
        })
    corr_out.sort(key=lambda d: abs(d["partial_r_latlon_logcnt"]), reverse=True)
    summary = {
        "source": "USGS MRLC NLCD 2001/2011/2021 Impervious & 2021 Land Cover (240m EPSG:5070)",
        "tornado_window": "2001-2023 (2024-2025 locked)",
        "n_tornadoes_2001_2023": int(cnt_all.sum()),
        "n_ef2plus_2001_2023": int(cnt_ef2.sum()),
        "correlations": corr_out,
    }
    (P2 / "metrics" / "block_c_spatial_corr.json").write_text(json.dumps(summary, indent=2))
    print("\n=== TOP SPATIAL CORRELATIONS (2001-2023, controlling lat/lon!) ===")
    for d in corr_out[:12]:
        print(f"  {d['feature']:28s}: rho={d['spearman_r_all']:+.3f} (p={d['spearman_p_all']:.3g}) | partial_r={d['partial_r_latlon_logcnt']:+.3f} (p={d['partial_p_latlon']:.3g}) | ef2_rho={d['spearman_r_ef2']:+.3f}")

if __name__ == "__main__":
    main()
