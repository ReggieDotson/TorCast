"""Stage 0: NLCD Urban/Water Spotter-Bias Audit (2001-2023 MS/AL/TN; 2024-2025 LOCKED!).
Computes partial correlations (controlling for lat, lon) of NLCD urban/impervious/non-green/growth/water
metrics with tornado counts split by:
  - Intensity: EF2+ vs EF0-EF1
  - Time of day: Daytime (12Z-00Z / ~6am-6pm CST) vs Nighttime (00Z-12Z)
  - Also tests EF2+ day vs EF2+ night vs EF0-1 day vs EF0-1 night
  - Also compares pre-dual-pol (2001-2011) vs post-dual-pol (2012-2023)
"""
import os
import json
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from scipy import stats

P1_DATA = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1/data"
CACHE2 = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase2/cache"
OUT_JSON = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase3/metrics/nlcd_bias_audit.json"
SPC_CSV = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "1950-2025_actual_tornadoes.csv"

def partial_corr_spearman_and_pearson(x, y, Z):
    # Residualize x and y on [1, Z] via OLS
    Xmat = np.column_stack([np.ones(len(x)), Z])
    ok = np.isfinite(x) & np.isfinite(y) & np.all(np.isfinite(Xmat), axis=1)
    x, y, Xmat = x[ok], y[ok], Xmat[ok]
    bx, *_ = np.linalg.lstsq(Xmat, x, rcond=None)
    by, *_ = np.linalg.lstsq(Xmat, y, rcond=None)
    rx = x - Xmat @ bx
    ry = y - Xmat @ by
    pr, pp = stats.pearsonr(rx, ry)
    sr, sp = stats.spearmanr(rx, ry)
    return {"pearson_r": round(float(pr), 4), "pearson_p": float(pp),
            "spearman_rho": round(float(sr), 4), "spearman_p": float(sp)}

def main():
    grid_gdf = gpd.read_file(P1_DATA / "grid_cells.geojson").to_crs("EPSG:5070")
    grid_df = grid_gdf.drop(columns=["geometry"]).copy()
    df_c = pd.read_parquet(CACHE2 / "block_c_nlcd_water.parquet")
    df_c = df_c.set_index("cell_id").reindex(grid_df["cell_id"].astype(str)).reset_index()

    # Load SPC 2001-2023 ONLY (2024-2025 STRICTLY LOCKED!)
    spc = pd.read_csv(SPC_CSV, low_memory=False)
    spc = spc[(spc["yr"] >= 2001) & (spc["yr"] <= 2023)].copy()
    spc = spc[(spc["slat"] >= 29.5) & (spc["slat"] <= 37.5) & (spc["slon"] >= -92.5) & (spc["slon"] <= -81.0)].copy()
    dt_str = spc["date"].astype(str) + " " + spc["time"].astype(str)
    dt_cst = pd.to_datetime(dt_str, errors="coerce")
    ok = dt_cst.notna().to_numpy()
    spc = spc.loc[ok].copy().reset_index(drop=True)
    ts_utc = (dt_cst.loc[ok].reset_index(drop=True) + pd.Timedelta(hours=6)).dt.tz_localize("UTC")
    spc["hr_utc"] = ts_utc.dt.hour
    # Daytime ~ 6 AM - 6 PM CST = 12:00-23:59 UTC; Nighttime ~ 6 PM - 6 AM CST = 00:00-11:59 UTC
    spc["is_day"] = (spc["hr_utc"] >= 12) & (spc["hr_utc"] < 24)
    spc["ev_uid"] = np.arange(len(spc))

    pts = gpd.GeoDataFrame(
        spc[["ev_uid", "yr", "mag", "is_day", "st"]],
        geometry=[Point(lon, lat) for lon, lat in zip(spc["slon"], spc["slat"])],
        crs="EPSG:4326",
    ).to_crs(grid_gdf.crs)
    joined = gpd.sjoin(pts, grid_gdf[["cell_id", "geometry"]], how="inner", predicate="within")
    joined = joined.drop_duplicates(subset=["ev_uid"]).reset_index(drop=True)
    cid_map = {c: i for i, c in enumerate(grid_df["cell_id"].astype(str))}
    joined["ci"] = joined["cell_id"].astype(str).map(cid_map).astype(int)

    n_cells = len(grid_df)
    def cnt(mask):
        return np.bincount(joined.loc[mask, "ci"].to_numpy(), minlength=n_cells).astype(np.float64)

    mag = joined["mag"].to_numpy()
    day = joined["is_day"].to_numpy()
    yr = joined["yr"].to_numpy()
    # Restrict to interior-ish cells with ms_al_tn_frac >= 0.5 for cleaner check too, AND full 263
    land_frac = grid_df["ms_al_tn_frac"].to_numpy()
    # Normalize counts by ms_al_tn_frac? Let's report both raw count (same as Phase 2) & log1p(count / frac)
    subsets = {
        "all_2001_2023": np.ones(len(joined), dtype=bool),
        "ef0_ef1": (mag >= 0) & (mag <= 1),
        "ef2_plus": mag >= 2,
        "daytime_12_24z": day,
        "nighttime_00_12z": ~day,
        "ef0_ef1_day": (mag >= 0) & (mag <= 1) & day,
        "ef0_ef1_night": (mag >= 0) & (mag <= 1) & (~day),
        "ef2_plus_day": (mag >= 2) & day,
        "ef2_plus_night": (mag >= 2) & (~day),
        "yr_2001_2011": yr <= 2011,
        "yr_2012_2023": yr >= 2012,
    }
    counts = {k: cnt(m) for k, m in subsets.items()}
    # Filter to cells with ms_al_tn_frac >= 0.5 for rate-normalized check
    full_m = land_frac >= 0.5
    Z_all = np.column_stack([grid_df["center_lat"].to_numpy(), grid_df["center_lon"].to_numpy()])

    c_cols = [c for c in df_c.columns if c != "cell_id" and df_c[c].std() > 0]
    # Pick representative features + all urban/water features
    key_cols = [c for c in c_cols if any(k in c for k in (
        "imp", "urban", "dev", "non_green", "forest", "green", "crop", "water", "lake", "growth", "chg", "built", "veg"
    ))]
    if not key_cols:
        key_cols = c_cols

    print("Key NLCD/Water columns:", len(key_cols), key_cols)
    out = {
        "years": "2001-2023 (2024-2025 LOCKED)",
        "n_tornadoes_in_cells": int(len(joined)),
        "subset_counts": {k: int(v.sum()) for k, v in counts.items()},
        "n_cells_all": int(n_cells),
        "n_cells_frac_ge_0.5": int(full_m.sum()),
        "controls": "lat, lon (OLS residualized)",
        "partial_corr_all_263_log1p": {},
        "partial_corr_interior_frac_ge_0.5_rate": {},
        "ef01_vs_ef2_diff_summary": [],
    }
    for col in key_cols:
        x = df_c[col].to_numpy(dtype=np.float64)
        out["partial_corr_all_263_log1p"][col] = {}
        out["partial_corr_interior_frac_ge_0.5_rate"][col] = {}
        for sk, cv in counts.items():
            out["partial_corr_all_263_log1p"][col][sk] = partial_corr_spearman_and_pearson(
                x, np.log1p(cv), Z_all
            )
            out["partial_corr_interior_frac_ge_0.5_rate"][col][sk] = partial_corr_spearman_and_pearson(
                x[full_m], np.log1p(cv[full_m] / np.maximum(land_frac[full_m], 0.5)), Z_all[full_m]
            )
        r_ef01 = out["partial_corr_all_263_log1p"][col]["ef0_ef1"]["pearson_r"]
        r_ef2 = out["partial_corr_all_263_log1p"][col]["ef2_plus"]["pearson_r"]
        r_day = out["partial_corr_all_263_log1p"][col]["daytime_12_24z"]["pearson_r"]
        r_ngt = out["partial_corr_all_263_log1p"][col]["nighttime_00_12z"]["pearson_r"]
        # Fisher z-test between EF0-1 and EF2+ (approximate, same cells)
        out["ef01_vs_ef2_diff_summary"].append({
            "feature": col,
            "r_all": out["partial_corr_all_263_log1p"][col]["all_2001_2023"]["pearson_r"],
            "r_ef01": r_ef01, "p_ef01": out["partial_corr_all_263_log1p"][col]["ef0_ef1"]["pearson_p"],
            "r_ef2": r_ef2,   "p_ef2": out["partial_corr_all_263_log1p"][col]["ef2_plus"]["pearson_p"],
            "r_day": r_day,   "r_night": r_ngt,
            "r_ef01_int": out["partial_corr_interior_frac_ge_0.5_rate"][col]["ef0_ef1"]["pearson_r"],
            "r_ef2_int": out["partial_corr_interior_frac_ge_0.5_rate"][col]["ef2_plus"]["pearson_r"],
            "ef2_to_ef01_ratio": round(r_ef2 / r_ef01, 3) if abs(r_ef01) > 0.05 else None,
        })

    # Also test ef2_share = ef2 / (ef01 + ef2) for cells with >= 5 tornadoes (direct reporting-bias test!)
    tot_all = counts["all_2001_2023"]
    ef2_sh_m = tot_all >= 5
    ef2_share = counts["ef2_plus"][ef2_sh_m] / tot_all[ef2_sh_m]
    out["ef2_share_vs_nlcd_cells_ge5"] = {}
    for col in key_cols:
        x = df_c[col].to_numpy(dtype=np.float64)[ef2_sh_m]
        out["ef2_share_vs_nlcd_cells_ge5"][col] = partial_corr_spearman_and_pearson(x, ef2_share, Z_all[ef2_sh_m])

    # Summary: print top rows
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"Saved {OUT_JSON} ({len(joined)} tornadoes, EF0-1={int(counts['ef0_ef1'].sum())}, EF2+={int(counts['ef2_plus'].sum())}, Day={int(counts['daytime_12_24z'].sum())}, Night={int(counts['nighttime_00_12z'].sum())})")
    for row in out["ef01_vs_ef2_diff_summary"]:
        sh = out["ef2_share_vs_nlcd_cells_ge5"][row["feature"]]
        print(f"  {row['feature']:28s} | all={row['r_all']:+.3f} | EF01={row['r_ef01']:+.3f} EF2+={row['r_ef2']:+.3f} | day={row['r_day']:+.3f} ngt={row['r_night']:+.3f} | int EF01={row['r_ef01_int']:+.3f} EF2+={row['r_ef2_int']:+.3f} | EF2share={sh['pearson_r']:+.3f} (p={sh['pearson_p']:.3f})")

if __name__ == "__main__":
    main()
