"""Build all deterministic 2024-2025 test feature matrices with STRICT ANTI-LEAKAGE.

Rules:
  - ALL SPC historical priors (Block B static EB, prior counts, lag30d, Block B_doy ±15d Gaussian DOY,
    season x day/night, nocturnal fraction) strictly use ev_yr < 2022 (1950-2021 ONLY — zero 2022-2025 labels!).
  - DOY weather anomalies (bdoy_anom_stp, bdoy_anom_srh1) strictly use 2015-2021 regional HRRR climatology.
  - NWS warning corridor features strictly use ts_issue <= t (fetched via f01_fetch_nws_test.py).
  - Exact feature formulas, column names, order, and units match Phase 1b, Phase 2, Phase 3, and Phase 4!
"""
import os
import importlib.util, json, sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from pyproj import Transformer
from scipy.spatial import cKDTree
from scipy.stats import rankdata

warnings.filterwarnings("ignore")

sys.path.insert(0, os.environ.get("TORCAST_WORKSPACE", ".") + "/phase1/scripts")
sys.path.insert(0, os.environ.get("TORCAST_WORKSPACE", ".") + "/phase3/scripts")
from feature_builder import SurfaceFeatureStore

spec_p1b = importlib.util.spec_from_file_location("p1b", os.environ.get("TORCAST_WORKSPACE", ".") + "/phase1b/scripts/06_train_and_validate_1b.py")
p1b = importlib.util.module_from_spec(spec_p1b); spec_p1b.loader.exec_module(p1b)

spec_p2 = importlib.util.spec_from_file_location("p2_04", os.environ.get("TORCAST_WORKSPACE", ".") + "/phase2/scripts/04_phase2_ablation_and_tuning.py")
p2_04 = importlib.util.module_from_spec(spec_p2); spec_p2.loader.exec_module(p2_04)

spec_f4 = importlib.util.spec_from_file_location("f4", os.environ.get("TORCAST_WORKSPACE", ".") + "/phase4/scripts/03_build_family_features.py")
f4_mod = None  # implemented inline below with exact same math to avoid top-level 7k loads

P1_DATA = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1/data"
P1B_CACHE = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1b/cache"
P2_CACHE = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase2/cache"
P3_CACHE = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase3/cache"
SPC_CSV = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "1950-2025_actual_tornadoes.csv"
TC = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "final_test_2024_2025/cache"
GLM_START = pd.Timestamp("2018-02-13 00:00:00", tz="UTC")
MRMS_START = pd.Timestamp("2020-10-14 00:00:00", tz="UTC")
T0_GLM = pd.Timestamp("2000-01-01", tz="UTC")

def circular_gauss_weights(sigma=15.0):
    d = np.arange(366, dtype=np.float64)
    diff = np.abs(d[:, None] - d[None, :])
    diff = np.minimum(diff, 365.0 - diff)
    return np.exp(-0.5 * (diff / sigma) ** 2)

def build_neighbors(grid_df):
    rc_map = {(int(r), int(c)): i for i, (r, c) in enumerate(zip(grid_df["row_idx"], grid_df["col_idx"]))}
    return [[rc_map[(int(r)+dr, int(c)+dc)] for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (int(r)+dr, int(c)+dc) in rc_map]
            for r, c in zip(grid_df["row_idx"], grid_df["col_idx"])]

def parse_spc_frozen_2021(grid_gdf):
    """Strictly parse SPC 1950-2021 ONLY (zero 2022-2025 labels ever touched!)."""
    df = pd.read_csv(SPC_CSV, low_memory=False)
    df = df[df["yr"] <= 2021].copy()
    assert int(df["yr"].max()) <= 2021
    df = df[(df["slat"] >= 28.0) & (df["slat"] <= 39.0) & (df["slon"] >= -95.0) & (df["slon"] <= -80.0)].copy()
    dt_str = df["date"].astype(str) + " " + df["time"].astype(str)
    dt_cst = pd.to_datetime(dt_str, errors="coerce")
    ok = dt_cst.notna().to_numpy()
    df = df.loc[ok].copy().reset_index(drop=True)
    ts_utc = (dt_cst.loc[ok].reset_index(drop=True) + pd.Timedelta(hours=6)).dt.tz_localize("UTC")
    df["ev_uid"] = np.arange(len(df))
    df["ts_utc"] = ts_utc
    df["doy0"] = np.clip(ts_utc.dt.day_of_year.to_numpy() - 1, 0, 365)
    df["is_day"] = ((ts_utc.dt.hour.to_numpy() >= 12) & (ts_utc.dt.hour.to_numpy() < 24)).astype(np.int32)
    pts = gpd.GeoDataFrame(
        df[["ev_uid", "yr", "mo", "dy", "mag", "slat", "slon", "ts_utc", "doy0", "is_day"]],
        geometry=[Point(lon, lat) for lon, lat in zip(df["slon"], df["slat"])],
        crs="EPSG:4326",
    ).to_crs(grid_gdf.crs)
    joined = gpd.sjoin(pts, grid_gdf[["cell_id", "geometry"]], how="inner", predicate="within")
    joined = joined.drop_duplicates(subset=["ev_uid"]).reset_index(drop=True)
    cid_map = {c: i for i, c in enumerate(grid_gdf["cell_id"].astype(str).tolist())}
    joined["ci"] = joined["cell_id"].astype(str).map(cid_map).astype(int)
    print(f"  SPC frozen 1950-2021 in-cells: {len(joined)} (max yr={joined['yr'].max()})", flush=True)
    return joined

def build_block_b_frozen(in_cells, grid_df, nbrs_3x3, target_h, hours):
    """Build Block B fixed priors strictly frozen at Y=2022 (i.e. using 1950-2021 ONLY)."""
    n_cells = len(grid_df)
    ev_yr = in_cells["yr"].to_numpy()
    ev_mo = in_cells["mo"].to_numpy()
    ev_qtr = ((ev_mo - 1) // 3) + 1
    ev_mag = in_cells["mag"].to_numpy()
    ev_ci = in_cells["ci"].to_numpy()
    epoch = pd.Timestamp("1950-01-01 00:00:00", tz="UTC")
    ev_hr = ((in_cells["ts_utc"] - epoch).dt.total_seconds() / 3600.0).to_numpy()

    Y = 2022  # strictly < 2022 => 1950..2021
    ny_all = float(Y - 1950)
    c_all = np.bincount(ev_ci, minlength=n_cells).astype(np.float64)
    mu_all = c_all.mean() / ny_all
    eb_all = (15.0 * mu_all + c_all) / (15.0 + ny_all)

    c_ef2 = np.bincount(ev_ci[ev_mag >= 2], minlength=n_cells).astype(np.float64)
    eb_ef2 = (20.0 * (c_ef2.mean() / ny_all) + c_ef2) / (20.0 + ny_all)

    m_mod = ev_yr >= 1980
    ny_mod = float(Y - 1980)
    c_mod = np.bincount(ev_ci[m_mod], minlength=n_cells).astype(np.float64)
    eb_mod = (12.0 * (c_mod.mean() / ny_mod) + c_mod) / (12.0 + ny_mod)

    # hit prob yr (fraction of years 1950..2021 with >=1 hit, EB smoothed)
    yr_cell = set(zip(ev_yr.tolist(), ev_ci.tolist()))
    yr_hits = np.zeros(n_cells, dtype=np.float64)
    for _, ci in yr_cell:
        yr_hits[ci] += 1.0
    mu_hp = yr_hits.mean() / ny_all
    eb_hp = (15.0 * mu_hp + yr_hits) / (15.0 + ny_all)

    c_1yr = np.bincount(ev_ci[ev_yr == 2021], minlength=n_cells).astype(np.float64)
    c_3yr = np.bincount(ev_ci[(ev_yr >= 2019) & (ev_yr <= 2021)], minlength=n_cells).astype(np.float64)
    c_5yr = np.bincount(ev_ci[(ev_yr >= 2017) & (ev_yr <= 2021)], minlength=n_cells).astype(np.float64)
    c_10yr = np.bincount(ev_ci[(ev_yr >= 2012) & (ev_yr <= 2021)], minlength=n_cells).astype(np.float64)

    eb_all_3x3 = np.array([eb_all[n].mean() for n in nbrs_3x3])
    eb_ef2_3x3 = np.array([eb_ef2[n].mean() for n in nbrs_3x3])
    c_3yr_3x3 = np.array([c_3yr[n].sum() for n in nbrs_3x3])
    c_10yr_3x3 = np.array([c_10yr[n].sum() for n in nbrs_3x3])

    # Gamma-Poisson posterior update using last 5 yr (2017-2021)
    eb_post_5yr = (15.0 * eb_all + c_5yr) / (15.0 + 5.0)
    eb_post_ratio = eb_post_5yr / np.maximum(eb_all, 1e-6)

    # Monthly & quarterly EB rates
    eb_month = np.zeros((13, n_cells), dtype=np.float32)
    for mo in range(1, 13):
        cm = np.bincount(ev_ci[ev_mo == mo], minlength=n_cells).astype(np.float64)
        eb_month[mo] = ((15.0 * (cm.mean() / ny_all) + cm) / (15.0 + ny_all)).astype(np.float32)
    eb_qtr = np.zeros((5, n_cells), dtype=np.float32)
    for qt in range(1, 5):
        cq = np.bincount(ev_ci[ev_qtr == qt], minlength=n_cells).astype(np.float64)
        eb_qtr[qt] = ((15.0 * (cq.mean() / ny_all) + cq) / (15.0 + ny_all)).astype(np.float32)

    # Frozen lag30d: strictly last tornado in 1950-2021 (never uses 2022-2025 labels!)
    last_hr_2021 = np.full(n_cells, -1e9, dtype=np.float64)
    for ci, hr in zip(ev_ci, ev_hr):
        if hr > last_hr_2021[ci]:
            last_hr_2021[ci] = hr

    fnames = [
        "b_eb_rate_all", "b_eb_rate_ef2", "b_eb_rate_mod80", "b_eb_hit_prob_yr",
        "b_eb_rate_3x3", "b_eb_rate_ef2_3x3", "b_eb_rate_month", "b_eb_rate_qtr",
        "b_eb_post_5yr", "b_eb_post_ratio",
        "b_prior_1yr_cell", "b_prior_3yr_cell", "b_prior_10yr_cell",
        "b_prior_3yr_3x3", "b_prior_10yr_3x3",
        "b_lag30d_log_days_cell", "b_lag30d_log_days_3x3",
    ]
    T = len(target_h)
    B = np.empty((T, n_cells, len(fnames)), dtype=np.float32)
    ts_arr = hours[target_h]
    mos = ts_arr.month.to_numpy()
    qtrs = ((mos - 1) // 3) + 1
    t_hrs = ((ts_arr - epoch).total_seconds() / 3600.0).to_numpy()
    for ti in range(T):
        B[ti, :, 0] = eb_all; B[ti, :, 1] = eb_ef2; B[ti, :, 2] = eb_mod; B[ti, :, 3] = eb_hp
        B[ti, :, 4] = eb_all_3x3; B[ti, :, 5] = eb_ef2_3x3
        B[ti, :, 6] = eb_month[mos[ti]]; B[ti, :, 7] = eb_qtr[qtrs[ti]]
        B[ti, :, 8] = eb_post_5yr; B[ti, :, 9] = eb_post_ratio
        B[ti, :, 10] = c_1yr; B[ti, :, 11] = c_3yr; B[ti, :, 12] = c_10yr
        B[ti, :, 13] = c_3yr_3x3; B[ti, :, 14] = c_10yr_3x3
        d_cell = np.where(last_hr_2021 < -1e8, 365.0 * 75.0, np.clip((t_hrs[ti] - last_hr_2021) / 24.0, 30.0, 365.0 * 75.0))
        d_3x3 = np.array([d_cell[n].min() for n in nbrs_3x3])
        B[ti, :, 15] = np.log1p(d_cell)
        B[ti, :, 16] = np.log1p(d_3x3)
    return B, fnames

def build_block_bdoy_frozen(in_cells, grid_df, nbrs_3x3, target_h, hours, H_test, h_names, h_ok_test):
    """Build Block B_doy strictly frozen at 1950-2021 SPC + 2015-2021 HRRR DOY climatology."""
    n_cells = len(grid_df)
    ev_ci = in_cells["ci"].to_numpy()
    ev_doy = in_cells["doy0"].to_numpy()
    ev_dn = in_cells["is_day"].to_numpy()
    ev_ef2 = (in_cells["mag"].to_numpy() >= 2).astype(np.int32)
    ny = float(2022 - 1950)

    K15 = circular_gauss_weights(sigma=15.0)
    raw_all = np.zeros((366, n_cells)); raw_ef2 = np.zeros((366, n_cells)); raw_dn = np.zeros((2, 366, n_cells))
    np.add.at(raw_all, (ev_doy, ev_ci), 1.0)
    m2 = ev_ef2 == 1
    np.add.at(raw_ef2, (ev_doy[m2], ev_ci[m2]), 1.0)
    np.add.at(raw_dn, (ev_dn, ev_doy, ev_ci), 1.0)
    sm_all = K15 @ raw_all; sm_ef2 = K15 @ raw_ef2; sm_ngt = K15 @ raw_dn[0]; sm_day = K15 @ raw_dn[1]
    reg_all = sm_all.mean(axis=1) / ny; reg_ef2 = sm_ef2.mean(axis=1) / ny
    reg_ngt = sm_ngt.mean(axis=1) / ny; reg_day = sm_day.mean(axis=1) / ny
    eb_cell = (15.0 * reg_all[:, None] + sm_all) / (15.0 + ny)
    eb_ef2 = (20.0 * reg_ef2[:, None] + sm_ef2) / (20.0 + ny)
    eb_3x3 = np.column_stack([eb_cell[:, nbrs_3x3[c]].mean(axis=1) for c in range(n_cells)])
    eb_ngt_c = (15.0 * reg_ngt[:, None] + sm_ngt) / (15.0 + ny)
    eb_day_c = (15.0 * reg_day[:, None] + sm_day) / (15.0 + ny)
    eb_dn = np.stack([eb_ngt_c, eb_day_c], axis=0)
    reg_dn = np.stack([reg_ngt, reg_day], axis=0)
    reg_nf = reg_ngt / np.maximum(reg_ngt + reg_day, 1e-6)
    nf_cell = (8.0 * reg_nf[:, None] + sm_ngt) / (8.0 + sm_ngt + sm_day)

    # Fit 2015-2021 HRRR DOY climatology (exact same as 02b_build_block_b_doy.py!)
    hr7 = np.load(P1B_CACHE / "hrrr_features_7k.npz", allow_pickle=True)
    h7_idx = hr7["hour_idx"].astype(np.int32)
    h7_names = hr7["feature_names"].tolist()
    h7_ok = hr7["ok_mask"]
    h7_yrs = hours[h7_idx].year.to_numpy()
    h7_doys = np.clip(hours[h7_idx].day_of_year.to_numpy() - 1, 0, 365)
    i_stp7 = h7_names.index("h_stp_max"); i_srh7 = h7_names.index("h_srh1_max")
    reg_stp7 = np.nanmean(hr7["features"][:, :, i_stp7], axis=1)
    reg_srh7 = np.nanmean(hr7["features"][:, :, i_srh7], axis=1)
    ok_m = (h7_yrs <= 2021) & h7_ok & np.isfinite(reg_stp7) & np.isfinite(reg_srh7)
    K20 = circular_gauss_weights(sigma=20.0)
    sum_stp = np.zeros(366); sum_srh = np.zeros(366); cnt_d = np.zeros(366)
    np.add.at(sum_stp, h7_doys[ok_m], reg_stp7[ok_m])
    np.add.at(sum_srh, h7_doys[ok_m], reg_srh7[ok_m])
    np.add.at(cnt_d, h7_doys[ok_m], 1.0)
    wcnt = np.maximum(K20 @ cnt_d, 1e-6)
    cl_stp = (K20 @ sum_stp) / wcnt
    cl_srh = (K20 @ sum_srh) / wcnt

    fnames = [
        "bdoy_eb_cell", "bdoy_eb_3x3", "bdoy_eb_regional", "bdoy_eb_cell_ef2",
        "bdoy_sin2", "bdoy_cos2", "bdoy_eb_cell_dn", "bdoy_eb_reg_dn",
        "bdoy_dn_night_frac", "bdoy_anom_stp", "bdoy_anom_srh1",
    ]
    T = len(target_h)
    ts_arr = hours[target_h]
    doys = np.clip(ts_arr.day_of_year.to_numpy() - 1, 0, 365)
    doy_f = ts_arr.day_of_year.to_numpy().astype(np.float64)
    is_day = ((ts_arr.hour.to_numpy() >= 12) & (ts_arr.hour.to_numpy() < 24)).astype(np.int32)
    i_stp = h_names.index("h_stp_max"); i_srh = h_names.index("h_srh1_max")

    F = np.empty((T, n_cells, len(fnames)), dtype=np.float32)
    for ti in range(T):
        d = doys[ti]; dn = is_day[ti]
        F[ti, :, 0] = eb_cell[d]; F[ti, :, 1] = eb_3x3[d]
        F[ti, :, 2] = reg_all[d]; F[ti, :, 3] = eb_ef2[d]
        F[ti, :, 4] = np.sin(4.0 * np.pi * doy_f[ti] / 365.25)
        F[ti, :, 5] = np.cos(4.0 * np.pi * doy_f[ti] / 365.25)
        F[ti, :, 6] = eb_dn[dn, d]; F[ti, :, 7] = reg_dn[dn, d]
        F[ti, :, 8] = nf_cell[d]
        F[ti, :, 9] = H_test[ti, :, i_stp] - cl_stp[d]
        F[ti, :, 10] = H_test[ti, :, i_srh] - cl_srh[d]
    return F, fnames

def build_stage2_adv_rel(H, h_names, U, uh_names, W, w_names, target_h, hours, grid_gdf, ev_df):
    cell_x = (grid_gdf.geometry.centroid.x / 1000.0).to_numpy(dtype=np.float64)
    cell_y = (grid_gdf.geometry.centroid.y / 1000.0).to_numpy(dtype=np.float64)
    tree = cKDTree(np.column_stack([cell_x, cell_y]))
    n_cells = len(cell_x)
    epoch = pd.Timestamp("2015-01-01 00:00:00", tz="UTC")
    ev_iss_hr = ((ev_df["ts_issue"] - epoch).dt.total_seconds() / 3600.0).to_numpy()
    ev_is_to = (ev_df["phen"] == "TO").to_numpy()
    ev_is_sv = (ev_df["phen"] == "SV").to_numpy()
    ev_x = ev_df["x_km"].to_numpy(dtype=np.float64)
    ev_y = ev_df["y_km"].to_numpy(dtype=np.float64)
    ord_t = np.argsort(ev_iss_hr)
    ev_iss_hr, ev_is_to, ev_is_sv, ev_x, ev_y = ev_iss_hr[ord_t], ev_is_to[ord_t], ev_is_sv[ord_t], ev_x[ord_t], ev_y[ord_t]

    ustm = U[:, :, uh_names.index("ustm_f04_mean")].astype(np.float64)
    vstm = U[:, :, uh_names.index("vstm_f04_mean")].astype(np.float64)
    bad = (~np.isfinite(ustm)) | (~np.isfinite(vstm))
    ustm = np.where(bad, 12.0, ustm); vstm = np.where(bad, 8.0, vstm)
    spd = np.hypot(ustm, vstm)
    scale = np.where(spd < 5.0, 5.0 / np.maximum(spd, 0.1), np.where(spd > 35.0, 35.0 / spd, 1.0))
    u_kmh = np.where(spd < 0.1, 12.0 * 3.6, ustm * scale * 3.6)
    v_kmh = np.where(spd < 0.1, 8.0 * 3.6, vstm * scale * 3.6)

    idx_h = {k: h_names.index(k) for k in ["h_stp_max", "h_srh1_max", "h_srh3_max", "h_mlcape_mean", "h_refc_max", "h_refc_frac45"]}
    idx_u = {k: uh_names.index(k) for k in ["uh25_f04_max", "uh02_f04_max", "uh25_16_max", "refc_f04_max", "uvv_f04_max"]}
    idx_w_to3 = w_names.index("w_to_cnt_3h_cell")
    T = len(target_h); dts = [1.0, 2.0, 3.0, 4.0, 6.0]

    adv_fields = [
        ("stp", H[:, :, idx_h["h_stp_max"]]), ("srh1", H[:, :, idx_h["h_srh1_max"]]),
        ("srh3", H[:, :, idx_h["h_srh3_max"]]), ("cape", H[:, :, idx_h["h_mlcape_mean"]]),
        ("refc", H[:, :, idx_h["h_refc_max"]]), ("rf45", H[:, :, idx_h["h_refc_frac45"]]),
        ("uh25", U[:, :, idx_u["uh25_f04_max"]]), ("uh02", U[:, :, idx_u["uh02_f04_max"]]),
        ("uh2516", U[:, :, idx_u["uh25_16_max"]]), ("refc4", U[:, :, idx_u["refc_f04_max"]]),
    ]
    rel_src = [
        ("stp", H[:, :, idx_h["h_stp_max"]]), ("srh1", H[:, :, idx_h["h_srh1_max"]]),
        ("srh3", H[:, :, idx_h["h_srh3_max"]]), ("cape", H[:, :, idx_h["h_mlcape_mean"]]),
        ("refc", H[:, :, idx_h["h_refc_max"]]), ("uh25f", U[:, :, idx_u["uh25_f04_max"]]),
        ("uh02f", U[:, :, idx_u["uh02_f04_max"]]), ("uh2516", U[:, :, idx_u["uh25_16_max"]]),
        ("uvvf", U[:, :, idx_u["uvv_f04_max"]]), ("w_to3", W[:, :, idx_w_to3]),
    ]
    int_names = [
        "uh25f_x_stp", "uh2516_x_stp", "uh25f_x_srh1", "uh02f_x_stp", "uh02f_x_srh1",
        "uh25f_x_refc40", "refc_fcst_minus_f00", "refc_f06_minus_f04", "log1p_uh25_16_max",
    ]
    adv_names = [f"adv_{nm}_{s}" for nm, _ in adv_fields for s in ("12_max", "16_max", "2h", "4h")]
    adv_w_names = ["adv_to_corridor_12_cnt", "adv_to_corridor_16_cnt", "adv_to_3h_near_km",
                   "adv_sv_corridor_12_cnt", "adv_sv_corridor_16_cnt", "adv_to_along_dot_km", "adv_to_cross_abs_km"]
    rel_names = [f"rel_{nm}_{s}" for nm, _ in rel_src for s in ("diff", "z", "pct")]
    fnames = int_names + adv_names + adv_w_names + rel_names
    F = np.full((T, n_cells, len(fnames)), np.nan, dtype=np.float32)

    stp_v = np.maximum(np.nan_to_num(H[:, :, idx_h["h_stp_max"]], nan=0.0), 0.0)
    srh1_v = np.maximum(np.nan_to_num(H[:, :, idx_h["h_srh1_max"]], nan=0.0), 0.0)
    uh25f = np.maximum(U[:, :, idx_u["uh25_f04_max"]], 0.0)
    uh2516 = np.maximum(U[:, :, idx_u["uh25_16_max"]], 0.0)
    uh02f = np.maximum(U[:, :, idx_u["uh02_f04_max"]], 0.0)
    refc0 = H[:, :, idx_h["h_refc_max"]]
    refc4 = U[:, :, idx_u["refc_f04_max"]]
    refc6 = U[:, :, uh_names.index("refc_f06_max")]
    F[:, :, 0] = uh25f * stp_v; F[:, :, 1] = uh2516 * stp_v; F[:, :, 2] = uh25f * srh1_v / 100.0
    F[:, :, 3] = uh02f * stp_v; F[:, :, 4] = uh02f * srh1_v / 100.0
    F[:, :, 5] = uh25f * np.maximum(np.nan_to_num(refc4, nan=-20.0) - 35.0, 0.0) / 10.0
    F[:, :, 6] = refc4 - refc0; F[:, :, 7] = refc6 - refc4; F[:, :, 8] = np.log1p(uh2516)

    c_adv_off = len(int_names)
    nn_idx = np.empty((len(dts), T, n_cells), dtype=np.int32)
    nn_ok = np.empty((len(dts), T, n_cells), dtype=bool)
    for di, dt in enumerate(dts):
        qx = (cell_x[None, :] - u_kmh * dt).ravel()
        qy = (cell_y[None, :] - v_kmh * dt).ravel()
        dists, idxs = tree.query(np.column_stack([qx, qy]), workers=4)
        nn_idx[di] = idxs.reshape(T, n_cells); nn_ok[di] = (dists <= 65.0).reshape(T, n_cells)
    t_arange = np.arange(T)[:, None]
    for fi, (_, arr) in enumerate(adv_fields):
        vals = np.stack([np.where(nn_ok[di], arr[t_arange, nn_idx[di]], np.nan) for di in range(len(dts))], axis=0)
        bc = c_adv_off + fi * 4
        F[:, :, bc + 0] = np.nanmax(vals[:2], axis=0)
        F[:, :, bc + 1] = np.nanmax(vals, axis=0)
        F[:, :, bc + 2] = vals[1]; F[:, :, bc + 3] = vals[3]

    c_w_off = c_adv_off + len(adv_names)
    sm_len = np.hypot(u_kmh, v_kmh); ux_hat = u_kmh / sm_len; vy_hat = v_kmh / sm_len
    F[:, :, c_w_off:c_w_off+7] = [0.0, 0.0, 500.0, 0.0, 0.0, 500.0, 500.0]
    for ti, hi in enumerate(target_h):
        t_hr = (hours[int(hi)] - epoch).total_seconds() / 3600.0
        i_hi = np.searchsorted(ev_iss_hr, t_hr, side="right")
        i_lo = np.searchsorted(ev_iss_hr, t_hr - 6.0, side="left")
        if i_hi <= i_lo: continue
        age = t_hr - ev_iss_hr[i_lo:i_hi]; to_m = ev_is_to[i_lo:i_hi]; sv_m = ev_is_sv[i_lo:i_hi]
        dx = cell_x[:, None] - ev_x[i_lo:i_hi][None, :]; dy = cell_y[:, None] - ev_y[i_lo:i_hi][None, :]
        along = dx * ux_hat[ti, :, None] + dy * vy_hat[ti, :, None]
        cross = np.abs(-dx * vy_hat[ti, :, None] + dy * ux_hat[ti, :, None])
        in_c12 = (along >= -20.0) & (along <= sm_len[ti, :, None] * 2.5 + 40.0) & (cross <= 65.0)
        in_c16 = (along >= -20.0) & (along <= sm_len[ti, :, None] * 6.5 + 40.0) & (cross <= 85.0)
        ag3 = (age <= 3.0)[None, :]
        F[ti, :, c_w_off + 0] = (in_c12 & to_m[None, :] & ag3).sum(axis=1)
        F[ti, :, c_w_off + 1] = (in_c16 & to_m[None, :]).sum(axis=1)
        F[ti, :, c_w_off + 3] = (in_c12 & sv_m[None, :] & ag3).sum(axis=1)
        F[ti, :, c_w_off + 4] = (in_c16 & sv_m[None, :]).sum(axis=1)
        m_to_up = to_m[None, :] & ag3 & (along >= -25.0)
        if m_to_up.any():
            eff_d = np.where(m_to_up, np.hypot(np.maximum(along, 0.0), 1.8 * cross), 500.0)
            best_j = np.argmin(eff_d, axis=1); row_i = np.arange(n_cells); best_d = eff_d[row_i, best_j]
            F[ti, :, c_w_off + 2] = np.clip(best_d, 0.0, 500.0)
            valid = best_d < 499.0
            F[ti, :, c_w_off + 5] = np.where(valid, np.clip(along[row_i, best_j], -25.0, 500.0), 500.0)
            F[ti, :, c_w_off + 6] = np.where(valid, np.clip(cross[row_i, best_j], 0.0, 500.0), 500.0)

    c_rel_off = c_w_off + len(adv_w_names)
    for fi, (_, arr) in enumerate(rel_src):
        bc = c_rel_off + fi * 3; a = arr.astype(np.float64)
        for ti in range(T):
            row = a[ti]; fin = np.isfinite(row)
            if fin.sum() < 10: continue
            vals_f = row[fin]; mu = vals_f.mean(); sd = vals_f.std()
            F[ti, :, bc + 0] = row - mu; F[ti, :, bc + 1] = (row - mu) / (sd + 1e-4)
            pct = np.full(n_cells, np.nan, np.float32)
            pct[fin] = (rankdata(vals_f, method="average") - 0.5) / fin.sum()
            F[ti, :, bc + 2] = pct
    return F, fnames

def build_glm_features(hrs, hours, grid, nbrs, USTM, VSTM):
    GLM_FEATS = [
        "g_cnt15", "g_cnt60", "g_cnt_prev60", "g_jump60", "g_jump15", "g_rate_ratio",
        "g_energy60", "g_area60", "g_max_energy60",
        "g_up1h_cnt60", "g_up1h_cnt15", "g_up1h_jump60", "g_up2h_cnt60",
        "g_cnt60_3x3max", "g_jump60_3x3max", "g_log1p_cnt60", "g_avail",
    ]
    cx = grid["x_center_m"].to_numpy(); cy = grid["y_center_m"].to_numpy()
    tf = Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True)
    HDIR = TC / "glm_hours"
    out = np.full((len(hrs), 263, len(GLM_FEATS)), np.nan, dtype=np.float32)
    ok = np.zeros(len(hrs), bool)
    for ti, h in enumerate(hrs):
        t = hours[int(h)]; tsec = (t - T0_GLM).total_seconds()
        parts = []; miss = False
        for b in (2, 1):
            c = t - pd.Timedelta(hours=b)
            p = HDIR / f"glm_{c.strftime('%Y%m%d%H')}.npz"
            if not p.exists(): miss = True; break
            d = np.load(p, allow_pickle=True)
            if str(d["status"]) != "ok": miss = True; break
            F = d["flashes"]
            if len(F):
                F = F.astype(np.float64); F[:, 0] = F[:, 0] + (c - T0_GLM).total_seconds() - tsec
                parts.append(F)
        if miss:
            out[ti, :, -1] = 0.0; continue
        F = np.concatenate(parts) if parts else np.zeros((0, 5))
        F = F[(F[:, 0] < 0) & (F[:, 0] >= -7200)]
        ok[ti] = True
        o = np.zeros((263, len(GLM_FEATS)), dtype=np.float64)
        if len(F):
            fx, fy = tf.transform(F[:, 2], F[:, 1])
            tree = cKDTree(np.column_stack([fx, fy]))
            sec = F[:, 0]; en = F[:, 3]; ar = F[:, 4]
            w15 = sec >= -900; w60 = sec >= -3600; wp = sec < -3600
            for i in range(263):
                cu, cv = USTM[ti, i], VSTM[ti, i]
                if not (np.isfinite(cu) and np.isfinite(cv)): cu = cv = 0.0
                idx = np.asarray(tree.query_ball_point([cx[i], cy[i]], r=20_000.0), dtype=np.int64)
                if idx.size:
                    o[i, 0] = w15[idx].sum(); o[i, 1] = w60[idx].sum(); o[i, 2] = wp[idx].sum()
                    o[i, 6] = np.log1p(en[idx][w60[idx]].sum() * 1e12)
                    o[i, 7] = ar[idx][w60[idx]].mean() / 1e6 if w60[idx].any() else 0.0
                    o[i, 8] = np.log1p(en[idx][w60[idx]].max() * 1e15) if w60[idx].any() else 0.0
                for tag, mult, cols in (("up1", -3600.0, (9, 10, 11)), ("up2", -7200.0, (12,))):
                    j = np.asarray(tree.query_ball_point([cx[i] + mult * cu, cy[i] + mult * cv], r=28_000.0), dtype=np.int64)
                    if j.size:
                        o[i, cols[0]] = w60[j].sum()
                        if tag == "up1":
                            o[i, 10] = w15[j].sum(); o[i, 11] = w60[j].sum() - wp[j].sum()
        o[:, 3] = o[:, 1] - o[:, 2]
        o[:, 4] = o[:, 0] - (o[:, 1] - o[:, 0]) / 3.0
        o[:, 5] = o[:, 1] / (o[:, 2] + 1.0)
        o[:, 15] = np.log1p(o[:, 1]); o[:, 16] = 1.0
        for i in range(263):
            o[i, 13] = o[nbrs[i], 1].max(); o[i, 14] = o[nbrs[i], 3].max()
        out[ti] = o.astype(np.float32)
        if ti % 1000 == 0: print(f"  GLM feat {ti}/{len(hrs)}", flush=True)
    return out, ok, GLM_FEATS

def _load_crop(p):
    d = np.load(p)
    return d["crop"], float(d["lat0"]), float(d["lon0"]), float(d["di"]), float(d["dj"])

def _box_stats(crop, lat0, lon0, di, dj, lon, lat, hr, hc, pct=95):
    nj, ni = crop.shape
    lon360 = np.where(lon < 0, lon + 360.0, lon)
    rr = np.rint((lat0 - lat) / dj).astype(int); cc = np.rint((lon360 - lon0) / di).astype(int)
    mx = np.zeros(len(lon)); pc = np.zeros(len(lon)); f4 = np.zeros(len(lon)); f8 = np.zeros(len(lon)); mn = np.zeros(len(lon))
    for i in range(len(lon)):
        sub = crop[max(0, rr[i]-hr):min(nj, rr[i]+hr+1), max(0, cc[i]-hc):min(ni, cc[i]+hc+1)]
        v = sub[sub > -90.0]
        if v.size == 0: continue
        mx[i] = v.max(); pc[i] = np.percentile(v, pct); f4[i] = np.mean(v >= 4.0); f8[i] = np.mean(v >= 8.0)
        mn[i] = np.mean(np.maximum(v, 0.0))
    return mx, pc, f4, f8, mn

def build_mrms_features(hrs, grid, nbrs, USTM, VSTM):
    MRMS_FEATS = [
        "r_ll30_max", "r_ll30_p95", "r_ll60_max", "r_ll60_p95", "r_ml30_max", "r_ml60_max", "r_ml60_p95",
        "r_ll60_frac4", "r_ll60_frac8", "r_ml60_frac4", "r_ll30_trend30", "r_ml30_trend30",
        "r_up1h_ll60_max", "r_up1h_ll60_mean", "r_up2h_ll60_max", "r_up1h_ml60_max", "r_dn1h_ll60_max",
        "r_ll60_3x3max", "r_ml60_3x3max", "r_avail",
    ]
    idxz = np.load(TC / "mrms_rot_index_test.npz", allow_pickle=True)
    slots = {n: dict(zip(idxz["hour_idx"].tolist(), idxz[n].tolist())) for n in idxz.files if n != "hour_idx"}
    clon = grid["center_lon"].to_numpy(); clat = grid["center_lat"].to_numpy()
    cx = grid["x_center_m"].to_numpy(); cy = grid["y_center_m"].to_numpy()
    tf_inv = Transformer.from_crs("EPSG:5070", "EPSG:4326", always_xy=True)
    out = np.full((len(hrs), 263, len(MRMS_FEATS)), np.nan, dtype=np.float32)
    ok = np.zeros(len(hrs), bool)
    for ti, h in enumerate(hrs):
        s = {n: slots[n].get(int(h), "") for n in slots}
        if not (s.get("ll30_t") and s.get("ll60_t") and s.get("ml60_t")):
            out[ti, :, -1] = 0.0; continue
        ok[ti] = True
        o = np.zeros((263, len(MRMS_FEATS)))
        ll30 = _load_crop(s["ll30_t"]); ll60 = _load_crop(s["ll60_t"]); ml60 = _load_crop(s["ml60_t"])
        ml30 = _load_crop(s["ml30_t"]) if s.get("ml30_t") else None
        mx, pc, _, _, _ = _box_stats(*ll30, clon, clat, 36, 42); o[:, 0] = mx; o[:, 1] = pc
        mx60, pc60, f4, f8, _ = _box_stats(*ll60, clon, clat, 36, 42); o[:, 2] = mx60; o[:, 3] = pc60; o[:, 7] = f4; o[:, 8] = f8
        if ml30 is not None: o[:, 4] = _box_stats(*ml30, clon, clat, 36, 42)[0]
        mmx, mpc, mf4, _, _ = _box_stats(*ml60, clon, clat, 36, 42); o[:, 5] = mmx; o[:, 6] = mpc; o[:, 9] = mf4
        o[:, 10] = (o[:, 0] - _box_stats(*_load_crop(s["ll30_m30"]), clon, clat, 36, 42)[0]) if s.get("ll30_m30") else np.nan
        o[:, 11] = (o[:, 4] - _box_stats(*_load_crop(s["ml30_m30"]), clon, clat, 36, 42)[0]) if (s.get("ml30_m30") and ml30 is not None) else np.nan
        cu = np.nan_to_num(USTM[ti], nan=0.0); cv = np.nan_to_num(VSTM[ti], nan=0.0)
        for mult, tag in ((-3600.0, "up1"), (-7200.0, "up2"), (3600.0, "dn1")):
            lon, lat = tf_inv.transform(cx + mult * cu, cy + mult * cv)
            a_mx, _, _, _, a_mn = _box_stats(*ll60, lon, lat, 50, 60)
            if tag == "up1": o[:, 12] = a_mx; o[:, 13] = a_mn; o[:, 15] = _box_stats(*ml60, lon, lat, 50, 60)[0]
            elif tag == "up2": o[:, 14] = a_mx
            else: o[:, 16] = a_mx
        for i in range(263):
            o[i, 17] = o[nbrs[i], 2].max(); o[i, 18] = o[nbrs[i], 5].max()
        o[:, 19] = 1.0
        out[ti] = o.astype(np.float32)
        if ti % 500 == 0: print(f"  MRMS feat {ti}/{len(hrs)}", flush=True)
    return out, ok, MRMS_FEATS

def main():
    t0 = time.time()
    print("=== BUILDING ALL 2024-2025 TEST FEATURE TABLES (ZERO LEAKAGE) ===", flush=True)
    hours = pd.date_range("2015-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz="UTC")
    grid_gdf = gpd.read_file(P1_DATA / "grid_cells.geojson").to_crs("EPSG:5070")
    grid_df = pd.read_parquet(P1_DATA / "grid_cells.parquet").sort_values("cell_id").reset_index(drop=True)
    grid_gdf = grid_gdf.set_index("cell_id").reindex(grid_df["cell_id"].astype(str)).reset_index()
    nbrs = build_neighbors(grid_df)

    hr = np.load(TC / "hrrr_features_test.npz", allow_pickle=True)
    uh = np.load(TC / "hrrr_uh_earlier_run_test.npz", allow_pickle=True)
    nw = np.load(TC / "nws_warnings_test.npz", allow_pickle=True)
    target_h = hr["hour_idx"].astype(np.int32)
    assert np.array_equal(uh["hour_idx"], target_h) and np.array_equal(nw["hour_idx"], target_h)
    H = hr["features"]; h_names = hr["feature_names"].tolist(); h_ok = hr["ok_mask"]
    U = uh["features"]; uh_names = uh["feature_names"].tolist()
    W = nw["features"]; w_names = nw["feature_names"].tolist()

    # 1. SPC frozen 1950-2021 priors
    in_cells = parse_spc_frozen_2021(grid_gdf)
    B_fix, bf_names = build_block_b_frozen(in_cells, grid_df, nbrs, target_h, hours)
    np.savez_compressed(TC / "block_b_frozen_test.npz", hour_idx=target_h, features=B_fix, feature_names=np.array(bf_names, dtype=object))
    print(f"Saved block_b_frozen_test.npz {B_fix.shape} ({time.time()-t0:.1f}s)", flush=True)

    Bdoy, bd_names = build_block_bdoy_frozen(in_cells, grid_df, nbrs, target_h, hours, H, h_names, h_ok)
    np.savez_compressed(TC / "block_b_doy_frozen_test.npz", hour_idx=target_h, features=Bdoy, feature_names=np.array(bd_names, dtype=object))
    print(f"Saved block_b_doy_frozen_test.npz {Bdoy.shape} ({time.time()-t0:.1f}s)", flush=True)

    # 2. Stage 2 advection + 11-state NWS corridor + within-hour relative
    ev_old = pd.read_parquet(P3_CACHE / "nws_warnings_events_2015_2023.parquet")
    ev_new = pd.read_parquet(TC / "nws_warnings_events_2024_2025.parquet")
    ev_all = pd.concat([ev_old, ev_new], ignore_index=True)
    S2, s2_names = build_stage2_adv_rel(H, h_names, U, uh_names, W, w_names, target_h, hours, grid_gdf, ev_all)
    np.savez_compressed(TC / "stage2_adv_rel_test.npz", hour_idx=target_h, features=S2, feature_names=np.array(s2_names, dtype=object))
    print(f"Saved stage2_adv_rel_test.npz {S2.shape} ({time.time()-t0:.1f}s)", flush=True)

    # 3. Phase 4 GLM & MRMS features (if fetched)
    USTM = U[:, :, uh_names.index("ustm_f04_mean")].astype(np.float64)
    VSTM = U[:, :, uh_names.index("vstm_f04_mean")].astype(np.float64)
    if (TC / "glm_fetch_coverage.json").exists():
        G, g_ok, g_names = build_glm_features(target_h, hours, grid_df, nbrs, USTM, VSTM)
        np.savez_compressed(TC / "glm_features_test.npz", hour_idx=target_h, features=G, ok_mask=g_ok, feature_names=np.array(g_names, dtype=object))
        print(f"Saved glm_features_test.npz {G.shape} ok={g_ok.sum()}/{len(g_ok)} ({time.time()-t0:.1f}s)", flush=True)
    if (TC / "mrms_rot_index_test.npz").exists():
        R, r_ok, r_names = build_mrms_features(target_h, grid_df, nbrs, USTM, VSTM)
        np.savez_compressed(TC / "mrms_rot_features_test.npz", hour_idx=target_h, features=R, ok_mask=r_ok, feature_names=np.array(r_names, dtype=object))
        print(f"Saved mrms_rot_features_test.npz {R.shape} ok={r_ok.sum()}/{len(r_ok)} ({time.time()-t0:.1f}s)", flush=True)

    print(f"ALL TEST FEATURES DONE in {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
