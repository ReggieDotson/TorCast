#!/usr/bin/env python3
"""Fast standalone live TorCast inference for the latest available UTC hour.

Pulls public NOAA / IEM / AWS Open Data feeds (no API keys), builds the frozen
622- and 577-feature matrices, scores the Stage 1 gate plus both champions, and
writes latest.json + latest-heatmap.png.

EXPERIMENTAL RESEARCH TOOL ONLY — not an official NOAA/NWS/SPC warning product.
Always defer to https://www.weather.gov/ and https://www.spc.noaa.gov/.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import io
import json
import math
import sys
import tempfile
import threading
import time
import warnings
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from torcast.features import build_raw_physics_interactions, engineer_hrrr_extras  # noqa: E402
from torcast.grid import load_static_tables  # noqa: E402
from torcast.inference import (  # noqa: E402
    GATE_THRESHOLD,
    apply_calibrator,
    build_hour_summary,
    enforce_monotonicity,
    load_models,
    predict_from_features,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
try:
    warnings.filterwarnings("ignore", category=pd.errors.Pandas4Warning)
except AttributeError:
    pass

N_CELLS = 263
HRRR_GRID_LEN = 1_905_141
IEM_ASOS_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
IEM_WATCHWARN_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/gis/watchwarn.py"
HRRR_S3 = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
MRMS_S3 = "https://noaa-mrms-pds.s3.amazonaws.com"
GOES19_S3 = "https://noaa-goes19.s3.amazonaws.com"
GOES16_S3 = "https://noaa-goes16.s3.amazonaws.com"
CORRIDOR_STATES = ("MS", "AL", "TN", "AR", "LA", "MO", "KY", "GA", "IN", "IL", "FL")
CHI = ZoneInfo("America/Chicago")

ASOS_VARS = [
    "temp_c", "dwp_c", "depress_c", "relh", "pres_hpa",
    "u_ms", "v_ms", "wspd_ms", "p01i_mm", "theta_e_k",
]
TERRAIN_COLS = [
    "center_lat", "center_lon",
    "elev_mean_m", "elev_std_m", "elev_relief_m", "elev_p90_minus_p10_m",
    "slope_mean_deg", "slope_p90_deg", "elev_local_anom_m",
    "dist_river_km", "dist_lake_km", "dist_water_km", "dist_coast_km",
    "water_area_frac", "river_length_km",
]
LOCAL_LAG0_VARS = ["temp_c", "dwp_c", "depress_c", "relh", "pres_hpa", "u_ms", "v_ms", "wspd_ms", "p01i_mm", "theta_e_k"]
LOCAL_LAG_OTHER_VARS = ["temp_c", "dwp_c", "depress_c", "pres_hpa", "u_ms", "v_ms", "wspd_ms", "theta_e_k"]
UP_NEAR_PROBES = ["W120", "SW120", "S120"]
UP_NEAR_VARS = ["temp_c", "dwp_c", "pres_hpa", "u_ms", "v_ms", "theta_e_k"]
UP_FAR_PROBES = ["W240", "SW240", "S240"]
UP_FAR_VARS = ["temp_c", "dwp_c", "pres_hpa", "v_ms", "theta_e_k"]
UP_PROBES = ["W120", "SW120", "S120", "W240", "SW240", "S240"]

HRRR_F00_WANT = [
    ("REFC", "entire atmosphere"),
    ("CAPE", "surface"),
    ("CIN", "surface"),
    ("CAPE", "90-0 mb above ground"),
    ("CIN", "90-0 mb above ground"),
    ("CAPE", "255-0 mb above ground"),
    ("CIN", "255-0 mb above ground"),
    ("HLCY", "1000-0 m above ground"),
    ("HLCY", "3000-0 m above ground"),
    ("VUCSH", "0-1000 m above ground"),
    ("VVCSH", "0-1000 m above ground"),
    ("VUCSH", "0-6000 m above ground"),
    ("VVCSH", "0-6000 m above ground"),
    ("LFTX", "500-1000 mb"),
    ("PWAT", "entire atmosphere"),
    ("HPBL", "surface"),
    ("TMP", "2 m above ground"),
    ("DPT", "2 m above ground"),
]
HRRR_F00_KEYS = [f"{v}:{l}" for v, l in HRRR_F00_WANT]
HRRR_F00_LOCAL = [
    "h_sbcape_mean", "h_mlcape_mean", "h_mucape_mean",
    "h_sbcin_mean", "h_mlcin_mean", "h_mucin_mean",
    "h_srh1_mean", "h_srh3_mean", "h_sh1_mean", "h_sh6_mean",
    "h_lftx_mean", "h_pwat_mean", "h_hpbl_mean", "h_lcl_mean",
    "h_refc_mean", "h_stp_mean",
    "h_sbcape_max", "h_mlcape_max", "h_mucape_max", "h_mlcin_max",
    "h_srh1_max", "h_srh3_max", "h_sh1_max", "h_sh6_max",
    "h_lftx_min", "h_lcl_min",
    "h_refc_max", "h_refc_p90", "h_refc_frac35", "h_refc_frac45", "h_refc_frac50",
    "h_stp_max", "h_ehi1_max", "h_cape_sh6_max",
]
HRRR_F00_UP_VARS = [
    "mlcape_mean", "mlcin_max", "srh1_max", "srh3_max",
    "sh1_mean", "sh6_mean", "lcl_min", "refc_max",
    "refc_frac40", "stp_max", "pwat_mean",
]
HRRR_F00_NAMES = list(HRRR_F00_LOCAL)
for _p in UP_PROBES:
    for _v in HRRR_F00_UP_VARS:
        HRRR_F00_NAMES.append(f"h_{_p}_{_v}")

UH_NAMES = [
    "uh25_f04_max", "uh25_f04_p90", "uh25_f04_mean", "uh25_f04_frac25", "uh25_f04_frac75",
    "uh02_f04_max", "uh02_f04_p90", "uh02_f04_frac10", "uh02_f04_frac30",
    "uvv_f04_max", "refc_f04_max", "refc_f04_frac40",
    "ustm_f04_mean", "vstm_f04_mean", "storm_spd_f04",
    "uh25_f06_max", "uh25_f06_p90", "uh02_f06_max", "refc_f06_max", "refc_f06_frac40",
    "uh25_f08_max", "uh25_f08_p90", "uh02_f08_max", "refc_f08_max", "refc_f08_frac40",
    "uh25_16_max", "uh25_16_meanmax", "uh25_16_nhrs_gt25",
    "uh02_16_max", "uh02_16_meanmax", "refc_16_max",
    "uh25_f04_W120", "uh25_f04_SW120", "uh25_f04_S120", "uh25_f04_W240", "uh25_f04_SW240", "uh25_f04_S240",
    "uh25_16_W120", "uh25_16_SW120", "uh25_16_S120", "uh25_16_W240", "uh25_16_SW240", "uh25_16_S240",
    "uh02_f04_W120", "uh02_f04_SW120", "uh02_f04_S120",
    "refc_f04_W120", "refc_f04_SW120", "refc_f04_S120",
    "uh25_f04_3x3max", "uh25_16_3x3max", "uh02_f04_3x3max", "uh02_16_3x3max", "refc_f04_3x3max",
]
SRH_NAMES = [
    "s5_srh05_mean", "s5_srh05_max", "s5_srh05_p90", "s5_srh05_min",
    "s5_srh01_mean", "s5_srh01_max", "s5_srh03_mean", "s5_srh03_max",
    "s5_ratio_srh05_srh01", "s5_ratio_srh05_srh03",
    "s5_shr05_mean", "s5_shr05_max", "s5_shr01_mean", "s5_ratio_shr05_shr01",
    "s5_veer05_mean", "s5_ustm", "s5_vstm",
    "s5_up1h_srh05_mean", "s5_up1h_srh05_max", "s5_up2h_srh05_mean", "s5_up2h_srh05_max",
    "s5_up1h_srh01_mean", "s5_up1h_ratio_srh05_srh01",
    "s5_dn1h_srh05_mean",
    "s5_srh05_3x3max", "s5_ratio_3x3max",
    "s5_srh05_trend1h", "s5_srh05_prev1h_mean",
    "s5_avail",
]
GLM_NAMES = [
    "g_cnt15", "g_cnt60", "g_cnt_prev60", "g_jump60", "g_jump15", "g_rate_ratio",
    "g_energy60", "g_area60", "g_max_energy60",
    "g_up1h_cnt60", "g_up1h_cnt15", "g_up1h_jump60", "g_up2h_cnt60",
    "g_cnt60_3x3max", "g_jump60_3x3max", "g_log1p_cnt60", "g_avail",
]
MRMS_NAMES = [
    "r_ll30_max", "r_ll30_p95", "r_ll60_max", "r_ll60_p95", "r_ml30_max", "r_ml60_max", "r_ml60_p95",
    "r_ll60_frac4", "r_ll60_frac8", "r_ml60_frac4", "r_ll30_trend30", "r_ml30_trend30",
    "r_up1h_ll60_max", "r_up1h_ll60_mean", "r_up2h_ll60_max", "r_up1h_ml60_max", "r_dn1h_ll60_max",
    "r_ll60_3x3max", "r_ml60_3x3max", "r_avail",
]
WARN_NAMES = [
    "w_to_active_cell", "w_sv_active_cell", "w_to_obs_active_cell", "w_to_emerg_active_cell",
    "w_to_cnt_1h_cell", "w_to_cnt_3h_cell", "w_to_cnt_6h_cell", "w_to_cnt_24h_cell",
    "w_to_cnt_3h_3x3", "w_to_cnt_6h_3x3",
    "w_sv_cnt_1h_cell", "w_sv_cnt_3h_cell", "w_sv_cnt_6h_cell",
    "w_to_up_1h", "w_to_up_3h", "w_to_up_6h", "w_to_up_24h",
    "w_sv_up_1h", "w_sv_up_3h", "w_sv_up_6h",
    "w_dist_nearest_to_3h_km", "w_dist_nearest_to_6h_km", "w_dist_nearest_to_24h_km",
    "w_dist_nearest_sv_3h_km",
    "w_log_hr_since_to_cell", "w_log_hr_since_to_3x3", "w_log_hr_since_sv_cell",
    "w_reg_to_active", "w_reg_to_3h", "w_reg_sv_3h",
]
BLOCK_A_NAMES = [
    "a_cape_to_cin_ratio", "a_sbcape_to_cin_ratio", "a_low_to_deep_shear_ratio", "a_srh1_to_srh3_ratio",
    "a_cape_x_shear6", "a_cape_x_srh1", "a_moisture_to_lcl_ratio", "a_thetae_x_inflow_S120",
    "a_up_to_local_stp_ratio", "a_up_minus_local_stp", "a_up_to_local_cape_ratio", "a_up_to_local_srh1_ratio",
    "a_up_to_local_refc_ratio", "a_refc_x_stp", "a_up_refc_x_up_stp", "a_refc_x_srh1",
    "a_stp_x_pwat", "a_pdrop3h_x_shear6", "a_pdrop6h_x_srh1", "a_srh1_x_inflow",
    "a_lcl_x_depress", "a_ehi_proxy", "a_stp_eff_proxy", "a_cape_diff_sb_ml",
    "a_cin_diff_sb_ml", "a_up_pwat_grad", "a_wspd_x_pdrop3h", "a_up_stp_x_local_uncap",
]
BLOCK_B_NAMES = [
    "b_eb_rate_all", "b_eb_rate_ef2", "b_eb_rate_mod80", "b_eb_hit_prob_yr",
    "b_eb_rate_3x3", "b_eb_rate_ef2_3x3", "b_eb_rate_month", "b_eb_rate_qtr",
    "b_eb_post_5yr", "b_eb_post_ratio",
    "b_prior_1yr_cell", "b_prior_3yr_cell", "b_prior_10yr_cell",
    "b_prior_3yr_3x3", "b_prior_10yr_3x3",
    "b_lag30d_log_days_cell", "b_lag30d_log_days_3x3",
]
BDOY_NAMES = [
    "bdoy_eb_cell", "bdoy_eb_3x3", "bdoy_eb_regional", "bdoy_eb_cell_ef2",
    "bdoy_sin2", "bdoy_cos2", "bdoy_eb_cell_dn", "bdoy_eb_reg_dn",
    "bdoy_dn_night_frac", "bdoy_anom_stp", "bdoy_anom_srh1",
]
STAGE2_INT = [
    "uh25f_x_stp", "uh2516_x_stp", "uh25f_x_srh1", "uh02f_x_stp", "uh02f_x_srh1",
    "uh25f_x_refc40", "refc_fcst_minus_f00", "refc_f06_minus_f04", "log1p_uh25_16_max",
]
STAGE2_ADV_FIELDS = ["stp", "srh1", "srh3", "cape", "refc", "rf45", "uh25", "uh02", "uh2516", "refc4"]
STAGE2_ADV = [f"adv_{nm}_{s}" for nm in STAGE2_ADV_FIELDS for s in ("12_max", "16_max", "2h", "4h")]
STAGE2_ADV_W = [
    "adv_to_corridor_12_cnt", "adv_to_corridor_16_cnt", "adv_to_3h_near_km",
    "adv_sv_corridor_12_cnt", "adv_sv_corridor_16_cnt", "adv_to_along_dot_km", "adv_to_cross_abs_km",
]
STAGE2_REL_SRC = ["stp", "srh1", "srh3", "cape", "refc", "uh25f", "uh02f", "uh2516", "uvvf", "w_to3"]
STAGE2_REL = [f"rel_{nm}_{s}" for nm in STAGE2_REL_SRC for s in ("diff", "z", "pct")]
INTERACT_NAMES = [
    "x_glmjump60_x_srh05", "x_lowcape_flash_flag", "x_lowcape_flash_cnt",
    "x_rotll60_x_srh05", "x_rotml60_x_srh05", "x_rotll60_x_glmjump60", "x_rotll60_x_glmcnt60",
]
P1A_NAMES = (
    ["doy_sin", "doy_cos", "hour_sin", "hour_cos"]
    + TERRAIN_COLS
    + [f"loc_L0_{v}" for v in LOCAL_LAG0_VARS]
    + [f"loc_L{lag}_{v}" for lag in (1, 3, 6) for v in LOCAL_LAG_OTHER_VARS]
    + [f"loc_d{h}h_{v}" for v in ["pres_hpa", "temp_c", "dwp_c", "depress_c", "theta_e_k", "v_ms", "wspd_ms"] for h in (3, 6)]
    + ["loc_precip_sum3h", "loc_precip_sum6h", "loc_lcl_proxy_m"]
    + [f"{p}_L{lag}_{v}" for p in UP_NEAR_PROBES for lag in (0, 1, 3, 6) for v in UP_NEAR_VARS]
    + [f"{p}_L{lag}_{v}" for p in UP_FAR_PROBES for lag in (0, 3, 6) for v in UP_FAR_VARS]
    + [
        "grad_pres_loc_minus_W120", "grad_pres_loc_minus_W240",
        "grad_pres_loc_minus_SW120", "grad_pres_loc_minus_SW240",
        "grad_pres_loc_minus_S120",
        "grad_thetae_W120_minus_loc", "grad_thetae_SW120_minus_loc",
        "grad_thetae_S120_minus_loc", "grad_thetae_S240_minus_loc",
        "grad_dwp_W120_minus_loc", "grad_dwp_SW120_minus_loc", "grad_dwp_S120_minus_loc",
        "grad_temp_W120_minus_loc", "grad_temp_W240_minus_loc",
        "moisture_adv_proxy", "thetae_adv_proxy",
        "convergence_proxy", "wind_veer_proxy",
        "isallobaric_loc_minus_W120_3h",
    ]
)


def log(msg: str) -> None:
    print(msg, flush=True)


def json_safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (np.floating, float)):
        x = float(value)
        return None if not math.isfinite(x) else x
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def session() -> requests.Session:
    s = requests.Session()
    s.mount("https://", requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=32, max_retries=1))
    s.headers.update({"User-Agent": "TorCast-live/1.0 (research; public NOAA feeds)"})
    return s


def http_get(sess: requests.Session, url: str, timeout: int = 30, headers: dict | None = None) -> requests.Response | None:
    for attempt in range(3):
        try:
            r = sess.get(url, timeout=timeout, headers=headers)
            if r.status_code in (200, 206):
                return r
            if r.status_code == 404:
                return r
        except Exception:
            time.sleep(0.4 * (attempt + 1))
    return None


def list_s3_keys(sess: requests.Session, base: str, prefix: str, max_pages: int = 4) -> list[str]:
    import xml.etree.ElementTree as ET

    keys: list[str] = []
    token = None
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    for _ in range(max_pages):
        url = f"{base}/?list-type=2&prefix={prefix}&max-keys=1000"
        if token:
            url += f"&continuation-token={token}"
        r = http_get(sess, url, timeout=25)
        if r is None or r.status_code != 200:
            break
        root = ET.fromstring(r.text)
        for el in root.findall("s3:Contents", ns):
            k = el.find("s3:Key", ns)
            if k is not None and k.text:
                keys.append(k.text)
        nt = root.find("s3:NextContinuationToken", ns)
        if nt is None or not nt.text:
            break
        token = nt.text
    return keys


def parse_idx(text: str) -> list[tuple[int, str, str]]:
    rows = []
    for line in text.splitlines():
        parts = line.split(":")
        if len(parts) >= 5:
            try:
                rows.append((int(parts[1]), parts[3], parts[4]))
            except ValueError:
                continue
    return rows


def parse_grib_msgs(buf: bytes):
    pos = 0
    blen = len(buf)
    while pos < blen - 16:
        idx = buf.find(b"GRIB", pos)
        if idx < 0 or idx + 16 > blen:
            break
        msg_len = int.from_bytes(buf[idx + 8:idx + 16], "big")
        if msg_len <= 16 or idx + msg_len > blen:
            break
        yield buf[idx:idx + msg_len]
        pos = idx + msg_len


def decode_grib_bbox(msg: bytes, bbox_idx: np.ndarray) -> np.ndarray:
    import eccodes

    gid = eccodes.codes_new_from_message(msg)
    try:
        vals = eccodes.codes_get_values(gid)
    finally:
        eccodes.codes_release(gid)
    arr = np.asarray(vals, dtype=np.float32)
    if arr.size < int(bbox_idx.max()) + 1:
        raise ValueError(f"GRIB grid too small: {arr.size}")
    out = arr[bbox_idx].astype(np.float32, copy=True)
    bad = (~np.isfinite(out)) | (np.abs(out) > 1e10)
    if bad.any():
        out[bad] = np.nan
    return out


def decode_grib_latlon(msg: bytes, bbox_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    import eccodes

    gid = eccodes.codes_new_from_message(msg)
    try:
        lats = np.asarray(eccodes.codes_get_array(gid, "latitudes"), dtype=np.float64)
        lons = np.asarray(eccodes.codes_get_array(gid, "longitudes"), dtype=np.float64)
    finally:
        eccodes.codes_release(gid)
    lons = np.where(lons > 180.0, lons - 360.0, lons)
    return lats[bbox_idx], lons[bbox_idx]


def fetch_grib_fields(
    sess: requests.Session,
    url: str,
    selectors: list[tuple[str, Any]],
    bbox_idx: np.ndarray,
) -> dict[str, np.ndarray] | None:
    idx_resp = http_get(sess, url + ".idx", timeout=20)
    if idx_resp is None or idx_resp.status_code != 200:
        return None
    rows = parse_idx(idx_resp.text)
    if not rows:
        return None
    spans: list[tuple[int, int, str]] = []
    for i, (off, var, lev) in enumerate(rows):
        end = rows[i + 1][0] - 1 if i + 1 < len(rows) else off + 4_000_000
        for key, pred in selectors:
            ok = pred(var, lev) if callable(pred) else (var == pred[0] and str(lev).startswith(pred[1]))
            if ok:
                spans.append((off, end, key))
                break
    if not spans:
        return None
    spans.sort()
    merged: list[list[Any]] = []
    for st, en, key in spans:
        if merged and st - merged[-1][1] <= 262_144:
            merged[-1][1] = max(merged[-1][1], en)
            merged[-1][2].append(key)
        else:
            merged.append([st, en, [key]])
    fields: dict[str, np.ndarray] = {}
    first_msg = None
    for st, en, keys in merged:
        rr = http_get(sess, url, timeout=40, headers={"Range": f"bytes={st}-{en}"})
        if rr is None or rr.status_code not in (200, 206):
            continue
        msgs = list(parse_grib_msgs(rr.content))
        if first_msg is None and msgs:
            first_msg = msgs[0]
        # Prefer matching by decode identity when counts differ.
        decoded = []
        for msg in msgs:
            try:
                decoded.append((msg, decode_grib_bbox(msg, bbox_idx)))
            except Exception:
                continue
        if len(decoded) == len(keys):
            for key, (_, arr) in zip(keys, decoded):
                fields.setdefault(key, arr)
        else:
            for key, (_, arr) in zip(keys, decoded):
                fields.setdefault(key, arr)
    if first_msg is not None:
        fields["_first_msg"] = first_msg  # type: ignore[assignment]
    return fields or None


def build_neighbors(grid: pd.DataFrame) -> list[list[int]]:
    rc = {(int(r), int(c)): i for i, (r, c) in enumerate(zip(grid["row_idx"], grid["col_idx"]))}
    return [
        [rc[(int(r) + dr, int(c) + dc)] for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (int(r) + dr, int(c) + dc) in rc]
        for r, c in zip(grid["row_idx"], grid["col_idx"])
    ]


def mean_csr(pix_lists: list[np.ndarray], n_pix: int):
    from scipy.sparse import csr_matrix

    rows, cols, data = [], [], []
    for i, idxs in enumerate(pix_lists):
        m = len(idxs)
        rows.append(np.full(m, i, dtype=np.int32))
        cols.append(np.asarray(idxs, dtype=np.int32))
        data.append(np.full(m, 1.0 / max(m, 1), dtype=np.float32))
    return csr_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), shape=(len(pix_lists), n_pix))


def prep_seg(pix_lists: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    flat = np.concatenate([np.asarray(x, dtype=np.int32) for x in pix_lists])
    starts = np.zeros(len(pix_lists), dtype=np.int64)
    lens = np.array([len(x) for x in pix_lists], dtype=np.int64)
    starts[1:] = np.cumsum(lens[:-1])
    return flat, starts


def recover_lag30d_last_hours(grid: pd.DataFrame) -> np.ndarray:
    """Recover frozen 1950-2021 last-tornado hours from the bundled sample fixture."""
    sample = pd.read_parquet(REPO_ROOT / "examples" / "sample_features.parquet")
    ref_ts = pd.Timestamp("2025-03-15 21:00:00", tz="UTC")
    sub = sample[pd.to_datetime(sample["valid_time_utc"], utc=True) == ref_ts].copy()
    sub = sub.set_index(sub["cell_id"].astype(str)).reindex(grid["cell_id"].astype(str))
    days = np.expm1(sub["b_lag30d_log_days_cell"].to_numpy(dtype=np.float64))
    last = ref_ts - pd.to_timedelta(days, unit="D")
    epoch = pd.Timestamp("1950-01-01 00:00:00", tz="UTC")
    return ((last - epoch).total_seconds() / 3600.0).to_numpy(dtype=np.float64)


def choose_valid_hour(sess: requests.Session, forced: pd.Timestamp | None) -> pd.Timestamp:
    if forced is not None:
        return forced.floor("h")
    now = pd.Timestamp(dt.datetime.now(dt.timezone.utc)).floor("h")
    for back in (0, 1, 2):
        ts = now - pd.Timedelta(hours=back)
        url = f"{HRRR_S3}/hrrr.{ts:%Y%m%d}/conus/hrrr.t{ts:%H}z.wrfsfcf00.grib2.idx"
        r = http_get(sess, url, timeout=15)
        if r is not None and r.status_code == 200:
            return ts
    return now - pd.Timedelta(hours=2)


# ---------------------------------------------------------------------------
# Live fetchers
# ---------------------------------------------------------------------------

def fetch_asos(sess: requests.Session, stations: list[str], end_utc: pd.Timestamp) -> pd.DataFrame:
    start = end_utc - pd.Timedelta(hours=24)
    params = [
        ("station", ",".join(stations)),
        ("data", "tmpf"), ("data", "dwpf"), ("data", "relh"),
        ("data", "drct"), ("data", "sknt"), ("data", "p01i"),
        ("data", "alti"), ("data", "mslp"),
        ("year1", start.year), ("month1", start.month), ("day1", start.day),
        ("hour1", start.hour), ("minute1", 0),
        ("year2", end_utc.year), ("month2", end_utc.month), ("day2", end_utc.day),
        ("hour2", end_utc.hour), ("minute2", 59),
        ("tz", "UTC"), ("format", "onlycomma"),
        ("latlon", "no"), ("elev", "no"),
        ("missing", "M"), ("trace", "T"),
        ("direct", "no"), ("report_type", "3"),
    ]
    r = None
    last_exc: Exception | None = None
    for attempt in range(4):
        try:
            r = sess.get(IEM_ASOS_URL, params=params, timeout=45)
            r.raise_for_status()
            break
        except Exception as exc:
            last_exc = exc
            time.sleep(0.8 * (attempt + 1))
            r = None
    if r is None:
        raise RuntimeError(f"IEM ASOS request failed: {last_exc}")
    df = pd.read_csv(io.StringIO(r.text), na_values=["M", "null", ""], low_memory=False)
    if df.empty:
        raise RuntimeError("IEM ASOS returned no rows")
    df["valid"] = pd.to_datetime(df["valid"], utc=True, errors="coerce")
    df = df[df["valid"].notna()].copy()
    df["p01i"] = df["p01i"].replace("T", 0.001)
    for col in ("tmpf", "dwpf", "relh", "drct", "sknt", "alti", "mslp", "p01i"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["hour_utc"] = df["valid"].dt.ceil("1h")
    df = df.sort_values("valid").drop_duplicates(["station", "hour_utc"], keep="last")
    return df


def asos_to_cube(df: pd.DataFrame, stations: list[str], hours: pd.DatetimeIndex) -> np.ndarray:
    cube = np.full((len(hours), len(stations), len(ASOS_VARS)), np.nan, dtype=np.float32)
    stn_idx = {s: i for i, s in enumerate(stations)}
    for stn, g in df.groupby("station"):
        if stn not in stn_idx:
            continue
        g = g.set_index("hour_utc").reindex(hours)
        temp_c = ((g["tmpf"] - 32.0) * (5.0 / 9.0)).clip(-35.0, 50.0)
        dwp_c = ((g["dwpf"] - 32.0) * (5.0 / 9.0)).clip(-40.0, 35.0)
        both = temp_c.notna() & dwp_c.notna()
        dwp_c = dwp_c.where(~both, np.minimum(dwp_c, temp_c))
        depress = (temp_c - dwp_c).clip(0.0, 50.0)
        relh = g["relh"].clip(0.0, 100.0)
        es = 6.112 * np.exp(17.67 * temp_c / (temp_c + 243.5))
        ev = 6.112 * np.exp(17.67 * dwp_c / (dwp_c + 243.5))
        relh = relh.where(relh.notna(), (100.0 * ev / es).clip(0.0, 100.0))
        alti = (g["alti"] * 33.8638866667).clip(930.0, 1065.0)
        mslp = g["mslp"].clip(930.0, 1065.0)
        pres = alti.where(alti.notna(), mslp)
        sknt = g["sknt"].clip(0.0, 120.0)
        drct = g["drct"].clip(0.0, 360.0)
        wspd = sknt * 0.514444
        calm = sknt == 0
        rad = np.deg2rad(drct)
        u = np.where(calm, 0.0, -wspd * np.sin(rad))
        v = np.where(calm, 0.0, -wspd * np.cos(rad))
        u = pd.Series(u, index=hours).where(calm | (drct.notna() & sknt.notna()), np.nan)
        v = pd.Series(v, index=hours).where(calm | (drct.notna() & sknt.notna()), np.nan)
        p01 = (g["p01i"].fillna(0.0) * 25.4).clip(0.0, 150.0)
        p01 = p01.where(temp_c.notna() | dwp_c.notna(), np.nan)
        q = (0.622 * ev / (pres - 0.378 * ev)).clip(0.0, 0.04)
        t_k = temp_c + 273.15
        theta = t_k * (1000.0 / pres) ** 0.2854
        theta_e = (theta * np.exp((2.5e6 * q) / (1005.7 * t_k))).clip(220.0, 400.0)
        block = pd.DataFrame({
            "temp_c": temp_c, "dwp_c": dwp_c, "depress_c": depress, "relh": relh,
            "pres_hpa": pres, "u_ms": u, "v_ms": v, "wspd_ms": wspd,
            "p01i_mm": p01, "theta_e_k": theta_e,
        }).ffill(limit=2)
        cube[:, stn_idx[stn], :] = block[ASOS_VARS].to_numpy(dtype=np.float32)
    return cube


def fetch_warnings(sess: requests.Session, end_utc: pd.Timestamp):
    import geopandas as gpd

    sts = end_utc - pd.Timedelta(hours=24)
    params = [
        ("location_group", "states"),
        *[("states", st) for st in CORRIDOR_STATES],
        ("sts", sts.strftime("%Y-%m-%dT%H:%MZ")),
        ("ets", (end_utc + pd.Timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%MZ")),
        ("accept", "shapefile"),
        ("limitps", "yes"),
        ("phenomena", "TO"),
        ("phenomena", "SV"),
        ("significance", "W"),
    ]
    r = None
    last_exc: Exception | None = None
    for attempt in range(4):
        try:
            r = sess.get(IEM_WATCHWARN_URL, params=params, timeout=45)
            r.raise_for_status()
            break
        except Exception as exc:
            last_exc = exc
            time.sleep(0.8 * (attempt + 1))
            r = None
    if r is None:
        raise RuntimeError(f"IEM watch/warn request failed: {last_exc}")
    if len(r.content) < 100:
        return gpd.GeoDataFrame()
    with tempfile.TemporaryDirectory() as td:
        with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
            zf.extractall(td)
        shps = list(Path(td).glob("*.shp"))
        if not shps:
            return gpd.GeoDataFrame()
        gdf = gpd.read_file(shps[0])
    return gdf


def fetch_hrrr_f00(sess: requests.Session, ts: pd.Timestamp, bbox_idx: np.ndarray) -> dict[str, np.ndarray] | None:
    url = f"{HRRR_S3}/hrrr.{ts:%Y%m%d}/conus/hrrr.t{ts:%H}z.wrfsfcf00.grib2"
    selectors = [(f"{v}:{l}", (v, l)) for v, l in HRRR_F00_WANT]
    return fetch_grib_fields(sess, url, selectors, bbox_idx)


def fetch_hrrr_uh(sess: requests.Session, ts: pd.Timestamp, bbox_idx: np.ndarray) -> dict[str, dict[str, np.ndarray] | None]:
    run = ts - pd.Timedelta(hours=2)
    out: dict[str, dict[str, np.ndarray] | None] = {}
    wants = {
        4: [
            ("REFC", lambda v, l: v == "REFC"),
            ("MAXUVV", lambda v, l: v == "MAXUVV"),
            ("UH25", lambda v, l: v == "MXUPHL" and "5000-2000" in l),
            ("UH02", lambda v, l: v == "MXUPHL" and "2000-0" in l),
            ("USTM", lambda v, l: v == "USTM"),
            ("VSTM", lambda v, l: v == "VSTM"),
        ],
        6: [
            ("REFC", lambda v, l: v == "REFC"),
            ("UH25", lambda v, l: v == "MXUPHL" and "5000-2000" in l),
            ("UH02", lambda v, l: v == "MXUPHL" and "2000-0" in l),
        ],
        8: [
            ("REFC", lambda v, l: v == "REFC"),
            ("UH25", lambda v, l: v == "MXUPHL" and "5000-2000" in l),
            ("UH02", lambda v, l: v == "MXUPHL" and "2000-0" in l),
        ],
    }
    def _one(fhr: int, selectors):
        url = f"{HRRR_S3}/hrrr.{run:%Y%m%d}/conus/hrrr.t{run:%H}z.wrfsfcf{fhr:02d}.grib2"
        return f"f{fhr:02d}", fetch_grib_fields(session(), url, selectors, bbox_idx)

    with ThreadPoolExecutor(max_workers=3) as ex:
        for key, fields in ex.map(lambda kv: _one(*kv), wants.items()):
            out[key] = fields
    return out


def fetch_hrrr_srh(sess: requests.Session, ts: pd.Timestamp, bbox_idx: np.ndarray) -> dict[str, Any] | None:
    nat = f"{HRRR_S3}/hrrr.{ts:%Y%m%d}/conus/hrrr.t{ts:%H}z.wrfnatf00.grib2"
    sfc = f"{HRRR_S3}/hrrr.{ts:%Y%m%d}/conus/hrrr.t{ts:%H}z.wrfsfcf00.grib2"
    nat_sel = []
    for lv in range(1, 11):
        nat_sel.append((f"U{lv}", lambda v, l, lv=lv: v == "UGRD" and l.startswith(f"{lv} hybrid")))
        nat_sel.append((f"V{lv}", lambda v, l, lv=lv: v == "VGRD" and l.startswith(f"{lv} hybrid")))
        nat_sel.append((f"H{lv}", lambda v, l, lv=lv: v == "HGT" and l.startswith(f"{lv} hybrid")))
    nat_sel.append(("HSFC", lambda v, l: v == "HGT" and l.startswith("surface")))
    nat_sel.append(("USTM", lambda v, l: v == "USTM"))
    nat_sel.append(("VSTM", lambda v, l: v == "VSTM"))
    sfc_sel = [
        ("HLCY1", lambda v, l: v == "HLCY" and l.startswith("1000-0")),
        ("HLCY3", lambda v, l: v == "HLCY" and l.startswith("3000-0")),
        ("USTM", lambda v, l: v == "USTM"),
        ("VSTM", lambda v, l: v == "VSTM"),
    ]
    nat_f = fetch_grib_fields(sess, nat, nat_sel, bbox_idx)
    sfc_f = fetch_grib_fields(sess, sfc, sfc_sel, bbox_idx)
    if nat_f is None:
        return None
    return {"nat": nat_f, "sfc": sfc_f or {}}


def _mrms_latest_key(sess: requests.Session, product: str, target: pd.Timestamp, max_age_min: int = 25) -> str | None:
    cands: list[tuple[pd.Timestamp, str]] = []
    for day in {target.strftime("%Y%m%d"), (target - pd.Timedelta(days=1)).strftime("%Y%m%d")}:
        for key in list_s3_keys(sess, MRMS_S3, f"CONUS/{product}/{day}/", max_pages=3):
            stamp = key.rsplit("_", 1)[-1].replace(".grib2.gz", "")
            try:
                t = pd.Timestamp(pd.to_datetime(stamp, format="%Y%m%d-%H%M%S"), tz="UTC")
            except Exception:
                continue
            cands.append((t, key))
    best = None
    for t, k in cands:
        if t <= target and (best is None or t > best[0]):
            best = (t, k)
    if best is None or (target - best[0]) > pd.Timedelta(minutes=max_age_min):
        return None
    return best[1]


def decode_mrms_crop(sess: requests.Session, key: str) -> tuple[np.ndarray, float, float, float, float] | None:
    import eccodes

    r = http_get(sess, f"{MRMS_S3}/{key}", timeout=40)
    if r is None or r.status_code != 200:
        return None
    raw = gzip.decompress(r.content)
    mid = eccodes.codes_new_from_message(raw)
    try:
        ni = eccodes.codes_get(mid, "Ni")
        nj = eccodes.codes_get(mid, "Nj")
        lat0 = eccodes.codes_get(mid, "latitudeOfFirstGridPointInDegrees")
        lon0 = eccodes.codes_get(mid, "longitudeOfFirstGridPointInDegrees")
        di = eccodes.codes_get(mid, "iDirectionIncrementInDegrees")
        dj = eccodes.codes_get(mid, "jDirectionIncrementInDegrees")
        vals = eccodes.codes_get_values(mid).reshape(nj, ni)
    finally:
        eccodes.codes_release(mid)
    lat_min, lat_max = 26.5, 39.5
    lon_min_360, lon_max_360 = 263.0, 282.0
    r0 = max(0, int(np.floor((lat0 - lat_max) / dj)))
    r1 = min(nj, int(np.ceil((lat0 - lat_min) / dj)) + 1)
    c0 = max(0, int(np.floor((lon_min_360 - lon0) / di)))
    c1 = min(ni, int(np.ceil((lon_max_360 - lon0) / di)) + 1)
    crop = vals[r0:r1, c0:c1].astype(np.float32, copy=True)
    return crop, float(lat0 - r0 * dj), float(lon0 + c0 * di), float(di), float(dj)


def fetch_mrms(sess: requests.Session, ts: pd.Timestamp) -> dict[str, Any]:
    slots = {
        "ll30_t": ("RotationTrack30min_00.50", ts),
        "ll60_t": ("RotationTrack60min_00.50", ts),
        "ml30_t": ("RotationTrackML30min_00.50", ts),
        "ml60_t": ("RotationTrackML60min_00.50", ts),
        "ll30_m30": ("RotationTrack30min_00.50", ts - pd.Timedelta(minutes=30)),
        "ml30_m30": ("RotationTrackML30min_00.50", ts - pd.Timedelta(minutes=30)),
        "refc": ("MergedReflectivityQCComposite_00.50", ts),
    }
    out: dict[str, Any] = {}
    for name, (prod, tgt) in slots.items():
        key = _mrms_latest_key(sess, prod, tgt)
        out[name] = decode_mrms_crop(sess, key) if key else None
    return out


def _glm_unpack(ds) -> np.ndarray:
    raw = ds[:]
    uns = ds.attrs.get("_Unsigned", b"false")
    uns = (uns.decode() if isinstance(uns, bytes) else str(np.ravel(uns)[0])).lower() == "true"
    if uns and raw.dtype == np.int16:
        raw = raw.astype(np.uint16)
    elif uns and raw.dtype == np.int8:
        raw = raw.astype(np.uint8)
    a = raw.astype(np.float64)
    sf = ds.attrs.get("scale_factor")
    ao = ds.attrs.get("add_offset")
    if sf is not None:
        a = a * float(np.ravel(sf)[0])
    if ao is not None:
        a = a + float(np.ravel(ao)[0])
    return a


_GLM_TLS = threading.local()


def _glm_session() -> requests.Session:
    sess = getattr(_GLM_TLS, "sess", None)
    if sess is None:
        sess = session()
        _GLM_TLS.sess = sess
    return sess


def download_glm_file(base: str, key: str) -> tuple[str, bytes] | None:
    r = http_get(_glm_session(), base.rstrip("/") + "/" + key.lstrip("/"), timeout=20)
    if r is None or r.status_code != 200:
        return None
    return key, r.content


def decode_glm_file(key: str, content: bytes) -> np.ndarray | None:
    import h5py
    import re

    m = re.search(r"_s(\d{13})", key)
    if not m:
        return None
    t0 = pd.Timestamp(pd.to_datetime(m.group(1)[:13], format="%Y%j%H%M%S"), tz="UTC")
    with h5py.File(io.BytesIO(content), "r") as f:
        if "flash_lat" not in f or f["flash_lat"].shape[0] == 0:
            return np.zeros((0, 5), dtype=np.float64)
        lat = f["flash_lat"][:].astype(np.float32)
        lon = f["flash_lon"][:].astype(np.float32)
        qf = f["flash_quality_flag"][:]
        tt = _glm_unpack(f["flash_time_offset_of_first_event"])
        en = _glm_unpack(f["flash_energy"])
        ar = _glm_unpack(f["flash_area"])
    sec = (t0 - pd.Timestamp("2000-01-01", tz="UTC")).total_seconds() + tt
    msk = (lat >= 26.5) & (lat <= 39.5) & (lon >= -97.0) & (lon <= -78.0) & (qf == 0)
    return np.column_stack([sec[msk], lat[msk], lon[msk], en[msk], ar[msk]]).astype(np.float64)


def fetch_glm(sess: requests.Session, ts: pd.Timestamp) -> np.ndarray | None:
    # Jump / previous-hour features need [t-2h, t); user asked for last 60 min as the live window.
    keys: list[tuple[str, str]] = []
    for base in (GOES19_S3, GOES16_S3):
        hour_keys = []
        # Valid hour t uses flashes in [t-2h, t): clock hours t-2 and t-1.
        for back in (1, 2):
            c = ts - pd.Timedelta(hours=back)
            prefix = f"GLM-L2-LCFA/{c:%Y}/{c:%j}/{c:%H}/"
            hour_keys.extend([(base, k) for k in list_s3_keys(sess, base, prefix, max_pages=3)])
        if hour_keys:
            keys = hour_keys
            break
    if not keys:
        return None
    payloads: list[tuple[str, bytes]] = []
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(download_glm_file, base, key) for base, key in keys]
        for fut in as_completed(futs):
            item = fut.result()
            if item is not None:
                payloads.append(item)
    if len(payloads) < max(1, int(0.5 * len(keys))):
        return None
    flashes = []
    for key, content in payloads:
        arr = decode_glm_file(key, content)
        if arr is not None and len(arr):
            flashes.append(arr)
    if not flashes:
        return np.zeros((0, 5), dtype=np.float64)
    F = np.concatenate(flashes, axis=0)
    tsec = (ts - pd.Timestamp("2000-01-01", tz="UTC")).total_seconds()
    F[:, 0] = F[:, 0] - tsec
    return F[(F[:, 0] < 0) & (F[:, 0] >= -7200)]


# ---------------------------------------------------------------------------
# Feature builders
# ---------------------------------------------------------------------------

def idw_slice(cube: np.ndarray, weights: np.ndarray, hour_i: int, var_i: int) -> np.ndarray:
    z = cube[hour_i, :, var_i]
    mask = np.isfinite(z).astype(np.float32)
    z0 = np.nan_to_num(z, nan=0.0)
    num = weights @ z0
    den = weights @ mask
    return np.where(den > 1e-6, num / np.maximum(den, 1e-6), np.nan).astype(np.float32)


def build_p1a_features(grid: pd.DataFrame, cube: np.ndarray, hours: pd.DatetimeIndex, idw: dict[str, Any], ts: pd.Timestamp) -> np.ndarray:
    hour_i = {h: i for i, h in enumerate(hours)}
    W = {k[2:] if k.startswith("W_") else k: idw[k] for k in idw if str(k).startswith("W_")}
    var_idx = {v: i for i, v in enumerate(ASOS_VARS)}
    X = np.full((N_CELLS, len(P1A_NAMES)), np.nan, dtype=np.float32)
    col = {n: i for i, n in enumerate(P1A_NAMES)}
    doy = float(ts.dayofyear)
    hr = float(ts.hour)
    X[:, col["doy_sin"]] = np.sin(2.0 * np.pi * doy / 365.25)
    X[:, col["doy_cos"]] = np.cos(2.0 * np.pi * doy / 365.25)
    X[:, col["hour_sin"]] = np.sin(2.0 * np.pi * hr / 24.0)
    X[:, col["hour_cos"]] = np.cos(2.0 * np.pi * hr / 24.0)
    for c in TERRAIN_COLS:
        X[:, col[c]] = grid[c].to_numpy(dtype=np.float32)

    cache: dict[tuple[str, int, str], np.ndarray] = {}

    def sl(probe: str, lag: int, var: str) -> np.ndarray:
        key = (probe, lag, var)
        if key not in cache:
            tlag = ts - pd.Timedelta(hours=lag)
            hi = hour_i.get(tlag)
            if hi is None:
                cache[key] = np.full(N_CELLS, np.nan, dtype=np.float32)
            else:
                cache[key] = idw_slice(cube, W[probe], hi, var_idx[var])
        return cache[key]

    for v in LOCAL_LAG0_VARS:
        X[:, col[f"loc_L0_{v}"]] = sl("local", 0, v)
    for lag in (1, 3, 6):
        for v in LOCAL_LAG_OTHER_VARS:
            X[:, col[f"loc_L{lag}_{v}"]] = sl("local", lag, v)
    for v in ["pres_hpa", "temp_c", "dwp_c", "depress_c", "theta_e_k", "v_ms", "wspd_ms"]:
        X[:, col[f"loc_d3h_{v}"]] = sl("local", 0, v) - sl("local", 3, v)
        X[:, col[f"loc_d6h_{v}"]] = sl("local", 0, v) - sl("local", 6, v)
    p3 = np.zeros(N_CELLS, dtype=np.float32)
    for lg in (0, 1, 2):
        p3 += np.nan_to_num(sl("local", lg, "p01i_mm"), nan=0.0)
    p6 = p3.copy()
    for lg in (3, 4, 5):
        p6 += np.nan_to_num(sl("local", lg, "p01i_mm"), nan=0.0)
    X[:, col["loc_precip_sum3h"]] = p3
    X[:, col["loc_precip_sum6h"]] = p6
    X[:, col["loc_lcl_proxy_m"]] = 125.0 * sl("local", 0, "depress_c")
    for p in UP_NEAR_PROBES:
        for lag in (0, 1, 3, 6):
            for v in UP_NEAR_VARS:
                X[:, col[f"{p}_L{lag}_{v}"]] = sl(p, lag, v)
    for p in UP_FAR_PROBES:
        for lag in (0, 3, 6):
            for v in UP_FAR_VARS:
                X[:, col[f"{p}_L{lag}_{v}"]] = sl(p, lag, v)

    p_loc = sl("local", 0, "pres_hpa")
    te_loc = sl("local", 0, "theta_e_k")
    dw_loc = sl("local", 0, "dwp_c")
    t_loc = sl("local", 0, "temp_c")
    u_loc = sl("local", 0, "u_ms")
    v_loc = sl("local", 0, "v_ms")
    X[:, col["grad_pres_loc_minus_W120"]] = p_loc - sl("W120", 0, "pres_hpa")
    X[:, col["grad_pres_loc_minus_W240"]] = p_loc - sl("W240", 0, "pres_hpa")
    X[:, col["grad_pres_loc_minus_SW120"]] = p_loc - sl("SW120", 0, "pres_hpa")
    X[:, col["grad_pres_loc_minus_SW240"]] = p_loc - sl("SW240", 0, "pres_hpa")
    X[:, col["grad_pres_loc_minus_S120"]] = p_loc - sl("S120", 0, "pres_hpa")
    X[:, col["grad_thetae_W120_minus_loc"]] = sl("W120", 0, "theta_e_k") - te_loc
    X[:, col["grad_thetae_SW120_minus_loc"]] = sl("SW120", 0, "theta_e_k") - te_loc
    X[:, col["grad_thetae_S120_minus_loc"]] = sl("S120", 0, "theta_e_k") - te_loc
    X[:, col["grad_thetae_S240_minus_loc"]] = sl("S240", 0, "theta_e_k") - te_loc
    X[:, col["grad_dwp_W120_minus_loc"]] = sl("W120", 0, "dwp_c") - dw_loc
    X[:, col["grad_dwp_SW120_minus_loc"]] = sl("SW120", 0, "dwp_c") - dw_loc
    X[:, col["grad_dwp_S120_minus_loc"]] = sl("S120", 0, "dwp_c") - dw_loc
    X[:, col["grad_temp_W120_minus_loc"]] = sl("W120", 0, "temp_c") - t_loc
    X[:, col["grad_temp_W240_minus_loc"]] = sl("W240", 0, "temp_c") - t_loc
    X[:, col["moisture_adv_proxy"]] = -(u_loc * (dw_loc - sl("W120", 0, "dwp_c")) + v_loc * (dw_loc - sl("S120", 0, "dwp_c"))) / 120.0
    X[:, col["thetae_adv_proxy"]] = -(u_loc * (te_loc - sl("W120", 0, "theta_e_k")) + v_loc * (te_loc - sl("S120", 0, "theta_e_k"))) / 120.0
    X[:, col["convergence_proxy"]] = ((sl("W120", 0, "u_ms") - u_loc) + (sl("S120", 0, "v_ms") - v_loc)) / 120.0
    X[:, col["wind_veer_proxy"]] = v_loc * sl("W120", 0, "u_ms") - u_loc * sl("W120", 0, "v_ms")
    X[:, col["isallobaric_loc_minus_W120_3h"]] = (p_loc - sl("local", 3, "pres_hpa")) - (sl("W120", 0, "pres_hpa") - sl("W120", 3, "pres_hpa"))
    return X


def aggregate_hrrr_f00(fields: dict[str, np.ndarray], lookup: dict[str, Any]) -> np.ndarray:
    local_pix = [np.asarray(x, dtype=np.int32) for x in lookup["local_pix"].tolist()]
    up_pix = {p: [np.asarray(x, dtype=np.int32) for x in lookup[f"up_{p}"].tolist()] for p in UP_PROBES}
    n_pix = len(lookup["bbox_idx"])
    Ml = mean_csr(local_pix, n_pix)
    M_up = {p: mean_csr(up_pix[p], n_pix) for p in UP_PROBES}
    flat_l, st_l = prep_seg(local_pix)
    filled = {}
    for k in HRRR_F00_KEYS:
        arr = fields.get(k)
        if arr is None:
            filled[k] = np.full(n_pix, np.nan, dtype=np.float32)
        else:
            a = arr.astype(np.float32, copy=True)
            a[~np.isfinite(a)] = 0.0
            filled[k] = a
    sbcape = filled["CAPE:surface"]
    sbcin = filled["CIN:surface"]
    mlcape = filled["CAPE:90-0 mb above ground"]
    mlcin = filled["CIN:90-0 mb above ground"]
    mucape = filled["CAPE:255-0 mb above ground"]
    mucin = filled["CIN:255-0 mb above ground"]
    srh1 = filled["HLCY:1000-0 m above ground"]
    srh3 = filled["HLCY:3000-0 m above ground"]
    sh1 = np.hypot(filled["VUCSH:0-1000 m above ground"], filled["VVCSH:0-1000 m above ground"])
    sh6 = np.hypot(filled["VUCSH:0-6000 m above ground"], filled["VVCSH:0-6000 m above ground"])
    lftx = filled["LFTX:500-1000 mb"]
    pwat = filled["PWAT:entire atmosphere"]
    hpbl = filled["HPBL:surface"]
    refc = filled["REFC:entire atmosphere"]
    lcl = 125.0 * np.maximum(filled["TMP:2 m above ground"] - filled["DPT:2 m above ground"], 0.0)
    lcl_term = np.where(lcl <= 1000.0, 1.0, np.clip((2000.0 - lcl) / 1000.0, 0.0, 1.0)).astype(np.float32)
    sh6_term = np.where(sh6 < 12.5, 0.0, np.minimum(sh6 / 20.0, 1.5)).astype(np.float32)
    cin_term = np.where(mlcin >= -50.0, 1.0, np.clip((200.0 + mlcin) / 150.0, 0.0, 1.0)).astype(np.float32)
    stp = (mlcape / 1500.0) * (np.maximum(srh1, 0.0) / 150.0) * sh6_term * lcl_term * cin_term
    ehi1 = (sbcape * srh1) / 160000.0
    cape_sh6 = (sbcape * sh6) / 1000.0
    out = np.empty((N_CELLS, len(HRRR_F00_NAMES)), dtype=np.float32)
    mean_stack = np.column_stack([
        sbcape, mlcape, mucape, sbcin, mlcin, mucin,
        srh1, srh3, sh1, sh6, lftx, pwat, hpbl, lcl, refc, stp,
    ]).astype(np.float32, copy=False)
    out[:, :16] = Ml @ mean_stack
    max_stack = np.column_stack([
        sbcape, mlcape, mucape, mlcin, srh1, srh3, sh1, sh6, refc, stp, ehi1, cape_sh6
    ]).astype(np.float32, copy=False)
    mx = np.maximum.reduceat(max_stack[flat_l], st_l, axis=0)
    out[:, 16:24] = mx[:, :8]
    out[:, 24] = np.minimum.reduceat(lftx[flat_l], st_l)
    out[:, 25] = np.minimum.reduceat(lcl[flat_l], st_l)
    out[:, 26] = mx[:, 8]
    p90 = np.empty(N_CELLS, dtype=np.float32)
    for i, idxs in enumerate(local_pix):
        p90[i] = np.percentile(refc[idxs], 90)
    out[:, 27] = p90
    rf_flags = np.column_stack([(refc >= 35.0), (refc >= 45.0), (refc >= 50.0)]).astype(np.float32)
    out[:, 28:31] = Ml @ rf_flags
    out[:, 31:34] = mx[:, 9:12]
    base_col = 34
    up_mean_mat = np.column_stack([mlcape, sh1, sh6, pwat, (refc >= 40.0).astype(np.float32)]).astype(np.float32, copy=False)
    up_max_mat = np.column_stack([mlcin, srh1, srh3, refc, stp]).astype(np.float32, copy=False)
    for pi, pname in enumerate(UP_PROBES):
        c0 = base_col + pi * len(HRRR_F00_UP_VARS)
        um = M_up[pname] @ up_mean_mat
        fu, su = prep_seg(up_pix[pname])
        ux = np.maximum.reduceat(up_max_mat[fu], su, axis=0)
        ulcl = np.minimum.reduceat(lcl[fu], su)
        out[:, c0 + 0] = um[:, 0]
        out[:, c0 + 1] = ux[:, 0]
        out[:, c0 + 2] = ux[:, 1]
        out[:, c0 + 3] = ux[:, 2]
        out[:, c0 + 4] = um[:, 1]
        out[:, c0 + 5] = um[:, 2]
        out[:, c0 + 6] = ulcl
        out[:, c0 + 7] = ux[:, 3]
        out[:, c0 + 8] = um[:, 4]
        out[:, c0 + 9] = ux[:, 4]
        out[:, c0 + 10] = um[:, 3]
    return out


def _cell_p90(arr: np.ndarray, local_pix: list[np.ndarray]) -> np.ndarray:
    out = np.empty(N_CELLS, dtype=np.float32)
    for i, idx in enumerate(local_pix):
        v = arr[idx]
        out[i] = np.nan if np.isnan(v).all() else np.nanpercentile(v, 90)
    return out


def aggregate_uh(uh_fields: dict[str, dict[str, np.ndarray] | None], lookup: dict[str, Any], nbrs: list[list[int]]) -> np.ndarray:
    local_pix = [np.asarray(x, dtype=np.int32) for x in lookup["local_pix"].tolist()]
    n_pix = len(lookup["bbox_idx"])
    Ml = mean_csr(local_pix, n_pix)
    flat_l, st_l = prep_seg(local_pix)
    seg_up = {p: prep_seg([np.asarray(x, dtype=np.int32) for x in lookup[f"up_{p}"].tolist()]) for p in UP_PROBES}
    out = np.full((N_CELLS, len(UH_NAMES)), np.nan, dtype=np.float32)

    def seg_max(arr, flat, st):
        v = np.where(np.isfinite(arr), arr, -1e9).astype(np.float32)
        m = np.maximum.reduceat(v[flat], st)
        return np.where(m < -1e8, np.nan, m).astype(np.float32)

    f4 = uh_fields.get("f04") or {}
    f6 = uh_fields.get("f06") or {}
    f8 = uh_fields.get("f08") or {}
    if f4:
        if "UH25" in f4:
            a = np.maximum(np.nan_to_num(f4["UH25"], nan=0.0), 0.0).astype(np.float32)
            out[:, 0] = seg_max(a, flat_l, st_l)
            out[:, 1] = _cell_p90(a, local_pix)
            out[:, 2] = Ml @ a
            out[:, 3] = Ml @ (a >= 25.0).astype(np.float32)
            out[:, 4] = Ml @ (a >= 75.0).astype(np.float32)
            for j, p in enumerate(UP_PROBES):
                fp, sp = seg_up[p]
                out[:, 31 + j] = seg_max(a, fp, sp)
        if "UH02" in f4:
            a = np.maximum(np.nan_to_num(f4["UH02"], nan=0.0), 0.0).astype(np.float32)
            out[:, 5] = seg_max(a, flat_l, st_l)
            out[:, 6] = _cell_p90(a, local_pix)
            out[:, 7] = Ml @ (a >= 10.0).astype(np.float32)
            out[:, 8] = Ml @ (a >= 30.0).astype(np.float32)
            for j, p in enumerate(["W120", "SW120", "S120"]):
                fp, sp = seg_up[p]
                out[:, 43 + j] = seg_max(a, fp, sp)
        if "MAXUVV" in f4:
            out[:, 9] = seg_max(np.nan_to_num(f4["MAXUVV"], nan=0.0), flat_l, st_l)
        if "REFC" in f4:
            a = np.nan_to_num(f4["REFC"], nan=-20.0).astype(np.float32)
            out[:, 10] = seg_max(a, flat_l, st_l)
            out[:, 11] = Ml @ (a >= 40.0).astype(np.float32)
            for j, p in enumerate(["W120", "SW120", "S120"]):
                fp, sp = seg_up[p]
                out[:, 46 + j] = seg_max(a, fp, sp)
        if "USTM" in f4 and "VSTM" in f4:
            u = np.nan_to_num(f4["USTM"], nan=0.0).astype(np.float32)
            v = np.nan_to_num(f4["VSTM"], nan=0.0).astype(np.float32)
            out[:, 12] = Ml @ u
            out[:, 13] = Ml @ v
            out[:, 14] = np.hypot(out[:, 12], out[:, 13])
    if f6:
        if "UH25" in f6:
            a = np.maximum(np.nan_to_num(f6["UH25"], nan=0.0), 0.0).astype(np.float32)
            out[:, 15] = seg_max(a, flat_l, st_l)
            out[:, 16] = _cell_p90(a, local_pix)
        if "UH02" in f6:
            a = np.maximum(np.nan_to_num(f6["UH02"], nan=0.0), 0.0).astype(np.float32)
            out[:, 17] = seg_max(a, flat_l, st_l)
        if "REFC" in f6:
            a = np.nan_to_num(f6["REFC"], nan=-20.0).astype(np.float32)
            out[:, 18] = seg_max(a, flat_l, st_l)
            out[:, 19] = Ml @ (a >= 40.0).astype(np.float32)
    if f8:
        if "UH25" in f8:
            a = np.maximum(np.nan_to_num(f8["UH25"], nan=0.0), 0.0).astype(np.float32)
            out[:, 20] = seg_max(a, flat_l, st_l)
            out[:, 21] = _cell_p90(a, local_pix)
        if "UH02" in f8:
            a = np.maximum(np.nan_to_num(f8["UH02"], nan=0.0), 0.0).astype(np.float32)
            out[:, 22] = seg_max(a, flat_l, st_l)
        if "REFC" in f8:
            a = np.nan_to_num(f8["REFC"], nan=-20.0).astype(np.float32)
            out[:, 23] = seg_max(a, flat_l, st_l)
            out[:, 24] = Ml @ (a >= 40.0).astype(np.float32)
    u25_stack = np.stack([out[:, 0], out[:, 15], out[:, 20]], axis=1)
    if np.isfinite(u25_stack).any():
        out[:, 25] = np.nanmax(u25_stack, axis=1)
        out[:, 26] = np.nanmean(u25_stack, axis=1)
        out[:, 27] = np.nansum(u25_stack >= 25.0, axis=1)
        u25_pix = []
        for fd in (f4, f6, f8):
            if fd and "UH25" in fd:
                u25_pix.append(np.maximum(np.nan_to_num(fd["UH25"], nan=0.0), 0.0))
        if u25_pix:
            umax_p = np.max(np.stack(u25_pix, axis=0), axis=0)
            for j, p in enumerate(UP_PROBES):
                fp, sp = seg_up[p]
                out[:, 37 + j] = seg_max(umax_p, fp, sp)
    u02_stack = np.stack([out[:, 5], out[:, 17], out[:, 22]], axis=1)
    if np.isfinite(u02_stack).any():
        out[:, 28] = np.nanmax(u02_stack, axis=1)
        out[:, 29] = np.nanmean(u02_stack, axis=1)
    rc_stack = np.stack([out[:, 10], out[:, 18], out[:, 23]], axis=1)
    if np.isfinite(rc_stack).any():
        out[:, 30] = np.nanmax(rc_stack, axis=1)
    for src_c, dst_c in [(0, 49), (25, 50), (5, 51), (28, 52), (10, 53)]:
        col = out[:, src_c]
        if np.isfinite(col).any():
            out[:, dst_c] = [np.nanmax(col[n]) if np.isfinite(col[n]).any() else np.nan for n in nbrs]
    return out


def _interp_profile(prof: np.ndarray, agl: np.ndarray, z_top: float):
    L = prof.shape[0]
    below = agl < z_top
    k_last = np.clip(below.sum(axis=0) - 1, 0, L - 2)
    cols = np.arange(prof.shape[1])
    z0 = agl[k_last, cols]
    z1 = agl[k_last + 1, cols]
    p0 = prof[k_last, cols]
    p1 = prof[k_last + 1, cols]
    w = (z_top - z0) / np.maximum(z1 - z0, 1e-3)
    return k_last, p0 + w * (p1 - p0)


def _srh_to(u, v, agl, cu, cv, z_top):
    k_last, utop = _interp_profile(u, agl, z_top)
    _, vtop = _interp_profile(v, agl, z_top)
    L, n = u.shape
    srh = np.zeros(n)
    for k in range(L - 1):
        incr = (u[k + 1] - cu) * (v[k] - cv) - (u[k] - cu) * (v[k + 1] - cv)
        srh += np.where(k < k_last, incr, 0.0)
    cols = np.arange(n)
    uk = u[k_last, cols]
    vk = v[k_last, cols]
    srh += (utop - cu) * (vk - cv) - (uk - cu) * (vtop - cv)
    return srh, utop, vtop


def srh_pixel_fields(bundle: dict[str, Any], bbox_idx: np.ndarray) -> dict[str, np.ndarray] | None:
    nat = bundle["nat"]
    sfc = bundle.get("sfc") or {}
    try:
        u = np.stack([nat[f"U{k}"] for k in range(1, 11)]).astype(np.float64)
        v = np.stack([nat[f"V{k}"] for k in range(1, 11)]).astype(np.float64)
        h = np.stack([nat[f"H{k}"] for k in range(1, 11)]).astype(np.float64)
    except KeyError:
        return None
    hsfc = nat.get("HSFC")
    if hsfc is None:
        hsfc = h[0] - 10.0
    agl = h - hsfc[None, :]
    cu = nat.get("USTM", sfc.get("USTM"))
    cv = nat.get("VSTM", sfc.get("VSTM"))
    if cu is None or cv is None:
        return None
    cu = np.nan_to_num(cu.astype(np.float64), nan=0.0)
    cv = np.nan_to_num(cv.astype(np.float64), nan=0.0)
    srh05, u500, v500 = _srh_to(u, v, agl, cu, cv, 500.0)
    srh01, u1000, v1000 = _srh_to(u, v, agl, cu, cv, 1000.0)
    shr05 = np.hypot(u500 - u[0], v500 - v[0])
    shr01 = np.hypot(u1000 - u[0], v1000 - v[0])
    ang0 = np.arctan2(u[0], v[0])
    ang5 = np.arctan2(u500, v500)
    veer05 = (np.degrees(ang5 - ang0) + 180.0) % 360.0 - 180.0
    hlcy3 = sfc.get("HLCY3")
    if hlcy3 is None:
        hlcy3 = np.full(u.shape[1], np.nan, dtype=np.float32)
    first = nat.get("_first_msg")
    lat = lon = None
    if first is not None:
        try:
            lat, lon = decode_grib_latlon(first, bbox_idx)
        except Exception:
            lat = lon = None
    return {
        "srh05": srh05.astype(np.float32),
        "srh01": srh01.astype(np.float32),
        "srh03_hrrr": np.asarray(hlcy3, dtype=np.float32),
        "shr05": shr05.astype(np.float32),
        "shr01": shr01.astype(np.float32),
        "veer05": veer05.astype(np.float32),
        "ustm": cu.astype(np.float32),
        "vstm": cv.astype(np.float32),
        "lat": lat,
        "lon": lon,
    }


def aggregate_srh(px_now: dict[str, np.ndarray] | None, px_prev: dict[str, np.ndarray] | None, lookup: dict[str, Any], grid: pd.DataFrame, nbrs: list[list[int]]) -> np.ndarray:
    from pyproj import Transformer
    from scipy.spatial import cKDTree

    out = np.full((N_CELLS, len(SRH_NAMES)), np.nan, dtype=np.float32)
    if px_now is None:
        out[:, -1] = 0.0
        return out
    local = [np.asarray(x, dtype=np.int32) for x in lookup["local_pix"].tolist()]

    def stats(a, idx):
        v = a[idx]
        v = v[np.isfinite(v)]
        if v.size == 0:
            return np.nan, np.nan, np.nan, np.nan
        return float(v.mean()), float(v.max()), float(np.percentile(v, 90)), float(v.min())

    srh05 = px_now["srh05"]
    srh01 = px_now["srh01"]
    srh03 = px_now["srh03_hrrr"]
    lm = np.zeros(N_CELLS)
    l01 = np.zeros(N_CELLS)
    l03 = np.zeros(N_CELLS)
    for i, idx in enumerate(local):
        m, mx, p90, mn = stats(srh05, idx)
        out[i, 0:4] = (m, mx, p90, mn)
        lm[i] = m
        m1, mx1, _, _ = stats(srh01, idx)
        out[i, 4] = m1
        out[i, 5] = mx1
        l01[i] = m1
        m3, mx3, _, _ = stats(srh03, idx)
        out[i, 6] = m3
        out[i, 7] = mx3
        l03[i] = m3
        out[i, 10], out[i, 11], _, _ = stats(px_now["shr05"], idx)
        out[i, 12], _, _, _ = stats(px_now["shr01"], idx)
        out[i, 14], _, _, _ = stats(px_now["veer05"], idx)
        out[i, 15], _, _, _ = stats(px_now["ustm"], idx)
        out[i, 16], _, _, _ = stats(px_now["vstm"], idx)
    out[:, 8] = lm / (np.abs(l01) + 25.0)
    out[:, 9] = lm / (np.abs(l03) + 50.0)
    out[:, 13] = out[:, 10] / (out[:, 12] + 1.0)
    if px_now.get("lat") is not None and px_now.get("lon") is not None:
        tf = Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True)
        bx, by = tf.transform(px_now["lon"], px_now["lat"])
        tree = cKDTree(np.column_stack([bx, by]))
        cx = grid["x_center_m"].to_numpy()
        cy = grid["y_center_m"].to_numpy()
        for i in range(N_CELLS):
            cu = out[i, 15]
            cv = out[i, 16]
            if not (np.isfinite(cu) and np.isfinite(cv)):
                continue
            for tag, mult, cols in (("up1", -3600.0, (17, 18)), ("up2", -7200.0, (19, 20)), ("dn1", 3600.0, (23,))):
                idx = np.asarray(tree.query_ball_point([cx[i] + mult * cu, cy[i] + mult * cv], r=28_000.0), dtype=np.int32)
                if idx.size == 0:
                    continue
                m, mx, _, _ = stats(srh05, idx)
                out[i, cols[0]] = m
                if len(cols) > 1:
                    out[i, cols[1]] = mx
                if tag == "up1":
                    m1, _, _, _ = stats(srh01, idx)
                    out[i, 21] = m1
                    out[i, 22] = m / (abs(m1) + 25.0)
    for i in range(N_CELLS):
        out[i, 24] = np.nanmax(out[nbrs[i], 1])
        out[i, 25] = np.nanmax(out[nbrs[i], 8])
    if px_prev is not None:
        for i, idx in enumerate(local):
            m, _, _, _ = stats(px_prev["srh05"], idx)
            out[i, 27] = m
        out[:, 26] = out[:, 0] - out[:, 27]
    out[:, 28] = 1.0
    return out


def _box_stats(crop, lat0, lon0, di, dj, lon, lat, hr, hc, pct=95):
    nj, ni = crop.shape
    lon360 = np.where(lon < 0, lon + 360.0, lon)
    rr = np.rint((lat0 - lat) / dj).astype(int)
    cc = np.rint((lon360 - lon0) / di).astype(int)
    mx = np.zeros(len(lon))
    pc = np.zeros(len(lon))
    f4 = np.zeros(len(lon))
    f8 = np.zeros(len(lon))
    mn = np.zeros(len(lon))
    for i in range(len(lon)):
        sub = crop[max(0, rr[i] - hr):min(nj, rr[i] + hr + 1), max(0, cc[i] - hc):min(ni, cc[i] + hc + 1)]
        v = sub[sub > -90.0]
        if v.size == 0:
            continue
        mx[i] = v.max()
        pc[i] = np.percentile(v, pct)
        f4[i] = np.mean(v >= 4.0)
        f8[i] = np.mean(v >= 8.0)
        mn[i] = np.mean(np.maximum(v, 0.0))
    return mx, pc, f4, f8, mn


def aggregate_mrms(mrms: dict[str, Any], grid: pd.DataFrame, nbrs: list[list[int]], ustm: np.ndarray, vstm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from pyproj import Transformer

    out = np.full((N_CELLS, len(MRMS_NAMES)), np.nan, dtype=np.float32)
    refc_cell = np.full(N_CELLS, np.nan, dtype=np.float32)
    clon = grid["center_lon"].to_numpy()
    clat = grid["center_lat"].to_numpy()
    if mrms.get("refc") is not None:
        mx, _, _, _, _ = _box_stats(*mrms["refc"], clon, clat, 36, 42)
        refc_cell = mx.astype(np.float32)
    if not (mrms.get("ll30_t") and mrms.get("ll60_t") and mrms.get("ml60_t")):
        out[:, -1] = 0.0
        return out, refc_cell
    o = np.zeros((N_CELLS, len(MRMS_NAMES)))
    mx, pc, _, _, _ = _box_stats(*mrms["ll30_t"], clon, clat, 36, 42)
    o[:, 0] = mx
    o[:, 1] = pc
    mx60, pc60, f4, f8, _ = _box_stats(*mrms["ll60_t"], clon, clat, 36, 42)
    o[:, 2] = mx60
    o[:, 3] = pc60
    o[:, 7] = f4
    o[:, 8] = f8
    if mrms.get("ml30_t") is not None:
        o[:, 4] = _box_stats(*mrms["ml30_t"], clon, clat, 36, 42)[0]
    mmx, mpc, mf4, _, _ = _box_stats(*mrms["ml60_t"], clon, clat, 36, 42)
    o[:, 5] = mmx
    o[:, 6] = mpc
    o[:, 9] = mf4
    o[:, 10] = (o[:, 0] - _box_stats(*mrms["ll30_m30"], clon, clat, 36, 42)[0]) if mrms.get("ll30_m30") else np.nan
    o[:, 11] = (o[:, 4] - _box_stats(*mrms["ml30_m30"], clon, clat, 36, 42)[0]) if (mrms.get("ml30_m30") and mrms.get("ml30_t")) else np.nan
    tf_inv = Transformer.from_crs("EPSG:5070", "EPSG:4326", always_xy=True)
    cx = grid["x_center_m"].to_numpy()
    cy = grid["y_center_m"].to_numpy()
    cu = np.nan_to_num(ustm, nan=0.0)
    cv = np.nan_to_num(vstm, nan=0.0)
    for mult, tag in ((-3600.0, "up1"), (-7200.0, "up2"), (3600.0, "dn1")):
        lon, lat = tf_inv.transform(cx + mult * cu, cy + mult * cv)
        a_mx, _, _, _, a_mn = _box_stats(*mrms["ll60_t"], lon, lat, 50, 60)
        if tag == "up1":
            o[:, 12] = a_mx
            o[:, 13] = a_mn
            o[:, 15] = _box_stats(*mrms["ml60_t"], lon, lat, 50, 60)[0]
        elif tag == "up2":
            o[:, 14] = a_mx
        else:
            o[:, 16] = a_mx
    for i in range(N_CELLS):
        o[i, 17] = o[nbrs[i], 2].max()
        o[i, 18] = o[nbrs[i], 5].max()
    o[:, 19] = 1.0
    return o.astype(np.float32), refc_cell


def aggregate_glm(flashes: np.ndarray | None, grid: pd.DataFrame, nbrs: list[list[int]], ustm: np.ndarray, vstm: np.ndarray) -> np.ndarray:
    from pyproj import Transformer
    from scipy.spatial import cKDTree

    out = np.full((N_CELLS, len(GLM_NAMES)), np.nan, dtype=np.float32)
    if flashes is None:
        out[:, -1] = 0.0
        return out
    o = np.zeros((N_CELLS, len(GLM_NAMES)), dtype=np.float64)
    cx = grid["x_center_m"].to_numpy()
    cy = grid["y_center_m"].to_numpy()
    if len(flashes):
        tf = Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True)
        fx, fy = tf.transform(flashes[:, 2], flashes[:, 1])
        tree = cKDTree(np.column_stack([fx, fy]))
        sec = flashes[:, 0]
        en = flashes[:, 3]
        ar = flashes[:, 4]
        w15 = sec >= -900
        w60 = sec >= -3600
        wp = sec < -3600
        for i in range(N_CELLS):
            cu = ustm[i] if np.isfinite(ustm[i]) else 0.0
            cv = vstm[i] if np.isfinite(vstm[i]) else 0.0
            idx = np.asarray(tree.query_ball_point([cx[i], cy[i]], r=20_000.0), dtype=np.int64)
            if idx.size:
                o[i, 0] = w15[idx].sum()
                o[i, 1] = w60[idx].sum()
                o[i, 2] = wp[idx].sum()
                o[i, 6] = np.log1p(en[idx][w60[idx]].sum() * 1e12)
                o[i, 7] = ar[idx][w60[idx]].mean() / 1e6 if w60[idx].any() else 0.0
                o[i, 8] = np.log1p(en[idx][w60[idx]].max() * 1e15) if w60[idx].any() else 0.0
            for tag, mult, cols in (("up1", -3600.0, (9, 10, 11)), ("up2", -7200.0, (12,))):
                j = np.asarray(tree.query_ball_point([cx[i] + mult * cu, cy[i] + mult * cv], r=28_000.0), dtype=np.int64)
                if j.size:
                    o[i, cols[0]] = w60[j].sum()
                    if tag == "up1":
                        o[i, 10] = w15[j].sum()
                        o[i, 11] = w60[j].sum() - wp[j].sum()
    o[:, 3] = o[:, 1] - o[:, 2]
    o[:, 4] = o[:, 0] - (o[:, 1] - o[:, 0]) / 3.0
    o[:, 5] = o[:, 1] / (o[:, 2] + 1.0)
    o[:, 15] = np.log1p(o[:, 1])
    o[:, 16] = 1.0
    for i in range(N_CELLS):
        o[i, 13] = o[nbrs[i], 1].max()
        o[i, 14] = o[nbrs[i], 3].max()
    return o.astype(np.float32)


def _parse_iem_ts(series: pd.Series) -> pd.Series:
    st = series.astype(str).str.strip()
    ts = pd.to_datetime(st, format="%Y%m%d%H%M", utc=True, errors="coerce")
    if ts.isna().mean() > 0.2:
        ts = pd.to_datetime(st, utc=True, errors="coerce")
    return ts


def build_warning_features(gdf, grid: pd.DataFrame, grid_gdf, nbrs: list[list[int]], ts: pd.Timestamp) -> tuple[np.ndarray, pd.DataFrame]:
    import geopandas as gpd

    W = np.zeros((N_CELLS, len(WARN_NAMES)), dtype=np.float32)
    empty_ev = pd.DataFrame(columns=["phen", "ts_issue", "x_km", "y_km"])
    if gdf is None or len(gdf) == 0:
        W[:, 20:24] = 500.0
        W[:, 24:27] = np.log1p(24.0 * 365.0 * 3.0)
        return W, empty_ev
    wwa = gdf.copy()
    if wwa.crs is None:
        wwa = wwa.set_crs("EPSG:4326")
    wwa = wwa.to_crs("EPSG:5070")
    phen_col = "PHENOM" if "PHENOM" in wwa.columns else ("phenomena" if "phenomena" in wwa.columns else None)
    if phen_col is None:
        W[:, 20:24] = 500.0
        W[:, 24:27] = np.log1p(24.0 * 365.0 * 3.0)
        return W, empty_ev
    wwa["phen"] = wwa[phen_col].astype(str).str.upper()
    iss_col = "ISSUED" if "ISSUED" in wwa.columns else "utc_issue"
    exp_col = "EXPIRED" if "EXPIRED" in wwa.columns else "utc_expire"
    wwa["ts_issue"] = _parse_iem_ts(wwa[iss_col])
    wwa["ts_expire"] = _parse_iem_ts(wwa[exp_col])
    wwa = wwa[wwa["ts_issue"].notna() & wwa["ts_expire"].notna() & (wwa["ts_issue"] <= ts)].copy()
    if wwa.empty:
        W[:, 20:24] = 500.0
        W[:, 24:27] = np.log1p(24.0 * 365.0 * 3.0)
        return W, empty_ev
    ded_cols = [c for c in ("WFO", "PHENOM", "EVENTID", "ts_issue") if c in wwa.columns]
    if ded_cols:
        wwa = wwa.drop_duplicates(subset=ded_cols).reset_index(drop=True)
    if "EMERGENC" in wwa.columns:
        wwa["is_emerg"] = wwa["EMERGENC"].astype(str).str.upper().isin(["1", "T", "TRUE", "Y", "YES"]).astype(np.int8)
    else:
        wwa["is_emerg"] = np.int8(0)
    if "TORNADO" in wwa.columns:
        wwa["is_obs_tor"] = wwa["TORNADO"].astype(str).str.upper().str.contains("OBSERVED", na=False).astype(np.int8)
    else:
        wwa["is_obs_tor"] = np.int8(0)
    cents = wwa.geometry.centroid
    wwa["x_km"] = (cents.x / 1000.0).astype(np.float32)
    wwa["y_km"] = (cents.y / 1000.0).astype(np.float32)
    wwa["ev_uid"] = np.arange(len(wwa), dtype=np.int32)
    cid_map = {c: i for i, c in enumerate(grid["cell_id"].astype(str))}
    hits = gpd.sjoin(wwa[["ev_uid", "geometry"]], grid_gdf[["cell_id", "geometry"]], how="inner", predicate="intersects")
    hits["ci"] = hits["cell_id"].astype(str).map(cid_map)
    hits = hits[hits["ci"].notna()]
    cell_x = grid["x_center_m"].to_numpy() / 1000.0
    cell_y = grid["y_center_m"].to_numpy() / 1000.0
    t_hr = ts.timestamp() / 3600.0
    last_to = np.full(N_CELLS, -1e9)
    last_sv = np.full(N_CELLS, -1e9)
    to_act = np.zeros(N_CELLS)
    sv_act = np.zeros(N_CELLS)
    to_obs = np.zeros(N_CELLS)
    to_em = np.zeros(N_CELLS)
    to_1 = np.zeros(N_CELLS)
    to_3 = np.zeros(N_CELLS)
    to_6 = np.zeros(N_CELLS)
    to_24 = np.zeros(N_CELLS)
    sv_1 = np.zeros(N_CELLS)
    sv_3 = np.zeros(N_CELLS)
    sv_6 = np.zeros(N_CELLS)
    reg_to_act = 0.0
    reg_to_3 = 0.0
    reg_sv_3 = 0.0
    for _, ev in wwa.iterrows():
        iss = ev["ts_issue"].timestamp() / 3600.0
        exp = ev["ts_expire"].timestamp() / 3600.0
        age = t_hr - iss
        cells = hits.loc[hits["ev_uid"] == ev["ev_uid"], "ci"].astype(int).to_numpy()
        is_to = ev["phen"] == "TO"
        if cells.size:
            if is_to:
                last_to[cells] = np.maximum(last_to[cells], iss)
            else:
                last_sv[cells] = np.maximum(last_sv[cells], iss)
            if is_to:
                to_24[cells] += 1
                if age <= 6:
                    to_6[cells] += 1
                if age <= 3:
                    to_3[cells] += 1
                    reg_to_3 += 1
                if age <= 1:
                    to_1[cells] += 1
                if exp >= t_hr:
                    to_act[cells] += 1
                    reg_to_act += 1
                    if ev["is_obs_tor"]:
                        to_obs[cells] += 1
                    if ev["is_emerg"]:
                        to_em[cells] += 1
            else:
                if age <= 6:
                    sv_6[cells] += 1
                if age <= 3:
                    sv_3[cells] += 1
                    reg_sv_3 += 1
                if age <= 1:
                    sv_1[cells] += 1
                if exp >= t_hr:
                    sv_act[cells] += 1
    dx = wwa["x_km"].to_numpy()[None, :] - cell_x[:, None]
    dy = wwa["y_km"].to_numpy()[None, :] - cell_y[:, None]
    dist = np.hypot(dx, dy)
    is_up = (dist >= 25.0) & (dist <= 300.0) & (dx <= 35.0) & (dy <= 60.0)
    age = t_hr - (wwa["ts_issue"].astype("int64") / 1e9 / 3600.0).to_numpy()
    is_to = (wwa["phen"] == "TO").to_numpy()
    is_sv = (wwa["phen"] == "SV").to_numpy()
    W[:, 0] = to_act
    W[:, 1] = sv_act
    W[:, 2] = to_obs
    W[:, 3] = to_em
    W[:, 4] = to_1
    W[:, 5] = to_3
    W[:, 6] = to_6
    W[:, 7] = to_24
    W[:, 8] = np.array([to_3[n].sum() for n in nbrs])
    W[:, 9] = np.array([to_6[n].sum() for n in nbrs])
    W[:, 10] = sv_1
    W[:, 11] = sv_3
    W[:, 12] = sv_6
    W[:, 13] = (is_up & is_to[None, :] & (age <= 1)[None, :]).sum(axis=1)
    W[:, 14] = (is_up & is_to[None, :] & (age <= 3)[None, :]).sum(axis=1)
    W[:, 15] = (is_up & is_to[None, :] & (age <= 6)[None, :]).sum(axis=1)
    W[:, 16] = (is_up & is_to[None, :]).sum(axis=1)
    W[:, 17] = (is_up & is_sv[None, :] & (age <= 1)[None, :]).sum(axis=1)
    W[:, 18] = (is_up & is_sv[None, :] & (age <= 3)[None, :]).sum(axis=1)
    W[:, 19] = (is_up & is_sv[None, :] & (age <= 6)[None, :]).sum(axis=1)
    d_to_3 = np.full(N_CELLS, 500.0)
    d_to_6 = np.full(N_CELLS, 500.0)
    d_to_24 = np.full(N_CELLS, 500.0)
    d_sv_3 = np.full(N_CELLS, 500.0)
    if is_to.any():
        d_to_24 = np.clip(dist[:, is_to].min(axis=1), 0.0, 500.0)
    m6 = is_to & (age <= 6)
    if m6.any():
        d_to_6 = np.clip(dist[:, m6].min(axis=1), 0.0, 500.0)
    m3 = is_to & (age <= 3)
    if m3.any():
        d_to_3 = np.clip(dist[:, m3].min(axis=1), 0.0, 500.0)
    ms = is_sv & (age <= 3)
    if ms.any():
        d_sv_3 = np.clip(dist[:, ms].min(axis=1), 0.0, 500.0)
    W[:, 20] = d_to_3
    W[:, 21] = d_to_6
    W[:, 22] = d_to_24
    W[:, 23] = d_sv_3
    hr_to = np.where(last_to < -1e8, 24.0 * 365.0 * 3.0, np.clip(t_hr - last_to, 0.05, 24.0 * 365.0 * 3.0))
    hr_sv = np.where(last_sv < -1e8, 24.0 * 365.0 * 3.0, np.clip(t_hr - last_sv, 0.05, 24.0 * 365.0 * 3.0))
    W[:, 24] = np.log1p(hr_to)
    W[:, 25] = np.log1p(np.array([hr_to[n].min() for n in nbrs]))
    W[:, 26] = np.log1p(hr_sv)
    W[:, 27] = reg_to_act
    W[:, 28] = reg_to_3
    W[:, 29] = reg_sv_3
    ev = wwa[["phen", "ts_issue", "x_km", "y_km"]].copy()
    return W.astype(np.float32), ev


def build_block_a(df: pd.DataFrame) -> np.ndarray:
    def c(n):
        return df[n].to_numpy(dtype=np.float32)

    mlcape = np.clip(c("h_mlcape_mean"), 0, 10000)
    sbcape = np.clip(c("h_sbcape_mean"), 0, 10000)
    mlcin = np.abs(np.clip(c("h_mlcin_mean"), -1000, 0))
    sbcin = np.abs(np.clip(c("h_sbcin_mean"), -1000, 0))
    sh1 = np.clip(c("h_sh1_mean"), 0, 80)
    sh6 = np.clip(c("h_sh6_mean"), 0, 100)
    srh1_m = np.clip(c("h_srh1_mean"), -500, 1500)
    srh1_x = np.clip(c("h_srh1_max"), 0, 2000)
    srh3_x = np.clip(np.abs(c("h_srh3_max")), 0, 2500)
    lcl_min = np.clip(c("h_lcl_min"), 10, 6000)
    pwat = np.clip(c("h_pwat_mean"), 0, 90)
    refc = np.clip(c("h_refc_max"), 0, 80)
    up_refc = np.clip(c("h_up_max_refc"), 0, 80)
    stp = np.clip(c("h_stp_max"), 0, 25)
    up_stp = np.clip(c("h_up_max_stp"), 0, 25)
    up_srh1 = np.clip(c("h_up_max_srh1"), 0, 2000)
    up_mlcape = np.fmax(np.fmax(c("h_W120_mlcape_mean"), c("h_SW120_mlcape_mean")), c("h_S120_mlcape_mean"))
    up_mlcape = np.clip(up_mlcape, 0, 10000)
    up_pwat = np.fmax(np.fmax(c("h_W120_pwat_mean"), c("h_SW120_pwat_mean")), c("h_S120_pwat_mean"))
    dwp = c("loc_L0_dwp_c")
    thetae = c("loc_L0_theta_e_k")
    s120_v = c("S120_L0_v_ms")
    dp3 = -c("loc_d3h_pres_hpa")
    dp6 = -c("loc_d6h_pres_hpa")
    depress = np.clip(c("loc_L0_depress_c"), 0, 35)
    wspd = np.clip(c("loc_L0_wspd_ms"), 0, 50)
    feats = [
        mlcape / (mlcin + 10.0),
        sbcape / (sbcin + 10.0),
        sh1 / (sh6 + 1.0),
        srh1_x / (srh3_x + 10.0),
        mlcape * sh6 / 1000.0,
        mlcape * srh1_x / 10000.0,
        dwp / (lcl_min / 100.0 + 1.0),
        thetae * s120_v / 100.0,
        up_stp / (stp + 0.1),
        up_stp - stp,
        up_mlcape / (mlcape + 50.0),
        up_srh1 / (srh1_x + 20.0),
        up_refc / (refc + 5.0),
        refc * stp / 50.0,
        up_refc * up_stp / 50.0,
        refc * srh1_x / 1000.0,
        stp * pwat / 30.0,
        dp3 * sh6 / 10.0,
        dp6 * srh1_x / 100.0,
        srh1_x * s120_v / 100.0,
        lcl_min * depress / 1000.0,
        (sbcape * srh1_m) / 160000.0,
        (mlcape / 1500.0) * ((2000.0 - np.clip(lcl_min, 1000.0, 2000.0)) / 1000.0) * (srh1_x / 150.0) * np.clip(sh6 / 20.0, 0.0, 1.5),
        sbcape - mlcape,
        mlcin - sbcin,
        up_pwat - pwat,
        wspd * dp3,
        up_stp / (mlcin + 15.0),
    ]
    return np.nan_to_num(np.column_stack(feats), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def build_block_b(grid: pd.DataFrame, tables: dict[str, Any], ts: pd.Timestamp, last_hr: np.ndarray, nbrs: list[list[int]]) -> np.ndarray:
    b = tables["block_b_priors_2021"].set_index(tables["block_b_priors_2021"]["cell_id"].astype(str)).reindex(grid["cell_id"].astype(str))
    doy = tables["block_b_doy_2021"]
    mo = int(ts.month)
    qt = (mo - 1) // 3
    B = np.zeros((N_CELLS, len(BLOCK_B_NAMES)), dtype=np.float32)
    for i, name in enumerate(BLOCK_B_NAMES[:6]):
        B[:, i] = b[name].to_numpy(dtype=np.float32)
    B[:, 6] = doy["b_eb_rate_month"][mo - 1]
    B[:, 7] = doy["b_eb_rate_qtr"][qt]
    for i, name in enumerate(BLOCK_B_NAMES[8:15], start=8):
        B[:, i] = b[name].to_numpy(dtype=np.float32)
    epoch = pd.Timestamp("1950-01-01 00:00:00", tz="UTC")
    t_hr = (ts - epoch).total_seconds() / 3600.0
    d_cell = np.where(last_hr < -1e8, 365.0 * 75.0, np.clip((t_hr - last_hr) / 24.0, 30.0, 365.0 * 75.0))
    d_3x3 = np.array([d_cell[n].min() for n in nbrs])
    B[:, 15] = np.log1p(d_cell)
    B[:, 16] = np.log1p(d_3x3)
    return B


def build_bdoy(tables: dict[str, Any], ts: pd.Timestamp, hrrr: np.ndarray) -> np.ndarray:
    d = tables["block_b_doy_2021"]
    doy0 = int(np.clip(ts.dayofyear - 1, 0, 365))
    is_day = 1 if 12 <= ts.hour < 24 else 0
    F = np.zeros((N_CELLS, len(BDOY_NAMES)), dtype=np.float32)
    F[:, 0] = d["bdoy_eb_cell"][doy0]
    F[:, 1] = d["bdoy_eb_3x3"][doy0]
    F[:, 2] = d["bdoy_eb_regional"][doy0]
    F[:, 3] = d["bdoy_eb_cell_ef2"][doy0]
    F[:, 4] = np.sin(4.0 * np.pi * float(ts.dayofyear) / 365.25)
    F[:, 5] = np.cos(4.0 * np.pi * float(ts.dayofyear) / 365.25)
    F[:, 6] = d["bdoy_eb_cell_dn_day"][doy0] if is_day else d["bdoy_eb_cell_dn_night"][doy0]
    F[:, 7] = d["bdoy_eb_reg_dn_day"][doy0] if is_day else d["bdoy_eb_reg_dn_night"][doy0]
    F[:, 8] = d["bdoy_dn_night_frac"][doy0]
    i_stp = HRRR_F00_NAMES.index("h_stp_max")
    i_srh = HRRR_F00_NAMES.index("h_srh1_max")
    F[:, 9] = hrrr[:, i_stp] - float(d["climo_doy_stp"][doy0])
    F[:, 10] = hrrr[:, i_srh] - float(d["climo_doy_srh1"][doy0])
    return F


def build_stage2(hrrr: np.ndarray, uh: np.ndarray, warn: np.ndarray, ev: pd.DataFrame, grid: pd.DataFrame, ts: pd.Timestamp) -> np.ndarray:
    from scipy.spatial import cKDTree
    from scipy.stats import rankdata

    F = np.full((N_CELLS, len(STAGE2_INT) + len(STAGE2_ADV) + len(STAGE2_ADV_W) + len(STAGE2_REL)), np.nan, dtype=np.float32)
    h = {n: i for i, n in enumerate(HRRR_F00_NAMES)}
    u = {n: i for i, n in enumerate(UH_NAMES)}
    w = {n: i for i, n in enumerate(WARN_NAMES)}
    stp_v = np.maximum(np.nan_to_num(hrrr[:, h["h_stp_max"]], nan=0.0), 0.0)
    srh1_v = np.maximum(np.nan_to_num(hrrr[:, h["h_srh1_max"]], nan=0.0), 0.0)
    uh25f = np.maximum(uh[:, u["uh25_f04_max"]], 0.0)
    uh2516 = np.maximum(uh[:, u["uh25_16_max"]], 0.0)
    uh02f = np.maximum(uh[:, u["uh02_f04_max"]], 0.0)
    refc0 = hrrr[:, h["h_refc_max"]]
    refc4 = uh[:, u["refc_f04_max"]]
    refc6 = uh[:, u["refc_f06_max"]]
    F[:, 0] = uh25f * stp_v
    F[:, 1] = uh2516 * stp_v
    F[:, 2] = uh25f * srh1_v / 100.0
    F[:, 3] = uh02f * stp_v
    F[:, 4] = uh02f * srh1_v / 100.0
    F[:, 5] = uh25f * np.maximum(np.nan_to_num(refc4, nan=-20.0) - 35.0, 0.0) / 10.0
    F[:, 6] = refc4 - refc0
    F[:, 7] = refc6 - refc4
    F[:, 8] = np.log1p(uh2516)

    cell_x = grid["x_center_m"].to_numpy(dtype=np.float64) / 1000.0
    cell_y = grid["y_center_m"].to_numpy(dtype=np.float64) / 1000.0
    tree = cKDTree(np.column_stack([cell_x, cell_y]))
    ustm = uh[:, u["ustm_f04_mean"]].astype(np.float64)
    vstm = uh[:, u["vstm_f04_mean"]].astype(np.float64)
    bad = (~np.isfinite(ustm)) | (~np.isfinite(vstm))
    ustm = np.where(bad, 12.0, ustm)
    vstm = np.where(bad, 8.0, vstm)
    spd = np.hypot(ustm, vstm)
    scale = np.where(spd < 5.0, 5.0 / np.maximum(spd, 0.1), np.where(spd > 35.0, 35.0 / spd, 1.0))
    u_kmh = np.where(spd < 0.1, 12.0 * 3.6, ustm * scale * 3.6)
    v_kmh = np.where(spd < 0.1, 8.0 * 3.6, vstm * scale * 3.6)
    extras, _ = engineer_hrrr_extras(hrrr[None, :, :], HRRR_F00_NAMES)
    # engineer extras already computed by caller; keep local copies of needed fields
    adv_fields = [
        hrrr[:, h["h_stp_max"]], hrrr[:, h["h_srh1_max"]], hrrr[:, h["h_srh3_max"]],
        hrrr[:, h["h_mlcape_mean"]], hrrr[:, h["h_refc_max"]], hrrr[:, h["h_refc_frac45"]],
        uh[:, u["uh25_f04_max"]], uh[:, u["uh02_f04_max"]], uh[:, u["uh25_16_max"]], uh[:, u["refc_f04_max"]],
    ]
    dts = [1.0, 2.0, 3.0, 4.0, 6.0]
    nn_idx = []
    nn_ok = []
    for dti in dts:
        qx = cell_x - u_kmh * dti
        qy = cell_y - v_kmh * dti
        dist, idx = tree.query(np.column_stack([qx, qy]), workers=1)
        nn_idx.append(idx)
        nn_ok.append(dist <= 65.0)
    c0 = len(STAGE2_INT)
    for fi, arr in enumerate(adv_fields):
        vals = np.stack([np.where(nn_ok[di], arr[nn_idx[di]], np.nan) for di in range(len(dts))], axis=0)
        bc = c0 + fi * 4
        F[:, bc + 0] = np.nanmax(vals[:2], axis=0)
        F[:, bc + 1] = np.nanmax(vals, axis=0)
        F[:, bc + 2] = vals[1]
        F[:, bc + 3] = vals[3]
    c_w = c0 + len(STAGE2_ADV)
    F[:, c_w:c_w + 7] = [0.0, 0.0, 500.0, 0.0, 0.0, 500.0, 500.0]
    if ev is not None and len(ev):
        t_hr = ts.timestamp() / 3600.0
        iss = ev["ts_issue"].astype("int64").to_numpy() / 1e9 / 3600.0
        age = t_hr - iss
        keep = (age >= 0) & (age <= 6.0)
        if keep.any():
            ev_x = ev["x_km"].to_numpy()[keep]
            ev_y = ev["y_km"].to_numpy()[keep]
            to_m = (ev["phen"].to_numpy()[keep] == "TO")
            sv_m = (ev["phen"].to_numpy()[keep] == "SV")
            age_k = age[keep]
            sm_len = np.hypot(u_kmh, v_kmh)
            ux_hat = u_kmh / sm_len
            vy_hat = v_kmh / sm_len
            dx = cell_x[:, None] - ev_x[None, :]
            dy = cell_y[:, None] - ev_y[None, :]
            along = dx * ux_hat[:, None] + dy * vy_hat[:, None]
            cross = np.abs(-dx * vy_hat[:, None] + dy * ux_hat[:, None])
            in_c12 = (along >= -20.0) & (along <= sm_len[:, None] * 2.5 + 40.0) & (cross <= 65.0)
            in_c16 = (along >= -20.0) & (along <= sm_len[:, None] * 6.5 + 40.0) & (cross <= 85.0)
            ag3 = (age_k <= 3.0)[None, :]
            F[:, c_w + 0] = (in_c12 & to_m[None, :] & ag3).sum(axis=1)
            F[:, c_w + 1] = (in_c16 & to_m[None, :]).sum(axis=1)
            F[:, c_w + 3] = (in_c12 & sv_m[None, :] & ag3).sum(axis=1)
            F[:, c_w + 4] = (in_c16 & sv_m[None, :]).sum(axis=1)
            m_to_up = to_m[None, :] & ag3 & (along >= -25.0)
            if m_to_up.any():
                eff_d = np.where(m_to_up, np.hypot(np.maximum(along, 0.0), 1.8 * cross), 500.0)
                best_j = np.argmin(eff_d, axis=1)
                row_i = np.arange(N_CELLS)
                best_d = eff_d[row_i, best_j]
                F[:, c_w + 2] = np.clip(best_d, 0.0, 500.0)
                valid = best_d < 499.0
                F[:, c_w + 5] = np.where(valid, np.clip(along[row_i, best_j], -25.0, 500.0), 500.0)
                F[:, c_w + 6] = np.where(valid, np.clip(cross[row_i, best_j], 0.0, 500.0), 500.0)
    rel_src = [
        hrrr[:, h["h_stp_max"]], hrrr[:, h["h_srh1_max"]], hrrr[:, h["h_srh3_max"]],
        hrrr[:, h["h_mlcape_mean"]], hrrr[:, h["h_refc_max"]],
        uh[:, u["uh25_f04_max"]], uh[:, u["uh02_f04_max"]], uh[:, u["uh25_16_max"]],
        uh[:, u["uvv_f04_max"]], warn[:, w["w_to_cnt_3h_cell"]],
    ]
    c_rel = c_w + len(STAGE2_ADV_W)
    for fi, row in enumerate(rel_src):
        bc = c_rel + fi * 3
        a = row.astype(np.float64)
        fin = np.isfinite(a)
        if fin.sum() < 10:
            continue
        vals = a[fin]
        mu = vals.mean()
        sd = vals.std()
        F[:, bc + 0] = a - mu
        F[:, bc + 1] = (a - mu) / (sd + 1e-4)
        pct = np.full(N_CELLS, np.nan, np.float32)
        pct[fin] = (rankdata(vals, method="average") - 0.5) / fin.sum()
        F[:, bc + 2] = pct
    del extras
    return F


def apply_platt(p: np.ndarray, a: float, b: float) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    z = np.clip(a * np.log(p / (1.0 - p)) + b, -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)


def score_gate(gate: dict[str, Any], X: np.ndarray) -> float:
    raw = gate["lgb"].predict_proba(X)[:, 1]
    a, b = gate["platt"]
    cal = apply_platt(raw, float(a), float(b))
    return float(np.nanmax(cal))


def write_heatmap(path: Path, grid_gdf, p12: np.ndarray, p16: np.ndarray, ts: pd.Timestamp) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    gdf = grid_gdf.copy()
    gdf["p_1_2h"] = p12
    gdf["p_1_6h"] = p16
    vmax = max(0.02, float(np.nanmax([np.nanmax(p12), np.nanmax(p16)])))
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 7.2), dpi=150)
    cmap = plt.get_cmap("YlOrRd")
    norm = Normalize(vmin=0.0, vmax=vmax)
    titles = [("1–2 hour tornado probability", "p_1_2h"), ("1–6 hour tornado probability", "p_1_6h")]
    states = None
    states_path = REPO_ROOT / "data" / "static" / "target_states_5070.geojson"
    if states_path.exists():
        import geopandas as gpd
        states = gpd.read_file(states_path).to_crs("EPSG:4326")
    for ax, (title, col) in zip(axes, titles):
        gdf.plot(column=col, ax=ax, cmap=cmap, norm=norm, edgecolor="#475569", linewidth=0.28)
        if states is not None:
            states.boundary.plot(ax=ax, color="#0f172a", linewidth=0.9)
        ax.set_title(title, fontsize=12, pad=8)
        ax.set_axis_off()
        ax.set_aspect("equal")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cax = fig.add_axes([0.92, 0.18, 0.018, 0.62])
    fig.colorbar(sm, cax=cax, label="Calibrated probability")
    local = ts.tz_convert(CHI)
    fig.suptitle(
        f"TorCast experimental nowcast  ·  valid {ts:%Y-%m-%d %H:%M} UTC  ·  {local:%a %b %-d, %Y %-I:%M %p %Z}",
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.5, 0.025,
        "Experimental research output for MS/AL/TN 40 km cells. Not an official NOAA/NWS/SPC forecast or warning. "
        "Always follow weather.gov and spc.noaa.gov.",
        ha="center", va="bottom", fontsize=8.5, color="#334155",
    )
    fig.subplots_adjust(left=0.03, right=0.90, top=0.90, bottom=0.08, wspace=0.08)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def assemble_feature_frame(
    grid: pd.DataFrame,
    ts: pd.Timestamp,
    p1a: np.ndarray,
    hrrr: np.ndarray,
    warn: np.ndarray,
    uh: np.ndarray,
    srh: np.ndarray,
    glm: np.ndarray,
    mrms: np.ndarray,
    block_b: np.ndarray,
    block_c: np.ndarray,
    c_names: list[str],
    bdoy: np.ndarray,
    stage2: np.ndarray,
) -> pd.DataFrame:
    extras, extra_names = engineer_hrrr_extras(hrrr[None, :, :], HRRR_F00_NAMES)
    extras = extras[0]
    blocks = [
        pd.DataFrame(p1a, columns=P1A_NAMES),
        pd.DataFrame(hrrr, columns=HRRR_F00_NAMES),
        pd.DataFrame(extras, columns=extra_names),
    ]
    df = pd.concat(blocks, axis=1)
    a = build_block_a(df)
    s2_names = STAGE2_INT + STAGE2_ADV + STAGE2_ADV_W + STAGE2_REL
    df = pd.concat([
        df,
        pd.DataFrame(a, columns=BLOCK_A_NAMES),
        pd.DataFrame(block_b, columns=BLOCK_B_NAMES),
        pd.DataFrame(block_c, columns=c_names),
        pd.DataFrame(warn, columns=WARN_NAMES),
        pd.DataFrame(uh, columns=UH_NAMES),
        pd.DataFrame(stage2, columns=s2_names),
        pd.DataFrame(bdoy, columns=BDOY_NAMES),
        pd.DataFrame(srh, columns=SRH_NAMES),
        pd.DataFrame(glm, columns=GLM_NAMES),
        pd.DataFrame(mrms, columns=MRMS_NAMES),
    ], axis=1)
    I, i_names = build_raw_physics_interactions(
        df["h_mlcape_mean"].to_numpy(),
        df["s5_srh05_mean"].to_numpy(),
        df["g_jump60"].to_numpy(),
        df["g_cnt60"].to_numpy(),
        df["r_ll60_max"].to_numpy(),
        df["r_ml60_max"].to_numpy(),
    )
    meta = pd.DataFrame({
        "valid_time_utc": ts.isoformat(),
        "cell_id": grid["cell_id"].astype(str).to_numpy(),
        "state": grid["state_primary"].astype(str).to_numpy(),
        "lat": grid["center_lat"].to_numpy(),
        "lon": grid["center_lon"].to_numpy(),
    })
    return pd.concat([meta, df, pd.DataFrame(I, columns=i_names)], axis=1)


def run(output_dir: Path, forced_time: pd.Timestamp | None = None) -> dict[str, Any]:
    t0 = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)
    sess = session()
    tables = load_static_tables()
    grid = tables["grid_cells"].sort_values("cell_id").reset_index(drop=True)
    if len(grid) != N_CELLS:
        raise RuntimeError(f"Expected {N_CELLS} grid cells, found {len(grid)}")
    nbrs = build_neighbors(grid)
    stations = [str(s) for s in tables["idw_weights"]["stations"].tolist()]
    lookup = tables["hrrr_grid_lookup"]
    bbox_idx = lookup["bbox_idx"]
    last_hr = recover_lag30d_last_hours(grid)
    models = load_models(load_gate=True)

    ts = choose_valid_hour(sess, forced_time)
    log(f"TorCast live inference | valid hour {ts.isoformat()}")
    feed_status = {k: "missing" for k in ("asos", "warnings", "hrrr_f00", "hrrr_uh", "hrrr_srh05", "mrms", "glm")}

    hours = pd.date_range(ts - pd.Timedelta(hours=12), ts, freq="1h", tz="UTC")
    results: dict[str, Any] = {}

    def _asos():
        return fetch_asos(sess, stations, ts)

    def _warn():
        return fetch_warnings(sess, ts)

    def _f00():
        return fetch_hrrr_f00(sess, ts, bbox_idx)

    def _uh():
        return fetch_hrrr_uh(sess, ts, bbox_idx)

    def _srh_now():
        return fetch_hrrr_srh(sess, ts, bbox_idx)

    def _srh_prev():
        return fetch_hrrr_srh(sess, ts - pd.Timedelta(hours=1), bbox_idx)

    def _mrms():
        return fetch_mrms(sess, ts)

    def _glm():
        return fetch_glm(sess, ts)

    def _with_session(fn):
        def _inner():
            local = session()
            return fn(local)
        return _inner

    jobs = {
        "asos": _with_session(lambda s: fetch_asos(s, stations, ts)),
        "warnings": _with_session(lambda s: fetch_warnings(s, ts)),
        "hrrr_f00": _with_session(lambda s: fetch_hrrr_f00(s, ts, bbox_idx)),
        "hrrr_uh": _with_session(lambda s: fetch_hrrr_uh(s, ts, bbox_idx)),
        "hrrr_srh05": _with_session(lambda s: fetch_hrrr_srh(s, ts, bbox_idx)),
        "srh_prev": _with_session(lambda s: fetch_hrrr_srh(s, ts - pd.Timedelta(hours=1), bbox_idx)),
        "mrms": _with_session(lambda s: fetch_mrms(s, ts)),
        "glm": _with_session(lambda s: fetch_glm(s, ts)),
    }
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(fn): name for name, fn in jobs.items()}
        t_fetch = time.time()
        for fut in as_completed(futs):
            name = futs[fut]
            try:
                results[name] = fut.result()
                if name != "srh_prev":
                    feed_status[name] = "ok"
                log(f"  fetched {name} in {time.time() - t_fetch:.1f}s")
            except Exception as exc:
                results[name] = None
                if name != "srh_prev":
                    feed_status[name] = f"error:{type(exc).__name__}"
                log(f"  feed {name} failed: {exc}")

    # ASOS / P1a
    p1a = np.full((N_CELLS, len(P1A_NAMES)), np.nan, dtype=np.float32)
    dwp_f = np.full(N_CELLS, np.nan, dtype=np.float32)
    try:
        asos_df = results.get("asos")
        if asos_df is None or len(asos_df) == 0:
            raise RuntimeError("empty ASOS")
        cube = asos_to_cube(asos_df, stations, hours)
        p1a = build_p1a_features(grid, cube, hours, tables["idw_weights"], ts)
        dwp_c = p1a[:, P1A_NAMES.index("loc_L0_dwp_c")]
        dwp_f = dwp_c * 9.0 / 5.0 + 32.0
        n_stn = int(asos_df["station"].nunique())
        feed_status["asos"] = "ok" if n_stn >= 40 else f"partial:{n_stn}"
        log(f"  ASOS {len(asos_df):,} rows / {n_stn} stations")
    except Exception as exc:
        feed_status["asos"] = f"error:{type(exc).__name__}"
        log(f"  ASOS feature build failed: {exc}")

    # HRRR f00
    hrrr = np.full((N_CELLS, len(HRRR_F00_NAMES)), np.nan, dtype=np.float32)
    f00 = results.get("hrrr_f00")
    if f00 and all(k in f00 for k in HRRR_F00_KEYS):
        hrrr = aggregate_hrrr_f00(f00, lookup)
        feed_status["hrrr_f00"] = "ok"
        log("  HRRR wrfsfcf00 aggregated")
    else:
        feed_status["hrrr_f00"] = "missing"
        log("  HRRR wrfsfcf00 missing; filling NaN")

    # UH
    uh = np.full((N_CELLS, len(UH_NAMES)), np.nan, dtype=np.float32)
    uh_fields = results.get("hrrr_uh") or {}
    if any(uh_fields.get(k) for k in ("f04", "f06", "f08")):
        uh = aggregate_uh(uh_fields, lookup, nbrs)
        feed_status["hrrr_uh"] = "ok" if uh_fields.get("f04") else "partial"
        log("  HRRR earlier-run UH aggregated")
    else:
        feed_status["hrrr_uh"] = "missing"
        log("  HRRR UH missing; filling NaN")

    # SRH05
    px_now = None
    px_prev = None
    if results.get("hrrr_srh05"):
        px_now = srh_pixel_fields(results["hrrr_srh05"], bbox_idx)
    if results.get("srh_prev"):
        px_prev = srh_pixel_fields(results["srh_prev"], bbox_idx)
    srh = aggregate_srh(px_now, px_prev, lookup, grid, nbrs)
    feed_status["hrrr_srh05"] = "ok" if px_now is not None else "missing"
    log(f"  HRRR 0-500 m SRH {'ok' if px_now is not None else 'missing'}")

    ustm = uh[:, UH_NAMES.index("ustm_f04_mean")]
    vstm = uh[:, UH_NAMES.index("vstm_f04_mean")]

    # Warnings
    import geopandas as gpd
    grid_gdf = gpd.read_file(REPO_ROOT / "data" / "static" / "grid_cells.geojson")
    grid_gdf = grid_gdf.set_index(grid_gdf["cell_id"].astype(str)).reindex(grid["cell_id"].astype(str)).reset_index(drop=True)
    if grid_gdf.crs is None:
        grid_gdf = grid_gdf.set_crs("EPSG:4326")
    grid_gdf = grid_gdf.to_crs("EPSG:5070")
    try:
        if results.get("warnings") is None:
            raise RuntimeError("warning fetch returned no data")
        warn, ev = build_warning_features(results.get("warnings"), grid, grid_gdf, nbrs, ts)
        feed_status["warnings"] = "ok"
        nwarn = len(results.get("warnings"))
        log(f"  NWS warnings polygons: {nwarn}")
    except Exception as exc:
        warn = np.full((N_CELLS, len(WARN_NAMES)), np.nan, dtype=np.float32)
        ev = pd.DataFrame(columns=["phen", "ts_issue", "x_km", "y_km"])
        feed_status["warnings"] = f"error:{type(exc).__name__}"
        log(f"  warnings failed: {exc}")

    # MRMS / GLM
    mrms_raw = results.get("mrms") or {}
    mrms, mrms_refc = aggregate_mrms(mrms_raw, grid, nbrs, ustm, vstm)
    rot_ok = mrms_raw.get("ll30_t") is not None and mrms_raw.get("ll60_t") is not None
    feed_status["mrms"] = "ok" if rot_ok else "missing"
    log(f"  MRMS rotation {'ok' if rot_ok else 'missing'}")
    glm = aggregate_glm(results.get("glm"), grid, nbrs, ustm, vstm)
    feed_status["glm"] = "ok" if results.get("glm") is not None else "missing"
    log(f"  GLM {'ok' if results.get('glm') is not None else 'missing'}")

    c_df = tables["block_c_nlcd"].set_index(tables["block_c_nlcd"]["cell_id"].astype(str)).reindex(grid["cell_id"].astype(str))
    c_names = [c for c in c_df.columns if c != "cell_id" and float(c_df[c].std()) > 0]
    block_c = c_df[c_names].to_numpy(dtype=np.float32)
    block_b = build_block_b(grid, tables, ts, last_hr, nbrs)
    bdoy = build_bdoy(tables, ts, hrrr)
    stage2 = build_stage2(hrrr, uh, warn, ev, grid, ts)
    feat = assemble_feature_frame(
        grid, ts, p1a, hrrr, warn, uh, srh, glm, mrms, block_b, block_c, c_names, bdoy, stage2
    )

    missing_16 = [c for c in models["y_1_6h"]["feature_names"] if c not in feat.columns]
    missing_12 = [c for c in models["y_1_2h"]["feature_names"] if c not in feat.columns]
    if missing_16 or missing_12:
        raise RuntimeError(f"Feature assembly missing columns: 1-6h {missing_16[:8]} 1-2h {missing_12[:8]}")

    gate_X = feat[models["gate"]["feature_names"]].to_numpy(dtype=np.float32)
    gate_p16 = score_gate(models["gate"], gate_X)
    preds = predict_from_features(feat, models=models, clip_monotonic=True)
    p16 = preds["p_1_6h_iso"].to_numpy(dtype=np.float64)
    p12 = preds["p_1_2h_iso_clipped"].to_numpy(dtype=np.float64)
    p12 = np.clip(p12, 0.0, 1.0)
    p16 = np.clip(p16, 0.0, 1.0)
    p12 = np.minimum(p12, p16)
    gate_p12 = float(preds["stage1_p_1_2h"].iloc[0])

    mlcape = feat["h_mlcape_mean"].to_numpy(dtype=np.float64)
    stp = feat["h_stp_max"].to_numpy(dtype=np.float64)
    refc = mrms_refc.astype(np.float64)
    if not np.isfinite(refc).any():
        refc = feat["h_refc_max"].to_numpy(dtype=np.float64)

    generated = pd.Timestamp(dt.datetime.now(dt.timezone.utc))
    local = ts.tz_convert(CHI)
    payload = {
        "schema_version": "1.0",
        "model_version": "TorCast v1.0",
        "generated_at_utc": generated.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "valid_time_utc": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "valid_time_cst": local.strftime("%a %b %-d, %Y — %-I:%M %p %Z"),
        "update_interval_minutes": 30,
        "feed_status": feed_status,
        "stage1_gate": {
            "p_1_6h": json_safe(gate_p16),
            "p_1_2h": json_safe(gate_p12),
            "threshold": GATE_THRESHOLD,
            "active": bool(gate_p16 >= GATE_THRESHOLD),
        },
        "summary": {
            "max_p_1_2h": json_safe(float(np.nanmax(p12))),
            "mean_p_1_2h": json_safe(float(np.nanmean(p12))),
            "max_p_1_6h": json_safe(float(np.nanmax(p16))),
            "mean_p_1_6h": json_safe(float(np.nanmean(p16))),
            "clim_1_2h": 0.00008,
            "clim_1_6h": 0.000376,
        },
        "cells": [],
    }
    for i in range(N_CELLS):
        payload["cells"].append({
            "cell_id": str(grid.loc[i, "cell_id"]),
            "state": str(grid.loc[i, "state_primary"]),
            "p_1_2h": json_safe(float(p12[i])),
            "p_1_6h": json_safe(float(p16[i])),
            "dwp_f": json_safe(float(dwp_f[i]) if np.isfinite(dwp_f[i]) else None),
            "mlcape": json_safe(float(mlcape[i]) if np.isfinite(mlcape[i]) else None),
            "stp": json_safe(float(stp[i]) if np.isfinite(stp[i]) else None),
            "refc_dbz": json_safe(float(refc[i]) if np.isfinite(refc[i]) else None),
        })

    json_path = output_dir / "latest.json"
    json_path.write_text(json.dumps(payload, allow_nan=False, indent=2))
    heat_path = output_dir / "latest-heatmap.png"
    write_heatmap(heat_path, grid_gdf.to_crs("EPSG:4326"), p12, p16, ts)
    elapsed = time.time() - t0
    log(f"Wrote {json_path} and {heat_path} in {elapsed:.1f}s")
    log(f"feed_status={feed_status}")
    log(f"gate p16={gate_p16:.5f} active={gate_p16 >= GATE_THRESHOLD}  max_p12={float(np.nanmax(p12)):.5f} max_p16={float(np.nanmax(p16)):.5f}")
    return {"elapsed_sec": elapsed, "payload": payload, "json_path": str(json_path), "heatmap_path": str(heat_path)}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run live TorCast NOAA inference and write latest.json + heatmap.")
    p.add_argument("--output-dir", type=Path, default=Path("/tmp/torcast-live"), help="Directory for latest.json and latest-heatmap.png")
    p.add_argument("--time", type=str, default=None, help="Optional valid UTC hour, e.g. 2026-12-24T18:00Z")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    forced = None
    if args.time:
        forced = pd.Timestamp(args.time)
        forced = forced.tz_localize("UTC") if forced.tzinfo is None else forced.tz_convert("UTC")
    run(args.output_dir, forced)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
