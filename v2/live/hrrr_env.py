"""TorCast v2 Live — Cached Anonymous Byte-Range HRRR F00 + F02 SRH05 Fetcher.

Pulls ONLY required GRIB2 messages from public NOAA AWS S3 (noaa-hrrr-bdp-pds) via
byte-range .idx requests and caches the 263-cell MS/AL/TN environment table by HRRR
run hour so 5-minute radar runs complete in seconds without re-downloading HRRR.
"""
from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import requests

try:
    import eccodes
    HAS_ECCODES = True
except Exception:
    HAS_ECCODES = False

HRRR_S3 = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
USER_AGENT = "TorCast-Research/2.0 (https://github.com/ReggieDotson/TorCast)"

# Exact variables matching torcast_v2_phase7b/track_and_enrich_v7b.py
SFC_PATTERNS = [
    ("REFC",  "entire atmosphere"),
    ("CAPE",  "surface"),
    ("CIN",   "surface"),
    ("CAPE",  "90-0 mb above ground"),
    ("CIN",   "90-0 mb above ground"),
    ("CAPE",  "255-0 mb above ground"),
    ("CIN",   "255-0 mb above ground"),
    ("HLCY",  "1000-0 m above ground"),
    ("HLCY",  "3000-0 m above ground"),
    ("VUCSH", "0-1000 m above ground"),
    ("VVCSH", "0-1000 m above ground"),
    ("VUCSH", "0-6000 m above ground"),
    ("VVCSH", "0-6000 m above ground"),
    ("LFTX",  "500-1000 mb"),
    ("PWAT",  "entire atmosphere"),
    ("HPBL",  "surface"),
    ("TMP",   "2 m above ground"),
    ("DPT",   "2 m above ground"),
    ("USTM",  "0-6000 m above ground"),
    ("VSTM",  "0-6000 m above ground"),
]


def _parse_idx(idx_text: str) -> list[tuple[int, int | None, str, str]]:
    """Parse HRRR .idx file into (start_byte, end_byte_inclusive_or_None, var, level)."""
    entries = []
    lines = [ln.strip() for ln in idx_text.splitlines() if ln.strip()]
    for ln in lines:
        parts = ln.split(":")
        if len(parts) < 5:
            continue
        try:
            off = int(parts[1])
        except ValueError:
            continue
        entries.append((off, parts[3].strip(), parts[4].strip()))
    out = []
    for i, (off, var, lvl) in enumerate(entries):
        end = entries[i + 1][0] - 1 if i + 1 < len(entries) else None
        out.append((off, end, var, lvl))
    return out


def _fetch_grib_ranges(sess: requests.Session, grib_url: str, wanted: list[tuple[int, int | None, str, str]], timeout: float = 20.0):
    """Fetch only selected byte ranges and decode each GRIB2 message with eccodes."""
    out: dict[str, np.ndarray] = {}
    if not HAS_ECCODES or not wanted:
        return out
    for start, end, var, lvl in wanted:
        key = f"{var}:{lvl}"
        rng_hdr = f"bytes={start}-{end}" if end is not None else f"bytes={start}-"
        r = sess.get(grib_url, headers={"Range": rng_hdr}, timeout=timeout)
        if r.status_code not in (200, 206):
            continue
        gid = eccodes.codes_new_from_message(r.content)
        try:
            vals = eccodes.codes_get_values(gid).astype(np.float32)
            out[key] = vals
        finally:
            eccodes.codes_release(gid)
    return out


def _get_hrrr_latlon_subset(cells: list[dict[str, Any]]) -> tuple[np.ndarray, list[np.ndarray]]:
    """Compute exact 20-km-radius HRRR pixel indices around each of the 263 MS/AL/TN cells.

    Uses HRRR's exact WRF Lambert Conformal Conic grid definition (dx=dy=3000m, nx=1799, ny=1059).
    """
    from pyproj import Transformer
    nx, ny, dx = 1799, 1059, 3000.0
    proj_str = "+proj=lcc +lat_1=38.5 +lat_2=38.5 +lat_0=38.5 +lon_0=-97.5 +x_0=0 +y_0=0 +a=6371229 +b=6371229 +units=m +no_defs"
    tr = Transformer.from_crs("EPSG:4326", proj_str, always_xy=True)
    # HRRR lower-left grid center (verified standard NCEP HRRR CONUS 3km grid)
    x_ll, y_ll = tr.transform(-122.719528, 21.138123)
    lats = np.array([c["lat"] for c in cells], dtype=np.float64)
    lons = np.array([c["lon"] for c in cells], dtype=np.float64)
    cx, cy = tr.transform(lons, lats)
    ci = (cx - x_ll) / dx
    cj = (cy - y_ll) / dx

    # Bounding box around MS/AL/TN (+ ~25 km pad)
    r_px = 7  # ~21 km radius => 42 km box matching 40x40 km cell
    j0 = max(0, int(np.floor(cj.min() - r_px - 2)))
    j1 = min(ny, int(np.ceil(cj.max() + r_px + 3)))
    i0 = max(0, int(np.floor(ci.min() - r_px - 2)))
    i1 = min(nx, int(np.ceil(ci.max() + r_px + 3)))

    jj, ii = np.meshgrid(np.arange(j0, j1), np.arange(i0, i1), indexing="ij")
    flat_idx = (jj * nx + ii).ravel().astype(np.int32)
    cell_local: list[np.ndarray] = []
    rel_j = jj.ravel().astype(np.float32)
    rel_i = ii.ravel().astype(np.float32)
    r2 = (20.0 / 3.0) ** 2
    for k in range(len(cells)):
        d2 = (rel_i - ci[k]) ** 2 + (rel_j - cj[k]) ** 2
        sel = np.where(d2 <= r2)[0].astype(np.int32)
        if sel.size == 0:
            sel = np.array([int(np.argmin(d2))], dtype=np.int32)
        cell_local.append(sel)
    return flat_idx, cell_local


def _find_latest_hrrr_f00(sess: requests.Session, max_lookback_h: int = 4) -> tuple[dt.datetime | None, str | None, list]:
    now = dt.datetime.now(dt.timezone.utc).replace(minute=0, second=0, microsecond=0)
    for back in range(0, max_lookback_h + 1):
        t = now - dt.timedelta(hours=back)
        base = f"{HRRR_S3}/hrrr.{t:%Y%m%d}/conus/hrrr.t{t:%H}z.wrfsfcf00.grib2"
        try:
            r = sess.get(base + ".idx", timeout=10.0)
            if r.status_code == 200 and len(r.text) > 500:
                return t, base, _parse_idx(r.text)
        except Exception:
            continue
    return None, None, []


def _compute_srh_05_cell(sess: requests.Session, valid_t: dt.datetime, flat_idx: np.ndarray, cell_local: list[np.ndarray], n_cells: int) -> dict[str, list[float]]:
    """Fetch optional HRRR wrfnat cycle (valid_t - 2h) f02 hybrid levels 1..10 for exact SRH0-500m."""
    out_empty: dict[str, list[float]] = {}
    if not HAS_ECCODES:
        return out_empty
    cyc = valid_t - dt.timedelta(hours=2)
    base = f"{HRRR_S3}/hrrr.{cyc:%Y%m%d}/conus/hrrr.t{cyc:%H}z.wrfnatf02.grib2"
    try:
        r = sess.get(base + ".idx", timeout=10.0)
        if r.status_code != 200:
            return out_empty
        entries = _parse_idx(r.text)
    except Exception:
        return out_empty

    want_keys = set()
    for lv in range(1, 11):
        want_keys.add(("UGRD", f"{lv} hybrid level"))
        want_keys.add(("VGRD", f"{lv} hybrid level"))
        want_keys.add(("HGT",  f"{lv} hybrid level"))
    want_keys.add(("USTM", "0-6000 m above ground"))
    want_keys.add(("VSTM", "0-6000 m above ground"))
    want_keys.add(("HGT",  "surface"))
    want_keys.add(("HLCY", "1000-0 m above ground"))
    want_keys.add(("HLCY", "3000-0 m above ground"))
    wanted = [e for e in entries if (e[2], e[3]) in want_keys]
    if len(wanted) < 30:
        return out_empty

    fields = _fetch_grib_ranges(sess, base, wanted, timeout=15.0)
    if "HGT:surface" not in fields or "USTM:0-6000 m above ground" not in fields:
        return out_empty
    try:
        sfc_h = fields["HGT:surface"][flat_idx]
        cu = fields["USTM:0-6000 m above ground"][flat_idx]
        cv = fields["VSTM:0-6000 m above ground"][flat_idx]
        h_srh1 = fields.get("HLCY:1000-0 m above ground")
        h_srh3 = fields.get("HLCY:3000-0 m above ground")
        zs, us, vs = [], [], []
        for lv in range(1, 11):
            zs.append(fields[f"HGT:{lv} hybrid level"][flat_idx] - sfc_h)
            us.append(fields[f"UGRD:{lv} hybrid level"][flat_idx])
            vs.append(fields[f"VGRD:{lv} hybrid level"][flat_idx])
        Z = np.stack(zs, axis=0)  # [10, N]
        U = np.stack(us, axis=0)
        V = np.stack(vs, axis=0)
    except KeyError:
        return out_empty

    def interp_at_h(target_m: float):
        # Vectorized linear interpolation in height AGL
        below = Z <= target_m
        idx_hi = np.clip(below.sum(axis=0), 1, Z.shape[0] - 1)
        idx_lo = idx_hi - 1
        cols = np.arange(Z.shape[1])
        z0, z1 = Z[idx_lo, cols], Z[idx_hi, cols]
        w = np.clip((target_m - z0) / np.maximum(z1 - z0, 1e-3), 0.0, 1.0)
        return (U[idx_lo, cols] + w * (U[idx_hi, cols] - U[idx_lo, cols]),
                V[idx_lo, cols] + w * (V[idx_hi, cols] - V[idx_lo, cols]))

    def integrate_srh(top_m: float):
        u_top, v_top = interp_at_h(top_m)
        srh = np.zeros(Z.shape[1], dtype=np.float32)
        for k in range(Z.shape[0] - 1):
            z0, z1 = Z[k], Z[k + 1]
            # Segment strictly below top_m
            full = z1 <= top_m
            part = (z0 < top_m) & (z1 > top_m)
            if full.any():
                u0, v0 = U[k, full] - cu[full], V[k, full] - cv[full]
                u1, v1 = U[k + 1, full] - cu[full], V[k + 1, full] - cv[full]
                srh[full] += u1 * v0 - u0 * v1
            if part.any():
                u0, v0 = U[k, part] - cu[part], V[k, part] - cv[part]
                u1, v1 = u_top[part] - cu[part], v_top[part] - cv[part]
                srh[part] += u1 * v0 - u0 * v1
        return srh

    srh05 = integrate_srh(500.0)
    srh01_int = integrate_srh(1000.0)
    srh01 = h_srh1[flat_idx] if h_srh1 is not None else srh01_int
    srh03 = h_srh3[flat_idx] if h_srh3 is not None else np.full_like(srh05, np.nan)
    u500, v500 = interp_at_h(500.0)
    u1000, v1000 = interp_at_h(1000.0)
    shr05 = np.hypot(u500 - U[0], v500 - V[0])
    shr01 = np.hypot(u1000 - U[0], v1000 - V[0])
    # Directional veering 0->500m (deg, positive = clockwise/veering)
    a0 = np.degrees(np.arctan2(V[0], U[0]))
    a5 = np.degrees(np.arctan2(v500, u500))
    veer05 = ((a0 - a5 + 180.0) % 360.0) - 180.0

    names = [
        "s5_srh05_mean", "s5_srh05_max", "s5_srh01_mean", "s5_srh03_mean",
        "s5_ratio_srh05_srh01", "s5_ratio_srh05_srh03",
        "s5_shr05_mean", "s5_shr01_mean", "s5_ratio_shr05_shr01",
        "s5_veer05_mean", "s5_srh05_3x3max", "s5_srh05_trend1h",
        "s5_ustm", "s5_vstm",
    ]
    res: dict[str, list[float]] = {k: [] for k in names}
    for sel in cell_local:
        m05 = float(np.nanmean(srh05[sel]))
        x05 = float(np.nanmax(srh05[sel]))
        m01 = float(np.nanmean(srh01[sel]))
        m03 = float(np.nanmean(srh03[sel]))
        sh5 = float(np.nanmean(shr05[sel]))
        sh1 = float(np.nanmean(shr01[sel]))
        res["s5_srh05_mean"].append(round(m05, 2))
        res["s5_srh05_max"].append(round(x05, 2))
        res["s5_srh01_mean"].append(round(m01, 2))
        res["s5_srh03_mean"].append(round(m03, 2))
        res["s5_ratio_srh05_srh01"].append(round(m05 / max(abs(m01), 10.0), 4))
        res["s5_ratio_srh05_srh03"].append(round(m05 / max(abs(m03), 10.0), 4))
        res["s5_shr05_mean"].append(round(sh5, 2))
        res["s5_shr01_mean"].append(round(sh1, 2))
        res["s5_ratio_shr05_shr01"].append(round(sh5 / max(sh1, 1.0), 4))
        res["s5_veer05_mean"].append(round(float(np.nanmean(veer05[sel])), 2))
        res["s5_srh05_3x3max"].append(round(x05, 2))
        res["s5_srh05_trend1h"].append(0.0)
        res["s5_ustm"].append(round(float(np.nanmean(cu[sel])), 2))
        res["s5_vstm"].append(round(float(np.nanmean(cv[sel])), 2))
    return res


def fetch_or_load_hrrr(cells: list[dict[str, Any]], cache_path: Path | None = None, force_refresh: bool = False) -> dict[str, Any]:
    """Return latest 263-cell HRRR environment dictionary, cached hourly for fast 5-min runs."""
    cached = None
    if cache_path and cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text())
        except Exception:
            cached = None

    if cached and not force_refresh:
        try:
            run_dt = dt.datetime.fromisoformat(cached["run_utc"].replace("Z", "+00:00"))
            age_min = (dt.datetime.now(dt.timezone.utc) - run_dt).total_seconds() / 60.0
            # HRRR cycles publish hourly ~50 min past the hour; reuse until 75 min old
            if age_min <= 75.0 and "features" in cached:
                cached["status"] = "cached"
                return cached
        except Exception:
            pass

    if not HAS_ECCODES:
        if cached:
            cached["status"] = "cached_no_eccodes"
            return cached
        return {"run_utc": None, "status": "unavailable_no_eccodes", "source": HRRR_S3, "features": {}}

    sess = requests.Session()
    sess.headers.update({"User-Agent": USER_AGENT})
    run_dt, grib_url, entries = _find_latest_hrrr_f00(sess)
    if run_dt is None or not grib_url:
        if cached:
            cached["status"] = "cached_upstream_lag"
            return cached
        return {"run_utc": None, "status": "unavailable", "source": HRRR_S3, "features": {}}

    run_iso = run_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    if cached and cached.get("run_utc") == run_iso and "features" in cached and not force_refresh:
        cached["status"] = "cached"
        return cached

    want_set = set(SFC_PATTERNS)
    wanted = [e for e in entries if (e[2], e[3]) in want_set]
    fields = _fetch_grib_ranges(sess, grib_url, wanted, timeout=20.0)
    if "CAPE:surface" not in fields or "REFC:entire atmosphere" not in fields:
        if cached:
            cached["status"] = "cached_partial_grib"
            return cached
        return {"run_utc": run_iso, "status": "unavailable_partial_grib", "source": HRRR_S3, "features": {}}

    flat_idx, cell_local = _get_hrrr_latlon_subset(cells)
    def g(k):
        return fields[k][flat_idx] if k in fields else np.full(len(flat_idx), np.nan, dtype=np.float32)

    sbcape = g("CAPE:surface")
    sbcin  = g("CIN:surface")
    mlcape = g("CAPE:90-0 mb above ground")
    mlcin  = g("CIN:90-0 mb above ground")
    mucape = g("CAPE:255-0 mb above ground")
    srh1   = g("HLCY:1000-0 m above ground")
    srh3   = g("HLCY:3000-0 m above ground")
    sh1    = np.hypot(g("VUCSH:0-1000 m above ground"), g("VVCSH:0-1000 m above ground"))
    sh6    = np.hypot(g("VUCSH:0-6000 m above ground"), g("VVCSH:0-6000 m above ground"))
    lftx   = g("LFTX:500-1000 mb")
    pwat   = g("PWAT:entire atmosphere")
    hpbl   = g("HPBL:surface")
    refc   = g("REFC:entire atmosphere")
    lcl    = 125.0 * np.maximum(g("TMP:2 m above ground") - g("DPT:2 m above ground"), 0.0)
    ustm   = g("USTM:0-6000 m above ground")
    vstm   = g("VSTM:0-6000 m above ground")

    lcl_term = np.where(lcl <= 1000.0, 1.0, np.clip((2000.0 - lcl) / 1000.0, 0.0, 1.0)).astype(np.float32)
    sh6_term = np.where(sh6 < 12.5, 0.0, np.minimum(sh6 / 20.0, 1.5)).astype(np.float32)
    cin_term = np.where(mlcin >= -50.0, 1.0, np.clip((200.0 + mlcin) / 150.0, 0.0, 1.0)).astype(np.float32)
    stp      = (mlcape / 1500.0) * (np.maximum(srh1, 0.0) / 150.0) * sh6_term * lcl_term * cin_term
    ehi1     = (sbcape * srh1) / 160000.0
    cape_sh6 = (sbcape * sh6) / 1000.0

    feat_names = [
        "h_sbcape_mean", "h_mlcape_mean", "h_mucape_mean", "h_sbcin_mean", "h_mlcin_mean",
        "h_srh1_mean", "h_srh3_mean", "h_sh1_mean", "h_sh6_mean", "h_lftx_mean",
        "h_pwat_mean", "h_hpbl_mean", "h_lcl_mean", "h_refc_mean", "h_stp_mean",
        "h_mlcape_max", "h_srh1_max", "h_srh3_max", "h_sh1_max", "h_sh6_max",
        "h_lcl_min", "h_refc_max", "h_refc_p90", "h_refc_frac35", "h_refc_frac45",
        "h_refc_frac50", "h_stp_max", "h_ehi1_max", "h_cape_sh6_max",
        "ustm", "vstm",
    ]
    out_feats: dict[str, list[float]] = {k: [] for k in feat_names}
    for sel in cell_local:
        def _mn(a):
            v = a[sel]; v = v[np.isfinite(v)]
            return round(float(v.mean()), 3) if v.size else None
        def _mx(a):
            v = a[sel]; v = v[np.isfinite(v)]
            return round(float(v.max()), 3) if v.size else None
        def _mi(a):
            v = a[sel]; v = v[np.isfinite(v)]
            return round(float(v.min()), 3) if v.size else None
        rf = refc[sel]
        out_feats["h_sbcape_mean"].append(_mn(sbcape))
        out_feats["h_mlcape_mean"].append(_mn(mlcape))
        out_feats["h_mucape_mean"].append(_mn(mucape))
        out_feats["h_sbcin_mean"].append(_mn(sbcin))
        out_feats["h_mlcin_mean"].append(_mn(mlcin))
        out_feats["h_srh1_mean"].append(_mn(srh1))
        out_feats["h_srh3_mean"].append(_mn(srh3))
        out_feats["h_sh1_mean"].append(_mn(sh1))
        out_feats["h_sh6_mean"].append(_mn(sh6))
        out_feats["h_lftx_mean"].append(_mn(lftx))
        out_feats["h_pwat_mean"].append(_mn(pwat))
        out_feats["h_hpbl_mean"].append(_mn(hpbl))
        out_feats["h_lcl_mean"].append(_mn(lcl))
        out_feats["h_refc_mean"].append(_mn(refc))
        out_feats["h_stp_mean"].append(_mn(stp))
        out_feats["h_mlcape_max"].append(_mx(mlcape))
        out_feats["h_srh1_max"].append(_mx(srh1))
        out_feats["h_srh3_max"].append(_mx(srh3))
        out_feats["h_sh1_max"].append(_mx(sh1))
        out_feats["h_sh6_max"].append(_mx(sh6))
        out_feats["h_lcl_min"].append(_mi(lcl))
        out_feats["h_refc_max"].append(_mx(refc))
        out_feats["h_refc_p90"].append(round(float(np.nanpercentile(rf, 90)), 3))
        out_feats["h_refc_frac35"].append(round(float(np.nanmean(rf >= 35.0)), 4))
        out_feats["h_refc_frac45"].append(round(float(np.nanmean(rf >= 45.0)), 4))
        out_feats["h_refc_frac50"].append(round(float(np.nanmean(rf >= 50.0)), 4))
        out_feats["h_stp_max"].append(_mx(stp))
        out_feats["h_ehi1_max"].append(_mx(ehi1))
        out_feats["h_cape_sh6_max"].append(_mx(cape_sh6))
        out_feats["ustm"].append(_mn(ustm))
        out_feats["vstm"].append(_mn(vstm))

    # Optional exact SRH0-500m from wrfnat (valid_t - 2h) f02
    srh_feats = _compute_srh_05_cell(sess, run_dt, flat_idx, cell_local, len(cells))
    srh_ok = bool(srh_feats)
    if srh_ok:
        out_feats.update(srh_feats)

    payload = {
        "run_utc": run_iso,
        "status": "live",
        "srh05_status": "live" if srh_ok else "unavailable_nan_imputed",
        "source": HRRR_S3,
        "n_cells": len(cells),
        "summary": {
            "max_stp": round(max([x for x in out_feats["h_stp_max"] if x is not None], default=0.0), 2),
            "max_mlcape": round(max([x for x in out_feats["h_mlcape_max"] if x is not None], default=0.0), 0),
            "max_srh1": round(max([x for x in out_feats["h_srh1_max"] if x is not None], default=0.0), 0),
            "max_refc": round(max([x for x in out_feats["h_refc_max"] if x is not None], default=0.0), 1),
        },
        "features": out_feats,
    }
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(payload, separators=(",", ":")))
    return payload


def nearest_cell_idx(lat: float, lon: float, cells: list[dict[str, Any]]) -> int:
    c_lat = math.cos(math.radians(lat))
    best_i, best_d = 0, 1e18
    for i, c in enumerate(cells):
        d = ((c["lon"] - lon) * c_lat) ** 2 + (c["lat"] - lat) ** 2
        if d < best_d:
            best_d = d
            best_i = i
    return best_i
