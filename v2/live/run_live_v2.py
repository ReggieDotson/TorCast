#!/usr/bin/env python3
"""TorCast v2 Live — Dual-Model A/B Real-Time NEXRAD Runner.

Polls all 8 MS/AL/TN WSR-88D NEXRAD Level-II radars from public NOAA S3, updates
cached HRRR F00 (+ optional F02 SRH05) environment fields, pulls official live
NWS Tornado Warnings, runs the frozen Phase 7D CNN + LGB/XGB ensemble ONCE per
active storm object, and scores BOTH:
  - Model A: 7D_Fus_EWMA_Uncon (High-Recall / Life-Safety)
  - Model B: P8A_WinFr14_Uncon (Low-False-Alarm / Marginal-Calibrated)

Outputs:
  - latest_v2.json        (live payload for VectorWorx /api/torcast* & /torcast/live)
  - live_v2_state.json    (persistent causal track history, EWMA, anti-blip, 60-min w_fr14_1h)
  - ab_shadow_log.jsonl   (rolling append-only shadow A/B ledger, capped at 2880 rows)
  - live_hrrr_cache.json  (hourly cached 263-cell HRRR table)

ZERO API KEYS. ZERO SECRETS. Experimental research output only.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from hrrr_env import fetch_or_load_hrrr, nearest_cell_idx  # noqa: E402
from models_ab import (  # noqa: E402
    MODEL_A_CFG,
    MODEL_B_CFG,
    FrozenDualEnsemble,
    build_cone_feature,
    fuse_raw_probs,
    step_antiblip,
    step_causal_ewma,
)
from radar_core import S3_BASE, USER_AGENT, extract_live_volume, list_recent_radar_keys  # noqa: E402
from communities import (  # noqa: E402
    enrich_model_feature,
    enrich_nws_feature,
    load_gazetteer,
    prune_episodes,
)

NWS_ALERTS_URL = "https://api.weather.gov/alerts/active?event=Tornado%20Warning&area=MS,AL,TN"
CHI = ZoneInfo("America/Chicago")
STATIC_PATH = THIS_DIR / "static_data.json"
MODEL_DIR = REPO_ROOT / "v2" / "phase7" / "frozen_model"
MAX_TRACK_GAP_S = 1200.0
MAX_SHADOW_LOG_ROWS = 2880  # 10 days @ 5 min
TREND_COLS = [
    "dv_g2g", "v_rot_cyc", "az_sh_max", "ref_max_4", "ll_mid_ratio",
    "zdr_p95_12", "zdr_area35", "kdp_p95_12", "cc_min_3", "tds_score",
    "prof_sh_1km", "prof_sh_2p5km", "prof_sh_4p5km", "prof_dv_4p5km",
]
DISCLAIMER = (
    "Experimental research model only — NOT an official NOAA/NWS/SPC warning. "
    "Always defer to https://www.weather.gov/ and https://www.spc.noaa.gov/."
)


def _utc_iso(ts: float | dt.datetime) -> str:
    if isinstance(ts, dt.datetime):
        d = ts.astimezone(dt.timezone.utc)
    else:
        d = dt.datetime.fromtimestamp(float(ts), tz=dt.timezone.utc)
    return d.strftime("%Y-%m-%dT%H:%M:%SZ")


def _cst_label(iso_utc: str | None) -> str | None:
    if not iso_utc:
        return None
    try:
        d = dt.datetime.fromisoformat(iso_utc.replace("Z", "+00:00")).astimezone(CHI)
        return d.strftime("%a %b %d, %Y — %-I:%M %p %Z")
    except Exception:
        return None


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def fetch_nws_warnings(timeout: float = 12.0) -> tuple[dict[str, Any], str]:
    """Pull active official NWS Tornado Warnings for MS, AL, TN as a clean GeoJSON FeatureCollection."""
    try:
        req = urllib.request.Request(
            NWS_ALERTS_URL,
            headers={"User-Agent": USER_AGENT, "Accept": "application/geo+json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        feats = []
        for f in raw.get("features") or []:
            geom = f.get("geometry")
            props = f.get("properties") or {}
            if not geom or geom.get("type") not in ("Polygon", "MultiPolygon"):
                continue
            feats.append({
                "type": "Feature",
                "geometry": geom,
                "properties": {
                    "source": "nws",
                    "id": str(props.get("id") or f.get("id") or "")[:120],
                    "event": str(props.get("event") or "Tornado Warning")[:64],
                    "headline": str(props.get("headline") or "")[:240],
                    "area_desc": str(props.get("areaDesc") or "")[:240],
                    "severity": str(props.get("severity") or "")[:32],
                    "urgency": str(props.get("urgency") or "")[:32],
                    "effective": props.get("effective"),
                    "onset": props.get("onset"),
                    "sent": props.get("sent"),
                    "ends": props.get("ends"),
                    "expires": props.get("expires"),
                    "sender_name": str(props.get("senderName") or "NWS")[:80],
                },
            })
        return {"type": "FeatureCollection", "features": feats}, "live"
    except Exception:
        return {"type": "FeatureCollection", "features": []}, "unavailable"


def _poll_one_radar(rad: dict[str, Any], max_age_min: float = 25.0) -> dict[str, Any]:
    rid = rad["id"]
    now = dt.datetime.now(dt.timezone.utc)
    base_info = {
        "id": rid,
        "name": rad["name"],
        "state": rad["state"],
        "lat": rad["lat"],
        "lon": rad["lon"],
        "latest_scan_utc": None,
        "scan_key": None,
        "age_minutes": None,
        "status": "offline",
        "max_dbz": None,
        "n_cells": 0,
        "rows": [],
        "patches": [],
        "cut_ts": None,
    }
    try:
        keys = list_recent_radar_keys(rid, max_age_min=max_age_min, timeout=12.0)
        if not keys:
            base_info["status"] = "stale"
            return base_info
        ts, age_m, key = keys[-1]
        url = f"{S3_BASE}/{key}"
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=25.0) as resp:
            raw_bytes = resp.read()
        rows, patches, max_dbz, cut_ts = extract_live_volume(rid, rad["lat"], rad["lon"], raw_bytes, key)
        base_info.update({
            "latest_scan_utc": _utc_iso(ts),
            "scan_key": key,
            "age_minutes": round(float((now - ts).total_seconds() / 60.0), 1),
            "status": "online",
            "max_dbz": max_dbz,
            "n_cells": len(rows),
            "rows": rows,
            "patches": patches,
            "cut_ts": float(cut_ts) if cut_ts is not None else ts.timestamp(),
        })
        return base_info
    except Exception:
        base_info["status"] = "error"
        return base_info


def _build_feature_row(
    row: dict[str, Any],
    feature_names: list[str],
    hrrr_payload: dict[str, Any],
    cells: list[dict[str, Any]],
    track_hist: list[dict[str, Any]],
    cut_ts: float,
) -> tuple[np.ndarray, float, float, float]:
    """Assemble exact 162-feature vector matching tabular_features_v7d.json."""
    lat, lon = float(row["lat"]), float(row["lon"])
    ci = nearest_cell_idx(lat, lon, cells)
    h_feats = hrrr_payload.get("features") or {}

    def hval(k: str) -> float:
        arr = h_feats.get(k)
        if arr and ci < len(arr) and arr[ci] is not None:
            return float(arr[ci])
        return math.nan

    # Motion estimate from recent track history or HRRR Bunkers storm motion
    ux_init = hval("ustm")
    uy_init = hval("vstm")
    if not (math.isfinite(ux_init) and math.isfinite(uy_init)):
        ux_init, uy_init = 14.0, 8.0
    u_est, v_est = ux_init, uy_init
    if track_hist:
        oldest = track_hist[0]
        span = cut_ts - float(oldest["ts"])
        if span >= 120.0:
            dx_m = (lon - float(oldest["lon"])) * 111320.0 * math.cos(math.radians(lat))
            dy_m = (lat - float(oldest["lat"])) * 111132.0
            um = max(-35.0, min(45.0, dx_m / span))
            vm = max(-35.0, min(45.0, dy_m / span))
            wl = min(1.0, span / 360.0)
            u_est = wl * um + (1.0 - wl) * ux_init
            v_est = wl * vm + (1.0 - wl) * uy_init
    spd_ms = math.hypot(u_est, v_est)
    ux = u_est / spd_ms if spd_ms > 1e-3 else 0.866
    uy = v_est / spd_ms if spd_ms > 1e-3 else 0.5

    # Derived cyclical clock features
    d = dt.datetime.fromtimestamp(cut_ts, tz=dt.timezone.utc)
    doy = d.timetuple().tm_yday
    hr = d.hour + d.minute / 60.0

    # Track age / persistence / 5-min & 12-min deltas & peak-so-far
    age_min = (cut_ts - float(track_hist[0]["ts"])) / 60.0 if track_hist else 0.0
    n_scans = len(track_hist) + 1

    def _hist_delta(col: str, target_dt_s: float) -> float:
        cur = float(row.get(col, math.nan))
        if not math.isfinite(cur) or not track_hist:
            return math.nan
        best = None
        best_err = 1e18
        for h in track_hist:
            dt_s = cut_ts - float(h["ts"])
            if dt_s < 60.0 or dt_s > target_dt_s * 2.2:
                continue
            err = abs(dt_s - target_dt_s)
            if err < best_err:
                best_err = err
                best = h.get("vals", {}).get(col)
        if best is None or not math.isfinite(float(best)):
            return math.nan
        return cur - float(best)

    def _hist_peak(col: str) -> float:
        vals = [float(row.get(col, math.nan))]
        for h in track_hist:
            v = h.get("vals", {}).get(col)
            if v is not None and math.isfinite(float(v)):
                vals.append(float(v))
        vals = [v for v in vals if math.isfinite(v)]
        if not vals:
            return math.nan
        return min(vals) if col == "cc_min_3" else max(vals)

    feat_map: dict[str, float] = {}
    for k, v in row.items():
        if isinstance(v, (int, float, np.number)):
            feat_map[k] = float(v)
    feat_map.update({
        "age_min": age_min,
        "n_scans": float(n_scans),
        "motion_spd_ms": spd_ms,
        "pers_dv18": float(sum(1 for h in track_hist if float(h.get("vals", {}).get("dv_g2g", 0.0)) >= 18.0) + (1 if float(row.get("dv_g2g", 0.0)) >= 18.0 else 0)),
        "pers_sh6": float(sum(1 for h in track_hist if float(h.get("vals", {}).get("az_sh_max", 0.0)) >= 6.0) + (1 if float(row.get("az_sh_max", 0.0)) >= 6.0 else 0)),
        "pers_sh10": float(sum(1 for h in track_hist if float(h.get("vals", {}).get("az_sh_max", 0.0)) >= 10.0) + (1 if float(row.get("az_sh_max", 0.0)) >= 10.0 else 0)),
        "doy_sin": math.sin(2.0 * math.pi * doy / 365.25),
        "doy_cos": math.cos(2.0 * math.pi * doy / 365.25),
        "hr_sin": math.sin(2.0 * math.pi * hr / 24.0),
        "hr_cos": math.cos(2.0 * math.pi * hr / 24.0),
        "ter_elev_here": float(cells[ci]["elev_m"]),
    })
    for col in TREND_COLS:
        if col.startswith("prof_"):
            feat_map[f"d5_{col}"] = _hist_delta(col, 300.0)
            feat_map[f"pk_{col}"] = _hist_peak(col)
        else:
            feat_map[f"d5_{col}"] = _hist_delta(col, 300.0)
            feat_map[f"d12_{col}"] = _hist_delta(col, 720.0)
            feat_map[f"pk_{col}"] = _hist_peak(col)

    # Profile ratios
    sh1, sh25, sh45 = feat_map.get("prof_sh_1km", math.nan), feat_map.get("prof_sh_2p5km", math.nan), feat_map.get("prof_sh_4p5km", math.nan)
    dv1, dv45 = feat_map.get("prof_dv_1km", math.nan), feat_map.get("prof_dv_4p5km", math.nan)
    if math.isfinite(sh1) and math.isfinite(sh45):
        feat_map["prof_ratio_1_4p5"] = sh1 / max(sh45, 1.5)
    if math.isfinite(sh25) and math.isfinite(sh45):
        feat_map["prof_ratio_2p5_4p5"] = sh25 / max(sh45, 1.5)
    if math.isfinite(dv1) and math.isfinite(dv45):
        feat_map["ll_mid_dv_ratio"] = dv1 / max(dv45, 5.0)
        feat_map["ll_mid_dv_diff"] = dv1 - dv45
    psh = [v for v in (sh1, sh25, sh45) if math.isfinite(v)]
    if psh:
        feat_map["prof_max_sh"] = max(psh)
        feat_map["prof_mean_sh"] = sum(psh) / len(psh)

    vec = np.empty(len(feature_names), dtype=np.float32)
    for i, fn in enumerate(feature_names):
        if fn.startswith("h_") or fn.startswith("s5_"):
            vec[i] = hval(fn)
        else:
            vec[i] = feat_map.get(fn, math.nan)
    return vec, spd_ms, ux, uy


def _match_track(radar: str, lat: float, lon: float, cut_ts: float, state_tracks: dict[str, Any], used: set[str], next_seq: list[int]) -> tuple[str, dict[str, Any]]:
    best_tid = None
    best_d = 18.0
    for tid, tr in state_tracks.items():
        if tid in used or tr.get("radar") != radar:
            continue
        dt_s = cut_ts - float(tr.get("last_ts", 0.0))
        if dt_s < -60.0 or dt_s > MAX_TRACK_GAP_S:
            continue
        d = _haversine_km(lat, lon, float(tr["last_lat"]), float(tr["last_lon"]))
        max_gate = min(18.0, 8.5 + 0.8 * max(0.0, dt_s / 60.0))
        if d <= max_gate and d < best_d:
            best_d = d
            best_tid = tid
    if best_tid is not None:
        used.add(best_tid)
        return best_tid, state_tracks[best_tid]
    tid = f"{radar}_{next_seq[0]:06d}"
    next_seq[0] += 1
    used.add(tid)
    tr = {"radar": radar, "history": [], "ewma_a": None, "ewma_b": None, "hyst_a": None, "hyst_b": None}
    state_tracks[tid] = tr
    return tid, tr


def run_pipeline(
    out_dir: Path,
    state_dir: Path | None = None,
    max_age_min: float = 25.0,
    replay_keys: list[tuple[str, str]] | None = None,
    skip_nws: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    sdir = state_dir or out_dir
    sdir.mkdir(parents=True, exist_ok=True)

    static = json.loads(STATIC_PATH.read_text())
    radars_cfg = static["radars"]
    cells = static["cells"]
    rad_map = {r["id"]: r for r in radars_cfg}

    state_path = sdir / "live_v2_state.json"
    log_path = sdir / "ab_shadow_log.jsonl"
    hrrr_cache_path = sdir / "live_hrrr_cache.json"

    now_utc = dt.datetime.now(dt.timezone.utc)
    if state_path.exists():
        try:
            state = json.loads(state_path.read_text())
        except Exception:
            state = {}
    else:
        state = {}

    state.setdefault("tracks", {})
    state.setdefault("next_seq", 1)
    state.setdefault("wfr_ring", [])  # list of [ts_utc_s, p_tab_ge_014 (0|1)]
    state.setdefault("warning_episodes", {})  # per track+model first-issuance continuity
    state.setdefault("ab_shadow_stats", {
        "runs_total": 0,
        "model_a_issuances": 0,
        "model_b_issuances": 0,
        "nws_warnings_seen": 0,
        "started_utc": _utc_iso(now_utc),
    })

    # Fetch HRRR (cached hourly) + NWS active warnings + 8 NEXRAD radars in parallel
    radar_results: list[dict[str, Any]] = []
    nws_fc = {"type": "FeatureCollection", "features": []}
    nws_status = "skipped"
    hrrr_payload: dict[str, Any] = {"run_utc": None, "status": "unavailable", "features": {}}

    with ThreadPoolExecutor(max_workers=10) as ex:
        f_hrrr = ex.submit(fetch_or_load_hrrr, cells, hrrr_cache_path)
        f_nws = None if skip_nws else ex.submit(fetch_nws_warnings)
        if replay_keys:
            def _fetch_replay(rid: str, key: str):
                r = rad_map[rid]
                url = f"{S3_BASE}/{key}"
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=30.0) as resp:
                    raw = resp.read()
                rows, patches, max_dbz, cut_ts = extract_live_volume(rid, r["lat"], r["lon"], raw, key)
                bn = key.rsplit("/", 1)[-1]
                ts = dt.datetime.strptime(bn[4:19], "%Y%m%d_%H%M%S").replace(tzinfo=dt.timezone.utc)
                return {
                    "id": rid, "name": r["name"], "state": r["state"], "lat": r["lat"], "lon": r["lon"],
                    "latest_scan_utc": _utc_iso(ts), "scan_key": key, "age_minutes": 0.0,
                    "status": "replay", "max_dbz": max_dbz, "n_cells": len(rows),
                    "rows": rows, "patches": patches, "cut_ts": float(cut_ts or ts.timestamp()),
                }
            f_rads = [ex.submit(_fetch_replay, rid, key) for rid, key in replay_keys]
        else:
            f_rads = [ex.submit(_poll_one_radar, r, max_age_min) for r in radars_cfg]

        hrrr_payload = f_hrrr.result()
        if f_nws is not None:
            nws_fc, nws_status = f_nws.result()
        for fr in as_completed(f_rads):
            radar_results.append(fr.result())

    radar_results.sort(key=lambda r: r["id"])

    # Gather all active storm objects across online radars
    all_objs = []
    for rr in radar_results:
        for row, patch in zip(rr["rows"], rr["patches"]):
            all_objs.append((rr, row, patch))

    # Match tracks & prepare model inputs
    used_tids: set[str] = set()
    next_seq = [int(state["next_seq"])]
    storm_objects: list[dict[str, Any]] = []
    polys_a: list[dict[str, Any]] = []
    polys_b: list[dict[str, Any]] = []

    ref_ts = max((rr["cut_ts"] for rr in radar_results if rr["cut_ts"] is not None), default=now_utc.timestamp())
    valid_time_utc = _utc_iso(ref_ts)

    # Prune old entries from 60-min w_fr14_1h ring buffer
    ring = [e for e in state["wfr_ring"] if (ref_ts - float(e[0])) <= MODEL_B_CFG["lookback_s"]]

    if all_objs:
        ensemble = FrozenDualEnsemble(MODEL_DIR)
        X_rows, P_rows, meta_rows = [], [], []
        for rr, row, patch in all_objs:
            cut_ts = float(rr["cut_ts"])
            tid, tr = _match_track(rr["id"], float(row["lat"]), float(row["lon"]), cut_ts, state["tracks"], used_tids, next_seq)
            vec, spd_ms, ux, uy = _build_feature_row(row, ensemble.features, hrrr_payload, cells, tr.get("history", []), cut_ts)
            X_rows.append(vec)
            P_rows.append(patch)
            meta_rows.append((rr, row, tid, tr, cut_ts, spd_ms, ux, uy))

        X_tab = np.stack(X_rows, axis=0)
        patches_arr = np.stack(P_rows, axis=0)
        p_tab_arr, z_sp_arr, p_sp_arr = ensemble.score_backbone(X_tab, patches_arr)

        # Update ring strictly with this scan's p_tab_raw observations
        for i, (rr, row, tid, tr, cut_ts, spd_ms, ux, uy) in enumerate(meta_rows):
            ring.append([round(cut_ts, 1), 1 if float(p_tab_arr[i]) >= 0.14 else 0])
        w_fr14_1h = float(sum(e[1] for e in ring)) / float(len(ring)) if ring else 0.0

        for i, (rr, row, tid, tr, cut_ts, spd_ms, ux, uy) in enumerate(meta_rows):
            p_tab = float(p_tab_arr[i])
            z_sp = float(z_sp_arr[i])
            p_a_raw, p_b_raw = fuse_raw_probs(p_tab, z_sp, w_fr14_1h)
            ew_a, p_a_ewma = step_causal_ewma(tr.get("ewma_a"), tr.get("last_ts"), p_a_raw, cut_ts, MODEL_A_CFG["halflife_s"])
            ew_b, p_b_ewma = step_causal_ewma(tr.get("ewma_b"), tr.get("last_ts"), p_b_raw, cut_ts, MODEL_B_CFG["halflife_s"])
            fires_a, hyst_a = step_antiblip(tr.get("hyst_a"), p_a_ewma, cut_ts, MODEL_A_CFG)
            fires_b, hyst_b = step_antiblip(tr.get("hyst_b"), p_b_ewma, cut_ts, MODEL_B_CFG)

            # Persist updated track state
            hist = list(tr.get("history", []))
            hist.append({
                "ts": cut_ts,
                "lat": float(row["lat"]),
                "lon": float(row["lon"]),
                "vals": {c: (round(float(row[c]), 4) if c in row and np.isfinite(row[c]) else None) for c in TREND_COLS},
            })
            if len(hist) > 18:
                hist = hist[-18:]
            tr.update({
                "last_ts": cut_ts,
                "last_lat": float(row["lat"]),
                "last_lon": float(row["lon"]),
                "ewma_a": ew_a,
                "ewma_b": ew_b,
                "hyst_a": hyst_a,
                "hyst_b": hyst_b,
                "history": hist,
            })

            obj = {
                "track_id": tid,
                "radar": rr["id"],
                "scan_time_utc": rr["latest_scan_utc"],
                "lat": round(float(row["lat"]), 4),
                "lon": round(float(row["lon"]), 4),
                "max_dbz": round(float(row.get("ref_max_4", 0.0)), 1) if np.isfinite(row.get("ref_max_4", np.nan)) else None,
                "rot_proxy": round(float(row.get("az_sh_max", 0.0)), 2) if np.isfinite(row.get("az_sh_max", np.nan)) else None,
                "dv_g2g": round(float(row.get("dv_g2g", 0.0)), 1) if np.isfinite(row.get("dv_g2g", np.nan)) else None,
                "motion_spd_ms": round(spd_ms, 1),
                "ux": round(ux, 4),
                "uy": round(uy, 4),
                "p_tab_raw": round(p_tab, 4),
                "p_sp_cnn": round(float(p_sp_arr[i]), 4),
                "p_7d_ewma": round(p_a_ewma, 4),
                "p_8a_ewma": round(p_b_ewma, 4),
                "fires_a": bool(fires_a),
                "fires_b": bool(fires_b),
            }
            storm_objects.append(obj)
            if fires_a:
                polys_a.append(build_cone_feature(obj, "model_a"))
            if fires_b:
                polys_b.append(build_cone_feature(obj, "model_b"))
    else:
        w_fr14_1h = float(sum(e[1] for e in ring)) / float(len(ring)) if ring else 0.0

    # Prune stale tracks (>20 min old)
    state["tracks"] = {
        k: v for k, v in state["tracks"].items()
        if (ref_ts - float(v.get("last_ts", 0.0))) <= MAX_TRACK_GAP_S
    }
    state["next_seq"] = next_seq[0]
    state["wfr_ring"] = ring[-2000:]

    # Attach impacted communities, counties, and active timeframes to every warning polygon.
    communities_status = "ok"
    try:
        gaz = load_gazetteer()
        episodes = state["warning_episodes"] if isinstance(state.get("warning_episodes"), dict) else {}
        centers = {o["track_id"]: (float(o["lat"]), float(o["lon"])) for o in storm_objects}
        for feat in polys_a:
            enrich_model_feature(feat, "model_a", centers.get(feat["properties"].get("track_id")), episodes, gaz, valid_time_utc)
        for feat in polys_b:
            enrich_model_feature(feat, "model_b", centers.get(feat["properties"].get("track_id")), episodes, gaz, valid_time_utc)
        for feat in nws_fc.get("features", []):
            enrich_nws_feature(feat, gaz)
        state["warning_episodes"] = prune_episodes(episodes, ref_ts)
    except Exception as exc:  # never let enrichment break the live feed
        communities_status = f"unavailable:{type(exc).__name__}"

    # Determine domain status
    n_online = sum(1 for r in radar_results if r["status"] in ("online", "replay"))
    n_nws = len(nws_fc["features"])
    if polys_a or polys_b or n_nws > 0:
        domain_status = "ACTIVE"
    elif storm_objects or any((r["max_dbz"] or 0.0) >= 35.0 for r in radar_results):
        domain_status = "MONITORING"
    else:
        domain_status = "QUIET"

    # Update cumulative shadow A/B stats (only for live runs, not replay tests)
    ab_stats = state["ab_shadow_stats"]
    if not replay_keys:
        ab_stats["runs_total"] = int(ab_stats.get("runs_total", 0)) + 1
        ab_stats["model_a_issuances"] = int(ab_stats.get("model_a_issuances", 0)) + len(polys_a)
        ab_stats["model_b_issuances"] = int(ab_stats.get("model_b_issuances", 0)) + len(polys_b)
        ab_stats["nws_warnings_seen"] = int(ab_stats.get("nws_warnings_seen", 0)) + n_nws

    clean_radars = [{
        "id": r["id"],
        "name": r["name"],
        "state": r["state"],
        "lat": r["lat"],
        "lon": r["lon"],
        "latest_scan_utc": r["latest_scan_utc"],
        "age_minutes": r["age_minutes"],
        "status": r["status"],
        "max_dbz": r["max_dbz"],
        "n_cells": r["n_cells"],
    } for r in radar_results]

    payload = {
        "schema_version": "torcast-v2-ab-live-1.1",
        "communities_status": communities_status,
        "communities_source": "USGS GNIS Populated Places + US Census county boundaries (MS/AL/TN)",
        "generated_at_utc": _utc_iso(now_utc),
        "valid_time_utc": valid_time_utc,
        "valid_time_cst": _cst_label(valid_time_utc),
        "cadence_minutes": 5,
        "domain": "MS-AL-TN",
        "status": domain_status,
        "runtime_seconds": round(time.time() - t0, 2),
        "disclaimer": DISCLAIMER,
        "radars": clean_radars,
        "hrrr": {
            "run_utc": hrrr_payload.get("run_utc"),
            "status": hrrr_payload.get("status", "unavailable"),
            "srh05_status": hrrr_payload.get("srh05_status", "unavailable"),
            "source": hrrr_payload.get("source", "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"),
            "summary": hrrr_payload.get("summary"),
        },
        "nws_status": nws_status,
        "models": {
            "model_a": {
                "id": MODEL_A_CFG["id"],
                "label": MODEL_A_CFG["label"],
                "role": "high_recall",
                "w_tab": MODEL_A_CFG["w_tab"],
                "w_sp": MODEL_A_CFG["w_sp"],
                "intercept": MODEL_A_CFG["intercept"],
                "ewma_halflife_s": MODEL_A_CFG["halflife_s"],
                "policy": [MODEL_A_CFG["thr_e"], MODEL_A_CFG["thr_c"], MODEL_A_CFG["thr_i"], MODEL_A_CFG["k_req"]],
            },
            "model_b": {
                "id": MODEL_B_CFG["id"],
                "label": MODEL_B_CFG["label"],
                "role": "low_false_alarm",
                "w_tab": MODEL_B_CFG["w_tab"],
                "w_sp": MODEL_B_CFG["w_sp"],
                "w_lfr14": MODEL_B_CFG["w_lfr14"],
                "intercept": MODEL_B_CFG["intercept"],
                "lookback_s": MODEL_B_CFG["lookback_s"],
                "ewma_halflife_s": MODEL_B_CFG["halflife_s"],
                "policy": [MODEL_B_CFG["thr_e"], MODEL_B_CFG["thr_c"], MODEL_B_CFG["thr_i"], MODEL_B_CFG["k_req"]],
            },
        },
        "summary": {
            "n_radars_online": n_online,
            "n_radars_total": len(radars_cfg),
            "n_storm_objects": len(storm_objects),
            "n_model_a_warnings": len(polys_a),
            "n_model_b_warnings": len(polys_b),
            "n_nws_warnings": n_nws,
            "w_fr14_1h": round(w_fr14_1h, 4),
            "max_p_7d": round(max((o["p_7d_ewma"] for o in storm_objects), default=0.0), 4),
            "max_p_8a": round(max((o["p_8a_ewma"] for o in storm_objects), default=0.0), 4),
        },
        "storm_objects": sorted(storm_objects, key=lambda o: -o["p_7d_ewma"])[:100],
        "polygons_model_a": {"type": "FeatureCollection", "features": polys_a},
        "polygons_model_b": {"type": "FeatureCollection", "features": polys_b},
        "polygons_nws": nws_fc,
        "ab_shadow_stats": ab_stats,
    }

    (out_dir / "latest_v2.json").write_text(json.dumps(payload, separators=(",", ":")))
    state_path.write_text(json.dumps(state, separators=(",", ":")))

    if not replay_keys:
        log_row = {
            "ts_utc": payload["generated_at_utc"],
            "valid_utc": payload["valid_time_utc"],
            "status": domain_status,
            "radars_online": n_online,
            "n_obj": len(storm_objects),
            "n_a": len(polys_a),
            "n_b": len(polys_b),
            "n_nws": n_nws,
            "w_fr14_1h": round(w_fr14_1h, 4),
            "max_p_a": payload["summary"]["max_p_7d"],
            "max_p_b": payload["summary"]["max_p_8a"],
            "runtime_s": payload["runtime_seconds"],
        }
        existing = log_path.read_text().splitlines() if log_path.exists() else []
        existing.append(json.dumps(log_row, separators=(",", ":")))
        if len(existing) > MAX_SHADOW_LOG_ROWS:
            existing = existing[-MAX_SHADOW_LOG_ROWS:]
        log_path.write_text("\n".join(existing) + "\n")

    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="TorCast v2 Live Dual-Model A/B Runner")
    ap.add_argument("--output-dir", type=Path, default=Path("/tmp/torcast-v2-live"))
    ap.add_argument("--state-dir", type=Path, default=None)
    ap.add_argument("--max-age-min", type=float, default=25.0)
    ap.add_argument("--skip-nws", action="store_true")
    args = ap.parse_args()
    payload = run_pipeline(args.output_dir, state_dir=args.state_dir, max_age_min=args.max_age_min, skip_nws=args.skip_nws)
    s = payload["summary"]
    print(
        f"TorCast v2 [{payload['status']}] valid={payload['valid_time_utc']} "
        f"radars={s['n_radars_online']}/{s['n_radars_total']} obj={s['n_storm_objects']} "
        f"A={s['n_model_a_warnings']} B={s['n_model_b_warnings']} NWS={s['n_nws_warnings']} "
        f"hrrr={payload['hrrr']['status']} runtime={payload['runtime_seconds']}s"
    )


if __name__ == "__main__":
    main()
