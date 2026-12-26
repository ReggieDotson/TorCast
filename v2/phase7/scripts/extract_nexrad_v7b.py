"""
TorCast v2 Phase 7B — Milestone 2: Upgraded Strictly Causal NEXRAD Extractor (extract_nexrad_v7b.py).

Fixes & Upgrades vs Phase 2 step2a_extract_nexrad.py:
  1. Raises max_elev from 2.7 deg -> 14.0 deg (captures true 3-6 km AGL mid-level mesocyclone down to 15 km range!).
  2. Per-object height-targeted mid-level tilt selection (closest to 4.0 km AGL in [2.5, 6.0] km).
  3. Multi-height vertical rotation profile (~1.0 km, ~2.5 km, ~4.5 km AGL).
  4. STRICT SWEEP CAUSALITY across consecutive volumes: ONLY pairs completed mid_sw & dp_sw with sw_ts <= cut_ts
     (hard assert: mid_age_s >= 0, dp_age_s >= 0 for EVERY extracted row!).
  5. Recovers up to 4 MESO-SAILS / MRLE low-level cuts per volume spaced >= 90s apart.
  6. Saves compact Phase 7D native multi-tilt storm-relative radar patches (24x24 @ 0.75 km, 9 channels, int8+mask .npz).
  7. Deletes raw NEXRAD bytes immediately after parsing (zero raw disk accumulation).
"""
import os, sys, json, time, math, bz2, gzip, struct, argparse, urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter, maximum_filter

BASE_DIR = Path('/workspace/tornado-research/torcast_v2_phase7b')
CACHE_DIR = BASE_DIR / 'cache'
SCANS_DIR = CACHE_DIR / 'scans_raw_v7b'
PATCH_DIR = CACHE_DIR / 'patches'
S3_BASE = 'https://unidata-nexrad-level2.s3.amazonaws.com'
NS = {'s3': 'http://s3.amazonaws.com/doc/2006-03-01/'}

LAT_MIN, LAT_MAX = 29.8, 37.0
LON_MIN, LON_MAX = -92.0, -84.5
RANGE_MIN_KM, RANGE_MAX_KM = 15.0, 150.0
R_EARTH_EFF = 6371.0 * 4.0 / 3.0

# Phase 7D compact patch config: 24x24 @ 0.75 km = 18x18 km storm-centered box, 9 channels, int8 (-128 = NaN)
PATCH_SZ = 24
PATCH_DX_KM = 0.75
PATCH_HALF_KM = 0.5 * (PATCH_SZ - 1) * PATCH_DX_KM
PATCH_CHANNELS = ['REF_low', 'VEL_low', 'AZSHR_low', 'CC_low', 'ZDR_low', 'KDP_low', 'REF_mid', 'VEL_mid', 'AZSHR_mid']
# Fixed linear quantization: q = clip(round((x - offset) / scale), -127, 127); -128 = missing/NaN
PATCH_QUANT = [
    (0.50,  30.0),   # REF_low   [-33.5, 93.5] dBZ
    (0.50,   0.0),   # VEL_low   [-63.5, 63.5] m/s
    (0.25,   0.0),   # AZSHR_low [-31.75, 31.75] 1e-3 s^-1
    (0.004,  0.65),  # CC_low    [0.142, 1.158]
    (0.075,  1.5),   # ZDR_low   [-8.025, 11.025] dB
    (0.08,   2.0),   # KDP_low   [-8.16, 12.16] deg/km
    (0.50,  30.0),   # REF_mid   [-33.5, 93.5] dBZ
    (0.50,   0.0),   # VEL_mid   [-63.5, 63.5] m/s
    (0.25,   0.0),   # AZSHR_mid [-31.75, 31.75] 1e-3 s^-1
]
GRID_COORD = (np.arange(PATCH_SZ, dtype=np.float32) - 0.5 * (PATCH_SZ - 1)) * PATCH_DX_KM
GRID_DY, GRID_DX = np.meshgrid(GRID_COORD, GRID_COORD, indexing="ij")  # [H, W] km North/East

def quantize_patch(arr_chw):
    """Quantize float32 [C,H,W] -> int8 [C,H,W] with -128 denoting NaN/missing."""
    out = np.full(arr_chw.shape, -128, dtype=np.int8)
    for ci, (sc, off) in enumerate(PATCH_QUANT):
        ch = arr_chw[ci]
        ok = np.isfinite(ch)
        if ok.any():
            q = np.rint((ch[ok] - off) / sc)
            out[ci][ok] = np.clip(q, -127, 127).astype(np.int8)
    return out

def beam_height_km(rng_km, el_deg):
    er = math.radians(max(el_deg, 0.2))
    return math.sqrt(rng_km * rng_km + R_EARTH_EFF * R_EARTH_EFF + 2.0 * rng_km * R_EARTH_EFF * math.sin(er)) - R_EARTH_EFF

def parse_msg31_sweeps_v7b(raw, max_elev=14.0):
    """
    Fast Archive-II Msg31 parser up to 14.0 deg.
    For el <= 1.0 deg: extracts REF, VEL, ZDR, RHO, PHI, SW.
    For el > 1.0 deg:  extracts REF, VEL only (cuts parse time/RAM drastically!).
    """
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    if len(raw) < 24 or raw[:4] != b"AR2V":
        raise ValueError("Not a valid AR2V file")
    stid = raw[20:24].decode("ascii", errors="ignore").strip()
    pos = 24
    n = len(raw)
    sweeps_raw = {}
    elev_order = []
    vcp = None
    low_want = {b"REF", b"VEL", b"ZDR", b"RHO", b"PHI", b"SW "}
    mid_want = {b"REF", b"VEL"}
    hdr_unpack = struct.Struct(">IHHfBBHBBBBfBBH").unpack_from
    msg_unpack = struct.Struct(">HBB").unpack_from
    mom_unpack = struct.Struct(">HhhHhBBff").unpack_from
    nyq_unpack = struct.Struct(">H").unpack_from

    while pos + 4 <= n:
        rec_size = struct.unpack_from(">i", raw, pos)[0]
        pos += 4
        if rec_size == 0:
            continue
        abs_size = abs(rec_size)
        if pos + abs_size > n:
            break
        block = raw[pos:pos + abs_size]
        pos += abs_size
        if abs_size >= 3 and block[:3] == b"BZh":
            try:
                buf = bz2.decompress(block)
            except Exception:
                continue
        else:
            buf = block
        bpos = 0
        blen = len(buf)
        while bpos + 28 <= blen:
            msg_size_hw, rda_ch, msg_type = msg_unpack(buf, bpos + 12)
            if msg_type == 31:
                msg_len = 12 + msg_size_hw * 2
                if msg_len < 68 or bpos + msg_len > blen:
                    break
                base = bpos + 28
                coll_ms, coll_date, az_num, az_ang, comp, _sp, rad_len, az_res, rad_stat, el_num, cut_sec, el_ang, sb, aim, blk_cnt = hdr_unpack(buf, base + 4)
                if el_ang > max_elev + 0.5:
                    bpos += msg_len
                    continue
                if blk_cnt > 12 or base + 32 + 4 * blk_cnt > bpos + msg_len:
                    bpos += msg_len
                    continue
                want_set = low_want if el_ang <= 1.05 else mid_want
                ptrs = struct.unpack_from(f">{blk_cnt}I", buf, base + 32)
                nyq = np.nan
                moms = {}
                for ptr in ptrs:
                    bp = base + ptr
                    if bp + 4 > bpos + msg_len:
                        continue
                    btype = buf[bp:bp+1]
                    bname = buf[bp+1:bp+4]
                    if btype == b"R" and bname == b"VOL":
                        if bp + 42 <= bpos + msg_len:
                            vcp = struct.unpack_from(">H", buf, bp + 40)[0]
                    elif btype == b"R" and bname == b"RAD":
                        if bp + 18 <= bpos + msg_len:
                            nyq = nyq_unpack(buf, bp + 16)[0] * 0.01
                    elif btype == b"D" and bname in want_set:
                        if bp + 28 > bpos + msg_len:
                            continue
                        n_gates, fg_m, gw_m, tover, snr_th, cflags, word_bits, scale, offset = mom_unpack(buf, bp + 8)
                        nbytes = n_gates * (word_bits // 8)
                        if bp + 28 + nbytes > bpos + msg_len or n_gates == 0:
                            continue
                        dt_code = ">u1" if word_bits == 8 else ">u2"
                        raw_d = np.frombuffer(buf, dtype=dt_code, count=n_gates, offset=bp + 28)
                        moms[bname] = (fg_m * 0.001, gw_m * 0.001, scale, offset, raw_d)
                if moms:
                    ts = (coll_date - 1) * 86400.0 + coll_ms * 0.001
                    if el_num not in sweeps_raw:
                        sweeps_raw[el_num] = []
                        elev_order.append(el_num)
                    sweeps_raw[el_num].append((az_ang, el_ang, ts, nyq, moms))
                bpos += msg_len
            else:
                bpos += 2432

    out = []
    for el_num in elev_order:
        rays = sweeps_raw[el_num]
        if len(rays) < 180:
            continue
        el_vals = np.array([r[1] for r in rays], dtype=np.float32)
        el_mean = float(np.median(el_vals))
        if el_mean > max_elev:
            continue
        az_vals = np.array([r[0] for r in rays], dtype=np.float32)
        ts_vals = np.array([r[2] for r in rays], dtype=np.float64)
        nyq_vals = np.array([r[3] for r in rays], dtype=np.float32)
        order = np.argsort(az_vals)
        az_vals = az_vals[order]
        nyq_vals = nyq_vals[order]
        mom_names = set()
        for r in rays:
            mom_names.update(r[4].keys())
        mom_out = {}
        nr = len(rays)
        for mname in mom_names:
            ng_max = 0
            fg = gw = sc = off = None
            dtype_ref = None
            for r in rays:
                if mname in r[4]:
                    fgi, gwi, sci, offi, arr = r[4][mname]
                    if len(arr) > ng_max:
                        ng_max, fg, gw, sc, off, dtype_ref = len(arr), fgi, gwi, sci, offi, arr.dtype
            if ng_max == 0:
                continue
            mat = np.zeros((nr, ng_max), dtype=dtype_ref)
            for out_i, orig_i in enumerate(order):
                if mname in rays[orig_i][4]:
                    arr = rays[orig_i][4][mname][4]
                    k = min(len(arr), ng_max)
                    mat[out_i, :k] = arr[:k]
            valid = (mat >= 2)
            phys = np.full(mat.shape, np.nan, dtype=np.float32)
            phys[valid] = (mat[valid].astype(np.float32) - off) / sc if sc != 0 else mat[valid].astype(np.float32)
            d = {"first_gate_km": fg, "gate_width_km": gw, "data": phys}
            if mname == b"VEL":
                d["range_folded"] = (mat == 1)
            mom_out[mname] = d
        t_min, t_max = float(ts_vals.min()), float(ts_vals.max())
        out.append({
            "elev_num": int(el_num),
            "el_mean": el_mean,
            "ts_start": t_min,
            "ts_end": t_max,
            "ts_mid": 0.5 * (t_min + t_max),
            "vcp": vcp,
            "az": az_vals,
            "nyq": nyq_vals,
            "moments": mom_out,
        })
    out.sort(key=lambda s: s["ts_mid"])
    return {"stid": stid, "vcp": vcp, "sweeps": out}

def list_s3_keys(radar, day_str, hr_start, hr_end):
    y, m, d = day_str.split("-")
    keys = []
    for hr in range(hr_start, hr_end):
        prefix = f"{y}/{m}/{d}/{radar}/{radar}{y}{m}{d}_{hr:02d}"
        url = f"{S3_BASE}/?list-type=2&prefix={prefix}&max-keys=100"
        for attempt in range(3):
            try:
                data = urllib.request.urlopen(url, timeout=20).read()
                root = ET.fromstring(data)
                for el in root.findall(".//s3:Contents/s3:Key", NS):
                    k = el.text
                    if (k.endswith("_V06") or k.endswith("_V06.gz")) and "_MDM" not in k:
                        keys.append(k)
                break
            except Exception:
                time.sleep(0.5 * (attempt + 1))
    return sorted(set(keys))

def fetch_url_bytes(url, timeout=30):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                return resp.read()
        except Exception:
            time.sleep(0.4 * (attempt + 1))
    return None

def polar_to_latlon(rlat, rlon, az_deg, rng_km):
    az = np.radians(az_deg)
    d = rng_km / 6371.0
    lat1 = math.radians(rlat)
    lon1 = math.radians(rlon)
    lat2 = np.arcsin(math.sin(lat1)*np.cos(d) + math.cos(lat1)*np.sin(d)*np.cos(az))
    lon2 = lon1 + np.arctan2(np.sin(az)*np.sin(d)*np.cos(lat1), np.cos(d) - math.sin(lat1)*np.sin(lat2))
    return np.degrees(lat2), np.degrees(lon2)

def dealias_polar_vel(vel, az_deg, rng_km, nyq):
    v = vel.copy()
    if not np.isfinite(nyq) or nyq < 10.0:
        nyq = 25.0
    two_nyq = 2.0 * nyq
    nr, ng = v.shape
    az_rad = np.radians(az_deg)[:, None]
    cos_a = np.cos(az_rad)
    sin_a = np.sin(az_rad)
    v_bg = np.zeros_like(v)
    band_edges = np.arange(0, ng, 40)
    for b0 in band_edges:
        b1 = min(ng, b0 + 40)
        sub = v[:, b0:b1]
        ok = np.isfinite(sub)
        if ok.sum() < 200:
            continue
        rr, cc = np.where(ok)
        if len(rr) > 2000:
            step = max(1, len(rr) // 2000)
            rr, cc = rr[::step], cc[::step]
        vals = sub[rr, cc]
        azs = np.radians(az_deg[rr])
        u_grid = np.arange(-30, 31, 6, dtype=np.float32)
        v_grid = np.arange(-30, 31, 6, dtype=np.float32)
        ca, sa = np.cos(azs), np.sin(azs)
        # Vectorized VAD coarse search
        uu, vv = np.meshgrid(u_grid, v_grid, indexing="ij")
        uf, vf = uu.ravel()[:, None], vv.ravel()[:, None]
        vr_p = uf * sa[None, :] + vf * ca[None, :]
        ph = np.pi * (vals[None, :] - vr_p) / nyq
        coh = np.mean(np.cos(ph), axis=1)
        bi = int(np.argmax(coh))
        bu, bv = float(uu.ravel()[bi]), float(vv.ravel()[bi])
        # Fine local search
        u2 = np.linspace(bu - 5, bu + 5, 5, dtype=np.float32)
        v2 = np.linspace(bv - 5, bv + 5, 5, dtype=np.float32)
        uu2, vv2 = np.meshgrid(u2, v2, indexing="ij")
        vr_p2 = uu2.ravel()[:, None] * sa[None, :] + vv2.ravel()[:, None] * ca[None, :]
        coh2 = np.mean(np.cos(np.pi * (vals[None, :] - vr_p2) / nyq), axis=1)
        bi2 = int(np.argmax(coh2))
        fu, fv = float(uu2.ravel()[bi2]), float(vv2.ravel()[bi2])
        v_bg[:, b0:b1] = fu * sin_a + fv * cos_a
    # Unfold relative to VAD background
    diff = v - v_bg
    k = np.round(diff / two_nyq)
    v = np.where(np.isfinite(v), v - k * two_nyq, np.nan)
    return v.astype(np.float32)

def align_gates(mom_dict, fg_sub, gw_sub, ng_sub):
    data = mom_dict["data"]
    fg, gw = mom_dict["first_gate_km"], mom_dict["gate_width_km"]
    rng_t = fg_sub + np.arange(ng_sub, dtype=np.float32) * gw_sub
    idx = np.rint((rng_t - fg) / max(gw, 1e-3)).astype(np.int32)
    ok = (idx >= 0) & (idx < data.shape[1])
    out = np.full((data.shape[0], ng_sub), np.nan, dtype=np.float32)
    out[:, ok] = data[:, idx[ok]]
    return out

def resample_to_az(src_az, src_mat, dst_az):
    if len(src_az) == len(dst_az) and np.max(np.abs(src_az - dst_az)) < 0.35:
        return src_mat
    # Fast nearest-azimuth circular lookup
    s = np.sort(src_az)
    ord_s = np.argsort(src_az)
    idx = np.searchsorted(s, dst_az)
    i0 = (idx - 1) % len(s)
    i1 = idx % len(s)
    d0 = np.abs(((dst_az - s[i0]) + 180.0) % 360.0 - 180.0)
    d1 = np.abs(((dst_az - s[i1]) + 180.0) % 360.0 - 180.0)
    pick = np.where(d0 <= d1, i0, i1)
    return src_mat[ord_s[pick]]

def compute_kdp_approx(phi_deg, gate_width_km, rho, ref):
    p = phi_deg.copy()
    mask = np.isfinite(p) & np.isfinite(rho) & (rho >= 0.82) & np.isfinite(ref) & (ref >= 30.0)
    p[~mask] = np.nan
    step = max(3, int(round(2.25 / max(gate_width_km, 0.1))))
    if p.shape[1] <= 2 * step:
        return np.full_like(p, np.nan)
    dp = np.full_like(p, np.nan)
    diff = p[:, 2*step:] - p[:, :-2*step]
    diff = np.where(diff < -180.0, diff + 360.0, diff)
    diff = np.where(diff > 180.0, diff - 360.0, diff)
    kdp_val = 0.5 * diff / (2.0 * step * gate_width_km)
    kdp_val = np.where((kdp_val >= -2.0) & (kdp_val <= 15.0), kdp_val, np.nan)
    dp[:, step:-step] = kdp_val
    return dp

def compute_az_shear_polar(vel_u, az_deg, rng_km, half_arc_km=1.0):
    nr, ng = vel_u.shape
    d_az_rad = 2.0 * math.pi / nr
    out = np.full((nr, ng), np.nan, dtype=np.float32)
    steps = np.clip(np.round(half_arc_km / np.maximum(rng_km * d_az_rad, 0.05)).astype(np.int32), 1, 8)
    for s in np.unique(steps):
        cols = np.where(steps == s)[0]
        v_p = np.roll(vel_u[:, cols], -s, axis=0)
        v_m = np.roll(vel_u[:, cols], s, axis=0)
        denom = np.maximum(2.0 * rng_km[cols][None, :] * math.sin(s * d_az_rad), 0.15)
        out[:, cols] = (v_p - v_m) / denom
    return out

def prep_mid_sweep(sw):
    """Dealias & compute azimuthal shear once per higher-elevation sweep entering causal buffer."""
    mm_v = sw["moments"][b"VEL"]
    az = sw["az"]
    fg, gw = mm_v["first_gate_km"], mm_v["gate_width_km"]
    ng_full = mm_v["data"].shape[1]
    # Clip range to 165 km max (huge speedup for high-elevation sweeps where beam exits troposphere!)
    c_max = min(ng_full, int((165.0 - fg) / max(gw, 0.1)) + 1)
    if c_max < 20:
        return None
    vel_raw = mm_v["data"][:, :c_max]
    rf = mm_v.get("range_folded", np.zeros_like(vel_raw, dtype=bool))[:, :c_max]
    rng = fg + np.arange(c_max, dtype=np.float32) * gw
    nyq = float(np.nanmedian(sw["nyq"])) if np.isfinite(np.nanmedian(sw["nyq"])) else 25.0
    vc = np.where(rf, np.nan, vel_raw)
    vel_u = dealias_polar_vel(vc, az, rng, nyq)
    ref_mat = None
    if b"REF" in sw["moments"]:
        ref_mat = align_gates(sw["moments"][b"REF"], fg, gw, c_max)
        vel_u = np.where(np.isfinite(ref_mat) & (ref_mat >= 15.0), vel_u, np.nan)
    sh = compute_az_shear_polar(vel_u, az, rng, half_arc_km=1.5)
    return {
        "el_mean": float(sw["el_mean"]),
        "ts_mid": float(sw["ts_mid"]),
        "az": az,
        "rng": rng,
        "fg": float(fg),
        "gw": float(gw),
        "vel": vel_u,
        "ref": ref_mat,
        "sh": sh,
    }

def sample_polar_patch(mat, az_arr, fg, gw, x0_km, y0_km):
    """Sample a 24x24 storm-centered Cartesian tangent-plane patch from a polar radar array (nearest raw gate)."""
    if mat is None:
        return np.full((PATCH_SZ, PATCH_SZ), np.nan, dtype=np.float32)
    px = x0_km + GRID_DX
    py = y0_km + GRID_DY
    pr = np.hypot(px, py)
    paz = (np.degrees(np.arctan2(px, py)) + 360.0) % 360.0
    # Fast nearest-azimuth (assumes sorted az_arr)
    idx_a = np.searchsorted(az_arr, paz)
    nr = len(az_arr)
    i0 = (idx_a - 1) % nr
    i1 = idx_a % nr
    d0 = np.abs(((paz - az_arr[i0]) + 180.0) % 360.0 - 180.0)
    d1 = np.abs(((paz - az_arr[i1]) + 180.0) % 360.0 - 180.0)
    ai = np.where(d0 <= d1, i0, i1)
    gi = np.rint((pr - fg) / max(gw, 1e-3)).astype(np.int32)
    ok = (gi >= 0) & (gi < mat.shape[1])
    out = np.full((PATCH_SZ, PATCH_SZ), np.nan, dtype=np.float32)
    out[ok] = mat[ai[ok], gi[ok]]
    return out

def extract_mid_stats(msw, rlat, rlon, az0, rk, lat0, lon0):
    mnr = len(msw["az"])
    mid_daz = 2.0 * math.pi / mnr
    mr0 = int(np.argmin(np.abs(((msw["az"] - az0) + 180.0) % 360.0 - 180.0)))
    mc0 = int(np.clip(round((rk - msw["fg"]) / msw["gw"]), 0, len(msw["rng"]) - 1))
    mnaz = max(2, int(math.ceil(8.0 / max(rk * mid_daz, 0.2))))
    mngh = max(2, int(math.ceil(8.0 / msw["gw"])))
    ma = np.arange(mr0 - mnaz, mr0 + mnaz + 1) % mnr
    mg0 = max(0, mc0 - mngh)
    mg1 = min(len(msw["rng"]), mc0 + mngh + 1)
    m_sh_p = msw["sh"][ma, mg0:mg1]
    m_v_p = msw["vel"][ma, mg0:mg1]
    m_r_p = msw["ref"][ma, mg0:mg1] if msw["ref"] is not None else None
    mid_sh_max = mid_dv_max = mid_ref_max = tilt_km = np.nan
    if np.isfinite(m_sh_p).any():
        mid_sh_max = float(np.nanmax(m_sh_p))
        mi = np.unravel_index(np.nanargmax(m_sh_p), m_sh_p.shape)
        mlat, mlon = polar_to_latlon(rlat, rlon, float(msw["az"][ma[mi[0]]]), float(msw["rng"][mg0 + mi[1]]))
        tilt_km = math.hypot((mlon - lon0) * 111.32 * math.cos(math.radians(lat0)), (mlat - lat0) * 111.32)
    if np.isfinite(m_v_p).any():
        mid_dv_max = float(np.nanmax(m_v_p) - np.nanmin(m_v_p))
    if m_r_p is not None and np.isfinite(m_r_p).any():
        mid_ref_max = float(np.nanmax(m_r_p))
    return mid_sh_max, mid_dv_max, mid_ref_max, tilt_km

def pick_causal_mid_sweep(mid_buffer, cut_ts, rk, target_ht_km=4.0, hmin=2.0, hmax=6.5):
    """Pick the strictly causal completed mid-level sweep (ts <= cut_ts) closest to target_ht_km at range rk."""
    cands = []
    for msw in mid_buffer.values():
        age = cut_ts - msw["ts_mid"]
        if age < 0.0 or age > 600.0:
            continue
        h = beam_height_km(rk, msw["el_mean"])
        in_band = (hmin <= h <= hmax)
        # Prefer in-band tilts, then closest height to target, slight tie-break toward fresher sweeps
        score = (0 if in_band else 1, abs(h - target_ht_km) + 0.0005 * age)
        cands.append((score, h, age, msw))
    if not cands:
        return None, np.nan, np.nan
    cands.sort(key=lambda x: x[0])
    _, h, age, msw = cands[0]
    return msw, h, age

def process_single_cut_v7b(radar, rlat, rlon, vsw, dp_sw, mid_buffer, cut_ts, scan_key, cut_idx, n_cuts_vol, save_patches=True):
    if b"VEL" not in vsw["moments"]:
        return [], []
    vm = vsw["moments"][b"VEL"]
    vel = vm["data"]
    rf = vm.get("range_folded", np.zeros_like(vel, dtype=bool))
    az = vsw["az"]
    el_mean = float(vsw["el_mean"])
    nyq = float(np.nanmedian(vsw["nyq"])) if np.isfinite(np.nanmedian(vsw["nyq"])) else 25.0
    nr, ng = vel.shape
    fg, gw = vm["first_gate_km"], vm["gate_width_km"]
    rng = fg + np.arange(ng, dtype=np.float32) * gw
    c_min = max(0, int((RANGE_MIN_KM - 5.0 - fg) / gw))
    c_max = min(ng, int((RANGE_MAX_KM + 15.0 - fg) / gw) + 1)
    if c_max - c_min < 20:
        return [], []
    vel = vel[:, c_min:c_max]
    rf = rf[:, c_min:c_max]
    rng = rng[c_min:c_max]
    fg_sub = float(rng[0])
    ng_sub = len(rng)

    vel_clean = np.where(rf, np.nan, vel)
    vel_u = dealias_polar_vel(vel_clean, az, rng, nyq)

    dp_ts = float(dp_sw["ts_mid"]) if dp_sw is not None else np.nan
    dp_age_s = float(cut_ts - dp_ts) if dp_sw is not None else np.nan
    if dp_sw is not None and dp_age_s < -1e-6:
        raise AssertionError(f"CAUSALITY VIOLATION dp_sw: dp_age_s={dp_age_s}")

    if dp_sw is not None and b"REF" in dp_sw["moments"]:
        ref = resample_to_az(dp_sw["az"], align_gates(dp_sw["moments"][b"REF"], fg_sub, gw, ng_sub), az)
    elif b"REF" in vsw["moments"]:
        ref = align_gates(vsw["moments"][b"REF"], fg_sub, gw, ng_sub)
    else:
        ref = np.full_like(vel_u, np.nan)

    vel_ok = np.isfinite(vel_u) & np.isfinite(ref) & (ref >= 12.0)
    vel_m = np.where(vel_ok, vel_u, np.nan)

    zdr = rho = phi = kdp = None
    if dp_sw is not None:
        if b"ZDR" in dp_sw["moments"]:
            zdr = resample_to_az(dp_sw["az"], align_gates(dp_sw["moments"][b"ZDR"], fg_sub, gw, ng_sub), az)
        if b"RHO" in dp_sw["moments"]:
            rho = resample_to_az(dp_sw["az"], align_gates(dp_sw["moments"][b"RHO"], fg_sub, gw, ng_sub), az)
        if b"PHI" in dp_sw["moments"]:
            phi = resample_to_az(dp_sw["az"], align_gates(dp_sw["moments"][b"PHI"], fg_sub, gw, ng_sub), az)
            if rho is not None:
                kdp = compute_kdp_approx(phi, gw, rho, ref)
    sw_mat = align_gates(vsw["moments"][b"SW "], fg_sub, gw, ng_sub) if b"SW " in vsw["moments"] else None

    sh_tight = compute_az_shear_polar(vel_m, az, rng, half_arc_km=0.75)
    sh_meso = compute_az_shear_polar(vel_m, az, rng, half_arc_km=1.5)
    echo_mask = np.isfinite(ref) & (ref >= 20.0)
    if rho is not None:
        echo_mask &= ~(np.isfinite(rho) & (rho < 0.45) & (ref < 35.0))
    sh_tight_e = np.where(echo_mask, sh_tight, np.nan)
    sh_meso_e = np.where(echo_mask, sh_meso, np.nan)

    sh_pos = np.where(np.isfinite(sh_meso_e), np.maximum(sh_meso_e, 0.0), 0.0)
    sh_w = np.isfinite(sh_meso_e).astype(np.float32)
    sh_sm = uniform_filter(sh_pos, size=(3, 5), mode=("wrap", "nearest")) / np.maximum(uniform_filter(sh_w, size=(3, 5), mode=("wrap", "nearest")), 1e-3)
    sh_sm = np.where((sh_w > 0) & (rng[None, :] >= RANGE_MIN_KM) & (rng[None, :] <= RANGE_MAX_KM), sh_sm, 0.0)
    dv_g2g = np.roll(vel_m, -1, axis=0) - vel_m
    dv_g2g_e = np.where(echo_mask & np.isfinite(dv_g2g), dv_g2g, 0.0)
    dv_g2g_max_loc = maximum_filter(dv_g2g_e, size=(3, 5), mode=("wrap", "nearest"))

    pk_mask = (sh_sm == maximum_filter(sh_sm, size=(9, 25), mode=("wrap", "nearest"))) & (
        (sh_sm >= 3.2) | ((sh_sm >= 2.2) & (dv_g2g_max_loc >= 14.0))
    )
    rr, cc = np.where(pk_mask)
    if len(rr) == 0:
        return [], []

    scores = sh_sm[rr, cc] + 0.15 * dv_g2g_max_loc[rr, cc]
    order = np.argsort(-scores)
    cand_lat, cand_lon = polar_to_latlon(rlat, rlon, az[rr], rng[cc])
    keep, keep_xy = [], []
    for idx in order:
        la, lo = float(cand_lat[idx]), float(cand_lon[idx])
        if not (LAT_MIN <= la <= LAT_MAX and LON_MIN <= lo <= LON_MAX):
            continue
        x = (lo - rlon) * 111.32 * math.cos(math.radians(rlat))
        y = (la - rlat) * 111.32
        if any((x - kx)**2 + (y - ky)**2 < 36.0 for kx, ky in keep_xy):
            continue
        keep.append(idx)
        keep_xy.append((x, y))
        if len(keep) >= 50:
            break
    if not keep:
        return [], []

    conv_all = np.full_like(vel_m, np.nan)
    conv_all[:, 2:-2] = -(vel_m[:, 4:] - vel_m[:, :-4]) / (4.0 * gw)
    d_az_rad = 2.0 * math.pi / nr

    def patch_idx(r0, c0, rad_km):
        rk = float(rng[c0])
        naz = min(nr // 4, max(2, int(math.ceil(rad_km / max(rk * d_az_rad, 0.1)))))
        ng_h = max(2, int(math.ceil(rad_km / gw)))
        a_ids = (np.arange(r0 - naz, r0 + naz + 1)) % nr
        g0, g1 = max(0, c0 - ng_h), min(ng_sub, c0 + ng_h + 1)
        return a_ids, slice(g0, g1), g0

    rows = []
    patches = []
    for idx in keep:
        r0, c0 = int(rr[idx]), int(cc[idx])
        rk = float(rng[c0])
        az0 = float(az[r0])
        lat0, lon0 = float(cand_lat[idx]), float(cand_lon[idx])
        x0_km = rk * math.sin(math.radians(az0))
        y0_km = rk * math.cos(math.radians(az0))
        bh_km = beam_height_km(rk, el_mean)
        pix_area = max(0.02, rk * d_az_rad * gw)

        a4, g4, g4_0 = patch_idx(r0, c0, 4.0)
        sub_v = vel_m[a4, g4]
        v_valid = sub_v[np.isfinite(sub_v)]
        if len(v_valid) < 6:
            continue
        sub_rf = rf[a4, g4]
        sub_sh_t = sh_tight_e[a4, g4]
        sub_sh_m = sh_meso_e[a4, g4]
        sub_ref4 = ref[a4, g4]
        sub_conv = conv_all[a4, g4]

        sub_dv1 = np.roll(sub_v, -1, axis=0)[:-1, :] - sub_v[:-1, :]
        dv_g2g_max = float(np.nanmax(sub_dv1)) if np.isfinite(sub_dv1).any() else 0.0
        dv_2az = float(np.nanmax(sub_v[2:, :] - sub_v[:-2, :])) if sub_v.shape[0] > 2 and np.isfinite(sub_v[2:, :] - sub_v[:-2, :]).any() else dv_g2g_max
        dv_4az = float(np.nanmax(sub_v[4:, :] - sub_v[:-4, :])) if sub_v.shape[0] > 4 and np.isfinite(sub_v[4:, :] - sub_v[:-4, :]).any() else dv_2az
        v_max, v_min = float(np.nanmax(sub_v)), float(np.nanmin(sub_v))
        dv_box = v_max - v_min
        v_rot = 0.5 * dv_box
        im = np.unravel_index(np.nanargmax(sub_v), sub_v.shape)
        in_ = np.unravel_index(np.nanargmin(sub_v), sub_v.shape)
        d_az_pix = min(abs(im[0] - in_[0]), nr - abs(im[0] - in_[0]))
        d_g_pix = abs(im[1] - in_[1])
        couplet_diam_km = math.sqrt((d_az_pix * rk * d_az_rad)**2 + (d_g_pix * gw)**2)
        da_cyc = (a4[im[0]] - a4[in_[0]]) % nr
        is_cyc_orient = 1.0 if (0 < da_cyc < nr // 2) else (-1.0 if da_cyc > nr // 2 else 0.0)
        v_rot_cyc = v_rot if is_cyc_orient >= 0 else 0.5 * max(dv_g2g_max, dv_2az, dv_4az)

        st_v = sub_sh_t[np.isfinite(sub_sh_t)]
        sm_v = sub_sh_m[np.isfinite(sub_sh_m)]
        az_sh_max = float(np.max(sm_v)) if len(sm_v) else 0.0
        az_sh_tight_max = float(np.max(st_v)) if len(st_v) else 0.0
        az_sh_p95 = float(np.percentile(sm_v, 95)) if len(sm_v) else 0.0
        az_sh_mean = float(np.mean(np.maximum(sm_v, 0.0))) if len(sm_v) else 0.0
        az_sh_anti = float(-np.min(sm_v)) if len(sm_v) else 0.0
        area_sh4 = float((sm_v >= 4.0).sum() * pix_area) if len(sm_v) else 0.0
        area_sh8 = float((sm_v >= 8.0).sum() * pix_area) if len(sm_v) else 0.0
        area_sht10 = float((st_v >= 10.0).sum() * pix_area) if len(st_v) else 0.0
        conv_max = float(np.nanmax(sub_conv)) if np.isfinite(sub_conv).any() else 0.0
        rf_frac = float(sub_rf.mean())

        if sw_mat is not None:
            sub_sw = sw_mat[a4, g4]
            sw_ok = sub_sw[np.isfinite(sub_sw)]
            sw_max = float(np.max(sw_ok)) if len(sw_ok) else np.nan
            sw_mean = float(np.mean(sw_ok)) if len(sw_ok) else np.nan
        else:
            sw_max = sw_mean = np.nan

        a12, g12, g12_0 = patch_idx(r0, c0, 12.0)
        sub_ref12 = ref[a12, g12]
        r4_ok = sub_ref4[np.isfinite(sub_ref4)]
        r12_ok = sub_ref12[np.isfinite(sub_ref12)]
        ref_max_4 = float(np.max(r4_ok)) if len(r4_ok) else 0.0
        ref_p90_4 = float(np.percentile(r4_ok, 90)) if len(r4_ok) else 0.0
        ref_max_12 = float(np.max(r12_ok)) if len(r12_ok) else 0.0
        ref_area40 = float((r12_ok >= 40.0).sum() * pix_area) if len(r12_ok) else 0.0
        ref_area50 = float((r12_ok >= 50.0).sum() * pix_area) if len(r12_ok) else 0.0
        ref_area55 = float((r12_ok >= 55.0).sum() * pix_area) if len(r12_ok) else 0.0
        if sub_ref4.shape[1] > 4:
            gr = np.abs(sub_ref4[:, 4:] - sub_ref4[:, :-4]) / (4.0 * gw)
            ref_grad_max = float(np.nanmax(gr)) if np.isfinite(gr).any() else 0.0
        else:
            ref_grad_max = 0.0
        ref_notch_frac = float((np.where(np.isfinite(sub_ref4), sub_ref4, 0.0) < 25.0).mean()) if ref_max_12 >= 45.0 else 0.0

        zdr_max_12 = zdr_p95_12 = zdr_p90_12 = zdr_area25 = zdr_area35 = zdr_area45 = np.nan
        zdr_min_4 = zdr_mean_4 = zdr_arc_off_km = zdr_arc_dx = zdr_arc_dy = np.nan
        if zdr is not None:
            sz12 = zdr[a12, g12]
            sz4 = zdr[a4, g4]
            m_z12 = np.isfinite(sz12) & np.isfinite(sub_ref12) & (sub_ref12 >= 30.0) & (sz12 >= -1.0) & (sz12 <= 8.0)
            zv12 = sz12[m_z12]
            if len(zv12) >= 10:
                zdr_max_12 = float(np.percentile(zv12, 99))
                zdr_p95_12 = float(np.percentile(zv12, 95))
                zdr_p90_12 = float(np.percentile(zv12, 90))
                zdr_area25 = float((zv12 >= 2.5).sum() * pix_area)
                zdr_area35 = float((zv12 >= 3.5).sum() * pix_area)
                zdr_area45 = float((zv12 >= 4.5).sum() * pix_area)
                hi = m_z12 & (sz12 >= 3.0)
                if hi.sum() >= 3:
                    hi_r, hi_c = np.where(hi)
                    zlat, zlon = polar_to_latlon(rlat, rlon, az[a12[hi_r]], rng[g12_0 + hi_c])
                    zdr_arc_dx = float((np.mean(zlon) - lon0) * 111.32 * math.cos(math.radians(lat0)))
                    zdr_arc_dy = float((np.mean(zlat) - lat0) * 111.32)
                    zdr_arc_off_km = math.hypot(zdr_arc_dx, zdr_arc_dy)
            m_z4 = np.isfinite(sz4) & np.isfinite(sub_ref4) & (sub_ref4 >= 30.0) & (sz4 >= -2.0) & (sz4 <= 8.0)
            zv4 = sz4[m_z4]
            if len(zv4) >= 4:
                zdr_min_4 = float(np.percentile(zv4, 5))
                zdr_mean_4 = float(np.mean(zv4))

        kdp_max_12 = kdp_p95_12 = kdp_area2 = kdp_zdr_sep_km = np.nan
        if kdp is not None:
            sk12 = kdp[a12, g12]
            mk12 = np.isfinite(sk12) & np.isfinite(sub_ref12) & (sub_ref12 >= 35.0)
            kv12 = sk12[mk12]
            if len(kv12) >= 8:
                kdp_max_12 = float(np.percentile(kv12, 99))
                kdp_p95_12 = float(np.percentile(kv12, 95))
                kdp_area2 = float((kv12 >= 2.0).sum() * pix_area)
                hik = mk12 & (sk12 >= 2.0)
                if hik.sum() >= 3 and np.isfinite(zdr_arc_dx):
                    hr, hc = np.where(hik)
                    klat, klon = polar_to_latlon(rlat, rlon, az[a12[hr]], rng[g12_0 + hc])
                    kdx = float((np.mean(klon) - lon0) * 111.32 * math.cos(math.radians(lat0)))
                    kdy = float((np.mean(klat) - lat0) * 111.32)
                    kdp_zdr_sep_km = math.hypot(zdr_arc_dx - kdx, zdr_arc_dy - kdy)

        cc_min_3 = cc_p05_3 = cc_mean_3 = cc_area85_35 = cc_area80_40 = cc_area70_45 = tds_score = cc_zdr_at_min = np.nan
        if rho is not None:
            srh4 = rho[a4, g4]
            m_c = np.isfinite(srh4) & np.isfinite(sub_ref4) & (sub_ref4 >= 28.0) & (srh4 > 0.15) & (srh4 <= 1.05)
            cv = srh4[m_c]
            if len(cv) >= 5:
                cc_min_3 = float(np.min(cv))
                cc_p05_3 = float(np.percentile(cv, 5))
                cc_mean_3 = float(np.mean(cv))
                m85 = np.isfinite(srh4) & np.isfinite(sub_ref4) & (srh4 < 0.85) & (sub_ref4 >= 35.0) & (srh4 > 0.15)
                m80 = m85 & (srh4 < 0.80) & (sub_ref4 >= 40.0)
                m70 = m85 & (srh4 < 0.70) & (sub_ref4 >= 45.0)
                cc_area85_35 = float(m85.sum() * pix_area)
                cc_area80_40 = float(m80.sum() * pix_area)
                cc_area70_45 = float(m70.sum() * pix_area)
                m_t = np.isfinite(srh4) & np.isfinite(sub_ref4) & (sub_ref4 >= 30.0) & (srh4 > 0.15)
                if m_t.any():
                    ti = np.unravel_index(np.argmin(np.where(m_t, srh4, 9.9)), srh4.shape)
                    cmin_t, r_at_c = float(srh4[ti]), float(sub_ref4[ti])
                    tds_score = max(0.0, 0.90 - cmin_t) * max(0.0, min(1.0, (r_at_c - 25.0) / 30.0))
                    if zdr is not None:
                        cc_zdr_at_min = float(zdr[a4, g4][ti])

        # STRICTLY CAUSAL height-targeted mid-level tilt (target 4.0 km AGL, [2.0, 6.5] km band!)
        mid_sw, mid_ht_km, mid_age_s = pick_causal_mid_sweep(mid_buffer, cut_ts, rk, target_ht_km=4.0, hmin=2.0, hmax=6.5)
        mid_sh_max = mid_dv_max = mid_ref_max = ll_mid_ratio = tilt_km = mid_el = mid_ts = np.nan
        if mid_sw is not None:
            if mid_age_s < -1e-6:
                raise AssertionError(f"CAUSALITY VIOLATION mid_sw: mid_age_s={mid_age_s}")
            mid_el = mid_sw["el_mean"]
            mid_ts = mid_sw["ts_mid"]
            mid_sh_max, mid_dv_max, mid_ref_max, tilt_km = extract_mid_stats(mid_sw, rlat, rlon, az0, rk, lat0, lon0)
            if np.isfinite(mid_sh_max):
                ll_mid_ratio = az_sh_max / max(mid_sh_max, 1.5)

        # Multi-height vertical rotation profile (~1.0 km, ~2.5 km, ~4.5 km AGL, strictly causal)
        msw_1, ht_1, _ = pick_causal_mid_sweep(mid_buffer, cut_ts, rk, target_ht_km=1.0, hmin=0.4, hmax=1.8)
        msw_2, ht_2, _ = pick_causal_mid_sweep(mid_buffer, cut_ts, rk, target_ht_km=2.5, hmin=1.8, hmax=3.4)
        msw_4, ht_4, _ = pick_causal_mid_sweep(mid_buffer, cut_ts, rk, target_ht_km=4.5, hmin=3.4, hmax=6.5)
        sh_1 = dv_1 = sh_2 = dv_2 = sh_4 = dv_4 = np.nan
        if msw_1 is not None and (0.4 <= ht_1 <= 1.8):
            sh_1, dv_1, _, _ = extract_mid_stats(msw_1, rlat, rlon, az0, rk, lat0, lon0)
        elif 0.4 <= bh_km <= 1.8:
            sh_1, dv_1, ht_1 = az_sh_max, dv_box, bh_km
        if msw_2 is not None and (1.8 <= ht_2 <= 3.4):
            sh_2, dv_2, _, _ = extract_mid_stats(msw_2, rlat, rlon, az0, rk, lat0, lon0)
        if msw_4 is not None and (3.4 <= ht_4 <= 6.5):
            sh_4, dv_4, _, _ = extract_mid_stats(msw_4, rlat, rlon, az0, rk, lat0, lon0)

        # Extract Phase 7D compact storm-relative patch (24x24 @ 0.75 km, 9 channels, int8+mask)
        patch_idx_out = -1
        if save_patches:
            p_arr = np.empty((len(PATCH_CHANNELS), PATCH_SZ, PATCH_SZ), dtype=np.float32)
            p_arr[0] = sample_polar_patch(ref, az, fg_sub, gw, x0_km, y0_km)
            p_arr[1] = sample_polar_patch(vel_m, az, fg_sub, gw, x0_km, y0_km)
            p_arr[2] = sample_polar_patch(sh_meso_e, az, fg_sub, gw, x0_km, y0_km)
            p_arr[3] = sample_polar_patch(rho, az, fg_sub, gw, x0_km, y0_km)
            p_arr[4] = sample_polar_patch(zdr, az, fg_sub, gw, x0_km, y0_km)
            p_arr[5] = sample_polar_patch(kdp, az, fg_sub, gw, x0_km, y0_km)
            if mid_sw is not None:
                p_arr[6] = sample_polar_patch(mid_sw["ref"], mid_sw["az"], mid_sw["fg"], mid_sw["gw"], x0_km, y0_km)
                p_arr[7] = sample_polar_patch(mid_sw["vel"], mid_sw["az"], mid_sw["fg"], mid_sw["gw"], x0_km, y0_km)
                p_arr[8] = sample_polar_patch(mid_sw["sh"], mid_sw["az"], mid_sw["fg"], mid_sw["gw"], x0_km, y0_km)
            else:
                p_arr[6:] = np.nan
            patch_idx_out = len(patches)
            patches.append(quantize_patch(p_arr))

        rows.append({
            "radar": radar, "scan_key": scan_key, "ts_utc_s": float(cut_ts),
            "cut_idx_in_vol": int(cut_idx), "n_cuts_in_vol": int(n_cuts_vol),
            "el_deg": float(el_mean), "mid_el_deg": float(mid_el) if np.isfinite(mid_el) else np.nan,
            "low_el_deg": float(el_mean), "low_ht_km": float(bh_km),
            "beam_ht_km": float(bh_km), "mid_ht_km": float(mid_ht_km) if np.isfinite(mid_ht_km) else np.nan,
            "mid_ts_utc_s": float(mid_ts) if np.isfinite(mid_ts) else np.nan,
            "mid_age_s": float(mid_age_s) if np.isfinite(mid_age_s) else np.nan,
            "dp_ts_utc_s": float(dp_ts) if np.isfinite(dp_ts) else np.nan,
            "dp_age_s": float(dp_age_s) if np.isfinite(dp_age_s) else np.nan,
            "nyq_ms": nyq, "dist_km": rk, "az_deg": az0,
            "lat": lat0, "lon": lon0,
            "v_rot": v_rot, "v_rot_cyc": v_rot_cyc, "is_cyc_orient": is_cyc_orient,
            "dv_box": dv_box, "dv_g2g": dv_g2g_max, "dv_2az": dv_2az, "dv_4az": dv_4az,
            "couplet_diam_km": couplet_diam_km,
            "az_sh_max": az_sh_max, "az_sh_tight_max": az_sh_tight_max,
            "az_sh_p95": az_sh_p95, "az_sh_mean": az_sh_mean, "az_sh_anti": az_sh_anti,
            "area_sh4": area_sh4, "area_sh8": area_sh8, "area_sht10": area_sht10,
            "conv_max": conv_max, "rf_frac": rf_frac,
            "sw_max": sw_max, "sw_mean": sw_mean,
            "ref_max_4": ref_max_4, "ref_p90_4": ref_p90_4, "ref_max_12": ref_max_12,
            "ref_area40": ref_area40, "ref_area50": ref_area50, "ref_area55": ref_area55,
            "ref_grad_max": ref_grad_max, "ref_notch_frac": ref_notch_frac,
            "mid_sh_max": mid_sh_max, "mid_dv_max": mid_dv_max, "mid_ref_max": mid_ref_max,
            "ll_mid_ratio": ll_mid_ratio, "tilt_km": tilt_km,
            "prof_sh_1km": sh_1, "prof_dv_1km": dv_1,
            "prof_sh_2p5km": sh_2, "prof_dv_2p5km": dv_2,
            "prof_sh_4p5km": sh_4, "prof_dv_4p5km": dv_4,
            "zdr_max_12": zdr_max_12, "zdr_p95_12": zdr_p95_12, "zdr_p90_12": zdr_p90_12,
            "zdr_area25": zdr_area25, "zdr_area35": zdr_area35, "zdr_area45": zdr_area45,
            "zdr_min_4": zdr_min_4, "zdr_mean_4": zdr_mean_4,
            "zdr_arc_off_km": zdr_arc_off_km, "zdr_arc_dx": zdr_arc_dx, "zdr_arc_dy": zdr_arc_dy,
            "kdp_max_12": kdp_max_12, "kdp_p95_12": kdp_p95_12, "kdp_area2": kdp_area2,
            "kdp_zdr_sep_km": kdp_zdr_sep_km,
            "cc_min_3": cc_min_3, "cc_p05_3": cc_p05_3, "cc_mean_3": cc_mean_3,
            "cc_area85_35": cc_area85_35, "cc_area80_40": cc_area80_40, "cc_area70_45": cc_area70_45,
            "tds_score": tds_score, "cc_zdr_at_min": cc_zdr_at_min,
            "patch_row": int(patch_idx_out),
        })
    return rows, patches

def process_one_window(args):
    """Process one entire radar-window chronologically with strictly causal cross-volume buffers."""
    w, rlat, rlon, out_pq, out_npz, save_patches, max_elev, sails_min_dt, max_cuts_vol = args
    tw = time.time()
    keys = list_s3_keys(w["radar"], w["day"], w["hr_start"], w["hr_end"])
    if not keys:
        pd.DataFrame(columns=["radar","scan_key","ts_utc_s","day","is_tor_day","window_id"]).to_parquet(out_pq, index=False)
        return {"window_id": w["window_id"], "status": "no_keys", "keys": 0, "ok": 0, "cuts": 0, "objs": 0, "dt": round(time.time()-tw, 1), "patch_bytes": 0, "cuts_dist": {}}

    # Causal rolling buffers (ONLY completed sweeps with ts_mid <= cut_ts!)
    mid_buffer = {}   # el_bucket (rounded 0.5 deg) -> prepped mid sweep dict
    dp_buffer = []    # list of recent low-level DP sweeps (sorted chronologically)

    all_rows = []
    all_patches = []
    n_ok = n_cuts = n_err = 0
    cuts_dist = {}
    for key in keys:
        raw = fetch_url_bytes(f"{S3_BASE}/{key}")
        if raw is None:
            n_err += 1
            continue
        try:
            vol = parse_msg31_sweeps_v7b(raw, max_elev=max_elev)
        except Exception:
            n_err += 1
            continue
        finally:
            del raw  # immediately free raw NEXRAD bytes!
        sweeps = vol["sweeps"]
        if not sweeps:
            continue
        n_ok += 1

        # Pick up to max_cuts_vol (4) low-level 0.5 deg VEL cuts spaced >= sails_min_dt (90s) apart
        low_vels = [sw for sw in sweeps if b"VEL" in sw["moments"] and sw["el_mean"] <= 0.78]
        sel_vel_ids = set()
        sel_vels = []
        for sw in low_vels:
            if not sel_vels:
                sel_vels.append(sw); sel_vel_ids.add(id(sw))
            elif len(sel_vels) < max_cuts_vol and (sw["ts_mid"] - sel_vels[-1]["ts_mid"]) >= sails_min_dt:
                sel_vels.append(sw); sel_vel_ids.add(id(sw))
        nc_v = len(sel_vels)
        cuts_dist[str(nc_v)] = cuts_dist.get(str(nc_v), 0) + 1
        cut_num_map = {id(sw): ci for ci, sw in enumerate(sel_vels)}

        # Walk ALL sweeps in strict chronological order!
        for sw in sweeps:
            # Add completed low-level DP sweep to causal buffer
            if sw["el_mean"] <= 0.85 and (b"ZDR" in sw["moments"] or b"RHO" in sw["moments"]):
                dp_buffer.append(sw)
                # Trim stale > 600s
                cur_t = sw["ts_mid"]
                dp_buffer = [d for d in dp_buffer if (cur_t - d["ts_mid"]) <= 600.0]

            # If this is a selected low-level VEL cut, extract strictly using ONLY sweeps already completed (ts <= cut_ts)!
            if id(sw) in sel_vel_ids:
                cut_ts = float(sw["ts_mid"])
                # Pick most recent completed DP sweep with dp_ts <= cut_ts and age <= 360s
                dp_cands = [d for d in dp_buffer if 0.0 <= (cut_ts - d["ts_mid"]) <= 360.0]
                dp_sw = max(dp_cands, key=lambda d: d["ts_mid"]) if dp_cands else None
                r_list, p_list = process_single_cut_v7b(
                    w["radar"], rlat, rlon, sw, dp_sw, mid_buffer, cut_ts, key,
                    cut_num_map[id(sw)], nc_v, save_patches=save_patches
                )
                if p_list:
                    base_p = len(all_patches)
                    for rr_d in r_list:
                        if rr_d["patch_row"] >= 0:
                            rr_d["patch_row"] += base_p
                    all_patches.extend(p_list)
                all_rows.extend(r_list)
                n_cuts += 1

            # After processing cut (if any), promote completed higher-elevation VEL sweep (>=1.2 deg) into causal mid_buffer
            if sw["el_mean"] >= 1.2 and b"VEL" in sw["moments"]:
                msw = prep_mid_sweep(sw)
                if msw is not None:
                    bkey = round(msw["el_mean"] * 2.0) / 2.0  # 0.5-deg elevation bucket
                    mid_buffer[bkey] = msw
                    # Drop sweeps older than 650s
                    cur_t = msw["ts_mid"]
                    mid_buffer = {k: v for k, v in mid_buffer.items() if (cur_t - v["ts_mid"]) <= 650.0}

    patch_bytes = 0
    if save_patches and all_patches:
        parr = np.stack(all_patches, axis=0)  # [N, 9, 24, 24] int8
        np.savez_compressed(out_npz, patches=parr, channels=np.array(PATCH_CHANNELS), dx_km=np.float32(PATCH_DX_KM))
        patch_bytes = os.path.getsize(out_npz)
        del parr

    if all_rows:
        df = pd.DataFrame(all_rows)
        df["window_id"] = w["window_id"]
        df["day"] = w["day"]
        df["yr"] = int(w["yr"])
        df["is_tor_day"] = bool(w["is_tor_day"])
        df["is_orig_p2"] = bool(w.get("is_orig_p2", False))
        df["synoptic_event_id"] = w["synoptic_event_id"]
        df = df.sort_values(["ts_utc_s", "az_sh_max"], ascending=[True, False]).reset_index(drop=True)
        df.to_parquet(out_pq, index=False)
    else:
        pd.DataFrame(columns=["radar","scan_key","ts_utc_s","day","is_tor_day","window_id"]).to_parquet(out_pq, index=False)

    return {
        "window_id": w["window_id"], "status": "ok", "keys": len(keys), "ok": n_ok, "err": n_err,
        "cuts": n_cuts, "objs": len(all_rows), "dt": round(time.time()-tw, 1),
        "patch_bytes": patch_bytes, "cuts_dist": cuts_dist,
    }

def main():
    SCANS_DIR.mkdir(parents=True, exist_ok=True)
    PATCH_DIR.mkdir(parents=True, exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(BASE_DIR / "archive_manifest_v7b.json"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only-orig", action="store_true")
    ap.add_argument("--only-year", type=int, default=None)
    ap.add_argument("--window-id", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-patches", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--max-elev", type=float, default=14.0)
    ap.add_argument("--sails-min-dt", type=float, default=90.0)
    ap.add_argument("--max-cuts-vol", type=int, default=4)
    args = ap.parse_args()

    with open(args.manifest) as f:
        man = json.load(f)
    radars = man["radars"]
    windows = man["tier1_windows"]
    # HARD SAFETY GUARD: refuse anything except tier1!
    windows = [w for w in windows if w["tier"] == "tier1"]
    if args.only_orig:
        windows = [w for w in windows if w.get("is_orig_p2", False)]
    if args.only_year is not None:
        windows = [w for w in windows if w["yr"] == args.only_year]
    if args.window_id:
        windows = [w for w in windows if w["window_id"] == args.window_id]

    todo = []
    for w in windows:
        out_pq = SCANS_DIR / f"{w['window_id']}.parquet"
        out_npz = PATCH_DIR / f"{w['window_id']}.npz"
        if out_pq.exists() and not args.overwrite:
            continue
        rlat, rlon = radars[w["radar"]]
        todo.append((w, rlat, rlon, str(out_pq), str(out_npz), not args.no_patches, args.max_elev, args.sails_min_dt, args.max_cuts_vol))
    if args.limit:
        todo = todo[:args.limit]

    print(f"Phase 7B Extractor: {len(todo)} Tier-1 windows | workers={args.workers} | max_elev={args.max_elev} | sails_dt>={args.sails_min_dt}s | max_cuts={args.max_cuts_vol} | patches={not args.no_patches}", flush=True)
    t0 = time.time()
    tot_scans = tot_cuts = tot_objs = tot_pbytes = 0
    tot_cdist = {}
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_one_window, t) for t in todo]
        for i, fu in enumerate(as_completed(futs), 1):
            res = fu.result()
            results.append(res)
            tot_scans += res["ok"]
            tot_cuts += res["cuts"]
            tot_objs += res["objs"]
            tot_pbytes += res["patch_bytes"]
            for k, v in res["cuts_dist"].items():
                tot_cdist[k] = tot_cdist.get(k, 0) + v
            print(f"[{i:3d}/{len(todo)}] {res['window_id']:34s} | ok={res['ok']:3d}/{res['keys']:3d} cuts={res['cuts']:3d} objs={res['objs']:4d} patch={res['patch_bytes']/1e6:5.2f}MB | {res['dt']:5.1f}s | cum={tot_objs} objs, {tot_pbytes/1e9:.2f}GB, {(time.time()-t0)/60:.1f}m", flush=True)

    meta = {
        "n_windows_run": len(results),
        "tot_scans_ok": tot_scans, "tot_cuts": tot_cuts, "tot_objs": tot_objs,
        "tot_patch_gb": round(tot_pbytes / 1e9, 4),
        "bytes_per_obj": round(tot_pbytes / max(tot_objs, 1), 1),
        "cuts_per_vol_dist": tot_cdist,
        "runtime_s": round(time.time() - t0, 1),
    }
    print("SUMMARY:", json.dumps(meta, indent=2), flush=True)

if __name__ == "__main__":
    main()