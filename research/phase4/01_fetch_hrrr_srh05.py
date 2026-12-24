"""Phase 4 Family 1: HRRR-derived 0-500 m Storm-Relative Helicity (SRH05) + low-level shear/veer.

Real-time honesty: for forecast issue time t, use ONLY HRRR cycle (t - 2h) forecast hour f02,
which is valid at t and was disseminated ~ t-70 min (same earlier-run convention as Phase 3 UH).

HRRR AWS wrfsfc has NO 0-500 m HLCY (only 0-1 km & 0-3 km), so SRH05 is computed exactly from the
wrfnat hybrid-level winds (levels 1..10, ~10 m .. ~1375 m AGL) + same-file Bunkers storm motion
(USTM/VSTM 0-6 km), using HRRR's own SRH definition:
    SRH = sum_k [ (u_{k+1} - c_u)(v_k - c_v) - (u_k - c_u)(v_{k+1} - c_v) ]
with the profile linearly interpolated (in height AGL) to exactly 500 m and 1000 m AGL.
Validation: profile-integrated SRH01 vs HRRR's published HLCY 0-1 km (reported in coverage JSON).

2024-2025 test set is STRICTLY LOCKED (only manifest hours <= 2023 are processed).
"""
import os
import json, time, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
import requests
import eccodes
from scipy.sparse import csr_matrix

P1_DATA = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1/data"
P1B_CACHE = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1b/cache"
P4 = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase4"
CACHE = P4 / "cache"
CHUNK_DIR = CACHE / "srh05_chunks"
CHUNK_DIR.mkdir(parents=True, exist_ok=True)
OUT_NPZ = CACHE / "srh05_hrrr_7k.npz"

N_WORKERS = 10
CHUNK_SIZE = 250
NLV = 10

PIX_FIELDS = ["srh05", "srh01", "srh03_hrrr", "shr05", "shr01", "veer05", "bwd05", "bwd01"]

_G = {}

def _build_mean_csr(pix_lists, n_pix):
    rows, cols, data = [], [], []
    for i, idxs in enumerate(pix_lists):
        m = len(idxs)
        rows.append(np.full(m, i, dtype=np.int32)); cols.append(idxs.astype(np.int32))
        data.append(np.full(m, 1.0 / m, dtype=np.float32))
    return csr_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), shape=(len(pix_lists), n_pix))

def _init_worker():
    from pyproj import Transformer
    from scipy.spatial import cKDTree
    d = np.load(P1B_CACHE / "hrrr_grid_lookup.npz", allow_pickle=True)
    bbox_idx = d["bbox_idx"]
    _G["bbox_idx"] = bbox_idx
    _G["local_pix"] = [x.astype(np.int32) for x in d["local_pix"].tolist()]
    agl = np.load(CACHE / "hrrr_hybrid_agl.npz")["agl_levels1_10"]
    _G["agl"] = agl.reshape(agl.shape[0], -1)[:, bbox_idx].astype(np.float64)
    ll = np.load(CACHE / "hrrr_latlon.npz")
    tf = Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True)
    bx, by = tf.transform(ll["lon"][bbox_idx].astype(np.float64), ll["lat"][bbox_idx].astype(np.float64))
    _G["tree"] = cKDTree(np.column_stack([bx, by]))
    grid = pd.read_parquet(P1_DATA / "grid_cells.parquet").sort_values("cell_id").reset_index(drop=True)
    _G["cx"] = grid["x_center_m"].to_numpy(); _G["cy"] = grid["y_center_m"].to_numpy()
    rc = {(int(r), int(c)): i for i, (r, c) in enumerate(zip(grid["row_idx"], grid["col_idx"]))}
    _G["nbrs"] = [[rc[(int(r)+dr, int(c)+dc)] for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (int(r)+dr, int(c)+dc) in rc]
                 for r, c in zip(grid["row_idx"], grid["col_idx"])]
    s = requests.Session()
    s.mount("https://", requests.adapters.HTTPAdapter(pool_connections=8, pool_maxsize=8, max_retries=2))
    s.headers.update({"User-Agent": "tornado-research-phase4/1.0"})
    _G["sess"] = s

def _parse_idx(txt):
    ps = []
    for l in txt.splitlines():
        p = l.split(":")
        if len(p) >= 5:
            ps.append((int(p[1]), p[3], p[4]))
    return ps

def _get(sess, url, rng=None):
    for att in range(3):
        try:
            r = sess.get(url, headers=({"Range": rng} if rng else None), timeout=40)
            if r.status_code in (200, 206):
                return r.content, 200
            if r.status_code == 404:
                return None, 404
        except Exception:
            time.sleep(1 + att)
    return None, -1

def _decode(buf, bbox_idx):
    gid = eccodes.codes_new_from_message(buf)
    try:
        v = eccodes.codes_get_values(gid)
    finally:
        eccodes.codes_release(gid)
    a = v[bbox_idx].astype(np.float64)
    return np.where(np.isfinite(a) & (np.abs(a) < 1e6), a, np.nan)

def _msgs(buf):
    pos = 0
    while pos < len(buf) - 16:
        i = buf.find(b"GRIB", pos)
        if i < 0 or i + 16 > len(buf):
            break
        ml = int.from_bytes(buf[i+8:i+16], "big")
        if ml <= 16 or i + ml > len(buf):
            break
        yield buf[i:i+ml]
        pos = i + ml

def _fetch_ranges(sess, url, spans):
    """spans: list of (start, end). merge close spans, return concatenated bytes."""
    spans = sorted(spans)
    merged = []
    for s, e in spans:
        if merged and s - merged[-1][1] <= 200_000:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    out = []
    nbytes = 0
    for s, e in merged:
        b, st = _get(sess, url, f"bytes={s}-{e}")
        if b is None:
            return None, nbytes
        out.append(b); nbytes += len(b)
    return b"".join(out), nbytes

def _spans_for(ps, pred):
    spans = []
    for i, (off, var, lev) in enumerate(ps):
        if pred(var, lev):
            end = ps[i+1][0] - 1 if i + 1 < len(ps) else off + 4_000_000
            spans.append((off, end))
    return spans

def _interp_profile(prof, agl, z_top):
    """prof: (L, n) values at heights agl (L, n). Return profile arrays at levels <= z_top plus interpolated at z_top."""
    L = prof.shape[0]
    # index of last level strictly below z_top (per pixel)
    below = agl < z_top
    k_last = below.sum(axis=0) - 1  # last index below
    k_last = np.clip(k_last, 0, L - 2)
    cols = np.arange(prof.shape[1])
    z0 = agl[k_last, cols]; z1 = agl[k_last + 1, cols]
    p0 = prof[k_last, cols]; p1 = prof[k_last + 1, cols]
    w = (z_top - z0) / np.maximum(z1 - z0, 1e-3)
    ptop = p0 + w * (p1 - p0)
    return k_last, ptop

def _srh_to(u, v, agl, cu, cv, z_top):
    """Integrate SRH from level 1 up to z_top. u,v: (L,n)."""
    k_last, utop = _interp_profile(u, agl, z_top)
    _, vtop = _interp_profile(v, agl, z_top)
    L, n = u.shape
    srh = np.zeros(n)
    for k in range(L - 1):
        incr = (u[k+1] - cu) * (v[k] - cv) - (u[k] - cu) * (v[k+1] - cv)
        srh += np.where(k < k_last, incr, 0.0)
    cols = np.arange(n)
    uk = u[k_last, cols]; vk = v[k_last, cols]
    srh += (utop - cu) * (vk - cv) - (uk - cu) * (vtop - cv)
    return srh, utop, vtop

def _wind_at(u, agl, z):
    _, top = _interp_profile(u, agl, z)
    return top

def _fetch_valid(ts_iso):
    ts = pd.Timestamp(ts_iso)
    run = ts - pd.Timedelta(hours=2)
    ds, hh = run.strftime("%Y%m%d"), run.strftime("%H")
    sess = _G["sess"]; bbox = _G["bbox_idx"]; agl = _G["agl"]
    res = {"status": "ok", "bytes": 0, "src_back": 0}
    bn = bs = None; nb1 = nb2 = 0; pn = pf = None
    statuses = []
    # Primary: cycle t-2h f02 (valid t). Fallback (still valid at t, even older issuance => honest):
    # cycle t-3h f03, then cycle t-4h f04, used only when wrfnat is absent from the AWS archive.
    for back, fh in ((2, 2), (3, 3), (4, 4)):
        run = ts - pd.Timedelta(hours=back)
        ds, hh = run.strftime("%Y%m%d"), run.strftime("%H")
        nat = f"https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{ds}/conus/hrrr.t{hh}z.wrfnatf{fh:02d}.grib2"
        sfc = f"https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{ds}/conus/hrrr.t{hh}z.wrfsfcf{fh:02d}.grib2"
        inat, st1 = _get(sess, nat + ".idx")
        isfc, st2 = _get(sess, sfc + ".idx")
        if inat is None or isfc is None:
            statuses.append(f"{st1}:{st2}"); continue
        pn = _parse_idx(inat.decode()); pf = _parse_idx(isfc.decode())
        want_nat = lambda var, lev: var in ("UGRD", "VGRD") and "hybrid" in lev and int(lev.split()[0]) <= NLV
        bn, nb1 = _fetch_ranges(sess, nat, _spans_for(pn, want_nat))
        want_sfc = lambda var, lev: (var == "HLCY" and lev in ("1000-0 m above ground", "3000-0 m above ground")) or (var in ("USTM", "VSTM") and lev == "0-6000 m above ground")
        bs, nb2 = _fetch_ranges(sess, sfc, _spans_for(pf, want_sfc))
        if bn is not None and bs is not None:
            res["src_back"] = back
            break
        bn = bs = None
    if bn is None or bs is None:
        res["status"] = "missing:" + ",".join(statuses)
        return res
    res["bytes"] = nb1 + nb2
    if bn is None or bs is None:
        res["status"] = "data_missing"
        return res
    U = {}; V = {}; S = {}
    for m in _msgs(bn):
        gid = eccodes.codes_new_from_message(m)
        sn = eccodes.codes_get(gid, "shortName"); lv = eccodes.codes_get(gid, "level")
        eccodes.codes_release(gid)
        if sn in ("u", "ugrd", "10u"):
            U[int(lv)] = _decode(m, bbox)
        elif sn in ("v", "vgrd", "10v"):
            V[int(lv)] = _decode(m, bbox)
    for m in _msgs(bs):
        gid = eccodes.codes_new_from_message(m)
        sn = eccodes.codes_get(gid, "shortName")
        try:
            tl = eccodes.codes_get(gid, "topLevel"); bl = eccodes.codes_get(gid, "bottomLevel")
        except Exception:
            tl = bl = None
        eccodes.codes_release(gid)
        if sn == "hlcy":
            S[f"hlcy{int(tl)}"] = _decode(m, bbox)
        elif sn in ("ustm", "vstm"):
            S[sn] = _decode(m, bbox)
    if len(U) < NLV or len(V) < NLV or not all(k in S for k in ("hlcy1000", "hlcy3000", "ustm", "vstm")):
        res["status"] = f"fields_missing:U{len(U)}:V{len(V)}:{sorted(S)}"
        return res
    u = np.stack([U[k] for k in range(1, NLV + 1)])
    v = np.stack([V[k] for k in range(1, NLV + 1)])
    cu = S["ustm"]; cv = S["vstm"]
    srh05, u500, v500 = _srh_to(u, v, agl, cu, cv, 500.0)
    srh01, u1000, v1000 = _srh_to(u, v, agl, cu, cv, 1000.0)
    shr05 = np.hypot(u500 - u[0], v500 - v[0])
    shr01 = np.hypot(u1000 - u[0], v1000 - v[0])
    bwd05 = np.hypot(u500 - u[0], v500 - v[0])
    # veer: signed turning angle (deg) from lowest level wind to 500 m wind (positive = veering/clockwise)
    ang0 = np.arctan2(u[0], v[0]); ang5 = np.arctan2(u500, v500)
    veer05 = (np.degrees(ang5 - ang0) + 180.0) % 360.0 - 180.0
    px = {
        "srh05": srh05, "srh01": srh01, "srh03_hrrr": S["hlcy3000"],
        "shr05": shr05, "shr01": shr01, "veer05": veer05, "bwd05": bwd05, "bwd01": shr01,
        "hlcy1000": S["hlcy1000"], "ustm": cu, "vstm": cv,
    }
    res["px"] = {k: a.astype(np.float32) for k, a in px.items()}
    return res

def _process_hour(args):
    """Fetch fields valid at t and at t-1h, aggregate to 263 cells inside the worker (no pixel dumps)."""
    li, ts_iso = args
    ts = pd.Timestamp(ts_iso)
    rn = _fetch_valid(ts.isoformat())
    out = {"li": li, "status": rn["status"], "bytes": rn["bytes"], "src_back": rn.get("src_back", 0), "prev_ok": False}
    if rn["status"] != "ok":
        return out
    rp = _fetch_valid((ts - pd.Timedelta(hours=1)).isoformat())
    out["bytes"] += rp["bytes"]
    pp = rp["px"] if rp["status"] == "ok" else None
    out["prev_ok"] = pp is not None
    f = aggregate(rn["px"], pp, _G)
    for i in range(263):
        nb = _G["nbrs"][i]
        f[i, 24] = np.nanmax(f[nb, 1])
        f[i, 25] = np.nanmax(f[nb, 8])
    out["feat"] = f
    a = rn["px"]["srh01"]; b = rn["px"]["hlcy1000"]
    m = np.isfinite(a) & np.isfinite(b)
    out["val"] = (float(np.corrcoef(a[m], b[m])[0, 1]), float(np.mean(a[m])), float(np.mean(b[m])))
    return out

FEAT_NAMES = [
    # local 20 km disk
    "s5_srh05_mean", "s5_srh05_max", "s5_srh05_p90", "s5_srh05_min",
    "s5_srh01_mean", "s5_srh01_max", "s5_srh03_mean", "s5_srh03_max",
    "s5_ratio_srh05_srh01", "s5_ratio_srh05_srh03",
    "s5_shr05_mean", "s5_shr05_max", "s5_shr01_mean", "s5_ratio_shr05_shr01",
    "s5_veer05_mean", "s5_ustm", "s5_vstm",
    # storm-motion upstream (storms arrive FROM -c): 1 h and 2 h displacement
    "s5_up1h_srh05_mean", "s5_up1h_srh05_max", "s5_up2h_srh05_mean", "s5_up2h_srh05_max",
    "s5_up1h_srh01_mean", "s5_up1h_ratio_srh05_srh01",
    # storm-motion downstream 1 h (environment the storm is moving into)
    "s5_dn1h_srh05_mean",
    # 3x3 neighbourhood max
    "s5_srh05_3x3max", "s5_ratio_3x3max",
    # trend vs 1 h earlier valid time (cycle t-3h f02 -> valid t-1h): change in local SRH05
    "s5_srh05_trend1h", "s5_srh05_prev1h_mean",
    "s5_avail",
]

def aggregate(px_now, px_prev, G):
    local = G["local_pix"]
    out = np.full((263, len(FEAT_NAMES)), np.nan, dtype=np.float32)
    def stats(a, idx):
        v = a[idx]
        v = v[np.isfinite(v)]
        if v.size == 0:
            return np.nan, np.nan, np.nan, np.nan
        return v.mean(), v.max(), np.percentile(v, 90), v.min()
    srh05 = px_now["srh05"]; srh01 = px_now["srh01"]; srh03 = px_now["srh03_hrrr"]
    lm = np.zeros(263); l01 = np.zeros(263); l03 = np.zeros(263); lmax = np.zeros(263)
    for i, idx in enumerate(local):
        m, mx, p90, mn = stats(srh05, idx)
        out[i, 0:4] = (m, mx, p90, mn); lm[i] = m; lmax[i] = mx
        m1, mx1, _, _ = stats(srh01, idx); out[i, 4] = m1; out[i, 5] = mx1; l01[i] = m1
        m3, mx3, _, _ = stats(srh03, idx); out[i, 6] = m3; out[i, 7] = mx3; l03[i] = m3
        out[i, 10], out[i, 11], _, _ = stats(px_now["shr05"], idx)
        out[i, 12], _, _, _ = stats(px_now["shr01"], idx)
        out[i, 14], _, _, _ = stats(px_now["veer05"], idx)
        out[i, 15], _, _, _ = stats(px_now["ustm"], idx)
        out[i, 16], _, _, _ = stats(px_now["vstm"], idx)
    out[:, 8] = lm / (np.abs(l01) + 25.0)
    out[:, 9] = lm / (np.abs(l03) + 50.0)
    out[:, 13] = out[:, 10] / (out[:, 12] + 1.0)
    # storm-motion upstream / downstream disks (28 km radius)
    tree = G["tree"]
    for i in range(263):
        cu = out[i, 15]; cv = out[i, 16]
        if not (np.isfinite(cu) and np.isfinite(cv)):
            continue
        for tag, mult, cols in (("up1", -3600.0, (17, 18)), ("up2", -7200.0, (19, 20)), ("dn1", 3600.0, (23,))):
            qx = G["cx"][i] + mult * cu; qy = G["cy"][i] + mult * cv
            idx = np.asarray(tree.query_ball_point([qx, qy], r=28_000.0), dtype=np.int32)
            if idx.size == 0:
                continue
            m, mx, _, _ = stats(srh05, idx)
            out[i, cols[0]] = m
            if len(cols) > 1:
                out[i, cols[1]] = mx
            if tag == "up1":
                m1, _, _, _ = stats(srh01, idx)
                out[i, 21] = m1
                out[i, 22] = m1 * 0 + m / (abs(m1) + 25.0)
    # 3x3 max filled later by caller (needs grid rc map)
    if px_prev is not None:
        for i, idx in enumerate(local):
            m, _, _, _ = stats(px_prev["srh05"], idx)
            out[i, 27] = m
        out[:, 26] = out[:, 0] - out[:, 27]
    out[:, 28] = 1.0
    return out

def main():
    t0 = time.time()
    man = np.load(P1B_CACHE / "active_hours_manifest.npz")
    hours = pd.date_range("2015-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz="UTC")
    hrs = np.sort(man["all_pull_hours"].astype(np.int64))
    assert hours[hrs].year.max() <= 2023, "LOCKED TEST VIOLATION"
    keys = [int(h) for h in hrs]
    print(f"SRH05 fetch: {len(hrs)} active hours (each: fields valid at t and t-1h); workers={N_WORKERS}", flush=True)
    feats = np.full((len(hrs), 263, len(FEAT_NAMES)), np.nan, dtype=np.float32)
    ok = np.zeros(len(hrs), bool); okp = np.zeros(len(hrs), bool); src = np.zeros(len(hrs), np.int8)
    vals = []
    n_chunks = (len(keys) + CHUNK_SIZE - 1) // CHUNK_SIZE
    tot_bytes = 0
    statuses = {}
    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_init_worker) as ex:
        for ci in range(n_chunks):
            cp = CHUNK_DIR / f"chunk_{ci:03d}.npz"
            s_i = ci * CHUNK_SIZE; e_i = min(len(keys), s_i + CHUNK_SIZE)
            if cp.exists():
                d = np.load(cp, allow_pickle=True)
                feats[s_i:e_i] = d["feats"]; ok[s_i:e_i] = d["ok"]; okp[s_i:e_i] = d["okp"]; src[s_i:e_i] = d["src"]
                vals.extend(d["vals"].tolist())
                print(f"  chunk {ci+1}/{n_chunks} cached", flush=True)
                continue
            tc = time.time()
            futs = [ex.submit(_process_hour, (j, hours[k].isoformat())) for j, k in enumerate(keys[s_i:e_i])]
            cst = []
            cf = np.full((e_i - s_i, 263, len(FEAT_NAMES)), np.nan, np.float32)
            co = np.zeros(e_i - s_i, bool); cop = np.zeros(e_i - s_i, bool); cs = np.zeros(e_i - s_i, np.int8); cv = []
            for f in as_completed(futs):
                r = f.result()
                j = r["li"]; tot_bytes += r.get("bytes", 0)
                statuses[r["status"]] = statuses.get(r["status"], 0) + 1
                if r["status"] == "ok":
                    cf[j] = r["feat"]; co[j] = True; cop[j] = r["prev_ok"]; cs[j] = r["src_back"]; cv.append(r["val"])
                else:
                    cf[j, :, 28] = 0.0
            np.savez(cp, feats=cf, ok=co, okp=cop, src=cs, vals=np.array(cv, dtype=np.float64).reshape(-1, 3))
            feats[s_i:e_i] = cf; ok[s_i:e_i] = co; okp[s_i:e_i] = cop; src[s_i:e_i] = cs; vals.extend(cv)
            dt = time.time() - tc
            print(f"  chunk {ci+1}/{n_chunks}: ok={int(co.sum())}/{e_i-s_i} {(e_i-s_i)/dt:.2f} hr/s {tot_bytes/1e9:.1f} GB ETA {(len(keys)-e_i)/max((e_i-s_i)/dt,1e-3):.0f}s", flush=True)
    feats[~ok, 28] = 0.0
    np.savez_compressed(OUT_NPZ, hour_idx=hrs.astype(np.int32), features=feats, ok_mask=ok, ok_prev=okp, src_back=src,
                        feature_names=np.array(FEAT_NAMES, dtype=object))
    yrs = hours[hrs].year.to_numpy()
    cov = {"total_hours": int(len(hrs)), "ok_hours": int(ok.sum()), "by_year": {}, "status_counts": statuses}
    for y in range(2015, 2024):
        m = yrs == y
        cov["by_year"][str(y)] = {"n": int(m.sum()), "ok_pct": round(100 * float(ok[m].mean()), 1) if m.any() else None,
                                  "trend_ok_pct": round(100 * float(okp[m].mean()), 1) if m.any() else None,
                                  "fallback_older_cycle_pct": round(100 * float((src[m] > 2).mean()), 1) if m.any() else None}
    vp = np.array(vals)
    cov["validation_profile_srh01_vs_hrrr_hlcy01"] = {"n_hours": len(vp), "mean_pixel_corr": round(float(vp[:, 0].mean()), 4),
                                                     "mean_profile_srh01": round(float(vp[:, 1].mean()), 2), "mean_hrrr_hlcy01": round(float(vp[:, 2].mean()), 2)}
    cov["gb_downloaded"] = round(tot_bytes / 1e9, 1)
    cov["elapsed_sec"] = round(time.time() - t0, 1)
    cov["source"] = "HRRR cycle t-2h f02 (valid t; fallback t-3h f03 / t-4h f04 if wrfnat absent): wrfnat hybrid levels 1-10 U/V + wrfsfc USTM/VSTM/HLCY"
    cov["feature_names"] = FEAT_NAMES
    (CACHE / "srh05_coverage.json").write_text(json.dumps(cov, indent=2))
    print(json.dumps(cov, indent=1), flush=True)

if __name__ == "__main__":
    main()
