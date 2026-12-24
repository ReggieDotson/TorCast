"""Stage 1: Fast Parallel Earlier-Run (t - 2h) HRRR Forecast Updraft Helicity (MXUPHL) Fetcher.

Strict real-time operational honesty:
  For issue time t, pulls ONLY from HRRR cycle (t - 2h)!
  - f04 (3-4h max fcst) covers target window t+1 .. t+2 (exact 1-2 hr lead!)
  - f06 (5-6h max fcst) covers target window t+3 .. t+4
  - f08 (7-8h max fcst) covers target window t+5 .. t+6
  Extracts: MXUPHL 2-5km (2015-2023), MXUPHL 0-2km (HRRR v3/v4 July 2018+; NaN when absent!),
            MAXUVV (f04), REFC (f04/f06/f08), USTM/VSTM (f04 Bunkers right-mover storm motion!).

Uses ProcessPoolExecutor + persistent HTTP sessions + contiguous byte-range merging + eccodes decode.
2024-2025 test set is STRICTLY LOCKED!
"""
import os
import json, time, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import requests
import eccodes
from scipy.sparse import csr_matrix

P1_DATA = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1/data"
P1B_CACHE = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1b/cache"
P3_CACHE = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase3/cache"
CHUNK_DIR = P3_CACHE / "hrrr_uh_chunks"
CHUNK_DIR.mkdir(parents=True, exist_ok=True)
OUT_NPZ = P3_CACHE / "hrrr_uh_earlier_run.npz"

N_WORKERS = 20
CHUNK_SIZE = 250
UP_PROBES = ["W120", "SW120", "S120", "W240", "SW240", "S240"]

FEAT_NAMES = [
    # f04 (t+1..t+2) local (15)
    "uh25_f04_max", "uh25_f04_p90", "uh25_f04_mean", "uh25_f04_frac25", "uh25_f04_frac75",
    "uh02_f04_max", "uh02_f04_p90", "uh02_f04_frac10", "uh02_f04_frac30",
    "uvv_f04_max", "refc_f04_max", "refc_f04_frac40",
    "ustm_f04_mean", "vstm_f04_mean", "storm_spd_f04",
    # f06 (t+3..t+4) local (5)
    "uh25_f06_max", "uh25_f06_p90", "uh02_f06_max", "refc_f06_max", "refc_f06_frac40",
    # f08 (t+5..t+6) local (5)
    "uh25_f08_max", "uh25_f08_p90", "uh02_f08_max", "refc_f08_max", "refc_f08_frac40",
    # 1-6h summary local (6)
    "uh25_16_max", "uh25_16_meanmax", "uh25_16_nhrs_gt25",
    "uh02_16_max", "uh02_16_meanmax", "refc_16_max",
    # upstream f04 uh25 (6)
    "uh25_f04_W120", "uh25_f04_SW120", "uh25_f04_S120", "uh25_f04_W240", "uh25_f04_SW240", "uh25_f04_S240",
    # upstream 1-6h uh25 (6)
    "uh25_16_W120", "uh25_16_SW120", "uh25_16_S120", "uh25_16_W240", "uh25_16_SW240", "uh25_16_S240",
    # upstream f04 uh02 (3)
    "uh02_f04_W120", "uh02_f04_SW120", "uh02_f04_S120",
    # upstream f04 refc (3)
    "refc_f04_W120", "refc_f04_SW120", "refc_f04_S120",
    # 3x3 neighborhood max (~80km context) (5)
    "uh25_f04_3x3max", "uh25_16_3x3max", "uh02_f04_3x3max", "uh02_16_3x3max", "refc_f04_3x3max",
]
N_FEATS = len(FEAT_NAMES)

_G = {}

def _build_mean_csr(pix_lists, n_pix):
    rows, cols, data = [], [], []
    for i, idxs in enumerate(pix_lists):
        m = len(idxs)
        rows.append(np.full(m, i, dtype=np.int32))
        cols.append(idxs.astype(np.int32))
        data.append(np.full(m, 1.0 / m, dtype=np.float32))
    return csr_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), shape=(len(pix_lists), n_pix))

def _prep_seg(pix_lists):
    flat = np.concatenate([x.astype(np.int32) for x in pix_lists])
    starts = np.zeros(len(pix_lists), dtype=np.int64)
    starts[1:] = np.cumsum([len(x) for x in pix_lists[:-1]])
    return flat, starts

def _init_worker():
    d = np.load(P1B_CACHE / "hrrr_grid_lookup.npz", allow_pickle=True)
    bbox_idx = d["bbox_idx"]
    n_pix = len(bbox_idx)
    local_pix = d["local_pix"].tolist()
    up_pix = {p: d[f"up_{p}"].tolist() for p in UP_PROBES}
    grid_df = pd.read_parquet(P1_DATA / "grid_cells.parquet")
    rc_map = {(int(r), int(c)): i for i, (r, c) in enumerate(zip(grid_df["row_idx"], grid_df["col_idx"]))}
    nbrs = [[rc_map[(int(r)+dr, int(c)+dc)] for dr in (-1,0,1) for dc in (-1,0,1) if (int(r)+dr, int(c)+dc) in rc_map]
            for r, c in zip(grid_df["row_idx"], grid_df["col_idx"])]

    s = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=4, pool_maxsize=4, max_retries=1)
    s.mount("https://", adapter)
    s.headers.update({"User-Agent": "tornado-research-phase3/1.0"})

    _G["sess"] = s
    _G["bbox_idx"] = bbox_idx
    _G["local_pix"] = local_pix
    _G["M_local"] = _build_mean_csr(local_pix, n_pix)
    _G["seg_local"] = _prep_seg(local_pix)
    _G["seg_up"] = {p: _prep_seg(up_pix[p]) for p in UP_PROBES}
    _G["nbrs"] = nbrs

def _parse_grib_msgs(buf: bytes):
    pos = 0
    blen = len(buf)
    while pos < blen - 16:
        idx_g = buf.find(b"GRIB", pos)
        if idx_g < 0 or idx_g + 16 > blen:
            break
        msg_len = int.from_bytes(buf[idx_g+8:idx_g+16], "big")
        if msg_len <= 16 or idx_g + msg_len > blen:
            break
        yield buf[idx_g:idx_g+msg_len]
        pos = idx_g + msg_len

def _fetch_grib_fields(url_base: str, want_keys: list, bbox_idx: np.ndarray, sess: requests.Session):
    r = None
    for att in range(2):
        try:
            r = sess.get(url_base + ".idx", timeout=15)
            if r.status_code == 200:
                break
            if r.status_code == 404:
                return None, 404
        except Exception:
            if att == 1:
                return None, -1
    if r is None or r.status_code != 200:
        return None, -1

    ps = []
    for l in r.text.splitlines():
        parts = l.split(":")
        if len(parts) >= 5:
            try:
                ps.append((int(parts[1]), ":".join(parts[3:])))
            except ValueError:
                continue
    if not ps:
        return None, -2

    spans = []
    for i, (off, desc) in enumerate(ps):
        matched_key = None
        for wk, pat in want_keys:
            if pat in desc:
                matched_key = wk
                break
        if matched_key is not None:
            end = ps[i+1][0] - 1 if i+1 < len(ps) else off + 4_000_000
            spans.append((off, end, matched_key))
    if not spans:
        return None, -3

    spans.sort()
    merged = []
    for s, e, k in spans:
        if merged and s - merged[-1][1] <= 262_144:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e), merged[-1][2] + [k])
        else:
            merged.append((s, e, [k]))

    fields = {}
    for s, e, _keys in merged:
        buf = None
        for att in range(2):
            try:
                rr = sess.get(url_base, headers={"Range": f"bytes={s}-{e}"}, timeout=20)
                if rr.status_code in (200, 206):
                    buf = rr.content
                    break
            except Exception:
                if att == 1:
                    buf = None
        if buf is None:
            continue
        for msg in _parse_grib_msgs(buf):
            try:
                gid = eccodes.codes_new_from_message(msg)
                try:
                    sn = eccodes.codes_get(gid, "shortName")
                    lv = eccodes.codes_get(gid, "typeOfLevel")
                    tl = eccodes.codes_get(gid, "topLevel")
                    bl = eccodes.codes_get(gid, "bottomLevel")
                    pcat = eccodes.codes_get(gid, "parameterCategory")
                    pnum = eccodes.codes_get(gid, "parameterNumber")
                    key = None
                    if sn == "refc" and lv == "atmosphere":
                        key = "REFC"
                    elif pcat == 7 and pnum == 199:
                        if tl == 5000 and bl == 2000:
                            key = "UH25"
                        elif tl == 2000 and bl == 0:
                            key = "UH02"
                    elif pcat == 2 and pnum == 220:
                        key = "MAXUVV"
                    elif sn.lower() == "ustm" or (pcat == 2 and pnum == 27):
                        key = "USTM"
                    elif sn.lower() == "vstm" or (pcat == 2 and pnum == 28):
                        key = "VSTM"
                    if key is not None and key not in fields:
                        vals = eccodes.codes_get_values(gid)
                        if len(vals) > bbox_idx.max():
                            arr = vals[bbox_idx].astype(np.float32, copy=True)
                            arr = np.where(np.isfinite(arr) & (np.abs(arr) < 1e6), arr, np.nan)
                            fields[key] = arr
                finally:
                    eccodes.codes_release(gid)
            except Exception:
                continue
    return fields, 200

def _cell_p90(arr: np.ndarray, local_pix):
    out = np.empty(263, dtype=np.float32)
    for i, idx in enumerate(local_pix):
        v = arr[idx]
        out[i] = np.nan if np.isnan(v).all() else np.nanpercentile(v, 90)
    return out

def _process_hour(ts_iso: str):
    ts = pd.Timestamp(ts_iso)
    run_ts = ts - pd.Timedelta(hours=2)  # STRICT t - 2h earlier run!
    dt_s = run_ts.strftime("%Y%m%d")
    hh_s = run_ts.strftime("%H")
    base = f"https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{dt_s}/conus/hrrr.t{hh_s}z.wrfsfcf"

    sess = _G["sess"]
    bbox_idx = _G["bbox_idx"]
    local_pix = _G["local_pix"]
    Ml = _G["M_local"]
    flat_l, st_l = _G["seg_local"]
    nbrs = _G["nbrs"]

    want_f04 = [
        ("REFC", "REFC:entire atmosphere"),
        ("MAXUVV", "MAXUVV:"),
        ("UH25", "MXUPHL:5000-2000 m"),
        ("UH02", "MXUPHL:2000-0 m"),
        ("USTM", "USTM:0-6000 m"),
        ("VSTM", "VSTM:0-6000 m"),
    ]
    want_f68 = [
        ("REFC", "REFC:entire atmosphere"),
        ("UH25", "MXUPHL:5000-2000 m"),
        ("UH02", "MXUPHL:2000-0 m"),
    ]

    f4, _ = _fetch_grib_fields(base + "04.grib2", want_f04, bbox_idx, sess)
    f6, _ = _fetch_grib_fields(base + "06.grib2", want_f68, bbox_idx, sess)
    f8, _ = _fetch_grib_fields(base + "08.grib2", want_f68, bbox_idx, sess)

    out = np.full((263, N_FEATS), np.nan, dtype=np.float32)
    ok_uh25 = 0; ok_uh02 = 0; ok_stm = 0

    def seg_max(arr, flat, st):
        v = np.where(np.isfinite(arr), arr, -1e9).astype(np.float32)
        m = np.maximum.reduceat(v[flat], st)
        return np.where(m < -1e8, np.nan, m).astype(np.float32)

    if f4:
        if "UH25" in f4:
            a = np.maximum(np.nan_to_num(f4["UH25"], nan=0.0), 0.0).astype(np.float32)
            out[:, 0] = seg_max(a, flat_l, st_l)
            out[:, 1] = _cell_p90(a, local_pix)
            out[:, 2] = Ml @ a
            out[:, 3] = Ml @ (a >= 25.0).astype(np.float32)
            out[:, 4] = Ml @ (a >= 75.0).astype(np.float32)
            for j, p in enumerate(UP_PROBES):
                fp, sp = _G["seg_up"][p]
                out[:, 31 + j] = seg_max(a, fp, sp)
            ok_uh25 |= 1
        if "UH02" in f4:
            a = np.maximum(np.nan_to_num(f4["UH02"], nan=0.0), 0.0).astype(np.float32)
            out[:, 5] = seg_max(a, flat_l, st_l)
            out[:, 6] = _cell_p90(a, local_pix)
            out[:, 7] = Ml @ (a >= 10.0).astype(np.float32)
            out[:, 8] = Ml @ (a >= 30.0).astype(np.float32)
            for j, p in enumerate(["W120", "SW120", "S120"]):
                fp, sp = _G["seg_up"][p]
                out[:, 43 + j] = seg_max(a, fp, sp)
            ok_uh02 |= 1
        if "MAXUVV" in f4:
            out[:, 9] = seg_max(np.nan_to_num(f4["MAXUVV"], nan=0.0), flat_l, st_l)
        if "REFC" in f4:
            a = np.nan_to_num(f4["REFC"], nan=-20.0).astype(np.float32)
            out[:, 10] = seg_max(a, flat_l, st_l)
            out[:, 11] = Ml @ (a >= 40.0).astype(np.float32)
            for j, p in enumerate(["W120", "SW120", "S120"]):
                fp, sp = _G["seg_up"][p]
                out[:, 46 + j] = seg_max(a, fp, sp)
        if "USTM" in f4 and "VSTM" in f4:
            u = np.nan_to_num(f4["USTM"], nan=0.0).astype(np.float32)
            v = np.nan_to_num(f4["VSTM"], nan=0.0).astype(np.float32)
            out[:, 12] = Ml @ u
            out[:, 13] = Ml @ v
            out[:, 14] = np.hypot(out[:, 12], out[:, 13])
            ok_stm = 1

    if f6:
        if "UH25" in f6:
            a = np.maximum(np.nan_to_num(f6["UH25"], nan=0.0), 0.0).astype(np.float32)
            out[:, 15] = seg_max(a, flat_l, st_l)
            out[:, 16] = _cell_p90(a, local_pix)
            ok_uh25 |= 2
        if "UH02" in f6:
            a = np.maximum(np.nan_to_num(f6["UH02"], nan=0.0), 0.0).astype(np.float32)
            out[:, 17] = seg_max(a, flat_l, st_l)
            ok_uh02 |= 2
        if "REFC" in f6:
            a = np.nan_to_num(f6["REFC"], nan=-20.0).astype(np.float32)
            out[:, 18] = seg_max(a, flat_l, st_l)
            out[:, 19] = Ml @ (a >= 40.0).astype(np.float32)

    if f8:
        if "UH25" in f8:
            a = np.maximum(np.nan_to_num(f8["UH25"], nan=0.0), 0.0).astype(np.float32)
            out[:, 20] = seg_max(a, flat_l, st_l)
            out[:, 21] = _cell_p90(a, local_pix)
            ok_uh25 |= 4
        if "UH02" in f8:
            a = np.maximum(np.nan_to_num(f8["UH02"], nan=0.0), 0.0).astype(np.float32)
            out[:, 22] = seg_max(a, flat_l, st_l)
            ok_uh02 |= 4
        if "REFC" in f8:
            a = np.nan_to_num(f8["REFC"], nan=-20.0).astype(np.float32)
            out[:, 23] = seg_max(a, flat_l, st_l)
            out[:, 24] = Ml @ (a >= 40.0).astype(np.float32)

    u25_stack = np.stack([out[:, 0], out[:, 15], out[:, 20]], axis=1)
    if np.isfinite(u25_stack).any():
        import warnings; warnings.simplefilter('ignore', RuntimeWarning)
        out[:, 25] = np.nanmax(u25_stack, axis=1)
        out[:, 26] = np.nanmean(u25_stack, axis=1)
        out[:, 27] = np.nansum(u25_stack >= 25.0, axis=1)
        u25_pix = [np.maximum(np.nan_to_num(fd["UH25"], nan=0.0), 0.0) for fd in (f4, f6, f8) if fd and "UH25" in fd]
        if u25_pix:
            umax_p = np.max(np.stack(u25_pix, axis=0), axis=0)
            for j, p in enumerate(UP_PROBES):
                fp, sp = _G["seg_up"][p]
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

    return out, (ok_uh25 > 0), (ok_uh02 > 0), (ok_stm > 0), (ok_uh25 == 7)

def main():
    t0 = time.time()
    hr = np.load(P1B_CACHE / "hrrr_features_7k.npz", allow_pickle=True)
    hours = pd.date_range("2015-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz="UTC")
    target_h = hr["hour_idx"].astype(np.int32)
    assert int(hours[target_h].year.max()) <= 2023, "LOCKED TEST VIOLATION!"

    if len(sys.argv) > 1 and sys.argv[1] == "bench":
        # Test 16 from 2015 (HRRR v1) and 16 from 2023 (HRRR v4)!
        test_ts = [hours[int(h)].isoformat() for h in list(target_h[:16]) + list(target_h[-16:])]
        with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_init_worker) as ex:
            t_b = time.time()
            res = list(ex.map(_process_hour, test_ts))
            dt = time.time() - t_b
        n25 = sum(r[1] for r in res); n02 = sum(r[2] for r in res); nst = sum(r[3] for r in res); n3 = sum(r[4] for r in res)
        print(f"BENCH 32 hrs (16x2015 + 16x2023): {dt:.2f}s ({len(res)/dt:.2f} hr/s) -> full 7113 = {7113/(len(res)/dt)/60:.1f} min | uh25={n25}/32 uh02={n02}/32 stm={nst}/32 all3={n3}/32")
        arr = np.stack([r[0] for r in res], axis=0)
        for tag, sl in [("2015(v1)", slice(0,16)), ("2023(v4)", slice(16,32))]:
            print(f"  -- {tag} --")
            for nm in ["uh25_f04_max", "uh02_f04_max", "uvv_f04_max", "refc_f04_max", "ustm_f04_mean", "storm_spd_f04", "uh25_16_max"]:
                i = FEAT_NAMES.index(nm)
                sub = arr[sl,:,i]
                if np.isfinite(sub).any():
                    print(f"    {nm:18s}: min={np.nanmin(sub):.2f} med={np.nanmedian(sub):.2f} max={np.nanmax(sub):.2f} nnz={int((sub>0).sum())}")
                else:
                    print(f"    {nm:18s}: ALL NaN")
        return

    n_tot = len(target_h)
    n_chunks = (n_tot + CHUNK_SIZE - 1) // CHUNK_SIZE
    print(f"=== STAGE 1: FETCHING EARLIER-RUN (t-2h) HRRR UH FOR {n_tot} HOURS ({n_chunks} chunks, {N_WORKERS} procs) ===", flush=True)

    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_init_worker) as ex:
        for ci in range(n_chunks):
            cpath = CHUNK_DIR / f"chunk_{ci:03d}.npz"
            if cpath.exists():
                continue
            s_i = ci * CHUNK_SIZE
            e_i = min(s_i + CHUNK_SIZE, n_tot)
            ts_list = [hours[int(h)].isoformat() for h in target_h[s_i:e_i]]
            tc = time.time()
            res = list(ex.map(_process_hour, ts_list))
            feat = np.stack([r[0] for r in res], axis=0).astype(np.float32)
            ok25 = np.array([r[1] for r in res], dtype=bool)
            ok02 = np.array([r[2] for r in res], dtype=bool)
            okst = np.array([r[3] for r in res], dtype=bool)
            okall = np.array([r[4] for r in res], dtype=bool)
            np.savez_compressed(cpath, hour_idx=target_h[s_i:e_i], features=feat,
                                ok_uh25=ok25, ok_uh02=ok02, ok_stm=okst, ok_all3=okall)
            el = time.time() - t0
            print(f"  Chunk {ci:02d}/{n_chunks-1} ({e_i-s_i} hrs, {time.time()-tc:.1f}s, total {el:.0f}s): uh25={ok25.sum()}/{len(ok25)} uh02={ok02.sum()}/{len(ok02)} stm={okst.sum()}/{len(okst)} all3={okall.sum()}/{len(okall)}", flush=True)

    feats, hidxs, ok25s, ok02s, oksts, okalls = [], [], [], [], [], []
    for ci in range(n_chunks):
        d = np.load(CHUNK_DIR / f"chunk_{ci:03d}.npz")
        hidxs.append(d["hour_idx"]); feats.append(d["features"])
        ok25s.append(d["ok_uh25"]); ok02s.append(d["ok_uh02"])
        oksts.append(d["ok_stm"]); okalls.append(d["ok_all3"])
    h_all = np.concatenate(hidxs)
    F_all = np.concatenate(feats, axis=0)
    ok25 = np.concatenate(ok25s); ok02 = np.concatenate(ok02s)
    okst = np.concatenate(oksts); okall = np.concatenate(okalls)
    np.savez_compressed(OUT_NPZ, hour_idx=h_all, features=F_all,
                        ok_uh25=ok25, ok_uh02=ok02, ok_stm=okst, ok_all3=okall,
                        feature_names=np.array(FEAT_NAMES, dtype=object))

    yrs = hours[h_all].year.to_numpy()
    cov = {"total_hours": int(len(h_all)), "ok_uh25": int(ok25.sum()), "ok_uh02": int(ok02.sum()),
           "ok_stm": int(okst.sum()), "ok_all3": int(okall.sum()), "by_year": {}, "elapsed_sec": round(time.time()-t0, 1)}
    for y in range(2015, 2024):
        m = yrs == y
        cov["by_year"][str(y)] = {
            "n": int(m.sum()),
            "uh25_pct": round(100 * float(ok25[m].mean()), 1),
            "uh02_pct": round(100 * float(ok02[m].mean()), 1),
            "stm_pct": round(100 * float(okst[m].mean()), 1),
            "all3_pct": round(100 * float(okall[m].mean()), 1),
        }
    (P3_CACHE / "hrrr_uh_coverage.json").write_text(json.dumps(cov, indent=2))
    print(f"SAVED {OUT_NPZ}: {F_all.shape} ({OUT_NPZ.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s")
    print(json.dumps(cov, indent=2))

if __name__ == "__main__":
    main()
