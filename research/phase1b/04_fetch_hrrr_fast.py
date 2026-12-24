"""Ultra-fast multi-process AWS S3 byte-range HRRR F00 fetcher (2015-2023 ONLY; 2024-2025 LOCKED!).

Uses ProcessPoolExecutor (zero GIL contention!) + prebuilt sparse mean matrix + fast NumPy ops.
Reuses any already-completed chunk_*.npz in cache/hrrr_chunks/.
"""
import os
import json, time
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
import requests
import eccodes
from scipy.sparse import csr_matrix

P1_DATA = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1/data"
CACHE = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1b/cache"
OUT_NPZ = CACHE / "hrrr_features_7k.npz"
PARTIAL_DIR = CACHE / "hrrr_chunks"
PARTIAL_DIR.mkdir(parents=True, exist_ok=True)

N_WORKERS = 16  # mixed I/O + CPU; each proc uses ~100MB RSS
CHUNK_SIZE = 250

UP_PROBES = ["W120", "SW120", "S120", "W240", "SW240", "S240"]

WANT_PATTERNS = [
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
]
KEYS = [f"{v}:{l}" for v, l in WANT_PATTERNS]

LOCAL_FEAT_NAMES = [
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
UP_VARS = [
    "mlcape_mean", "mlcin_max", "srh1_max", "srh3_max",
    "sh1_mean", "sh6_mean", "lcl_min", "refc_max",
    "refc_frac40", "stp_max", "pwat_mean",
]
FEAT_NAMES = list(LOCAL_FEAT_NAMES)
for pname in UP_PROBES:
    for v in UP_VARS:
        FEAT_NAMES.append(f"h_{pname}_{v}")
N_FEATS = len(FEAT_NAMES)

# Worker globals (initialized once per process!)
_G = {}

def _build_mean_csr(pix_lists, n_pix):
    rows, cols, data = [], [], []
    for i, idxs in enumerate(pix_lists):
        m = len(idxs)
        rows.append(np.full(m, i, dtype=np.int32))
        cols.append(idxs.astype(np.int32))
        data.append(np.full(m, 1.0 / m, dtype=np.float32))
    return csr_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), shape=(len(pix_lists), n_pix))

def _init_worker():
    d = np.load(CACHE / "hrrr_grid_lookup.npz", allow_pickle=True)
    bbox_idx = d["bbox_idx"]
    n_pix = len(bbox_idx)
    local_pix = d["local_pix"].tolist()
    up_pix = {p: d[f"up_{p}"].tolist() for p in UP_PROBES}
    s = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=2, pool_maxsize=2, max_retries=1)
    s.mount("https://", adapter)
    s.headers.update({"User-Agent": "tornado-research-phase1b/1.0"})
    _G["sess"] = s
    _G["bbox_idx"] = bbox_idx
    _G["local_pix"] = local_pix
    _G["up_pix"] = up_pix
    _G["M_local"] = _build_mean_csr(local_pix, n_pix)
    _G["M_up"] = {p: _build_mean_csr(up_pix[p], n_pix) for p in UP_PROBES}
    # Pre-flatten segment boundaries for np.maximum.reduceat / np.minimum.reduceat (C-speed!)
    def _prep_seg(pix_lists):
        flat = np.concatenate([x.astype(np.int32) for x in pix_lists])
        starts = np.zeros(len(pix_lists), dtype=np.int64)
        lens = np.array([len(x) for x in pix_lists], dtype=np.int64)
        starts[1:] = np.cumsum(lens[:-1])
        return flat, starts, lens
    _G["seg_local"] = _prep_seg(local_pix)
    _G["seg_up"] = {p: _prep_seg(up_pix[p]) for p in UP_PROBES}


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


def _aggregate_fast(f):
    sbcape = f["CAPE:surface"]
    sbcin  = f["CIN:surface"]
    mlcape = f["CAPE:90-0 mb above ground"]
    mlcin  = f["CIN:90-0 mb above ground"]
    mucape = f["CAPE:255-0 mb above ground"]
    mucin  = f["CIN:255-0 mb above ground"]
    srh1   = f["HLCY:1000-0 m above ground"]
    srh3   = f["HLCY:3000-0 m above ground"]
    sh1    = np.hypot(f["VUCSH:0-1000 m above ground"], f["VVCSH:0-1000 m above ground"])
    sh6    = np.hypot(f["VUCSH:0-6000 m above ground"], f["VVCSH:0-6000 m above ground"])
    lftx   = f["LFTX:500-1000 mb"]
    pwat   = f["PWAT:entire atmosphere"]
    hpbl   = f["HPBL:surface"]
    refc   = f["REFC:entire atmosphere"]
    lcl    = 125.0 * np.maximum(f["TMP:2 m above ground"] - f["DPT:2 m above ground"], 0.0)

    lcl_term = np.where(lcl <= 1000.0, 1.0, np.clip((2000.0 - lcl) / 1000.0, 0.0, 1.0)).astype(np.float32)
    sh6_term = np.where(sh6 < 12.5, 0.0, np.minimum(sh6 / 20.0, 1.5)).astype(np.float32)
    cin_term = np.where(mlcin >= -50.0, 1.0, np.clip((200.0 + mlcin) / 150.0, 0.0, 1.0)).astype(np.float32)
    stp = (mlcape / 1500.0) * (np.maximum(srh1, 0.0) / 150.0) * sh6_term * lcl_term * cin_term
    ehi1 = (sbcape * srh1) / 160000.0
    cape_sh6 = (sbcape * sh6) / 1000.0

    # Replace rare non-finite with 0? Wait: check if any NaNs exist (usually 0 in HRRR!)
    out = np.empty((263, N_FEATS), dtype=np.float32)
    Ml = _G["M_local"]
    flat_l, st_l, _ = _G["seg_local"]

    mean_stack = np.column_stack([
        sbcape, mlcape, mucape, sbcin, mlcin, mucin,
        srh1, srh3, sh1, sh6, lftx, pwat, hpbl, lcl, refc, stp
    ]).astype(np.float32, copy=False)
    out[:, :16] = Ml @ mean_stack

    # C-speed segmented max / min via reduceat!
    max_stack = np.column_stack([
        sbcape, mlcape, mucape, mlcin, srh1, srh3, sh1, sh6, refc, stp, ehi1, cape_sh6
    ]).astype(np.float32, copy=False)
    mx = np.maximum.reduceat(max_stack[flat_l], st_l, axis=0)
    out[:, 16:24] = mx[:, :8]
    out[:, 24] = np.minimum.reduceat(lftx[flat_l], st_l)
    out[:, 25] = np.minimum.reduceat(lcl[flat_l], st_l)
    out[:, 26] = mx[:, 8]  # refc_max
    # refc_p90 via fast per-cell sort
    local_pix = _G["local_pix"]
    p90 = np.empty(263, dtype=np.float32)
    for i, idxs in enumerate(local_pix):
        p90[i] = np.percentile(refc[idxs], 90)
    out[:, 27] = p90
    rf_flags = np.column_stack([(refc >= 35.0), (refc >= 45.0), (refc >= 50.0)]).astype(np.float32)
    out[:, 28:31] = Ml @ rf_flags
    out[:, 31:34] = mx[:, 9:12]  # stp_max, ehi1_max, cape_sh6_max

    # Upstream probes
    base_col = 34
    up_mean_mat = np.column_stack([mlcape, sh1, sh6, pwat, (refc >= 40.0).astype(np.float32)]).astype(np.float32, copy=False)
    up_max_mat = np.column_stack([mlcin, srh1, srh3, refc, stp]).astype(np.float32, copy=False)
    for pi, pname in enumerate(UP_PROBES):
        c0 = base_col + pi * len(UP_VARS)
        um = _G["M_up"][pname] @ up_mean_mat
        fu, su, _ = _G["seg_up"][pname]
        ux = np.maximum.reduceat(up_max_mat[fu], su, axis=0)
        ulcl = np.minimum.reduceat(lcl[fu], su)
        # Order: mlcape_mean, mlcin_max, srh1_max, srh3_max, sh1_mean, sh6_mean, lcl_min, refc_max, refc_frac40, stp_max, pwat_mean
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


def _fetch_one(args):
    li, date_str, hr_str = args
    sess = _G["sess"]
    bbox_idx = _G["bbox_idx"]
    base = f"https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{date_str}/conus/hrrr.t{hr_str}z.wrfsfcf00.grib2"
    for attempt in range(3):
        try:
            r = sess.get(base + ".idx", timeout=20)
            if r.status_code == 404:
                return li, None, "404"
            r.raise_for_status()
            lines = r.text.strip().splitlines()
            entries = []
            for i, l in enumerate(lines):
                parts = l.split(":")
                if len(parts) < 5:
                    continue
                st = int(parts[1])
                en = int(lines[i+1].split(":")[1]) - 1 if i+1 < len(lines) else None
                entries.append((parts[3], parts[4], st, en))
            selected = []
            for key, (v_want, l_want) in zip(KEYS, WANT_PATTERNS):
                for ei, (var, lev, st, en) in enumerate(entries):
                    if var == v_want and lev.startswith(l_want):
                        selected.append((ei, key, st, en))
                        break
            if len(selected) < 16:
                return li, None, f"few_msgs:{len(selected)}"
            selected.sort(key=lambda x: x[0])
            groups = []
            for ei, key, st, en in selected:
                if groups and st == groups[-1]["en"] + 1 and en is not None:
                    groups[-1]["en"] = en
                    groups[-1]["keys"].append(key)
                else:
                    groups.append({"st": st, "en": en, "keys": [key]})
            fields_bb = {}
            for g in groups:
                hdr = {"Range": f"bytes={g['st']}-{g['en'] if g['en'] is not None else ''}"}
                rr = sess.get(base, headers=hdr, timeout=30)
                rr.raise_for_status()
                msgs = list(_parse_grib_msgs(rr.content))
                if len(msgs) != len(g["keys"]):
                    raise ValueError(f"msg mismatch {len(msgs)}!={len(g['keys'])}")
                for key, mbytes in zip(g["keys"], msgs):
                    mid = eccodes.codes_new_from_message(mbytes)
                    try:
                        vals = eccodes.codes_get_values(mid)
                        if len(vals) != 1905141:
                            raise ValueError(f"grid len {len(vals)}")
                        arr = vals[bbox_idx].astype(np.float32, copy=True)
                        # Clean missing sentinels if any
                        bad = (~np.isfinite(arr)) | (arr > 1e10) | (arr < -1e10)
                        if bad.any():
                            arr[bad] = 0.0
                        fields_bb[key] = arr
                    finally:
                        eccodes.codes_release(mid)
            if len(fields_bb) != len(KEYS):
                return li, None, f"missing_keys:{len(fields_bb)}"
            return li, _aggregate_fast(fields_bb), "ok"
        except Exception as e:
            if attempt == 2:
                return li, None, f"err:{type(e).__name__}"
            time.sleep(0.5 * (attempt + 1))
    return li, None, "err:maxretry"


def main():
    t0 = time.time()
    man = np.load(CACHE / "active_hours_manifest.npz")
    all_pull_hours = man["all_pull_hours"]
    hours_all = pd.date_range("2015-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz="UTC")
    assert int(hours_all[all_pull_hours].year.max()) <= 2023, "LOCKED TEST SET VIOLATION!"

    n_tot = len(all_pull_hours)
    n_chunks = (n_tot + CHUNK_SIZE - 1) // CHUNK_SIZE
    print(f"Fetching {n_tot} unique HRRR F00 hours across {N_WORKERS} processes (reusing existing chunks)...", flush=True)

    all_mats = np.full((n_tot, 263, N_FEATS), np.nan, dtype=np.float32)
    status_all = [None] * n_tot
    ok_total = miss_total = 0

    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_init_worker) as ex:
        for ci in range(n_chunks):
            s_i = ci * CHUNK_SIZE
            e_i = min(n_tot, s_i + CHUNK_SIZE)
            cpath = PARTIAL_DIR / f"chunk_{ci:03d}.npz"
            if cpath.exists():
                d = np.load(cpath, allow_pickle=True)
                all_mats[s_i:e_i] = d["mats"]
                st_list = d["statuses"].tolist()
                status_all[s_i:e_i] = st_list
                ok_total += sum(1 for x in st_list if x == "ok")
                miss_total += sum(1 for x in st_list if x != "ok")
                print(f"  Chunk {ci+1:2d}/{n_chunks}: CACHED ({sum(1 for x in st_list if x=='ok')}/{len(st_list)} ok)", flush=True)
                continue

            tc = time.time()
            tasks = [
                (li, hours_all[int(h)].strftime("%Y%m%d"), hours_all[int(h)].strftime("%H"))
                for li, h in enumerate(all_pull_hours[s_i:e_i])
            ]
            c_mats = np.full((e_i - s_i, 263, N_FEATS), np.nan, dtype=np.float32)
            c_stat = ["pending"] * (e_i - s_i)
            for fut in as_completed([ex.submit(_fetch_one, t) for t in tasks]):
                li, mat, st = fut.result()
                c_stat[li] = st
                if mat is not None:
                    c_mats[li] = mat
            np.savez(cpath, mats=c_mats, statuses=np.array(c_stat, dtype=object))
            all_mats[s_i:e_i] = c_mats
            status_all[s_i:e_i] = c_stat
            c_ok = sum(1 for x in c_stat if x == "ok")
            c_ms = len(c_stat) - c_ok
            ok_total += c_ok
            miss_total += c_ms
            dt_c = time.time() - tc
            rate = (e_i - s_i) / max(dt_c, 1e-6)
            done_new = e_i - 250  # approx
            elapsed = time.time() - t0
            rem = n_tot - e_i
            eta = rem / max(rate, 0.1)
            print(f"  Chunk {ci+1:2d}/{n_chunks}: {e_i:4d}/{n_tot} | ok={c_ok}/{len(c_stat)} miss={c_ms} | {rate:.2f} hrs/s | elapsed={elapsed:.0f}s ETA={eta:.0f}s", flush=True)

    ok_mask = np.array([x == "ok" for x in status_all], dtype=bool)
    np.savez(
        OUT_NPZ,
        hour_idx=all_pull_hours.astype(np.int32),
        features=all_mats,
        ok_mask=ok_mask,
        feature_names=np.array(FEAT_NAMES, dtype=object),
    )

    yrs = hours_all[all_pull_hours].year.to_numpy()
    cov = {}
    print("\n=== HRRR COVERAGE BY YEAR ===")
    for y in range(2015, 2024):
        ym = yrs == y
        n_y = int(ym.sum())
        n_ok = int((ym & ok_mask).sum())
        cov[int(y)] = {"total": n_y, "ok": n_ok, "pct": round(100.0 * n_ok / max(n_y, 1), 2)}
        print(f"  {y}: {n_ok:4d}/{n_y:4d} ({cov[int(y)]['pct']:5.2f}%)")

    reasons = Counter(x for x in status_all if x != "ok")
    meta = {
        "total_hours": int(n_tot),
        "ok_hours": int(ok_total),
        "missing_hours": int(miss_total),
        "coverage_pct": round(100.0 * ok_total / max(n_tot, 1), 2),
        "by_year": cov,
        "missing_reasons": dict(reasons.most_common(15)),
        "feature_names": FEAT_NAMES,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (CACHE / "hrrr_coverage.json").write_text(json.dumps(meta, indent=2))
    print(f"DONE in {time.time()-t0:.1f}s! Overall coverage: {ok_total}/{n_tot} ({meta['coverage_pct']:.2f}%). Reasons: {dict(reasons.most_common(8))}")


if __name__ == "__main__":
    main()
