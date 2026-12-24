"""Phase 4 Family 3: MRMS Doppler azimuthal shear / rotation tracks (AWS noaa-mrms-pds, from 2020-10-14).

Products (latest file with timestamp <= the target time; zero lookahead):
  - RotationTrack30min_00.50    (0-2 km AGL 30-min max azimuthal shear)  at t and at t-30 min
  - RotationTrack60min_00.50    (0-2 km AGL 60-min max azimuthal shear)  at t
  - RotationTrackML30min_00.50  (3-6 km AGL 30-min max)                  at t and at t-30 min
  - RotationTrackML60min_00.50  (3-6 km AGL 60-min max)                  at t
MRMS rotation tracks are posted ~2 min after valid time; using files stamped <= t is conservative.
Pixel crops of the regional bbox are cached; cell aggregation (local disk, storm-motion upstream) is done
in 03_build_family_features.py. Pre-2020-10-14 hours remain NaN.
2024-2025 STRICTLY LOCKED.
"""
import os
import gzip, json, time, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
import requests

P1B_CACHE = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1b/cache"
CACHE = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase4/cache"
PDIR = CACHE / "mrms_pix"
PDIR.mkdir(parents=True, exist_ok=True)
CHUNK_DIR = CACHE / "mrms_chunks"
CHUNK_DIR.mkdir(parents=True, exist_ok=True)

LAT_MIN, LAT_MAX = 26.5, 39.5
LON_MIN_360, LON_MAX_360 = 263.0, 282.0
MRMS_START = pd.Timestamp("2020-10-14 00:00:00", tz="UTC")
N_WORKERS = 8
CHUNK = 200

_G = {}

def _init():
    import eccodes
    s = requests.Session()
    s.mount("https://", requests.adapters.HTTPAdapter(pool_connections=4, pool_maxsize=4, max_retries=2))
    _G["sess"] = s

def _list_day(prod, day):
    key = (prod, day)
    if key in _G.setdefault("lists", {}):
        return _G["lists"][key]
    sess = _G["sess"]
    keys = []; token = None
    import xml.etree.ElementTree as ET
    while True:
        url = f"https://noaa-mrms-pds.s3.amazonaws.com/?list-type=2&prefix=CONUS/{prod}/{day}/&max-keys=1000" + (f"&continuation-token={token}" if token else "")
        for att in range(3):
            try:
                r = sess.get(url, timeout=30); break
            except Exception:
                time.sleep(1)
        root = ET.fromstring(r.text)
        ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
        keys += [c.find("s3:Key", ns).text for c in root.findall("s3:Contents", ns)]
        nt = root.find("s3:NextContinuationToken", ns)
        if nt is None:
            break
        token = nt.text
    out = []
    for k in keys:
        stamp = k.rsplit("_", 1)[-1].replace(".grib2.gz", "")
        try:
            t = pd.Timestamp(pd.to_datetime(stamp, format="%Y%m%d-%H%M%S"), tz="UTC")
        except Exception:
            continue
        out.append((t, k))
    out.sort()
    if len(_G["lists"]) > 40:
        _G["lists"].clear()
    _G["lists"][key] = out
    return out

def _latest_leq(prod, target, max_age_min=20):
    cands = []
    for day in {target.strftime("%Y%m%d"), (target - pd.Timedelta(days=1)).strftime("%Y%m%d")}:
        cands += _list_day(prod, day)
    best = None
    for t, k in cands:
        if t <= target and (best is None or t > best[0]):
            best = (t, k)
    if best is None or (target - best[0]) > pd.Timedelta(minutes=max_age_min):
        return None
    return best

def _crop(key):
    import eccodes
    cp = PDIR / Path(key).name.replace(".grib2.gz", ".npz")
    if cp.exists():
        d = np.load(cp)
        return d["crop"], float(d["lat0"]), float(d["lon0"]), float(d["di"]), float(d["dj"]), 0
    sess = _G["sess"]
    b = None
    for att in range(3):
        try:
            r = sess.get("https://noaa-mrms-pds.s3.amazonaws.com/" + key, timeout=40)
            if r.status_code == 200:
                b = r.content; break
        except Exception:
            time.sleep(1 + att)
    if b is None:
        return None
    raw = gzip.decompress(b)
    mid = eccodes.codes_new_from_message(raw)
    try:
        ni = eccodes.codes_get(mid, "Ni"); nj = eccodes.codes_get(mid, "Nj")
        lat0 = eccodes.codes_get(mid, "latitudeOfFirstGridPointInDegrees")
        lon0 = eccodes.codes_get(mid, "longitudeOfFirstGridPointInDegrees")
        di = eccodes.codes_get(mid, "iDirectionIncrementInDegrees")
        dj = eccodes.codes_get(mid, "jDirectionIncrementInDegrees")
        vals = eccodes.codes_get_values(mid).reshape(nj, ni)
    finally:
        eccodes.codes_release(mid)
    r0 = max(0, int(np.floor((lat0 - LAT_MAX) / dj)))
    r1 = min(nj, int(np.ceil((lat0 - LAT_MIN) / dj)) + 1)
    c0 = max(0, int(np.floor((LON_MIN_360 - lon0) / di)))
    c1 = min(ni, int(np.ceil((LON_MAX_360 - lon0) / di)) + 1)
    crop = vals[r0:r1, c0:c1].astype(np.float32, copy=True)
    slat0 = lat0 - r0 * dj; slon0 = lon0 + c0 * di
    np.savez_compressed(cp, crop=crop, lat0=slat0, lon0=slon0, di=di, dj=dj)
    return crop, slat0, slon0, di, dj, len(b)

SLOTS = [
    ("ll30_t", "RotationTrack30min_00.50", 0),
    ("ll60_t", "RotationTrack60min_00.50", 0),
    ("ml30_t", "RotationTrackML30min_00.50", 0),
    ("ml60_t", "RotationTrackML60min_00.50", 0),
    ("ll30_m30", "RotationTrack30min_00.50", 30),
    ("ml30_m30", "RotationTrackML30min_00.50", 30),
]

def _one(args):
    li, iso = args
    ts = pd.Timestamp(iso)
    res = {"li": li, "bytes": 0, "slots": {}}
    for name, prod, back in SLOTS:
        tgt = ts - pd.Timedelta(minutes=back)
        k = _latest_leq(prod, tgt)
        if k is None:
            res["slots"][name] = None; continue
        c = _crop(k[1])
        if c is None:
            res["slots"][name] = None; continue
        res["bytes"] += c[5]
        res["slots"][name] = str(PDIR / Path(k[1]).name.replace(".grib2.gz", ".npz"))
    return res

def main():
    t0 = time.time()
    man = np.load(P1B_CACHE / "active_hours_manifest.npz")
    hours = pd.date_range("2015-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz="UTC")
    hrs = np.sort(man["all_pull_hours"].astype(np.int64))
    assert hours[hrs].year.max() <= 2023
    sel = hrs[hours[hrs] >= MRMS_START]
    print(f"MRMS rotation fetch: {len(sel)} active hours >= 2020-10-14", flush=True)
    table = {n: [None] * len(sel) for n, _, _ in SLOTS}
    tot = 0
    nch = (len(sel) + CHUNK - 1) // CHUNK
    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_init) as ex:
        for ci in range(nch):
            s_i = ci * CHUNK; e_i = min(len(sel), s_i + CHUNK)
            cp = CHUNK_DIR / f"chunk_{ci:03d}.json"
            if cp.exists():
                rows = json.loads(cp.read_text())
            else:
                rows = [None] * (e_i - s_i)
                futs = [ex.submit(_one, (j, hours[int(h)].isoformat())) for j, h in enumerate(sel[s_i:e_i])]
                for f in as_completed(futs):
                    r = f.result(); rows[r["li"]] = r["slots"]; tot += r["bytes"]
                cp.write_text(json.dumps(rows))
            for j, row in enumerate(rows):
                for n in table:
                    table[n][s_i + j] = row[n] or ""
            el = time.time() - t0
            print(f"  chunk {ci+1}/{nch} {e_i}/{len(sel)} {tot/1e9:.1f} GB ETA {(len(sel)-e_i)*el/max(e_i,1):.0f}s", flush=True)
    np.savez(CACHE / "mrms_rot_index.npz", hour_idx=sel.astype(np.int32), **{n: np.array(v, dtype=object) for n, v in table.items()})
    cov = {"hours": int(len(sel)), "by_slot_ok": {n: int(sum(1 for x in v if x)) for n, v in table.items()},
           "gb_downloaded": round(tot / 1e9, 2), "elapsed_sec": round(time.time() - t0, 1)}
    (CACHE / "mrms_rot_fetch_coverage.json").write_text(json.dumps(cov, indent=2))
    print(json.dumps(cov, indent=1), flush=True)

if __name__ == "__main__":
    main()
