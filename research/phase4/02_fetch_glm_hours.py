"""Phase 4 Family 2: GOES-16 GLM lightning flashes (GLM-L2-LCFA) for MS/AL/TN region.

For each forecast issue time t (top of hour), only flashes with first-event time < t are used
(strict real-time honesty). Clock hours fetched: [t-2h, t-1h) and [t-1h, t) -> windows
(t-120, t-60], (t-60, t], (t-15, t].
GLM archive begins 2018 day 044 (Feb 13 2018); earlier hours are left missing (NaN).
Region crop: lat 26.5..39.5, lon -97..-78 (covers grid + storm-motion upstream margin).
Flashes kept: flash_quality_flag == 0.
2024-2025 STRICTLY LOCKED.
"""
import os
import io, json, time, sys, re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
import requests
import h5py
import xml.etree.ElementTree as ET

P1B_CACHE = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1b/cache"
CACHE = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase4/cache"
HDIR = CACHE / "glm_hours"
HDIR.mkdir(parents=True, exist_ok=True)
BASE = "https://noaa-goes16.s3.amazonaws.com/"
GLM_START = pd.Timestamp("2018-02-13 00:00:00", tz="UTC")
LAT0, LAT1, LON0, LON1 = 26.5, 39.5, -97.0, -78.0
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}

_S = requests.Session()
_S.mount("https://", requests.adapters.HTTPAdapter(pool_connections=64, pool_maxsize=64, max_retries=2))

def list_hour(ts):
    prefix = f"GLM-L2-LCFA/{ts.strftime('%Y')}/{ts.strftime('%j')}/{ts.strftime('%H')}/"
    keys = []; token = None
    while True:
        url = f"{BASE}?list-type=2&prefix={prefix}&max-keys=1000" + (f"&continuation-token={token}" if token else "")
        r = _S.get(url, timeout=30)
        root = ET.fromstring(r.text)
        keys += [c.find("s3:Key", NS).text for c in root.findall("s3:Contents", NS)]
        nt = root.find("s3:NextContinuationToken", NS)
        if nt is None:
            break
        token = nt.text
    return keys

def _unpack(d):
    a = d[:].astype(np.float64)
    if d.attrs.get("_Unsigned", False) and a.dtype:
        pass
    sf = d.attrs.get("scale_factor"); ao = d.attrs.get("add_offset")
    raw = d[:]
    uns = d.attrs.get("_Unsigned", b"false")
    uns = (uns.decode() if isinstance(uns, bytes) else str(np.ravel(uns)[0])).lower() == "true"
    if uns and raw.dtype == np.int16:
        raw = raw.astype(np.uint16)
    elif uns and raw.dtype == np.int8:
        raw = raw.astype(np.uint8)
    a = raw.astype(np.float64)
    if sf is not None:
        a = a * float(np.ravel(sf)[0])
    if ao is not None:
        a = a + float(np.ravel(ao)[0])
    return a

def fetch_file(key):
    for att in range(3):
        try:
            r = _S.get(BASE + key, timeout=40)
            if r.status_code == 200:
                b = r.content
                break
        except Exception:
            pass
        time.sleep(1 + att)
    else:
        return None
    m = re.search(r"_s(\d{13})", key)
    t0 = pd.Timestamp(pd.to_datetime(m.group(1)[:13], format="%Y%j%H%M%S"), tz="UTC")
    with h5py.File(io.BytesIO(b), "r") as f:
        if "flash_lat" not in f or f["flash_lat"].shape[0] == 0:
            return len(b), np.zeros((0, 5), np.float32)
        lat = f["flash_lat"][:].astype(np.float32); lon = f["flash_lon"][:].astype(np.float32)
        qf = f["flash_quality_flag"][:]
        tt = _unpack(f["flash_time_offset_of_first_event"])
        en = _unpack(f["flash_energy"]); ar = _unpack(f["flash_area"])
    sec = (t0 - pd.Timestamp("2000-01-01", tz="UTC")).total_seconds() + tt
    msk = (lat >= LAT0) & (lat <= LAT1) & (lon >= LON0) & (lon <= LON1) & (qf == 0)
    arr = np.column_stack([sec[msk], lat[msk], lon[msk], en[msk], ar[msk]]).astype(np.float64)
    return len(b), arr

def fetch_clock_hour(ts):
    out = HDIR / f"glm_{ts.strftime('%Y%m%d%H')}.npz"
    if out.exists():
        return ts, "cached", 0, 0
    keys = list_hour(ts)
    if not keys:
        np.savez(out, flashes=np.zeros((0, 5)), n_files=0, status="nofiles")
        return ts, "nofiles", 0, 0
    with ThreadPoolExecutor(32) as ex:
        res = list(ex.map(fetch_file, keys))
    good = [r for r in res if r is not None]
    fl = [r[1] for r in good if len(r[1])]
    F = np.concatenate(fl) if fl else np.zeros((0, 5))
    # store seconds relative to clock-hour start as float32 (precision ok), lat/lon f32, energy, area
    hsec = (ts - pd.Timestamp("2000-01-01", tz="UTC")).total_seconds()
    if len(F):
        F = F.copy(); F[:, 0] -= hsec
    np.savez(out, flashes=F.astype(np.float32), n_files=len(keys), n_ok=len(good), status="ok")
    return ts, "ok", sum(r[0] for r in good), len(keys)

def main():
    t_start = time.time()
    man = np.load(P1B_CACHE / "active_hours_manifest.npz")
    hours = pd.date_range("2015-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz="UTC")
    hrs = np.sort(man["all_pull_hours"].astype(np.int64))
    assert hours[hrs].year.max() <= 2023
    need = set()
    for x in hrs:
        for b in (1, 2):
            c = hours[int(x) - b]
            if c >= GLM_START:
                need.add(c)
    need = sorted(need)
    print(f"GLM: {len(need)} unique clock hours to fetch", flush=True)
    tot = 0; st = {}; done = 0
    with ThreadPoolExecutor(3) as ex:
        for ts, s_, nb, nk in ex.map(fetch_clock_hour, need):
            tot += nb; st[s_] = st.get(s_, 0) + 1; done += 1
            if done % 200 == 0 or done == len(need):
                el = time.time() - t_start
                print(f"  {done}/{len(need)} {st} {tot/1e9:.1f} GB {tot/1e6/el:.0f} MB/s ETA {(len(need)-done)*el/done:.0f}s", flush=True)
    print("GLM download done", round(time.time() - t_start, 1), "s", flush=True)

if __name__ == "__main__":
    main()
