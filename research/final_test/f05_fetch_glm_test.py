"""Fetch GOES-16/19 GLM-L2-LCFA lightning flashes for 2024-2025 active test hours.

GOES-19 officially replaced GOES-16 as GOES-East on 2025-04-07.
  - Before 2025-04-07 00:00Z: primary s3://noaa-goes16
  - From   2025-04-07 00:00Z: primary s3://noaa-goes19 (with automatic fallback to s3://noaa-goes16 if empty/error)
Exact flash unpacking, quality flag == 0 filtering, and regional bbox match phase4/scripts/02_fetch_glm_hours.py.
"""
import os
import io, json, re, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import requests
import h5py

TEST_CACHE = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "final_test_2024_2025/cache"
HDIR = TEST_CACHE / "glm_hours"
HDIR.mkdir(parents=True, exist_ok=True)

G16_BASE = "https://noaa-goes16.s3.amazonaws.com/"
G19_BASE = "https://noaa-goes19.s3.amazonaws.com/"
G19_SWITCH = pd.Timestamp("2025-04-07 00:00:00", tz="UTC")
LAT0, LAT1, LON0, LON1 = 26.5, 39.5, -97.0, -78.0
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}

_S = requests.Session()
_S.mount("https://", requests.adapters.HTTPAdapter(pool_connections=128, pool_maxsize=128, max_retries=2))

def list_hour(base, ts):
    prefix = f"GLM-L2-LCFA/{ts.strftime('%Y')}/{ts.strftime('%j')}/{ts.strftime('%H')}/"
    keys = []; token = None
    while True:
        url = f"{base}?list-type=2&prefix={prefix}&max-keys=1000" + (f"&continuation-token={token}" if token else "")
        r = _S.get(url, timeout=30)
        if r.status_code != 200:
            return []
        root = ET.fromstring(r.text)
        keys += [c.find("s3:Key", NS).text for c in root.findall("s3:Contents", NS)]
        nt = root.find("s3:NextContinuationToken", NS)
        if nt is None:
            break
        token = nt.text
    return keys

def _unpack(d):
    raw = d[:]
    sf = d.attrs.get("scale_factor"); ao = d.attrs.get("add_offset")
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

def fetch_file(args):
    base, key = args
    b = None
    for att in range(3):
        try:
            r = _S.get(base + key, timeout=40)
            if r.status_code == 200:
                b = r.content
                break
        except Exception:
            pass
        time.sleep(0.7 * (att + 1))
    if b is None:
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
        d = np.load(out, allow_pickle=True)
        sat = str(d["sat"]) if "sat" in d else ("G19" if ts >= G19_SWITCH else "G16")
        st = str(d["status"])
        return ts, st, sat, int(d["n_files"]) if "n_files" in d else 0

    if ts >= G19_SWITCH:
        sat, base = "G19", G19_BASE
        keys = list_hour(base, ts)
        if len(keys) < 10:
            fb_keys = list_hour(G16_BASE, ts)
            if len(fb_keys) > len(keys):
                sat, base, keys = "G16_fb", G16_BASE, fb_keys
    else:
        sat, base = "G16", G16_BASE
        keys = list_hour(base, ts)

    if not keys:
        np.savez(out, flashes=np.zeros((0, 5), np.float32), n_files=0, n_ok=0, sat=sat, status="nofiles")
        return ts, "nofiles", sat, 0

    with ThreadPoolExecutor(16) as ex:
        res = list(ex.map(fetch_file, [(base, k) for k in keys]))
    good = [r for r in res if r is not None]
    fl = [r[1] for r in good if len(r[1])]
    F = np.concatenate(fl) if fl else np.zeros((0, 5))
    hsec = (ts - pd.Timestamp("2000-01-01", tz="UTC")).total_seconds()
    if len(F):
        F = F.copy(); F[:, 0] -= hsec
    np.savez(out, flashes=F.astype(np.float32), n_files=len(keys), n_ok=len(good), sat=sat, status="ok")
    return ts, "ok", sat, len(keys)

def main():
    t0 = time.time()
    p1a = np.load(TEST_CACHE / "test_phase1a_2024_2025.npz")
    act_h = np.sort(p1a["test_active_global"].astype(np.int64))
    hours = pd.date_range("2015-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz="UTC")
    need = sorted({hours[int(h)] - pd.Timedelta(hours=b) for h in act_h for b in (2, 1)})
    print(f"GLM test fetch: {len(need)} unique clock hours (G16 < {G19_SWITCH}, G19 >= {G19_SWITCH} w/ G16 fallback)", flush=True)
    sat_cnt = {}; st_cnt = {}; done = 0
    with ThreadPoolExecutor(6) as ex:
        futs = [ex.submit(fetch_clock_hour, ts) for ts in need]
        for f in as_completed(futs):
            ts, st, sat, nf = f.result()
            sat_cnt[sat] = sat_cnt.get(sat, 0) + 1
            st_cnt[st] = st_cnt.get(st, 0) + 1
            done += 1
            if done % 500 == 0 or done == len(need):
                print(f"  GLM {done}/{len(need)} ({time.time()-t0:.0f}s) st={st_cnt} sat={sat_cnt}", flush=True)
    # Coverage by year on active hours
    cov = {"unique_clock_hours": len(need), "status_counts": st_cnt, "satellite_counts": sat_cnt, "by_year": {}}
    for y in (2024, 2025):
        yh = [h for h in act_h if hours[int(h)].year == y]
        ok_y = 0; g19_y = 0; g16_y = 0; g16fb_y = 0
        for h in yh:
            t = hours[int(h)]
            p1 = HDIR / f"glm_{(t - pd.Timedelta(hours=1)).strftime('%Y%m%d%H')}.npz"
            p2 = HDIR / f"glm_{(t - pd.Timedelta(hours=2)).strftime('%Y%m%d%H')}.npz"
            if p1.exists() and p2.exists():
                d1 = np.load(p1, allow_pickle=True); d2 = np.load(p2, allow_pickle=True)
                if str(d1["status"]) == "ok" and str(d2["status"]) == "ok":
                    ok_y += 1
                s1 = str(d1["sat"])
                if s1 == "G19": g19_y += 1
                elif s1 == "G16": g16_y += 1
                else: g16fb_y += 1
        cov["by_year"][str(y)] = {"active_hours": len(yh), "both_hours_ok": ok_y, "pct_ok": round(100.0 * ok_y / max(1, len(yh)), 2),
                                  "sat_G16": g16_y, "sat_G19": g19_y, "sat_G16_fb": g16fb_y}
    (TEST_CACHE / "glm_fetch_coverage.json").write_text(json.dumps(cov, indent=2))
    print(f"DONE GLM in {time.time()-t0:.0f}s | {cov}", flush=True)

if __name__ == "__main__":
    main()
