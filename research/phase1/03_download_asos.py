"""Download and cache 2015-2025 hourly routine METAR/ASOS observations from Iowa Environmental Mesonet (IEM)."""
from __future__ import annotations
import os

import io
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests

BASE = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1"
ASOS_DIR = BASE / "asos"
ASOS_DIR.mkdir(parents=True, exist_ok=True)

# 52 well-distributed ASOS stations across MS, AL, TN and upstream LA, AR, MO, KY, GA, FL, TX-border
STATIONS = [
    # Mississippi (11)
    "JAN", "MEI", "TUP", "GWO", "GLH", "PIB", "GPT", "MCB", "GTR", "UOX", "HEZ",
    # Alabama (10)
    "BHM", "HSV", "MGM", "MOB", "TCL", "MSL", "ANB", "DHN", "AUO", "BFM",
    # Tennessee (9)
    "BNA", "MEM", "CHA", "TYS", "TRI", "MKL", "CKV", "CSV", "MQY",
    # Louisiana (7 - upstream W/SW/S)
    "SHV", "MLU", "ESF", "BTR", "MSY", "LFT", "LCH",
    # Arkansas (6 - upstream W/NW)
    "LIT", "ELD", "PBF", "JBR", "TXK", "FSM",
    # Neighbor ring (9 - N/E/S context for clean IDW near borders)
    "CGI", "PAH", "BWG", "ATL", "CSG", "RMG", "PNS", "VPS", "TLH",
]

START_UTC = pd.Timestamp("2014-12-31 12:00:00", tz="UTC")  # 12h lead buffer for 2015-01-01 00Z lags
END_UTC = pd.Timestamp("2026-01-01 00:00:00", tz="UTC")
IEM_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"


def fetch_station(stn: str) -> dict:
    out_pq = ASOS_DIR / f"{stn}_2015_2025.parquet"
    if out_pq.exists() and out_pq.stat().st_size > 10_000:
        df = pd.read_parquet(out_pq)
        return {"station": stn, "status": "cached", "rows": len(df),
                "lat": float(df["lat"].iloc[0]), "lon": float(df["lon"].iloc[0]),
                "elev_m": float(df["elevation"].iloc[0])}

    params = [
        ("station", stn),
        ("data", "tmpf"), ("data", "dwpf"), ("data", "relh"),
        ("data", "drct"), ("data", "sknt"),
        ("data", "alti"), ("data", "mslp"), ("data", "p01i"),
        ("year1", "2014"), ("month1", "12"), ("day1", "31"),
        ("year2", "2026"), ("month2", "1"), ("day2", "2"),
        ("tz", "UTC"), ("format", "onlycomma"),
        ("latlon", "yes"), ("elev", "yes"),
        ("missing", "M"), ("trace", "T"),
        ("direct", "no"), ("report_type", "3"),
    ]
    last_err = None
    for attempt in range(3):
        try:
            r = requests.get(IEM_URL, params=params, timeout=120)
            r.raise_for_status()
            text = r.text
            if not text.startswith("station,valid"):
                raise ValueError(f"Unexpected response head: {text[:120]!r}")
            df = pd.read_csv(io.StringIO(text), na_values=["M", "null", ""])
            if len(df) < 1000:
                return {"station": stn, "status": "sparse", "rows": len(df)}
            df["valid_utc"] = pd.to_datetime(df["valid"], utc=True, errors="coerce")
            df = df[df["valid_utc"].notna()].copy()
            # Map trace precip 'T' to 0.001 inches before numeric coercion
            df["p01i"] = df["p01i"].replace("T", 0.001)
            for col in ["lon", "lat", "elevation", "tmpf", "dwpf", "relh", "drct", "sknt", "alti", "mslp", "p01i"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            # Keep exact forecast-available binning: ceil to integer UTC hour (obs at 00:54Z -> available at 01:00Z, zero lookahead)
            df["hour_utc"] = df["valid_utc"].dt.ceil("1h")
            df = df.sort_values("valid_utc").drop_duplicates(subset=["hour_utc"], keep="last")
            df = df[(df["hour_utc"] >= START_UTC) & (df["hour_utc"] <= END_UTC)].copy()
            keep_cols = ["station", "hour_utc", "lon", "lat", "elevation", "tmpf", "dwpf", "relh", "drct", "sknt", "alti", "mslp", "p01i"]
            df = df[keep_cols].reset_index(drop=True)
            df.to_parquet(out_pq, index=False)
            return {
                "station": stn, "status": "ok", "rows": len(df),
                "lat": float(df["lat"].dropna().median()),
                "lon": float(df["lon"].dropna().median()),
                "elev_m": float(df["elevation"].dropna().median()),
                "tmpf_pct": round(100 * float(df["tmpf"].notna().mean()), 1),
                "dwpf_pct": round(100 * float(df["dwpf"].notna().mean()), 1),
                "alti_pct": round(100 * float(df["alti"].notna().mean()), 1),
                "mslp_pct": round(100 * float(df["mslp"].notna().mean()), 1),
                "wind_pct": round(100 * float((df["drct"].notna() & df["sknt"].notna()).mean()), 1),
            }
        except Exception as e:
            last_err = e
            time.sleep(2.0 * (attempt + 1))
    return {"station": stn, "status": f"error: {last_err}", "rows": 0}


def main():
    print(f"Downloading {len(STATIONS)} ASOS stations from IEM (2014-12-31 to 2026-01-01 UTC)...")
    t0 = time.time()
    results = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(fetch_station, s): s for s in STATIONS}
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            print(f"  {res['station']:4s}: {res['status']:7s} rows={res.get('rows', 0):6d} tmp={res.get('tmpf_pct','-')}% dwp={res.get('dwpf_pct','-')}% wind={res.get('wind_pct','-')}% mslp={res.get('mslp_pct','-')}%")
    meta = pd.DataFrame(results).sort_values("station")
    meta.to_parquet(ASOS_DIR / "stations_metadata.parquet", index=False)
    ok = meta[meta["status"].isin(["ok", "cached"])]
    print(f"Done in {time.time()-t0:.1f}s: {len(ok)}/{len(STATIONS)} stations usable.")
    if len(meta) - len(ok):
        print("Non-ok stations:", meta[~meta["status"].isin(["ok", "cached"])][["station", "status", "rows"]].to_dict("records"))


if __name__ == "__main__":
    main()
