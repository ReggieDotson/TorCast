#!/usr/bin/env python3
"""Synthetic verification: impacted communities, counties, and active timeframes.

Builds synthetic Model A and Model B warning cones (exact live cone geometry)
over Lincoln County, TN and Huntsville, AL, plus a synthetic NWS polygon, and
checks the enrichment attached by communities.py. Also checks warning-episode
issuance continuity. Standard library only.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import sys
import time
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from communities import (  # noqa: E402
    TORCAST_HORIZON_MIN,
    enrich_model_feature,
    enrich_nws_feature,
    load_gazetteer,
)

# Exact cone geometry constants from models_ab.py (kept dependency-free here).
CONE_W0, CONE_W1, CONE_BACK_KM = 4.5, 7.5, 3.5


def cone_ring(lat, lon, ux, uy, spd):
    L_km = max(18.0, min(62.0, spd * 1.8))
    n = math.hypot(ux, uy)
    ux, uy = (ux / n, uy / n) if n > 1e-6 else (0.866, 0.5)
    px, py = -uy, ux
    c_lat = 111.132
    c_lon = 111.320 * math.cos(math.radians(lat))
    pts = [
        (-CONE_BACK_KM * ux - CONE_W0 * px, -CONE_BACK_KM * uy - CONE_W0 * py),
        (L_km * ux - CONE_W1 * px, L_km * uy - CONE_W1 * py),
        (L_km * ux + CONE_W1 * px, L_km * uy + CONE_W1 * py),
        (-CONE_BACK_KM * ux + CONE_W0 * px, -CONE_BACK_KM * uy + CONE_W0 * py),
    ]
    ring = [[round(lon + x / c_lon, 5), round(lat + y / c_lat, 5)] for x, y in pts]
    ring.append(ring[0])
    return ring


def model_feature(model_key, track_id, radar, lat, lon, ux, uy, spd, scan_utc, prob):
    return {
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [cone_ring(lat, lon, ux, uy, spd)]},
        "properties": {
            "source": "model_a_7d" if model_key == "model_a" else "model_b_8a",
            "track_id": track_id,
            "radar": radar,
            "probability": prob,
            "valid_time_utc": scan_utc,
        },
    }


def show(title, feat):
    p = feat["properties"]
    print(f"\n== {title} ==")
    for k in ("track_id", "radar", "issued_utc", "expires_utc", "active_window_min", "horizon_min", "communities_match"):
        if k in p:
            print(f"  {k}: {p[k]}")
    print(f"  impacted_counties: {p['impacted_counties']}")
    print(f"  impacted_communities ({len(p['impacted_communities'])}): {p['impacted_communities']}")


def main() -> int:
    t0 = time.time()
    gaz = load_gazetteer()
    t_load = time.time() - t0
    names = {(p[0], p[2]) for p in gaz["places"]}
    for q in (("Fayetteville", "TN"), ("Flintville", "TN"), ("Vanntown", "TN"), ("Belvidere", "TN"), ("Lexie Crossroads", "TN")):
        assert q in names, f"missing gazetteer place {q}"
    print(f"Gazetteer: {len(gaz['places'])} populated places, {len(gaz['counties'])} counties; load {t_load:.2f}s")
    print("Lincoln County area check present: Fayetteville, Flintville, Vanntown (Lincoln Co., TN); Belvidere, Lexie Crossroads (Franklin Co., TN)")

    failures = []
    episodes: dict = {}
    scan1 = "2026-04-03T01:10:00Z"

    # Model A: storm near Flintville moving NNE toward Fayetteville (Lincoln Co., TN)
    a = model_feature("model_a", "KHTX_000101", "KHTX", 35.02, -86.44, 0.35, 0.94, 16.0, scan1, 0.41)
    enrich_model_feature(a, "model_a", (35.02, -86.44), episodes, gaz)
    show("Synthetic Model A cone — Lincoln County, TN (scan 01:10Z)", a)

    # Model B: storm SW of Fayetteville moving NE
    b = model_feature("model_b", "KHTX_000102", "KHTX", 35.05, -86.62, 0.75, 0.66, 18.0, scan1, 0.33)
    enrich_model_feature(b, "model_b", (35.05, -86.62), episodes, gaz)
    show("Synthetic Model B cone — Lincoln County, TN (scan 01:10Z)", b)

    # Model A: Huntsville, AL
    h = model_feature("model_a", "KHTX_000103", "KHTX", 34.66, -86.70, 0.8, 0.6, 15.0, scan1, 0.52)
    enrich_model_feature(h, "model_a", (34.66, -86.70), episodes, gaz)
    show("Synthetic Model A cone — Huntsville, AL", h)

    for feat, must in ((a, ["Flintville, TN"]), (b, ["Fayetteville, TN"])):
        comms = feat["properties"]["impacted_communities"]
        for m in must:
            if m not in comms:
                failures.append(f"{m} not in {feat['properties']['track_id']} communities: {comms}")
    lin = [f for f in (a, b) if "Lincoln County, TN" in f["properties"]["impacted_counties"]]
    if len(lin) < 2:
        failures.append("Lincoln County, TN missing from synthetic Lincoln cones")
    if "Huntsville, AL" not in h["properties"]["impacted_communities"]:
        failures.append("Huntsville, AL not matched")
    if "Madison County, AL" not in h["properties"]["impacted_counties"]:
        failures.append("Madison County, AL not matched")

    for feat in (a, b, h):
        p = feat["properties"]
        if p["issued_utc"] != scan1 or p["expires_utc"] != "2026-04-03T01:40:00Z" or p["active_window_min"] != TORCAST_HORIZON_MIN:
            failures.append(f"timeframe wrong on first scan: {p['issued_utc']} {p['expires_utc']} {p['active_window_min']}")

    # Continuity: same Model A track fires again 6 minutes later -> issued preserved, expires rolls forward.
    scan2 = "2026-04-03T01:16:00Z"
    a2 = model_feature("model_a", "KHTX_000101", "KHTX", 35.05, -86.43, 0.35, 0.94, 16.0, scan2, 0.44)
    enrich_model_feature(a2, "model_a", (35.05, -86.43), episodes, gaz)
    show("Same Model A track, next scan 01:16Z (issuance continuity)", a2)
    p2 = a2["properties"]
    if p2["issued_utc"] != scan1 or p2["expires_utc"] != "2026-04-03T01:46:00Z" or p2["active_window_min"] != 36:
        failures.append(f"continuity wrong: {p2['issued_utc']} {p2['expires_utc']} {p2['active_window_min']}")

    # Re-fire after a long gap (>20 min) -> new issuance.
    a3 = model_feature("model_a", "KHTX_000101", "KHTX", 35.05, -86.43, 0.35, 0.94, 16.0, "2026-04-03T02:30:00Z", 0.44)
    enrich_model_feature(a3, "model_a", (35.05, -86.43), episodes, gaz)
    if a3["properties"]["issued_utc"] != "2026-04-03T02:30:00Z":
        failures.append("re-issuance after gap did not reset issued_utc")

    # Synthetic official NWS Tornado Warning polygon over southern Lincoln / Franklin Co., TN
    nws = {
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [[
            [-86.50, 34.98], [-86.22, 35.00], [-86.20, 35.17], [-86.48, 35.15], [-86.50, 34.98],
        ]]},
        "properties": {
            "source": "nws", "event": "Tornado Warning",
            "onset": "2026-04-02T20:05:00-05:00", "effective": "2026-04-02T20:05:00-05:00",
            "expires": "2026-04-02T20:50:00-05:00",
        },
    }
    enrich_nws_feature(nws, gaz)
    show("Synthetic NWS Tornado Warning — Lincoln/Franklin Co., TN", nws)
    pn = nws["properties"]
    if pn["issued_utc"] != "2026-04-03T01:05:00Z" or pn["expires_utc"] != "2026-04-03T01:50:00Z" or pn["active_window_min"] != 45:
        failures.append(f"NWS timeframe wrong: {pn['issued_utc']} {pn['expires_utc']} {pn['active_window_min']}")
    if not any(c in pn["impacted_communities"] for c in ("Flintville, TN", "Belvidere, TN", "Vanntown, TN")):
        failures.append(f"NWS polygon communities unexpected: {pn['impacted_communities']}")

    # Rural fallback: tiny polygon in open country with no place strictly inside.
    tiny = {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [[
        [-86.4700, 35.0000], [-86.4650, 35.0000], [-86.4650, 35.0040], [-86.4700, 35.0040], [-86.4700, 35.0000]]]}, "properties": {}}
    enrich_nws_feature(tiny, gaz)
    print(f"\nTiny rural polygon fallback: match={tiny['properties']['communities_match']} "
          f"communities={tiny['properties']['impacted_communities']} counties={tiny['properties']['impacted_counties']}")

    print(f"\nTotal synthetic test time: {time.time() - t0:.2f}s")
    if failures:
        print("FAILURES:")
        for f in failures:
            print("  -", f)
        return 1
    print("ALL SYNTHETIC COMMUNITY / TIMEFRAME CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
