"""TorCast v2 Live — impacted communities, counties, and active warning timeframes.

Pure-Python (standard library only) so the 5-minute GitHub Action needs no new
dependencies. Uses the committed gazetteer ``v2/live/data/gazetteer_ms_al_tn.json``
(USGS GNIS Populated Places + US Census county boundaries for MS, AL, TN).

For every active warning polygon (Model A, Model B, official NWS) this attaches:
  - issued_utc / expires_utc   ISO-8601 UTC
  - active_window_min         integer minutes from issued to expires
  - impacted_communities      ["Fayetteville, TN", ...]
  - impacted_counties         ["Lincoln County, TN", ...]

Definitions
  * TorCast Model A / Model B cones are 30-minute nowcast polygons (the cone
    length is the storm's 30-minute downstream reach). `expires_utc` is the
    scan valid time + 30 minutes and rolls forward while the same storm track
    keeps firing. `issued_utc` is the scan time at which that track first
    fired for that model in the current warning episode; the episode continues
    while the track keeps firing on consecutive scans (gap <= 20 minutes).
  * Official NWS Tornado Warnings use the NWS `onset`/`effective`/`sent`
    time as issued and the official NWS `expires` time.
"""
from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path
from typing import Any

GAZETTEER_PATH = Path(__file__).resolve().parent / "data" / "gazetteer_ms_al_tn.json"
TORCAST_HORIZON_MIN = 30
EPISODE_MAX_GAP_S = 1200.0  # same continuity window as storm-track matching
NEARBY_FALLBACK_KM = 3.0
NEARBY_FALLBACK_MAX = 5
MAX_COMMUNITIES = 250
CLASS_RANK = {"city": 0, "town": 0, "village": 1, "cdp": 2, "community": 3}

_GAZ_CACHE: dict[str, Any] | None = None


def _utc_iso(ts: float) -> str:
    return dt.datetime.fromtimestamp(float(ts), tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso(value: Any) -> float | None:
    if not value or not isinstance(value, str):
        return None
    try:
        d = dt.datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        if d.tzinfo is None:
            d = d.replace(tzinfo=dt.timezone.utc)
        return d.timestamp()
    except Exception:
        return None


def load_gazetteer(path: Path | None = None) -> dict[str, Any]:
    global _GAZ_CACHE
    if _GAZ_CACHE is not None and path is None:
        return _GAZ_CACHE
    p = Path(path) if path else GAZETTEER_PATH
    raw = json.loads(p.read_text())
    places = []
    for rec in raw.get("places", []):
        try:
            places.append((rec[0], rec[1], rec[2], float(rec[3]), float(rec[4]), rec[6] if len(rec) > 6 else "community"))
        except Exception:
            continue
    counties = []
    for c in raw.get("counties", []):
        counties.append({
            "name": c.get("name"),
            "state": c.get("state"),
            "rings": c.get("rings") or [],
            "bbox": c.get("bbox") or [-180, -90, 180, 90],
        })
    gaz = {"places": places, "counties": counties, "source": raw.get("sources")}
    if path is None:
        _GAZ_CACHE = gaz
    return gaz


def _point_in_ring(lon: float, lat: float, ring: list) -> bool:
    inside = False
    n = len(ring)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = ring[i][0], ring[i][1]
        xj, yj = ring[j][0], ring[j][1]
        if (yi > lat) != (yj > lat):
            xint = (xj - xi) * (lat - yi) / (yj - yi) + xi
            if lon < xint:
                inside = not inside
        j = i
    return inside


def _geometry_polygons(geom: dict[str, Any] | None) -> list:
    if not geom or not isinstance(geom, dict):
        return []
    if geom.get("type") == "Polygon" and isinstance(geom.get("coordinates"), list):
        return [geom["coordinates"]]
    if geom.get("type") == "MultiPolygon" and isinstance(geom.get("coordinates"), list):
        return [p for p in geom["coordinates"] if isinstance(p, list)]
    return []


def point_in_geometry(lat: float, lon: float, polys: list) -> bool:
    for rings in polys:
        if not rings or not _point_in_ring(lon, lat, rings[0]):
            continue
        if any(_point_in_ring(lon, lat, h) for h in rings[1:]):
            continue
        return True
    return False


def _point_in_county(lat: float, lon: float, county: dict[str, Any]) -> bool:
    bb = county["bbox"]
    if lon < bb[0] or lon > bb[2] or lat < bb[1] or lat > bb[3]:
        return False
    inside = False
    for ring in county["rings"]:
        if _point_in_ring(lon, lat, ring):
            inside = not inside
    return inside


def _bbox_of(polys: list):
    xs, ys = [], []
    for rings in polys:
        for ring in rings:
            for pt in ring:
                xs.append(float(pt[0]))
                ys.append(float(pt[1]))
    if not xs:
        return None
    return min(xs), min(ys), max(xs), max(ys)


def _centroid(polys: list):
    pts = []
    for rings in polys:
        if rings:
            pts.extend(rings[0][:-1] if len(rings[0]) > 1 else rings[0])
    if not pts:
        return None
    return sum(p[1] for p in pts) / len(pts), sum(p[0] for p in pts) / len(pts)


def _km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    kx = 111.320 * math.cos(math.radians((lat1 + lat2) / 2.0))
    return math.hypot((lon2 - lon1) * kx, (lat2 - lat1) * 111.132)


def _dist_point_seg_km(lat: float, lon: float, a: list, b: list) -> float:
    kx = 111.320 * math.cos(math.radians(lat))
    px, py = lon * kx, lat * 111.132
    ax, ay = a[0] * kx, a[1] * 111.132
    bx, by = b[0] * kx, b[1] * 111.132
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    t = 0.0 if l2 <= 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def distance_to_geometry_km(lat: float, lon: float, polys: list) -> float:
    if point_in_geometry(lat, lon, polys):
        return 0.0
    best = float("inf")
    for rings in polys:
        for ring in rings:
            for i in range(len(ring) - 1):
                best = min(best, _dist_point_seg_km(lat, lon, ring[i], ring[i + 1]))
    return best


def _segments_intersect(p1, p2, p3, p4) -> bool:
    def orient(a, b, c):
        v = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        return 0 if abs(v) < 1e-12 else (1 if v > 0 else -1)
    o1, o2 = orient(p1, p2, p3), orient(p1, p2, p4)
    o3, o4 = orient(p3, p4, p1), orient(p3, p4, p2)
    return o1 != o2 and o3 != o4


def _edges(rings_list: list) -> list:
    out = []
    for ring in rings_list:
        for i in range(len(ring) - 1):
            out.append((ring[i], ring[i + 1]))
    return out


def counties_for_geometry(polys: list, gaz: dict[str, Any]) -> list[str]:
    bb = _bbox_of(polys)
    if bb is None:
        return []
    warn_edges = _edges([r for rings in polys for r in rings])
    warn_vertices = [pt for rings in polys for ring in rings for pt in ring]
    found = []
    for c in gaz["counties"]:
        cb = c["bbox"]
        if cb[2] < bb[0] or cb[0] > bb[2] or cb[3] < bb[1] or cb[1] > bb[3]:
            continue
        hit = any(
            bb[0] <= v[0] <= cb[2] and bb[1] <= v[1] <= cb[3] and _point_in_county(v[1], v[0], c)
            for v in warn_vertices
        )
        if not hit:
            cverts = [pt for ring in c["rings"] for pt in ring]
            hit = any(
                bb[0] <= v[0] <= bb[2] and bb[1] <= v[1] <= bb[3] and point_in_geometry(v[1], v[0], polys)
                for v in cverts
            )
        if not hit:
            cedges = _edges(c["rings"])
            hit = any(_segments_intersect(a, b, cp, dp) for a, b in warn_edges for cp, dp in cedges)
        if hit:
            found.append(f"{c['name']}, {c['state']}")
    return sorted(set(found))


def communities_for_geometry(polys: list, gaz: dict[str, Any], center=None):
    """Return (labels, details, match_mode). match_mode: inside | nearby | none."""
    bb = _bbox_of(polys)
    if bb is None:
        return [], [], "none"
    ref = center or _centroid(polys)
    inside = []
    for name, county, state, lat, lon, klass in gaz["places"]:
        if lon < bb[0] or lon > bb[2] or lat < bb[1] or lat > bb[3]:
            continue
        if point_in_geometry(lat, lon, polys):
            d = _km(ref[0], ref[1], lat, lon) if ref else 0.0
            inside.append((d, name, county, state, lat, lon, 0.0, klass))
    mode = "inside"
    chosen = inside
    if not inside:
        mode = "nearby"
        mid_lat = (bb[1] + bb[3]) / 2.0
        pad_lat = NEARBY_FALLBACK_KM / 111.132
        pad_lon = NEARBY_FALLBACK_KM / (111.320 * max(0.2, math.cos(math.radians(mid_lat))))
        near = []
        for name, county, state, lat, lon, klass in gaz["places"]:
            if lon < bb[0] - pad_lon or lon > bb[2] + pad_lon or lat < bb[1] - pad_lat or lat > bb[3] + pad_lat:
                continue
            dpoly = distance_to_geometry_km(lat, lon, polys)
            if 0.0 < dpoly <= NEARBY_FALLBACK_KM:
                d = _km(ref[0], ref[1], lat, lon) if ref else dpoly
                near.append((d, name, county, state, lat, lon, dpoly, klass))
        near.sort(key=lambda t: (t[6], t[0]))
        chosen = near[:NEARBY_FALLBACK_MAX]
        if not chosen:
            mode = "none"
    # Lead with incorporated cities/towns and Census designated places, then by distance to the storm.
    chosen = sorted(chosen, key=lambda t: (CLASS_RANK.get(t[7], 4), t[0], t[1]))[:MAX_COMMUNITIES]
    labels, details, seen = [], [], set()
    for t in chosen:
        label = f"{t[1]}, {t[3]}"
        det = {"name": t[1], "county": f"{t[2]}, {t[3]}", "state": t[3], "lat": t[4], "lon": t[5], "class": t[7]}
        if mode == "nearby":
            det["distance_to_polygon_km"] = round(float(t[6]), 1)
        details.append(det)
        if label not in seen:
            seen.add(label)
            labels.append(label)
    return labels, details, mode


def _episode_issued(episodes, key: str, scan_ts: float) -> float:
    if episodes is None:
        return scan_ts
    prev = episodes.get(key)
    issued = scan_ts
    if isinstance(prev, dict):
        last_seen = float(prev.get("last_seen_ts", -1e18))
        gap = scan_ts - last_seen
        if -60.0 <= gap <= EPISODE_MAX_GAP_S and prev.get("issued_ts") is not None:
            issued = float(prev["issued_ts"])
    episodes[key] = {"issued_ts": issued, "last_seen_ts": scan_ts}
    return issued


def enrich_model_feature(feature, model_key: str, storm_center, episodes, gaz=None, fallback_scan_utc=None):
    gaz = gaz or load_gazetteer()
    props = feature.setdefault("properties", {})
    polys = _geometry_polygons(feature.get("geometry"))
    scan_ts = parse_iso(props.get("valid_time_utc")) or parse_iso(fallback_scan_utc)
    if scan_ts is not None:
        issued = _episode_issued(episodes, f"{model_key}:{props.get('track_id')}", scan_ts)
        expires = scan_ts + TORCAST_HORIZON_MIN * 60.0
        props["issued_utc"] = _utc_iso(issued)
        props["expires_utc"] = _utc_iso(expires)
        props["active_window_min"] = int(round((expires - issued) / 60.0))
        props["horizon_min"] = TORCAST_HORIZON_MIN
    labels, details, mode = communities_for_geometry(polys, gaz, storm_center)
    props["impacted_communities"] = labels
    props["impacted_community_details"] = details
    props["communities_match"] = mode
    counties = counties_for_geometry(polys, gaz)
    if not counties:
        counties = sorted({d["county"] for d in details})
    props["impacted_counties"] = counties
    return feature


def enrich_nws_feature(feature, gaz=None):
    gaz = gaz or load_gazetteer()
    props = feature.setdefault("properties", {})
    polys = _geometry_polygons(feature.get("geometry"))
    issued_ts = parse_iso(props.get("onset")) or parse_iso(props.get("effective")) or parse_iso(props.get("sent"))
    expires_ts = parse_iso(props.get("expires")) or parse_iso(props.get("ends"))
    props["issued_utc"] = _utc_iso(issued_ts) if issued_ts is not None else None
    props["expires_utc"] = _utc_iso(expires_ts) if expires_ts is not None else None
    if issued_ts is not None and expires_ts is not None and expires_ts >= issued_ts:
        props["active_window_min"] = int(round((expires_ts - issued_ts) / 60.0))
    else:
        props["active_window_min"] = None
    labels, details, mode = communities_for_geometry(polys, gaz, None)
    props["impacted_communities"] = labels
    props["impacted_community_details"] = details
    props["communities_match"] = mode
    counties = counties_for_geometry(polys, gaz)
    if not counties:
        counties = sorted({d["county"] for d in details})
    props["impacted_counties"] = counties
    return feature


def prune_episodes(episodes: dict, ref_ts: float) -> dict:
    return {
        k: v for k, v in episodes.items()
        if isinstance(v, dict) and (ref_ts - float(v.get("last_seen_ts", 0.0))) <= EPISODE_MAX_GAP_S
    }
