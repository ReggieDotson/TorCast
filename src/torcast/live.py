"""Public NOAA/IEM/AWS data-source endpoints & lightweight live fetchers for TorCast.

Every source used here is public and requires NO API key or commercial license.
"""

from __future__ import annotations

import datetime as dt
import xml.etree.ElementTree as ET
from typing import Any

import pandas as pd

# Verified public endpoints (no API keys required)
IEM_ASOS_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
IEM_WATCHWARN_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/gis/watchwarn.py"
HRRR_S3_BASE = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
MRMS_S3_BASE = "https://noaa-mrms-pds.s3.amazonaws.com"
GOES16_S3_BASE = "https://noaa-goes16.s3.amazonaws.com"
GOES19_S3_BASE = "https://noaa-goes19.s3.amazonaws.com"
GOES19_SWITCH_UTC = pd.Timestamp("2025-04-07 00:00:00", tz="UTC")
SPC_REPORTS_URL = "https://www.spc.noaa.gov/climo/reports/"
SPC_WCM_URL = "https://www.spc.noaa.gov/wcm/"

S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
CORRIDOR_STATES = ("MS", "AL", "TN", "AR", "LA", "MO", "KY", "GA", "IN", "IL", "FL")
MRMS_ROTATION_PRODUCTS = (
    "RotationTrack30min_00.50",
    "RotationTrack60min_00.50",
    "RotationTrackML30min_00.50",
    "RotationTrackML60min_00.50",
)


def hrrr_sfcf_url(run_time_utc: pd.Timestamp, fhr: int = 0) -> str:
    return f"{HRRR_S3_BASE}/hrrr.{run_time_utc:%Y%m%d}/conus/hrrr.t{run_time_utc:%H}z.wrfsfcf{fhr:02d}.grib2"


def hrrr_natf_url(run_time_utc: pd.Timestamp, fhr: int = 0) -> str:
    return f"{HRRR_S3_BASE}/hrrr.{run_time_utc:%Y%m%d}/conus/hrrr.t{run_time_utc:%H}z.wrfnatf{fhr:02d}.grib2"


def goes_glm_base(valid_time_utc: pd.Timestamp) -> str:
    """Automatic GOES-East satellite selection (GOES-16 pre-2025-04-07, GOES-19 on/after)."""
    ts = pd.Timestamp(valid_time_utc)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return GOES19_S3_BASE if ts >= GOES19_SWITCH_UTC else GOES16_S3_BASE


def check_live_feeds(target_utc: pd.Timestamp | None = None, timeout: int = 12) -> list[dict[str, Any]]:
    """Verify reachability of every public NOAA/IEM/AWS feed used by live nowcasting."""
    import requests

    if target_utc is None:
        now = pd.Timestamp(dt.datetime.now(dt.timezone.utc)).floor("h") - pd.Timedelta(hours=2)
    else:
        now = pd.Timestamp(target_utc)
        if now.tzinfo is None:
            now = now.tz_localize("UTC")
    earlier = now - pd.Timedelta(hours=2)
    glm_base = goes_glm_base(now)
    glm_prefix = f"GLM-L2-LCFA/{now:%Y}/{now:%j}/{now:%H}/"
    mrms_prefix = f"CONUS/RotationTrack60min_00.50/{now:%Y%m%d}/"

    checks = [
        ("IEM ASOS Surface", "GET", f"{IEM_ASOS_URL}?station=BHM&data=tmpf&year1={now.year}&month1={now.month}&day1={now.day}&year2={now.year}&month2={now.month}&day2={now.day}&tz=UTC&format=onlycomma"),
        ("IEM NWS Watch/Warn GIS", "HEAD", f"{IEM_WATCHWARN_URL}?location_group=states&states=AL&sts={earlier:%Y-%m-%dT%H:%MZ}&ets={now:%Y-%m-%dT%H:%MZ}&accept=csv&limitps=yes&phenomena=TO&significance=W"),
        ("AWS HRRR wrfsfcf00 (.idx)", "HEAD", hrrr_sfcf_url(now, 0) + ".idx"),
        ("AWS HRRR earlier-run t-2h F04 (.idx)", "HEAD", hrrr_sfcf_url(earlier, 4) + ".idx"),
        ("AWS HRRR wrfnatf00 (.idx)", "HEAD", hrrr_natf_url(now, 0) + ".idx"),
        ("AWS MRMS RotationTrack60min", "GET", f"{MRMS_S3_BASE}/?list-type=2&prefix={mrms_prefix}&max-keys=1"),
        ("AWS GOES-East GLM-L2-LCFA", "GET", f"{glm_base}/?list-type=2&prefix={glm_prefix}&max-keys=1"),
        ("NOAA SPC Reports", "HEAD", SPC_REPORTS_URL),
    ]

    sess = requests.Session()
    results = []
    for name, method, url in checks:
        try:
            r = sess.request(method, url, timeout=timeout)
            ok = r.status_code == 200
            extra = ""
            if ok and "list-type=2" in url:
                extra = "objects_found" if "<Key>" in r.text else "empty_prefix"
            results.append({"feed": name, "status": r.status_code, "ok": ok, "note": extra, "url": url})
        except Exception as exc:
            results.append({"feed": name, "status": "ERR", "ok": False, "note": str(exc)[:100], "url": url})
    return results


def fetch_asos_window(stations: list[str], end_utc: pd.Timestamp, lookback_hours: int = 14) -> pd.DataFrame:
    """Pull hourly surface observations for the requested ICAO station list from IEM ASOS."""
    import io
    import requests

    start_utc = end_utc - pd.Timedelta(hours=lookback_hours)
    params = {
        "station": stations,
        "data": ["tmpf", "dwpf", "relh", "drct", "sknt", "p01i", "alti", "mslp"],
        "year1": start_utc.year, "month1": start_utc.month, "day1": start_utc.day,
        "year2": end_utc.year, "month2": end_utc.month, "day2": end_utc.day,
        "tz": "UTC", "format": "onlycomma", "latlon": "no", "elev": "no",
        "missing": "null", "trace": "0.0001", "direct": "no", "report_type": [3, 4],
    }
    r = requests.get(IEM_ASOS_URL, params=params, timeout=60)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text), low_memory=False)
    df["valid"] = pd.to_datetime(df["valid"], utc=True, errors="coerce")
    return df


def fetch_nws_warnings(end_utc: pd.Timestamp, lookback_hours: int = 24, states: tuple[str, ...] = CORRIDOR_STATES) -> pd.DataFrame:
    """Fetch NWS TO.W and SV.W warning polygons strictly issued <= end_utc from IEM Watch/Warn GIS."""
    import io
    import requests

    sts = end_utc - pd.Timedelta(hours=lookback_hours)
    params = [
        ("location_group", "states"),
        *[("states", st) for st in states],
        ("sts", sts.strftime("%Y-%m-%dT%H:%MZ")),
        ("ets", end_utc.strftime("%Y-%m-%dT%H:%MZ")),
        ("accept", "csv"),
        ("limitps", "yes"),
        ("phenomena", "TO"),
        ("phenomena", "SV"),
        ("significance", "W"),
    ]
    r = requests.get(IEM_WATCHWARN_URL, params=params, timeout=60)
    r.raise_for_status()
    if not r.text.strip():
        return pd.DataFrame()
    return pd.read_csv(io.StringIO(r.text), low_memory=False)


def list_s3_keys(base_url: str, prefix: str, max_pages: int = 5, timeout: int = 30) -> list[str]:
    """List object keys from a public AWS S3 bucket using anonymous ListObjectsV2 XML."""
    import requests

    keys: list[str] = []
    token: str | None = None
    sess = requests.Session()
    for _ in range(max_pages):
        url = f"{base_url}/?list-type=2&prefix={prefix}&max-keys=1000"
        if token:
            url += f"&continuation-token={token}"
        r = sess.get(url, timeout=timeout)
        if r.status_code != 200:
            break
        root = ET.fromstring(r.text)
        for el in root.findall("s3:Contents", S3_NS):
            k = el.find("s3:Key", S3_NS)
            if k is not None and k.text:
                keys.append(k.text)
        nt = root.find("s3:NextContinuationToken", S3_NS)
        if nt is None or not nt.text:
            break
        token = nt.text
    return keys
