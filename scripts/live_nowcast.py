#!/usr/bin/env python3
"""Live NOAA data fetcher & experimental TorCast nowcast CLI.

EXPERIMENTAL RESEARCH TOOL ONLY — NOT an official forecast or warning system.
Always defer to official NOAA/NWS/SPC watches and warnings: https://www.weather.gov/

Examples:
    python scripts/live_nowcast.py --check-feeds
    python scripts/live_nowcast.py --time 2025-03-15T21:00Z --output-dir outputs/live_test --dry-run
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from torcast.grid import load_static_tables  # noqa: E402
from torcast.live import (  # noqa: E402
    MRMS_ROTATION_PRODUCTS,
    MRMS_S3_BASE,
    check_live_feeds,
    fetch_asos_window,
    fetch_nws_warnings,
    goes_glm_base,
    hrrr_natf_url,
    hrrr_sfcf_url,
    list_s3_keys,
)


def parse_utc(value: str | None) -> pd.Timestamp:
    if value is None:
        return pd.Timestamp(dt.datetime.now(dt.timezone.utc)).floor("h") - pd.Timedelta(hours=2)
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def main() -> int:
    parser = argparse.ArgumentParser(description="Experimental live NOAA feed check & TorCast nowcast puller.")
    parser.add_argument("--time", type=str, default=None, help="Target valid UTC hour (e.g. 2025-03-15T21:00Z). Defaults to now-2h UTC.")
    parser.add_argument("--check-feeds", action="store_true", help="Verify all public NOAA/IEM/AWS endpoints and exit.")
    parser.add_argument("--dry-run", action="store_true", help="Fetch live ASOS, NWS warning metadata, and S3 object manifests without scoring.")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs" / "live", help="Output directory for manifests/data.")
    args = parser.parse_args()

    target_utc = parse_utc(args.time)
    print(f"TorCast Live Data Check | Target UTC hour: {target_utc.isoformat()}")
    print("NOTE: Experimental research tool — always consult official NOAA/NWS warnings (https://www.weather.gov/).\n")

    if args.check_feeds or not args.dry_run:
        results = check_live_feeds(target_utc)
        all_ok = True
        for r in results:
            status = "OK  " if r["ok"] else "FAIL"
            all_ok = all_ok and r["ok"]
            extra = f" ({r['note']})" if r["note"] else ""
            print(f"  [{status}] {r['status']!s:>3s}  {r['feed']}{extra}")
        if args.check_feeds:
            return 0 if all_ok else 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tables = load_static_tables()
    stations = tables["stations_metadata"]["station"].astype(str).tolist()
    earlier = target_utc - pd.Timedelta(hours=2)

    print(f"\nPulling public NOAA inputs for {target_utc.isoformat()}...")
    asos = fetch_asos_window(stations, target_utc, lookback_hours=14)
    print(f"  IEM ASOS observations: {len(asos):,} rows across {asos['station'].nunique() if len(asos) else 0} stations")

    warns = fetch_nws_warnings(target_utc, lookback_hours=24)
    print(f"  IEM NWS warnings (24h, 11-state corridor): {len(warns):,} rows")

    glm_base = goes_glm_base(target_utc)
    glm_prefix = f"GLM-L2-LCFA/{target_utc:%Y}/{target_utc:%j}/{target_utc:%H}/"
    glm_keys = list_s3_keys(glm_base, glm_prefix, max_pages=1)
    print(f"  GOES-East GLM ({glm_base}): {len(glm_keys)} keys listed in hour prefix")

    mrms_counts = {}
    for prod in MRMS_ROTATION_PRODUCTS:
        pref = f"CONUS/{prod}/{target_utc:%Y%m%d}/"
        keys = list_s3_keys(MRMS_S3_BASE, pref, max_pages=1)
        mrms_counts[prod] = len(keys)
    print(f"  MRMS RotationTrack files listed for {target_utc:%Y-%m-%d}: {mrms_counts}")

    manifest = {
        "target_utc": target_utc.isoformat(),
        "asos_rows": int(len(asos)),
        "nws_warning_rows": int(len(warns)),
        "hrrr_f00_url": hrrr_sfcf_url(target_utc, 0),
        "hrrr_earlier_f04_url": hrrr_sfcf_url(earlier, 4),
        "hrrr_earlier_f06_url": hrrr_sfcf_url(earlier, 6),
        "hrrr_earlier_f08_url": hrrr_sfcf_url(earlier, 8),
        "hrrr_wrfnat_f00_url": hrrr_natf_url(target_utc, 0),
        "goes_glm_base": glm_base,
        "goes_glm_prefix": glm_prefix,
        "goes_glm_keys_sample_count": len(glm_keys),
        "mrms_rotation_counts": mrms_counts,
        "disclaimer": "Experimental research data manifest; not an official NOAA/NWS warning.",
    }
    manifest_path = args.output_dir / f"live_manifest_{target_utc:%Y%m%d_%H}z.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"\nSaved live data manifest to {manifest_path}")
    print("To assemble the full 622/577-feature live GRIB2+NetCDF grid and score, follow the research/ pipelines")
    print("using the static tables in data/static/ (grid_cells, idw_weights, hrrr_grid_lookup, block_c_nlcd, block_b_*_2021).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
