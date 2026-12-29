"""Regression tests for causal dual-polarization sweep pairing in live TorCast v2."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path
from unittest.mock import patch

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import radar_core as rc  # noqa: E402

REFERENCE_KEY = "2025/04/03/KNQA/KNQA20250403_060454_V06"
REFERENCE_SHA256 = "e53c75e21e1b129bfb943faad853b6a5fdbeea12c24d4a8c19dfc3b3f79f2847"
FEATURES = {
    "zdr_p95_12": (45, 2.5625),
    "cc_min_3": (39, 0.9150000214576721),
    "kdp_p95_12": (35, 1.9196938276290894),
    "tds_score": (39, 0.0),
}


def test_selection_rules():
    """Only actual dual-pol sweeps at <=0.85 degrees and 0..360 s old may be paired."""
    def sweep(ts, el, moments):
        return {"ts_mid": float(ts), "el_mean": el, "elev_num": int(ts) % 1000,
                "moments": {m: {} for m in moments}}

    vel = sweep(1000, 0.48, [b"VEL", b"REF"])
    dp = sweep(980, 0.48, [b"REF", b"ZDR", b"RHO", b"PHI"])
    rho_only = sweep(990, 0.85, [b"RHO"])
    zdr_only = sweep(640, 0.48, [b"ZDR"])
    future = sweep(1001, 0.48, [b"REF", b"ZDR", b"RHO"])
    higher = sweep(995, 0.88, [b"REF", b"ZDR", b"RHO", b"PHI"])
    stale = sweep(639, 0.48, [b"REF", b"ZDR", b"RHO", b"PHI"])

    def selected(sweeps):
        captured = []

        def capture(*args, **kwargs):
            captured.append(args[4])
            return [], []

        with patch.object(rc, "parse_msg31_sweeps_v7b", return_value={"sweeps": list(sweeps)}), \
             patch.object(rc, "compute_volume_max_dbz", return_value=None), \
             patch.object(rc, "process_single_cut_v7b", side_effect=capture):
            rc.extract_live_volume("KNQA", 35.3447, -89.8733, b"", "synthetic")
        assert len(captured) == 1
        return captured[0]

    assert selected([dp, stale, higher, vel, future]) is dp
    assert selected([dp, rho_only, higher, vel, future]) is rho_only
    assert selected([zdr_only, higher, vel, future]) is zdr_only
    assert selected([stale, higher, vel, future]) is None
    combined = sweep(1000, 0.48, [b"VEL", b"REF", b"ZDR", b"RHO"])
    assert selected([dp, combined]) is combined


def test_knqa_reference():
    local = os.environ.get("TORCAST_KNQA_REFERENCE")
    if local:
        raw = Path(local).read_bytes()
    else:
        req = urllib.request.Request(f"{rc.S3_BASE}/{REFERENCE_KEY}", headers={"User-Agent": rc.USER_AGENT})
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read()
    assert hashlib.sha256(raw).hexdigest() == REFERENCE_SHA256, "Reference radar volume changed"

    static = json.loads((THIS_DIR / "static_data.json").read_text())
    rad = next(r for r in static["radars"] if r["id"] == "KNQA")
    sweeps = rc.parse_msg31_sweeps_v7b(raw, max_elev=14.0)["sweeps"]
    low_vel = [s for s in sweeps if b"VEL" in s["moments"] and s["el_mean"] <= 2.2]
    vsw = max(low_vel, key=lambda s: s["ts_mid"])
    cut = float(vsw["ts_mid"])
    # Frozen Phase 7B/7E training rule.
    candidates = [
        s for s in sweeps
        if s["el_mean"] <= 0.85
        and (b"ZDR" in s["moments"] or b"RHO" in s["moments"])
        and 0.0 <= cut - s["ts_mid"] <= 360.0
    ]
    expected_dp = max(candidates, key=lambda s: s["ts_mid"])

    captured = []
    original = rc.process_single_cut_v7b

    def capture(*args, **kwargs):
        captured.append((args, kwargs))
        return original(*args, **kwargs)

    with patch.object(rc, "parse_msg31_sweeps_v7b", return_value={"sweeps": sweeps}), \
         patch.object(rc, "process_single_cut_v7b", side_effect=capture):
        rows, patches, _, cut_ts = rc.extract_live_volume("KNQA", rad["lat"], rad["lon"], raw, REFERENCE_KEY)

    assert len(captured) == 1
    args, kwargs = captured[0]
    assert args[4] is expected_dp, "Live extraction did not pair the training dual-pol sweep"
    assert len(rows) == len(patches) == 50

    for field, (expected_count, expected_median) in FEATURES.items():
        values = np.asarray([row[field] for row in rows], dtype=float)
        finite = values[np.isfinite(values)]
        assert len(finite) == expected_count, f"{field}: {len(finite)} finite values, expected {expected_count}"
        median = float(np.median(finite))
        assert np.isclose(median, expected_median, rtol=1e-5, atol=1e-5), f"{field}: median {median}"
        print(f"  {field}: {len(finite)}/{len(rows)} finite, first={values[0]:.6f}, median={median:.6f}")

    assert rows[0]["tds_score"] > 0.0
    for row, p in zip(rows, patches):
        assert row["dp_ts_utc_s"] == float(expected_dp["ts_mid"])
        assert 0.0 <= row["dp_age_s"] <= 360.0
        assert row["dp_ts_utc_s"] <= cut_ts
        assert p.shape == (9, 24, 24) and p.dtype == np.int8

    for channel in ("CC_low", "ZDR_low", "KDP_low"):
        ci = rc.PATCH_CHANNELS.index(channel)
        valid = sum(int(np.count_nonzero(p[ci] != -128)) for p in patches)
        assert valid > 0, f"{channel} is entirely missing"
        print(f"  {channel}: {valid}/{len(patches) * rc.PATCH_SZ ** 2} valid pixels")

    # Re-extract with the training sweep explicitly selected and require identical bytes.
    args = list(args)
    args[4] = expected_dp
    if import_pandas_available():
        import importlib.util
        train_path = THIS_DIR.parent / "phase7" / "scripts" / "extract_nexrad_v7b.py"
        spec = importlib.util.spec_from_file_location("torcast_training_extractor", train_path)
        train = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(train)
        extractor = train.process_single_cut_v7b
        source = "Phase 7B training extractor"
    else:
        extractor = original
        source = "explicit training-rule sweep selection"
    expected_rows, expected_patches = extractor(*args, **kwargs)
    assert len(expected_rows) == len(rows) and len(expected_patches) == len(patches)
    for actual, expected in zip(rows, expected_rows):
        assert actual.keys() == expected.keys()
        for key in actual:
            a, b = actual[key], expected[key]
            if isinstance(a, (float, int, np.number)) and isinstance(b, (float, int, np.number)):
                aa, bb = np.asarray(a), np.asarray(b)
                assert aa.dtype == bb.dtype and aa.tobytes() == bb.tobytes(), f"Mismatch in {key}: {a} != {b}"
            else:
                assert a == b, f"Mismatch in {key}: {a} != {b}"
    for actual, expected in zip(patches, expected_patches):
        assert actual.dtype == expected.dtype and actual.shape == expected.shape
        assert actual.tobytes() == expected.tobytes(), "Dual-pol patch mismatch"
    print(f"DUAL-POL PASS: KNQA reference rows and patches are bit-identical to {source}.")


def import_pandas_available():
    import importlib.util
    return importlib.util.find_spec("pandas") is not None


def main():
    test_selection_rules()
    test_knqa_reference()


if __name__ == "__main__":
    main()
