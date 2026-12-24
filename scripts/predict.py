#!/usr/bin/env python3
"""Offline inference CLI for TorCast frozen dual-champion models.

Examples:
    python scripts/predict.py --sample
    python scripts/predict.py --input path/to/features.parquet --output outputs/preds.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from torcast import load_models, predict_from_features  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run TorCast frozen tornado probability inference.")
    parser.add_argument("--sample", action="store_true", help="Run offline test on bundled 2-hour real-schema sample.")
    parser.add_argument("--input", type=Path, help="Input Parquet/CSV feature file (rows in blocks of 263 cells).")
    parser.add_argument("--stage1-input", type=Path, help="Optional pre-computed Stage 1 regional summary Parquet/CSV.")
    parser.add_argument("--output", type=Path, help="Optional output CSV path.")
    parser.add_argument("--models-dir", type=Path, default=REPO_ROOT / "models", help="Directory with frozen .joblib files.")
    parser.add_argument("--no-clip", action="store_true", help="Skip monotonicity clipping P(1-2h) <= P(1-6h).")
    parser.add_argument("--top-k", type=int, default=10, help="Number of highest-risk cells per hour to print.")
    args = parser.parse_args()

    if not args.sample and args.input is None:
        parser.error("Provide --sample or --input <features.parquet>.")

    if args.sample:
        in_path = REPO_ROOT / "examples" / "sample_features.parquet"
        s1_path = REPO_ROOT / "examples" / "sample_stage1_features.parquet"
        ref_path = REPO_ROOT / "examples" / "sample_expected_predictions.csv"
    else:
        in_path = args.input
        s1_path = args.stage1_input
        ref_path = None

    df = pd.read_parquet(in_path) if in_path.suffix == ".parquet" else pd.read_csv(in_path)
    s1_df = None
    if s1_path is not None and s1_path.exists():
        s1_df = pd.read_parquet(s1_path) if s1_path.suffix == ".parquet" else pd.read_csv(s1_path)

    print(f"Loading frozen TorCast models from {args.models_dir}...")
    models = load_models(args.models_dir, load_gate=True)
    print(f"  1-6 hr champion (P4_4): {len(models['y_1_6h']['feature_names'])} features")
    print(f"  1-2 hr champion (P4_0): {len(models['y_1_2h']['feature_names'])} features")

    preds = predict_from_features(df, stage1_df=s1_df, models=models, clip_monotonic=not args.no_clip)

    print(f"\nScored {len(preds)} cell-hours ({len(preds) // 263} hour(s) x 263 cells):")
    if "valid_time_utc" in preds.columns:
        for ts, g in preds.groupby("valid_time_utc", sort=False):
            scen = g["scenario"].iloc[0] if "scenario" in g.columns else ""
            label = f"{ts} ({scen})" if scen else str(ts)
            c12 = "p_1_2h_iso_clipped" if not args.no_clip else "p_1_2h_iso"
            print(f"\n--- {label} ---")
            print(f"  Stage 1 regional prob:  1-6h={g['stage1_p_1_6h'].iloc[0]:.4f}  1-2h={g['stage1_p_1_2h'].iloc[0]:.4f}")
            print(f"  Max cell probability:   1-6h ISO={g['p_1_6h_iso'].max():.5f} (Beta {g['p_1_6h_beta'].max():.5f}) | "
                  f"1-2h ISO={g[c12].max():.5f} (raw {g['p_1_2h_iso'].max():.5f})")
            top = g.sort_values("p_1_6h_iso", ascending=False).head(args.top_k)
            cols = [c for c in ("cell_id", "state", "lat", "lon", "p_1_6h_iso", c12, "rank_1_6h") if c in top.columns]
            print(top[cols].to_string(index=False))

    if ref_path is not None and ref_path.exists():
        ref = pd.read_csv(ref_path)
        diff_16_iso = float(np.max(np.abs(preds["p_1_6h_iso"].to_numpy() - ref["p_1_6h_iso_ref"].to_numpy())))
        diff_16_beta = float(np.max(np.abs(preds["p_1_6h_beta"].to_numpy() - ref["p_1_6h_beta_ref"].to_numpy())))
        diff_12_iso = float(np.max(np.abs(preds["p_1_2h_iso"].to_numpy() - ref["p_1_2h_iso_raw_ref"].to_numpy())))
        diff_12_beta = float(np.max(np.abs(preds["p_1_2h_beta"].to_numpy() - ref["p_1_2h_beta_raw_ref"].to_numpy())))
        print("\n=== Frozen Blind-Test Parity Verification ===")
        print(f"  max |diff| 1-6 hr ISO:  {diff_16_iso:.3e}")
        print(f"  max |diff| 1-6 hr Beta: {diff_16_beta:.3e}")
        print(f"  max |diff| 1-2 hr ISO:  {diff_12_iso:.3e}")
        print(f"  max |diff| 1-2 hr Beta: {diff_12_beta:.3e}")
        ok = max(diff_16_iso, diff_16_beta, diff_12_iso, diff_12_beta) < 1e-5
        print(f"  Parity status: {'PASS (exact match)' if ok else 'WARN (tolerance exceeded)'}")
        if not ok:
            return 1

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        preds.to_csv(args.output, index=False)
        print(f"\nWrote predictions to {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
