"""Step 1: Score full unmodified 2024-2025 test set with frozen Phase 1a models & apply frozen active-hour gate (thr=0.0012)."""
import os
import json, sys, time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.environ.get("TORCAST_WORKSPACE", ".") + "/phase1/scripts")
from feature_builder import SurfaceFeatureStore

P1_DATA = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1/data"
P1_MOD = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1/models"
OUT = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "final_test_2024_2025/cache"
OUT.mkdir(parents=True, exist_ok=True)
MET = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "final_test_2024_2025/metrics"
MET.mkdir(parents=True, exist_ok=True)

GATE_THR = 0.0012
CLIMO_FEATURES = ["doy_sin", "doy_cos", "hour_sin", "hour_cos", "center_lat", "center_lon"]
HORIZONS = ("y_1_2h", "y_2_6h", "y_1_6h")

def apply_platt(p, a, b):
    p = np.clip(p, 1e-7, 1.0 - 1e-7)
    logit = np.log(p / (1.0 - p))
    z = np.clip(a * logit + b, -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)

t0 = time.time()
lab = np.load(P1_DATA / "labels_matrix_2015_2025.npz")
hours = pd.date_range("2015-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz="UTC")
years = hours.year.to_numpy()
valid_h = lab["valid_horizon"].astype(bool)
test_h = np.where((years >= 2024) & (years <= 2025) & valid_h)[0]
assert len(test_h) == 17538, f"Expected 17538 test hours, got {len(test_h)}"
assert int(test_h[-1] - test_h[0] + 1) == len(test_h), "Test hours must be contiguous"

store = SurfaceFeatureStore(P1_DATA)
feat_names = store.feature_names
climo_idx = [feat_names.index(c) for c in CLIMO_FEATURES]
models = {h: joblib.load(P1_MOD / f"models_{h}.joblib") for h in HORIZONS}
for h in HORIZONS:
    assert models[h]["feature_names"] == feat_names, f"Feature mismatch in {h}"
    print(f"Loaded frozen Phase 1a {h}: platt={models[h]['platt']}")

# Check ASOS NaN coverage on 2024-2025 vs 2022-2023 (sanity check!)
sc = np.load(P1_DATA / "station_cube.npy", mmap_mode="r")
val_h = np.where((years >= 2022) & (years <= 2023) & valid_h)[0]
for nm, hs in [("2022-2023", val_h), ("2024-2025", test_h)]:
    off = 12  # CUBE_START = 2014-12-31 12Z
    sub = sc[hs + off]
    print(f"ASOS finite rate {nm}: {100.0 * np.isfinite(sub).mean():.2f}%")

n_h = len(test_h)
n_c = store.n_cells
preds = {h: {m: np.empty((n_h, n_c), dtype=np.float32) for m in ("climo", "lgb")} for h in HORIZONS}

h0, h1 = int(test_h[0]), int(test_h[-1]) + 1
chunk = 1500
for s in range(0, n_h, chunk):
    e = min(s + chunk, n_h)
    blk = store.build_block_for_hours(h0 + s, h0 + e)
    T_c = e - s
    Xf = blk.reshape(T_c * n_c, -1)
    for h in HORIZONS:
        preds[h]["climo"][s:e] = models[h]["climo"].predict_proba(Xf[:, climo_idx])[:, 1].reshape(T_c, n_c)
        raw = models[h]["lgb"].predict_proba(Xf)[:, 1]
        a, b = models[h]["platt"]
        preds[h]["lgb"][s:e] = apply_platt(raw, a, b).reshape(T_c, n_c)
    print(f"  Scored {s:>5d}..{e:>5d}/{n_h} ({time.time()-t0:.1f}s)", flush=True)

# Apply frozen active-hour gate
max_p16 = preds["y_1_6h"]["lgb"].max(axis=1)
act_local = np.where(max_p16 >= GATE_THR)[0]
act_global = test_h[act_local]

info = {
    "gate_thr": GATE_THR,
    "test_total_hours": int(n_h),
    "test_total_cells": int(n_h * n_c),
    "test_active_hours": int(len(act_local)),
    "test_active_pct": round(100.0 * len(act_local) / n_h, 3),
    "by_year": {},
}
for y in (2024, 2025):
    ym_all = years[test_h] == y
    ym_act = years[act_global] == y
    y16_all = int(lab["y_1_6h"][test_h[ym_all]].sum())
    y16_act = int(lab["y_1_6h"][act_global[ym_act]].sum())
    y12_all = int(lab["y_1_2h"][test_h[ym_all]].sum())
    y12_act = int(lab["y_1_2h"][act_global[ym_act]].sum())
    y26_all = int(lab["y_2_6h"][test_h[ym_all]].sum())
    y26_act = int(lab["y_2_6h"][act_global[ym_act]].sum())
    info["by_year"][str(y)] = {
        "total_hours": int(ym_all.sum()),
        "active_hours": int(ym_act.sum()),
        "y_1_6h_pos": y16_all, "y_1_6h_cap": y16_act, "y_1_6h_cap_pct": round(100.0 * y16_act / y16_all, 3),
        "y_1_2h_pos": y12_all, "y_1_2h_cap": y12_act, "y_1_2h_cap_pct": round(100.0 * y12_act / y12_all, 3),
        "y_2_6h_pos": y26_all, "y_2_6h_cap": y26_act, "y_2_6h_cap_pct": round(100.0 * y26_act / y26_all, 3),
    }

for h in HORIZONS:
    tot = int(lab[h][test_h].sum())
    cap = int(lab[h][act_global].sum())
    info[f"capture_{h}_cap"] = cap
    info[f"capture_{h}_tot"] = tot
    info[f"capture_{h}_pct"] = round(100.0 * cap / tot, 3)

np.savez_compressed(
    OUT / "test_phase1a_2024_2025.npz",
    test_hours_utc=hours[test_h].astype("datetime64[ns, UTC]").asi8,
    test_h_global=test_h.astype(np.int32),
    test_active_local=act_local.astype(np.int32),
    test_active_global=act_global.astype(np.int32),
    y_1_2h_climo=preds["y_1_2h"]["climo"], y_1_2h_lgb=preds["y_1_2h"]["lgb"],
    y_2_6h_climo=preds["y_2_6h"]["climo"], y_2_6h_lgb=preds["y_2_6h"]["lgb"],
    y_1_6h_climo=preds["y_1_6h"]["climo"], y_1_6h_lgb=preds["y_1_6h"]["lgb"],
)
(MET / "test_gate_manifest.json").write_text(json.dumps(info, indent=2))
print("\n=== 2024-2025 ACTIVE HOUR GATE RESULT ===")
print(json.dumps(info, indent=2))
print(f"Saved in {time.time()-t0:.1f}s")
