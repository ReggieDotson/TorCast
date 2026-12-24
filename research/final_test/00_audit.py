import os
import joblib, numpy as np, pandas as pd, json
from pathlib import Path

print("=== P4 MODELS DETAIL ===")
for name in [
    "P4_0_repro_P3_champion_y_1_6h.joblib",
    "P4_0_repro_P3_champion_y_1_2h.joblib",
    "P4_2_plus_GLM_y_1_6h.joblib",
    "P4_2_plus_GLM_y_1_2h.joblib",
    "P4_4_plus_ALL_raw_physics_y_1_6h.joblib",
    "P4_4_plus_ALL_raw_physics_y_1_2h.joblib",
]:
    o = joblib.load(os.environ.get("TORCAST_WORKSPACE", ".") + "/phase4/models/" + name)
    print(name, "kind=", o["kind"], "n_feat=", len(o["feature_names"]), "blend=", o["blend"])
    print("  single_stage keys:", list(o["single_stage"].keys()), "w_gbdt=", o["single_stage"]["w_gbdt"], "n_in=", o["single_stage"]["models_gbdt"][0].n_features_in_)
    print("  stage2 keys:", list(o["stage2"].keys()), "n_g=", len(o["stage2"]["models_gbdt"]), "n_e=", len(o["stage2"]["models_et"]), "n_in=", o["stage2"]["models_gbdt"][0].n_features_in_)
    print("  stage1 keys:", list(o["stage1"].keys()), "n_feat=", len(o["stage1"]["feature_names"]), "n_in=", o["stage1"]["models_gbdt"][0].n_features_in_)
    print("  cals keys:", list(o["cals"].keys()), "iso=", list(o["cals"]["isotonic"].keys()), "beta=", list(o["cals"]["beta_cal"].keys()))

print("\n=== P2 CLEAN BASELINE ===")
for hz in ["y_1_6h", "y_1_2h"]:
    o = joblib.load(fos.environ.get("TORCAST_WORKSPACE", ".") + "/phase3/models/p2_clean_baseline_{hz}.joblib")
    print(hz, list(o.keys()), "n_feat=", len(o["feature_names"]), "w_gbdt=", o["w_gbdt"], "cals=", list(o["cals"].keys()))

print("\n=== PHASE 1 MODELS (FOR ACTIVE HOUR GATE) ===")
for hz in ["y_1_6h", "y_1_2h", "y_2_6h"]:
    o = joblib.load(fos.environ.get("TORCAST_WORKSPACE", ".") + "/phase1/models/models_{hz}.joblib")
    print(hz, list(o.keys()) if isinstance(o, dict) else type(o))

print("\n=== LABELS & YEARS 2022-2025 ===")
lab = np.load(os.environ.get("TORCAST_WORKSPACE", ".") + "/phase1/data/labels_matrix_2015_2025.npz")
hours = pd.date_range("2015-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz="UTC")
years = hours.year.to_numpy()
vh = lab["valid_horizon"].astype(bool)
for yr in [2022, 2023, 2024, 2025]:
    m = (years == yr) & vh
    print(f"yr={yr}: hrs={m.sum()} cells={m.sum()*263} y12={int(lab['y_1_2h'][m].sum())} y26={int(lab['y_2_6h'][m].sum())} y16={int(lab['y_1_6h'][m].sum())}")
m2425 = (years >= 2024) & (years <= 2025) & vh
print(f"2024-2025 total: hrs={m2425.sum()} cells={m2425.sum()*263} y12={int(lab['y_1_2h'][m2425].sum())} y26={int(lab['y_2_6h'][m2425].sum())} y16={int(lab['y_1_6h'][m2425].sum())}")
m_all = (years >= 2024) & (years <= 2025)
print(f"2024-2025 incl invalid horizon: hrs={m_all.sum()} invalid={(m_all & ~vh).sum()}")

print("\n=== STATION CUBE ===")
sc = np.load(os.environ.get("TORCAST_WORKSPACE", ".") + "/phase1/data/station_cube.npy", mmap_mode="r")
print("station_cube shape:", sc.shape, "dtype:", sc.dtype, "hours_len:", len(hours))

print("\n=== EXISTING NPZ HOUR RANGES ===")
for rel in [
    "phase1b/cache/hrrr_features_7k.npz",
    "phase3/cache/hrrr_uh_earlier_run.npz",
    "phase3/cache/nws_warnings_7k.npz",
    "phase3/cache/stage2_adv_rel_7k.npz",
    "phase4/cache/srh05_hrrr_7k.npz",
    "phase4/cache/glm_features_7k.npz",
    "phase4/cache/mrms_rot_features_7k.npz",
    "phase2/cache/block_b_bayes.npz",
    "phase3/cache/block_b_fixed_delayed.npz",
    "phase3/cache/block_b_doy.npz",
]:
    z = np.load(os.environ.get("TORCAST_WORKSPACE", ".") + "/" + rel, allow_pickle=True)
    keys = list(z.keys())
    hk = [k for k in keys if "hour" in k.lower()][0] if any("hour" in k.lower() for k in keys) else None
    if hk:
        hh = z[hk]
        print(f"{rel}: keys={keys[:6]} {hk} len={len(hh)} min={hh.min()}({hours[int(hh.min())]}) max={hh.max()}({hours[int(hh.max())]})")
    else:
        print(f"{rel}: keys={keys}")
        for k in keys:
            arr = z[k]
            print(f"   {k}: shape={getattr(arr, 'shape', None)} dtype={getattr(arr, 'dtype', None)}")
