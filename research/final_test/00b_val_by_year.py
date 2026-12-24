import os
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.environ.get("TORCAST_WORKSPACE", ".") + "/phase3/scripts")
import eval_utils as eu
lab = np.load(os.environ.get("TORCAST_WORKSPACE", ".") + "/phase1/data/labels_matrix_2015_2025.npz")
vp = np.load(os.environ.get("TORCAST_WORKSPACE", ".") + "/phase1/data/val_predictions_2022_2023.npz")
p4v = np.load(os.environ.get("TORCAST_WORKSPACE", ".") + "/phase4/cache/val_predictions_p4_2022_2023.npz")
hours = pd.date_range("2015-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz="UTC")
years = hours.year.to_numpy()
vh = lab["valid_horizon"].astype(bool)
val_h = np.where((years >= 2022) & (years <= 2023) & vh)[0]
vy = years[val_h]
val_ts = vp["val_hours_utc"]
out = {}
for yr in (2022, 2023):
    m = vy == yr
    out[str(yr)] = {"y_1_6h": {}, "y_1_2h_clipped": {}, "n_pos_16": int(lab["y_1_6h"][val_h[m]].sum()), "n_pos_12": int(lab["y_1_2h"][val_h[m]].sum())}
    bc16 = float(np.mean((lab["y_1_6h"][val_h[m]].ravel() - vp["y_1_6h_climo"][m].ravel())**2))
    bc12 = float(np.mean((lab["y_1_2h"][val_h[m]].ravel() - vp["y_1_2h_climo"][m].ravel())**2))
    for nm, k16, k12 in [
        ("P4_0_repro_P3_champion", "y_1_6h_P4_0_repro_P3_champion_iso", "y_1_2h_P4_0_repro_P3_champion_iso_clipped"),
        ("P4_2_plus_GLM", "y_1_6h_P4_2_plus_GLM_iso", "y_1_2h_P4_2_plus_GLM_iso_clipped"),
        ("P4_4_plus_ALL_raw_physics", "y_1_6h_P4_4_plus_ALL_raw_physics_iso", "y_1_2h_P4_4_plus_ALL_raw_physics_iso_clipped"),
    ]:
        out[str(yr)]["y_1_6h"][nm] = eu.evaluate_model_full(lab["y_1_6h"][val_h[m]], p4v[k16][m], bc16, val_ts[m])
        out[str(yr)]["y_1_2h_clipped"][nm] = eu.evaluate_model_full(lab["y_1_2h"][val_h[m]], p4v[k12][m], bc12, val_ts[m])
open(os.environ.get("TORCAST_WORKSPACE", ".") + "/final_test_2024_2025/metrics/val_2022_2023_by_year.json", "w").write(json.dumps(out, indent=2))
for yr in ("2022", "2023"):
    for nm in ("P4_0_repro_P3_champion", "P4_2_plus_GLM", "P4_4_plus_ALL_raw_physics"):
        a = out[yr]["y_1_6h"][nm]; b = out[yr]["y_1_2h_clipped"][nm]
        print(f"{yr} {nm:26s} | 1-6h PR={a['pr_auc']:.5f} ({a['pr_auc_lift']:.1f}x) BSS={a['bss_vs_climo']:+.5f} R20={100*a['recall_at_20']:.1f}% | 1-2h(clip) PR={b['pr_auc']:.5f} ({b['pr_auc_lift']:.1f}x) BSS={b['bss_vs_climo']:+.5f} R20={100*b['recall_at_20']:.1f}%")
