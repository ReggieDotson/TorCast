import os
import sys, json, joblib
sys.path.insert(0, os.environ.get("TORCAST_WORKSPACE", ".") + "/phase1/scripts")
from feature_builder import SurfaceFeatureStore

from pathlib import Path; st = SurfaceFeatureStore(Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1/data")
m0_16 = joblib.load(os.environ.get("TORCAST_WORKSPACE", ".") + "/phase4/models/P4_0_repro_P3_champion_y_1_6h.joblib")
m0_12 = joblib.load(os.environ.get("TORCAST_WORKSPACE", ".") + "/phase4/models/P4_0_repro_P3_champion_y_1_2h.joblib")
m2_12 = joblib.load(os.environ.get("TORCAST_WORKSPACE", ".") + "/phase4/models/P4_2_plus_GLM_y_1_2h.joblib")
m4_12 = joblib.load(os.environ.get("TORCAST_WORKSPACE", ".") + "/phase4/models/P4_4_plus_ALL_raw_physics_y_1_2h.joblib")
f = m4_12["feature_names"]
p1a_set = set(st.feature_names)
# Separate P1a into spatiotemporal, terrain/geo, ASOS local/lags/tendencies, ASOS upstream
spatio = [n for n in st.feature_names if n.startswith(("doy_", "hour_", "center_"))]
terrain = [n for n in st.feature_names if n.startswith(("elev_", "slope_", "relief_", "dist_", "coast_", "water_", "river_", "lon_", "lat_", "topo_", "tpi_", "rough_", "aspect_", "tri_", "state_"))]
# Actually catch remaining non-station prefixes
asos_like = [n for n in st.feature_names if n not in spatio and n not in terrain]
groups = {
    "Spatiotemporal (P1a)": spatio,
    "Terrain & Distance to Water/Coast (P1a)": terrain,
    "ASOS Surface, Lags, Gradients & Upstream (P1a)": asos_like,
    "HRRR F00 & Engineered Extras (P1b)": [x for x in f if x.startswith("h_")],
    "Block A Physics Ratios & Interactions (P2, y_1_2h only)": [x for x in f if x.startswith("a_")],
    "Block C Static Terrain/NLCD Urban/Water (P2)": [x for x in f if x.startswith("c_")],
    "Block B Spatial/Temporal Empirical Bayes Priors (P2/P3)": [x for x in f if x.startswith("b_")],
    "Block B_doy Seasonal ±15d Gaussian & Diurnal Priors (P3)": [x for x in f if x.startswith("bdoy_")],
    "HRRR t-2h Earlier-Run UH, Reflectivity & Motion (P3)": [x for x in f if x.startswith(("uh25","uh02","uvv","refc_f0","refc_16","ustm","vstm","storm_spd","log1p_uh","refc_fcst"))],
    "Storm-Motion Advection & 11-State NWS Corridor (P3)": [x for x in f if x.startswith("adv_")],
    "Within-Hour Relative Diff/Z/Percentile (P3)": [x for x in f if x.startswith("rel_")],
    "HRRR wrfnat 0-500m SRH & Low-Level Shear/Veer (P4)": [x for x in f if x.startswith("s5_")],
    "GOES-16/19 GLM Lightning Flashes/Jumps/Upstream (P4)": [x for x in f if x.startswith("g_")],
    "MRMS Doppler Azimuthal Shear / Rotation Tracks (P4)": [x for x in f if x.startswith("r_")],
    "Cross-Physics Interactions (P4)": [x for x in f if x.startswith("x_")],
}
assigned = {x for v in groups.values() for x in v}
unassigned = [x for x in f if x not in assigned]
inv = {
    "totals": {"P4_0_y16": len(m0_16["feature_names"]), "P4_0_y12": len(m0_12["feature_names"]),
               "P4_2_y12": len(m2_12["feature_names"]), "P4_4_y12": len(m4_12["feature_names"]),
               "Stage1_hour_summary": len(m0_16["stage1"]["feature_names"])},
    "groups": {k: {"count": len(v), "features": v} for k, v in groups.items()},
    "unassigned": unassigned,
    "p1a_non_spatio_non_up": [n for n in asos_like if not n.startswith(("local_", "W120_", "W240_", "SW120_", "SW240_", "S120_", "S240_"))],
    "stage1_features": m0_16["stage1"]["feature_names"],
}
open(os.environ.get("TORCAST_WORKSPACE", ".") + "/final_test_2024_2025/metrics/feature_inventory.json", "w").write(json.dumps(inv, indent=2))
for k, v in groups.items():
    print(f"  {k:58s}: {len(v)}")
print("  Unassigned:", unassigned)
print("  Sum:", sum(len(v) for v in groups.values()))
print("  P1a other (sample 40):", inv["p1a_non_spatio_non_up"][:40])
