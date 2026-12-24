"""Post-hoc: add 5-day block bootstrap delta BSS (clipped 1-2h vs clipped P3 champion), same method as 04.
Only 2022-2023 validation labels are indexed (years 2024-2025 never used).
Writes metrics/phase4_clipped_1_2h_bss_bootstrap.json (does not modify the training checkpoint JSON)."""
import os
import json
import numpy as np, pandas as pd
from pathlib import Path
P4 = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase4"
P1 = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1/data"
lab = np.load(P1 / "labels_matrix_2015_2025.npz")
hours = pd.date_range("2015-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz="UTC")
years = hours.year.to_numpy()
valid_h = lab["valid_horizon"].astype(bool)
val_h_all = np.where((years >= 2022) & (years <= 2023) & valid_h)[0]
assert int(years[val_h_all].max()) == 2023
yv_full = lab["y_1_2h"][val_h_all]
vp = np.load(P1 / "val_predictions_2022_2023.npz")
bs_cl = float(np.mean((yv_full.ravel() - vp["y_1_2h_climo"].ravel()) ** 2))
preds = np.load(P4 / "cache/val_predictions_p4_2022_2023.npz")
yv = yv_full.astype(np.float64)
print("label shape", yv.shape, "pred shape", preds["y_1_2h_REF_7_P3_3_hybrid_champion_iso_clipped"].shape, "climo brier", bs_cl)
T = yv.shape[0]; nb = (T + 119) // 120; blk = np.arange(T) // 120
rng = np.random.default_rng(42); bidx = rng.integers(0, nb, size=(500, nb))
def sse(p): return np.bincount(blk, weights=((yv - p.astype(np.float64)) ** 2).sum(axis=1), minlength=nb)
n_b = np.bincount(blk, minlength=nb) * yv.shape[1]
refc = preds["y_1_2h_REF_7_P3_3_hybrid_champion_iso_clipped"]; sb = sse(refc)
out = {}
for v in ["P4_0_repro_P3_champion", "P4_1_plus_SRH05", "P4_2_plus_GLM", "P4_3_plus_MRMS_Rot", "P4_4_plus_ALL_raw_physics"]:
    sa = sse(preds[f"y_1_2h_{v}_iso_clipped"])
    d = (sb[bidx].sum(1) - sa[bidx].sum(1)) / n_b[bidx].sum(1) / bs_cl
    out[v] = {"delta_bss": round(float((sb.sum() - sa.sum()) / n_b.sum() / bs_cl), 5),
              "delta_bss_ci95": [round(float(np.percentile(d, 2.5)), 5), round(float(np.percentile(d, 97.5)), 5)],
              "delta_bss_p_twosided": round(float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))), 4)}
    print(v, out[v])
# consistency check: reproduce raw 1-2h dBSS from the training JSON
m = json.loads((P4 / "metrics/phase4_raw_physics_ablation_2022_2023.json").read_text())
refr = preds["y_1_2h_REF_7_P3_3_hybrid_champion_iso"]; sbr = sse(refr)
for v in out:
    sa = sse(preds[f"y_1_2h_{v}_iso"])
    rep = round(float((sbr.sum() - sa.sum()) / n_b.sum() / bs_cl), 5)
    print("raw check", v, rep, "json", m["bootstrap_vs_p3_champion"]["y_1_2h"][v]["delta_bss"])
(P4 / "metrics/phase4_clipped_1_2h_bss_bootstrap.json").write_text(json.dumps({"note": "5-day block bootstrap (146 blocks, 500 resamples, seed 42), isotonic clipped 1-2h vs clipped P3 champion; 2024-2025 locked", "clipped_bss_bootstrap": out}, indent=2))
