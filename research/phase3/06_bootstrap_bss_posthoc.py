"""Post-hoc 5-day block bootstrap of delta Brier Skill Score (isotonic) for Phase 3.
Uses only 2022-2023 validation predictions and labels; 2024-2025 untouched."""
import os
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, os.environ.get("TORCAST_WORKSPACE", ".") + "/phase3/scripts")
P3 = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase3"
import importlib.util
spec = importlib.util.spec_from_file_location("tr", P3/"scripts/03r_resume_phase3_ablation.py")
src = (P3/"scripts/03r_resume_phase3_ablation.py").read_text()
import re
m = re.search(r'^P1_DATA\s*=\s*(.+)$', src, re.M); print("P1_DATA line:", m.group(0))
P1_DATA = os.environ.get("TORCAST_WORKSPACE", ".") + "/phase1/data"
lab = np.load(Path(P1_DATA) / "labels_matrix_2015_2025.npz")
hours = pd.date_range("2015-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz="UTC")
years = hours.year.to_numpy(); valid_h = lab["valid_horizon"].astype(bool)
val_h_all = np.where((years >= 2022) & (years <= 2023) & valid_h)[0]
assert years[val_h_all].max() == 2023
z = np.load(P3/"cache/val_predictions_p3_2022_2023.npz")
assert np.array_equal(z["val_hours_utc"], val_h_all) or len(z["val_hours_utc"]) == len(val_h_all)
vp = None
for cand in [Path(P1_DATA)/"val_predictions_2022_2023.npz"]:
    if cand.exists(): vp = np.load(cand)
if vp is None:
    for cand in Path(os.environ.get("TORCAST_WORKSPACE", ".")).rglob("val_predictions_2022_2023.npz"):
        vp = np.load(cand); print("climo from", cand); break
out = {}
T = len(val_h_all); nb = (T + 119)//120; blk = np.arange(T)//120
rng = np.random.default_rng(42)
idx = rng.integers(0, nb, size=(500, nb))
for hz in ("y_1_6h", "y_1_2h"):
    y = lab[hz][val_h_all].astype(np.float64)
    bs_cl = float(np.mean((y - vp[f"{hz}_climo"]) ** 2))
    def sse(p):
        s = ((y - p.astype(np.float64))**2).sum(axis=1)
        return np.bincount(blk, weights=s, minlength=nb)
    n_b = np.bincount(blk, minlength=nb) * y.shape[1]
    out[hz] = {"brier_climo": bs_cl}
    for name, a, b in [("champ_vs_p2_clean", "champ_iso", "p2_iso"), ("champ_vs_p3_0_realtime", "champ_iso", "p30_iso"), ("p31_vs_p30", "p31_iso", "p30_iso")]:
        sa, sb = sse(z[f"{hz}_{a}"]), sse(z[f"{hz}_{b}"])
        pt = (sb.sum() - sa.sum())/n_b.sum()/bs_cl
        d = (sb[idx].sum(1) - sa[idx].sum(1))/n_b[idx].sum(1)/bs_cl
        lo, hi = np.percentile(d, [2.5, 97.5])
        p = 2*min((d <= 0).mean(), (d >= 0).mean())
        out[hz][name] = {"delta_bss": round(float(pt), 5), "delta_bss_ci95": [round(float(lo), 5), round(float(hi), 5)], "delta_bss_p_twosided": round(float(min(p, 1.0)), 3)}
        print(hz, name, out[hz][name], "BSS cand", round(1-sa.sum()/n_b.sum()/bs_cl,5), "ref", round(1-sb.sum()/n_b.sum()/bs_cl,5))
(P3/"metrics/phase3_bootstrap_bss_posthoc.json").write_text(json.dumps(out, indent=1))
