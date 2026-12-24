import os
import sys, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb

sys.path.insert(0, os.environ.get("TORCAST_WORKSPACE", ".") + "/phase1/scripts")
from feature_builder import SurfaceFeatureStore

P1_DATA = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1/data"
CACHE = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1b/cache"
CACHE.mkdir(parents=True, exist_ok=True)

GATE_THR = 0.0012
RNG_SEED = 42
N_SAMPLE_ACTIVE_NEG_HOURS = 2200  # non-tornado active-gate hours across 2015-2021

t0 = time.time()
lab = np.load(P1_DATA / "labels_matrix_2015_2025.npz")
hours = pd.date_range("2015-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz="UTC")
years = hours.year.to_numpy()
valid_h = lab["valid_horizon"].astype(bool)
y16_all = lab["y_1_6h"]
y12_all = lab["y_1_2h"]
y26_all = lab["y_2_6h"]

# Check why 2021 had few hw_only days
print("=== Check is_torn_day / is_hw_only_day by year (2015-2023) ===")
for y in range(2015, 2024):
    ym = years == y
    print(f"  {y}: hrs={int(ym.sum())}, torn_hrs={int((y16_all[ym].sum(axis=1)>0).sum()):3d}, pos_cells={int(y16_all[ym].sum()):4d}, is_torn_day_hrs={int(lab['is_torn_day'][ym].sum()):4d}, is_hw_only_hrs={int(lab['is_hw_only_day'][ym].sum()):4d}")

# 1. Validation active hours (2022-2023) from Phase 1a val_predictions_2022_2023.npz (ZERO leakage!)
vp = np.load(P1_DATA / "val_predictions_2022_2023.npz")
val_h_all = np.where((years >= 2022) & (years <= 2023) & valid_h)[0]
assert len(val_h_all) == vp["y_1_6h_lgb"].shape[0] == 17520
val_max_p16 = vp["y_1_6h_lgb"].max(axis=1)
val_active_local = np.where(val_max_p16 >= GATE_THR)[0]
val_active_global = val_h_all[val_active_local]

v_y16 = y16_all[val_h_all]
v_y12 = y12_all[val_h_all]
v_y26 = y26_all[val_h_all]
print(f"\n=== VAL GATE (2022-2023, max_p16 >= {GATE_THR}) ===")
print(f"  Active hours: {len(val_active_local)} / {len(val_h_all)} ({100*len(val_active_local)/len(val_h_all):.2f}%)")
print(f"  Captured y_1_6h: {int(v_y16[val_active_local].sum())} / {int(v_y16.sum())} ({100*v_y16[val_active_local].sum()/v_y16.sum():.2f}%)")
print(f"  Captured y_1_2h: {int(v_y12[val_active_local].sum())} / {int(v_y12.sum())} ({100*v_y12[val_active_local].sum()/v_y12.sum():.2f}%)")
print(f"  Captured y_2_6h: {int(v_y26[val_active_local].sum())} / {int(v_y26.sum())} ({100*v_y26[val_active_local].sum()/v_y26.sum():.2f}%)")
for y in [2022, 2023]:
    ym = years[val_active_global] == y
    print(f"    {y}: {int(ym.sum())} active val hours")

# 2. Train (2015-2021): fit year-blocked Phase 1a LightGBM for y_1_6h, score ALL 61,368 train hours OOF
print("\n=== Computing leak-free year-blocked Phase 1a OOF max_p16 across all 61,368 train hours (2015-2021) ===")
store = SurfaceFeatureStore(P1_DATA)
tr_samp = np.load(P1_DATA / "train_sample_2015_2021.npz")
s_h = tr_samp["hour_idx"]
s_c = tr_samp["cell_idx"]
s_y = tr_samp["y_1_6h"]
s_yr = years[s_h]

t1 = time.time()
X_s = store.build_for_pairs(s_h, s_c)
print(f"  Built Phase 1a train sample features {X_s.shape} in {time.time()-t1:.1f}s")

lgb_params = dict(
    objective="binary", metric="average_precision",
    n_estimators=220, learning_rate=0.04, num_leaves=31,
    min_child_samples=80, subsample=0.8, subsample_freq=1,
    colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=5.0,
    random_state=RNG_SEED, n_jobs=8, verbose=-1,
)

# Also compute Phase 1a OOF max_p16 for every hour in 2015-2021!
tr_h_all = np.where((years <= 2021) & valid_h)[0]
tr_max_p16 = np.zeros(len(tr_h_all), dtype=np.float32)

# Calibrate roughly with Phase 1a platt params just to match scale (monotonic so quantile/threshold check!)
p1_metrics = json.load(open(os.environ.get("TORCAST_WORKSPACE", ".") + "/phase1/models/metrics_2022_2023.json"))
pa = p1_metrics["oof_train"]["y_1_6h"]["platt_a"]
pb = p1_metrics["oof_train"]["y_1_6h"]["platt_b"]

def apply_platt(p, a, b):
    p = np.clip(p, 1e-7, 1.0 - 1e-7)
    logit = np.log(p / (1.0 - p))
    z = np.clip(a * logit + b, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))

for vy in range(2015, 2022):
    ty = time.time()
    m_tr = s_yr != vy
    clf = lgb.LGBMClassifier(**lgb_params)
    clf.fit(X_s[m_tr], s_y[m_tr])
    vy_hours = np.where((years == vy) & valid_h)[0]
    # Score in chunks of 500 hours
    chunk_sz = 500
    for i in range(0, len(vy_hours), chunk_sz):
        hs = vy_hours[i:i+chunk_sz]
        # Build all 263 cells for these hours using fast build_for_hours if available, else pairs
        X_ch = store.build_block_for_hours(int(hs[0]), int(hs[-1]) + 1).reshape(-1, X_s.shape[1])
        raw_p = clf.predict_proba(X_ch)[:, 1].reshape(len(hs), 263)
        cal_p = apply_platt(raw_p, pa, pb)
        tr_max_p16[hs] = cal_p.max(axis=1).astype(np.float32)
    t_y16 = y16_all[vy_hours]
    act = tr_max_p16[vy_hours] >= GATE_THR
    cap = t_y16[act].sum() / max(t_y16.sum(), 1)
    print(f"  Year {vy}: {int(act.sum()):4d}/{len(vy_hours)} active ({100*act.mean():4.1f}%), cap_y16={int(t_y16[act].sum()):3d}/{int(t_y16.sum()):3d} ({100*cap:5.1f}%), {time.time()-ty:.1f}s")

tr_active_mask = tr_max_p16 >= GATE_THR
tr_has_pos = (y16_all[tr_h_all].sum(axis=1) > 0)
tr_active_pos = tr_h_all[tr_active_mask & tr_has_pos]
tr_active_neg = tr_h_all[tr_active_mask & (~tr_has_pos)]
tr_missed_pos = tr_h_all[(~tr_active_mask) & tr_has_pos]

print(f"\n=== TRAIN OOF GATE SUMMARY (2015-2021, max_p16 >= {GATE_THR}) ===")
print(f"  Total active hours: {int(tr_active_mask.sum())} / {len(tr_h_all)} ({100*tr_active_mask.mean():.2f}%)")
print(f"  Active positive hours: {len(tr_active_pos)} (missed pos hours: {len(tr_missed_pos)})")
print(f"  Active negative hours (pop): {len(tr_active_neg)}")
print(f"  Captured train y_1_6h cells: {int(y16_all[tr_active_pos].sum())} / {int(y16_all[tr_h_all].sum())} ({100*y16_all[tr_active_pos].sum()/y16_all[tr_h_all].sum():.2f}%)")
print(f"  Captured train y_1_2h cells: {int(y12_all[tr_h_all][tr_active_mask].sum())} / {int(y12_all[tr_h_all].sum())} ({100*y12_all[tr_h_all][tr_active_mask].sum()/y12_all[tr_h_all].sum():.2f}%)")

# Sample N_SAMPLE_ACTIVE_NEG_HOURS uniformly from tr_active_neg (stratified by year for balanced CV)
rng = np.random.default_rng(RNG_SEED)
# Stratified proportional to year's share of active_neg hours
sampled_neg_parts = []
neg_hour_weights = {}
for y in range(2015, 2022):
    yn = tr_active_neg[years[tr_active_neg] == y]
    n_take = int(round(N_SAMPLE_ACTIVE_NEG_HOURS * len(yn) / len(tr_active_neg)))
    n_take = min(n_take, len(yn))
    pick = np.sort(rng.choice(yn, size=n_take, replace=False))
    sampled_neg_parts.append(pick)
    neg_hour_weights[int(y)] = float(len(yn)) / float(n_take)
    print(f"    {y}: active_neg_pop={len(yn):4d}, sampled={n_take:3d}, weight={neg_hour_weights[int(y)]:.3f}")

tr_sampled_neg = np.sort(np.concatenate(sampled_neg_parts))
# Pull ALL active positive hours + sampled active negative hours (plus missed pos hours excluded from gated train, or pull missed pos hours too so Phase 1b sees all? Keep missed pos excluded from gated train, wait—we can report both!)
tr_pull_hours = np.sort(np.unique(np.concatenate([tr_active_pos, tr_sampled_neg])))
all_pull_hours = np.sort(np.unique(np.concatenate([tr_pull_hours, val_active_global])))

# Safety assertion: NEVER touch 2024-2025!
assert int(hours[all_pull_hours].year.max()) <= 2023, "LOCKED TEST SET VIOLATION!"

print(f"\n=== FINAL HRRR PULL LIST ===")
print(f"  Train active pos hours: {len(tr_active_pos)}")
print(f"  Train sampled active neg hours: {len(tr_sampled_neg)}")
print(f"  Train unique pull hours: {len(tr_pull_hours)}")
print(f"  Val active pull hours: {len(val_active_global)}")
print(f"  TOTAL UNIQUE HRRR HOURS TO PULL: {len(all_pull_hours)}")
print(f"  Elapsed: {time.time()-t0:.1f}s")

np.savez_compressed(
    CACHE / "active_hours_manifest.npz",
    gate_thr=np.float32(GATE_THR),
    tr_max_p16=tr_max_p16,
    val_max_p16=val_max_p16,
    tr_active_pos_hours=tr_active_pos,
    tr_active_neg_pop_hours=tr_active_neg,
    tr_sampled_neg_hours=tr_sampled_neg,
    tr_pull_hours=tr_pull_hours,
    val_active_hours=val_active_global,
    all_pull_hours=all_pull_hours,
)
meta = {
    "gate_thr": GATE_THR,
    "train_total_hours": int(len(tr_h_all)),
    "train_active_hours_pop": int(tr_active_mask.sum()),
    "train_active_pos_hours": int(len(tr_active_pos)),
    "train_active_neg_hours_pop": int(len(tr_active_neg)),
    "train_sampled_neg_hours": int(len(tr_sampled_neg)),
    "train_missed_pos_hours": int(len(tr_missed_pos)),
    "train_pull_hours": int(len(tr_pull_hours)),
    "neg_hour_weights_by_year": neg_hour_weights,
    "val_total_hours": int(len(val_h_all)),
    "val_active_hours": int(len(val_active_global)),
    "val_capture_y16_pct": round(float(100*v_y16[val_active_local].sum()/v_y16.sum()), 3),
    "val_capture_y12_pct": round(float(100*v_y12[val_active_local].sum()/v_y12.sum()), 3),
    "val_capture_y26_pct": round(float(100*v_y26[val_active_local].sum()/v_y26.sum()), 3),
    "total_unique_hrrr_hours": int(len(all_pull_hours)),
}
(CACHE / "active_hours_manifest.json").write_text(json.dumps(meta, indent=2))
print("Saved manifest.")
