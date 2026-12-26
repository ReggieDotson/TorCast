"""TorCast v2 Phase 1 - Step 3b: Train, Ablate (M1-M4), Calibrate, NLCD Bias Audit, & Head-to-Head vs NWS.

Strictly internal (/workspace/tornado-research/torcast_v2/).
Strict temporal split: Train 2020-10..2022, Val/Cal 2023, Locked Blind Test 2024-2025.
Zero urban/population/lat/lon features in any model!
"""
import json, time, math
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import lightgbm as lgb
import rasterio
from pyproj import Transformer
from shapely.geometry import Polygon
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from sklearn.isotonic import IsotonicRegression
from scipy.stats import pearsonr, spearmanr

CACHE = Path("/workspace/tornado-research/torcast_v2/cache")
MODELS = Path("/workspace/tornado-research/torcast_v2/models")
MODELS.mkdir(parents=True, exist_ok=True)
t0 = time.time()

# --- 1. Feature groups (ZERO urban, ZERO lat/lon/cell_idx!) ---
FEAT_A_MRMS = [
    "ll30_max", "ll30_p95", "ll30_p90", "ll30_mean_core",
    "ll30_area_ge5", "ll30_area_ge7", "ll30_area_ge10", "ll30_int_ge5",
    "ll30_streak_len", "ll30_streak_wid", "ll30_aspect", "ll30_lead_peak",
    "ml30_max", "ml30_p90", "ml30_area_ge5", "ll_to_ml_ratio", "ll_minus_ml",
    "ll30_prev_max", "ll30_tend", "ml30_prev_max", "ml30_tend", "ll_to_ml_tend",
    "ll30_n_nbr30", "ll30_max25", "has_radar_track", "radar_track_spd_ms",
    "motion_spd_ms", "motion_dir_sin", "motion_dir_cos",
    "doy_sin", "doy_cos", "hr_sin", "hr_cos",
]
FEAT_B_GLM = [
    "glm_cnt15_20", "glm_prev15_20", "glm_jump15_20", "glm_jumpz15_20",
    "glm_cnt30_20", "glm_prev30_20", "glm_jump30_20", "glm_jumpz30_20",
    "glm_cnt30_40", "glm_prev30_40", "glm_jump30_40",
    "glm_en30_20", "glm_enmax30_20", "glm_enprev30_20", "glm_enjump30_20",
    "glm_area30_20", "glm_cnt15_dn", "glm_avail_30", "glm_avail_prev30",
]
FEAT_C_ENV = [
    "h_sbcape_mean", "h_mlcape_mean", "h_mucape_mean", "h_sbcin_mean", "h_mlcin_mean",
    "h_srh1_mean", "h_srh3_mean", "h_sh1_mean", "h_sh6_mean", "h_lftx_mean",
    "h_pwat_mean", "h_hpbl_mean", "h_lcl_mean", "h_refc_mean", "h_stp_mean",
    "h_mlcape_max", "h_srh1_max", "h_srh3_max", "h_sh1_max", "h_sh6_max",
    "h_lcl_min", "h_refc_max", "h_refc_p90", "h_refc_frac35", "h_refc_frac45",
    "h_refc_frac50", "h_stp_max", "h_ehi1_max", "h_cape_sh6_max",
    "h_W120_mlcape_mean", "h_W120_stp_max", "h_W120_srh1_max", "h_W120_lcl_min", "h_W120_refc_max",
    "h_SW120_mlcape_mean", "h_SW120_stp_max", "h_SW120_srh1_max", "h_SW120_lcl_min", "h_SW120_refc_max",
    "h_S120_mlcape_mean", "h_S120_stp_max", "h_S120_srh1_max", "h_S120_lcl_min", "h_S120_refc_max",
    "s5_srh05_mean", "s5_srh05_max", "s5_srh01_mean", "s5_srh03_mean",
    "s5_ratio_srh05_srh01", "s5_ratio_srh05_srh03", "s5_shr05_mean", "s5_shr01_mean",
    "s5_ratio_shr05_shr01", "s5_veer05_mean", "s5_ustm", "s5_vstm",
    "s5_up1h_srh05_mean", "s5_up1h_srh01_mean", "s5_srh05_3x3max", "s5_srh05_trend1h",
    "bunkers_spd_ms",
]
FEAT_D_TER = [
    "ter_elev_up", "ter_elev_here", "ter_elev_dn15", "ter_elev_dn30",
    "ter_delev_dn15", "ter_delev_dn30", "ter_delev_total",
    "ter_slope_mean_dn", "ter_slope_max_dn", "ter_relief_max_dn", "ter_tri_mean_dn",
    "ter_tpi10_here", "ter_tpi10_dn", "ter_tpi10_min_dn", "ter_tpi25_dn",
    "ter_grad_along_dn", "ter_grad_cross_dn", "ter_valid_frac_dn",
]

ABLATIONS = {
    "M1_MRMS": FEAT_A_MRMS,
    "M2_MRMS_GLM": FEAT_A_MRMS + FEAT_B_GLM,
    "M3_MRMS_GLM_ENV": FEAT_A_MRMS + FEAT_B_GLM + FEAT_C_ENV,
    "M4_FULL_TERRAIN": FEAT_A_MRMS + FEAT_B_GLM + FEAT_C_ENV + FEAT_D_TER,
}
# Hard guard against forbidden features
import re
BANNED = ("nlcd", "imp", "urban", "pop", "road", "cell_idx", "tor_", "y_tor")
for name, fl in ABLATIONS.items():
    for f in fl:
        assert not any(b in f.lower() for b in BANNED) and not re.search(r"(^|_)(s?lat|s?lon|anchor_lat|anchor_lon)($|_)", f.lower()), f"FORBIDDEN FEATURE {f} in {name}"

print("=== LOADING STORM OBJECTS ===", flush=True)
df = pd.read_parquet(CACHE / "storm_objects_2020_2025.parquet")
df["day"] = pd.to_datetime(df["ts_utc_s"], unit="s", utc=True).dt.strftime("%Y-%m-%d")
print(f"Total storm objects: {len(df):,}", flush=True)
for sp in ["train", "val", "test"]:
    s = df[df["split"] == sp]
    print(f"  {sp:5s}: n={len(s):,} | days={s['day'].nunique()} | y30={int(s['y_tor_30m'].sum())} ({s['y_tor_30m'].mean()*100:.3f}%) | "
          f"y60={int(s['y_tor_60m'].sum())} ({s['y_tor_60m'].mean()*100:.3f}%) | "
          f"radar_trk={s['has_radar_track'].mean()*100:.1f}% | glm_av30={s['glm_avail_30'].mean()*100:.1f}%", flush=True)

# Filter each horizon to objects whose cone intersects the domain (exact apples-to-apples!)
def make_cone_area(L, w0, w1):
    # trapezoid from -5 to L: (-5..0 width 2*w0) + (0..L avg width w0+w1)
    return 5.0 * (2.0 * w0) + L * (w0 + w1)

df["cone30_area_km2"] = make_cone_area(df["L_30"], 6.0, 9.0)
df["cone60_area_km2"] = make_cone_area(df["L_60"], 6.0, 12.0)

# Load domain & SPC 2024-2025 tornadoes for exact event-level POD/FAR/lead-time verification
dom_5070 = gpd.read_file("/workspace/tornado-research/phase1/data/grid_cells.geojson").to_crs("EPSG:5070").geometry.union_all()
spc = pd.read_parquet(CACHE / "spc_domain_2020_2025.parquet")
spc["ts_utc"] = pd.to_datetime(spc["ts_utc"], utc=True)
spc["ts_s"] = spc["ts_utc"].dt.as_unit("s").astype("int64")
spc_te = spc[spc["yr"].isin([2024, 2025])].copy().reset_index(drop=True)
spc_te_ts = spc_te["ts_s"].to_numpy()
spc_te_lat = spc_te["slat"].to_numpy()
spc_te_lon = spc_te["slon"].to_numpy()
spc_te_id = spc_te["tor_id"].to_numpy()
spc_te_mag = spc_te["mag"].fillna(-9).to_numpy()

# Load active MRMS frames to know how many tornadoes fall inside cached MRMS 30-min frames
frames_df = pd.read_parquet(CACHE / "frames_processed_2020_2025.parquet")
te_frame_ts = set((frames_df[frames_df["split"] == "test"]["ts_utc_ns"] // 10**9).to_numpy())
# Wait check units of ts_utc_ns in frames_df!
ft_sample = int(frames_df["ts_utc_ns"].iloc[0])
if ft_sample > 10**16:
    te_frame_ts = set((frames_df[frames_df["split"] == "test"]["ts_utc_ns"] // 10**9).to_numpy())
elif ft_sample > 10**13:
    te_frame_ts = set((frames_df[frames_df["split"] == "test"]["ts_utc_ns"] // 10**6).to_numpy())
else:
    te_frame_ts = set(frames_df[frames_df["split"] == "test"]["ts_utc_ns"].to_numpy())
tor_in_active = np.array([int((t // 1800) * 1800) in te_frame_ts for t in spc_te_ts])
print(f"2024-2025 test SPC domain tornadoes: {len(spc_te)} total, {int(tor_in_active.sum())} inside cached MRMS frames", flush=True)

# Exact cone check helper (returns list of (tor_id, lead_min, mag) hit by each row in sub)
def cone_hits_for_objects(sub_df, horizon_min, w0, w1):
    ts_arr = sub_df["ts_utc_s"].to_numpy()
    alat = sub_df["anchor_lat"].to_numpy()
    alon = sub_df["anchor_lon"].to_numpy()
    ux = sub_df["ux"].to_numpy()
    uy = sub_df["uy"].to_numpy()
    L_col = "L_30" if horizon_min == 30 else "L_60"
    L_arr = sub_df[L_col].to_numpy()
    max_dt = horizon_min * 60
    cos_a = np.cos(np.deg2rad(alat))

    obj_verified = np.zeros(len(sub_df), dtype=bool)
    tor_first_alert = {}  # tor_id -> max lead_min across verifying cones
    tor_hit_set = set()
    for i in range(len(sub_df)):
        t0_s = ts_arr[i]
        i0 = np.searchsorted(spc_te_ts, t0_s, side="left")
        i1 = np.searchsorted(spc_te_ts, t0_s + max_dt, side="right")
        if i1 <= i0:
            continue
        dy = (spc_te_lat[i0:i1] - alat[i]) * 111.132
        dx = (spc_te_lon[i0:i1] - alon[i]) * 111.320 * cos_a[i]
        s = dx * ux[i] + dy * uy[i]
        c = -dx * uy[i] + dy * ux[i]
        L = L_arr[i]
        ok_s = (s >= -5.0) & (s <= L)
        if not ok_s.any():
            continue
        w = w0 + (w1 - w0) * np.clip(s / L, 0.0, 1.0)
        hits = ok_s & (np.abs(c) <= w)
        if hits.any():
            obj_verified[i] = True
            for j in np.where(hits)[0]:
                tid = int(spc_te_id[i0 + j])
                lead = float((spc_te_ts[i0 + j] - t0_s) / 60.0)
                tor_hit_set.add(tid)
                if (tid not in tor_first_alert) or (lead > tor_first_alert[tid]):
                    tor_first_alert[tid] = lead
    return obj_verified, tor_hit_set, tor_first_alert

# Precompute test recall ceiling (before any ML filtering!)
te_df = df[df["split"] == "test"].copy().reset_index(drop=True)
te_c30 = te_df[te_df["cone30_in_domain"] == 1].reset_index(drop=True)
te_c60 = te_df[te_df["cone60_in_domain"] == 1].reset_index(drop=True)

print("\n=== CANDIDATE CONE RECALL CEILING ON 2024-2025 BLIND TEST (before ML) ===", flush=True)
ceiling = {}
for hmin, w0, w1, label, sub in [
    (30, 4.5, 7.0, "30m_ultra_tight_w4.5_7", te_c30),
    (30, 6.0, 9.0, "30m_tight_w6_9", te_c30),
    (30, 8.0, 12.0, "30m_std_w8_12", te_c30),
    (60, 6.0, 12.0, "60m_tight_w6_12", te_c60),
    (60, 8.0, 15.0, "60m_std_w8_15", te_c60),
]:
    ver, thit, _ = cone_hits_for_objects(sub, hmin, w0, w1)
    med_area = float(make_cone_area(sub["L_30" if hmin==30 else "L_60"], w0, w1).median())
    ceiling[label] = {
        "n_tor_hit": len(thit), "pct_all_384": len(thit)/len(spc_te),
        "pct_active_363": len(thit)/int(tor_in_active.sum()),
        "n_pos_cones": int(ver.sum()), "med_cone_area_km2": med_area,
    }
    print(f"  {label:24s}: {len(thit):3d}/{len(spc_te)} ({len(thit)/len(spc_te)*100:.1f}% all, {len(thit)/int(tor_in_active.sum())*100:.1f}% active) | pos_cones={int(ver.sum()):,} | med_area={med_area:.0f} km2", flush=True)

# --- 2. Train & evaluate ablations M1..M4 on both y_tor_30m and y_tor_60m ---
SEEDS = [42, 123, 2025]

def train_lgb_ens(X_tr, y_tr, X_va, y_va, X_te, feat_names, tag):
    p_va = np.zeros(len(X_va), dtype=np.float64)
    p_te = np.zeros(len(X_te), dtype=np.float64)
    gains = np.zeros(len(feat_names), dtype=np.float64)
    iters = []
    for sd in SEEDS:
        model = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=2000,
            learning_rate=0.03,
            num_leaves=31,
            max_depth=6,
            min_child_samples=40,
            min_child_weight=5.0,
            reg_lambda=10.0,
            reg_alpha=1.0,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.75,
            random_state=sd,
            n_jobs=8,
            verbose=-1,
        )
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_va, y_va)],
            eval_metric="average_precision",
            callbacks=[lgb.early_stopping(80, verbose=False)],
        )
        p_va += model.predict_proba(X_va)[:, 1] / len(SEEDS)
        p_te += model.predict_proba(X_te)[:, 1] / len(SEEDS)
        gains += model.booster_.feature_importance(importance_type="gain") / len(SEEDS)
        iters.append(int(model.best_iteration_))
        if tag.startswith("M4_"):
            model.booster_.save_model(str(MODELS / f"{tag}_seed{sd}.txt"))
    # Isotonic calibration strictly on 2023 val
    iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-6, y_max=0.999)
    iso.fit(p_va, y_va)
    p_te_cal = iso.predict(p_te)
    p_va_cal = iso.predict(p_va)
    return p_va, p_va_cal, p_te, p_te_cal, gains, iters

def day_block_bootstrap(y, p_a, p_b, days, n_boot=1000, seed=42):
    """Paired day-block bootstrap CI for Δ(B - A) in PR-AUC, ROC-AUC, and Brier."""
    rng = np.random.default_rng(seed)
    uniq_days, inv = np.unique(days, return_inverse=True)
    day_idx = [np.where(inv == i)[0] for i in range(len(uniq_days))]
    d_pr, d_roc, d_bs = [], [], []
    n_d = len(uniq_days)
    for _ in range(n_boot):
        pick = rng.integers(0, n_d, size=n_d)
        idx = np.concatenate([day_idx[k] for k in pick])
        yy = y[idx]
        if yy.sum() < 5:
            continue
        d_pr.append(average_precision_score(yy, p_b[idx]) - average_precision_score(yy, p_a[idx]))
        d_roc.append(roc_auc_score(yy, p_b[idx]) - roc_auc_score(yy, p_a[idx]))
        d_bs.append(brier_score_loss(yy, p_b[idx]) - brier_score_loss(yy, p_a[idx]))
    def summ(arr):
        a = np.array(arr)
        return {
            "mean": float(a.mean()),
            "ci95": [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))],
            "p_gt0": float((a > 0).mean()),
        }
    return {"d_pr_auc": summ(d_pr), "d_roc_auc": summ(d_roc), "d_brier": summ(d_bs), "n_boot_ok": len(d_pr)}

results = {"ceiling_2024_2025": ceiling, "horizons": {}}
preds_save = {}

for hmin, target_col, mask_col, w0, w1 in [
    (30, "y_tor_30m", "cone30_in_domain", 6.0, 9.0),
    (60, "y_tor_60m", "cone60_in_domain", 6.0, 12.0),
]:
    print(f"\n================ HORIZON 0-{hmin} MIN ({target_col}) ================", flush=True)
    sub = df[df[mask_col] == 1].copy().reset_index(drop=True)
    tr = sub[sub["split"] == "train"].reset_index(drop=True)
    va = sub[sub["split"] == "val"].reset_index(drop=True)
    te = sub[sub["split"] == "test"].reset_index(drop=True)
    y_tr = tr[target_col].to_numpy(dtype=np.int32)
    y_va = va[target_col].to_numpy(dtype=np.int32)
    y_te = te[target_col].to_numpy(dtype=np.int32)
    base_rate = float(y_te.mean())
    print(f"Rows: train={len(tr):,} (pos={y_tr.sum()}), val={len(va):,} (pos={y_va.sum()}), test={len(te):,} (pos={y_te.sum()}, base={base_rate*100:.3f}%)", flush=True)

    # Verify raw predictions dict for bootstrap
    te_raw = {}
    te_cal = {}
    abl_out = {}
    gains_m4 = None

    for mname, flist in ABLATIONS.items():
        X_tr = tr[flist].to_numpy(dtype=np.float32)
        X_va = va[flist].to_numpy(dtype=np.float32)
        X_te = te[flist].to_numpy(dtype=np.float32)
        p_va, p_va_cal, p_te, p_te_cal, gains, iters = train_lgb_ens(X_tr, y_tr, X_va, y_va, X_te, flist, f"{mname}_{hmin}m")
        te_raw[mname] = p_te
        te_cal[mname] = p_te_cal
        pr_raw = float(average_precision_score(y_te, p_te))
        roc_raw = float(roc_auc_score(y_te, p_te))
        pr_cal = float(average_precision_score(y_te, p_te_cal))
        bs_cal = float(brier_score_loss(y_te, p_te_cal))
        bs_clim = float(brier_score_loss(y_te, np.full_like(p_te_cal, y_tr.mean())))
        bss = 1.0 - bs_cal / max(bs_clim, 1e-12)
        # Best object-level CSI on val-chosen threshold? Report max test CSI & val-tuned CSI!
        best_csi_val, best_thr_val = -1.0, 0.05
        for thr in np.geomspace(0.002, 0.5, 60):
            pr_b = p_va_cal >= thr
            tp = int((pr_b & (y_va == 1)).sum())
            fp = int((pr_b & (y_va == 0)).sum())
            fn = int((~pr_b & (y_va == 1)).sum())
            csi = tp / max(tp + fp + fn, 1)
            if csi > best_csi_val:
                best_csi_val, best_thr_val = csi, float(thr)
        pr_t = p_te_cal >= best_thr_val
        tp = int((pr_t & (y_te == 1)).sum()); fp = int((pr_t & (y_te == 0)).sum()); fn = int((~pr_t & (y_te == 1)).sum())
        obj_pod = tp / max(tp + fn, 1)
        obj_far = fp / max(tp + fp, 1)
        obj_csi = tp / max(tp + fp + fn, 1)
        abl_out[mname] = {
            "n_feats": len(flist), "best_iters": iters,
            "val_pr_auc": float(average_precision_score(y_va, p_va)),
            "test_pr_auc_raw": pr_raw, "test_lift_raw": pr_raw / base_rate,
            "test_roc_auc": roc_raw,
            "test_pr_auc_iso": pr_cal, "test_brier_iso": bs_cal, "test_bss_iso": float(bss),
            "val_best_thr": best_thr_val, "test_obj_pod": obj_pod, "test_obj_far": obj_far, "test_obj_csi": obj_csi,
        }
        print(f"  {mname:18s} ({len(flist):3d}f): PR-AUC={pr_raw:.4f} ({pr_raw/base_rate:.1f}x) | ROC={roc_raw:.4f} | "
              f"BSS={bss:+.4f} | Obj@valThr POD={obj_pod*100:.1f}% FAR={obj_far*100:.1f}% CSI={obj_csi:.3f} | iters={iters}", flush=True)
        if mname == "M4_FULL_TERRAIN":
            gains_m4 = sorted(zip(flist, gains.tolist()), key=lambda x: x[1], reverse=True)

    # Paired day-block bootstraps (stepwise lift!)
    days_te = te["day"].to_numpy()
    boot = {
        "M2_minus_M1_GLM": day_block_bootstrap(y_te, te_raw["M1_MRMS"], te_raw["M2_MRMS_GLM"], days_te, n_boot=1000, seed=1),
        "M3_minus_M2_ENV": day_block_bootstrap(y_te, te_raw["M2_MRMS_GLM"], te_raw["M3_MRMS_GLM_ENV"], days_te, n_boot=1000, seed=2),
        "M4_minus_M3_TER": day_block_bootstrap(y_te, te_raw["M3_MRMS_GLM_ENV"], te_raw["M4_FULL_TERRAIN"], days_te, n_boot=1000, seed=3),
    }
    print("  Stepwise Day-Block Bootstrap (Δ PR-AUC, 95% CI, P>0):", flush=True)
    for k, b in boot.items():
        d = b["d_pr_auc"]
        print(f"    {k:18s}: {d['mean']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}] P(>0)={d['p_gt0']:.3f}", flush=True)

    # --- Head-to-Head vs Official NWS Tornado Warnings (sweep M4 threshold!) ---
    print(f"  Sweeping M4_FULL_TERRAIN thresholds for head-to-head vs NWS (0-{hmin} min)...", flush=True)
    p4 = te_cal["M4_FULL_TERRAIN"]
    p4_raw = te_raw["M4_FULL_TERRAIN"]
    cone_area_col = "cone30_area_km2" if hmin == 30 else "cone60_area_km2"
    cone_areas = te[cone_area_col].to_numpy()
    # Precompute cone hits ONCE for ALL test cones (super fast!)
    obj_ver, _, _ = cone_hits_for_objects(te, hmin, w0, w1)

    # Check domain-clipped area fraction estimate (fast: 0.9 if in_domain else 0.55 — exact clip for final operating points!)
    ts_te = te["ts_utc_s"].to_numpy()
    alat_te = te["anchor_lat"].to_numpy()
    alon_te = te["anchor_lon"].to_numpy()
    ux_te = te["ux"].to_numpy()
    uy_te = te["uy"].to_numpy()
    L_te = te["L_30" if hmin==30 else "L_60"].to_numpy()
    in_dom_te = te["in_domain"].to_numpy()

    def build_cone_poly_5070(i, w0_c=w0, w1_c=w1):
        lat = alat_te[i]; lon = alon_te[i]; ux = ux_te[i]; uy = uy_te[i]; L = L_te[i]
        px, py = -uy, ux; cos_l = math.cos(math.radians(lat))
        pts_sc = [(-5.0, -w0_c), (0.0, -w0_c), (L, -w1_c), (L, w1_c), (0.0, w0_c), (-5.0, w0_c)]
        ll = [(lon + (s*ux + c*px)/(111.320*cos_l), lat + (s*uy + c*py)/111.132) for s, c in pts_sc]
        return Polygon(ll)

    sweep = []
    # Sweep on raw probabilities (smooth rank ordering — isotonic has flat steps!)
    # Map quantiles + fine grid
    qs = [0.999, 0.998, 0.996, 0.994, 0.992, 0.99, 0.985, 0.98, 0.975, 0.97, 0.96, 0.95, 0.93, 0.90, 0.85, 0.80, 0.70, 0.50]
    thrs = sorted(set([float(np.quantile(p4_raw, q)) for q in qs]), reverse=True)
    # Valid duration per 30-min issued cone = 0.5 hr (even for 60-min horizon, next update replaces it in 30 min!)
    for thr in thrs:
        sel = np.where(p4_raw >= thr)[0]
        if len(sel) == 0: continue
        # Check unique tornadoes hit & first alert lead time
        tor_best_lead = {}
        max_dt = hmin * 60
        for i in sel:
            t0_s = ts_te[i]
            i0 = np.searchsorted(spc_te_ts, t0_s, side="left")
            i1 = np.searchsorted(spc_te_ts, t0_s + max_dt, side="right")
            if i1 <= i0: continue
            cos_a = math.cos(math.radians(alat_te[i]))
            dy = (spc_te_lat[i0:i1] - alat_te[i]) * 111.132
            dx = (spc_te_lon[i0:i1] - alon_te[i]) * 111.320 * cos_a
            s = dx * ux_te[i] + dy * uy_te[i]
            c = -dx * uy_te[i] + dy * ux_te[i]
            L = L_te[i]
            ok = (s >= -5.0) & (s <= L) & (np.abs(c) <= (w0 + (w1 - w0) * np.clip(s / L, 0.0, 1.0)))
            if ok.any():
                for j in np.where(ok)[0]:
                    tid = int(spc_te_id[i0 + j])
                    lead = float((spc_te_ts[i0 + j] - t0_s) / 60.0)
                    if (tid not in tor_best_lead) or (lead > tor_best_lead[tid]):
                        tor_best_lead[tid] = lead
        n_hit = len(tor_best_lead)
        n_cones = len(sel)
        n_ver = int(obj_ver[sel].sum())
        far_cone = 1.0 - n_ver / n_cones
        pod_all = n_hit / len(spc_te)
        pod_act = n_hit / int(tor_in_active.sum())
        csi_cone = 1.0 / (1.0/max(pod_act, 1e-9) + 1.0/max(1.0 - far_cone, 1e-9) - 1.0) if (pod_act > 0 and far_cone < 1) else 0.0
        # Approximate domain km2-hr (0.5 hr per issued cone * avg 0.85 domain overlap for edge cones; exact clipped computed below for key ops!)
        km2_hr = float(cone_areas[sel].sum() * 0.5)
        leads = list(tor_best_lead.values())
        sweep.append({
            "thr_raw": thr, "n_cones": n_cones, "n_ver_cones": n_ver,
            "n_tor_hit": n_hit, "pod_all_384": pod_all, "pod_active_363": pod_act,
            "far_cone": far_cone, "csi_cone": float(csi_cone),
            "km2_hr_unclipped": km2_hr,
            "lead_med_min": float(np.median(leads)) if leads else np.nan,
            "lead_mean_min": float(np.mean(leads)) if leads else np.nan,
            "med_cone_area_km2": float(np.median(cone_areas[sel])),
        })
        if len(sweep) <= 18:
            print(f"    thr={thr:.4f} | cones={n_cones:6d} | POD={pod_act*100:5.1f}% ({n_hit:3d}/363) | FAR={far_cone*100:5.1f}% | CSI={csi_cone:.3f} | "
                  f"Lead={np.median(leads) if leads else 0:4.1f}m | Area={km2_hr:10,.0f} km2-hr", flush=True)

    # Exact domain-clipped km2-hr & exact summary for best CSI and matched NWS area (~224k km2-hr)!
    def exact_clip_km2_hr(thr):
        sel = np.where(p4_raw >= thr)[0]
        if len(sel) > 8000:
            # Sample 2000 for speed if huge
            rng = np.random.default_rng(42)
            idx_s = rng.choice(sel, 2000, replace=False)
            g = gpd.GeoSeries([build_cone_poly_5070(i) for i in idx_s], crs="EPSG:4326").to_crs("EPSG:5070")
            avg_clipped = float(g.intersection(dom_5070).area.mean() / 1e6)
            return avg_clipped * len(sel) * 0.5
        g = gpd.GeoSeries([build_cone_poly_5070(i) for i in sel], crs="EPSG:4326").to_crs("EPSG:5070")
        return float(g.intersection(dom_5070).area.sum() / 1e6 * 0.5)

    best_csi_op = max(sweep, key=lambda r: r["csi_cone"])
    best_csi_op["km2_hr_dom_clipped"] = exact_clip_km2_hr(best_csi_op["thr_raw"])
    matched_area_op = min(sweep, key=lambda r: abs(r["km2_hr_unclipped"] - 224282.0))
    matched_area_op["km2_hr_dom_clipped"] = exact_clip_km2_hr(matched_area_op["thr_raw"])
    # Also find operating point closest to NWS POD 74.9% (if reachable!)
    matched_pod_op = min(sweep, key=lambda r: abs(r["pod_active_363"] - 0.749))
    matched_pod_op["km2_hr_dom_clipped"] = exact_clip_km2_hr(matched_pod_op["thr_raw"])

    # Terrain feature importance rank
    ter_gains = [(f, g) for f, g in gains_m4 if f in FEAT_D_TER]
    tot_gain = sum(g for _, g in gains_m4)
    ter_share = sum(g for _, g in ter_gains) / max(tot_gain, 1e-9)
    glm_share = sum(g for f, g in gains_m4 if f in FEAT_B_GLM) / max(tot_gain, 1e-9)
    mrms_share = sum(g for f, g in gains_m4 if f in FEAT_A_MRMS) / max(tot_gain, 1e-9)
    env_share = sum(g for f, g in gains_m4 if f in FEAT_C_ENV) / max(tot_gain, 1e-9)

    results["horizons"][f"{hmin}m"] = {
        "ablations": abl_out,
        "bootstrap": boot,
        "gain_shares": {"MRMS": mrms_share, "GLM": glm_share, "ENV": env_share, "TERRAIN": ter_share},
        "top20_features": gains_m4[:20],
        "top_terrain_features": ter_gains[:10],
        "sweep_vs_nws": sweep,
        "operating_points": {
            "max_csi": best_csi_op,
            "matched_nws_area": matched_area_op,
            "matched_nws_pod": matched_pod_op,
        },
        "n_test_objects": len(te),
        "n_test_pos": int(y_te.sum()),
        "test_base_rate": base_rate,
    }
    print(f"  Gain shares: MRMS={mrms_share*100:.1f}%, GLM={glm_share*100:.1f}%, ENV={env_share*100:.1f}%, TERRAIN={ter_share*100:.1f}%", flush=True)

    # Save test predictions for Step 4 plotting & NLCD bias audit
    keep_cols = ["ts_utc_s", "day", "year", "lat", "lon", "anchor_lat", "anchor_lon", "ux", "uy", "L_30", "L_60",
                 "in_domain", "cone30_area_km2", "cone60_area_km2", "y_tor_30m", "y_tor_60m",
                 "ll30_max", "ml30_max", "glm_jump15_20", "h_stp_max", "ter_delev_dn30"]
    ps = te[keep_cols].copy()
    ps["p_m1_raw"] = te_raw["M1_MRMS"]
    ps["p_m3_raw"] = te_raw["M3_MRMS_GLM_ENV"]
    ps["p_m4_raw"] = te_raw["M4_FULL_TERRAIN"]
    ps["p_m4_iso"] = te_cal["M4_FULL_TERRAIN"]
    ps.to_parquet(CACHE / f"test_preds_v2_{hmin}m.parquet", index=False)

# --- 3. STRICT POST-HOC NLCD URBAN REPORTING BIAS AUDIT ---
print("\n=== POST-HOC NLCD IMPERVIOUSNESS BIAS AUDIT (2024-2025 TEST) ===", flush=True)
nlcd_path = "/workspace/tornado-research/phase2/data/nlcd/nlcd_2021_imp.tif"
p30 = pd.read_parquet(CACHE / "test_preds_v2_30m.parquet")
p60 = pd.read_parquet(CACHE / "test_preds_v2_60m.parquet")
audit_out = {}
with rasterio.open(nlcd_path) as src:
    arr_n = src.read(1)
    tr_fn = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
    for tag, pdf, ycol in [("30m", p30, "y_tor_30m"), ("60m", p60, "y_tor_60m")]:
        xs, ys = tr_fn.transform(pdf["anchor_lon"].to_numpy(), pdf["anchor_lat"].to_numpy())
        rows_i, cols_i = rasterio.transform.rowcol(src.transform, xs, ys)
        rows_i = np.array(rows_i); cols_i = np.array(cols_i)
        # 10 km mean imperviousness (~42 px window at 240 m res -> half=20 -> sample fast 5x5 stride 4!)
        imp_vals = np.full(len(pdf), np.nan, dtype=np.float32)
        h, w = arr_n.shape
        ok = (rows_i >= 20) & (rows_i < h - 20) & (cols_i >= 20) & (cols_i < w - 20)
        for idx in np.where(ok)[0]:
            r0, c0 = rows_i[idx], cols_i[idx]
            patch = arr_n[r0-20:r0+21:4, c0-20:c0+21:4]
            m = patch <= 100
            if m.any():
                imp_vals[idx] = float(patch[m].mean())
        fin = np.isfinite(imp_vals)
        pr_p, pv_p = pearsonr(imp_vals[fin], pdf["p_m4_raw"].to_numpy()[fin])
        sr_p, _ = spearmanr(imp_vals[fin], pdf["p_m4_raw"].to_numpy()[fin])
        pr_y, _ = pearsonr(imp_vals[fin], pdf[ycol].to_numpy()[fin])
        resid = pdf[ycol].to_numpy()[fin] - pdf["p_m4_iso"].to_numpy()[fin]
        pr_res, _ = pearsonr(imp_vals[fin], resid)
        # Compare top-decile urban vs rural mean predicted prob & actual label rate
        q90 = np.nanpercentile(imp_vals[fin], 90)
        q50 = np.nanpercentile(imp_vals[fin], 50)
        hi_u = fin & (imp_vals >= q90)
        lo_u = fin & (imp_vals <= q50)
        audit_out[tag] = {
            "pearson_r_pred_vs_imp": float(pr_p),
            "spearman_r_pred_vs_imp": float(sr_p),
            "pearson_p_pred_vs_imp": float(pv_p),
            "pearson_r_label_vs_imp": float(pr_y),
            "pearson_r_resid_vs_imp": float(pr_res),
            "pred_mean_rural_p50": float(pdf["p_m4_iso"].to_numpy()[lo_u].mean()),
            "pred_mean_urban_p90": float(pdf["p_m4_iso"].to_numpy()[hi_u].mean()),
            "actual_rate_rural_p50": float(pdf[ycol].to_numpy()[lo_u].mean()),
            "actual_rate_urban_p90": float(pdf[ycol].to_numpy()[hi_u].mean()),
        }
        print(f"  {tag}: r(pred, imp) = {pr_p:+.4f} (Spearman {sr_p:+.4f}) | r(label, imp) = {pr_y:+.4f} | r(resid, imp) = {pr_res:+.4f}", flush=True)

results["nlcd_bias_audit"] = audit_out

# Load NWS benchmark & include side-by-side in results.json
with open(CACHE / "nws_benchmark_2024_2025.json") as f:
    results["nws_benchmark_2024_2025"] = json.load(f)

out_json = Path("/workspace/tornado-research/torcast_v2/results.json")
with open(out_json, "w") as f:
    json.dump(results, f, indent=2)
print(f"\n=== SAVED {out_json} IN {time.time()-t0:.1f}s ===", flush=True)
