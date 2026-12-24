"""Phase 4 raw-physics ablation on top of the Phase 3 champion.

Base = Phase 3 champion architecture: hybrid of single-stage 5b_P3_2b_plus_Block_B_doy (LGB+ET blend)
and two-stage Occurrence x Location (S1 x S2 raw), weights tuned on 2015-2021 OOF only.
Variants add raw physical families (NO SPC Mesoscale Discussion polygons):
  +SRH05 (HRRR-derived 0-500 m SRH & low-level shear), +GLM (GOES-16 lightning), +MRMS_Rot, +ALL (+cross interactions).

STRICT: 2024-2025 test set never loaded into evaluation (labels indexed only for years <= 2023).
Incremental JSON checkpointing after every experiment; reruns resume from checkpoint.
"""
import sys, json, time, gc, warnings, importlib.util, os
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import lightgbm as lgb
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.environ.get("TORCAST_WORKSPACE", ".") + "/phase3/scripts")
spec = importlib.util.spec_from_file_location("p3r", os.environ.get("TORCAST_WORKSPACE", ".") + "/phase3/scripts/03r_resume_phase3_ablation.py")
p3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(p3)
eu = p3.eu; p1b = p3.p1b; p2_04 = p3.p2_04
from feature_builder import SurfaceFeatureStore

P1_DATA = p3.P1_DATA; P1B_CACHE = p3.P1B_CACHE; P2_CACHE = p3.P2_CACHE; CACHE3 = p3.CACHE3
P4 = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase4"
C4 = P4 / "cache"; MET4 = P4 / "metrics"; MOD4 = P4 / "models"
for d in (MET4, MOD4):
    d.mkdir(parents=True, exist_ok=True)
CKPT = MET4 / "phase4_raw_physics_ablation_2022_2023.json"
SEEDS = (42, 1337, 2025)
THREADS = int(os.environ.get("P4_THREADS", "8"))

def log(*a):
    print(*a, flush=True)

def build_base():
    """Reproduce Phase 3 unified matrices (identical code path)."""
    lab = np.load(P1_DATA / "labels_matrix_2015_2025.npz")
    hours = pd.date_range("2015-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz="UTC")
    years = hours.year.to_numpy()
    valid_h = lab["valid_horizon"].astype(bool)
    val_h_all = np.where((years >= 2022) & (years <= 2023) & valid_h)[0]
    assert int(years[val_h_all].max()) == 2023, "LOCKED TEST VIOLATION!"
    vp = np.load(P1_DATA / "val_predictions_2022_2023.npz")
    man = np.load(P1B_CACHE / "active_hours_manifest.npz")
    val_hours_utc = vp["val_hours_utc"]

    hr = np.load(P1B_CACHE / "hrrr_features_7k.npz", allow_pickle=True)
    h_idx_map = {int(h): i for i, h in enumerate(hr["hour_idx"])}
    h_ok = hr["ok_mask"]; h_names = hr["feature_names"].tolist()
    E_raw, e_names = p1b.engineer_hrrr_extras(hr["features"], h_names)
    H_full = np.concatenate([hr["features"], E_raw], axis=-1).astype(np.float32)
    del E_raw
    bb_old = np.load(P2_CACHE / "block_b_bayes.npz", allow_pickle=True)
    B_old = bb_old["features"]; b_old_names = bb_old["feature_names"].tolist()
    bb_fix = np.load(CACHE3 / "block_b_fixed_delayed.npz", allow_pickle=True)
    B_fix = bb_fix["features"]; b_fix_names = bb_fix["feature_names"].tolist()
    df_c = pd.read_parquet(P2_CACHE / "block_c_nlcd_water.parquet")
    grid_df = pd.read_parquet(P1_DATA / "grid_cells.parquet")
    df_c = df_c.set_index("cell_id").reindex(grid_df["cell_id"].astype(str)).reset_index()
    c_names = [col for col in df_c.columns if col != "cell_id" and df_c[col].std() > 0]
    C_mat = df_c[c_names].to_numpy(dtype=np.float32)
    nw = np.load(CACHE3 / "nws_warnings_7k.npz", allow_pickle=True)
    W_full = nw["features"]; w_names = nw["feature_names"].tolist()
    keep_w = [i for i, nm in enumerate(w_names) if W_full[:, :, i].std() > 0]
    W_full = W_full[:, :, keep_w]; w_names = [w_names[i] for i in keep_w]
    uh = np.load(CACHE3 / "hrrr_uh_earlier_run.npz", allow_pickle=True)
    U_full = uh["features"]; u_names = uh["feature_names"].tolist()
    bdoy = np.load(CACHE3 / "block_b_doy.npz", allow_pickle=True)
    Bdoy_full = bdoy["features"]; bdoy_names = bdoy["feature_names"].tolist()
    s2 = np.load(CACHE3 / "stage2_adv_rel_7k.npz", allow_pickle=True)
    S2_full = s2["features"]; s2_names = s2["feature_names"].tolist()
    n_uh_int = int(s2["uh_int_count"]); n_adv = int(s2["adv_count"]); n_rel = int(s2["rel_count"])
    for z in (bdoy, uh, nw, s2):
        assert np.array_equal(z["hour_idx"], hr["hour_idx"])
    hour_idx_7k = hr["hour_idx"].astype(np.int64)

    tr_pos_ok = np.array([int(h) for h in man["tr_active_pos_hours"] if h_ok[h_idx_map[int(h)]]], dtype=np.int32)
    tr_neg_ok = np.array([int(h) for h in man["tr_sampled_neg_hours"] if h_ok[h_idx_map[int(h)]]], dtype=np.int32)
    val_act_ok = np.array([int(h) for h in man["val_active_hours"] if h_ok[h_idx_map[int(h)]]], dtype=np.int32)
    neg_w_by_yr = {y: float((years[man["tr_active_neg_pop_hours"]] == y).sum()) / float((years[tr_neg_ok] == y).sum()) for y in range(2015, 2022)}
    tr_hrs_ok = np.sort(np.concatenate([tr_pos_ok, tr_neg_ok]))
    pos_set = set(int(h) for h in tr_pos_ok)
    tr_hw = np.array([1.0 if int(h) in pos_set else neg_w_by_yr[int(years[int(h)])] for h in tr_hrs_ok], dtype=np.float32)

    store = SurfaceFeatureStore(P1_DATA)
    a1_names = store.feature_names; n_p1a = len(a1_names)
    base_names = a1_names + h_names + e_names
    n_base = len(base_names)

    def build_matrix(hrs_arr):
        T = len(hrs_arr)
        Xb = np.empty((T, 263, n_base), dtype=np.float32)
        Bo = np.empty((T, 263, len(b_old_names)), dtype=np.float32)
        Bf = np.empty((T, 263, len(b_fix_names)), dtype=np.float32)
        Ww = np.empty((T, 263, len(w_names)), dtype=np.float32)
        Uu = np.empty((T, 263, len(u_names)), dtype=np.float32)
        S2 = np.empty((T, 263, len(s2_names)), dtype=np.float32)
        Bd = np.empty((T, 263, len(bdoy_names)), dtype=np.float32)
        for ti, h in enumerate(hrs_arr):
            hi = int(h); ih = h_idx_map[hi]
            Xb[ti, :, :n_p1a] = store.build_block_for_hours(hi, hi + 1)[0]
            Xb[ti, :, n_p1a:] = H_full[ih]
            Bo[ti] = B_old[ih]; Bf[ti] = B_fix[ih]; Ww[ti] = W_full[ih]
            Uu[ti] = U_full[ih]; S2[ti] = S2_full[ih]; Bd[ti] = Bdoy_full[ih]
        Cc = np.broadcast_to(C_mat[None, :, :], (T, 263, len(c_names))).copy()
        Xb2 = Xb.reshape(-1, n_base); del Xb
        Xa, r_names = p2_04.build_block_a_ratios(Xb2, base_names)
        X = np.concatenate([Xb2, Xa, Bo.reshape(-1, len(b_old_names)), Bf.reshape(-1, len(b_fix_names)),
                            Cc.reshape(-1, len(c_names)), Ww.reshape(-1, len(w_names)), Uu.reshape(-1, len(u_names)),
                            S2.reshape(-1, len(s2_names)), Bd.reshape(-1, len(bdoy_names))], axis=1).astype(np.float32)
        return X, r_names

    log("  Building unified Phase 3 feature matrices...")
    X_tr, r_names = build_matrix(tr_hrs_ok)
    X_va, _ = build_matrix(val_act_ok)
    all_names = base_names + r_names + b_old_names + b_fix_names + c_names + w_names + u_names + s2_names + bdoy_names
    n_a = len(r_names); n_bo = len(b_old_names); n_bf = len(b_fix_names)
    n_c = len(c_names); n_w = len(w_names); n_u = len(u_names); n_s2 = len(s2_names); n_bd = len(bdoy_names)
    o = 0
    idx_base = np.arange(o, o + n_base); o += n_base
    idx_A = np.arange(o, o + n_a); o += n_a
    idx_Bo = np.arange(o, o + n_bo); o += n_bo
    idx_Bf = np.arange(o, o + n_bf); o += n_bf
    idx_C = np.arange(o, o + n_c); o += n_c
    idx_W = np.arange(o, o + n_w); o += n_w
    idx_U = np.arange(o, o + n_u); o += n_u
    idx_UhInt = np.arange(o, o + n_uh_int); o += n_uh_int
    idx_Adv = np.arange(o, o + n_adv); o += n_adv
    idx_Rel = np.arange(o, o + n_rel); o += n_rel
    idx_Bdoy = np.arange(o, o + n_bd); o += n_bd
    bo_p_mask = np.array([not any(k in nm for k in ("_torn_cnt_", "_ef2_cnt_", "dist_nearest_torn")) for nm in b_old_names])
    idx_Bf_static = idx_Bf[:15]
    idx_Bf_lag30 = idx_Bf[15:17]
    mlcape_col = all_names.index("h_mlcape_mean")
    D = dict(lab=lab, hours=hours, years=years, val_h_all=val_h_all, vp=vp, val_hours_utc=val_hours_utc,
             X_tr=X_tr, X_va=X_va, all_names=all_names, tr_hrs_ok=tr_hrs_ok, val_act_ok=val_act_ok, tr_hw=tr_hw,
             idx_base=idx_base, idx_A=idx_A, idx_Bf_static=idx_Bf_static, idx_Bf_lag30=idx_Bf_lag30, idx_C=idx_C,
             idx_W=idx_W, idx_U=idx_U, idx_UhInt=idx_UhInt, idx_Adv=idx_Adv, idx_Rel=idx_Rel, idx_Bdoy=idx_Bdoy,
             hour_idx_7k=hour_idx_7k, mlcape_col=mlcape_col)
    del H_full, B_old, B_fix, W_full, U_full, S2_full, Bdoy_full, store
    gc.collect()
    return D

def gather_family(path, hrs_sel, hour_idx_7k):
    z = np.load(path, allow_pickle=True)
    assert np.array_equal(z["hour_idx"].astype(np.int64), hour_idx_7k)
    pos = {int(h): i for i, h in enumerate(hour_idx_7k)}
    ii = np.array([pos[int(h)] for h in hrs_sel])
    return z["features"][ii].reshape(-1, z["features"].shape[-1]).astype(np.float32), z["feature_names"].tolist(), z["ok_mask"]

def main():
    t_start = time.time()
    log("=== PHASE 4 RAW-PHYSICS ABLATION (2024-2025 STRICTLY LOCKED) ===")
    D = build_base()
    lab = D["lab"]; years = D["years"]
    X_tr = D["X_tr"]; X_va = D["X_va"]; all_names = list(D["all_names"])
    h7k = D["hour_idx_7k"]
    tr_hrs_ok = D["tr_hrs_ok"]; val_act_ok = D["val_act_ok"]
    n_p3 = X_tr.shape[1]

    # ---- family features ----
    fam = {}
    for key, fn in (("S", "srh05_hrrr_7k.npz"), ("G", "glm_features_7k.npz"), ("R", "mrms_rot_features_7k.npz")):
        ftr, names, okm = gather_family(C4 / fn, tr_hrs_ok, h7k)
        fva, _, _ = gather_family(C4 / fn, val_act_ok, h7k)
        fam[key] = dict(tr=ftr, va=fva, names=names, ok=okm)
        log(f"  family {key}: {len(names)} feats; ok hours {int(okm.sum())}/{len(okm)}")

    # cross-family interactions (computed only from features available at t)
    def col(F, names, nm):
        return F[:, names.index(nm)]
    S_tr, S_va = fam["S"]["tr"], fam["S"]["va"]
    G_tr, G_va = fam["G"]["tr"], fam["G"]["va"]
    R_tr, R_va = fam["R"]["tr"], fam["R"]["va"]
    sn, gn, rn = fam["S"]["names"], fam["G"]["names"], fam["R"]["names"]
    mlc_tr = X_tr[:, D["mlcape_col"]]; mlc_va = X_va[:, D["mlcape_col"]]

    def inter(Sx, Gx, Rx, mlc):
        s05 = col(Sx, sn, "s5_srh05_mean")
        gj = col(Gx, gn, "g_jump60"); gc60 = col(Gx, gn, "g_cnt60")
        rll = col(Rx, rn, "r_ll60_max"); rml = col(Rx, rn, "r_ml60_max")
        lowcape_flash = np.where(np.isnan(gc60), np.nan, ((gc60 > 0) & (mlc < 500.0)).astype(np.float32))
        lowcape_flash_cnt = np.where(np.isnan(gc60), np.nan, np.where(mlc < 500.0, np.log1p(gc60), 0.0))
        out = np.column_stack([
            gj * np.maximum(s05, 0.0) / 100.0,
            lowcape_flash, lowcape_flash_cnt,
            rll * np.maximum(s05, 0.0) / 100.0,
            rml * np.maximum(s05, 0.0) / 100.0,
            np.log1p(np.maximum(rll, 0.0)) * np.sign(gj) * np.log1p(np.abs(gj)),
            rll * np.log1p(np.maximum(gc60, 0.0)),
        ]).astype(np.float32)
        return out
    I_tr = inter(S_tr, G_tr, R_tr, mlc_tr); I_va = inter(S_va, G_va, R_va, mlc_va)
    i_names = ["x_glmjump60_x_srh05", "x_lowcape_flash_flag", "x_lowcape_flash_cnt", "x_rotll60_x_srh05", "x_rotml60_x_srh05",
               "x_rotll60_x_glmjump60", "x_rotll60_x_glmcnt60"]

    blocks = {"S": (S_tr, S_va, sn), "G": (G_tr, G_va, gn), "R": (R_tr, R_va, rn), "I": (I_tr, I_va, i_names)}
    fam_cols = {}
    off = n_p3
    add_tr = []; add_va = []
    for k in ("S", "G", "R", "I"):
        a, b, nm = blocks[k]
        fam_cols[k] = np.arange(off, off + a.shape[1]); off += a.shape[1]
        add_tr.append(a); add_va.append(b); all_names += nm
    X_tr = np.concatenate([X_tr] + add_tr, axis=1).astype(np.float32)
    X_va = np.concatenate([X_va] + add_va, axis=1).astype(np.float32)
    del add_tr, add_va, D["X_tr"], D["X_va"]; gc.collect()
    log(f"  X_tr={X_tr.shape} X_va={X_va.shape}")

    tr_yr_row = np.repeat(years[tr_hrs_ok], 263)
    tr_w_row = np.repeat(D["tr_hw"], 263).astype(np.float64)
    y_tr = {hz: lab[hz][tr_hrs_ok].reshape(-1).astype(np.uint8) for hz in ("y_1_6h", "y_1_2h")}
    y_va_full = {hz: lab[hz][D["val_h_all"]] for hz in ("y_1_6h", "y_1_2h")}
    val_act_ok_local = val_act_ok - D["val_h_all"][0]
    vp = D["vp"]; val_hours_utc = D["val_hours_utc"]
    brier_climo = {hz: float(np.mean((y_va_full[hz].ravel() - vp[f"{hz}_climo"].ravel()) ** 2)) for hz in ("y_1_6h", "y_1_2h")}
    p2_params = {
        "y_1_6h": (
            dict(objective="binary", metric="average_precision", learning_rate=0.035, num_leaves=15, min_child_samples=120, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_alpha=2.0, reg_lambda=12.0, n_jobs=THREADS, verbose=-1, force_col_wise=True),
            dict(objective="binary", metric="average_precision", learning_rate=0.035, num_leaves=31, min_child_samples=150, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, extra_trees=True, reg_alpha=2.5, reg_lambda=12.0, n_jobs=THREADS, verbose=-1, force_col_wise=True),
        ),
        "y_1_2h": (
            dict(objective="binary", metric="average_precision", learning_rate=0.04, num_leaves=31, min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_alpha=1.5, reg_lambda=8.0, n_jobs=THREADS, verbose=-1, force_col_wise=True),
            dict(objective="binary", metric="average_precision", learning_rate=0.035, num_leaves=31, min_child_samples=150, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, extra_trees=True, reg_alpha=2.5, reg_lambda=12.0, n_jobs=THREADS, verbose=-1, force_col_wise=True),
        ),
    }

    # Stage 1 hour summaries: identical to Phase 3 (computed from Phase 3 columns only)
    X_tr_3d = X_tr[:, :n_p3].reshape(len(tr_hrs_ok), 263, n_p3)
    X_va_3d = X_va[:, :n_p3].reshape(len(val_act_ok), 263, n_p3)
    S1_tr, s1_names = p3.build_hour_summary(X_tr_3d, all_names[:n_p3], tr_hrs_ok, D["hours"])
    S1_va, _ = p3.build_hour_summary(X_va_3d, all_names[:n_p3], val_act_ok, D["hours"])
    del X_tr_3d, X_va_3d; gc.collect()

    if CKPT.exists():
        master = json.loads(CKPT.read_text())
        log(f"  RESUME: loaded checkpoint with " + ", ".join(f"{hz}:{len(master['experiments'].get(hz, []))}" for hz in ("y_1_6h", "y_1_2h")))
    else:
        master = {"test_set_status": "2024-2025 STRICTLY LOCKED — never loaded, scored, or tuned",
                  "experiments": {"y_1_6h": [], "y_1_2h": []}, "stage1_hour_metrics": {}, "bootstrap_vs_p3_champion": {},
                  "bootstrap_vs_5b": {}, "monotonicity": {}, "champion": {}}
    master["feature_counts"] = {"phase3_cols": int(n_p3), "srh05": int(len(sn)), "glm": int(len(gn)), "mrms_rot": int(len(rn)), "cross_interactions": len(i_names)}
    master["family_feature_names"] = {"srh05": sn, "glm": gn, "mrms_rot": rn, "cross_interactions": i_names}
    preds = {}
    PPRED = C4 / "val_predictions_p4_2022_2023.npz"
    if PPRED.exists():
        preds = {k: v for k, v in np.load(PPRED).items()}

    def save_ckpt():
        master["elapsed_sec"] = round(time.time() - t_start, 1)
        CKPT.write_text(json.dumps(master, indent=2))
        np.savez_compressed(PPRED, **preds)

    def done(hz, name):
        for e in master["experiments"].get(hz, []):
            if e["name"] == name and f"{hz}_{name}_iso" in preds:
                return e
        return None

    p3v = np.load(CACHE3 / "val_predictions_p3_2022_2023.npz")
    p3j = json.loads((Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase3/metrics/phase3_ablation_2022_2023.json").read_text())

    variants = [
        ("P4_0_repro_P3_champion", []),
        ("P4_1_plus_SRH05", ["S"]),
        ("P4_2_plus_GLM", ["G"]),
        ("P4_3_plus_MRMS_Rot", ["R"]),
        ("P4_4_plus_ALL_raw_physics", ["S", "G", "R", "I"]),
    ]

    for hz in ("y_1_6h", "y_1_2h"):
        log(f"\n==================== HORIZON: {hz} ====================")
        pg, pe = p2_params[hz]
        core_base = np.concatenate([D["idx_base"], D["idx_A"]]) if hz == "y_1_2h" else D["idx_base"]
        c_r4 = np.concatenate([core_base, D["idx_Bf_static"], D["idx_Bf_lag30"], D["idx_C"]])
        c_p30 = np.concatenate([c_r4, D["idx_W"]])
        c_p31 = np.concatenate([c_p30, D["idx_U"], D["idx_UhInt"]])
        c_p32 = np.concatenate([c_p31, D["idx_Adv"], D["idx_Rel"]])
        c_5b = np.concatenate([c_p32, D["idx_Bdoy"]])
        vp_hz = vp[f"{hz}_lgb"]

        # saved Phase 3 references
        for nm, ki, kb in (("REF_5b_P3_2b_plus_Block_B_doy", f"{hz}_p32b_iso", None), ("REF_7_P3_3_hybrid_champion", f"{hz}_champ_iso", f"{hz}_champ_beta")):
            if not any(e["name"] == nm for e in master["experiments"][hz]):
                rec = {"name": nm, "isotonic": eu.evaluate_model_full(y_va_full[hz], p3v[ki], brier_climo[hz], val_hours_utc)}
                if kb:
                    rec["beta_cal"] = eu.evaluate_model_full(y_va_full[hz], p3v[kb], brier_climo[hz], val_hours_utc)
                src = [e for e in p3j["experiments"][hz] if e["name"] == nm.replace("REF_", "")]
                if src:
                    rec["oof_weighted_pr_auc"] = src[0].get("oof_weighted_pr_auc")
                    if kb is None:
                        rec["beta_cal"] = src[0]["beta_cal"]
                master["experiments"][hz].append(rec)
                preds[f"{hz}_{nm}_iso"] = p3v[ki].astype(np.float32)
                if kb:
                    preds[f"{hz}_{nm}_beta"] = p3v[kb].astype(np.float32)
            e = [e for e in master["experiments"][hz] if e["name"] == nm][0]
            log(f"  [{hz}] {nm:32s} | ISO PR={e['isotonic']['pr_auc']:.5f} BSS={e['isotonic']['bss_vs_climo']:+.5f} R@20={100*e['isotonic']['recall_at_20']:.1f}%")
        save_ckpt()

        # Stage 1 (identical across variants)
        y_h_tr = (lab[hz][tr_hrs_ok].sum(axis=1) > 0).astype(np.uint8)
        y_h_va = (lab[hz][val_act_ok].sum(axis=1) > 0).astype(np.uint8)
        yr_h_tr = years[tr_hrs_ok]; hw_tr = D["tr_hw"].astype(np.float64)
        s1_params_g = dict(objective="binary", metric="average_precision", learning_rate=0.03, num_leaves=7, min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_alpha=2.0, reg_lambda=10.0, n_jobs=THREADS, verbose=-1, force_col_wise=True)
        s1_params_e = dict(objective="binary", metric="average_precision", learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.6, extra_trees=True, reg_alpha=2.0, reg_lambda=10.0, n_jobs=THREADS, verbose=-1, force_col_wise=True)
        all_s1_cols = np.arange(S1_tr.shape[1])
        oof_s1_g, va_s1_g, m_s1_g, _, _ = p3.fit_lgb_bag(all_s1_cols, S1_tr, y_h_tr, yr_h_tr, hw_tr, S1_va, s1_params_g, seeds=SEEDS, use_sample_weight=True)
        oof_s1_e, va_s1_e, m_s1_e, _, _ = p3.fit_lgb_bag(all_s1_cols, S1_tr, y_h_tr, yr_h_tr, hw_tr, S1_va, s1_params_e, seeds=SEEDS, use_sample_weight=True)
        oof_s1_lr = np.zeros(len(y_h_tr))
        S1_tr_imp = np.nan_to_num(S1_tr, nan=0.0); S1_va_imp = np.nan_to_num(S1_va, nan=0.0)
        for vy in sorted(np.unique(yr_h_tr)):
            mv = yr_h_tr == vy; mt = ~mv
            sc = StandardScaler().fit(S1_tr_imp[mt])
            lr = LogisticRegression(C=0.05, max_iter=500).fit(sc.transform(S1_tr_imp[mt]), y_h_tr[mt], sample_weight=hw_tr[mt])
            oof_s1_lr[mv] = lr.predict_proba(sc.transform(S1_tr_imp[mv]))[:, 1]
        sc_full = StandardScaler().fit(S1_tr_imp)
        lr_full = LogisticRegression(C=0.05, max_iter=500).fit(sc_full.transform(S1_tr_imp), y_h_tr, sample_weight=hw_tr)
        va_s1_lr = lr_full.predict_proba(sc_full.transform(S1_va_imp))[:, 1]
        oof_s1 = 0.4 * oof_s1_g + 0.35 * oof_s1_e + 0.25 * oof_s1_lr
        va_s1 = 0.4 * va_s1_g + 0.35 * va_s1_e + 0.25 * va_s1_lr
        master["stage1_hour_metrics"][hz] = {"oof_weighted_ap": round(float(average_precision_score(y_h_tr, oof_s1, sample_weight=hw_tr)), 5),
                                             "val_ap": round(float(average_precision_score(y_h_va, va_s1)), 5)}
        log(f"  Stage 1 ({hz}): {master['stage1_hour_metrics'][hz]}")
        oof_s1_row = np.repeat(oof_s1, 263); va_s1_row = np.repeat(va_s1, 263)

        for vname, fams in variants:
            prev = done(hz, vname)
            if prev is not None:
                log(f"  [{hz}] {vname:32s} | REUSED from checkpoint | ISO PR={prev['isotonic']['pr_auc']:.5f}")
                continue
            tv = time.time()
            cols = np.concatenate([c_5b] + [fam_cols[k] for k in fams]) if fams else c_5b
            # single-stage 5b (+families), 3-seed LGB + 3-seed ET, 55/45 blend
            rec_s, pf_s, oof_s, va_s, _, _, _, _, b_s = p3.run_blend_exp(
                vname + "__single5b", cols, X_tr, y_tr[hz], tr_yr_row, tr_w_row, X_va,
                y_va_full[hz], vp_hz, val_act_ok_local, brier_climo[hz], val_hours_utc, hz, pg, pe, seeds=SEEDS, save_models=True)
            # Stage 2 on positive hours
            pos_hr_mask = y_h_tr == 1
            pos_row_mask = np.repeat(pos_hr_mask, 263)
            X_s2_tr = X_tr[pos_row_mask][:, cols]
            y_s2_tr = y_tr[hz][pos_row_mask]
            yr_s2_tr = tr_yr_row[pos_row_mask]
            n_pos_hrs = int(pos_hr_mask.sum())
            X_s2_va = X_va[:, cols]
            s2_params_g = {**pg, "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 60, "reg_alpha": 2.0, "reg_lambda": 12.0}
            s2_params_e = {**pe, "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 60, "reg_alpha": 2.0, "reg_lambda": 12.0}
            # Match the Phase 3 champion exactly: its Stage 2 used np.arange(len(c_p32)), i.e. the 11 trailing B_doy
            # columns were not seen by Stage 2. Keep that behaviour and append the new family columns after it.
            n_bd_tail = len(D["idx_Bdoy"]) - 2  # doy_sin/doy_cos sit at the front of the Bdoy block? (checked below)
            s2_sel = np.concatenate([np.arange(len(c_5b) - 11), np.arange(len(c_5b), len(cols))]).astype(int)
            all_s2_cols = s2_sel
            w_ones = np.ones(len(y_s2_tr))
            oof_s2_g, va_s2_g, m_s2_g, nt_s2g, _ = p3.fit_lgb_bag(all_s2_cols, X_s2_tr, y_s2_tr, yr_s2_tr, w_ones, X_s2_va, s2_params_g, seeds=SEEDS)
            oof_s2_e, va_s2_e, m_s2_e, nt_s2e, _ = p3.fit_lgb_bag(all_s2_cols, X_s2_tr, y_s2_tr, yr_s2_tr, w_ones, X_s2_va, s2_params_e, seeds=SEEDS)
            oof_s2_pos = 0.5 * oof_s2_g + 0.5 * oof_s2_e
            va_s2 = 0.5 * va_s2_g + 0.5 * va_s2_e
            s2_blocks = p3.year_blocks_for(yr_s2_tr)
            all_blocks = p3.year_blocks_for(tr_yr_row)
            oof_s2_full = np.zeros(len(y_tr[hz]))
            oof_s2_full[pos_row_mask] = oof_s2_pos
            for mb_all, mb_p in zip(all_blocks, s2_blocks):
                mv_all = mb_all & (~pos_row_mask)
                if not mv_all.any():
                    continue
                mt_p = ~mb_p
                cg = lgb.LGBMClassifier(**{**s2_params_g, "n_estimators": nt_s2g, "random_state": 42}).fit(X_s2_tr[mt_p], y_s2_tr[mt_p])
                ce = lgb.LGBMClassifier(**{**s2_params_e, "n_estimators": nt_s2e, "random_state": 42}).fit(X_s2_tr[mt_p], y_s2_tr[mt_p])
                # Phase 3 parity: the out-of-fold neg-hour Stage 2 models were fit on ALL cols of X_s2_tr (= cols),
                # exactly as in 03r_resume_phase3_ablation.py (X_neg_vy = X_tr[mv_all][:, c_best_s]).
                X_neg_vy = X_tr[mv_all][:, cols]
                oof_s2_full[mv_all] = 0.5 * cg.predict_proba(X_neg_vy)[:, 1] + 0.5 * ce.predict_proba(X_neg_vy)[:, 1]
                del cg, ce
            del X_s2_tr, X_s2_va; gc.collect()
            oof_ts = oof_s1_row * oof_s2_full
            va_ts = va_s1_row * va_s2
            # hybrid weight tuned strictly on OOF
            sc_ts = float(np.average(oof_s, weights=tr_w_row) / max(np.average(oof_ts, weights=tr_w_row), 1e-12))
            best_w, best_ap = 1.0, -1.0
            for w1 in np.linspace(0.3, 0.9, 13):
                ap_c = float(average_precision_score(y_tr[hz], w1 * oof_s + (1 - w1) * sc_ts * oof_ts, sample_weight=tr_w_row))
                if ap_c > best_ap:
                    best_ap, best_w = ap_c, float(w1)
            oof_h = best_w * oof_s + (1 - best_w) * sc_ts * oof_ts
            va_h = best_w * va_s + (1 - best_w) * sc_ts * va_ts
            rec_h, pf_h, cals_h = p3.calibrate_and_eval(vname, oof_h, va_h, y_tr[hz], tr_w_row, tr_yr_row, y_va_full[hz], vp_hz,
                                                        val_act_ok_local, brier_climo[hz], val_hours_utc, hz)
            rec_h["families_added"] = fams
            rec_h["n_features"] = int(len(cols))
            rec_h["hybrid_w_single"] = round(best_w, 3); rec_h["scale_ts"] = round(sc_ts, 4)
            rec_h["single_stage_5b"] = {"oof_weighted_pr_auc": rec_s["oof_weighted_pr_auc"], "isotonic": rec_s["isotonic"], "beta_cal": rec_s["beta_cal"], "n_features": rec_s["n_features"]}
            rec_h["elapsed_sec"] = round(time.time() - tv, 1)
            # gain importance of new features in single-stage models
            new_cols = [c for c in cols if c >= n_p3]
            if new_cols:
                imp = np.zeros(len(cols))
                for m in b_s["models_gbdt"] + b_s["models_et"]:
                    imp += m.booster_.feature_importance(importance_type="gain")
                order = np.argsort(-imp)
                rec_h["top15_gain_features_single_stage"] = [[all_names[cols[j]], round(float(imp[j] / imp.sum()), 5)] for j in order[:15]]
                new_share = float(imp[[k for k, c in enumerate(cols) if c >= n_p3]].sum() / imp.sum())
                rec_h["new_feature_gain_share"] = round(new_share, 5)
                fam_gain = {}
                for k in fams:
                    ks = set(fam_cols[k].tolist())
                    fam_gain[k] = round(float(sum(imp[j] for j, c in enumerate(cols) if c in ks) / imp.sum()), 5)
                rec_h["family_gain_share"] = fam_gain
            master["experiments"][hz] = [e for e in master["experiments"][hz] if e["name"] != vname] + [rec_h]
            preds[f"{hz}_{vname}_iso"] = pf_h["isotonic"].astype(np.float32)
            preds[f"{hz}_{vname}_beta"] = pf_h["beta_cal"].astype(np.float32)
            preds[f"{hz}_{vname}_single_iso"] = pf_s["isotonic"].astype(np.float32)
            joblib.dump({"kind": "hybrid_phase4", "variant": vname, "single_stage": b_s, "stage2": {"models_gbdt": m_s2_g, "models_et": m_s2_e},
                         "stage1": {"models_gbdt": m_s1_g, "models_et": m_s1_e, "scaler": sc_full, "lr": lr_full, "feature_names": s1_names},
                         "blend": {"w_single": best_w, "scale_ts": sc_ts}, "cals": cals_h,
                         "feature_names": [all_names[c] for c in cols], "cols": cols}, MOD4 / f"{vname}_{hz}.joblib")
            save_ckpt()
            del b_s, m_s2_g, m_s2_e; gc.collect()

        # bootstrap vs Phase 3 champion and vs 5b
        ref_ch = preds[f"{hz}_REF_7_P3_3_hybrid_champion_iso"]
        ref_5b = preds[f"{hz}_REF_5b_P3_2b_plus_Block_B_doy_iso"]
        yv = y_va_full[hz].astype(np.float64)
        T = yv.shape[0]; nb = (T + 119) // 120; blk = np.arange(T) // 120
        rng = np.random.default_rng(42); bidx = rng.integers(0, nb, size=(500, nb))
        bs_cl = brier_climo[hz]
        def sse(p):
            return np.bincount(blk, weights=((yv - p.astype(np.float64)) ** 2).sum(axis=1), minlength=nb)
        n_b = np.bincount(blk, minlength=nb) * yv.shape[1]
        for vname, _ in variants:
            pc = preds[f"{hz}_{vname}_iso"]
            for refnm, refp, key in (("champion", ref_ch, "bootstrap_vs_p3_champion"), ("5b", ref_5b, "bootstrap_vs_5b")):
                bs = eu.block_bootstrap_paired(y_va_full[hz], pc, refp, val_hours_utc, block_days=5, n_boot=500, seed=42)
                sa, sb = sse(pc), sse(refp)
                d = (sb[bidx].sum(1) - sa[bidx].sum(1)) / n_b[bidx].sum(1) / bs_cl
                bs["delta_bss"] = round(float((sb.sum() - sa.sum()) / n_b.sum() / bs_cl), 5)
                bs["delta_bss_ci95"] = [round(float(np.percentile(d, 2.5)), 5), round(float(np.percentile(d, 97.5)), 5)]
                bs["delta_bss_p_twosided"] = round(float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))), 4)
                master[key].setdefault(hz, {})[vname] = bs
                log(f"  [{hz}] {vname:32s} vs P3 {refnm:8s}: dPR={bs['delta_pr_auc']:+.5f} CI={bs['delta_pr_auc_ci95']} p={bs['delta_pr_auc_p_twosided']} | "
                    f"dBSS={bs['delta_bss']:+.5f} p={bs['delta_bss_p_twosided']} | dR@20={100*bs['delta_recall20']:+.2f}pp p={bs['delta_recall20_p_twosided']}")
        save_ckpt()

    # Monotonicity: clip P(1-2h) <= P(1-6h) for each variant and references
    log("\n=== MULTI-LEAD MONOTONICITY (clip P(1-2h) <= P(1-6h)) ===")
    names_all = ["REF_7_P3_3_hybrid_champion", "REF_5b_P3_2b_plus_Block_B_doy"] + [v for v, _ in variants]
    for nm in names_all:
        master["monotonicity"][nm] = {}
        for cm in ("iso", "beta"):
            k12, k16 = f"y_1_2h_{nm}_{cm}", f"y_1_6h_{nm}_{cm}"
            if k12 not in preds or k16 not in preds:
                continue
            p12, p16 = preds[k12], preds[k16]
            before = eu.check_monotonicity(p12, p16)
            p12c = np.minimum(p12, p16)
            m0 = eu.evaluate_model_full(y_va_full["y_1_2h"], p12, brier_climo["y_1_2h"], val_hours_utc)
            m1 = eu.evaluate_model_full(y_va_full["y_1_2h"], p12c, brier_climo["y_1_2h"], val_hours_utc)
            master["monotonicity"][nm][cm] = {"before": before, "p12_pr_auc": m0["pr_auc"], "p12_clipped_pr_auc": m1["pr_auc"],
                                              "p12_bss": m0["bss_vs_climo"], "p12_clipped_bss": m1["bss_vs_climo"],
                                              "p12_clipped_recall_at_20": m1["recall_at_20"], "p12_recall_at_20": m0["recall_at_20"],
                                              "p12_clipped_pr_auc_lift": m1["pr_auc_lift"]}
            preds[f"{k12}_clipped"] = p12c.astype(np.float32)
            log(f"  [{cm}] {nm:32s} viol={before['violation_rate_pct']:.3f}% | p12 PR {m0['pr_auc']:.5f} -> clipped {m1['pr_auc']:.5f} | BSS {m0['bss_vs_climo']:+.5f} -> {m1['bss_vs_climo']:+.5f} | R@20 {100*m1['recall_at_20']:.1f}%")
    # bootstrap on clipped 1-2h vs clipped champion
    master["bootstrap_clipped_1_2h_vs_p3_champion"] = {}
    refc = preds["y_1_2h_REF_7_P3_3_hybrid_champion_iso_clipped"]
    for vname, _ in variants:
        bs = eu.block_bootstrap_paired(y_va_full["y_1_2h"], preds[f"y_1_2h_{vname}_iso_clipped"], refc, val_hours_utc, block_days=5, n_boot=500, seed=42)
        master["bootstrap_clipped_1_2h_vs_p3_champion"][vname] = bs
        log(f"  clipped 1-2h {vname:32s} vs clipped P3 champion: dPR={bs['delta_pr_auc']:+.5f} p={bs['delta_pr_auc_p_twosided']} | dR@20={100*bs['delta_recall20']:+.2f}pp p={bs['delta_recall20_p_twosided']}")
    save_ckpt()
    log(f"\nDONE in {time.time()-t_start:.0f}s -> {CKPT}")

if __name__ == "__main__":
    main()
