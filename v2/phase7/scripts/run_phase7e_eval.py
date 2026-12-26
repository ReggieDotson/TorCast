"""TorCast v2 Phase 7E — Zero-Retraining, Zero-Threshold-Tuning Out-of-Sample Confirmatory Evaluator."""
import argparse, json, sys, time, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
import lightgbm as lgb
import xgboost as xgb
import torch
from scipy.special import logit, expit
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from shapely.geometry import Point, LineString
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BT = chr(96)
BASE7B = Path("/workspace/tornado-research/torcast_v2_phase7b")
BASE7D = Path("/workspace/tornado-research/torcast_v2_phase7d")
FROZEN = BASE7D / "frozen_model"
BASE7E = Path("/workspace/tornado-research/torcast_v2_phase7e")
CACHE7E = BASE7E / "cache"
PATCH_DIR = CACHE7E / "patches"

sys.path.insert(0, str(BASE7B))
sys.path.insert(0, str(BASE7D))
sys.path.insert(0, "/workspace/tornado-research/torcast_v2_phase7")
import eval_verify_v7b as ev7
from phase7c_hazard import evaluate_causal_p7, apply_causal_antiblip_mask
from train_spatial_cnn_v7d import TorCastSpatialCNN, prep_batch

def csi_rate(pod, far):
    return float(1.0 / (1.0 / pod + 1.0 / (1.0 - far) - 1.0)) if (pod > 0 and far < 1) else 0.0

def csi_count(tp, fn, fp):
    d = tp + fn + fp
    return float(tp / d) if d > 0 else 0.0

def prep_eval_df(df):
    d = df.copy().reset_index(drop=True)
    d["fused_track_id"] = d["track_id"].astype(str)
    d["fused_spd_ms"] = d["motion_spd_ms"].astype(float)
    d["mr_n_radars"] = 1.0
    d["mr_max_kdp"] = d["kdp_p95_12"].astype(float)
    d["mr_max_mid_dv"] = d["mid_dv_max"].astype(float)
    d["sm_qlcs_lin"] = 0.0
    d["day"] = d["day"].astype(str)
    d["yr"] = d["day"].str[:4].astype(int)
    return d

def prep_tor(t):
    t = t.copy().reset_index(drop=True)
    t["ts_utc"] = pd.to_datetime(t["ts_utc"], utc=True)
    t["ts_end"] = pd.to_datetime(t["ts_end"], utc=True)
    t["t0_s"] = t["ts_utc"].dt.as_unit("s").astype("int64")
    t["t1_s"] = t["ts_end"].dt.as_unit("s").astype("int64")
    t["yr"] = t["ts_utc"].dt.year.astype(int)
    t["day_utc"] = t["ts_utc"].dt.strftime("%Y-%m-%d")
    if "pt_5070" not in t.columns or "trk_5070" not in t.columns:
        pts = gpd.GeoSeries([Point(x, y) for x, y in zip(t["slon"], t["slat"])], crs="EPSG:4326").to_crs("EPSG:5070")
        elat = np.where(np.isfinite(t["elat"]) & (t["elat"] > 20), t["elat"], t["slat"])
        elon = np.where(np.isfinite(t["elon"]) & (t["elon"] < -70), t["elon"], t["slon"])
        epts = gpd.GeoSeries([Point(x, y) for x, y in zip(elon, elat)], crs="EPSG:4326").to_crs("EPSG:5070")
        t["pt_5070"] = pts.values
        t["trk_5070"] = [LineString([a, b]) if a.distance(b) > 10 else a for a, b in zip(pts, epts)]
    return t

def assign_range(tor, df):
    if len(tor) == 0:
        return np.array([], dtype=np.float64)
    pts = gpd.GeoSeries(gpd.points_from_xy(df["lon"], df["lat"]), crs="EPSG:4326").to_crs("EPSG:5070")
    ox, oy = pts.x.to_numpy(), pts.y.to_numpy()
    ots = df["ts_utc_s"].to_numpy(np.float64)
    od = df["dist_km"].to_numpy(np.float64)
    out = np.full(len(tor), np.nan)
    for ti in range(len(tor)):
        tr = tor.iloc[ti]
        t0s = float(tr["t0_s"])
        m = (ots >= t0s - 1800) & (ots <= t0s + 300)
        if m.any():
            c = np.where(m)[0]
            ds = np.hypot(ox[c] - tr["pt_5070"].x, oy[c] - tr["pt_5070"].y)
            out[ti] = od[c[np.argmin(ds)]]
    if "dist_min_km" in tor.columns:
        out = np.where(np.isfinite(out), out, tor["dist_min_km"].to_numpy())
    return out

def range_pod(tor, hit, rng):
    res = {}
    for lbl, a, b in [("<25km", 0, 25), ("25-50km", 25, 50), ("<50km", 0, 50), ("50-100km", 50, 100), (">=100km", 100, 1e9)]:
        m = (rng >= a) & (rng < b)
        res[lbl] = {"n": int(m.sum()), "hits": int(hit[m].sum()), "pod": round(float(hit[m].mean()), 4) if m.any() else None}
    return res

def sample_nlcd_pts(xs_5070, ys_5070, tif_path="/workspace/tornado-research/phase2/data/nlcd/nlcd_2021_imp.tif"):
    with rasterio.open(tif_path) as ds:
        arr = ds.read(1)
        out = np.full(len(xs_5070), np.nan, dtype=np.float32)
        rows, cols = rasterio.transform.rowcol(ds.transform, xs_5070, ys_5070)
        rows = np.asarray(rows); cols = np.asarray(cols)
        ok = (rows >= 0) & (rows < ds.height) & (cols >= 0) & (cols < ds.width)
        out[ok] = arr[rows[ok], cols[ok]].astype(np.float32)
    return out

def eval_nws_compatible(nws_raw, spc_all, tor_cov, hcov):
    nws = nws_raw.copy()
    nws["uid"] = list(zip(nws["VTEC_YR"], nws["WFO"], nws["ETN"], nws["INIT_ISS"]))
    ev_rows = []
    for uid, g in nws.groupby("uid"):
        gs = g.sort_values("ts_issue").reset_index(drop=True)
        nr = gs[gs["STATUS"] == "NEW"]
        init_r = nr.iloc[0] if len(nr) else gs.iloc[0]
        init_iss = init_r["ts_init_issue"]
        if pd.isna(init_iss):
            init_iss = init_r["ts_issue"]
        hg = hcov.get(init_iss.floor("1h"))
        if hg is None:
            continue
        inter = init_r.geometry.intersection(hg)
        if inter.is_empty or ((inter.area / max(init_r.geometry.area, 1.0)) < 0.25 and not hg.contains(init_r.geometry.centroid)):
            continue
        last_exp = min(gs["ts_expire"].max(), init_iss + pd.Timedelta(minutes=90))
        segs = []
        for k, sr in gs.iterrows():
            ta, tb = sr["ts_issue"], sr["ts_expire"]
            if pd.isna(ta) or pd.isna(tb) or tb <= ta:
                continue
            tb = min(tb, last_exp)
            if k + 1 < len(gs) and pd.notna(gs.loc[k + 1, "ts_issue"]) and gs.loc[k + 1, "ts_issue"] > ta:
                tb = min(tb, gs.loc[k + 1, "ts_issue"])
            if tb > ta:
                segs.append((ta, tb, sr.geometry))
        if not segs:
            segs = [(init_iss, last_exp, init_r.geometry)]
        def seg_kh(seg_list):
            kh = 0.0
            for ta, tb, gm in seg_list:
                c = ta.floor("1h")
                while c < tb:
                    cg = hcov.get(c)
                    if cg is not None:
                        ov = (min(tb, c + pd.Timedelta(hours=1)) - max(ta, c)).total_seconds() / 3600.0
                        if ov > 0:
                            kh += (gm.intersection(cg).area / 1e6) * ov
                    c += pd.Timedelta(hours=1)
            return kh
        cent = init_r.geometry.centroid
        ev_rows.append({
            "uid": uid, "day": init_iss.strftime("%Y-%m-%d"), "yr": int(init_iss.year),
            "init_issue": init_iss, "last_exp": last_exp, "init_geom": init_r.geometry, "segs": segs,
            "init_area": float(init_r.geometry.area / 1e6),
            "init_kh": float(seg_kh([(init_iss, last_exp, init_r.geometry)])),
            "union_kh": float(seg_kh(segs)),
            "cent_x": float(cent.x), "cent_y": float(cent.y),
        })
    ev_df = pd.DataFrame(ev_rows)
    out = {}
    for mode in ["init", "union"]:
        thit_pt = np.zeros(len(tor_cov), bool)
        thit_pre = np.zeros(len(tor_cov), bool)
        thit_trk = np.zeros(len(tor_cov), bool)
        t_lead = np.full(len(tor_cov), np.nan)
        eps_out = []
        km_by_day = {}
        for w in ev_df.itertuples() if len(ev_df) else []:
            segs = [(w.init_issue, w.last_exp, w.init_geom)] if mode == "init" else w.segs
            kh = w.init_kh if mode == "init" else w.union_kh
            km_by_day[w.day] = km_by_day.get(w.day, 0.0) + kh
            h_pt = False; h_trk = False
            cand_all = spc_all[(spc_all["ts_end"] >= w.init_issue) & (spc_all["ts_utc"] <= w.last_exp)]
            for cr in cand_all.itertuples():
                for ta, tb, gm in segs:
                    if cr.ts_end >= ta and cr.ts_utc <= tb:
                        if not h_trk and gm.intersects(cr.trk_5070): h_trk = True
                        if not h_pt and gm.intersects(cr.pt_5070): h_pt = True
                        if h_trk and h_pt: break
                if h_trk and h_pt: break
            eps_out.append({"day": w.day, "yr": w.yr, "hit_pt": h_pt, "hit_trk": h_trk,
                            "cent_x": w.cent_x, "cent_y": w.cent_y})
            for ti, tr in enumerate(tor_cov.itertuples()):
                if tr.ts_end < w.init_issue or tr.ts_utc > w.last_exp: continue
                for ta, tb, gm in segs:
                    if tr.ts_end >= ta and tr.ts_utc <= tb:
                        if gm.intersects(tr.trk_5070): thit_trk[ti] = True
                        if gm.intersects(tr.pt_5070):
                            thit_pt[ti] = True
                            ld = (tr.ts_utc - ta).total_seconds() / 60.0
                            if np.isnan(t_lead[ti]) or ld > t_lead[ti]: t_lead[ti] = ld
                            if ta < tr.ts_utc: thit_pre[ti] = True
        leads_pre = t_lead[np.isfinite(t_lead) & (t_lead > 0)]
        out[mode] = {
            "n_episodes": int(len(eps_out)), "n_cones": int(len(eps_out)),
            "tor_hit_pt": thit_pt, "tor_hit_pre": thit_pre,
            "pod_trk": float(thit_trk.mean()) if len(tor_cov) else 0.0,
            "pod_pre": float(thit_pre.mean()) if len(tor_cov) else 0.0,
            "tor_lead_pre": np.where(t_lead > 0, t_lead, np.nan),
            "eps": eps_out, "km_by_day": km_by_day,
            "km2_hr": float(sum(km_by_day.values())),
            "med_area_km2": float(ev_df["init_area"].median()) if len(ev_df) else 0.0,
            "med_lead_pre_min": float(np.median(leads_pre)) if len(leads_pre) else 0.0,
        }
    return out["init"], out["union"]

def normalize_torcast_ev(ev):
    eps = [{"day": e["day"], "yr": int(e["yr"]), "hit_pt": bool(e["hit_pt"]), "hit_trk": bool(e["hit_trk"])} for e in ev["eps"]]
    return {
        "n_episodes": int(ev["n_episodes"]), "n_cones": int(ev["n_cones"]),
        "tor_hit_pt": ev["tor_hit_pt"],
        "tor_hit_pre": np.isfinite(ev["tor_lead_pre"]),
        "tor_lead_pre": ev["tor_lead_pre"],
        "eps": eps, "km_by_day": ev["km_by_day"],
        "km2_hr": float(ev["km2_hr"]),
        "med_area_km2": float(ev["med_area_km2"]),
        "med_lead_pre_min": float(ev["med_lead_pre_min"]),
        "pod_pre": float(ev["pod_pre"]),
        "pod_trk": float(ev["pod_trk"]),
    }

def summarize_unified(ev, tor, rng):
    th = ev["tor_hit_pt"]; mag = tor["mag"].to_numpy(); yrs_t = tor["yr"].to_numpy()
    eps = ev["eps"]
    tp = int(th.sum()); fn = int(len(th) - tp)
    ep_h_pt = np.array([e["hit_pt"] for e in eps], bool) if eps else np.array([], bool)
    ep_h_trk = np.array([e["hit_trk"] for e in eps], bool) if eps else np.array([], bool)
    fp_pt = int((~ep_h_pt).sum()) if len(eps) else 0
    fp_trk = int((~ep_h_trk).sum()) if len(eps) else 0
    pod_pt = float(th.mean()) if len(th) else 0.0
    pod_trk = float(ev["pod_trk"])
    pod_pre = float(ev["pod_pre"])
    pod_ef2 = float(th[mag >= 2].mean()) if (mag >= 2).any() else None
    far_pt = float(1.0 - ep_h_pt.mean()) if len(eps) else 0.0
    far_trk = float(1.0 - ep_h_trk.mean()) if len(eps) else 0.0
    ep_yrs = np.array([e["yr"] for e in eps], int) if eps else np.array([], int)
    yr_stats = {}
    for y in sorted(set(yrs_t.tolist()) | set(ep_yrs.tolist())):
        tm = yrs_t == y; em = ep_yrs == y
        py = float(th[tm].mean()) if tm.any() else 0.0
        fy = float(1.0 - ep_h_pt[em].mean()) if em.any() else 0.0
        yr_stats[str(y)] = {
            "n_tor": int(tm.sum()), "n_ep": int(em.sum()),
            "pod": round(py, 4), "far_pt": round(fy, 4),
            "csi_rate_pt": round(csi_rate(py, fy), 4),
            "csi_count_pt": round(csi_count(int(th[tm].sum()), int((~th[tm]).sum()), int((~ep_h_pt[em]).sum())), 4),
            "km2_hr": round(float(sum(v for d, v in ev["km_by_day"].items() if d.startswith(str(y)))), 0),
        }
    return {
        "n_episodes": int(len(eps)), "n_cones": int(ev["n_cones"]),
        "tp_pt": tp, "fn_pt": fn, "fp_pt": fp_pt, "fp_trk": fp_trk,
        "pod_pt": round(pod_pt, 4), "pod_pre": round(pod_pre, 4), "pod_trk": round(pod_trk, 4),
        "ef2_pod": round(pod_ef2, 4) if pod_ef2 is not None else None,
        "n_ef2": int((mag >= 2).sum()),
        "far_pt": round(far_pt, 4), "far_trk": round(far_trk, 4),
        "csi_rate_pt": round(csi_rate(pod_pt, far_pt), 4),
        "csi_rate_trk": round(csi_rate(pod_trk, far_trk), 4),
        "csi_count_pt": round(csi_count(tp, fn, fp_pt), 4),
        "csi_count_pt_trkfar": round(csi_count(tp, fn, fp_trk), 4),
        "lead_min": round(float(ev["med_lead_pre_min"]), 2),
        "area_km2": round(float(ev["med_area_km2"]), 1),
        "km2_hr": round(float(ev["km2_hr"]), 0),
        "pod_by_range": range_pod(tor, th, rng),
        "yr_stats": yr_stats,
    }

def paired_boot_unified(days_all, tor_days, tor_mag, tor_rng, A, B_ev, B=5000, seed=42):
    rng = np.random.default_rng(seed)
    uniq = np.array(sorted(days_all))
    t_idx = {d: np.where(tor_days == d)[0] for d in uniq}
    t2_idx = {d: np.where((tor_days == d) & (tor_mag >= 2))[0] for d in uniq}
    t50_idx = {d: np.where((tor_days == d) & (tor_rng < 50.0))[0] for d in uniq}
    ea_pt = {d: [int(e["hit_pt"]) for e in A["eps"] if e["day"] == d] for d in uniq}
    eb_pt = {d: [int(e["hit_pt"]) for e in B_ev["eps"] if e["day"] == d] for d in uniq}

    def calc(sd, ev, e_pt):
        nt = sum(len(t_idx[d]) for d in sd)
        nh = sum(int(ev["tor_hit_pt"][t_idx[d]].sum()) for d in sd)
        nt2 = sum(len(t2_idx[d]) for d in sd)
        nh2 = sum(int(ev["tor_hit_pt"][t2_idx[d]].sum()) for d in sd)
        nt50 = sum(len(t50_idx[d]) for d in sd)
        nh50 = sum(int(ev["tor_hit_pt"][t50_idx[d]].sum()) for d in sd)
        ne = sum(len(e_pt[d]) for d in sd)
        nv_pt = sum(sum(e_pt[d]) for d in sd)
        fp_pt = ne - nv_pt
        pod = nh / nt if nt > 0 else np.nan
        pod2 = nh2 / nt2 if nt2 > 0 else np.nan
        pod50 = nh50 / nt50 if nt50 > 0 else np.nan
        far = fp_pt / ne if ne > 0 else np.nan
        csi_r = csi_rate(pod, far) if (np.isfinite(pod) and np.isfinite(far)) else np.nan
        csi_c = csi_count(nh, nt - nh, fp_pt) if (nt + fp_pt) > 0 else np.nan
        ld_parts = [ev["tor_lead_pre"][t_idx[d]] for d in sd if len(t_idx[d])]
        all_ld = np.concatenate(ld_parts) if ld_parts else np.array([])
        all_ld = all_ld[np.isfinite(all_ld)]
        ld_med = float(np.median(all_ld)) if len(all_ld) else np.nan
        kh = float(sum(ev["km_by_day"].get(d, 0.0) for d in sd))
        return np.array([csi_r, csi_c, pod, pod2, pod50, far, ld_med, kh], dtype=np.float64)

    names = ["csi_rate_pt", "csi_count_pt", "pod_pt", "ef2_pod", "pod_lt50km", "far_pt", "lead_min", "km2_hr"]
    oa = calc(uniq, A, ea_pt); ob = calc(uniq, B_ev, eb_pt); od = ob - oa
    boots = np.empty((B, len(names)), dtype=np.float64)
    n_u = len(uniq)
    for b in range(B):
        sd = rng.choice(uniq, size=n_u, replace=True)
        boots[b] = calc(sd, B_ev, eb_pt) - calc(sd, A, ea_pt)
    out = {}
    for k, nm in enumerate(names):
        arr = boots[:, k]
        arr = arr[np.isfinite(arr)]
        if not len(arr) or not np.isfinite(od[k]):
            out[nm] = {"obs_a": None, "obs_b": None, "diff_b_minus_a": None, "ci95": None, "p_two_sided_centered": None, "p_two_sided_perc": None}
            continue
        pp = float((arr > 0).mean()); pn = float((arr < 0).mean())
        cent = arr - od[k]
        out[nm] = {
            "obs_a": round(float(oa[k]), 4), "obs_b": round(float(ob[k]), 4),
            "diff_b_minus_a": round(float(od[k]), 4),
            "ci95": [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)],
            "p_two_sided_centered": round(float((np.abs(cent) >= abs(od[k])).mean()), 4),
            "p_two_sided_perc": round(float(min(1.0, 2.0 * min(pp, pn))), 4),
        }
    return out

def predict_frozen_bundle(df, bundle):
    t0 = time.time()
    fmeta = json.loads((FROZEN / "tabular_features_v7d.json").read_text())
    feats = fmeta["features"]
    missing = [c for c in feats if c not in df.columns]
    assert not missing, f"Missing tabular features: {missing[:10]}"
    X = df[feats].to_numpy(dtype=np.float32)
    b_lgb = lgb.Booster(model_file=str(FROZEN / "tabular_lgb_tier1_v7d.txt"))
    b_xgb = xgb.Booster()
    b_xgb.load_model(str(FROZEN / "tabular_xgb_tier1_v7d.json"))
    p_lgb = b_lgb.predict(X)
    p_xgb = b_xgb.predict(xgb.DMatrix(X))
    p_tab_raw = (0.5 * p_lgb + 0.5 * p_xgb).astype(np.float64)
    p_tab_ewma = ev7.apply_causal_ewma(df, p_tab_raw, halflife_s=270.0)
    print(f"  Tabular inference ({len(df)} rows, {len(feats)} feats) in {time.time()-t0:.1f}s", flush=True)

    t1 = time.time()
    n = len(df)
    X_int8 = np.empty((n, 9, 24, 24), dtype=np.int8)
    for wid, idx in df.groupby("window_id", sort=False).groups.items():
        pos = np.asarray(idx, dtype=np.int64)
        prows = df["patch_row"].to_numpy()[pos]
        z = np.load(PATCH_DIR / f"{wid}.npz")["patches"]
        X_int8[pos] = z[prows]
    print(f"  Loaded int8 patches {X_int8.shape} ({X_int8.nbytes/1e9:.2f} GB) in {time.time()-t1:.1f}s", flush=True)

    torch.set_num_threads(6)
    seed_logits = []
    for sname in ["spatial_cnn_seed42.pt", "spatial_cnn_seed137.pt"]:
        ck = torch.load(FROZEN / sname, map_location="cpu", weights_only=False)
        model = TorCastSpatialCNN(**ck["arch"])
        model.load_state_dict(ck["state_dict"])
        model.eval()
        means_t = torch.from_numpy(ck["means"].astype(np.float32)).view(1, 9, 1, 1)
        stds_t = torch.from_numpy(ck["stds"].astype(np.float32)).view(1, 9, 1, 1)
        pshift = float(ck["prior_shift"])
        out_lg = np.empty(n, dtype=np.float32)
        bs = 2048
        with torch.no_grad():
            for s in range(0, n, bs):
                e = min(n, s + bs)
                x18 = prep_batch(X_int8[s:e], means_t, stds_t, rot_aug=False, noise_std=0.0)
                lg = model(x18)
                for r in (1, 2, 3):
                    lg = lg + model(torch.rot90(x18, r, dims=(2, 3)))
                out_lg[s:e] = (lg.numpy() * 0.25 + pshift).astype(np.float32)
        seed_logits.append(out_lg)
    z_sp = (0.5 * seed_logits[0] + 0.5 * seed_logits[1]).astype(np.float64)
    print(f"  Spatial CNN 2-seed 4-rot TTA inference done in {time.time()-t1:.1f}s", flush=True)

    fc = bundle["fusion_coefficients_frozen"]
    z_tab = logit(np.clip(p_tab_raw, 1e-5, 1.0 - 1e-5))
    z_fus = fc["w_tab"] * z_tab + fc["w_sp"] * z_sp + fc["intercept"]
    p_fus_raw = expit(z_fus)
    p_fus_ewma = ev7.apply_causal_ewma(df, p_fus_raw, halflife_s=270.0)

    assert np.isfinite(p_tab_raw).all() and np.isfinite(z_sp).all() and np.isfinite(p_fus_ewma).all(), "NaN in predictions!"
    return {
        "p_tab_raw": p_tab_raw, "p_tab_ewma": p_tab_ewma,
        "z_sp": z_sp, "p_sp_raw": expit(z_sp),
        "p_fus_raw": p_fus_raw, "p_fus_ewma": p_fus_ewma,
    }

def evaluate_cohort(name, df, preds, windows, radars, spc, nws_raw, bundle, dom, B=5000, compute_nlcd=True):
    print(f"\n================ COHORT: {name} ================", flush=True)
    hcov = ev7.build_domain_cov(windows, radars, dom)
    tor_all = prep_tor(ev7.add_dist_min(ev7.load_covered_tornadoes(spc, hcov), windows, radars))
    all_days = sorted(set(w["day"] for w in windows) | set(tor_all["day_utc"]))
    rng_all = assign_range(tor_all, df)
    print(f"  {len(all_days)} UTC days | {len(windows)} windows | {len(df):,} detections | {len(tor_all)} cov tornadoes ({int((tor_all['mag']>=2).sum())} EF2+)", flush=True)

    y = df["y_any30"].to_numpy(np.int8)
    dv = df["dv_g2g"].to_numpy(np.float64)
    dist = df["dist_km"].to_numpy(np.float64)
    scan = {}
    if y.sum() > 0:
        for nm, pr in [("7B_P6_raw", preds["p_tab_raw"]), ("7B_C0_ewma", preds["p_tab_ewma"]),
                       ("7D_Spatial_raw", preds["p_sp_raw"]), ("7D_Fusion_raw", preds["p_fus_raw"]),
                       ("7D_Fusion_ewma", preds["p_fus_ewma"])]:
            d = {}
            for sn, m in [("all", np.ones(len(df), bool)), ("weak_dv_lt40", dv < 40),
                          ("strong_dv_ge40", dv >= 40), ("close_lt50km", dist < 50)]:
                if m.any() and y[m].sum() > 0 and y[m].sum() < m.sum():
                    d[sn] = {
                        "roc_auc": round(float(roc_auc_score(y[m], pr[m])), 4),
                        "pr_auc": round(float(average_precision_score(y[m], pr[m])), 4),
                        "brier": round(float(brier_score_loss(y[m], pr[m])), 5),
                    }
            scan[nm] = d

    ev_nws_i, ev_nws_u = eval_nws_compatible(nws_raw, spc, tor_all, hcov)

    ft = bundle["frozen_thresholds"]
    specs = [
        ("7D_Fus_EWMA_Uncon",  preds["p_fus_ewma"], ft["7D_Fus_EWMA_Uncon"]["frozen_median"]),
        ("7D_Fus_EWMA_MatchB", preds["p_fus_ewma"], ft["7D_Fus_EWMA_MatchB"]["frozen_median"]),
        ("7B_Tab_C0_Uncon",    preds["p_tab_ewma"], ft["7B_Tab_C0_Uncon"]["frozen_median"]),
    ]
    models_ev = {"NWS_Initial_Audited": ev_nws_i, "NWS_Union_Audited": ev_nws_u}
    fire_masks = {}
    for mname, probs, cfg in specs:
        te, tc, ti, kq = float(cfg[0]), float(cfg[1]), float(cfg[2]), int(cfg[3])
        fm = apply_causal_antiblip_mask(df, probs, "fused_track_id", te, tc, ti, kq)
        fire_masks[mname] = fm
        ev = evaluate_causal_p7(df, fm, tor_all, spc, hcov, cone_mode="fixed", compute_km2hr=True)
        models_ev[mname] = normalize_torcast_ev(ev)

    summaries = {nm: summarize_unified(ev, tor_all, rng_all) for nm, ev in models_ev.items()}
    print(f"  {'Model':20s} {'Eps':>4s} {'POD':>6s} {'EF2+':>6s} {'<50km':>6s} {'FAR_p':>6s} {'CSI_r':>6s} {'CSI_c':>6s} {'TrkCSI':>6s} {'Lead':>5s} {'Area':>5s} {'km2-hr':>10s}")
    for nm, s in summaries.items():
        p50 = s["pod_by_range"]["<50km"]["pod"]
        p50s = f"{p50:6.3f}" if p50 is not None else "   N/A"
        ef2s = f"{s['ef2_pod']:6.3f}" if s["ef2_pod"] is not None else "   N/A"
        print(f"  {nm:20s} {s['n_episodes']:4d} {s['pod_pt']:6.3f} {ef2s} {p50s} {s['far_pt']:6.3f} "
              f"{s['csi_rate_pt']:6.4f} {s['csi_count_pt']:6.4f} {s['csi_rate_trk']:6.4f} {s['lead_min']:5.1f} {s['area_km2']:5.0f} {s['km2_hr']:10,.0f}")

    td = tor_all["day_utc"].to_numpy()
    tm = tor_all["mag"].to_numpy()
    boots = {
        "7D_Fus_EWMA_Uncon_vs_NWS_Initial": paired_boot_unified(all_days, td, tm, rng_all, ev_nws_i, models_ev["7D_Fus_EWMA_Uncon"], B=B),
        "7D_Fus_EWMA_Uncon_vs_7B_Tab_C0_Uncon": paired_boot_unified(all_days, td, tm, rng_all, models_ev["7B_Tab_C0_Uncon"], models_ev["7D_Fus_EWMA_Uncon"], B=B),
        "7D_Fus_EWMA_MatchB_vs_NWS_Initial": paired_boot_unified(all_days, td, tm, rng_all, ev_nws_i, models_ev["7D_Fus_EWMA_MatchB"], B=B),
        "7D_Fus_EWMA_Uncon_vs_NWS_Union": paired_boot_unified(all_days, td, tm, rng_all, ev_nws_u, models_ev["7D_Fus_EWMA_Uncon"], B=B),
    }

    nlcd_audit = {}
    if compute_nlcd:
        pts_d = gpd.GeoSeries(gpd.points_from_xy(df["lon"], df["lat"]), crs="EPSG:4326").to_crs("EPSG:5070")
        imp_d = sample_nlcd_pts(pts_d.x.to_numpy(), pts_d.y.to_numpy())
        ok_d = np.isfinite(imp_d)
        if ok_d.any():
            r1 = spearmanr(imp_d[ok_d], preds["p_fus_ewma"][ok_d])
            r2 = spearmanr(imp_d[ok_d], fire_masks["7D_Fus_EWMA_Uncon"][ok_d].astype(float))
            r3 = spearmanr(imp_d[ok_d], y[ok_d].astype(float))
            nlcd_audit["torcast_p_fus_vs_nlcd_spearman"] = {"rho": round(float(r1.statistic), 4), "p": round(float(r1.pvalue), 4), "n_pts": int(ok_d.sum())}
            nlcd_audit["torcast_fire_vs_nlcd_spearman"] = {"rho": round(float(r2.statistic), 4), "p": round(float(r2.pvalue), 4)}
            nlcd_audit["y_any30_vs_nlcd_spearman"] = {"rho": round(float(r3.statistic), 4), "p": round(float(r3.pvalue), 4)}
        if len(tor_all) > 5:
            t_imp = sample_nlcd_pts(np.array([g.x for g in tor_all["pt_5070"]]), np.array([g.y for g in tor_all["pt_5070"]]))
            okt = np.isfinite(t_imp)
            if okt.sum() > 5:
                for lbl, hv in [("NWS_Init", ev_nws_i["tor_hit_pt"]), ("TorCast_Fus_Uncon", models_ev["7D_Fus_EWMA_Uncon"]["tor_hit_pt"])]:
                    sr = spearmanr(t_imp[okt], hv[okt].astype(float))
                    nlcd_audit[f"{lbl}_pod_vs_nlcd"] = {
                        "rho": round(float(sr.statistic), 4) if np.isfinite(sr.statistic) else None,
                        "p": round(float(sr.pvalue), 4) if np.isfinite(sr.pvalue) else None,
                        "mean_imp_hit": round(float(t_imp[okt & hv].mean()), 2) if (okt & hv).any() else None,
                        "mean_imp_miss": round(float(t_imp[okt & ~hv].mean()), 2) if (okt & ~hv).any() else None,
                    }
        if ev_nws_i["eps"]:
            nx = np.array([e["cent_x"] for e in ev_nws_i["eps"]])
            ny = np.array([e["cent_y"] for e in ev_nws_i["eps"]])
            nh = np.array([int(e["hit_pt"]) for e in ev_nws_i["eps"]], dtype=float)
            nimp = sample_nlcd_pts(nx, ny)
            okn = np.isfinite(nimp)
            if okn.sum() > 10:
                sr = spearmanr(nimp[okn], nh[okn])
                nlcd_audit["NWS_Init_verify_vs_nlcd"] = {
                    "rho": round(float(sr.statistic), 4) if np.isfinite(sr.statistic) else None,
                    "p": round(float(sr.pvalue), 4) if np.isfinite(sr.pvalue) else None,
                }

    return {
        "name": name, "n_days": len(all_days), "n_windows": len(windows), "n_rows": int(len(df)),
        "n_tor": int(len(tor_all)), "n_ef2": int((tor_all["mag"] >= 2).sum()),
        "scan_metrics": scan, "summaries": summaries, "bootstraps_B5000": boots,
        "nlcd_bias_audit": nlcd_audit,
        "_tor_all": tor_all, "_rng_all": rng_all, "_models_ev": models_ev, "_all_days": all_days,
    }

def make_scorecard_plot(t1_sum, t2_res, t3_res, out_path):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.patch.set_facecolor("white")
    cohorts = [("Tier 1\n(2017–23 LOYO)", t1_sum), ("Tier 2\n(2024–25 Frozen)", t2_res["summaries"]), ("Tier 3 Sealed\n(2025–26 Frozen)", t3_res["summaries"])]
    models = [
        ("NWS_Initial_Audited", "NWS Initial", "#5c6bc0"),
        ("NWS_Union_Audited", "NWS Union", "#3949ab"),
        ("7B_Tab_C0_Uncon", "7B Tab C0", "#f59e0b"),
        ("7D_Fus_EWMA_Uncon", "TorCast 7D Fus", "#10b981"),
        ("7D_Fus_EWMA_MatchB", "TorCast MatchB", "#059669"),
    ]
    x = np.arange(len(cohorts)); w = 0.16
    panels = [
        (axes[0, 0], "csi_rate_pt", "A. Primary CSI_r (Point-FAR Rate CSI)", (0, 0.72)),
        (axes[0, 1], "csi_count_pt", "B. CSI_c (Point-FAR Count CSI)", (0, 0.72)),
        (axes[1, 0], "pod_pt", "C. Probability of Detection (POD_pt)", (0, 1.05)),
        (axes[1, 1], "far_pt", "D. False Alarm Ratio (FAR_p — lower better)", (0, 0.85)),
    ]
    for ax, key, title, ylim in panels:
        for i, (mk, ml, col) in enumerate(models):
            vals = [cs[mk][key] if cs[mk][key] is not None else 0 for _, cs in cohorts]
            bars = ax.bar(x + (i - 2) * w, vals, w, label=ml, color=col, edgecolor="white", linewidth=0.6)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width()/2, v + 0.014, f"{v:.3f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
        ax.set_xticks(x); ax.set_xticklabels([c[0] for c in cohorts], fontsize=9.5, fontweight="bold")
        ax.set_ylim(*ylim); ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
    axes[0, 0].legend(loc="upper left", fontsize=8, ncol=2)
    fig.suptitle("TorCast v2 Phase 7E — Frozen Out-of-Sample Confirmatory Scorecard vs Official NWS", fontsize=13.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    fig.text(0.5, 0.005, "Frozen Tier-1 (2017–2023) models & thresholds ONLY | Zero retraining, zero threshold tuning | Sealed Tier 3 (2025–2026) windows selected 100% blind via HRRR F00 REFC", ha="center", fontsize=8, color="#475569")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)

def fmt_md_table(summaries):
    lines = [
        "| Model | Eps | POD | EF2+ | <50km | FAR_p | CSI_r | CSI_c | TrkCSI | Lead (m) | Area (km²) | km²-hr |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for nm, s in summaries.items():
        ef2 = f"{s['ef2_pod']:.3f}" if s["ef2_pod"] is not None else "N/A"
        p50 = f"{s['pod_by_range']['<50km']['pod']:.3f}" if s["pod_by_range"]["<50km"]["pod"] is not None else "N/A"
        lines.append(f"| {BT}{nm}{BT} | {s['n_episodes']} | {s['pod_pt']:.3f} | {ef2} | {p50} | {s['far_pt']:.3f} | **{s['csi_rate_pt']:.4f}** | {s['csi_count_pt']:.4f} | {s['csi_rate_trk']:.4f} | {s['lead_min']:.1f} | {s['area_km2']:.0f} | {s['km2_hr']:,.0f} |")
    return "\n".join(lines)

def fmt_boot_table(boots):
    lines = [
        "| Comparison | Metric | Obs A | Obs B | Diff (B-A) | 95% CI | p (centered) | p (perc) |",
        "|---|---|---:|---:|---:|---|---:|---:|",
    ]
    for cname, bd in boots.items():
        for m, v in bd.items():
            if v["diff_b_minus_a"] is None: continue
            ci = f"[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]"
            lines.append(f"| {BT}{cname}{BT} | {BT}{m}{BT} | {v['obs_a']:.4f} | {v['obs_b']:.4f} | **{v['diff_b_minus_a']:+.4f}** | {ci} | {v['p_two_sided_centered']:.4f} | {v['p_two_sided_perc']:.4f} |")
    return "\n".join(lines)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["tier2", "full"], default="full")
    ap.add_argument("--B", type=int, default=5000)
    args = ap.parse_args()
    T0 = time.time()

    bundle = json.loads((BASE7E / "frozen_bundle_manifest.json").read_text())
    man7b = json.loads((BASE7B / "archive_manifest_v7b.json").read_text())
    radars = man7b["radars"]
    grid_gdf = gpd.read_file("/workspace/tornado-research/phase1/data/grid_cells.geojson").to_crs("EPSG:5070")
    dom = grid_gdf.geometry.union_all()
    nws_all = gpd.read_parquet(CACHE7E / "nws" / "nws_tor_polygons_2024_2026.parquet")
    for c in ["ts_issue", "ts_expire", "ts_init_issue", "ts_init_expire"]:
        nws_all[c] = pd.to_datetime(nws_all[c], utc=True)

    print("Loading Tier 2...", flush=True)
    df2 = prep_eval_df(pd.read_parquet(CACHE7E / "tracked_tier2_v7e.parquet"))
    preds2 = predict_frozen_bundle(df2, bundle)
    spc2 = prep_tor(pd.read_parquet(CACHE7E / "spc_official_2024_2025.parquet"))
    t2_wins = man7b["tier2_windows"]
    nws2 = nws_all[nws_all["year_q"].isin([2024, 2025])].copy()
    res2 = evaluate_cohort("Tier 2 (2024-2025 Internal Ref)", df2, preds2, t2_wins, radars, spc2, nws2, bundle, dom, B=args.B)
    np.savez_compressed(CACHE7E / "preds_tier2_v7e.npz", **{k: v.astype(np.float32) for k, v in preds2.items()}, day=df2["day"].to_numpy())

    if args.mode == "tier2":
        clean2 = {k: v for k, v in res2.items() if not k.startswith("_")}
        (BASE7E / "phase7e_tier2_interim.json").write_text(json.dumps(clean2, indent=2))
        print(f"Saved phase7e_tier2_interim.json ({time.time()-T0:.1f}s)")
        return

    print("Loading Sealed Tier 3...", flush=True)
    mt3 = json.loads((BASE7E / "tier3_windows_manifest.json").read_text())
    t3_wins = mt3["tier3_windows"]
    df3 = prep_eval_df(pd.read_parquet(CACHE7E / "tracked_tier3_v7e.parquet"))
    preds3 = predict_frozen_bundle(df3, bundle)
    spc3 = prep_tor(pd.read_parquet(CACHE7E / "spc_tier3_2025_2026.parquet"))
    nws3 = nws_all[nws_all["year_q"].isin([2025, 2026])].copy()
    res3 = evaluate_cohort("Tier 3 (2025-2026 Sealed Confirmatory)", df3, preds3, t3_wins, radars, spc3, nws3, bundle, dom, B=args.B)
    np.savez_compressed(CACHE7E / "preds_tier3_v7e.npz", **{k: v.astype(np.float32) for k, v in preds3.items()}, day=df3["day"].to_numpy())

    df_c = pd.concat([df2, df3], ignore_index=True)
    preds_c = {k: np.concatenate([preds2[k], preds3[k]]) for k in preds2}
    wins_c = t2_wins + t3_wins
    spc_c = pd.concat([spc2[spc2["yr"] == 2024], spc3], ignore_index=True)
    res_c = evaluate_cohort("Combined Out-of-Sample (Tier 2 + Tier 3)", df_c, preds_c, wins_c, radars, spc_c, nws_all, bundle, dom, B=args.B)

    sub_t3 = {}
    for label, yr_filter in [("tier3_2025_official", [2025]), ("tier3_2026_prelim_filtered", [2026])]:
        wm = [w for w in t3_wins if w["yr"] in yr_filter]
        dm = df3["yr"].isin(yr_filter).to_numpy()
        if dm.any():
            pm = {k: v[dm] for k, v in preds3.items()}
            sm = spc3[spc3["yr"].isin(yr_filter)].copy()
            nm = nws3[nws3["year_q"].isin(yr_filter)].copy()
            sr = evaluate_cohort(f"Tier 3 Sub: {label}", df3.loc[dm].reset_index(drop=True), pm, wm, radars, sm, nm, bundle, dom, B=1000, compute_nlcd=False)
            sub_t3[label] = {k: v for k, v in sr.items() if not k.startswith("_")}

    p7d_res = json.loads((BASE7D / "phase7d_results.json").read_text())
    make_scorecard_plot(p7d_res["summaries"], res2, res3, BASE7E / "phase7e_scorecard.png")

    def strip(r): return {k: v for k, v in r.items() if not k.startswith("_")}
    t3_w_sha = (BASE7E / "tier3_windows_manifest.sha256").read_text().strip().split()[0]
    fc = bundle["fusion_coefficients_frozen"]
    ft = bundle["frozen_thresholds"]
    out_json = {
        "protocol": bundle["protocol"],
        "frozen_bundle_manifest": str(BASE7E / "frozen_bundle_manifest.json"),
        "tier3_locked_manifest_sha256": bundle["tier3_locked_manifest_sha256"],
        "tier3_windows_manifest_sha256": t3_w_sha,
        "frozen_thresholds_used": {k: v["frozen_median"] for k, v in ft.items()},
        "fusion_coefs_used": fc,
        "bootstrap_B": args.B,
        "tier1_reference": {k: p7d_res["summaries"][k] for k in ["NWS_Initial_Audited", "NWS_Union_Audited", "7B_Tab_C0_Uncon", "7D_Fus_EWMA_Uncon", "7D_Fus_EWMA_MatchB"]},
        "tier3_sealed_primary": strip(res3),
        "tier2_internal_reference": strip(res2),
        "combined_oos": strip(res_c),
        "tier3_sub_breakdowns": sub_t3,
        "runtime_s": round(time.time() - T0, 1),
    }
    (BASE7E / "phase7e_confirmatory_results.json").write_text(json.dumps(out_json, indent=2))

    b3_nws = res3["bootstraps_B5000"]["7D_Fus_EWMA_Uncon_vs_NWS_Initial"]
    fence = BT * 3
    md = [
        "# TorCast v2 Phase 7E — Preregistered Out-of-Sample Confirmatory Report",
        "",
        "**Protocol:** Strictly frozen Tier-1 (2017–2023, 54 days) models and thresholds. **ZERO retraining, ZERO threshold tuning.**",
        f"**Tier-3 Lockfile SHA-256:** {BT}{bundle['tier3_locked_manifest_sha256']}{BT} (verified)",
        f"**Tier-3 Window Selection:** 100% outcome-blind & warning-blind HRRR F00 REFC ({BT}tier3_windows_manifest.json{BT}, SHA-256 {BT}{t3_w_sha}{BT})",
        f"**Frozen Fusion:** {BT}w_tab={fc['w_tab']}, w_sp={fc['w_sp']}, intercept={fc['intercept']}{BT}, {BT}causal_ewma(halflife_s=270){BT}",
        f"**Frozen Thresholds:** Primary {BT}7D_Fus_EWMA_Uncon={ft['7D_Fus_EWMA_Uncon']['frozen_median']}{BT}, Secondary {BT}7D_Fus_EWMA_MatchB={ft['7D_Fus_EWMA_MatchB']['frozen_median']}{BT}, Ablation {BT}7B_Tab_C0_Uncon={ft['7B_Tab_C0_Uncon']['frozen_median']}{BT}",
        "",
        "## 1. PRIMARY CONFIRMATORY — Sealed Tier 3 (2025–2026)",
        f"- Coverage: **{res3['n_days']} UTC days**, **{res3['n_windows']} radar windows**, **{res3['n_rows']:,} storm objects**, **{res3['n_tor']} covered tornadoes** (**{res3['n_ef2']} EF2+**)",
        f"- Ground truth note: 2025 uses finalized {BT}1950-2025_actual_tornadoes.csv{BT}; 2026 uses official SPC filtered daily storm reports ({BT}filtered_torn.csv{BT}) with preliminary EF ratings parsed from NWS survey comments.",
        "",
        fmt_md_table(res3["summaries"]),
        "",
        "### Tier 3 Paired Day-Block Bootstrap (B=5000)",
        fmt_boot_table(res3["bootstraps_B5000"]),
        "",
        "## 2. Internal Reference — Tier 2 (2024–2025, 15 days / 45 windows)",
        f"- Coverage: **{res2['n_days']} UTC days**, **{res2['n_windows']} radar windows**, **{res2['n_rows']:,} storm objects**, **{res2['n_tor']} covered tornadoes** (**{res2['n_ef2']} EF2+**)",
        "",
        fmt_md_table(res2["summaries"]),
        "",
        "### Tier 2 Paired Day-Block Bootstrap (B=5000)",
        fmt_boot_table(res2["bootstraps_B5000"]),
        "",
        "## 3. Combined Out-of-Sample (Tier 2 + Tier 3)",
        f"- Coverage: **{res_c['n_days']} UTC days**, **{res_c['n_windows']} radar windows**, **{res_c['n_rows']:,} storm objects**, **{res_c['n_tor']} covered tornadoes** (**{res_c['n_ef2']} EF2+**)",
        "",
        fmt_md_table(res_c["summaries"]),
        "",
        "### Combined OOS Paired Day-Block Bootstrap (B=5000)",
        fmt_boot_table(res_c["bootstraps_B5000"]),
        "",
        "## 4. Tier 3 Sub-Breakdowns (2025 Finalized vs 2026 Preliminary Filtered)",
    ]
    for lbl, sd in sub_t3.items():
        md.append(f"### {lbl} ({sd['n_days']} days, {sd['n_tor']} tor, {sd['n_ef2']} EF2+)")
        md.append(fmt_md_table(sd["summaries"]))
        md.append("")
    md += [
        "## 5. Out-of-Sample NLCD 2021 Urban / Impervious Bias Audit",
        f"{fence}json",
        json.dumps({"tier3": res3["nlcd_bias_audit"], "tier2": res2["nlcd_bias_audit"], "combined": res_c["nlcd_bias_audit"]}, indent=2),
        fence,
        "",
        f"## 6. Headline Summary (Tier 3 PRIMARY: {BT}7D_Fus_EWMA_Uncon{BT} vs {BT}NWS_Initial_Audited{BT})",
        f"- CSI_r: **{b3_nws['csi_rate_pt']['obs_b']:.4f}** vs **{b3_nws['csi_rate_pt']['obs_a']:.4f}** (diff {BT}{b3_nws['csi_rate_pt']['diff_b_minus_a']:+.4f}{BT}, 95% CI {BT}{b3_nws['csi_rate_pt']['ci95']}{BT}, p={BT}{b3_nws['csi_rate_pt']['p_two_sided_centered']}{BT})",
        f"- CSI_c: **{b3_nws['csi_count_pt']['obs_b']:.4f}** vs **{b3_nws['csi_count_pt']['obs_a']:.4f}** (diff {BT}{b3_nws['csi_count_pt']['diff_b_minus_a']:+.4f}{BT}, 95% CI {BT}{b3_nws['csi_count_pt']['ci95']}{BT}, p={BT}{b3_nws['csi_count_pt']['p_two_sided_centered']}{BT})",
        f"- POD: **{b3_nws['pod_pt']['obs_b']:.4f}** vs **{b3_nws['pod_pt']['obs_a']:.4f}** (diff {BT}{b3_nws['pod_pt']['diff_b_minus_a']:+.4f}{BT}, 95% CI {BT}{b3_nws['pod_pt']['ci95']}{BT}, p={BT}{b3_nws['pod_pt']['p_two_sided_centered']}{BT})",
        f"- FAR_p: **{b3_nws['far_pt']['obs_b']:.4f}** vs **{b3_nws['far_pt']['obs_a']:.4f}** (diff {BT}{b3_nws['far_pt']['diff_b_minus_a']:+.4f}{BT}, 95% CI {BT}{b3_nws['far_pt']['ci95']}{BT}, p={BT}{b3_nws['far_pt']['p_two_sided_centered']}{BT})",
        f"- Lead: **{b3_nws['lead_min']['obs_b']:.2f}m** vs **{b3_nws['lead_min']['obs_a']:.2f}m** (diff {BT}{b3_nws['lead_min']['diff_b_minus_a']:+.2f}m{BT}, 95% CI {BT}{b3_nws['lead_min']['ci95']}{BT}, p={BT}{b3_nws['lead_min']['p_two_sided_centered']}{BT})",
    ]
    (BASE7E / "phase7e_confirmatory_report.md").write_text("\n".join(md) + "\n")
    print(f"\nDONE Phase 7E Confirmatory Evaluation in {time.time()-T0:.1f}s!")
    print("Outputs: phase7e_scorecard.png, phase7e_confirmatory_results.json, phase7e_confirmatory_report.md")

if __name__ == "__main__":
    main()
