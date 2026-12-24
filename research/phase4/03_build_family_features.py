"""Phase 4: build cell-level features for the three raw-physics families on the 7,113 manifest hours.

Family 1 (SRH05) comes pre-aggregated from 01_fetch_hrrr_srh05.py.
Family 2 (GLM): from cached per-clock-hour regional flash lists (02_fetch_glm_hours.py).
Family 3 (MRMS rotation): from cached regional pixel crops (03a_fetch_mrms_rotation.py).
Storm-motion vectors: earlier-run HRRR (cycle t-2h, f04) USTM/VSTM cached by Phase 3.

Real-time honesty: GLM flashes strictly before t; MRMS files stamped <= t (and <= t-30min for trend);
HRRR from cycles issued <= t-2h. Hours before each archive begins are NaN with availability flag = 0.
2024-2025 STRICTLY LOCKED.
"""
import os
import json, time
from pathlib import Path
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree

P1_DATA = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1/data"
P1B = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1b/cache"
P3C = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase3/cache"
C = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase4/cache"
hours = pd.date_range("2015-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz="UTC")
GLM_START = pd.Timestamp("2018-02-13 00:00:00", tz="UTC")
MRMS_START = pd.Timestamp("2020-10-14 00:00:00", tz="UTC")
T0 = pd.Timestamp("2000-01-01", tz="UTC")

grid = pd.read_parquet(P1_DATA / "grid_cells.parquet").sort_values("cell_id").reset_index(drop=True)
cx = grid["x_center_m"].to_numpy(); cy = grid["y_center_m"].to_numpy()
tf = Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True)
rc = {(int(r), int(c)): i for i, (r, c) in enumerate(zip(grid["row_idx"], grid["col_idx"]))}
nbrs = [[rc[(int(r)+dr, int(c)+dc)] for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (int(r)+dr, int(c)+dc) in rc]
        for r, c in zip(grid["row_idx"], grid["col_idx"])]

uh = np.load(P3C / "hrrr_uh_earlier_run.npz", allow_pickle=True)
un = uh["feature_names"].tolist()
hrs = uh["hour_idx"].astype(np.int64)
USTM = uh["features"][:, :, un.index("ustm_f04_mean")].astype(np.float64)
VSTM = uh["features"][:, :, un.index("vstm_f04_mean")].astype(np.float64)
ok_stm = uh["ok_stm"]

def probes(i):
    """storm-motion upstream/downstream probe centres for cell i (per hour)."""
    cu = np.nan_to_num(USTM[:, i], nan=0.0); cv = np.nan_to_num(VSTM[:, i], nan=0.0)
    return cu, cv

# ---------------- GLM ----------------
GLM_FEATS = [
    "g_cnt15", "g_cnt60", "g_cnt_prev60", "g_jump60", "g_jump15", "g_rate_ratio",
    "g_energy60", "g_area60", "g_max_energy60",
    "g_up1h_cnt60", "g_up1h_cnt15", "g_up1h_jump60", "g_up2h_cnt60",
    "g_cnt60_3x3max", "g_jump60_3x3max",
    "g_log1p_cnt60", "g_avail",
]

def load_glm_window(t_idx):
    """flashes in [t-2h, t) with seconds relative to t (negative)."""
    parts = []
    t = hours[t_idx]
    tsec = (t - T0).total_seconds()
    for b in (2, 1):
        c = t - pd.Timedelta(hours=b)
        p = C / "glm_hours" / f"glm_{c.strftime('%Y%m%d%H')}.npz"
        if not p.exists():
            return None
        F = np.load(p)["flashes"]
        if len(F):
            F = F.astype(np.float64)
            csec = (c - T0).total_seconds()
            F[:, 0] = F[:, 0] + csec - tsec
            parts.append(F)
    if not parts:
        return np.zeros((0, 5))
    F = np.concatenate(parts)
    return F[(F[:, 0] < 0) & (F[:, 0] >= -7200)]

def build_glm():
    t0 = time.time()
    out = np.full((len(hrs), 263, len(GLM_FEATS)), np.nan, dtype=np.float32)
    ok = np.zeros(len(hrs), bool)
    for ti, h in enumerate(hrs):
        t = hours[int(h)]
        if t - pd.Timedelta(hours=2) < GLM_START:
            out[ti, :, -1] = 0.0
            continue
        F = load_glm_window(int(h))
        if F is None:
            out[ti, :, -1] = 0.0
            continue
        ok[ti] = True
        o = np.zeros((263, len(GLM_FEATS)), dtype=np.float64)
        if len(F):
            fx, fy = tf.transform(F[:, 2], F[:, 1])
            tree = cKDTree(np.column_stack([fx, fy]))
            sec = F[:, 0]; en = F[:, 3]; ar = F[:, 4]
            w15 = sec >= -900; w60 = sec >= -3600; wp = sec < -3600
            for i in range(263):
                cu, cv = USTM[ti, i], VSTM[ti, i]
                if not (np.isfinite(cu) and np.isfinite(cv)):
                    cu = cv = 0.0
                idx = np.asarray(tree.query_ball_point([cx[i], cy[i]], r=20_000.0), dtype=np.int64)
                if idx.size:
                    c15 = w15[idx].sum(); c60 = w60[idx].sum(); cp = wp[idx].sum()
                    o[i, 0] = c15; o[i, 1] = c60; o[i, 2] = cp
                    o[i, 6] = np.log1p(en[idx][w60[idx]].sum() * 1e12)
                    o[i, 7] = ar[idx][w60[idx]].mean() / 1e6 if w60[idx].any() else 0.0
                    o[i, 8] = np.log1p(en[idx][w60[idx]].max() * 1e15) if w60[idx].any() else 0.0
                for tag, mult, cols in (("up1", -3600.0, (9, 10, 11)), ("up2", -7200.0, (12,))):
                    qx = cx[i] + mult * cu; qy = cy[i] + mult * cv
                    j = np.asarray(tree.query_ball_point([qx, qy], r=28_000.0), dtype=np.int64)
                    if j.size:
                        o[i, cols[0]] = w60[j].sum()
                        if tag == "up1":
                            o[i, 10] = w15[j].sum()
                            o[i, 11] = w60[j].sum() - wp[j].sum()
        o[:, 3] = o[:, 1] - o[:, 2]
        o[:, 4] = o[:, 0] - (o[:, 1] - o[:, 0]) / 3.0
        o[:, 5] = o[:, 1] / (o[:, 2] + 1.0)
        o[:, 15] = np.log1p(o[:, 1])
        o[:, 16] = 1.0
        for i in range(263):
            o[i, 13] = o[nbrs[i], 1].max()
            o[i, 14] = o[nbrs[i], 3].max()
        out[ti] = o.astype(np.float32)
        if ti % 1000 == 0:
            print(f"  glm {ti}/{len(hrs)} {time.time()-t0:.0f}s", flush=True)
    np.savez_compressed(C / "glm_features_7k.npz", hour_idx=hrs.astype(np.int32), features=out, ok_mask=ok,
                        feature_names=np.array(GLM_FEATS, dtype=object))
    print("GLM features done", round(time.time() - t0, 1), "s; ok", int(ok.sum()), flush=True)
    return out, ok

# ---------------- MRMS ----------------
MRMS_FEATS = [
    "r_ll30_max", "r_ll30_p95", "r_ll60_max", "r_ll60_p95", "r_ml30_max", "r_ml60_max", "r_ml60_p95",
    "r_ll60_frac4", "r_ll60_frac8", "r_ml60_frac4",
    "r_ll30_trend30", "r_ml30_trend30",
    "r_up1h_ll60_max", "r_up1h_ll60_mean", "r_up2h_ll60_max", "r_up1h_ml60_max", "r_dn1h_ll60_max",
    "r_ll60_3x3max", "r_ml60_3x3max",
    "r_avail",
]

def _load_crop(p):
    d = np.load(p)
    return d["crop"], float(d["lat0"]), float(d["lon0"]), float(d["di"]), float(d["dj"])

def _box_stats(crop, lat0, lon0, di, dj, lon, lat, hr, hc, pct=95):
    nj, ni = crop.shape
    lon360 = np.where(lon < 0, lon + 360.0, lon)
    rr = np.rint((lat0 - lat) / dj).astype(int); cc = np.rint((lon360 - lon0) / di).astype(int)
    mx = np.zeros(len(lon)); pc = np.zeros(len(lon)); f4 = np.zeros(len(lon)); f8 = np.zeros(len(lon)); mn = np.zeros(len(lon))
    for i in range(len(lon)):
        sub = crop[max(0, rr[i]-hr):min(nj, rr[i]+hr+1), max(0, cc[i]-hc):min(ni, cc[i]+hc+1)]
        v = sub[sub > -90.0]
        if v.size == 0:
            continue
        mx[i] = v.max(); pc[i] = np.percentile(v, pct); f4[i] = np.mean(v >= 4.0); f8[i] = np.mean(v >= 8.0)
        mn[i] = np.mean(np.maximum(v, 0.0))
    return mx, pc, f4, f8, mn

def build_mrms():
    t0 = time.time()
    idxz = np.load(C / "mrms_rot_index.npz", allow_pickle=True)
    slots = {n: dict(zip(idxz["hour_idx"].tolist(), idxz[n].tolist())) for n in idxz.files if n != "hour_idx"}
    clon = grid["center_lon"].to_numpy(); clat = grid["center_lat"].to_numpy()
    # upstream probe lon/lat per hour & cell
    out = np.full((len(hrs), 263, len(MRMS_FEATS)), np.nan, dtype=np.float32)
    ok = np.zeros(len(hrs), bool)
    tf_inv = Transformer.from_crs("EPSG:5070", "EPSG:4326", always_xy=True)
    for ti, h in enumerate(hrs):
        if hours[int(h)] < MRMS_START:
            out[ti, :, -1] = 0.0; continue
        s = {n: slots[n].get(int(h), "") for n in slots}
        if not (s.get("ll30_t") and s.get("ll60_t") and s.get("ml60_t")):
            out[ti, :, -1] = 0.0; continue
        ok[ti] = True
        o = np.zeros((263, len(MRMS_FEATS)))
        ll30 = _load_crop(s["ll30_t"]); ll60 = _load_crop(s["ll60_t"]); ml60 = _load_crop(s["ml60_t"])
        ml30 = _load_crop(s["ml30_t"]) if s.get("ml30_t") else None
        mx, pc, _, _, _ = _box_stats(*ll30, clon, clat, 36, 42); o[:, 0] = mx; o[:, 1] = pc
        mx60, pc60, f4, f8, _ = _box_stats(*ll60, clon, clat, 36, 42); o[:, 2] = mx60; o[:, 3] = pc60; o[:, 7] = f4; o[:, 8] = f8
        if ml30 is not None:
            o[:, 4] = _box_stats(*ml30, clon, clat, 36, 42)[0]
        mmx, mpc, mf4, _, _ = _box_stats(*ml60, clon, clat, 36, 42); o[:, 5] = mmx; o[:, 6] = mpc; o[:, 9] = mf4
        if s.get("ll30_m30"):
            o[:, 10] = o[:, 0] - _box_stats(*_load_crop(s["ll30_m30"]), clon, clat, 36, 42)[0]
        else:
            o[:, 10] = np.nan
        if s.get("ml30_m30") and ml30 is not None:
            o[:, 11] = o[:, 4] - _box_stats(*_load_crop(s["ml30_m30"]), clon, clat, 36, 42)[0]
        else:
            o[:, 11] = np.nan
        cu = np.nan_to_num(USTM[ti], nan=0.0); cv = np.nan_to_num(VSTM[ti], nan=0.0)
        for mult, cols in ((-3600.0, "up1"), (-7200.0, "up2"), (3600.0, "dn1")):
            lon, lat = tf_inv.transform(cx + mult * cu, cy + mult * cv)
            a_mx, _, _, _, a_mn = _box_stats(*ll60, lon, lat, 50, 60)
            if cols == "up1":
                o[:, 12] = a_mx; o[:, 13] = a_mn
                o[:, 15] = _box_stats(*ml60, lon, lat, 50, 60)[0]
            elif cols == "up2":
                o[:, 14] = a_mx
            else:
                o[:, 16] = a_mx
        for i in range(263):
            o[i, 17] = o[nbrs[i], 2].max(); o[i, 18] = o[nbrs[i], 5].max()
        o[:, 19] = 1.0
        out[ti] = o.astype(np.float32)
        if ti % 500 == 0:
            print(f"  mrms {ti}/{len(hrs)} {time.time()-t0:.0f}s", flush=True)
    np.savez_compressed(C / "mrms_rot_features_7k.npz", hour_idx=hrs.astype(np.int32), features=out, ok_mask=ok,
                        feature_names=np.array(MRMS_FEATS, dtype=object))
    print("MRMS features done", round(time.time() - t0, 1), "s; ok", int(ok.sum()), flush=True)

if __name__ == "__main__":
    import sys
    if "glm" in sys.argv:
        build_glm()
    if "mrms" in sys.argv:
        build_mrms()
