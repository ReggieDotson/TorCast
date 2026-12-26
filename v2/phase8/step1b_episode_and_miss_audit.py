"""TorCast v2 Phase 8 — Step 1B: Episode Duration, Tabular-vs-CNN Interaction, & Miss Audit."""
import json, sys, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.special import logit, expit
from shapely.geometry import Point, LineString

BASE7B = Path("/workspace/tornado-research/torcast_v2_phase7b")
CACHE7B = BASE7B / "cache"
BASE7D = Path("/workspace/tornado-research/torcast_v2_phase7d")
BASE7E = Path("/workspace/tornado-research/torcast_v2_phase7e")
CACHE7E = BASE7E / "cache"
sys.path.insert(0, str(BASE7B))
sys.path.insert(0, "/workspace/tornado-research/torcast_v2_phase7")
import eval_verify_v7b as ev7
from phase7c_hazard import apply_causal_antiblip_mask, evaluate_causal_p7

def prep_df(df, f_dict):
    for k, v in f_dict.items():
        df[k] = v
    df["z_tab"] = logit(np.clip(df["p_tab_raw"].to_numpy(np.float64), 1e-4, 1 - 1e-4))
    df["fused_track_id"] = df["track_id"].astype(str)
    df["fused_spd_ms"] = df["motion_spd_ms"].astype(float)
    df["mr_n_radars"] = 1.0
    df["mr_max_kdp"] = df["kdp_p95_12"].astype(float)
    df["mr_max_mid_dv"] = df["mid_dv_max"].astype(float)
    df["sm_qlcs_lin"] = 0.0
    df["day"] = df["day"].astype(str)
    df["yr"] = df["day"].str[:4].astype(int)
    return df

t1 = pd.read_parquet(CACHE7B / "tracked_tier1_v7b.parquet")
f1 = np.load(BASE7D / "oof_fusion_tier1_v7d.npz", allow_pickle=True)
s1 = np.load(BASE7D / "oof_spatial_tier1_v7d.npz", allow_pickle=True)
b1 = np.load(CACHE7B / "oof_preds_tier1_v7b.npz", allow_pickle=True)
t1 = prep_df(t1, {
    "p_fus_raw": f1["p_fus_raw"], "p_fus_ewma": f1["p_fus_ewma"],
    "z_sp": s1["logit_sp"], "p_sp_raw": s1["p_sp"],
    "p_tab_raw": b1["p_p6"], "p_tab_ewma": b1["p_c0"],
})

t3 = pd.read_parquet(CACHE7E / "tracked_tier3_v7e.parquet")
p3 = np.load(CACHE7E / "preds_tier3_v7e.npz", allow_pickle=True)
t3 = prep_df(t3, {k: p3[k] for k in ["p_tab_raw", "p_tab_ewma", "z_sp", "p_sp_raw", "p_fus_raw", "p_fus_ewma"]})

man7b = json.loads((BASE7B / "archive_manifest_v7b.json").read_text())
mt3 = json.loads((BASE7E / "tier3_windows_manifest.json").read_text())
radars = man7b["radars"]
grid_gdf = gpd.read_file("/workspace/tornado-research/phase1/data/grid_cells.geojson").to_crs("EPSG:5070")
dom = grid_gdf.geometry.union_all()

def prep_tor(t):
    t = t.copy().reset_index(drop=True)
    t["t0_s"] = t["ts_utc"].dt.as_unit("s").astype("int64")
    t["t1_s"] = t["ts_end"].dt.as_unit("s").astype("int64")
    t["yr"] = t["ts_utc"].dt.year.astype(int)
    t["day_utc"] = t["ts_utc"].dt.strftime("%Y-%m-%d")
    pts = gpd.GeoSeries([Point(x, y) for x, y in zip(t["slon"], t["slat"])], crs="EPSG:4326").to_crs("EPSG:5070")
    elat = np.where(np.isfinite(t["elat"]) & (t["elat"] > 20), t["elat"], t["slat"])
    elon = np.where(np.isfinite(t["elon"]) & (t["elon"] < -70), t["elon"], t["slon"])
    epts = gpd.GeoSeries([Point(x, y) for x, y in zip(elon, elat)], crs="EPSG:4326").to_crs("EPSG:5070")
    t["pt_5070"] = pts.values
    t["trk_5070"] = [LineString([a, b]) if a.distance(b) > 10 else a for a, b in zip(pts, epts)]
    return t

def check_ep_durations(df, wins, spc_path, name, thr=(0.14, 0.11, 0.36, 2)):
    hcov = ev7.build_domain_cov(wins, radars, dom)
    spc = prep_tor(pd.read_parquet(spc_path))
    tor = ev7.load_covered_tornadoes(spc, hcov)
    fm = apply_causal_antiblip_mask(df, df["p_fus_ewma"].to_numpy(float), "fused_track_id", *thr)
    ev = evaluate_causal_p7(df, fm, tor, spc, hcov, cone_mode="fixed", compute_km2hr=True)
    print(f"\n=== EPISODE AUDIT: {name} ===")
    print("  ev['eps'][0] keys:", list(ev["eps"][0].keys()) if ev["eps"] else [])
    e0 = ev["eps"][0]
    n_scans_fire = int(fm.sum())
    n_eps = len(ev["eps"])
    print(f"  n_eps={n_eps}, n_cones={ev['n_cones']}, fire_scans={n_scans_fire}, scans/ep={n_scans_fire/max(n_eps,1):.1f}, area={ev['med_area_km2']:.0f}, km2_hr={ev['km2_hr']:,.0f}, km2_hr/ep={ev['km2_hr']/max(n_eps,1):,.0f}")
    if "t0" in e0 and "t1" in e0:
        durs = np.array([(e["t1"] - e["t0"]) / 60.0 for e in ev["eps"]])
    elif "ts_start" in e0 and "ts_end" in e0:
        durs = np.array([(e["ts_end"] - e["ts_start"]) / 60.0 for e in ev["eps"]])
    else:
        durs = None
    hit_pt = np.array([e["hit_pt"] for e in ev["eps"]], bool)
    if durs is not None:
        print(f"  dur_min (all): p25={np.percentile(durs,25):.1f} med={np.median(durs):.1f} p75={np.percentile(durs,75):.1f} p90={np.percentile(durs,90):.1f} max={np.max(durs):.1f}")
        print(f"  dur_min (TP): med={np.median(durs[hit_pt]):.1f} mean={durs[hit_pt].mean():.1f} | (FP): med={np.median(durs[~hit_pt]):.1f} mean={durs[~hit_pt].mean():.1f}")
    return ev, tor, spc, hcov

ev1, tor1, spc1, hcov1 = check_ep_durations(t1, man7b["tier1_windows"], CACHE7B / "spc_tier1_2017_2023.parquet", "Tier 1")
ev3, tor3, spc3, hcov3 = check_ep_durations(t3, mt3["tier3_windows"], CACHE7E / "spc_tier3_2025_2026.parquet", "Tier 3 (diag)")

print("\n=== CNN vs TABULAR DISAGREEMENT DIAGNOSTIC ===")
for name, d in [("Tier 1 ALL", t1), ("Tier 1 NON-TOR (14d)", t1[t1["is_tor_day"]==0]), ("Tier 3 (diag)", t3)]:
    y = d["y_any30"].to_numpy(int)
    pt = d["p_tab_raw"].to_numpy(float)
    ps = d["p_sp_raw"].to_numpy(float)
    pf = d["p_fus_ewma"].to_numpy(float)
    m_hi = pf >= 0.14
    m_sp_dom = m_hi & (ps > pt * 1.5) & (pt < 0.12)
    m_tab_dom = m_hi & (pt > ps * 1.5)
    m_both = m_hi & (pt >= 0.12) & (ps >= 0.12)
    print(f"  {name:22s}: fire={m_hi.sum():6d} (prec={100*y[m_hi].mean():.1f}%) | "
          f"SP-dom(tab<.12)={m_sp_dom.sum():5d} (prec={100*y[m_sp_dom].mean() if m_sp_dom.any() else 0:.1f}%) | "
          f"TAB-dom={m_tab_dom.sum():5d} (prec={100*y[m_tab_dom].mean() if m_tab_dom.any() else 0:.1f}%) | "
          f"BOTH>=.12={m_both.sum():5d} (prec={100*y[m_both].mean() if m_both.any() else 0:.1f}%)")

# Tier 1 Episode breakdown: Outbreak days vs Low-count/Non-tor days (spc_tor<=4)
spc1_cnt = spc1.groupby("day_utc").size().to_dict()
ep1_days = [e["day"] for e in ev1["eps"]]
ep1_h = np.array([e["hit_pt"] for e in ev1["eps"]], bool)
t1_day_marg = set(d for d in t1["day"].unique() if spc1_cnt.get(d, 0) <= 4)
t1_day_outb = set(t1["day"].unique()) - t1_day_marg
for lbl, dset in [("Tier 1 OUTBREAK (41d)", t1_day_outb), ("Tier 1 MARGINAL/NON-TOR (13d, spc<=4)", t1_day_marg)]:
    em = np.array([d in dset for d in ep1_days], bool)
    tm = tor1["day_utc"].isin(dset).to_numpy()
    pod = float(ev1["tor_hit_pt"][tm].mean()) if tm.any() else 0.0
    far = float(1 - ep1_h[em].mean()) if em.any() else 0.0
    kh = sum(v for d, v in ev1["km_by_day"].items() if d in dset)
    print(f"  {lbl}: n_tor={tm.sum()} n_ep={em.sum()} TP_ep={ep1_h[em].sum()} FP_ep={(~ep1_h[em]).sum()} POD={pod:.3f} FAR_p={far:.3f} km2-hr={kh:,.0f}")

# Tier 3 missed tornadoes profile (diagnostic)
t3_hit = ev3["tor_hit_pt"]
t3_miss = ~t3_hit
tor3["hit"] = t3_hit
print(f"\n=== TIER 3 MISSED TORNADOES (DIAG): hit={t3_hit.sum()}, miss={t3_miss.sum()} ===")
print("  Hit by yr:", tor3.groupby("yr")["hit"].agg(["count","sum","mean"]).to_dict("index"))
print("  Hit by mag:", tor3.groupby("mag")["hit"].agg(["count","sum","mean"]).to_dict("index"))
pts3 = gpd.GeoSeries(gpd.points_from_xy(t3["lon"], t3["lat"]), crs="EPSG:4326").to_crs("EPSG:5070")
ox, oy = pts3.x.to_numpy(), pts3.y.to_numpy()
ots = t3["ts_utc_s"].to_numpy(np.float64)
pf3 = t3["p_fus_ewma"].to_numpy(float); pt3 = t3["p_tab_raw"].to_numpy(float); ps3 = t3["p_sp_raw"].to_numpy(float)
stp3 = t3["h_stp_max"].to_numpy(float)
mx_f, mx_t, mx_s, near_stp, has_obj = [], [], [], [], []
for ti in range(len(tor3)):
    tr = tor3.iloc[ti]; t0 = float(tr["t0_s"])
    m = (ots >= t0 - 1800) & (ots <= t0 + 300)
    if m.any():
        idx = np.where(m)[0]
        ds = np.hypot(ox[idx] - tr["pt_5070"].x, oy[idx] - tr["pt_5070"].y) / 1000.0
        mi = idx[ds <= 25.0]
        if len(mi):
            has_obj.append(1)
            mx_f.append(pf3[mi].max()); mx_t.append(pt3[mi].max()); mx_s.append(ps3[mi].max())
            near_stp.append(np.nanmax(stp3[mi]))
            continue
    has_obj.append(0); mx_f.append(0); mx_t.append(0); mx_s.append(0); near_stp.append(np.nan)
tor3["has_obj25"] = has_obj; tor3["mx_pf"] = mx_f; tor3["mx_pt"] = mx_t; tor3["mx_ps"] = mx_s; tor3["near_stp"] = near_stp
miss = tor3[~tor3["hit"]]
print(f"  Missed NO obj <=25km: {(miss['has_obj25']==0).sum()} / {len(miss)}")
m1 = miss[miss["has_obj25"]==1]
print(f"  Missed WITH obj mx_pf q10..90: {np.round(np.percentile(m1['mx_pf'], [10,25,50,75,90]), 3)}")
print(f"  Missed WITH obj mx_pt q10..90: {np.round(np.percentile(m1['mx_pt'], [10,25,50,75,90]), 3)}")
print(f"  Missed WITH obj mx_ps q10..90: {np.round(np.percentile(m1['mx_ps'], [10,25,50,75,90]), 3)}")
print(f"  Missed near_stp q10..90: {np.round(np.nanpercentile(miss['near_stp'], [10,25,50,75,90]), 2)} vs Hit: {np.round(np.nanpercentile(tor3.loc[tor3['hit'],'near_stp'], [10,25,50,75,90]), 2)}")
print(f"  Missed with mx_pf >= 0.08: {int((m1['mx_pf']>=0.08).sum())} | >= 0.10: {int((m1['mx_pf']>=0.10).sum())} | >= 0.12: {int((m1['mx_pf']>=0.12).sum())}")
print("  Missed 2025 detail:")
print(miss[miss["yr"]==2025][["day_utc","mag","dist_min_km","has_obj25","mx_pf","mx_pt","mx_ps","near_stp"]].to_string(index=False))
