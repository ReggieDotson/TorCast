"""TorCast v2 Phase 1 - Step 4: Crisp phone-readable dark-theme comparison map on March 15, 2025 outbreak.

Left panel:  Old TorCast v1 (40x40 km Top-1% corridor) — 206,400 km2 (broad watch-sized blob!)
Right panel: TorCast v2 Phase 1 (0-30 min tight storm-relative cones, bright red/orange)
             vs Official NWS Tornado Warning polygons (dashed yellow)
             vs Actual SPC tornado tracks (bright cyan)
             over live 0.5 km MRMS low-level rotation!
"""
import json, math
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from shapely.geometry import Polygon, LineString, Point
from shapely.ops import unary_union

CACHE = Path("/workspace/tornado-research/torcast_v2/cache")
PLOTS = Path("/workspace/tornado-research/torcast_v2/plots")
PLOTS.mkdir(parents=True, exist_ok=True)

# Load results & predictions
res = json.loads(Path("/workspace/tornado-research/torcast_v2/results.json").read_text())
p30 = pd.read_parquet(CACHE / "test_preds_v2_30m.parquet")
p30["ts_utc"] = pd.to_datetime(p30["ts_utc_s"], unit="s", utc=True)

# Load state borders & 263-cell grid
states = gpd.read_file("/workspace/tornado-research/phase1/terrain/cb_2023_us_state_500k").to_crs("EPSG:4326")
grid = gpd.read_file("/workspace/tornado-research/phase1/data/grid_cells.geojson").to_crs("EPSG:4326")
dom_4326 = grid.geometry.union_all()
dom_5070 = grid.to_crs("EPSG:5070").geometry.union_all()

# Load March 15 2025 NWS polygons
nws_m15 = gpd.read_parquet(CACHE / "nws_tor_m15_2025.parquet")
def parse_ts(s): return pd.to_datetime(s.astype(str).str.strip(), format="%Y%m%d%H%M", utc=True, errors="coerce")
nws_m15["ts_iss"] = parse_ts(nws_m15["ISSUED"])
nws_m15["ts_exp"] = parse_ts(nws_m15["EXPIRED"])
nws_m15["ts_init_iss"] = parse_ts(nws_m15["INIT_ISS"])
nws_m15["ts_init_exp"] = parse_ts(nws_m15["INIT_EXP"])
nws_m15["wid"] = nws_m15["VTEC_YR"].astype(str) + "_" + nws_m15["WFO"].astype(str) + "_" + nws_m15["ETN"].astype(str) + "_" + nws_m15["INIT_ISS"].astype(str)
nws_m15_4326 = nws_m15.to_crs("EPSG:4326")

# Load SPC tornadoes
spc = pd.read_parquet(CACHE / "spc_domain_2020_2025.parquet")
spc["ts_utc"] = pd.to_datetime(spc["ts_utc"], utc=True)

# Choose peak 30-min snapshot on March 15, 2025 (18:00Z - 22:00Z): maximize SPC tornadoes in next 30-60 min + active NWS warnings
m15_times = sorted(p30[(p30["ts_utc"] >= "2025-03-15 17:30:00+00:00") & (p30["ts_utc"] <= "2025-03-15 22:00:00+00:00")]["ts_utc"].unique())
best_t = pd.Timestamp("2025-03-15 19:00:00+00:00")
best_score = -1
print("Candidate March 15 2025 snapshots:")
for t in m15_times:
    n_t30 = int(((spc["ts_utc"] >= t) & (spc["ts_utc"] <= t + pd.Timedelta(minutes=30))).sum())
    n_t60 = int(((spc["ts_utc"] >= t) & (spc["ts_utc"] <= t + pd.Timedelta(minutes=60))).sum())
    n_nws = nws_m15[(nws_m15["ts_init_iss"] <= t + pd.Timedelta(minutes=30)) & (nws_m15["ts_init_exp"] >= t)]["wid"].nunique()
    sc = n_t30 * 10 + n_t60 * 3 + n_nws
    print(f"  {t.strftime('%Y-%m-%d %H:%MZ')}: tor_0-30m={n_t30}, tor_0-60m={n_t60}, nws_active={n_nws}")
    if sc > best_score:
        best_score = sc; best_t = t

# Prefer 19:00Z (2:00 PM CDT) if it's close to peak so it directly matches the earlier v1 heatmap!
t_19 = pd.Timestamp("2025-03-15 19:00:00+00:00")
n19_30 = int(((spc["ts_utc"] >= t_19) & (spc["ts_utc"] <= t_19 + pd.Timedelta(minutes=30))).sum())
n19_60 = int(((spc["ts_utc"] >= t_19) & (spc["ts_utc"] <= t_19 + pd.Timedelta(minutes=60))).sum())
if n19_60 >= 5 and n19_30 >= 2:
    T_PLOT = t_19
else:
    T_PLOT = best_t
print(f"\nSelected snapshot: {T_PLOT} ({(T_PLOT - pd.Timedelta(hours=5)).strftime('%I:%M %p CDT')})")

# Load v1 Top-1% footprint for 19:00Z (or nearest hour) from final_test predictions!
v1_blocks_gdf = None
v1_area_km2 = 0.0
v1_n_blocks = 0
v1_path = Path("/workspace/tornado-research/final_test_2024_2025/cache/test_predictions_2024_2025.npz")
if v1_path.exists():
    zv1 = np.load(v1_path, allow_pickle=True)
    # Find hour index matching T_PLOT.floor('1h')
    t_hr = T_PLOT.floor("1h")
    hrs_u = zv1["test_hours_utc"]
    # check resolution
    t_ns = int(t_hr.value)
    t_us = t_ns // 1000
    t_s = t_ns // 10**9
    if hrs_u[0] > 10**16: idx_arr = np.where(hrs_u == t_ns)[0]
    elif hrs_u[0] > 10**13: idx_arr = np.where(hrs_u == t_us)[0]
    else: idx_arr = np.where(hrs_u == t_s)[0]
    # Try keys for 1-2h probability
    p_key = next((k for k in ["y_1_2h_P4_4_plus_ALL_raw_physics_iso", "y_1_2h_P4_0_repro_P3_champion_iso"] if k in zv1.files), None)
    if len(idx_arr) and p_key:
        pv1 = zv1[p_key][int(idx_arr[0])]
        # Threshold for Top 1% across 2024-2025 blind test (0.00036 = 0.036% from parent context!)
        mask_v1 = pv1 >= 0.00036
        v1_blocks_gdf = grid[mask_v1].copy()
        v1_n_blocks = int(mask_v1.sum())
        v1_area_km2 = v1_n_blocks * 1600.0
        print(f"Loaded v1 ({p_key}) at {t_hr}: {v1_n_blocks}/263 blocks ({v1_area_km2:,.0f} km2)")
    else:
        print("v1 keys available:", zv1.files)

# Load TorCast v2 cones at T_PLOT
snap = p30[p30["ts_utc"] == T_PLOT].copy().reset_index(drop=True)
# Choose operating threshold: max_csi threshold (or top-N cones so it's crystal sharp!)
op_max_csi = res["horizons"]["30m"]["operating_points"]["max_csi"]
op_match_area = res["horizons"]["30m"]["operating_points"]["matched_nws_area"]
thr_csi = op_max_csi["thr_raw"]
# Show TWO tiers of v2 cones: Tier A (high-confidence Max-CSI!) and Tier B (matched-area watch-cone!)
def make_cone_poly(row, w0=6.0, w1=9.0):
    lat, lon, ux, uy, L = row["anchor_lat"], row["anchor_lon"], row["ux"], row["uy"], row["L_30"]
    px, py = -uy, ux; cos_l = math.cos(math.radians(lat))
    pts = [(-5.0, -w0), (0.0, -w0), (L, -w1), (L, w1), (0.0, w0), (-5.0, w0)]
    return Polygon([(lon + (s*ux + c*px)/(111.320*cos_l), lat + (s*uy + c*py)/111.132) for s, c in pts])

snap_hi = snap[snap["p_m4_raw"] >= thr_csi].copy()
snap_med = snap[(snap["p_m4_raw"] >= op_match_area["thr_raw"]) & (snap["p_m4_raw"] < thr_csi)].copy()
# If too few cones at thr_csi on this single snapshot, also show top 12 cones clearly
cones_hi = gpd.GeoDataFrame(snap_hi, geometry=[make_cone_poly(r) for _, r in snap_hi.iterrows()], crs="EPSG:4326") if len(snap_hi) else gpd.GeoDataFrame(columns=["geometry"], crs="EPSG:4326")
cones_med = gpd.GeoDataFrame(snap_med, geometry=[make_cone_poly(r) for _, r in snap_med.iterrows()], crs="EPSG:4326") if len(snap_med) else gpd.GeoDataFrame(columns=["geometry"], crs="EPSG:4326")

v2_hi_area = float(cones_hi.to_crs("EPSG:5070").geometry.union_all().intersection(dom_5070).area / 1e6) if len(cones_hi) else 0.0
v2_all_area = float(pd.concat([cones_hi, cones_med]).to_crs("EPSG:5070").geometry.union_all().intersection(dom_5070).area / 1e6) if (len(cones_hi)+len(cones_med)) else 0.0

# Active NWS Tornado Warnings overlapping [T_PLOT, T_PLOT + 30 min]
nws_act_rows = nws_m15_4326[
    (nws_m15_4326["ts_init_iss"] <= T_PLOT + pd.Timedelta(minutes=30)) &
    (nws_m15_4326["ts_init_exp"] >= T_PLOT) &
    (nws_m15_4326["STATUS"] == "NEW")
].copy()
nws_act_area = float(nws_act_rows.to_crs("EPSG:5070").geometry.union_all().intersection(dom_5070).area / 1e6) if len(nws_act_rows) else 0.0

# Actual SPC tornadoes in [T_PLOT, T_PLOT + 30 min] and [T_PLOT + 30, T_PLOT + 60 min]
tor_0_30 = spc[(spc["ts_utc"] >= T_PLOT) & (spc["ts_utc"] <= T_PLOT + pd.Timedelta(minutes=30))].copy()
tor_30_60 = spc[(spc["ts_utc"] > T_PLOT + pd.Timedelta(minutes=30)) & (spc["ts_utc"] <= T_PLOT + pd.Timedelta(minutes=60))].copy()
print(f"Snapshot stats: v2_hi={len(cones_hi)} cones ({v2_hi_area:,.0f} km2), v2_med={len(cones_med)} cones (union {v2_all_area:,.0f} km2), "
      f"NWS={len(nws_act_rows)} warnings ({nws_act_area:,.0f} km2), tor 0-30m={len(tor_0_30)}, tor 30-60m={len(tor_30_60)}")

# Load matching MRMS ll30 raster for subtle background radar context!
mrms_path = Path(f"/workspace/tornado-research/final_test_2024_2025/cache/mrms_pix/MRMS_RotationTrack30min_00.50_{T_PLOT.strftime('%Y%m%d-%H%M%S')}.npz")
mrms_sub = None
if mrms_path.exists():
    z = np.load(mrms_path)
    R0, R1, C0, C1 = 380, 2081, 840, 3241
    a = z["crop"][R0:R1, C0:C1]
    mrms_sub = np.where(a >= 4.0, a, np.nan)
    lat0_s = 39.5025 - R0 * 0.005
    lon0_s = (262.9975 - 360.0) + C0 * 0.005
    ext = [lon0_s, lon0_s + (C1 - C0) * 0.005, lat0_s - (R1 - R0) * 0.005, lat0_s]

# --- PLOT (phone-readable dark theme!) ---
BG = "#0b101b"
PANEL = "#0e1525"
BORDER = "#3b4c6b"
TEXT = "#f1f5f9"
MUTED = "#94a3b8"

fig, axes = plt.subplots(1, 2, figsize=(15.5, 7.8), facecolor=BG)
fig.subplots_adjust(left=0.03, right=0.97, top=0.825, bottom=0.145, wspace=0.04)

# Zoom bounds: MS/AL/TN core domain
xlim = (-91.9, -81.4)
ylim = (29.8, 37.1)
cdt_str = (T_PLOT - pd.Timedelta(hours=5)).strftime("%I:%M %p CDT")

for ax in axes:
    ax.set_facecolor(PANEL)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect(1.0 / math.cos(math.radians(33.3)))
    ax.tick_params(colors=MUTED, labelsize=8.5)
    for sp in ax.spines.values():
        sp.set_edgecolor("#27344a")
    # Domain outline
    gpd.GeoSeries([dom_4326], crs="EPSG:4326").boundary.plot(ax=ax, color="#475569", linewidth=0.6, alpha=0.45, zorder=2)
    states.boundary.plot(ax=ax, color=BORDER, linewidth=1.0, zorder=3)
    if mrms_sub is not None:
        ax.imshow(mrms_sub, extent=ext, origin="upper", cmap="magma", vmin=4, vmax=18, alpha=0.45, zorder=1, interpolation="nearest")

def plot_tors(ax):
    for grp, ls, lbl_c in [(tor_0_30, "-", "#00f5ff"), (tor_30_60, ":", "#38bdf8")]:
        for _, r in grp.iterrows():
            has_end = pd.notna(r["elat"]) and pd.notna(r["elon"]) and r["elat"] != 0 and (abs(r["elat"]-r["slat"])>1e-4 or abs(r["elon"]-r["slon"])>1e-4)
            if has_end:
                ax.plot([r["slon"], r["elon"]], [r["slat"], r["elat"]], color=lbl_c, lw=3.0, ls=ls, zorder=9)
            ax.scatter([r["slon"]], [r["slat"]], s=70, color=lbl_c, edgecolor="#001a22", lw=0.9, zorder=10)

# LEFT PANEL: Old TorCast v1 40x40 km Top-1% Corridor
ax0 = axes[0]
if v1_blocks_gdf is not None and len(v1_blocks_gdf):
    v1_blocks_gdf.plot(ax=ax0, facecolor="#ef4444", edgecolor="#fca5a5", alpha=0.42, linewidth=0.4, zorder=4)
plot_tors(ax0)
v1_title_area = f"{v1_area_km2:,.0f} km² ({v1_n_blocks}/263 blocks)" if v1_n_blocks else "Broad 40 km corridor"
ax0.set_title(f"Old TorCast v1 (1–2 hr Top 1% Grid)\n{v1_title_area}  •  Watch-Sized Blob",
              color=TEXT, fontsize=12.5, fontweight="bold", pad=10)

# RIGHT PANEL: TorCast v2 Tight Storm Cones vs Official NWS Warnings
ax1 = axes[1]
if len(cones_med):
    cones_med.plot(ax=ax1, facecolor="#f97316", edgecolor="#fdba74", alpha=0.38, linewidth=0.8, zorder=5)
if len(cones_hi):
    cones_hi.plot(ax=ax1, facecolor="#ef4444", edgecolor="#fecaca", alpha=0.72, linewidth=1.2, zorder=6)
if len(nws_act_rows):
    nws_act_rows.boundary.plot(ax=ax1, color="#facc15", linestyle="--", linewidth=1.7, zorder=8)
plot_tors(ax1)
shrink_pct = (1.0 - v2_hi_area / v1_area_km2) * 100 if v1_area_km2 > 0 else 0.0
ax1.set_title(f"TorCast v2 Phase 1 (0–30 min Storm Cones)\nMax-CSI: {v2_hi_area:,.0f} km² ({len(cones_hi)} cones, -{shrink_pct:.1f}% vs v1)  •  NWS: {nws_act_area:,.0f} km²",
              color=TEXT, fontsize=12.5, fontweight="bold", pad=10)

# City reference labels
for ax in axes:
    ax.set_xlabel("Longitude (°W)", color=MUTED, fontsize=8.5)
    ax.set_ylabel("Latitude (°N)", color=MUTED, fontsize=8.5)
    ax.label_outer()
for name, lo, la in [("Memphis", -90.05, 35.15), ("Nashville", -86.78, 36.16), ("Jackson", -90.18, 32.30),
                     ("Birmingham", -86.81, 33.52), ("Huntsville", -86.59, 34.73), ("Montgomery", -86.30, 32.37)]:
    for ax in axes:
        ax.text(lo, la, name, color="#cbd5e1", fontsize=7.5, ha="center", va="bottom", zorder=11,
                bbox=dict(boxstyle="round,pad=0.12", fc="#0b101b", ec="none", alpha=0.55))

# Header & footer
fig.suptitle(f"March 15, 2025 Outbreak ({cdt_str} / {T_PLOT.strftime('%H:%MZ')})  —  TorCast v1 Corridor vs TorCast v2 Storm Cones vs NWS Warnings",
             color=TEXT, fontsize=14.5, fontweight="bold", y=0.963)
fig.text(0.5, 0.913,
         f"Actual SPC tornadoes in next 30 min: {len(tor_0_30)}  |  Next 30–60 min: {len(tor_30_60)}  |  "
         f"Active NWS TO.W polygons in window: {len(nws_act_rows)}  |  MRMS 0–2 km rotation background (30-min swath)",
         color=MUTED, fontsize=10.5, ha="center")

# Shared legend
handles = [
    mpatches.Patch(facecolor="#ef4444", edgecolor="#fca5a5", alpha=0.45, label=f"v1 Top-1% 40×40 km Grid ({v1_n_blocks} blocks)"),
    mpatches.Patch(facecolor="#ef4444", edgecolor="#fecaca", alpha=0.72, label=f"v2 Max-CSI 0–30 min Cone ({len(cones_hi)} active)"),
        Line2D([0], [0], color="#facc15", lw=2.0, ls="--", label=f"Official NWS TO.W ({len(nws_act_rows)} active)"),
    Line2D([0], [0], color="#00f5ff", lw=3.0, marker="o", ms=6, label=f"SPC Tornado Track 0–30 min ({len(tor_0_30)})"),
    Line2D([0], [0], color="#38bdf8", lw=2.5, ls=":", marker="o", ms=5, label=f"SPC Tornado Track 30–60 min ({len(tor_30_60)})"),
]
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=True, facecolor="#111827", edgecolor="#334155",
           labelcolor=TEXT, fontsize=9.5, bbox_to_anchor=(0.5, 0.015))

out_png = PLOTS / "v2_vs_nws_20250315.png"
fig.savefig(out_png, dpi=180, facecolor=BG)
plt.close(fig)
print(f"Saved {out_png} ({out_png.stat().st_size/1024:.0f} KB)")
