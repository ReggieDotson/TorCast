"""
Step 4: Generate publication-grade dark-theme comparison plots for TorCast v2 Phase 2:
  1) plots/v2_phase2_vs_nws_20250315.png
  2) plots/v2_phase2_vs_nws_curves.png
"""
import json, math
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Polygon, Point
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.gridspec import GridSpec

CACHE_P2 = Path('/workspace/tornado-research/torcast_v2_phase2/cache')
CACHE_V2 = Path('/workspace/tornado-research/torcast_v2/cache')
PLOT_DIR = Path('/workspace/tornado-research/torcast_v2_phase2/plots')
PLOT_DIR.mkdir(parents=True, exist_ok=True)

BG = '#0b1018'
PANEL = '#111824'
GRID = '#233044'
FG = '#e6edf6'
MUTED = '#93a4bc'
CYAN = '#22d3ee'
AMBER = '#f59e0b'
RED = '#f43f5e'
GREEN = '#10b981'
PURPLE = '#a78bfa'

def make_cone_xy(lat, lon, ux, uy, L_km, w0, w1, back_km=4.0):
    px, py = -uy, ux
    cl = 111.132
    cn = 111.320 * math.cos(math.radians(lat))
    pts = [
        (-back_km * ux - w0 * px, -back_km * uy - w0 * py),
        (L_km * ux - w1 * px, L_km * uy - w1 * py),
        (L_km * ux + w1 * px, L_km * uy + w1 * py),
        (-back_km * ux + w0 * px, -back_km * uy + w0 * py),
    ]
    xs = [lon + x / cn for x, y in pts] + [lon + pts[0][0] / cn]
    ys = [lat + y / cl for x, y in pts] + [lat + pts[0][1] / cl]
    return xs, ys

def plot_march15(results):
    p2 = pd.read_parquet(CACHE_P2 / 'test_preds_p2.parquet')
    p1 = pd.read_parquet(CACHE_V2 / 'test_preds_v2_30m.parquet')
    nws = gpd.read_parquet(CACHE_V2 / 'nws_tor_polygons_2024_2025.parquet')
    if nws.crs is None:
        nws = nws.set_crs('EPSG:4326')
    else:
        nws = nws.to_crs('EPSG:4326')
    spc = pd.read_parquet(CACHE_V2 / 'spc_domain_2020_2025.parquet')
    spc['ts_utc'] = pd.to_datetime(spc['ts_utc'], utc=True)
    with open(CACHE_P2 / 'dataset_manifest.json') as f:
        man = json.load(f)

    # Load US state boundaries for crisp geographic context
    states = gpd.read_file('/workspace/tornado-research/phase1/terrain/cb_2023_us_state_500k/cb_2023_us_state_500k.shp').to_crs('EPSG:4326')

    # Focus window: March 15, 2025 19:30Z - 21:30Z (2:30 PM - 4:30 PM CDT) — peak MS/AL long-track outbreak!
    t_a = pd.Timestamp('2025-03-15 19:30:00', tz='UTC').timestamp()
    t_b = pd.Timestamp('2025-03-15 21:30:00', tz='UTC').timestamp()
    ts_a, ts_b = pd.Timestamp(t_a, unit='s', tz='UTC'), pd.Timestamp(t_b, unit='s', tz='UTC')

    nws['ts_ii'] = pd.to_datetime(nws['ts_init_issue'], utc=True)
    nws['uid'] = list(zip(nws['VTEC_YR'], nws['WFO'], nws['ETN'], nws['INIT_ISS']))
    nws_w = nws[(nws['ts_ii'] >= ts_a) & (nws['ts_ii'] <= ts_b) & (nws['STATUS'] == 'NEW')].drop_duplicates('uid')

    # Phase 1 cones at Max-CSI threshold in same 2-hr window
    p1_thr = results.get('phase1_same_205', {}).get('max_csi', {}).get('thr', 0.015)
    p1_w = p1[(p1['ts_utc_s'] >= t_a) & (p1['ts_utc_s'] <= t_b) & (p1['p_m4_iso'] >= p1_thr)]

    # Phase 2 cones at Max-CSI threshold (deduped to 1 cone per ~10 min per track for crisp visual clarity)
    p2_thr = results['head_to_head']['y_pre30_m6']['max_csi']['thr']
    p2_w = p2[(p2['ts_utc_s'] >= t_a) & (p2['ts_utc_s'] <= t_b) & (p2['p_y_pre30_m6_iso'] >= p2_thr)].copy()
    p2_w['bin10'] = (p2_w['ts_utc_s'] // 600).astype(int)
    p2_w = p2_w.sort_values('p_y_pre30_m6_iso', ascending=False).drop_duplicates(['track_id', 'bin10'])

    # Actual SPC tornado tracks starting or active in [19:30, 22:00Z]
    spc_w = spc[(spc['ts_utc'] >= ts_a) & (spc['ts_utc'] <= pd.Timestamp('2025-03-15 22:00:00', tz='UTC'))].copy()

    # Two side-by-side panels: LEFT = Phase 1 vs NWS | RIGHT = Phase 2 (NEXRAD 5-min) vs NWS
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 7.6), facecolor=BG)
    xlim, ylim = (-90.8, -85.8), (31.3, 35.1)

    for ax, title, mode in [
        (axes[0], 'TorCast v2 Phase 1 (30-min MRMS Swaths)\nvs. Official NWS TO.W — Mar 15, 2025 (2:30–4:30 PM CDT)', 'p1'),
        (axes[1], 'TorCast v2 Phase 2 (3.5-min NEXRAD Level-II + GLM)\nvs. Official NWS TO.W — Mar 15, 2025 (2:30–4:30 PM CDT)', 'p2'),
    ]:
        ax.set_facecolor(PANEL)
        states.boundary.plot(ax=ax, color='#3a4d66', linewidth=1.1, zorder=1)

        # WSR-88D 150 km rings
        for rn in ['KDGX', 'KGWX', 'KBMX', 'KHTX']:
            rlat, rlon = man['radars'][rn]
            circ = plt.Circle((rlon, rlat), 150.0 / 111.1, fill=False, edgecolor='#2d4059', linestyle='--', linewidth=0.9, zorder=2)
            ax.add_patch(circ)
            ax.plot(rlon, rlat, marker='^', color='#64748b', markersize=6, zorder=6)
            ax.text(rlon, rlat - 0.14, rn, color='#7c90aa', fontsize=7.5, ha='center', va='top', fontweight='bold', zorder=6)

        # Official NWS TO.W polygons
        for geom in nws_w.geometry:
            if geom is None or geom.is_empty: continue
            polys = [geom] if geom.geom_type == 'Polygon' else list(getattr(geom, 'geoms', []))
            for pg in polys:
                x, y = pg.exterior.xy
                ax.fill(x, y, facecolor=AMBER, alpha=0.14, edgecolor=AMBER, linewidth=1.1, zorder=3)

        # Model cones
        if mode == 'p1':
            for r in p1_w.itertuples():
                xs, ys = make_cone_xy(r.anchor_lat, r.anchor_lon, r.ux, r.uy, float(min(r.L_30, 58.0)), 6.0, 9.0, 4.0)
                ax.fill(xs, ys, facecolor=PURPLE, alpha=0.14, edgecolor=PURPLE, linewidth=0.9, zorder=4)
        else:
            for r in p2_w.itertuples():
                xs, ys = make_cone_xy(r.lat, r.lon, r.ux, r.uy, float(r.L_30), 5.0, 8.0, 4.0)
                ax.fill(xs, ys, facecolor=CYAN, alpha=0.18, edgecolor=CYAN, linewidth=0.95, zorder=4)

        # Actual SPC tornado tracks
        for r in spc_w.itertuples():
            el = r.elat if (np.isfinite(r.elat) and r.elat > 20) else r.slat
            en = r.elon if (np.isfinite(r.elon) and r.elon < -70) else r.slon
            lw = 2.6 if r.mag >= 2 else 1.8
            ax.plot([r.slon, en], [r.slat, el], color=RED, linewidth=lw, zorder=7, solid_capstyle='round')
            ax.scatter([r.slon], [r.slat], s=26 if r.mag >= 2 else 16, facecolor='#fff1f2', edgecolor=RED, linewidth=1.0, zorder=8)

        ax.set_xlim(xlim); ax.set_ylim(ylim)
        ax.set_aspect(1.0 / math.cos(math.radians(33.2)))
        ax.tick_params(colors=MUTED, labelsize=8.5)
        for sp_k in ax.spines.values():
            sp_k.set_color('#2d3f57')
        ax.set_xlabel('Longitude (°W)', color=MUTED, fontsize=9.5)
        ax.set_ylabel('Latitude (°N)' if mode == 'p1' else '', color=MUTED, fontsize=9.5)
        ax.set_title(title, color=FG, fontsize=11.5, fontweight='bold', pad=10)
        n_txt = f"NWS TO.W: {len(nws_w)} polygons | P1 cones: {len(p1_w)}" if mode == 'p1' else f"NWS TO.W: {len(nws_w)} polygons | P2 active cones (10m binned): {len(p2_w)}"
        ax.text(0.02, 0.025, n_txt, transform=ax.transAxes, color=FG, fontsize=8.3,
                bbox=dict(boxstyle='round,pad=0.35', facecolor='#0b1018', edgecolor='#2d3f57', alpha=0.88), zorder=10)

    # Shared legend at bottom
    handles = [
        mpatches.Patch(facecolor=AMBER, edgecolor=AMBER, alpha=0.35, label='Official NWS TO.W Polygon'),
        mpatches.Patch(facecolor=PURPLE, edgecolor=PURPLE, alpha=0.40, label='TorCast v2 Phase 1 Cone (30-min MRMS)'),
        mpatches.Patch(facecolor=CYAN, edgecolor=CYAN, alpha=0.45, label='TorCast v2 Phase 2 Cone (NEXRAD Level-II + GLM)'),
        Line2D([0], [0], color=RED, lw=2.5, marker='o', markerfacecolor='#fff1f2', markersize=5, label='Actual SPC Tornado Track & Touchdown'),
        Line2D([0], [0], color='#64748b', lw=1.0, ls='--', marker='^', markersize=5, label='WSR-88D Radar & 150 km Range Ring'),
    ]
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=True, facecolor=PANEL, edgecolor='#2d3f57',
               labelcolor=FG, fontsize=9.2, bbox_to_anchor=(0.5, 0.015))
    fig.suptitle('March 15, 2025 MS/AL Tornado Outbreak — Live Couplet Anchoring Closes Stale Swath Lag',
                 color=FG, fontsize=14, fontweight='bold', y=0.975)
    plt.tight_layout(rect=[0.01, 0.09, 0.99, 0.94])
    out_p = PLOT_DIR / 'v2_phase2_vs_nws_20250315.png'
    fig.savefig(out_p, dpi=180, facecolor=BG)
    plt.close(fig)
    print("Saved", out_p)

def plot_curves(results):
    fig = plt.figure(figsize=(16.5, 5.7), facecolor=BG)
    gs = GridSpec(1, 3, width_ratios=[1.12, 1.05, 1.0], wspace=0.28)

    nws_pt = results['nws_benchmark']['touchdown_point']
    nws_tk = results['nws_benchmark']['track']
    nws_in = results['nws_benchmark']['touchdown_point_init_only']

    # --- Panel A: Roebber Performance Diagram (POD vs Success Ratio 1 - FAR) ---
    ax1 = fig.add_subplot(gs[0], facecolor=PANEL)
    sr_g = np.linspace(0.02, 1.0, 200)
    pod_g = np.linspace(0.02, 1.0, 200)
    SR, POD = np.meshgrid(sr_g, pod_g)
    CSI = 1.0 / (1.0 / SR + 1.0 / POD - 1.0)
    cs = ax1.contour(SR, POD, CSI, levels=[0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6], colors='#334760', linewidths=0.9, linestyles='--')
    ax1.clabel(cs, fmt='%.2f', fontsize=7.5, colors='#8fa3bd', inline=True)
    # Bias diagonals
    for b in [0.5, 1.0, 1.5, 2.5]:
        xs = np.linspace(0, 1, 100)
        ys = np.clip(b * xs, 0, 1)
        ax1.plot(xs, ys, color='#223044', lw=0.7, ls=':')

    # Curves
    def plot_sw(sw, col, lbl, ls='-', lw=2.2):
        srs = [1.0 - d['far_ep_pt'] for d in sw]
        pods = [d['pod_pt'] for d in sw]
        ord_i = np.argsort(pods)
        ax1.plot([srs[i] for i in ord_i], [pods[i] for i in ord_i], color=col, lw=lw, ls=ls, label=lbl, zorder=4)

    plot_sw(results['phase1_same_205']['sweep'], PURPLE, 'TorCast v2 P1 (30m MRMS)', ls='--', lw=2.0)
    plot_sw(results['head_to_head']['y_pre30_m6']['sweep'], CYAN, 'TorCast v2 P2 (0–30m Pre-TD)', lw=2.5)
    plot_sw(results['head_to_head']['y_any30_m6']['sweep'], GREEN, 'TorCast v2 P2 (0–30m Any/Track)', lw=2.0)
    plot_sw(results['head_to_head']['y_pre45_m6']['sweep'], '#60a5fa', 'TorCast v2 P2 (0–45m Bridge)', ls='-.', lw=1.9)

    # Max CSI marker for P2 pre30
    mc = results['head_to_head']['y_pre30_m6']['max_csi']
    ax1.scatter([1 - mc['far_ep_pt']], [mc['pod_pt']], s=110, color=CYAN, edgecolor='white', linewidth=1.2, zorder=8)
    # Official NWS markers
    ax1.scatter([1 - nws_pt['far']], [nws_pt['pod']], s=160, marker='*', color=AMBER, edgecolor='white', linewidth=0.9, zorder=9, label=f"NWS TO.W (TD pt, CSI={nws_pt['csi']:.3f})")
    ax1.scatter([1 - nws_in['far']], [nws_in['pod']], s=95, marker='D', color=AMBER, edgecolor='#0b1018', linewidth=0.9, zorder=9, label=f"NWS TO.W (init only, CSI={nws_in['csi']:.3f})")
    ax1.scatter([1 - nws_tk['far']], [nws_tk['pod']], s=120, marker='P', color='#fb923c', edgecolor='white', linewidth=0.8, zorder=9, label=f"NWS TO.W (track, CSI={nws_tk['csi']:.3f})")

    ax1.set_xlim(0.0, 0.85); ax1.set_ylim(0.0, 1.0)
    ax1.set_xlabel('Success Ratio (1 − FAR)', color=FG, fontsize=10)
    ax1.set_ylabel('Probability of Detection (POD)', color=FG, fontsize=10)
    ax1.set_title('A. Performance Diagram (CSI Contours)\nLocked 2024–2025 Test (205 Tornadoes)', color=FG, fontsize=11, fontweight='bold', pad=8)
    ax1.tick_params(colors=MUTED, labelsize=8.5)
    for sp in ax1.spines.values(): sp.set_color('#2d3f57')
    ax1.legend(loc='lower right', fontsize=7.0, facecolor='#0b1018', edgecolor='#2d3f57', labelcolor=FG)

    # --- Panel B: Warned Area (km^2-hr) vs POD ---
    ax2 = fig.add_subplot(gs[1], facecolor=PANEL)
    ax2.grid(color=GRID, lw=0.6, alpha=0.8)
    def plot_area(sw, col, lbl, ls='-', lw=2.2):
        xs = [d['km2_hr'] / 1000.0 for d in sw]
        ys = [100.0 * d['pod_pt'] for d in sw]
        ord_i = np.argsort(xs)
        ax2.plot([xs[i] for i in ord_i], [ys[i] for i in ord_i], color=col, lw=lw, ls=ls, label=lbl, zorder=4)

    plot_area(results['phase1_same_205']['sweep'], PURPLE, 'TorCast v2 P1 (30m MRMS)', ls='--', lw=2.0)
    plot_area(results['head_to_head']['y_pre30_m6']['sweep'], CYAN, 'TorCast v2 P2 (0–30m Pre-TD)', lw=2.5)
    plot_area(results['head_to_head']['y_any30_m6']['sweep'], GREEN, 'TorCast v2 P2 (0–30m Any/Track)', lw=2.0)
    plot_area(results['head_to_head']['y_pre45_m6']['sweep'], '#60a5fa', 'TorCast v2 P2 (0–45m Bridge)', ls='-.', lw=1.9)

    nws_x = nws_pt['init_poly_km2_hr'] / 1000.0
    ax2.axvline(nws_x, color=AMBER, ls=':', lw=1.3, alpha=0.8)
    ax2.scatter([nws_x], [100.0 * nws_pt['pod']], s=170, marker='*', color=AMBER, edgecolor='white', lw=0.9, zorder=9, label='NWS TO.W (init-poly area)')
    ax2.scatter([nws_x], [100.0 * nws_pt['pod_pre_touchdown']], s=90, marker='v', color=AMBER, edgecolor='#0b1018', lw=0.8, zorder=9, label='NWS TO.W (strict pre-TD POD)')
    ax2.set_xlim(0, max(nws_x * 2.4, 650))
    ax2.set_ylim(0, 100)
    ax2.set_xlabel('Total Warned Area-Time (thousands km²-hr)', color=FG, fontsize=10)
    ax2.set_ylabel('Touchdown POD (%)', color=FG, fontsize=10)
    ax2.set_title('B. Warned Footprint vs. Tornado Capture\nSame 160 Monitored Hours (16.7M km²-hr)', color=FG, fontsize=11, fontweight='bold', pad=8)
    ax2.tick_params(colors=MUTED, labelsize=8.5)
    for sp in ax2.spines.values(): sp.set_color('#2d3f57')
    ax2.legend(loc='lower right', fontsize=7.2, facecolor='#0b1018', edgecolor='#2d3f57', labelcolor=FG)

    # --- Panel C: Strictly Pre-Touchdown Lead Time Distribution ---
    ax3 = fig.add_subplot(gs[2], facecolor=PANEL)
    ax3.grid(color=GRID, lw=0.6, alpha=0.8, axis='y')
    nws_leads = np.array(nws_pt['leads_pre_list'])
    p2_leads = np.array(results['head_to_head']['y_pre30_m6']['max_csi'].get('leads_pre_list', []))
    p2_45_leads = np.array(results['head_to_head']['y_pre45_m6']['max_csi'].get('leads_pre_list', []))
    bins = np.arange(0, 50, 5)
    if len(nws_leads):
        ax3.hist(np.clip(nws_leads, 0, 49.9), bins=bins, density=True, color=AMBER, alpha=0.40, edgecolor=AMBER, lw=1.2,
                 label=f"NWS TO.W (n={len(nws_leads)}, med={np.median(nws_leads):.1f}m)")
    if len(p2_leads):
        ax3.hist(np.clip(p2_leads, 0, 49.9), bins=bins, density=True, color=CYAN, alpha=0.40, edgecolor=CYAN, lw=1.2,
                 label=f"P2 0–30m MaxCSI (n={len(p2_leads)}, med={np.median(p2_leads):.1f}m)")
    if len(p2_45_leads):
        ax3.hist(np.clip(p2_45_leads, 0, 49.9), bins=bins, density=True, color='#60a5fa', histtype='step', lw=2.0,
                 label=f"P2 0–45m Bridge (n={len(p2_45_leads)}, med={np.median(p2_45_leads):.1f}m)")
    ax3.set_xlabel('Strictly Pre-Touchdown Lead Time (min)', color=FG, fontsize=10)
    ax3.set_ylabel('Density', color=FG, fontsize=10)
    ax3.set_title('C. Pre-Touchdown Lead Time Distribution\n(Excludes Post-Touchdown Detections)', color=FG, fontsize=11, fontweight='bold', pad=8)
    ax3.tick_params(colors=MUTED, labelsize=8.5)
    for sp in ax3.spines.values(): sp.set_color('#2d3f57')
    ax3.set_ylim(0, 0.069)
    ax3.legend(loc='upper left', fontsize=7.4, facecolor='#0b1018', edgecolor='#2d3f57', labelcolor=FG)

    fig.suptitle('TorCast v2 Phase 2 vs. Phase 1 vs. Official NWS Tornado Warnings (Locked 2024–2025 Blind Test)',
                 color=FG, fontsize=13.5, fontweight='bold', y=0.985)
    plt.subplots_adjust(left=0.055, right=0.985, bottom=0.125, top=0.84, wspace=0.28)
    out_p = PLOT_DIR / 'v2_phase2_vs_nws_curves.png'
    fig.savefig(out_p, dpi=180, facecolor=BG)
    plt.close(fig)
    print("Saved", out_p)

def main():
    with open('/workspace/tornado-research/torcast_v2_phase2/results.json') as f:
        results = json.load(f)
    plot_march15(results)
    plot_curves(results)

if __name__ == '__main__':
    main()
