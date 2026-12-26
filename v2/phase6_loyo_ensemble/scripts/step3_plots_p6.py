"""
TorCast v2 Phase 6 — Step 3:
  Generate two crisp, dark-theme, publication-grade plots under plots/:
    1. v2_phase6_vs_nws_breakthrough.png
       (A) Phase 1 -> Phase 6 Episode CSI & FAR progression vs NWS Init (0.378) & NWS Union (0.456)
       (B) Roebber Performance Diagram with CSI contours & Frequency Bias diagonals
       (C) Per-Day CSI & EF2+ Capture across the 11 tornadic blind-test days (P6 vs NWS Init & Union)
       (D) 10-min Union Area-Time, Median Union Footprint & Episode Count
    2. v2_phase6_outbreak_maps.png
       2x2 side-by-side map on two contrasting blind-test outbreaks:
         Top:    2025-03-15 (Supercell / Mixed Outbreak)
         Bottom: 2025-04-03 (QLCS / Multi-Cell Outbreak)
       Comparing Phase 6 Headline (LOYO-Frozen) vs Official NWS TO.W Polygons & SPC Tornado Tracks.
"""
import json, pickle, warnings
from pathlib import Path
warnings.filterwarnings('ignore')

import numpy as np
import geopandas as gpd
from shapely.ops import unary_union
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

P6_DIR = Path('/workspace/tornado-research/torcast_v2_phase6')
P6_CACHE = P6_DIR / 'cache'
PLOTS_DIR = P6_DIR / 'plots'
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

BG = '#0d1117'
PANEL = '#161b22'
GRID = '#30363d'
TXT = '#e6edf3'
SUB = '#8b949e'
CYAN = '#58a6ff'
GREEN = '#3fb950'
ORANGE = '#f0883e'
RED = '#f85149'
GOLD = '#e3b341'
PURPLE = '#bc8cff'
TEAL = '#39c5cf'


def style_ax(ax):
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=TXT, labelsize=8.8)
    for sp in ax.spines.values():
        sp.set_color(GRID)
        sp.set_linewidth(0.85)
    ax.grid(True, color=GRID, linewidth=0.5, alpha=0.45)
    ax.xaxis.label.set_color(TXT)
    ax.yaxis.label.set_color(TXT)
    ax.title.set_color(TXT)


def make_breakthrough_plot(s1, s2):
    fig = plt.figure(figsize=(20.0, 12.2), facecolor=BG)
    gs = GridSpec(2, 2, figure=fig, left=0.068, right=0.968, top=0.875, bottom=0.082,
                  wspace=0.25, hspace=0.35)

    ts = s2['test_systems_loyo_frozen']
    nws_u = s2['nws_reference']['union']
    nws_i = s2['nws_reference']['init']
    hw = ts['P6_Headline']
    cmp_ = ts['P6_Compact_NWS1200']
    p5m = ts['P5_Meta_P5P3_SVS']
    p4c = ts['P4_P3_SVS_cmp']
    p3b = ts['P3_S5f_frozen']
    has_ch = 'P6_UnionChallenger' in ts

    # ============================================================
    # PANEL A: Phase 1 -> Phase 6 Episode CSI & FAR Progression
    # ============================================================
    axA = fig.add_subplot(gs[0, 0])
    style_ax(axA)

    names = ['P1\n(Base)', 'P2\n(S0)', 'P3\n(S5f)', 'P4\n(P3+SVS)', 'P5\n(Meta)', 'P6\n(Compact)', 'P6\n(Headline)']
    csis  = [0.072, 0.2439, p3b['csi_ep_pt'], p4c['csi_ep_pt'], p5m['csi_ep_pt'], cmp_['csi_ep_pt'], hw['csi_ep_pt']]
    fars  = [0.892, 0.7000, p3b['far_ep_pt'], p4c['far_ep_pt'], p5m['far_ep_pt'], cmp_['far_ep_pt'], hw['far_ep_pt']]
    cols  = ['#6e7681', '#8b949e', CYAN, TEAL, PURPLE, ORANGE, GREEN]
    if has_ch:
        ch = ts['P6_UnionChallenger']
        names.append('P6\n(Chall.)')
        csis.append(ch['csi_ep_pt'])
        fars.append(ch['far_ep_pt'])
        cols.append(GOLD)

    x = np.arange(len(names))
    bars = axA.bar(x - 0.17, csis, width=0.34, color=cols, edgecolor='#ffffff33', linewidth=0.7, label='Episode CSI', zorder=3)
    axA.axhline(nws_i['csi_ep_pt'], color=GOLD, linestyle='--', linewidth=1.6, zorder=4,
                label=f"NWS Init CSI ({nws_i['csi_ep_pt']:.3f})")
    axA.axhline(nws_u['csi_ep_pt'], color=RED, linestyle='--', linewidth=1.6, zorder=4,
                label=f"NWS Union CSI ({nws_u['csi_ep_pt']:.3f})")
    for xi, cv in zip(x, csis):
        y_lbl = cv + 0.008 if cv < 0.34 else cv - 0.012
        va_lbl = 'bottom' if cv < 0.34 else 'top'
        c_lbl = TXT if cv < 0.34 else '#0d1117'
        bb = dict(boxstyle='round,pad=0.14', fc=BG, ec='none', alpha=0.86) if cv < 0.34 else None
        axA.text(xi - 0.17, y_lbl, f"{cv:.3f}", ha='center', va=va_lbl,
                 fontsize=7.5, color=c_lbl, fontweight='bold', zorder=7, bbox=bb)

    axA2 = axA.twinx()
    axA2.plot(x + 0.17, [f * 100 for f in fars], color='#ff9e64', marker='o', markersize=6.2,
              linewidth=1.9, label='Episode FAR (%)', zorder=5)
    axA2.axhline(nws_i['far_ep_pt'] * 100, color=GOLD, linestyle=':', linewidth=1.1, alpha=0.85)
    axA2.axhline(nws_u['far_ep_pt'] * 100, color=RED, linestyle=':', linewidth=1.1, alpha=0.85)
    far_below = {3, 4, 6, 7}
    for i, (xi, fv) in enumerate(zip(x, fars)):
        dy = -2.8 if i in far_below else 2.2
        va = 'top' if i in far_below else 'bottom'
        dx = 0.05 if i == 5 else 0.0
        axA2.text(xi + 0.17 + dx, fv * 100 + dy, f"{fv*100:.1f}%", ha='center', va=va,
                  fontsize=6.8, color='#ffb88a', zorder=8,
                  bbox=dict(boxstyle='round,pad=0.13', fc=BG, ec='none', alpha=0.86))

    axA.set_xticks(x)
    axA.set_xticklabels(names, fontsize=8.3, color=TXT)
    axA.set_ylim(0, 0.56)
    axA2.set_ylim(28, 102)
    axA.set_ylabel('Episode CSI (Point Touchdown)', fontsize=9.8, fontweight='bold')
    axA2.set_ylabel('Episode FAR (%)', fontsize=9.5, color='#ff9e64', fontweight='bold')
    axA2.tick_params(colors='#ff9e64', labelsize=8.4)
    axA2.spines['right'].set_color('#ff9e64')
    axA2.spines['top'].set_color(GRID)
    axA.set_title('(A) Phase 1 → Phase 6 Progression vs. Official NWS (15-Day Blind Test)',
                  fontsize=11.3, fontweight='bold', pad=10)
    h1, l1 = axA.get_legend_handles_labels()
    h2, l2 = axA2.get_legend_handles_labels()
    axA.legend(h1 + h2, l1 + l2, loc='upper left', fontsize=7.6, facecolor=BG, edgecolor=GRID, labelcolor=TXT, ncol=2)

    # ============================================================
    # PANEL B: Roebber Performance Diagram
    # ============================================================
    axB = fig.add_subplot(gs[0, 1])
    style_ax(axB)

    sr_g = np.linspace(0.05, 1.0, 200)
    pod_g = np.linspace(0.05, 1.0, 200)
    SR, POD = np.meshgrid(sr_g, pod_g)
    CSI = 1.0 / (1.0 / SR + 1.0 / POD - 1.0)
    cs = axB.contour(SR, POD, CSI, levels=[0.1, 0.2, 0.3, 0.35, 0.4, 0.45, 0.5],
                     colors='#484f58', linewidths=0.85, linestyles='--')
    axB.clabel(cs, fmt='CSI %.2f', fontsize=7.3, colors='#8b949e')
    for bias in [0.5, 1.0, 1.5, 2.0, 2.5]:
        xs = np.linspace(0.05, 1.0, 50)
        ys = np.clip(bias * xs, 0, 1.0)
        axB.plot(xs, ys, color='#30363d', linewidth=0.75, linestyle=':')
        lx = 0.90 if bias < 1.0 else min(0.95, 0.95 / bias)
        ly = min(0.96, bias * lx)
        axB.text(lx, ly, f"B={bias:.1f}", fontsize=6.8, color='#6e7681', ha='center', va='bottom')

    pts = [
        ('P2 S0', 1 - 0.7000, 0.5659, '#8b949e', 'o', 70, (-8, -14)),
        ('P3 S5f', 1 - p3b['far_ep_pt'], p3b['pod_pt'], CYAN, 's', 80, (-12, 8)),
        ('P4 P3+SVS', 1 - p4c['far_ep_pt'], p4c['pod_pt'], TEAL, 'D', 82, (14, -26)),
        ('P5 Meta', 1 - p5m['far_ep_pt'], p5m['pod_pt'], PURPLE, '^', 95, (-60, -10)),
        ('P6 Compact', 1 - cmp_['far_ep_pt'], cmp_['pod_pt'], ORANGE, 'v', 105, (9, -11)),
        ('P6 Headline', 1 - hw['far_ep_pt'], hw['pod_pt'], GREEN, '*', 260, (12, -3)),
        ('NWS Init', 1 - nws_i['far_ep_pt'], nws_i['pod_pt'], GOLD, 'P', 140, (10, -5)),
        ('NWS Union', 1 - nws_u['far_ep_pt'], nws_u['pod_pt'], RED, 'X', 150, (-58, 8)),
    ]
    if has_ch:
        ch = ts['P6_UnionChallenger']
        pts.append(('P6 Chall.', 1 - ch['far_ep_pt'], ch['pod_pt'], GOLD, 'h', 125, (-60, 12)))

    for lbl, sx, py, col, mk, sz, off in pts:
        axB.scatter([sx], [py], c=col, marker=mk, s=sz, edgecolors='white', linewidths=0.75, zorder=6)
        use_arr = lbl in ('P4 P3+SVS', 'P5 Meta', 'P6 Chall.')
        kw = dict(arrowprops=dict(arrowstyle='-', color='#8b949e', lw=0.8, shrinkA=0, shrinkB=4)) if use_arr else {}
        axB.annotate(lbl, (sx, py), xytext=off, textcoords='offset points',
                     fontsize=7.9, color=TXT, fontweight='bold' if 'P6' in lbl or 'NWS' in lbl else 'normal',
                     bbox=dict(boxstyle='round,pad=0.18', fc=BG, ec='none', alpha=0.86), **kw)

    axB.set_xlim(0.22, 0.62)
    axB.set_ylim(0.32, 0.98)
    axB.set_xlabel('Success Ratio (1 − FAR)', fontsize=9.8, fontweight='bold')
    axB.set_ylabel('Probability of Detection (TD POD)', fontsize=9.8, fontweight='bold')
    axB.set_title('(B) Roebber Performance Diagram (Upper-Right = Better)',
                  fontsize=11.3, fontweight='bold', pad=10)

    # ============================================================
    # PANEL C: Per-Day CSI & EF2+ Capture (11 Tornadic Test Days)
    # ============================================================
    axC = fig.add_subplot(gs[1, 0])
    style_ax(axC)

    tdays = [r for r in s2['per_day'] if not r['is_non_tor']]
    dlbls = [f"{r['day'][5:]}\n(n={r['n_tor']})" for r in tdays]
    xd = np.arange(len(tdays))
    w = 0.27
    c_hw  = [r['p6_hw']['csi'] for r in tdays]
    c_nwi = [r['nws_i']['csi'] for r in tdays]
    c_nwu = [r['nws_u']['csi'] for r in tdays]

    axC.bar(xd - w, c_hw,  width=w, color=GREEN, edgecolor='#ffffff33', linewidth=0.5, label='P6 Headline (LOYO-Frozen)', zorder=3)
    axC.bar(xd,     c_nwi, width=w, color=GOLD,  edgecolor='#ffffff33', linewidth=0.5, label='NWS Init Poly', zorder=3)
    axC.bar(xd + w, c_nwu, width=w, color=RED,   edgecolor='#ffffff33', linewidth=0.5, label='NWS Union Poly', zorder=3)

    # Annotate EF2+ capture above days that have EF2+ tornadoes
    for i, r in enumerate(tdays):
        if r['n_ef2'] > 0:
            ymax = max(c_hw[i], c_nwi[i], c_nwu[i])
            axC.text(i, ymax + 0.022, f"EF2+ {r['p6_hw']['ef2_hit']}/{r['n_ef2']}",
                     ha='center', va='bottom', fontsize=6.6, color='#9ef0a9', fontweight='bold')

    axC.set_xticks(xd)
    axC.set_xticklabels(dlbls, fontsize=7.9, color=TXT)
    axC.set_ylim(0, 0.92)
    axC.set_ylabel('Daily Episode CSI', fontsize=9.8, fontweight='bold')
    axC.set_title('(C) Per-Day CSI Across All 11 Tornadic Blind-Test Days (w/ P6 EF2+ Capture)',
                  fontsize=11.3, fontweight='bold', pad=10)
    axC.legend(loc='upper left', fontsize=8.0, facecolor=BG, edgecolor=GRID, labelcolor=TXT)

    # ============================================================
    # PANEL D: Area-Time (km²-hr), Median Union Footprint & Episodes
    # ============================================================
    axD = fig.add_subplot(gs[1, 1])
    style_ax(axD)

    d_names = ['P3\nS5f', 'P4\nP3+SVS', 'P5\nMeta', 'P6\nCompact', 'P6\nHeadline', 'NWS\nInit', 'NWS\nUnion']
    d_km2hr = [p3b['km2_hr'], p4c['km2_hr'], p5m['km2_hr'], cmp_['km2_hr'], hw['km2_hr'], nws_i['km2_hr'], nws_u['km2_hr']]
    d_medu  = [p3b['med_union_km2'], p4c['med_union_km2'], p5m['med_union_km2'], cmp_['med_union_km2'], hw['med_union_km2'], 1076.0, 1076.0]
    d_eps   = [p3b['n_episodes'], p4c['n_episodes'], p5m['n_episodes'], cmp_['n_episodes'], hw['n_episodes'], 337, 337]
    d_cols  = [CYAN, TEAL, PURPLE, ORANGE, GREEN, GOLD, RED]

    xD = np.arange(len(d_names))
    axD.bar(xD - 0.16, [v / 1000.0 for v in d_km2hr], width=0.40, color=d_cols,
            edgecolor='#ffffff33', linewidth=0.7, label='10-min Union Area-Time (k km²-hr)', zorder=3)
    for xi, v, ne in zip(xD, d_km2hr, d_eps):
        axD.text(xi - 0.16, min(v / 1000.0 - 18, 215.0), f"{v/1000:.0f}k\n{ne}ep",
                 ha='center', va='top', fontsize=6.2, color='#0d1117', fontweight='bold', zorder=4)

    axD2 = axD.twinx()
    axD2.plot(xD + 0.16, d_medu, color=CYAN, marker='D', markersize=6.0, linewidth=1.9,
              label='Median Episode Footprint (km²)', zorder=5)
    for i, (xi, mu) in enumerate(zip(xD, d_medu)):
        dy = -95 if i == 3 else 75
        va = 'top' if i == 3 else 'bottom'
        axD2.text(xi + 0.16, mu + dy, f"{mu:.0f}", ha='center', va=va, fontsize=7.0, color='#9ecbff',
                  zorder=7, bbox=dict(boxstyle='round,pad=0.13', fc=BG, ec='none', alpha=0.86))

    axD.axhline(nws_u['km2_hr'] / 1000.0, color=RED, linestyle='--', linewidth=1.1, alpha=0.65)
    axD.set_xticks(xD)
    axD.set_xticklabels(d_names, fontsize=8.3, color=TXT)
    axD.set_ylim(0, 920)
    axD2.set_ylim(0, 2750)
    axD.set_ylabel('Total 10-min Union Area-Time (1,000 km²-hr)', fontsize=9.5, fontweight='bold')
    axD2.set_ylabel('Median Union Footprint (km²)', fontsize=9.5, color=CYAN, fontweight='bold')
    axD2.tick_params(colors=CYAN, labelsize=8.4)
    axD2.spines['right'].set_color(CYAN)
    axD2.spines['top'].set_color(GRID)
    axD.set_title('(D) Footprint Discipline: Area-Time, Episode Count & Median Union Size',
                  fontsize=11.3, fontweight='bold', pad=10)
    hd1, ld1 = axD.get_legend_handles_labels()
    hd2, ld2 = axD2.get_legend_handles_labels()
    axD.legend(hd1 + hd2, ld1 + ld2, loc='upper left', fontsize=7.7, facecolor=BG, edgecolor=GRID, labelcolor=TXT)

    # Global suptitle
    pr_any = s1['targets']['y_any30']['test_metrics']['p6_hyb_cal']['pr_auc']
    fig.suptitle(
        f"TorCast v2 Phase 6 (LOYO-Frozen 2021–2023) vs. Official NWS TO.W — Locked 2024–2025 Blind Test (205 Tornadoes, 30 EF2+, 15 Days)",
        fontsize=15.0, fontweight='bold', color=TXT, y=0.958
    )
    fig.text(
        0.5, 0.916,
        f"P6 Headline: CSI {hw['csi_ep_pt']:.3f} (trk {hw['csi_ep_trk']:.3f}) | FAR {hw['far_ep_pt']*100:.1f}% | POD {hw['pod_pt']*100:.1f}% | EF2+ {hw['pod_ef2']*100:.1f}% | {hw['n_episodes']} eps | {hw['km2_hr']:,.0f} km²-hr | y_any30 PR-AUC {pr_any:.4f} (Zero Test Leakage)",
        ha='center', fontsize=10.4, color=CYAN
    )
    out = PLOTS_DIR / 'v2_phase6_vs_nws_breakthrough.png'
    fig.savefig(out, dpi=160, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out}", flush=True)


def make_outbreak_maps(case_data, s2):
    # Load US state boundaries for clean geographic context if available
    states = None
    for cand in [
        '/workspace/tornado-research/phase1/terrain/cb_2023_us_state_500k/cb_2023_us_state_500k.shp',
        '/workspace/tornado-research/torcast_v2/cache/states_domain.geojson',
    ]:
        if Path(cand).exists():
            states = gpd.read_file(cand).to_crs('EPSG:4326')
            break

    fig, axes = plt.subplots(2, 2, figsize=(18.4, 13.8), facecolor=BG)
    fig.subplots_adjust(left=0.055, right=0.975, top=0.875, bottom=0.065, wspace=0.14, hspace=0.22)

    day_meta = [
        ('2025-03-15', 'Supercell / Mixed High-Impact Outbreak'),
        ('2025-04-03', 'QLCS / Multi-Cell Event'),
    ]
    per_day_map = {r['day']: r for r in s2['per_day']}

    for r_idx, (cday, subtitle) in enumerate(day_meta):
        cd = case_data[cday]
        pd_row = per_day_map[cday]
        all_geoms = cd['hw_polys'] + cd['nws_polys'] + cd['tor_pts']
        u_b = unary_union(all_geoms).bounds if all_geoms else (-92, 31, -83, 38)
        pad_x = max(0.6, (u_b[2] - u_b[0]) * 0.08)
        pad_y = max(0.5, (u_b[3] - u_b[1]) * 0.08)
        xlim = (u_b[0] - pad_x, u_b[2] + pad_x)
        ylim = (u_b[1] - pad_y, u_b[3] + pad_y)

        panels = [
            (axes[r_idx, 0], cd['hw_polys'], cd['hw_hits'], cd['hw_hit_flags'],
             f"{cday} — TorCast v2 Phase 6 (LOYO-Frozen)",
             f"CSI={pd_row['p6_hw']['csi']:.3f} | POD={pd_row['p6_hw']['pod']*100:.0f}% ({pd_row['p6_hw']['hit']}/{pd_row['n_tor']}) | FAR={pd_row['p6_hw']['far']*100:.0f}% | {pd_row['p6_hw']['eps']} eps | EF2+ {pd_row['p6_hw']['ef2_hit']}/{pd_row['n_ef2']}"),
            (axes[r_idx, 1], cd['nws_polys'], cd['nws_hits'], cd['nws_hit_flags'],
             f"{cday} — Official NWS TO.W Union Polygons",
             f"CSI={pd_row['nws_u']['csi']:.3f} | POD={pd_row['nws_u']['pod']*100:.0f}% ({pd_row['nws_u']['hit']}/{pd_row['n_tor']}) | FAR={pd_row['nws_u']['far']*100:.0f}% | {pd_row['nws_u']['eps']} eps | EF2+ {pd_row['nws_u']['ef2_hit']}/{pd_row['n_ef2']}"),
        ]

        for ax, polys, phits, tflags, t_main, t_sub in panels:
            style_ax(ax)
            if states is not None:
                states.boundary.plot(ax=ax, color='#484f58', linewidth=0.9, zorder=1)
            # Draw warning polygons: verified green, false alarm muted orange/red
            for p, h in zip(polys, phits):
                fc = '#2ea04338' if h else '#f8514928'
                ec = '#3fb950cc' if h else '#f8514999'
                gpd.GeoSeries([p]).plot(ax=ax, facecolor=fc, edgecolor=ec, linewidth=1.05, zorder=2)
            # Draw SPC tornado tracks & start points
            for trk, pt, mag, hf in zip(cd['tor_trks'], cd['tor_pts'], cd['tor_mags'], tflags):
                tc = '#ffffff' if hf else '#ffd33d'
                gpd.GeoSeries([trk]).plot(ax=ax, color=tc, linewidth=2.2 if mag >= 2 else 1.4, zorder=4)
                ms = 42 if mag >= 2 else 22
                ax.scatter([pt.x], [pt.y], s=ms, c='#58a6ff' if hf else '#ff5555',
                           marker='^' if mag >= 2 else 'o', edgecolors='white', linewidths=0.65, zorder=5)

            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            ax.set_aspect('equal', adjustable='box')
            ax.set_xlabel('Longitude (°W)', fontsize=9.0)
            ax.set_ylabel('Latitude (°N)', fontsize=9.0)
            ax.set_title(f"{t_main}\n{t_sub}", fontsize=10.3, fontweight='bold', pad=8, color=TXT)

    # Shared legend
    leg_elems = [
        mpatches.Patch(facecolor='#2ea04345', edgecolor='#3fb950', linewidth=1.2, label='Verified Warning Episode (Hit TD)'),
        mpatches.Patch(facecolor='#f8514935', edgecolor='#f85149', linewidth=1.2, label='Unverified Episode (False Alarm)'),
        Line2D([0], [0], color='white', linewidth=2.0, label='SPC Tornado Track (Hit)'),
        Line2D([0], [0], color='#ffd33d', linewidth=2.0, label='SPC Tornado Track (Missed)'),
        Line2D([0], [0], marker='^', color='w', markerfacecolor='#58a6ff', markersize=7.5, lw=0, label='EF2+ TD (Hit)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#ff5555', markersize=6.5, lw=0, label='TD (Missed)'),
    ]
    fig.legend(handles=leg_elems, loc='lower center', ncol=6, fontsize=8.7,
               facecolor=PANEL, edgecolor=GRID, labelcolor=TXT, bbox_to_anchor=(0.5, 0.012))

    fig.suptitle("TorCast v2 Phase 6 (LOYO-Frozen) vs. Official NWS TO.W — Contrasting Blind-Test Outbreak Maps",
                 fontsize=15.0, fontweight='bold', color=TXT, y=0.955)
    fig.text(0.5, 0.916,
             "Top: 2025-03-15 (Supercell / Mixed Outbreak)   |   Bottom: 2025-04-03 (QLCS / Multi-Cell Event)   |   Zero 2024–2025 Test-Set Peeking",
             ha='center', fontsize=10.3, color=CYAN)
    out = PLOTS_DIR / 'v2_phase6_outbreak_maps.png'
    fig.savefig(out, dpi=160, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out}", flush=True)


def main():
    s1 = json.load(open(P6_CACHE / 'step1_loyo_ensemble.json'))
    s2 = json.load(open(P6_CACHE / 'step2_results.json'))
    case_data = pickle.load(open(P6_CACHE / 'case_outbreaks_p6.pkl', 'rb'))
    make_breakthrough_plot(s1, s2)
    make_outbreak_maps(case_data, s2)


if __name__ == '__main__':
    main()
