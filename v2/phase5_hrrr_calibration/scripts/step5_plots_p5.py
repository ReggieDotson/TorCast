"""
TorCast v2 Phase 5 — Step 5:
  Generate two crisp, dark-theme, publication-grade plots under plots/:
    1. v2_phase5_ablation_and_nws.png
       (A) Feature & Smooth Calibration Ablation (step3a + step3b)
       (B) Phase 1 -> Phase 5 Episode CSI & FAR progression vs NWS Init (0.378) & NWS Union (0.456)
       (C) Roebber Performance Diagram
       (D) 10-min Union Area-Time (km^2-hr) & Episode Count
    2. v2_phase5_case_comparison.png
       Side-by-side map on toughest multi-cell/QLCS test day (2025-03-15)
       comparing Phase 3 (S5f) vs Phase 5 (2023-Frozen Headline) vs Official NWS TO.W polygons & SPC tornado tracks.
"""
import json, pickle, sys, warnings
from pathlib import Path
warnings.filterwarnings('ignore')

import numpy as np
import geopandas as gpd
from shapely import wkb
from shapely.geometry import Point, LineString
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

P5_DIR = Path('/workspace/tornado-research/torcast_v2_phase5')
P5_CACHE = P5_DIR / 'cache'
PLOTS_DIR = P5_DIR / 'plots'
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
    ax.tick_params(colors=TXT, labelsize=9)
    for sp in ax.spines.values():
        sp.set_color(GRID)
        sp.set_linewidth(0.85)
    ax.grid(True, color=GRID, linewidth=0.5, alpha=0.5)
    ax.xaxis.label.set_color(TXT)
    ax.yaxis.label.set_color(TXT)
    ax.title.set_color(TXT)


def make_ablation_and_nws_plot(s3a, s3b, s4):
    fig = plt.figure(figsize=(19.0, 11.4), facecolor=BG)
    gs = GridSpec(2, 2, figure=fig, left=0.145, right=0.965, top=0.875, bottom=0.075,
                  wspace=0.28, hspace=0.34)

    hw_name = s4['headline_winner_name']
    ts = s4['test_systems_2023frozen']
    nws_u = s4['nws_reference']['union']
    nws_i = s4['nws_reference']['init']
    hw = ts[hw_name]
    p5_cmp = ts['P5_Compact_NWS1200']

    # ============================================================
    # PANEL A: Controlled Single-Group Ablations + Smooth Calibration
    # ============================================================
    axA = fig.add_subplot(gs[0, 0])
    style_ax(axA)

    ab = s3a['ablation_y_any30']
    sel_keys = [
        ('+PERS_kdp', '+KDP Persistence (53f)'),
        ('+PERS_joint', '+Joint KDP×MidLvl (35f)'),
        ('+PERS_mid_cpl', '+Mid-Lvl Coupling (81f)'),
        ('+FD12_p4', '+FD1/FD2 Vortex/Swirl (26f)'),
        ('+ALL5_FD_reg_cs025', '+ALL5 FD reg cs=0.25'),
        ('+True_FD4_lowPSI', '+True HRRR FD4 loPSI (12f)'),
        ('+True_HRRR_DCAPE_MidLevel', '+True HRRR DCAPE Raw'),
        ('+True_FD5_Froude', '+True FD5 Terrain Froude'),
    ]
    labels, d_prs, d_rocs, notes = [], [], [], []
    # Add step3a rows (TEST dPR & dROC)
    for k, lbl in sel_keys:
        if k in ab:
            r = ab[k]
            bt = r.get('boot_test_vs_base') or r.get('boot_vs_base_test') or {}
            dpr = bt.get('d_pr_mean', r['test']['pr_auc'] - ab['P3_base']['test']['pr_auc'])
            droc = bt.get('d_roc_mean', r['test']['roc_auc'] - ab['P3_base']['test']['roc_auc'])
            p_pr = bt.get('p_pr_gt0', np.nan)
            labels.append(lbl)
            d_prs.append(dpr * 100.0)   # ×10^-2 PR-AUC for readability
            d_rocs.append(droc * 100.0)
            notes.append(f"P={p_pr:.2f}" if np.isfinite(p_pr) else "")

    # Add step3b smooth calibration vs isotonic rows (TEST ΔPR ×100)
    for tgt, tlbl in [('y_any30', 'y_any30'), ('y_pre30', 'y_pre30'), ('y_pre45', 'y_pre45')]:
        ed = s3b['ensemble_details'].get(tgt)
        if ed and 'cal_bench' in ed:
            bcal = 'platt' if tgt == 'y_pre45' else ed['selected_cal']
            tag = 'Platt*' if tgt == 'y_pre45' else bcal
            dpr_cal = (ed['cal_bench'][bcal]['test']['pr_auc'] - ed['cal_bench']['isotonic']['test']['pr_auc']) * 100.0
            labels.append(f"Cal({tag}) vs Iso [{tlbl}]")
            d_prs.append(dpr_cal)
            d_rocs.append(0.0)
            notes.append(f"{ed['cal_bench']['isotonic']['test']['pr_auc']:.3f}→{ed['cal_bench'][bcal]['test']['pr_auc']:.3f}")

    y = np.arange(len(labels))[::-1]
    colors_a = [GREEN if v >= 0 else RED for v in d_prs]
    axA.axvline(0.0, color=TXT, lw=0.9, alpha=0.6)
    bars_a = axA.barh(y, d_prs, height=0.58, color=colors_a, alpha=0.88, edgecolor='none')
    for yi, v, dr, nt, lbl in zip(y, d_prs, d_rocs, notes, labels):
        txt = f"{v:+.2f}  ({nt})" if nt else f"{v:+.2f}"
        if 'Cal(' not in lbl and abs(dr) >= 0.05:
            txt = f"{v:+.2f} PR | {dr:+.2f} ROC"
        if v >= 0:
            axA.text(max(v, 0.0) + 0.04, yi, txt, va='center', ha='left', fontsize=8.0, color=TXT)
        else:
            axA.text(min(v, 0.0) - 0.04, yi, txt, va='center', ha='right', fontsize=8.0, color=TXT)

    axA.set_yticks(y)
    axA.set_yticklabels(labels, fontsize=8.8, color=TXT)
    axA.set_xlabel('Locked 2024–2025 Test Δ PR-AUC  (×10⁻²)', fontsize=9.8)
    axA.set_title('A. Feature Group Ablations (vs P3 448f) & Smooth Calibration Lift', fontsize=11.5, fontweight='bold', pad=10)
    xmin = min(d_prs) - 0.85
    xmax = max(d_prs) + 0.98
    axA.set_xlim(xmin, xmax)
    axA.axhline(2.5, color=GOLD, ls='--', lw=0.9, alpha=0.65)
    axA.text(xmax - 0.04, 2.64, '▲ Single-group ablations (lgb_reg, 5 seeds)', color=SUB, fontsize=7.6, va='bottom', ha='right')
    axA.text(xmin + 0.04, 2.36, '▼ Smooth vs iso cal (*LODO picked iso on y_pre45)', color=GOLD, fontsize=7.5, va='top', ha='left')

    # ============================================================
    # PANEL B: Phase 1 -> Phase 5 Episode CSI & FAR vs NWS
    # ============================================================
    axB = fig.add_subplot(gs[0, 1])
    style_ax(axB)

    prog_items = [
        ('P1\n(Grid)', 0.072, 91.5, 0.072),
        ('P2\nS0', ts['P2_S0_baseline']['csi_ep_pt'], ts['P2_S0_baseline']['far_ep_pt']*100, ts['P2_S0_baseline']['csi_ep_trk']),
        ('P3\nS5f', ts['P3_S5f_frozen']['csi_ep_pt'], ts['P3_S5f_frozen']['far_ep_pt']*100, ts['P3_S5f_frozen']['csi_ep_trk']),
        ('P3\nSVS_cmp', ts['P3_SVS_cmp']['csi_ep_pt'], ts['P3_SVS_cmp']['far_ep_pt']*100, ts['P3_SVS_cmp']['csi_ep_trk']),
        ('P4\nSVS_cmp', ts['P4_SVS_cmp']['csi_ep_pt'], ts['P4_SVS_cmp']['far_ep_pt']*100, ts['P4_SVS_cmp']['csi_ep_trk']),
        ('Meta\nP5+P3', ts['Meta_P5P3_SVS']['csi_ep_pt'], ts['Meta_P5P3_SVS']['far_ep_pt']*100, ts['Meta_P5P3_SVS']['csi_ep_trk']),
        ('P5 HW\n(23-Frz)', hw['csi_ep_pt'], hw['far_ep_pt']*100, hw['csi_ep_trk']),
        ('P5 Cmp\n≤1200km²', p5_cmp['csi_ep_pt'], p5_cmp['far_ep_pt']*100, p5_cmp['csi_ep_trk']),
    ]
    x = np.arange(len(prog_items))
    csis = [p[1] for p in prog_items]
    fars = [p[2] for p in prog_items]
    ctrk = [p[3] for p in prog_items]

    axB2 = axB.twinx()
    axB2.spines['right'].set_color(ORANGE)
    axB2.spines['top'].set_color(GRID)
    axB2.spines['left'].set_color(GRID)
    axB2.spines['bottom'].set_color(GRID)
    axB2.tick_params(colors=ORANGE, labelsize=9)
    axB2.set_ylabel('Episode FAR (%)  [lower is better]', color=ORANGE, fontsize=9.8)
    axB2.set_ylim(35, 102)

    w = 0.37
    b_csi = axB.bar(x - w/2, csis, width=w, color=CYAN, alpha=0.9, label='Episode CSI (pt)')
    b_far = axB2.bar(x + w/2, fars, width=w, color=ORANGE, alpha=0.72, label='Episode FAR (%)')
    axB.scatter(x - w/2, ctrk, color=GREEN, marker='D', s=38, zorder=5, label='Track CSI')

    axB.axhline(nws_i['csi_ep_pt'], color=GOLD, ls='--', lw=1.3, alpha=0.9)
    axB.text(1.55, nws_i['csi_ep_pt'] + 0.009, f"NWS Init CSI {nws_i['csi_ep_pt']:.3f}", color=GOLD, fontsize=8.0, fontweight='bold')
    axB.axhline(nws_u['csi_ep_pt'], color=GREEN, ls='--', lw=1.3, alpha=0.9)
    axB.text(1.55, nws_u['csi_ep_pt'] + 0.009, f"NWS Union CSI {nws_u['csi_ep_pt']:.3f}", color=GREEN, fontsize=8.0, fontweight='bold')

    axB2.axhline(nws_i['far_ep_pt']*100, color=GOLD, ls=':', lw=1.1, alpha=0.8)
    axB2.text(len(prog_items)-0.55, nws_i['far_ep_pt']*100 - 1.6, f"NWS Init FAR {nws_i['far_ep_pt']*100:.1f}%", color=GOLD, fontsize=7.5, ha='right', va='top')

    for i, (ci, fi) in enumerate(zip(csis, fars)):
        axB.text(i - w/2, ci + 0.011, f"{ci:.3f}", ha='center', va='bottom', fontsize=7.6, color=TXT, fontweight='bold')
        axB2.text(i + w/2, fi + 1.1, f"{fi:.0f}%", ha='center', va='bottom', fontsize=7.5, color=ORANGE)

    axB.set_xticks(x)
    axB.set_xticklabels([p[0] for p in prog_items], fontsize=8.3, color=TXT)
    axB.set_ylabel('Episode CSI  [higher is better]', color=CYAN, fontsize=9.8)
    axB.set_ylim(0.0, 0.56)
    axB.set_title('B. Phase 1 → Phase 5 CSI & FAR Progression vs Official NWS', fontsize=11.5, fontweight='bold', pad=10)
    h1, l1 = axB.get_legend_handles_labels()
    h2, l2 = axB2.get_legend_handles_labels()
    axB.legend(h1 + h2, l1 + l2, loc='upper left', bbox_to_anchor=(0.0, 0.99), frameon=True,
               facecolor=BG, edgecolor=GRID, fontsize=8.0, labelcolor=TXT, ncol=3)

    # ============================================================
    # PANEL C: Roebber Performance Diagram
    # ============================================================
    axC = fig.add_subplot(gs[1, 0])
    style_ax(axC)

    sr_grid = np.linspace(0.01, 1.0, 200)
    pod_grid = np.linspace(0.01, 1.0, 200)
    SR, POD = np.meshgrid(sr_grid, pod_grid)
    CSI = 1.0 / (1.0 / SR + 1.0 / POD - 1.0)
    cs_levels = [0.1, 0.2, 0.3, 0.378, 0.456, 0.55]
    cnt = axC.contour(SR, POD, CSI, levels=cs_levels, colors=['#444c56','#444c56','#58a6ff66', GOLD, GREEN, '#444c56'],
                      linewidths=[0.7,0.7,0.9,1.25,1.25,0.7], linestyles=['-','-','--','--','--','-'])
    axC.clabel(cnt, fmt={0.1:'0.10',0.2:'0.20',0.3:'0.30',0.378:'NWS-I',0.456:'NWS-U',0.55:'0.55'},
               fontsize=7.3, inline=True)
    for bias_v, btxt in [(0.5,'B=0.5'), (1.0,'B=1.0'), (2.0,'B=2.0'), (3.0,'B=3.0')]:
        bx = np.linspace(0.0, 1.0, 50)
        by = bx * bias_v
        axC.plot(bx, by, color='#6e7681', ls=':', lw=0.8, alpha=0.55)
        tx = min(0.96, 0.96 / bias_v) if bias_v >= 1 else 0.95
        ty = min(0.96, tx * bias_v)
        axC.text(tx, ty, btxt, fontsize=7.0, color=SUB, ha='right', va='bottom')

    pts = [
        ('NWS Union', 1.0-nws_u['far_ep_pt'], nws_u['pod_pt'], GREEN, '*', 190, (-12, 8), 'right'),
        ('NWS Init',  1.0-nws_i['far_ep_pt'], nws_i['pod_pt'], GOLD, '*', 170, (-8, -14), 'right'),
        ('P2 S0', 1.0-ts['P2_S0_baseline']['far_ep_pt'], ts['P2_S0_baseline']['pod_pt'], '#8b949e', 'o', 62, (-8, -12), 'right'),
        ('P3 S5f', 1.0-ts['P3_S5f_frozen']['far_ep_pt'], ts['P3_S5f_frozen']['pod_pt'], CYAN, 's', 70, (-10, 6), 'right'),
        ('P3 SVS_cmp', 1.0-ts['P3_SVS_cmp']['far_ep_pt'], ts['P3_SVS_cmp']['pod_pt'], TEAL, 's', 72, (9, -14), 'left'),
        ('P4 SVS_cmp', 1.0-ts['P4_SVS_cmp']['far_ep_pt'], ts['P4_SVS_cmp']['pod_pt'], PURPLE, '^', 78, (-10, -4), 'right'),
        ('P4 tight', 1.0-ts['P4_SVS_tight']['far_ep_pt'], ts['P4_SVS_tight']['pod_pt'], '#d2a8ff', 'v', 68, (-8, -11), 'right'),
        ('Meta P5+P3', 1.0-ts['Meta_P5P3_SVS']['far_ep_pt'], ts['Meta_P5P3_SVS']['pod_pt'], '#ffffff', 'P', 88, (10, 12), 'left'),
        ('P5 HW', 1.0-hw['far_ep_pt'], hw['pod_pt'], RED, 'D', 98, (10, 6), 'left'),
        ('P5 Cmp', 1.0-p5_cmp['far_ep_pt'], p5_cmp['pod_pt'], ORANGE, 'P', 96, (10, -8), 'left'),
    ]
    for nm, sx, py, col, mk, sz, off, ha in pts:
        axC.scatter([sx], [py], c=col, marker=mk, s=sz, edgecolors='#0d1117', linewidths=0.8, zorder=6)
        axC.annotate(nm, (sx, py), xytext=off, textcoords='offset points',
                     fontsize=7.9, fontweight='bold' if ('NWS' in nm or 'P5' in nm) else 'normal',
                     color=col, ha=ha, va='center',
                     arrowprops=dict(arrowstyle='-', color=col, lw=0.6, alpha=0.65) if abs(off[0])+abs(off[1])>14 else None)

    axC.set_xlim(0.18, 0.62)
    axC.set_ylim(0.32, 0.98)
    axC.set_xlabel('Success Ratio  (1 − Episode FAR)', fontsize=9.8)
    axC.set_ylabel('Probability of Detection (POD)', fontsize=9.8)
    axC.set_title('C. Roebber Performance Diagram (CSI Contours & Bias)', fontsize=11.5, fontweight='bold', pad=10)

    # ============================================================
    # PANEL D: 10-min Union Area-Time (km^2-hr) & Episode Count
    # ============================================================
    axD = fig.add_subplot(gs[1, 1])
    style_ax(axD)

    area_items = [
        ('NWS\nUnion', nws_u['km2_hr']/1000.0, nws_u['n_episodes'], GREEN),
        ('NWS\nInit', nws_i['km2_hr']/1000.0, nws_i['n_episodes'], GOLD),
        ('P2\nS0', ts['P2_S0_baseline']['km2_hr']/1000.0, ts['P2_S0_baseline']['n_episodes'], '#8b949e'),
        ('P3\nS5f', ts['P3_S5f_frozen']['km2_hr']/1000.0, ts['P3_S5f_frozen']['n_episodes'], CYAN),
        ('P3\nSVS_cmp', ts['P3_SVS_cmp']['km2_hr']/1000.0, ts['P3_SVS_cmp']['n_episodes'], TEAL),
        ('P4\nSVS_cmp', ts['P4_SVS_cmp']['km2_hr']/1000.0, ts['P4_SVS_cmp']['n_episodes'], PURPLE),
        ('Meta\nP5+P3', ts['Meta_P5P3_SVS']['km2_hr']/1000.0, ts['Meta_P5P3_SVS']['n_episodes'], '#e6edf3'),
        ('P5 HW\n(23-Frz)', hw['km2_hr']/1000.0, hw['n_episodes'], RED),
        ('P5 Cmp\n≤1200km²', p5_cmp['km2_hr']/1000.0, p5_cmp['n_episodes'], ORANGE),
    ]
    xd = np.arange(len(area_items))
    km_k = [a[1] for a in area_items]
    eps = [a[2] for a in area_items]
    cols_d = [a[3] for a in area_items]

    axD2 = axD.twinx()
    axD2.spines['right'].set_color(TEAL)
    axD2.spines['top'].set_color(GRID)
    axD2.spines['left'].set_color(GRID)
    axD2.spines['bottom'].set_color(GRID)
    axD2.tick_params(colors=TEAL, labelsize=9)
    axD2.set_ylabel('Total Blind-Test Episodes (count)', color=TEAL, fontsize=9.8)
    axD2.set_ylim(0, 780)

    axD.bar(xd, km_k, width=0.58, color=cols_d, alpha=0.80, label='10-min Union Area-Time')
    axD2.plot(xd, eps, color='#ffffff', lw=1.6, marker='o', markersize=6.2, markerfacecolor=TEAL,
              markeredgecolor='#0d1117', zorder=6, label='Episode Count')

    for i, (kv, ev) in enumerate(zip(km_k, eps)):
        axD.text(i, 32, f"{kv:.0f}k", ha='center', va='bottom', fontsize=7.7, color='#0d1117', fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.14', facecolor='#ffffffcc', edgecolor='none'))
        axD2.text(i, ev + 26, f"{ev}", ha='center', va='bottom', fontsize=7.8, color=TEAL, fontweight='bold',
                  bbox=dict(boxstyle='round,pad=0.12', facecolor='#0d1117cc', edgecolor='none'))

    axD.axhline(nws_u['km2_hr']/1000.0, color=GREEN, ls='--', lw=1.0, alpha=0.6)
    axD.set_xticks(xd)
    axD.set_xticklabels([a[0] for a in area_items], fontsize=8.3, color=TXT)
    axD.set_ylabel('10-min Union Area-Time (thousands km²-hr)', fontsize=9.8, color=TXT)
    axD.set_ylim(0, 860)
    axD.set_title('D. Spatial Footprint Discipline & Episode Consolidation', fontsize=11.5, fontweight='bold', pad=10)

    fig.suptitle(
        f"TorCast v2 Phase 5 — True HRRR DCAPE, KDP/Mid-Lvl Persistence, 10-Model Ensemble & Hysteresis SVS Policy",
        fontsize=15.0, fontweight='bold', color=TXT, y=0.962
    )
    fig.text(
        0.5, 0.922,
        f"Locked 2024–2025 Blind Test (205 tornadoes, 30 EF2+, 15 days, 90-min NWS cap)  |  "
        f"Headline {hw_name}: CSI {hw['csi_ep_pt']:.3f} (trk {hw['csi_ep_trk']:.3f}), FAR {hw['far_ep_pt']*100:.1f}%, POD {hw['pod_pt']*100:.1f}%, "
        f"{hw['km2_hr']:,.0f} km²-hr vs NWS Init {nws_i['csi_ep_pt']:.3f} / Union {nws_u['csi_ep_pt']:.3f}",
        ha='center', fontsize=10.3, color=SUB
    )
    out_p = PLOTS_DIR / 'v2_phase5_ablation_and_nws.png'
    fig.savefig(out_p, dpi=180, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out_p}")


def make_case_plot(s4, case_day='2025-03-15'):
    with open(P5_CACHE / 'case_plot_data.pkl', 'rb') as f:
        cd = pickle.load(f)
    if case_day not in cd:
        case_day = next(iter(cd.keys()))
    d = cd[case_day]

    # Load Census state boundaries (EPSG:5070)
    states = gpd.read_file('/workspace/tornado-research/phase1/terrain/cb_2023_us_state_500k/cb_2023_us_state_500k.shp').to_crs('EPSG:5070')
    grid = gpd.read_file('/workspace/tornado-research/phase1/data/grid_cells.geojson').to_crs('EPSG:5070')
    minx, miny, maxx, maxy = grid.total_bounds

    # Compute extent around active polygons + tornadoes
    xs, ys = [], []
    for k in ('nws', 'p3_s5f', 'p5_hw'):
        for e in d[k]:
            b = wkb.loads(e['poly_wkb']).bounds
            xs.extend([b[0], b[2]]); ys.extend([b[1], b[3]])
    tor_pts = gpd.GeoSeries([Point(t['slon'], t['slat']) for t in d['tors']], crs='EPSG:4326').to_crs('EPSG:5070')
    tor_trks = gpd.GeoSeries([
        LineString([(t['slon'], t['slat']), (t['elon'], t['elat'])])
        if (np.isfinite(t['elon']) and t['elon'] < -70 and np.isfinite(t['elat']) and t['elat'] > 20 and (abs(t['elon']-t['slon'])+abs(t['elat']-t['slat'])>0.002))
        else Point(t['slon'], t['slat'])
        for t in d['tors']
    ], crs='EPSG:4326').to_crs('EPSG:5070')
    for p in tor_pts:
        xs.append(p.x); ys.append(p.y)
    pad = 45000.0
    ex0, ex1 = max(minx - 30000, min(xs) - pad), min(maxx + 30000, max(xs) + pad)
    ey0, ey1 = max(miny - 30000, min(ys) - pad), min(maxy + 30000, max(ys) + pad)

    # Pull per-day stats from s4
    pd_row = next((r for r in s4['per_day'] if r['day'] == case_day), None)
    hw_name = s4['headline_winner_name']

    fig, axes = plt.subplots(1, 3, figsize=(19.2, 7.6), facecolor=BG)
    plt.subplots_adjust(left=0.025, right=0.985, top=0.81, bottom=0.095, wspace=0.06)

    panels = [
        (axes[0], 'p3_s5f', 'A. TorCast v2 Phase 3 (S5f)', CYAN,
         f"Episodes: {pd_row['p3_eps']} ({pd_row['p3_ver']} verified, FAR {(1-pd_row['p3_ver']/max(pd_row['p3_eps'],1))*100:.0f}%)" if pd_row else ""),
        (axes[1], 'p5_hw', f'B. TorCast v2 Phase 5 ({hw_name}, 2023-Frozen)', ORANGE,
         f"Episodes: {pd_row['p5_hw_eps']} ({pd_row['p5_hw_ver']} verified, FAR {(1-pd_row['p5_hw_ver']/max(pd_row['p5_hw_eps'],1))*100:.0f}%)" if pd_row else ""),
        (axes[2], 'nws', 'C. Official NWS TO.W Polygons (Union)', GREEN,
         f"Episodes: {pd_row['nws_eps']} ({pd_row['nws_ver']} verified, FAR {(1-pd_row['nws_ver']/max(pd_row['nws_eps'],1))*100:.0f}%)" if pd_row else ""),
    ]

    for ax, key, title, tcol, badge in panels:
        ax.set_facecolor('#0b1016')
        states.boundary.plot(ax=ax, color='#4b5563', linewidth=0.95, zorder=1)
        grid.boundary.plot(ax=ax, color='#21262d', linewidth=0.35, alpha=0.45, zorder=0)

        # False alarms first, verified on top for clarity
        eps = d[key]
        fa_geoms = [wkb.loads(e['poly_wkb']) for e in eps if not e['hit']]
        ver_geoms = [wkb.loads(e['poly_wkb']) for e in eps if e['hit']]
        if fa_geoms:
            gpd.GeoSeries(fa_geoms, crs='EPSG:5070').plot(
                ax=ax, facecolor='#f85149', alpha=0.19, edgecolor='#f85149', linewidth=0.85, zorder=2
            )
        if ver_geoms:
            gpd.GeoSeries(ver_geoms, crs='EPSG:5070').plot(
                ax=ax, facecolor='#3fb950', alpha=0.28, edgecolor='#3fb950', linewidth=1.15, zorder=3
            )

        # Plot tornado tracks & start points
        tor_trks.plot(ax=ax, color=GOLD, linewidth=2.0, zorder=5)
        for t, pt in zip(d['tors'], tor_pts):
            if t['mag'] >= 2:
                ax.scatter([pt.x], [pt.y], marker='*', s=130, color='#ffeb3b', edgecolors='#0d1117', linewidths=0.7, zorder=7)
            else:
                ax.scatter([pt.x], [pt.y], marker='o', s=30, color=GOLD, edgecolors='#0d1117', linewidths=0.6, zorder=6)

        ax.set_xlim(ex0, ex1)
        ax.set_ylim(ey0, ey1)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel(''); ax.set_ylabel('')
        for sp in ax.spines.values():
            sp.set_color(GRID); sp.set_linewidth(1.0)
        ax.set_title(title, fontsize=11.8, fontweight='bold', color=tcol, pad=9)

        # Crisp bottom-left stats badge
        ax.text(0.025, 0.032, badge, transform=ax.transAxes, fontsize=8.8, color=TXT, fontweight='bold',
                va='bottom', ha='left',
                bbox=dict(boxstyle='round,pad=0.38', facecolor='#0d1117e6', edgecolor=tcol, linewidth=1.0))

    # Shared legend centered below
    leg_elems = [
        mpatches.Patch(facecolor='#3fb950', edgecolor='#3fb950', alpha=0.45, label='Verified Warning Episode (hit SPC TD pt)'),
        mpatches.Patch(facecolor='#f85149', edgecolor='#f85149', alpha=0.35, label='False-Alarm Episode (no SPC TD pt)'),
        Line2D([0], [0], color=GOLD, lw=2.2, label='SPC Tornado Track (EF0–EF1 dot)'),
        Line2D([0], [0], marker='*', color='w', markerfacecolor='#ffeb3b', markeredgecolor='#0d1117', markersize=12, lw=0, label='EF2+ Tornado Touchdown'),
    ]
    fig.legend(handles=leg_elems, loc='lower center', ncol=4, bbox_to_anchor=(0.5, 0.015),
               frameon=True, facecolor=PANEL, edgecolor=GRID, fontsize=9.2, labelcolor=TXT)

    n_ef2 = sum(1 for t in d['tors'] if t['mag'] >= 2)
    fig.suptitle(
        f"Multi-Cell / QLCS Stress Test — {case_day} ({len(d['tors'])} Confirmed Tornadoes, {n_ef2} EF2+)",
        fontsize=15.2, fontweight='bold', color=TXT, y=0.945
    )
    fig.text(
        0.5, 0.892,
        "EPSG:5070 Albers Equal-Area  |  US Census State Borders  |  Strictly 2023-Frozen Thresholds & 90-min Lifetime Cap  |  Phase 5 vs Phase 3 vs Official NWS TO.W",
        ha='center', fontsize=10.1, color=SUB
    )
    out_p = PLOTS_DIR / 'v2_phase5_case_comparison.png'
    fig.savefig(out_p, dpi=180, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out_p}")


def main():
    s3a = json.load(open(P5_CACHE / 'step3a_ablation.json'))
    s3b = json.load(open(P5_CACHE / 'step3b_ensemble.json'))
    s4 = json.load(open(P5_CACHE / 'step4_results.json'))
    make_ablation_and_nws_plot(s3a, s3b, s4)
    # Pick 2025-03-15 (highest-volume tough multi-cell/QLCS day with 23 tornadoes)
    make_case_plot(s4, '2025-03-15')


if __name__ == '__main__':
    main()
