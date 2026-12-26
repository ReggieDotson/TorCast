"""
TorCast v2 Phase 4 — Step 4:
  Generate two crisp, dark-theme, publication-grade plots under plots/:
    1. twin_difference_composite.png
    2. v2_phase4_vs_nws_progress.png
  Plus canonical results.json & summary.md under /workspace/tornado-research/torcast_v2_phase4/.
"""
import json, warnings
from pathlib import Path
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import matplotlib.patches as mpatches

P3_DIR = Path('/workspace/tornado-research/torcast_v2_phase3')
P4_DIR = Path('/workspace/tornado-research/torcast_v2_phase4')
P4_CACHE = P4_DIR / 'cache'
PLOTS_DIR = P4_DIR / 'plots'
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
        sp.set_linewidth(0.8)
    ax.grid(True, color=GRID, linewidth=0.5, alpha=0.55)
    ax.xaxis.label.set_color(TXT)
    ax.yaxis.label.set_color(TXT)
    ax.title.set_color(TXT)


def make_twin_plot(twin_json):
    fig = plt.figure(figsize=(17.5, 8.6), facecolor=BG)
    gs = GridSpec(2, 5, figure=fig, left=0.185, right=0.975, top=0.80, bottom=0.10,
                  wspace=0.36, hspace=0.45)

    axA = fig.add_subplot(gs[:, 0:2])
    style_ax(axA)

    top_rep = twin_json['top_35_replicated']
    top_fd = twin_json['top_25_fd']
    seen = set()
    pick = []
    label_map = {
        'mr_max_kdp': 'MR Max KDP (deg/km)',
        'sq6m_mr_max_mid_dv': 'Mid-Lvl dV (6-scan mean)',
        'rk_drmx_mr_max_kdp': 'KDP Rank vs Domain Max',
        'rk_drmx_ref_area50': '50dBZ Core vs Domain Max',
        'sq4m_kdp_p95_12': 'KDP p95 (4-scan mean)',
        'mr_max_mid_dv': 'MR Max Mid-Lvl dV',
        'sq4m_mid_dv_max': 'Mid-Lvl dV (4-scan mean)',
        'kdp_p95_12': 'KDP p95 (12 km)',
        'mr_min_mid_dv': 'MR Min Mid-Lvl dV',
        'mid_dv_max': 'Mid-Lvl dV Max',
        'fd_cp_kdp_over_sh': 'FD4: KDP Area / Shear01',
        'fd_cp_kdp_over_sh01': 'FD4: KDP Cold-Pool / dU01',
        'fd_cp_rain_over_srh': 'FD4: 50dBZ Area / SRH05',
        'fd_stretch_vert': 'FD1: LL/Mid × Convergence',
        'fd_circ_gamma': 'FD1: Circulation Gamma',
        'fd_cp_w_over_c': 'FD4: Updraft W / Cold-Pool C',
        'fd_stretch_tight': 'FD1: Tight-Core Stretching',
        'fd_fr_log': 'FD5: log10(Terrain Froude)',
        'fd_swirl_radar_only': 'FD2: Radar Swirl Proxy',
        'fd_stream_veer_norm': 'FD3: Norm. Veer × SRH05',
        'fd_cp_precip_over_sh01': 'FD4: Precip-LCL / dU01',
    }
    for r in top_rep:
        if r['feature'] in label_map and r['feature'] not in seen and not r['feature'].startswith('fd_'):
            pick.append((label_map[r['feature']], r['d_B_phys_23'], r['d_B_phys_2122'], r['family'], False))
            seen.add(r['feature'])
        if len(pick) >= 8:
            break
    n_fd_add = 0
    for r in top_fd:
        if r['feature'] in label_map and r['feature'] not in seen:
            pick.append((label_map[r['feature']], r['d_B_phys_23'], r['d_B_phys_2122'], r['family'], True))
            seen.add(r['feature'])
            n_fd_add += 1
        if n_fd_add >= 8:
            break

    pick = pick[::-1]
    y = np.arange(len(pick))
    h = 0.36
    d23 = [p[1] for p in pick]
    d21 = [p[2] for p in pick]
    is_fd = [p[4] for p in pick]
    lbls = [p[0] for p in pick]

    c23 = [GOLD if f else CYAN for f in is_fd]
    c21 = [ORANGE if f else TEAL for f in is_fd]

    axA.barh(y + h/2, d23, height=h, color=c23, alpha=0.92, edgecolor='none')
    axA.barh(y - h/2, d21, height=h, color=c21, alpha=0.68, edgecolor='none')
    axA.axvline(0, color=TXT, linewidth=0.9, alpha=0.7)
    axA.set_yticks(y)
    axA.set_yticklabels(lbls, fontsize=8.6, color=TXT)
    axA.set_xlabel("Standardized Effect Size (Cohen's d: Tornado − Matched Twin)", fontsize=9.8, fontweight='bold')
    axA.set_title("A. Physical-Twin Separators (dV, STP & Beam Ht Matched)\nCross-Year Concordance: r = +0.927 (510 features)",
                  fontsize=9.8, fontweight='bold', pad=12)
    axA.set_xlim(-0.78, 1.62)
    axA.grid(axis='y', visible=False)

    handles = [
        mpatches.Patch(color=CYAN, label='Radar/MR/Rank (2023 Val)'),
        mpatches.Patch(color=TEAL, alpha=0.7, label='Radar/MR/Rank (2021–22)'),
        mpatches.Patch(color=GOLD, label='Fluid-Dynamics Ratio (2023 Val)'),
        mpatches.Patch(color=ORANGE, alpha=0.7, label='Fluid-Dynamics Ratio (2021–22)'),
    ]
    axA.legend(handles=handles, loc='lower right', fontsize=7.5, facecolor=BG, edgecolor=GRID, labelcolor=TXT)

    for yi, v, fd_f in zip(y, d23, is_fd):
        off = 0.025 if v >= 0 else -0.025
        ha = 'left' if v >= 0 else 'right'
        axA.text(v + off, yi + h/2, f"{v:+.2f}", va='center', ha=ha, fontsize=7.0,
                 color=GOLD if fd_f else CYAN, fontweight='bold')

    evo = twin_json['evo_2122_phys']
    evo_panels = [
        ('mr_w_dv', 'Low-Lvl dV (FA peak-anchored)', 'm/s'),
        ('fd_stretch_mr', 'FD1: Vortex Stretching', 'm²/s²'),
        ('fd_swirl_log', 'FD2: log10(Swirl Ratio S)', 'log10(S)'),
        ('zdr_p95_12', 'ZDR Arc Intensity (p95)', 'dB'),
        ('kdp_p95_12', 'KDP Heavy-Rain Core (p95)', 'deg/km'),
        ('ll_mid_dv_ratio', 'Low/Mid dV Coupling Ratio', 'ratio'),
    ]
    for idx, (col, title, ylab) in enumerate(evo_panels):
        rr = idx // 3
        cc = 2 + (idx % 3)
        ax = fig.add_subplot(gs[rr, cc])
        style_ax(ax)
        d = evo[col]
        tc = np.array(d['t_centers'], dtype=float)
        t_med = np.array([np.nan if v is None else v for v in d['tor_med']], dtype=float)
        t_q25 = np.array([np.nan if v is None else v for v in d['tor_q25']], dtype=float)
        t_q75 = np.array([np.nan if v is None else v for v in d['tor_q75']], dtype=float)
        f_med = np.array([np.nan if v is None else v for v in d['fa_med']], dtype=float)
        f_q25 = np.array([np.nan if v is None else v for v in d['fa_q25']], dtype=float)
        f_q75 = np.array([np.nan if v is None else v for v in d['fa_q75']], dtype=float)

        ax.fill_between(tc, t_q25, t_q75, color=RED, alpha=0.16)
        ax.plot(tc, t_med, color=RED, marker='o', markersize=4.5, linewidth=2.2, label='Tornadic (TD = 0)')
        ax.fill_between(tc, f_q25, f_q75, color=CYAN, alpha=0.14)
        ax.plot(tc, f_med, color=CYAN, marker='s', markersize=4.0, linewidth=2.0, linestyle='--', label='Lookalike Twin (Peak = 0)')
        ax.axvline(0, color=GOLD, linestyle=':', linewidth=1.1, alpha=0.8)
        ax.set_title(title, fontsize=9.8, fontweight='bold', pad=6)
        ax.set_xticks([-25, -20, -15, -10, -5, 0])
        if rr == 1:
            ax.set_xlabel('Minutes Relative to TD / Peak', fontsize=8.5)
        ax.set_ylabel(ylab, fontsize=8.3)
        if idx == 0:
            ax.legend(loc='upper left', fontsize=6.9, facecolor=BG, edgecolor=GRID, labelcolor=TXT)

    fig.text(0.735, 0.848, "B. Time Evolution: t = −25 min to 0 min (Median & IQR; 2021–22 Twins, n = 222 tornadoes)",
             ha='center', va='center', fontsize=9.9, fontweight='bold', color=TXT)

    fig.suptitle("TorCast v2 Phase 4: Tornadic vs. Near-Miss Non-Tornadic Twin Difference Composite",
                 fontsize=15.0, fontweight='bold', color=TXT, y=0.955)
    fig.text(0.5, 0.916,
             "Discovery strictly on 2021–2023 (zero 2024–2025 test-set peeking)  |  "
             "2023 Val Matched: n = 491 tornadic vs. 982 twin rows (med ΔV = 17.0 vs. 17.0 m/s, STP = 1.89 vs. 1.68)",
             ha='center', fontsize=9.6, color=SUB)

    out_p = PLOTS_DIR / 'twin_difference_composite.png'
    fig.savefig(out_p, dpi=180, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out_p}")


def make_progress_plot(step3, step2):
    hl = step3['headline_test_2023frozen']
    nws_u = step3['nws_reference']['union']
    nws_i = step3['nws_reference']['init']

    systems = [
        ('P1\n30m MRMS',        0.0720, 0.9110, 0.2730, 145200,  662, '#6e7681'),
        ('P2 (S0)\n1-Radar',    hl['P2_S0_baseline']['csi_ep_pt'], hl['P2_S0_baseline']['far_ep_pt'], hl['P2_S0_baseline']['pod_pt'], hl['P2_S0_baseline']['km2_hr'], hl['P2_S0_baseline']['n_episodes'], '#8b949e'),
        ('P3 (S5f)\nFused k=2', hl['P3_S5f_frozen']['csi_ep_pt'],  hl['P3_S5f_frozen']['far_ep_pt'],  hl['P3_S5f_frozen']['pod_pt'],  hl['P3_S5f_frozen']['km2_hr'],  hl['P3_S5f_frozen']['n_episodes'],  CYAN),
        ('P3+SVS\n496 km²',  hl['P3_SVS_cmp']['csi_ep_pt'],    hl['P3_SVS_cmp']['far_ep_pt'],    hl['P3_SVS_cmp']['pod_pt'],    hl['P3_SVS_cmp']['km2_hr'],    hl['P3_SVS_cmp']['n_episodes'],    TEAL),
        ('P4+SVS\n499 km²',    hl['P4_SVS_cmp']['csi_ep_pt'],    hl['P4_SVS_cmp']['far_ep_pt'],    hl['P4_SVS_cmp']['pod_pt'],    hl['P4_SVS_cmp']['km2_hr'],    hl['P4_SVS_cmp']['n_episodes'],    GREEN),
        ('Meta+SVS\n498 km²',     hl['Meta_SVS_cmp']['csi_ep_pt'], hl['Meta_SVS_cmp']['far_ep_pt'], hl['Meta_SVS_cmp']['pod_pt'], hl['Meta_SVS_cmp']['km2_hr'], hl['Meta_SVS_cmp']['n_episodes'], PURPLE),
        ('NWS\nInit Poly',      nws_i['csi_ep_pt'], nws_i['far_ep_pt'], nws_i['pod_pt'], nws_i['km2_hr'], nws_i['n_episodes'], ORANGE),
        ('NWS\nUnion',          nws_u['csi_ep_pt'], nws_u['far_ep_pt'], nws_u['pod_pt'], nws_u['km2_hr'], nws_u['n_episodes'], GOLD),
    ]

    fig = plt.figure(figsize=(16.5, 10.0), facecolor=BG)
    gs = GridSpec(2, 2, figure=fig, left=0.065, right=0.965, top=0.86, bottom=0.10,
                  wspace=0.22, hspace=0.35)

    names = [s[0] for s in systems]
    csis  = [s[1] for s in systems]
    fars  = [s[2] * 100 for s in systems]
    km2s  = [s[4] / 1000.0 for s in systems]
    eps   = [s[5] for s in systems]
    cols  = [s[6] for s in systems]
    x = np.arange(len(systems))

    ax1 = fig.add_subplot(gs[0, 0])
    style_ax(ax1)
    ax1.bar(x, csis, color=cols, width=0.66, alpha=0.92, edgecolor=BG, linewidth=0.8)
    ax1.axhline(nws_i['csi_ep_pt'], color=ORANGE, linestyle='--', linewidth=1.3, alpha=0.85, label=f"NWS Init ({nws_i['csi_ep_pt']:.3f})")
    ax1.axhline(nws_u['csi_ep_pt'], color=GOLD, linestyle='--', linewidth=1.3, alpha=0.85, label=f"NWS Union ({nws_u['csi_ep_pt']:.3f})")
    for xi, v in zip(x, csis):
        ax1.text(xi, v + 0.011, f"{v:.3f}", ha='center', va='bottom', fontsize=8.4, fontweight='bold', color=TXT)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=7.9)
    ax1.set_ylim(0, 0.56)
    ax1.set_ylabel('Episode CSI (Point Touchdown)', fontsize=10, fontweight='bold')
    ax1.set_title('A. Episode CSI Progression (2023-Frozen, Locked 2024–25)', fontsize=11, fontweight='bold', pad=8)
    ax1.legend(loc='upper left', fontsize=8.0, facecolor=BG, edgecolor=GRID, labelcolor=TXT)

    ax2 = fig.add_subplot(gs[0, 1])
    style_ax(ax2)
    ax2.bar(x, fars, color=cols, width=0.66, alpha=0.92, edgecolor=BG, linewidth=0.8)
    ax2.axhline(nws_i['far_ep_pt'] * 100, color=ORANGE, linestyle='--', linewidth=1.3, alpha=0.85, label=f"NWS Init ({nws_i['far_ep_pt']*100:.1f}%)")
    ax2.axhline(nws_u['far_ep_pt'] * 100, color=GOLD, linestyle='--', linewidth=1.3, alpha=0.85, label=f"NWS Union ({nws_u['far_ep_pt']*100:.1f}%)")
    for xi, v in zip(x, fars):
        ax2.text(xi, v + 1.4, f"{v:.1f}%", ha='center', va='bottom', fontsize=8.4, fontweight='bold', color=TXT)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, fontsize=7.9)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel('Episode FAR (%) — Lower Is Better', fontsize=10, fontweight='bold')
    ax2.set_title('B. Episode False Alarm Ratio (FAR, Point Touchdown)', fontsize=11, fontweight='bold', pad=8)
    ax2.legend(loc='lower left', fontsize=8.0, facecolor=BG, edgecolor=GRID, labelcolor=TXT)

    ax3 = fig.add_subplot(gs[1, 0])
    style_ax(ax3)
    sr_g = np.linspace(0.01, 1.0, 200)
    pod_g = np.linspace(0.01, 1.0, 200)
    SR, POD = np.meshgrid(sr_g, pod_g)
    CSI = 1.0 / (1.0 / SR + 1.0 / POD - 1.0)
    cs = ax3.contour(SR, POD, CSI, levels=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                     colors='#484f58', linewidths=1.0, linestyles='-')
    ax3.clabel(cs, fmt='CSI %.1f', fontsize=7.5, colors=SUB, inline=True)
    for b in [0.5, 1.0, 1.5, 2.0, 3.0]:
        xs = np.linspace(0.01, 1.0, 100)
        ys = b * xs
        m = ys <= 1.0
        ax3.plot(xs[m], ys[m], color='#30363d', linestyle=':', linewidth=0.9)
    pts_x = [1.0 - s[2] for s in systems]
    pts_y = [s[3] for s in systems]
    ax3.plot(pts_x[:5], pts_y[:5], color=TXT, alpha=0.4, linewidth=1.3, zorder=2)
    short_lbl = ['P1', 'P2', 'P3', 'P3+SVS', 'P4+SVS', 'Meta+SVS', 'NWS Init', 'NWS Union']
    # Spread labels cleanly around cluster
    label_xy = [
        (0.016, 0.025),   # P1
        (-0.048, -0.055), # P2
        (-0.005, 0.065),  # P3
        (0.025, -0.055),  # P3+SVS
        (0.032, 0.025),   # P4+SVS
        (-0.088, -0.105), # Meta+SVS
        (0.020, -0.050),  # NWS Init
        (0.018, 0.022),   # NWS Union
    ]
    for px, py, c, sl, (dx, dy) in zip(pts_x, pts_y, cols, short_lbl, label_xy):
        mk = '*' if 'NWS' in sl else ('D' if 'SVS' in sl else 'o')
        sz = 190 if mk == '*' else (100 if mk == 'D' else 80)
        ax3.scatter(px, py, s=sz, color=c, marker=mk, edgecolor=BG, linewidth=0.9, zorder=5)
        ax3.annotate(sl, xy=(px, py), xytext=(px + dx, py + dy),
                     fontsize=7.8, fontweight='bold', color=c, zorder=6,
                     arrowprops=dict(arrowstyle='-', color=c, alpha=0.45, lw=0.7))
    ax3.set_xlim(0.0, 0.72)
    ax3.set_ylim(0.15, 1.03)
    ax3.set_xlabel('Success Ratio (1 − FAR)', fontsize=10, fontweight='bold')
    ax3.set_ylabel('Probability of Detection (POD)', fontsize=10, fontweight='bold')
    ax3.set_title('C. Roebber Performance Diagram (Upper-Right = Better)', fontsize=11, fontweight='bold', pad=8)

    ax4 = fig.add_subplot(gs[1, 1])
    style_ax(ax4)
    ax4.bar(x, km2s, color=cols, width=0.66, alpha=0.92, edgecolor=BG, linewidth=0.8)
    ax4.axhline(nws_i['km2_hr'] / 1000.0, color=ORANGE, linestyle='--', linewidth=1.3, alpha=0.85, label=f"NWS Init ({nws_i['km2_hr']/1000:.0f}k)")
    ax4.axhline(nws_u['km2_hr'] / 1000.0, color=GOLD, linestyle='--', linewidth=1.3, alpha=0.85, label=f"NWS Union ({nws_u['km2_hr']/1000:.0f}k)")
    for xi, v, ne in zip(x, km2s, eps):
        ax4.text(xi, v + 18, f"{v:.0f}k\n({ne} ep)", ha='center', va='bottom', fontsize=7.0, fontweight='bold', color=TXT)
    ax4.set_xticks(x)
    ax4.set_xticklabels(names, fontsize=7.9)
    ax4.set_ylim(0, max(max(km2s), nws_u['km2_hr']/1000.0) * 1.28)
    ax4.set_ylabel('Union Warned Area-Time (×1,000 km²-hr)', fontsize=10, fontweight='bold')
    ax4.set_title('D. Exact 10-min Union Area-Time & Total Episode Count', fontsize=11, fontweight='bold', pad=8)
    ax4.legend(loc='upper left', fontsize=8.0, facecolor=BG, edgecolor=GRID, labelcolor=TXT)

    fig.suptitle("TorCast v2 Phase 1 → Phase 4 vs. Official NWS Tornado Warnings (Locked 2024–2025 Blind Test)",
                 fontsize=14.6, fontweight='bold', color=TXT, y=0.955)
    fig.text(0.5, 0.916,
             "15 test days  |  160 monitored hours  |  205 SPC tornadoes (30 EF2+)  |  "
             "All Phase 4 thresholds, FD selection & SVS merge rules frozen strictly on 2023 validation",
             ha='center', fontsize=9.6, color=SUB)

    out_p = PLOTS_DIR / 'v2_phase4_vs_nws_progress.png'
    fig.savefig(out_p, dpi=180, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out_p}")


def write_summary_md(step2, step3, twin_json):
    hl = step3['headline_test_2023frozen']
    nws_u = step3['nws_reference']['union']
    nws_i = step3['nws_reference']['init']
    abl = step2['ablation_y_any30']
    ens = step2['ensemble_details']['y_any30']
    b = step3['bootstrap_95ci_5metric']

    def fmt_row(lbl, r):
        return (f"| {lbl} | {r['pod_pt']*100:.1f}% | {r['pod_pre']*100:.1f}% | {r['pod_ef2']*100:.1f}% | "
                f"{r['far_ep_pt']*100:.1f}% ({r['far_raw_cone']*100:.1f}%) | **{r['csi_ep_pt']:.3f}** ({r['csi_ep_trk']:.3f}) | "
                f"{r['med_lead_pre_min']:.1f}m | {r['med_area_km2']:.0f} / {r['med_union_km2']:.0f} | "
                f"{r['km2_hr']:,.0f} | {r['n_episodes']} ({r['overlap_frac']*100:.1f}%) |")

    lines = [
        "# TorCast v2 Phase 4 — Scientific Evaluation Summary",
        "*(Strictly internal under /workspace/tornado-research/torcast_v2_phase4/; TorCast v1, vectorworx.io, and GitHub untouched.)*",
        "",
        "## 1. Tornadic vs. Near-Miss Non-Tornadic Twin Difference Composite (2021–2023, Zero Test Leakage)",
        f"- **Physical-Twin Concordance (2023 Val vs. 2021–22 Train):** r = {twin_json['concordance_r_phys_23_vs_2122']:+.3f} across 510 features after equalizing dV, STP, and radar beam height.",
        f"- **2023 Val Matched Twins:** {twin_json['pairing_B_counts']['val_tor']} pre-TD tornadic rows vs. {twin_json['pairing_B_counts']['val_fa']} lookalike rows; P3-Score-Matched (p >= 0.16 both): {twin_json['pairing_A_counts']['tor_rows']} tornadic ({twin_json['pairing_A_counts']['tor_unique']} tornadoes) vs. {twin_json['pairing_A_counts']['fa_rows']} false-alarm rows.",
        "",
        "## 2. Controlled Fluid-Dynamics Ratios Ablation (y_any30, 5-seed lgb_reg, Locked 2024–25 Blind Test)",
        "| Config | Feats | VAL PR | VAL ROC | TEST PR | TEST ROC | dPR [95% CI] (P>0) | dROC [95% CI] (P>0) | FD Gain |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |",
    ]
    for nm, v in abl.items():
        bt = v['boot_test_vs_base']
        if bt is None:
            pr_s = "BASELINE"; roc_s = "BASELINE"
        else:
            pr_s = f"{bt['d_pr_mean']:+.4f} [{bt['d_pr_lo95']:+.4f}, {bt['d_pr_hi95']:+.4f}] ({bt['p_pr_gt0']:.3f})"
            roc_s = f"{bt['d_roc_mean']:+.4f} [{bt['d_roc_lo95']:+.4f}, {bt['d_roc_hi95']:+.4f}] ({bt['p_roc_gt0']:.3f})"
        lines.append(f"| {nm} | {v['n_feats']} | {v['val']['pr_auc']:.4f} | {v['val']['roc_auc']:.4f} | "
                     f"{v['test']['pr_auc']:.4f} | {v['test']['roc_auc']:.4f} | {pr_s} | {roc_s} | {v['fd_gain_share']*100:.1f}% |")

    lines += [
        "",
        f"**2023-Val Selected FD Set for Ensemble:** {ens['fd_feat_set']} ({ens['n_feats']} feats, FD gain share {ens['fd_gain_share']*100:.1f}%).",
        f"**P4 Ensemble vs. P3 Ensemble (y_any30):** TEST PR {ens['p4_test']['pr_auc']:.4f} vs. {ens['p3_test']['pr_auc']:.4f} "
        f"(dPR {ens['boot_test_p4_minus_p3']['d_pr_mean']:+.4f} [{ens['boot_test_p4_minus_p3']['d_pr_lo95']:+.4f}, {ens['boot_test_p4_minus_p3']['d_pr_hi95']:+.4f}], P={ens['boot_test_p4_minus_p3']['p_pr_gt0']:.3f}), "
        f"TEST ROC {ens['p4_test']['roc_auc']:.4f} vs. {ens['p3_test']['roc_auc']:.4f} "
        f"(dROC {ens['boot_test_p4_minus_p3']['d_roc_mean']:+.4f}, P={ens['boot_test_p4_minus_p3']['p_roc_gt0']:.3f}).",
        "",
        "## 3. 2023-Frozen Head-to-Head vs. Phase 3, NWS Init (0.378), and NWS Union (0.456)",
        "| System | TD POD | Pre-TD POD | EF2+ POD | Ep FAR (Raw) | Ep CSI (Trk) | Med Pre-TD Lead | Cone / Union km² | Union km²-hr | Ep (Overlap %) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| **Official NWS TO.W Union** | **{nws_u['pod_pt']*100:.1f}%** | 75.1% | 100.0% | **{nws_u['far_ep_pt']*100:.1f}%** | **{nws_u['csi_ep_pt']:.3f}** (0.483) | **{nws_u['med_lead_pre_min']:.1f}m** | 1,076 / — | {nws_u['km2_hr']:,.0f} | {nws_u['n_episodes']} (87.5%) |",
        f"| **Official NWS TO.W Init** | 82.0% | 67.8% | 96.7% | 58.8% | **0.378** | 17.0m | 1,076 / — | {nws_i['km2_hr']:,.0f} | {nws_i['n_episodes']} |",
        fmt_row('Phase 2 (S0, 1-radar)', hl['P2_S0_baseline']),
        fmt_row('Phase 3 (S5f, frozen)', hl['P3_S5f_frozen']),
        fmt_row('P3 + SVS Dynamic Merge', hl['P3_SVS_cmp']),
        fmt_row('P4 at Exact P3 Policy', hl['P4_at_P3_policy']),
        fmt_row('P4 No-SVS (frozen)', hl['P4_noSVS_full']),
        fmt_row('**P4 + SVS Merge (Headline)**', hl['P4_SVS_cmp']),
        fmt_row('Meta (0.5 P3 + 0.5 P4) + SVS', hl['Meta_SVS_cmp']),
        fmt_row('P4 Compact Tight-Union + SVS (U<=1.2k)', hl['P4_SVS_tight']),
        fmt_row('P4 0–45m Bridge + SVS (caveat: U=3,046 km²)', hl['P4_pre45_SVS']),
        "",
        "### Paired Day-Block Bootstrap 95% CIs (B = 1,000, 15 Test Days)",
        "| Comparison (B − A) | dCSI [95% CI] (P>0) | dFAR [95% CI] (P<0) | dPOD [95% CI] | dLead [95% CI] | dUnion km²-hr [95% CI] |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for k, v in b.items():
        lines.append(
            f"| {k} | {v['d_csi']['mean']:+.4f} [{v['d_csi']['ci95'][0]:+.4f}, {v['d_csi']['ci95'][1]:+.4f}] ({v['d_csi']['p_fav']:.3f}) | "
            f"{v['d_far']['mean']*100:+.1f}pp [{v['d_far']['ci95'][0]*100:+.1f}, {v['d_far']['ci95'][1]*100:+.1f}] ({v['d_far']['p_fav']:.3f}) | "
            f"{v['d_pod']['mean']*100:+.1f}pp [{v['d_pod']['ci95'][0]*100:+.1f}, {v['d_pod']['ci95'][1]*100:+.1f}] | "
            f"{v['d_med_lead_pre_min']['mean']:+.1f}m [{v['d_med_lead_pre_min']['ci95'][0]:+.1f}, {v['d_med_lead_pre_min']['ci95'][1]:+.1f}] | "
            f"{v['d_union_km2hr']['mean']:+,.0f} [{v['d_union_km2hr']['ci95'][0]:+,.0f}, {v['d_union_km2hr']['ci95'][1]:+,.0f}] |"
        )

    lines += ["", "## 4. NLCD 2021 Urban Imperviousness Bias Audit"]
    for lbl, bv in step3['nlcd_bias_audit'].items():
        lines.append(f"- {lbl}: Pearson r = {bv['pearson_r_pred']:+.4f}, Spearman rho = {bv['spearman_rho']:+.4f}, residual r = {bv['pearson_r_resid']:+.4f} (n = {bv['n']:,})")

    lines += ["", "## 5. Saved Plots",
              f"- {PLOTS_DIR / 'twin_difference_composite.png'}",
              f"- {PLOTS_DIR / 'v2_phase4_vs_nws_progress.png'}"]

    (P4_DIR / 'summary.md').write_text('\n'.join(lines) + '\n')
    print(f"Saved {P4_DIR / 'summary.md'}")


def main():
    twin_json = json.load(open(P4_CACHE / 'matched_twin_composite.json'))
    step2 = json.load(open(P4_CACHE / 'step2_metrics.json'))
    step3 = json.load(open(P4_CACHE / 'step3_results.json'))

    make_twin_plot(twin_json)
    make_progress_plot(step3, step2)
    write_summary_md(step2, step3, twin_json)

    combined = {
        'phase': 'TorCast v2 Phase 4 (Fluid Dynamics Ratios + Twin Composite + SVS Dynamic Episode Merging)',
        'scope': 'STRICTLY INTERNAL — TorCast v1, vectorworx.io, and GitHub untouched',
        'twin_composite_summary': {
            'concordance_r_phys_23_vs_2122': twin_json['concordance_r_phys_23_vs_2122'],
            'concordance_r_A_vs_2122': twin_json['concordance_r_A_vs_2122'],
            'pairing_A_counts': twin_json['pairing_A_counts'],
            'pairing_B_counts': twin_json['pairing_B_counts'],
            'top_15_replicated': twin_json['top_35_replicated'][:15],
            'top_15_fd': twin_json['top_25_fd'][:15],
        },
        'step2_fd_ablation_and_ensemble': step2,
        'step3_svs_policy_and_benchmark': step3,
        'plots': [
            str(PLOTS_DIR / 'twin_difference_composite.png'),
            str(PLOTS_DIR / 'v2_phase4_vs_nws_progress.png'),
        ],
    }
    with open(P4_DIR / 'results.json', 'w') as fout:
        json.dump(combined, fout, indent=2)
    print(f"Saved {P4_DIR / 'results.json'}")


if __name__ == '__main__':
    main()
