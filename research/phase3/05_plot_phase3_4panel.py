"""Phase 3 Phase 3 ablation 4-panel figure.
A: 1-6 hr ablation (ISO PR-AUC bars + lift, Within-Hour Recall@20 line)
B: 1-2 hr ablation (same)
C: NLCD urban/water spotter-bias audit (EF0/EF1 vs EF2+; day vs night partial correlations)
D: 5-day block bootstrap delta significance + multi-lead monotonicity check
"""
import os
import json, textwrap
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

P3 = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase3"
MET = P3 / "metrics/phase3_ablation_2022_2023.json"
NLCD = P3 / "metrics/nlcd_bias_audit.json"
OUT = P3 / "plots/phase3_ablation.png"
BSSF = P3 / "metrics/phase3_bootstrap_bss_posthoc.json"
BSS_KEY = {"bootstrap_vs_p2_clean": "champ_vs_p2_clean", "bootstrap_vs_p3_0_realtime": "champ_vs_p3_0_realtime", "bootstrap_p31_vs_p30": "p31_vs_p30"}

SHORT = {
    "0_P1b_reference": "P1b\nBase",
    "1_P2_clean_baseline": "P2\nClean",
    "2a_R0_no_recency": "R0\nNo rec.",
    "2b_R4_delayed_30d_SPC": "R4\n30d SPC",
    "2c_R1_retro_SPC_DIAG_ONLY": "R1*\nRetro",
    "3_P3_0_realtime_honest": "P3.0\nRT warn",
    "3b_P3_0b_plus_Block_B_doy": "P3.0b\n+B_doy",
    "4_P3_1_plus_earlier_HRRR_UH": "P3.1\n+UH t-2h",
    "5_P3_2_plus_storm_motion_adv": "P3.2\n+Storm mot.",
    "5b_P3_2b_plus_Block_B_doy": "P3.2b\n+B_doy",
    "6a_P3_3_two_stage_occ_x_loc": "P3.3a\n2-stage",
    "6b_P3_3_two_stage_lambdarank": "P3.3b\nRanker",
    "6c_P3_3_two_stage_S1xS2raw": "P3.3c\nS1xS2",
    "7_P3_3_hybrid_champion": "P3.3\nHybrid",
}

def color_for(n):
    if n.startswith("0_"): return "#64748b"
    if n.startswith("1_"): return "#1e3a8a"
    if n.startswith("2c_"): return "#d97706"
    if n.startswith("2"): return "#cbd5e1"
    if n.startswith("3b"): return "#22d3ee"
    if n.startswith("3_"): return "#0284c7"
    if n.startswith("4_"): return "#0d9488"
    if n.startswith("5b"): return "#34d399"
    if n.startswith("5_"): return "#059669"
    if n.startswith("6"): return "#a78bfa"
    if n.startswith("7_"): return "#15803d"
    return "#334155"

def panel_ablation(ax, d, hz, title):
    exps = d["experiments"][hz]
    names = [e["name"] for e in exps]
    x = np.arange(len(names))
    pr = [e["isotonic"]["pr_auc"] for e in exps]
    lift = [e["isotonic"]["pr_auc_lift"] for e in exps]
    r20 = [100 * e["isotonic"]["recall_at_20"] for e in exps]
    champ = d["champion"][hz]["name"]
    edges = ["black" if n == champ else "none" for n in names]
    lws = [1.8 if n == champ else 0 for n in names]
    ax.bar(x, pr, color=[color_for(n) for n in names], width=0.72, edgecolor=edges, linewidth=lws, zorder=3)
    ax.axhline(pr[1], color="#1e3a8a", ls=":", lw=1.1, zorder=2)
    ymax = max(pr) * 1.32
    ax.set_ylim(0, ymax)
    for i, (v, l) in enumerate(zip(pr, lift)):
        ax.text(i, v + ymax * 0.012, f"{v:.4f}\n{l:.0f}x", ha="center", va="bottom", fontsize=6.2,
                fontweight="bold" if names[i] == champ else "normal", color="#0f172a", linespacing=0.95)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT.get(n, n) for n in names], fontsize=7)
    ax.set_ylabel("2022–2023 ISO PR-AUC")
    ax.grid(axis="y", ls="--", alpha=0.4, zorder=0)
    ax2 = ax.twinx()
    ax2.plot(x, r20, color="#dc2626", marker="o", ms=4.5, lw=1.6, zorder=5)
    ax2.set_ylim(0, max(r20) * 2.6)
    ax2.set_ylabel("Within-Hour Recall@20 (%)", color="#dc2626")
    ax2.tick_params(axis="y", colors="#dc2626")
    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=8)
    h = [Patch(facecolor="#1e3a8a", label="P2 clean baseline (dotted line)"),
         Patch(facecolor="white", edgecolor="black", linewidth=1.5, label=f"OOF champion: {SHORT.get(champ, champ).replace(chr(10), ' ')}"),
         Patch(facecolor="#d97706", label="R1* retrospective SPC (diagnostic only)"),
         Line2D([0], [0], color="#dc2626", marker="o", ms=4.5, label="Within-Hour Recall@20 (right axis)")]
    ax.legend(handles=h, loc="upper left", fontsize=7.2, framealpha=0.92)

NICE = {
    "c_imp21_mean": "Impervious % (mean, 2021)", "c_imp21_p90": "Impervious % (p90)",
    "c_imp21_p99": "Impervious % (p99)", "c_imp21_gt20_frac": "Frac. impervious >20%",
    "c_imp21_gt50_frac": "Frac. impervious >50%", "c_imp_growth_11_21": "Impervious growth 2011–21",
    "c_imp_growth_01_21": "Impervious growth 2001–21", "c_dev_open_low_frac": "Developed open/low frac.",
    "c_dev_med_high_frac": "Developed med/high frac.", "c_non_green_frac": "Non-green frac.",
    "c_forest_green_frac": "Forest/green frac.", "c_cropland_frac": "Cropland frac.",
    "c_water_nlcd_frac": "NLCD water frac.", "c_large_water_frac": "Large-water frac.",
    "c_dist_large_water_km": "Dist. to large water (km)", "c_log_dist_large_water": "log dist. to large water",
    "c_water_edge_density": "Water-edge density", "c_upstream_water_SW120": "Upstream water (SW 120 km)",
    "c_upstream_imp_SW120": "Upstream impervious (SW 120 km)", "c_urban_rural_imp_contrast": "Urban–rural impervious contrast",
    "c_urban_rural_ng_contrast": "Urban–rural non-green contrast",
}

def panel_nlcd(ax, n):
    pc = n["partial_corr_all_263_log1p"]
    feats = list(pc.keys())
    feats = sorted(feats, key=lambda f: pc[f]["all_2001_2023"]["pearson_r"])
    y = np.arange(len(feats))
    series = [("ef0_ef1", "EF0/EF1", "#2563eb", "o", -0.27),
              ("ef2_plus", "EF2+", "#b91c1c", "D", -0.09),
              ("daytime_12_24z", "Day (12–24Z)", "#f59e0b", "^", 0.09),
              ("nighttime_00_12z", "Night (00–12Z)", "#4c1d95", "v", 0.27)]
    for key, lab, c, m, off in series:
        r = [pc[f][key]["pearson_r"] for f in feats]
        sig = [pc[f][key]["pearson_p"] < 0.05 for f in feats]
        ax.scatter([v for v, s in zip(r, sig) if s], [yy + off for yy, s in zip(y, sig) if s], color=c, marker=m, s=26, label=lab, zorder=3)
        ax.scatter([v for v, s in zip(r, sig) if not s], [yy + off for yy, s in zip(y, sig) if not s], facecolor="white", edgecolor=c, marker=m, s=26, zorder=3)
    ax.axvline(0, color="#334155", lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels([NICE.get(f, f) for f in feats], fontsize=7.2)
    ax.set_ylim(-0.7, len(feats) - 0.3)
    ax.set_xlabel("Partial correlation (lat/lon controlled) with log(1 + tornado count per cell)")
    ax.grid(axis="x", ls="--", alpha=0.4)
    ax.set_title("C. NLCD urban/water spotter-bias audit (SPC tornadoes 2001–2023, 263 cells)", fontsize=11.5, fontweight="bold", pad=8)
    ax.legend(loc="lower right", fontsize=7.4, framealpha=0.92, title="Filled = p<0.05, open = n.s.", title_fontsize=7)

def fmt_p(p):
    return "p<0.004" if p == 0 else f"p={p:.3f}"

def panel_boot(ax, d):
    rows = []
    bss = json.loads(BSSF.read_text()) if BSSF.exists() else {}
    for hz, hlab in [("y_1_6h", "1–6 hr"), ("y_1_2h", "1–2 hr")]:
        for key, lab in [("bootstrap_vs_p2_clean", "Champ vs P2 clean"),
                         ("bootstrap_vs_p3_0_realtime", "Champ vs P3.0 RT"),
                         ("bootstrap_p31_vs_p30", "P3.1 UH vs P3.0 RT")]:
            b = d.get(key, {}).get(hz)
            if b: rows.append((f"{hlab}: {lab}", b, bss.get(hz, {}).get(BSS_KEY[key])))
    rows = rows[::-1]
    y = np.arange(len(rows))
    for i, (lab, b, bs) in enumerate(rows):
        lo, hi = b["delta_pr_auc_ci95"]
        sig = not (lo <= 0 <= hi)
        c = "#15803d" if sig else "#94a3b8"
        ax.plot([lo, hi], [i, i], color=c, lw=2.4, solid_capstyle="round")
        ax.plot(b["delta_pr_auc"], i, "o", color=c, ms=6)
        ax.text(1.02, i, f"Δ={b['delta_pr_auc']:+.4f} [{lo:+.4f}, {hi:+.4f}] {fmt_p(b['delta_pr_auc_p_twosided'])}\n"
                f"ΔR@20={100*b['delta_recall20']:+.1f} pp {fmt_p(b['delta_recall20_p_twosided'])}"
                + (f"\nΔBSS={bs['delta_bss']:+.4f} [{bs['delta_bss_ci95'][0]:+.4f}, {bs['delta_bss_ci95'][1]:+.4f}] {fmt_p(bs['delta_bss_p_twosided'])}" if bs else ""),
                transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=7.0, clip_on=False, linespacing=1.1)
    ax.axvline(0, color="#b91c1c", ls="--", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("Δ 2022–2023 ISO PR-AUC (5-day block bootstrap, 500 resamples, 95% CI)")
    ax.grid(axis="x", ls="--", alpha=0.4)
    ax.set_title("D. 5-day block bootstrap ΔPR-AUC / ΔBSS significance & monotonicity", fontsize=11.5, fontweight="bold", pad=8)
    mono = d.get("monotonicity", {})
    lines = ["Monotonicity P(1–2 hr) ≤ P(1–6 hr):"]
    for tag, m in mono.items():
        b = m["before"]; a = m["after_clip_p12_le_p16"]
        lines.append(f"  {tag}: before {b['violation_rate_pct']:.3f}% ({b['n_violations']:,}/{b['n_total']:,}, max excess {b['max_excess']:.4f}) → clip {a['violation_rate_pct']:.3f}%")
        lines.append(f"     1–2 hr PR-AUC {m['p12_orig_pr_bss'][0]:.5f}→{m['p12_clipped_pr_bss'][0]:.5f}, BSS {m['p12_orig_pr_bss'][1]:+.5f}→{m['p12_clipped_pr_bss'][1]:+.5f}; "
                     f"1–6 hr PR-AUC {m['p16_orig_pr_bss'][0]:.5f}→{m['p16_raised_pr_bss'][0]:.5f} (raise)")
    if not mono:
        lines.append("  (not computed)")
    ax.text(0.0, -0.20, "\n".join(lines), transform=ax.transAxes, fontsize=7.4, va="top", ha="left", family="monospace",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#f1f5f9", edgecolor="#cbd5e1"))

def main():
    d = json.loads(MET.read_text())
    n = json.loads(NLCD.read_text())
    fig = plt.figure(figsize=(17, 14), dpi=170)
    gs = fig.add_gridspec(2, 2, left=0.105, right=0.905, top=0.905, bottom=0.15, hspace=0.42, wspace=0.80,
                          width_ratios=[1.05, 1.0])
    axA = fig.add_subplot(gs[0, 0]); axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, 0]); axD = fig.add_subplot(gs[1, 1])
    panel_ablation(axA, d, "y_1_6h", "A. 1–6 hr horizon — Phase 3 ablation progression")
    panel_ablation(axB, d, "y_1_2h", "B. 1–2 hr horizon — Phase 3 ablation progression")
    panel_nlcd(axC, n)
    panel_boot(axD, d)
    fig.suptitle("Phase 3 Phase 3 Ablation — MS/AL/TN Tornado Forecasting (2022–2023 validation)", fontsize=15, fontweight="bold", y=0.965)
    fig.text(0.5, 0.935, f"2024–2025 test set: {d['test_set_status']}  |  Bars: isotonic PR-AUC with lift over base rate  |  Champion selected by training OOF PR-AUC",
             ha="center", fontsize=9.5, color="#475569")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=170)
    print("Saved", OUT, OUT.stat().st_size)

if __name__ == "__main__":
    main()
