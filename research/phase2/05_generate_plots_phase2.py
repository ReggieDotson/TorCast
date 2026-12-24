"""Generate Phase 2 Diagnostic & Story Plots:
1. ./phase2/plots/phase2_block_ablation.png
2. ./phase2/plots/macro_76yr_and_hit_twice.png
"""
import os
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

P2 = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase2"
PLOT_DIR = P2 / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)
P1B_MET = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1b/metrics/metrics_1b_2022_2023.json"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8,
    "grid.color": "#dddddd",
    "grid.linewidth": 0.7,
    "figure.facecolor": "white",
    "axes.facecolor": "#fafafa",
})


def make_ablation_plot():
    m2 = json.loads((P2 / "metrics" / "phase2_ablation_2022_2023.json").read_text())
    m1b = json.loads(P1B_MET.read_text())

    label_map = {
        "phase1a": "Phase 1a\n(ASOS+Terr.)",
        "0_phase1b_base": "Phase 1b\n(328 feats)",
        "1_plus_blockA_ratios": "+ Block A\nRatios (+28)",
        "2_plus_blockB_bayes_all": "+ Block B\nBayes (+22)",
        "2b_plus_blockB_priors_only": "+ Block B'\nPriors (+17)",
        "3_plus_blockC_urban_water": "+ Block C\nUrb/Wat (+24)",
        "4_plus_blockD_macro": "+ Block D\nMacro (+42)",
        "5_all_blocks_combined": "All Blocks\n(444 feats)",
        "6_core_BC_no_macro": "Core B'+C\n(369, no D)",
        "7_core_ABC_no_macro": "Core A+B'+C\n(397, no D)",
    }

    fig, axes = plt.subplots(2, 2, figsize=(17.0, 10.2), sharex="col")
    fig.subplots_adjust(hspace=0.26, wspace=0.22, top=0.87, bottom=0.16, left=0.065, right=0.985)

    for col_i, (hz, hz_title) in enumerate([("y_1_6h", "1–6 hr Horizon"), ("y_1_2h", "1–2 hr Horizon")]):
        p1a = m1b["phase1a_validation_2022_2023"][hz]
        rows = [("Phase 1a\n(ASOS+Terr.)", p1a["pr_auc"], p1a["pr_auc"], p1a["bss_vs_climo"], p1a["bss_vs_climo"], "base1a")]
        for r in m2["ablation"][hz]:
            # Skip duplicate 2_plus_blockB_bayes_all when identical to 2b_plus_blockB_priors_only for clarity
            if r["name"] == "2_plus_blockB_bayes_all":
                continue
            lbl = label_map.get(r["name"], r["name"])
            if r["name"] == "0_phase1b_base":
                tag = "base1b"
            elif r["name"] in ("6_core_BC_no_macro", "7_core_ABC_no_macro"):
                tag = "core"
            elif r["name"] == "4_plus_blockD_macro":
                tag = "macro"
            else:
                tag = "blk"
            rows.append((lbl, r["isotonic"]["pr_auc"], r["beta_cal"]["pr_auc"],
                         r["isotonic"]["bss_vs_climo"], r["beta_cal"]["bss_vs_climo"], tag))

        # Append tuned 3-seed GBDT, ExtraTrees (if present), and Blend from tuning list
        for t in m2["tuning"][hz]:
            nm = t["name"]
            if nm.startswith("8_tuned_3seed_"):
                rows.append(("Tuned 3-Seed\nLGB", t["isotonic"]["pr_auc"], t["beta_cal"]["pr_auc"],
                             t["isotonic"]["bss_vs_climo"], t["beta_cal"]["bss_vs_climo"], "tuned"))
            elif "extratrees" in nm and nm != "9_blend_gbdt_extratrees":
                rows.append(("ExtraTrees\n(Core)", t["isotonic"]["pr_auc"], t["beta_cal"]["pr_auc"],
                             t["isotonic"]["bss_vs_climo"], t["beta_cal"]["bss_vs_climo"], "et"))
            elif nm == "9_blend_gbdt_extratrees":
                rows.append(("Blend 55/45\nLGB + ET", t["isotonic"]["pr_auc"], t["beta_cal"]["pr_auc"],
                             t["isotonic"]["bss_vs_climo"], t["beta_cal"]["bss_vs_climo"], "blend"))

        labels = [x[0] for x in rows]
        pr_iso = [x[1] for x in rows]
        pr_beta = [x[2] for x in rows]
        bss_iso = [x[3] for x in rows]
        bss_beta = [x[4] for x in rows]
        tags = [x[5] for x in rows]
        x = np.arange(len(labels))
        w = 0.37

        from matplotlib.patches import Patch
        legend_handles = [Patch(facecolor="#BBBBBB", edgecolor="#222222", label="Isotonic Cal (left bar of each pair)"),
                          Patch(facecolor="#555555", edgecolor="#222222", label="Beta Cal (right bar of each pair)")]
        cmap_iso = {
            "base1a": "#9AA0A6", "base1b": "#4E79A7", "blk": "#6BAED6",
            "macro": "#E09F3E", "core": "#E76F51", "tuned": "#2A9D8F",
            "et": "#52B788", "blend": "#1B4332",
        }
        cmap_beta = {
            "base1a": "#B0B5BA", "base1b": "#1F4E79", "blk": "#3182BD",
            "macro": "#9E6A15", "core": "#B84327", "tuned": "#1B6B62",
            "et": "#2D6A4F", "blend": "#081C15",
        }

        # Top row: PR-AUC
        ax = axes[0, col_i]
        b1 = ax.bar(x - w/2, pr_iso, width=w, color=[cmap_iso[t] for t in tags], edgecolor="#222222", linewidth=0.5, label="Isotonic Cal")
        b2 = ax.bar(x + w/2, pr_beta, width=w, color=[cmap_beta[t] for t in tags], edgecolor="#222222", linewidth=0.5, label="Beta Cal")
        ax.axhline(pr_iso[1], color="#4E79A7", linestyle=":", linewidth=1.2, alpha=0.85)
        ax.axhline(pr_beta[1], color="#1F4E79", linestyle="--", linewidth=1.1, alpha=0.75)
        ymax_pr = max(max(pr_iso), max(pr_beta))
        for rect in b1:
            ax.text(rect.get_x() + rect.get_width()/2, rect.get_height() + ymax_pr * 0.012,
                    f"{rect.get_height():.4f}", ha="center", va="bottom", fontsize=6.0, rotation=90)
        for rect in b2:
            ax.text(rect.get_x() + rect.get_width()/2, rect.get_height() + ymax_pr * 0.012,
                    f"{rect.get_height():.4f}", ha="center", va="bottom", fontsize=6.0, rotation=90, color="#111111")
        ax.set_ylim(0, ymax_pr * 1.30)
        ax.set_ylabel("PR-AUC (Higher = Better)")
        ax.set_title(f"{hz_title} — Validation PR-AUC (4,607,760 Cell-Hours)")
        ax.grid(axis="y", alpha=0.6)
        ax.legend(handles=legend_handles, loc="upper left", fontsize=8, frameon=True)

        # Bottom row: Brier Skill Score (BSS)
        ax2 = axes[1, col_i]
        ax2.axhline(0.0, color="#222222", linewidth=0.9)
        ax2.axhline(bss_iso[1], color="#4E79A7", linestyle=":", linewidth=1.2, alpha=0.85)
        c1 = ax2.bar(x - w/2, bss_iso, width=w, color=[cmap_iso[t] for t in tags], edgecolor="#222222", linewidth=0.5, label="Isotonic Cal")
        c2 = ax2.bar(x + w/2, bss_beta, width=w, color=[cmap_beta[t] for t in tags], edgecolor="#222222", linewidth=0.5, label="Beta Cal")
        ymin = min(min(bss_iso), min(bss_beta), 0.0)
        ymax = max(max(bss_iso), max(bss_beta))
        pad = (ymax - ymin) * 0.28
        ax2.set_ylim(ymin - (0.65 * pad if ymin < 0 else 0.12 * pad), ymax + pad)
        for rect in list(c1) + list(c2):
            v = rect.get_height()
            va = "bottom" if v >= 0 else "top"
            dy = pad * 0.04 if v >= 0 else -pad * 0.04
            ax2.text(rect.get_x() + rect.get_width()/2, v + dy, f"{v:+.4f}",
                     ha="center", va=va, fontsize=5.8, rotation=90)
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, rotation=28, ha="right", fontsize=7.6)
        ax2.set_ylabel("Brier Skill Score vs. Climo (Higher = Better)")
        ax2.set_title(f"{hz_title} — Validation Brier Skill Score (BSS)")
        ax2.grid(axis="y", alpha=0.6)

    fig.suptitle(
        "Phase 2 Block-by-Block Ablation, Tuning & Blending (Out-of-Sample 2022–2023; 2024–2025 Locked)",
        fontsize=14, fontweight="bold", y=0.955
    )
    fig.text(
        0.5, 0.916,
        "Trained strictly on 2015–2021 (year-blocked LOYO OOF CV for feature selection & tuning). Dotted/dashed lines mark Phase 1b baseline (328 features).",
        ha="center", fontsize=9.6, color="#444444"
    )
    out = PLOT_DIR / "phase2_block_ablation.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print("Saved", out)


def make_macro_and_hit_twice_plot():
    mac = json.loads((P2 / "metrics" / "macro_76yr_stats.json").read_text())
    ht = json.loads((P2 / "metrics" / "hit_twice_1950_2023.json").read_text())

    want = [
        ("reg_pcpn_anom_MAM", "Spring Precip Anom (MAM)"),
        ("pdo_ANN", "PDO Index (Pacific Decadal)"),
        ("gulf_sst_anom_MAM", "Gulf of Mexico SST Anom (MAM)"),
        ("nino34_anom_MAM", "ENSO Niño 3.4 Anom (MAM)"),
        ("ap_geomag_ANN", "Geomagnetic Ap Index (Annual)"),
        ("f107_solar_ANN", "Solar F10.7 cm Flux (Annual)"),
        ("sunspot_ANN", "SILSO Sunspot Number (Annual)"),
        ("amo_ANN", "AMO Index (Atlantic Multi-dec.)"),
        ("prior_djf_snow_anom", "Prior-Winter NA Snow (1967–23)"),
        ("prior_yr_wf_log_acres", "Prior-Yr US Wildfires (1984–23)"),
        ("ao_JF", "AO Index (Jan–Feb)"),
        ("nao_JF", "NAO Index (Jan–Feb)"),
        ("gulf_sst_anom_ANN", "Gulf SST Anom (Annual)"),
    ]
    ef2_map = {d["predictor"]: d for d in mac["ef2_1950_2023"]}
    all_map = {d["predictor"]: d for d in mac["all_1950_2023"]}
    ef2_mod_map = {d["predictor"]: d for d in mac["ef2_1970_2023"]}

    lbls = [lbl for k, lbl in want]
    r_ef2 = [ef2_map[k]["pearson_r"] for k, _ in want]
    q_ef2 = [ef2_map[k]["fdr_q_pearson"] for k, _ in want]
    p_ef2 = [ef2_map[k]["pearson_p"] for k, _ in want]
    r_all = [all_map[k]["pearson_r"] for k, _ in want]
    r_mod = [ef2_mod_map.get(k, {}).get("pearson_r", np.nan) for k, _ in want]

    fig = plt.figure(figsize=(16.0, 8.5))
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.28, 1.0], height_ratios=[1.0, 1.15],
                           wspace=0.25, hspace=0.40, left=0.19, right=0.96, top=0.85, bottom=0.09)

    # LEFT PANEL: 76-year macro correlations (spans both rows)
    axL = fig.add_subplot(gs[:, 0])
    y = np.arange(len(lbls))[::-1]
    h = 0.28
    axL.axvline(0, color="#222222", linewidth=1.0)
    axL.axvspan(-0.229, 0.229, color="#EEEEEE", alpha=0.65, zorder=0, label="Approx. |r| < 0.23 (p>0.05, n=74)")
    axL.barh(y + h, r_all, height=h, color="#D4A373", alpha=0.72, edgecolor="#555555", linewidth=0.4, label="All Tornadoes 1950–2023 (incl. EF0 drift)")
    axL.barh(y, r_ef2, height=h, color="#2A9D8F", edgecolor="#1B4332", linewidth=0.6, label="EF2+ Tornadoes 1950–2023 (drift-robust)")
    axL.barh(y - h, r_mod, height=h, color="#264653", alpha=0.88, edgecolor="#111111", linewidth=0.4, label="EF2+ Modern Era 1970–2023")

    # Place each EF2+ label beyond the outermost bar of its group so it never overlaps a bar.
    for yi, rv, pv, qv, ra, rm in zip(y, r_ef2, p_ef2, q_ef2, r_all, r_mod):
        grp = [v for v in (rv, ra, rm) if np.isfinite(v)]
        if rv >= 0:
            xpos, ha = max(max(grp), 0.0) + 0.015, "left"
        else:
            xpos, ha = min(min(grp), 0.0) - 0.015, "right"
        axL.text(xpos, yi, f"{rv:+.2f} (p={pv:.2f}, q={qv:.2f})", va="center", ha=ha, fontsize=6.9, color="#111111")

    axL.set_yticks(y)
    axL.set_yticklabels(lbls, fontsize=8.8)
    axL.set_xlim(-0.98, 0.98)
    axL.set_xlabel("Pearson Correlation (r) with Annual MS/AL/TN Tornado Count")
    axL.set_title("74-Year Macro 'Haystack' Check: Reporting Drift vs. EF2+ Signal")
    axL.grid(axis="x", alpha=0.5)
    axL.legend(loc="lower left", fontsize=7.5, frameon=True)

    # RIGHT TOP: Annual "Hit Twice" Conditional Probability (Raw vs Geography-Controlled)
    axRT = fig.add_subplot(gs[0, 1])
    axRT_r = axRT.twinx()
    p_no = 100 * ht["raw_1951_2023"]["p_hit_given_prev_no_hit"]
    p_yes = 100 * ht["raw_1951_2023"]["p_hit_given_prev_hit"]
    or_raw = ht["raw_1951_2023"]["odds_ratio"]
    or_mh = ht["within_cell_mantel_haenszel_1970_2023"]["odds_ratio"]
    or_lr = ht["logistic_prev_hit_controlling_prior_and_year_1970_2023"]["odds_ratio_prev_hit"]

    bL = axRT.bar([0, 1], [p_no, p_yes], width=0.58, color=["#8ECAE6", "#E76F51"], edgecolor="#222222", linewidth=0.6)
    axRT.set_ylim(0, 44)
    axRT.set_ylabel("Annual Hit Probability (%)", color="#1D3557", fontsize=8.8)
    for rect, v in zip(bL, [p_no, p_yes]):
        axRT.text(rect.get_x() + rect.get_width()/2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    bR = axRT_r.bar([2.3, 3.3, 4.3], [or_raw, or_mh, or_lr], width=0.58, color=["#F4A261", "#457B9D", "#2A9D8F"], edgecolor="#222222", linewidth=0.6)
    axRT_r.plot([1.65, 4.9], [1.0, 1.0], color="#555555", linestyle="--", linewidth=0.9, zorder=3)
    axRT_r.set_xlim(-0.6, 4.9)
    axRT.set_xlim(-0.6, 4.9)
    axRT_r.set_ylim(0, 2.3)
    axRT_r.set_ylabel("Odds Ratio (1.0 = No Effect)", color="#2A9D8F", fontsize=8.8)
    for rect, v in zip(bR, [or_raw, or_mh, or_lr]):
        axRT_r.text(rect.get_x() + rect.get_width()/2, v + 0.05, f"{v:.2f}×", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    axRT.set_xticks([0, 1, 2.3, 3.3, 4.3])
    axRT.set_xticklabels(["Not Hit\nLast Yr", "Hit\nLast Yr", "Raw OR\n(1951–23)", "Ctrl Cell Geo\n(MH 70–23)", "Ctrl Prior+Yr\n(Logit 70–23)"], fontsize=7.6)
    axRT.axvline(1.65, color="#AAAAAA", linestyle=":", linewidth=1.0)
    axRT.set_title("Annual 'Hit Twice' Odds (263 MS/AL/TN 40 km Cells, 7,215 Tornadoes)")
    axRT.grid(axis="y", alpha=0.4)

    # RIGHT BOTTOM: Multi-Timescale Recurrence Lift Curve (1990-2023)
    axRB = fig.add_subplot(gs[1, 1])
    rec = ht["recurrence_by_time_window_1990_2023"]
    wlabels = [r["window"] for r in rec]
    lifts = [r["lift_vs_cell_rate"] for r in rec]
    emp_ps = [100 * r["emp_prob"] for r in rec]
    xw = np.arange(len(wlabels))

    axRB.bar(xw, lifts, width=0.58, color="#457B9D", edgecolor="#1D3557", linewidth=0.6)
    axRB.set_yscale("log")
    axRB.axhline(1.0, color="#222222", linestyle="--", linewidth=0.9, label="1.0× = Cell's own baseline rate")
    axRB.set_ylim(0.7, 1500)
    for xi, lv, ep in zip(xw, lifts, emp_ps):
        axRB.text(xi, lv * 1.16, f"{lv:.1f}×\n({ep:.2f}%)", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    axRB.set_xticks(xw)
    axRB.set_xticklabels(wlabels, fontsize=8.2)
    axRB.set_ylabel("Repeat-Hit Lift vs. Cell Baseline (log scale)")
    axRB.set_title("Same-Cell Recurrence Clustering by Time Window (1990–2023)")
    axRB.grid(axis="y", which="both", alpha=0.45)
    axRB.legend(loc="upper right", fontsize=7.5, frameon=True)

    fig.suptitle(
        "Macro Earth-System Haystack Test (1950–2023) & Empirical 'Hit Twice' Bayesian Analysis",
        fontsize=14, fontweight="bold", y=0.955
    )
    fig.text(
        0.5, 0.908,
        "Annual EF2+ (1950–2023): no macro predictor survives BH-FDR (Pearson q ≥ 0.37, Spearman q ≥ 0.29); seasonal MAM precip vs MAM EF2+ ρ=+0.42 (q=0.004).\n"
        "Annual 'hit twice' boost drops from 1.79× OR raw → 1.12× OR (p=0.009) controlling for geography & year; short-term clustering is huge (455.9× at 1–6 hr).",
        ha="center", fontsize=8.8, color="#444444"
    )
    out = PLOT_DIR / "macro_76yr_and_hit_twice.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    make_ablation_plot()
    make_macro_and_hit_twice_plot()
