"""Publication-grade 4-panel evaluation chart for the strictly frozen 2024-2025 tornado blind test."""
import os
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

OUT = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "final_test_2024_2025"
RES = json.loads((OUT / "metrics" / "test_2024_2025_results.json").read_text())
VAL_YR = json.loads((OUT / "metrics" / "val_2022_2023_by_year.json").read_text())
P4_VAL = json.loads(Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase4/metrics/phase4_raw_physics_ablation_2022_2023.json".read_text())

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8,
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#fbfcfd",
    "grid.color": "#d9dee3",
    "grid.linewidth": 0.6,
})

MODELS = [
    ("P4_0_repro_P3_champion", "Phase 3 Champion\n(549/577 feat)", "#1f4e79"),
    ("P4_2_plus_GLM", "+GOES GLM\nLightning", "#d97706"),
    ("P4_4_plus_ALL_raw_physics", "All 3 Raw Physics\n(SRH05+GLM+MRMS)", "#0f766e"),
]

# Lookup helper for Phase 4 full 2022-2023 val
def get_val(name, hz, clipped=False):
    if clipped:
        return P4_VAL["monotonicity"][name]["iso"]["p12_clipped_pr_auc"], P4_VAL["monotonicity"][name]["iso"]["p12_clipped_pr_auc_lift"]
    for e in P4_VAL["experiments"][hz]:
        if e["name"] == name:
            return e["isotonic"]["pr_auc"], e["isotonic"]["pr_auc_lift"]
    raise KeyError(name)

fig = plt.figure(figsize=(14.5, 9.8), dpi=180)
gs = gridspec.GridSpec(2, 2, hspace=0.36, wspace=0.25, left=0.065, right=0.97, top=0.885, bottom=0.075)

fig.suptitle(
    "MS/AL/TN Tornado Nowcast — Locked 2024–2025 Blind Test Evaluation (4.61M Cell-Hours)",
    fontsize=14, fontweight="bold", y=0.955, color="#111827"
)
fig.text(
    0.5, 0.918,
    "Strictly frozen models & 2015–2021 OOF isotonic calibrators · Zero retraining, tuning, or recalibration · SPC priors frozen ≤ 2021 · GOES-16 → GOES-19 on 2025-04-07",
    ha="center", fontsize=9.2, color="#4b5563"
)

# Panel A: 2022-2023 Val vs 2024-2025 Blind Test ISO PR-AUC (1-6h and 1-2h clipped)
ax1 = fig.add_subplot(gs[0, 0])
x = np.arange(len(MODELS))
w = 0.20
v16 = [get_val(m[0], "y_1_6h")[0] for m in MODELS]
t16 = [RES["metrics_full"]["y_1_6h"][m[0]]["isotonic"]["pr_auc"] for m in MODELS]
v12 = [get_val(m[0], "y_1_2h", True)[0] for m in MODELS]
t12 = [RES["monotonicity"][m[0]]["iso"]["clipped"]["pr_auc"] for m in MODELS]

b1 = ax1.bar(x - 1.5*w, v16, w, label="1–6 hr Val (2022–23)", color="#93c5fd", edgecolor="#1f4e79", linewidth=0.7)
b2 = ax1.bar(x - 0.5*w, t16, w, label="1–6 hr TEST (2024–25)", color="#1f4e79")
b3 = ax1.bar(x + 0.5*w, v12, w, label="1–2 hr* Val (2022–23)", color="#fde68a", edgecolor="#b45309", linewidth=0.7)
b4 = ax1.bar(x + 1.5*w, t12, w, label="1–2 hr* TEST (2024–25)", color="#d97706")
for bars in (b1, b2, b3, b4):
    for bar in bars:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, h + 0.002, f"{h:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1f2937")
ax1.set_xticks(x); ax1.set_xticklabels([m[1] for m in MODELS], fontsize=8.5)
ax1.set_ylabel("Isotonic PR-AUC (higher is better)")
ax1.set_ylim(0, max(v16 + t16) * 1.33)
ax1.set_title("A. Validation (2022–23) vs Blind Test (2024–25) PR-AUC", loc="left", pad=8)
ax1.grid(axis="y", alpha=0.6)
ax1.legend(frameon=True, facecolor="white", edgecolor="#d1d5db", fontsize=7.5, ncol=2, loc="upper right")

# Panel B: Year-by-year stability (2022, 2023 Val | 2024, 2025 Blind Test) — Lift over base rate
ax2 = fig.add_subplot(gs[0, 1])
yrs = ["2022", "2023", "2024", "2025"]
xi = np.arange(len(yrs))
for idx_m, (key, lbl, col) in enumerate(MODELS):
    lifts16 = [VAL_YR["2022"]["y_1_6h"][key]["pr_auc_lift"], VAL_YR["2023"]["y_1_6h"][key]["pr_auc_lift"],
               RES["year_by_year_test"]["2024"]["y_1_6h"][key]["pr_auc_lift"], RES["year_by_year_test"]["2025"]["y_1_6h"][key]["pr_auc_lift"]]
    lifts12 = [VAL_YR["2022"]["y_1_2h_clipped"][key]["pr_auc_lift"], VAL_YR["2023"]["y_1_2h_clipped"][key]["pr_auc_lift"],
               RES["year_by_year_test"]["2024"]["y_1_2h_clipped"][key]["pr_auc_lift"], RES["year_by_year_test"]["2025"]["y_1_2h_clipped"][key]["pr_auc_lift"]]
    short = lbl.split("\n")[0]
    ax2.plot(xi, lifts16, "-o", color=col, linewidth=2.0, markersize=5.5, label=f"1–6 hr {short}")
    ax2.plot(xi, lifts12, "--s", color=col, linewidth=1.6, markersize=4.8, alpha=0.85, label=f"1–2 hr* {short}")
ax2.axvline(1.5, color="#dc2626", linestyle=":", linewidth=1.4, alpha=0.85)
ax2.set_ylim(100, 1720)
ymax2 = 1720
ax2.text(0.75, ymax2 * 0.97, "Validation", ha="center", va="top", fontsize=8, color="#4b5563", fontweight="bold")
ax2.text(2.5, ymax2 * 0.97, "Locked Blind Test", ha="center", va="top", fontsize=8, color="#b91c1c", fontweight="bold")
ax2.set_xticks(xi); ax2.set_xticklabels(["2022", "2023", "2024\n(Blind)", "2025\n(Blind)"], fontsize=8.5)
ax2.set_ylabel("PR-AUC Lift Over Year Base Rate (×)")
ax2.set_title("B. Year-by-Year Generalization Stability (2022–2025)", loc="left", pad=8)
ax2.grid(axis="y", alpha=0.6)
ax2.legend(frameon=True, facecolor="white", edgecolor="#d1d5db", fontsize=6.8, ncol=1, loc="upper left", bbox_to_anchor=(0.01, 0.91))

# Panel C: Reliability / Calibration Curve on 2024-2025 Blind Test (log-log or linear zoom)
ax3 = fig.add_subplot(gs[1, 0])
diag = np.logspace(-4, -0.5, 100)
ax3.plot(diag, diag, "--", color="#6b7280", linewidth=1.2, label="Perfect calibration")
for key, lbl, col in MODELS:
    bins16 = RES["reliability_curves"]["y_1_6h"][key]
    bins16 = [b for b in bins16 if b["n"] >= 50 and b["obs_rate"] > 0]
    ax3.plot([b["mean_pred"] for b in bins16], [b["obs_rate"] for b in bins16], "-o", color=col, linewidth=2.0, markersize=5.0,
             label=f"1–6 hr {lbl.split(chr(10))[0]}")
    bins12 = RES["reliability_curves"]["y_1_2h_clipped"][key]
    bins12 = [b for b in bins12 if b["n"] >= 50 and b["obs_rate"] > 0]
    ax3.plot([b["mean_pred"] for b in bins12], [b["obs_rate"] for b in bins12], ":s", color=col, linewidth=1.4, markersize=4.0, alpha=0.75)
ax3.set_xscale("log"); ax3.set_yscale("log")
ax3.set_xlim(2e-4, 0.45); ax3.set_ylim(2e-4, 0.45)
ax3.set_xlabel("Mean Predicted Probability (frozen OOF isotonic)")
ax3.set_ylabel("Observed Tornado Frequency (2024–2025)")
ax3.set_title("C. Blind-Test Reliability Diagram (Solid = 1–6 hr, Dotted = 1–2 hr*)", loc="left", pad=8)
ax3.grid(True, which="both", alpha=0.45)
from matplotlib.lines import Line2D
handles, labels = ax3.get_legend_handles_labels()
handles.append(Line2D([0], [0], color="#4b5563", linestyle=":", marker="s", markersize=4, linewidth=1.4))
labels.append("1–2 hr* (dotted, same colors)")
ax3.legend(handles, labels, frameon=True, facecolor="white", edgecolor="#d1d5db", fontsize=7.2, loc="upper left")

# Panel D: Top 3 2024-2025 MS/AL/TN Outbreak Days (Within-Hour Recall@20)
ax4 = fig.add_subplot(gs[1, 1])
cases = RES["outbreak_case_studies"]["y_1_6h"][:3]
xc = np.arange(len(cases))
wc = 0.25
for j, (key, lbl, col) in enumerate(MODELS):
    vals = [100.0 * c["models"][key]["recall_at_20"] for c in cases]
    bars = ax4.bar(xc + (j - 1) * wc, vals, wc, color=col, label=lbl.split("\n")[0])
    for bar, c in zip(bars, cases):
        h = bar.get_height()
        m_info = c["models"][key]
        rk = m_info["median_rank"]
        rk_s = f"{rk:.0f}" if float(rk).is_integer() else f"{rk:.1f}"
        ax4.text(bar.get_x() + bar.get_width()/2, h + 1.4, f"{h:.0f}%\n(r={rk_s})", ha="center", va="bottom", fontsize=6.9, color="#1f2937")
ax4.set_xticks(xc)
ax4.set_xticklabels([f"{c['date_utc']}\n({c['n_pos_cell_hours']} cell-hr hits)" for c in cases], fontsize=8.3)
ax4.set_ylabel("Within-Hour Recall@20 (1–6 hr, %)")
ax4.set_ylim(0, 78)
ax4.set_title("D. Top 3 2024–2025 MS/AL/TN Outbreak Days (r = median rank)", loc="left", pad=8)
ax4.grid(axis="y", alpha=0.6)
ax4.legend(frameon=True, facecolor="white", edgecolor="#d1d5db", fontsize=7.5, loc="upper right")

fig.text(
    0.065, 0.02,
    "*1–2 hr probabilities monotonicity-clipped so P(1–2 hr) ≤ P(1–6 hr). Grid: 263 cells (40 km × 40 km EPSG:5070) covering MS, AL, TN. Sources: NOAA HRRR, GOES-16/19 GLM, MRMS, IEM ASOS/NWS, SPC, Copernicus DEM, USGS NLCD.",
    fontsize=7.6, color="#6b7280"
)

out_path = OUT / "plots" / "test_2024_2025_evaluation.png"
fig.savefig(out_path, dpi=180)
print(f"Saved {out_path} ({out_path.stat().st_size/1024:.1f} KB)")
