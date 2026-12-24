"""Phase 4 raw-physics ablation 4-panel figure.
A: 1-6 hr ablation (ISO PR-AUC bars + lift, Within-Hour Recall@20 line)
B: 1-2 hr ablation, raw vs monotonicity-clipped P(1-2h) <= P(1-6h)
C: data coverage by year 2015-2023 (HRRR 0-500 m SRH / GOES-16 GLM / MRMS rotation)
D: 5-day block bootstrap deltas vs Phase 3 champion (dPR-AUC, dBSS, dRecall@20)
2024-2025 TEST never touched.
"""
import os
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["font.monospace"] = ["DejaVu Sans Mono", "monospace"]
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

P4 = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase4"
MET = P4 / "metrics/phase4_raw_physics_ablation_2022_2023.json"
OUT = P4 / "plots/phase4_raw_physics_ablation.png"
COVOUT = P4 / "metrics/phase4_coverage_by_year.json"
P1_DATA = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1/data"
CLIPBSS = P4 / "metrics/phase4_clipped_1_2h_bss_bootstrap.json"

ORDER = ["REF_7_P3_3_hybrid_champion", "P4_0_repro_P3_champion", "P4_1_plus_SRH05",
         "P4_2_plus_GLM", "P4_3_plus_MRMS_Rot", "P4_4_plus_ALL_raw_physics"]
SHORT = {
    "REF_7_P3_3_hybrid_champion": "P3\nChampion",
    "P4_0_repro_P3_champion": "P4.0\nRepro P3",
    "P4_1_plus_SRH05": "P4.1\n+SRH 0\u2013500 m",
    "P4_2_plus_GLM": "P4.2\n+GLM ltg",
    "P4_3_plus_MRMS_Rot": "P4.3\n+MRMS rot",
    "P4_4_plus_ALL_raw_physics": "P4.4\nAll 3 + inter.",
}
COL = {
    "REF_7_P3_3_hybrid_champion": "#15803d",
    "P4_0_repro_P3_champion": "#86efac",
    "P4_1_plus_SRH05": "#0284c7",
    "P4_2_plus_GLM": "#f59e0b",
    "P4_3_plus_MRMS_Rot": "#7c3aed",
    "P4_4_plus_ALL_raw_physics": "#be123c",
}

def band_limits(vals, f_lo, f_hi):
    """Axis limits placing min(vals) at fraction f_lo and max(vals) at fraction f_hi of the axis."""
    lo, hi = min(vals), max(vals)
    rng = max(hi - lo, 1e-9)
    span = rng / (f_hi - f_lo)
    ymin = lo - f_lo * span
    return ymin, ymin + span

def fmt_p(p):
    if p is None:
        return "n/a"
    return "p<0.004" if p == 0 else f"p={p:.3f}"

def coverage():
    hours = pd.date_range("2015-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz="UTC")
    out = {}
    for k, fn in [("HRRR 0\u2013500 m SRH", "srh05_hrrr_7k.npz"), ("GOES-16 GLM", "glm_features_7k.npz"),
                  ("MRMS rotation", "mrms_rot_features_7k.npz")]:
        z = np.load(P4 / "cache" / fn, allow_pickle=True)
        hi = z["hour_idx"].astype(int); ok = z["ok_mask"]
        yr = hours[hi].year.to_numpy()
        assert yr.max() <= 2023
        out[k] = {str(y): {"n": int((yr == y).sum()), "ok": int(ok[yr == y].sum()),
                           "pct": round(100 * float(ok[yr == y].mean()), 1)} for y in range(2015, 2024)}
        out[k]["total"] = {"n": int(len(ok)), "ok": int(ok.sum()), "pct": round(100 * float(ok.mean()), 1)}
    COVOUT.write_text(json.dumps(out, indent=1))
    return out

def get_exps(d, hz):
    ex = {e["name"]: e for e in d["experiments"][hz]}
    return [(n, ex[n]) for n in ORDER if n in ex]

def champ_name(d, hz):
    c = d.get("champion", {}).get(hz)
    if isinstance(c, dict) and c.get("name"):
        return c["name"]
    cand = [e for e in d["experiments"][hz] if e["name"].startswith("P4_")]
    return max(cand, key=lambda e: e["oof_weighted_pr_auc"])["name"]

def panel_a(ax, d, champ):
    rows = get_exps(d, "y_1_6h")
    names = [n for n, _ in rows]
    x = np.arange(len(names))
    pr = [e["isotonic"]["pr_auc"] for _, e in rows]
    lift = [e["isotonic"]["pr_auc_lift"] for _, e in rows]
    r20 = [100 * e["isotonic"]["recall_at_20"] for _, e in rows]
    edges = ["black" if n == champ else "none" for n in names]
    lws = [2.0 if n == champ else 0 for n in names]
    ax.bar(x, pr, color=[COL[n] for n in names], width=0.7, edgecolor=edges, linewidth=lws, zorder=3)
    base = pr[0]
    ax.axhline(base, color="#15803d", ls=":", lw=1.2, zorder=2)
    ymax = max(pr) * 1.85
    ax.set_ylim(0, ymax)
    for i, (v, l) in enumerate(zip(pr, lift)):
        ax.text(i, v + ymax * 0.012, f"{v:.4f}\n{l:.0f}x", ha="center", va="bottom", fontsize=7.4,
                fontweight="bold" if names[i] == champ else "normal", color="#0f172a", linespacing=0.95)
    ax.set_xticks(x); ax.set_xticklabels([SHORT[n] for n in names], fontsize=8)
    ax.set_ylabel("2022\u20132023 ISO PR-AUC")
    ax.grid(axis="y", ls="--", alpha=0.4, zorder=0)
    ax2 = ax.twinx()
    ax2.plot(x, r20, color="#dc2626", marker="o", ms=5, lw=1.7, zorder=5)
    ax2.set_ylim(*band_limits(r20, 0.68, 0.76))
    ax2.set_ylabel("Within-Hour Recall@20 (%)", color="#dc2626")
    ax2.tick_params(axis="y", colors="#dc2626")
    for i, v in enumerate(r20):
        ax2.annotate(f"{v:.1f}%", (i, v), textcoords="offset points", xytext=(0, 8), ha="center", va="bottom", fontsize=7.2,
                     color="#b91c1c", fontweight="bold", zorder=6,
                     bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))
    ax.set_title("A. 1\u20136 hr horizon \u2014 raw-physics ablation on Phase 3 champion", fontsize=11.5, fontweight="bold", pad=8)
    h = [Patch(facecolor="#15803d", label="Phase 3 champion (dotted line)"),
         Patch(facecolor="white", edgecolor="black", linewidth=1.8, label=f"OOF champion: {SHORT[champ].replace(chr(10), ' ')}"),
         Line2D([0], [0], color="#dc2626", marker="o", ms=5, label="Within-Hour Recall@20 (right axis)")]
    ax.legend(handles=h, loc="upper left", fontsize=7.6, framealpha=0.92, ncol=1)

def panel_b(ax, d, champ12):
    rows = get_exps(d, "y_1_2h")
    names = [n for n, _ in rows]
    x = np.arange(len(names))
    mono = d.get("monotonicity", {})
    raw = [e["isotonic"]["pr_auc"] for _, e in rows]
    clip = [mono.get(n, {}).get("iso", {}).get("p12_clipped_pr_auc", np.nan) for n in names]
    clift = [mono.get(n, {}).get("iso", {}).get("p12_clipped_pr_auc_lift", np.nan) for n in names]
    r20 = [100 * e["isotonic"]["recall_at_20"] for _, e in rows]
    w = 0.36
    ax.bar(x - w / 2, raw, width=w, color=[COL[n] for n in names], alpha=0.45, zorder=3, label="raw 1\u20132 hr")
    edges = ["black" if n == champ12 else "none" for n in names]
    lws = [2.0 if n == champ12 else 0 for n in names]
    ax.bar(x + w / 2, clip, width=w, color=[COL[n] for n in names], edgecolor=edges, linewidth=lws, zorder=3, label="clipped")
    ymax = max(max(raw), np.nanmax(clip)) * 1.95
    ax.set_ylim(0, ymax)
    for i in range(len(names)):
        ax.text(i - w / 2, raw[i] - ymax * 0.012, f"{raw[i]:.4f}\nraw", ha="center", va="top", fontsize=6.6, color="#1e293b", linespacing=0.95)
        if not np.isnan(clip[i]):
            ax.text(i + w / 2, clip[i] + ymax * 0.01, f"{clip[i]:.4f}\n{clift[i]:.0f}x", ha="center", va="bottom", fontsize=7.0,
                    fontweight="bold" if names[i] == champ12 else "normal", color="#0f172a", linespacing=0.95)
    ax.set_xticks(x); ax.set_xticklabels([SHORT[n] for n in names], fontsize=8)
    ax.set_ylabel("2022\u20132023 ISO PR-AUC")
    ax.grid(axis="y", ls="--", alpha=0.4, zorder=0)
    ax2 = ax.twinx()
    ax2.plot(x, r20, color="#dc2626", marker="o", ms=5, lw=1.7, zorder=5)
    ax2.set_ylim(*band_limits(r20, 0.66, 0.75))
    ax2.set_ylabel("Within-Hour Recall@20 (%)", color="#dc2626")
    ax2.tick_params(axis="y", colors="#dc2626")
    for i, v in enumerate(r20):
        ax2.annotate(f"{v:.1f}%", (i, v), textcoords="offset points", xytext=(0, 9), ha="center", va="bottom", fontsize=7.2,
                     color="#b91c1c", fontweight="bold", zorder=6,
                     bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))
    ax.set_title("B. 1\u20132 hr horizon \u2014 raw vs monotonicity-clipped P(1\u20132 hr) \u2264 P(1\u20136 hr)", fontsize=11.5, fontweight="bold", pad=8)
    h = [Patch(facecolor="#64748b", alpha=0.45, label="Raw 1\u20132 hr ISO PR-AUC"),
         Patch(facecolor="#64748b", label="Monotonicity-clipped ISO PR-AUC (lift over base rate)"),
         Patch(facecolor="white", edgecolor="black", linewidth=1.8, label=f"OOF champion: {SHORT[champ12].replace(chr(10), ' ')}"),
         Line2D([0], [0], color="#dc2626", marker="o", ms=5, label="Within-Hour Recall@20, raw (right axis)")]
    ax.legend(handles=h, loc="upper left", fontsize=7.4, framealpha=0.92)

def panel_c(ax, cov):
    yrs = list(range(2015, 2024))
    fams = [("HRRR 0\u2013500 m SRH", "#0284c7"), ("GOES-16 GLM", "#f59e0b"), ("MRMS rotation", "#7c3aed")]
    x = np.arange(len(yrs)); w = 0.27
    for j, (f, c) in enumerate(fams):
        pct = [cov[f][str(y)]["pct"] for y in yrs]
        xx = x + (j - 1) * w
        ax.bar(xx, pct, width=w, color=c, zorder=3, label=f"{f} (total {cov[f]['total']['ok']:,}/{cov[f]['total']['n']:,} = {cov[f]['total']['pct']}%)")
        for xi, p in zip(xx, pct):
            ax.text(xi, p + 1.8, f"{p:.0f}", ha="center", va="bottom", fontsize=6.6, color="#0f172a", rotation=90)
    ax.set_xticks(x); ax.set_xticklabels([str(y) for y in yrs], fontsize=8.5)
    ax.set_ylim(0, 138)
    ax.set_ylabel("% of active manifest hours with data")
    ax.axvspan(6.5, 8.5, color="#e2e8f0", alpha=0.55, zorder=0)
    ax.text(7.5, 122, "validation\n2022\u20132023", ha="center", va="center", fontsize=7.5, color="#334155")
    ax.set_xlabel("Year (active hours only; 2024\u20132025 test years excluded)")
    ax.grid(axis="y", ls="--", alpha=0.4, zorder=0)
    ax.set_title("C. Raw-physics data coverage by year (2015\u20132023)", fontsize=11.5, fontweight="bold", pad=8)
    ax.legend(loc="upper left", fontsize=7.4, framealpha=0.92)
    ax.text(0.0, -0.17, "GLM archive starts 2018-02-13; MRMS rotation tracks start 2020-10-14 \u2192 earlier hours are NaN (availability flag = 0).\n"
            "Historical NEXRAD VWP wind profiles are not publicly archived beyond ~30 days, so 0\u2013500 m SRH is computed from\n"
            "HRRR hybrid-level winds (cycle t\u22122h), validated vs HRRR 0\u20131 km helicity at mean pixel r = 0.9988.",
            transform=ax.transAxes, fontsize=7.4, va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#f1f5f9", edgecolor="#cbd5e1"))

def panel_d(ax, d):
    rows = []
    for hz, hl in [("y_1_6h", "1\u20136 hr"), ("y_1_2h", "1\u20132 hr raw")]:
        for n in ORDER[1:]:
            b = d.get("bootstrap_vs_p3_champion", {}).get(hz, {}).get(n)
            if b:
                rows.append((f"{hl}  {SHORT[n].replace(chr(10), ' ')}", b, COL[n]))
    for n in ORDER[1:]:
        b = d.get("bootstrap_clipped_1_2h_vs_p3_champion", {}).get(n)
        if b:
            b = dict(b)
            cb = (json.loads(CLIPBSS.read_text())["clipped_bss_bootstrap"].get(n) if CLIPBSS.exists() else None)
            if cb:
                b.update(cb)
            rows.append((f"1\u20132 hr clip  {SHORT[n].replace(chr(10), ' ')}", b, COL[n]))
    rows = rows[::-1]
    y = np.arange(len(rows))
    ax.axvline(0, color="#334155", lw=1)
    for i, (lab, b, c) in enumerate(rows):
        lo, hi = b["delta_pr_auc_ci95"]
        sig = not (lo <= 0 <= hi)
        ax.plot([lo, hi], [i, i], color=c, lw=2.2, zorder=3)
        ax.scatter([b["delta_pr_auc"]], [i], color=c if sig else "white", edgecolor=c, s=42, zorder=4, marker="o")
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=7.2)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlabel("\u0394 ISO PR-AUC vs Phase 3 champion (5-day block bootstrap, 500 resamples, 95% CI)")
    ax.grid(axis="x", ls="--", alpha=0.4)
    # right-side text columns for dBSS / dR@20 and p-values
    x_txt = 1.02
    ax.text(x_txt, 1.0 + 0.3 / max(len(rows), 1), "", transform=ax.transAxes)
    for i, (lab, b, c) in enumerate(rows):
        dbss = b.get("delta_bss"); pb = b.get("delta_bss_p_twosided")
        dr = b.get("delta_recall20"); pr_ = b.get("delta_recall20_p_twosided")
        s = (f"\u0394PR {b['delta_pr_auc']:+.4f} {fmt_p(b['delta_pr_auc_p_twosided'])}\n"
             f"\u0394BSS {dbss:+.4f} {fmt_p(pb)} | \u0394R@20 {100*dr:+.1f}pp {fmt_p(pr_)}") if dbss is not None else \
            (f"\u0394PR {b['delta_pr_auc']:+.4f} {fmt_p(b['delta_pr_auc_p_twosided'])}\n"
             f"\u0394BSS n/a | \u0394R@20 {100*dr:+.1f}pp {fmt_p(pr_)}")
        ax.annotate(s, xy=(1.01, i), xycoords=("axes fraction", "data"), fontsize=6.3, va="center", ha="left",
                    family="monospace", color="#0f172a", linespacing=1.05)
    if len(rows) == 15:
        for ysep in (4.5, 9.5):
            ax.axhline(ysep, color="#94a3b8", lw=0.8, ls=":")
    ax.set_title("D. 5-day block bootstrap vs Phase 3 champion", fontsize=11.5, fontweight="bold", pad=8)
    h = [Line2D([0], [0], marker="o", color="#334155", markerfacecolor="#334155", lw=2, label="CI excludes 0"),
         Line2D([0], [0], marker="o", color="#334155", markerfacecolor="white", lw=2, label="CI includes 0")]
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.085), fontsize=7.2, framealpha=0.92, ncol=2)
    for k, yy in enumerate(sorted(set([0, 5, 10]))):
        pass

def main():
    d = json.loads(MET.read_text())
    cov = coverage()
    c16 = champ_name(d, "y_1_6h"); c12 = champ_name(d, "y_1_2h")
    fig = plt.figure(figsize=(19, 15), dpi=170)
    gs = fig.add_gridspec(2, 2, left=0.06, right=0.80, top=0.905, bottom=0.13, hspace=0.40, wspace=0.30)
    axA = fig.add_subplot(gs[0, 0]); axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, 0]); axD = fig.add_subplot(gs[1, 1])
    panel_a(axA, d, c16); panel_b(axB, d, c12); panel_c(axC, cov); panel_d(axD, d)
    fig.suptitle("Phase 4 Raw-Physics Ablation (0\u2013500 m SRH, GOES-16 GLM lightning, MRMS rotation) \u2014 MS/AL/TN Tornado Forecasting, 2022\u20132023 validation",
                 fontsize=14.5, fontweight="bold", y=0.965)
    fig.text(0.5, 0.935, f"2024\u20132025 test set: {d['test_set_status']}  |  Bars: isotonic PR-AUC with lift over base rate  |  Champion selected by training OOF PR-AUC",
             ha="center", fontsize=9.5, color="#475569")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=170)
    print("Saved", OUT, OUT.stat().st_size, "champ16", c16, "champ12", c12)

if __name__ == "__main__":
    main()
