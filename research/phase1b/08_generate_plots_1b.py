"""Generate Phase 1b diagnostic plots comparing Phase 1a vs Phase 1b on full 2022-2023 validation."""
import os
import json
from pathlib import Path
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

P1_DATA = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1/data"
P1B = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1b"
CACHE = P1B / "cache"
METRIC_DIR = P1B / "metrics"
PLOT_DIR = P1B / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)


def compute_rare_event_calib(y_true, p):
    edges = np.array([0.0, 5e-5, 1e-4, 2.5e-4, 5e-4, 1e-3, 2.5e-3, 5e-3, 1e-2, 2e-2, 4e-2, 8e-2, 1.01])
    mp, op, cnt = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p >= a) & (p < b)
        n = int(m.sum())
        if n >= 40:
            mp.append(float(p[m].mean()))
            op.append(float(y_true[m].mean()))
            cnt.append(n)
    return np.array(mp), np.array(op), np.array(cnt)


def main():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    lab = np.load(P1_DATA / "labels_matrix_2015_2025.npz")
    all_hours = pd.date_range("2015-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz="UTC")
    va_mask = (all_hours.year >= 2022) & (all_hours.year <= 2023) & lab["valid_horizon"].astype(bool)
    va_hours = all_hours[va_mask]
    vp1a = np.load(P1_DATA / "val_predictions_2022_2023.npz")
    vp1b = np.load(CACHE / "val_predictions_1b_2022_2023.npz")
    metrics = json.loads((METRIC_DIR / "metrics_1b_2022_2023.json").read_text())

    # ---- PLOT 1: Side-by-side Precision-Recall & Calibration across all 3 horizons (2x3) ----
    fig, axes = plt.subplots(2, 3, figsize=(17, 10), dpi=160)
    fig.suptitle(
        "Phase 1a vs. Phase 1b Out-of-Sample Validation (2022–2023 Full Grid: 4,607,760 Cell-Hours)\n"
        "Phase 1a: ASOS + Terrain + Upstream   |   Phase 1b: + HRRR F00 Upper-Air, SRH, Shear, REFC, STP & Fixed Calibration",
        fontsize=12.5, fontweight="bold", y=0.98,
    )

    hz_titles = [
        ("y_1_2h", "1–2h Lead (368 pos / 0.0080%)"),
        ("y_2_6h", "2–6h Lead (1,393 pos / 0.0302%)"),
        ("y_1_6h", "1–6h Lead (1,733 pos / 0.0376%)"),
    ]
    ymax_map = {"y_1_2h": 0.28, "y_2_6h": 0.24, "y_1_6h": 0.30}

    for ci, (hz, htitle) in enumerate(hz_titles):
        y_va = lab[hz][va_mask].ravel().astype(np.uint8)
        base = float(y_va.mean())
        p_cl = vp1a[f"{hz}_climo"].ravel().astype(np.float64)
        p_1a = vp1a[f"{hz}_lgb"].ravel().astype(np.float64)
        p_1b = vp1b[f"{hz}_1b"].ravel().astype(np.float64)

        m1a = metrics["phase1a_validation_2022_2023"][hz]
        m1b = metrics["phase1b_validation_2022_2023"][hz]
        cal_sel = metrics["oof_train_1b"][hz]["selected_calibrator"]

        # Row 0: PR Curve
        ax = axes[0, ci]
        for lbl, p, col, ls, lw in [
            ("Climatology", p_cl, "#6c757d", ":", 1.5),
            (f"Phase 1a (AP={m1a['pr_auc']:.4f}, {m1a['pr_auc_lift']:.0f}×)", p_1a, "#1f77b4", "--", 1.9),
            (f"Phase 1b (AP={m1b['pr_auc']:.4f}, {m1b['pr_auc_lift']:.0f}×)", p_1b, "#d62728", "-", 2.3),
        ]:
            prec, rec, _ = precision_recall_curve(y_va, p)
            ax.plot(rec, prec, color=col, ls=ls, lw=lw, label=lbl)
        ax.axhline(base, color="black", ls=":", lw=0.9, alpha=0.5)
        ax.set_title(f"PR Curve: {htitle}", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Recall / POD (Hit Rate)")
        ax.set_ylabel("Precision (1 − FAR)" if ci == 0 else "")
        ax.set_xlim(0, 1.0)
        ax.set_ylim(0, ymax_map[hz])
        ax.legend(loc="upper right", fontsize=8.5, framealpha=0.93)

        # Row 1: Calibration Curve (Log-Log)
        ax = axes[1, ci]
        lims = [3e-5, 0.25]
        ax.plot(lims, lims, "k--", lw=1.1, alpha=0.7, label="Perfect calibration")
        for lbl, p, col, mk in [
            (f"Phase 1a (BSS={m1a['bss_vs_climo']:+.4f}, cal={m1a['calib_ratio']:.2f})", p_1a, "#1f77b4", "s"),
            (f"Phase 1b [{cal_sel}] (BSS={m1b['bss_vs_climo']:+.4f}, cal={m1b['calib_ratio']:.2f})", p_1b, "#d62728", "o"),
        ]:
            mp, op, cnt = compute_rare_event_calib(y_va, p)
            ok = (mp > 0) & (op > 0)
            ax.plot(mp[ok], op[ok], marker=mk, color=col, lw=2.1, ms=5.5, label=lbl)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_title(f"Calibration (Log-Log): {htitle}", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Observed Tornado Rate" if ci == 0 else "")
        ax.legend(loc="upper left", fontsize=8.1, framealpha=0.93)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out1 = PLOT_DIR / "phase1a_vs_1b_pr_cal.png"
    fig.savefig(out1, dpi=160)
    plt.close(fig)
    print(f"Saved {out1}")

    # ---- PLOT 2: Side-by-side Rolling Fork / MS / TN / N. Alabama Heatmap (2023-03-24 23:00 UTC) ----
    issue_t = pd.Timestamp("2023-03-24 23:00:00", tz="UTC")
    vi = int(np.where(va_hours == issue_t)[0][0])
    p1a_rf = vp1a["y_1_6h_lgb"][vi]
    p1b_rf = vp1b["y_1_6h_1b"][vi]
    y_rf = lab["y_1_6h"][va_mask][vi]

    grid = gpd.read_file(P1_DATA / "grid_cells.geojson").to_crs("EPSG:5070").sort_values("cell_id").reset_index(drop=True)
    ctx_states = gpd.read_file(P1_DATA / "context_states_5070.geojson")
    tgt_states = gpd.read_file(P1_DATA / "target_states_5070.geojson")

    torn = pd.read_parquet(P1_DATA / "tornado_events_2015_2025.parquet")
    torn["ts_utc"] = pd.to_datetime(torn["ts_utc"], utc=True)
    ev = torn[(torn["ts_utc"] > issue_t + pd.Timedelta(hours=1)) &
              (torn["ts_utc"] <= issue_t + pd.Timedelta(hours=6))].copy()
    ev_g = gpd.GeoDataFrame(ev, geometry=gpd.points_from_xy(ev["slon"], ev["slat"]), crs="EPSG:4326").to_crs("EPSG:5070")

    cities = pd.DataFrame([
        ("Jackson", 32.2988, -90.1848),
        ("Rolling Fork", 32.9057, -90.8782),
        ("Birmingham", 33.5186, -86.8104),
        ("Huntsville", 34.7304, -86.5861),
        ("Memphis", 35.1495, -90.0490),
        ("Nashville", 36.1627, -86.7816),
    ], columns=["name", "lat", "lon"])
    cities_g = gpd.GeoDataFrame(cities, geometry=gpd.points_from_xy(cities["lon"], cities["lat"]), crs="EPSG:4326").to_crs("EPSG:5070")

    # Shared log-ish probability scale so visual contrast is strictly apples-to-apples!
    vmin, vmax = 0.05, 8.0  # percent (0.05% ~ 1.3x base rate, 8% ~ 213x base rate)
    norm = mcolors.LogNorm(vmin=vmin, vmax=vmax)
    cmap = plt.cm.YlOrRd

    rf_info = metrics["rolling_fork_case_20230324_23z"]
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 7.8), dpi=160)
    fig.suptitle(
        "Out-of-Sample Case Study: Mar 24, 2023 — Issued 6:00 PM CDT (23:00 UTC), Lead 1–6 hr (7:00 PM–12:00 AM CDT)\n"
        f"Actual SPC Tornado Touchdowns Overlaid ({len(ev)} events across {int(y_rf.sum())} grid cells, incl. Rolling Fork EF4)",
        fontsize=12.5, fontweight="bold", y=0.97,
    )

    xmin, ymin, xmax, ymax = grid.total_bounds
    pad = 55_000

    for ax, probs, title, med_rk, t20 in [
        (axes[0], p1a_rf, "Phase 1a: ASOS Surface + Upstream + Terrain", rf_info["median_rank_pos_1a"], rf_info["top20_hits_1a"]),
        (axes[1], p1b_rf, "Phase 1b: + HRRR Upper-Air, SRH, Shear, REFC & STP", rf_info["median_rank_pos_1b"], rf_info["top20_hits_1b"]),
    ]:
        ctx_states.plot(ax=ax, color="#f2f3f5", edgecolor="#adb5bd", linewidth=0.7, zorder=1)
        g_plot = grid.copy()
        g_plot["prob_pct"] = np.clip(100.0 * probs, vmin, vmax)
        g_plot.plot(ax=ax, column="prob_pct", cmap=cmap, norm=norm, edgecolor="#555555", linewidth=0.22, alpha=0.92, zorder=2)
        tgt_states.boundary.plot(ax=ax, color="#222222", linewidth=1.25, zorder=3)

        # Actual tornado touchdowns (sized slightly by EF rating)
        if "mag" in ev_g.columns:
            ef = ev_g["mag"].fillna(0).clip(0, 5).to_numpy()
            sizes = 42 + 26 * ef
        else:
            sizes = 65
        ev_g.plot(ax=ax, color="#00e5ff", edgecolor="#001b2e", linewidth=0.9, marker="*", markersize=sizes, zorder=5, label="Actual tornado start")

        # Cities
        cities_g.plot(ax=ax, color="#111111", markersize=18, zorder=6)
        for _, row in cities_g.iterrows():
            dx, dy = (6000, 7000)
            if row["name"] == "Rolling Fork":
                dx, dy = (-70000, -14000)
            ax.text(row.geometry.x + dx, row.geometry.y + dy, row["name"], fontsize=8.0, fontweight="bold",
                    color="#111111", bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75), zorder=7)

        ax.set_xlim(xmin - pad, xmax + pad)
        ax.set_ylim(ymin - pad, ymax + pad)
        ax.set_xticks([])
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_yticks([])
        ax.grid(False)
        ax.set_title(f"{title}\nMedian rank of {int(y_rf.sum())} torn. cells: #{med_rk}/263   |   Hits in top-20 cells: {t20}/{int(y_rf.sum())}",
                     fontsize=10.3, fontweight="bold", pad=8)

    # Shared colorbar on the right
    fig.subplots_adjust(left=0.02, right=0.89, top=0.84, bottom=0.05, wspace=0.04)
    cax = fig.add_axes([0.905, 0.12, 0.018, 0.68])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_ticks([0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0])
    cb.set_ticklabels(["0.05%", "0.1%", "0.25%", "0.5%", "1.0%", "2.0%", "4.0%", "≥8.0%"])
    cb.set_label("Calibrated 1–6 hr Tornado Probability (%, log scale)", fontsize=9.5, fontweight="bold")

    # Legend on right panel bottom-right
    axes[1].legend(loc="lower right", fontsize=8.5, framealpha=0.92)

    out2 = PLOT_DIR / "heatmap_20230324_1a_vs_1b.png"
    fig.savefig(out2, dpi=160)
    plt.close(fig)
    print(f"Saved {out2}")


if __name__ == "__main__":
    main()
