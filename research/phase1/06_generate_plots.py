"""Generate Phase 1a diagnostic plots on FULL 2022-2023 validation predictions."""
from __future__ import annotations
import os

from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

BASE = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1"
DATA_DIR = BASE / "data"
PLOT_DIR = BASE / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)


def compute_rare_event_calib(y_true: np.ndarray, p: np.ndarray, n_bins: int = 10) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute calibration curve using fixed log-spaced probability edges (captures rare-event tail cleanly)."""
    edges = np.array([0.0, 5e-5, 1e-4, 2.5e-4, 5e-4, 1e-3, 2.5e-3, 5e-3, 1e-2, 2e-2, 4e-2, 1.0])
    mp, op, cnt = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p >= a) & (p < b) if b < 1.0 else (p >= a) & (p <= b)
        n = int(m.sum())
        if n >= 50:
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

    # Load labels & predictions
    lab = np.load(DATA_DIR / "labels_matrix_2015_2025.npz")
    all_hours = pd.date_range("2015-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz="UTC")
    va_mask = (all_hours.year >= 2022) & (all_hours.year <= 2023) & lab["valid_horizon"].astype(bool)
    va_hours = all_hours[va_mask]
    vp = np.load(DATA_DIR / "val_predictions_2022_2023.npz")

    colors = {"climo": "#6c757d", "logreg": "#1f77b4", "lgb": "#d62728"}
    labels_m = {"climo": "Climatology", "logreg": "Logistic Reg.", "lgb": "LightGBM (Phase 1a)"}

    # --- PLOT 1: PR & Calibration curves (2x2) ---
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), dpi=160)
    fig.suptitle(
        "Phase 1a Out-of-Sample Validation (2022–2023 Full Grid: 4,607,760 Cell-Hours)\n"
        "Surface ASOS + Upstream W/SW/S Lags + Copernicus 90m Terrain & Hydrology",
        fontsize=13, fontweight="bold", y=0.98,
    )

    for ax, h, title in [
        (axes[0, 0], "y_1_6h", "Precision–Recall: 1–6h Lead (y_1_6h, 1,733 pos / 0.0376%)"),
        (axes[0, 1], "y_1_2h", "Precision–Recall: 1–2h Lead (y_1_2h, 368 pos / 0.0080%)"),
    ]:
        y_va = lab[h][va_mask].ravel().astype(np.uint8)
        base_rate = float(y_va.mean())
        for m in ("climo", "logreg", "lgb"):
            p = vp[f"{h}_{m}"].ravel().astype(np.float64)
            prec, rec, _ = precision_recall_curve(y_va, p)
            ap = average_precision_score(y_va, p)
            # Preserve high-precision tip (Recall < 0.15) without striding past it
            ax.plot(rec, prec, color=colors[m], lw=2.2 if m == "lgb" else 1.7,
                    label=f"{labels_m[m]}  (PR-AUC={ap:.4f}, {ap/base_rate:.0f}×)")
        ax.axhline(base_rate, color="black", ls="--", lw=1.0, alpha=0.6, label=f"Random ({100*base_rate:.4f}%)")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Recall / POD (Hit Rate)")
        ax.set_ylabel("Precision (1 − FAR)")
        ax.set_xlim(0, 1.0)
        ymax = 0.16 if h == "y_1_6h" else 0.18
        ax.set_ylim(0, ymax)
        ax.legend(loc="upper right", fontsize=8.8, framealpha=0.92)

    for ax, h, title in [
        (axes[1, 0], "y_1_6h", "Calibration (Log-Log): 1–6h Lead (y_1_6h)"),
        (axes[1, 1], "y_2_6h", "Calibration (Log-Log): 2–6h Lead (y_2_6h)"),
    ]:
        y_va = lab[h][va_mask].ravel().astype(np.uint8)
        lims = [3e-5, 0.15]
        ax.plot(lims, lims, "k--", lw=1.2, alpha=0.7, label="Perfect calibration")
        for m in ("climo", "logreg", "lgb"):
            p = vp[f"{h}_{m}"].ravel().astype(np.float64)
            mp, op, cnt = compute_rare_event_calib(y_va, p)
            ok = (mp > 0) & (op > 0)
            ax.plot(mp[ok], op[ok], "-o", color=colors[m], lw=2.0 if m == "lgb" else 1.5,
                    ms=5.5, label=labels_m[m])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Mean Predicted Probability (per log-bin)")
        ax.set_ylabel("Observed Tornado Rate (per log-bin)")
        ax.legend(loc="upper left", fontsize=8.8, framealpha=0.92)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p1 = PLOT_DIR / "val_pr_calibration.png"
    fig.savefig(p1, dpi=160)
    plt.close(fig)
    print(f"Saved {p1}")

    # --- PLOT 2: Rolling Fork / North Alabama Outbreak Heatmap (2023-03-24 23:00 UTC -> 00Z-05Z) ---
    issue_t = pd.Timestamp("2023-03-24 23:00:00", tz="UTC")
    vi = int(np.where(va_hours == issue_t)[0][0])
    p_lgb_16 = vp["y_1_6h_lgb"][vi]
    p_clm_16 = vp["y_1_6h_climo"][vi]

    grid_5070 = gpd.read_file(DATA_DIR / "grid_cells.geojson").to_crs("EPSG:5070").sort_values("cell_id").reset_index(drop=True)
    grid_5070["prob_pct"] = 100.0 * p_lgb_16
    grid_5070["prob"] = p_lgb_16
    grid_5070["y_actual"] = lab["y_1_6h"][va_mask][vi]

    ctx_states = gpd.read_file(DATA_DIR / "context_states_5070.geojson")
    tgt_states = gpd.read_file(DATA_DIR / "target_states_5070.geojson")

    torn = pd.read_parquet(DATA_DIR / "tornado_events_2015_2025.parquet")
    torn["ts_utc"] = pd.to_datetime(torn["ts_utc"], utc=True)
    win_start = issue_t + pd.Timedelta(hours=1)
    win_end = issue_t + pd.Timedelta(hours=6)
    ev = torn[(torn["ts_utc"] > win_start) & (torn["ts_utc"] <= win_end)].copy()
    ev_g = gpd.GeoDataFrame(ev, geometry=gpd.points_from_xy(ev["slon"], ev["slat"]), crs="EPSG:4326").to_crs("EPSG:5070")

    # Key cities for geographic reference
    cities = pd.DataFrame([
        ("Jackson", 32.2988, -90.1848),
        ("Rolling Fork", 32.9057, -90.8782),
        ("Birmingham", 33.5186, -86.8104),
        ("Huntsville", 34.7304, -86.5861),
        ("Memphis", 35.1495, -90.0490),
        ("Nashville", 36.1627, -86.7816),
    ], columns=["name", "lat", "lon"])
    cities_g = gpd.GeoDataFrame(cities, geometry=gpd.points_from_xy(cities["lon"], cities["lat"]), crs="EPSG:4326").to_crs("EPSG:5070")

    print(f"\nRolling Fork issue={issue_t}: max prob={100*p_lgb_16.max():.2f}%, median={100*np.median(p_lgb_16):.2f}%, climo max={100*p_clm_16.max():.3f}%")
    print(f"Actual tornadoes in ({win_start}, {win_end}]: {len(ev)} events across {int(grid_5070['y_actual'].sum())} cells")
    print("Top 5 predicted cells at 2023-03-24 23:00Z:")
    print(grid_5070.sort_values("prob", ascending=False)[["cell_id", "state_primary", "center_lat", "center_lon", "prob_pct", "y_actual"]].head(5).to_string(index=False))
    print("Actual tornado cell probabilities:")
    print(grid_5070[grid_5070["y_actual"] == 1][["cell_id", "state_primary", "prob_pct"]].sort_values("prob_pct", ascending=False).to_string(index=False))

    minx, miny, maxx, maxy = grid_5070.total_bounds
    pad = 80_000
    fig, ax = plt.subplots(figsize=(10.5, 9.2), dpi=160)
    ax.set_facecolor("#eef2f6")
    ctx_states.plot(ax=ax, color="#f7f7f7", edgecolor="#b0b8c1", linewidth=0.9, zorder=1)

    norm = mcolors.LogNorm(vmin=0.05, vmax=max(10.0, float(grid_5070["prob_pct"].max()) * 1.05))
    cmap = plt.get_cmap("YlOrRd")
    # Clip small values to vmin solely for display log norm
    grid_plot = grid_5070.copy()
    grid_plot["prob_pct_disp"] = np.clip(grid_plot["prob_pct"], 0.05, None)
    grid_plot.plot(
        column="prob_pct_disp", cmap=cmap, norm=norm,
        edgecolor="#ffffff", linewidth=0.45, alpha=0.92, ax=ax, zorder=2,
    )
    tgt_states.boundary.plot(ax=ax, edgecolor="#222222", linewidth=1.4, zorder=3)

    # Highlight actual tornado touchdown points sized by EF rating
    ef = ev_g["mag_clean"].clip(0, 5).to_numpy()
    sizes = 45 + ef * 55
    sc = ax.scatter(
        ev_g.geometry.x, ev_g.geometry.y, s=sizes,
        c=ef, cmap="cool", vmin=0, vmax=4,
        edgecolor="#000000", linewidth=1.2, zorder=5, marker="*",
        label=f"Actual tornado start ({len(ev)} events, sized by EF0–EF4)",
    )
    # Draw EF labels only for EF2+
    for _, r in ev_g.iterrows():
        if r["mag_clean"] >= 2:
            ax.annotate(
                f"EF{int(r['mag_clean'])}",
                (r.geometry.x, r.geometry.y),
                xytext=(7, -4), textcoords="offset points",
                fontsize=8.2, fontweight="bold", color="#0a0a0a",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#333", alpha=0.85, lw=0.6),
                zorder=6,
            )

    # City markers
    ax.scatter(cities_g.geometry.x, cities_g.geometry.y, s=18, c="#111111", zorder=4)
    offsets = {"Jackson": (7, -9), "Rolling Fork": (-76, 12), "Birmingham": (7, -4), "Huntsville": (7, -4), "Memphis": (-52, 6), "Nashville": (7, 4)}
    for _, r in cities_g.iterrows():
        dx, dy = offsets[r["name"]]
        ax.annotate(r["name"], (r.geometry.x, r.geometry.y), xytext=(dx, dy),
                    textcoords="offset points", fontsize=8.0, fontweight="bold",
                    color="#1a1a1a", zorder=6)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.036, pad=0.025, ticks=[0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0])
    cbar.ax.set_yticklabels(["≤0.05%", "0.1%", "0.25%", "0.5%", "1%", "2.5%", "5%", "10%", "20%"])
    cbar.set_label("Predicted Tornado Probability in 40 km Cell (t+1..6h, log scale)", fontsize=9.5, fontweight="bold")

    ax.set_xlim(minx - pad, maxx + pad)
    ax.set_ylim(miny - pad, maxy + pad)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title(
        "Out-of-Sample Validation Heatmap — Rolling Fork / N. Alabama Outbreak\n"
        "Issued: 2023-03-24 23:00 UTC (6:00 PM CDT)  |  Window: 2023-03-25 00:00–05:00 UTC\n"
        f"Phase 1a LightGBM (ASOS + Upstream Lags + Terrain)  •  No Radar / No Upper-Air CAPE-SRH Yet",
        fontsize=11, fontweight="bold", pad=12,
    )
    ax.legend(loc="lower right", fontsize=8.8, framealpha=0.95, markerscale=0.75)

    p2 = PLOT_DIR / "sample_heatmap_20230324.png"
    fig.tight_layout()
    fig.savefig(p2, dpi=160)
    plt.close(fig)
    print(f"Saved {p2}")


if __name__ == "__main__":
    main()
