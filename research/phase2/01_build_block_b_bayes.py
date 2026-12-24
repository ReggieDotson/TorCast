"""Phase 2 Block B: Leak-Free Empirical Bayes Spatial & 'Hit Twice' Recency Priors + Direct Empirical Test.

Strictly causal:
- Long-term annual/seasonal priors for year Y use ONLY SPC tornadoes with yr <= Y - 1.
- Rolling recency features for timestamp t (UTC) use ONLY SPC tornadoes with start_time_utc < t.
- 2024-2025 test set is STRICTLY LOCKED and NEVER used for any feature or empirical stat!
"""
import os
import json, time
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from scipy import stats

P1_DATA = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1/data"
P1B_CACHE = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1b/cache"
P2 = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase2"
SPC_CSV = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "1950-2025_actual_tornadoes.csv"

def parse_spc_ms_al_tn(grid_gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    df = pd.read_csv(SPC_CSV, low_memory=False)
    # Keep ONLY years <= 2023 (2024-2025 strictly LOCKED!)
    df = df[df["yr"] <= 2023].copy()
    # Filter bbox roughly around MS/AL/TN + 260km upstream buffer for active upstream outbreak check
    df = df[(df["slat"] >= 28.0) & (df["slat"] <= 39.0) & (df["slon"] >= -95.0) & (df["slon"] <= -80.0)].copy()
    # Parse SPC time (CST = UTC-6, per SPC spec!)
    dt_str = df["date"].astype(str) + " " + df["time"].astype(str)
    dt_cst = pd.to_datetime(dt_str, errors="coerce")
    df = df[dt_cst.notna()].copy().reset_index(drop=True)
    df["ev_uid"] = np.arange(len(df))
    df["ts_utc"] = (dt_cst[dt_cst.notna()] + pd.Timedelta(hours=6)).dt.tz_localize("UTC")
    # Convert start point to EPSG:5070 and spatial-join to 263 MS/AL/TN cells
    pts = gpd.GeoDataFrame(
        df[["ev_uid", "om", "yr", "mo", "dy", "st", "mag", "slat", "slon", "ts_utc"]],
        geometry=[Point(lon, lat) for lon, lat in zip(df["slon"], df["slat"])],
        crs="EPSG:4326",
    ).to_crs(grid_gdf.crs)
    joined = gpd.sjoin(pts, grid_gdf[["cell_id", "row_idx", "col_idx", "state_primary", "geometry"]], how="left", predicate="within")
    joined = joined.drop_duplicates(subset=["ev_uid"]).reset_index(drop=True)
    # Map cell_id -> 0..262
    cid_map = {c: i for i, c in enumerate(grid_gdf["cell_id"].astype(str).tolist())}
    joined["cell_idx"] = joined["cell_id"].astype(str).map(cid_map).fillna(-1).astype(int)
    # Also map cell coords in km (EPSG:5070 / 1000) for upstream check
    joined["x_km"] = joined.geometry.x / 1000.0
    joined["y_km"] = joined.geometry.y / 1000.0
    return joined


def build_neighbors(grid_df: pd.DataFrame):
    rc_map = {(int(r), int(c)): i for i, (r, c) in enumerate(zip(grid_df["row_idx"], grid_df["col_idx"]))}
    nbrs_3x3 = []
    for r, c in zip(grid_df["row_idx"], grid_df["col_idx"]):
        lst = []
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if (int(r) + dr, int(c) + dc) in rc_map:
                    lst.append(rc_map[(int(r) + dr, int(c) + dc)])
        nbrs_3x3.append(lst)
    return nbrs_3x3


def run_hit_twice_study(torn_cells: pd.DataFrame, grid_df: pd.DataFrame) -> dict:
    """Empirical test: What are the odds of a tornado hitting the same 40 km cell twice? (1950-2023)"""
    n_cells = 263
    years = np.arange(1950, 2024)  # 74 years (2024-2025 locked!)
    n_yrs = len(years)
    cnt = np.zeros((n_yrs, n_cells), dtype=np.int32)
    ef2_cnt = np.zeros((n_yrs, n_cells), dtype=np.int32)
    for row in torn_cells.itertuples():
        if row.cell_idx >= 0 and 1950 <= row.yr <= 2023:
            cnt[int(row.yr) - 1950, int(row.cell_idx)] += 1
            if row.mag >= 2:
                ef2_cnt[int(row.yr) - 1950, int(row.cell_idx)] += 1

    hit = (cnt > 0).astype(np.int32)
    # 1. Raw unconditional annual hit rate (1951-2023 so prior year exists)
    p_uncond = float(hit[1:].mean())
    prev_hit = hit[:-1]
    curr_hit = hit[1:]
    p_given_hit = float(curr_hit[prev_hit == 1].mean())
    p_given_no = float(curr_hit[prev_hit == 0].mean())
    n_prev1 = int((prev_hit == 1).sum())
    n_prev0 = int((prev_hit == 0).sum())
    raw_rr = p_given_hit / p_given_no if p_given_no > 0 else np.nan
    table = np.array([
        [int(curr_hit[prev_hit == 1].sum()), n_prev1 - int(curr_hit[prev_hit == 1].sum())],
        [int(curr_hit[prev_hit == 0].sum()), n_prev0 - int(curr_hit[prev_hit == 0].sum())],
    ])
    raw_or, raw_p = stats.fisher_exact(table)

    # 2. Modern era (1970-2023) check (avoids 1950s-1960s underreporting drift!)
    mod_idx = years >= 1970
    ph_m = hit[mod_idx][:-1]
    ch_m = hit[mod_idx][1:]
    p_gh_mod = float(ch_m[ph_m == 1].mean())
    p_gn_mod = float(ch_m[ph_m == 0].mean())
    rr_mod = p_gh_mod / p_gn_mod
    or_mod, p_mod = stats.fisher_exact([
        [int(ch_m[ph_m == 1].sum()), int((ph_m == 1).sum() - ch_m[ph_m == 1].sum())],
        [int(ch_m[ph_m == 0].sum()), int((ph_m == 0).sum() - ch_m[ph_m == 0].sum())],
    ])

    # 3. Mantel-Haenszel & quartile stratification controlling for each cell's causal prior rate!
    # Also compute within-cell permutation / cell-stratified MH odds ratio on 1970-2023
    # Stratum = cell itself (controls 100% for static geography + tornado alley effect!)
    mh_num = 0.0
    mh_den = 0.0
    yr_means = hit.mean(axis=1)  # control? wait: first compute exact cell-stratified MH!
    for c in range(n_cells):
        ph_c = ph_m[:, c]
        ch_c = ch_m[:, c]
        a = float(((ph_c == 1) & (ch_c == 1)).sum())
        b = float(((ph_c == 1) & (ch_c == 0)).sum())
        cc = float(((ph_c == 0) & (ch_c == 1)).sum())
        d = float(((ph_c == 0) & (ch_c == 0)).sum())
        n = a + b + cc + d
        mh_num += a * d / n
        mh_den += b * cc / n
    mh_or_cell = mh_num / mh_den if mh_den > 0 else np.nan

    # Also compute within-cell rate controlling for state-year rate (logistic-style via scipy optimize!)
    # Compare hit(Y) | hit(Y-1)=1 vs hit(Y-1)=0 within quartiles of cell's 1950-2023 total count
    tot_cell = hit.sum(axis=0)
    q_edges = np.quantile(tot_cell, [0, 0.25, 0.5, 0.75, 1.0])
    quartiles = []
    for qi in range(4):
        if qi < 3:
            cm = (tot_cell >= q_edges[qi]) & (tot_cell < q_edges[qi + 1])
        else:
            cm = tot_cell >= q_edges[qi]
        ph_q = ph_m[:, cm]
        ch_q = ch_m[:, cm]
        p1 = float(ch_q[ph_q == 1].mean()) if (ph_q == 1).any() else np.nan
        p0 = float(ch_q[ph_q == 0].mean()) if (ph_q == 0).any() else np.nan
        tbl_q = [
            [int(ch_q[ph_q == 1].sum()), int((ph_q == 1).sum() - ch_q[ph_q == 1].sum())],
            [int(ch_q[ph_q == 0].sum()), int((ph_q == 0).sum() - ch_q[ph_q == 0].sum())],
        ]
        or_q, pv_q = stats.fisher_exact(tbl_q)
        quartiles.append({
            "quartile": qi + 1,
            "n_cells": int(cm.sum()),
            "hit_years_range": [int(tot_cell[cm].min()), int(tot_cell[cm].max())],
            "p_hit_given_prev_hit": round(p1, 4),
            "p_hit_given_prev_no_hit": round(p0, 4),
            "rel_risk": round(p1 / p0, 3) if p0 > 0 else None,
            "odds_ratio": round(float(or_q), 3),
            "fisher_p": float(pv_q),
        })

    # 4. Controlling for year-wide active seasons (exact logistic regression on 1970-2023):
    # hit(c,y) ~ prev_hit(c,y-1) + log_cell_prior_rate + year_hit_rate
    from sklearn.linear_model import LogisticRegression
    from scipy.optimize import minimize
    from scipy.special import expit
    # Use 1970-2023 with causal cell prior rate (1950..y-1)
    X_rows = []
    y_rows = []
    for yi in range(20, n_yrs):  # 1970..2023
        prior_rate = (cnt[:yi].sum(axis=0) + 0.5) / (yi + 1.0)
        yr_activity = hit[yi].mean()
        for c in range(n_cells):
            X_rows.append([1.0, float(hit[yi - 1, c]), float(np.log(prior_rate[c])), float(yr_activity)])
            y_rows.append(float(hit[yi, c]))
    X_lr = np.array(X_rows)
    y_lr = np.array(y_rows)
    # Standardize covariates except intercept & prev_hit
    X_std = X_lr.copy()
    for j in (2, 3):
        X_std[:, j] = (X_std[:, j] - X_std[:, j].mean()) / X_std[:, j].std()
    def nll(b):
        z = np.clip(X_std @ b, -25, 25)
        p = expit(z)
        p = np.clip(p, 1e-12, 1 - 1e-12)
        return -np.sum(y_lr * np.log(p) + (1 - y_lr) * np.log(1 - p))
    res = minimize(nll, np.zeros(4), method="BFGS")
    b = res.x
    p_hat = expit(np.clip(X_std @ b, -25, 25))
    W = p_hat * (1 - p_hat)
    cov = np.linalg.inv((X_std * W[:, None]).T @ X_std)
    se = np.sqrt(np.diag(cov))
    z_prev = b[1] / se[1]
    p_prev = float(2 * (1 - stats.norm.cdf(abs(z_prev))))

    # 5. Also same-cell recurrence curve (probability of being hit again within W days given hit today, vs random day!)
    # Use 1990-2023 modern radar era for sharp daily/weekly/hourly timing
    tc = torn_cells[(torn_cells["cell_idx"] >= 0) & (torn_cells["yr"] >= 1990) & (torn_cells["yr"] <= 2023)].sort_values("ts_utc")
    # Convert to hours since 1990-01-01
    t0 = pd.Timestamp("1990-01-01", tz="UTC")
    hrs_arr = ((tc["ts_utc"] - t0).dt.total_seconds() / 3600.0).to_numpy()
    cell_arr = tc["cell_idx"].to_numpy()
    total_hrs = (pd.Timestamp("2024-01-01", tz="UTC") - t0).total_seconds() / 3600.0

    # Group event timestamps by cell, deduplicate within 1 hour for distinct strikes
    cell_events = {}
    for c, h in zip(cell_arr, hrs_arr):
        lst = cell_events.setdefault(int(c), [])
        if not lst or (h - lst[-1]) >= 1.0:
            lst.append(float(h))
    # Empirical P(next distinct tornado in SAME cell within window [1h, W]) vs Poisson baseline using cell's own mean rate!
    windows = [
        ("1-6 hr", 1.0, 6.0),
        ("6-24 hr", 6.0, 24.0),
        ("1-7 days", 24.0, 24.0 * 7),
        ("7-30 days", 24.0 * 7, 24.0 * 30),
        ("1-12 mo", 24.0 * 30, 24.0 * 365),
        ("1-3 yr", 24.0 * 365, 24.0 * 365 * 3),
    ]
    recurrence = []
    for label, lo_h, hi_h in windows:
        hits_w = 0
        trials = 0
        base_exp = 0.0
        dur_h = hi_h - lo_h
        for c, evs in cell_events.items():
            evs_np = np.array(evs)
            lam = len(evs_np) / total_hrs  # cell's own baseline hourly rate
            p_base = 1.0 - np.exp(-lam * dur_h)
            for idx_e, t_e in enumerate(evs_np):
                if t_e + hi_h > total_hrs:
                    continue
                trials += 1
                base_exp += p_base
                nxt = evs_np[(evs_np >= t_e + lo_h) & (evs_np < t_e + hi_h)]
                if len(nxt) > 0:
                    hits_w += 1
        emp_p = hits_w / trials if trials > 0 else np.nan
        base_p = base_exp / trials if trials > 0 else np.nan
        recurrence.append({
            "window": label, "lo_hr": lo_h, "hi_hr": hi_h,
            "n_events": trials, "n_repeat": hits_w,
            "emp_prob": round(float(emp_p), 5),
            "baseline_prob": round(float(base_p), 5),
            "lift_vs_cell_rate": round(float(emp_p / base_p), 2) if base_p > 0 else None,
        })

    # 6. Lifetime repeat summary (1950-2023)
    tot_all = cnt.sum(axis=0)
    return {
        "years": "1950-2023 (2024-2025 locked)",
        "n_cells": n_cells,
        "total_ms_al_tn_tornadoes_1950_2023": int(cnt.sum()),
        "total_ef2plus_1950_2023": int(ef2_cnt.sum()),
        "cells_hit_at_least_once": int((tot_all >= 1).sum()),
        "cells_hit_5plus_times": int((tot_all >= 5).sum()),
        "cells_hit_20plus_times": int((tot_all >= 20).sum()),
        "mean_tornadoes_per_cell_74yr": round(float(tot_all.mean()), 2),
        "median_tornadoes_per_cell_74yr": round(float(np.median(tot_all)), 2),
        "max_tornadoes_one_cell_74yr": int(tot_all.max()),
        "top_cell_id": str(grid_df.loc[int(np.argmax(tot_all)), "cell_id"]),
        "top_cell_lat_lon": [round(float(grid_df.loc[int(np.argmax(tot_all)), "center_lat"]), 3), round(float(grid_df.loc[int(np.argmax(tot_all)), "center_lon"]), 3)],
        "top_cell_state": str(grid_df.loc[int(np.argmax(tot_all)), "state_primary"]),
        "annual_uncond_hit_prob_1951_2023": round(p_uncond, 4),
        "raw_1951_2023": {
            "p_hit_given_prev_hit": round(p_given_hit, 4),
            "p_hit_given_prev_no_hit": round(p_given_no, 4),
            "relative_risk": round(float(raw_rr), 3),
            "odds_ratio": round(float(raw_or), 3),
            "fisher_p": float(raw_p),
            "n_prev_hit": n_prev1, "n_prev_no_hit": n_prev0,
        },
        "modern_1970_2023_raw": {
            "p_hit_given_prev_hit": round(p_gh_mod, 4),
            "p_hit_given_prev_no_hit": round(p_gn_mod, 4),
            "relative_risk": round(float(rr_mod), 3),
            "odds_ratio": round(float(or_mod), 3),
            "fisher_p": float(p_mod),
        },
        "within_cell_mantel_haenszel_1970_2023": {
            "odds_ratio": round(float(mh_or_cell), 3),
            "interpretation": "OR controlling 100% for static cell geography",
        },
        "logistic_prev_hit_controlling_prior_and_year_1970_2023": {
            "coef_prev_hit": round(float(b[1]), 4),
            "odds_ratio_prev_hit": round(float(np.exp(b[1])), 3),
            "z_stat": round(float(z_prev), 3),
            "p_value": round(p_prev, 5),
            "coef_log_prior_rate": round(float(b[2]), 4),
            "p_log_prior_rate": round(float(2 * (1 - stats.norm.cdf(abs(b[2] / se[2])))), 8),
        },
        "by_cell_rate_quartile_1970_2023": quartiles,
        "recurrence_by_time_window_1990_2023": recurrence,
    }


def main():
    t0 = time.time()
    print("=== PHASE 2 BLOCK B: BAYESIAN SPATIAL & 'HIT TWICE' PRIORS ===", flush=True)
    grid_gdf = gpd.read_file(P1_DATA / "grid_cells.geojson").to_crs("EPSG:5070")
    grid_df = grid_gdf.drop(columns=["geometry"]).copy()
    nbrs_3x3 = build_neighbors(grid_df)

    # Load active hour manifest (2015-2023 ONLY!)
    man = np.load(P1B_CACHE / "active_hours_manifest.npz")
    hr = np.load(P1B_CACHE / "hrrr_features_7k.npz", allow_pickle=True)
    hours = pd.date_range("2015-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz="UTC")
    target_h = hr["hour_idx"].astype(np.int32)
    assert int(hours[target_h].year.max()) <= 2023, "LOCKED TEST VIOLATION!"

    torn = parse_spc_ms_al_tn(grid_gdf)
    print(f"  Parsed {len(torn)} SPC tornadoes (1950-2023, bbox+buffer); {(torn['cell_idx']>=0).sum()} inside 263 MS/AL/TN cells.", flush=True)

    # 1. Empirical 'Hit Twice' Scientific Study
    ht_stats = run_hit_twice_study(torn, grid_df)
    (P2 / "metrics" / "hit_twice_1950_2023.json").write_text(json.dumps(ht_stats, indent=2))
    print(f"  RAW 1951-2023: P(hit|hit_prev)={ht_stats['raw_1951_2023']['p_hit_given_prev_hit']:.3f} vs P(hit|no_hit)={ht_stats['raw_1951_2023']['p_hit_given_prev_no_hit']:.3f} (RR={ht_stats['raw_1951_2023']['relative_risk']:.2f}x, OR={ht_stats['raw_1951_2023']['odds_ratio']:.2f}, p={ht_stats['raw_1951_2023']['fisher_p']:.2e})")
    print(f"  CTRL CELL GEO (MH 1970-2023): OR={ht_stats['within_cell_mantel_haenszel_1970_2023']['odds_ratio']:.3f}")
    print(f"  CTRL PRIOR+YEAR (Logit 1970-2023): prev_hit OR={ht_stats['logistic_prev_hit_controlling_prior_and_year_1970_2023']['odds_ratio_prev_hit']:.3f} (p={ht_stats['logistic_prev_hit_controlling_prior_and_year_1970_2023']['p_value']:.4f}), log_prior coef={ht_stats['logistic_prev_hit_controlling_prior_and_year_1970_2023']['coef_log_prior_rate']:.3f}")
    for r in ht_stats["recurrence_by_time_window_1990_2023"]:
        print(f"    Window {r['window']:10s}: emp={100*r['emp_prob']:6.3f}% vs base={100*r['baseline_prob']:6.3f}% ({r['lift_vs_cell_rate']}x)")

    # 2. Precompute strictly causal annual/seasonal Empirical Bayes priors for years 2015..2023
    # Using Gamma-Poisson shrinkage: posterior_rate = (alpha0 + sum_events) / (beta0 + n_years)
    # where prior mean = regional mean rate, prior strength beta0 = 15 years (effective sample size)
    n_cells = 263
    cell_x = grid_gdf.geometry.centroid.x.to_numpy() / 1000.0
    cell_y = grid_gdf.geometry.centroid.y.to_numpy() / 1000.0

    in_cells = torn[torn["cell_idx"] >= 0].copy()
    ev_yr = in_cells["yr"].to_numpy()
    ev_mo = in_cells["mo"].to_numpy()
    ev_qtr = ((ev_mo - 1) // 3) + 1
    ev_mag = in_cells["mag"].to_numpy()
    ev_cell = in_cells["cell_idx"].to_numpy()
    # Event hours relative to 1950-01-01 00:00 UTC for exact causal rolling windows
    epoch = pd.Timestamp("1950-01-01 00:00:00", tz="UTC")
    ev_hr = ((in_cells["ts_utc"] - epoch).dt.total_seconds() / 3600.0).to_numpy()
    # Sort all bbox+buffer events by hour for upstream outbreak checks!
    torn_s = torn.sort_values("ts_utc").reset_index(drop=True)
    all_hr = ((torn_s["ts_utc"] - epoch).dt.total_seconds() / 3600.0).to_numpy()
    all_x = torn_s["x_km"].to_numpy()
    all_y = torn_s["y_km"].to_numpy()
    all_mag = torn_s["mag"].to_numpy()

    # Precompute annual tables for Y in 2015..2023 (STRICTLY yr <= Y - 1!)
    ann = {}
    for Y in range(2015, 2024):
        m_all = ev_yr < Y
        m_mod = (ev_yr >= 1980) & (ev_yr < Y)
        ny_all = float(Y - 1950)
        ny_mod = float(Y - 1980)
        c_all = np.bincount(ev_cell[m_all], minlength=n_cells).astype(np.float64)
        c_ef2 = np.bincount(ev_cell[m_all & (ev_mag >= 2)], minlength=n_cells).astype(np.float64)
        c_mod = np.bincount(ev_cell[m_mod], minlength=n_cells).astype(np.float64)
        c_1yr = np.bincount(ev_cell[ev_yr == Y - 1], minlength=n_cells).astype(np.float64)
        c_3yr = np.bincount(ev_cell[(ev_yr >= Y - 3) & (ev_yr < Y)], minlength=n_cells).astype(np.float64)
        c_10yr = np.bincount(ev_cell[(ev_yr >= Y - 10) & (ev_yr < Y)], minlength=n_cells).astype(np.float64)

        # Gamma-Poisson EB prior (shrunk toward regional mean with strength = 15 yr)
        mu_all = c_all.mean() / ny_all
        beta0 = 15.0
        eb_all = (beta0 * mu_all + c_all) / (beta0 + ny_all)
        mu_ef2 = c_ef2.mean() / ny_all
        eb_ef2 = (beta0 * mu_ef2 + c_ef2) / (beta0 + ny_all)
        mu_mod = c_mod.mean() / ny_mod
        eb_mod = (beta0 * mu_mod + c_mod) / (beta0 + ny_mod)

        # EB posterior combining long-term cell prior (strength=15 yr) with recent 5-yr counts!
        c_5yr = np.bincount(ev_cell[(ev_yr >= Y - 5) & (ev_yr < Y)], minlength=n_cells).astype(np.float64)
        eb_post_5yr = (15.0 * eb_all + c_5yr) / (15.0 + 5.0)
        eb_post_ratio = eb_post_5yr / (eb_all + 1e-4)  # >1 = cell running hotter than long-term normal!

        # 3x3 neighborhood smoothed rates & recency
        eb_3x3 = np.array([eb_all[n].mean() for n in nbrs_3x3])
        eb_ef2_3x3 = np.array([eb_ef2[n].mean() for n in nbrs_3x3])
        c3_3x3 = np.array([c_3yr[n].sum() for n in nbrs_3x3])
        c10_3x3 = np.array([c_10yr[n].sum() for n in nbrs_3x3])

        # Seasonal (monthly) EB rate (strength=25 yr)
        eb_mo = np.zeros((12, n_cells), dtype=np.float64)
        for mo in range(1, 13):
            cm = np.bincount(ev_cell[m_all & (ev_mo == mo)], minlength=n_cells).astype(np.float64)
            mum = cm.mean() / ny_all
            eb_mo[mo - 1] = (25.0 * mum + cm) / (25.0 + ny_all)

        # Quarterly EB rate
        eb_qtr = np.zeros((4, n_cells), dtype=np.float64)
        for qt in range(1, 5):
            cq = np.bincount(ev_cell[m_all & (ev_qtr == qt)], minlength=n_cells).astype(np.float64)
            muq = cq.mean() / ny_all
            eb_qtr[qt - 1] = (20.0 * muq + cq) / (20.0 + ny_all)

        # Cell historical hit-year fraction P(hit >=1 in a year)
        hit_yrs = np.zeros(n_cells, dtype=np.float64)
        for yy in range(1950, Y):
            hit_yrs += (np.bincount(ev_cell[ev_yr == yy], minlength=n_cells) > 0).astype(np.float64)
        eb_hit_prob = (15.0 * (hit_yrs.mean() / ny_all) + hit_yrs) / (15.0 + ny_all)

        ann[Y] = {
            "eb_all": eb_all, "eb_ef2": eb_ef2, "eb_mod": eb_mod,
            "eb_hit_prob": eb_hit_prob, "eb_3x3": eb_3x3, "eb_ef2_3x3": eb_ef2_3x3,
            "eb_post_5yr": eb_post_5yr, "eb_post_ratio": eb_post_ratio,
            "c_1yr": c_1yr, "c_3yr": c_3yr, "c_10yr": c_10yr,
            "c3_3x3": c3_3x3, "c10_3x3": c10_3x3,
            "eb_mo": eb_mo, "eb_qtr": eb_qtr,
        }

    # 3. Compute exact hourly feature tensor for all 7,113 HRRR hours (strictly causal < t!)
    fnames = [
        "b_eb_rate_all", "b_eb_rate_ef2", "b_eb_rate_mod80", "b_eb_hit_prob_yr",
        "b_eb_rate_3x3", "b_eb_rate_ef2_3x3", "b_eb_rate_month", "b_eb_rate_qtr",
        "b_eb_post_5yr", "b_eb_post_ratio",
        "b_prior_1yr_cell", "b_prior_3yr_cell", "b_prior_10yr_cell",
        "b_prior_3yr_3x3", "b_prior_10yr_3x3",
        "b_log_days_since_cell", "b_log_days_since_3x3",
        "b_up_torn_cnt_6h", "b_up_torn_cnt_24h", "b_up_ef2_cnt_24h",
        "b_local_torn_cnt_6h", "b_dist_nearest_torn_24h_km",
    ]
    T = len(target_h)
    B = np.zeros((T, n_cells, len(fnames)), dtype=np.float32)

    # Maintain sorted per-cell last event hour using pointer scan!
    order_ev = np.argsort(ev_hr)
    ev_hr_s = ev_hr[order_ev]
    ev_cell_s = ev_cell[order_ev]
    last_ev_cell = np.full(n_cells, -1e9, dtype=np.float64)
    p_ev = 0
    n_ev_s = len(ev_hr_s)

    for ti, hi in enumerate(target_h):
        ts = hours[int(hi)]
        t_hr = (ts - epoch).total_seconds() / 3600.0
        Y = int(ts.year)
        mo = int(ts.month)
        qt = (mo - 1) // 3
        a = ann[Y]

        # Advance strictly prior events (< t_hr)
        while p_ev < n_ev_s and ev_hr_s[p_ev] < t_hr:
            last_ev_cell[ev_cell_s[p_ev]] = ev_hr_s[p_ev]
            p_ev += 1

        days_cell = np.clip((t_hr - last_ev_cell) / 24.0, 0.01, 25000.0)
        # Never hit yet -> cap at max observation length (Y-1950)*365
        days_cell = np.where(last_ev_cell < 0, (Y - 1950) * 365.0, days_cell)
        days_3x3 = np.array([days_cell[n].min() for n in nbrs_3x3])

        # Upstream confirmed tornadoes in prior 6h and 24h (STRICTLY < t_hr!)
        # Upstream sector: west/southwest/south of cell, 30..300 km away (dx in [-300, 30], dy in [-300, 60])
        i_hi = np.searchsorted(all_hr, t_hr, side="left")
        i_6 = np.searchsorted(all_hr, t_hr - 6.0, side="left")
        i_24 = np.searchsorted(all_hr, t_hr - 24.0, side="left")

        up6 = np.zeros(n_cells, dtype=np.float32)
        up24 = np.zeros(n_cells, dtype=np.float32)
        upef2_24 = np.zeros(n_cells, dtype=np.float32)
        loc6 = np.zeros(n_cells, dtype=np.float32)
        dmin24 = np.full(n_cells, 500.0, dtype=np.float32)

        if i_hi > i_24:
            dx = all_x[i_24:i_hi][None, :] - cell_x[:, None]  # (263, k)
            dy = all_y[i_24:i_hi][None, :] - cell_y[:, None]
            dist = np.hypot(dx, dy)
            dmin24 = np.clip(dist.min(axis=1), 0.0, 500.0).astype(np.float32)
            # Upstream sector W/SW/S (30 to 300 km)
            is_up = (dist >= 25.0) & (dist <= 300.0) & (dx <= 35.0) & (dy <= 60.0)
            up24 = is_up.sum(axis=1).astype(np.float32)
            m2 = all_mag[i_24:i_hi] >= 2
            if m2.any():
                upef2_24 = (is_up & m2[None, :]).sum(axis=1).astype(np.float32)
            if i_hi > i_6:
                off = i_6 - i_24
                up6 = is_up[:, off:].sum(axis=1).astype(np.float32)
                loc6 = (dist[:, off:] <= 50.0).sum(axis=1).astype(np.float32)

        B[ti, :, 0] = a["eb_all"]
        B[ti, :, 1] = a["eb_ef2"]
        B[ti, :, 2] = a["eb_mod"]
        B[ti, :, 3] = a["eb_hit_prob"]
        B[ti, :, 4] = a["eb_3x3"]
        B[ti, :, 5] = a["eb_ef2_3x3"]
        B[ti, :, 6] = a["eb_mo"][mo - 1]
        B[ti, :, 7] = a["eb_qtr"][qt]
        B[ti, :, 8] = a["eb_post_5yr"]
        B[ti, :, 9] = a["eb_post_ratio"]
        B[ti, :, 10] = a["c_1yr"]
        B[ti, :, 11] = a["c_3yr"]
        B[ti, :, 12] = a["c_10yr"]
        B[ti, :, 13] = a["c3_3x3"]
        B[ti, :, 14] = a["c10_3x3"]
        B[ti, :, 15] = np.log1p(days_cell)
        B[ti, :, 16] = np.log1p(days_3x3)
        B[ti, :, 17] = up6
        B[ti, :, 18] = up24
        B[ti, :, 19] = upef2_24
        B[ti, :, 20] = loc6
        B[ti, :, 21] = dmin24

    assert np.isfinite(B).all(), "Non-finite value in Block B!"
    out_npz = P2 / "cache" / "block_b_bayes.npz"
    np.savez_compressed(out_npz, hour_idx=target_h, features=B, feature_names=np.array(fnames, dtype=object))
    print(f"Saved {out_npz}: shape={B.shape} ({out_npz.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
