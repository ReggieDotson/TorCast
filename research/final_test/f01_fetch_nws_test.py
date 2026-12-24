"""Fetch 2024-2025 NWS TO.W and SV.W polygons from IEM (EPSG:5070 + dedup exact parity with phase3/scripts/00b_fetch_nws_warnings.py)."""
import os
import importlib.util, json, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
import geopandas as gpd

spec = importlib.util.spec_from_file_location("nw", os.environ.get("TORCAST_WORKSPACE", ".") + "/phase3/scripts/00b_fetch_nws_warnings.py")
nw = importlib.util.module_from_spec(spec); spec.loader.exec_module(nw)

P1_DATA = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1/data"
P3_CACHE = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase3/cache"
TEST_CACHE = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "final_test_2024_2025/cache"

def main():
    t0 = time.time()
    grid_gdf = gpd.read_file(P1_DATA / "grid_cells.geojson").to_crs("EPSG:5070")
    grid_df = pd.read_parquet(P1_DATA / "grid_cells.parquet")
    grid_gdf = grid_gdf.set_index("cell_id").reindex(grid_df["cell_id"].astype(str)).reset_index()
    n_cells = len(grid_df)
    cell_x = (grid_gdf.geometry.centroid.x.to_numpy() / 1000.0).astype(np.float32)
    cell_y = (grid_gdf.geometry.centroid.y.to_numpy() / 1000.0).astype(np.float32)
    nbrs_3x3 = nw.build_neighbors(grid_df)
    cid_map = {c: i for i, c in enumerate(grid_df["cell_id"].astype(str))}

    jobs = [(yr, ph) for yr in (2024, 2025) for ph in ("TO", "SV")]
    parts = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(nw.fetch_year_phenom, yr, ph): (yr, ph) for yr, ph in jobs}
        for f in as_completed(futs):
            yr, ph = futs[f]
            g = f.result()
            print(f"  Fetched {yr} {ph}.W: {len(g) if g is not None else 0} raw polygons", flush=True)
            if g is not None:
                parts.append(g)

    wwa = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=parts[0].crs).to_crs("EPSG:5070")
    iss_col = "ISSUED" if "ISSUED" in wwa.columns else "utc_issue"
    exp_col = "EXPIRED" if "EXPIRED" in wwa.columns else "utc_expire"
    def parse_ts(s):
        st = s.astype(str).str.strip()
        ts = pd.to_datetime(st, format="%Y%m%d%H%M", utc=True, errors="coerce")
        if ts.isna().mean() > 0.2:
            ts = pd.to_datetime(st, utc=True, errors="coerce")
        return ts
    wwa["ts_issue"] = parse_ts(wwa[iss_col])
    wwa["ts_expire"] = parse_ts(wwa[exp_col])
    wwa = wwa[wwa["ts_issue"].notna() & wwa["ts_expire"].notna()].copy()
    wwa = wwa[(wwa["ts_issue"] >= "2024-01-01 00:00:00+00:00") & (wwa["ts_issue"] < "2026-01-01 00:00:00+00:00")].copy()
    ded_cols = [c for c in ("WFO", "PHENOM", "EVENTID", "ts_issue") if c in wwa.columns]
    if ded_cols:
        wwa = wwa.drop_duplicates(subset=ded_cols).reset_index(drop=True)
    if "EMERGENC" in wwa.columns:
        wwa["is_emerg"] = wwa["EMERGENC"].astype(str).str.upper().isin(["1", "T", "TRUE", "Y", "YES"]).astype(np.int8)
    elif "IS_EMERG" in wwa.columns:
        wwa["is_emerg"] = wwa["IS_EMERG"].astype(str).str.upper().isin(["1", "T", "TRUE", "Y", "YES"]).astype(np.int8)
    else:
        wwa["is_emerg"] = np.int8(0)
    if "TORNADO" in wwa.columns:
        wwa["is_obs_tor"] = wwa["TORNADO"].astype(str).str.upper().str.contains("OBSERVED", na=False).astype(np.int8)
    else:
        wwa["is_obs_tor"] = np.int8(0)
    cents = wwa.geometry.centroid
    wwa["x_km"] = (cents.x / 1000.0).astype(np.float32)
    wwa["y_km"] = (cents.y / 1000.0).astype(np.float32)
    wwa["ev_uid"] = np.arange(len(wwa), dtype=np.int32)
    wwa["phen"] = wwa["phen_q"].astype(str)

    ev_2425 = wwa[["ev_uid", "phen", "ts_issue", "ts_expire", "x_km", "y_km", "is_emerg", "is_obs_tor"]].copy()
    hit_2425 = gpd.sjoin(wwa[["ev_uid", "geometry"]], grid_gdf[["cell_id", "geometry"]], how="inner", predicate="intersects")
    hit_2425["ci"] = hit_2425["cell_id"].astype(str).map(cid_map).astype(np.int16)
    hit_2425 = hit_2425[["ev_uid", "ci"]].drop_duplicates().reset_index(drop=True)
    ev_2425.to_parquet(TEST_CACHE / "nws_warnings_events_2024_2025.parquet", index=False)
    hit_2425.to_parquet(TEST_CACHE / "nws_warnings_cell_hits_2024_2025.parquet", index=False)

    # Continuity with 2015-2023 historical warnings for last_to_cell / last_sv_cell
    ev_old = pd.read_parquet(P3_CACHE / "nws_warnings_events_2015_2023.parquet")
    hit_old = pd.read_parquet(P3_CACHE / "nws_warnings_cell_hits_2015_2023.parquet")
    off = int(ev_old["ev_uid"].max()) + 1
    ev_2425_s = ev_2425.copy(); ev_2425_s["ev_uid"] = ev_2425_s["ev_uid"] + off
    hit_2425_s = hit_2425.copy(); hit_2425_s["ev_uid"] = hit_2425_s["ev_uid"] + off
    ev_all = pd.concat([ev_old, ev_2425_s], ignore_index=True)
    hit_all = pd.concat([hit_old, hit_2425_s], ignore_index=True)
    uid_map = {int(u): i for i, u in enumerate(ev_all["ev_uid"].to_numpy())}
    ev_all["ev_uid"] = np.arange(len(ev_all), dtype=np.int32)
    hit_all["ev_uid"] = hit_all["ev_uid"].map(uid_map).astype(np.int32)

    p1a = np.load(TEST_CACHE / "test_phase1a_2024_2025.npz")
    target_h = np.sort(p1a["test_active_global"].astype(np.int32))
    hours = pd.date_range("2015-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz="UTC")
    epoch = pd.Timestamp("2015-01-01 00:00:00", tz="UTC")

    ev_iss_hr = ((ev_all["ts_issue"] - epoch).dt.total_seconds() / 3600.0).to_numpy()
    ev_exp_hr = ((ev_all["ts_expire"] - epoch).dt.total_seconds() / 3600.0).to_numpy()
    ev_is_to = (ev_all["phen"] == "TO").to_numpy()
    ev_is_sv = (ev_all["phen"] == "SV").to_numpy()
    ev_x = ev_all["x_km"].to_numpy(); ev_y = ev_all["y_km"].to_numpy()
    ev_em = ev_all["is_emerg"].to_numpy(); ev_obs = ev_all["is_obs_tor"].to_numpy()

    uid_arr = hit_all["ev_uid"].to_numpy(); ci_arr = hit_all["ci"].to_numpy()
    ord_u = np.argsort(uid_arr)
    uid_s, ci_s = uid_arr[ord_u], ci_arr[ord_u]
    ev_starts = np.searchsorted(uid_s, np.arange(len(ev_all)), side="left")
    ev_ends = np.searchsorted(uid_s, np.arange(len(ev_all)), side="right")

    ord_t = np.argsort(ev_iss_hr)
    iss_s = ev_iss_hr[ord_t]; exp_s = ev_exp_hr[ord_t]
    to_s = ev_is_to[ord_t]; sv_s = ev_is_sv[ord_t]
    x_s = ev_x[ord_t]; y_s = ev_y[ord_t]
    em_s = ev_em[ord_t]; obs_s = ev_obs[ord_t]
    st_s = ev_starts[ord_t]; en_s = ev_ends[ord_t]

    fnames = [
        "w_to_active_cell", "w_sv_active_cell", "w_to_obs_active_cell", "w_to_emerg_active_cell",
        "w_to_cnt_1h_cell", "w_to_cnt_3h_cell", "w_to_cnt_6h_cell", "w_to_cnt_24h_cell",
        "w_to_cnt_3h_3x3", "w_to_cnt_6h_3x3",
        "w_sv_cnt_1h_cell", "w_sv_cnt_3h_cell", "w_sv_cnt_6h_cell",
        "w_to_up_1h", "w_to_up_3h", "w_to_up_6h", "w_to_up_24h",
        "w_sv_up_1h", "w_sv_up_3h", "w_sv_up_6h",
        "w_dist_nearest_to_3h_km", "w_dist_nearest_to_6h_km", "w_dist_nearest_to_24h_km",
        "w_dist_nearest_sv_3h_km",
        "w_log_hr_since_to_cell", "w_log_hr_since_to_3x3", "w_log_hr_since_sv_cell",
        "w_reg_to_active", "w_reg_to_3h", "w_reg_sv_3h",
    ]
    T = len(target_h)
    W = np.zeros((T, n_cells, len(fnames)), dtype=np.float32)
    last_to_cell = np.full(n_cells, -1e9, dtype=np.float64)
    last_sv_cell = np.full(n_cells, -1e9, dtype=np.float64)
    p_ev = 0; n_ev = len(iss_s)

    for ti, hi in enumerate(target_h):
        t_hr = (hours[int(hi)] - epoch).total_seconds() / 3600.0
        while p_ev < n_ev and iss_s[p_ev] <= t_hr:
            s_i, e_i = st_s[p_ev], en_s[p_ev]
            if e_i > s_i:
                cells = ci_s[s_i:e_i]
                if to_s[p_ev]: last_to_cell[cells] = iss_s[p_ev]
                else: last_sv_cell[cells] = iss_s[p_ev]
            p_ev += 1

        i_hi = p_ev
        i_24 = np.searchsorted(iss_s[:i_hi], t_hr - 24.0, side="left")
        to_act = np.zeros(n_cells, np.float32); sv_act = np.zeros(n_cells, np.float32)
        to_obs_act = np.zeros(n_cells, np.float32); to_em_act = np.zeros(n_cells, np.float32)
        to_1 = np.zeros(n_cells, np.float32); to_3 = np.zeros(n_cells, np.float32)
        to_6 = np.zeros(n_cells, np.float32); to_24 = np.zeros(n_cells, np.float32)
        sv_1 = np.zeros(n_cells, np.float32); sv_3 = np.zeros(n_cells, np.float32); sv_6 = np.zeros(n_cells, np.float32)
        reg_to_act = 0.0; reg_to_3 = 0.0; reg_sv_3 = 0.0
        d_to_3 = np.full(n_cells, 500.0, np.float32); d_to_6 = np.full(n_cells, 500.0, np.float32)
        d_to_24 = np.full(n_cells, 500.0, np.float32); d_sv_3 = np.full(n_cells, 500.0, np.float32)
        up_to_1 = np.zeros(n_cells, np.float32); up_to_3 = np.zeros(n_cells, np.float32)
        up_to_6 = np.zeros(n_cells, np.float32); up_to_24 = np.zeros(n_cells, np.float32)
        up_sv_1 = np.zeros(n_cells, np.float32); up_sv_3 = np.zeros(n_cells, np.float32); up_sv_6 = np.zeros(n_cells, np.float32)

        if i_hi > i_24:
            age = t_hr - iss_s[i_24:i_hi]
            is_act = exp_s[i_24:i_hi] >= t_hr
            sub_to = to_s[i_24:i_hi]; sub_sv = sv_s[i_24:i_hi]
            sub_em = em_s[i_24:i_hi]; sub_obs = obs_s[i_24:i_hi]
            for k in range(i_hi - i_24):
                gi = i_24 + k
                s_i, e_i = st_s[gi], en_s[gi]
                if e_i <= s_i: continue
                cells = ci_s[s_i:e_i]; ag = age[k]
                if sub_to[k]:
                    to_24[cells] += 1.0
                    if ag <= 6.0: to_6[cells] += 1.0
                    if ag <= 3.0: to_3[cells] += 1.0; reg_to_3 += 1.0
                    if ag <= 1.0: to_1[cells] += 1.0
                    if is_act[k]:
                        to_act[cells] += 1.0; reg_to_act += 1.0
                        if sub_obs[k]: to_obs_act[cells] += 1.0
                        if sub_em[k]: to_em_act[cells] += 1.0
                else:
                    if ag <= 6.0: sv_6[cells] += 1.0
                    if ag <= 3.0: sv_3[cells] += 1.0; reg_sv_3 += 1.0
                    if ag <= 1.0: sv_1[cells] += 1.0
                    if is_act[k]: sv_act[cells] += 1.0

            dx = x_s[i_24:i_hi][None, :] - cell_x[:, None]
            dy = y_s[i_24:i_hi][None, :] - cell_y[:, None]
            dist = np.hypot(dx, dy)
            is_up = (dist >= 25.0) & (dist <= 300.0) & (dx <= 35.0) & (dy <= 60.0)
            m_to = sub_to[None, :]; m_sv = sub_sv[None, :]
            m_1 = (age <= 1.0)[None, :]; m_3 = (age <= 3.0)[None, :]; m_6 = (age <= 6.0)[None, :]
            up_to_24 = (is_up & m_to).sum(axis=1)
            up_to_6 = (is_up & m_to & m_6).sum(axis=1)
            up_to_3 = (is_up & m_to & m_3).sum(axis=1)
            up_to_1 = (is_up & m_to & m_1).sum(axis=1)
            up_sv_6 = (is_up & m_sv & m_6).sum(axis=1)
            up_sv_3 = (is_up & m_sv & m_3).sum(axis=1)
            up_sv_1 = (is_up & m_sv & m_1).sum(axis=1)
            if sub_to.any(): d_to_24 = np.clip(dist[:, sub_to].min(axis=1), 0.0, 500.0)
            if (sub_to & (age <= 6.0)).any(): d_to_6 = np.clip(dist[:, sub_to & (age <= 6.0)].min(axis=1), 0.0, 500.0)
            if (sub_to & (age <= 3.0)).any(): d_to_3 = np.clip(dist[:, sub_to & (age <= 3.0)].min(axis=1), 0.0, 500.0)
            if (sub_sv & (age <= 3.0)).any(): d_sv_3 = np.clip(dist[:, sub_sv & (age <= 3.0)].min(axis=1), 0.0, 500.0)

        to_3_3x3 = np.array([to_3[n].sum() for n in nbrs_3x3], np.float32)
        to_6_3x3 = np.array([to_6[n].sum() for n in nbrs_3x3], np.float32)
        hr_to = np.where(last_to_cell < -1e8, 24.0 * 365.0 * 3.0, np.clip(t_hr - last_to_cell, 0.05, 24.0 * 365.0 * 3.0))
        hr_sv = np.where(last_sv_cell < -1e8, 24.0 * 365.0 * 3.0, np.clip(t_hr - last_sv_cell, 0.05, 24.0 * 365.0 * 3.0))
        hr_to_3x3 = np.array([hr_to[n].min() for n in nbrs_3x3])

        W[ti, :, 0] = to_act; W[ti, :, 1] = sv_act; W[ti, :, 2] = to_obs_act; W[ti, :, 3] = to_em_act
        W[ti, :, 4] = to_1; W[ti, :, 5] = to_3; W[ti, :, 6] = to_6; W[ti, :, 7] = to_24
        W[ti, :, 8] = to_3_3x3; W[ti, :, 9] = to_6_3x3
        W[ti, :, 10] = sv_1; W[ti, :, 11] = sv_3; W[ti, :, 12] = sv_6
        W[ti, :, 13] = up_to_1; W[ti, :, 14] = up_to_3; W[ti, :, 15] = up_to_6; W[ti, :, 16] = up_to_24
        W[ti, :, 17] = up_sv_1; W[ti, :, 18] = up_sv_3; W[ti, :, 19] = up_sv_6
        W[ti, :, 20] = d_to_3; W[ti, :, 21] = d_to_6; W[ti, :, 22] = d_to_24; W[ti, :, 23] = d_sv_3
        W[ti, :, 24] = np.log1p(hr_to); W[ti, :, 25] = np.log1p(hr_to_3x3); W[ti, :, 26] = np.log1p(hr_sv)
        W[ti, :, 27] = reg_to_act; W[ti, :, 28] = reg_to_3; W[ti, :, 29] = reg_sv_3

    assert np.isfinite(W).all()
    out = TEST_CACHE / "nws_warnings_test.npz"
    np.savez_compressed(out, hour_idx=target_h, features=W, feature_names=np.array(fnames, dtype=object))
    cov = {"n_ev_2425": int(len(ev_2425)), "n_to_2425": int((ev_2425["phen"]=="TO").sum()), "n_sv_2425": int((ev_2425["phen"]=="SV").sum()),
           "n_to_2024": int(((ev_2425["phen"]=="TO") & (ev_2425["ts_issue"].dt.year==2024)).sum()),
           "n_to_2025": int(((ev_2425["phen"]=="TO") & (ev_2425["ts_issue"].dt.year==2025)).sum()),
           "x_km_range": [round(float(ev_2425["x_km"].min()), 1), round(float(ev_2425["x_km"].max()), 1)],
           "y_km_range": [round(float(ev_2425["y_km"].min()), 1), round(float(ev_2425["y_km"].max()), 1)],
           "shape": list(W.shape),
           "to_active_mean": round(float(W[:,:,0].mean()), 5),
           "to_active_max": float(W[:,:,0].max()),
           "dist_to_3h_mean": round(float(W[:,:,20].mean()), 2)}
    (TEST_CACHE / "nws_coverage.json").write_text(json.dumps(cov, indent=2))
    print(f"DONE NWS in {time.time()-t0:.1f}s | {cov}", flush=True)

if __name__ == "__main__":
    main()
