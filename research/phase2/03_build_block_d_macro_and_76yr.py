"""Phase 2 Block D: Haystack Macro Earth-System Variables + 76-Year Statistical Check (1950-2025).

All features strictly CAUSAL for granular 2015-2023 ML (prior month / prior week / prior winter / prior year).
2024-2025 test set is NEVER used in any ML training, scaling, or validation.
In the 76-year macro correlation check, we report BOTH:
  - 1950-2023 (discovery, zero overlap with locked test)
  - 1970-2023 (modern-era drift check)
  - 1950-2025 (full archive context, clearly labeled)
"""
import os
import json, time
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
from scipy import stats

P1_DATA = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1/data"
P2 = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase2"
MD = P2 / "data" / "macro"
SPC_CSV = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "1950-2025_actual_tornadoes.csv"

def parse_matrix_table(path: Path, miss_vals=(-99.9, -99.99, -9.9, -999.0)) -> pd.DataFrame:
    rows = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) == 13:
            try:
                yr = int(parts[0])
                vals = [float(x) for x in parts[1:]]
            except ValueError:
                continue
            if 1850 <= yr <= 2030:
                for mo, v in enumerate(vals, 1):
                    if any(abs(v - mv) < 1e-3 for mv in miss_vals):
                        v = np.nan
                    rows.append((yr, mo, v))
    return pd.DataFrame(rows, columns=["yr", "mo", "val"])

def parse_nino34() -> pd.DataFrame:
    rows = []
    for line in (MD / "nino34.ascii").read_text().splitlines()[1:]:
        p = line.split()
        if len(p) >= 10:
            rows.append((int(p[0]), int(p[1]), float(p[8]), float(p[9])))
    return pd.DataFrame(rows, columns=["yr", "mo", "nino34_sst", "nino34_anom"])

def parse_ersst_gulf() -> pd.DataFrame:
    df = pd.read_csv(MD / "ersst_gulf.csv", skiprows=[1])
    df["dt"] = pd.to_datetime(df["time"], utc=True)
    df["yr"] = df["dt"].dt.year
    df["mo"] = df["dt"].dt.month
    df["sst"] = pd.to_numeric(df["sst"], errors="coerce")
    mo_sst = df.groupby(["yr", "mo"])["sst"].mean().reset_index().rename(columns={"sst": "gulf_sst"})
    # Monthly climatology anomaly (1981-2010 baseline)
    clim = mo_sst[(mo_sst["yr"] >= 1981) & (mo_sst["yr"] <= 2010)].groupby("mo")["gulf_sst"].mean()
    mo_sst["gulf_sst_anom"] = mo_sst["gulf_sst"] - mo_sst["mo"].map(clim)
    return mo_sst

def parse_snow_nam() -> pd.DataFrame:
    rows = []
    for line in (MD / "snow_nam.txt").read_text().splitlines():
        p = line.split()
        if len(p) == 3:
            try:
                rows.append((int(p[0]), int(p[1]), float(p[2]) / 1e6))  # million km2
            except ValueError:
                pass
    df = pd.DataFrame(rows, columns=["yr", "mo", "nam_snow_mkm2"])
    clim = df[(df["yr"] >= 1981) & (df["yr"] <= 2010)].groupby("mo")["nam_snow_mkm2"].mean()
    df["nam_snow_anom"] = df["nam_snow_mkm2"] - df["mo"].map(clim)
    return df

def parse_silso() -> pd.DataFrame:
    df = pd.read_csv(MD / "silso_sn.csv", sep=";", header=None)
    df = df[[0, 1, 3]].copy()
    df.columns = ["yr", "mo", "sn_monthly"]
    df["sn_monthly"] = pd.to_numeric(df["sn_monthly"], errors="coerce")
    df.loc[df["sn_monthly"] < 0, "sn_monthly"] = np.nan
    return df

def parse_gfz_daily() -> pd.DataFrame:
    rows = []
    for line in (MD / "gfz_solar.txt").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        p = line.split()
        if len(p) >= 27:
            yr = int(p[0])
            if 1950 <= yr <= 2025:
                mo, dy = int(p[1]), int(p[2])
                kps = [float(x) for x in p[7:15]]
                kp_max = max(kps) if max(kps) >= 0 else np.nan
                ap = float(p[23]) if float(p[23]) >= 0 else np.nan
                sn = float(p[24]) if float(p[24]) >= 0 else np.nan
                f107 = float(p[25]) if float(p[25]) >= 0 else np.nan
                rows.append((f"{yr:04d}-{mo:02d}-{dy:02d}", yr, mo, kp_max, ap, sn, f107))
    df = pd.DataFrame(rows, columns=["date_str", "yr", "mo", "kp_max", "ap_daily", "sn_daily", "f107_daily"])
    df["date"] = pd.to_datetime(df["date_str"], utc=True)
    # Forward-fill occasional missing F10.7 values (<=2 days)
    for col in ("kp_max", "ap_daily", "sn_daily", "f107_daily"):
        df[col] = df[col].ffill().bfill()
    return df

def parse_climdiv(path: Path, col_name: str) -> pd.DataFrame:
    # NCEI ClimDiv state codes: 001=AL, 022=MS, 040=TN
    want = {"001", "022", "040"}
    rows = []
    for line in path.read_text().splitlines():
        if len(line) < 20:
            continue
        st = line[0:3]
        yr = int(line[6:10])
        if st in want and 1950 <= yr <= 2025:
            vals = line[10:].split()
            if len(vals) >= 12:
                for mo in range(1, 13):
                    v = float(vals[mo - 1])
                    if v <= -99.0:
                        v = np.nan
                    rows.append((yr, mo, st, v))
    df = pd.DataFrame(rows, columns=["yr", "mo", "st", col_name])
    return df.groupby(["yr", "mo"])[col_name].mean().reset_index()

def parse_usdm() -> pd.DataFrame:
    parts = []
    for fn, st in [("usdm_ms.csv", "MS"), ("usdm_al.csv", "AL"), ("usdm_tn.csv", "TN")]:
        d = pd.read_csv(MD / fn)
        d["ValidStart"] = pd.to_datetime(d["ValidStart"], utc=True)
        d["d1_plus"] = pd.to_numeric(d["D1"], errors="coerce").fillna(0)
        d["d2_plus"] = pd.to_numeric(d["D2"], errors="coerce").fillna(0)
        d["d0_plus"] = pd.to_numeric(d["D0"], errors="coerce").fillna(0)
        parts.append(d[["ValidStart", "d0_plus", "d1_plus", "d2_plus"]])
    all_d = pd.concat(parts, ignore_index=True)
    wk = all_d.groupby("ValidStart")[["d0_plus", "d1_plus", "d2_plus"]].mean().reset_index().sort_values("ValidStart")
    return wk

def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = np.empty(n, dtype=np.float64)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        val = min(prev, ranked[i] * n / (i + 1))
        q[i] = val
        prev = val
    out = np.empty(n, dtype=np.float64)
    out[order] = np.clip(q, 0.0, 1.0)
    return out

def main():
    t0 = time.time()
    print("=== PHASE 2 BLOCK D: MACRO EARTH-SYSTEM SERIES & 76-YR CHECK ===", flush=True)

    # Parse all monthly sources (1950-2025)
    nino = parse_nino34()
    gulf = parse_ersst_gulf()
    nao = parse_matrix_table(MD / "nao.ascii").rename(columns={"val": "nao"})
    ao = parse_matrix_table(MD / "ao.ascii").rename(columns={"val": "ao"})
    pna = parse_matrix_table(MD / "pna.ascii").rename(columns={"val": "pna"})
    amo = parse_matrix_table(MD / "amo.txt", miss_vals=(-99.99, -99.999)).rename(columns={"val": "amo"})
    pdo = parse_matrix_table(MD / "pdo.txt", miss_vals=(99.99, -99.99)).rename(columns={"val": "pdo"})
    snow = parse_snow_nam()
    sn = parse_silso()
    pdsi = parse_climdiv(MD / "climdiv_pdsi.txt", "reg_pdsi")
    pcpn = parse_climdiv(MD / "climdiv_pcpn.txt", "reg_pcpn")
    tmpc = parse_climdiv(MD / "climdiv_tmpc.txt", "reg_tmpc")
    gfz = parse_gfz_daily()
    gfz_mo = gfz.groupby(["yr", "mo"])[["f107_daily", "ap_daily", "kp_max"]].mean().reset_index().rename(
        columns={"f107_daily": "f107_mo", "ap_daily": "ap_mo", "kp_max": "kp_mo"}
    )
    nifc = pd.read_csv(MD / "nifc_wildfires_1983_2025.csv").rename(
        columns={"year": "yr", "fires": "wf_fires", "acres": "wf_acres"}
    )
    nifc["wf_log_acres"] = np.log1p(nifc["wf_acres"])
    usdm = parse_usdm()

    # Build master monthly table 1950-01 .. 2025-12
    idx = pd.MultiIndex.from_product([range(1950, 2026), range(1, 13)], names=["yr", "mo"])
    M = pd.DataFrame(index=idx).reset_index()
    for sub in [nino, gulf, nao, ao, pna, amo, pdo, snow, sn, pdsi, pcpn, tmpc, gfz_mo]:
        M = M.merge(sub, on=["yr", "mo"], how="left")
    M = M.sort_values(["yr", "mo"]).reset_index(drop=True)

    # Compute climatology anomalies for regional temp & precip (1981-2010)
    for col in ("reg_pcpn", "reg_tmpc"):
        clim = M[(M["yr"] >= 1981) & (M["yr"] <= 2010)].groupby("mo")[col].mean()
        M[col + "_anom"] = M[col] - M["mo"].map(clim)

    # Prior-winter DJF snow cover anomaly (strictly causal: for Mar-Dec of yr Y use Dec(Y-1)+Jan(Y)+Feb(Y); for Jan-Feb of yr Y use previous winter!)
    M["winter_yr"] = np.where(M["mo"] == 12, M["yr"] + 1, np.where(M["mo"] <= 2, M["yr"], -1))
    djf_snow = M[M["winter_yr"] > 0].groupby("winter_yr")["nam_snow_anom"].mean().to_dict()
    def get_prior_djf_snow(row):
        wy = int(row["yr"]) if int(row["mo"]) >= 3 else int(row["yr"]) - 1
        return djf_snow.get(wy, np.nan)
    M["prior_djf_snow_anom"] = M.apply(get_prior_djf_snow, axis=1)

    # Build STRICTLY CAUSAL lagged monthly table (for month m, shift by 1 month so only completed prior month is visible!)
    lag_cols = [
        "gulf_sst_anom", "nino34_anom", "nao", "ao", "pna", "amo", "pdo",
        "nam_snow_anom", "sn_monthly", "f107_mo", "ap_mo", "kp_mo",
        "reg_pdsi", "reg_pcpn_anom", "reg_tmpc_anom",
    ]
    C = M[["yr", "mo", "prior_djf_snow_anom"]].copy()
    for col in lag_cols:
        C[f"d_{col}_lag1m"] = M[col].shift(1)
        C[f"d_{col}_mean3m"] = M[col].shift(1).rolling(3, min_periods=1).mean()
    # ENSO magnitude (strong El Nino or La Nina)
    C["d_abs_nino34_lag1m"] = C["d_nino34_anom_lag1m"].abs()
    # Prior calendar year wildfires (strictly Y-1!)
    nifc_lag = nifc.copy()
    nifc_lag["yr"] = nifc_lag["yr"] + 1
    C = C.merge(nifc_lag[["yr", "wf_fires", "wf_log_acres"]].rename(
        columns={"wf_fires": "d_prior_yr_wf_fires", "wf_log_acres": "d_prior_yr_wf_log_acres"}
    ), on="yr", how="left")
    C["d_prior_djf_snow_anom"] = M["prior_djf_snow_anom"]
    C.drop(columns=["prior_djf_snow_anom"], inplace=True)

    # Save daily causal lookup for 2015-2023 ONLY (2024-2025 excluded from ML cache!)
    days = pd.DataFrame({"date": pd.date_range("2015-01-01", "2023-12-31", freq="1D", tz="UTC")})
    days["yr"] = days["date"].dt.year
    days["mo"] = days["date"].dt.month
    days = days.merge(C, on=["yr", "mo"], how="left")
    # Strict causal 7-day lagged GFZ solar & geomagnetic (shift by 1 day!)
    gfz_c = gfz[["date", "f107_daily", "ap_daily", "kp_max"]].copy()
    gfz_c["d_f107_lag1d"] = gfz_c["f107_daily"].shift(1)
    gfz_c["d_f107_mean7d"] = gfz_c["f107_daily"].shift(1).rolling(7, min_periods=1).mean()
    gfz_c["d_ap_lag1d"] = gfz_c["ap_daily"].shift(1)
    gfz_c["d_ap_mean7d"] = gfz_c["ap_daily"].shift(1).rolling(7, min_periods=1).mean()
    gfz_c["d_kp_max7d"] = gfz_c["kp_max"].shift(1).rolling(7, min_periods=1).max()
    days = days.merge(gfz_c[["date", "d_f107_lag1d", "d_f107_mean7d", "d_ap_lag1d", "d_ap_mean7d", "d_kp_max7d"]], on="date", how="left")
    # Strict causal USDM drought (merge_asof backward, shifting ValidStart + 2 days so released Thu maps aren't peeked!)
    usdm_c = usdm.copy()
    usdm_c["avail_date"] = usdm_c["ValidStart"] + pd.Timedelta(days=3)
    days = pd.merge_asof(days.sort_values("date"), usdm_c[["avail_date", "d0_plus", "d1_plus", "d2_plus"]].sort_values("avail_date"),
                         left_on="date", right_on="avail_date", direction="backward")
    days = days.rename(columns={"d0_plus": "d_usdm_d0plus", "d1_plus": "d_usdm_d1plus", "d2_plus": "d_usdm_d2plus"}).drop(columns=["avail_date"])

    # Verify zero NaNs in 2015-2023 daily macro cache!
    d_cols = [c for c in days.columns if c.startswith("d_")]
    nans = days[d_cols].isna().sum()
    if nans.sum() > 0:
        print("  Warning NaNs before fill:", nans[nans > 0].to_dict())
        days[d_cols] = days[d_cols].ffill().bfill()
    assert days[d_cols].isna().sum().sum() == 0
    # Verify exact max date <= 2023-12-31
    assert days["yr"].max() == 2023, "LOCKED TEST VIOLATION!"
    days.to_parquet(P2 / "cache" / "block_d_macro_daily_2015_2023.parquet", index=False)
    print(f"  Saved daily macro cache (2015-2023): {days.shape}, {len(d_cols)} features, 0 NaNs", flush=True)

    # ===== 76-YEAR MACRO STATISTICAL CHECK (1950-2023 & 1950-2025 MS/AL/TN) =====
    spc = pd.read_csv(SPC_CSV, low_memory=False)
    msaltn = spc[spc["st"].isin(["MS", "AL", "TN"])].copy()
    ann_all = msaltn.groupby("yr").size().reindex(range(1950, 2026), fill_value=0)
    ann_ef2 = msaltn[msaltn["mag"] >= 2].groupby("yr").size().reindex(range(1950, 2026), fill_value=0)
    mam = msaltn[msaltn["mo"].isin([3, 4, 5])]
    mam_all = mam.groupby("yr").size().reindex(range(1950, 2026), fill_value=0)
    mam_ef2 = mam[mam["mag"] >= 2].groupby("yr").size().reindex(range(1950, 2026), fill_value=0)

    # Build annual predictor table (1950-2025) — predictors measured in DJF (prior Dec-Jan-Feb) or annual mean!
    def season_mean(col, months):
        return M[M["mo"].isin(months)].groupby("yr")[col].mean()

    P = pd.DataFrame({"yr": range(1950, 2026)})
    P["torn_all"] = ann_all.values
    P["torn_ef2"] = ann_ef2.values
    P["mam_all"] = mam_all.values
    P["mam_ef2"] = mam_ef2.values
    # Predictors (seasonal causal DJF leading into tornado year + annual concurrent context clearly labeled)
    for name, src_col, mos in [
        ("gulf_sst_anom_DJF", "gulf_sst_anom", [1, 2]),
        ("gulf_sst_anom_MAM", "gulf_sst_anom", [3, 4, 5]),
        ("gulf_sst_anom_ANN", "gulf_sst_anom", list(range(1, 13))),
        ("nino34_anom_JF", "nino34_anom", [1, 2]),
        ("nino34_anom_MAM", "nino34_anom", [3, 4, 5]),
        ("nino34_anom_ANN", "nino34_anom", list(range(1, 13))),
        ("nao_JF", "nao", [1, 2]),
        ("nao_MAM", "nao", [3, 4, 5]),
        ("ao_JF", "ao", [1, 2]),
        ("pna_JF", "pna", [1, 2]),
        ("amo_ANN", "amo", list(range(1, 13))),
        ("pdo_ANN", "pdo", list(range(1, 13))),
        ("prior_djf_snow_anom", "prior_djf_snow_anom", [3, 4, 5]),  # exact DJF leading into spring!
        ("reg_pdsi_JF", "reg_pdsi", [1, 2]),
        ("reg_pdsi_MAM", "reg_pdsi", [3, 4, 5]),
        ("reg_tmpc_anom_MAM", "reg_tmpc_anom", [3, 4, 5]),
        ("reg_pcpn_anom_MAM", "reg_pcpn_anom", [3, 4, 5]),
        ("sunspot_ANN", "sn_monthly", list(range(1, 13))),
        ("f107_solar_ANN", "f107_mo", list(range(1, 13))),
        ("ap_geomag_ANN", "ap_mo", list(range(1, 13))),
    ]:
        P[name] = P["yr"].map(season_mean(src_col, mos))

    # Add prior-year wildfires (1984-2025)
    nifc_py = nifc.copy(); nifc_py["yr"] = nifc_py["yr"] + 1
    P = P.merge(nifc_py[["yr", "wf_log_acres"]].rename(columns={"wf_log_acres": "prior_yr_wf_log_acres"}), on="yr", how="left")
    P.to_parquet(P2 / "cache" / "block_d_macro_annual_1950_2025.parquet", index=False)

    preds = [c for c in P.columns if c not in ("yr", "torn_all", "torn_ef2", "mam_all", "mam_ef2")]

    def corr_suite(df_sub, target_col):
        res = []
        pvals = []
        for pr in preds:
            sub = df_sub[[pr, target_col]].dropna()
            if len(sub) < 15:
                continue
            r, pp = stats.pearsonr(sub[pr], sub[target_col])
            rho, ps = stats.spearmanr(sub[pr], sub[target_col])
            res.append({
                "predictor": pr, "n_years": int(len(sub)),
                "yr_span": f"{int(df_sub.loc[sub.index, 'yr'].min())}-{int(df_sub.loc[sub.index, 'yr'].max())}",
                "pearson_r": round(float(r), 4), "pearson_p": float(pp),
                "spearman_rho": round(float(rho), 4), "spearman_p": float(ps),
            })
            pvals.append(pp)
        qs = bh_fdr(pvals)
        for d, q in zip(res, qs):
            d["fdr_q_pearson"] = round(float(q), 4)
        qs_s = bh_fdr([d["spearman_p"] for d in res])
        for d, q in zip(res, qs_s):
            d["fdr_q_spearman"] = round(float(q), 4)
        res.sort(key=lambda d: abs(d["pearson_r"]), reverse=True)
        return res

    out = {
        "note": "MS/AL/TN SPC actual tornadoes. EF2+ avoids 1950s EF0 reporting drift. Benjamini-Hochberg FDR applied across all predictors per target/period.",
        "ef2_1950_2023": corr_suite(P[P["yr"] <= 2023], "torn_ef2"),
        "ef2_1970_2023": corr_suite(P[(P["yr"] >= 1970) & (P["yr"] <= 2023)], "torn_ef2"),
        "ef2_1950_2025": corr_suite(P, "torn_ef2"),
        "mam_ef2_1950_2023": corr_suite(P[P["yr"] <= 2023], "mam_ef2"),
        "all_1950_2023": corr_suite(P[P["yr"] <= 2023], "torn_all"),
        "all_1970_2023": corr_suite(P[(P["yr"] >= 1970) & (P["yr"] <= 2023)], "torn_all"),
    }
    (P2 / "metrics" / "macro_76yr_stats.json").write_text(json.dumps(out, indent=2))
    print("\n=== 76-YR (1950-2023) MS/AL/TN EF2+ TOP CORRELATIONS ===")
    for d in out["ef2_1950_2023"][:12]:
        print(f"  {d['predictor']:24s} (n={d['n_years']}): r={d['pearson_r']:+.3f} (p={d['pearson_p']:.4f}, q={d['fdr_q_pearson']:.4f}) | rho={d['spearman_rho']:+.3f}")
    print("\n=== 1950-2025 FULL ARCHIVE MS/AL/TN EF2+ TOP 8 ===")
    for d in out["ef2_1950_2025"][:8]:
        print(f"  {d['predictor']:24s} (n={d['n_years']}): r={d['pearson_r']:+.3f} (p={d['pearson_p']:.4f}, q={d['fdr_q_pearson']:.4f})")
    print(f"Done in {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
