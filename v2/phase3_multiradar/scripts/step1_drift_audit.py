"""
TorCast v2 Phase 3 — Step 1: Unsupervised Feature-Distribution Drift Audit
& Baseline Reference Check.

Checks covariate drift (PSI, KS statistic, median/p90 % shift) across:
  - 2021-2022 (train) vs 2023 (val)  [available for drift filtering WITHOUT touching test!]
  - 2021-2023 (train+val) vs 2024-2025 (test)  [diagnostic covariate shift audit, unlabeled!]
Zero label usage in drift audit.
"""
import json, warnings
from pathlib import Path
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

CACHE_P2 = Path('/workspace/tornado-research/torcast_v2_phase2/cache')
OUT_DIR = Path('/workspace/tornado-research/torcast_v2_phase3/cache')
OUT_DIR.mkdir(parents=True, exist_ok=True)

def compute_psi(a, b, n_bins=10):
    a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    if len(a) < 50 or len(b) < 50:
        return np.nan
    qs = np.linspace(0, 1, n_bins + 1)
    edges = np.unique(np.quantile(a, qs))
    if len(edges) < 3:
        # binary/sparse
        vals = np.unique(np.concatenate([a, b]))
        if len(vals) <= 1:
            return 0.0
        pa = np.array([(a == v).mean() for v in vals])
        pb = np.array([(b == v).mean() for v in vals])
    else:
        edges[0] = -np.inf; edges[-1] = np.inf
        pa, _ = np.histogram(a, bins=edges)
        pb, _ = np.histogram(b, bins=edges)
        pa = pa / max(pa.sum(), 1)
        pb = pb / max(pb.sum(), 1)
    eps = 1e-5
    pa = np.clip(pa, eps, None); pb = np.clip(pb, eps, None)
    pa /= pa.sum(); pb /= pb.sum()
    return float(np.sum((pb - pa) * np.log(pb / pa)))

def main():
    df = pd.read_parquet(CACHE_P2 / 'tracked_couplets_p2.parquet')
    df_dom = df[df['in_domain']].copy().reset_index(drop=True)
    print(f"Loaded {len(df):,} total rows, {len(df_dom):,} in-domain rows")

    # Quick summary of splits & targets & radar overlap
    for sp in ['train', 'val', 'test']:
        sub = df_dom[df_dom['split'] == sp]
        print(f"  {sp:5s}: rows={len(sub):7,d}, days={sub['day'].nunique():2d}, "
              f"radars={sub['radar'].nunique()}, tracks={sub['track_id'].nunique():6,d}, "
              f"pre30={sub['y_pre30'].sum():4d} ({100*sub['y_pre30'].mean():.2f}%), "
              f"any30={sub['y_any30'].sum():4d} ({100*sub['y_any30'].mean():.2f}%), "
              f"pre45={sub['y_pre45'].sum():4d} ({100*sub['y_pre45'].mean():.2f}%)")

    # Check overlapping radar timestamps in test
    df_te = df_dom[df_dom['split'] == 'test']
    print("\nRadars active per day in TEST:")
    for day, g in df_te.groupby('day'):
        rads = sorted(g['radar'].unique().tolist())
        is_tor = bool(g['is_tor_day'].any())
        print(f"  {day} (tor={str(is_tor):5s}): {len(g):6,d} rows, {len(rads)} radars {rads}")

    # Check GLM columns carefully
    glm_cols = [c for c in df_dom.columns if c.startswith('glm_')]
    print("\nGLM columns:", glm_cols)
    print("GLM availability by split:", df_dom.groupby('split')['glm_avail'].mean().to_dict())

    # Identify all numeric candidate features (excluding identifiers/labels/banned)
    meta_skip = {
        'lat', 'lon', 'cell_idx', 'radar', 'day', 'split', 'track_id', 'scan_key', 'ts_utc_s', 'year',
        'is_tor_day', 'in_domain', 'az_deg', 'dist_km', 'nyq_ms', 'el_deg', 'mid_el_deg',
        'zdr_arc_dx', 'zdr_arc_dy', 'u_live_ms', 'v_live_ms', 'ux', 'uy', 'L_30', 'L_45',
        'cone30_area_km2', 'cone45_area_km2', 'has_live_motion',
        'y_pre30', 'y_any30', 'y_pre45', 'y_any45',
        'tor_id_pre30', 'tor_mag_pre30', 'tor_lead_pre30_min', 'tor_along_pre30', 'tor_cross_pre30'
    }
    feat_cols = [c for c in df_dom.columns if c not in meta_skip and pd.api.types.is_numeric_dtype(df_dom[c])]

    m_tr = (df_dom['split'] == 'train').to_numpy()
    m_va = (df_dom['split'] == 'val').to_numpy()
    m_tv = m_tr | m_va
    m_te = (df_dom['split'] == 'test').to_numpy()

    rows = []
    for c in feat_cols:
        a_tr = df_dom.loc[m_tr, c].to_numpy(dtype=np.float64)
        a_va = df_dom.loc[m_va, c].to_numpy(dtype=np.float64)
        a_tv = df_dom.loc[m_tv, c].to_numpy(dtype=np.float64)
        a_te = df_dom.loc[m_te, c].to_numpy(dtype=np.float64)

        psi_tv_val = compute_psi(a_tr, a_va)
        psi_tv_te = compute_psi(a_tv, a_te)
        # Subsample for KS speed
        rng = np.random.default_rng(0)
        def ks_fast(x, y):
            x = x[np.isfinite(x)]; y = y[np.isfinite(y)]
            if len(x) < 30 or len(y) < 30: return np.nan
            if len(x) > 20000: x = rng.choice(x, 20000, replace=False)
            if len(y) > 20000: y = rng.choice(y, 20000, replace=False)
            return float(ks_2samp(x, y).statistic)
        ks_val = ks_fast(a_tr, a_va)
        ks_te = ks_fast(a_tv, a_te)

        med_tr = float(np.nanmedian(a_tr)) if np.isfinite(a_tr).any() else np.nan
        med_va = float(np.nanmedian(a_va)) if np.isfinite(a_va).any() else np.nan
        med_tv = float(np.nanmedian(a_tv)) if np.isfinite(a_tv).any() else np.nan
        med_te = float(np.nanmedian(a_te)) if np.isfinite(a_te).any() else np.nan
        p90_tv = float(np.nanpercentile(a_tv, 90)) if np.isfinite(a_tv).any() else np.nan
        p90_te = float(np.nanpercentile(a_te, 90)) if np.isfinite(a_te).any() else np.nan

        pct_med_te = (100.0 * (med_te - med_tv) / abs(med_tv)) if (np.isfinite(med_tv) and abs(med_tv) > 1e-6) else np.nan
        pct_p90_te = (100.0 * (p90_te - p90_tv) / abs(p90_tv)) if (np.isfinite(p90_tv) and abs(p90_tv) > 1e-6) else np.nan

        fam = ('GLM' if c.startswith('glm_') else
               'ENV' if (c.startswith('h_') or c.startswith('s5_')) else
               'TER' if c.startswith('ter_') else
               'CC' if ('cc_' in c or 'tds_' in c) else
               'DP' if ('zdr_' in c or 'kdp_' in c) else 'KIN')
        rows.append({
            'feature': c, 'family': fam,
            'psi_tr_vs_val': psi_tv_val, 'ks_tr_vs_val': ks_val,
            'psi_tv_vs_test': psi_tv_te, 'ks_tv_vs_test': ks_te,
            'med_tr': med_tr, 'med_val': med_va, 'med_tv': med_tv, 'med_te': med_te,
            'pct_med_shift_te': pct_med_te, 'pct_p90_shift_te': pct_p90_te,
            'nan_frac_tv': float((~np.isfinite(a_tv)).mean()),
            'nan_frac_te': float((~np.isfinite(a_te)).mean()),
        })

    drift_df = pd.DataFrame(rows).sort_values('psi_tv_vs_test', ascending=False)
    drift_df.to_csv(OUT_DIR / 'drift_audit.csv', index=False)

    print("\n=== TOP 25 DRIFTING FEATURES (2021-2023 vs 2024-2025, unlabeled PSI) ===")
    cols_show = ['feature', 'family', 'psi_tr_vs_val', 'psi_tv_vs_test', 'ks_tv_vs_test', 'med_tv', 'med_te', 'pct_med_shift_te', 'pct_p90_shift_te']
    print(drift_df[cols_show].head(25).to_string(index=False))

    print("\n=== ALL GLM FEATURES DRIFT ===")
    print(drift_df[drift_df['family'] == 'GLM'][cols_show].sort_values('psi_tv_vs_test', ascending=False).to_string(index=False))

    print("\n=== TOP 15 DRIFTING FEATURES IN TRAIN->VAL (2021-2022 vs 2023, ZERO test peek) ===")
    print(drift_df.sort_values('psi_tr_vs_val', ascending=False)[cols_show].head(15).to_string(index=False))

    # Print family median PSI
    print("\n=== FAMILY SUMMARY (median / max PSI) ===")
    for fam, g in drift_df.groupby('family'):
        print(f"  {fam:4s} (n={len(g):2d}): tr->val med={g['psi_tr_vs_val'].median():.4f} max={g['psi_tr_vs_val'].max():.4f} | "
              f"tv->te med={g['psi_tv_vs_test'].median():.4f} max={g['psi_tv_vs_test'].max():.4f}")

    # Verify exact test_tornadoes count & year distribution
    tt = pd.read_parquet(CACHE_P2 / 'test_tornadoes_p2.parquet')
    print(f"\ntest_tornadoes_p2: {len(tt)} rows, mags={tt['mag'].value_counts().sort_index().to_dict()}")
    spc_all = pd.read_parquet('/workspace/tornado-research/torcast_v2/cache/spc_domain_2020_2025.parquet')
    print("spc_domain by year:", spc_all['yr'].value_counts().sort_index().to_dict())

    # Print Phase 2 exact headline benchmark for reference
    with open('/workspace/tornado-research/torcast_v2_phase2/results.json') as f:
        p2r = json.load(f)
    print("\n=== PHASE 2 HEADLINE KEYS ===")
    for k in p2r.keys():
        if k != 'nws_benchmark':
            print(" ", k, ":", list(p2r[k].keys()) if isinstance(p2r[k], dict) else type(p2r[k]).__name__)
    if 'head_to_head' in p2r:
        for k, v in p2r['head_to_head'].items():
            print(f"  H2H {k}:", {kk: round(vv, 4) if isinstance(vv, float) else vv for kk, vv in v.items() if kk in ('thr','n_episodes','pod_pt','pod_pre','pod_trk','pod_ef2','far_ep','csi_ep_pt','csi_ep_trk','med_lead_pre_min','med_area_km2','km2_hr','ep_init_km2_hr')})

    # Save summary json
    summary = {
        'glm_drift': drift_df[drift_df['family'] == 'GLM'].to_dict(orient='records'),
        'top_20_drift_tv_vs_te': drift_df.head(20).to_dict(orient='records'),
        'top_20_drift_tr_vs_val': drift_df.sort_values('psi_tr_vs_val', ascending=False).head(20).to_dict(orient='records'),
        'family_summary': {
            fam: {
                'n': int(len(g)),
                'psi_tr_val_med': float(g['psi_tr_vs_val'].median()),
                'psi_tr_val_max': float(g['psi_tr_vs_val'].max()),
                'psi_tv_te_med': float(g['psi_tv_vs_test'].median()),
                'psi_tv_te_max': float(g['psi_tv_vs_test'].max()),
            } for fam, g in drift_df.groupby('family')
        }
    }
    with open(OUT_DIR / 'drift_audit_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print("\nSaved drift_audit.csv and drift_audit_summary.json")

if __name__ == '__main__':
    main()
