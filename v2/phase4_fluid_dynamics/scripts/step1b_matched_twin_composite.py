"""
TorCast v2 Phase 4 — Step 1B: Properly Matched, De-Confounded Twin Difference Composite
Strictly on 2023 val (and 2021-22 physical replication) — ZERO test-set leakage!

Two clean, collider-free pairings:
  A. P3-Score-Matched Twins (2023 val): BOTH groups have p3_prob >= 0.16!
     Tornadic (pre-TD, y_pre30==1 & p3>=0.16) vs False-Alarm (never tornadic track & p3>=0.16).
     Also check y_any30==1 & p3>=0.16 vs false-alarm & p3>=0.16.
  B. Physical Twins (2023 val AND 2021-22 train): exact nearest-quantile/cell matching on
     (mr_w_dv, h_stp_max, beam_ht_km) so rotation strength, environment, and beam height are EQUAL!
     That isolates pure residual physics (fluid dynamics, dual-pol, storm-mode, terrain, trends)!
"""
import json, time, warnings
from pathlib import Path
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

P3_CACHE = Path('/workspace/tornado-research/torcast_v2_phase3/cache')
CACHE_P4 = Path('/workspace/tornado-research/torcast_v2_phase4/cache')


def cohens_d_rb(x1, x0):
    x1 = x1[np.isfinite(x1)]
    x0 = x0[np.isfinite(x0)]
    if len(x1) < 15 or len(x0) < 15:
        return np.nan, np.nan, np.nan, np.nan
    m1, m0 = np.mean(x1), np.mean(x0)
    s1, s0 = np.std(x1, ddof=1), np.std(x0, ddof=1)
    sp = np.sqrt(((len(x1) - 1) * s1**2 + (len(x0) - 1) * s0**2) / max(len(x1) + len(x0) - 2, 1))
    d = (m1 - m0) / sp if sp > 1e-12 else 0.0
    try:
        u, _ = mannwhitneyu(x1, x0, alternative='two-sided')
        rb = (2.0 * u) / (len(x1) * len(x0)) - 1.0
    except Exception:
        rb = np.nan
    return float(d), float(rb), float(np.median(x1)), float(np.median(x0))


def match_physical_twins(df_split, tor_mask, fa_pool_mask, seed=42):
    """1-to-3 propensity-free exact stratum matching on (mr_w_dv, h_stp_max, beam_ht_km)."""
    rng = np.random.default_rng(seed)
    tor_df = df_split[tor_mask].copy()
    fa_df = df_split[fa_pool_mask].copy()
    # Build matching bins from tornadic distribution
    dv_bins = np.unique(np.quantile(tor_df['mr_w_dv'].dropna(), np.linspace(0, 1, 9)))
    stp_bins = np.array([-0.1, 0.5, 1.5, 3.0, 6.0, 100.0])
    bh_bins = np.array([0.0, 0.5, 1.0, 1.8, 10.0])
    for d in (tor_df, fa_df):
        d['_b_dv'] = np.digitize(d['mr_w_dv'].fillna(0), dv_bins[1:-1])
        d['_b_stp'] = np.digitize(d['h_stp_max'].fillna(0), stp_bins[1:-1])
        d['_b_bh'] = np.digitize(d['beam_ht_km'].fillna(1.0), bh_bins[1:-1])
        d['_strat'] = d['_b_dv'] * 100 + d['_b_stp'] * 10 + d['_b_bh']
    fa_by_s = {k: g.index.to_numpy() for k, g in fa_df.groupby('_strat')}
    matched_tor_idx, matched_fa_idx = [], []
    for k, g in tor_df.groupby('_strat'):
        pool = fa_by_s.get(k)
        if pool is None or len(pool) == 0:
            continue
        t_idx = g.index.to_numpy()
        n_pick = min(len(pool), len(t_idx) * 2)
        pick = rng.choice(pool, size=n_pick, replace=False)
        matched_tor_idx.extend(t_idx)
        matched_fa_idx.extend(pick)
    return np.array(matched_tor_idx), np.array(matched_fa_idx)


def main():
    t0 = time.time()
    df = pd.read_parquet(CACHE_P4 / 'fused_storms_p4.parquet')
    fd_groups = json.load(open(CACHE_P4 / 'fd_groups.json'))
    all_fd = [c for v in fd_groups.values() for c in v]
    z = np.load(P3_CACHE / 'preds_p3.npz')

    dv = df[df['split'] == 'val'].copy().reset_index(drop=True)
    dv['p3_prob'] = z['ens_y_any30_blend_cal_val']
    dt = df[df['split'] == 'train'].copy().reset_index(drop=True)

    banned_ex = {'lat', 'lon', 'cell_idx', 'radar', 'day', 'split', 'track_id', 'fused_track_id',
                 'scan_key', 'ts_utc_s', 'bin_id', 'year', 'is_tor_day', 'in_domain',
                 'az_deg', 'dist_km', 'nyq_ms', 'el_deg', 'mid_el_deg',
                 'zdr_arc_dx', 'zdr_arc_dy', 'u_live_ms', 'v_live_ms', 'fused_u_ms', 'fused_v_ms',
                 'ux', 'uy', 'L_30', 'L_45', 'cone30_area_km2', 'cone45_area_km2', 'has_live_motion',
                 'doy_sin', 'doy_cos', 'hr_sin', 'hr_cos', 'p3_prob'}
    banned_sub = ('nlcd', 'imp', 'pop', 'urban', 'y_pre', 'y_any', 'tor_id', 'tor_mag', 'tor_lead', 'tor_along', 'tor_cross', 'glm_')
    cand_cols = [c for c in dv.columns if c not in banned_ex and not any(s in c.lower() for s in banned_sub)
                 and pd.api.types.is_numeric_dtype(dv[c])]

    def fam_of(c):
        if c in all_fd:
            for g, cols in fd_groups.items():
                if c in cols:
                    return g.split('_')[0]
        if c.startswith(('sq', 'd5_', 'd12_', 'pk_', 'st_', 'cnt6_')): return 'SEQ'
        if c.startswith('rk_'): return 'RK'
        if c.startswith('mr_'): return 'MR'
        if c.startswith('ter_'): return 'TER'
        if c.startswith(('h_', 's5_')): return 'ENV'
        if c.startswith('glmn_'): return 'GLM'
        if c.startswith('sm_'): return 'SM'
        return 'RAD'

    # ---- Pairing A: P3-Score-Matched Twins (2023 val: BOTH p3 >= 0.16!) ----
    tor_tr_v = set(dv.loc[dv['y_any30'] == 1, 'fused_track_id'].unique())
    a_tor = (dv['y_pre30'] == 1) & (dv['p3_prob'] >= 0.16)
    a_fa  = (dv['y_any30'] == 0) & (~dv['fused_track_id'].isin(tor_tr_v)) & (dv['p3_prob'] >= 0.16)
    print(f"=== PAIRING A: P3-Matched High-Score Twins (2023 Val, BOTH p3>=0.16) ===")
    print(f"  Tornadic pre-TD (p>=0.16): {int(a_tor.sum())} rows ({dv.loc[a_tor,'tor_id_pre30'].nunique()} tornadoes, {dv.loc[a_tor,'fused_track_id'].nunique()} tracks)")
    print(f"  False-Alarm     (p>=0.16): {int(a_fa.sum())} rows ({dv.loc[a_fa,'fused_track_id'].nunique()} tracks)")
    print(f"  Check balance: med mr_w_dv {dv.loc[a_tor,'mr_w_dv'].median():.1f} vs {dv.loc[a_fa,'mr_w_dv'].median():.1f} | "
          f"med p3 {dv.loc[a_tor,'p3_prob'].median():.3f} vs {dv.loc[a_fa,'p3_prob'].median():.3f} | "
          f"med h_stp_max {dv.loc[a_tor,'h_stp_max'].median():.2f} vs {dv.loc[a_fa,'h_stp_max'].median():.2f}")

    # ---- Pairing B: Physical Stratum-Matched Twins (2023 val AND 2021-22 train!) ----
    tor_tr_t = set(dt.loc[dt['y_any30'] == 1, 'fused_track_id'].unique())
    b_v_tor_i, b_v_fa_i = match_physical_twins(
        dv, (dv['y_pre30'] == 1) & (dv['tor_lead_pre30_min'].between(0, 20)),
        (dv['y_any30'] == 0) & (~dv['fused_track_id'].isin(tor_tr_v)), seed=42
    )
    b_t_tor_i, b_t_fa_i = match_physical_twins(
        dt, (dt['y_pre30'] == 1) & (dt['tor_lead_pre30_min'].between(0, 20)),
        (dt['y_any30'] == 0) & (~dt['fused_track_id'].isin(tor_tr_t)), seed=42
    )
    print(f"\n=== PAIRING B: Physical Stratum-Matched Twins (dV x STP x BeamHt EQUAL!) ===")
    print(f"  2023 Val: Tor={len(b_v_tor_i)} vs FA={len(b_v_fa_i)} | "
          f"med dV {dv.loc[b_v_tor_i,'mr_w_dv'].median():.1f} vs {dv.loc[b_v_fa_i,'mr_w_dv'].median():.1f} | "
          f"med STP {dv.loc[b_v_tor_i,'h_stp_max'].median():.2f} vs {dv.loc[b_v_fa_i,'h_stp_max'].median():.2f} | "
          f"med bh {dv.loc[b_v_tor_i,'beam_ht_km'].median():.2f} vs {dv.loc[b_v_fa_i,'beam_ht_km'].median():.2f}")
    print(f"  2021-22 : Tor={len(b_t_tor_i)} vs FA={len(b_t_fa_i)} | "
          f"med dV {dt.loc[b_t_tor_i,'mr_w_dv'].median():.1f} vs {dt.loc[b_t_fa_i,'mr_w_dv'].median():.1f} | "
          f"med STP {dt.loc[b_t_tor_i,'h_stp_max'].median():.2f} vs {dt.loc[b_t_fa_i,'h_stp_max'].median():.2f} | "
          f"med bh {dt.loc[b_t_tor_i,'beam_ht_km'].median():.2f} vs {dt.loc[b_t_fa_i,'beam_ht_km'].median():.2f}")

    # Compute effects across all 3 comparisons!
    rows = []
    for c in cand_cols:
        dA, rbA, mA1, mA0 = cohens_d_rb(dv.loc[a_tor, c].to_numpy(np.float64), dv.loc[a_fa, c].to_numpy(np.float64))
        dBv, rbBv, mB1, mB0 = cohens_d_rb(dv.loc[b_v_tor_i, c].to_numpy(np.float64), dv.loc[b_v_fa_i, c].to_numpy(np.float64))
        dBt, rbBt, _, _ = cohens_d_rb(dt.loc[b_t_tor_i, c].to_numpy(np.float64), dt.loc[b_t_fa_i, c].to_numpy(np.float64))
        if np.isfinite(dBv) and np.isfinite(dBt):
            same_B = (np.sign(dBv) == np.sign(dBt))
            # Robust replicated score: minimum magnitude when signs match!
            rep_d = float(np.sign(dBv) * min(abs(dBv), abs(dBt))) if same_B else 0.0
            rows.append({
                'feature': c, 'family': fam_of(c),
                'd_A_p3matched_23': dA, 'rb_A_23': rbA, 'medA_tor': mA1, 'medA_fa': mA0,
                'd_B_phys_23': dBv, 'rb_B_23': rbBv, 'medB_tor': mB1, 'medB_fa': mB0,
                'd_B_phys_2122': dBt, 'rb_B_2122': rbBt,
                'same_sign_B': bool(same_B),
                'replicated_min_d': rep_d,
                'abs_rep_d': abs(rep_d),
                'avg_d_B': float(0.5 * (dBv + dBt)),
            })
    rdf = pd.DataFrame(rows)
    rdf.to_csv(CACHE_P4 / 'matched_twin_effects.csv', index=False)

    conc_B = float(np.corrcoef(rdf['d_B_phys_23'], rdf['d_B_phys_2122'])[0, 1])
    conc_AB = float(np.corrcoef(rdf['d_A_p3matched_23'].fillna(0), rdf['d_B_phys_2122'])[0, 1])
    print(f"\nCONCORDANCE (Physical Twins 2023 vs 2021-22): r = {conc_B:+.3f} across {len(rdf)} features!!")
    print(f"CONCORDANCE (P3-Matched 2023 vs Physical 2021-22): r = {conc_AB:+.3f}")

    top_rep = rdf.sort_values('abs_rep_d', ascending=False).head(30)
    print("\n--- TOP 30 REPLICATED PHYSICAL-TWIN SEPARATORS (SAME SIGN in BOTH 2021-22 & 2023, dV/STP/BeamHt MATCHED!) ---")
    for _, r in top_rep.iterrows():
        print(f"  [{r['family']:3s}] {r['feature']:28s}: d23={r['d_B_phys_23']:+.3f} | d2122={r['d_B_phys_2122']:+.3f} | dA(p3)={r['d_A_p3matched_23']:+.3f} | med {r['medB_tor']:.3g} vs {r['medB_fa']:.3g}")

    print("\n--- TOP 20 FLUID-DYNAMICS FEATURES (Pairing B Replicated + Pairing A) ---")
    fd_rdf = rdf[rdf['family'].str.startswith('FD')].sort_values('abs_rep_d', ascending=False)
    for _, r in fd_rdf.head(20).iterrows():
        sgn = 'OK' if r['same_sign_B'] else '--'
        print(f"  [{r['family']:3s}] {r['feature']:26s}: d23={r['d_B_phys_23']:+.3f} | d2122={r['d_B_phys_2122']:+.3f} [{sgn}] | dA(p3)={r['d_A_p3matched_23']:+.3f} | med {r['medB_tor']:.3g} vs {r['medB_fa']:.3g}")

    print("\n--- PAIRING A TOP 15 (What separates p>=0.16 TRUE Tornadoes from p>=0.16 FALSE ALARMS in 2023 Val?) ---")
    top_A = rdf.reindex(rdf['d_A_p3matched_23'].abs().sort_values(ascending=False).index).head(15)
    for _, r in top_A.iterrows():
        print(f"  [{r['family']:3s}] {r['feature']:28s}: dA={r['d_A_p3matched_23']:+.3f} (med {r['medA_tor']:.3g} vs {r['medA_fa']:.3g}) | d2122={r['d_B_phys_2122']:+.3f}")

    # ---- Time Evolution t = -25m to t = 0m on TRUE PAIRING A (BOTH HIT p3 >= 0.16!) ----
    # Tornado tracks that hit p3 >= 0.16 pre-TD anchored at t_td = 0!
    # False-alarm tracks that hit p3 >= 0.16 anchored at peak p3_prob scan!
    tor_rows = dv[a_tor].copy()
    tor_rows['t_td_s'] = tor_rows['ts_utc_s'] + tor_rows['tor_lead_pre30_min'] * 60.0
    tor_anchors = tor_rows.groupby(['fused_track_id', 'tor_id_pre30'], as_index=False)['t_td_s'].median()

    fa_tracks = dv[a_fa].groupby('fused_track_id', as_index=False)['p3_prob'].idxmax()
    fa_peak = dv.loc[fa_tracks['p3_prob'], ['fused_track_id', 'ts_utc_s']].rename(columns={'ts_utc_s': 't_pk_s'})

    tor_hist = dv.merge(tor_anchors, on='fused_track_id', how='inner')
    tor_hist['rel_min'] = (tor_hist['ts_utc_s'] - tor_hist['t_td_s']) / 60.0
    tor_hist = tor_hist[(tor_hist['rel_min'] >= -27.5) & (tor_hist['rel_min'] <= 2.5)].copy()

    fa_hist = dv.merge(fa_peak, on='fused_track_id', how='inner')
    fa_hist['rel_min'] = (fa_hist['ts_utc_s'] - fa_hist['t_pk_s']) / 60.0
    fa_hist = fa_hist[(fa_hist['rel_min'] >= -27.5) & (fa_hist['rel_min'] <= 2.5)].copy()

    # Also build 2021-22 physical-twin time evolution for rock-solid big-N comparison!
    t_tor_r = dt[(dt['y_pre30'] == 1) & (dt['tor_lead_pre30_min'].between(0, 28))].copy()
    t_tor_r['t_td_s'] = t_tor_r['ts_utc_s'] + t_tor_r['tor_lead_pre30_min'] * 60.0
    t_anch = t_tor_r.groupby(['fused_track_id', 'tor_id_pre30'], as_index=False)['t_td_s'].median()
    # Physical FA tracks (peak mr_w_dv >= 22 m/s, h_stp_max >= 1.0, never tornadic)
    t_fa_cand = dt[(dt['y_any30'] == 0) & (~dt['fused_track_id'].isin(tor_tr_t)) & (dt['mr_w_dv'] >= 22.0) & (dt['h_stp_max'] >= 1.0)]
    t_fa_pk_i = t_fa_cand.groupby('fused_track_id')['mr_w_dv'].idxmax()
    t_fa_pk = dt.loc[t_fa_pk_i, ['fused_track_id', 'ts_utc_s']].rename(columns={'ts_utc_s': 't_pk_s'})
    t_tor_h = dt.merge(t_anch, on='fused_track_id', how='inner')
    t_tor_h['rel_min'] = (t_tor_h['ts_utc_s'] - t_tor_h['t_td_s']) / 60.0
    t_tor_h = t_tor_h[(t_tor_h['rel_min'] >= -27.5) & (t_tor_h['rel_min'] <= 2.5)]
    t_fa_h = dt.merge(t_fa_pk, on='fused_track_id', how='inner')
    t_fa_h['rel_min'] = (t_fa_h['ts_utc_s'] - t_fa_h['t_pk_s']) / 60.0
    t_fa_h = t_fa_h[(t_fa_h['rel_min'] >= -27.5) & (t_fa_h['rel_min'] <= 2.5)]

    bins = [(-27.5, -22.5, -25), (-22.5, -17.5, -20), (-17.5, -12.5, -15),
            (-12.5, -7.5, -10), (-7.5, -2.5, -5), (-2.5, 2.5, 0)]
    evo_feats = [
        'mr_w_dv', 'mr_w_vrot', 'll_mid_dv_ratio', 'zdr_p95_12', 'zdr_area35',
        'kdp_p95_12', 'conv_max', 'couplet_diam_km', 'cc_min_3', 'tds_score', 'ref_area50',
        'fd_stretch_mr', 'fd_vort_density', 'fd_swirl_log', 'fd_swirl_sweet',
        'fd_stream_eff_05', 'fd_cp_evap_over_sh01', 'fd_fr_log', 'fd_topo_pv_stretch',
        'sq4s_mr_w_dv', 'sq_descent_ratio', 'rk_z150_mr_w_dv', 'sm_qlcs_lin',
        'glmn_lj_ratio_2m', 'dev_vec_bunkers',
    ]

    def build_evo(th, fh):
        out = {}
        for fc in evo_feats:
            d = {'t_centers': [b[2] for b in bins]}
            for pref, hdf in [('tor', th), ('fa', fh)]:
                md, q2, q7, mn, se, nn = [], [], [], [], [], []
                for lo, hi, _ in bins:
                    x = hdf.loc[(hdf['rel_min'] >= lo) & (hdf['rel_min'] < hi), fc].dropna().to_numpy(np.float64)
                    if len(x) >= 5:
                        md.append(float(np.median(x)))
                        q2.append(float(np.quantile(x, 0.25)))
                        q7.append(float(np.quantile(x, 0.75)))
                        mn.append(float(np.mean(x)))
                        se.append(float(np.std(x, ddof=1) / np.sqrt(len(x))))
                        nn.append(int(len(x)))
                    else:
                        for lst in (md, q2, q7, mn, se): lst.append(None)
                        nn.append(int(len(x)))
                d[f'{pref}_med'] = md; d[f'{pref}_q25'] = q2; d[f'{pref}_q75'] = q7
                d[f'{pref}_mean'] = mn; d[f'{pref}_se'] = se; d[f'{pref}_n'] = nn
            out[fc] = d
        return out

    out = {
        'pairing_A_counts': {
            'tor_rows': int(a_tor.sum()), 'tor_unique': int(dv.loc[a_tor, 'tor_id_pre30'].nunique()),
            'tor_tracks': int(dv.loc[a_tor, 'fused_track_id'].nunique()),
            'fa_rows': int(a_fa.sum()), 'fa_tracks': int(dv.loc[a_fa, 'fused_track_id'].nunique()),
        },
        'pairing_B_counts': {
            'val_tor': int(len(b_v_tor_i)), 'val_fa': int(len(b_v_fa_i)),
            'train_tor': int(len(b_t_tor_i)), 'train_fa': int(len(b_t_fa_i)),
        },
        'concordance_r_phys_23_vs_2122': conc_B,
        'concordance_r_A_vs_2122': conc_AB,
        'top_35_replicated': rdf.sort_values('abs_rep_d', ascending=False).head(35).to_dict(orient='records'),
        'top_25_fd': fd_rdf.head(25).to_dict(orient='records'),
        'top_20_p3matched_A': rdf.reindex(rdf['d_A_p3matched_23'].abs().sort_values(ascending=False).index).head(20).to_dict(orient='records'),
        'evo_2023_p3matched': build_evo(tor_hist, fa_hist),
        'evo_2122_phys': build_evo(t_tor_h, t_fa_h),
    }
    with open(CACHE_P4 / 'matched_twin_composite.json', 'w') as fout:
        json.dump(out, fout, indent=2)
    print(f"\nSaved matched_twin_composite.json & csv in {time.time()-t0:.1f}s", flush=True)


if __name__ == '__main__':
    main()
