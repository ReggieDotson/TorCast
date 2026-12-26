"""
TorCast v2 Phase 3 — Step 2 & Step 3:
  1. Drift-invariant GOES GLM lightning-jump engineering (drop raw drifting levels)
  2. Multi-radar lowest-beam fusion (3.5-min bins, motion-advected 12 km association)
  3. Unified multi-radar forward scan-to-scan tracking (cross-radar handoff!)
  4. Causal temporal intensification sequences (t-20m..t), vertical tightening,
     persistence streaks, motion steadiness, right-mover deviation
  5. Storm-mode (discrete vs QLCS linearity) & outbreak-relative spatial ranking
     within 150 km and domain-wide at live timestamp t (ZERO future leakage!)

Output: /workspace/tornado-research/torcast_v2_phase3/cache/fused_storms_p3.parquet
"""
import json, math, time, warnings
from pathlib import Path
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

CACHE_P2 = Path('/workspace/tornado-research/torcast_v2_phase2/cache')
OUT_DIR = Path('/workspace/tornado-research/torcast_v2_phase3/cache')
OUT_DIR.mkdir(parents=True, exist_ok=True)

BIN_S = 210.0          # 3.5-min fusion window
FUSE_RADIUS_KM = 12.0  # cross-radar association radius after motion advection
MAX_TRACK_GAP_S = 900.0
COMP_RADIUS_KM = 150.0 # outbreak-relative competition radius
QLCS_RADIUS_KM = 60.0  # local linearity / storm-mode radius

def latlon_to_xy_km(lat, lon, lat0, lon0):
    c_lat = 111.132
    c_lon = 111.320 * math.cos(math.radians(lat0))
    return (lon - lon0) * c_lon, (lat - lat0) * c_lat

def compute_psi_simple(a, b, n_bins=10):
    a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    if len(a) < 50 or len(b) < 50: return np.nan
    edges = np.unique(np.quantile(a, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 3:
        vals = np.unique(np.concatenate([a, b]))
        if len(vals) <= 1: return 0.0
        pa = np.array([(a == v).mean() for v in vals])
        pb = np.array([(b == v).mean() for v in vals])
    else:
        edges[0] = -np.inf; edges[-1] = np.inf
        pa, _ = np.histogram(a, bins=edges); pb, _ = np.histogram(b, bins=edges)
        pa = pa / max(pa.sum(), 1); pb = pb / max(pb.sum(), 1)
    pa = np.clip(pa, 1e-5, None); pb = np.clip(pb, 1e-5, None)
    pa /= pa.sum(); pb /= pb.sum()
    return float(np.sum((pb - pa) * np.log(pb / pa)))

def add_drift_invariant_glm(df):
    """Engineer strictly dimensionless / standardized GLM jump features (no raw levels!)."""
    eps = 0.5
    c2 = np.nan_to_num(df['glm_cnt2_18'].to_numpy(dtype=np.float32), nan=0.0)
    c6 = np.nan_to_num(df['glm_cnt6_18'].to_numpy(dtype=np.float32), nan=0.0)
    c14 = np.nan_to_num(df['glm_cnt14_18'].to_numpy(dtype=np.float32), nan=0.0)
    c6_10 = np.nan_to_num(df['glm_cnt6_10'].to_numpy(dtype=np.float32), nan=0.0)
    r2_prev = np.nan_to_num(df['glm_rate2_prev'].to_numpy(dtype=np.float32), nan=0.0)
    d2 = np.nan_to_num(df['glm_dfrdt_2m'].to_numpy(dtype=np.float32), nan=0.0)
    s2 = np.nan_to_num(df['glm_sigma_2m'].to_numpy(dtype=np.float32), nan=0.5)
    d6 = np.nan_to_num(df['glm_dfrdt_6m'].to_numpy(dtype=np.float32), nan=0.0)
    acc = np.nan_to_num(df['glm_accel_2m'].to_numpy(dtype=np.float32), nan=0.0)
    lj2 = np.nan_to_num(df['glm_lj_2sig'].to_numpy(dtype=np.float32), nan=0.0)
    lj3 = np.nan_to_num(df['glm_lj_3sig'].to_numpy(dtype=np.float32), nan=0.0)

    df['glmn_lj_2sig'] = lj2
    df['glmn_lj_3sig'] = lj3
    df['glmn_lj_any'] = ((lj2 > 0) | (lj3 > 0)).astype(np.float32)
    df['glmn_lj_ratio_2m'] = np.nan_to_num(df['glm_lj_ratio_2m'].to_numpy(dtype=np.float32), nan=0.0)
    df['glmn_lj_ratio_6m'] = np.nan_to_num(df['glm_lj_ratio_6m'].to_numpy(dtype=np.float32), nan=0.0)
    # Schultz standardized z-score (subtract baseline, divide by sqrt/std)
    df['glmn_z_2m'] = np.clip(d2 / (np.maximum(s2, 0.25) + eps), -10.0, 20.0).astype(np.float32)
    df['glmn_z_6m'] = np.clip(d6 / (np.sqrt(np.maximum(r2_prev, 0.25)) + eps), -10.0, 20.0).astype(np.float32)
    # Dimensionless ratio of current 2-min rate vs preceding 12-min rate
    prev12_rate = np.maximum(c14 - c2, 0.0) / 6.0
    df['glmn_rate_ratio_2_12'] = np.clip((c2 + eps) / (prev12_rate + eps), 0.0, 20.0).astype(np.float32)
    # Dimensionless 6-min surge vs 14-min storm average
    df['glmn_rate_ratio_6_14'] = np.clip((c6 / 3.0 + eps) / (c14 / 7.0 + eps), 0.0, 10.0).astype(np.float32)
    # Log-ratio centered at 0 (symmetric surge vs decay)
    df['glmn_log_surge_2_12'] = np.log(df['glmn_rate_ratio_2_12']).astype(np.float32)
    # Spatial concentration: fraction of 18 km flashes inside tight 10 km storm core (dimensionless!)
    df['glmn_core_conc'] = np.where(c6 > 0, np.clip(c6_10 / np.maximum(c6, 1.0), 0.0, 1.0), 0.0).astype(np.float32)
    # Normalized acceleration
    df['glmn_accel_norm'] = np.clip(acc / (np.maximum(s2, 0.25) + eps), -15.0, 15.0).astype(np.float32)
    # Active-lightning indicator invariant to sensitivity (did storm have >=1 flash in 14m?)
    df['glmn_has_ltg'] = (c14 > 0).astype(np.float32)
    return df

def fuse_day_detections(ddf, radars_ll):
    """
    Fuse overlapping detections across active WSR-88Ds in 3.5-min bins using
    motion-advected 12 km association and lowest-beam primary selection.
    """
    # Keep only necessary arrays for speed
    t_arr = ddf['ts_utc_s'].to_numpy(dtype=np.float64)
    bin_ids = np.floor(t_arr / BIN_S).astype(np.int64)
    uniq_bins = np.unique(bin_ids)
    # Compute reference center for day
    lat0 = float(ddf['lat'].median())
    lon0 = float(ddf['lon'].median())
    c_lat = 111.132
    c_lon = 111.320 * math.cos(math.radians(lat0))

    lats = ddf['lat'].to_numpy(dtype=np.float64)
    lons = ddf['lon'].to_numpy(dtype=np.float64)
    us = np.nan_to_num(ddf['u_live_ms'].to_numpy(dtype=np.float64), nan=0.0)
    vs = np.nan_to_num(ddf['v_live_ms'].to_numpy(dtype=np.float64), nan=0.0)
    bhts = np.nan_to_num(ddf['beam_ht_km'].to_numpy(dtype=np.float64), nan=3.0)
    shs = np.nan_to_num(ddf['az_sh_max'].to_numpy(dtype=np.float64), nan=0.0)
    dvs = np.nan_to_num(ddf['dv_g2g'].to_numpy(dtype=np.float64), nan=0.0)
    vrots = np.nan_to_num(ddf['v_rot_cyc'].to_numpy(dtype=np.float64), nan=0.0)
    mdvs = np.nan_to_num(ddf['mid_dv_max'].to_numpy(dtype=np.float64), nan=0.0)
    kdps = np.nan_to_num(ddf['kdp_p95_12'].to_numpy(dtype=np.float64), nan=0.0)
    zdrs = np.nan_to_num(ddf['zdr_p95_12'].to_numpy(dtype=np.float64), nan=0.0)
    ccs = np.nan_to_num(ddf['cc_min_3'].to_numpy(dtype=np.float64), nan=1.0)
    tdss = np.nan_to_num(ddf['tds_score'].to_numpy(dtype=np.float64), nan=0.0)
    refs = np.nan_to_num(ddf['ref_max_4'].to_numpy(dtype=np.float64), nan=0.0)
    rads = ddf['radar'].to_numpy()
    indoms = ddf['in_domain'].to_numpy(dtype=bool)
    az_degs = np.nan_to_num(ddf['az_deg'].to_numpy(dtype=np.float64), nan=0.0)
    # Viewing angle from radar TO storm (for dual-Doppler angle spread!)
    rlat = np.array([radars_ll[r][0] for r in rads], dtype=np.float64)
    rlon = np.array([radars_ll[r][1] for r in rads], dtype=np.float64)
    view_ang = np.arctan2((lats - rlat) * c_lat, (lons - rlon) * c_lon)  # radians

    # Sort indices by bin_id
    order = np.argsort(bin_ids, kind='mergesort')
    bin_sorted = bin_ids[order]
    splits = np.searchsorted(bin_sorted, uniq_bins)
    ends = np.append(splits[1:], len(order))

    primary_rows = []
    mr_feats = []

    for bi, (bid, s, e) in enumerate(zip(uniq_bins, splits, ends)):
        idxs = order[s:e]
        m = len(idxs)
        if m == 0:
            continue
        t_mid = (bid + 0.5) * BIN_S
        dt = np.clip(t_mid - t_arr[idxs], -BIN_S, BIN_S)
        # Advect to bin midpoint (m/s * s / 1000 = km)
        x = (lons[idxs] - lon0) * c_lon + us[idxs] * dt / 1000.0
        y = (lats[idxs] - lat0) * c_lat + vs[idxs] * dt / 1000.0

        # Order candidates: lowest beam height first, tie-break highest shear
        # (So cluster anchor is always the lowest-beam view!)
        local_ord = np.lexsort((-shs[idxs], bhts[idxs]))

        # Union-Find ONLY merging detections from DIFFERENT radars (or same radar <= 6 km duplicate cuts)
        # Actually greedy cluster assignment to best (lowest-beam) cluster representative guarantees
        # NO chaining across a squall line!! (CRITICAL scientific detail: single-linkage chaining
        # would accidentally merge 5 distinct QLCS mesovortices along a line!)
        xy = np.column_stack([x, y])
        if m == 1:
            clusters = [[0]]
        else:
            # Query all neighbors within FUSE_RADIUS_KM
            tree = cKDTree(xy)
            nbrs = tree.query_ball_tree(tree, r=FUSE_RADIUS_KM)
            assigned = np.zeros(m, dtype=bool)
            clusters = []
            for li in local_ord:
                if assigned[li]:
                    continue
                assigned[li] = True
                cl = [li]
                rad_seen = {rads[idxs[li]]}
                # Only absorb closest detection from each OTHER radar (or same radar if < 5 km)
                cand_list = nbrs[li]
                if len(cand_list) > 1:
                    # sort candidates by distance to anchor li
                    dists = np.hypot(x[cand_list] - x[li], y[cand_list] - y[li])
                    for cj_pos in np.argsort(dists):
                        cj = cand_list[cj_pos]
                        if assigned[cj]:
                            continue
                        rj = rads[idxs[cj]]
                        dj = dists[cj_pos]
                        if rj not in rad_seen:
                            # Cross-radar match of same physical storm!
                            assigned[cj] = True
                            cl.append(cj)
                            rad_seen.add(rj)
                        elif dj <= 6.0:
                            # Same-radar duplicate cut inside the 3.5-min bin!
                            assigned[cj] = True
                            cl.append(cj)
                clusters.append(cl)

        # Build fused record for each cluster
        for cl in clusters:
            g_idxs = idxs[cl]
            # Primary = lowest-beam detection in cluster (first element due to local_ord!)
            pi = g_idxs[0]
            # Only keep in-domain fused storms (keep all radars during clustering!)
            if not indoms[pi]:
                continue
            r_set = set(rads[g_idxs])
            n_rad = len(r_set)
            n_det = len(g_idxs)
            dv_c = dvs[g_idxs]
            vr_c = vrots[g_idxs]
            mdv_c = mdvs[g_idxs]
            bh_c = bhts[g_idxs]
            sh_c = shs[g_idxs]
            w_c = 1.0 / np.power(np.maximum(bh_c, 0.1) + 0.3, 1.5)
            w_c /= w_c.sum()

            # Dual-Doppler viewing-angle spread (0 for single radar; max |sin(dtheta)| for multi-radar)
            az_div = 0.0
            cross_dv_agree = np.nan
            dv_spread = 0.0
            if n_rad >= 2:
                # Take lowest-beam detection per distinct radar
                per_rad = {}
                for gi in g_idxs:
                    rk = rads[gi]
                    if rk not in per_rad or bhts[gi] < bhts[per_rad[rk]]:
                        per_rad[rk] = gi
                pr_ids = list(per_rad.values())
                va_pr = view_ang[pr_ids]
                for a_i in range(len(va_pr)):
                    for a_j in range(a_i + 1, len(va_pr)):
                        s_ang = abs(math.sin(va_pr[a_i] - va_pr[a_j]))
                        if s_ang > az_div:
                            az_div = s_ang
                dv_pr = dvs[pr_ids]
                dv_hi, dv_lo = float(dv_pr.max()), float(dv_pr.min())
                dv_spread = dv_hi - dv_lo
                cross_dv_agree = 1.0 - dv_spread / max(dv_hi, 5.0)
                n_rad_strong18 = int((dv_pr >= 18.0).sum())
                n_rad_strong24 = int((dv_pr >= 24.0).sum())
                frac_rad_strong18 = n_rad_strong18 / n_rad
                vrot_min_multi = float(vrots[pr_ids].min())
                dv_min_multi = dv_lo
                mid_dv_min_multi = float(mdvs[pr_ids].min())
            else:
                n_rad_strong18 = int(dvs[pi] >= 18.0)
                n_rad_strong24 = int(dvs[pi] >= 24.0)
                frac_rad_strong18 = float(n_rad_strong18)
                vrot_min_multi = float(vrots[pi])
                dv_min_multi = float(dvs[pi])
                mid_dv_min_multi = float(mdvs[pi])

            primary_rows.append(pi)
            mr_feats.append((
                bid,
                n_rad,
                n_det,
                float(bh_c.min()),
                float(bh_c.mean()),
                float(vr_c.max()),
                float(vr_c.mean()),
                float(np.dot(w_c, vr_c)),
                vrot_min_multi,
                float(dv_c.max()),
                float(np.dot(w_c, dv_c)),
                dv_min_multi,
                float(dv_spread),
                float(cross_dv_agree) if np.isfinite(cross_dv_agree) else -1.0,
                float(az_div),
                int(n_rad >= 2),
                int(n_rad_strong18),
                int(n_rad_strong24),
                float(frac_rad_strong18),
                float(mdv_c.max()),
                float(np.dot(w_c, mdv_c)),
                mid_dv_min_multi,
                float(sh_c.max()),
                float(np.dot(w_c, sh_c)),
                float(kdps[g_idxs].max()),
                float(zdrs[g_idxs].max()),
                float(ccs[g_idxs].min()),
                float(tdss[g_idxs].max()),
                float(refs[g_idxs].max()),
                float(1.0 if (n_rad >= 2 and az_div >= 0.45 and dv_min_multi >= 16.0) else 0.0),
            ))

    mr_cols = [
        'bin_id', 'mr_n_radars', 'mr_n_det', 'mr_min_beam_h_km', 'mr_mean_beam_h_km',
        'mr_max_vrot', 'mr_mean_vrot', 'mr_w_vrot', 'mr_min_vrot',
        'mr_max_dv', 'mr_w_dv', 'mr_min_dv', 'mr_dv_spread', 'mr_cross_dv_agree',
        'mr_az_div', 'mr_multi_flag', 'mr_n_rad_strong18', 'mr_n_rad_strong24',
        'mr_frac_rad_strong18', 'mr_max_mid_dv', 'mr_w_mid_dv', 'mr_min_mid_dv',
        'mr_max_sh', 'mr_w_sh', 'mr_max_kdp', 'mr_max_zdr', 'mr_min_cc',
        'mr_max_tds', 'mr_max_ref', 'mr_dualdop_strong',
    ]
    out_df = ddf.iloc[primary_rows].copy().reset_index(drop=True)
    mr_df = pd.DataFrame(mr_feats, columns=mr_cols)
    for c in mr_cols:
        out_df[c] = mr_df[c].to_numpy(dtype=np.float32 if c != 'bin_id' else np.int64)
    return out_df

def track_and_sequence_day(df_day, next_tid_start):
    """
    Unified multi-radar forward scan-to-scan tracking across fused 3.5-min bins,
    plus causal temporal sequence features (t-20m..t), vertical tightening,
    persistence streaks, motion consistency, and right-mover deviation!
    STRICTLY causal (uses only past scans <= t).
    """
    df_day = df_day.sort_values(['bin_id', 'mr_max_sh', 'dv_g2g'], ascending=[True, False, False]).reset_index(drop=True)
    n = len(df_day)
    lat0 = float(df_day['lat'].median())
    lon0 = float(df_day['lon'].median())
    c_lat = 111.132
    c_lon = 111.320 * math.cos(math.radians(lat0))

    lats = df_day['lat'].to_numpy(dtype=np.float64)
    lons = df_day['lon'].to_numpy(dtype=np.float64)
    ts_a = df_day['ts_utc_s'].to_numpy(dtype=np.float64)
    bins = df_day['bin_id'].to_numpy(dtype=np.int64)
    u_init = np.nan_to_num(df_day['u_live_ms'].to_numpy(dtype=np.float64), nan=10.0)
    v_init = np.nan_to_num(df_day['v_live_ms'].to_numpy(dtype=np.float64), nan=5.0)
    xs = (lons - lon0) * c_lon
    ys = (lats - lat0) * c_lat

    f_tid = np.full(n, -1, dtype=np.int32)
    f_age = np.zeros(n, dtype=np.float32)
    f_nsc = np.ones(n, dtype=np.int32)
    f_u = np.zeros(n, dtype=np.float32)
    f_v = np.zeros(n, dtype=np.float32)
    f_spd_std = np.zeros(n, dtype=np.float32)
    f_dir_std = np.zeros(n, dtype=np.float32)

    active = {}  # tid -> list of (ts, x, y, u, v, row_i)
    next_tid = next_tid_start
    uniq_bins = np.unique(bins)
    b_splits = np.searchsorted(bins, uniq_bins)
    b_ends = np.append(b_splits[1:], n)

    for bid, s, e in zip(uniq_bins, b_splits, b_ends):
        t_cur = float(ts_a[s:e].mean())
        # Prune stale tracks > 15 min
        stale = [tid for tid, h in active.items() if (t_cur - h[-1][0]) > MAX_TRACK_GAP_S]
        for tid in stale:
            del active[tid]

        if not active:
            for i in range(s, e):
                tid = next_tid; next_tid += 1
                f_tid[i] = tid
                f_u[i] = u_init[i]; f_v[i] = v_init[i]
                active[tid] = [(ts_a[i], xs[i], ys[i], u_init[i], v_init[i], i)]
            continue

        a_tids = list(active.keys())
        pred_x = np.empty(len(a_tids), dtype=np.float64)
        pred_y = np.empty(len(a_tids), dtype=np.float64)
        last_t = np.empty(len(a_tids), dtype=np.float64)
        for j, tid in enumerate(a_tids):
            lt, lx, ly, lu, lv, _ = active[tid][-1]
            dt = max(0.0, t_cur - lt)
            pred_x[j] = lx + lu * dt / 1000.0
            pred_y[j] = ly + lv * dt / 1000.0
            last_t[j] = lt

        # Query nearest predicted active track for each new detection
        tr_tree = cKDTree(np.column_stack([pred_x, pred_y]))
        det_xy = np.column_stack([xs[s:e], ys[s:e]])
        dists, j_idxs = tr_tree.query(det_xy, k=min(3, len(a_tids)))
        if dists.ndim == 1:
            dists = dists[:, None]; j_idxs = j_idxs[:, None]

        # Greedy closest-pair assignment (1-to-1)
        pairs = []
        for li in range(e - s):
            for k in range(dists.shape[1]):
                d = float(dists[li, k])
                j = int(j_idxs[li, k])
                dt = max(0.0, ts_a[s + li] - last_t[j])
                gate = min(28.0, 9.0 + 0.022 * dt)
                if d <= gate:
                    pairs.append((d, li, j))
        pairs.sort(key=lambda z: z[0])
        used_det = set()
        used_tr = set()
        for d, li, j in pairs:
            if li in used_det or j in used_tr:
                continue
            used_det.add(li); used_tr.add(j)
            i = s + li
            tid = a_tids[j]
            hist = active[tid]
            lt, lx, ly, lu, lv, _ = hist[-1]
            dt = ts_a[i] - lt
            if dt >= 120.0:
                u_obs = (xs[i] - lx) * 1000.0 / dt
                v_obs = (ys[i] - ly) * 1000.0 / dt
                spd_obs = math.hypot(u_obs, v_obs)
                if 0.0 <= spd_obs <= 45.0:
                    alpha = 0.45 if len(hist) >= 3 else 0.65
                    nu = alpha * u_obs + (1.0 - alpha) * lu
                    nv = alpha * v_obs + (1.0 - alpha) * lv
                else:
                    nu, nv = lu, lv
            else:
                nu, nv = lu, lv
            hist.append((ts_a[i], xs[i], ys[i], nu, nv, i))
            if len(hist) > 10:
                hist.pop(0)
            f_tid[i] = tid
            f_u[i] = nu; f_v[i] = nv
            f_age[i] = (ts_a[i] - ts_a[hist[0][5]]) / 60.0 if len(hist) == 1 else f_age[hist[-2][5]] + dt / 60.0
            f_nsc[i] = f_nsc[hist[-2][5]] + 1
            if len(hist) >= 3:
                spds = [math.hypot(h[3], h[4]) for h in hist[-6:]]
                angs = np.unwrap([math.atan2(h[4], h[3]) for h in hist[-6:]])
                f_spd_std[i] = float(np.std(spds))
                f_dir_std[i] = float(np.degrees(np.std(angs)))

        # Spawn new tracks for unmatched detections
        for li in range(e - s):
            if li in used_det:
                continue
            i = s + li
            tid = next_tid; next_tid += 1
            f_tid[i] = tid
            f_u[i] = u_init[i]; f_v[i] = v_init[i]
            active[tid] = [(ts_a[i], xs[i], ys[i], u_init[i], v_init[i], i)]

    df_day['fused_track_id'] = f_tid
    df_day['fused_age_min'] = f_age
    df_day['fused_n_scans'] = f_nsc.astype(np.float32)
    df_day['fused_u_ms'] = f_u
    df_day['fused_v_ms'] = f_v
    df_day['fused_spd_ms'] = np.hypot(f_u, f_v).astype(np.float32)
    df_day['fused_spd_std'] = f_spd_std
    df_day['fused_dir_std'] = f_dir_std

    # Bunkers right-mover deviation (relative to HRRR s5_ustm/s5_vstm; zero lat/lon!)
    bu = np.nan_to_num(df_day['s5_ustm'].to_numpy(dtype=np.float32), nan=0.0)
    bv = np.nan_to_num(df_day['s5_vstm'].to_numpy(dtype=np.float32), nan=0.0)
    b_spd = np.hypot(bu, bv)
    df_day['dev_spd_bunkers'] = (df_day['fused_spd_ms'].to_numpy() - b_spd).astype(np.float32)
    df_day['dev_vec_bunkers'] = np.hypot(f_u - bu, f_v - bv).astype(np.float32)
    # Signed angle right of Bunkers vector (positive = moving RIGHT of mean/Bunkers)
    cross_b = bu * f_v - bv * f_u
    dot_b = bu * f_u + bv * f_v
    df_day['dev_right_ang_deg'] = np.where((b_spd > 2.0) & (df_day['fused_spd_ms'].to_numpy() > 2.0),
                                           -np.degrees(np.arctan2(cross_b, dot_b)), 0.0).astype(np.float32)

    # Vertical tightening ratio (low-level dv relative to mid-level dv!)
    dv = np.nan_to_num(df_day['dv_g2g'].to_numpy(dtype=np.float32), nan=0.0)
    mdv = np.nan_to_num(df_day['mid_dv_max'].to_numpy(dtype=np.float32), nan=0.0)
    df_day['ll_mid_dv_ratio'] = np.clip(dv / (mdv + 5.0), 0.0, 5.0).astype(np.float32)
    df_day['ll_mid_dv_diff'] = (dv - 0.5 * mdv).astype(np.float32)
    # Multi-radar fused vertical tightening
    df_day['mr_ll_mid_dv_ratio'] = np.clip(df_day['mr_w_dv'].to_numpy() / (df_day['mr_max_mid_dv'].to_numpy() + 5.0), 0.0, 5.0).astype(np.float32)

    # Causal temporal sequences over each fused_track_id!
    # Sort by (fused_track_id, ts_utc_s)
    df_day = df_day.sort_values(['fused_track_id', 'ts_utc_s']).reset_index(drop=True)
    seq_cols = [
        'dv_g2g', 'v_rot_cyc', 'az_sh_max', 'mid_dv_max', 'll_mid_dv_ratio',
        'ref_max_4', 'ref_area50', 'zdr_p95_12', 'zdr_area35', 'kdp_p95_12',
        'kdp_max_12', 'tds_score', 'cc_min_3', 'mr_w_dv', 'mr_max_mid_dv',
        'mr_w_vrot', 'glmn_lj_ratio_2m', 'glmn_log_surge_2_12',
    ]
    mat = df_day[seq_cols].to_numpy(dtype=np.float32)
    t_s = df_day['ts_utc_s'].to_numpy(dtype=np.float64)
    tid_a = df_day['fused_track_id'].to_numpy(dtype=np.int32)
    n_seq = len(seq_cols)

    # Preallocate sequence output arrays
    w2_mean = np.copy(mat)
    w4_max = np.copy(mat)
    w4_mean = np.copy(mat)
    w6_max = np.copy(mat)
    w6_mean = np.copy(mat)
    w4_slope = np.zeros((n, n_seq), dtype=np.float32)
    w6_slope = np.zeros((n, n_seq), dtype=np.float32)
    # Accelerations & lag-descent for key subset
    accel_idx = [seq_cols.index(c) for c in ['dv_g2g', 'v_rot_cyc', 'mid_dv_max', 'll_mid_dv_ratio', 'zdr_p95_12', 'kdp_p95_12', 'tds_score', 'mr_w_dv']]
    w_accel = np.zeros((n, len(accel_idx)), dtype=np.float32)
    # Descent proxy: current low-level dv / mid_dv from ~10 min ago (lags 2..4)
    descent_ratio = np.zeros(n, dtype=np.float32)
    descent_diff = np.zeros(n, dtype=np.float32)

    # Persistence streaks (causal consecutive scans meeting threshold!)
    dv_a = np.nan_to_num(df_day['mr_w_dv'].to_numpy(dtype=np.float32), nan=0.0)
    mdv_a = np.nan_to_num(df_day['mr_max_mid_dv'].to_numpy(dtype=np.float32), nan=0.0)
    sh_a = np.nan_to_num(df_day['mr_w_sh'].to_numpy(dtype=np.float32), nan=0.0)
    zdr_ar = np.nan_to_num(df_day['zdr_area35'].to_numpy(dtype=np.float32), nan=0.0)
    kdp_ar = np.nan_to_num(df_day['kdp_area2'].to_numpy(dtype=np.float32), nan=0.0)
    tds_a = np.nan_to_num(df_day['mr_max_tds'].to_numpy(dtype=np.float32), nan=0.0)
    nrad_a = df_day['mr_n_radars'].to_numpy(dtype=np.float32)
    glj_a = df_day['glmn_lj_any'].to_numpy(dtype=np.float32)
    cc_i = seq_cols.index('cc_min_3')
    dv_i = seq_cols.index('mr_w_dv')
    mdv_i = seq_cols.index('mr_max_mid_dv')

    str_dv18 = np.zeros(n, dtype=np.float32)
    str_dv24 = np.zeros(n, dtype=np.float32)
    str_mdv35 = np.zeros(n, dtype=np.float32)
    str_mdv45 = np.zeros(n, dtype=np.float32)
    str_sh6 = np.zeros(n, dtype=np.float32)
    str_sh10 = np.zeros(n, dtype=np.float32)
    str_zdr = np.zeros(n, dtype=np.float32)
    str_kdp = np.zeros(n, dtype=np.float32)
    str_tds = np.zeros(n, dtype=np.float32)
    str_2rad = np.zeros(n, dtype=np.float32)
    cnt_glj_6 = np.zeros(n, dtype=np.float32)
    cnt_dv18_6 = np.zeros(n, dtype=np.float32)
    cnt_mdv40_6 = np.zeros(n, dtype=np.float32)

    # Walk each track slice
    chg = np.where(tid_a[1:] != tid_a[:-1])[0] + 1
    starts = np.concatenate(([0], chg))
    stops = np.concatenate((chg, [n]))

    for s, e in zip(starts, stops):
        L = e - s
        if L == 1:
            # streaks for single-scan track
            str_dv18[s] = float(dv_a[s] >= 18.0)
            str_dv24[s] = float(dv_a[s] >= 24.0)
            str_mdv35[s] = float(mdv_a[s] >= 35.0)
            str_mdv45[s] = float(mdv_a[s] >= 45.0)
            str_sh6[s] = float(sh_a[s] >= 6.0)
            str_sh10[s] = float(sh_a[s] >= 10.0)
            str_zdr[s] = float(zdr_ar[s] >= 1.0)
            str_kdp[s] = float(kdp_ar[s] >= 1.0)
            str_tds[s] = float(tds_a[s] >= 0.3)
            str_2rad[s] = float(nrad_a[s] >= 2.0)
            cnt_glj_6[s] = glj_a[s]
            cnt_dv18_6[s] = float(dv_a[s] >= 18.0)
            cnt_mdv40_6[s] = float(mdv_a[s] >= 40.0)
            continue

        # Replace NaN carefully for rolling ops
        sub_m = np.nan_to_num(mat[s:e], nan=0.0)
        # For cc_min_3 treat NaN as 1.0
        sub_cc_raw = mat[s:e, cc_i]
        sub_m[:, cc_i] = np.where(np.isfinite(sub_cc_raw), sub_cc_raw, 1.0)
        sub_t = (t_s[s:e] - t_s[s]) / 60.0  # minutes from track start

        for k in range(L):
            i = s + k
            # rolling windows (strictly causal: [..., k+1])
            k2 = max(0, k - 1)
            k4 = max(0, k - 3)
            k6 = max(0, k - 5)

            w2_mean[i] = sub_m[k2:k+1].mean(axis=0)
            w4_max[i] = sub_m[k4:k+1].max(axis=0)
            w4_max[i, cc_i] = sub_m[k4:k+1, cc_i].min()
            w4_mean[i] = sub_m[k4:k+1].mean(axis=0)
            w6_max[i] = sub_m[k6:k+1].max(axis=0)
            w6_max[i, cc_i] = sub_m[k6:k+1, cc_i].min()
            w6_mean[i] = sub_m[k6:k+1].mean(axis=0)

            # Linear slope (per minute) over last 4 and 6 scans
            if k >= 1:
                dt4 = sub_t[k4:k+1]
                dt4c = dt4 - dt4.mean()
                denom4 = float(np.dot(dt4c, dt4c))
                if denom4 > 0.25:
                    ym4 = sub_m[k4:k+1] - sub_m[k4:k+1].mean(axis=0, keepdims=True)
                    w4_slope[i] = (dt4c @ ym4) / denom4
            if k >= 2:
                dt6 = sub_t[k6:k+1]
                dt6c = dt6 - dt6.mean()
                denom6 = float(np.dot(dt6c, dt6c))
                if denom6 > 0.5:
                    ym6 = sub_m[k6:k+1] - sub_m[k6:k+1].mean(axis=0, keepdims=True)
                    w6_slope[i] = (dt6c @ ym6) / denom6

            # Acceleration: recent slope (k-2..k) minus earlier slope (k-4..k-2)
            if k >= 3:
                dt_r = max(sub_t[k] - sub_t[k - 1], 1.0)
                dt_p = max(sub_t[k - 1] - sub_t[k - 3], 2.0)
                s_rec = (sub_m[k, accel_idx] - sub_m[k - 1, accel_idx]) / dt_r
                s_prv = (sub_m[k - 1, accel_idx] - sub_m[k - 3, accel_idx]) / dt_p
                w_accel[i] = s_rec - s_prv

            # Mesocyclone descent proxy: current low-level vs mid-level peak 2-4 scans ago!
            if k >= 2:
                lag_slice = sub_m[max(0, k - 4):max(1, k - 1), mdv_i]
                prev_mdv = float(lag_slice.max())
                descent_ratio[i] = min(5.0, float(sub_m[k, dv_i]) / (prev_mdv + 5.0))
                descent_diff[i] = float(sub_m[k, dv_i]) - 0.5 * prev_mdv
            else:
                descent_ratio[i] = min(5.0, float(sub_m[k, dv_i]) / (float(sub_m[k, mdv_i]) + 5.0))
                descent_diff[i] = float(sub_m[k, dv_i]) - 0.5 * float(sub_m[k, mdv_i])

            # Causal persistence streaks
            prev_i = i - 1 if k > 0 else -1
            str_dv18[i] = (str_dv18[prev_i] + 1 if prev_i >= 0 else 1) if dv_a[i] >= 18.0 else 0
            str_dv24[i] = (str_dv24[prev_i] + 1 if prev_i >= 0 else 1) if dv_a[i] >= 24.0 else 0
            str_mdv35[i] = (str_mdv35[prev_i] + 1 if prev_i >= 0 else 1) if mdv_a[i] >= 35.0 else 0
            str_mdv45[i] = (str_mdv45[prev_i] + 1 if prev_i >= 0 else 1) if mdv_a[i] >= 45.0 else 0
            str_sh6[i] = (str_sh6[prev_i] + 1 if prev_i >= 0 else 1) if sh_a[i] >= 6.0 else 0
            str_sh10[i] = (str_sh10[prev_i] + 1 if prev_i >= 0 else 1) if sh_a[i] >= 10.0 else 0
            str_zdr[i] = (str_zdr[prev_i] + 1 if prev_i >= 0 else 1) if zdr_ar[i] >= 1.0 else 0
            str_kdp[i] = (str_kdp[prev_i] + 1 if prev_i >= 0 else 1) if kdp_ar[i] >= 1.0 else 0
            str_tds[i] = (str_tds[prev_i] + 1 if prev_i >= 0 else 1) if tds_a[i] >= 0.3 else 0
            str_2rad[i] = (str_2rad[prev_i] + 1 if prev_i >= 0 else 1) if nrad_a[i] >= 2.0 else 0
            cnt_glj_6[i] = glj_a[s + k6:i + 1].sum()
            cnt_dv18_6[i] = (dv_a[s + k6:i + 1] >= 18.0).sum()
            cnt_mdv40_6[i] = (mdv_a[s + k6:i + 1] >= 40.0).sum()

    # Attach sequence features cleanly (bulk dict concat to avoid pandas fragmentation!)
    new_cols = {}
    for j, col in enumerate(seq_cols):
        new_cols[f'sq2m_{col}'] = w2_mean[:, j]
        new_cols[f'sq4x_{col}'] = w4_max[:, j]
        new_cols[f'sq4m_{col}'] = w4_mean[:, j]
        new_cols[f'sq6x_{col}'] = w6_max[:, j]
        new_cols[f'sq6m_{col}'] = w6_mean[:, j]
        new_cols[f'sq4s_{col}'] = w4_slope[:, j]
        new_cols[f'sq6s_{col}'] = w6_slope[:, j]
    for jj, col_i in enumerate(accel_idx):
        new_cols[f'sqac_{seq_cols[col_i]}'] = w_accel[:, jj]
    new_cols['sq_descent_ratio'] = descent_ratio
    new_cols['sq_descent_diff'] = descent_diff
    new_cols['st_dv18'] = str_dv18
    new_cols['st_dv24'] = str_dv24
    new_cols['st_mdv35'] = str_mdv35
    new_cols['st_mdv45'] = str_mdv45
    new_cols['st_sh6'] = str_sh6
    new_cols['st_sh10'] = str_sh10
    new_cols['st_zdr'] = str_zdr
    new_cols['st_kdp'] = str_kdp
    new_cols['st_tds'] = str_tds
    new_cols['st_2rad'] = str_2rad
    new_cols['cnt6_glj'] = cnt_glj_6
    new_cols['cnt6_dv18'] = cnt_dv18_6
    new_cols['cnt6_mdv40'] = cnt_mdv40_6

    df_day = pd.concat([df_day, pd.DataFrame(new_cols, index=df_day.index)], axis=1)
    return df_day, next_tid

def add_outbreak_competition_day(df_day):
    """
    Strictly live (same 3.5-min bin_id) storm-mode & outbreak-relative ranking features.
    Zero future leakage! Zero lat/lon output!
    """
    n = len(df_day)
    bins = df_day['bin_id'].to_numpy(dtype=np.int64)
    lats = df_day['lat'].to_numpy(dtype=np.float64)
    lons = df_day['lon'].to_numpy(dtype=np.float64)
    lat0 = float(np.median(lats))
    lon0 = float(np.median(lons))
    c_lat = 111.132
    c_lon = 111.320 * math.cos(math.radians(lat0))
    xs = (lons - lon0) * c_lon
    ys = (lats - lat0) * c_lat

    rank_cols = ['mr_w_dv', 'mr_w_vrot', 'mr_max_mid_dv', 'mr_w_sh', 'ref_area50', 'mr_max_zdr', 'mr_max_kdp', 'mr_max_tds', 'll_mid_dv_ratio']
    rmat = np.nan_to_num(df_day[rank_cols].to_numpy(dtype=np.float32), nan=0.0)
    nr = len(rank_cols)
    dv_a = rmat[:, 0]

    # Storm-mode / density
    n25 = np.zeros(n, dtype=np.float32)
    n50 = np.zeros(n, dtype=np.float32)
    n100 = np.zeros(n, dtype=np.float32)
    n_str50 = np.zeros(n, dtype=np.float32)
    n_str150 = np.zeros(n, dtype=np.float32)
    nearest = np.full(n, 200.0, dtype=np.float32)
    qlcs_lin = np.zeros(n, dtype=np.float32)
    qlcs_n = np.zeros(n, dtype=np.float32)
    bin_tot = np.zeros(n, dtype=np.float32)

    # Outbreak-relative features (within 150 km and domain-wide!)
    rel_pct150 = np.full((n, nr), 0.5, dtype=np.float32)
    rel_z150 = np.zeros((n, nr), dtype=np.float32)
    rel_rmax150 = np.ones((n, nr), dtype=np.float32)
    rel_top1 = np.zeros((n, nr), dtype=np.float32)
    rel_top3 = np.zeros((n, nr), dtype=np.float32)
    dom_pct = np.full((n, nr), 0.5, dtype=np.float32)
    dom_rmax = np.ones((n, nr), dtype=np.float32)

    order = np.argsort(bins, kind='mergesort')
    bs = bins[order]
    ub = np.unique(bs)
    sp = np.searchsorted(bs, ub)
    en = np.append(sp[1:], n)

    for s, e in zip(sp, en):
        idxs = order[s:e]
        m = len(idxs)
        bin_tot[idxs] = float(m)
        if m == 1:
            rel_pct150[idxs] = 1.0
            rel_top1[idxs] = 1.0
            rel_top3[idxs] = 1.0
            dom_pct[idxs] = 1.0
            continue

        xy = np.column_stack([xs[idxs], ys[idxs]])
        rv = rmat[idxs]
        dv_l = dv_a[idxs]

        # Domain-wide ranking & ratio-to-max
        for j in range(nr):
            col = rv[:, j]
            cmax = float(col.max())
            # fast percentile rank (average-ish)
            ord_j = np.argsort(col)
            rk = np.empty(m, dtype=np.float32)
            rk[ord_j] = np.arange(m, dtype=np.float32) / max(m - 1, 1)
            dom_pct[idxs, j] = rk
            dom_rmax[idxs, j] = col / (cmax + 1e-3) if cmax > 0 else 0.0

        tree = cKDTree(xy)
        # Nearest other storm
        dn, _ = tree.query(xy, k=2)
        nearest[idxs] = np.clip(dn[:, 1], 0.0, 200.0)

        nbrs150 = tree.query_ball_tree(tree, r=COMP_RADIUS_KM)
        nbrs60 = tree.query_ball_tree(tree, r=QLCS_RADIUS_KM)

        for li in range(m):
            gi = idxs[li]
            # 60 km storm-mode / QLCS linearity
            nb60 = nbrs60[li]
            d60 = np.hypot(xy[nb60, 0] - xy[li, 0], xy[nb60, 1] - xy[li, 1])
            n25[gi] = float((d60 <= 25.0).sum() - 1)
            n50[gi] = float((d60 <= 50.0).sum() - 1)
            n_str50[gi] = float((dv_l[nb60][d60 <= 50.0] >= 18.0).sum() - int(dv_l[li] >= 18.0))
            qlcs_n[gi] = float(len(nb60) - 1)
            if len(nb60) >= 4:
                pts = xy[nb60]
                cov = np.cov(pts, rowvar=False)
                ev = np.linalg.eigvalsh(cov)
                ev = np.sort(ev)[::-1]
                qlcs_lin[gi] = float(1.0 - max(ev[1], 0.0) / max(ev[0], 1.0))

            # 150 km outbreak-relative competition
            nb150 = nbrs150[li]
            k150 = len(nb150)
            d150 = np.hypot(xy[nb150, 0] - xy[li, 0], xy[nb150, 1] - xy[li, 1])
            n100[gi] = float((d150 <= 100.0).sum() - 1)
            n_str150[gi] = float((dv_l[nb150] >= 18.0).sum() - int(dv_l[li] >= 18.0))
            if k150 >= 2:
                loc = rv[nb150]          # (k150, nr)
                cur = rv[li]             # (nr,)
                l_mean = loc.mean(axis=0)
                l_std = loc.std(axis=0)
                l_max = loc.max(axis=0)
                # Count strictly greater for exact top-1 / top-3
                gt_cnt = (loc > cur[None, :]).sum(axis=0)
                le_cnt = (loc <= cur[None, :]).sum(axis=0)
                rel_pct150[gi] = le_cnt / float(k150)
                rel_z150[gi] = np.clip((cur - l_mean) / (l_std + 1e-3), -5.0, 8.0)
                rel_rmax150[gi] = np.where(l_max > 1e-3, cur / (l_max + 1e-3), 0.0)
                rel_top1[gi] = (gt_cnt == 0).astype(np.float32)
                rel_top3[gi] = (gt_cnt < 3).astype(np.float32)
            else:
                rel_pct150[gi] = 1.0
                rel_top1[gi] = 1.0
                rel_top3[gi] = 1.0

    new_cols = {
        'sm_n25': n25, 'sm_n50': n50, 'sm_n100': n100,
        'sm_n_str50': n_str50, 'sm_n_str150': n_str150,
        'sm_nearest_km': nearest, 'sm_qlcs_lin': qlcs_lin,
        'sm_qlcs_n60': qlcs_n, 'sm_bin_tot': bin_tot,
        'sm_isolated_flag': ((n25 == 0) & (n50 <= 1)).astype(np.float32),
    }
    for j, col in enumerate(rank_cols):
        new_cols[f'rk_p150_{col}'] = rel_pct150[:, j]
        new_cols[f'rk_z150_{col}'] = rel_z150[:, j]
        new_cols[f'rk_rmx150_{col}'] = rel_rmax150[:, j]
        new_cols[f'rk_top1_{col}'] = rel_top1[:, j]
        new_cols[f'rk_top3_{col}'] = rel_top3[:, j]
        new_cols[f'rk_dpct_{col}'] = dom_pct[:, j]
        new_cols[f'rk_drmx_{col}'] = dom_rmax[:, j]
    return pd.concat([df_day, pd.DataFrame(new_cols, index=df_day.index)], axis=1)

def main():
    t0 = time.time()
    with open(CACHE_P2 / 'dataset_manifest.json') as f:
        man = json.load(f)
    radars_ll = man['radars']

    print("Loading tracked_couplets_p2.parquet (including border detections for fusion)...", flush=True)
    df = pd.read_parquet(CACHE_P2 / 'tracked_couplets_p2.parquet')
    print(f"  Loaded {len(df):,} rows across {df['day'].nunique()} days", flush=True)

    # 1. Engineer drift-invariant GLM features BEFORE fusion
    df = add_drift_invariant_glm(df)

    # 2-5. Per-day fusion, unified tracking, causal temporal sequences, outbreak ranking
    fused_days = []
    next_tid = 0
    days_sorted = sorted(df['day'].unique().tolist())
    for di, day in enumerate(days_sorted):
        td = time.time()
        ddf = df[df['day'] == day].reset_index(drop=True)
        n_raw_dom = int(ddf['in_domain'].sum())
        f_df = fuse_day_detections(ddf, radars_ll)
        f_df, next_tid = track_and_sequence_day(f_df, next_tid)
        f_df = add_outbreak_competition_day(f_df)
        fused_days.append(f_df)
        n_mr2 = int((f_df['mr_n_radars'] >= 2).sum())
        if (di + 1) % 6 == 0 or day in ('2025-03-15', '2024-12-29', '2025-04-06'):
            print(f"  [{di+1:2d}/{len(days_sorted)}] {day}: raw_dom={n_raw_dom:5,d} -> fused={len(f_df):5,d} "
                  f"({100*(1-len(f_df)/max(n_raw_dom,1)):4.1f}% dedup), >=2rad={n_mr2:4d} ({100*n_mr2/max(len(f_df),1):4.1f}%) "
                  f"[{time.time()-td:.1f}s]", flush=True)

    df_all = pd.concat(fused_days, ignore_index=True)

    # Save fused dataset
    out_path = OUT_DIR / 'fused_storms_p3.parquet'
    df_all.to_parquet(out_path, index=False)
    sz_mb = out_path.stat().st_size / 1e6
    print(f"\nSaved {out_path} ({len(df_all):,} rows, {len(df_all.columns)} cols, {sz_mb:.1f} MB) in {time.time()-t0:.1f}s", flush=True)

    # Print split & dedup summary
    raw_dom = df[df['in_domain']]
    for sp in ['train', 'val', 'test']:
        rsub = raw_dom[raw_dom['split'] == sp]
        fsub = df_all[df_all['split'] == sp]
        print(f"  {sp:5s}: raw={len(rsub):7,d} -> fused={len(fsub):7,d} ({100*(1-len(fsub)/len(rsub)):.1f}% dedup) | "
              f"tracks={fsub['fused_track_id'].nunique():6,d} | >=2rad={100*(fsub['mr_n_radars']>=2).mean():.1f}% | "
              f"pre30={fsub['y_pre30'].sum():4d} ({100*fsub['y_pre30'].mean():.2f}%) | "
              f"any30={fsub['y_any30'].sum():4d} ({100*fsub['y_any30'].mean():.2f}%) | "
              f"pre45={fsub['y_pre45'].sum():4d} ({100*fsub['y_pre45'].mean():.2f}%)")

    # Verify drift of new glmn_* features!
    m_tr = (df_all['split'] == 'train').to_numpy()
    m_va = (df_all['split'] == 'val').to_numpy()
    m_tv = m_tr | m_va
    m_te = (df_all['split'] == 'test').to_numpy()
    print("\n=== DRIFT CHECK OF NEW NORMALIZED GLM (glmn_*) FEATURES ===")
    for c in sorted([c for c in df_all.columns if c.startswith('glmn_')]):
        p_tv = compute_psi_simple(df_all.loc[m_tr, c].to_numpy(float), df_all.loc[m_va, c].to_numpy(float))
        p_te = compute_psi_simple(df_all.loc[m_tv, c].to_numpy(float), df_all.loc[m_te, c].to_numpy(float))
        print(f"  {c:24s}: psi(tr->val)={p_tv:.4f} | psi(tv->te)={p_te:.4f}")

if __name__ == '__main__':
    main()
