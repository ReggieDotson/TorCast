"""
TorCast v2 Phase 7B — Milestone 1: Preregistered 3-Tier Representative Archive Manifest.
"""
import os, io, json, hashlib, zipfile, tempfile, urllib.request
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import box

OUT_DIR = Path('/workspace/tornado-research/torcast_v2_phase7b')
OUT_DIR.mkdir(parents=True, exist_ok=True)

RADARS = {
    'KBMX': [33.1722, -86.7698],
    'KHTX': [34.9306, -86.0836],
    'KMXX': [32.5367, -85.7897],
    'KMOB': [30.6794, -88.2397],
    'KGWX': [33.8967, -88.3292],
    'KDGX': [32.2797, -90.0803],
    'KNQA': [35.3447, -89.8733],
    'KOHX': [36.2472, -86.5625],
}
CORE8 = list(RADARS.keys())
DOM_BOX = box(-91.2, 30.2, -85.2, 36.8)

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp/2)**2 + np.cos(p1)*np.cos(p2)*np.sin(dl/2)**2
    return 2.0 * R * np.arcsin(np.sqrt(a))

def assign_synoptic_events(days, prefix='EVT'):
    sd = sorted(set(days))
    ev_map = {}
    grp = []
    def flush(g):
        if not g: return
        eid = f"{prefix}_{g[0]}" if len(g) == 1 else f"{prefix}_{g[0]}_{g[-1][-2:]}"
        for x in g: ev_map[x] = eid
    for d in sd:
        dt = pd.Timestamp(d)
        if not grp or (dt - pd.Timestamp(grp[-1])).days <= 1:
            grp.append(d)
        else:
            flush(grp)
            grp = [d]
    flush(grp)
    return ev_map

def load_spc_domain_2017_2023():
    spc = pd.read_csv('/workspace/tornado-research/1950-2025_actual_tornadoes.csv', low_memory=False)
    spc = spc[(spc['yr'] >= 2017) & (spc['yr'] <= 2023)].copy()
    spc = spc[(spc['slat'] >= 29.8) & (spc['slat'] <= 37.0) & (spc['slon'] >= -92.0) & (spc['slon'] <= -84.5)].copy()
    d_min = np.min([haversine_km(spc['slat'].values, spc['slon'].values, la, lo) for la, lo in RADARS.values()], axis=0)
    spc = spc[(d_min >= 15.0) & (d_min <= 150.0)].copy()
    spc['ts_utc'] = pd.to_datetime(spc['date'] + ' ' + spc['time'], errors='coerce') + pd.Timedelta(hours=6)
    spc = spc[spc['ts_utc'].notna()].copy()
    spc['ts_utc'] = spc['ts_utc'].dt.tz_localize('UTC')
    spc['utc_day'] = spc['ts_utc'].dt.strftime('%Y-%m-%d')
    return spc

def load_hrrr_activity_lookup():
    HOURS = pd.date_range("2015-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz="UTC")
    grid_gdf = gpd.read_file('/workspace/tornado-research/phase1/data/grid_cells.geojson')
    centroids = grid_gdf.to_crs('EPSG:5070').geometry.centroid.to_crs('EPSG:4326')
    clat = centroids.y.values
    clon = centroids.x.values
    r_cells = {}
    for r, (la, lo) in RADARS.items():
        d = haversine_km(clat, clon, la, lo)
        r_cells[r] = np.where((d >= 15.0) & (d <= 150.0))[0]
    h = np.load('/workspace/tornado-research/phase1b/cache/hrrr_features_7k.npz', allow_pickle=True)
    fnames = list(h['feature_names'])
    i_stp = fnames.index('h_stp_max')
    i_ref = fnames.index('h_refc_frac45')
    ok_idx = np.where(h['ok_mask'])[0]
    hrs = HOURS[h['hour_idx'][ok_idx]]
    day_arr = hrs.strftime('%Y-%m-%d')
    hr_arr = hrs.hour.values
    feats = h['features'][ok_idx]
    return {'days': day_arr, 'hrs': hr_arr, 'stp': feats[:, :, i_stp], 'ref45': feats[:, :, i_ref], 'r_cells': r_cells}

def build_tor_windows(spc, day, orig_flag, max_radars=3, max_span=10):
    sub = spc[spc['utc_day'] == day]
    r_counts = []
    for r in CORE8:
        d = haversine_km(sub['slat'].values, sub['slon'].values, RADARS[r][0], RADARS[r][1])
        m = (d >= 15.0) & (d <= 150.0)
        if m.sum() >= 2:
            rsub = sub[m]
            h0 = max(0, int(rsub['ts_utc'].dt.hour.min()) - 2)
            h1 = min(24, int(rsub['ts_utc'].dt.hour.max()) + 2)
            if h1 - h0 > max_span:
                hrs = rsub['ts_utc'].dt.hour.values
                best_s, best_c = h0, -1
                for s in range(0, 25 - max_span):
                    c = int(((hrs >= s) & (hrs < s + max_span)).sum())
                    if c > best_c:
                        best_c, best_s = c, s
                h0, h1 = best_s, best_s + max_span
            if h1 - h0 < 4:
                mid = (h0 + h1) // 2
                h0 = max(0, mid - 2)
                h1 = min(24, h0 + 4)
            r_counts.append((int(m.sum()), r, int(h0), int(h1)))
    r_counts.sort(reverse=True)
    wins = []
    for cnt, r, h0, h1 in r_counts[:max_radars]:
        wins.append({
            'tier': 'tier1', 'yr': int(day[:4]), 'day': day, 'radar': r,
            'hr_start': h0, 'hr_end': h1, 'is_tor_day': True,
            'is_orig_p2': bool(orig_flag), 'n_tor_in_win': cnt,
        })
    return wins

def build_non_windows(hinfo, day, orig_flag, n_radars=2, win_hr=6):
    mask_d = (hinfo['days'] == day)
    if not np.any(mask_d):
        return []
    hrs = hinfo['hrs'][mask_d]
    stp = hinfo['stp'][mask_d]
    ref = hinfo['ref45'][mask_d]
    r_scores = []
    for r in CORE8:
        cids = hinfo['r_cells'][r]
        if len(cids) == 0: continue
        hr_score = np.nanmax(np.nan_to_num(stp[:, cids], nan=0.0), axis=1) * (0.2 + np.nanmax(np.nan_to_num(ref[:, cids], nan=0.0), axis=1))
        best_s, best_v = 0, -1.0
        for s in range(0, 25 - win_hr):
            sel = (hrs >= s) & (hrs < s + win_hr)
            if sel.sum() == 0: continue
            v = float(hr_score[sel].sum())
            if v > best_v:
                best_v, best_s = v, s
        r_scores.append((best_v, r, int(best_s), int(best_s + win_hr)))
    r_scores.sort(reverse=True)
    wins = []
    for sc, r, h0, h1 in r_scores[:n_radars]:
        wins.append({
            'tier': 'tier1', 'yr': int(day[:4]), 'day': day, 'radar': r,
            'hr_start': h0, 'hr_end': h1, 'is_tor_day': False,
            'is_orig_p2': bool(orig_flag), 'n_tor_in_win': 0,
        })
    return wins

def main():
    with open('/workspace/tornado-research/torcast_v2_phase2/cache/dataset_manifest.json') as f:
        p2_man = json.load(f)
    orig_t1_wins = [w for w in p2_man['windows'] if w['split'] in ('train', 'val')]
    orig_t2_wins = [w for w in p2_man['windows'] if w['split'] == 'test']
    orig_t1_days = sorted(set(w['day'] for w in orig_t1_wins))
    t2_days = sorted(set(w['day'] for w in orig_t2_wins))

    spc = load_spc_domain_2017_2023()
    hinfo = load_hrrr_activity_lookup()

    NEW_T1_TOR_DAYS = [
        '2017-04-30', '2017-01-21', '2017-03-01', '2017-01-02', '2017-03-10',
        '2018-11-01', '2018-11-06', '2018-04-14', '2018-02-25', '2018-03-20',
        '2019-04-18', '2019-04-14', '2019-12-16', '2019-03-03', '2019-03-14',
        '2020-04-12', '2020-01-11', '2020-04-13', '2020-04-20', '2020-03-03',
        '2021-03-26', '2022-10-29', '2023-03-27',
    ]
    NEW_T1_NON_DAYS = [
        '2017-04-29', '2017-11-06',
        '2018-03-28', '2018-05-31',
        '2019-04-07', '2019-10-25',
        '2020-04-19', '2020-02-10',
        '2021-12-29', '2022-04-06',
    ]

    t1_wins = []
    for w in orig_t1_wins:
        t1_wins.append({
            'tier': 'tier1', 'orig_split': w['split'], 'yr': int(w['day'][:4]),
            'day': w['day'], 'radar': w['radar'],
            'hr_start': int(w['hr_start']), 'hr_end': int(w['hr_end']),
            'is_tor_day': bool(w['is_tor_day']), 'is_orig_p2': True,
            'n_tor_in_win': int(w.get('n_tor_in_win', 0)),
        })
    for d in NEW_T1_TOR_DAYS:
        t1_wins.extend(build_tor_windows(spc, d, orig_flag=False, max_radars=3, max_span=10))
    for d in NEW_T1_NON_DAYS:
        t1_wins.extend(build_non_windows(hinfo, d, orig_flag=False, n_radars=2, win_hr=6))

    t1_days = sorted(set(w['day'] for w in t1_wins))
    t1_ev_map = assign_synoptic_events(t1_days, prefix='T1_EVT')
    for w in t1_wins:
        w['synoptic_event_id'] = t1_ev_map[w['day']]
        w['window_id'] = f"{w['tier']}_{w['day']}_{w['radar']}_{w['hr_start']:02d}_{w['hr_end']:02d}"

    cov_tor_mask = np.zeros(len(spc), dtype=bool)
    for w in t1_wins:
        m = (spc['utc_day'] == w['day']) & (spc['ts_utc'].dt.hour >= w['hr_start']) & (spc['ts_utc'].dt.hour < w['hr_end'])
        if m.any():
            sub_d = haversine_km(spc.loc[m, 'slat'].values, spc.loc[m, 'slon'].values, RADARS[w['radar']][0], RADARS[w['radar']][1])
            ok_idx = spc.index[m][(sub_d >= 15.0) & (sub_d <= 150.0)]
            cov_tor_mask[spc.index.get_indexer(ok_idx)] = True
    t1_cov_tor = spc[cov_tor_mask]

    t2_ev_map = assign_synoptic_events(t2_days, prefix='T2_EVT')
    t2_wins = []
    for w in orig_t2_wins:
        t2_wins.append({
            'tier': 'tier2_internal_challenge', 'yr': int(w['day'][:4]),
            'day': w['day'], 'radar': w['radar'],
            'hr_start': int(w['hr_start']), 'hr_end': int(w['hr_end']),
            'is_tor_day': bool(w['is_tor_day']),
            'synoptic_event_id': t2_ev_map[w['day']],
            'window_id': f"tier2_{w['day']}_{w['radar']}_{w['hr_start']:02d}_{w['hr_end']:02d}",
        })

    print("Fetching pre-event SPC Day-1 Outlooks (2025-06..2026-12)...", flush=True)
    url_all = 'https://mesonet.agron.iastate.edu/cgi-bin/request/gis/spc_outlooks.py?day=1&sts=2025-06-01T00:00Z&ets=2026-12-25T00:00Z&type=C&format=shp'
    def fetch_shp(url):
        req = urllib.request.Request(url, headers={'User-Agent': 'TorCast-Research/1.0'})
        raw = urllib.request.urlopen(req, timeout=60).read()
        with tempfile.TemporaryDirectory() as td:
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                zf.extractall(td)
                shp = [f for f in os.listdir(td) if f.endswith('.shp')][0]
            return gpd.read_file(os.path.join(td, shp))

    gdf_all = fetch_shp(url_all)
    gdf_c = gdf_all[gdf_all['CATEGORY'] == 'CATEGORICAL'].copy()
    gdf_t = gdf_all[gdf_all['CATEGORY'] == 'TORNADO'].copy()

    def day_max_outlook(gdf, valid_thresh, rank_map):
        s = gdf[(gdf['CYCLE'].astype(str).isin(['12','13','1200','1300'])) &
                (gdf['THRESHOLD'].isin(valid_thresh)) &
                (gdf.geometry.intersects(DOM_BOX))].copy()
        s['day'] = s['ISSUE'].astype(str).str[:8]
        s['day'] = s['day'].str[:4] + '-' + s['day'].str[4:6] + '-' + s['day'].str[6:8]
        s['rk'] = s['THRESHOLD'].map(rank_map)
        return s.sort_values('rk', ascending=False).drop_duplicates('day').set_index('day')

    cat_map = {'SLGT': 1, 'ENH': 2, 'MDT': 3, 'HIGH': 4}
    tor_map = {'0.05': 5, '0.10': 10, '0.15': 15, '0.30': 30, '0.45': 45, '0.60': 60}
    c_best = day_max_outlook(gdf_c, list(cat_map.keys()), cat_map)
    t_best = day_max_outlook(gdf_t, list(tor_map.keys()), tor_map)

    t2_set = set(t2_days)
    all_slgt_days = sorted(d for d in c_best.index if d not in t2_set and d >= '2025-06-01')
    t3_entries = []
    slgt_only_candidates = []
    for d in all_slgt_days:
        if min(abs((pd.Timestamp(d) - pd.Timestamp(x)).days) for x in t2_set) < 2:
            continue
        cat_th = str(c_best.loc[d, 'THRESHOLD'])
        cat_rk = int(c_best.loc[d, 'rk'])
        tor_rk = int(t_best.loc[d, 'rk']) if d in t_best.index else 0
        tor_th = str(t_best.loc[d, 'THRESHOLD']) if d in t_best.index else 'LT_0.05'
        if cat_rk >= 2 or tor_rk >= 5:
            t3_entries.append({'day': d, 'selection_rule': 'ENH_or_TOR5pct', 'spc_day1_cat': cat_th, 'spc_day1_tor_prob': tor_th})
        else:
            slgt_only_candidates.append({'day': d, 'selection_rule': 'SLGT_stratified_1of6', 'spc_day1_cat': cat_th, 'spc_day1_tor_prob': tor_th})

    for i, e in enumerate(slgt_only_candidates):
        if i % 6 == 0:
            t3_entries.append(e)
    t3_entries.sort(key=lambda x: x['day'])
    t3_ev_map = assign_synoptic_events([e['day'] for e in t3_entries], prefix='T3_EVT')
    for e in t3_entries:
        e['synoptic_event_id'] = t3_ev_map[e['day']]
        e['yr'] = int(e['day'][:4])
        e['monitoring_protocol'] = 'ALL_CORE8_RADARS_15_150KM_ACTIVE_CONVECTION_WINDOW_FROZEN_PRE_MODEL'

    t3_doc = {
        'manifest_version': 'torcast_v2_phase7b_tier3_v1',
        'locked_at_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'selection_rule': '100% pre-event 12/13Z SPC Day-1 Outlook intersecting core-8 domain [-91.2,-85.2]x[30.2,36.8]: ALL (Cat>=ENH or TorProb>=5%) plus every 6th chronological SLGT-only day; >=2 days separated from Tier 2. ZERO tornado or warning outcomes inspected.',
        'outcome_inspection_status': 'SEALED_ZERO_OUTCOME_INSPECTION',
        'n_days': len(t3_entries),
        'n_synoptic_events': len(set(e['synoptic_event_id'] for e in t3_entries)),
        'n_enh_or_tor5': sum(1 for e in t3_entries if e['selection_rule'] == 'ENH_or_TOR5pct'),
        'n_slgt_stratified': sum(1 for e in t3_entries if e['selection_rule'] == 'SLGT_stratified_1of6'),
        'by_year': {str(k): int(v) for k, v in pd.Series([e['yr'] for e in t3_entries]).value_counts().sort_index().items()},
        'days': t3_entries,
    }
    t3_path = OUT_DIR / 'tier3_locked_manifest.json'
    t3_bytes = (json.dumps(t3_doc, indent=2, sort_keys=True) + '\n').encode('utf-8')
    t3_path.write_bytes(t3_bytes)
    t3_sha = hashlib.sha256(t3_bytes).hexdigest()
    (OUT_DIR / 'tier3_locked_manifest.sha256').write_text(f'{t3_sha}  tier3_locked_manifest.json\n')

    s1, s2, s3 = set(t1_days), set(t2_days), set(e['day'] for e in t3_entries)
    assert not (s1 & s2) and not (s1 & s3) and not (s2 & s3), "CROSS-TIER DAY OVERLAP!"
    min_gap_12 = min(abs((pd.Timestamp(a)-pd.Timestamp(b)).days) for a in s1 for b in s2)
    min_gap_23 = min(abs((pd.Timestamp(a)-pd.Timestamp(b)).days) for a in s2 for b in s3)
    assert min_gap_12 >= 2 and min_gap_23 >= 2, f"GAP TOO SMALL: 1-2={min_gap_12}, 2-3={min_gap_23}"

    t1_hrs = int(sum(w['hr_end'] - w['hr_start'] for w in t1_wins))
    t1_tor_days = sorted(set(w['day'] for w in t1_wins if w['is_tor_day']))
    t1_non_days = sorted(set(w['day'] for w in t1_wins if not w['is_tor_day']))
    t1_by_yr = {}
    for yr in sorted(set(w['yr'] for w in t1_wins)):
        wy = [w for w in t1_wins if w['yr'] == yr]
        dy = sorted(set(w['day'] for w in wy))
        dt = sorted(set(w['day'] for w in wy if w['is_tor_day']))
        dn = sorted(set(w['day'] for w in wy if not w['is_tor_day']))
        ty = t1_cov_tor[t1_cov_tor['yr'] == yr]
        t1_by_yr[str(yr)] = {
            'days': len(dy), 'tor_days': len(dt), 'non_tor_days': len(dn),
            'windows': len(wy), 'radar_hours': int(sum(w['hr_end']-w['hr_start'] for w in wy)),
            'tornadoes_covered': int(len(ty)), 'ef2_plus': int((ty['mag'] >= 2).sum()),
        }

    manifest = {
        'manifest_version': 'torcast_v2_phase7b_v1',
        'created_at_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'radars': RADARS,
        'range_km_min': 15.0,
        'range_km_max': 150.0,
        'cross_tier_min_gap_days': {'tier1_tier2': int(min_gap_12), 'tier2_tier3': int(min_gap_23)},
        'summary': {
            'tier1': {
                'n_days': len(t1_days), 'n_tor_days': len(t1_tor_days), 'n_non_tor_days': len(t1_non_days),
                'non_tor_frac': round(len(t1_non_days) / len(t1_days), 4),
                'n_synoptic_events': len(set(t1_ev_map.values())),
                'n_windows': len(t1_wins), 'radar_hours': t1_hrs,
                'n_orig_p2_days': len(orig_t1_days), 'n_new_days': len(t1_days) - len(orig_t1_days),
                'n_tornadoes_covered': int(len(t1_cov_tor)),
                'n_ef2_plus_covered': int((t1_cov_tor['mag'] >= 2).sum()),
                'by_year': t1_by_yr,
            },
            'tier2_internal_challenge': {
                'n_days': len(t2_days),
                'n_tor_days': len(set(w['day'] for w in t2_wins if w['is_tor_day'])),
                'n_non_tor_days': len(set(w['day'] for w in t2_wins if not w['is_tor_day'])),
                'n_synoptic_events': len(set(t2_ev_map.values())),
                'n_windows': len(t2_wins),
                'policy': 'LOCKED_INTERNAL_CHALLENGE_NO_PHASE7B_MODELING',
            },
            'tier3_locked_confirmatory': {
                'n_days': t3_doc['n_days'],
                'n_synoptic_events': t3_doc['n_synoptic_events'],
                'n_enh_or_tor5': t3_doc['n_enh_or_tor5'],
                'n_slgt_stratified': t3_doc['n_slgt_stratified'],
                'sha256': t3_sha,
                'file': 'tier3_locked_manifest.json',
                'by_year': t3_doc['by_year'],
                'policy': 'PERMANENTLY_SEALED_ZERO_OUTCOME_INSPECTION',
            },
        },
        'tier1_windows': t1_wins,
        'tier2_windows': t2_wins,
    }
    (OUT_DIR / 'archive_manifest_v7b.json').write_text(json.dumps(manifest, indent=2) + '\n')

    bt = chr(96)
    t2_info = manifest['summary']['tier2_internal_challenge']
    lines = [
        '# TorCast v2 Phase 7B — Preregistered 3-Tier Archive Manifest Report',
        '',
        f"**Created (UTC):** {manifest['created_at_utc']}",
        f"**Cross-tier minimum gap:** Tier1-Tier2 = {bt}{min_gap_12}{bt} days | Tier2-Tier3 = {bt}{min_gap_23}{bt} days (ZERO day or synoptic overlap!)",
        '',
        '## 1. 3-Tier Summary',
        '',
        '| Tier | Years | Days | Tor | Non-Tor | Synoptic Events | Windows | Status |',
        '|---|---|---:|---:|---:|---:|---:|---|',
        f"| **Tier 1 (Dev)** | 2017-2023 | **{len(t1_days)}** | {len(t1_tor_days)} | {len(t1_non_days)} ({100*len(t1_non_days)/len(t1_days):.1f}%) | {len(set(t1_ev_map.values()))} | {len(t1_wins)} ({t1_hrs} rh) | Expanded exploratory dev (21 orig + {len(t1_days)-len(orig_t1_days)} new) |",
        f"| **Tier 2 (Challenge)** | 2024-2025 | {len(t2_days)} | {t2_info['n_tor_days']} | {t2_info['n_non_tor_days']} | {len(set(t2_ev_map.values()))} | {len(t2_wins)} | Internal reference ONLY (no 7B modeling) |",
        f"| **Tier 3 (Confirmatory)** | 2025-2026 | **{t3_doc['n_days']}** | *sealed* | *sealed* | {t3_doc['n_synoptic_events']} | *prospective* | SHA-256 hash-locked, zero outcome peeking |",
        '',
        f"**Tier 1 SPC Tornado Coverage (15-150 km):** **{len(t1_cov_tor)}** unique tornadoes (**{int((t1_cov_tor['mag']>=2).sum())}** EF2+).",
        '',
        '## 2. Tier 1 Breakdown by Year (2017-2023)',
        '',
        '| Year | Days | Tor Days | Non-Tor Days | Windows | Radar-Hrs | Tornadoes | EF2+ |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for yr, info in t1_by_yr.items():
        lines.append(f"| {yr} | {info['days']} | {info['tor_days']} | {info['non_tor_days']} | {info['windows']} | {info['radar_hours']} | {info['tornadoes_covered']} | {info['ef2_plus']} |")
    lines += [
        '',
        '## 3. Tier 3 Lockfile Verification (Pre-Outcome Selection Only)',
        '',
        f"- **File:** {bt}tier3_locked_manifest.json{bt}",
        f"- **SHA-256:** {bt}{t3_sha}{bt}",
        f"- **By year:** {bt}{t3_doc['by_year']}{bt}",
        f"- **Rule:** ALL pre-event 12/13Z SPC Day-1 Outlooks intersecting core-8 domain with {bt}Cat >= ENH{bt} or {bt}TorProb >= 5%{bt} (n={t3_doc['n_enh_or_tor5']}), plus every 6th chronological {bt}SLGT{bt}-only day (n={t3_doc['n_slgt_stratified']}), >=2 days separated from Tier 2.",
        '- **Zero tornado reports or NWS warnings were queried or inspected for Tier 3.**',
        '',
    ]
    (OUT_DIR / 'manifest_report.md').write_text('\n'.join(lines))

    print(json.dumps(manifest['summary'], indent=2))
    print(f"TIER3 SHA-256: {t3_sha}")
    print(f"Cross-tier min gaps: T1-T2={min_gap_12}d, T2-T3={min_gap_23}d")

if __name__ == '__main__':
    main()