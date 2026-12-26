import os, json, numpy as np, pandas as pd
import geopandas as gpd
from shapely.geometry import Point

RADARS = {
    'KBMX': (33.1722, -86.7698),
    'KHTX': (34.9306, -86.0836),
    'KMXX': (32.5367, -85.7897),
    'KMOB': (30.6794, -88.2397),
    'KGWX': (33.8967, -88.3292),
    'KDGX': (32.2797, -90.0803),
    'KNQA': (35.3447, -89.8733),
    'KOHX': (36.2472, -86.5625),
}
CORE8 = list(RADARS.keys())

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp/2)**2 + np.cos(p1)*np.cos(p2)*np.sin(dl/2)**2
    return 2*R*np.arcsin(np.sqrt(a))

spc = pd.read_parquet('/workspace/tornado-research/torcast_v2/cache/spc_domain_2020_2025.parquet')
spc['ts_utc'] = pd.to_datetime(spc['ts_utc'], utc=True)
spc['utc_day'] = spc['ts_utc'].dt.strftime('%Y-%m-%d')

# Load storm_objects to pick active radars/hours on non-tornadic days
objs = pd.read_parquet('/workspace/tornado-research/torcast_v2/cache/storm_objects_2020_2025.parquet', columns=['ts_utc_s','lat','lon','h_stp_max','s5_srh05_max'])
objs['ts'] = pd.to_datetime(objs['ts_utc_s'], unit='s', utc=True)
objs['utc_day'] = objs['ts'].dt.strftime('%Y-%m-%d')
objs['hr'] = objs['ts'].dt.hour

# Pre-registered day lists (selected purely by tornado count + non-tor high-STP/SRH05 activity!)
TRAIN_TOR_DAYS = [
    '2022-03-31', '2022-03-22', '2022-04-05', '2021-05-04',
    '2022-12-14', '2021-12-11', '2021-03-17', '2022-11-30',
    '2022-03-30', '2022-04-14',
]
TRAIN_NON_DAYS = ['2022-03-18', '2022-04-16']

VAL_TOR_DAYS = [
    '2023-01-12', '2023-04-01', '2023-03-25', '2023-06-19',
    '2023-01-03', '2023-02-16', '2023-12-09',
]
VAL_NON_DAYS = ['2023-01-25', '2023-06-26']

TEST_TOR_DAYS = [
    '2024-12-29', '2025-03-15', '2025-03-16', '2025-04-06',
    '2024-05-09', '2025-02-16', '2025-05-20', '2024-04-10',
    '2025-04-05', '2025-03-31', '2025-04-03',
]
TEST_NON_DAYS = ['2024-01-12', '2024-05-17', '2025-05-16', '2025-05-17']

# Build radar-day windows
windows = []
def add_tor_day(day, split, max_radars=4):
    sub = spc[spc['utc_day'] == day]
    if len(sub) == 0:
        return
    r_counts = []
    for r in CORE8:
        d = haversine_km(sub['slat'].values, sub['slon'].values, RADARS[r][0], RADARS[r][1])
        m = (d >= 15) & (d <= 150)
        if m.sum() >= 2:
            r_sub = sub[m]
            h0 = max(0, int(r_sub['ts_utc'].dt.hour.min()) - 2)
            h1 = min(24, int(r_sub['ts_utc'].dt.hour.max()) + 2)
            # Keep window focused <= 10 hours around peak density if huge span
            if h1 - h0 > 10:
                # Find 10-hr sliding window containing max tornadoes
                hrs = r_sub['ts_utc'].dt.hour.values
                best_s, best_c = h0, -1
                for s in range(0, 15):
                    c = int(((hrs >= s) & (hrs < s + 10)).sum())
                    if c > best_c:
                        best_c, best_s = c, s
                h0, h1 = best_s, best_s + 10
            r_counts.append((int(m.sum()), r, h0, h1))
    # Sort by tornado count; keep top max_radars per day (keep all for 2025-03-15/16 & 2024-12-29!)
    r_counts.sort(reverse=True)
    lim = 6 if day in ('2025-03-15', '2025-03-16', '2024-12-29') else max_radars
    for cnt, r, h0, h1 in r_counts[:lim]:
        # Make sure minimum 4 hrs continuous
        if h1 - h0 < 4:
            mid = (h0 + h1) // 2
            h0 = max(0, mid - 2)
            h1 = min(24, h0 + 4)
        windows.append({
            'split': split, 'day': day, 'radar': r,
            'hr_start': int(h0), 'hr_end': int(h1),
            'is_tor_day': True, 'n_tor_in_win': cnt,
        })

def add_non_day(day, split, n_radars=2, win_hr=6):
    sub = objs[objs['utc_day'] == day]
    if len(sub) == 0:
        return
    # Pick top radars by number of active rotating objects within 150 km
    r_scores = []
    for r in CORE8:
        d = haversine_km(sub['lat'].values, sub['lon'].values, RADARS[r][0], RADARS[r][1])
        m = (d >= 15) & (d <= 150)
        if m.sum() >= 20:
            r_sub = sub[m]
            # Find continuous win_hr window with highest object count
            hrs = r_sub['hr'].values
            best_s, best_c = 0, -1
            for s in range(0, 25 - win_hr):
                c = int(((hrs >= s) & (hrs < s + win_hr)).sum())
                if c > best_c:
                    best_c, best_s = c, s
            r_scores.append((best_c, r, best_s, best_s + win_hr))
    r_scores.sort(reverse=True)
    for cnt, r, h0, h1 in r_scores[:n_radars]:
        windows.append({
            'split': split, 'day': day, 'radar': r,
            'hr_start': int(h0), 'hr_end': int(h1),
            'is_tor_day': False, 'n_tor_in_win': 0,
        })

for d in TRAIN_TOR_DAYS: add_tor_day(d, 'train', max_radars=3)
for d in TRAIN_NON_DAYS: add_non_day(d, 'train', n_radars=2, win_hr=6)
for d in VAL_TOR_DAYS: add_tor_day(d, 'val', max_radars=3)
for d in VAL_NON_DAYS: add_non_day(d, 'val', n_radars=2, win_hr=6)
for d in TEST_TOR_DAYS: add_tor_day(d, 'test', max_radars=4)
for d in TEST_NON_DAYS: add_non_day(d, 'test', n_radars=2, win_hr=6)

wdf = pd.DataFrame(windows)
print("=== MANIFEST SUMMARY BY SPLIT ===")
for sp in ['train', 'val', 'test']:
    s = wdf[wdf['split']==sp]
    hrs = int((s['hr_end'] - s['hr_start']).sum())
    print(f"  {sp:5s}: {len(s):2d} radar-windows ({s['day'].nunique()} days: {s[s['is_tor_day']]['day'].nunique()} tor + {s[~s['is_tor_day']]['day'].nunique()} non-tor), {hrs:3d} radar-hours (~{hrs*9} scans @ ~6.7m/scan)")

# Count exact UNIQUE tornadoes covered by our windows in each split (within 15-150 km of an active radar during [hr_start, hr_end))
for sp in ['train', 'val', 'test']:
    s = wdf[wdf['split']==sp]
    yrs = [2021,2022] if sp=='train' else ([2023] if sp=='val' else [2024,2025])
    sp_all = spc[spc['yr'].isin(yrs)].copy()
    covered = np.zeros(len(sp_all), dtype=bool)
    for row in s.itertuples():
        m_day = (sp_all['utc_day'].values == row.day)
        h = sp_all['ts_utc'].dt.hour.values
        m_hr = (h >= row.hr_start) & (h < row.hr_end)
        d = haversine_km(sp_all['slat'].values, sp_all['slon'].values, RADARS[row.radar][0], RADARS[row.radar][1])
        covered |= (m_day & m_hr & (d >= 15) & (d <= 150))
    cov = sp_all[covered]
    print(f"  {sp:5s} unique tornadoes covered: {len(cov)} / {len(sp_all)} ({100*len(cov)/len(sp_all):.1f}%), EF1+={(cov['mag']>=1).sum()}, EF2+={(cov['mag']>=2).sum()}")

print("\n=== TEST WINDOWS ===")
print(wdf[wdf['split']=='test'].to_string(index=False))

# Save manifest
manifest = {
    'radars': RADARS,
    'range_km_min': 15.0,
    'range_km_max': 150.0,
    'windows': windows,
}
with open('/workspace/tornado-research/torcast_v2_phase2/cache/dataset_manifest.json', 'w') as f:
    json.dump(manifest, f, indent=2)
print("\nSaved dataset_manifest.json with", len(windows), "radar-windows")
