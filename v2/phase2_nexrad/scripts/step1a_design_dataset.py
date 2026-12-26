import os, json, numpy as np, pandas as pd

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
spc['spc_day'] = spc['date'].astype(str).str[:10]

dists = np.stack([haversine_km(spc['slat'].values, spc['slon'].values, RADARS[r][0], RADARS[r][1]) for r in CORE8], axis=1)
spc['min_dist_c8'] = dists.min(axis=1)
spc['best_r_c8'] = [CORE8[i] for i in dists.argmin(axis=1)]
spc['in_c8_15_150'] = (spc['min_dist_c8'] >= 15) & (spc['min_dist_c8'] <= 150)

for r in CORE8:
    spc[f'd_{r}'] = haversine_km(spc['slat'].values, spc['slon'].values, RADARS[r][0], RADARS[r][1])

glm_hrs = set()
for d in ['/workspace/tornado-research/phase4/cache/glm_hours', '/workspace/tornado-research/final_test_2024_2025/cache/glm_hours']:
    for fn in os.listdir(d):
        if fn.startswith('glm_') and fn.endswith('.npz'):
            glm_hrs.add(fn[4:14])

objs = pd.read_parquet('/workspace/tornado-research/torcast_v2/cache/storm_objects_2020_2025.parquet', columns=['ts_utc_s', 'year', 'lat', 'lon', 'h_stp_max', 's5_srh05_max'])
objs['ts'] = pd.to_datetime(objs['ts_utc_s'], unit='s', utc=True)
objs['utc_day'] = objs['ts'].dt.strftime('%Y-%m-%d')
objs['hr'] = objs['ts'].dt.hour

print("=== TORNADO COVERAGE BY CORE8 (15-150 km) ===")
for yr in [2021, 2022, 2023, 2024, 2025]:
    sub = spc[spc['yr']==yr]
    print(f"  {yr}: total={len(sub)}, in_CORE8_15_150={sub['in_c8_15_150'].sum()} ({100*sub['in_c8_15_150'].mean():.1f}%), any_<=150={(sub['min_dist_c8']<=150).sum()} ({100*(sub['min_dist_c8']<=150).mean():.1f}%)")

for label, yrs in [('TRAIN 2021-2022', [2021, 2022]), ('VAL 2023', [2023]), ('TEST 2024-2025', [2024, 2025])]:
    sub = spc[spc['yr'].isin(yrs)]
    g = sub.groupby('utc_day').agg(
        n=('yr','size'),
        n_c8=('in_c8_15_150','sum'),
        ef1=('mag', lambda s: int((s>=1).sum())),
        ef2=('mag', lambda s: int((s>=2).sum())),
        t_min=('ts_utc', 'min'),
        t_max=('ts_utc', 'max'),
    ).sort_values('n', ascending=False)
    print(f"\n=== TOP UTC TORNADO DAYS: {label} (total={len(sub)}) ===")
    g['span_hr'] = ((g['t_max']-g['t_min']).dt.total_seconds()/3600).round(1)
    g['glm_ok'] = [sum(1 for h in range(24) if (d.replace('-','')+f'{h:02d}') in glm_hrs) for d in g.index]
    g['cum_pct'] = (100 * g['n'].cumsum() / len(sub)).round(1)
    g['hrs'] = [f"{r.t_min.hour:02d}-{r.t_max.hour:02d}" for r in g.itertuples()]
    g['radars'] = [','.join(sorted({r for r in CORE8 if ((sub[sub['utc_day']==d][f'd_{r}']<=150).sum()>=2)})) for d in g.index]
    print(g[['n','n_c8','ef1','ef2','span_hr','hrs','glm_ok','cum_pct','radars']].head(15).to_string())

tor_utc_days = set(spc['utc_day']) | set(spc['spc_day'])
print("\n=== TOP NON-TORNADIC HIGH-SHEAR ACTIVE DAYS ===")
od = objs.groupby(['year','utc_day']).agg(
    n_objs=('year','size'),
    n_frames=('ts_utc_s','nunique'),
    n_hi_srh=('s5_srh05_max', lambda s: int((s>=150).sum())),
    n_hi_stp=('h_stp_max', lambda s: int((s>=1.0).sum())),
    hr_min=('hr','min'),
    hr_max=('hr','max'),
).reset_index()
od['is_tor'] = od['utc_day'].isin(tor_utc_days)
od['glm_ok'] = [sum(1 for h in range(24) if (d.replace('-','')+f'{h:02d}') in glm_hrs) for d in od['utc_day']]
for label, yrs in [('2021-2022', [2021,2022]), ('2023', [2023]), ('2024-2025', [2024,2025])]:
    sub = od[(od['year'].isin(yrs)) & (~od['is_tor']) & (od['glm_ok']>=12)].sort_values(['n_hi_stp','n_objs'], ascending=False).head(8)
    print(f"\nNon-tor {label}:")
    print(sub.to_string(index=False))

nws = pd.read_parquet('/workspace/tornado-research/torcast_v2/cache/nws_tor_polygons_2024_2025.parquet', columns=['VTEC_YR','WFO','ETN','INIT_ISS','ts_init_issue'])
nws['uid'] = list(zip(nws['VTEC_YR'], nws['WFO'], nws['ETN'], nws['INIT_ISS']))
nws_u = nws.drop_duplicates('uid').copy()
nws_u['utc_day'] = pd.to_datetime(nws_u['ts_init_issue'], utc=True).dt.strftime('%Y-%m-%d')
print("\n=== NWS TO.W unique events on top 2024-2025 non-tor days check ===")
for d in od[(od['year'].isin([2024,2025])) & (~od['is_tor']) & (od['glm_ok']>=12)].sort_values(['n_hi_stp','n_objs'], ascending=False).head(10)['utc_day']:
    print(f"  {d}: nws_tow={(nws_u['utc_day']==d).sum()}")
