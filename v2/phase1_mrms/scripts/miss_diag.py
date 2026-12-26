import math
from pathlib import Path
import numpy as np, pandas as pd
CACHE = Path('/workspace/tornado-research/torcast_v2/cache')
df = pd.read_parquet(CACHE / 'storm_objects_2020_2025.parquet')
te = df[df['split'] == 'test'].copy()
spc = pd.read_parquet(CACHE / 'spc_domain_2020_2025.parquet')
spc['ts_utc'] = pd.to_datetime(spc['ts_utc'], utc=True)
spc['ts_s'] = spc['ts_utc'].dt.as_unit('s').astype('int64')
spc_te = spc[spc['yr'].isin([2024, 2025])].copy()
frames = pd.read_parquet(CACHE / 'frames_processed_2020_2025.parquet')
te_f = frames[frames['split'] == 'test']
ft_s = te_f['ts_utc_ns'].to_numpy()
if ft_s[0] > 10**16: ft_s = ft_s // 10**9
elif ft_s[0] > 10**13: ft_s = ft_s // 10**6
te_fset = set(ft_s)
by_ts = {k: g for k, g in te.groupby('ts_utc_s')}
reasons = {'no_mrms_frame': 0, 'no_obj_within_80km': 0, 'hit_tight_cone': 0, 'miss_cross_gt9km': 0, 'miss_behind_anchor': 0, 'miss_beyond_L30': 0}
min_dists = []
for _, r in spc_te.iterrows():
    t_tor = int(r['ts_s']); t_f = (t_tor // 1800) * 1800
    if t_f not in te_fset: reasons['no_mrms_frame'] += 1; continue
    g = by_ts.get(t_f)
    if g is None or len(g) == 0: reasons['no_obj_within_80km'] += 1; continue
    cos_a = math.cos(math.radians(r['slat']))
    dy = (r['slat'] - g['anchor_lat'].to_numpy()) * 111.132
    dx = (r['slon'] - g['anchor_lon'].to_numpy()) * 111.320 * cos_a
    dist = np.sqrt(dx*dx + dy*dy)
    min_d = float(dist.min()); min_dists.append(min_d)
    ux = g['ux'].to_numpy(); uy = g['uy'].to_numpy(); L = g['L_30'].to_numpy()
    s = dx * ux + dy * uy; c = -dx * uy + dy * ux
    w = 6.0 + 3.0 * np.clip(s / L, 0.0, 1.0)
    if ((s >= -5.0) & (s <= L) & (np.abs(c) <= w)).any():
        reasons['hit_tight_cone'] += 1
    else:
        bi = int(np.argmin(dist))
        if min_d > 80.0: reasons['no_obj_within_80km'] += 1
        elif s[bi] < -5.0: reasons['miss_behind_anchor'] += 1
        elif s[bi] > L[bi]: reasons['miss_beyond_L30'] += 1
        else: reasons['miss_cross_gt9km'] += 1
print('=== 2024-2025 MISS DIAGNOSIS (0-30 min tight w6-9 cone) ===')
for k, v in reasons.items(): print(f'  {k:22s}: {v:3d} ({v/len(spc_te)*100:5.1f}%)')
md = np.array(min_dists)
print(f'Nearest anchor dist (km): p25={np.percentile(md,25):.1f}, med={np.median(md):.1f}, p75={np.percentile(md,75):.1f}, p90={np.percentile(md,90):.1f}')
print(f'  <=15km: {(md<=15).mean()*100:.1f}%, <=25km: {(md<=25).mean()*100:.1f}%, <=40km: {(md<=40).mean()*100:.1f}%')
print('=== EF MAGNITUDE BREAKDOWN ===')
for mag_name, mask in [('EF0', spc_te['mag']==0), ('EF1', spc_te['mag']==1), ('EF2+', spc_te['mag']>=2)]:
    sub = spc_te[mask]; nh30 = 0; nh60 = 0
    for _, r in sub.iterrows():
        t_tor = int(r['ts_s']); t_f = (t_tor // 1800) * 1800
        cos_a = math.cos(math.radians(r['slat']))
        g = by_ts.get(t_f)
        if g is not None and len(g) > 0:
            dy = (r['slat'] - g['anchor_lat'].to_numpy()) * 111.132
            dx = (r['slon'] - g['anchor_lon'].to_numpy()) * 111.320 * cos_a
            s = dx * g['ux'].to_numpy() + dy * g['uy'].to_numpy(); c = -dx * g['uy'].to_numpy() + dy * g['ux'].to_numpy(); L30 = g['L_30'].to_numpy()
            if ((s >= -5.0) & (s <= L30) & (np.abs(c) <= 6.0 + 3.0*np.clip(s/L30,0,1))).any(): nh30 += 1
        hit60 = False
        for tf2 in (t_f, t_f - 1800):
            g2 = by_ts.get(tf2)
            if g2 is None or len(g2) == 0: continue
            dy2 = (r['slat'] - g2['anchor_lat'].to_numpy()) * 111.132
            dx2 = (r['slon'] - g2['anchor_lon'].to_numpy()) * 111.320 * cos_a
            s2 = dx2 * g2['ux'].to_numpy() + dy2 * g2['uy'].to_numpy(); c2 = -dx2 * g2['uy'].to_numpy() + dy2 * g2['ux'].to_numpy(); L60 = g2['L_60'].to_numpy()
            if ((s2 >= -5.0) & (s2 <= L60) & (np.abs(c2) <= 6.0 + 6.0*np.clip(s2/L60,0,1))).any(): hit60 = True; break
        if hit60: nh60 += 1
    print(f'  {mag_name:4s} (n={len(sub):3d}): 30m={nh30/len(sub)*100:5.1f}% ({nh30}/{len(sub)}) | 60m={nh60/len(sub)*100:5.1f}% ({nh60}/{len(sub)})')
p30 = pd.read_parquet(CACHE / 'test_preds_v2_30m.parquet')
p60 = pd.read_parquet(CACHE / 'test_preds_v2_60m.parquet')
# Check peak-EF2+ capture at Top 1% of test cones!
for tag, pdf, ycol in [('30m', p30, 'y_tor_30m'), ('60m', p60, 'y_tor_60m')]:
    thr1 = pdf['p_m4_raw'].quantile(0.99)
    s1 = pdf[pdf['p_m4_raw'] >= thr1]
    print(f'  {tag} Top-1% storm cones (n={len(s1)}): precision={s1[ycol].mean()*100:.2f}%, capture={s1[ycol].sum()}/{pdf[ycol].sum()} ({s1[ycol].sum()/pdf[ycol].sum()*100:.1f}%)')