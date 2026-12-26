import json, math, numpy as np, pandas as pd
from pathlib import Path
from collections import Counter

CACHE_P2 = Path('/workspace/tornado-research/torcast_v2_phase2/cache')
man = json.loads((CACHE_P2 / 'dataset_manifest.json').read_text())
hrs = set()
for w in man['windows']:
    if w['split'] == 'test':
        t0 = pd.Timestamp(f"{w['day']} {w['hr_start']:02d}:00:00", tz='UTC')
        t1 = pd.Timestamp(f"{w['day']} {w['hr_end']:02d}:00:00", tz='UTC') if w['hr_end'] < 24 else (pd.Timestamp(w['day'], tz='UTC') + pd.Timedelta(days=1))
        c = t0
        while c < t1:
            hrs.add(c)
            c += pd.Timedelta(hours=1)
print("Unique test monitored hours:", len(hrs))
print("Manifest split x is_tor_day:", Counter((w['split'], w.get('is_tor_day', True)) for w in man['windows']))
print("Test non-tor windows:", [(w['day'], w['radar'], w['hr_start'], w['hr_end']) for w in man['windows'] if w['split']=='test' and not w.get('is_tor_day', True)])
print("Train days:", len(set(w['day'] for w in man['windows'] if w['split']=='train')), "non-tor:", sorted(set(w['day'] for w in man['windows'] if w['split']=='train' and not w.get('is_tor_day', True))))
print("Val days:", len(set(w['day'] for w in man['windows'] if w['split']=='val')), "non-tor:", sorted(set(w['day'] for w in man['windows'] if w['split']=='val' and not w.get('is_tor_day', True))))
print("Test days:", len(set(w['day'] for w in man['windows'] if w['split']=='test')), "non-tor:", sorted(set(w['day'] for w in man['windows'] if w['split']=='test' and not w.get('is_tor_day', True))))

# Also test what happened when dropping GLM (diagnostic only? No, read-only diagnosis on existing results)
res = json.loads(Path('/workspace/tornado-research/torcast_v2_phase2/results.json').read_text())
p2 = pd.read_parquet(CACHE_P2 / 'test_preds_p2.parquet')
tt = pd.read_parquet(CACHE_P2 / 'test_tornadoes_p2.parquet')
tt['ts_utc'] = pd.to_datetime(tt['ts_utc'], utc=True)
tt['t0_s'] = tt['ts_utc'].dt.as_unit('s').astype('int64')

thr_any30 = res['head_to_head']['y_any30_m6']['max_csi']['thr']
thr_pre30 = res['head_to_head']['y_pre30_m6']['max_csi']['thr']

nt = p2[~p2['is_tor_day']]
print(f"\nNon-tornadic test days rows={len(nt):,}, unique tracks={nt['track_id'].nunique():,}")
for day, g in nt.groupby('day'):
    n_pre = int((g['p_y_pre30_m6_iso'] >= thr_pre30).sum())
    n_any = int((g['p_y_any30_m6_iso'] >= thr_any30).sum())
    tr_any = g.loc[g['p_y_any30_m6_iso'] >= thr_any30, 'track_id'].nunique()
    print(f"  {day}: rows={len(g):5d}, cones>=thr_pre30={n_pre:3d}, cones>=thr_any30={n_any:3d} ({tr_any:2d} tracks)")

tot_any_cones = int((p2['p_y_any30_m6_iso'] >= thr_any30).sum())
nt_any_cones = int((nt['p_y_any30_m6_iso'] >= thr_any30).sum())
tot_pre_cones = int((p2['p_y_pre30_m6_iso'] >= thr_pre30).sum())
nt_pre_cones = int((nt['p_y_pre30_m6_iso'] >= thr_pre30).sum())
print(f"  Share of y_any30 MaxCSI cones on non-tor days: {nt_any_cones}/{tot_any_cones} ({100*nt_any_cones/max(tot_any_cones,1):.1f}%)")
print(f"  Share of y_pre30 MaxCSI cones on non-tor days: {nt_pre_cones}/{tot_pre_cones} ({100*nt_pre_cones/max(tot_pre_cones,1):.1f}%)")

# Per-tornado proxy diagnosis at y_any30 MaxCSI and y_pre30 MaxCSI
te_ts = p2['ts_utc_s'].to_numpy()
te_la = p2['lat'].to_numpy()
te_lo = p2['lon'].to_numpy()
te_p = p2['p_y_any30_m6_iso'].to_numpy()
te_pp = p2['p_y_pre30_m6_iso'].to_numpy()
te_dist = p2['dist_km'].to_numpy()
te_dv = p2['dv_g2g'].to_numpy()
te_mdv = p2['mid_dv_max'].to_numpy()
te_bh = p2['beam_ht_km'].to_numpy()

rows = []
for tr in tt.itertuples():
    m = (te_ts >= tr.t0_s - 1800) & (te_ts <= tr.t0_s + 300)
    if not m.any():
        rows.append((tr.tor_id, tr.mag, str(tr.date), 999, 0, 0, 999, 0, 0, 999))
        continue
    dx = (tr.slon - te_lo[m]) * 111.32 * math.cos(math.radians(tr.slat))
    dy = (tr.slat - te_la[m]) * 111.132
    d = np.hypot(dx, dy)
    near = d <= 15.0
    if near.any():
        mp = float(te_p[m][near].max())
        mpp = float(te_pp[m][near].max())
        bi = int(np.argmax(te_p[m][near]))
        rdist = float(te_dist[m][near][bi])
        dv = float(te_dv[m][near][bi])
        mdv = float(te_mdv[m][near][bi])
        bh = float(te_bh[m][near][bi])
        md = float(d[near].min())
    else:
        mp = mpp = 0.0; rdist = 999.0; dv = mdv = 0.0; bh = 999.0; md = float(d.min())
    rows.append((tr.tor_id, tr.mag, str(tr.date), md, mp, mpp, rdist, dv, mdv, bh))
tdf = pd.DataFrame(rows, columns=['tor_id','mag','date','min_d','max_p_any30','max_p_pre30','radar_dist_km','dv_g2g','mid_dv_max','beam_ht_km'])
for lbl, col, thr in [('y_any30 MaxCSI', 'max_p_any30', thr_any30), ('y_pre30 MaxCSI', 'max_p_pre30', thr_pre30)]:
    missed = tdf[tdf[col] < thr]
    hit = tdf[tdf[col] >= thr]
    print(f"\nObject-level (<=15 km, [-30m,+5m]) diagnosis [{lbl}, thr={thr:.4f}]:")
    print(f"  Hit: {len(hit)} | Missed: {len(missed)}")
    print(f"  Missed by EF: {missed['mag'].value_counts().sort_index().to_dict()}")
    print(f"  Hit by EF:    {hit['mag'].value_counts().sort_index().to_dict()}")
    print(f"  Missed no couplet <=15km: {(missed['min_d'] > 15).sum()}")
    print(f"  Missed radar_dist_km med={missed[missed['radar_dist_km']<500]['radar_dist_km'].median():.1f} vs Hit={hit['radar_dist_km'].median():.1f}")
    print(f"  Missed beam_ht_km med={missed[missed['beam_ht_km']<500]['beam_ht_km'].median():.2f} vs Hit={hit['beam_ht_km'].median():.2f}")
    print(f"  Missed dv_g2g med={missed['dv_g2g'].median():.1f} vs Hit={hit['dv_g2g'].median():.1f}")
    print(f"  Missed mid_dv_max med={missed['mid_dv_max'].median():.1f} vs Hit={hit['mid_dv_max'].median():.1f}")
    print(f"  Missed dates top: {missed['date'].value_counts().head(8).to_dict()}")

# EF2+ misses at y_any30 MaxCSI
ef2_m = tdf[(tdf['mag'] >= 2) & (tdf['max_p_any30'] < thr_any30)]
print(f"\nEF2+ misses (proxy <=15km): {len(ef2_m)}")
if len(ef2_m):
    print(ef2_m.to_string(index=False))

# Check GLM feature distribution drift across train/val/test
full = pd.read_parquet(CACHE_P2 / 'tracked_couplets_p2.parquet', columns=['split','glm_area_mean14','glm_cnt2_18','glm_cnt14_30','glm_avail','mid_dv_max','dv_g2g','y_pre30'])
print("\nGLM & key radar feature distribution by split (median / p90):")
for c in ['glm_area_mean14','glm_cnt2_18','glm_cnt14_30','mid_dv_max','dv_g2g']:
    s = {sp: (round(float(np.nanmedian(g[c])),2), round(float(np.nanpercentile(g[c],90)),2)) for sp, g in full.groupby('split')}
    print(f"  {c:16s}: {s}")

# Check exact episode-level missed EF2+ from results.json if stored
print("\nExact episode-level y_any30 MaxCSI metrics:")
mc = res['head_to_head']['y_any30_m6']['max_csi']
print("  n_tor missed EF2:", 30 - round(mc['pod_ef2']*30), "of 30")
print("  n_episodes:", mc['n_episodes'], "verified_pt:", mc['n_ep_verified_pt'], "verified_trk:", mc['n_ep_verified_trk'])
print("\nExact episode-level y_pre30 MaxCSI metrics:")
mc2 = res['head_to_head']['y_pre30_m6']['max_csi']
print("  n_episodes:", mc2['n_episodes'], "verified_pt:", mc2['n_ep_verified_pt'], "verified_trk:", mc2['n_ep_verified_trk'])
print("\nExact episode-level y_pre45 MaxCSI metrics:")
mc3 = res['head_to_head']['y_pre45_m6']['max_csi']
print("  n_episodes:", mc3['n_episodes'], "verified_pt:", mc3['n_ep_verified_pt'], "verified_trk:", mc3['n_ep_verified_trk'])
print("\nExact Phase 1 MaxCSI on same 205:")
print(" ", json.dumps(res['phase1_same_205']['max_csi']))
print("Exact Phase 1 Matched Area on same 205:")
print(" ", json.dumps(res['phase1_same_205']['matched_area']))
