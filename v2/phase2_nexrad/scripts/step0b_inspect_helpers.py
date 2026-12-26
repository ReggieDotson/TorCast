import os, time, json, urllib.request, numpy as np, pandas as pd

# 1. Inspect torcast_v2 scripts & GLM/HRRR formats
print("=== torcast_v2 scripts ===")
print(sorted(os.listdir('/workspace/tornado-research/torcast_v2/scripts')))

glm_f = sorted(os.listdir('/workspace/tornado-research/final_test_2024_2025/cache/glm_hours'))[-10]
g = np.load('/workspace/tornado-research/final_test_2024_2025/cache/glm_hours/' + glm_f)
print("\nGLM sample:", glm_f, list(g.files), {k: (g[k].shape, str(g[k].dtype)) for k in g.files})

srh_f = '/workspace/tornado-research/final_test_2024_2025/cache/srh05_chunks/chunk_000.npz'
s = np.load(srh_f, allow_pickle=True)
print("\nSRH05 sample:", list(s.files), {k: (s[k].shape, str(s[k].dtype)) for k in s.files[:6]})

hrrr_f = '/workspace/tornado-research/final_test_2024_2025/cache/hrrr_f00_chunks/chunk_000.npz'
h = np.load(hrrr_f, allow_pickle=True)
print("\nHRRR f00 sample:", list(h.files), {k: (h[k].shape, str(h[k].dtype)) for k in h.files[:6]})

hrrr_tr = '/workspace/tornado-research/phase1b/cache/hrrr_chunks/chunk_000.npz'
ht = np.load(hrrr_tr, allow_pickle=True)
print("\nHRRR phase1b sample:", list(ht.files), {k: (ht[k].shape, str(ht[k].dtype)) for k in ht.files[:6]})

# Check storm_objects_2020_2025.parquet to find non-tornadic high-activity days + columns
objs = pd.read_parquet('/workspace/tornado-research/torcast_v2/cache/storm_objects_2020_2025.parquet', columns=['ts_utc','day_str'] if False else None)
print("\nstorm_objects cols:", len(objs.columns), list(objs.columns))

# Check which columns hold env/hrrr/srh/day/glm
print("Sample row keys with env/srh/stp:", [c for c in objs.columns if any(k in c.lower() for k in ['srh','stp','cape','cin','lcl','shr','env','glm','ts','day','date','imp','nlcd','y_','lat','lon'])])

# 2. Check non-tornadic high-rotation days in 2021-2023 and 2024-2025
spc = pd.read_parquet('/workspace/tornado-research/torcast_v2/cache/spc_domain_2020_2025.parquet')
tor_days = set(spc['date'].astype(str).str[:10])
ts_col = 'ts_utc' if 'ts_utc' in objs.columns else [c for c in objs.columns if 'ts' in c.lower()][0]
objs['date_str'] = pd.to_datetime(objs[ts_col]).dt.strftime('%Y-%m-%d')
objs['yr'] = pd.to_datetime(objs[ts_col]).dt.year
day_stats = objs.groupby(['yr','date_str']).agg(n_objs=('yr','size'), n_frames=(ts_col,'nunique')).reset_index()
day_stats['is_tor'] = day_stats['date_str'].isin(tor_days)
for lbl, yrs in [('2021-2022', [2021,2022]), ('2023', [2023]), ('2024-2025', [2024,2025])]:
    sub = day_stats[(day_stats['yr'].isin(yrs)) & (~day_stats['is_tor'])].sort_values('n_objs', ascending=False).head(10)
    print(f"\nTop NON-TORNADIC active MRMS days {lbl}:")
    print(sub.to_string(index=False))

# Check test_preds_v2_30m.parquet for Phase 1 comparison
tp = pd.read_parquet('/workspace/tornado-research/torcast_v2/cache/test_preds_v2_30m.parquet')
print("\ntest_preds_v2_30m shape:", tp.shape, "cols:", list(tp.columns)[:25])

# 3. Quick benchmark of metpy Level2File on 1 real KBMX scan from 2025-03-15
t0 = time.time()
url = 'https://unidata-nexrad-level2.s3.amazonaws.com/2025/03/15/KBMX/KBMX20250315_200000_V06'
import xml.etree.ElementTree as ET
xml_bytes = urllib.request.urlopen('https://unidata-nexrad-level2.s3.amazonaws.com/?list-type=2&prefix=2025/03/15/KBMX/KBMX20250315_20&max-keys=5').read()
root = ET.fromstring(xml_bytes)
ns = {'s3': 'http://s3.amazonaws.com/doc/2006-03-01/'}
keys = [el.text for el in root.findall('.//s3:Contents/s3:Key', ns)]
print("\nSample KBMX keys:", keys)
k = keys[0]
tmp_p = '/tmp/test_kbmx.ar2v'
urllib.request.urlretrieve('https://unidata-nexrad-level2.s3.amazonaws.com/' + k, tmp_p)
t1 = time.time()
print(f"Downloaded {k} ({os.path.getsize(tmp_p)/1e6:.2f} MB) in {t1-t0:.2f}s")

from metpy.io import Level2File
f = Level2File(tmp_p)
t2 = time.time()
print(f"Parsed Level2File in {t2-t1:.2f}s, n_sweeps={len(f.sweeps)}, vcp={f.metadata.get('vcp_pattern_number', '?') if hasattr(f,'metadata') else '?'}")
print("Station:", getattr(f, 'stid', '?'), "dt:", getattr(f, 'dt', '?'))
for i in range(min(6, len(f.sweeps))):
    sw = f.sweeps[i]
    el = sw[0][0].el_angle
    moms = list(sw[0][4].keys())
    print(f"  Sweep {i}: el={el:.2f} deg, n_rays={len(sw)}, moments={moms}")
    if b'VEL' in sw[0][4]:
        hdr, data = sw[0][4][b'VEL']
        print(f"    VEL gates={hdr.num_gates}, first={hdr.first_gate}, res={hdr.gate_width}, shape={data.shape}, nyq={getattr(sw[0][1].get(b'RAD', None), 'nyquist_vel', '?') if isinstance(sw[0][1], dict) else '?'}")
os.remove(tmp_p)
