import os, json, glob, numpy as np, pandas as pd, rasterio

print("=== 1. NWS WARNINGS EVENTS ===")
for p in ['/workspace/tornado-research/final_test_2024_2025/cache/nws_warnings_events_2024_2025.parquet',
          '/workspace/tornado-research/phase3/cache/nws_warnings_events_2015_2023.parquet']:
    df = pd.read_parquet(p)
    print(f"\n{os.path.basename(p)}: shape={df.shape}, cols={list(df.columns)}")
    if 'phenomena' in df.columns:
        print("  phenomena counts:", df['phenomena'].value_counts().to_dict())
    elif 'phenom' in df.columns:
        print("  phenom counts:", df['phenom'].value_counts().to_dict())
    print(df.head(2).T.to_string())

print("\n=== 2. NWS FETCH SCRIPT HEAD ===")
for s in ['/workspace/tornado-research/final_test_2024_2025/scripts/f01_fetch_nws_test.py',
          '/workspace/tornado-research/phase3/scripts/00b_fetch_nws_warnings.py']:
    if os.path.exists(s):
        print(f"--- {s} ---")
        with open(s) as f: print(''.join(f.readlines()[:50]))

print("\n=== 3. GLM FLASHES COLUMNS (inspect script + data) ===")
for s in glob.glob('/workspace/tornado-research/phase4/scripts/*glm*') + glob.glob('/workspace/tornado-research/final_test_2024_2025/scripts/*glm*'):
    print(f"--- {s} ---")
    with open(s) as f: print(''.join(f.readlines()[:60]))

z = np.load('/workspace/tornado-research/phase4/cache/glm_hours/glm_2022022305.npz')
fl = z['flashes']
print("GLM 2022022305 flashes summary:")
for i in range(fl.shape[1]):
    c = fl[:, i]
    print(f"  col {i}: min={c.min():.4g}, p50={np.median(c):.4g}, max={c.max():.4g}")
print("  sample rows:\n", fl[:5])

print("\n=== 4. MRMS FETCH SCRIPT (units & negative values) ===")
for s in glob.glob('/workspace/tornado-research/phase4/scripts/*mrms*') + glob.glob('/workspace/tornado-research/final_test_2024_2025/scripts/*mrms*'):
    if os.path.basename(s).startswith(('0', 'f')):
        print(f"--- {s} (first 45 lines) ---")
        with open(s) as f:
            txt = f.read()
        for line in txt.splitlines()[:45]:
            print(" ", line)
        if 'crop' in txt or 'scale' in txt or 'Rotation' in txt:
            print("  [grep unit/neg/crop]:")
            for i, line in enumerate(txt.splitlines()):
                if any(k in line.lower() for k in ['unit', 'scale', '1e', '1000', 'neg', 'abs', 'crop', 'lat0', 'lon0', 'missing']):
                    print(f"    L{i+1}: {line[:120]}")

print("\n=== 5. DEM & NLCD RASTERS ===")
for p in ['/workspace/tornado-research/phase1/terrain/cop_dem_90m_ms_al_tn_mosaic.tif',
          '/workspace/tornado-research/phase2/data/nlcd/nlcd_2021_imp.tif']:
    with rasterio.open(p) as src:
        print(f"{os.path.basename(p)}: shape={src.shape}, crs={src.crs}, bounds={src.bounds}, res={src.res}, dtype={src.dtypes[0]}, nodata={src.nodata}")

print("\n=== 6. SPC TORNADOES ===")
spc = pd.read_csv('/workspace/tornado-research/1950-2025_actual_tornadoes.csv')
print(f"SPC shape={spc.shape}, cols={list(spc.columns)}")
print("Years 2020-2025 counts:", spc[spc['yr']>=2020]['yr'].value_counts().sort_index().to_dict())
print(spc[spc['yr']==2025].head(3).to_string())

print("\n=== 7. MRMS TIMESTAMPS & MARCH 15 2025 ===")
p4_30 = sorted([f for f in os.listdir('/workspace/tornado-research/phase4/cache/mrms_pix') if f.startswith('MRMS_RotationTrack30min_')])
ft_30 = sorted([f for f in os.listdir('/workspace/tornado-research/final_test_2024_2025/cache/mrms_pix') if f.startswith('MRMS_RotationTrack30min_')])
from collections import Counter
print("phase4 30min by year:", sorted(Counter(f.split('_')[-1][:4] for f in p4_30).items()))
print("final_test 30min by year:", sorted(Counter(f.split('_')[-1][:4] for f in ft_30).items()))
m15 = [f for f in ft_30 if '20250315' in f]
print(f"March 15 2025 MRMS 30min ({len(m15)} files):", m15[:10], "...", m15[-5:])
print("March 15 2025 minute distribution:", Counter(f.split('-')[-1][2:4] for f in m15))
print("All final_test minute distribution:", Counter(f.split('-')[-1][2:4] for f in ft_30))
print("All phase4 minute distribution:", Counter(f.split('-')[-1][2:4] for f in p4_30))

print("\n=== 8. DOMAIN GRID & EXISTING ENV CACHES ===")
for p in ['/workspace/tornado-research/phase1/models', '/workspace/tornado-research/phase4/cache/mrms_rot_index.npz',
          '/workspace/tornado-research/final_test_2024_2025/cache/mrms_rot_index_test.npz',
          '/workspace/tornado-research/phase4/cache/srh05_hrrr_7k.npz',
          '/workspace/tornado-research/final_test_2024_2025/cache/srh05_hrrr_test.npz',
          '/workspace/tornado-research/final_test_2024_2025/cache/hrrr_features_test.npz']:
    if os.path.isfile(p) and p.endswith('.npz'):
        z = np.load(p, allow_pickle=True)
        print(f"  {os.path.basename(p)}: keys={list(z.keys())[:15]} (total {len(z.keys())})")
        for k in list(z.keys())[:6]:
            a = z[k]
            print(f"    {k}: shape={a.shape}, dtype={a.dtype}")
