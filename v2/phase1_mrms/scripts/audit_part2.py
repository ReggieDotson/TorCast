import os, glob, numpy as np, pandas as pd, rasterio
from collections import Counter

z = np.load('/workspace/tornado-research/phase4/cache/glm_hours/glm_2022022305.npz')
fl = z['flashes']
print("GLM 2022022305 flashes:")
for i in range(fl.shape[1]):
    c = fl[:, i]
    print(f"  col {i}: min={c.min():.4g}, p50={np.median(c):.4g}, max={c.max():.4g}")
print("  sample rows:", fl[:5].tolist())

for d in ['/workspace/tornado-research/phase4/scripts', '/workspace/tornado-research/final_test_2024_2025/scripts',
          '/workspace/tornado-research/phase3/scripts']:
    print(f"\n{d}:", sorted(os.listdir(d)))

print("\n=== DEM & NLCD ===")
for p in ['/workspace/tornado-research/phase1/terrain/cop_dem_90m_ms_al_tn_mosaic.tif',
          '/workspace/tornado-research/phase2/data/nlcd/nlcd_2021_imp.tif']:
    with rasterio.open(p) as src:
        print(f"{os.path.basename(p)}: shape={src.shape}, crs={src.crs}, bounds={src.bounds}, res={src.res}, dtype={src.dtypes[0]}, nodata={src.nodata}")

print("\n=== MRMS TIMESTAMPS ===")
p4_30 = sorted([f for f in os.listdir('/workspace/tornado-research/phase4/cache/mrms_pix') if f.startswith('MRMS_RotationTrack30min_')])
ft_30 = sorted([f for f in os.listdir('/workspace/tornado-research/final_test_2024_2025/cache/mrms_pix') if f.startswith('MRMS_RotationTrack30min_')])
print("phase4 30min by year:", sorted(Counter(f.split('_')[-1][:4] for f in p4_30).items()))
print("final_test 30min by year:", sorted(Counter(f.split('_')[-1][:4] for f in ft_30).items()))
print("phase4 minute dist:", Counter(f.split('-')[-1][2:4] for f in p4_30))
print("final_test minute dist:", Counter(f.split('-')[-1][2:4] for f in ft_30))
m15 = [f for f in ft_30 if '20250315' in f]
print(f"March 15 2025 MRMS 30min ({len(m15)}):", m15[:6], "...", m15[-6:])

print("\n=== GRID CELLS & DOMAIN ===")
g = pd.read_parquet('/workspace/tornado-research/phase1/data/grid_cells.parquet')
print("grid_cells shape:", g.shape, "cols:", list(g.columns))
print("lat range:", g['lat'].min() if 'lat' in g else None, g['lat'].max() if 'lat' in g else None)
print("lon range:", g['lon'].min() if 'lon' in g else None, g['lon'].max() if 'lon' in g else None)
print(g.head(3).to_string())

print("\n=== MRMS ROT VALUES CHECK (10 random files) ===")
for f in ft_30[::700][:6]:
    arr = np.load(os.path.join('/workspace/tornado-research/final_test_2024_2025/cache/mrms_pix', f))['crop']
    pos = arr[arr > 0]
    neg = arr[arr < 0]
    print(f"  {f}: min={arr.min():.1f}, max={arr.max():.1f}, n>0={pos.size}, n>=3={(arr>=3).sum()}, n>=5={(arr>=5).sum()}, n>=8={(arr>=8).sum()}, n>=10={(arr>=10).sum()}, n<0={neg.size}")

for f in p4_30[::1000][:5]:
    arr = np.load(os.path.join('/workspace/tornado-research/phase4/cache/mrms_pix', f))['crop']
    print(f"  {f}: min={arr.min():.1f}, max={arr.max():.1f}, n>=3={(arr>=3).sum()}, n>=5={(arr>=5).sum()}, n>=8={(arr>=8).sum()}, n>=10={(arr>=10).sum()}, n<0={(arr<0).sum()}")

print("\n=== SPC 2020-2025 ===")
spc = pd.read_csv('/workspace/tornado-research/1950-2025_actual_tornadoes.csv', low_memory=False)
print("cols:", list(spc.columns))
print("counts 2020-2025:", spc[spc['yr']>=2020]['yr'].value_counts().sort_index().to_dict())
print("sample timezone tz values:", spc[spc['yr']>=2020]['tz'].value_counts().to_dict())
print("m15 2025 SPC in MS/AL/TN:", len(spc[(spc['yr']==2025)&(spc['mo']==3)&(spc['dy']==15)&(spc['st'].isin(['MS','AL','TN']))]))
print(spc[(spc['yr']==2025)&(spc['mo']==3)&(spc['dy']==15)&(spc['st'].isin(['MS','AL','TN']))][['date','time','tz','st','mag','slat','slon','elat','elon','len','wid']].head(10).to_string())

print("\n=== ENV CACHE FEATURE NAMES ===")
srh = np.load('/workspace/tornado-research/final_test_2024_2025/cache/srh05_hrrr_test.npz', allow_pickle=True)
print("srh05 names:", list(srh['feature_names']))
hf = np.load('/workspace/tornado-research/final_test_2024_2025/cache/hrrr_features_test.npz', allow_pickle=True)
print("hrrr_features_test names (first 40):", list(hf['feature_names'])[:40])
print("hrrr_features_test names (rest):", list(hf['feature_names'])[40:])
