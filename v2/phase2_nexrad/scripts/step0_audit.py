import os, json, pandas as pd, numpy as np

spc = pd.read_parquet('/workspace/tornado-research/torcast_v2/cache/spc_domain_2020_2025.parquet')
print("SPC shape:", spc.shape)
print("SPC cols:", list(spc.columns))
print("SPC sample:", spc.head(2).to_dict(orient='records'))
yr_col = 'yr' if 'yr' in spc.columns else ('year' if 'year' in spc.columns else spc.columns[0])
print("SPC years:\n", spc[yr_col].value_counts().sort_index().to_string())

nws = pd.read_parquet('/workspace/tornado-research/torcast_v2/cache/nws_tor_polygons_2024_2025.parquet')
print("\nNWS shape:", nws.shape)
print("NWS cols:", list(nws.columns))
print("NWS sample:", nws.drop(columns=['geometry'], errors='ignore').head(2).to_dict(orient='records'))

terr = np.load('/workspace/tornado-research/torcast_v2/cache/terrain_mrms_grid.npz')
print("\nTerrain keys:", list(terr.keys()), {k: (terr[k].shape, str(terr[k].dtype)) for k in terr.files})

for d in [
    '/workspace/tornado-research/phase4/cache/glm_hours',
    '/workspace/tornado-research/final_test_2024_2025/cache/glm_hours',
    '/workspace/tornado-research/final_test_2024_2025/cache/hrrr_f00_chunks',
    '/workspace/tornado-research/final_test_2024_2025/cache/srh05_chunks',
    '/workspace/tornado-research/phase4/cache/srh05_chunks',
    '/workspace/tornado-research/phase1b/cache/hrrr_chunks',
    '/workspace/tornado-research/phase2/cache',
    '/workspace/tornado-research/phase2/data/nlcd',
    '/workspace/tornado-research/phase3/cache/hrrr_uh_chunks',
]:
    if os.path.isdir(d):
        files = sorted(os.listdir(d))
        print(f"{d}: {len(files)} files, sample: {files[:3]} ... {files[-2:] if len(files)>3 else []}")
    else:
        print(f"{d}: MISSING")

# Check dates / top tornado days
dt_col = 't_start_utc' if 't_start_utc' in spc.columns else ('dt_utc' if 'dt_utc' in spc.columns else 'date')
print("\ndt_col used:", dt_col)
spc['date_str'] = spc['date'].astype(str).str[:10] if 'date' in spc.columns else spc[dt_col].astype(str).str[:10]
mag_col = 'mag' if 'mag' in spc.columns else 'ef'
for label, yrs in [('2021-2022', [2021,2022]), ('2023', [2023]), ('2024-2025', [2024,2025])]:
    sub = spc[spc[yr_col].isin(yrs)]
    top = sub.groupby('date_str').agg(
        n=(yr_col,'size'),
        ef_max=(mag_col,'max'),
        ef1=(mag_col, lambda s: int((s>=1).sum())),
        ef2=(mag_col, lambda s: int((s>=2).sum())),
    ).sort_values(['n','ef2'], ascending=False).head(18)
    print(f"\nTop {label} tornado days (total={len(sub)}, unique_days={sub['date_str'].nunique()}):")
    print(top.to_string())

# Also check if we have tornado time range (UTC) for top days
print("\nCheck torcast_v2/cache/nws_benchmark_2024_2025.json:")
with open('/workspace/tornado-research/torcast_v2/cache/nws_benchmark_2024_2025.json') as f:
    print(f.read()[:2000])
