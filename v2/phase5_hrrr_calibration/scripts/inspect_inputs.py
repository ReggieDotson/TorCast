import pandas as pd, numpy as np, json

df = pd.read_parquet('/workspace/tornado-research/torcast_v2_phase4/cache/fused_storms_p4.parquet')
print("Shape:", df.shape)

time_cols = [c for c in df.columns if any(k in c.lower() for k in ['time', 'ts', 'utc', 'scan', 'date', 'day', 'year', 'split'])]
print("time/split cols:", time_cols)
for c in time_cols:
    print(f"  {c}: {df[c].dtype} min={df[c].min()} max={df[c].max()} nunique={df[c].nunique()}")

env_cols = [c for c in df.columns if any(k in c.lower() for k in ['cape','cin','lcl','srh','stp','scp','rh','theta','te','dcape','pwat','shear','bwd','lr','dew','td','tmp','t2','u10','v10','hpbl','hel','gust','pres','spfh','eff_','ebwd'])]
print(f"\nenv cols ({len(env_cols)}):", sorted(env_cols))

kdp_mid_cols = [c for c in df.columns if any(k in c.lower() for k in ['kdp','mid_dv','ll_mid','dv_ratio','az_sh','sht','sh4','cc','zdr'])]
print(f"\nkdp/mid/az cols ({len(kdp_mid_cols)}):", sorted(kdp_mid_cols))

id_cols = [c for c in df.columns if any(k in c.lower() for k in ['track','obj','id','storm','cell','radar','lat','lon','y_','ef','mag','torn','dist','nlcd','imp'])]
print(f"\nid/label cols ({len(id_cols)}):", sorted(id_cols)[:60])

ts_col = 'scan_time' if 'scan_time' in df.columns else ('t_utc' if 't_utc' in df.columns else ('t_epoch' if 't_epoch' in df.columns else time_cols[0]))
print(f"\nGrouping by day/year/split using {ts_col}:")
cols_grp = [c for c in ['day','year','split'] if c in df.columns]
if cols_grp:
    g = df.groupby(cols_grp).agg(
        n=(cols_grp[0],'size'),
        t_min=(ts_col,'min'),
        t_max=(ts_col,'max'),
        lat_min=('lat','min'), lat_max=('lat','max'),
        lon_min=('lon','min'), lon_max=('lon','max'),
    ).reset_index()
    print(g.to_string())

# Print unique UTC hours needed
if 't_epoch' in df.columns:
    dt = pd.to_datetime(df['t_epoch'], unit='s', utc=True)
elif pd.api.types.is_numeric_dtype(df[ts_col]):
    dt = pd.to_datetime(df[ts_col], unit='s', utc=True)
else:
    dt = pd.to_datetime(df[ts_col], utc=True)
hrs = dt.dt.floor('h').unique()
print(f"\nTotal unique UTC hours spanned by objects: {len(hrs)}")
print("Sample hours:", sorted(hrs)[:10], "...", sorted(hrs)[-5:])
print(f"Overall bbox: lat [{df['lat'].min():.2f}, {df['lat'].max():.2f}], lon [{df['lon'].min():.2f}, {df['lon'].max():.2f}]")

# Also check dataset manifest
with open('/workspace/tornado-research/torcast_v2_phase2/cache/dataset_manifest.json') as f:
    man = json.load(f)
print("\nManifest keys:", list(man.keys())[:10])
