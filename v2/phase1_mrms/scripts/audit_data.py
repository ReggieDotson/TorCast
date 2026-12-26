import os, glob, numpy as np, pandas as pd

def inspect_mrms(path, label):
    files = sorted(os.listdir(path))
    print(f"\n=== MRMS {label} ({len(files)} files) ===")
    print("First 10:", files[:10])
    print("Last 10:", files[-10:])
    prefixes = {}
    for f in files:
        parts = f.split('_')
        p = '_'.join(parts[:-2]) if len(parts) > 2 else parts[0]
        prefixes[p] = prefixes.get(p, 0) + 1
    print("Prefixes:", prefixes)
    for p in list(prefixes.keys())[:8]:
        sample = next(f for f in files if f.startswith(p))
        fp = os.path.join(path, sample)
        sz = os.path.getsize(fp)
        if sample.endswith('.npz'):
            z = np.load(fp)
            print(f"  Sample {sample} ({sz} B): keys={list(z.keys())}")
            for k in z.keys():
                arr = z[k]
                if np.issubdtype(arr.dtype, np.number):
                    fin = arr[np.isfinite(arr)]
                    mn, mx = (float(fin.min()), float(fin.max())) if fin.size else (None, None)
                    print(f"    {k}: shape={arr.shape}, dtype={arr.dtype}, finite={fin.size}, min={mn}, max={mx}")
                else:
                    print(f"    {k}: shape={arr.shape}, dtype={arr.dtype}, val={arr}")
        elif sample.endswith('.npy'):
            arr = np.load(fp)
            fin = arr[np.isfinite(arr)]
            print(f"  Sample {sample} ({sz} B): shape={arr.shape}, dtype={arr.dtype}, finite={fin.size}, min={float(fin.min()) if fin.size else None}, max={float(fin.max()) if fin.size else None}")
        else:
            print(f"  Sample {sample} ({sz} B)")

inspect_mrms('/workspace/tornado-research/phase4/cache/mrms_pix', 'phase4')
inspect_mrms('/workspace/tornado-research/final_test_2024_2025/cache/mrms_pix', 'final_test')

def inspect_glm(path, label):
    files = sorted(os.listdir(path))
    print(f"\n=== GLM {label} ({len(files)} files) ===")
    print("First 5:", files[:5])
    print("Last 5:", files[-5:])
    sample = os.path.join(path, files[len(files)//2])
    if sample.endswith('.parquet'):
        df = pd.read_parquet(sample)
        print(f"  Sample {os.path.basename(sample)}: shape={df.shape}, cols={list(df.columns)}")
        print(df.head(3).to_string())
    elif sample.endswith('.npz'):
        z = np.load(sample)
        print(f"  Sample {os.path.basename(sample)}: keys={list(z.keys())}")
        for k in z.keys():
            arr = z[k]
            print(f"    {k}: shape={arr.shape}, dtype={arr.dtype}")
    else:
        print(f"  Sample {os.path.basename(sample)}: size={os.path.getsize(sample)} B")

inspect_glm('/workspace/tornado-research/phase4/cache/glm_hours', 'phase4')
inspect_glm('/workspace/tornado-research/final_test_2024_2025/cache/glm_hours', 'final_test')

print("\n=== EXISTING CACHE FILES ===")
for d in ['/workspace/tornado-research/phase1/terrain', '/workspace/tornado-research/phase2/data/nlcd',
          '/workspace/tornado-research/phase1/data/spc_reports', '/workspace/tornado-research/experiments/finer_grid']:
    print(f"--- {d} ---")
    for f in sorted(os.listdir(d))[:25]:
        fp = os.path.join(d, f)
        print(f"  {f} ({os.path.getsize(fp)//1024} KB)" if os.path.isfile(fp) else f"  [DIR] {f}")

print("\n=== WARNING/POLYGON FILES CHECK ===")
for root, dirs, files in os.walk('/workspace/tornado-research'):
    if 'venv' in root: continue
    for f in files:
        fl = f.lower()
        if any(w in fl for w in ['warn', 'tor_', 'poly', 'iem', 'vtec', 'wwa', 'nws']):
            print(" ", os.path.join(root, f))

print("\n=== TOP-LEVEL CACHE FILES ===")
for d in ['/workspace/tornado-research/phase1', '/workspace/tornado-research/phase4/cache', '/workspace/tornado-research/final_test_2024_2025/cache']:
    for f in sorted(os.listdir(d)):
        fp = os.path.join(d, f)
        if os.path.isfile(fp):
            print(f"  {fp} ({os.path.getsize(fp)//1024} KB)")

print("\n=== FINER GRID RESULTS ===")
for f in ['results.json', 'summary.md']:
    fp = os.path.join('/workspace/tornado-research/experiments/finer_grid', f)
    if os.path.exists(fp):
        print(f"Exists: {fp} ({os.path.getsize(fp)} B)")
