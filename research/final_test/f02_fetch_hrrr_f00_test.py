"""Fetch HRRR F00 features for 2024-2025 active test hours (exact parity with phase1b/scripts/04_fetch_hrrr_fast.py)."""
import os
import importlib.util, json, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("hf", os.environ.get("TORCAST_WORKSPACE", ".") + "/phase1b/scripts/04_fetch_hrrr_fast.py")
hf = importlib.util.module_from_spec(spec); spec.loader.exec_module(hf)

TEST_CACHE = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "final_test_2024_2025/cache"
CHUNKS = TEST_CACHE / "hrrr_f00_chunks"
CHUNKS.mkdir(parents=True, exist_ok=True)
OUT = TEST_CACHE / "hrrr_features_test.npz"
N_WORKERS = 12
def _init_w(): return hf._init_worker()
def _work(t): return hf._fetch_one(t)
CHUNK_SIZE = 250

def main():
    t0 = time.time()
    p1a = np.load(TEST_CACHE / "test_phase1a_2024_2025.npz")
    act_h = np.sort(p1a["test_active_global"].astype(np.int64))
    hours = pd.date_range("2015-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz="UTC")
    assert int(hours[act_h].year.min()) >= 2024 and int(hours[act_h].year.max()) <= 2025
    n_tot = len(act_h)
    n_chunks = (n_tot + CHUNK_SIZE - 1) // CHUNK_SIZE
    print(f"HRRR F00 test fetch: {n_tot} hours, {n_chunks} chunks, {N_WORKERS} procs", flush=True)

    all_mats = np.full((n_tot, 263, hf.N_FEATS), np.nan, dtype=np.float32)
    status_all = ["pending"] * n_tot
    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_init_w) as ex:
        for ci in range(n_chunks):
            s_i, e_i = ci * CHUNK_SIZE, min(n_tot, (ci + 1) * CHUNK_SIZE)
            cp = CHUNKS / f"chunk_{ci:03d}.npz"
            if cp.exists():
                d = np.load(cp, allow_pickle=True)
                all_mats[s_i:e_i] = d["mats"]
                st = d["statuses"].tolist()
                status_all[s_i:e_i] = st
                print(f"  Chunk {ci+1:2d}/{n_chunks}: CACHED ({sum(x=='ok' for x in st)}/{len(st)} ok)", flush=True)
                continue
            tc = time.time()
            tasks = [(li, hours[int(h)].strftime("%Y%m%d"), hours[int(h)].strftime("%H")) for li, h in enumerate(act_h[s_i:e_i])]
            c_mats = np.full((e_i - s_i, 263, hf.N_FEATS), np.nan, dtype=np.float32)
            c_stat = ["pending"] * (e_i - s_i)
            for fut in as_completed([ex.submit(_work, t) for t in tasks]):
                li, mat, st = fut.result()
                c_stat[li] = st
                if mat is not None:
                    c_mats[li] = mat
            np.savez(cp, mats=c_mats, statuses=np.array(c_stat, dtype=object))
            all_mats[s_i:e_i] = c_mats
            status_all[s_i:e_i] = c_stat
            print(f"  Chunk {ci+1:2d}/{n_chunks}: {sum(x=='ok' for x in c_stat)}/{len(c_stat)} ok in {time.time()-tc:.1f}s (total {time.time()-t0:.0f}s)", flush=True)

    ok_mask = np.array([s == "ok" for s in status_all], dtype=bool)
    np.savez_compressed(OUT, hour_idx=act_h.astype(np.int32), features=all_mats, ok_mask=ok_mask, feature_names=np.array(hf.FEAT_NAMES, dtype=object))
    cov = {"n_total": n_tot, "n_ok": int(ok_mask.sum()), "pct_ok": round(100.0 * ok_mask.mean(), 2), "by_year": {}}
    for y in (2024, 2025):
        m = hours[act_h].year == y
        cov["by_year"][str(y)] = {"n_total": int(m.sum()), "n_ok": int(ok_mask[m].sum()), "pct_ok": round(100.0 * ok_mask[m].mean(), 2)}
    (TEST_CACHE / "hrrr_f00_coverage.json").write_text(json.dumps(cov, indent=2))
    print(f"DONE HRRR F00 in {time.time()-t0:.0f}s -> {OUT} | {cov}", flush=True)

if __name__ == "__main__":
    main()
