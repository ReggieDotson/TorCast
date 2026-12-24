"""Fetch earlier-run (t-2h) HRRR UH & storm motion for 2024-2025 active test hours (exact parity with phase3/scripts/01_fetch_hrrr_earlier_run_uh.py)."""
import os
import importlib.util, json, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("uh", os.environ.get("TORCAST_WORKSPACE", ".") + "/phase3/scripts/01_fetch_hrrr_earlier_run_uh.py")
uh = importlib.util.module_from_spec(spec); spec.loader.exec_module(uh)

TEST_CACHE = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "final_test_2024_2025/cache"
CHUNKS = TEST_CACHE / "hrrr_uh_chunks"
CHUNKS.mkdir(parents=True, exist_ok=True)
OUT = TEST_CACHE / "hrrr_uh_earlier_run_test.npz"
N_WORKERS = 12
def _init_w(): return uh._init_worker()
def _work(t): return uh._process_hour(t)
CHUNK_SIZE = 250

def main():
    t0 = time.time()
    p1a = np.load(TEST_CACHE / "test_phase1a_2024_2025.npz")
    act_h = np.sort(p1a["test_active_global"].astype(np.int64))
    hours = pd.date_range("2015-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz="UTC")
    assert int(hours[act_h].year.min()) >= 2024 and int(hours[act_h].year.max()) <= 2025
    n_tot = len(act_h)
    n_chunks = (n_tot + CHUNK_SIZE - 1) // CHUNK_SIZE
    print(f"HRRR t-2h UH test fetch: {n_tot} hours, {n_chunks} chunks, {N_WORKERS} procs", flush=True)

    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_init_w) as ex:
        for ci in range(n_chunks):
            cp = CHUNKS / f"chunk_{ci:03d}.npz"
            if cp.exists():
                print(f"  Chunk {ci+1:2d}/{n_chunks}: CACHED", flush=True)
                continue
            tc = time.time()
            s_i, e_i = ci * CHUNK_SIZE, min(n_tot, (ci + 1) * CHUNK_SIZE)
            ts_list = [hours[int(h)].isoformat() for h in act_h[s_i:e_i]]
            res = list(ex.map(_work, ts_list))
            feat = np.stack([r[0] for r in res], axis=0).astype(np.float32)
            o25 = np.array([r[1] for r in res], dtype=bool)
            o02 = np.array([r[2] for r in res], dtype=bool)
            ost = np.array([r[3] for r in res], dtype=bool)
            oa3 = np.array([r[4] for r in res], dtype=bool)
            np.savez(cp, features=feat, ok_uh25=o25, ok_uh02=o02, ok_stm=ost, ok_all3=oa3)
            print(f"  Chunk {ci+1:2d}/{n_chunks}: uh25={o25.sum()}/{len(o25)} uh02={o02.sum()} stm={ost.sum()} in {time.time()-tc:.1f}s (total {time.time()-t0:.0f}s)", flush=True)

    parts = [np.load(CHUNKS / f"chunk_{ci:03d}.npz") for ci in range(n_chunks)]
    features = np.concatenate([p["features"] for p in parts], axis=0)
    ok_uh25 = np.concatenate([p["ok_uh25"] for p in parts])
    ok_uh02 = np.concatenate([p["ok_uh02"] for p in parts])
    ok_stm = np.concatenate([p["ok_stm"] for p in parts])
    ok_all3 = np.concatenate([p["ok_all3"] for p in parts])
    np.savez_compressed(OUT, hour_idx=act_h.astype(np.int32), features=features, ok_uh25=ok_uh25, ok_uh02=ok_uh02, ok_stm=ok_stm, ok_all3=ok_all3, feature_names=np.array(uh.FEAT_NAMES, dtype=object))
    cov = {"n_total": n_tot, "ok_uh25": int(ok_uh25.sum()), "ok_uh02": int(ok_uh02.sum()), "ok_stm": int(ok_stm.sum()), "ok_all3": int(ok_all3.sum()), "by_year": {}}
    for y in (2024, 2025):
        m = hours[act_h].year == y
        cov["by_year"][str(y)] = {"n_total": int(m.sum()), "ok_uh25": int(ok_uh25[m].sum()), "ok_uh02": int(ok_uh02[m].sum()), "ok_stm": int(ok_stm[m].sum()), "ok_all3": int(ok_all3[m].sum())}
    (TEST_CACHE / "hrrr_uh_coverage.json").write_text(json.dumps(cov, indent=2))
    print(f"DONE HRRR UH in {time.time()-t0:.0f}s -> {OUT} | {cov}", flush=True)

if __name__ == "__main__":
    main()
