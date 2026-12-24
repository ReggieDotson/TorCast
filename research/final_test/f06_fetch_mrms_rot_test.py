"""Fetch MRMS Doppler rotation tracks for 2024-2025 active test hours (exact parity with phase4/scripts/03a_fetch_mrms_rotation.py)."""
import os
import importlib.util, json, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("mr", os.environ.get("TORCAST_WORKSPACE", ".") + "/phase4/scripts/03a_fetch_mrms_rotation.py")
mr = importlib.util.module_from_spec(spec); spec.loader.exec_module(mr)

TEST_CACHE = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "final_test_2024_2025/cache"
PDIR = TEST_CACHE / "mrms_pix"
PDIR.mkdir(parents=True, exist_ok=True)
CHUNKS = TEST_CACHE / "mrms_chunks"
CHUNKS.mkdir(parents=True, exist_ok=True)
# Redirect MRMS pixel cache into final_test_2024_2025/cache/mrms_pix
mr.PDIR = PDIR

N_WORKERS = 8
def _init_w(): return mr._init()
def _work(t): return mr._one(t)
CHUNK = 200

def main():
    t0 = time.time()
    p1a = np.load(TEST_CACHE / "test_phase1a_2024_2025.npz")
    sel = np.sort(p1a["test_active_global"].astype(np.int64))
    hours = pd.date_range("2015-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz="UTC")
    assert int(hours[sel].year.min()) >= 2024 and int(hours[sel].year.max()) <= 2025
    nch = (len(sel) + CHUNK - 1) // CHUNK
    print(f"MRMS rotation test fetch: {len(sel)} active hours, {nch} chunks, {N_WORKERS} procs", flush=True)
    tot_b = 0
    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_init_w) as ex:
        for ci in range(nch):
            cp = CHUNKS / f"chunk_{ci:03d}.json"
            if cp.exists():
                print(f"  MRMS chunk {ci+1:2d}/{nch}: CACHED", flush=True)
                continue
            tc = time.time()
            s, e = ci * CHUNK, min(len(sel), (ci + 1) * CHUNK)
            tasks = [(li, hours[int(h)].isoformat()) for li, h in enumerate(sel[s:e])]
            out = [None] * len(tasks)
            cb = 0
            for fut in as_completed([ex.submit(_work, t) for t in tasks]):
                r = fut.result()
                out[r["li"]] = r["slots"]
                cb += r["bytes"]
            cp.write_text(json.dumps(out))
            tot_b += cb
            ok_ll60 = sum(1 for x in out if x.get("ll60_t") is not None)
            print(f"  MRMS chunk {ci+1:2d}/{nch}: ll60={ok_ll60}/{len(out)} +{cb/1e6:.1f}MB in {time.time()-tc:.1f}s (total {time.time()-t0:.0f}s)", flush=True)

    table = {n: [] for n, _, _ in mr.SLOTS}
    for ci in range(nch):
        rows = json.loads((CHUNKS / f"chunk_{ci:03d}.json").read_text())
        for r in rows:
            for n, _, _ in mr.SLOTS:
                table[n].append(r.get(n))
    np.savez_compressed(TEST_CACHE / "mrms_rot_index_test.npz", hour_idx=sel.astype(np.int32),
                        **{n: np.array([x or "" for x in v], dtype=object) for n, v in table.items()})
    cov = {"n_total": len(sel), "slots": {n: int(sum(1 for x in v if x)) for n, v in table.items()}, "by_year": {}}
    for y in (2024, 2025):
        m = hours[sel].year == y
        cov["by_year"][str(y)] = {"n_total": int(m.sum()), "ll60_ok": int(sum(1 for i, x in enumerate(table["ll60_t"]) if m[i] and x))}
    (TEST_CACHE / "mrms_rot_coverage.json").write_text(json.dumps(cov, indent=2))
    print(f"DONE MRMS in {time.time()-t0:.0f}s | {cov}", flush=True)

if __name__ == "__main__":
    main()
