"""Fetch HRRR wrfnat-derived 0-500 m SRH for 2024-2025 active test hours (exact parity with phase4/scripts/01_fetch_hrrr_srh05.py)."""
import os
import importlib.util, json, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("s5", os.environ.get("TORCAST_WORKSPACE", ".") + "/phase4/scripts/01_fetch_hrrr_srh05.py")
s5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s5)

TEST_CACHE = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "final_test_2024_2025/cache"
CHUNKS = TEST_CACHE / "srh05_chunks"
CHUNKS.mkdir(parents=True, exist_ok=True)
OUT = TEST_CACHE / "srh05_hrrr_test.npz"
N_WORKERS = 8
def _init_w(): return s5._init_worker()
def _work(t): return s5._process_hour(t)
CHUNK_SIZE = 250

def main():
    t0 = time.time()
    p1a = np.load(TEST_CACHE / "test_phase1a_2024_2025.npz")
    act_h = np.sort(p1a["test_active_global"].astype(np.int64))
    hours = pd.date_range("2015-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz="UTC")
    assert int(hours[act_h].year.min()) >= 2024 and int(hours[act_h].year.max()) <= 2025
    n_tot = len(act_h)
    n_chunks = (n_tot + CHUNK_SIZE - 1) // CHUNK_SIZE
    print(f"HRRR SRH05 test fetch: {n_tot} hours, {n_chunks} chunks, {N_WORKERS} procs", flush=True)

    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_init_w) as ex:
        for ci in range(n_chunks):
            cp = CHUNKS / f"chunk_{ci:03d}.npz"
            if cp.exists():
                print(f"  Chunk {ci+1:2d}/{n_chunks}: CACHED", flush=True)
                continue
            tc = time.time()
            s_i, e_i = ci * CHUNK_SIZE, min(n_tot, (ci + 1) * CHUNK_SIZE)
            m = e_i - s_i
            feats = np.full((m, 263, len(s5.FEAT_NAMES)), np.nan, dtype=np.float32)
            ok = np.zeros(m, bool); okp = np.zeros(m, bool); sbk = np.full(m, -1, np.int16)
            vals = []
            tasks = [(li, hours[int(h)].isoformat()) for li, h in enumerate(act_h[s_i:e_i])]
            for fut in as_completed([ex.submit(_work, t) for t in tasks]):
                r = fut.result()
                li = r["li"]
                if r["status"] == "ok":
                    feats[li] = r["feat"]; ok[li] = True; okp[li] = r["prev_ok"]; sbk[li] = r["src_back"]
                    vals.append(r["val"])
            np.savez(cp, features=feats, ok_mask=ok, ok_prev=okp, src_back=sbk, vals=np.array(vals, dtype=np.float64) if vals else np.zeros((0,3)))
            print(f"  Chunk {ci+1:2d}/{n_chunks}: ok={ok.sum()}/{m} prev={okp.sum()} in {time.time()-tc:.1f}s (total {time.time()-t0:.0f}s)", flush=True)

    parts = [np.load(CHUNKS / f"chunk_{ci:03d}.npz") for ci in range(n_chunks)]
    features = np.concatenate([p["features"] for p in parts], axis=0)
    ok_mask = np.concatenate([p["ok_mask"] for p in parts])
    ok_prev = np.concatenate([p["ok_prev"] for p in parts])
    src_back = np.concatenate([p["src_back"] for p in parts])
    vals_all = np.concatenate([p["vals"] for p in parts if len(p["vals"])], axis=0) if any(len(p["vals"]) for p in parts) else np.zeros((0,3))
    np.savez_compressed(OUT, hour_idx=act_h.astype(np.int32), features=features, ok_mask=ok_mask, ok_prev=ok_prev, src_back=src_back, feature_names=np.array(s5.FEAT_NAMES, dtype=object))
    cov = {"n_total": n_tot, "n_ok": int(ok_mask.sum()), "pct_ok": round(100.0 * ok_mask.mean(), 2), "pct_prev_ok": round(100.0 * ok_prev.mean(), 2),
           "srh01_vs_hlcy_corr_med": round(float(np.nanmedian(vals_all[:, 0])), 5) if len(vals_all) else None, "by_year": {}}
    for y in (2024, 2025):
        m = hours[act_h].year == y
        cov["by_year"][str(y)] = {"n_total": int(m.sum()), "n_ok": int(ok_mask[m].sum()), "pct_ok": round(100.0 * ok_mask[m].mean(), 2)}
    (TEST_CACHE / "srh05_coverage.json").write_text(json.dumps(cov, indent=2))
    print(f"DONE SRH05 in {time.time()-t0:.0f}s -> {OUT} | {cov}", flush=True)

if __name__ == "__main__":
    main()
