"""Focused, leak-free MRMS radar rotation fetch (Oct 15 2020 - Dec 31 2023; 2024-2025 LOCKED).

Selects:
  - ALL Oct 15 2020 - Dec 31 2021 active training hours in manifest (351 pos + 354 neg = 705 hrs)
  - ALL 2022-2023 active validation hours with y_1_2h > 0 (204 hrs)
  - Stratified random sample of 200 active non-y_1_2h validation hours (100 from 2022, 100 from 2023; seed=42)
    for unbiased inverse-probability-weighted validation evaluation on the active-hour population.
  - Also ensures Mar 24-25 2023 23Z/00Z/01Z Rolling Fork hours are present (saved separately if not in val sample).

Uses ProcessPoolExecutor(max_workers=8) calling 05_fetch_mrms._fetch_one (zero lookahead: [t-10min, t]).
"""
import os
import importlib, json, sys, time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, os.environ.get("TORCAST_WORKSPACE", ".") + "/phase1b/scripts")
m5 = importlib.import_module("05_fetch_mrms")

P1_DATA = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1/data"
CACHE = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1b/cache"
OUT_NPZ = CACHE / "mrms_focused_2020_2023.npz"
OUT_META = CACHE / "mrms_focused_coverage.json"
CHUNK_SIZE = 120
N_WORKERS = 8

def main():
    t0 = time.time()
    rng = np.random.default_rng(42)
    lab = np.load(P1_DATA / "labels_matrix_2015_2025.npz")
    y12 = lab["y_1_2h"]
    y16 = lab["y_1_6h"]
    man = np.load(CACHE / "active_hours_manifest.npz")
    hours_all = pd.date_range("2015-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz="UTC")
    oct20 = int(np.where(hours_all == pd.Timestamp("2020-10-15 00:00:00+00:00"))[0][0])

    tr_pos = man["tr_active_pos_hours"]
    tr_pos = tr_pos[tr_pos >= oct20].astype(np.int32)
    tr_neg = man["tr_sampled_neg_hours"]
    tr_neg = tr_neg[tr_neg >= oct20].astype(np.int32)

    val_act = man["val_active_hours"].astype(np.int32)
    val_y12_pos = val_act[y12[val_act].sum(axis=1) > 0]
    val_y12_neg = val_act[y12[val_act].sum(axis=1) == 0]
    neg_2022 = val_y12_neg[hours_all[val_y12_neg].year.to_numpy() == 2022]
    neg_2023 = val_y12_neg[hours_all[val_y12_neg].year.to_numpy() == 2023]
    val_neg_samp_2022 = np.sort(rng.choice(neg_2022, size=100, replace=False)).astype(np.int32)
    val_neg_samp_2023 = np.sort(rng.choice(neg_2023, size=100, replace=False)).astype(np.int32)
    val_neg_samp = np.sort(np.concatenate([val_neg_samp_2022, val_neg_samp_2023]))

    # Extra case-study timestamp (if not already included)
    rf_ts = [int(np.where(hours_all == pd.Timestamp(s))[0][0]) for s in [
        "2023-03-24 23:00:00+00:00", "2023-03-25 00:00:00+00:00", "2023-03-25 01:00:00+00:00"
    ]]

    all_hours = np.unique(np.concatenate([tr_pos, tr_neg, val_y12_pos, val_neg_samp, np.array(rf_ts, dtype=np.int32)]))
    assert int(hours_all[all_hours].year.max()) <= 2023, "LOCKED TEST SET VIOLATION!"

    n_tot = len(all_hours)
    n_chunks = (n_tot + CHUNK_SIZE - 1) // CHUNK_SIZE
    print(f"Focused MRMS fetch: {n_tot} hrs (tr_pos={len(tr_pos)}, tr_neg={len(tr_neg)}, val_y12_pos={len(val_y12_pos)}, val_neg_samp={len(val_neg_samp)}) | workers={N_WORKERS}", flush=True)

    cdir = CACHE / "mrms_focused_chunks"
    cdir.mkdir(parents=True, exist_ok=True)
    all_mats = np.full((n_tot, 263, m5.N_FEATS), np.nan, dtype=np.float32)
    status_all = [None] * n_tot

    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=m5._init_worker) as ex:
        for ci in range(n_chunks):
            s_i = ci * CHUNK_SIZE
            e_i = min(n_tot, s_i + CHUNK_SIZE)
            cpath = cdir / f"chunk_{ci:03d}.npz"
            if cpath.exists():
                d = np.load(cpath, allow_pickle=True)
                all_mats[s_i:e_i] = d["mats"]
                status_all[s_i:e_i] = d["statuses"].tolist()
                print(f"  Chunk {ci+1}/{n_chunks}: cached", flush=True)
                continue
            tc = time.time()
            tasks = [(li, str(hours_all[int(h)])) for li, h in enumerate(all_hours[s_i:e_i])]
            c_mats = np.full((e_i - s_i, 263, m5.N_FEATS), np.nan, dtype=np.float32)
            c_stat = ["pending"] * (e_i - s_i)
            for fut in as_completed([ex.submit(m5._fetch_one, t) for t in tasks]):
                li, mat, st = fut.result()
                c_stat[li] = st
                if mat is not None:
                    c_mats[li] = mat
            np.savez(cpath, mats=c_mats, statuses=np.array(c_stat, dtype=object))
            all_mats[s_i:e_i] = c_mats
            status_all[s_i:e_i] = c_stat
            c_ok = sum(1 for x in c_stat if x == "ok")
            dt = max(time.time() - tc, 1e-6)
            rate = (e_i - s_i) / dt
            eta = (n_tot - e_i) / max(rate, 0.1)
            print(f"  Chunk {ci+1:2d}/{n_chunks}: {e_i:4d}/{n_tot} | ok={c_ok}/{len(c_stat)} | {rate:.2f} hrs/s | ETA={eta:.0f}s", flush=True)

    ok_mask = np.array([x == "ok" for x in status_all], dtype=bool)
    np.savez(
        OUT_NPZ,
        hour_idx=all_hours.astype(np.int32),
        features=all_mats,
        ok_mask=ok_mask,
        feature_names=np.array(m5.FEAT_NAMES, dtype=object),
        tr_pos_hours=tr_pos,
        tr_neg_hours=tr_neg,
        val_y12_pos_hours=val_y12_pos,
        val_neg_samp_2022=val_neg_samp_2022,
        val_neg_samp_2023=val_neg_samp_2023,
        pop_neg_2022=np.array([len(neg_2022)], dtype=np.int32),
        pop_neg_2023=np.array([len(neg_2023)], dtype=np.int32),
        rf_case_hours=np.array(rf_ts, dtype=np.int32),
    )
    reasons = Counter(x for x in status_all if x != "ok")
    meta = {
        "total_hours": int(n_tot),
        "ok_hours": int(ok_mask.sum()),
        "coverage_pct": round(100.0 * float(ok_mask.mean()), 2),
        "train_pos_hrs": int(len(tr_pos)),
        "train_neg_hrs": int(len(tr_neg)),
        "val_y12_pos_hrs": int(len(val_y12_pos)),
        "val_neg_samp_2022": int(len(val_neg_samp_2022)),
        "val_neg_samp_2023": int(len(val_neg_samp_2023)),
        "pop_neg_2022": int(len(neg_2022)),
        "pop_neg_2023": int(len(neg_2023)),
        "missing_reasons": dict(reasons.most_common(10)),
        "elapsed_sec": round(time.time() - t0, 1),
        "feature_names": m5.FEAT_NAMES,
    }
    OUT_META.write_text(json.dumps(meta, indent=2))
    print(f"DONE in {meta['elapsed_sec']}s | ok={meta['ok_hours']}/{meta['total_hours']} ({meta['coverage_pct']}%)", flush=True)

if __name__ == "__main__":
    main()
