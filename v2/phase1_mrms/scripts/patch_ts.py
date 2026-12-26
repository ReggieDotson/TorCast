from pathlib import Path

p = Path("/workspace/tornado-research/torcast_v2/scripts/step2b_extract_objects.py")
txt = p.read_text()

# 1. Fix spc_ts resolution bug (us -> s!)
assert 'spcg["ts_utc"].astype("int64") // 10**9' in txt, "spc_ts pattern not found"
txt = txt.replace(
    '_G["spc_ts"] = (spcg["ts_utc"].astype("int64") // 10**9).to_numpy()',
    '_G["spc_ts"] = spcg["ts_utc"].dt.as_unit("s").astype("int64").to_numpy()'
)
# 2. Fix Pandas4Warning
txt = txt.replace("doy = ts.dayofyear", "doy = ts.day_of_year")

# 3. Add small MRMS & PEAKS LRU cache per worker
txt = txt.replace(
    "_GLM_RAW_CACHE = {}",
    "_GLM_RAW_CACHE = {}\n_MRMS_CACHE = {}\n_PEAKS_CACHE = {}"
)
old_mrms = """def _load_mrms(path):
    if not path or not os.path.exists(path):
        return None
    a = np.load(path)["crop"][R0:R1, C0:C1]
    return np.where(a >= 3.0, a, 0.0).astype(np.float32, copy=False)"""
new_mrms = """def _load_mrms(path):
    if not path:
        return None
    if path in _MRMS_CACHE:
        return _MRMS_CACHE[path]
    if not os.path.exists(path):
        return None
    a = np.load(path)["crop"][R0:R1, C0:C1]
    a = np.where(a >= 3.0, a, 0.0).astype(np.float32, copy=False)
    if len(_MRMS_CACHE) >= 6:
        _MRMS_CACHE.pop(next(iter(_MRMS_CACHE)))
    _MRMS_CACHE[path] = a
    return a"""
assert old_mrms in txt, "old_mrms not found"
txt = txt.replace(old_mrms, new_mrms, 1)

old_pk = "prev_peaks = _detect_prev_peaks(ll_prev) if ll_prev is not None else np.zeros((0, 3), dtype=np.float32)"
new_pk = """if ll30_m30_p in _PEAKS_CACHE:
            prev_peaks = _PEAKS_CACHE[ll30_m30_p]
        elif ll_prev is not None:
            prev_peaks = _detect_prev_peaks(ll_prev)
            if len(_PEAKS_CACHE) >= 4: _PEAKS_CACHE.pop(next(iter(_PEAKS_CACHE)))
            _PEAKS_CACHE[ll30_m30_p] = prev_peaks
        else:
            prev_peaks = np.zeros((0, 3), dtype=np.float32)"""
assert old_pk in txt, "old_pk not found"
txt = txt.replace(old_pk, new_pk, 1)

# 4. Assert sanity on spc_ts epoch range
txt = txt.replace(
    'print(f"Loaded {len(spcg)} domain SPC tornadoes',
    'assert int(_G["spc_ts"].min()) > 1500000000, f"BAD spc_ts min={_G[\"spc_ts\"].min()}"\n    print(f"Loaded {len(spcg)} domain SPC tornadoes'
)
# Fix escaping in replacement
txt = txt.replace(
    '_G[\"spc_ts\"]',
    "_G['spc_ts']"
)

# 5. Pure epoch seconds for t0_s
txt = txt.replace("t0_s = ts_ns // 10**9", "t0_s = int(ts.timestamp())")
txt = txt.replace("if done % 15 == 0 or done == len(chunks):", "if done == 1 or done % 10 == 0 or done == len(chunks):")
txt = txt.replace("chunk_sz = 120", "chunk_sz = 80")
# Also guard float() / print line typo
p.write_text(txt)

# --- Patch step3a_nws_benchmark.py ---
p3 = Path("/workspace/tornado-research/torcast_v2/scripts/step3a_nws_benchmark.py")
t3 = p3.read_text()
t3 = t3.replace("int(ts.value // 10**9)", "int(ts.timestamp())")
t3 = t3.replace("int((ts - pd.Timedelta(minutes=30)).value // 10**9)", "int((ts - pd.Timedelta(minutes=30)).timestamp())")
t3 = t3.replace('spc_pts["ts_utc"].astype("int64") // 10**9', 'spc_pts["ts_utc"].dt.as_unit("s").astype("int64")')
t3 = t3.replace("int(hours[int(h)].value // 10**9)", "int(hours[int(h)].timestamp())")
t3 = t3.replace("int(s_t.value // 10**9)", "int(s_t.timestamp())")
p3.write_text(t3)

print("Successfully patched step2b and step3a!")
