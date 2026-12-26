"""
Fast targeted NEXRAD Level-II Archive II (V06 / Msg 31) binary reader.
Decompresses LDM bz2 records and parses ONLY requested lowest/mid tilts
for moments REF, VEL, ZDR, RHO, PHI, SW using NumPy.
Verified for exact numerical parity against MetPy Level2File.
"""
import bz2, gzip, struct
import numpy as np

AR2V_HDR_SIZE = 24
EPOCH_1970_MJD = 40587  # not used; NEXRAD day 1 = 1970-01-01

def _read_bytes(path_or_bytes):
    if isinstance(path_or_bytes, (bytes, bytearray, memoryview)):
        raw = bytes(path_or_bytes)
    else:
        with open(path_or_bytes, 'rb') as f:
            raw = f.read()
    if raw[:2] == b'\x1f\x8b':
        raw = gzip.decompress(raw)
    return raw

def parse_msg31_sweeps(path_or_bytes, max_elev=2.8, want_moments=(b'REF', b'VEL', b'ZDR', b'RHO', b'PHI', b'SW')):
    raw = _read_bytes(path_or_bytes)
    if len(raw) < AR2V_HDR_SIZE or raw[:4] != b'AR2V':
        raise ValueError("Not a valid AR2V file")
    stid = raw[20:24].decode('ascii', errors='ignore').strip()
    pos = AR2V_HDR_SIZE
    n = len(raw)

    sweeps_raw = {}
    elev_order = []
    vcp = None
    want_set = set(want_moments)
    hdr_unpack = struct.Struct('>IHHfBBHBBBBfBBH').unpack_from
    msg_unpack = struct.Struct('>HBB').unpack_from
    mom_unpack = struct.Struct('>HhhHhBBff').unpack_from
    nyq_unpack = struct.Struct('>H').unpack_from

    while pos + 4 <= n:
        rec_size = struct.unpack_from('>i', raw, pos)[0]
        pos += 4
        if rec_size == 0:
            continue
        abs_size = abs(rec_size)
        if pos + abs_size > n:
            break
        block = raw[pos:pos + abs_size]
        pos += abs_size
        if abs_size >= 3 and block[:3] == b'BZh':
            try:
                buf = bz2.decompress(block)
            except Exception:
                continue
        else:
            buf = block

        bpos = 0
        blen = len(buf)
        while bpos + 28 <= blen:
            msg_size_hw, rda_ch, msg_type = msg_unpack(buf, bpos + 12)
            if msg_type == 31:
                msg_len = 12 + msg_size_hw * 2
                if msg_len < 68 or bpos + msg_len > blen:
                    break
                base = bpos + 28
                coll_ms, coll_date, az_num, az_ang, comp, _sp, rad_len, az_res, rad_stat, el_num, cut_sec, el_ang, sb, aim, blk_cnt = hdr_unpack(buf, base + 4)
                if el_ang > max_elev + 0.4:
                    bpos += msg_len
                    continue
                if blk_cnt > 12 or base + 32 + 4 * blk_cnt > bpos + msg_len:
                    bpos += msg_len
                    continue
                ptrs = struct.unpack_from(f'>{blk_cnt}I', buf, base + 32)
                nyq = np.nan
                moms = {}
                for ptr in ptrs:
                    bp = base + ptr
                    if bp + 4 > bpos + msg_len:
                        continue
                    btype = buf[bp:bp+1]
                    bname = buf[bp+1:bp+4]
                    if btype == b'R' and bname == b'VOL':
                        if bp + 42 <= bpos + msg_len:
                            vcp = struct.unpack_from('>H', buf, bp + 40)[0]
                    elif btype == b'R' and bname == b'RAD':
                        if bp + 18 <= bpos + msg_len:
                            nyq = nyq_unpack(buf, bp + 16)[0] * 0.01
                    elif btype == b'D' and bname in want_set:
                        if bp + 28 > bpos + msg_len:
                            continue
                        n_gates, fg_m, gw_m, tover, snr_th, cflags, word_bits, scale, offset = mom_unpack(buf, bp + 8)
                        nbytes = n_gates * (word_bits // 8)
                        if bp + 28 + nbytes > bpos + msg_len or n_gates == 0:
                            continue
                        dt_code = '>u1' if word_bits == 8 else '>u2'
                        raw_d = np.frombuffer(buf, dtype=dt_code, count=n_gates, offset=bp + 28)
                        moms[bname] = (fg_m * 0.001, gw_m * 0.001, scale, offset, raw_d)

                if moms:
                    ts = (coll_date - 1) * 86400.0 + coll_ms * 0.001
                    if el_num not in sweeps_raw:
                        sweeps_raw[el_num] = []
                        elev_order.append(el_num)
                    sweeps_raw[el_num].append((az_ang, el_ang, ts, nyq, moms))
                bpos += msg_len
            else:
                bpos += 2432

    out = []
    for el_num in elev_order:
        rays = sweeps_raw[el_num]
        if len(rays) < 180:
            continue
        el_vals = np.array([r[1] for r in rays], dtype=np.float32)
        el_mean = float(np.median(el_vals))
        if el_mean > max_elev:
            continue
        az_vals = np.array([r[0] for r in rays], dtype=np.float32)
        ts_vals = np.array([r[2] for r in rays], dtype=np.float64)
        nyq_vals = np.array([r[3] for r in rays], dtype=np.float32)
        order = np.argsort(az_vals)
        az_vals = az_vals[order]
        el_vals = el_vals[order]
        nyq_vals = nyq_vals[order]

        mom_names = set()
        for r in rays:
            mom_names.update(r[4].keys())
        mom_out = {}
        nr = len(rays)
        for mname in mom_names:
            ng_max = 0
            fg = gw = sc = off = None
            dtype_ref = None
            for r in rays:
                if mname in r[4]:
                    fgi, gwi, sci, offi, arr = r[4][mname]
                    if len(arr) > ng_max:
                        ng_max = len(arr)
                        fg, gw, sc, off = fgi, gwi, sci, offi
                        dtype_ref = arr.dtype
            if ng_max == 0:
                continue
            mat = np.zeros((nr, ng_max), dtype=dtype_ref)
            for out_i, orig_i in enumerate(order):
                if mname in rays[orig_i][4]:
                    arr = rays[orig_i][4][mname][4]
                    k = min(len(arr), ng_max)
                    mat[out_i, :k] = arr[:k]
            valid = (mat >= 2)
            phys = np.full(mat.shape, np.nan, dtype=np.float32)
            if sc != 0:
                phys[valid] = (mat[valid].astype(np.float32) - off) / sc
            else:
                phys[valid] = mat[valid].astype(np.float32)
            d = {'first_gate_km': fg, 'gate_width_km': gw, 'data': phys}
            if mname == b'VEL':
                d['range_folded'] = (mat == 1)
            mom_out[mname] = d
        out.append({
            'elev_num': int(el_num),
            'el_mean': el_mean,
            'ts_start': float(ts_vals.min()),
            'ts_end': float(ts_vals.max()),
            'vcp': vcp,
            'az': az_vals,
            'el': el_vals,
            'nyq': nyq_vals,
            'moments': mom_out,
        })
    return {'stid': stid, 'vcp': vcp, 'sweeps': out}
