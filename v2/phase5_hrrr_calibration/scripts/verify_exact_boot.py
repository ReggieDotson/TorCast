import json, numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

df = pd.read_parquet('/workspace/tornado-research/torcast_v2_phase5/cache/fused_storms_p5.parquet', columns=['split','day','y_any30','y_pre30','y_pre45'])
te = df[df['split']=='test'].reset_index(drop=True)
days = te['day'].to_numpy()
udays, dc = np.unique(days, return_inverse=True)
nd = len(udays)
p3z = np.load('/workspace/tornado-research/torcast_v2_phase3/cache/preds_p3.npz')
p5z = np.load('/workspace/tornado-research/torcast_v2_phase5/cache/preds_p5.npz')

def exact_boot(y, p0, p1, B=1000, seed=42):
    rng = np.random.default_rng(seed)
    ap0_f = average_precision_score(y, p0); ap1_f = average_precision_score(y, p1)
    r0_f = roc_auc_score(y, p0); r1_f = roc_auc_score(y, p1)
    def prep(p):
        u, inv = np.unique(p, return_inverse=True)
        return len(u), (len(u) - 1) - inv
    m0, i0 = prep(p0); m1, i1 = prep(p1)
    def calc(m, inv, w):
        pw = np.bincount(inv, weights=y*w, minlength=m)
        nw = np.bincount(inv, weights=(1-y)*w, minlength=m)
        tp = np.cumsum(pw); fp = np.cumsum(nw)
        if tp[-1] <= 0 or fp[-1] <= 0: return np.nan, np.nan
        rec = tp / tp[-1]
        prec = tp / np.maximum(tp + fp, 1e-12)
        return float(np.sum(np.diff(rec, prepend=0.0) * prec)), float(np.trapezoid(rec, fp / fp[-1]))
    dpr, droc = [], []
    for _ in range(B):
        dw = np.bincount(rng.integers(0, nd, size=nd), minlength=nd).astype(np.float64)[dc]
        a0, rc0 = calc(m0, i0, dw); a1, rc1 = calc(m1, i1, dw)
        if np.isfinite(a0) and np.isfinite(a1):
            dpr.append(a1 - a0); droc.append(rc1 - rc0)
    dpr, droc = np.array(dpr), np.array(droc)
    return dict(p0_ap=float(ap0_f), p1_ap=float(ap1_f), dap=float(ap1_f-ap0_f),
                bm=float(dpr.mean()), lo=float(np.percentile(dpr,2.5)), hi=float(np.percentile(dpr,97.5)), p=float((dpr>0).mean()),
                r0=float(r0_f), r1=float(r1_f), rm=float(droc.mean()), rlo=float(np.percentile(droc,2.5)), rhi=float(np.percentile(droc,97.5)), rp=float((droc>0).mean()))

out = {}
for lbl, tc, p0, p1 in [
    ('P5_cal_vs_P3_cal_y_any30', 'y_any30', p3z['ens_y_any30_blend_cal_test'], p5z['p5_y_any30_cal_test']),
    ('P5_iso_vs_P3_cal_y_any30', 'y_any30', p3z['ens_y_any30_blend_cal_test'], p5z['p5_y_any30_iso_test']),
    ('Meta_vs_P3_cal_y_any30',   'y_any30', p3z['ens_y_any30_blend_cal_test'], 0.5*p3z['ens_y_any30_blend_cal_test']+0.5*p5z['p5_y_any30_cal_test']),
    ('P5_cal_vs_P3_cal_y_pre30', 'y_pre30', p3z['ens_y_pre30_blend_cal_test'], p5z['p5_y_pre30_cal_test']),
    ('P5_plt_vs_P3_cal_y_pre45', 'y_pre45', p3z['ens_y_pre45_blend_cal_test'], p5z['p5_y_pre45_platt_test']),
    ('Smooth_vs_Iso_y_any30',    'y_any30', p5z['p5_y_any30_iso_test'], p5z['p5_y_any30_cal_test']),
    ('Smooth_vs_Iso_y_pre30',    'y_pre30', p5z['p5_y_pre30_iso_test'], p5z['p5_y_pre30_cal_test']),
    ('Platt_vs_Iso_y_pre45',     'y_pre45', p5z['p5_y_pre45_iso_test'], p5z['p5_y_pre45_platt_test']),
]:
    r = exact_boot(te[tc].to_numpy(np.int32), p0, p1)
    out[lbl] = r
    print(f"{lbl:28s} | {r['p0_ap']:.4f}->{r['p1_ap']:.4f} ({r['dap']:+.4f}) | boot={r['bm']:+.4f}[{r['lo']:+.4f},{r['hi']:+.4f}]P={r['p']:.3f} | dROC={r['rm']:+.4f}P={r['rp']:.3f}", flush=True)

out['unique_preds'] = {
    'p3_y_any30_cal': int(len(np.unique(p3z['ens_y_any30_blend_cal_test']))),
    'p5_y_any30_iso': int(len(np.unique(p5z['p5_y_any30_iso_test']))),
    'p5_y_any30_temp': int(len(np.unique(p5z['p5_y_any30_cal_test']))),
}
print("unique_preds:", out['unique_preds'], flush=True)
with open('/workspace/tornado-research/torcast_v2_phase5/cache/exact_tie_grouped_boot.json', 'w') as f:
    json.dump(out, f, indent=2)
