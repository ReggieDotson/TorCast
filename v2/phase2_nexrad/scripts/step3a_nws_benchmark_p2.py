"""
Step 3a: Exact Apples-to-Apples Official NWS Tornado Warning (TO.W) Benchmark
on the EXACT locked 2024-2025 Phase 2 blind test subset:
  - Same 15 days (11 tornado + 4 high-shear non-tornadic)
  - Same 45 radar-windows (radar, hr_start, hr_end)
  - Same 15-150 km range rings inside the MS/AL/TN 263-cell domain!
Groups by (VTEC_YR, WFO, ETN, INIT_ISS) (immune to 2025 LIX ETN reset).
Note on IEM wwa archive: CON/CAN/EXP rows omit POLY_BEG/POLY_END (only 88.1% of NEW rows carry them,
with median 13 min vs 36 min INIT_EXP-INIT_ISS). So we report BOTH:
  - init_poly_km2_hr (initial polygon * actual active span [INIT_ISS, max(EXPIRED)]) — fairest apples-to-apples vs single un-shrunk cone!
  - iem_poly_seg_km2_hr (POLY_BEG..POLY_END segment only — lower bound matching Phase 1 formula)
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, LineString
from shapely.ops import unary_union

CACHE_P2 = Path('/workspace/tornado-research/torcast_v2_phase2/cache')
CACHE_V2 = Path('/workspace/tornado-research/torcast_v2/cache')

def main():
    with open(CACHE_P2 / 'dataset_manifest.json') as f:
        man = json.load(f)
    radars = man['radars']
    rmin, rmax = man['range_km_min'], man['range_km_max']
    test_wins = [w for w in man['windows'] if w['split'] == 'test']

    grid_gdf = gpd.read_file('/workspace/tornado-research/phase1/data/grid_cells.geojson').to_crs('EPSG:5070')
    dom_5070 = grid_gdf.geometry.union_all()

    radar_annuli = {}
    for r, (lat, lon) in radars.items():
        pt = gpd.GeoSeries([Point(lon, lat)], crs='EPSG:4326').to_crs('EPSG:5070').iloc[0]
        radar_annuli[r] = pt.buffer(rmax * 1000.0).difference(pt.buffer(rmin * 1000.0)).intersection(dom_5070)

    hour_cov = {}
    for w in test_wins:
        t0 = pd.Timestamp(f"{w['day']} {w['hr_start']:02d}:00:00", tz='UTC')
        t1 = pd.Timestamp(f"{w['day']} {w['hr_end']:02d}:00:00", tz='UTC') if w['hr_end'] < 24 else (pd.Timestamp(w['day'], tz='UTC') + pd.Timedelta(days=1))
        c = t0
        while c < t1:
            hour_cov.setdefault(c, []).append(radar_annuli[w['radar']])
            c += pd.Timedelta(hours=1)
    hour_cov_union = {h: unary_union(gs) for h, gs in hour_cov.items()}
    total_monitored_km2_hr = sum(g.area / 1e6 for g in hour_cov_union.values())

    spc = pd.read_parquet(CACHE_V2 / 'spc_domain_2020_2025.parquet')
    spc['ts_utc'] = pd.to_datetime(spc['ts_utc'], utc=True)
    spc24 = spc[spc['yr'].isin([2024, 2025])].copy()
    spc24['ts_end'] = spc24['ts_utc'] + pd.to_timedelta(np.clip(spc24['len'].fillna(1.0)*1.60934/0.015, 120.0, 7200.0), unit='s')
    if 'edat' in spc24.columns and 'etime' in spc24.columns:
        ed = (pd.to_datetime(spc24['edat'].astype(str) + ' ' + spc24['etime'].astype(str), errors='coerce') + pd.Timedelta(hours=6)).dt.tz_localize('UTC')
        dur = (ed - spc24['ts_utc']).dt.total_seconds()
        ok = dur.notna() & (dur >= 60) & (dur <= 10800)
        spc24.loc[ok, 'ts_end'] = ed[ok]

    pts = gpd.GeoSeries([Point(x, y) for x, y in zip(spc24['slon'], spc24['slat'])], crs='EPSG:4326').to_crs('EPSG:5070')
    epts = gpd.GeoSeries([
        Point(ex if (np.isfinite(ex) and ex < -70) else sx, ey if (np.isfinite(ey) and ey > 20) else sy)
        for sx, sy, ex, ey in zip(spc24['slon'], spc24['slat'], spc24['elon'], spc24['elat'])
    ], crs='EPSG:4326').to_crs('EPSG:5070')
    spc24['pt_5070'] = pts.values
    spc24['ept_5070'] = epts.values
    spc24['trk_5070'] = [LineString([p, ep]) if p.distance(ep) > 10.0 else p for p, ep in zip(pts, epts)]

    in_test = [bool(hour_cov_union.get(spc24['ts_utc'].iloc[i].floor('1h')) is not None and
                    hour_cov_union[spc24['ts_utc'].iloc[i].floor('1h')].contains(pts.iloc[i]))
               for i in range(len(spc24))]
    tor_test = spc24[in_test].copy().reset_index(drop=True)
    tor_test[['tor_id','om','yr','date','ts_utc','ts_end','mag','slat','slon','elat','elon','len','wid']].to_parquet(
        CACHE_P2 / 'test_tornadoes_p2.parquet', index=False
    )

    nws = gpd.read_parquet(CACHE_V2 / 'nws_tor_polygons_2024_2025.parquet').to_crs('EPSG:5070')
    for col in ['ts_issue', 'ts_expire', 'ts_init_issue', 'ts_init_expire']:
        nws[col] = pd.to_datetime(nws[col], utc=True)
    nws['uid'] = list(zip(nws['VTEC_YR'], nws['WFO'], nws['ETN'], nws['INIT_ISS']))
    nws['pb'] = pd.to_datetime(nws['POLY_BEG'], format='%Y%m%d%H%M', utc=True, errors='coerce')
    nws['pe'] = pd.to_datetime(nws['POLY_END'], format='%Y%m%d%H%M', utc=True, errors='coerce')
    nws = nws[nws.geometry.notna() & (~nws.geometry.is_empty)].copy()

    # Exact Phase 1 grouping: use earliest STATUS=='NEW' row as initial polygon, union_geom across updates for POD/FAR
    grp_rows = []
    for u, g in nws.groupby('uid'):
        gs = g.sort_values('ts_issue')
        new_r = gs[gs['STATUS'] == 'NEW']
        init_r = new_r.iloc[0] if len(new_r) else gs.iloc[0]
        init_iss = init_r['ts_init_issue']
        # Check if warning overlaps an active monitored hour polygon
        hg = hour_cov_union.get(init_iss.floor('1h'))
        if hg is None: continue
        inter = init_r.geometry.intersection(hg)
        if inter.is_empty or ((inter.area / max(init_r.geometry.area, 1.0)) < 0.25 and not hg.contains(init_r.geometry.centroid)):
            continue
        last_exp = min(gs['ts_expire'].max(), init_iss + pd.Timedelta(minutes=90))
        union_g = unary_union(gs.geometry.values)
        # 1. Un-shrunk initial polygon * actual event duration clipped to monitored hours
        init_kh = 0.0
        c = init_iss.floor('1h')
        while c < last_exp:
            cg = hour_cov_union.get(c)
            if cg is not None:
                ov = (min(last_exp, c + pd.Timedelta(hours=1)) - max(init_iss, c)).total_seconds() / 3600.0
                if ov > 0:
                    init_kh += (init_r.geometry.intersection(cg).area / 1e6) * ov
            c += pd.Timedelta(hours=1)
        # 2. IEM POLY_BEG..POLY_END segment only (lower bound matching Phase 1)
        gp = gs[gs['pb'].notna() & gs['pe'].notna() & (gs['pe'] > gs['pb'])].drop_duplicates(['pb', 'pe'])
        seg_kh = 0.0
        if len(gp):
            for sr in gp.itertuples():
                ta, tb = sr.pb, min(sr.pe, sr.pb + pd.Timedelta(hours=2))
                c = ta.floor('1h')
                while c < tb:
                    cg = hour_cov_union.get(c)
                    if cg is not None:
                        ov = (min(tb, c + pd.Timedelta(hours=1)) - max(ta, c)).total_seconds() / 3600.0
                        if ov > 0:
                            seg_kh += (sr.geometry.intersection(cg).area / 1e6) * ov
                    c += pd.Timedelta(hours=1)
        else:
            seg_kh = init_kh

        grp_rows.append({
            'uid': u, 'wfo': str(init_r['WFO']), 'utc_day': init_iss.strftime('%Y-%m-%d'),
            'init_issue': init_iss, 'last_exp': last_exp,
            'init_area_km2': float(init_r.geometry.area / 1e6),
            'init_kh': float(init_kh), 'seg_kh': float(seg_kh),
            'dur_min': float((last_exp - init_iss).total_seconds() / 60.0),
            'init_geom': init_r.geometry, 'union_geom': union_g,
        })

    nws_ev = pd.DataFrame(grp_rows)
    tot_init_kh = float(nws_ev['init_kh'].sum())
    tot_seg_kh = float(nws_ev['seg_kh'].sum())

    def verify_nws(use_track=False, use_init_only=False):
        warn_hit = np.zeros(len(nws_ev), dtype=bool)
        tor_hit = np.zeros(len(tor_test), dtype=bool)
        tor_pre_hit = np.zeros(len(tor_test), dtype=bool)
        leads_warned, leads_pre, leads_all_zero = [], [], []
        gkey = 'init_geom' if use_init_only else 'union_geom'

        for wi, w in enumerate(nws_ev.itertuples()):
            poly = getattr(w, gkey)
            cand = spc24[(spc24['ts_end'] >= w.init_issue) & (spc24['ts_utc'] <= w.last_exp)]
            for c_r in cand.itertuples():
                if poly.intersects(c_r.trk_5070 if use_track else c_r.pt_5070):
                    warn_hit[wi] = True
                    break

        for ti, tr in enumerate(tor_test.itertuples()):
            geom = tr.trk_5070 if use_track else tr.pt_5070
            cand_w = nws_ev[(nws_ev['init_issue'] <= tr.ts_end) & (nws_ev['last_exp'] >= tr.ts_utc)]
            best_lead = None
            for w in cand_w.itertuples():
                if getattr(w, gkey).intersects(geom):
                    ld = (tr.ts_utc - w.init_issue).total_seconds() / 60.0
                    if best_lead is None or ld > best_lead:
                        best_lead = ld
            if best_lead is not None:
                tor_hit[ti] = True
                leads_warned.append(max(0.0, best_lead))
                leads_all_zero.append(max(0.0, best_lead))
                if best_lead > 0.0:
                    tor_pre_hit[ti] = True
                    leads_pre.append(best_lead)
            else:
                leads_all_zero.append(0.0)

        pod = float(tor_hit.mean())
        pod_pre = float(tor_pre_hit.mean())
        m1 = tor_test['mag'].to_numpy() >= 1
        m2 = tor_test['mag'].to_numpy() >= 2
        far = float(1.0 - warn_hit.mean())
        csi = 1.0 / (1.0 / max(pod, 1e-9) + 1.0 / max(1.0 - far, 1e-9) - 1.0)
        return {
            'mode': f"{'track' if use_track else 'touchdown_point'}_{'init' if use_init_only else 'union'}",
            'n_tornadoes': int(len(tor_test)), 'n_tor_warned': int(tor_hit.sum()),
            'n_tor_pre_warned': int(tor_pre_hit.sum()), 'n_warnings': int(len(nws_ev)),
            'n_warn_verified': int(warn_hit.sum()),
            'pod': pod, 'pod_pre_touchdown': pod_pre,
            'pod_ef1': float(tor_hit[m1].mean()), 'pod_ef2': float(tor_hit[m2].mean()),
            'far': far, 'csi': csi,
            'lead_warned_median_min': float(np.median(leads_warned)),
            'lead_warned_mean_min': float(np.mean(leads_warned)),
            'lead_pre_median_min': float(np.median(leads_pre)),
            'lead_pre_mean_min': float(np.mean(leads_pre)),
            'lead_all_mean_min': float(np.mean(leads_all_zero)),
            'lead_p25_p75_min': [float(np.percentile(leads_warned, 25)), float(np.percentile(leads_warned, 75))],
            'init_area_km2_median': float(nws_ev['init_area_km2'].median()),
            'init_area_km2_mean': float(nws_ev['init_area_km2'].mean()),
            'dur_min_median': float(nws_ev['dur_min'].median()),
            'init_poly_km2_hr': tot_init_kh,
            'iem_poly_seg_km2_hr': tot_seg_kh,
            'total_monitored_km2_hr': float(total_monitored_km2_hr),
            'leads_pre_list': [round(x, 2) for x in leads_pre],
            'leads_warned_list': [round(x, 2) for x in leads_warned],
        }

    non_days = sorted({w['day'] for w in test_wins if not w['is_tor_day']})
    out = {
        'touchdown_point': verify_nws(False, False),
        'track': verify_nws(True, False),
        'touchdown_point_init_only': verify_nws(False, True),
        'nws_warns_on_non_tor_days': {d: int((nws_ev['utc_day']==d).sum()) for d in non_days},
        'n_test_tor': int(len(tor_test)),
        'n_test_ef1': int((tor_test['mag']>=1).sum()),
        'n_test_ef2': int((tor_test['mag']>=2).sum()),
    }
    with open(CACHE_P2 / 'nws_benchmark_p2.json', 'w') as f:
        json.dump(out, f, indent=2)
    print(f"Monitored: {total_monitored_km2_hr:,.0f} km^2-hr | Test tor: {len(tor_test)} | NWS events: {len(nws_ev)} | MedDur={nws_ev['dur_min'].median():.0f}m")
    print(f"Area-time: init_poly={tot_init_kh:,.0f} km^2-hr | iem_seg_lower_bound={tot_seg_kh:,.0f} km^2-hr")
    for k in ['touchdown_point', 'track', 'touchdown_point_init_only']:
        d = out[k]
        print(f"  [{k:26s}] POD={100*d['pod']:.1f}% (pre-TD={100*d['pod_pre_touchdown']:.1f}%) EF1+={100*d['pod_ef1']:.1f}% EF2+={100*d['pod_ef2']:.1f}% | FAR={100*d['far']:.1f}% | CSI={d['csi']:.3f} | MedLead={d['lead_warned_median_min']:.1f}m (pre={d['lead_pre_median_min']:.1f}m) | MedArea={d['init_area_km2_median']:.0f} km2")

if __name__ == '__main__':
    main()
