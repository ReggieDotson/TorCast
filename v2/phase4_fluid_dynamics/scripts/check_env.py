import numpy as np, pandas as pd, importlib

for pkg in ['lightgbm', 'xgboost', 'catboost', 'sklearn', 'scipy', 'shapely', 'geopandas', 'matplotlib']:
    try:
        m = importlib.import_module(pkg)
        print(f"PKG {pkg}: {getattr(m, '__version__', 'ok')}")
    except Exception as e:
        print(f"PKG {pkg}: NOT installed ({type(e).__name__})")

df = pd.read_parquet('/workspace/tornado-research/torcast_v2_phase3/cache/fused_storms_p3.parquet')
z = np.load('/workspace/tornado-research/torcast_v2_phase3/cache/preds_p3.npz')
n_val = int((df['split']=='val').sum())
n_test = int((df['split']=='test').sum())
print(f"Align check: n_val={n_val} vs {len(z['ens_y_any30_blend_cal_val'])}, n_test={n_test} vs {len(z['ens_y_any30_blend_cal_test'])}")
print(f"Val/Test base rates: any30 val={df.loc[df['split']=='val','y_any30'].mean():.5f} test={df.loc[df['split']=='test','y_any30'].mean():.5f}")

phys_cols = ['v_rot', 'v_rot_cyc', 'dv_g2g', 'couplet_diam_km', 'conv_max', 'rf_frac',
             'll_mid_dv_ratio', 'll_mid_dv_diff', 'mid_dv_max', 'az_sh_max', 'az_sh_tight_max',
             'h_mlcape_mean', 'h_sbcape_mean', 'h_mlcin_mean', 'h_sbcin_mean', 'h_lcl_mean',
             'h_pwat_mean', 'h_lftx_mean', 'h_hpbl_mean', 'h_sh1_mean', 'h_sh6_mean',
             'h_srh1_mean', 'h_srh3_mean', 'h_stp_max',
             's5_srh05_mean', 's5_srh01_mean', 's5_srh03_mean', 's5_shr05_mean', 's5_shr01_mean',
             's5_veer05_mean', 'dev_spd_bunkers', 'dev_vec_bunkers', 'dev_right_ang_deg',
             'fused_spd_ms', 'motion_spd_ms',
             'ter_elev_here', 'ter_delev_dn15', 'ter_delev_dn30', 'ter_delev_total',
             'ter_relief_max_dn', 'ter_slope_mean_dn', 'ter_tri_mean_dn', 'ter_tpi10_here',
             'ter_grad_along_dn', 'ter_grad_cross_dn',
             'ref_max_4', 'ref_area50', 'zdr_p95_12', 'zdr_area35', 'kdp_p95_12', 'kdp_max_12',
             'zdr_arc_off_km', 'zdr_arc_align', 'zdr_arc_right_align', 'kdp_zdr_sep_km',
             'tds_score', 'cc_min_3', 'sm_qlcs_lin', 'sm_isolated_flag']
for c in phys_cols:
    s = df[c]
    nanp = s.isna().mean()*100
    print(f"  {c:20s}: nan={nanp:4.1f}%  p05={s.quantile(0.05):8.2f}  med={s.median():8.2f}  p95={s.quantile(0.95):8.2f}")

print("\nChecking tor_lead_pre30_min stats on y_any30==1:")
pos = df[df['y_any30']==1]
print(pos['tor_lead_pre30_min'].describe())
print("\nChecking tor_id_pre30 on y_any30==1 vs y_pre30==1:")
print("  y_any30==1 & tor_id_pre30 non-null:", (pos['tor_id_pre30'].notna()).sum(), "/", len(pos))
print("  unique fused_track_id per split:", df.groupby('split')['fused_track_id'].nunique().to_dict())
