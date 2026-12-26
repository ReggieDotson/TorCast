import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
import sys
sys.path.insert(0, '/workspace/tornado-research/torcast_v2_phase4/scripts')
from step2_train_and_ablate_p4 import paired_day_boot_auc

df = pd.read_parquet('/workspace/tornado-research/torcast_v2_phase4/cache/fused_storms_p4.parquet', columns=['split','day','y_any30','y_pre30','y_pre45'])
te = (df['split']=='test').to_numpy()
va = (df['split']=='val').to_numpy()
days_te = df.loc[te, 'day'].to_numpy()
p3z = np.load('/workspace/tornado-research/torcast_v2_phase3/cache/preds_p3.npz')
p4z = np.load('/workspace/tornado-research/torcast_v2_phase4/cache/preds_p4.npz')

for tgt in ['y_any30', 'y_pre30', 'y_pre45']:
    yt = df.loc[te, tgt].to_numpy()
    p3r, p3c = p3z[f'ens_{tgt}_blend_raw_test'], p3z[f'ens_{tgt}_blend_cal_test']
    p4r, p4c = p4z[f'ens_{tgt}_blend_raw_test'], p4z[f'ens_{tgt}_blend_cal_test']
    print(f"=== {tgt} TEST (RAW vs CAL exact apples-to-apples!) ===")
    print(f"  RAW: P3 PR={average_precision_score(yt, p3r):.4f} ROC={roc_auc_score(yt, p3r):.4f} | P4 PR={average_precision_score(yt, p4r):.4f} ROC={roc_auc_score(yt, p4r):.4f}")
    br = paired_day_boot_auc(days_te, yt, p3r, p4r, B=1000, seed=42)
    print(f"       P4-P3 RAW: dPR={br['d_pr_mean']:+.4f} [{br['d_pr_lo95']:+.4f},{br['d_pr_hi95']:+.4f}] P={br['p_pr_gt0']:.3f} | dROC={br['d_roc_mean']:+.4f} [{br['d_roc_lo95']:+.4f},{br['d_roc_hi95']:+.4f}] P={br['p_roc_gt0']:.3f}")
    print(f"  CAL: P3 PR={average_precision_score(yt, p3c):.4f} ROC={roc_auc_score(yt, p3c):.4f} | P4 PR={average_precision_score(yt, p4c):.4f} ROC={roc_auc_score(yt, p4c):.4f}")
    bc = paired_day_boot_auc(days_te, yt, p3c, p4c, B=1000, seed=42)
    print(f"       P4-P3 CAL: dPR={bc['d_pr_mean']:+.4f} [{bc['d_pr_lo95']:+.4f},{bc['d_pr_hi95']:+.4f}] P={bc['p_pr_gt0']:.3f} | dROC={bc['d_roc_mean']:+.4f} [{bc['d_roc_lo95']:+.4f},{bc['d_roc_hi95']:+.4f}] P={bc['p_roc_gt0']:.3f}")
