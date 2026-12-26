"""Fit & freeze the final Tier-1 (ALL 2017-2023) Tabular LGB + XGB ensemble
matching Phase 7B's exact hyperparameters (eval_verify_v7b.fit_predict_frozen_ensemble)
so the frozen_model/ bundle is 100% self-contained for Tier-3 confirmatory unlock."""
import json, sys, time, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb

BASE7B = Path('/workspace/tornado-research/torcast_v2_phase7b')
CACHE7B = BASE7B / 'cache'
OUT_DIR = Path('/workspace/tornado-research/torcast_v2_phase7d/frozen_model')
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(BASE7B))
import eval_verify_v7b as ev7

def main():
    t0 = time.time()
    df = pd.read_parquet(CACHE7B / 'tracked_tier1_v7b.parquet')
    assert df['yr'].between(2017, 2023).all(), 'TIER LEAK!'
    old = pd.read_parquet('/workspace/tornado-research/torcast_v2_phase2/cache/tracked_couplets_p2.parquet',
                          filters=[('split', 'in', ['train', 'val'])])
    shared = [c for c in ev7.SHARED_FEATS if c in df.columns and c in old.columns]
    feats = shared + [c for c in ev7.V7B_EXTRA_FEATS if c in df.columns]
    print(f'Fitting frozen Tier-1 tabular ensemble: rows={len(df)} feats={len(feats)} (shared={len(shared)})', flush=True)

    X = df[feats].to_numpy(dtype=np.float32)
    y = df['y_any30'].to_numpy(dtype=np.int8)

    ml = lgb.LGBMClassifier(
        n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=60,
        subsample=0.8, colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=5.0,
        random_state=42, n_jobs=4, verbose=-1,
    )
    ml.fit(X, y)
    ml.booster_.save_model(str(OUT_DIR / 'tabular_lgb_tier1_v7d.txt'))
    print(f'Saved tabular_lgb_tier1_v7d.txt ({time.time()-t0:.1f}s)', flush=True)

    t1 = time.time()
    mx = xgb.XGBClassifier(
        n_estimators=400, learning_rate=0.03, max_depth=5, min_child_weight=15,
        subsample=0.8, colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=5.0,
        tree_method='hist', eval_metric='logloss', random_state=42, n_jobs=4, verbosity=0,
    )
    mx.fit(X, y)
    mx.save_model(str(OUT_DIR / 'tabular_xgb_tier1_v7d.json'))
    print(f'Saved tabular_xgb_tier1_v7d.json ({time.time()-t1:.1f}s)', flush=True)

    (OUT_DIR / 'tabular_features_v7d.json').write_text(json.dumps({
        'n_features': len(feats), 'n_shared': len(shared),
        'features': feats, 'ensemble_weights': {'lgb': 0.5, 'xgb': 0.5},
        'train_years': [2017, 2018, 2019, 2020, 2021, 2022, 2023],
        'n_rows': int(len(df)), 'n_pos': int(y.sum()), 'label': 'y_any30',
        'source_script': '/workspace/tornado-research/torcast_v2_phase7b/eval_verify_v7b.py',
    }, indent=2))
    print(f'DONE freeze_tabular_v7d in {time.time()-t0:.1f}s', flush=True)

if __name__ == '__main__':
    main()
