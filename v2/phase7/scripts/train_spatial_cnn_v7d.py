"""TorCast v2 Phase 7D -- Low-capacity 18-channel Native Spatial Radar CNN (strict 7-fold LOYO).

Architecture (51,697 params):
  Input: 18 channels = 9 fold-train-standardized radar channels (-128 zero-filled)
                       + 9 explicit binary valid-pixel mask channels (q != -128).
  3 compact Conv-GroupNorm-SiLU blocks (24 -> 36 -> 48) + Dropout2d + MaxPool2d
  Multi-scale pool: GlobalAvgPool + GlobalMaxPool + Center-2x2AvgPool (core 6x6 km) -> 144 dims
  MLP head: LayerNorm -> Dropout -> Linear(144, 48) -> SiLU -> Dropout -> Linear(48, 1)

Training protocol (ZERO outer-fold leakage):
  - Per-channel (mean, std) computed STRICTLY on training years' valid pixels (q != -128).
  - Exact negative subsampling (neg_mult * n_pos per epoch, resampled each epoch) with exact
    Bayes-optimal prior logit correction: logit_cal = logit_raw + log(n_neg_sub / n_neg_tot).
  - Fixed AdamW + CosineAnnealingLR schedule (NO outer-fold early stopping!).
  - Stochastic SO(2) discrete rotations (0/90/180/270 deg) preserving cyclonic vorticity sign.
  - SWA weight average over final 3 epochs + 4-rotation TTA at inference.
  - Full-dataset inference on the held-out outer year (all rows, 0 NaNs).
"""
import argparse, json, math, time, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from scipy.special import expit, logit

BASE7B = Path('/workspace/tornado-research/torcast_v2_phase7b')
CACHE7B = BASE7B / 'cache'
PATCH_DIR = CACHE7B / 'patches'
OUT7D = Path('/workspace/tornado-research/torcast_v2_phase7d')
CH_NAMES = ['REF_low', 'VEL_low', 'AZSHR_low', 'CC_low', 'ZDR_low', 'KDP_low', 'REF_mid', 'VEL_mid', 'AZSHR_mid']
YEARS = [2017, 2018, 2019, 2020, 2021, 2022, 2023]

class TorCastSpatialCNN(nn.Module):
    def __init__(self, in_ch=18, c1=24, c2=36, c3=48, drop_mlp=0.35):
        super().__init__()
        self.b1 = nn.Sequential(
            nn.Conv2d(in_ch, c1, 3, padding=1, bias=False),
            nn.GroupNorm(6, c1), nn.SiLU(inplace=True),
            nn.Conv2d(c1, c1, 3, padding=1, bias=False),
            nn.GroupNorm(6, c1), nn.SiLU(inplace=True),
            nn.Dropout2d(0.10),
            nn.MaxPool2d(2),  # 24 -> 12
        )
        self.b2 = nn.Sequential(
            nn.Conv2d(c1, c2, 3, padding=1, bias=False),
            nn.GroupNorm(6, c2), nn.SiLU(inplace=True),
            nn.Conv2d(c2, c2, 3, padding=1, bias=False),
            nn.GroupNorm(6, c2), nn.SiLU(inplace=True),
            nn.Dropout2d(0.15),
            nn.MaxPool2d(2),  # 12 -> 6
        )
        self.b3 = nn.Sequential(
            nn.Conv2d(c2, c3, 3, padding=1, bias=False),
            nn.GroupNorm(8, c3), nn.SiLU(inplace=True),
            nn.Dropout2d(0.20),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(c3 * 3),
            nn.Dropout(drop_mlp),
            nn.Linear(c3 * 3, 48),
            nn.SiLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(48, 1),
        )

    def forward(self, x):
        h = self.b1(x)
        h = self.b2(h)
        h = self.b3(h)
        g_avg = h.mean(dim=(2, 3))
        g_max = h.amax(dim=(2, 3))
        c_avg = h[:, :, 2:4, 2:4].mean(dim=(2, 3))  # central 6x6 km core
        return self.head(torch.cat([g_avg, g_max, c_avg], dim=1)).squeeze(-1)

def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)

def load_all_patches_aligned(df):
    t0 = time.time()
    n = len(df)
    X = np.empty((n, 9, 24, 24), dtype=np.int8)
    for wid, idx in df.groupby('window_id', sort=False).groups.items():
        pos = np.asarray(idx, dtype=np.int64)
        prows = df['patch_row'].to_numpy()[pos]
        z = np.load(PATCH_DIR / f'{wid}.npz')['patches']
        X[pos] = z[prows]
    print(f'Loaded aligned int8 patches {X.shape} ({X.nbytes/1e9:.2f} GB) in {time.time()-t0:.1f}s', flush=True)
    return X

def compute_fold_stats(X_int8, tr_idx, sample_cap=60000, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.choice(tr_idx, size=sample_cap, replace=False) if len(tr_idx) > sample_cap else tr_idx
    sub = X_int8[idx]
    means = np.zeros(9, dtype=np.float32)
    stds = np.ones(9, dtype=np.float32)
    for c in range(9):
        v = sub[:, c]
        m = (v != -128)
        if m.any():
            vals = v[m].astype(np.float32)
            means[c] = float(vals.mean())
            stds[c] = max(float(vals.std()), 1.0)
    return means, stds

def prep_batch(x_int8_np, means_t, stds_t, rot_aug=False, noise_std=0.0):
    xt = torch.from_numpy(x_int8_np)
    mask = (xt != -128).to(torch.float32)
    vals = (xt.to(torch.float32) - means_t) / stds_t
    if noise_std > 0.0:
        vals = vals + noise_std * torch.randn_like(vals)
    vals = vals * mask
    x18 = torch.cat([vals, mask], dim=1)
    if rot_aug:
        b = x18.shape[0]
        k = torch.randint(0, 4, (b,))
        for r in (1, 2, 3):
            sel = (k == r)
            if sel.any():
                x18[sel] = torch.rot90(x18[sel], r, dims=(2, 3))
    return x18

@torch.no_grad()
def predict_indices(model, X_int8, idxs, means_t, stds_t, batch_size=2048, prior_shift=0.0, tta_rot4=True):
    model.eval()
    out = np.empty(len(idxs), dtype=np.float32)
    for s in range(0, len(idxs), batch_size):
        bi = idxs[s:s + batch_size]
        x18 = prep_batch(X_int8[bi], means_t, stds_t, rot_aug=False, noise_std=0.0)
        if tta_rot4:
            lg = model(x18)
            for r in (1, 2, 3):
                lg = lg + model(torch.rot90(x18, r, dims=(2, 3)))
            lg = lg * 0.25
        else:
            lg = model(x18)
        out[s:s + len(bi)] = (lg.numpy() + prior_shift).astype(np.float32)
    return out

def train_one_fold(X_int8, y_all, tr_idx, va_idx, epochs=10, neg_mult=3, batch_size=512,
                   lr=1.5e-3, wd=2e-2, seed=42, rot_aug=True, tta_rot4=True):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    t_fold = time.time()

    means, stds = compute_fold_stats(X_int8, tr_idx, seed=seed)
    means_t = torch.tensor(means, dtype=torch.float32).view(1, 9, 1, 1)
    stds_t = torch.tensor(stds, dtype=torch.float32).view(1, 9, 1, 1)

    tr_y = y_all[tr_idx]
    pos_idx = tr_idx[tr_y == 1]
    neg_idx = tr_idx[tr_y == 0]
    n_pos = len(pos_idx)
    n_neg_tot = len(neg_idx)
    n_neg_sub = min(n_neg_tot, int(n_pos * neg_mult))
    prior_shift = math.log(n_neg_sub / n_neg_tot)

    model = TorCastSpatialCNN(in_ch=18, c1=24, c2=36, c3=48, drop_mlp=0.35)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    steps_per_ep = math.ceil((n_pos + n_neg_sub) / batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_ep, eta_min=1e-5)

    swa_state = None
    swa_n = 0
    swa_start = max(epochs - 2, 1)

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        sub_neg = rng.choice(neg_idx, size=n_neg_sub, replace=False)
        ep_idx = np.concatenate([pos_idx, sub_neg])
        ep_idx = ep_idx[rng.permutation(len(ep_idx))]
        loss_sum = 0.0; n_seen = 0
        for s in range(0, len(ep_idx), batch_size):
            bi = ep_idx[s:s + batch_size]
            x18 = prep_batch(X_int8[bi], means_t, stds_t, rot_aug=rot_aug, noise_std=0.05)
            yt = torch.from_numpy(y_all[bi].astype(np.float32))
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(x18), yt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            loss_sum += float(loss.item()) * len(bi)
            n_seen += len(bi)
        if ep >= swa_start:
            sd = model.state_dict()
            if swa_state is None:
                swa_state = {k: v.detach().clone().float() for k, v in sd.items()}
            else:
                for k, v in sd.items():
                    swa_state[k] += v.detach().float()
            swa_n += 1
        print(f'  ep {ep:2d}/{epochs}: loss={loss_sum/n_seen:.4f} ({time.time()-t_ep:.1f}s)', flush=True)

    if swa_state is not None and swa_n > 1:
        model.load_state_dict({k: (v / swa_n).to(model.state_dict()[k].dtype) for k, v in swa_state.items()})

    va_logits = None
    if va_idx is not None:
        t_inf = time.time()
        va_logits = predict_indices(model, X_int8, va_idx, means_t, stds_t, prior_shift=prior_shift, tta_rot4=tta_rot4)
        print(f'  DONE fold inf={time.time()-t_inf:.1f}s total={time.time()-t_fold:.1f}s prior_shift={prior_shift:.4f}', flush=True)
    else:
        print(f'  DONE freeze total={time.time()-t_fold:.1f}s prior_shift={prior_shift:.4f}', flush=True)
    return model, means, stds, prior_shift, va_logits

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--folds', type=int, nargs='+', default=YEARS)
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--neg-mult', type=int, default=3)
    ap.add_argument('--batch-size', type=int, default=512)
    ap.add_argument('--lr', type=float, default=1.5e-3)
    ap.add_argument('--wd', type=float, default=2e-2)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out-npz', type=str, default=str(OUT7D / 'oof_spatial_tier1_v7d.npz'))
    ap.add_argument('--no-rot-aug', action='store_true')
    ap.add_argument('--no-tta', action='store_true')
    ap.add_argument('--freeze-all', action='store_true')
    ap.add_argument('--freeze-seeds', type=int, nargs='+', default=[42, 137])
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    print(f'TorCastSpatialCNN params={count_params(TorCastSpatialCNN())} threads={args.threads} folds={args.folds}', flush=True)

    df = pd.read_parquet(CACHE7B / 'tracked_tier1_v7b.parquet',
                         columns=['window_id', 'patch_row', 'yr', 'day', 'y_any30', 'dist_km', 'dv_g2g'])
    assert df['yr'].between(2017, 2023).all(), 'TIER LEAK!'
    oof7b = np.load(CACHE7B / 'oof_preds_tier1_v7b.npz')
    assert (df['yr'].to_numpy() == oof7b['yr']).all(), 'OOF7B YR MISMATCH!'
    p_tab = oof7b['p_c0'].astype(np.float64)
    y_all = df['y_any30'].to_numpy(dtype=np.int8)
    yrs = df['yr'].to_numpy(dtype=np.int32)
    X_int8 = load_all_patches_aligned(df)

    if args.freeze_all:
        bundle_dir = OUT7D / 'frozen_model'
        bundle_dir.mkdir(parents=True, exist_ok=True)
        all_idx = np.arange(len(df))
        meta = {'years': YEARS, 'n_rows': int(len(df)), 'n_pos': int(y_all.sum()),
                'epochs': args.epochs, 'neg_mult': args.neg_mult, 'seeds': args.freeze_seeds,
                'channels': CH_NAMES, 'rot_aug': not args.no_rot_aug, 'tta_rot4': not args.no_tta, 'models': []}
        for sd in args.freeze_seeds:
            print(f'=== FREEZE ALL TIER-1 seed={sd} ===', flush=True)
            model, means, stds, pshift, _ = train_one_fold(
                X_int8, y_all, all_idx, None, epochs=args.epochs, neg_mult=args.neg_mult,
                batch_size=args.batch_size, lr=args.lr, wd=args.wd, seed=sd,
                rot_aug=not args.no_rot_aug, tta_rot4=not args.no_tta
            )
            ckpt = bundle_dir / f'spatial_cnn_seed{sd}.pt'
            torch.save({
                'state_dict': model.state_dict(),
                'means': means, 'stds': stds, 'prior_shift': float(pshift),
                'channels': CH_NAMES, 'arch': {'in_ch': 18, 'c1': 24, 'c2': 36, 'c3': 48, 'drop_mlp': 0.35},
                'seed': sd, 'tta_rot4': not args.no_tta,
            }, ckpt)
            meta['models'].append(ckpt.name)
            print(f'Saved {ckpt}', flush=True)
        (bundle_dir / 'spatial_cnn_meta.json').write_text(json.dumps(meta, indent=2))
        return

    t_all = time.time()
    out_logits = np.full(len(df), np.nan, dtype=np.float32)
    stats = []
    for vy in args.folds:
        tr_idx = np.where(yrs != vy)[0]
        va_idx = np.where(yrs == vy)[0]
        print(f'\n=== FOLD {vy} (tr={len(tr_idx)}, va={len(va_idx)}, pos_va={int(y_all[va_idx].sum())}) ===', flush=True)
        _, _, _, _, lg_va = train_one_fold(
            X_int8, y_all, tr_idx, va_idx, epochs=args.epochs, neg_mult=args.neg_mult,
            batch_size=args.batch_size, lr=args.lr, wd=args.wd, seed=args.seed + vy,
            rot_aug=not args.no_rot_aug, tta_rot4=not args.no_tta
        )
        out_logits[va_idx] = lg_va
        yv = y_all[va_idx]; ps = expit(lg_va); pt = p_tab[va_idx]
        st = {
            'yr': int(vy), 'n': int(len(va_idx)), 'pos': int(yv.sum()),
            'sp_auc': round(float(roc_auc_score(yv, ps)), 4),
            'sp_ap': round(float(average_precision_score(yv, ps)), 4),
            'sp_brier': round(float(brier_score_loss(yv, ps)), 5),
            'tb_auc': round(float(roc_auc_score(yv, pt)), 4),
            'tb_ap': round(float(average_precision_score(yv, pt)), 4),
        }
        stats.append(st)
        print(f'  => FOLD {vy}: SP AUC={st["sp_auc"]:.4f} AP={st["sp_ap"]:.4f} | TB AUC={st["tb_auc"]:.4f} AP={st["tb_ap"]:.4f}', flush=True)

    np.savez_compressed(args.out_npz, logit_sp=out_logits, folds=np.array(args.folds, dtype=np.int32), yr=yrs)
    print(f'SAVED {args.out_npz} ({time.time()-t_all:.1f}s)', flush=True)

if __name__ == '__main__':
    main()
