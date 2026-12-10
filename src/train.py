"""Train the four SurfaceGuard AI models, tune post-processing on the holdout and pick the best ensemble.

Example (Kaggle GPU notebook):
    python src/train.py --models scratch_unet unet_resnet34 fpn_effb3 fpn_effb4 --out-dir /kaggle/working
"""
import argparse
import gc
import json
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import wandb
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm

from utils import (CLASSES, MODEL_NAMES, N_CLASSES, N_PIX, SEED, SegClsLoss, SurfaceDataset, average_u8,
                   build_model, count_params, find_data_dir, load_annotations, load_trained, make_loader,
                   make_sampler, official_score, predict_batch, rle_decode, seed_everything)

MODEL_CONFIGS = {
    'scratch_unet':  dict(epochs=30, lr=1e-3, batch_size=16, pretrained=False),
    'unet_resnet34': dict(epochs=20, lr=5e-4, batch_size=16, pretrained=True),
    'fpn_effb3':     dict(epochs=25, lr=5e-4, batch_size=16, pretrained=True),
    'fpn_effb4':     dict(epochs=25, lr=5e-4, batch_size=12, pretrained=True),
}
TAUS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
MIN_AREAS = [0, 50, 150, 300, 600, 1000, 2000, 3500]
GATES = np.array([0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])


@torch.no_grad()
def evaluate(model, loader, criterion, device, use_amp):
    model.eval()
    loss_sum, n, fg, fp = 0.0, 0, [], []
    for images, masks, labels, _ in loader:
        images, masks, labels = images.to(device), masks.to(device), labels.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            seg_logits, cls_logits = model(images)
        loss, _ = criterion(seg_logits.float(), cls_logits.float(), masks, labels)
        loss_sum += loss.item() * len(images)
        n += len(images)
        pred, gt = torch.sigmoid(seg_logits.float()) >= 0.5, masks > 0.5
        gt_pix, pred_pix = gt.sum(dim=(-2, -1)), pred.sum(dim=(-2, -1))
        inter = (pred & gt).sum(dim=(-2, -1))
        dice = torch.where(pred_pix + gt_pix == 0, torch.ones_like(gt_pix, dtype=torch.float32),
                           2.0 * inter / (pred_pix + gt_pix).clamp_min(1))
        pos = gt_pix > 0
        fg += dice[pos].tolist()
        fp += pred_pix[~pos].tolist()
    return {'loss': loss_sum / n, **official_score(fg, fp)}


def train_model(name, train_ds, val_ds, train_sampler, ckpt_dir, device, wandb_cfg, num_workers):
    cfg = MODEL_CONFIGS[name]
    use_amp = device.type == 'cuda'
    seed_everything()
    model = build_model(name, pretrained=cfg['pretrained']).to(device)
    train_loader = make_loader(train_ds, cfg['batch_size'], sampler=train_sampler,
                               num_workers=num_workers, drop_last=True)
    val_loader = make_loader(val_ds, cfg['batch_size'], num_workers=num_workers)
    criterion = SegClsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=cfg['lr'], pct_start=0.1,
                                                    epochs=cfg['epochs'], steps_per_epoch=len(train_loader))
    scaler = torch.amp.GradScaler(enabled=use_amp)

    run = wandb.init(**wandb_cfg, name=f'final-{name}', group='final-models', job_type='train',
                     config={'model': name, **cfg, 'params_M': count_params(model) / 1e6,
                             'loss': '0.5*BCE + 0.5*Dice + 0.2*clsBCE', 'optimizer': 'AdamW',
                             'scheduler': 'OneCycle', 'seed': SEED})
    ckpt_path = Path(ckpt_dir) / f'{name}.pt'
    best, best_epoch, started = -1.0, 0, time.perf_counter()
    for epoch in range(1, cfg['epochs'] + 1):
        model.train()
        sums, steps = Counter(), 0
        for images, masks, labels, _ in tqdm(train_loader, desc=f'{name} epoch {epoch}', leave=False):
            images, masks, labels = images.to(device), masks.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                seg_logits, cls_logits = model(images)
            loss, parts = criterion(seg_logits.float(), cls_logits.float(), masks, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            sums.update({'loss': loss.item(), **parts})
            steps += 1

        val = evaluate(model, val_loader, criterion, device, use_amp)
        run.log({'epoch': epoch, **{f'train/{k}': v / steps for k, v in sums.items()},
                 **{f'val/{k}': v for k, v in val.items()}})
        print(f"{name} | epoch {epoch:2d} | train loss {sums['loss'] / steps:.4f} | "
              f"val loss {val['loss']:.4f} | val score {val['score']:.4f}")
        if val['score'] > best:
            best, best_epoch = val['score'], epoch
            torch.save(model.state_dict(), ckpt_path)

    run.summary.update({'best_val_score': best, 'best_epoch': best_epoch,
                        'training_minutes': (time.perf_counter() - started) / 60})
    run.finish()
    del model, optimizer, scaler
    gc.collect()
    torch.cuda.empty_cache()
    return best


def tune_postprocessing(pix_u8, cls_prob, gt):
    """Grid-search tau, min_area and gate per class on the holdout, scored with the official metric."""
    n_img = len(gt)
    acc = np.zeros((N_CLASSES, len(TAUS), len(MIN_AREAS), len(GATES), 3))
    gt_sum = gt.reshape(n_img, N_CLASSES, -1).sum(-1)
    for i in tqdm(range(n_img), desc='Tuning', leave=False):
        for k in range(N_CLASSES):
            g, gs = gt[i, k], gt_sum[i, k]
            passed = cls_prob[i, k] >= GATES
            for ti, tau in enumerate(TAUS):
                pred = (pix_u8[i, k] >= tau * 255).astype(np.uint8)
                if pred.any():
                    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(pred, connectivity=8)
                    areas = stats[:, cv2.CC_STAT_AREA].copy()
                    areas[0] = 0
                    inter = np.bincount(labels[g], minlength=n_lbl) if gs > 0 else None
                else:
                    areas, inter = np.zeros(1, dtype=np.int64), np.zeros(1)
                for ai, a in enumerate(MIN_AREAS):
                    keep = areas >= max(a, 1)
                    keep[0] = False
                    p = areas[keep].sum()
                    if gs > 0:
                        acc[k, ti, ai, :, 0] += (2.0 * inter[keep].sum() / (p + gs)) * passed
                    else:
                        acc[k, ti, ai, :, 1] += (p / N_PIX) * passed
                        acc[k, ti, ai, :, 2] += np.where(passed, p == 0, True)
    n_pos, n_empty = (gt_sum > 0).sum(0), (gt_sum == 0).sum(0)
    contrib = (0.70 * acc[..., 0] / n_pos.sum() - 0.20 * acc[..., 1] / n_empty.sum()
               + 0.10 * acc[..., 2] / n_empty.sum())
    params = {}
    for k, c in enumerate(CLASSES):
        ti, ai, gi = np.unravel_index(contrib[k].argmax(), contrib[k].shape)
        params[c] = (TAUS[ti], MIN_AREAS[ai], float(GATES[gi]))
    score = 0.20 + sum(contrib[k].max() for k in range(N_CLASSES))
    raw = 0.20 + contrib[:, TAUS.index(0.5), 0, 0].sum()
    return {'params': params, 'score_tuned': float(score), 'score_raw': float(raw)}


def main():
    parser = argparse.ArgumentParser(description='Train SurfaceGuard AI models')
    parser.add_argument('--data-dir', default=None)
    parser.add_argument('--out-dir', default='/kaggle/working')
    parser.add_argument('--models', nargs='+', default=MODEL_NAMES, choices=MODEL_NAMES)
    parser.add_argument('--wandb-entity', default='23f3004437-indian-institute-of-technology-madras')
    parser.add_argument('--wandb-project', default='23f3004437-t32026')
    parser.add_argument('--wandb-mode', default='online', choices=['online', 'offline', 'disabled'])
    parser.add_argument('--num-workers', type=int, default=4)
    args = parser.parse_args()

    seed_everything()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data_dir = Path(args.data_dir) if args.data_dir else find_data_dir()
    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / 'checkpoints'
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    _, rle_table, presence = load_annotations(data_dir)
    combo = presence.apply(lambda r: '+'.join(c for c in CLASSES if r[c]) or 'clean', axis=1)
    ids = presence.index.to_numpy()
    train_ids, val_ids = train_test_split(ids, test_size=0.20, random_state=SEED, stratify=combo.loc[ids].to_numpy())
    print(f'Train images: {len(train_ids)} | validation images: {len(val_ids)}')

    train_ds = SurfaceDataset(train_ids, data_dir / 'train', rle_table, augment=True)
    val_ds = SurfaceDataset(val_ids, data_dir / 'train', rle_table, augment=False)
    sampler = make_sampler(presence.loc[train_ids])
    wandb_cfg = dict(entity=args.wandb_entity, project=args.wandb_project, mode=args.wandb_mode)

    for name in args.models:
        best = train_model(name, train_ds, val_ds, sampler, ckpt_dir, device, wandb_cfg, args.num_workers)
        print(f'{name}: best validation score {best:.4f}')

    val_loader = make_loader(val_ds, 16, num_workers=args.num_workers)
    val_gt = np.stack([np.stack([rle_decode(rle_table.loc[i, c]) for c in CLASSES]) for i in val_ids]).astype(bool)
    val_pix, val_cls, results = {}, {}, {}
    for name in args.models:
        model = load_trained(name, ckpt_dir, device)
        pix, cls = [], []
        for images, _, _, _ in tqdm(val_loader, desc=f'Holdout: {name}'):
            seg, c = predict_batch(model, images.to(device), device, use_amp=device.type == 'cuda')
            pix.append((seg * 255).round().to(torch.uint8).cpu().numpy())
            cls.append(c.cpu().numpy())
        val_pix[name], val_cls[name] = np.concatenate(pix), np.concatenate(cls)
        results[name] = {**tune_postprocessing(val_pix[name], val_cls[name], val_gt), 'members': [name]}
        del model
        gc.collect()
        torch.cuda.empty_cache()

    ranked = sorted(results, key=lambda n: results[n]['score_tuned'], reverse=True)
    if len(ranked) >= 2:
        for ens_name, members in {'ensemble_top2': ranked[:2], 'ensemble_all': list(val_pix)}.items():
            pix = average_u8([val_pix[m] for m in members])
            cls = np.mean([val_cls[m] for m in members], axis=0)
            results[ens_name] = {**tune_postprocessing(pix, cls, val_gt), 'members': members}

    table = pd.DataFrame({n: {'score_raw': r['score_raw'], 'score_tuned': r['score_tuned']}
                          for n, r in results.items()}).T.sort_values('score_tuned', ascending=False)
    print(table.round(4))
    best_name = table.index[0]
    with open(out_dir / 'best_pipeline.json', 'w') as f:
        json.dump({'name': best_name, **results[best_name]}, f, indent=2)
    print(f'Best pipeline: {best_name} -> saved to {out_dir / "best_pipeline.json"}')


if __name__ == '__main__':
    main()
