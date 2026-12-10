"""Create a Kaggle submission with the trained models, flip TTA and per-class post-processing.

Example:
    python src/inference.py --ckpt-dir /kaggle/working/checkpoints --out /kaggle/working/submission.csv
    python src/inference.py --pipeline /kaggle/working/best_pipeline.json
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from utils import (CLASSES, FINAL_MEMBERS, FINAL_PARAMS, N_PIX, SurfaceDataset, find_data_dir, load_trained,
                   make_loader, postprocess, predict_batch, rle_encode)


def make_submission(members, params, data_dir, ckpt_dir, out_path, device, batch_size=16, num_workers=4):
    sample = pd.read_csv(Path(data_dir) / 'sample_submission.csv', keep_default_na=False)
    empty_token = sample['mask_rle'].mode()[0]
    test_ids = sample['image_id'].unique()
    loader = make_loader(SurfaceDataset(test_ids, Path(data_dir) / 'test'), batch_size, num_workers=num_workers)
    models = [load_trained(m, ckpt_dir, device) for m in members]
    use_amp = device.type == 'cuda'

    predictions = {}
    for images, _, _, ids in tqdm(loader, desc=f'Predicting test: {" + ".join(members)}'):
        outs = [predict_batch(m, images.to(device), device, use_amp=use_amp) for m in models]
        seg = torch.stack([o[0] for o in outs]).mean(0)
        cls = torch.stack([o[1] for o in outs]).mean(0).cpu().numpy()
        seg = (seg * 255).round().to(torch.uint8).cpu().numpy()
        for i, image_id in enumerate(ids):
            for k, c in enumerate(CLASSES):
                mask = postprocess(seg[i, k], cls[i, k], *params[c])
                predictions[(image_id, c)] = rle_encode(mask) if mask.any() else empty_token

    sub = sample.copy()
    sub['mask_rle'] = [predictions[(i, d)] for i, d in zip(sub['image_id'], sub['defect_type'])]
    sub.to_csv(out_path, index=False)
    validate_submission(out_path, sample, empty_token)
    return sub


def validate_submission(path, sample, empty_token):
    with open(path, newline='', encoding='utf-8') as f:
        rows = list(csv.reader(f))
    header, body = rows[0], rows[1:]
    assert header == ['ID', 'image_id', 'defect_type', 'mask_rle'], header
    assert len(body) == len(sample), (len(body), len(sample))
    n_empty = 0
    for idx, (row_id, img_id, defect, rle) in enumerate(body, start=1):
        assert int(row_id) == idx
        assert img_id == sample.at[idx - 1, 'image_id'] and defect == sample.at[idx - 1, 'defect_type']
        if rle.strip() == '':
            assert rle == empty_token
            n_empty += 1
            continue
        nums = np.asarray(rle.split(), dtype=np.int64)
        assert len(nums) % 2 == 0
        assert (nums[0::2] >= 1).all() and (nums[0::2] + nums[1::2] - 1 <= N_PIX).all()
    print(f'OK {path}: {len(rows)} lines, {n_empty} empty masks, {len(body) - n_empty} with defects')


def main():
    parser = argparse.ArgumentParser(description='SurfaceGuard AI inference')
    parser.add_argument('--data-dir', default=None)
    parser.add_argument('--ckpt-dir', default='/kaggle/working/checkpoints')
    parser.add_argument('--pipeline', default=None, help='best_pipeline.json from train.py (default: final ensemble)')
    parser.add_argument('--out', default='/kaggle/working/submission.csv')
    parser.add_argument('--num-workers', type=int, default=4)
    args = parser.parse_args()

    if args.pipeline:
        cfg = json.loads(Path(args.pipeline).read_text())
        members, params = cfg['members'], {c: tuple(v) for c, v in cfg['params'].items()}
    else:
        members, params = FINAL_MEMBERS, FINAL_PARAMS

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data_dir = Path(args.data_dir) if args.data_dir else find_data_dir()
    print('Models:', members)
    print('Post-processing (tau, min_area, gate):', params)
    make_submission(members, params, data_dir, args.ckpt_dir, args.out, device, num_workers=args.num_workers)


if __name__ == '__main__':
    main()
