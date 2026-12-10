"""Shared code for SurfaceGuard AI: data, RLE, metric, models, loss, prediction and post-processing."""
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import segmentation_models_pytorch as smp

CLASSES = ['defect_a', 'defect_b', 'defect_c', 'defect_d']
N_CLASSES = len(CLASSES)
H, W = 128, 800
N_PIX = H * W
SEED = 42
TTA_FLIPS = [[], [-1], [-2], [-2, -1]]
MODEL_NAMES = ['scratch_unet', 'unet_resnet34', 'fpn_effb3', 'fpn_effb4']
AUX = dict(classes=N_CLASSES, pooling='avg', dropout=0.2, activation=None)

FINAL_MEMBERS = ['fpn_effb4', 'fpn_effb3']
FINAL_PARAMS = {'defect_a': (0.4, 50, 0.0), 'defect_b': (0.3, 150, 0.0),
                'defect_c': (0.3, 50, 0.0), 'defect_d': (0.3, 150, 0.0)}


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def find_data_dir(root='/kaggle/input'):
    default = Path(root) / 'competitions/industrial-surface-defect-detection/public'
    if (default / 'train.csv').exists():
        return default
    return next(Path(root).rglob('train.csv')).parent


def rle_decode(rle, shape=(H, W)):
    flat = np.zeros(shape[0] * shape[1], dtype=np.uint8)
    if not isinstance(rle, str) or rle.strip() == '':
        return flat.reshape(shape, order='F')
    nums = np.asarray(rle.split(), dtype=np.int64)
    starts, lengths = nums[0::2] - 1, nums[1::2]
    for s, l in zip(starts, lengths):
        flat[max(s, 0):min(s + l, flat.size)] = 1
    return flat.reshape(shape, order='F')


def rle_encode(mask):
    flat = mask.flatten(order='F').astype(np.uint8)
    padded = np.concatenate([[0], flat, [0]])
    runs = np.where(padded[1:] != padded[:-1])[0] + 1
    runs[1::2] -= runs[0::2]
    return ' '.join(map(str, runs))


def load_gray(image_id, folder):
    return cv2.imread(str(Path(folder) / f'{image_id}.jpg'), cv2.IMREAD_GRAYSCALE)


def load_annotations(data_dir):
    train_df = pd.read_csv(Path(data_dir) / 'train.csv')
    train_df['mask_rle'] = train_df['mask_rle'].fillna('').astype(str).str.strip()
    train_df['has_defect'] = (train_df['mask_rle'] != '').astype(int)
    rle_table = train_df.pivot(index='image_id', columns='defect_type', values='mask_rle')[CLASSES].sort_index()
    presence = train_df.pivot(index='image_id', columns='defect_type', values='has_defect')[CLASSES].sort_index()
    return train_df, rle_table, presence


def dice_score(pred, gt):
    p, g = int(pred.sum()), int(gt.sum())
    if p == 0 and g == 0:
        return 1.0
    if p == 0 or g == 0:
        return 0.0
    return 2.0 * np.logical_and(pred, gt).sum() / (p + g)


def official_score(fg_dices, fp_pixel_counts, n_pix=N_PIX):
    fg = float(np.mean(fg_dices)) if len(fg_dices) else 0.0
    fp = np.asarray(fp_pixel_counts, dtype=float)
    fp_score = 1.0 - float(np.mean(fp / n_pix))
    empty_acc = float(np.mean(fp == 0))
    return {'score': 0.70 * fg + 0.20 * fp_score + 0.10 * empty_acc,
            'fg_dice': fg, 'fp_score': fp_score, 'empty_acc': empty_acc}


class SurfaceDataset(Dataset):
    def __init__(self, image_ids, img_dir, rle_table=None, augment=False):
        self.image_ids = list(image_ids)
        self.img_dir = img_dir
        self.rle_table = rle_table
        self.augment = augment

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        img = load_gray(image_id, self.img_dir).astype(np.float32) / 255.0
        if self.rle_table is not None:
            masks = np.stack([rle_decode(self.rle_table.loc[image_id, c]) for c in CLASSES]).astype(np.float32)
        else:
            masks = np.zeros((N_CLASSES, H, W), dtype=np.float32)

        if self.augment:
            if random.random() < 0.5:
                img, masks = img[:, ::-1], masks[:, :, ::-1]
            if random.random() < 0.5:
                img, masks = img[::-1], masks[:, ::-1]
            if random.random() < 0.5:
                img = np.clip(img * random.uniform(0.85, 1.15) + random.uniform(-0.08, 0.08), 0, 1)

        img = (img - img.mean()) / max(float(img.std()), 0.05)
        labels = masks.reshape(N_CLASSES, -1).max(axis=1)
        return (torch.from_numpy(np.ascontiguousarray(img)[None]),
                torch.from_numpy(np.ascontiguousarray(masks)),
                torch.from_numpy(labels),
                image_id)


def make_sampler(train_presence):
    class_freq = train_presence.mean().clip(lower=1e-6)
    class_weight = np.sqrt(class_freq.max() / class_freq)
    sample_weights = train_presence.mul(class_weight).max(axis=1).clip(lower=1.0)
    return WeightedRandomSampler(torch.tensor(sample_weights.values, dtype=torch.double),
                                 num_samples=len(train_presence), replacement=True)


def make_loader(ds, batch_size, sampler=None, num_workers=4, pin_memory=True, drop_last=False):
    return DataLoader(ds, batch_size=batch_size, sampler=sampler, shuffle=False, num_workers=num_workers,
                      pin_memory=pin_memory, drop_last=drop_last, persistent_workers=num_workers > 0)


def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
    )


class ScratchUNet(nn.Module):
    def __init__(self, in_ch=1, n_classes=N_CLASSES, base=32, dropout=0.2):
        super().__init__()
        chs = [base * 2 ** i for i in range(5)]
        self.encoder = nn.ModuleList([conv_block(in_ch, chs[0])] +
                                     [conv_block(chs[i], chs[i + 1]) for i in range(4)])
        self.pool = nn.MaxPool2d(2)
        self.upsample = nn.ModuleList([nn.ConvTranspose2d(chs[i + 1], chs[i], 2, stride=2) for i in reversed(range(4))])
        self.decoder = nn.ModuleList([conv_block(chs[i] * 2, chs[i]) for i in reversed(range(4))])
        self.seg_head = nn.Conv2d(chs[0], n_classes, kernel_size=1)
        self.cls_head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                      nn.Dropout(dropout), nn.Linear(chs[-1], n_classes))

    def forward(self, x):
        skips = []
        for i, block in enumerate(self.encoder):
            x = block(x)
            if i < len(self.encoder) - 1:
                skips.append(x)
                x = self.pool(x)
        cls_logits = self.cls_head(x)
        for up, block, skip in zip(self.upsample, self.decoder, reversed(skips)):
            x = block(torch.cat([up(x), skip], dim=1))
        return self.seg_head(x), cls_logits


def build_model(name, pretrained=True):
    weights = 'imagenet' if pretrained else None
    if name == 'scratch_unet':
        return ScratchUNet()
    if name == 'unet_resnet34':
        return smp.Unet('resnet34', encoder_weights=weights, in_channels=1, classes=N_CLASSES, aux_params=AUX)
    if name == 'fpn_effb3':
        return smp.FPN('efficientnet-b3', encoder_weights=weights, in_channels=1, classes=N_CLASSES, aux_params=AUX)
    if name == 'fpn_effb4':
        return smp.FPN('efficientnet-b4', encoder_weights=weights, in_channels=1, classes=N_CLASSES, aux_params=AUX)
    raise ValueError(name)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_trained(name, ckpt_dir, device):
    model = build_model(name, pretrained=False).to(device)
    model.load_state_dict(torch.load(Path(ckpt_dir) / f'{name}.pt', map_location=device, weights_only=True))
    return model.eval()


class SegClsLoss(nn.Module):
    """0.5 x pixel BCE + 0.5 x soft Dice on positive pairs + 0.2 x presence BCE."""

    def __init__(self, w_bce=0.5, w_dice=0.5, w_cls=0.2):
        super().__init__()
        self.w_bce, self.w_dice, self.w_cls = w_bce, w_dice, w_cls

    def forward(self, mask_logits, cls_logits, masks, labels):
        bce = F.binary_cross_entropy_with_logits(mask_logits, masks)
        probs = torch.sigmoid(mask_logits)
        inter = (probs * masks).sum(dim=(-2, -1))
        denom = probs.sum(dim=(-2, -1)) + masks.sum(dim=(-2, -1))
        soft_dice = (2 * inter + 1e-6) / (denom + 1e-6)
        positive = (masks.sum(dim=(-2, -1)) > 0).float()
        dice_loss = ((1 - soft_dice) * positive).sum() / positive.sum().clamp_min(1)
        cls = F.binary_cross_entropy_with_logits(cls_logits, labels)
        total = self.w_bce * bce + self.w_dice * dice_loss + self.w_cls * cls
        return total, {'bce': bce.item(), 'dice_loss': dice_loss.item(), 'cls_loss': cls.item()}


@torch.no_grad()
def predict_batch(model, images, device, tta=True, use_amp=True):
    """Sigmoid probabilities averaged over the 4 flip views (each flipped back first)."""
    flips = TTA_FLIPS if tta else [[]]
    seg_sum, cls_sum = 0.0, 0.0
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        for dims in flips:
            x = torch.flip(images, dims=dims) if dims else images
            seg, cls = model(x)
            seg = torch.sigmoid(seg.float())
            if dims:
                seg = torch.flip(seg, dims=dims)
            seg_sum = seg_sum + seg
            cls_sum = cls_sum + torch.sigmoid(cls.float())
    return seg_sum / len(flips), cls_sum / len(flips)


def postprocess(prob_u8, cls_p, tau, min_area, gate=0.0):
    """Threshold a uint8 probability map, then remove 8-connected blobs smaller than min_area."""
    if cls_p < gate:
        return np.zeros((H, W), np.uint8)
    pred = (prob_u8 >= tau * 255).astype(np.uint8)
    if pred.any() and min_area > 0:
        _, labels, stats, _ = cv2.connectedComponentsWithStats(pred, connectivity=8)
        keep = stats[:, cv2.CC_STAT_AREA] >= min_area
        keep[0] = False
        pred = keep[labels].astype(np.uint8)
    return pred


def average_u8(arrays):
    total = np.zeros(arrays[0].shape, dtype=np.uint16)
    for a in arrays:
        total += a
    return ((total + len(arrays) // 2) // len(arrays)).astype(np.uint8)
