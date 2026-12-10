from pathlib import Path

import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

CLASSES = ['defect_a', 'defect_b', 'defect_c', 'defect_d']
N_CLASSES = len(CLASSES)
H, W = 128, 800
WEIGHTS_DIR = Path(__file__).parent
AUX = dict(classes=N_CLASSES, pooling='avg', dropout=0.2, activation=None)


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


def build_model(name):
    if name == 'scratch_unet':
        return ScratchUNet()
    if name == 'unet_resnet34':
        return smp.Unet('resnet34', encoder_weights=None, in_channels=1, classes=N_CLASSES, aux_params=AUX)
    if name == 'fpn_effb3':
        return smp.FPN('efficientnet-b3', encoder_weights=None, in_channels=1, classes=N_CLASSES, aux_params=AUX)
    if name == 'fpn_effb4':
        return smp.FPN('efficientnet-b4', encoder_weights=None, in_channels=1, classes=N_CLASSES, aux_params=AUX)
    raise ValueError(name)


def load_model(name):
    model = build_model(name)
    state = torch.load(WEIGHTS_DIR / f'{name}.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(state)
    return model.eval()
