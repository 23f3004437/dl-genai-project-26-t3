from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import gradio as gr
import spaces

from model import CLASSES, H, W, load_model

TTA_FLIPS = [[], [-1], [-2], [-2, -1]]
COLORS = np.array([[230, 60, 60], [60, 200, 60], [60, 120, 230], [180, 80, 220]], dtype=np.uint8)

PIPELINES = {
    'Final ensemble: FPN EfficientNet-B4 + B3 (LB 0.70159)': {
        'members': ['fpn_effb4', 'fpn_effb3'],
        'params': {'defect_a': (0.4, 50), 'defect_b': (0.3, 150), 'defect_c': (0.3, 50), 'defect_d': (0.3, 150)},
    },
    'FPN EfficientNet-B4 (model of choice)': {
        'members': ['fpn_effb4'],
        'params': {'defect_a': (0.4, 50), 'defect_b': (0.5, 150), 'defect_c': (0.3, 50), 'defect_d': (0.3, 150)},
    },
    'FPN EfficientNet-B3 (model of choice)': {
        'members': ['fpn_effb3'],
        'params': {'defect_a': (0.3, 50), 'defect_b': (0.3, 50), 'defect_c': (0.3, 150), 'defect_d': (0.3, 150)},
    },
    'U-Net ResNet-34 (pretrained)': {
        'members': ['unet_resnet34'],
        'params': {'defect_a': (0.3, 50), 'defect_b': (0.3, 150), 'defect_c': (0.4, 150), 'defect_d': (0.3, 300)},
    },
    'U-Net from scratch': {
        'members': ['scratch_unet'],
        'params': {'defect_a': (0.5, 150), 'defect_b': (0.3, 300), 'defect_c': (0.3, 150), 'defect_d': (0.3, 300)},
    },
}
DEFAULT = next(iter(PIPELINES))
EXAMPLES = [[str(p), DEFAULT] for p in sorted(Path(__file__).parent.glob('*.jpg'))]

torch.set_grad_enabled(False)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
MODELS = {name: load_model(name).to(DEVICE)
          for name in ['fpn_effb4', 'fpn_effb3', 'unet_resnet34', 'scratch_unet']}


def preprocess(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    resized = gray.shape != (H, W)
    if resized:
        gray = cv2.resize(gray, (W, H), interpolation=cv2.INTER_AREA)
    img = gray.astype(np.float32) / 255.0
    img = (img - img.mean()) / max(float(img.std()), 0.05)
    return gray, torch.from_numpy(img)[None, None], resized


@torch.inference_mode()
def predict_probs(model, x):
    x = x.to(DEVICE)
    total = 0.0
    for dims in TTA_FLIPS:
        inp = torch.flip(x, dims=dims) if dims else x
        seg, _ = model(inp)
        seg = torch.sigmoid(seg.float())
        if dims:
            seg = torch.flip(seg, dims=dims)
        total = total + seg
    return total / len(TTA_FLIPS)


def postprocess(prob_u8, tau, min_area):
    pred = (prob_u8 >= tau * 255).astype(np.uint8)
    if pred.any() and min_area > 0:
        _, labels, stats, _ = cv2.connectedComponentsWithStats(pred, connectivity=8)
        keep = stats[:, cv2.CC_STAT_AREA] >= min_area
        keep[0] = False
        pred = keep[labels].astype(np.uint8)
    return pred


def rle_encode(mask):
    flat = mask.flatten(order='F').astype(np.uint8)
    padded = np.concatenate([[0], flat, [0]])
    runs = np.where(padded[1:] != padded[:-1])[0] + 1
    runs[1::2] -= runs[0::2]
    return ' '.join(map(str, runs))


def overlay(gray, masks):
    rgb = np.repeat(gray[..., None], 3, axis=2).astype(np.float32)
    for k in range(len(CLASSES)):
        m = masks[k].astype(bool)
        rgb[m] = 0.5 * rgb[m] + 0.5 * COLORS[k]
    return rgb.astype(np.uint8)


@spaces.GPU(duration=60)
def segment(image, pipeline_name):
    if image is None:
        raise gr.Error('Please upload an image first.')
    pipeline = PIPELINES[pipeline_name]
    gray, x, resized = preprocess(image)

    probs = torch.stack([predict_probs(MODELS[m], x) for m in pipeline['members']]).mean(0)
    probs_u8 = (probs[0] * 255).round().to(torch.uint8).cpu().numpy()

    masks, rows, gallery = [], [], []
    for k, c in enumerate(CLASSES):
        tau, min_area = pipeline['params'][c]
        mask = postprocess(probs_u8[k], tau, min_area)
        masks.append(mask)
        pixels = int(mask.sum())
        rle = rle_encode(mask) if pixels else ''
        rows.append({'Defect': c, 'Detected': 'Yes' if pixels else 'No', 'Pixels': pixels,
                     'Area %': round(100 * pixels / (H * W), 2), 'Threshold': tau, 'Min area': min_area,
                     'RLE (first runs)': (rle[:60] + ' ...') if len(rle) > 60 else rle})
        gallery.append((mask * 255, f'{c}: {pixels} px'))

    found = [r['Defect'] for r in rows if r['Pixels']]
    summary = f"**Detected:** {', '.join(found)}" if found else '**No defect detected** (clean surface).'
    if resized:
        summary += f'\n\nNote: the image was resized to {W} x {H}, the size the models were trained on.'
    return overlay(gray, masks), summary, pd.DataFrame(rows), gallery


with gr.Blocks(title='SurfaceGuard AI') as demo:
    gr.Markdown(
        '# SurfaceGuard AI: Industrial Surface Defect Segmentation\n'
        'Upload a steel strip image (128 x 800 grayscale, as in the competition). The app finds four defect types '
        'and draws them on the image: **red = defect_a, green = defect_b, blue = defect_c, purple = defect_d**.\n\n'
        'Pipeline: per-image standardisation, 4-view flip test-time augmentation, soft averaging of models, '
        'per-class probability threshold and 8-connected minimum-area filter.'
    )
    with gr.Row():
        with gr.Column(scale=1):
            image_in = gr.Image(type='numpy', label='Input image')
            model_in = gr.Dropdown(list(PIPELINES), value=DEFAULT, label='Model')
            run_btn = gr.Button('Run segmentation', variant='primary')
        with gr.Column(scale=2):
            overlay_out = gr.Image(label='Predicted defects')
            summary_out = gr.Markdown()
    table_out = gr.Dataframe(label='Per-class results')
    gallery_out = gr.Gallery(label='Binary mask per class (white = defect)', columns=1,
                             object_fit='contain', height='auto')

    run_btn.click(segment, inputs=[image_in, model_in],
                  outputs=[overlay_out, summary_out, table_out, gallery_out])

    if EXAMPLES:
        gr.Examples(examples=EXAMPLES, inputs=[image_in, model_in],
                    label='Example strips from the competition (click one, then Run segmentation)')

    gr.Markdown(
        'Course project for the IIT Madras BS Deep Learning & Generative AI course (roll no. 23f3004437). '
        'Models trained on the Kaggle competition *industrial-surface-defect-detection*.'
    )

if __name__ == '__main__':
    demo.queue().launch()
