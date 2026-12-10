# SurfaceGuard AI: Industrial Surface Anomaly Segmentation

**Course:** Deep Learning & Generative AI Project (BSDA2001P), IIT Madras BS in Data Science, T3-2026
**Roll no:** 23f3004437

| | Link |
|---|---|
| Live demo (Hugging Face Space) | https://huggingface.co/spaces/23f3004437/industrial-surface-defect-segmentation |
| Final Kaggle notebook | https://www.kaggle.com/code/fariafaisal/23f3004437-notebook-2026t3 |
| Weights & Biases project | https://wandb.ai/23f3004437-indian-institute-of-technology-madras/23f3004437-t32026 |
| Kaggle competition | industrial-surface-defect-detection |

## 1. Problem
Pixel-level segmentation of four surface defect types (`defect_a` to `defect_d`) on 128 x 800 grayscale industrial strip images. Each image can have no defect, one class, several classes, or several separate regions of one class, so it is a **multi-label** segmentation problem. Every image x class pair is submitted as a run-length-encoded (RLE) mask.

**Metric:** Score = 0.70 x Foreground Dice + 0.20 x False Positive Score + 0.10 x Empty Accuracy.
Predicting nothing at all already scores 0.30, so the model must find defects while staying quiet on clean strips.

**Data:** 11,393 training images (48.4% completely clean, 84.2% of image-class pairs empty) and 3,000 test images. Positive images per class: defect_c 4,100, defect_d 1,707, defect_a 1,081, defect_b 313.

## 2. Models
| # | Model | Type | Parameters |
|---|---|---|---|
| 1 | U-Net, every layer defined in the notebook | **Built from scratch** | 7.8 M |
| 2 | U-Net with ResNet-34 encoder | **Pretrained** (ImageNet) | 24.4 M |
| 3 | FPN with EfficientNet-B3 encoder | Model of choice | 12.5 M |
| 4 | FPN with EfficientNet-B4 encoder | Model of choice | 19.4 M |

All models take 1-channel input at the native 128 x 800 size (no resizing) and have a segmentation head (4 sigmoid masks) plus a small classification head (defect present per class).

## 3. Training
- **Split:** stratified 80/20 holdout by label combination (9,114 train / 2,279 validation images).
- **Input:** grayscale, per-image standardisation; augmentation: horizontal flip, vertical flip, brightness/contrast jitter.
- **Imbalance:** class-balanced sampler (square-root inverse class frequency).
- **Loss:** 0.5 x pixel BCE + 0.5 x soft Dice (positive pairs only) + 0.2 x presence BCE.
- **Optimiser:** AdamW (weight decay 1e-4), one-cycle LR schedule, mixed precision, gradient clipping at 5.
- **Epochs / LR / batch:** scratch 30 / 1e-3 / 16, ResNet-34 20 / 5e-4 / 16, EffB3 25 / 5e-4 / 16, EffB4 25 / 5e-4 / 12.
- **Checkpoint:** best epoch by the official score on the holdout. All runs are tracked in W&B (group `final-models`, plus a `final-model-comparison` table).

## 4. Inference and post-processing
1. 4-view test-time augmentation (original, horizontal, vertical, both flips), each prediction flipped back, probabilities averaged.
2. Soft averaging of the two best models (EfficientNet-B4 + B3).
3. Per-class probability threshold and 8-connected minimum-area filter, tuned on the holdout with the official metric.

Final settings (threshold, min area): defect_a (0.4, 50), defect_b (0.3, 150), defect_c (0.3, 50), defect_d (0.3, 150).

## 5. Results
| Model | Holdout (tau 0.5) | Holdout (tuned) | FG Dice | Public LB |
|---|---|---|---|---|
| U-Net from scratch | 0.6969 | 0.7107 | 0.6143 | - |
| U-Net ResNet-34 | 0.7208 | 0.7279 | 0.6334 | - |
| FPN EfficientNet-B3 | 0.7533 | 0.7614 | 0.6767 | - |
| FPN EfficientNet-B4 | 0.7578 | 0.7654 | 0.6794 | 0.68918 |
| Ensemble of all 4 | 0.7591 | 0.7665 | 0.6827 | - |
| **Ensemble EffB4 + EffB3 (final)** | **0.7633** | **0.7723** | **0.6890** | **0.70159** |

Per-class holdout Dice of the final pipeline: defect_a 0.510, defect_b 0.469, defect_c 0.711, defect_d 0.789.

**What helped:** pretrained encoders, longer training, 4-view flip TTA (+0.015 on the leaderboard), per-class post-processing tuning, and averaging the two best models.
**What did not help:** the classification gate, strong augmentation, a U-Net decoder for EfficientNet, stricter area filters, and blurring test images to match training sharpness.

## 6. Repository structure
```
dl-genai-project-26-t3/
├── notebooks/        final Kaggle notebook, experiments notebook and milestone-1 to milestone-5 notebooks
├── src/
│   ├── utils.py      data loading, RLE, metric, dataset, models, loss, TTA prediction, post-processing
│   ├── train.py      trains the 4 models with W&B logging, tunes post-processing, picks the best ensemble
│   └── inference.py  builds and validates submission.csv with the final ensemble
├── deployment/       Gradio app deployed on Hugging Face Spaces (app.py, model.py, requirements.txt)
├── models/           trained weights are not stored in Git (see the Hugging Face Space or the Kaggle notebook output)
├── reports/          project report
├── data/             competition data is not stored in Git
├── requirements.txt
└── README.md
```

**Branches:** `main` holds the final code; each milestone was developed on its own branch (`milestone-1` to `milestone-5`) and merged into `main` with a pull request. The milestone branches are kept.

## 7. How to run
On a Kaggle GPU notebook with the competition data attached and the `WANDB_API_KEY` secret set:
```bash
pip install -r requirements.txt
python src/train.py --out-dir /kaggle/working
python src/inference.py --ckpt-dir /kaggle/working/checkpoints --out /kaggle/working/submission.csv
```
`train.py` also writes `best_pipeline.json`, which can be passed to `inference.py --pipeline`.

Run the demo app locally (with the four `.pt` files from the Space copied into `deployment/`):
```bash
cd deployment
pip install -r requirements.txt
python app.py
```
