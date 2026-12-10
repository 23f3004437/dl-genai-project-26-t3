# Deployment: Gradio app on Hugging Face Spaces

Live app: https://huggingface.co/spaces/23f3004437/industrial-surface-defect-segmentation

- `app.py`: Gradio interface. Upload a 128 x 800 strip (or click an example), choose a model, and get the defect overlay, a per-class table (pixels, area, RLE) and one mask per class.
- `model.py`: model definitions (scratch U-Net, U-Net ResNet-34, FPN EfficientNet-B3/B4) and checkpoint loading.
- `requirements.txt`: packages for the Space.

The default option is the final ensemble (FPN EfficientNet-B4 + B3, public LB 0.70159) with 4-view flip TTA and the per-class threshold / minimum-area settings tuned in the final notebook. The Space runs on ZeroGPU and is kept awake with an UptimeRobot monitor every 5 minutes.

The trained weights (`fpn_effb4.pt`, `fpn_effb3.pt`, `unet_resnet34.pt`, `scratch_unet.pt`) are stored in the Space, not in this repository.
