# Veya AI v3 (Infomatrix-Asia 2027): work in progress

Notebooks run on Kaggle (GPU T4 x2). Nothing here changes the live server until it is merged into `master`.

| Notebook | What it does |
|---|---|
| `VEYA_06a_glaucoma_disc.ipynb` | Optic-disc segmentation (EfficientNet-B0 + FPN, SMDG masks, PAPILA excluded) → disc crop → glaucoma classifier (EfficientNetV2-S, 384 px). Data: SMDG + EyePACS-AIROGS-light-V2, duplicates removed with a 256-bit perceptual hash. |
| `VEYA_06b_external_validation.ipynb` | Runs the exact production ensemble from this repo (same ONNX, brain, thresholds) on external clinics never used in training: PAPILA (Spain), HYGD (Israel), RFMiD test set (India). Compares brain vs simple vote vs single models, then the new disc model and a fixed 0.5 fusion. 95% bootstrap CIs. |
| `VEYA_06c_quality_gate.ipynb` | Image-quality gate (EfficientNet-B0): DeepDRiD expert quality labels + synthetic smartphone failures (blur, glare, dark, overexposed, out of frame; no haze, so cataract is not rejected). External check on HYGD expert quality scores; DR external test on DeepDRiD. |

Rules used everywhere: checkpoints are chosen on internal validation only; external sets are never used for training or tuning.
