# 06a — Optic-disc crop glaucoma model (Kaggle, GPU T4 x2, 6,353 s)

The idea: glaucoma shows up at the optic disc (the cup-to-disc ratio), but the full-photo models
see it at low resolution. 06a first finds the optic disc, crops it, and classifies the crop at 384 px.

## Stage 1 — disc segmentation
- Model: EfficientNet-B0 encoder + small FPN decoder, BCE + Dice loss, 12 epochs at 384 px.
- Training masks: 3,103 optic-disc masks from SMDG.
- Validation Dice: **0.956**.
- Localisation on PAPILA (external clinic, never used for training): the predicted disc centre was
  inside the true disc in **100%** of images; median error **0.020 disc diameters**.

## Stage 2 — glaucoma classifier on the disc crop
- Model: EfficientNetV2-S (ImageNet-21k), 14 epochs, OneCycle lr 2e-4, label smoothing,
  smartphone-style augmentations (blur, colour shifts, JPEG, vignetting), flip TTA.
- Data: 13,176 training / 2,324 validation crops (SMDG + EyePACS-AIROGS-light-V2), split by patient
  where possible; near-duplicates removed with a 256-bit dHash.
- Checkpoint chosen **only** by internal validation AUC (best epoch 8). PAPILA was logged every epoch
  for monitoring but never used for selection; its value moved between ~0.81 and ~0.90 across epochs.

| Set | AUC [95% CI] | Notes |
|---|---|---|
| Internal validation (n=2,324) | **0.966** [0.959–0.973] | |
| PAPILA, external (n=420) | **0.816** [0.752–0.875] | sensitivity at 90% specificity = 0.644 |
| PAPILA, suspects counted as glaucoma | 0.754 | harder setting |

## How it compares (PAPILA, same 420 images)
| Model | AUC |
|---|---|
| Production brain (06b) | 0.778 |
| Production mean of 3 models (06b) | 0.837 |
| Disc-crop model alone (06a) | 0.816 |

Alone it is close to the current ensemble, not better. Its value is that it looks at a different
thing (a close-up of the disc), so its errors should differ from the full-photo models. Fusion
(mean of ensemble and disc model, weight 0.5 fixed in advance) is being evaluated in 06b v3 on
PAPILA, HYGD and RFMiD.

## Known issues
- dHash threshold ≤16 was too loose: 5,876 of 9,540 AIROGS images were flagged as duplicates, about
  2,600 more than real. Next run uses 8–10, which will give the classifier more training data.
- "Unexpected keys (bn2 …)" in the log is a timm warning from loading the backbone with
  `features_only`; harmless. ONNX export (disc_seg.onnx, glaucoma_disc_cls.onnx) succeeded.

## Outputs (Kaggle notebook output "VEYA 06a glaucoma disc crop")
results_06a.json, disc_seg.pt / .onnx, glaucoma_disc_cls.pt / .onnx, disc_boxes.csv,
papila_disc_preds.csv, val_disc_preds.csv.
