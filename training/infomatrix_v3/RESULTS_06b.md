# 06b: external validation of the production ensemble (commit 2fc04e7)

Run on Kaggle, 1 Dec 2026, 4 734 s. External sets were never used for training or tuning. 95% CI = bootstrap, 2 000 resamples.

## Glaucoma (AUC [95% CI], sensitivity at 90% specificity)

| System | PAPILA (Spain), n=420, 87 pos | HYGD (Israel), n=747, 548 pos |
|---|---|---|
| Production (brain v3) | 0.778 [0.721–0.831], 43.7% | 0.767 [0.729–0.801], 45.8% |
| Simple mean of 3 models | **0.837 [0.779–0.889], 65.5%** | **0.809 [0.774–0.841], 52.2%** |
| EfficientNetV2-S | 0.826, 63.2% | 0.721, 47.1% |
| ConvNeXt-Small | 0.842, 69.0% | 0.814, 58.6% |
| ViT-B/14 DINOv2 | 0.807, 63.2% | 0.809, 53.6% |

PAPILA with suspects counted as glaucoma (n=488): brain 0.683. HYGD higher-quality half (n=377): brain 0.772.

## Diabetic retinopathy: RFMiD test set (India), n=640, 124 pos

| System | AUC [95% CI] | Sens. at 90% spec. |
|---|---|---|
| Production (brain v3) | 0.969 [0.958–0.980] | 95.2% |
| Simple mean of 3 models | **0.980 [0.970–0.989]** | 97.6% |

Optic-disc cupping (RFMiD ODC, n=640, 91 pos): brain 0.807.

## Takeaway
The brain meta-model generalises worse than a plain mean of the three base models on all three external sets
(it was fitted on the internal validation split and appears to overfit source-specific patterns).
Next: switch the decision to the mean (thresholds re-derived on internal validation only) or retrain the brain with source-grouped CV.
