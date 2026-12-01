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

## Update (06b v4 + 06d): adding the optic-disc model from 06a

06b v4 reran with the 06a weights attached (v3 ran without them by mistake; its production numbers are identical).
06d (`VEYA_06d_fusion.py`, Kaggle notebook "VEYA 06d fusion mean3 plus disc") recomputes fusion on the same
per-image predictions, this time with the **new** decision rule (mean of 3 models). Two variants were fixed
before evaluation, no weights tuned on these sets. Δ = paired bootstrap difference vs mean of 3 models.

| Glaucoma AUC [95% CI] | PAPILA (n=420) | HYGD (n=747) | RFMiD disc cupping (n=640) |
|---|---|---|---|
| Brain (production) | 0.778 | 0.767 | 0.807 |
| Mean of 3 models (new decision) | 0.837 [0.779–0.889] | 0.809 [0.774–0.841] | 0.817 [0.755–0.876] |
| Disc model alone (06a) | 0.816 [0.753–0.877] | 0.762 [0.726–0.796] | 0.831 [0.786–0.876] |
| A: 0.5·mean3 + 0.5·disc | 0.840, Δ +0.003 [−0.022, +0.030] | 0.804, Δ −0.005 [−0.018, +0.008] | **0.860, Δ +0.043 [+0.008, +0.083]** |
| **B: equal mean of 4 models** | **0.843, Δ +0.006 [−0.008, +0.021]** | **0.809, Δ +0.000 [−0.006, +0.007]** | **0.851, Δ +0.034 [+0.011, +0.064]** |
| Brain + disc (06b fusion_mean) | 0.832 | 0.775 | 0.855 |

PAPILA with suspects counted as glaucoma (n=488): mean3 0.752, A 0.765, B 0.763.

**Reading.** Variant B (the disc model as a 4th equal voter) is never worse than the mean of 3 and is
significantly better on optic-disc cupping in RFMiD (3 different cameras, India). On the two gold-standard glaucoma
sets the gain is small and within noise. B is the safer choice and the planned glaucoma decision for v3.
