# 06a v3 — disc-crop glaucoma model with a stricter duplicate threshold (Kaggle, 6,689 s)

Change vs v2: AIROGS images count as duplicates of SMDG only at Hamming distance ≤ 8 (v2: ≤ 16). Borderline
images (distance 9–16, n = 1,194) are used for training only and never for validation. Everything else is identical
(same seed, epochs, augmentations, checkpoint rule = best internal validation AUC).

Distance histogram (bins 0,3,5,8,10,12,16,24,32,48,257): 2509, 1141, 862, 329, 272, 618, 1080, 1243, 1369, 117.
True duplicates sit at 0–5; the valley is around 10–12.

| | v2 (official) | v3 |
|---|---|---|
| Training images | 13,176 | 14,370 (+1,194) |
| Internal validation AUC | 0.966 [0.959–0.973] | 0.961 [0.953–0.969] (val set differs, not directly comparable) |
| **PAPILA AUC (external)** | **0.816 [0.753–0.877]** | **0.820 [0.758–0.877]** |
| PAPILA sensitivity at 90% specificity | 0.644 | 0.690 |
| PAPILA, suspects counted as glaucoma | 0.754 | 0.743 |
| Disc localisation on PAPILA | 100% inside disc, median error 0.020 DD | same |

## Decision
v3 is not meaningfully better (+0.004 AUC, confidence intervals almost identical). **v2 stays the official disc model**,
which is also the one used in the 06b/06d fusion results. Note for the server: the notebook's latest output is now v3,
so the ONNX files must be taken from the v2 version output.

## What we learned
More training images from the same sources did not help on a new clinic. In both runs the PAPILA monitor peaked in
the first epochs and drifted down while internal validation kept rising: the model learns source-specific patterns.
The next lever is diversity (new sources/cameras) or stronger regularisation chosen on internal data, not more of the
same data. PAPILA was only monitored, never used to pick a checkpoint.
