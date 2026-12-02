# 06e — Optic-disc model switched on in the server: int8 check and glaucoma threshold for the 4-vote mean

Server files: `model_bundle/ensemble/disc_seg.onnx` (fp32, 14.6 MB) and `glaucoma_disc_cls.onnx` (int8, 20 MB), exported by
notebook 06a **version 2** (Kaggle scriptVersionId 376759191; PAPILA AUC 0.8157, 13,176 training images). Code: `disc.py`.

## 1. Compression check (done before choosing the files)
| Check | Result |
|---|---|
| Segmentation net in int8 | **broken**: disc found in 4/40 real ODIR photos (fp32: 39/40) → kept in fp32 |
| fp32 seg + int8 classifier vs all-fp32, 40 photos | mean abs diff 0.004, max 0.02 |
| Same, 150 labelled ODIR photos (60 glaucoma) | AUC fp32 0.719, deployed 0.732, Spearman 0.966 → no loss |
| Server peak memory (3 models + disc) | +38 MB (all-fp32 would be +97 MB; Render limit 512 MB) |

## 2. Overlap checks
- Veya's 488 PAPILA images are only in `test_ext` (never train/val): the external PAPILA results stand.
- The disc model (06a) was trained on all SMDG except PAPILA, plus AIROGS-light. Veya's internal glaucoma val/test contain
  SMDG (EyePACS-Glaucoma, G1020, ORIGA, REFUGE, ...) and AIROGS images, so internal numbers for the disc model are optimistic.
  They are reported separately below. ODIR images may also partly overlap through SMDG's OIA-ODIR subsets.

## 3. Threshold for the 4-vote mean (internal validation only)
Glaucoma = mean of 4 votes (EfficientNetV2-S, ConvNeXt-S, ViT-B DINOv2, disc model). Threshold and doubt zone from
`brain.best_threshold` / `brain.doubt_zone` on the internal **validation** split (n = 1,891, 523 glaucoma), the same rule
used for the 3-model mean. Deployed disc model, 3,485 val+test images, disc found in 98.5%.

- Threshold **0.364** (3-model mean: 0.475); doubt zone **[0.174, 0.554]** (3-model: [0.255, 0.695]).

| Glaucoma AUC | n (pos) | Mean of 3 | Disc model alone | **Mean of 4** |
|---|---|---|---|---|
| Internal val | 1,891 (523) | 0.9650 | 0.9553 | 0.9680 |
| **Internal test** | 1,594 (440) | 0.9655 | 0.9509 | **0.9691** |
| Test, sources not used to train the disc model (ODIR, EyePACS, DDR) | 743 (42) | 0.9697 | 0.9615 | **0.9725** |
| Test, SMDG + AIROGS (seen by the disc model) | 851 (398) | 0.9473 | 0.9512 | 0.9539 |

Operating point on internal test: mean of 3 at its threshold — sensitivity 0.877, specificity 0.903;
mean of 4 at the new threshold — sensitivity **0.889**, specificity 0.897.

External (from 06b/06d, unchanged): PAPILA 0.843, HYGD 0.809, RFMiD optic-disc cupping 0.851 (mean of 3: 0.837 / 0.809 / 0.817).

## Decision
The 4-vote mean is not worse than the 3-model mean on any split, including the subset the disc model never saw, so it is
switched on in `ensemble.json` (branch only, not `master`). The previous glaucoma threshold and doubt zone are kept in the file as
`mean3_glaucoma_threshold` / `mean3_glaucoma_doubt_zone` to switch back.

Full-server test (FastAPI TestClient, real ODIR photos): /health lists 4 networks, final glaucoma = mean of the 4 votes,
explanation text shows all 4 opinions; ~3.1 s per image with 1 thread in this container.
Per-image disc predictions are saved on Drive: `veya_v2/preds/disc_{val,test}.npz`, summary `disc_threshold_06e.json`.
