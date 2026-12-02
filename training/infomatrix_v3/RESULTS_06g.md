# 06g: a new cataract threshold from internal validation does not help

**Rule.** It was fixed before the run (see `VEYA_06g_cataract_threshold.py`).
- `low` = the highest threshold that keeps validation sensitivity at or above 0.90.
- `high` = the lowest threshold that keeps validation specificity at or above 0.99.
- Between the two, the answer would be "see a doctor".

The input is the mean of the 3 models' cataract probabilities, the same value the server uses.

**Result** (Colab, Drive `veya_v2/preds`; written to `veya_v2/cataract_threshold_06g.json`):

| | Validation (834 images, 35 with cataract) | Internal test (730 images, 34 with cataract) |
|---|---|---|
| AUC | 0.9985 | 0.9665 |
| Current threshold 0.81: sensitivity / specificity | 1.000 / 0.996 | **0.765** / 0.999 |
| New rule: low = high = 0.942, so no doubt zone | 0.914 / 0.998 | 0.676 / 0.999 |

**Decision: keep the current threshold.**
- On validation the cataract model is almost perfect. The rule therefore pushes the threshold up, not down, and sensitivity on the internal test drops.
- The internal cataract data cannot fix the problem seen on CSDI (06f). Every cataract label comes from one source: ODIR, 313 positive images in total, a single camera type.
- Internal validation and test are therefore "easy" in-domain sets. A threshold chosen on them does not transfer to another hospital.

**What would actually help:** cataract training images from other sources and cameras, so the model's probabilities become less overconfident and better calibrated across domains.
- CSDI must stay an untouched external test.
- The cataract result on CSDI should be re-checked after any retraining, for example after the RETFound model (07).
