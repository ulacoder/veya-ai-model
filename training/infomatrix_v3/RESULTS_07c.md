# 07c: RETFound on CSDI (external cataract test)

**Set.** CSDI, 187 images from Peking University Third Hospital, each with a cataract severity score from 0 to 10. CSDI was not used for training, for choosing the threshold, or for the decision to add RETFound to the cataract vote (that decision was made on internal validation in 07).

**Run.** Kaggle notebook "VEYA 07c RETFound CSDI cataract", version 3, CPU. RETFound weights come from 07k2 `best.pt`, with flip TTA. The mean-3 probabilities are the live server's output from 06f (`csdi_preds_06f.csv`). mean 4 = (3·mean 3 + RETFound) / 4. Its threshold, 0.8140, was chosen on internal validation by the same rule as the live threshold.

| | Spearman vs severity | AUC normal vs mild+ | AUC normal vs moderate+ |
|---|---|---|---|
| mean 3 (live server) | 0.807 | 0.947 | 0.984 |
| RETFound alone | **0.869** | 0.960 | 0.991 |
| **mean 3 + RETFound (mean 4)** | 0.858 | **0.971** | **0.994** |

Share of images flagged as cataract, by severity grade:

| Grade | n | mean 3 at 0.8096 | mean 4 at 0.8140 |
|---|---|---|---|
| Normal (0–1) | 9 | 0% | 0% |
| Acceptable (1–3) | 30 | 0% | 0% |
| Mild (3–5) | 39 | 2.6% | 2.6% |
| Moderate (5–7) | 48 | 6.2% | 6.2% |
| Severe (7–10) | 61 | 41.0% | 42.6% |

**Conclusion**
- **Ranking improves on an untouched external set.** Adding RETFound raises the correlation with severity from 0.81 to 0.86 and both AUCs. This supports the decision made on internal validation in 07.
- **The operating point does not move.** Only 1 more severe case is flagged. The internal threshold is still far too strict for this camera (see 06f and 06g). RETFound improves the ordering of the scores but does not fix their calibration across hospitals.
- **Caveats.**
  - Only 9 images are graded "normal", so the AUCs are uncertain. Spearman uses all 187 images and is the more stable number.
  - No confidence interval for the difference was computed in this run.
- **What follows.**
  - Cataract needs training and calibration data from more sources and cameras. The ODIR labels alone are not enough.
  - CSDI stays an external test. It is not used to choose a threshold.

Files: `VEYA_07c_csdi_retfound.py`. Kaggle outputs: `results_07c.json`, `csdi_preds_07c.csv`.
