# 06f: external check of cataract on CSDI

**Data.** CSDI (Xie et al., HuggingFace `RainyNight/CSDI`): 187 fundus photos with the authors at Peking University Third Hospital.
Each photo has a cataract severity score from 0 to 10. None of these photos was used in any Veya training, validation or threshold choice.
Veya's cataract training data is ODIR / OIA-ODIR, which is a different source.

**Method.** Kaggle notebook "VEYA 06f cataract CSDI external", version 2. It clones the server code from `master` (`ad0fbbf`) and calls `Ensemble.predict` + `v2_response` + `quality_hint` on every photo.
So the photos go through exactly what the live site does: the cataract probability is the mean of 3 networks and the threshold is 0.8096.
Nothing was tuned on CSDI. Code: `VEYA_06f_cataract.py`.

## Results

| Severity grade | n | Flagged "cataract" at the live threshold | Median probability | "Retake photo" hint shown |
|---|---|---|---|---|
| Normal (0–1) | 9 | 0% | 0.109 | 22% |
| Acceptable (1–3) | 30 | 0% | 0.112 | 40% |
| Mild (3–5) | 39 | 2.6% | 0.128 | 36% |
| Moderate (5–7) | 48 | 6.2% | 0.254 | 23% |
| Severe (7–10) | 61 | **41.0%** | 0.688 | 46% |

- **Ranking works.** The probability rises with severity: Spearman ρ = 0.81, p < 0.001.
  - AUC normal vs mild-or-worse = 0.947 (bootstrap 95% CI 0.904–0.980; 148 vs 9 photos).
  - AUC normal vs moderate-or-worse = 0.984 (0.958–1.000; 109 vs 9 photos).
  - Only 9 healthy eyes come from this source, so the real uncertainty of these AUCs is larger than the bootstrap shows.
- **The live threshold is too strict for this camera.**
  - Detected cases: 25 of 61 severe (41%) and 28 of 109 moderate-or-worse (26%).
  - No false alarms on the 39 normal or acceptable eyes.
  - On the internal test the same threshold gave sensitivity 0.765 and specificity 0.9986. On a new camera and clinic, the probabilities shift down and most positives fall under 0.81.
- **The cataract doubt zone has zero width** ([0.8096, 0.8096] in `ensemble.json`). A mid-range probability, for example 0.5, is therefore reported as "no cataract" instead of "see a doctor".
- **The quality hint fires on 23–46% of cataract eyes.** A lens opacity makes the photo hazy, so this is partly expected, but it also fires on 22% of normal CSDI photos.

## Conclusion
The cataract model recognises cataract on a hospital set it never saw: the ranking is good.

The operating point is the weak part. The threshold was chosen to maximise balanced accuracy on an internal validation set with few cataract positives. It ended up very high and gives almost no sensitivity for moderate cataract on another camera.

## Next step (decided before any change)
- Re-choose the cataract threshold and doubt zone on the **internal validation split only**, with a screening rule: target sensitivity ≥ 0.90, and a non-empty "see a doctor" zone.
- CSDI motivated this change, so CSDI is no longer a clean test for the new threshold. Any CSDI numbers for it must be labelled post-hoc.
- The new operating point must be confirmed on a second external cataract set.
