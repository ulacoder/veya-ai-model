# 06c — Image quality gate (Kaggle, GPU, 2,974 s, v3)

Model: EfficientNet-B0, 384 px, 8 epochs. Training: DeepDRiD expert quality labels + synthetic defects made from good
photos (defocus, motion blur, dark, overexposed, glare, retina out of frame; no haze, so cataract eyes are not rejected).
Threshold fixed in advance as the 10th percentile of scores of expert-"good" validation photos, i.e. at most ~10% of good
photos may be rejected. Checkpoint chosen on DeepDRiD validation (expert labels only).

| Check | Result |
|---|---|
| DeepDRiD validation, expert good/bad labels (n=400) | AUC **0.791** |
| At the fixed threshold | keeps 90.1% of good photos, catches **44%** of bad ones |
| Synthetic defects caught | defocus 100%, motion 100%, dark 100%, overexposed 99.5%, glare 97.3%, out of frame 100% |
| Clean good photos wrongly rejected (synthetic test) | 9.3% |
| HYGD (Israel, n=747): Spearman vs expert quality score | ρ = 0.23 (p = 3e-10) |
| HYGD rejected at the threshold | **36.9%** (too many: different camera, not worse photos) |
| DeepDRiD DR with the production ensemble, all photos (n=400) | any-DR AUC 0.922, referable-DR AUC 0.944 |
| Same, only photos the gate accepts (n=287) | any-DR AUC 0.917, referable-DR AUC 0.942 |

## Honest reading
- The gate reliably catches **gross** problems (blur, darkness, glare, retina outside the frame): 97–100%.
- It is weak on the **subtle** quality problems that experts mark (catches 44% at the safe threshold).
- It does **not** make the DR answers more accurate on DeepDRiD: AUC on accepted photos is the same or slightly lower.
  The production ensemble already copes with the photos experts call "bad".
- On a new camera (HYGD) it rejects far too many photos (37%).

## Decision
Do not use it as a hard block. Use it only as a soft hint to the user ("photo looks blurred / too dark, please retake"),
and only for the gross-defect cases it is good at. This is also a useful negative result for the jury: we measured whether
a quality filter helps accuracy, and on this data it does not.

Outputs (Kaggle notebook "VEYA 06c quality gate"): quality_gate.onnx/.pt, quality_gate_config.json, results_06c.json,
deepdrid_test_preds.csv, hygd_quality_gate.csv.
