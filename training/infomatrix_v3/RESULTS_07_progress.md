# 07: RETFound (ViT-L, 304M params) fine-tuning — progress (2–3 Dec 2026)

- **Setup.** Colab T4, `VEYA_07_retfound.py`, same labels, splits and training code as the other three models.
  - Images are 224 px.
  - Weights: `YukunZhou/RETFound_mae_natureCFP`, a gated model downloaded with the user's HF token stored in Colab Secrets.
  - Loading reported 2 missing keys (`fc_norm`) and 2 unexpected keys (`norm`). The final LayerNorm is therefore re-initialised. This is a minor issue.
- **Checkpoints.** Saved to Drive `veya_v2/models/retfound/` (`last.pt` and `best.pt`), so training resumes from where it stopped.
- **Stopped after epoch 5 of 10.** The Colab session disconnected. On reconnecting, the Drive mount waits for the user to confirm in a popup.

Internal validation, using EMA weights:

| Epoch | DR AUC | Glaucoma AUC | Score (best so far) |
|---|---|---|---|
| 1 | 0.733 | 0.839 | 0.694 |
| 2 | 0.760 | 0.888 | 0.773 |
| 3 | 0.774 | 0.909 | 0.802 |
| 4 | 0.782 | 0.917 | 0.815 |
| 5 | 0.789 | 0.926 | 0.824 (cataract AUC 0.997) |

**Early reading.**
- **DR:** RETFound at 224 px is far below the current three-model mean (validation AUC 0.932). 224 px is probably too small for microaneurysms.
- **Glaucoma:** also below the current three-model mean (validation AUC 0.965), but still rising.
- **Inclusion rule.** RETFound joins a disease vote only if it improves that disease's **internal validation** AUC of the mean. This rule was fixed in advance. External sets are reported afterwards and never used for the decision.

## Update 3 Dec, 08:30
- The night session reached the end of epoch 5, then the Colab GPU quota ran out ("cannot connect to GPU due to usage limits").
- Drive checkpoints are unreliable when Colab kills the VM: writes made shortly before the kill do not always reach Drive.
  - The night run had to restart from the beginning of epoch 3.
  - On Drive, `best.pt` now loads as epoch 3, even though the run log reported a better checkpoint at epoch 5.
- A CPU-only evaluation (07b) runs at about 45 s per batch of 16, roughly 3 h for 3,914 images. It was stopped, because it would only have scored the epoch-3 weights.
- **Next step:** when the GPU quota returns, re-run `VEYA_07_retfound.py` to resume, then export predictions on the GPU and apply the val-only inclusion rule.
- **Current expectation:** at 224 px RETFound is weaker than the 3-model mean on both DR and glaucoma. It will join a vote only if it raises the internal-val AUC of that disease's mean.
