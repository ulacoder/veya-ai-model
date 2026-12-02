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
| 5 | 0.789 | 0.922 | 0.822 |

**Early reading.**
- **DR:** RETFound at 224 px is far below the current three-model mean (validation AUC 0.932). 224 px is probably too small for microaneurysms.
- **Glaucoma:** also below the current three-model mean (validation AUC 0.965), but still rising.
- **Inclusion rule.** RETFound joins a disease vote only if it improves that disease's **internal validation** AUC of the mean. This rule was fixed in advance. External sets are reported afterwards and never used for the decision.
