# 07: RETFound (ViT-L, 304M parameters) as a 4th full-image model

**Training.** Kaggle notebook "VEYA 07k2 RETFound ViT-L", 2×T4. It is a copy of the k1 notebook with the same 6 public datasets attached.
- The data is rebuilt by `data_prep` from the same public datasets: 125,760 images.
- The split differs by a few dozen images from the Colab split. `align_preds` keeps only images that every model saw in the same split.
- Weights `YukunZhou/RETFound_mae_natureCFP`, 224 px, 10 epochs, 4.8 h. The best epoch (10) was chosen on internal validation.
- Code: `VEYA_07k_retfound_kaggle.py`. Comparison: `VEYA_07_compare.py`, output in `results_07.json`.

**Inclusion rule** (fixed in advance): RETFound joins a disease's vote only if the mean of the 3 models plus RETFound has a higher **internal-validation** AUC than the mean of the 3 models alone. Test and external sets are reported afterwards.

In the table, "mean 3" is the mean of the 3 current models and "+RETFound" is that mean with RETFound added.

| AUC | RETFound alone | mean 3 | +RETFound | Δ (95% bootstrap CI) |
|---|---|---|---|---|
| **DR**, val (n=13,259) | 0.801 | 0.932 | 0.929 | −0.003 [−0.004; −0.002] |
| DR, test (n=11,183) | 0.815 | 0.938 | 0.936 | −0.002 [−0.003; −0.001] |
| DR, IDRiD (external, n=510) | 0.935 | 0.967 | 0.958 | −0.009 [−0.015; −0.003] |
| **Glaucoma**, val (n=1,835) | 0.940 | 0.9646 | 0.9645 | 0.000 [−0.002; +0.002] |
| Glaucoma, test (n=1,547) | 0.942 | 0.966 | 0.966 | 0.000 |
| Glaucoma, PAPILA (external, n=420) | 0.836 | 0.844 | 0.849 | +0.005 [−0.005; +0.017] |
| **Cataract**, val (n=834, 35 positive) | 0.997 | 0.9985 | **0.9991** | +0.001 [−0.000; +0.002] |
| Cataract, test (n=730, 34 positive) | **0.989** | 0.967 | **0.986** | +0.019 [−0.000; +0.051] |

**Decision under the rule**
- **DR: not included.** It is worse on validation, test and IDRiD. At 224 px RETFound misses the small lesions: alone it scores 0.80, against 0.94 for EfficientNetV2-S at 512 px.
- **Glaucoma: not included.** There is no gain on validation. PAPILA rises by +0.005, but that is within noise, and PAPILA cannot be used to decide.
- **Cataract: included.** Validation goes up. On the internal test, which was not used for the decision, the mean rises from 0.967 to 0.986, and RETFound alone (0.989) is the best single cataract model.

**Caveats**
- Cataract has only 35 and 34 positive images in validation and test, so the confidence interval touches 0.
- The next honest check is CSDI (06f, external, 187 images, not used for any decision). The question is whether mean 3 + RETFound raises cataract sensitivity there.
- **Deployment.** ViT-L is 304M parameters, about 1.2 GB in fp32 and about 0.3 GB in int8. It does not fit the 512 MB Render server together with the other models. It can run in the offline laptop demo; on the server it would need a larger instance.
