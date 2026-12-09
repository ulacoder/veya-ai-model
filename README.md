# Veya AI — screening for diabetic retinopathy, glaucoma and cataract

Veya is a 3D-printed adapter that turns a smartphone into a fundus camera, plus an AI that reads the photo and checks it
for three eye diseases: **diabetic retinopathy (DR), glaucoma and cataract**. The goal is screening in clinics and
villages that have no ophthalmologist; a positive or uncertain answer means "refer to an eye doctor", not a diagnosis.

Team: Ulagat Nurtas and Abilmansur Tolendi, NIS Kokshetau, Kazakhstan. Project started in June 2026.

## Latest results (research ensemble, December 2026)

Seven neural networks were trained on **236,367 retinal photos** from 15 public datasets (EyePACS, APTOS, DDR, ODIR,
SMDG, AIROGS, JustRAIGS, DeepDRiD, Eye Diseases Classification, Cataract Dataset, Messidor-2, DRTiD, LAG, ACRIMA,
Eye Disease Image Dataset):
near-duplicates removed, split by patient. Ensemble members and thresholds were chosen on validation only;
the test sets were looked at once, for this report.

| Disease | Internal test (new patients) | External test (other clinics, never used in training) |
|---|---|---|
| DR that needs a doctor (grade ≥ 2) | finds 87 of 100 sick, clears 94 of 100 healthy (AUC 0.964, n = 11,902) | **finds 95 of 100 sick, clears 84 of 100 healthy** (AUC 0.976, IDRiD, India, n = 510) |
| Glaucoma | finds 85 of 100 sick, clears 96 of 100 healthy (AUC 0.977, n = 12,266) | AUC 0.860 (PAPILA, Spain, n = 420) — the validation threshold does not transfer to this camera yet |
| Cataract | finds 82 of 100 sick, clears 99.9% of healthy (AUC 0.994, n = 914) | no public external set with cataract labels |

For reference, IDx-DR (the first FDA-cleared autonomous DR system) reported 87.2% sensitivity and 90.7% specificity.
95% confidence intervals, per-model numbers and ROC curves are in `training/infomatrix_v3` (notebooks 08d/08e).

Models: EfficientNetV2-S (512 px), ConvNeXt-Small (384 px), ViT-B/14 DINOv2 (224 px) and RETFound-DINOv2
ViT-L (224 and 448 px; foundation model of Moorfields / UCL, weights `YukunZhou/RETFound_dinov2_meh`).
Final ensemble: DR — EfficientNetV2-S + ConvNeXt; glaucoma — RETFound-DINOv2 + EfficientNetV2-S; cataract — ViT.

![Where the AI looks](docs/img/gradcam_v5.jpg)

Grad-CAM of three models: for glaucoma the network looks at the optic disc, for DR at haemorrhages and exudates,
for cataract at the haze over the whole image.

**Known gaps.** All training photos come from desk fundus cameras. Thresholds for a new camera (including the Veya
adapter) must be calibrated on a local set of adapter photos with an ophthalmologist's diagnosis; this is the next step,
together with a clinic pilot. A study of training with a simulated smartphone-adapter look (vignetting, LED glare,
blur, noise) is running (notebook 08f).

The live API below still serves the earlier v3 ensemble; the models above will replace it after the adapter study.

## Training code

- `training/veya_v2/` — data preparation (`data_prep.py`), multi-task training (`train.py`: DR grade 0–4, DR,
  glaucoma, cataract), the MLP "brain" (`brain.py`) and figures (`viz.py`: ROC, UMAP, Grad-CAM).
- `training/infomatrix_v3/` — Kaggle notebooks, run in order: 08a/08a5 build the dataset, 08b/08c/08f train,
  08d/08e/08g evaluate. Each notebook is one line that pulls its script from this repository.

## Endpoints

- `GET /health` — model status
- `POST /predict?lang=ru|en|kk&explain=true&heatmap=true` — multipart field `file` with a JPG/PNG fundus image. Response:
  - `result` — same keys as v1 (`dr_grade`, `glaucoma`, `cataract`) plus `dr`;
  - `screening` — per disease `probability`, `threshold`, `status` (`positive` / `negative` / `uncertain`) with Russian labels,
    `dr_stage`, and `overall.status` (`healthy` / `disease_suspected` / `refer`) with a Russian message;
  - `explanation` — why the AI answered so: `summary`, per-disease `findings` (`title`, `evidence` sentences,
    `attention` share per retinal region — optic disc / macula / vascular arcades / periphery, `hotspots` with sector and
    distance from the macula in disc diameters), `image_quality`, `macula_involved`, and `heatmaps` (Grad-CAM overlays,
    base64 JPEG) for every flagged disease;
  - `recommendations` — `urgency` (`routine` / `planned` / `soon` / `urgent`), `timeframe` (e.g. "срочно, в течение 24–72 часов"),
    `headline`, `by_disease` actions and exams, `general` advice and `red_flags` that need emergency care.
- `GET /model` — thresholds and test metrics
- `GET /docs` — interactive API docs

## Local run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

## Docker

```bash
docker build -t veya-inference .
docker run --rm -p 8000:8000 veya-inference
```

## Deploy

- **Render** (free plan): New → Blueprint → this repo. `render.yaml` sets everything up and redeploys on every push to `master`.
- **Hugging Face Spaces**: manual workflow `Deploy to Hugging Face Space` (needs `HF_TOKEN` secret; Docker Spaces need a PRO plan).

## Ensemble: three models + the brain

When `model_bundle/ensemble/` exists the server switches to the full VEYA v2 ensemble by itself
(`VEYA_ENSEMBLE=0` forces the single model). EfficientNetV2-S, ConvNeXt-Small and ViT-B/14 DINOv2 each give their
opinion; the MLP "brain" (NumPy port of `training/veya_v2/brain.py`) takes their probabilities and embeddings and
**always makes the final decision**. `/predict` then also returns `ensemble.models` (each network's opinion) and
the explanation names the brain's decision; `/health` shows `"ensemble": {..., "decision": "brain"}`.

Build the bundle from the training checkpoints (`best.pt` of each model and `brain.pt`, any folder layout):

```bash
pip install -r tools/requirements-ensemble.txt
python tools/export_ensemble.py --src path/to/unzipped_checkpoints
```

If no EfficientNetV2-S `best.pt` is found, the deployed `model_bundle/model.onnx` is reused. ConvNeXt and ViT are
int8-quantized (drift ≤ 0.0002 in probability); weights live in `*.weights` files that ONNX Runtime memory-maps,
so peak anonymous RAM stays ~360 MB, the same as the single model, and a request takes ~3 s on one CPU core.

## Explanations (Grad-CAM without PyTorch)

`tools/add_explain_outputs.py` adds the last feature maps of both TTA passes to `model.onnx` (`feat`, `feat_flip`) and saves
the head weights to `model_bundle/explain_head.npz`; `explain.py` computes Grad-CAM from them analytically. Probabilities are
unchanged (checked to 1e-7). Run the tool again after every ONNX export. Adds ~1 s per request and no noticeable memory.

## After retraining

VEYA v2 models are trained and exported in Google Colab (notebooks `VEYA_02_train_models` and `VEYA_05_export_onnx`).
The export writes `model.onnx` (normalisation + flip-TTA + softmax/sigmoid inside the graph) and `model_config.json`
to `MyDrive/veya_v2/export/`; copy both into `model_bundle/`. `best_model.pth`, `inference.py` and `tools/export_onnx.py`
belong to the previous EfficientNet-B4 model; `main.py` still serves that format if its config is restored.

The model is a screening aid, not a diagnosis. Validate performance clinically before use.
