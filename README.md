# VEYA Fundus Inference API

![Tests](https://github.com/ulacoder/veya-ai-model/actions/workflows/test.yml/badge.svg?branch=master)

FastAPI service for the VEYA fundus model.

**Current model: `veya-v3-mean-ensemble-disc`.** Three networks look at the whole photo (EfficientNetV2-S, ConvNeXt-Small,
ViT-B/14 DINOv2). Diabetic retinopathy and cataract = the mean of the three. Glaucoma = the mean of four votes: the same three
plus an optic-disc model, which is two networks (one finds the disc, one looks at its close-up). A sixth network only advises
to retake a bad photo. The seventh, the MLP "brain", is kept in the bundle but switched off: on photos from other clinics the
plain mean was more accurate (`training/infomatrix_v3/RESULTS_06b.md`).

Trained on public datasets with near-duplicate removal and a patient-level split; IDRiD and PAPILA are held out as an external test.
The server uses ONNX Runtime, no PyTorch and no GPU. Current thresholds and metrics: `model_bundle/ensemble/ensemble.json` and `GET /model`.

No LLM is involved: these are image networks, and the advice text comes from written rules in `explain.py`.

## Test metrics of the current model

| Test set | Disease | AUC |
|---|---|---|
| Internal test (patients not seen in training) | Diabetic retinopathy | 0.938 |
| | Glaucoma (4 votes, n = 1594) | 0.969 |
| | Cataract | 0.966 |
| IDRiD, other clinic | Diabetic retinopathy | 0.967 |
| RFMiD, other clinic | Diabetic retinopathy | 0.980 |
| PAPILA, other clinic and camera | Glaucoma | 0.843 |
| HYGD, other clinic and camera | Glaucoma | 0.809 |

On the internal test glaucoma is found in 89 of 100 sick eyes, and 90 of 100 healthy eyes are let go correctly.

Known weak points:
- Glaucoma is less accurate on unfamiliar cameras, so the threshold has to be calibrated for each camera.
- At the 0.81 threshold cataract is missed too often on a new camera. Scores from 0.50 to 0.81 are therefore reported as
  "check needed" (`training/infomatrix_v3/RESULTS_06h.md`).
- Accuracy on photos taken through the VEYA phone adapter has not been measured yet.

## Endpoints

- `GET /health` — model status
- `POST /predict?lang=ru|en|kk&explain=true&heatmap=true` — multipart field `file` with a JPG/PNG fundus image. Response:
  - `result` — same keys as v1 (`dr_grade`, `glaucoma`, `cataract`) plus `dr`;
  - `screening` — per disease `probability`, `threshold`, `status` (`positive` / `negative` / `uncertain`) with Russian labels,
    `dr_stage`, and `overall.status` (`healthy` / `disease_suspected` / `refer` / `ungradable`) with a Russian message;
  - `gradable` — `false` when the quality net rejects the photo and no optic disc is found: there is no result, the photo must be retaken;
  - `quality_hint` — `retake_suggested` for a readable but weak photo;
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

## Ensemble

When `model_bundle/ensemble/` exists the server switches to the full VEYA v2 ensemble by itself
(`VEYA_ENSEMBLE=0` forces the single model). EfficientNetV2-S, ConvNeXt-Small and ViT-B/14 DINOv2 each give their
opinion. `"decision"` in `ensemble.json` says how they are combined: `"mean"` (current) or `"brain"` (the MLP from
`training/veya_v2/brain.py`). `/predict` also returns `ensemble.models` (each network's opinion) and `/health` shows the decision rule.

Build the bundle from the training checkpoints (`best.pt` of each model and `brain.pt`, any folder layout):

```bash
pip install -r tools/requirements-ensemble.txt
python tools/export_ensemble.py --src path/to/unzipped_checkpoints
```

If no EfficientNetV2-S `best.pt` is found, the deployed `model_bundle/model.onnx` is reused. ConvNeXt is int8-quantized,
ViT is kept in fp32. Weights live in `*.weights` files that ONNX Runtime memory-maps.

One photo is analysed at a time and at most four wait; the next one gets `503` with `Retry-After`. Phone photos above
20 MP are opened at 1/2, 1/4 or 1/8 size, because the networks look at 512 px and the server has 512 MB of memory.

## Explanations (Grad-CAM without PyTorch)

`tools/add_explain_outputs.py` adds the last feature maps of both TTA passes to `model.onnx` (`feat`, `feat_flip`) and saves
the head weights to `model_bundle/explain_head.npz`; `explain.py` computes Grad-CAM from them analytically. Probabilities are
unchanged (checked to 1e-7). Run the tool again after every ONNX export. Adds ~1 s per request and no noticeable memory.

## Tests

```bash
pip install -r requirements.txt pytest httpx
python tools/join_weights.py model_bundle/ensemble
pytest -q tests
```

## After retraining

VEYA v2 models are trained and exported in Google Colab (notebooks `VEYA_02_train_models` and `VEYA_05_export_onnx`).
The export writes `model.onnx` (normalisation + flip-TTA + softmax/sigmoid inside the graph) and `model_config.json`
to `MyDrive/veya_v2/export/`; copy both into `model_bundle/`.

The model is a screening aid, not a diagnosis. Validate performance clinically before use.
