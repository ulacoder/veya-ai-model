# VEYA Fundus Inference API

FastAPI service for the VEYA fundus model.

**Current model: `veya-v3-mean-ensemble-disc`.** Three networks look at the whole photo (EfficientNetV2-S, ConvNeXt-Small,
ViT-B/14 DINOv2). Diabetic retinopathy and cataract = the mean of the three. Glaucoma = the mean of four votes: the same three
plus an optic-disc model, which is two networks (one finds the disc, one looks at its close-up). A sixth network only advises
to retake a bad photo. The seventh, the MLP "brain", is kept in the bundle but switched off: on photos from other clinics the
plain mean was more accurate (`training/infomatrix_v3/RESULTS_06b.md`).

Trained on public datasets with near-duplicate removal and a patient-level split; IDRiD and PAPILA are held out as an external test.
The server uses ONNX Runtime, no PyTorch and no GPU. Current thresholds and metrics: `model_bundle/ensemble/ensemble.json` and `GET /model`.

## Test metrics of the earlier single model (VEYA v2)

| | AUC | Accuracy | Sensitivity | Specificity | Accuracy on confident answers (share) |
|---|---|---|---|---|---|
| DR, internal test (n=11 183) | 0.939 | 89.7% | 84.6% | 91.9% | 94.5% (75%) |
| Glaucoma, internal test (n=2 036) | 0.972 | 91.1% | 91.8% | 90.9% | 96.2% (88%) |
| Cataract, internal test (n=730) | 0.964 | 98.9% | 85.3% | 99.6% | 98.9% (100%) |
| DR, external IDRiD (n=510) | 0.973 | 85.3% | 98.8% | 57.7% | 88.8% (89%) |
| Glaucoma, external PAPILA (n=420) | 0.820 | 32.4% | 95.4% | 15.9% | 54.7% (25%) |

DR grade 0–4 (internal): accuracy 84.2%, quadratic kappa 0.847. Glaucoma does not yet transfer well to PAPILA
(over-calls glaucoma on that camera) — treat glaucoma output as "refer for check", not a diagnosis.
Thresholds and the "doubt zone" (answers inside it are returned as `uncertain` → refer to a doctor) are in
`model_bundle/model_config.json` and served at `GET /model`.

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

If no EfficientNetV2-S `best.pt` is found, the deployed `model_bundle/model.onnx` is reused. ConvNeXt and ViT are
int8-quantized (drift ≤ 0.0002 in probability); weights live in `*.weights` files that ONNX Runtime memory-maps,
so peak anonymous RAM stays ~360 MB, the same as the single model, and a request takes ~3 s on one CPU core.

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
to `MyDrive/veya_v2/export/`; copy both into `model_bundle/`. `best_model.pth`, `inference.py` and `tools/export_onnx.py`
belong to the previous EfficientNet-B4 model; `main.py` still serves that format if its config is restored.

The model is a screening aid, not a diagnosis. Validate performance clinically before use.
