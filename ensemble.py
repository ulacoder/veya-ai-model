"""VEYA v2 ensemble at inference time: three base models give their opinions, the brain decides.

Files come from tools/export_ensemble.py (model_bundle/ensemble/). Each base model sees the fundus cropped
and resized to its own input size; the brain (NumPy port of training/veya_v2/brain.py) takes every model's
DR-stage probabilities and disease logits (brain v1 also PCA-compressed embeddings) and returns the final probabilities.
The final answer is the brain's, or the plain mean of the three models when ensemble.json has "decision": "mean".
With a "disc" block in ensemble.json (and the ONNX files present), glaucoma also gets a 4th equal vote from the
optic-disc close-up model (disc.py).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

import disc as disc_mod
import quality as quality_mod

MODEL_LABELS = {"effv2s": "EfficientNetV2-S", "convnext": "ConvNeXt-Small", "vit": "ViT-B/14 DINOv2",
                "disc": "Optic-disc model (EfficientNetV2-S on disc crop)"}


def _softmax(v: np.ndarray) -> np.ndarray:
    e = np.exp(v - v.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def _sigmoid(v: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-v))


_erf = np.vectorize(math.erf)


def _gelu(v: np.ndarray) -> np.ndarray:
    return 0.5 * v * (1.0 + _erf(v / math.sqrt(2.0)))


class Brain:
    def __init__(self, path: Path, models: list[str]):
        w = np.load(path)
        self.models = models
        self.mu, self.sd = w["mu"], w["sd"]
        # brain v1 also took PCA-compressed embeddings; brain v3 takes only each model's logits
        self.pca = {m: (w[f"pca_{m}_components"], w[f"pca_{m}_mean"]) for m in models if f"pca_{m}_components" in w}
        self.nets = []
        for i in range(int(w["n_nets"])):
            layers = [(w[f"net{i}_w{j}"], w[f"net{i}_b{j}"]) for j in range(3)]
            self.nets.append((layers, (w[f"net{i}_grade_w"], w[f"net{i}_grade_b"]), (w[f"net{i}_bin_w"], w[f"net{i}_bin_b"])))

    def __call__(self, opinions: dict) -> tuple[np.ndarray, np.ndarray]:
        """opinions[model] = dict(grade_logits [5], bin_logits [3], emb [D]) → (grade probs [5], disease probs [3])."""
        cols = []
        for m in self.models:
            o = opinions[m]
            cols += [_softmax(o["grade_logits"]), o["bin_logits"]]
            if m in self.pca:
                comps, mean = self.pca[m]
                cols.append((o["emb"] - mean) @ comps.T)
        x = (np.concatenate(cols).astype(np.float32) - self.mu) / self.sd
        base = np.concatenate([np.mean([opinions[m]["grade_logits"] for m in self.models], 0),
                               np.mean([opinions[m]["bin_logits"] for m in self.models], 0)])
        grades, bins = [], []
        for layers, (gw, gb), (bw, bb) in self.nets:
            h = x
            for w, b in layers:
                h = _gelu(w @ h + b)
            grades.append(_softmax(gw @ h + gb + base[:5]))
            bins.append(_sigmoid(bw @ h + bb + base[5:]))
        return np.mean(grades, 0), np.mean(bins, 0)


class Ensemble:
    def __init__(self, directory: Path, crop):
        self.dir = Path(directory)
        self.config = json.loads((self.dir / "ensemble.json").read_text(encoding="utf-8"))
        self.crop = crop
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(os.environ.get("ORT_THREADS", "1"))
        opts.enable_cpu_mem_arena = False
        opts.add_session_config_entry("session.disable_prepacking", "1")  # no packed weight copies: −60 MB peak
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.members = []
        for m in self.config["models"]:
            sess = ort.InferenceSession(str(self.dir / m["file"]), opts, providers=["CPUExecutionProvider"])
            self.members.append((m["key"], int(m["size"]), sess, [o.name for o in sess.get_outputs()]))
        self.keys = [k for k, *_ in self.members]
        self.brain = Brain(self.dir / self.config["brain"]["file"], self.keys)
        # optional optic-disc glaucoma model (Veya AI v3, notebook 06a): a 4th equal vote for glaucoma only.
        # Loaded only when ensemble.json has a "disc" block AND both ONNX files are present.
        self.disc = None
        dc = self.config.get("disc")
        if dc and disc_mod.DiscModel.available(self.dir, dc.get("seg_file", "disc_seg.onnx"), dc.get("cls_file", "glaucoma_disc_cls.onnx")):
            self.disc = disc_mod.DiscModel(self.dir, dc.get("seg_file", "disc_seg.onnx"), dc.get("cls_file", "glaucoma_disc_cls.onnx"),
                                           int(dc.get("seg_size", 384)), int(dc.get("cls_size", 384)))
        # optional photo-quality hint (notebook 06c): never changes the answer, only suggests a retake
        self.quality = None
        qc = self.config.get("quality")
        if qc and quality_mod.QualityGate.available(self.dir, qc.get("file", "quality_gate.onnx")):
            self.quality = quality_mod.QualityGate(self.dir, qc.get("file", "quality_gate.onnx"), int(qc.get("size", 384)),
                                                   float(qc.get("hint_threshold", 0.0383)))

    def views(self, image: Image.Image) -> tuple[np.ndarray, Image.Image]:
        """Both 512 px views the networks need. After this the full-size photo (36 MB at 12 MP) can be freed."""
        return self.crop(image, int(self.config.get("cache_size", 512))), disc_mod.fundus_square(image)

    def predict(self, base: np.ndarray, square: Image.Image) -> tuple[dict, np.ndarray, dict]:
        """→ (outputs in the single-model layout + feat maps of the CAM model, CAM model input RGB, per-model opinions)."""
        opinions, cam_out, cam_rgb = {}, None, None
        # Same pipeline as training: crop once to the 512 px cache size, then shrink to each model's input
        base_size = int(self.config.get("cache_size", 512))
        for key, size, sess, names in self.members:
            if size == base_size:
                rgb = base
            else:
                small = Image.fromarray(base.astype(np.uint8)).resize((size, size), Image.BOX)
                rgb = np.asarray(small, dtype=np.float32)
            out = dict(zip(names, sess.run(names, {"image": rgb.transpose(2, 0, 1)[None]})))
            opinions[key] = {"grade_logits": out["grade_logits"][0].astype(np.float64),
                             "bin_logits": out["bin_logits"][0].astype(np.float64),
                             "emb": out["emb"][0].astype(np.float32),
                             "probs": {"dr": float(out["dr"][0]), "glaucoma": float(out["glaucoma"][0]),
                                       "cataract": float(out["cataract"][0])}}
            if key == self.config["cam_model"]:
                cam_out, cam_rgb = out, rgb
        if self.config.get("decision", "brain") == "mean":
            # plain mean of the three models: generalises better to unseen clinics than the brain
            grade = np.mean([_softmax(o["grade_logits"]) for o in opinions.values()], 0)
            bins = np.array([np.mean([o["probs"][k] for o in opinions.values()]) for k in ("dr", "glaucoma", "cataract")])
        else:
            grade, bins = self.brain(opinions)
        disc_out = None
        if self.disc is not None:
            disc_out = self.disc.predict(square)
            if self.config.get("decision", "brain") == "mean":
                # glaucoma = equal mean of 4 votes (3 full-image models + disc close-up); fixed before external testing (06d)
                g = [o["probs"]["glaucoma"] for o in opinions.values()] + [disc_out["glaucoma"]]
                bins = bins.copy(); bins[1] = float(np.mean(g))
        outputs = {"dr_grade": grade[None], "dr": bins[0:1], "glaucoma": bins[1:2], "cataract": bins[2:3]}
        if cam_out is not None and "feat" in cam_out:
            outputs["feat"], outputs["feat_flip"] = cam_out["feat"], cam_out["feat_flip"]
        members = {k: {"name": MODEL_LABELS.get(k, k), **o["probs"]} for k, o in opinions.items()}
        if disc_out is not None:
            members["disc"] = {"name": MODEL_LABELS["disc"], "glaucoma": disc_out["glaucoma"],
                               "disc_found": disc_out["disc_found"], "disc_box_512": disc_out["disc_box_512"]}
        return outputs, cam_rgb, members
