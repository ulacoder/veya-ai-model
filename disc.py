"""Optic-disc glaucoma model (Veya AI v3, notebook 06a) at inference time.

Two ONNX nets, CPU only:
  1. disc_seg.onnx          EfficientNet-B0 + FPN, finds the optic disc on a 384 px view of the whole fundus.
  2. glaucoma_disc_cls.onnx EfficientNetV2-S, looks at a 384 px close-up of the disc and gives P(glaucoma).

The steps copy notebook 06b (`disc_model_prob`) one to one, because that exact procedure produced the
external results (PAPILA, HYGD, RFMiD). Changing a resize filter or the crop rule here would make
those numbers no longer apply to the server.
Normalisation (ImageNet mean/std) is done here, outside the ONNX graphs, as in the notebooks.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def _sigmoid(v):
    return 1.0 / (1.0 + np.exp(-v))


def fundus_square(im: Image.Image) -> Image.Image:
    """Crop the dark background, pad to a square, resize to 512 (same as 06b / SMDG standardisation)."""
    a = np.asarray(im.convert("L"), dtype=np.uint8)
    thr = max(10, a.mean() * 0.15)
    bright = a > thr
    if np.count_nonzero(bright) > 100:
        xs, ys = np.flatnonzero(bright.any(0)), np.flatnonzero(bright.any(1))  # listing every pixel took 190 MB on 12 MP
        im = im.crop((int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1))
    w, h = im.size
    s = max(w, h)
    bg = Image.new("RGB", (s, s))
    bg.paste(im, ((s - w) // 2, (s - h) // 2))
    return bg.resize((512, 512), Image.BICUBIC)


def _to_input(im: Image.Image) -> np.ndarray:
    x = np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0   # = torchvision to_tensor
    return ((x - MEAN) / STD)[None].astype(np.float32)


def disc_box(prob: np.ndarray, W: int = 512):
    """Probability-weighted centroid of the predicted disc; crop side = 2.2 x disc diameter, clamped."""
    s = prob.shape[0]
    m = prob > 0.5
    if m.sum() >= max(4, (s * 0.01) ** 2):
        ys, xs = np.nonzero(m)
        w = prob[m]
        cy, cx = (ys * w).sum() / w.sum(), (xs * w).sum() / w.sum()
        diam = 2 * math.sqrt(m.sum() / math.pi)
        ok = 1
    else:
        cy, cx = np.unravel_index(np.argmax(prob), prob.shape)
        diam = s * 0.12
        ok = 0
    k = W / s
    side = float(np.clip(2.2 * diam * k, 0.16 * W, 0.45 * W))
    return float(cx * k), float(cy * k), side, ok


class DiscModel:
    def __init__(self, directory: Path, seg_file: str = "disc_seg.onnx", cls_file: str = "glaucoma_disc_cls.onnx",
                 seg_size: int = 384, cls_size: int = 384):
        d = Path(directory)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(os.environ.get("ORT_THREADS", "1"))
        opts.enable_cpu_mem_arena = False
        opts.add_session_config_entry("session.disable_prepacking", "1")
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.seg = ort.InferenceSession(str(d / seg_file), opts, providers=["CPUExecutionProvider"])
        self.cls = ort.InferenceSession(str(d / cls_file), opts, providers=["CPUExecutionProvider"])
        self.seg_in, self.cls_in = self.seg.get_inputs()[0].name, self.cls.get_inputs()[0].name
        self.seg_size, self.cls_size = seg_size, cls_size

    @staticmethod
    def available(directory: Path, seg_file: str = "disc_seg.onnx", cls_file: str = "glaucoma_disc_cls.onnx") -> bool:
        d = Path(directory)
        return (d / seg_file).is_file() and (d / cls_file).is_file()

    def _flip_avg(self, sess, name, x):
        """Mean of the sigmoid on the image and on its mirror (flip TTA, as in training)."""
        a = _sigmoid(sess.run(None, {name: x})[0])
        b = _sigmoid(sess.run(None, {name: x[..., ::-1].copy()})[0])
        return a, b

    def predict(self, im: Image.Image) -> dict:
        """im: the 512 px view made by fundus_square."""
        a, b = self._flip_avg(self.seg, self.seg_in, _to_input(im.resize((self.seg_size, self.seg_size), Image.BILINEAR)))
        prob = ((a + b[..., ::-1]) / 2)[0, 0]
        cx, cy, side, ok = disc_box(prob, 512)
        crop = im.crop((int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2)))
        crop = crop.resize((self.cls_size, self.cls_size), Image.BICUBIC)
        a, b = self._flip_avg(self.cls, self.cls_in, _to_input(crop))
        p = float(((a + b) / 2).reshape(-1)[0])
        return {"glaucoma": p, "disc_found": bool(ok),
                "disc_box_512": [round(cx, 1), round(cy, 1), round(side, 1)]}
