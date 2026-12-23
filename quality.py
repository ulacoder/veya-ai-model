"""Image quality hint (Veya AI v3, notebook 06c): EfficientNet-B0 that scores whether a fundus photo is good enough.

It is a HINT only and never blocks the AI: in 06c it caught gross defects (blur, dark, glare, retina out of frame)
in 97-100% of cases, but only 44% of the subtle problems experts mark, and it did not make DR answers more accurate.
Preprocessing copies notebook 06c: fundus_square (as in disc.py) -> 384 px bilinear -> ImageNet normalisation;
output = sigmoid(good_logit) = probability that the photo is good enough to screen.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from disc import _to_input

MESSAGES = {
    "ru": "Снимок может быть размыт, затемнён или с бликом. Если есть возможность, переснимите — так ответ ИИ будет надёжнее.",
    "en": "The photo may be blurred, too dark or have glare. If possible, retake it for a more reliable answer.",
    "kk": "Сурет бұлыңғыр, қараңғы немесе жарқылы бар болуы мүмкін. Мүмкіндік болса, қайта түсіріңіз.",
}


class QualityGate:
    def __init__(self, directory: Path, file: str = "quality_gate.onnx", size: int = 384, hint_threshold: float = 0.0383):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(os.environ.get("ORT_THREADS", "1"))
        opts.enable_cpu_mem_arena = False
        opts.add_session_config_entry("session.disable_prepacking", "1")
        self.sess = ort.InferenceSession(str(Path(directory) / file), opts, providers=["CPUExecutionProvider"])
        self.name = self.sess.get_inputs()[0].name
        self.size, self.thr = size, float(hint_threshold)

    @staticmethod
    def available(directory: Path, file: str = "quality_gate.onnx") -> bool:
        return (Path(directory) / file).is_file()

    def score(self, square: Image.Image) -> float:
        im = square.resize((self.size, self.size), Image.BILINEAR)
        logit = float(self.sess.run(None, {self.name: _to_input(im)})[0].reshape(-1)[0])
        return float(1.0 / (1.0 + np.exp(-logit)))

    def hint(self, square: Image.Image, lang: str = "ru") -> dict:
        """square: the 512 px view made by disc.fundus_square."""
        s = self.score(square)
        retake = s < self.thr
        out = {"score": round(s, 4), "threshold": self.thr, "retake_suggested": bool(retake)}
        if retake:
            out["message"] = MESSAGES.get(lang, MESSAGES["ru"])
        return out
