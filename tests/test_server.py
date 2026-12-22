"""Checks of the whole server on a drawn eye: the numbers mean nothing medically, the behaviour does."""
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import main  # noqa: E402

CONFIG = json.loads((ROOT / "model_bundle/ensemble/ensemble.json").read_text(encoding="utf-8"))


def eye(size=900):
    im = Image.new("RGB", (size, size))
    d = ImageDraw.Draw(im)
    d.ellipse((size * .05, size * .05, size * .95, size * .95), fill=(170, 80, 40))
    d.ellipse((size * .62, size * .43, size * .73, size * .54), fill=(240, 200, 130))
    return im


def jpeg(im):
    b = io.BytesIO()
    im.save(b, "JPEG")
    return b.getvalue()


@pytest.fixture(scope="module")
def client():
    with TestClient(main.app) as c:
        yield c


@pytest.fixture(scope="module")
def answer(client):
    r = client.post("/predict?lang=ru", files={"file": ("a.jpg", jpeg(eye()), "image/jpeg")})
    assert r.status_code == 200
    return r.json()


def test_final_answer_is_the_mean_of_the_votes(answer):
    m = answer["ensemble"]["models"]
    three = ["effv2s", "convnext", "vit"]
    s = answer["screening"]
    for disease in ("dr", "cataract"):
        assert s[disease]["probability"] == pytest.approx(np.mean([m[k][disease] for k in three]), abs=1e-3)
    assert s["glaucoma"]["probability"] == pytest.approx(np.mean([m[k]["glaucoma"] for k in three + ["disc"]]), abs=1e-3)


def test_same_photo_gives_the_same_answer(client, answer):
    r = client.post("/predict?explain=false", files={"file": ("a.jpg", jpeg(eye()), "image/jpeg")}).json()
    assert r["screening"]["dr"]["probability"] == answer["screening"]["dr"]["probability"]


def test_explanation_and_advice_are_present(answer):
    assert answer["explanation"]["summary"]
    assert answer["recommendations"]["timeframe"]


@pytest.mark.parametrize("disease", ["dr", "glaucoma", "cataract"])
def test_threshold_and_doubt_zone(disease):
    thr, (lo, hi) = CONFIG["thresholds"][disease], CONFIG["doubt_zones"][disease]
    assert main.disease_status(0.0, thr, (lo, hi)) == "negative"
    assert main.disease_status(1.0, thr, (lo, hi)) == "positive"
    if lo < hi:
        assert main.disease_status((lo + hi) / 2, thr, (lo, hi)) == "uncertain"


def test_likely_cataract_is_never_reported_as_healthy():
    zone = CONFIG["doubt_zones"]["cataract"]
    assert main.disease_status(0.74, CONFIG["thresholds"]["cataract"], zone) == "uncertain"


def test_crop_removes_black_borders():
    wide = Image.new("RGB", (1600, 900))
    wide.paste(eye(), (350, 0))
    a, b = main.crop_fundus(wide, 256), main.crop_fundus(eye(), 256)
    assert np.abs(a - b).mean() < 3


def test_bad_uploads_are_refused(client, monkeypatch):
    post = lambda data, kind="image/jpeg": client.post("/predict", files={"file": ("a", data, kind)}).status_code
    assert post(b"text", "text/plain") == 415
    assert post(b"not an image") == 422
    monkeypatch.setattr(main, "MAX_PIXELS", 1000)
    assert post(jpeg(eye(200))) == 413
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 100)
    assert post(jpeg(eye(200))) == 413
