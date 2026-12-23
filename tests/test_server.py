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
    monkeypatch.setattr(main, "MAX_JPEG_PIXELS", 1000)
    assert post(jpeg(eye(200))) == 413
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 100)
    assert post(jpeg(eye(200))) == 413


@pytest.mark.parametrize("picture", [Image.new("RGB", (900, 900)), Image.new("RGB", (900, 900), (128, 128, 128)),
                                     Image.fromarray(np.random.default_rng(0).integers(0, 255, (900, 900, 3), dtype=np.uint8))],
                         ids=["black", "grey", "noise"])
def test_unreadable_photo_is_neither_healthy_nor_ill(client, picture):
    r = client.post("/predict?lang=ru", files={"file": ("a.jpg", jpeg(picture), "image/jpeg")}).json()
    assert r["gradable"] is False
    assert r["screening"]["overall"]["status"] == "ungradable"
    assert {r["screening"][k]["status"] for k in ("dr", "glaucoma", "cataract")} == {"uncertain"}
    assert "explanation" not in r and "офтальмолог" in " ".join(r["recommendations"]["general"])


def test_normal_photo_is_gradable(answer):
    assert answer["gradable"] is True


def test_48_megapixel_phone_photo_is_opened_smaller():
    big = eye(900).resize((8000, 6000))
    im = main.open_photo(jpeg(big))
    assert im.width * im.height <= main.MAX_PIXELS and im.width / im.height == pytest.approx(8 / 6, abs=0.01)


@pytest.mark.parametrize("dr,stage,glaucoma,days", [
    ("positive", 2, "positive", 14), ("positive", 1, "uncertain", 30), ("positive", 4, "positive", 3),
    ("uncertain", 0, "negative", 30), ("negative", 0, "negative", None)])
def test_headline_is_the_earliest_deadline(dr, stage, glaucoma, days):
    s = {"dr": {"status": dr}, "glaucoma": {"status": glaucoma}, "cataract": {"status": "negative"}}
    r = main.explain.recommendations(s, stage, False, {"issues": []}, "ru")
    if days is None:
        assert r["urgency"] == "routine"
    else:
        assert min(d["days"] for d in r["by_disease"].values()) == days
        assert r["timeframe"] == next(d["timeframe"] for d in r["by_disease"].values() if d["days"] == days)


def test_queue_is_limited(client):
    taken = [main._waiting.acquire(blocking=False) for _ in range(main.MAX_WAITING)]
    try:
        r = client.post("/predict", files={"file": ("a.jpg", jpeg(eye(200)), "image/jpeg")})
        assert all(taken) and r.status_code == 503 and r.headers["retry-after"]
    finally:
        for _ in taken:
            main._waiting.release()
