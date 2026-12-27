"""Run with:  python -m pytest -q   (from the project root)"""
import io
import os

import numpy as np
import pytest
from PIL import Image

if not os.path.exists("models/best_model.pth"):
    pytest.skip("models/best_model.pth missing", allow_module_level=True)

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402


def fundus_png(size=(640, 480), color=(200, 110, 40)):
    arr = np.zeros((size[1], size[0], 3), np.uint8)
    yy, xx = np.mgrid[0:size[1], 0:size[0]]
    mask = (yy - size[1] / 2) ** 2 + (xx - size[0] / 2) ** 2 < (min(size) / 2 - 10) ** 2
    arr[mask] = color
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_index_page(client):
    r = client.get("/")
    assert r.status_code == 200 and "Explainable DR Screening" in r.text


def test_predict_ok(client):
    r = client.post("/predict", files={"file": ("eye.png", fundus_png(), "image/png")})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["grade"] in range(5)
    assert set(d["images"]) == {"fundus", "enhanced", "heatmap", "overlay"}
    assert all(v.startswith("data:image/") for v in d["images"].values())
    assert "disclaimer" in d


def test_predict_not_an_image(client):
    r = client.post("/predict", files={"file": ("x.jpg", b"not an image", "image/jpeg")})
    assert r.status_code == 400


def test_predict_wrong_extension(client):
    r = client.post("/predict", files={"file": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_predict_empty_and_tiny(client):
    assert client.post("/predict", files={"file": ("x.png", b"", "image/png")}).status_code == 400
    assert client.post("/predict", files={"file": ("x.png", fundus_png((60, 60)), "image/png")}).status_code == 400


def test_non_fundus_gets_warning(client):
    r = client.post("/predict", files={"file": ("blue.png", fundus_png(color=(20, 40, 220)), "image/png")})
    assert r.status_code == 200 and not r.json()["quality_ok"]
