import numpy as np

from src.metrics import optimize_thresholds, to_grades, qwk
from src.preprocess import crop_black_border, preprocess_array


def test_crop_removes_border():
    img = np.zeros((100, 200, 3), np.uint8)
    img[20:80, 50:150] = 120
    assert crop_black_border(img).shape[:2] == (60, 100)


def test_preprocess_shape_and_dtype():
    img = np.random.randint(0, 255, (300, 400, 3), dtype=np.uint8)
    out = preprocess_array(img, 256)
    assert out.shape == (256, 256, 3) and out.dtype == np.uint8


def test_threshold_optimizer_never_worse():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 5, 300)
    preds = y * 0.8 + 0.3 + rng.normal(0, 0.4, 300)  # biased predictions
    base = qwk(y, to_grades(preds))
    thr, tuned = optimize_thresholds(preds, y)
    assert tuned >= base and list(thr) == sorted(thr)
