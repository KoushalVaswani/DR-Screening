"""Inference engine shared by the web app and the command line tool."""
import base64
import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from src.gradcam import GradCAM, circular_mask, colorize, overlay
from src.metrics import to_grades
from src.model import DRModel, load_checkpoint
from src.preprocess import crop_black_border, enhance

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DEFAULT_THRESHOLDS = (0.5, 1.5, 2.5, 3.5)

GRADES = {
    0: dict(label="No DR", severity="none", refer=False,
            advice="No signs of diabetic retinopathy detected. Continue routine screening once a year."),
    1: dict(label="Mild NPDR", severity="mild", refer=False,
            advice="Early changes detected. Re-screen in 6 to 12 months and keep blood sugar, blood pressure and cholesterol under control."),
    2: dict(label="Moderate NPDR", severity="moderate", refer=True,
            advice="Moderate changes detected. Refer to an eye specialist for a full examination within about 3 months."),
    3: dict(label="Severe NPDR", severity="severe", refer=True,
            advice="Severe changes detected. Urgent referral to an eye specialist is recommended."),
    4: dict(label="Proliferative DR", severity="critical", refer=True,
            advice="Sight-threatening changes detected. Immediate referral to an eye specialist is recommended."),
}

DISCLAIMER = ("This is an AI screening aid, not a medical diagnosis. "
              "Results must be confirmed by a qualified eye specialist.")


class InvalidImage(ValueError):
    """Raised when the uploaded bytes are not a usable image."""


def decode_image(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise InvalidImage("The file is not a valid image (use JPG or PNG).")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def to_data_uri(img_rgb: np.ndarray, fmt: str = "jpg", quality: int = 90) -> str:
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGBA2BGRA if img_rgb.shape[2] == 4 else cv2.COLOR_RGB2BGR)
    if fmt == "png":
        ok, buf = cv2.imencode(".png", bgr)
        mime = "image/png"
    else:
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
        mime = "image/jpeg"
    if not ok:
        raise RuntimeError("Could not encode image")
    return f"data:{mime};base64," + base64.b64encode(buf.tobytes()).decode()


def quality_check(img_rgb: np.ndarray, cropped: np.ndarray):
    """Cheap sanity checks. Returns (ok, warnings). Never raises for 'maybe not a fundus'."""
    warnings = []
    h, w = img_rgb.shape[:2]
    if min(h, w) < 128:
        raise InvalidImage("Image is too small (minimum 128 px on the shorter side).")
    if min(h, w) < 224:
        warnings.append("Low resolution image; accuracy may be reduced.")
    r, g, b = (float(cropped[..., i].mean()) for i in range(3))
    if not (r >= g and r > b and r > 40):
        warnings.append("This does not look like a colour retinal fundus photo; the result may be unreliable.")
    if float(cropped.mean()) < 30:
        warnings.append("Image is very dark; the result may be unreliable.")
    if float(cropped.mean()) > 220:
        warnings.append("Image is overexposed; the result may be unreliable.")
    return len(warnings) == 0, warnings


class Predictor:
    def __init__(self, weights="models/best_model.pth", device=None, tta=True):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tta = tta
        self.lock = threading.Lock()  # Grad-CAM hooks keep state, so serialise requests

        weights = Path(weights)
        if not weights.exists():
            raise FileNotFoundError(
                f"Model weights not found at '{weights}'. Train the model (see README) "
                "and place best_model.pth in the models/ folder.")
        state, meta = load_checkpoint(weights)
        self.meta = meta
        # checkpoints written by src/train.py carry metadata (val QWK etc.); a bare state_dict does not
        self.trained = "val_qwk" in meta
        self.arch = meta.get("arch", "efficientnet_b0")
        self.size = int(meta.get("size", 256))
        self.thresholds = tuple(meta.get("thresholds", DEFAULT_THRESHOLDS))
        thr_file = weights.with_name("thresholds.json")
        if thr_file.exists():
            self.thresholds = tuple(json.loads(thr_file.read_text())["thresholds"])

        self.model = DRModel(backbone=self.arch, pretrained=False)
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()
        self.cam = GradCAM(self.model, self.model.net.bn2)
        self.weights_path = str(weights)

    # ------------------------------------------------------------------
    def _tensor(self, proc: np.ndarray) -> torch.Tensor:
        x = (proc.astype(np.float32) / 255.0 - MEAN) / STD
        return torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).to(self.device)

    def grade_of(self, score: float) -> int:
        return int(to_grades([score], self.thresholds)[0])

    def predict(self, img_rgb: np.ndarray) -> dict:
        t0 = time.time()
        cropped = crop_black_border(img_rgb)
        ok, warnings = quality_check(img_rgb, cropped)
        proc = enhance(cropped, self.size)
        x = self._tensor(proc)

        with self.lock:
            score0, cam = self.cam(x)
            scores = [score0]
            if self.tta:
                with torch.no_grad():
                    for dims in ([3], [2], [2, 3]):
                        scores.append(float(self.model(torch.flip(x, dims))[0]))
        score = float(np.mean(scores))
        spread = float(np.std(scores))
        grade = self.grade_of(score)

        # distance to the nearest decision threshold -> how "borderline" the call is
        margin = float(min(abs(score - t) for t in self.thresholds))
        borderline = margin < 0.1 or spread > 0.35

        # visuals
        cam = cam * circular_mask(*cam.shape)
        vis = 512
        fundus = cv2.resize(cropped, (vis, vis), interpolation=cv2.INTER_AREA)
        heat_rgba, _ = colorize(cam, vis)
        over = overlay(fundus, cam)

        info = GRADES[grade]
        if not self.trained:
            warnings = warnings + ["Demo weights are loaded (model not trained yet), so this grade is NOT meaningful. Train the model first (see README)."]
        return {
            "grade": grade,
            "label": info["label"],
            "severity": info["severity"],
            "refer": info["refer"],
            "advice": info["advice"],
            "score": round(score, 3),
            "thresholds": list(self.thresholds),
            "borderline": borderline,
            "tta_std": round(spread, 3),
            "quality_ok": ok,
            "model_trained": self.trained,
            "warnings": warnings,
            "images": {
                "fundus": to_data_uri(fundus),
                "enhanced": to_data_uri(cv2.resize(proc, (vis, vis))),
                "heatmap": to_data_uri(heat_rgba, "png"),
                "overlay": to_data_uri(over),
            },
            "inference_ms": int((time.time() - t0) * 1000),
            "disclaimer": DISCLAIMER,
        }

    def predict_bytes(self, data: bytes) -> dict:
        return self.predict(decode_image(data))
