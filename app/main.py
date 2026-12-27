"""FastAPI service: upload a fundus image, get a DR grade + Grad-CAM explanation.

Run from the project root:
    python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
"""
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.predictor import InvalidImage, Predictor

log = logging.getLogger("dr-app")
logging.basicConfig(level=logging.INFO)

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = os.environ.get("MODEL_PATH", str(ROOT / "models" / "best_model.pth"))
MAX_BYTES = int(os.environ.get("MAX_UPLOAD_MB", "15")) * 1024 * 1024
ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

predictor = None
load_error = None


@asynccontextmanager
async def lifespan(_app):
    global predictor, load_error
    try:
        predictor = Predictor(WEIGHTS)
        log.info("Model loaded from %s on %s (input size %d)", WEIGHTS, predictor.device, predictor.size)
    except Exception as e:  # keep the server up so /health explains what is wrong
        load_error = str(e)
        log.error("Model failed to load: %s", e)
    yield


app = FastAPI(
    title="Explainable DR Screening",
    description="Diabetic retinopathy grading (0-4) with Grad-CAM explanations. SIH26038.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    return {
        "status": "ok" if predictor else "model_not_loaded",
        "error": load_error,
        "device": str(predictor.device) if predictor else None,
    }


@app.get("/api/info")
def info():
    if not predictor:
        raise HTTPException(503, load_error or "Model not loaded")
    return {
        "architecture": predictor.arch,
        "input_size": predictor.size,
        "thresholds": list(predictor.thresholds),
        "tta": predictor.tta,
        "model_trained": predictor.trained,
        "training_info": predictor.meta or None,
        "grades": {"0": "No DR", "1": "Mild NPDR", "2": "Moderate NPDR", "3": "Severe NPDR", "4": "Proliferative DR"},
    }


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    # plain `def` -> FastAPI runs it in a worker thread, so the event loop is not blocked
    if not predictor:
        raise HTTPException(503, load_error or "Model not loaded")
    ext = Path(file.filename or "").suffix.lower()
    if ext and ext not in ALLOWED_EXT:
        raise HTTPException(415, f"Unsupported file type '{ext}'. Upload a JPG or PNG image.")
    data = file.file.read(MAX_BYTES + 1)
    if not data:
        raise HTTPException(400, "The uploaded file is empty.")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"File too large (limit {MAX_BYTES // 1024 // 1024} MB).")
    try:
        result = predictor.predict_bytes(data)
    except InvalidImage as e:
        raise HTTPException(400, str(e))
    except Exception:
        log.exception("Prediction failed")
        raise HTTPException(500, "Prediction failed. Please try another image.")
    result["filename"] = file.filename
    return JSONResponse(result)


STATIC = ROOT / "app" / "static"
SAMPLES = ROOT / "samples"
if SAMPLES.exists():
    app.mount("/samples", StaticFiles(directory=SAMPLES), name="samples")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")
