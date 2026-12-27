---
title: DR Screening
emoji: 👁️
sdk: docker
app_port: 7860
pinned: false
---

# Explainable AI for Diabetic Retinopathy Screening (SIH26038)

Upload a retinal fundus photo and get:

* a **DR grade 0-4** (No DR, Mild, Moderate, Severe, Proliferative),
* a **Grad-CAM heatmap** showing which regions pushed the model towards a more severe grade,
* a referral hint, a "borderline" flag and image-quality warnings.

Model: EfficientNet-B0 (ImageNet transfer learning) with a single regression output that is cut into 5 grades.
Metric: quadratic weighted kappa (QWK) + per-class recall. Data: APTOS 2019.

> **Important:** the `models/best_model.pth` that ships in this folder is the weight file from the small
> laptop test run, i.e. it is essentially **untrained**. The app runs with it (and shows a "Demo model"
> banner) but the grades are meaningless. Do step 2 below once, then everything is real.

## 1. Run the web app (Windows, works even when pip.exe is blocked)

```bat
cd dr-screening
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --port 8000
```
(or just double-click `run_app.bat`; on Linux/Mac use `./run_app.sh`). Open <http://localhost:8000>.
The page has sample images, drag and drop, a heatmap opacity slider and download buttons.
API docs: <http://localhost:8000/docs>.

## 2. Train the real model (Colab, about 20 minutes)

1. Zip this project folder as `dr-screening-project.zip`.
2. In Google Drive create `dr-screening/` and put in it: `dr-screening-project.zip`, `train.csv`
   and `train_images.zip` (or the extracted `train_images` folder).
3. Open `notebooks/train_on_colab.ipynb` in Colab, choose **T4 GPU**, run all cells.
4. Download `best_model.pth` from your Drive folder into this project's `models/` folder and restart the app.

What training does: image cache (fast epochs) -> 2 warm-up epochs (only the output layer) -> fine-tune everything with a
cosine schedule, mixed precision, early stopping -> keeps the epoch with the best validation QWK -> tunes the 4 cut points ->
writes `outputs/val_metrics.json`, `val_report.png` (confusion matrix + recall), `training_curves.png`.
Input size and thresholds are stored inside the checkpoint, so the app needs no extra settings.

Same thing from a terminal with a GPU:
```
python src/split_data.py
python -m src.cache_images --size 256
python -m src.train --epochs 25
```
Higher accuracy: `--size 384` (build the cache with the same size). Your exact QWK is whatever `outputs/val_metrics.json` says after training.

## 3. Evaluate and make slide material

```
python -m src.evaluate                 # QWK, recall, referable-DR sensitivity/specificity (with flip TTA)
python -m src.gradcam_examples         # outputs/gradcam_examples.png: one image per grade
python -m src.predict_cli some_folder  # batch prediction -> predictions.csv + Grad-CAM images
python -m pytest -q                    # automated tests
```
Put the numbers from `outputs/val_metrics.json` on the Results slide. Note: tuned thresholds are fitted on the
validation set, so that QWK is slightly optimistic; `val_metrics.json` also lists the QWK with the default cut points.

## 4. Deploy (public link)

```
docker build -t dr-screening .
docker run -p 7860:7860 dr-screening
```
The container listens on `$PORT` (default 7860), so the same Dockerfile works on Hugging Face Spaces (Docker SDK, free CPU) and Render.

## API

| Endpoint | Purpose |
|---|---|
| `GET /` | web UI |
| `POST /predict` | multipart field `file` -> JSON (grade, label, score, advice, warnings, base64 images) |
| `GET /api/info` | model metadata, thresholds, training info |
| `GET /health` | liveness + model-loaded status |

Errors are JSON `{"detail": "..."}`: 400 invalid/empty/too small image, 413 over 15 MB, 415 wrong type, 503 model missing.
Environment variables: `MODEL_PATH`, `MAX_UPLOAD_MB`.

## Project layout

```
app/            FastAPI app + static UI
src/            preprocess, dataset, model, train, evaluate, gradcam, predictor, CLI tools
models/         best_model.pth (replace with the trained one)
samples/        demo fundus images used by the UI
notebooks/      train_on_colab.ipynb
tests/          pytest suite
```

## Limitations (say these in the viva)

Single public dataset (APTOS 2019, imbalanced, one population), no prospective or Indian-clinic validation,
Grad-CAM is a coarse localisation aid and not proof of the model's reasoning, and the tool is a screening aid, not a diagnosis.
