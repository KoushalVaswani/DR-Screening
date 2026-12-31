# Explainable AI for Diabetic Retinopathy Screening in Rural India (SIH26038)

Upload a retinal fundus photo and get:

* a **DR grade 0-4** (No DR, Mild, Moderate, Severe, Proliferative),
* a **Grad-CAM heatmap** showing which regions pushed the model towards a more severe grade,
* a referral hint, a "borderline" flag and image-quality warnings.

Model: EfficientNet-B0 (ImageNet transfer learning) with a single regression output that is cut into 5 grades.
Metric: quadratic weighted kappa (QWK) + per-class recall. Data: APTOS 2019.

**Live demo:** <https://dr-screening-d8h7.onrender.com/> (free tier, first load can take 30-60 s)

**GitHub:** <https://github.com/KoushalVaswani/DR-Screening>

> **Screening aid only, not a diagnosis.** See the limitations at the end.

## Results (validation set, 733 images)

Stratified 80/20 split of APTOS 2019 (2929 train / 733 validation, seed 42). Best epoch: 19.

| Metric | Value |
|---|---|
| QWK (default cut points) | 0.870 |
| QWK (tuned cut points) | 0.884 |
| Accuracy | 77.08% |
| Referable DR (grade >= 2) sensitivity | 0.9497 |
| Referable DR (grade >= 2) specificity | 0.9034 |

Per-class recall:

| Grade | 0 No DR | 1 Mild | 2 Moderate | 3 Severe | 4 Proliferative |
|---|---|---|---|---|---|
| Recall | 0.96 | 0.34 | 0.79 | 0.51 | 0.25 |

Rare classes (Mild, Severe, Proliferative) have lower recall because of class imbalance.
The tuned thresholds are fitted on the validation set, so the 0.884 QWK is slightly optimistic. There is no separate held-out test set.

Training setup: input 256x256 with Ben Graham contrast enhancement, batch 32, AdamW (weight decay 1e-4),
2 warm-up epochs at lr 1e-3, then lr 2e-4 with cosine schedule, SmoothL1 loss, mixed precision, early stopping (patience 8), Colab T4 GPU.
Inference uses flip test-time augmentation (4 views).

## 1. Run the web app

```bat
cd dr-screening
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --port 8000
```
(or double-click `run_app.bat`; on Linux/Mac use `./run_app.sh`). Open <http://localhost:8000>.
The page has sample images, drag and drop, a heatmap opacity slider and download buttons.
API docs: <http://localhost:8000/docs>.

The trained `models/best_model.pth` is included. If the file is missing, the app shows a "Demo model" banner and the grades are meaningless.

## 2. Retrain the model (Colab, about 20 minutes)

1. Zip this project folder as `dr-screening-project.zip`.
2. In Google Drive create `dr-screening/` and put in it: `dr-screening-project.zip`, `train.csv`
   and `train_images.zip` (or the extracted `train_images` folder).
3. Open `notebooks/train_on_colab.ipynb` in Colab, choose **T4 GPU**, run all cells.
4. Download `best_model.pth` from your Drive folder into `models/` and restart the app.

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
Higher accuracy may be possible with `--size 384` (build the cache with the same size).

## 3. Evaluate and make slide material

```
python -m src.evaluate                 # QWK, recall, referable-DR sensitivity/specificity (with flip TTA)
python -m src.gradcam_examples         # outputs/gradcam_examples.png: one image per grade
python -m src.predict_cli some_folder  # batch prediction -> predictions.csv + Grad-CAM images
python -m pytest -q                    # automated tests
```

## 4. Deploy (public link)

```
docker build -t dr-screening .
docker run -p 7860:7860 dr-screening
```
The container listens on `$PORT` (default 7860), so the same Dockerfile works on Render (free Docker web service) and other Docker hosts.
The serve path needs only torch, timm, opencv, numpy and fastapi (`requirements-serve.txt`); scikit-learn and pandas are imported lazily and are only needed for training/evaluation.

Note: on the Render free tier the service sleeps when idle, so the first request can take 30-60 seconds. A ping to `/health` every 5 minutes (for example with UptimeRobot) keeps it awake.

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
models/         best_model.pth (trained model)
samples/        demo fundus images used by the UI
notebooks/      train_on_colab.ipynb
tests/          pytest suite
```

## Limitations

Single public dataset (APTOS 2019, imbalanced, one population), no prospective or Indian-clinic validation,
no robustness testing on phone or low-quality images, Grad-CAM is a coarse localisation aid and not proof of the model's reasoning,
and the tool is a screening aid, not a diagnosis.

## Team

Koushal Vaswani (leader), Mouli Pathak, Muskan Dwivedi, Piyush Tiwari, Prakhar Chile, Parth Paliwal.
Guide: Prof. Mukti Dubey. Gyan Ganga Institute of Technology and Sciences, Jabalpur.
