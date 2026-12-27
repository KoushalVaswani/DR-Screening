"""Command line prediction for one image or a whole folder.

    python -m src.predict_cli path/to/image.png
    python -m src.predict_cli path/to/folder --out outputs/predictions
Writes predictions.csv and a Grad-CAM overlay image for every input.
"""
import argparse
import base64
import csv
from pathlib import Path

from src.predictor import Predictor, decode_image

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def save_uri(uri, path):
    path.write_bytes(base64.b64decode(uri.split(",", 1)[1]))


def main(a):
    src = Path(a.input)
    files = sorted(f for f in src.iterdir() if f.suffix.lower() in EXT) if src.is_dir() else [src]
    if not files:
        raise SystemExit("No images found.")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pred = Predictor(a.weights, tta=not a.no_tta)
    rows = []
    for f in files:
        try:
            r = pred.predict(decode_image(f.read_bytes()))
        except Exception as e:
            print(f"{f.name}: skipped ({e})")
            continue
        save_uri(r["images"]["overlay"], out / f"{f.stem}_gradcam.jpg")
        rows.append([f.name, r["grade"], r["label"], r["score"], r["refer"], r["borderline"], "; ".join(r["warnings"])])
        print(f"{f.name}: grade {r['grade']} ({r['label']}) score {r['score']}")
    with open(out / "predictions.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "grade", "label", "score", "refer", "borderline", "warnings"])
        w.writerows(rows)
    print(f"Saved results to {out}/")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("input")
    p.add_argument("--weights", default="models/best_model.pth")
    p.add_argument("--out", default="outputs/predictions")
    p.add_argument("--no_tta", action="store_true")
    main(p.parse_args())
