"""Make a Grad-CAM figure for the presentation: one validation image per grade.

    python -m src.gradcam_examples        # -> outputs/gradcam_examples.png
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.predictor import Predictor, decode_image, to_data_uri  # noqa: F401
import cv2


def uri_to_rgb(uri):
    import base64
    buf = np.frombuffer(base64.b64decode(uri.split(",", 1)[1]), np.uint8)
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def main(a):
    df = pd.read_csv(a.csv)
    pred = Predictor(a.weights)
    fig, ax = plt.subplots(2, 5, figsize=(18, 7.5))
    for g in range(5):
        sub = df[df["diagnosis"] == g]
        if sub.empty:
            continue
        row = sub.iloc[a.index % len(sub)]
        r = pred.predict(decode_image((Path(a.img_dir) / f"{row['id_code']}.png").read_bytes()))
        ax[0, g].imshow(uri_to_rgb(r["images"]["fundus"]))
        ax[0, g].set_title(f"True grade {g}")
        ax[1, g].imshow(uri_to_rgb(r["images"]["overlay"]))
        ax[1, g].set_title(f"Predicted {r['grade']} (score {r['score']:.2f})")
        ax[0, g].axis("off"); ax[1, g].axis("off")
    fig.tight_layout()
    out = Path(a.out); out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)
    print("Saved", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="data/raw/val_split.csv")
    p.add_argument("--img_dir", default="data/raw/train_images")
    p.add_argument("--weights", default="models/best_model.pth")
    p.add_argument("--index", type=int, default=0, help="which image of each grade to use")
    p.add_argument("--out", default="outputs/gradcam_examples.png")
    main(p.parse_args())
