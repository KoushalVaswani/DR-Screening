import cv2
import numpy as np
from pathlib import Path


def crop_black_border(img, tol=7):
    """Remove the dark border around the retina."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    mask = gray > tol
    if mask.sum() == 0:
        return img
    ys, xs = np.where(mask)
    return img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def enhance(img_rgb, size=256):
    """Resize a (already border-cropped) RGB image and apply local contrast normalisation."""
    img = cv2.resize(img_rgb, (size, size))
    blur = cv2.GaussianBlur(img, (0, 0), size / 30)
    return cv2.addWeighted(img, 4, blur, -4, 128)


def preprocess_array(img_rgb, size=256):
    """RGB uint8 array -> crop border -> resize -> local contrast normalisation.

    Identical maths to preprocess(); used by the web service / CLI where the
    image arrives as bytes instead of a path.
    """
    return enhance(crop_black_border(img_rgb), size)


def read_rgb(path):
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def preprocess(path, size=256):
    """Read -> crop border -> resize -> local contrast normalisation."""
    return preprocess_array(read_rgb(path), size)


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    RAW = Path("data/raw")
    OUT = Path("outputs")
    OUT.mkdir(exist_ok=True)

    import pandas as pd
    df = pd.read_csv(RAW / "train.csv")
    fig, axes = plt.subplots(2, 5, figsize=(18, 7))
    for grade in range(5):
        row = df[df["diagnosis"] == grade].iloc[0]
        path = RAW / "train_images" / f"{row['id_code']}.png"

        original = read_rgb(path)
        processed = preprocess(path)
        assert processed.shape == (256, 256, 3), processed.shape

        axes[0, grade].imshow(original)
        axes[0, grade].set_title(f"Grade {grade} original")
        axes[1, grade].imshow(processed)
        axes[1, grade].set_title("processed")
        axes[0, grade].axis("off")
        axes[1, grade].axis("off")

    plt.tight_layout()
    plt.savefig(OUT / "preprocess_check.png")
    print("OK: all 5 images processed, shape (256, 256, 3)")
    print("Saved outputs/preprocess_check.png")
