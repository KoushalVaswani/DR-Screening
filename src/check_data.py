import pandas as pd
from PIL import Image
from pathlib import Path

RAW = Path("data/raw")

df = pd.read_csv(RAW / "train.csv")
print("Total images:", len(df))
print("\nClass counts (0=No DR ... 4=Proliferative):")
print(df["diagnosis"].value_counts().sort_index())

# Check that every image file exists
missing = [i for i in df["id_code"] if not (RAW / "train_images" / f"{i}.png").exists()]
print("\nMissing image files:", len(missing))

# Open one image
img = Image.open(RAW / "train_images" / f"{df['id_code'][0]}.png")
print("Sample image size:", img.size, "| mode:", img.mode)