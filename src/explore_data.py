import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path

RAW = Path("data/raw")
OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

df = pd.read_csv(RAW / "train.csv")
names = ["0 No DR", "1 Mild", "2 Moderate", "3 Severe", "4 Proliferative"]

# 1) Class distribution bar chart
counts = df["diagnosis"].value_counts().sort_index()
plt.figure(figsize=(6, 4))
plt.bar(names, counts.values)
plt.xticks(rotation=20)
plt.ylabel("Images")
plt.title("APTOS 2019 class distribution")
plt.tight_layout()
plt.savefig(OUT / "class_distribution.png")
plt.close()

# 2) One sample image per class
fig, axes = plt.subplots(1, 5, figsize=(18, 4))
for grade in range(5):
    row = df[df["diagnosis"] == grade].iloc[0]
    img = Image.open(RAW / "train_images" / f"{row['id_code']}.png")
    axes[grade].imshow(img)
    axes[grade].set_title(f"{names[grade]}\n{img.size[0]}x{img.size[1]}")
    axes[grade].axis("off")
plt.tight_layout()
plt.savefig(OUT / "samples.png")
plt.close()

# 3) Image size variety (first 200 images)
sizes = [Image.open(RAW / "train_images" / f"{i}.png").size for i in df["id_code"][:200]]
print("Unique sizes in first 200 images:", len(set(sizes)))
print("Smallest:", min(sizes), "| Largest:", max(sizes))