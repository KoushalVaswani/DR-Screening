import torch
import numpy as np
import pandas as pd
from pathlib import Path
from torch.utils.data import Dataset
import albumentations as A

from src.preprocess import preprocess

RAW = Path("data/raw")

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def get_transforms(train: bool):
    if train:
        return A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.Rotate(limit=30, p=0.7),
            A.RandomBrightnessContrast(p=0.3),
        ])
    return None


class DRDataset(Dataset):
    """Fundus dataset.

    cache: optional path to an .npz made by `python -m src.cache_images`. With a
    cache the slow image decoding + preprocessing is skipped (training is much faster).
    """

    def __init__(self, csv_path, img_dir=RAW / "train_images", size=256, train=False, cache=None):
        self.df = pd.read_csv(csv_path)
        self.img_dir = Path(img_dir)
        self.size = size
        self.tf = get_transforms(train)
        self.cache = None
        if cache:
            z = np.load(cache, allow_pickle=False)
            if int(z["size"]) != size:
                raise ValueError(f"Cache was built for size {int(z['size'])}, but size={size} was requested.")
            index = {k: i for i, k in enumerate(z["ids"].tolist())}
            missing = [i for i in self.df["id_code"] if i not in index]
            if missing:
                raise ValueError(f"{len(missing)} images from the CSV are not in the cache (e.g. {missing[0]}).")
            self.cache = z["images"]
            self.cache_idx = index

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        if self.cache is not None:
            img = self.cache[self.cache_idx[row["id_code"]]]
        else:
            img = preprocess(self.img_dir / f"{row['id_code']}.png", self.size)

        if self.tf is not None:
            img = self.tf(image=img)["image"]

        img = img.astype(np.float32) / 255.0
        img = (img - np.array(MEAN, dtype=np.float32)) / np.array(STD, dtype=np.float32)
        img = torch.from_numpy(img).permute(2, 0, 1)  # HWC -> CHW

        label = int(row["diagnosis"])
        return img, label
