from torch.utils.data import DataLoader
from src.dataset import DRDataset

train_ds = DRDataset("data/raw/train_split.csv", train=True)
val_ds = DRDataset("data/raw/val_split.csv", train=False)
print("Train size:", len(train_ds), "| Val size:", len(val_ds))

img, label = train_ds[0]
print("Single sample:", img.shape, img.dtype, "| label:", label)

loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=0)
images, labels = next(iter(loader))
print("Batch:", images.shape, labels.shape)
print("Pixel range:", float(images.min()), "to", float(images.max()))