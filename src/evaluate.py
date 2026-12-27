"""Evaluate a trained model on the validation split (QWK, recall, confusion matrix).

    python -m src.evaluate                       # uses models/best_model.pth
    python -m src.evaluate --no_tta --limit 100
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.dataset import DRDataset
from src.metrics import per_class_recall, to_grades
from src.model import DRModel, load_checkpoint
from src.report import make_report


@torch.no_grad()
def main(a):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state, meta = load_checkpoint(a.weights)
    arch, size = meta.get("arch", "efficientnet_b0"), int(meta.get("size", 256))
    thr = tuple(meta.get("thresholds", (0.5, 1.5, 2.5, 3.5)))
    model = DRModel(backbone=arch, pretrained=False)
    model.load_state_dict(state)
    model.to(device).eval()

    cache = a.cache
    if cache == "auto":
        cand = Path(f"data/cache_{size}.npz")
        cache = str(cand) if cand.exists() else None
    ds = DRDataset(a.csv, img_dir=a.img_dir, size=size, train=False, cache=cache)
    if a.limit:
        ds.df = ds.df.head(a.limit)
    loader = DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=a.workers)

    preds, targets = [], []
    for x, y in loader:
        x = x.to(device)
        views = [model(x)]
        if not a.no_tta:
            views += [model(torch.flip(x, [3])), model(torch.flip(x, [2])), model(torch.flip(x, [2, 3]))]
        preds.extend(torch.stack(views).mean(0).cpu().numpy().tolist())
        targets.extend(y.numpy().tolist())

    m = make_report(targets, preds, thr, a.out_dir, prefix="eval")
    print(f"Images: {m['n_images']} | TTA: {not a.no_tta} | thresholds: {list(thr)}")
    print(f"QWK: {m['qwk']:.3f} | accuracy: {m['accuracy']:.3f}")
    print("Per-class recall:", np.round(per_class_recall(np.array(targets), to_grades(preds, thr)), 2))
    print("Referable DR:", m["referable_dr"])
    print(f"Saved {a.out_dir}/eval_metrics.json and eval_report.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="models/best_model.pth")
    p.add_argument("--csv", default="data/raw/val_split.csv")
    p.add_argument("--img_dir", default="data/raw/train_images")
    p.add_argument("--cache", default="auto")
    p.add_argument("--out_dir", default="outputs")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--no_tta", action="store_true")
    main(p.parse_args())
