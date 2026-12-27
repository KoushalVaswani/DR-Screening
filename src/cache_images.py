"""Pre-process every training image once and store it in a single .npz file.

    python -m src.cache_images --csv data/raw/train.csv --img_dir data/raw/train_images --size 256

Training then reads from memory instead of decoding 3000x2000 PNG files every epoch.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocess import preprocess


def main(a):
    df = pd.read_csv(a.csv)
    ids = df["id_code"].tolist()
    img_dir = Path(a.img_dir)
    out = Path(a.out or f"data/cache_{a.size}.npz")
    out.parent.mkdir(parents=True, exist_ok=True)

    def work(i):
        return preprocess(img_dir / f"{i}.png", a.size)

    done = []
    with ThreadPoolExecutor(max_workers=a.threads) as ex:
        for n, arr in enumerate(ex.map(work, ids), 1):
            done.append(arr)
            if n % 500 == 0 or n == len(ids):
                print(f"  processed {n}/{len(ids)}", flush=True)

    np.savez(out, images=np.stack(done), ids=np.array(ids), size=np.array(a.size))
    print(f"Saved cache: {out} ({out.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="data/raw/train.csv")
    p.add_argument("--img_dir", default="data/raw/train_images")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--out", default=None)
    p.add_argument("--threads", type=int, default=4)
    main(p.parse_args())
