"""Train the DR severity regressor (EfficientNet, transfer learning).

Typical run on a GPU (Colab/Kaggle), about 15-25 minutes:
    python -m src.cache_images --size 256
    python -m src.train --epochs 25

Stage 1 (warm-up): only the new output layer is trained.
Stage 2: the whole network is fine-tuned with a cosine learning-rate schedule.
The best epoch (highest validation QWK) is saved to models/best_model.pth together
with the input size and the decision thresholds, so the web app needs no extra config.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.dataset import DRDataset
from src.metrics import optimize_thresholds, per_class_recall, qwk, to_grades
from src.model import DRModel
from src.report import make_report

RAW = Path("data/raw")
MODELS = Path("models")
OUTPUTS = Path("outputs")
DEFAULT_THR = (0.5, 1.5, 2.5, 3.5)


def run_epoch(model, loader, loss_fn, device, optimizer=None, scaler=None, use_amp=False):
    """One pass over the data. Trains if an optimizer is given, else evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss, preds, targets = 0.0, [], []

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.float().to(device, non_blocking=True)

            with torch.autocast(device_type=device.type, enabled=use_amp):
                out = model(images)
            loss = loss_fn(out.float(), labels)

            if training:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None and use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            total_loss += loss.item() * len(labels)
            preds.extend(out.detach().float().cpu().numpy().tolist())
            targets.extend(labels.cpu().numpy().tolist())

    n = len(loader.dataset)
    y_true = np.array(targets, dtype=int)
    return total_loss / n, qwk(y_true, to_grades(preds)), y_true, np.array(preds)


def save_curves(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, [h["train_loss"] for h in history], label="train")
    ax[0].plot(ep, [h["val_loss"] for h in history], label="val")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(ep, [h["train_qwk"] for h in history], label="train")
    ax[1].plot(ep, [h["val_qwk"] for h in history], label="val")
    ax[1].set_title("Quadratic weighted kappa"); ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main(args):
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print("Device:", device, "| AMP:", use_amp)
    MODELS.mkdir(exist_ok=True); OUTPUTS.mkdir(exist_ok=True)

    cache = args.cache
    if cache == "auto":
        cand = Path(f"data/cache_{args.size}.npz")
        cache = str(cand) if cand.exists() else None
    print("Image cache:", cache or "none (decoding images every epoch - run src.cache_images to speed up)")

    train_ds = DRDataset(RAW / "train_split.csv", img_dir=args.img_dir, train=True, size=args.size, cache=cache)
    val_ds = DRDataset(RAW / "val_split.csv", img_dir=args.img_dir, train=False, size=args.size, cache=cache)
    if args.limit:  # tiny run for quick smoke tests
        train_ds.df = train_ds.df.head(args.limit)
        val_ds.df = val_ds.df.head(max(args.limit // 2, 2))

    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                              pin_memory=pin, drop_last=len(train_ds) > args.batch_size)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=pin)
    print("Train:", len(train_ds), "| Val:", len(val_ds))

    model = DRModel(backbone=args.arch, pretrained=not args.no_pretrained).to(device)
    loss_fn = nn.SmoothL1Loss()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def make_stage(stage):
        if stage == 1:
            model.freeze_backbone()
            params = [p for p in model.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(params, lr=args.head_lr, weight_decay=1e-4)
            return opt, None
        model.unfreeze_all()
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(args.epochs - warm, 1), eta_min=1e-6)
        return opt, sched

    warm = min(args.warmup_epochs, max(args.epochs - 1, 0))
    stage = 1 if warm > 0 else 2
    optimizer, scheduler = make_stage(stage)

    ckpt_path = Path(args.out)
    best_qwk, best_epoch, history = -1.0, 0, []
    for epoch in range(1, args.epochs + 1):
        if stage == 1 and epoch > warm:
            stage = 2
            optimizer, scheduler = make_stage(2)
            print("--- warm-up finished: fine-tuning the whole network ---")
        t0 = time.time()
        tr_loss, tr_qwk, _, _ = run_epoch(model, train_loader, loss_fn, device, optimizer, scaler, use_amp)
        va_loss, va_qwk, y_true, y_pred = run_epoch(model, val_loader, loss_fn, device, use_amp=use_amp)
        if scheduler is not None:
            scheduler.step()

        history.append(dict(epoch=epoch, train_loss=tr_loss, train_qwk=tr_qwk, val_loss=va_loss, val_qwk=va_qwk))
        print(f"Epoch {epoch}/{args.epochs} | train loss {tr_loss:.3f} QWK {tr_qwk:.3f} "
              f"| val loss {va_loss:.3f} QWK {va_qwk:.3f} | {time.time() - t0:.0f}s", flush=True)

        if va_qwk > best_qwk:
            best_qwk, best_epoch = va_qwk, epoch
            torch.save({"state_dict": model.state_dict(), "arch": args.arch, "size": args.size,
                        "thresholds": list(DEFAULT_THR), "val_qwk": float(va_qwk), "epoch": epoch},
                       ckpt_path)
            print("  saved best model")
        elif epoch - best_epoch >= args.patience and stage == 2:
            print(f"Early stopping: no improvement for {args.patience} epochs.")
            break

    # ---- final evaluation of the best epoch + decision-threshold tuning ----
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    _, _, y_true, preds = run_epoch(model, val_loader, loss_fn, device, use_amp=use_amp)
    base_qwk = qwk(y_true, to_grades(preds))
    thr, tuned_qwk = optimize_thresholds(preds, y_true)
    use_thr = thr if tuned_qwk > base_qwk + 0.002 else DEFAULT_THR
    ckpt["thresholds"] = list(use_thr)
    torch.save(ckpt, ckpt_path)

    metrics = make_report(y_true, preds, use_thr, OUTPUTS, prefix="val")
    metrics.update(best_epoch=best_epoch, qwk_default_thresholds=round(float(base_qwk), 4),
                   qwk_tuned_thresholds=round(float(tuned_qwk), 4))
    (OUTPUTS / "val_metrics.json").write_text(json.dumps(metrics, indent=2))
    (OUTPUTS / "history.json").write_text(json.dumps(history, indent=2))
    save_curves(history, OUTPUTS / "training_curves.png")

    print(f"\nBest epoch: {best_epoch} | val QWK (default cut points): {base_qwk:.3f} | tuned: {tuned_qwk:.3f}")
    print("Thresholds saved in model:", list(use_thr))
    print("Per-class recall:", np.round(per_class_recall(y_true, to_grades(preds, use_thr)), 2))
    print("Referable DR (grade>=2):", metrics["referable_dr"])
    print(f"Model saved to {ckpt_path}; reports in {OUTPUTS}/")
    print("Note: tuned thresholds were fitted on the validation set, so that QWK is slightly optimistic.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--warmup_epochs", type=int, default=2, help="epochs with only the output layer trained")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-4, help="fine-tuning learning rate")
    p.add_argument("--head_lr", type=float, default=1e-3, help="warm-up learning rate")
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--arch", default="efficientnet_b0")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--img_dir", default=str(RAW / "train_images"))
    p.add_argument("--cache", default="auto", help="'auto', a path to .npz, or '' for none")
    p.add_argument("--out", default=str(MODELS / "best_model.pth"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_pretrained", action="store_true", help="skip ImageNet weights (offline smoke tests)")
    p.add_argument("--limit", type=int, default=0, help="use only N train images (quick test)")
    main(p.parse_args())
