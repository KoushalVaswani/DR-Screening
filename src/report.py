"""Evaluation report: metrics JSON + confusion matrix + per-class recall plots."""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix

from src.metrics import per_class_recall, qwk, to_grades

NAMES = ["0 No DR", "1 Mild", "2 Moderate", "3 Severe", "4 Prolif."]


def make_report(y_true, preds, thresholds, out_dir="outputs", prefix="val"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    y_true = np.asarray(y_true, dtype=int)
    y_pred = to_grades(preds, thresholds)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3, 4])
    recall = per_class_recall(y_true, y_pred)
    # referable DR = grade >= 2 (the usual screening decision)
    ref_true, ref_pred = y_true >= 2, y_pred >= 2
    tp = int((ref_true & ref_pred).sum()); fn = int((ref_true & ~ref_pred).sum())
    tn = int((~ref_true & ~ref_pred).sum()); fp = int((~ref_true & ref_pred).sum())
    metrics = {
        "n_images": int(len(y_true)),
        "qwk": round(float(qwk(y_true, y_pred)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "per_class_recall": {str(i): round(float(r), 4) for i, r in enumerate(recall)},
        "referable_dr": {
            "sensitivity": round(tp / max(tp + fn, 1), 4),
            "specificity": round(tn / max(tn + fp, 1), 4),
        },
        "thresholds": [float(t) for t in thresholds],
        "confusion_matrix": cm.tolist(),
    }
    (out / f"{prefix}_metrics.json").write_text(json.dumps(metrics, indent=2))

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    ax[0].imshow(cm, cmap="Blues")
    ax[0].set_xticks(range(5)); ax[0].set_yticks(range(5))
    ax[0].set_xticklabels(NAMES, rotation=30, ha="right"); ax[0].set_yticklabels(NAMES)
    ax[0].set_xlabel("Predicted"); ax[0].set_ylabel("True")
    ax[0].set_title(f"Confusion matrix (QWK {metrics['qwk']:.3f})")
    for i in range(5):
        for j in range(5):
            ax[0].text(j, i, cm[i, j], ha="center", va="center",
                       color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax[1].bar(NAMES, recall, color="#0f6e6e")
    ax[1].set_ylim(0, 1); ax[1].set_ylabel("Recall"); ax[1].set_title("Per-class recall")
    ax[1].tick_params(axis="x", rotation=30)
    for i, r in enumerate(recall):
        ax[1].text(i, r + 0.02, f"{r:.2f}", ha="center")
    fig.tight_layout()
    fig.savefig(out / f"{prefix}_report.png", dpi=150)
    plt.close(fig)
    return metrics
