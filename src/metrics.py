import numpy as np


def to_grades(preds, thresholds=(0.5, 1.5, 2.5, 3.5)):
    """Turn continuous model outputs into grades 0-4."""
    return np.digitize(np.asarray(preds), thresholds)


def qwk(y_true, y_pred):
    """Quadratic weighted kappa: 1.0 is perfect, 0 is chance level."""
    from sklearn.metrics import cohen_kappa_score
    return cohen_kappa_score(y_true, y_pred, weights="quadratic")


def per_class_recall(y_true, y_pred):
    """Recall for each grade 0-4 (how many true cases of that grade we caught)."""
    from sklearn.metrics import recall_score
    return recall_score(y_true, y_pred, labels=[0, 1, 2, 3, 4],
                        average=None, zero_division=0)

def optimize_thresholds(preds, y_true, init=(0.5, 1.5, 2.5, 3.5), rounds=3, span=0.5, steps=41):
    """Coordinate-ascent search of the 4 cut points that maximise QWK.

    Tune on validation data only and treat the resulting QWK as optimistic.
    """
    preds = np.asarray(preds, dtype=float)
    y_true = np.asarray(y_true, dtype=int)
    thr = list(init)
    best = qwk(y_true, to_grades(preds, thr))
    for _ in range(rounds):
        for i in range(4):
            lo = thr[i - 1] + 0.05 if i > 0 else thr[i] - span
            hi = thr[i + 1] - 0.05 if i < 3 else thr[i] + span
            for cand in np.linspace(min(lo, thr[i] - span), max(hi, thr[i] + span), steps):
                trial = thr.copy()
                trial[i] = float(cand)
                if any(trial[j] >= trial[j + 1] for j in range(3)):
                    continue
                score = qwk(y_true, to_grades(preds, trial))
                if score > best + 1e-9:
                    best, thr = score, trial
    return tuple(round(float(t), 4) for t in thr), float(best)
