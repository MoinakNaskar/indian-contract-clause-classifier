import json, numpy as np
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix
from taxonomy import LABELS


def ece(probs, y, bins=15):
    conf, pred = probs.max(1), probs.argmax(1)
    edges, e = np.linspace(0, 1, bins + 1), 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def bootstrap_ci(y, p, fn, n=1000, seed=0):
    rng, n_ = np.random.default_rng(seed), len(y)
    vals = [fn(y[idx], p[idx]) for idx in (rng.integers(0, n_, n_) for _ in range(n))]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def evaluate(y, probs):
    y, p = np.asarray(y), probs.argmax(1)
    present = sorted(set(y.tolist()))
    mf = lambda a, b: f1_score(a, b, labels=present, average="macro", zero_division=0)
    return {
        "n": int(len(y)), "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(mf(y, p)), "macro_f1_95ci": bootstrap_ci(y, p, mf),
        "micro_f1": float(f1_score(y, p, average="micro")), "ece": ece(probs, y),
        "per_class": classification_report(y, p, labels=present, target_names=[LABELS[i] for i in present],
                                           output_dict=True, zero_division=0),
        "confusion": {"labels": [LABELS[i] for i in present],
                      "matrix": confusion_matrix(y, p, labels=present).tolist()},
    }


def load(path):
    return [json.loads(l) for l in open(path)]
