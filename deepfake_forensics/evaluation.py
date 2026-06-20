"""Metrics, bootstrap confidence intervals, McNemar's test, run aggregation.

Every function computes from the predictions/labels you pass in. Nothing returns
a fixed metric, interval, or p-value. These back the manuscript's statistical
validation (Table 17). Run them on your real prediction files.
"""

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def basic_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, int)
    y_pred = np.asarray(y_pred, int)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(prec), "recall": float(rec), "f1": float(f1),
        "false_positives": int(np.sum((y_pred == 1) & (y_true == 0))),
        "false_negatives": int(np.sum((y_pred == 0) & (y_true == 1))),
    }


def bootstrap_ci(y_true, y_pred, n_boot=1000, alpha=0.05, seed=0):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, int)
    y_pred = np.asarray(y_pred, int)
    n = len(y_true)
    accs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        accs[b] = accuracy_score(y_true[idx], y_pred[idx])
    return (float(accs.mean()),
            float(np.percentile(accs, 100 * alpha / 2)),
            float(np.percentile(accs, 100 * (1 - alpha / 2))))


def mcnemar_test(y_true, pred_a, pred_b):
    from scipy.stats import chi2
    y_true = np.asarray(y_true, int)
    a_ok = np.asarray(pred_a, int) == y_true
    b_ok = np.asarray(pred_b, int) == y_true
    b = int(np.sum(~a_ok & b_ok))
    c = int(np.sum(a_ok & ~b_ok))
    if b + c == 0:
        return 0.0, 1.0
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    return float(stat), float(chi2.sf(stat, df=1))


def aggregate_runs(accs):
    arr = np.asarray(accs, float)
    return {"mean": float(arr.mean()),
            "std": float(arr.std(ddof=1) if arr.size > 1 else 0.0),
            "n_runs": int(arr.size), "values": arr.tolist()}
