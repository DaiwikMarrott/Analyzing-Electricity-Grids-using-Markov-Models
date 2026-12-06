"""Detection metrics in NumPy (checked against scikit-learn in the tests)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def roc_auc(y: np.ndarray, score: np.ndarray) -> float:
    """Area under the ROC curve via the Mann-Whitney rank statistic (ties count half)."""
    y = np.asarray(y, dtype=bool)
    n_pos, n_neg = y.sum(), (~y).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(score).rank(method="average").to_numpy()
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def roc_curve(y: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype=bool)
    order = np.argsort(-np.asarray(score), kind="stable")
    tp = np.concatenate([[0], np.cumsum(y[order])])
    fp = np.concatenate([[0], np.cumsum(~y[order])])
    return fp / max(fp[-1], 1), tp / max(tp[-1], 1)


def average_precision(y: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y, dtype=bool)
    if not y.any():
        return float("nan")
    score = np.asarray(score, dtype=np.float64)
    order = np.argsort(-score, kind="stable")
    s, hits = score[order], y[order]
    # Evaluate only at distinct thresholds, so tied scores enter or leave together.
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tp = np.cumsum(hits)[last]
    precision = tp / (last + 1)
    recall = tp / tp[-1]
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def prf(y: np.ndarray, pred: np.ndarray) -> dict:
    y, pred = np.asarray(y, dtype=bool), np.asarray(pred, dtype=bool)
    tp = int((y & pred).sum())
    fp = int((~y & pred).sum())
    fn = int((y & ~pred).sum())
    tn = int((~y & ~pred).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "fpr": fpr,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def event_metrics(labels: np.ndarray, flags: np.ndarray) -> dict:
    """Per attacked window: was the attack caught, and how many minutes after it started?

    ``labels`` and ``flags`` are (N, T). Only windows with at least one labelled minute count.
    A hit is any flagged minute inside the attacked span.
    """
    hits, delays = [], []
    for lab, flag in zip(labels, flags, strict=True):
        if not lab.any():
            continue
        inside = np.flatnonzero(lab & flag)
        hits.append(inside.size > 0)
        if inside.size:
            delays.append(int(inside[0] - np.flatnonzero(lab)[0]))
    return {
        "event_recall": float(np.mean(hits)) if hits else float("nan"),
        "median_delay_min": float(np.median(delays)) if delays else float("nan"),
    }
