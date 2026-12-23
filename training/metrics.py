"""Evaluation metrics (numpy/pandas only). Convention: positive class = Fake (1)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    """AUC via the rank-sum (Mann-Whitney U) formula, with tie handling. None if one class only."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = pd.Series(y_score).rank(method="average").to_numpy()
    return float((ranks[y_true == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def binary_metrics(y_true, y_score, threshold: float = 0.5) -> dict:
    """Accuracy / precision / recall / F1 / AUC / confusion matrix for P(fake) scores.

    confusion_matrix = [[TN, FP], [FN, TP]]  (rows: actual Real, Fake; cols: predicted Real, Fake),
    which is exactly what the Analytics page expects.
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    pred = (y_score >= threshold).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    n = len(y_true)

    def div(a: float, b: float) -> float:
        return float(a / b) if b else 0.0

    precision = div(tp, tp + fp)
    recall = div(tp, tp + fn)
    return {
        "accuracy": div(tp + tn, n),
        "precision": precision,
        "recall": recall,
        "f1": div(2 * precision * recall, precision + recall),
        "auc": roc_auc(y_true, y_score),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "n_samples": n,
        "n_real": int((y_true == 0).sum()),
        "n_fake": int((y_true == 1).sum()),
        "threshold": threshold,
    }
