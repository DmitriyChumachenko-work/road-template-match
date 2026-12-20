"""Simple point-based accuracy check against reference points."""
from __future__ import annotations

import numpy as np


def precision_recall(detected, reference, tolerance: float) -> dict:
    """Greedy one-to-one matching of points within `tolerance` (same units as input).

    `detected` may also be the result of detect(); the points are then (col, row) pixels.
    """
    detected = [(d.col, d.row) if hasattr(d, "col") else d for d in detected]
    det = np.asarray(detected, dtype=float).reshape(-1, 2)
    ref = np.asarray(reference, dtype=float).reshape(-1, 2)
    used = np.zeros(len(ref), dtype=bool)
    tp = 0
    for p in det:
        if not len(ref):
            break
        d = np.hypot(*(ref - p).T)
        d[used] = np.inf
        i = int(np.argmin(d))
        if d[i] <= tolerance:
            used[i] = True
            tp += 1
    fp, fn = len(det) - tp, len(ref) - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}
