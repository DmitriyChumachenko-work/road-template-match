"""Simple point-based accuracy check against reference points."""
from __future__ import annotations

import numpy as np


def _max_matching(close: list[list[int]], n_ref: int) -> int:
    """Largest one-to-one pairing of detections with reference points (Kuhn's algorithm)."""
    owner = [-1] * n_ref

    def take(i: int, seen: list[bool]) -> bool:
        for j in close[i]:
            if not seen[j]:
                seen[j] = True
                if owner[j] < 0 or take(owner[j], seen):
                    owner[j] = i
                    return True
        return False

    return sum(take(i, [False] * n_ref) for i in range(len(close)))


def precision_recall(detected, reference, tolerance: float) -> dict:
    """One-to-one matching of points within `tolerance` (same units as input).

    The pairing is the largest possible, so the order of the detections does not matter.
    `detected` may also be the result of detect(); the points are then (col, row) pixels.
    """
    detected = [(d.col, d.row) if hasattr(d, "col") else d for d in detected]
    det = np.asarray(detected, dtype=float).reshape(-1, 2)
    ref = np.asarray(reference, dtype=float).reshape(-1, 2)
    if len(det) and len(ref):
        dist = np.hypot(det[:, None, 0] - ref[None, :, 0], det[:, None, 1] - ref[None, :, 1])
        close = [list(np.flatnonzero(row <= tolerance)[np.argsort(row[row <= tolerance])]) for row in dist]
        tp = _max_matching(close, len(ref))
    else:
        tp = 0
    fp, fn = len(det) - tp, len(ref) - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}
