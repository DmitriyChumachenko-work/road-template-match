"""Template matching with rotations and non-maximum suppression."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Detection:
    row: float     # centre of the match, pixel row
    col: float     # centre of the match, pixel column
    score: float   # normalised cross-correlation, -1..1
    angle: float   # template rotation in degrees


def to_gray(image: np.ndarray) -> np.ndarray:
    """(bands, rows, cols) or (rows, cols) array -> float32 grey image scaled 0..1."""
    img = np.asarray(image, dtype=np.float32)
    if img.ndim == 3:
        img = img[:3].mean(axis=0)
    lo, hi = np.percentile(img, [2, 98])
    if hi <= lo:
        return np.zeros_like(img, dtype=np.float32)
    return np.clip((img - lo) / (hi - lo), 0, 1).astype(np.float32)


def rotate(template: np.ndarray, angle: float) -> np.ndarray:
    """Rotate a template around its centre, keeping the whole rotated patch."""
    h, w = template.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(round(h * sin + w * cos)), int(round(h * cos + w * sin))
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(template, m, (nw, nh), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT)


def match_template(gray: np.ndarray, template: np.ndarray,
                   angles=(0, 45, 90, 135)) -> tuple[np.ndarray, np.ndarray]:
    """Best NCC score per pixel over all rotations, and the angle that gave it.

    Scores are placed at the centre of the template, so the maps have the
    same shape as the image (borders get -1).
    """
    gray = gray.astype(np.float32)
    best = np.full(gray.shape, -1.0, dtype=np.float32)
    best_angle = np.zeros(gray.shape, dtype=np.float32)
    for angle in angles:
        t = rotate(template.astype(np.float32), angle)
        th, tw = t.shape
        if th > gray.shape[0] or tw > gray.shape[1]:
            continue
        res = cv2.matchTemplate(gray, t, cv2.TM_CCOEFF_NORMED)
        res = np.nan_to_num(res, nan=-1.0)
        r0, c0 = th // 2, tw // 2
        view = best[r0:r0 + res.shape[0], c0:c0 + res.shape[1]]
        better = res > view
        view[better] = res[better]
        best_angle[r0:r0 + res.shape[0], c0:c0 + res.shape[1]][better] = angle
    return best, best_angle


def non_max_suppression(score: np.ndarray, threshold: float,
                        min_distance: int) -> list[tuple[int, int]]:
    """Local maxima above threshold, at least min_distance pixels apart.

    Neighbouring hits of the same feature are merged into one detection.
    """
    size = 2 * min_distance + 1
    dilated = cv2.dilate(score, np.ones((size, size), np.uint8))
    peaks = np.argwhere((score >= threshold) & (score >= dilated))
    order = np.argsort(-score[peaks[:, 0], peaks[:, 1]])
    kept: list[tuple[int, int]] = []
    for r, c in peaks[order]:
        if all((r - kr) ** 2 + (c - kc) ** 2 >= min_distance ** 2 for kr, kc in kept):
            kept.append((int(r), int(c)))
    return kept


def detect(image: np.ndarray, template_window: tuple[int, int, int, int],
           threshold: float = 0.6, min_distance: int = 10,
           angles=(0, 45, 90, 135)) -> list[Detection]:
    """Detect features similar to a sample cut from the image itself.

    template_window = (row, col, height, width) of the sample in pixels.
    """
    gray = to_gray(image)
    r, c, h, w = template_window
    template = gray[r:r + h, c:c + w]
    if template.shape != (h, w) or template.std() == 0:
        raise ValueError("template window is outside the image or has no contrast")
    score, angle = match_template(gray, template, angles)
    return [Detection(row=r_, col=c_, score=float(score[r_, c_]), angle=float(angle[r_, c_]))
            for r_, c_ in non_max_suppression(score, threshold, min_distance)]
