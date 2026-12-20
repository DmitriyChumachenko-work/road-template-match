"""Command line: road-match image.tif --template ROW COL H W -o detections.geojson"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import rasterio

from .core import detect, to_gray
from .geo import write_geojson


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", help="GeoTIFF (any CRS), e.g. Sentinel-2 TCI")
    p.add_argument("--template", nargs=4, type=int, required=True, metavar=("ROW", "COL", "H", "W"),
                   help="sample in pixels; with --window, counted from the corner of that window")
    p.add_argument("--window", nargs=4, type=int, metavar=("ROW", "COL", "H", "W"),
                   help="process only this part of the image")
    p.add_argument("--threshold", type=float, default=0.6)
    p.add_argument("--min-distance", type=int, default=10, help="merge hits closer than this (pixels)")
    p.add_argument("--angles", type=float, nargs="+", default=[0, 45, 90, 135])
    p.add_argument("-o", "--output", default="detections.geojson")
    p.add_argument("--preview", help="optional PNG with detections drawn")
    a = p.parse_args(argv)

    with rasterio.open(a.image) as src:
        if a.window:
            r, c, h, w = a.window
            win = rasterio.windows.Window(c, r, w, h)
            data = src.read(window=win)
            transform = src.window_transform(win)
        else:
            data = src.read()
            transform = src.transform
        crs = src.crs
    if crs is None:
        p.error(f"{a.image} has no CRS, so detections cannot be placed on the map")
    dets = detect(data, tuple(a.template), a.threshold, a.min_distance, tuple(a.angles))
    n = write_geojson(a.output, dets, transform, crs, source=Path(a.image).name)
    print(f"{n} detections -> {a.output}")

    if a.preview:
        rgb = (to_gray(data) * 255).astype(np.uint8) if data.shape[0] < 3 else \
            np.dstack([(np.clip(b / max(np.percentile(b, 98), 1), 0, 1) * 255).astype(np.uint8) for b in data[:3]])
        img = cv2.cvtColor(rgb, cv2.COLOR_GRAY2BGR) if rgb.ndim == 2 else cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        r, c, h, w = a.template
        cv2.rectangle(img, (c, r), (c + w, r + h), (255, 200, 0), 2)
        for d in dets:
            cv2.circle(img, (int(d.col), int(d.row)), 6, (0, 0, 255), 2)
        cv2.imwrite(a.preview, img)
        print(f"preview -> {a.preview}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
