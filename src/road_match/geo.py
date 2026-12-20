"""Pixel -> map -> WGS 84 conversion and GeoJSON export."""
from __future__ import annotations

import json
from pathlib import Path

from affine import Affine
from pyproj import Transformer
from rasterio.transform import xy


def pixels_to_lonlat(rows, cols, transform: Affine, crs) -> list[tuple[float, float]]:
    """Pixel centres to (lon, lat) in degrees, EPSG:4326.

    GeoJSON (RFC 7946) must be in WGS 84 longitude/latitude, so projected
    coordinates (e.g. UTM metres) are always reprojected here.
    """
    if len(rows) == 0:
        return []
    xs, ys = xy(transform, list(rows), list(cols), offset="center")
    to_wgs = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    lon, lat = to_wgs.transform(xs, ys)
    return list(zip(lon, lat))


def write_geojson(path, detections, transform: Affine, crs, source: str = "") -> int:
    pts = pixels_to_lonlat([d.row for d in detections], [d.col for d in detections], transform, crs)
    features = [{
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": [round(lon, 7), round(lat, 7)]},
        "properties": {"score": round(d.score, 4), "angle": d.angle, "source": source},
    } for d, (lon, lat) in zip(detections, pts)]
    Path(path).write_text(json.dumps({"type": "FeatureCollection", "features": features}, indent=1))
    return len(features)
