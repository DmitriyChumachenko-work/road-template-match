"""Rotated template matching for road-like features on satellite imagery."""
from .core import Detection, match_template, non_max_suppression, detect
from .geo import pixels_to_lonlat, write_geojson
from .evaluate import precision_recall

__all__ = ["Detection", "match_template", "non_max_suppression", "detect",
           "pixels_to_lonlat", "write_geojson", "precision_recall"]
__version__ = "0.1.0"
