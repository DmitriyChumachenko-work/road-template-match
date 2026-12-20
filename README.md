# road-template-match

**Find road-like features on a satellite image from one sample.** Cut a small patch of road
from the image, and the tool finds similar places across the scene, at several rotations, then
writes them as GeoJSON points in WGS 84 that open correctly in QGIS or on a web map.

It started as a course exercise (template matching with OpenCV and Rasterio) and was rewritten
from scratch for open data, with three fixes the first version lacked:

- **Correct coordinates.** Pixels are converted to map coordinates of the image CRS and then
  reprojected to longitude/latitude (EPSG:4326), as GeoJSON requires. Writing UTM metres into a
  GeoJSON puts the points in the wrong place.
- **Rotations.** Roads run in every direction, so the sample is matched at several angles
  (default 0, 45, 90, 135°).
- **Merged hits.** Neighbouring matches of the same road are merged by non-maximum suppression.

![Detections on Sentinel-2 over south-west Astana](docs/astana_demo.png)

*Sentinel-2 L2A true colour, tile 42UXB, 12 July 2024 (1.8% cloud), 10 m, 600×600 px window
over south-west Astana. Blue box: the road sample. Red circles: 55 detections at threshold 0.6.
Most hits sit on roads; some false positives fall on bright field edges and building blocks.
Contains modified Copernicus Sentinel data 2024.*

## Install

```bash
pip install -e .            # Python 3.9+
pip install -e .[test] && pytest
```

## Use

```bash
# free Sentinel-2 COG from the AWS open data registry (~290 MB)
curl -O https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/42/U/XB/2024/7/S2B_42UXB_20240712_0_L2A/TCI.tif

road-match TCI.tif --window 3500 6400 600 600 --template 80 125 14 30 \
    --threshold 0.6 --min-distance 12 --angles 0 30 60 90 120 150 \
    -o detections.geojson --preview preview.png
```

`--window ROW COL H W` processes part of the scene, `--template ROW COL H W` is the sample
inside that part (pixels, counted from the corner of the window). The image must have a CRS. Raise `--threshold` for fewer, surer hits.

From Python:

```python
from road_match import detect, write_geojson
dets = detect(array, template_window=(80, 125, 14, 30), threshold=0.6)
write_geojson("out.geojson", dets, transform, crs)
```

`road_match.precision_recall(detected, reference, tolerance)` scores detections against
reference points (for example OpenStreetMap road vertices) with one-to-one matching.

## Limits

Template matching is a baseline, not a road extractor: it finds points that look like the
sample, not connected lines. Fields with linear patterns and building edges cause false
positives, and accuracy on this demo has not been measured against a reference layer yet.
For production road mapping use a segmentation model (U-Net) trained on labelled data.

## License

MIT
