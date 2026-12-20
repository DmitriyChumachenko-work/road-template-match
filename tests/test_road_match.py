import json

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin

from road_match import detect, non_max_suppression, pixels_to_lonlat, precision_recall, write_geojson
from road_match.cli import main


def synthetic_scene():
    """Dark background with two horizontal and one vertical bright 'road'."""
    rng = np.random.default_rng(0)
    img = rng.normal(0.2, 0.02, (200, 200)).astype(np.float32)
    img[50:54, :] = 0.9
    img[150:154, :] = 0.9
    img[:, 100:104] = 0.9
    return img


def test_detects_roads_and_not_background():
    img = synthetic_scene()
    dets = detect(img, (42, 20, 20, 20), threshold=0.7, min_distance=15)
    assert len(dets) > 5
    for d in dets:
        on_road = 45 <= d.row <= 59 or 145 <= d.row <= 159 or 95 <= d.col <= 109
        assert on_road, d


def test_rotation_finds_vertical_road():
    img = synthetic_scene()
    only0 = detect(img, (42, 20, 20, 20), threshold=0.7, min_distance=15, angles=(0,))
    with90 = detect(img, (42, 20, 20, 20), threshold=0.7, min_distance=15, angles=(0, 90))
    vertical = lambda ds: [d for d in ds if 95 <= d.col <= 109 and not (40 <= d.row <= 64 or 140 <= d.row <= 164)]
    assert len(vertical(with90)) > len(vertical(only0))


def test_nms_merges_neighbours():
    s = np.zeros((50, 50), np.float32)
    s[10, 10], s[11, 12], s[40, 40] = 0.9, 0.8, 0.95
    assert sorted(non_max_suppression(s, 0.5, 5)) == [(10, 10), (40, 40)]


def test_flat_template_rejected():
    img = np.ones((50, 50), np.float32)
    with pytest.raises(ValueError):
        detect(img, (0, 0, 10, 10))


def test_utm_pixels_become_degrees():
    # Astana area, UTM 42N
    t = from_origin(600000, 5670000, 10, 10)
    (lon, lat), = pixels_to_lonlat([0], [0], t, CRS.from_epsg(32642))
    assert 70 < lon < 73 and 50 < lat < 52


def test_geojson_is_wgs84(tmp_path):
    img = synthetic_scene()
    dets = detect(img, (42, 20, 20, 20), threshold=0.7, min_distance=15)
    out = tmp_path / "d.geojson"
    n = write_geojson(out, dets, from_origin(600000, 5670000, 10, 10), CRS.from_epsg(32642))
    gj = json.loads(out.read_text())
    assert n == len(gj["features"]) == len(dets)
    lon, lat = gj["features"][0]["geometry"]["coordinates"]
    assert -180 <= lon <= 180 and -90 <= lat <= 90


def test_precision_recall():
    m = precision_recall([(0, 0), (10, 10), (50, 50)], [(1, 0), (10, 12), (90, 90)], tolerance=3)
    assert m["tp"] == 2 and m["fp"] == 1 and m["fn"] == 1
    assert m["precision"] == pytest.approx(2 / 3)


def test_cli(tmp_path):
    import rasterio
    img = (synthetic_scene() * 255).astype(np.uint8)
    tif = tmp_path / "s.tif"
    with rasterio.open(tif, "w", driver="GTiff", width=200, height=200, count=1, dtype="uint8",
                       crs="EPSG:32642", transform=from_origin(600000, 5670000, 10, 10)) as dst:
        dst.write(img, 1)
    out = tmp_path / "o.geojson"
    png = tmp_path / "p.png"
    assert main([str(tif), "--template", "42", "20", "20", "20", "--threshold", "0.7",
                 "--min-distance", "15", "-o", str(out), "--preview", str(png)]) == 0
    assert json.loads(out.read_text())["features"] and png.exists()


def test_precision_recall_takes_detections():
    from road_match import Detection
    assert precision_recall([Detection(row=5, col=9, score=0.9, angle=0)], [(9, 5)], 1)["tp"] == 1


def test_cli_needs_a_crs_and_hides_the_folder(tmp_path):
    import json
    import pytest
    rng = np.random.default_rng(0)
    data = rng.integers(1, 255, (3, 60, 60)).astype("uint8")
    for name, crs in (("with.tif", "EPSG:32642"), ("without.tif", None)):
        with rasterio.open(tmp_path / name, "w", driver="GTiff", width=60, height=60, count=3, dtype="uint8", crs=crs,
                           transform=rasterio.transform.from_origin(500000, 5600000, 10, 10)) as dst:
            dst.write(data)
    args = ["--template", "20", "20", "12", "12", "-o", str(tmp_path / "o.geojson")]
    with pytest.raises(SystemExit):
        main([str(tmp_path / "without.tif"), *args])
    assert main([str(tmp_path / "with.tif"), *args]) == 0
    found = json.loads((tmp_path / "o.geojson").read_text())["features"]
    assert found and found[0]["properties"]["source"] == "with.tif"


def test_matching_is_not_greedy():
    from road_match.evaluate import precision_recall
    # the first detection is close to both references; greedy pairing steals the only match of the second
    r = precision_recall([(1, 0), (2.8, 0)], [(2, 0), (0, 0)], tolerance=1.0)
    assert r["tp"] == 2
