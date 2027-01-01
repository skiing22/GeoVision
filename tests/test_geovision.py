import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio
import torch
from rasterio.crs import CRS
from rasterio.transform import from_origin
from streamlit.testing.v1 import AppTest

from geovision.data import FloodDataset, augment, load_chip, read_split
from geovision.export import pick_model
from geovision.metrics import Scores, otsu_threshold
from geovision.model import flood_loss
from geovision.predict import FLOOD, NO_DATA, PERMANENT, area_km2, classify, predict_probability, read_scene
from geovision.radar import IGNORE, normalise


def test_labels_are_masks_not_the_image(root):
    image, mask = FloodDataset(root, "train")[0]
    assert image.shape == (2, 512, 512) and mask.shape == (512, 512)
    assert set(mask.unique().tolist()) == {0, 1, IGNORE}


def test_missing_radar_and_labels_are_ignored(root):
    _, mask, _ = load_chip(root, "Ghana_1")
    assert (mask[:10, :10] == IGNORE).all() and (mask[-10:] == IGNORE).all()


def test_splits_do_not_overlap(root):
    splits = [set(read_split(root, s)) for s in ("train", "valid", "test", "bolivia")]
    assert sum(map(len, splits)) == len(set.union(*splits))


def test_normalise_is_the_same_for_every_image():
    db = np.array([[[-10.0]], [[-20.0]]])
    other = np.array([[[-10.0, 0.0]], [[-20.0, -5.0]]])
    assert np.allclose(normalise(db)[:, 0, 0], normalise(other)[:, 0, 0])
    assert np.isfinite(normalise(np.full((2, 2, 2), np.nan))).all()


def test_augment_moves_image_and_mask_together():
    mask = np.random.default_rng(0).integers(0, 2, (64, 64)).astype(np.uint8)
    image = np.stack([mask, mask]).astype(np.float32)
    for _ in range(20):
        new_image, new_mask = augment(image, mask, 32)
        assert (new_image[0] == new_mask).all()


def test_scores_match_hand_calculation():
    prediction = np.array([[1, 1, 0, 0, 1]])
    mask = np.array([[1, 0, 1, 0, IGNORE]])
    assert Scores().add(prediction, mask).result() == {"iou": 0.3333, "dice": 0.5, "precision": 0.5, "recall": 0.5}


def test_loss_ignores_unlabelled_pixels():
    mask = torch.tensor([[[1, 0], [IGNORE, IGNORE]]])
    good = torch.tensor([[[[9.0, -9.0], [9.0, 9.0]]]])
    also_good = torch.tensor([[[[9.0, -9.0], [-9.0, -9.0]]]])
    assert torch.isclose(flood_loss(good, mask), flood_loss(also_good, mask))
    assert flood_loss(good, mask) < flood_loss(-good, mask)


def test_otsu_splits_two_groups():
    rng = np.random.default_rng(0)
    values = np.concatenate([rng.normal(-26, 1, 5000), rng.normal(-15, 1, 5000)])
    assert -23.5 < otsu_threshold(values) < -17.5


@pytest.mark.parametrize("shape", [(512, 512), (1000, 1300), (513, 900), (200, 700), (40, 40)])
def test_tiles_join_without_seams(shape):
    db = np.random.default_rng(0).uniform(-24, -6, (2, *shape)).astype(np.float32)
    result = predict_probability(db, lambda tile: tile[0])
    assert result.shape == shape and np.allclose(result, normalise(db)[0], atol=1e-4)


def test_area():
    classes = np.full((100, 100), FLOOD, np.uint8)
    utm = area_km2(classes, FLOOD, from_origin(0, 0, 10, 10), CRS.from_epsg(32643))
    assert np.isclose(utm, 1.0)
    degrees = area_km2(classes, FLOOD, from_origin(75, 60, 0.001, 0.001), CRS.from_epsg(4326))
    assert np.isclose(degrees, 11.14 * 5.58, rtol=0.01)  # a degree of longitude halves at 60 degrees


def test_classes():
    probability, valid = np.array([[0.9, 0.9, 0.1, 0.9]]), np.array([[True, True, True, False]])
    result = classify(probability, 0.5, valid, np.array([[False, True, True, False]]))
    assert result.tolist() == [[FLOOD, PERMANENT, 0, NO_DATA]]


def test_rejects_values_that_are_not_db(tmp_path):
    path = tmp_path / "linear.tif"
    with rasterio.open(path, "w", driver="GTiff", height=8, width=8, count=2, dtype="float32") as f:
        f.write(np.full((2, 8, 8), 0.1, np.float32))
    with pytest.raises(ValueError, match="dB"):
        read_scene(path)


def test_small_model_wins_a_tie():
    small, large = {"valid_iou": 0.698, "parameters_millions": 6.6}, {"valid_iou": 0.6983, "parameters_millions": 22.4}
    assert pick_model({"baseline": {}, "small": small, "large": large}) == "small"
    assert pick_model({"small": small, "large": {**large, "valid_iou": 0.75}}) == "large"


def test_prediction_works_without_pytorch():
    code = "import sys; sys.modules['torch'] = None; import geovision.predict"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_demo_app_runs():
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=120).run()
    assert not app.exception and not app.error
    assert [m.label for m in app.metric][:2] == ["Flood water", "Permanent water"]
    app.sidebar.radio[0].set_value("Upload GeoTIFF").run()
    assert not app.exception and len(app.tabs) == 3


def test_whole_pipeline(root, tmp_path):
    """Train, evaluate, export and predict on the fake data."""
    def run(module, *args):
        subprocess.run([sys.executable, "-m", f"geovision.{module}", *map(str, args)], check=True)

    runs, results, demo = tmp_path / "runs", tmp_path / "results", tmp_path / "demo"
    for model in ("unet", "deeplabv3plus"):
        run("train", "--model", model, "--data", root, "--out", runs, "--epochs", 2, "--batch-size", 4, "--crop", 128,
            "--no-pretrained")
    run("evaluate", "--data", root, "--runs", runs, "--out", results)
    methods = json.loads((results / "metrics.json").read_text())["methods"]
    assert set(methods) == {"otsu_per_chip", "global_vh_threshold", "unet", "deeplabv3plus"}
    assert methods["otsu_per_chip"]["test"]["iou"] > 0.8
    run("export", "--data", root, "--runs", runs, "--results", results, "--out", demo)
    run("figures", "--runs", runs, "--demo", demo, "--out", results)
    scene = root / "data/flood_events/HandLabeled/S1Hand/Bolivia_9_S1Hand.tif"
    run("predict", scene, tmp_path / "flood.tif", "--model", demo, "--permanent", str(scene).replace("S1Hand", "JRCWaterHand"))
    with rasterio.open(scene) as source, rasterio.open(tmp_path / "flood.tif") as output:
        assert output.transform == source.transform and output.crs == source.crs
        assert (output.read(1)[:10, :10] == NO_DATA).all()
