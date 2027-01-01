"""A tiny fake dataset with the same layout as Sen1Floods11."""
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

SPLITS = {"train": ["Ghana_1", "Ghana_2", "India_3", "India_4"], "valid": ["Ghana_5", "India_6"],
          "test": ["Ghana_7", "India_8"], "bolivia": ["Bolivia_9"]}


def write(path, array, dtype):
    path.parent.mkdir(parents=True, exist_ok=True)
    array = array if array.ndim == 3 else array[None]
    with rasterio.open(path, "w", driver="GTiff", height=array.shape[1], width=array.shape[2], count=array.shape[0],
                       dtype=dtype, crs="EPSG:4326", transform=from_origin(10, 5, 9e-5, 9e-5)) as f:
        f.write(array.astype(dtype))


@pytest.fixture(scope="session")
def root(tmp_path_factory):
    root = tmp_path_factory.mktemp("sen1floods11")
    hand = root / "data/flood_events/HandLabeled"
    rows, columns = np.mgrid[:512, :512]
    for split, chips in SPLITS.items():
        lines = []
        for chip in chips:
            rng = np.random.default_rng(int(chip.split("_")[1]))
            water = np.abs(rows - rng.integers(150, 360) - 60 * np.sin(columns / 70)) < 60
            vv = np.where(water, -19, -9) + rng.normal(0, 2, water.shape)
            vh = np.where(water, -26, -15) + rng.normal(0, 2, water.shape)
            db, label = np.stack([vv, vh]), water.astype(int)
            db[:, :10, :10] = np.nan
            label[-10:] = -1
            write(hand / "S1Hand" / f"{chip}_S1Hand.tif", db, "float32")
            write(hand / "LabelHand" / f"{chip}_LabelHand.tif", label, "int16")
            write(hand / "JRCWaterHand" / f"{chip}_JRCWaterHand.tif", water & (columns < 100), "uint8")
            lines.append(f"{chip}_S1Hand.tif,{chip}_LabelHand.tif")
        path = root / f"splits/flood_handlabeled/flood_{split}_data.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n")
    return root
