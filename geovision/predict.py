"""Map water in a Sentinel-1 GeoTIFF of any size.

Usage: python -m geovision.predict scene.tif flood.tif --permanent jrc.tif

The input needs two bands, VV then VH, in dB. The output is a GeoTIFF with
the same map position: 0 land, 1 flood water, 2 permanent water, 255 no data.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime
import rasterio
from rasterio.warp import Resampling, reproject

from .radar import normalise

TILE, STEP = 512, 384  # tiles overlap by 128 pixels
LAND, FLOOD, PERMANENT, NO_DATA = 0, 1, 2, 255


class Predictor:
    """Runs the ONNX model, so PyTorch is not needed at prediction time."""

    def __init__(self, folder="demo"):
        folder = Path(folder)
        info = json.loads((folder / "model.json").read_text())
        self.name, self.threshold = info["model"], info["threshold"]
        self.session = onnxruntime.InferenceSession(str(folder / "model.onnx"), providers=["CPUExecutionProvider"])

    def tile(self, image):
        logit = self.session.run(None, {"image": image[None]})[0][0, 0]
        return 1 / (1 + np.exp(-logit))


def starts(length):
    """Tile positions that cover the whole length, with the last one flush to the edge."""
    return sorted({*range(0, max(length - TILE, 0), STEP), max(length - TILE, 0)})


def predict_probability(db, predict_tile):
    """Predict overlapping tiles and blend them, so no seams show at tile edges."""
    height, width = db.shape[1:]
    image = normalise(db)
    image = np.pad(image, ((0, 0), (0, max(TILE - height, 0)), (0, max(TILE - width, 0))), mode="reflect" if min(height, width) >= TILE // 2 + 1 else "edge")
    ramp = np.minimum(np.arange(TILE) + 1, TILE - np.arange(TILE)).astype(np.float32)
    weight = np.outer(ramp, ramp) / ramp.max() ** 2
    total, weights = np.zeros(image.shape[1:], np.float32), np.zeros(image.shape[1:], np.float32)
    for top in starts(image.shape[1]):
        for left in starts(image.shape[2]):
            window = np.s_[top:top + TILE, left:left + TILE]
            total[window] += weight * predict_tile(image[(slice(None), *window)])
            weights[window] += weight
    return (total / weights)[:height, :width]


def classify(probability, threshold, valid, permanent=None):
    classes = np.where(probability > threshold, FLOOD, LAND).astype(np.uint8)
    if permanent is not None:
        classes[(classes == FLOOD) & permanent] = PERMANENT
    classes[~valid] = NO_DATA
    return classes


def pixel_area_km2(transform, crs, height):
    """Area of one pixel in each row. In degrees, pixels get narrower away from the equator."""
    size = abs(transform.a * transform.e - transform.b * transform.d)
    if crs is None:
        raise ValueError("The image has no map position, so the area cannot be measured")
    if not crs.is_geographic:
        return np.full(height, size * crs.linear_units_factor[1] ** 2 / 1e6)
    latitude = np.radians(transform.f + transform.e * (np.arange(height) + 0.5))
    metres_lat = 111132.954 - 559.822 * np.cos(2 * latitude) + 1.175 * np.cos(4 * latitude)
    metres_lon = 111412.84 * np.cos(latitude) - 93.5 * np.cos(3 * latitude)
    return size * metres_lat * metres_lon / 1e6


def area_km2(classes, value, transform, crs):
    return float(((classes == value).sum(axis=1) * pixel_area_km2(transform, crs, classes.shape[0])).sum())


def read_scene(source):
    """Read VV/VH and check that the values look like dB."""
    with rasterio.open(source) as f:
        if f.count < 2:
            raise ValueError("The image needs two bands: VV, then VH")
        db = f.read([1, 2], masked=True).astype(np.float32).filled(np.nan)
        transform, crs = f.transform, f.crs
    valid = np.isfinite(db).all(axis=0)
    if not valid.any():
        raise ValueError("The image has no valid pixels")
    if np.median(db[:, valid]) >= 0:
        raise ValueError("The values do not look like dB. Convert first: 10 * log10(backscatter)")
    return db, valid, transform, crs


def read_permanent(source, shape, transform, crs):
    """Read a permanent-water mask (1 = water), moved onto the scene's grid."""
    with rasterio.open(source) as f:
        water = (f.read(1) == 1).astype(np.uint8)
        if f.crs is None or crs is None:
            if water.shape != shape:
                raise ValueError("The permanent-water mask does not match the image")
            return water == 1
        target = np.zeros(shape, np.uint8)
        reproject(water, target, src_transform=f.transform, src_crs=f.crs, dst_transform=transform, dst_crs=crs,
                  resampling=Resampling.nearest)
    return target == 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--permanent", help="GeoTIFF where 1 is permanent water")
    parser.add_argument("--model", default="demo", help="folder with model.onnx and model.json")
    args = parser.parse_args()

    predictor = Predictor(args.model)
    db, valid, transform, crs = read_scene(args.input)
    permanent = read_permanent(args.permanent, valid.shape, transform, crs) if args.permanent else None
    classes = classify(predict_probability(db, predictor.tile), predictor.threshold, valid, permanent)
    with rasterio.open(args.output, "w", driver="GTiff", height=classes.shape[0], width=classes.shape[1], count=1,
                       dtype="uint8", nodata=NO_DATA, transform=transform, crs=crs, compress="deflate") as f:
        f.write(classes, 1)
    print(f"Saved {args.output}")
    if crs is not None:
        label = "Flood water" if args.permanent else "Water (flood and permanent together)"
        print(f"{label}: {area_km2(classes, FLOOD, transform, crs):.2f} km2")


if __name__ == "__main__":
    main()
