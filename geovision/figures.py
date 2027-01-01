"""Draw the figures used in the README.

Usage: python -m geovision.figures --runs runs --demo demo --out results
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio

from .radar import IGNORE
from .predict import Predictor, predict_probability, read_scene

AGREE, FALSE_ALARM, MISSED = (0.13, 0.44, 0.71), (0.90, 0.45, 0.10), (0.80, 0.10, 0.35)


def grey(db):
    """VH band as a grey image."""
    return np.clip((np.nan_to_num(db[1], nan=-32) + 32) / 27, 0, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--demo", default="demo")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(7, 4))
    for path in sorted(Path(args.runs).glob("*/history.json")):
        history = json.loads(path.read_text())
        axis.plot([r["epoch"] for r in history], [r["iou"] for r in history], label=path.parent.name)
    axis.set(xlabel="Epoch", ylabel="Validation IoU", ylim=(0, 1))
    axis.legend()
    figure.tight_layout()
    figure.savefig(out / "training.png", dpi=130)

    predictor = Predictor(args.demo)
    scenes = sorted((Path(args.demo) / "samples").glob("*_S1Hand.tif"))
    figure, axes = plt.subplots(len(scenes), 3, figsize=(9, 3.1 * len(scenes)), squeeze=False)
    for row, scene in zip(axes, scenes):
        db, _, _, _ = read_scene(scene)
        with rasterio.open(str(scene).replace("S1Hand", "LabelHand")) as f:
            label = f.read(1)
        mask = np.where(label < 0, IGNORE, label)
        water = predict_probability(db, predictor.tile) > predictor.threshold
        compare = np.repeat(grey(db)[..., None], 3, axis=2)
        for colour, where in ((AGREE, water & (mask == 1)), (FALSE_ALARM, water & (mask == 0)), (MISSED, ~water & (mask == 1))):
            compare[where] = colour
        row[0].imshow(grey(db), cmap="gray", vmin=0, vmax=1)
        truth = np.full((*mask.shape, 3), 1.0)
        truth[mask == 1], truth[mask == IGNORE] = (0.03, 0.19, 0.42), (0.75, 0.75, 0.75)
        row[1].imshow(truth, interpolation="nearest")
        row[2].imshow(compare, interpolation="nearest")
        row[0].set_ylabel(scene.name.split("_")[0])
        for axis in row:
            axis.set(xticks=[], yticks=[])
    for axis, title in zip(axes[0], ("Radar (VH)", "Hand label (grey = not labelled)", "Blue correct, orange false alarm, red missed")):
        axis.set_title(title, fontsize=8)
    figure.tight_layout()
    figure.savefig(out / "examples.png", dpi=110)


if __name__ == "__main__":
    main()
