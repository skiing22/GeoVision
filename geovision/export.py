"""Export one model to ONNX and save demo samples.

Picks the smallest model whose validation IoU is within 0.01 of the best.
A gap that small is less than the change from one epoch to the next.

Usage: python -m geovision.export --data data --runs runs --results results --out demo
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import onnxruntime
import torch

from .data import load_chip, read_split
from .evaluate import load_model

TILE = 512


def export_onnx(model, path):
    """Write the model to ONNX and check it gives the same output as PyTorch."""
    example = torch.randn(1, 2, TILE, TILE)
    torch.onnx.export(model, (example,), str(path), input_names=["image"], output_names=["logit"],
                      opset_version=17, dynamo=False)
    with torch.no_grad():
        expected = model(example).numpy()
    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    difference = float(np.abs(session.run(None, {"image": example.numpy()})[0] - expected).max())
    if difference > 1e-2:
        raise RuntimeError(f"ONNX output differs from PyTorch by {difference}")
    return difference


def pick_model(methods, tolerance=0.01):
    models = {name: m for name, m in methods.items() if "valid_iou" in m}
    top = max(m["valid_iou"] for m in models.values())
    close = [name for name, m in models.items() if top - m["valid_iou"] <= tolerance]
    return min(close, key=lambda name: models[name]["parameters_millions"])


def pick_samples(root, count=6):
    """First clearly flooded chip from each test event, chosen without looking at predictions."""
    picked = {}
    for split in ("bolivia", "test"):
        for chip in read_split(root, split):
            event = chip.split("_")[0]
            if event in picked or len(picked) == count:
                continue
            _, mask, permanent = load_chip(root, chip)
            if 0.1 < ((mask == 1) & ~permanent).mean() < 0.7:
                picked[event] = chip
    return list(picked.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data")
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--results", default="results")
    parser.add_argument("--out", default="demo")
    args = parser.parse_args()

    methods = json.loads((Path(args.results) / "metrics.json").read_text())["methods"]
    best = pick_model(methods)
    out = Path(args.out)
    (out / "samples").mkdir(parents=True, exist_ok=True)
    difference = export_onnx(load_model(Path(args.runs) / best / "best.pt"), out / "model.onnx")
    (out / "model.json").write_text(json.dumps({"model": best, "threshold": methods[best]["threshold"]}))
    folder = Path(args.data) / "data/flood_events/HandLabeled"
    samples = pick_samples(args.data)
    for chip in samples:
        for layer in ("S1Hand", "LabelHand", "JRCWaterHand"):
            shutil.copy(folder / layer / f"{chip}_{layer}.tif", out / "samples")
    print(f"Exported {best} (max difference {difference:.1e}) and {len(samples)} samples to {out}/")


if __name__ == "__main__":
    main()
