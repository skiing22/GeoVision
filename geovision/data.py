"""Load Sentinel-1 chips with their flood masks."""
import csv
from pathlib import Path

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset

from .radar import IGNORE, normalise


def read_split(root, split):
    """Chip ids (for example 'Ghana_103272') in train, valid, test or bolivia."""
    folder = Path(root) / "splits/flood_handlabeled"
    files = [f for f in sorted(folder.glob("*.csv")) if split in f.name.lower()]
    if len(files) != 1:
        raise FileNotFoundError(f"Expected one '{split}' csv in {folder}, found {len(files)}")
    with open(files[0], newline="") as f:
        return [row[0].split("/")[-1].replace("_S1Hand.tif", "") for row in csv.reader(f) if row and "_S1Hand" in row[0]]


def load_chip(root, chip):
    """Return VV/VH in dB, the water mask, and the permanent-water mask."""
    folder = Path(root) / "data/flood_events/HandLabeled"
    with rasterio.open(folder / "S1Hand" / f"{chip}_S1Hand.tif") as f:
        db = f.read().astype(np.float32)
    with rasterio.open(folder / "LabelHand" / f"{chip}_LabelHand.tif") as f:
        label = f.read(1)
    with rasterio.open(folder / "JRCWaterHand" / f"{chip}_JRCWaterHand.tif") as f:
        permanent = f.read(1) == 1
    mask = np.where(label == 1, 1, 0).astype(np.uint8)
    mask[(label < 0) | ~np.isfinite(db).all(axis=0)] = IGNORE
    return db, mask, permanent


class FloodDataset(Dataset):
    """Chips held in memory. Training adds random crops, flips and rotations."""

    def __init__(self, root, split, crop=None, repeat=1):
        self.chips = read_split(root, split)
        self.items = [load_chip(root, chip) for chip in self.chips]
        self.crop, self.repeat = crop, repeat

    def __len__(self):
        return len(self.items) * self.repeat

    def __getitem__(self, index):
        db, mask, _ = self.items[index % len(self.items)]
        image = normalise(db)
        if self.crop:
            image, mask = augment(image, mask, self.crop)
        return torch.from_numpy(image.copy()), torch.from_numpy(mask.astype(np.int64))


def augment(image, mask, size):
    """Apply the same random crop, flip and 90-degree turn to image and mask."""
    def rand(n):
        return int(torch.randint(n, (1,)))

    top, left = rand(mask.shape[0] - size + 1), rand(mask.shape[1] - size + 1)
    image = image[:, top:top + size, left:left + size]
    mask = mask[top:top + size, left:left + size]
    if rand(2):
        image, mask = image[:, :, ::-1], mask[:, ::-1]
    turns = rand(4)
    return np.rot90(image, turns, (1, 2)), np.rot90(mask, turns)
