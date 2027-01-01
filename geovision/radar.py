"""Radar scaling shared by training and prediction. Needs only NumPy, so the demo runs without PyTorch."""
import numpy as np

IGNORE = 255  # mask value for pixels with no valid label

# Backscatter range kept for each band, in dB. Calm water is dark (low dB).
DB_MIN = np.array([-25.0, -32.0], dtype=np.float32)[:, None, None]  # VV, VH
DB_MAX = np.array([0.0, -5.0], dtype=np.float32)[:, None, None]


def normalise(db):
    """Clip VV/VH in dB to a fixed range and scale to [-1, 1].

    The range is fixed, not taken from each image. Per-image min-max scaling
    would make the same water look different from scene to scene.
    """
    db = np.nan_to_num(db.astype(np.float32), nan=-50.0, posinf=0.0, neginf=-50.0)
    return 2 * (np.clip(db, DB_MIN, DB_MAX) - DB_MIN) / (DB_MAX - DB_MIN) - 1
