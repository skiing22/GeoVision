"""Pixel metrics for the water class, ignoring unlabelled pixels."""
import numpy as np

from .radar import IGNORE


class Scores:
    """Adds up TP/FP/FN over many chips, then computes the metrics once.

    Averaging IoU per chip would be unstable: many chips have almost no water.
    """

    def __init__(self):
        self.tp = self.fp = self.fn = 0

    def add(self, prediction, mask):
        valid = mask != IGNORE
        prediction, target = prediction.astype(bool)[valid], mask[valid] == 1
        self.tp += int((prediction & target).sum())
        self.fp += int((prediction & ~target).sum())
        self.fn += int((~prediction & target).sum())
        return self

    def result(self):
        def ratio(a, b):
            return round(a / b, 4) if b else float("nan")

        tp, fp, fn = self.tp, self.fp, self.fn
        return {
            "iou": ratio(tp, tp + fp + fn),
            "dice": ratio(2 * tp, 2 * tp + fp + fn),
            "precision": ratio(tp, tp + fp),
            "recall": ratio(tp, tp + fn),
        }


def otsu_threshold(values, bins=256):
    """The cut-off that best separates values into a dark and a bright group."""
    counts, edges = np.histogram(values, bins=bins)
    centres = (edges[:-1] + edges[1:]) / 2
    weight_low = np.cumsum(counts)
    weight_high = weight_low[-1] - weight_low
    sum_low = np.cumsum(counts * centres)
    with np.errstate(divide="ignore", invalid="ignore"):
        gap = sum_low / weight_low - (sum_low[-1] - sum_low) / weight_high
        between = np.nan_to_num(weight_low * weight_high * gap ** 2)
    return float(edges[np.argmax(between) + 1])
