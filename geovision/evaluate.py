"""Score the models and two simple baselines on unseen chips.

Usage: python -m geovision.evaluate --data data --runs runs --out results

- test:    chips held out from events the model also trained on
- bolivia: a flood event the model never saw, so the harder and fairer test
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import load_chip, read_split
from .metrics import Scores, otsu_threshold
from .model import MODELS, build_model
from .radar import normalise

THRESHOLDS = np.round(np.arange(0.2, 0.81, 0.05), 2)


def load_model(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = build_model(checkpoint["model"], pretrained=False)
    model.load_state_dict(checkpoint["state"])
    return model.to(device).eval()


@torch.no_grad()
def predict_chip(model, db):
    device = next(model.parameters()).device
    return torch.sigmoid(model(torch.from_numpy(normalise(db))[None].to(device)))[0, 0].cpu().numpy()


def iou_at(predictions, chips, threshold):
    scores = Scores()
    for probability, (_, mask, _) in zip(predictions, chips):
        scores.add(probability > threshold, mask)
    return scores.result()["iou"]


def report(predictions, chips, names):
    """Overall scores, per-event IoU, and recall split by kind of water."""
    total, events = Scores(), {}
    found = {"flood": [0, 0], "permanent": [0, 0]}
    for prediction, (_, mask, permanent), name in zip(predictions, chips, names):
        total.add(prediction, mask)
        events.setdefault(name.split("_")[0], Scores()).add(prediction, mask)
        for kind, where in (("flood", ~permanent), ("permanent", permanent)):
            water = (mask == 1) & where
            found[kind][0] += int((prediction & water).sum())
            found[kind][1] += int(water.sum())
    result = total.result()
    for kind, (hit, count) in found.items():
        result[f"{kind}_recall"] = round(hit / count, 4) if count else None
    result["per_event_iou"] = {k: v.result()["iou"] for k, v in sorted(events.items())}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data")
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    names = {s: read_split(args.data, s) for s in ("train", "valid", "test", "bolivia")}
    for split in ("valid", "test", "bolivia"):
        if set(names[split]) & set(names["train"]):
            raise SystemExit(f"Data leak: some {split} chips are also in train")
    chips = {s: [load_chip(args.data, c) for c in ids] for s, ids in names.items()}

    results = {"chips": {s: len(ids) for s, ids in names.items()}, "methods": {}}

    # Baseline 1: a fresh Otsu cut-off for every chip (no training data needed).
    def otsu(chip):
        vh = chip[0][1]
        return vh < otsu_threshold(vh[np.isfinite(vh)])

    # Baseline 2: one VH cut-off for all chips, chosen on the training set.
    def global_iou(cut):
        scores = Scores()
        for db, mask, _ in chips["train"]:
            scores.add(db[1] < cut, mask)
        return scores.result()["iou"]

    cut = float(max(np.arange(-30, -14, 0.5), key=global_iou))
    baselines = {
        "otsu_per_chip": (otsu, {}),
        "global_vh_threshold": (lambda chip: chip[0][1] < cut, {"threshold_db": cut}),
    }
    for name, (method, extra) in baselines.items():
        results["methods"][name] = {**extra, **{
            s: report([method(c) for c in chips[s]], chips[s], names[s]) for s in ("test", "bolivia")}}

    for name in MODELS:
        path = Path(args.runs) / name / "best.pt"
        if not path.exists():
            continue
        model = load_model(path, device)
        probability = {s: [predict_chip(model, c[0]) for c in chips[s]] for s in ("valid", "test", "bolivia")}
        # The cut-off is chosen on validation, so test scores stay honest.
        threshold = float(max(THRESHOLDS, key=lambda t: iou_at(probability["valid"], chips["valid"], t)))
        results["methods"][name] = {
            "threshold": threshold,
            "parameters_millions": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
            "valid_iou": iou_at(probability["valid"], chips["valid"], threshold),
            **{s: report([p > threshold for p in probability[s]], chips[s], names[s]) for s in ("test", "bolivia")}}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    lines = ["| Method | Test IoU | Test Dice | Test precision | Test recall | Bolivia IoU (unseen event) |",
             "|---|---|---|---|---|---|"]
    for name, r in results["methods"].items():
        t = r["test"]
        lines.append(f"| {name} | {t['iou']:.3f} | {t['dice']:.3f} | {t['precision']:.3f} | {t['recall']:.3f} | {r['bolivia']['iou']:.3f} |")
    (out / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
