"""Train one model.

Usage: python -m geovision.train --model unet --data data --out runs
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import FloodDataset
from .metrics import Scores
from .model import MODELS, build_model, flood_loss


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    scores = Scores()
    for image, mask in loader:
        scores.add((model(image.to(device))[:, 0] > 0).cpu().numpy(), mask.numpy())
    return scores.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="runs")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--crop", type=int, default=256)
    parser.add_argument("--repeat", type=int, default=4, help="random crops per chip in one epoch")
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda"

    train_set = FloodDataset(args.data, "train", crop=args.crop, repeat=args.repeat)
    train_loader = DataLoader(train_set, args.batch_size, shuffle=True, drop_last=True, num_workers=2)
    valid_loader = DataLoader(FloodDataset(args.data, "valid"), 4)

    model = build_model(args.model, pretrained=not args.no_pretrained).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, args.lr, total_steps=args.epochs * len(train_loader))
    scaler = torch.amp.GradScaler(device, enabled=amp)

    out = Path(args.out) / args.model
    out.mkdir(parents=True, exist_ok=True)
    history, best = [], -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        start, total = time.time(), 0.0
        for image, mask in train_loader:
            image, mask = image.to(device), mask.to(device)
            optimiser.zero_grad()
            with torch.autocast(device, enabled=amp):
                logits = model(image)
            loss = flood_loss(logits.float(), mask)
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            schedule.step()
            total += loss.item()
        row = {"epoch": epoch, "loss": round(total / len(train_loader), 4), **validate(model, valid_loader, device)}
        history.append(row)
        if row["iou"] > best:  # keep the epoch that is best on validation, never on test
            best = row["iou"]
            torch.save({"model": args.model, "state": model.state_dict(), "epoch": epoch, "args": vars(args)}, out / "best.pt")
        print(f"{args.model} {epoch:3d}/{args.epochs} loss {row['loss']:.4f} valid IoU {row['iou']:.4f} ({time.time() - start:.0f}s)", flush=True)
    (out / "history.json").write_text(json.dumps(history, indent=1))
    print(f"Best valid IoU: {best:.4f}")


if __name__ == "__main__":
    main()
