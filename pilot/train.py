"""Behavioural cloning: learn the recorded driver's steering from the front camera.

    python -m pilot.train --data data --epochs 40

Weights are saved at several epochs so the dashboard can compare an untrained network with later
ones on runs that were never used for training.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from pilot.model import PilotNet, to_tensor

CHECKPOINTS = (0, 1, 3, 10)
MOVING_KMH = 3.0
TURN = 0.05


def load(data: Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    images, steer = [], []
    for path in sorted(data.glob(f"{split}-*.npz")):
        run = np.load(path)
        moving = run["speed"] > MOVING_KMH  # parked frames teach nothing about steering
        images.append(run["images"][moving])
        steer.append(run["steer"][moving])
    if not images:
        raise SystemExit(f"no {split} runs in {data}; run python -m pilot.data first")
    return np.concatenate(images), np.concatenate(steer)


def augment(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    flip = torch.rand(len(y)) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    y = torch.where(flip, -y, y)
    gain = torch.empty(len(y), 1, 1, 1).uniform_(0.5, 1.4)
    return ((x + 1) * gain - 1).clamp(-1, 1), y


def evaluate(model: nn.Module, x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        predicted = torch.cat([model(to_tensor(x[i : i + 256])) for i in range(0, len(x), 256)])
    error = np.abs(predicted.numpy() - y)
    turns = np.abs(y) > TURN
    return {"mae": float(error.mean()), "turn_mae": float(error[turns].mean())}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("models"))
    parser.add_argument("--epochs", type=int, default=max(CHECKPOINTS))
    args = parser.parse_args()
    torch.manual_seed(7)
    args.out.mkdir(exist_ok=True)
    x, y = load(args.data, "train")
    vx, vy = load(args.data, "validation")
    weights = np.where(np.abs(y) > TURN, 3.0, 1.0)  # turns are rare, so sample them more often
    model = PilotNet()
    optimiser = torch.optim.Adam(model.parameters(), lr=8e-4, weight_decay=1e-5)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, args.epochs)
    history = []
    for epoch in range(args.epochs + 1):
        if epoch:
            model.train()
            order = torch.multinomial(torch.from_numpy(weights), len(y), replacement=True).numpy()
            for start in range(0, len(order), 64):
                batch = order[start : start + 64]
                bx, by = augment(to_tensor(x[batch]), torch.from_numpy(y[batch]))
                optimiser.zero_grad()
                nn.functional.smooth_l1_loss(model(bx), by, beta=0.05).backward()
                optimiser.step()
            schedule.step()
        row = {"epoch": epoch, "train": evaluate(model, x[::4], y[::4]), "held_out": evaluate(model, vx, vy)}
        history.append(row)
        print(epoch, round(row["train"]["mae"], 4), round(row["held_out"]["mae"], 4), flush=True)
        if epoch in CHECKPOINTS:
            torch.save(model.state_dict(), args.out / f"epoch{epoch:02d}.pt")
    turns = np.abs(vy) > TURN
    report = {
        "train_frames": len(y),
        "held_out_frames": len(vy),
        "straight_baseline": {"mae": float(np.abs(vy).mean()), "turn_mae": float(np.abs(vy[turns]).mean())},
        "history": history,
    }
    (args.out / "metrics.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "history"}))


if __name__ == "__main__":
    main()
