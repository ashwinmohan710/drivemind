"""Serves the demo clips and runs the steering checkpoints on them, optionally degraded."""

import io
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Annotated

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image

from pilot.model import PilotNet, preprocess, to_tensor

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo"
MODELS = ROOT / "models"
STATIC = Path(os.environ.get("STATIC_DIR", ROOT / "dashboard" / "dist"))
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))

app = FastAPI(title="DriveMind")
CLIPS = {p.parent.name: json.loads(p.read_text()) for p in sorted(DEMO.glob("*/clip.json"))}
EPOCHS = sorted(int(p.stem.removeprefix("epoch")) for p in MODELS.glob("epoch*.pt"))

# one annotated type, not one shared Query() object, which would bind every parameter to one name
Level = Annotated[float, Query(ge=0.0, le=1.0)]


@lru_cache(maxsize=8)
def model(epoch: int) -> PilotNet:
    if epoch not in EPOCHS:
        raise HTTPException(404, "unknown checkpoint")
    net = PilotNet()
    net.load_state_dict(torch.load(MODELS / f"epoch{epoch:02d}.pt", weights_only=True))
    return net.eval()


def check(clip: str, index: int = 0) -> None:
    if clip not in CLIPS or not 0 <= index < len(CLIPS[clip]["frames"]):
        raise HTTPException(404, "unknown frame")


def degrade(image: Image.Image, dark: float, fog: float, noise: float, seed: int) -> Image.Image:
    """Night, fog and sensor noise applied to the camera frame before the network sees it."""
    pixels = np.asarray(image, dtype=np.float32) * (1 - 0.85 * dark)
    if fog:
        height = pixels.shape[0]
        depth = np.clip(1.3 - np.linspace(0, 1, height), 0, 1)[:, None, None]  # thicker far away
        mix = fog * depth
        pixels = pixels * (1 - mix) + 205 * mix
    if noise:
        pixels += np.random.default_rng(seed).normal(0, 90 * noise, pixels.shape)
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))


def load(clip: str, index: int) -> Image.Image:
    return Image.open(DEMO / clip / f"{index:03d}.jpg").convert("RGB")


def predict(epoch: int, images: list[Image.Image]) -> list[float]:
    batch = to_tensor(np.stack([preprocess(i) for i in images]))
    with torch.no_grad():
        return [round(float(v), 4) for v in model(epoch)(batch)]


@app.get("/api/meta")
def meta() -> dict:
    return {
        "epochs": EPOCHS,
        "metrics": json.loads((MODELS / "metrics.json").read_text()),
        "clips": [{"id": k, "night": v["night"], "frames": len(v["frames"])} for k, v in CLIPS.items()],
    }


@app.get("/api/clips/{clip}")
def clip_detail(clip: str) -> dict:
    check(clip)
    return CLIPS[clip]


@app.get("/api/clips/{clip}/predictions")
def predictions(
    clip: str, epoch: int, dark: Level = 0.0, fog: Level = 0.0, noise: Level = 0.0
) -> list[float]:
    check(clip)
    return list(run_clip(clip, epoch, dark, fog, noise))


@lru_cache(maxsize=64)
def run_clip(clip: str, epoch: int, dark: float, fog: float, noise: float) -> tuple[float, ...]:
    frames = range(len(CLIPS[clip]["frames"]))
    return tuple(predict(epoch, [degrade(load(clip, i), dark, fog, noise, i) for i in frames]))


@app.get("/api/clips/{clip}/frames/{index}")
def frame(clip: str, index: int, dark: Level = 0.0, fog: Level = 0.0, noise: Level = 0.0) -> Response:
    check(clip, index)
    buffer = io.BytesIO()
    degrade(load(clip, index), dark, fog, noise, index).save(buffer, "JPEG", quality=80)
    return Response(buffer.getvalue(), media_type="image/jpeg", headers={"Cache-Control": "max-age=600"})


if STATIC.is_dir():
    app.mount("/", StaticFiles(directory=STATIC, html=True), name="dashboard")
