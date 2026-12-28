"""Fetches front-camera frames and driver controls from recorded CARLA runs.

Source: huggingface.co/datasets/immanuelpeter/carla-autopilot-images (MIT). Each parquet shard is
one driving run of about 500 MB (four cameras). A shard is downloaded to a temporary file, the front
camera and telemetry are kept, and the shard is deleted.

    python -m pilot.data --train 40 --validation 4
"""

import argparse
import io
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from pilot.model import preprocess

REPO = "immanuelpeter/carla-autopilot-images"
COLUMNS = ["image_front", "steer", "speed_kmh", "weather_sun_altitude"]


def shards(split: str) -> list[str]:
    url = f"https://huggingface.co/api/datasets/{REPO}/tree/main/data"
    names = [item["path"] for item in httpx.get(url, timeout=30).json()]
    return sorted(n for n in names if n.startswith(f"data/{split}-"))


def fetch(path: str, out: Path, keep_full: bool = False) -> None:
    target = out / (Path(path).stem.split("-of-")[0] + ".npz")
    if target.exists():
        return
    url = f"https://huggingface.co/datasets/{REPO}/resolve/main/{path}"
    with tempfile.NamedTemporaryFile(dir=out, suffix=".parquet") as handle:
        with httpx.stream("GET", url, follow_redirects=True, timeout=60) as response:
            response.raise_for_status()
            for chunk in response.iter_bytes(1 << 20):
                handle.write(chunk)
        handle.flush()
        table = pq.ParquetFile(handle.name).read(columns=COLUMNS)
    images, full, kept = [], [], []
    for index, cell in enumerate(table["image_front"]):  # decode one frame at a time to keep memory flat
        try:
            frame = Image.open(io.BytesIO(cell["bytes"].as_py())).convert("RGB")
        except (OSError, TypeError):
            continue  # a few frames in the source are empty or truncated
        kept.append(index)
        images.append(preprocess(frame))
        if keep_full:
            full.append(np.asarray(frame.resize((640, 480))))
    if not kept:
        print("skipped", path, "(no readable frames)", flush=True)
        return
    arrays = {
        "images": np.stack(images),
        "steer": np.array(table["steer"], dtype=np.float32)[kept],
        "speed": np.array(table["speed_kmh"], dtype=np.float32)[kept],
        "sun": np.array(table["weather_sun_altitude"], dtype=np.float32)[kept],
    }
    if keep_full:
        arrays["full"] = np.stack(full)
    np.savez(target, **arrays)
    print(target.name, len(images), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, default=40)
    parser.add_argument("--validation", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("data"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    train, val = shards("train"), shards("validation")
    picked = [train[i] for i in np.linspace(0, len(train) - 1, args.train).astype(int)]
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda p: fetch(p, args.out), picked))
    step = max(1, len(val) // args.validation)
    for path in val[::step][: args.validation]:
        fetch(path, args.out, keep_full=True)


if __name__ == "__main__":
    main()
