"""Packs held-out runs into demo clips: frames, recorded controls, lane lines and detections.

python -m pilot.export --data data
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from pilot.perception import Detector, lanes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("demo"))
    args = parser.parse_args()
    detect = Detector()
    for path in sorted(args.data.glob("validation-*.npz"))[:2]:
        run = np.load(path)
        folder = args.out / path.stem
        folder.mkdir(parents=True, exist_ok=True)
        frames = []
        for index, frame in enumerate(run["full"]):
            Image.fromarray(frame).save(folder / f"{index:03d}.jpg", quality=72)
            frames.append(
                {
                    "steer": round(float(run["steer"][index]), 4),
                    "speed": round(float(run["speed"][index]), 1),
                    "boxes": detect(frame),
                    "lanes": lanes(frame),
                }
            )
        night = float(run["sun"][0]) < 0
        (folder / "clip.json").write_text(json.dumps({"night": night, "frames": frames}))
        print(path.stem, len(frames), sum(len(f["boxes"]) for f in frames))


if __name__ == "__main__":
    main()
