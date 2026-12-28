"""The steering network and the image preprocessing shared by training and serving."""

import numpy as np
import torch
from PIL import Image
from torch import nn

SIZE = (200, 66)


def preprocess(image: Image.Image) -> np.ndarray:
    """Drops the sky and bonnet rows, then shrinks to the network input."""
    width, height = image.size
    road = image.crop((0, int(height * 0.38), width, int(height * 0.92)))
    return np.asarray(road.resize(SIZE, Image.BILINEAR), dtype=np.uint8)


class PilotNet(nn.Module):
    """The convolutional layout from NVIDIA's end-to-end driving paper (Bojarski et al., 2016)."""

    def __init__(self) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        channels = 3
        for out, kernel, stride in [(24, 5, 2), (36, 5, 2), (48, 5, 2), (64, 3, 1), (64, 3, 1)]:
            layers += [nn.Conv2d(channels, out, kernel, stride), nn.ELU()]
            channels = out
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(64 * 1 * 18, 100), nn.ELU(), nn.Dropout(0.2),
            nn.Linear(100, 50), nn.ELU(), nn.Linear(50, 10), nn.ELU(), nn.Linear(10, 1),
        )  # fmt: skip

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x)).squeeze(1)


def to_tensor(images: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(images.copy()).permute(0, 3, 1, 2).float() / 127.5 - 1
