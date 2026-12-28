"""Lane lines with classic OpenCV, and road users with a detector pretrained on COCO."""

import cv2
import numpy as np

CLASSES = {1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 6: "bus", 8: "truck",
           10: "traffic light", 13: "stop sign"}  # fmt: skip


def lanes(frame: np.ndarray) -> list[list[int]]:
    """Line segments of painted markings in the lower road area, as [x1, y1, x2, y2]."""
    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    hls = cv2.cvtColor(frame, cv2.COLOR_RGB2HLS)
    yellow = cv2.inRange(hls, (15, 40, 90), (35, 220, 255))
    threshold = int(max(70, np.percentile(gray[int(height * 0.6) :], 93)))
    paint = cv2.bitwise_or(cv2.inRange(gray, threshold, 255), yellow)
    edges = cv2.bitwise_and(cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 40, 120), cv2.dilate(paint, None))
    road = np.zeros_like(edges)
    corners = [(0, height), (width * 0.38, height * 0.57), (width * 0.62, height * 0.57), (width, height)]
    cv2.fillPoly(road, [np.array(corners, dtype=np.int32)], 255)
    found = cv2.HoughLinesP(edges & road, 1, np.pi / 180, 28, minLineLength=28, maxLineGap=14)
    if found is None:
        return []
    segments = found.reshape(-1, 4)
    slanted = [s for s in segments if abs(s[3] - s[1]) > 0.3 * abs(s[2] - s[0])]
    slanted.sort(key=lambda s: -np.hypot(s[2] - s[0], s[3] - s[1]))
    return [[int(v) for v in s] for s in slanted[:14]]


class Detector:
    def __init__(self) -> None:
        from torchvision.models.detection import (  # only needed when building the demo clips
            SSDLite320_MobileNet_V3_Large_Weights,
            ssdlite320_mobilenet_v3_large,
        )

        weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
        self.model = ssdlite320_mobilenet_v3_large(weights=weights).eval()

    def __call__(self, frame: np.ndarray, minimum: float = 0.35) -> list[dict]:
        import torch

        tensor = torch.from_numpy(frame.copy()).permute(2, 0, 1).float() / 255
        with torch.no_grad():
            out = self.model([tensor])[0]
        return [
            {"label": CLASSES[int(label)], "score": round(float(score), 2), "box": [int(v) for v in box]}
            for box, label, score in zip(out["boxes"], out["labels"], out["scores"], strict=True)
            if score >= minimum and int(label) in CLASSES
        ]
