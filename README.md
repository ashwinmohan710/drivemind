# DriveMind

A small neural network that learns to steer from a single front camera, by copying a recorded
driver in the CARLA simulator. The dashboard plays drives the network never trained on and shows its
steering next to the driver's, with lane lines and detected road users on the video.

![Model and recorded driver on an unseen drive](docs/cockpit.png)

- Switch between the network untrained and after 1, 3 and 10 passes over the data
- Add night, fog or sensor noise and the model re-runs on the altered frames
- Click the steering chart to jump to any moment

## Results

Trained on 2,931 moving frames from 30 recorded runs, scored on 445 frames from 3 other runs.
Errors are mean absolute steering error on a -1 to 1 scale, at the 3 pass checkpoint.

| | All frames | Turns only |
| --- | --- | --- |
| Always drive straight | 0.027 | 0.093 |
| DriveMind | 0.024 | 0.048 |

The gain is mostly in turns, since most frames are straight road.

Limits worth knowing: this is open-loop evaluation, the model never drives the car itself. The same
3 held-out runs are used to compare checkpoints, so there is no separate final test set. At
junctions the recorded driver follows a planned route the camera cannot reveal.

## Stack

Python, PyTorch, OpenCV, FastAPI, React, TypeScript. Road users come from torchvision's SSDLite
detector pretrained on COCO; only the steering network is trained here.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
(cd dashboard && npm ci && npm run build)
uvicorn pilot.server:app --port 8094
```

Open http://localhost:8094. Trained weights and two demo drives are included.

## Retrain

```bash
pip install -r requirements-dev.txt
python -m pilot.data --train 30 --validation 3   # about 17 GB of downloads, under 1 GB kept
python -m pilot.train --data data --epochs 10    # a few minutes on a laptop CPU
python -m pilot.export --data data
```

## Data

[CARLA autopilot images](https://huggingface.co/datasets/immanuelpeter/carla-autopilot-images) by
Immanuel Peter, MIT licensed. The network layout follows Bojarski et al.,
[End to End Learning for Self-Driving Cars](https://arxiv.org/abs/1604.07316).
