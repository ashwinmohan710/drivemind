import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from pilot.model import PilotNet, preprocess, to_tensor
from pilot.perception import lanes
from pilot.server import CLIPS, EPOCHS, app, degrade

client = TestClient(app)


def test_network_shape():
    image = preprocess(Image.new("RGB", (800, 600)))
    assert image.shape == (66, 200, 3)
    assert PilotNet()(to_tensor(np.stack([image, image]))).shape == (2,)


def test_degrade_darkens_and_hazes():
    image = Image.new("RGB", (64, 48), (120, 120, 120))
    assert np.asarray(degrade(image, 1, 0, 0, 0)).mean() < 30
    assert np.asarray(degrade(image, 0, 1, 0, 0)).mean() > 150


def test_finds_a_painted_line():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    for offset in range(8):
        for y in range(300, 480):
            frame[y, 200 + (480 - y) // 2 + offset] = 255
    assert lanes(frame)


def test_trained_checkpoint_beats_untrained_on_held_out_turns():
    history = client.get("/api/meta").json()["metrics"]["history"]
    assert history[3]["held_out"]["turn_mae"] < history[0]["held_out"]["turn_mae"] / 2


def test_api_serves_frames_and_predictions():
    clip = next(iter(CLIPS))
    out = client.get(f"/api/clips/{clip}/predictions", params={"epoch": EPOCHS[-1]}).json()
    assert len(out) == len(CLIPS[clip]["frames"])
    assert (
        client.get(f"/api/clips/{clip}/frames/0", params={"fog": 0.5}).headers["content-type"] == "image/jpeg"
    )
    assert client.get(f"/api/clips/{clip}/frames/9999").status_code == 404
    assert client.get(f"/api/clips/{clip}/predictions", params={"epoch": 999}).status_code == 404
    assert client.get("/api/clips/nope").status_code == 404
    assert client.get(f"/api/clips/{clip}/frames/0", params={"dark": 5}).status_code == 422


def test_each_condition_slider_reaches_the_model():
    clip = next(iter(CLIPS))
    url = f"/api/clips/{clip}/predictions?epoch={EPOCHS[-1]}"
    results = [client.get(url + extra).json() for extra in ("", "&dark=1", "&fog=1", "&noise=1")]
    assert all(results[0] != other for other in results[1:])
