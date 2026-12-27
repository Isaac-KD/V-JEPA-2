"""A program that is given the rule of the hit, without any network: are the 8 images seen enough?

It finds both balls by their colour, continues their motion with the same braking, and when they touch, they swap their
speeds along the line of their centres.
From the images: it works in the image and does not know the camera.
From the encoder: the places are read in the vectors of the frozen encoder, redrawn by our decoder, and the program also
knows the camera. With the exact places it is always right, so what it misses was lost when we read the places in the
vectors.

python rule.py read
    the table, from the saved places; one minute; writes results/rule.json
python rule.py find
    finds the balls again in the films of data/test; writes results/rule_places.npz
python rule.py find encoder
    the same, and also in the vectors of the encoder (graphics card)"""

import json
import pickle
import sys

import numpy as np

from scenes import FUTURE, HERE, SEEN, SITUATIONS, SIZE, draw_hit
from tables import cell, interval

PLACES = f"{HERE}/results/rule_places.npz"
TESTS = ("head_on", "angle_9_27", "angle_30_40", "camera_above")
SMOOTHINGS = (0.0, 10.0, 100.0, 1000.0, 1e4, 1e6)


def fit(t, y, smoothing):
    """Place, speed and acceleration at the last image, by least squares. The smoothing keeps the acceleration near zero
    when the places are blurred."""
    A = np.stack([np.ones(len(t)), t, t**2 / 2], 1)
    return np.linalg.solve(A.T @ A + np.diag([0, 0, smoothing]), A.T @ y)


def imagine(seen, radius, smoothing=0.0, steps=20):
    """seen: (8 images, 2 balls, 2) -> the next 8 images. Both balls have the same braking."""
    x, v, braking, touched, future = np.median(seen, 0), np.zeros((2, 2)), 0.0, False, []
    for b in (0, 1):
        if np.linalg.norm(seen[-1, b] - seen[0, b]) > 0.7 * radius:
            x[b], v[b], a = fit(np.arange(1 - SEEN, 1), seen[:, b], smoothing)
            braking = max(braking, -a @ v[b] / max(np.linalg.norm(v[b]), 1e-6))
    for k in range(FUTURE * steps):
        speed = np.linalg.norm(v, axis=-1, keepdims=True)
        v = v * np.maximum(speed - braking / steps, 0) / np.maximum(speed, 1e-9)
        x = x + v / steps
        gap = x[1] - x[0]
        distance = np.linalg.norm(gap)
        if not touched and distance < 2 * radius:
            line = gap / distance
            along = v @ line
            v, touched = v + np.outer([along[1] - along[0], along[0] - along[1]], line), True
        if k % steps == steps - 1:
            future.append(x)
    return np.array(future)


def right(scene, situation, film, seen, know_camera=False, smoothing=0.0):
    """Are both balls inside the true ones from 0.6 to 1 second?"""
    if know_camera:
        cam, r = scene["camera"], scene["r"]
        q = imagine(cam.on_table(seen, r), r, smoothing)
        q = cam.pixels(np.concatenate([q, np.full((FUTURE, 2, 1), r)], -1))[0]
    else:
        q = imagine(seen, scene["radius_px"])
    error = np.linalg.norm(q - scene["pixels"][situation][film][SEEN:], axis=-1) / scene["radius_px"]
    return (error[FUTURE // 2 :] < 1).all()


def read():
    saved, result = np.load(PLACES), {}
    training = [draw_hit(40000 + k // 100, k % 100, "training", training=True) for k in range(400)]
    score = lambda scenes, places, smoothing: np.array(
        [[right(s, c, 0, p[k], True, smoothing) for k, c in enumerate(SITUATIONS)] for s, p in zip(scenes, places)]
    )
    # its only setting, chosen on training scenes
    smoothing = max(SMOOTHINGS, key=lambda x: score(training, saved["encoder/training"], x).mean())
    print("Both balls in place, % of films; 88 [83; 92] is the value and its 95 % interval")
    for test in TESTS:
        scenes, rows = [draw_hit(0, i, test) for i in range(len(saved[f"images/{test}"]))], {}
        rows["from the images"] = np.array(
            [
                [[right(s, c, f, p[k, f]) for f in (0, 1)] for k, c in enumerate(SITUATIONS)]
                for s, p in zip(scenes, saved[f"images/{test}"])
            ]
        )
        if f"encoder/{test}" in saved:
            exact = [np.array([s["pixels"][c][0][:SEEN] for c in SITUATIONS]) for s in scenes]
            rows["from the encoder"], rows["exact places"] = (
                score(scenes, saved[f"encoder/{test}"], smoothing),
                score(scenes, exact, 0.0),
            )
        result[test] = {name: {c: interval(x[:, k]) for k, c in enumerate(SITUATIONS)} for name, x in rows.items()}
        for name, row in result[test].items():
            print(
                f"{test:14s}{name:18s}" + "".join(f"{c}: {cell(v)}   " for c, v in row.items()),
                flush=True,
            )
    json.dump(result, open(f"{HERE}/results/rule.json", "w"), indent=1)


def find(with_encoder=False):
    import torch

    from decoder import Decoder
    from read_networks import find_centre
    from render import unpack
    from vjepa2 import Imaginer

    def centres(images, radius):
        """(films, 8, H, W, 3) -> (films, 8, 2 balls, 2)"""
        x = torch.as_tensor(images).flatten(0, 1).float() / 255
        found = torch.stack([find_centre(x, colour, radius) for colour in ("red", "yellow")], 1)
        return found.reshape(len(images), SEEN, 2, 2).numpy()

    if with_encoder:
        imaginer = Imaginer()
        decoder = Decoder(imaginer.device)
    places = {}
    for name in (*TESTS, *(["training"] if with_encoder else [])):
        files = [f"training/{seed}" for seed in range(40000, 40024)] if name == "training" else [f"test/{name}"]
        for scene in (s for f in files for s in pickle.load(open(f"{HERE}/data/{f}.pkl", "rb"))):
            x = unpack(scene["images"]).reshape(4, SEEN + FUTURE, SIZE, SIZE, 3)[:, :SEEN]
            if name != "training":
                places.setdefault(f"images/{name}", []).append(centres(x, scene["radius_px"]).reshape(2, 2, SEEN, 2, 2))
            if with_encoder and name != "camera_above":  # the red ball rolls, with and without a hit
                places.setdefault(f"encoder/{name}", []).append(
                    centres(decoder.draw(imaginer.encode(x[[0, 2]])).cpu(), scene["radius_px"])
                )
        print(name, "done", flush=True)
    kept = {} if with_encoder else {k: v for k, v in np.load(PLACES).items() if k.startswith("encoder")}
    np.savez_compressed(PLACES, **kept, **{k: np.array(v, np.float32) for k, v in places.items()})


if __name__ == "__main__":
    find("encoder" in sys.argv) if sys.argv[1] == "find" else read()
