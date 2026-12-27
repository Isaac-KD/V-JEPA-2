"""Does the frozen encoder of V-JEPA 2 know how high the camera is? A linear reader (ridge regression) learns the tilt
of the camera, in degrees, from the vectors of the past. If it can, the tilt was there for the predictor to use.

We learn on 2,000 training scenes, and read 400 other ones and the scenes of near_misses.py. Few training scenes are
seen from low down, so the three kinds of height (below 38 degrees, 38 to 50, above) weigh the same.

python tilt.py find
    learns and reads (graphics card; it needs the encoded films of train_predictor.py ball_hits in data/cache, and the
    films near_misses_one_camera and near_misses_two_cameras) -> results/tilt.npz
python tilt.py read
    the table, a few seconds; writes results/tilt.json"""

import json
import pickle
import sys

import numpy as np
import torch

from scenes import HERE, SEEN, draw_hit
from tables import half_up

ANSWERS, KINDS = f"{HERE}/results/tilt.npz", (38, 50)
PENALTIES = 10.0 ** np.arange(-3, 3.1, 0.5)


def summary(z):
    """Vectors (slices, 256, width) -> (16 x width): mean over time, and over 4 x 4 zones of the image."""
    z = torch.as_tensor(z).float().mean(0)
    return z.reshape(4, 4, 4, 4, -1).mean((1, 3)).flatten().double()


def weights(tilt):
    """The three kinds of height weigh the same."""
    kind = np.digitize(tilt, KINDS)
    return torch.as_tensor(len(tilt) / (3 * np.bincount(kind, minlength=3)[kind]))


def fit(X, tilt, penalty):
    """Ridge regression, solved with one unknown per scene (there are more numbers per scene than scenes)."""
    y, w = torch.as_tensor(tilt), weights(tilt)
    share = (w / w.sum())[:, None]
    mean, centre = (share * X).sum(0), (share[:, 0] * y).sum()
    scale = ((share * (X - mean) ** 2).sum(0).sqrt() + 1e-6) * X.shape[1] ** 0.5
    A, root = (X - mean) / scale, w.sqrt()
    K = root[:, None] * (A @ A.T) * root
    solved = torch.linalg.solve(K + penalty * torch.eye(len(K), dtype=K.dtype), root * (y - centre))
    slope = A.T @ (root * solved)
    return lambda Z: ((Z - mean) / scale @ slope + centre).numpy()


def choose_penalty(X, tilt):
    """The penalty with the smallest error on training scenes that were left out, one fifth at a time."""
    fifth, w = np.random.default_rng(0).integers(0, 5, len(X)), weights(tilt).numpy()
    error = np.zeros((len(PENALTIES), len(X)))
    for k in range(5):
        out = fifth == k
        for row, penalty in zip(error, PENALTIES):
            row[out] = np.abs(fit(X[~out], tilt[~out], penalty)(X[out]) - tilt[out])
    return PENALTIES[(error * w).mean(1).argmin()]


def find():
    from render import unpack
    from train_predictor import CACHE
    from vjepa2 import Imaginer

    imaginer, X, tilt = Imaginer(), {}, {}

    def add(name, vectors, camera):
        X.setdefault(name, []).append(summary(vectors))
        tilt.setdefault(name, []).append(-camera.elevation)

    for seed in range(40000, 40024):
        for i in range(100):
            past = np.load(f"{CACHE}/{seed}_{i}.npz")["vectors"][0, : SEEN // 2]
            add("training" if seed < 40020 else "new scenes", past, draw_hit(seed, i, "training", True)["camera"])
    for kind, names in (("one_camera", ["one camera"]), ("two_cameras", ["low camera", "high camera"])):
        for scene in pickle.load(open(f"{HERE}/data/test/near_misses_{kind}.pkl", "rb")):
            for name, camera, images in zip(names, scene["cameras"], scene["images"]):
                add(name, imaginer.encode(unpack(images)[:1, :SEEN])[0].cpu(), camera)  # the first offset: head-on
    X, tilt = {k: torch.stack(v) for k, v in X.items()}, {k: np.array(v) for k, v in tilt.items()}
    learned, known = X.pop("training"), tilt.pop("training")
    reader = fit(learned, known, choose_penalty(learned, known))
    constant = (weights(known).numpy() * known).mean()
    answers = {f"read/{k}": reader(x) for k, x in X.items()} | {f"true/{k}": v for k, v in tilt.items()}
    np.savez(ANSWERS, constant=constant, **answers)


def read():
    data, table = np.load(ANSWERS), {}
    constant = float(data["constant"])
    print(f"Tilt of the camera, in degrees: median error of the reader, and of one constant answer ({constant:.1f})")

    def row(name, answer, true):
        errors = np.abs(answer - true), np.abs(constant - true)
        table[name] = dict(
            scenes=len(true),
            median_error=half_up(np.median(errors[0]), 2),
            one_in_ten_above=half_up(np.quantile(errors[0], 0.9), 2),
            constant_answer=half_up(np.median(errors[1]), 2),
        )
        print(f"    {name:32s}" + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in table[name].items()))

    for name in ("new scenes", "one camera", "low camera", "high camera"):
        row(name, data[f"read/{name}"], data[f"true/{name}"])
    kind = np.digitize(data["true/new scenes"], KINDS)
    for k, name in enumerate(("below 38 degrees", "38 to 50", "above 50")):
        row(f"new scenes, {name}", data["read/new scenes"][kind == k], data["true/new scenes"][kind == k])
    right = int((data["read/low camera"] < data["read/high camera"]).sum())
    table["pairs in the right order"] = [right, len(data["read/low camera"])]
    print(f"    the lower of the two cameras is found in {right} scenes of {len(data['read/low camera'])}")
    json.dump(table, open(f"{HERE}/results/tilt.json", "w"), indent=1)


if __name__ == "__main__":
    dict(find=find, read=read)[sys.argv[1]]()
