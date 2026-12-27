"""Where are the balls in what each network imagines? The network sees the 8 images of the past and imagines the 8
images of the future; our decoder redraws them; we look for the red ball and the yellow ball.
The true future, encoded and redrawn in the same way, tells how good the reading itself is.

python read_networks.py TEST[,TEST] NETWORK[,NETWORK]
    TEST: a file of data/test. NETWORK: a file of weights, or "published".
    Writes results/readings/TEST.npz, and keeps the networks that are already there.
    With a graphics card; on a laptop, about 40 seconds per scene for four networks.
python read_networks.py TEST NETWORK whole
    the same with the target of Meta and its own decoder: results/readings/TEST_whole.npz

In the file: balls/NETWORK (scene, hit or miss, red or yellow rolls, 8 images, red and yellow ball, (x, y, strength))
and spots/NETWORK (scene, red or yellow rolls, last 2 images, colour, 4 spots, (x, y, strength)).
The files we give hold only what the tables use."""

import os
import pickle
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from decoder import Decoder
from render import unpack
from scenes import FUTURE, HERE, SEEN, SIZE
from vjepa2 import Imaginer

FOLDER = f"{HERE}/results/readings"
# spots kept per colour in the last two images: a network that repaints what it hits shows two balls of the same colour
SPOTS = 4


def colour_map(x, colour):
    """How red, yellow or blue each pixel is. x: images (..., 3) from 0 to 1."""
    r, g, b = x.unbind(-1)
    maps = dict(
        red=r - torch.maximum(g, b), yellow=torch.minimum(r, g) - b - (r - g).abs(), blue=b - torch.maximum(r, g)
    )
    return maps[colour].clamp(min=0)


def find_spots(x, colour, radius, n):
    """The n strongest spots of this colour, each at least a ball away from the ones before. radius: of the disc we
    slide on the image, 0.8 times the radius of the ball.
    x: (N, H, W, 3) from 0 to 1 -> (N, n, 3): x, y, strength (mean colour in the disc)."""
    k = max(int(round(radius)), 3)
    v = torch.arange(-k, k + 1, device=x.device, dtype=torch.float32)
    disc = ((v[None] ** 2 + v[:, None] ** 2) <= radius * radius).float()
    m = F.conv2d(colour_map(x, colour)[:, None], (disc / disc.sum())[None, None], padding=k)[:, 0]
    c, spots = torch.arange(SIZE, device=x.device, dtype=torch.float32), []
    for _ in range(n):
        strength, i = m.flatten(1).max(1)
        a, b = (i % SIZE).float(), (i // SIZE).float()
        spots.append(torch.stack([a + 0.5, b + 0.5, strength], -1))
        # 2.5 discs: one diameter of the ball
        far = (c[None, None] - a[:, None, None]) ** 2 + (c[None, :, None] - b[:, None, None]) ** 2 > (2.5 * radius) ** 2
        m = m * far
    return torch.stack(spots, 1)


def find_centre(x, colour, radius):
    """Finer than a pixel: the strongest disc, then the centre of the colour around it. radius: of the ball.
    x: (N, H, W, 3) from 0 to 1 -> (N, 2)."""
    p, colours = find_spots(x, colour, 0.8 * radius, 1)[:, 0, :2], colour_map(x, colour)
    grid = torch.arange(SIZE, device=x.device) + 0.5
    for _ in range(3):
        near = (grid[None, None] - p[:, 0, None, None]) ** 2 + (grid[None, :, None] - p[:, 1, None, None]) ** 2
        m = colours * (near < (1.35 * radius) ** 2)
        centre = torch.stack([(m * grid[None, None]).sum((1, 2)), (m * grid[None, :, None]).sum((1, 2))], -1)
        p = centre / m.sum((1, 2)).clamp(min=1e-6)[:, None]
    return p


def read(images, scene):
    """images: (4 films, 8, H, W, 3). Gives the strongest spot of each ball in every image, and the 4 strongest spots in
    the last two images of the films with a hit."""
    colours, radius = ("red", "blue" if scene["test"] == "blue_ball" else "yellow"), 0.8 * scene["radius_px"]
    x = images.float() / 255
    balls = torch.stack([find_spots(x.flatten(0, 1), c, radius, 1)[:, 0] for c in colours], 1).reshape(
        2, 2, FUTURE, 2, 3
    )
    spots = torch.stack([find_spots(x[:2, -2:].flatten(0, 1), c, radius, SPOTS) for c in colours], 1).reshape(
        2, 2, 2, SPOTS, 3
    )
    return balls.cpu().numpy(), spots.cpu().numpy()


def geometry(scene):
    """What the tables need to know about a scene: true places in the image, and the obstacle on the table."""
    cam, r, u = scene["camera"], scene["r"], np.asarray(scene["u"])
    if "obstacle" in scene or "block" in scene:
        o = (scene.get("obstacle") or scene["block"])["hit"]
        middle, half_depth = [o["place"][:2]] * 2, o["half"][0]
    else:  # another ball, or a small cube
        middle, half_depth = [scene["motion"]["hit"][f, SEEN - 1, 1 - f, :2] for f in (0, 1)], r
    true = np.stack([scene["pixels"][k] for k in ("hit", "miss")])
    return dict(i=scene["i"], true=true, radius_px=scene["radius_px"], r=r, u=u, side=scene["side"], speed=scene["v"], middle=middle, half_depth=half_depth,
                camera=[*cam.target, cam.azimuth, cam.elevation, cam.distance, cam.fov])  # fmt: skip


def read_test(test, networks, imaginer, decoder, whole):
    scenes, start = pickle.load(open(f"{HERE}/data/test/{test}.pkl", "rb")), time.time()
    found = {n: ([], []) for n in ("truth", *networks)}
    for k, scene in enumerate(scenes):
        x = unpack(scene["images"]).reshape(4, SEEN + FUTURE, SIZE, SIZE, 3)
        past = imaginer.encode(x[:, :SEEN])
        for name in found:
            if name == "truth":
                vectors = imaginer.encode_future(x, whole)
            else:
                imaginer.use(None if name == "published" else f"{HERE}/weights/{name}.pt")
                vectors = imaginer.imagine(past)
            for kept, new in zip(found[name], read(decoder.draw(vectors), scene)):
                kept.append(new)
        if k in (0, 9) or k % 50 == 49:
            print(f"{test} {k + 1}/{len(scenes)}: {(time.time() - start) / (k + 1):.1f} s per scene", flush=True)
    facts = [geometry(s) for s in scenes]
    new = {k: np.array([f[k] for f in facts]) for k in facts[0]}
    for name, (balls, spots) in found.items():
        new[f"balls/{name}"], new[f"spots/{name}"] = np.array(balls), np.array(spots)
    file = f"{FOLDER}/{test}{'_whole' if whole else ''}.npz"
    before = dict(np.load(file)) if os.path.exists(file) else {}
    if before and not np.array_equal(before["i"], new["i"]):
        sys.exit(f"{file} was read on other scenes: move it away first")
    os.makedirs(FOLDER, exist_ok=True)
    np.savez_compressed(file, **before | new)


if __name__ == "__main__":
    imaginer = Imaginer()
    whole = "whole" in sys.argv[3:]
    decoder = Decoder(imaginer.device, "decoder_whole" if whole else "decoder")
    for test in sys.argv[1].split(","):
        read_test(test, sys.argv[2].split(","), imaginer, decoder, whole)
