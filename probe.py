"""A second way to read what the network imagines, without the decoder: a small reader learns where the balls are,
directly from the vectors that this network imagines.
It is fair to the published predictor, because our decoder only learned on vectors of true films. It looks at one patch
at a time and says "the rolling ball is here", "the waiting ball is here".
The table is about the films where nothing touches: they show if a network can follow the ball at all, before we ask it
about hits.

python probe.py train published
    learns three readers: on the imagined second, on the true one, on the past of the patch (graphics card)
python probe.py train ball_hits
    learns one reader, on what this network imagines
python probe.py read
    table, a few seconds, from results/probe.npz

Films: python make_films.py training SEED 100, SEED = 10000 to 10002 (head-on hits) and 30000 to 30002 (hits on the
side), and python make_films.py test head_on 200."""

import json
import os
import pickle
import sys

import numpy as np
import torch
import torch.nn as nn

from scenes import FUTURE, HERE, SEEN
from tables import by_role, cell, interval, load
from train_predictor import films
from vjepa2 import Imaginer, normalise

PLACES, SLICES, STEPS = f"{HERE}/results/probe.npz", FUTURE // 2, 4000
CENTRES = np.stack(np.meshgrid(np.arange(16) * 16 + 8, np.arange(16) * 16 + 8), -1).reshape(256, 2)
one_hot = lambda t: nn.functional.one_hot(t, SLICES).float()


def answers(scene):
    """(4 films, 4 slices, 256 patches, rolls or waits): 1 where a ball covers the centre of the patch, or almost."""
    px = np.stack([scene["pixels"][k] for k in ("hit", "miss")])[None].astype(float)
    # films, slices, images, balls, (x, y)
    px = by_role(px)[0].reshape(4, -1, 2, 2)[:, SEEN:].reshape(4, SLICES, 2, 2, 2)
    far = np.linalg.norm(px[:, :, None] - CENTRES[:, None, None], axis=-1)  # films, slices, patches, images, balls
    return (far.min(3) < scene["radius_px"] + 2).astype(np.float32)


def learn(vectors, answer, width, device):
    """vectors(films, slices, patches) gives the vectors to read."""
    torch.manual_seed(0)
    reader = nn.Sequential(nn.Linear(width + SLICES, 512), nn.GELU(), nn.Dropout(0.2), nn.Linear(512, 2)).to(device)
    optimizer = torch.optim.AdamW(reader.parameters(), 1e-3, weight_decay=0.05)
    rare = torch.tensor(8.0, device=device)  # most patches have no ball
    for k in range(STEPS):
        f, t, p = (torch.randint(n, (8192,)) for n in (len(answer), SLICES, 256))
        guess = reader(torch.cat([vectors(f, t, p).to(device).float(), one_hot(t).to(device)], -1))
        loss = nn.functional.binary_cross_entropy_with_logits(guess, answer[f, t, p].to(device), pos_weight=rare)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        for group in optimizer.param_groups:
            group["lr"] = 1e-3 * (1 - k / STEPS)
    return reader.eval()


@torch.no_grad()
def places(reader, z):
    """z (films, 4 slices, 256, width) -> (films, 4 slices, rolls or waits, (x, y, probability)): the surest patch, then
    the mean place around it."""
    centres = torch.as_tensor(CENTRES, dtype=torch.float32, device=z.device)
    t = torch.arange(SLICES, device=z.device)[None, :, None].expand(len(z), -1, 256)
    p = torch.sigmoid(reader(torch.cat([z.float(), one_hot(t)], -1))).transpose(2, 3)
    best = p.argmax(-1)
    near = p * (torch.cdist(centres, centres) < 30)[best]
    return torch.cat([near @ centres / near.sum(-1, keepdim=True), p.gather(-1, best[..., None])], -1).cpu().numpy()


def train(network):
    model = Imaginer()
    model.use(None if network == "published" else f"{HERE}/weights/{network}.pt")
    kinds = dict(imagined=1, truth=1, past=SLICES) if network == "published" else dict(imagined=1)

    def three(scene):
        """The vectors to read for the four films of a scene."""
        x = films(scene)
        past, future = model.encode(x[:, :SEEN]), model.encode(x[:, SEEN:])
        four_slices = normalise(past).transpose(1, 2).flatten(2)  # (film, patch, 4 x 1024): all the past of a patch
        z = dict(
            imagined=model.imagine(past), truth=normalise(future), past=four_slices[:, None].expand(-1, SLICES, -1, -1)
        )
        return {k: z[k] for k in kinds}

    scenes = []
    for seed in (10000, 30000):  # 250 scenes of each kind
        for pack in range(3):
            scenes += pickle.load(open(f"{HERE}/data/training/{seed + pack}.pkl", "rb"))[: 250 - 100 * pack]
    answer, read = torch.as_tensor(np.concatenate([answers(s) for s in scenes])), {k: [] for k in kinds}
    for scene in scenes:
        for k, z in three(scene).items():
            read[k].append((z if k != "past" else z[:, :1]).half().cpu())  # the past is the same for the four slices
    readers = {}
    for k in kinds:
        z = torch.cat(read.pop(k))
        pick = (lambda f, t, p: z[f, 0, p]) if k == "past" else (lambda f, t, p: z[f, t, p])
        readers[k] = learn(pick, answer, 1024 * kinds[k], model.device)
        print("learned:", k, flush=True)
    result, found = dict(np.load(PLACES)) if os.path.exists(PLACES) else {}, {k: [] for k in kinds}
    for scene in pickle.load(open(f"{HERE}/data/test/head_on.pkl", "rb")):
        for k, z in three(scene).items():
            found[k].append(places(readers[k], z).reshape(2, 2, SLICES, 2, 3))
    for k in kinds:
        result[network if k == "imagined" else k] = np.stack(found[k])
    np.savez_compressed(PLACES, **result)


def read():
    """Films where nothing touches, one second after the last image: is the rolling ball found within one radius of its
    true place?"""
    data, probe, table = load("head_on"), np.load(PLACES), {}
    print("No contact, one second after the last image: the rolling ball is within one radius of its place, % of films")
    true = by_role(data["true"])[:, 1, :, -2:, 0].mean(2)  # last slice: mean of its two images
    for name in probe:
        far = np.linalg.norm(probe[name][:, 1, :, -1, 0, :2] - true, axis=-1) / data["radius_px"][:, None]
        table[name] = interval(far < 1, 4000)
        print(f"{name:12s} {cell(table[name])}")
    print("(truth: the reader learned on the vectors of the true future; past: it only sees the past of the patch)")
    json.dump(table, open(f"{HERE}/results/probe.json", "w"), indent=1)


if __name__ == "__main__":
    train(sys.argv[2]) if sys.argv[1] == "train" else read()
