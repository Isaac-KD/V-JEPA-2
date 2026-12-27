"""Our small decoder: it redraws each vector of V-JEPA 2 as a patch of image, from this vector alone. No patch looks at
its neighbours.
It learns on true futures, never on what V-JEPA 2 imagines, and its films contain no physics: balls that move at random
and roll through each other.

python make_films.py decoder 1 160
    the films (and 2, 3)
python decoder.py
    trains the decoder: weights/decoder.pt
python decoder.py whole
    the same for the target of Meta, with the films of "make_films.py decoder 1 160 whole": weights/decoder_whole.pt
    (the whole film is encoded, then we keep the future)"""

import glob
import os
import pickle
import sys
import time

import numpy as np
import torch
import torch.nn as nn

from render import unpack
from scenes import FUTURE, HERE, SEEN, SIZE
from vjepa2 import Imaginer, normalise

STEPS = int(os.environ.get("STEPS", 6000))


def network(dim=1024):
    return nn.Sequential(
        nn.Linear(dim, 1536), nn.GELU(), nn.Linear(1536, 1536), nn.GELU(), nn.Linear(1536, 2 * 16 * 16 * 3)
    )


def to_patches(x):
    """Images (B, T, 256, 256, 3) from 0 to 255 -> (B, T / 2, 256 patches, 2 x 16 x 16 x 3) from 0 to 1."""
    B, T = x.shape[:2]
    # film, slice, image of the slice, row of patches, row, column of patches, column, colour
    x = x.reshape(B, T // 2, 2, 16, 16, 16, 16, 3)
    return x.permute(0, 1, 3, 5, 2, 4, 6, 7).reshape(B, T // 2, 256, -1).float() / 255


def to_images(y):
    """The way back."""
    B, K = y.shape[:2]
    x = y.clamp(0, 1).reshape(B, K, 16, 16, 2, 16, 16, 3).permute(0, 1, 4, 2, 5, 3, 6, 7)
    return (x.reshape(B, 2 * K, SIZE, SIZE, 3) * 255).round().byte()


class Decoder:
    def __init__(self, device, name="decoder"):
        self.net = network()
        self.net.load_state_dict(
            {k: v.float() for k, v in torch.load(f"{HERE}/weights/{name}.pt", map_location="cpu").items()}
        )
        self.net.to(device).eval()

    @torch.no_grad()
    def draw(self, vectors):
        """(B, slices, 256, 1024) -> images (B, 2 x slices, 256, 256, 3). The vectors are first scaled like the true
        ones."""
        return to_images(self.net(normalise(vectors)))


def train(name):
    torch.manual_seed(0)
    imaginer, start = Imaginer(), time.time()
    device = imaginer.device
    scenes = [s for f in sorted(glob.glob(f"{HERE}/data/{name}/*.pkl")) for s in pickle.load(open(f, "rb"))]
    whole = name == "decoder_whole"
    films = [unpack(s["images"]).reshape(-1, SEEN + FUTURE if whole else FUTURE, SIZE, SIZE, 3) for s in scenes]
    learn, check = np.concatenate(films[:-24]), np.concatenate([f[:2] for f in films[-24:]])

    def pairs(x):
        z = torch.cat([normalise(imaginer.encode(x[b : b + 8])[:, -FUTURE // 2 :]).cpu() for b in range(0, len(x), 8)])
        return z.half().flatten(0, 2), (to_patches(torch.as_tensor(x[:, -FUTURE:])) * 255).round().byte().flatten(0, 2)

    (z, y), (z_check, y_check) = pairs(learn), pairs(check)
    colour = y.reshape(len(y), 512, 3)
    with_ball = torch.nonzero(((colour.max(-1)[0] - colour.min(-1)[0]) > 0.45 * 255).float().mean(-1) > 0.02)[:, 0]
    print(f"{len(z)} patches, {len(with_ball) / len(z):.1%} with a ball, {time.time() - start:.0f} s", flush=True)
    net = network(z.shape[-1]).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 2e-3, STEPS, pct_start=0.05)
    for step in range(1, STEPS + 1):
        # one patch in four has a ball, otherwise it would only learn floors
        k = torch.cat([torch.randint(len(z), (3072,)), with_ball[torch.randint(len(with_ball), (1024,))]])
        a, b = z[k].to(device).float(), y[k].to(device).float() / 255
        loss = (net(a + 0.1 * torch.randn_like(a)) - b).abs().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % 1500 == 0 or step == STEPS:
            with torch.no_grad():
                error = np.mean(
                    [
                        (net(p.to(device).float()) - q.to(device).float() / 255).abs().mean().item()
                        for p, q in zip(z_check.split(8192), y_check.split(8192))
                    ]
                )
            print(
                f"step {step}: loss {loss.item():.4f}, new scenes {error:.4f}, {time.time() - start:.0f} s", flush=True
            )
    os.makedirs(f"{HERE}/weights", exist_ok=True)
    torch.save(net.half().state_dict(), f"{HERE}/weights/{name}.pt")


if __name__ == "__main__":
    train("_".join(["decoder", *sys.argv[1:]]))
