"""Trains the predictor of V-JEPA 2 (22 million weights out of 326) on our films. The encoder does not change. No
labels.

Loss: mean absolute difference between the imagined vectors and the vectors of the true future, as in the paper, with
one help of ours:
half of the loss counts only the patches whose pixels change in the future (--share 0.5). --share 0 gives the loss of
the paper.
The whole future is hidden. The target is the future encoded on its own (Meta encodes the whole film, then keeps the
vectors of the future).

python train_predictor.py ball_hits
    2,400 scenes with and without a hit, four times
python train_predictor.py no_hits --only-misses --passes 8
    the same number of steps, without a single hit
python train_predictor.py hits_and_blocks --start ball_hits --packs blocks
    800 more scenes: 400 with a block, 300 with balls of new colours, 100 as before
python train_predictor.py movable_blocks --start ball_hits --packs movable_blocks
    the same 800 scenes, but the ball pushes the block
python train_predictor.py hits_and_cameras --start ball_hits --packs close_calls --half-with hits_and_close_calls
    3,600 scenes, three of four with low cameras and hits and misses near the contact, 4,800 more steps
python train_predictor.py hits_longer --start ball_hits --packs hits --half-with hits
    its control: as many more steps on the films of ball_hits
Writes weights/NAME.pt.

The encoded films stay in data/cache for the next runs: 17 MB per scene, 40 GB for ball_hits. Empty this folder if you
make the films again."""

import argparse
import glob
import os
import pickle
import time

import numpy as np
import torch

from render import unpack
from scenes import FUTURE, HERE, SEEN, SIZE
from vjepa2 import VJEPA2, Imaginer, normalise

PACKS = dict(  # numbers of the files of data/training, 100 scenes each
    hits=range(40000, 40024),
    blocks=[*range(50000, 50004), *range(60000, 60003), 40000],
    movable_blocks=[*range(54000, 54004), *range(60000, 60003), 40000],
    narrow_gap=range(42000, 42024),
    close_calls=range(43000, 43024),
    three_heights=range(44000, 44024),
    hits_again=range(40000, 40008),
    half_the_films=range(40000, 40012),
    hits_and_close_calls=[*range(40000, 40012), *range(43000, 43012)],
)
CACHE = f"{HERE}/data/cache"


def films(scene):
    """(hit or miss, red or yellow rolls) -> 4 films of 16 images."""
    return unpack(scene["images"]).reshape(4, SEEN + FUTURE, SIZE, SIZE, 3)


def changing_patches(x):
    """Patches of the future where more than 2 % of the pixels differ from the last image seen. The camera does not
    move."""
    different = np.abs(x[:, SEEN:].astype(np.int16) - x[:, SEEN - 1 : SEEN]).max(-1) > 12
    return different.reshape(4, FUTURE // 2, 2, 16, 16, 16, 16).mean((2, 4, 6)).reshape(4, -1).astype(np.float16) > 0.02


def encode_pack(imaginer, pack, size):
    """Encodes the scenes of a pack once. One file per scene: vectors (4 films, 8 slices, 256, 1024) and changing
    patches."""
    os.makedirs(CACHE, exist_ok=True)
    if len(glob.glob(f"{CACHE}/{pack}_*.npz")) >= size:
        return
    for j, scene in enumerate(pickle.load(open(f"{HERE}/data/training/{pack}.pkl", "rb"))[:size]):
        x = films(scene)
        z = torch.cat([imaginer.encode(x[:, :SEEN]), imaginer.encode_future(x)], 1)
        np.savez(f"{CACHE}/{pack}_{j}.npz", vectors=z.half().cpu().numpy(), changing=changing_patches(x))


def order_of_scenes(packs, passes, shuffle_first, g, size):
    """Every scene once per pass, as (pack, number). The first pass of a training on hits goes pack by pack, because the
    films were still being made."""
    for k in range(passes):
        order, pack_order = [], g.permutation(len(packs)) if k > 0 else range(len(packs))
        for b in pack_order:
            order += [(packs[b], j) for j in g.permutation(size)]
        if k > 0 or shuffle_first:
            g.shuffle(order)
        yield from order


def two_groups(packs, others, steps, g, size):
    """Each step takes one scene of packs and one of others. In each group, every scene is seen once before any scene is
    seen again."""

    def group(packs):
        scenes, order = [(pack, j) for pack in packs for j in range(size)], []
        while len(order) < steps:
            order += [scenes[k] for k in g.permutation(len(scenes))]
        return order[:steps]

    first, second = group(packs), group(others)
    for pair in zip(first, second):
        yield from pair


def loss_of(imagined, target, changing, share):
    """The mean error over all patches, and the mean error over the patches that change."""
    error = (imagined - target).abs().mean(-1).flatten(1)
    return (1 - share) * error.mean() + share * (error * changing).sum() / changing.sum().clamp(min=1)


def train(
    name,
    packs,
    half_with=(),
    passes=4,
    only_misses=False,
    start=None,
    from_scratch=False,
    share=0.5,
    lr=2e-4,
    seed=0,
    scenes=100,
):
    torch.manual_seed(seed)
    imaginer, begin = Imaginer(), time.time()
    imaginer.use(start and f"{HERE}/weights/{start}.pt")
    predictor, device = imaginer.model.predictor, imaginer.device
    if from_scratch:
        predictor.load_state_dict(VJEPA2(imaginer.model.config).predictor.state_dict())
    for pack in {*packs, *half_with}:
        encode_pack(imaginer, pack, scenes)
    predictor.requires_grad_(True)
    weights = list(predictor.parameters())
    optimizer = torch.optim.AdamW(weights, lr, betas=(0.9, 0.95), weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    batch, first = (4, 2) if only_misses else (2, 0)  # 8 films per step in both cases
    steps, losses, waiting = len(packs) * scenes * passes // batch, [], []
    g = np.random.default_rng(seed)
    if half_with:
        order = two_groups(packs, half_with, steps, g, scenes)
    else:
        order = order_of_scenes(packs, passes, start is not None, g, scenes)
    for pack, j in order:
        waiting.append(np.load(f"{CACHE}/{pack}_{j}.npz"))
        if len(waiting) < batch:
            continue
        z, changing = (
            torch.cat([torch.as_tensor(s[k][first:]) for s in waiting]).to(device).float()
            for k in ("vectors", "changing")
        )
        waiting, step = [], len(losses) + 1
        loss = loss_of(imaginer.imagine(z[:, : SEEN // 2]), normalise(z[:, SEEN // 2 :]), changing, share)
        for group in optimizer.param_groups:  # 50 steps of warm-up, then a cosine down to 5 %
            group["lr"] = lr * min(1, step / 50) * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * step / steps)))
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(weights, 1.0)
        scaler.step(optimizer)
        scaler.update()
        losses.append(loss.item())
        if step % 100 == 0 or step == steps:
            print(f"step {step}/{steps}: loss {np.mean(losses[-100:]):.4f}, {time.time() - begin:.0f} s", flush=True)
    os.makedirs(f"{HERE}/weights", exist_ok=True)
    torch.save({k: v.half() for k, v in predictor.state_dict().items()}, f"{HERE}/weights/{name}.pt")
    return losses


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("name")
    a.add_argument("--packs", choices=PACKS, default="hits")
    a.add_argument("--half-with", choices=PACKS, help="half of each step comes from these packs")
    a.add_argument("--passes", type=int, default=4)
    a.add_argument("--only-misses", action="store_true")
    a.add_argument("--start", help="weights/START.pt instead of the published predictor")
    a.add_argument(
        "--from-scratch",
        action="store_true",
        help="the predictor starts from random weights; the encoder keeps those of Meta",
    )
    a.add_argument("--share", type=float, default=0.5, help="part of the loss that counts only the patches that change")
    a.add_argument("--scenes", type=int, default=100, help="scenes used in each pack; fewer for a trial")
    a.add_argument("--seed", type=int, default=0)
    a = vars(a.parse_args())
    train(packs=list(PACKS[a.pop("packs")]), half_with=list(PACKS.get(a.pop("half_with"), ())), **a)
