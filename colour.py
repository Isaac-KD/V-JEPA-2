"""The yellow ball is now blue. In training, no blue ball was ever hit: blue was only in the background. No film is
right in tables.py, which looks for a red ball and a blue ball. Is the motion wrong, or the colour?

We look at the true place of a ball, one second after the last image, and take the mean colour of what the network
imagines there. Then we ask which colour is the closest, in the true future redrawn: the one of this ball, the one of
the other ball, or the one of the floor around it. No threshold.
("It takes the colour of the other ball" would be too strong: we also tried a yellow ball that hits the blue one, and
the blue one then turns red more often than yellow. That test is not in this folder.)

python colour.py find NETWORK[,NETWORK]
    mean colours, from data/test/blue_ball.pkl (graphics card) -> results/colour.npz
python colour.py read
    the table, a few seconds; writes results/colour.json"""

import json
import pickle
import sys

import numpy as np

from scenes import FUTURE, HERE, SEEN, SITUATIONS, SIZE
from tables import by_role, cell, interval

COLOURS, ANSWERS = f"{HERE}/results/colour.npz", ("its own colour", "the other ball", "the floor")


def mean_colours(images, places, radius):
    """images: (4 films, 2, H, W, 3), places: (4 films, 2 images, 2 balls, 2). Mean colour in the ball, and in a ring of
    floor around it: (4 films, 2 images, 2 balls, ball or floor, 3)."""
    grid = np.stack(np.meshgrid(np.arange(SIZE) + 0.5, np.arange(SIZE) + 0.5), -1)
    far = np.linalg.norm(grid - places[..., None, None, :], axis=-1) / radius
    masks = np.stack([far < 0.7, (far > 1.6) & (far < 2.3)], 3).astype(float)
    return np.einsum("ftbkhw,fthwc->ftbkc", masks, images) / masks.sum((-2, -1)).clip(1)[..., None]


def find(networks):
    from decoder import Decoder
    from render import unpack
    from vjepa2 import Imaginer

    imaginer, networks = Imaginer(), networks.split(",")
    decoder, found = Decoder(imaginer.device), {n: [] for n in ("truth", *networks)}
    for scene in pickle.load(open(f"{HERE}/data/test/blue_ball.pkl", "rb")):
        x = unpack(scene["images"]).reshape(4, SEEN + FUTURE, SIZE, SIZE, 3)
        past, places = imaginer.encode(x[:, :SEEN]), np.stack([scene["pixels"][k] for k in SITUATIONS])[None]
        places = by_role(places)[0].reshape(4, SEEN + FUTURE, 2, 2)[:, -2:]  # the ball that rolls, the ball that waits
        for name in found:
            if name != "truth":
                imaginer.use(None if name == "published" else f"{HERE}/weights/{name}.pt")
            vectors = imaginer.encode(x[:, SEEN:]) if name == "truth" else imaginer.imagine(past)
            images = decoder.draw(vectors)[:, -2:].float().cpu().numpy()
            found[name].append(mean_colours(images, places, scene["radius_px"]).reshape(2, 2, 2, 2, 2, 3))
    np.savez_compressed(COLOURS, **{n: np.array(v, np.float32) for n, v in found.items()})


def read():
    """(scene, hit or miss, red or blue rolls, last two images, rolls or waits, ball or floor, RGB)"""
    data, table = np.load(COLOURS), {}
    truth = data["truth"].mean(3)
    for situation, name in enumerate(("hit", "no hit")):
        for ball, role in ((1, "struck" if name == "hit" else "at rest"), (0, "rolls")):
            for film in (0, 1):
                colour = ("red", "blue")[(film + ball) % 2]
                true = truth[:, situation, film]
                known = np.stack([true[:, ball, 0], true[:, 1 - ball, 0], true[:, ball, 1]], 1)
                print(f"\n{name}, {role}, {colour}: at the true place of this ball, % of films")
                rows = table[f"{name}, {role}, {colour}"] = {}
                for network in data:
                    seen = data[network].mean(3)[:, situation, film, ball, 0]
                    closest = np.linalg.norm(seen[:, None] - known, axis=-1).argmin(1)
                    rows[network] = {a: interval(closest == k, 4000) for k, a in enumerate(ANSWERS)}
                    print(f"    {network:18s}" + "   ".join(f"{a}: {cell(v)}" for a, v in rows[network].items()))
    json.dump(table, open(f"{HERE}/results/colour.json", "w"), indent=1)


if __name__ == "__main__":
    dict(find=find, read=read)[sys.argv[1]](*sys.argv[2:])
