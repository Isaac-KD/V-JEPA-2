"""A trial of five minutes on a laptop, without a graphics card.

python try_it.py

1. makes three tables again from the saved readings, and compares them with the saved tables;
2. shows three example films, picked by hand, to V-JEPA 2 with four predictors, redraws what each one imagines
(try_it.png), and compares the place of the balls with the saved readings.
The first run downloads the weights of V-JEPA 2 from Hugging Face (1.3 GB)."""

import os
import pickle
import subprocess
import sys

import numpy as np

from scenes import HERE, SEEN

NETWORKS = ("truth", "published", "no_hits", "ball_hits", "hits_and_blocks")
TITLES = ("last image seen", "the truth, redrawn", "as published", "no hits", "ball hits", "then fixed blocks")


def tables():
    for script, option, saved in (
        ("tables.py", "check", "tables"),
        ("real_box.py", "read", "real_box"),
        ("probe.py", "read", "probe"),
    ):
        print("\n>>> python", script, option, flush=True)
        before = open(f"{HERE}/results/{saved}.json").read()
        subprocess.run([sys.executable, f"{HERE}/{script}", option])
        if option == "read":  # the script has written its table again: we compare, then put the saved one back
            same = open(f"{HERE}/results/{saved}.json").read() == before
            open(f"{HERE}/results/{saved}.json", "w").write(before)
            print("\nSame numbers as the saved results:", "yes" if same else "NO")


def imagine(films):
    """{network: (film, 8 images)}: what each network imagines, redrawn."""
    from decoder import Decoder
    from vjepa2 import Imaginer

    model, drawn = Imaginer(), {}
    decoder, x = Decoder(model.device), np.stack(films)
    past = model.encode(x[:, :SEEN])
    for name in NETWORKS:
        if name != "truth":
            model.use(None if name == "published" else f"{HERE}/weights/{name}.pt")
        drawn[name] = decoder.draw(model.encode(x[:, SEEN:]) if name == "truth" else model.imagine(past)).cpu()
    return drawn


def compare(examples, drawn):
    """Distance between each imagined ball and its true place, in the last image: now, and in the saved readings."""
    from read_networks import find_spots

    worst = 0
    print(
        "\nDistance to the true place after one second, in ball radii: red ball, yellow ball (saved reading in brackets)"
    )
    for k, e in enumerate(examples):
        saved, true = np.load(f"{HERE}/results/readings/{e['test']}.npz"), e["balls"][-1]
        row, situation = int(np.flatnonzero(saved["i"] == e["i"])[0]), ("hit", "miss").index(e["situation"])
        print(f"{e['test']}, scene {e['i']}, {e['situation']}")
        for name in NETWORKS:
            image = drawn[name][k, -1:].float() / 255
            now = np.array(
                [find_spots(image, colour, 0.8 * e["radius_px"], 1)[0, 0, :2].numpy() for colour in ("red", "yellow")]
            )
            before = saved[f"balls/{name}"][row, situation, 0, -1, :, :2]
            a, b = (np.linalg.norm(q - true, axis=-1) / e["radius_px"] for q in (now, before))
            worst = max(worst, np.abs(a - b).max())
            print(f"    {name:18s}" + "   ".join(f"{u:.2f} ({v:.2f})" for u, v in zip(a, b)))
    print(f"Largest difference with the saved readings: {worst:.2f} radius")


def picture(examples, films, drawn):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(len(films), len(TITLES), figsize=(2.2 * len(TITLES), 2.3 * len(films)))
    for e, film, row, k in zip(examples, films, axes, range(len(films))):
        for a, title, image in zip(row, TITLES, (film[SEEN - 1], *(drawn[n][k, -1].numpy() for n in NETWORKS))):
            a.imshow(image)
            a.set_title(title if k == 0 else "", fontsize=11)
            a.axis("off")
            if title != TITLES[0]:
                # where the red ball truly is
                a.add_patch(plt.Circle(e["balls"][-1, 0], 1.25 * e["radius_px"], fill=False, color="white", lw=1.5))
    figure.tight_layout(pad=0.4)
    figure.savefig(f"{HERE}/try_it.png", dpi=130)
    print("\nPicture: try_it.png. White circle: where the red ball truly is.")


def main():
    from render import unpack

    tables()
    examples = pickle.load(open(f"{HERE}/examples/films.pkl", "rb"))
    films = [unpack(e["images"]) for e in examples]
    print("\n>>> three example films", flush=True)
    drawn = imagine(films)
    compare(examples, drawn)
    picture(examples, films, drawn)


if __name__ == "__main__":
    os.chdir(HERE)
    main()
