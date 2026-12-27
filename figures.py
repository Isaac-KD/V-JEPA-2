"""Draws the two main results from results/tables.json and results/guess.json: what each training gives on head-on hits,
and which obstacles the ball rolls through.
The dashed line is the guess from the last image. It is judged on the struck ball only.

python figures.py      writes results/figures.png"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scenes import HERE
from tables import half_up

BLUE, INK, GREY = "#00778B", "#222222", "#767676"
TRAININGS = dict(
    published="as published",
    no_hits="no hits",
    paper_loss="ball hits, plain loss",
    ball_hits="ball hits",
    ball_hits_2="ball hits, second run",
    hits_and_blocks="ball hits, then fixed blocks",
    truth="the true future, redrawn",
)
OBSTACLES = {
    "ball-ball_colour": "ball, colour\nof a ball",
    "cube-ball_colour": "cube, colour\nof a ball",
    "ball-new_colour": "ball,\nnew colour",
    "cube-new_colour": "cube,\nnew colour",
    "block-ball_colour": "block, colour\nof a ball",
    "block-new_colour": "block,\nnew colour",
}


def bars(axis, names, values, horizontal=False):
    """values: [mean, low, high] in percent."""
    mean = [v[0] for v in values]
    error = [[v[0] - v[1] for v in values], [v[2] - v[0] for v in values]]
    at = range(len(names))
    if horizontal:
        axis.barh(at, mean, 0.62, color=BLUE, xerr=error, ecolor=INK, capsize=3)
        axis.set_yticks(at, names)
        axis.invert_yaxis()
        axis.set_xlim(0, 112)
    else:
        axis.bar(at, mean, 0.62, color=BLUE, yerr=error, ecolor=INK, capsize=3)
        axis.set_xticks(at, names, fontsize=9)
        axis.set_ylim(0, 100)
    for k, v in enumerate(values):
        spot = dict(va="center", x=v[2] + 2, y=k) if horizontal else dict(ha="center", x=k, y=v[2] + 2)
        axis.text(s=f"{half_up(v[0]):.0f}", color=INK, **spot)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)


def main():
    table, guess = json.load(open(f"{HERE}/results/tables.json")), json.load(open(f"{HERE}/results/guess.json"))
    figure, (left, right) = plt.subplots(1, 2, figsize=(12.5, 3.9))
    bars(left, list(TRAININGS.values()), [table["in_place"]["head_on"][n] for n in TRAININGS], horizontal=True)
    left.axvline(guess["head_on"][0], color=GREY, ls="--", lw=1.2)
    left.text(guess["head_on"][0] + 1, 0, "a guess from the last image", color=GREY, fontsize=9, va="center")
    left.set_title("Head-on hits: both balls in place, % of films", loc="left", fontsize=11)
    bars(
        right,
        list(OBSTACLES.values()),
        [table["outcomes"][f"obstacle_{o}-alone"]["ball_hits"]["rolls_through"] for o in OBSTACLES],
    )
    right.set_title("After ball hits: the ball rolls through the obstacle, % of films", loc="left", fontsize=11)
    figure.tight_layout(w_pad=3)
    figure.savefig(f"{HERE}/results/figures.png", dpi=130)
    print("results/figures.png")


if __name__ == "__main__":
    main()
