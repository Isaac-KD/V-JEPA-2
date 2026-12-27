"""Two more readings of near_misses.py, for a gap in depth (two_cameras).

Assumed tilt: from low down, the same gap in depth looks smaller, so a network has to correct for the tilt of the
camera. Which tilt does it act as if it had? We take the limit of the network when the gap is sideways (along_view) as
the limit that it wants. The assumed tilt is the one where this limit, put in depth, looks the same in the image as the
limit in depth that we measure. We found this reading after seeing the limits.
In front or behind: is the difference between the two cameras still there when the ball that rolls passes in front of
the other one, and when it passes behind? Then it does not come from a ball that hides the other one.

python assumed_tilt.py
    both tables, one minute; writes results/assumed_tilt.json"""

import json

import numpy as np

from near_misses import CAMERAS, READINGS, gaps_in_image, leaves, limit, with_interval
from scenes import HERE, Camera

NETWORKS = (
    "ball_hits",
    "ball_hits_2",
    "narrow_gap",
    "three_heights",
    "close_calls",
    "hits_and_cameras",
    "hits_and_cameras_2",
    "hits_longer",
)
FINE, TILTS, WANTED = np.linspace(0, 6, 61), np.arange(6, 91, 3.0), np.arange(1.0, 2.61, 0.2)


def gaps_if_tilted(data, c):
    """(scene, tilt, wanted limit): the gap in the image if the camera looked down by this tilt, from the same
    distance."""
    cameras, result = data["cameras"].copy(), []
    for tilt in TILTS:
        cameras[:, c, 4] = -tilt
        result.append(gaps_in_image(data | {"cameras": cameras}, c, WANTED))
    return np.maximum.accumulate(np.stack(result, 1), 1)


if __name__ == "__main__":
    deep, side = (dict(np.load(f"{READINGS}/near_misses_{kind}.npz")) for kind in ("two_cameras", "along_view"))
    n, names, table = len(deep["i"]), CAMERAS["two_cameras"], {}
    seen = [gaps_in_image(deep, c, FINE) for c in (0, 1)]
    tilted = [gaps_if_tilted(deep, c) for c in (0, 1)]
    draws = np.random.default_rng(0).integers(0, n, (1000, 2 * n))  # scenes of two_cameras, then of along_view
    away = np.array([Camera(x[0, :3], *x[0, 3:]).forward[:2] for x in deep["cameras"]])
    front = ((deep["way"][:, None] * deep["side"]) * away).sum(1) > 0  # the ball at rest is further than the path
    true = {name: float(np.median(-deep["cameras"][:, c, 4])) for c, name in enumerate(names)}
    print("true tilt:", ", ".join(f"{name} camera {v:.0f} degrees" for name, v in true.items()))
    for network in NETWORKS:
        in_depth, sideways = leaves(deep, network)[0], leaves(side, network)[0]

        def assumed(k, c):
            """The median over the scenes of the tilt that explains the two limits."""
            scenes, others = k[:n], k[n:] % n
            measured = limit(deep["offsets"][0], in_depth[scenes, c].mean(0))
            wanted = limit(side["offsets"][0], sideways[others, c].mean(0))
            tilts = []
            for j in scenes:
                gaps = [np.interp(wanted, WANTED, g) for g in tilted[c][j]]
                tilts.append(np.interp(np.interp(measured, FINE, seen[c][j]), gaps, TILTS))
            return float(np.median(tilts))

        row = table[network] = {
            f"{name} camera": with_interval(lambda k: assumed(k, c), draws, 1) for c, name in enumerate(names)
        }
        for name, scenes in (("in front", np.flatnonzero(front)), ("behind", np.flatnonzero(~front))):
            of = lambda k: np.subtract(*(limit(deep["offsets"][0], in_depth[scenes[k], c].mean(0)) for c in (0, 1)))
            row[f"low minus high, {name}"] = with_interval(
                of, np.random.default_rng(1).integers(0, len(scenes), (4000, len(scenes)))
            )
        print(network, "assumes", ", ".join(f"{k} {v[0]} [{v[1]}; {v[2]}]" for k, v in row.items()), flush=True)
    json.dump(
        table | {"true": true, "scenes in front": int(front.sum())},
        open(f"{HERE}/results/assumed_tilt.json", "w"),
        indent=1,
    )
