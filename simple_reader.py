"""Why does the limit of our network move with the camera? We compare it with two readers that we compute, without any
network. Both see the gap in the image, with a blur, and the direction of the ball; both expect a hit below a threshold,
the one that makes the fewest mistakes on our training films.
Without the tilt: the reader does not know if the camera is high or low. With the tilt: it knows, so it can measure the
gap on the table.

python simple_reader.py      one minute, no graphics card; writes results/simple_reader.json"""

import json

import numpy as np
from scipy.special import ndtr

from near_misses import CAMERAS, READINGS, gaps_in_image, limit
from scenes import HERE, SITUATIONS, Camera, draw_hit
from tables import half_up

BLURS = (0.1, 0.15, 0.2)  # radii, in the image
THRESHOLDS = np.linspace(0.3, 4, 371)
DIRECTIONS = np.linspace(0, 1, 11)


def towards(cam, u):
    """0: the ball crosses the image; 1: it goes towards the camera, or away from it."""
    ahead = cam.forward[:2] / np.linalg.norm(cam.forward[:2])
    return abs(float(ahead @ u))


def training_gaps():
    """One row per training film: direction, gap on the table, gap in the image, hit or miss, tilt of the camera."""
    rows = []
    for k in range(2400):
        s = draw_hit(40000 + k // 100, k % 100, "training", training=True)
        cam, r, u, side = s["camera"], s["r"], s["u"], s["side"]
        camera = [*cam.target, cam.azimuth, cam.elevation, cam.distance, cam.fov]
        for situation in SITUATIONS:
            across = float(s["motion"][situation][0][0, 1, :2] @ side) / r
            scene = dict(r=[r], u=[u], side=[side], way=[np.sign(across)], cameras=np.array([[camera]]))
            in_image = gaps_in_image(scene, 0, np.array([abs(across)]))[0, 0]
            rows.append([towards(cam, u), abs(across), in_image, situation == "hit", -cam.elevation])
    return np.array(rows).T


def best_threshold(gaps, hit, blur):
    """The threshold with the fewest mistakes, when the gap is seen with this blur."""
    says_hit = ndtr((THRESHOLDS[:, None] - gaps) / blur)
    return THRESHOLDS[np.where(hit, 1 - says_hit, says_hit).mean(1).argmin()]


def main():
    direction, gap, in_image, hit, tilt = training_gaps()
    hit = hit > 0
    result = dict(
        largest_gap_in_the_image_of_a_hit=half_up(in_image[hit].max(), 3),
        smallest_gap_in_the_image_of_a_miss=half_up(in_image[~hit].min(), 3),
        scenes_seen_from_below_34_degrees=int((tilt[hit] < 34).sum()),
    )
    print("training films, gaps in radii:", *(f"{k.replace('_', ' ')}: {v}" for k, v in result.items()), sep="\n    ")
    for blur in BLURS:
        # without the tilt: one threshold in the image for each direction; with it: one threshold on the table
        near = [np.abs(direction - x) < 0.15 for x in DIRECTIONS]
        blind = [best_threshold(in_image[m], hit[m], blur) for m in near]
        shrink = lambda image, table: np.clip(image / np.maximum(table, 1e-6), 0.3, 1.1)
        aware = best_threshold(gap, hit, blur / shrink(in_image, gap))
        for kind, cameras in CAMERAS.items():
            data = np.load(f"{READINGS}/near_misses_{kind}.npz")
            offsets = data["offsets"][0]
            for c, camera in enumerate(cameras):
                image = gaps_in_image(data, c, offsets)
                way = [towards(Camera(x[:3], *x[3:]), u) for x, u in zip(data["cameras"][:, c], data["u"])]
                threshold = np.interp(way, DIRECTIONS, blind)[:, None]
                row = {
                    "without the tilt": ndtr((threshold - image) / blur),
                    "with the tilt": ndtr((aware - offsets) / (blur / shrink(image, offsets))),
                }
                row = {k: half_up(limit(offsets, v.mean(0)), 2) for k, v in row.items()}
                result[f"{kind}/{camera}/blur {blur}"] = row
                print(f"blur {blur}  {kind:12s} {camera:5s} limit, in radii: {row}")
    json.dump(result, open(f"{HERE}/results/simple_reader.json", "w"), indent=1)


if __name__ == "__main__":
    main()
