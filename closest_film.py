"""What does a copy of the training films give, without any network? We take the 16 training films that look most like
the new one and average what happens next.

With the camera: we measure on the table, in ball radii. Two films look alike if the ball at rest is at the same place,
seen from the ball that rolls, and if this ball has the same speed. Each film is turned and scaled before we copy it.
Without the camera: we measure in the image, and the films are not turned. If most of the 16 films show a hit, we
average only those; if not, only the others.
The places of the balls are read in the vectors of the frozen encoder (rule.py find encoder), or given ("exact").
Last image only: the simplest copy, of the film whose last image is the closest. It cannot see the speed. We watch it
because a badly placed camera can give the future away.

python closest_film.py
    two minutes, no graphics card; writes results/closest_film.json
python closest_film.py choose
    how we chose IMAGES and WEIGHTS with the camera: each training film is copied from the other scenes; six minutes"""

import itertools
import json
import sys

import numpy as np

from near_misses import CAMERAS, READINGS, limit, resting_places, with_interval
from rule import PLACES
from scenes import FUTURE, HERE, SEEN, SITUATIONS, SIZE, Camera, draw_hit, on_floor
from tables import cell, half_up, interval

NEAREST = 16
# images used to measure the speed, then the weight of each number that we compare
IMAGES = {"with the camera": 6, "with the camera, exact": 2, "without the camera": 4}
WEIGHTS = (1, 4, 8)  # ahead, aside, speed
WEIGHTS_IN_IMAGE = (1, 1, 4, 4, 0.25, 0.05)  # place (2), speed (2), radius, height in the image
MIRROR = (-1, 1, -1, 1, 1, 1)
TESTS = (("head_on", 200), ("angle_9_27", 150), ("angle_30_40", 150))


def last_places(seen, images):
    """seen: (8 images, rolls or waits, 2). Speed of the ball that rolls, and last place of both balls."""
    speed, last = np.polyfit(np.arange(1 - images, 1), seen[SEEN - images :, 0], 1)
    return speed, np.stack([last, np.median(seen[:, 1], 0)])


def seen_places(name, scenes, exact):
    """Places of both balls in the images seen, in pixels: (scene, hit or miss, 8, rolls or waits, 2)."""
    if exact:
        return np.array([[s["pixels"][k][0][:SEEN] for k in SITUATIONS] for s in scenes], float)
    return np.load(PLACES)[f"encoder/{name}"].astype(float)


# ---------------------------------------------------------------- with the camera, on the table
def look(seen, r, images):
    """What we compare (ahead, aside, speed), the matrix that turns the path to the first axis with the waiting ball on
    the positive side, and the last places."""
    speed, last = last_places(seen, images)
    turn = np.array([[speed[0], speed[1]], [-speed[1], speed[0]]]) / np.linalg.norm(speed)
    ahead, aside = turn @ (last[1] - last[0]) / r
    if aside < 0:
        turn = np.diag([1.0, -1.0]) @ turn
    return np.array([ahead, abs(aside), np.linalg.norm(speed) / r]), turn, last


def films_on_table(scenes, places, images):
    """For the 4,800 different training films: what we compare, and what both balls do next, from their last place."""
    looks, nexts = [], []
    for scene, seen in zip(scenes, places):
        for k, situation in enumerate(SITUATIONS):
            x, turn, _ = look(scene["camera"].on_table(seen[k], scene["r"]), scene["r"], images)
            true = scene["motion"][situation][0][SEEN - 1 :, :, :2]
            looks.append(x)
            nexts.append((true[1:] - true[0]) @ turn.T / scene["r"])
    return np.array(looks), np.array(nexts)


def copy_on_table(training, seen, r, camera, images):
    """The next second of both balls, in pixels."""
    looks, nexts = training
    x, turn, last = look(camera.on_table(seen, r), r, images)
    closest = np.linalg.norm((looks - x) * WEIGHTS, axis=1).argsort()[:NEAREST]
    places = last + nexts[closest].mean(0) @ turn * r
    return camera.pixels(on_floor(places.reshape(-1, 2), r))[0].reshape(FUTURE, 2, 2)


# ---------------------------------------------------------------- without the camera, in the image
def look_in_image(seen, radius):
    speed, last = last_places(seen, IMAGES["without the camera"])
    height = (last[0, 1] - SIZE / 2) / radius
    return np.array([*(last[1] - last[0]) / radius, *speed / radius, radius, height]), last


def films_in_image(scenes, places):
    """The same films, each one also in a mirror; and which ones show a hit."""
    looks, nexts, hits = [], [], []
    for scene, seen in zip(scenes, places):
        for k, situation in enumerate(SITUATIONS):
            x, _ = look_in_image(seen[k], scene["radius_px"])
            true = scene["pixels"][situation][0]
            move = (true[SEEN:] - true[SEEN - 1]) / scene["radius_px"]
            looks += [x, x * MIRROR]
            nexts += [move, move * (-1, 1)]
            hits += [situation == "hit"] * 2
    return np.array(looks), np.array(nexts), np.array(hits)


def copy_in_image(training, seen, radius):
    looks, nexts, hits = training
    x, last = look_in_image(seen, radius)
    closest = np.linalg.norm((looks - x) * WEIGHTS_IN_IMAGE, axis=1).argsort()[:NEAREST]
    hit = hits[closest]
    if hit.sum() < NEAREST / 2 or (hit.sum() == NEAREST / 2 and not hit[0]):
        hit = ~hit
    return last + nexts[closest[hit]].mean(0) * radius


# ---------------------------------------------------------------- the tables
def in_place(test, n, exact, copy):
    """Largest error from 0.6 to 1 second, in radii (as in tables.py): (scene, hit or miss)."""
    scenes, errors = [draw_hit(0, i, test) for i in range(n)], np.zeros((n, 2))
    for i, (scene, seen) in enumerate(zip(scenes, seen_places(test, scenes, exact))):
        for k, situation in enumerate(SITUATIONS):
            wrong = copy(seen[k], scene) - scene["pixels"][situation][0][SEEN:]
            errors[i, k] = np.linalg.norm(wrong, axis=-1)[FUTURE // 2 :].max() / scene["radius_px"]
    return errors


def limits(training):
    """Where the copy without the camera puts the limit between a hit and a miss (see near_misses.py)."""
    result = {}
    for kind, cameras in CAMERAS.items():
        data = dict(np.load(f"{READINGS}/near_misses_{kind}.npz"))
        if "seen" not in data:
            print(f"without the camera, limit in radii, {kind}: not computed, the places seen were not read")
            continue
        rest, offsets, n = resting_places(data), data["offsets"][0], len(data["i"])
        for c, camera in enumerate(cameras):
            leaves = np.zeros((n, len(offsets)))
            for i in range(n):
                cam, radius = Camera(data["cameras"][i, c, :3], *data["cameras"][i, c, 3:]), data["radius_px"][i, c]
                start = cam.pixels(on_floor(rest[i], data["r"][i]))[0]
                for j in range(len(offsets)):
                    end = copy_in_image(training, data["seen"][i, c, j].astype(float), radius)[-2:, 1].mean(0)
                    leaves[i, j] = np.linalg.norm(end - start[j]) >= radius
            draws = np.random.default_rng(0).integers(0, n, (4000, n))
            result[f"{kind}/{camera}"] = with_interval(lambda k: limit(offsets, leaves[k].mean(0)), draws)
            print(f"without the camera, limit in radii, {kind} {camera}: {result[f'{kind}/{camera}']}", flush=True)
    return result


def copy_last_image(training, n=200):
    """Share of head-on hits in place, when we copy how far both balls move in the closest training hit."""
    last = lambda s: np.array([*s["pixels"]["hit"][0][SEEN - 1].ravel(), 4 * s["radius_px"]])
    lasts, good = np.array([last(s) for s in training]), []
    for i in range(n):
        scene = draw_hit(0, i, "head_on")
        true = scene["pixels"]["hit"][0]
        copied = training[np.linalg.norm(lasts - last(scene), axis=1).argmin()]["pixels"]["hit"][0]
        error = (true[SEEN:] - true[SEEN - 1]) - (copied[SEEN:] - copied[SEEN - 1])
        good.append((np.linalg.norm(error[FUTURE // 2 :], axis=-1) < scene["radius_px"]).all())
    return interval(good, 4000)


def choose(scenes, places):
    """The settings that place both balls in the most training films (within one radius, on the table)."""
    scene, results = np.arange(2 * len(scenes)) // 2, []
    for images in (2, 3, 4, 6, 8):
        looks, nexts = films_on_table(scenes, places, images)
        for weights in itertools.product((1,), (1, 2, 4), (2, 4, 8, 16)):
            good, x = {n: 0 for n in (1, 4, 8, 16)}, looks * weights
            for i in range(len(x)):
                distance = np.where(scene == scene[i], np.inf, ((x - x[i]) ** 2).sum(1))
                order = distance.argpartition(16)[:16]
                order = order[distance[order].argsort()]
                for n in good:
                    error = np.linalg.norm(nexts[order[:n]].mean(0) - nexts[i], axis=-1)
                    good[n] += (error[FUTURE // 2 :] < 1).all()
            results += [(half_up(100 * g / len(x), 1), images, weights, n) for n, g in good.items()]
    results.sort(reverse=True)
    print("(% of training films, images, weights, films averaged):", *results[:3], sep="\n    ", flush=True)


def main():
    scenes, result = [draw_hit(40000 + k // 100, k % 100, "training", training=True) for k in range(2400)], {}
    print("Both balls in place, % of films; 65 [59; 72] is the value and its 95 % interval")
    if "choose" in sys.argv:
        for exact in (False, True):
            choose(scenes, seen_places("training", scenes, exact))
        return
    for name, images in IMAGES.items():
        exact = name.endswith("exact")
        places = seen_places("training", scenes, exact)
        if name == "without the camera":
            in_image = films_in_image(scenes, places)
            copy = lambda seen, s: copy_in_image(in_image, seen, s["radius_px"])
        else:
            on_table = films_on_table(scenes, places, images)
            copy = lambda seen, s: copy_on_table(on_table, seen, s["r"], s["camera"], images)
        for test, n in TESTS:
            errors = in_place(test, n, exact, copy)
            row = {k: interval(errors[:, j] < 1, 4000) for j, k in enumerate(SITUATIONS)}
            row["hit, half the error"] = interval(errors[:, 0] < 0.5, 4000)
            result.setdefault(name, {})[test] = row
            print(f"{name:24s}{test:12s}", *(f"{k}: {cell(v)}" for k, v in row.items()), flush=True)
    result["without the camera"]["limit"] = limits(in_image)
    result["last image only"] = {"head_on": {"hit": copy_last_image(scenes)}}
    print("last image only, head_on:", cell(result["last image only"]["head_on"]["hit"]))
    json.dump(result, open(f"{HERE}/results/closest_film.json", "w"), indent=1)


if __name__ == "__main__":
    main()
