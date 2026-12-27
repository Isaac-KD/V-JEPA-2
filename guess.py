"""What can be guessed from the last image alone, without the speed of the ball? This is the score a network must beat
to show that it uses motion.

A forest of random trees receives the exact places in the last image, the camera, the light and the right direction, but
not the speed.
It learns, on 2,400 other scenes, how far the ball may go; we take the distance most likely to be counted as "in place".
The score is the better of two trainings: on head-on hits, or on hits of the same kind as the test.
It is a generous guess: a network only sees pixels. And it is judged on one ball only (the struck ball; the ball that
rolls if nothing is in its way or if it meets a block), when a network must place both.

python guess.py      no image is made; about five minutes on a laptop; writes results/guess.json"""

import json

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from scenes import FUTURE, HERE, SEEN, SIZE, draw_block, draw_hit
from tables import ORDINARY_RADIUS, READINGS, cell, interval


def to_border(q, d):
    """Distance from q to the border of the image in direction d, in pixels."""
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.concatenate([(SIZE - q) / d, -q / d])
    t = t[t > 0]
    return t.min() * np.linalg.norm(d) if len(t) else 0.0


def view(scene, place):
    """What the camera says about a ball at this place: pixel, zoom, and how a step on the table moves it in the
    image."""
    cam = scene["camera"]
    q, z = (x[0] for x in cam.pixels(place[None]))
    step = lambda w: (cam.pixels((place + 1e-3 * np.array([*w, 0]))[None])[0][0] - q) / 1e-3
    return q, cam.focal * scene["r"] / z, step


def future(scene, situation, ball, place, direction):
    """The true film of the ball to place: distance from its last place in radii, direction, pixels."""
    motion = scene["motion"][situation][0]
    distance = np.linalg.norm(motion[SEEN:, ball] - place, axis=1) / scene["r"]
    return dict(
        distance=distance,
        direction=direction,
        place=place,
        r=scene["r"],
        camera=scene["camera"],
        true=scene["pixels"][situation][0, SEEN:, ball],
        radius_px=scene["radius_px"],
    )


def facts_of_hit(scene, situation="hit"):
    """A ball is in the way: where does it go? If nothing is touched (miss): where does the rolling ball go?"""
    cam, r, u, side, back = scene["camera"], scene["r"], scene["u"], scene["side"], scene["background"]
    last = scene["motion"]["hit"][0][SEEN - 1]
    struck = last[1]
    q, zoom, step = view(scene, struck)
    ahead, turned = step(u), lambda a: np.cos(np.radians(a)) * u + np.sin(np.radians(a)) * side
    way = np.arctan2(u[1], u[0]) - np.radians(cam.azimuth)
    objects = [np.linalg.norm(np.array(o["place"][:2]) - struck[:2]) / r for o in back["objects"]] or [40.0]
    walls = [(struck[:2] - m) @ np.array(n) / r for m, n in back["wall_places"]]
    sun = np.array(back["sun"])
    seen = [
        zoom,
        cam.elevation,
        cam.fov,
        cam.distance / r,
        *q,
        np.cos(way),
        np.sin(way),
        *(ahead / np.linalg.norm(ahead)),
        np.linalg.norm(ahead) * r / zoom,
    ]
    seen += [
        to_border(q, ahead) / zoom,
        to_border(q, -ahead) / zoom,
        to_border(q, step(turned(35))) / zoom,
        to_border(q, step(turned(-35))) / zoom,
    ]
    seen += [
        np.linalg.norm(last[0] - struck) / r - 2,
        *walls,
        len(back["objects"]),
        min(objects),
        sun[:2] @ cam.right[:2],
        sun[:2] @ cam.forward[:2],
        sun[2],
        back["ambient"],
    ]
    if situation == "miss":
        return seen, future(scene, "miss", 0, scene["motion"]["miss"][0][SEEN - 1, 0], u)
    angle = np.arcsin(scene["offset"] / 2)
    direction = np.cos(angle) * u + np.sin(angle) * side
    answer = future(scene, "hit", 1, struck, direction)
    # off-centre, the struck ball leaves with less speed: we learn how far it would go if hit in the middle, and shorten
    # each step along its direction
    answer["direction"], answer["distance"] = direction * np.cos(angle), answer["distance"] / np.cos(angle)
    return seen, answer


def facts_of_block(scene):
    cam, r, u, side, back, block = (
        scene["camera"],
        scene["r"],
        scene["u"],
        scene["side"],
        scene["background"],
        scene["block"]["hit"],
    )
    ball, other = scene["motion"]["hit"][0][SEEN - 1]
    q, zoom, step = view(scene, ball)
    ahead, way = step(u), np.arctan2(u[1], u[0]) - np.radians(cam.azimuth)
    seen = [
        zoom,
        cam.elevation,
        cam.fov,
        cam.distance / r,
        *q,
        np.cos(way),
        np.sin(way),
        *(ahead / np.linalg.norm(ahead)),
        np.linalg.norm(ahead) * r / zoom,
    ]
    seen += [to_border(q, d) / zoom for d in (ahead, -ahead, step(side), -step(side))]
    seen += [
        -(ball[:2] @ u) / r,
        *(np.array(block["half"]) / r),
        (other - ball)[:2] @ u / r,
        (other - ball)[:2] @ side / r,
        len(back["objects"]),
        back["ambient"],
        back["sun"][2],
    ]
    answer = future(scene, "hit", 0, ball, u)
    answer["distance"] = (scene["motion"]["hit"][0][SEEN:, 0] - ball)[:, :2] @ u / r  # with a sign: the ball comes back
    return seen, answer


def in_place(answer, candidates, weights, tolerance):
    """Takes the future that has the best chance to be counted as right, and says if it is right.
    candidates: (n, 8) distances of the ball in n training films that look like this one; weights: how much each of them
    looks like it."""
    order = np.argsort(candidates[:, -1])
    candidates, weights = candidates[order], weights[order]
    late = candidates[:, FUTURE // 2 :] * answer["r"]
    places = answer["place"] + late[..., None] * np.append(answer["direction"], 0.0)
    q = answer["camera"].pixels(places.reshape(-1, 3))[0].reshape(len(late), -1, 2)
    # at most 80 of them, spread from short to long
    choices = np.unique(
        np.searchsorted(np.cumsum(weights) / weights.sum(), np.linspace(0.005, 0.995, 80)).clip(0, len(late) - 1)
    )
    limit = tolerance * answer["radius_px"]
    # if the truth is candidate b, is choice a right?
    close = np.linalg.norm(q[choices][:, None] - q[None], axis=-1).max(-1) < limit
    error = np.linalg.norm(q[choices] - answer["true"][FUTURE // 2 :], axis=-1).max(-1)
    return error[np.argmax(close @ weights)] < limit


def guess(training, test, tolerance):
    """training, test: lists of (what is seen, true future). Says which test scenes are in place."""
    seen = lambda scenes: np.array([s for s, _ in scenes], np.float32)
    distances = np.stack([a["distance"] for _, a in training])
    forest = ExtraTreesRegressor(200, min_samples_leaf=5, max_features=0.7, random_state=0, n_jobs=2).fit(
        seen(training), distances[:, -1]
    )
    leaves, good = forest.apply(seen(training)), []
    for leaf, (_, answer), limit in zip(forest.apply(seen(test)), test, tolerance):
        same_leaf = leaves == leaf  # (training scenes, trees)
        weights = (same_leaf / np.maximum(same_leaf.sum(0), 1)).sum(1)
        near = np.flatnonzero(weights)
        good.append(in_place(answer, distances[near], weights[near], limit))
    return np.array(good)


def main():
    result = {}
    training = lambda test, seed, facts=facts_of_hit: [
        facts(draw_hit(seed + i // 100, i % 100, test, training=True)) for i in range(2400)
    ]
    head_on = training("head_on", 10000)
    for test in ("head_on", "angle_9_27", "angle_30_40", "bigger_balls", "camera_above", "cube"):
        drawn = [draw_hit(70 + i // 500, i % 500, test) for i in range(600)]
        scenes = [facts_of_hit(s) for s in drawn]
        limits = [ORDINARY_RADIUS / a["r"] if test == "bigger_balls" else 1.0 for _, a in scenes]
        scores = [guess(head_on, scenes, limits)] + (
            [] if test == "head_on" else [guess(training(test, 20000), scenes, limits)]
        )
        # the better of two trainings: head-on hits, or hits of the same kind
        result[test] = max(interval(s) for s in scores)
        if test == "head_on":
            # the thirds of the test
            speed, limits = (
                np.array([s["v"] for s in drawn]),
                np.quantile(np.load(f"{READINGS}/head_on.npz")["speed"], [1 / 3, 2 / 3]).round(1),
            )
            result["head_on, by speed"] = [interval(scores[0][np.digitize(speed, limits) == t]) for t in range(3)]
        print(test, cell(result[test]), flush=True)
    miss = lambda scene: facts_of_hit(scene, "miss")
    result["head_on, no contact"] = interval(
        guess(
            training("head_on", 10000, miss), [miss(draw_hit(70 + i // 500, i % 500)) for i in range(600)], [1.0] * 600
        )
    )
    result["block"] = interval(
        guess(
            [facts_of_block(draw_block(81, i)) for i in range(1500)],
            [facts_of_block(draw_block(82, i)) for i in range(400)],
            [1.0] * 400,
        )
    )
    print("no contact", cell(result["head_on, no contact"]), "block", cell(result["block"]))
    json.dump(result, open(f"{HERE}/results/guess.json", "w"), indent=1)


if __name__ == "__main__":
    main()
