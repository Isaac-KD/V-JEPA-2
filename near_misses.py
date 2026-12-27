"""Near misses: the same scene again and again, and only the offset changes. The offset is the distance, in ball radii,
between the line of the ball that rolls and the centre of the ball at rest.
The balls touch when it is below 2. Where does the network put this limit? Does the camera move it?

two_cameras: the ball crosses the image, so the offset is in depth, and a low camera makes it look small. We keep the
scenes where the balls overlap in the image of the low camera when the ball just misses, and never in the image of the
high one: these are the scenes where the camera should matter the most. In our training films, only 43 scenes out of
2,400 are seen from this low (below 34 degrees). along_view is the control: the ball comes along the view, so the offset
is sideways and looks the same from both heights.

python near_misses.py films one_camera 100
    100 scenes, 13 offsets -> data/test/near_misses_one_camera.pkl
python near_misses.py films two_cameras 80
    80 scenes, 9 offsets, a low camera and a high one; the ball crosses the image
    -> data/test/near_misses_two_cameras.pkl
python near_misses.py films along_view 80
    the same two heights, but the ball comes towards the camera or goes away -> data/test/near_misses_along_view.pkl
python near_misses.py find one_camera published,no_hits,ball_hits,ball_hits_2,narrow_gap,close_calls
    places of the balls in what each network imagines (graphics card) -> results/readings/near_misses_one_camera.npz
python near_misses.py read
    the tables below, one minute, writes results/near_misses.json; 1.61 [1.56; 1.66] is the value and its 95 % interval

Leaves: one second after the last image, the ball at rest is visible, at least one radius away from its place in the
image.
Limit: the offset where it leaves in half of the films (straight line between two offsets, after making the curve
decrease). It is 0 if the ball leaves in fewer than half of the films even when the hit is head-on.
Limit in the image: the same limit, measured on the image as the distance between the centre of the ball and the line,
in radii.
Angle: direction of the ball that leaves, from the path of the ball that rolls, on the table; median of the films where
it leaves."""

import json
import os
import pickle
import sys
import warnings
import time

import numpy as np

from scenes import (
    BALL_BOUNCE,
    FUTURE,
    HERE,
    SEEN,
    SIZE,
    TIMES,
    Camera,
    balls_apart,
    before,
    blind,
    draw_background,
    draw_camera,
    draw_direction,
    fan,
    on_floor,
    travel,
)
from tables import VISIBLE, half_up

OFFSETS = dict(
    one_camera=(0.0, 0.5, 0.9, 1.2, 1.4, 1.6, 1.8, 1.9, 2.1, 2.2, 2.4, 2.8, 3.3),
    two_cameras=(0.0, 0.9, 1.2, 1.5, 1.8, 2.1, 2.4, 2.8, 3.2),
    along_view=(0.0, 0.9, 1.2, 1.5, 1.8, 1.9, 2.1, 2.4, 2.8, 3.2),
)
CAMERAS = dict(one_camera=("one",), two_cameras=("low", "high"), along_view=("low", "high"))
SEEDS = dict(one_camera=(910, 97), two_cameras=(920, 98), along_view=(930, 99))
READINGS, OUTPUT = f"{HERE}/results/readings", f"{HERE}/results/near_misses.json"


# ---------------------------------------------------------------- the scenes
def one_pass(v, a, start, offset, r, way):
    """Places (along the path, across it) of the two balls at the 16 instants. The ball at rest is at (2 r, way x offset
    x r).
    start: when the rolling ball passes the point 0, at speed v. With no offset, it is the instant of the contact."""
    t, waits = TIMES - start, np.array([2 * r, way * offset * r])
    alone = before(v, a, t) + travel(v, a, t)
    if offset >= 2:
        return np.stack([alone, 0 * alone], 1), np.tile(waits, (len(t), 1))
    line = np.array([np.sqrt(1 - (offset / 2) ** 2), way * offset / 2])  # line of the centres at the contact
    touch = 2 * r * (1 - line[0])  # off-centre, the ball rolls a little further before it touches
    late = (v - np.sqrt(v * v - 2 * a * touch)) / a
    speed = v - a * late
    struck = (1 + BALL_BOUNCE) / 2 * speed * line[0]
    rest = np.array([speed, 0.0]) - struck * line
    after, left = t > late, np.linalg.norm(rest)
    rolls = np.stack([np.minimum(alone, touch), 0 * alone], 1)
    rolls[after] = np.array([touch, 0.0]) + travel(left, a, t[after] - late)[:, None] * rest / left
    return rolls, waits + np.where(after, travel(struck, a, t - late), 0)[:, None] * line


def accept(cam, scene, last_offset, closest):
    """Both balls stay in the image, large enough, the motion is visible, and the last hit (last_offset) moves the ball
    by more than 1.3 radii in the image. The balls are never closer than "closest" in the image; along the view they
    must overlap at the contact, so we only look at the last image seen. Gives the mean radius in pixels, or None."""
    r, motion = scene["r"], scene["motion"]  # (offsets, times, rolls or waits, 3)
    along = scene["kind"] == "along_view"
    if (
        cam.place[2] < 0.6
        or not blind(cam, r, scene["u"], scene["side"], 0.0, False, (0.2, 3.0) if along else (0.8, 1.2))
        or not (along or balls_apart(cam, r, scene["u"], scene["side"]))
    ):
        return None
    q, z = cam.pixels(motion)
    radii = cam.focal * r / z
    mean = radii.mean()
    if (
        radii.min() < 6
        or q.min() < mean
        or q.max() > SIZE - mean
        or np.linalg.norm(q[0, SEEN - 1, 0] - q[0, SEEN - 2, 0]) < 2.5
    ):
        return None
    apart = np.linalg.norm(q[:, :, 0] - q[:, :, 1], axis=-1) / radii.mean(-1)
    if (apart[:, SEEN - 1] if along else apart).min() < closest:
        return None
    k = scene["offsets"].index(last_offset)
    moved = np.linalg.norm(q[k, -2:, 1].mean(0) - q[k, SEEN - 1, 1]) / mean
    return mean if moved >= 1.3 else None


def two_heights(g, scene):
    """Two cameras that differ only by their height: 26 to 34 degrees, 52 to 62 degrees."""
    r, u = scene["r"], scene["u"]
    turn = [0, 180] if scene["kind"] == "along_view" else [-90, 90]
    azimuth = np.degrees(np.arctan2(u[1], u[0])) + g.choice(turn) + g.uniform(-20, 20)
    fov, zoom, x, y = g.uniform(34, 50), g.uniform(7, 11.5), *g.uniform(-SIZE / 4, SIZE / 4, 2)
    centre, cameras = np.array([*(2 * r * u), r]), []
    for tilt in (g.uniform(26, 34), g.uniform(52, 62)):
        c = Camera(centre, azimuth, -tilt, 1.0, fov)
        distance = c.focal * r / zoom
        cameras.append(Camera(centre - (x * c.right - y * c.up) * distance / c.focal, azimuth, -tilt, distance, fov))
    return cameras


def overlap(cam, scene, offset):
    """Shortest distance between the two balls in the image during the second to imagine, in radii."""
    q, z = cam.pixels(scene["motion"][scene["offsets"].index(offset), SEEN:])
    return (np.linalg.norm(q[:, 0] - q[:, 1], axis=-1) / (cam.focal * scene["r"] / z).mean(-1)).min()


def is_clear(cam, o, points, r):
    """Seen from the second camera, does the object stay away from the paths?"""
    s, z = cam.pixels(np.array([[*o["place"][:2], h] for h in np.linspace(0, 2 * o["half"][2], 5)]))
    q, depth = cam.pixels(points)
    room = np.linalg.norm(q[:, None] - s[None], axis=-1).min()
    return z.min() > 1 and room > (cam.focal * r / np.maximum(depth, 1)).max() + cam.focal * o["size"] / z.min() + 3


def draw_near_misses(kind, i):
    g = np.random.default_rng([*SEEDS[kind], i])
    for _ in range(400000):
        r = g.uniform(0.26, 0.36)
        _, u, side = draw_direction(g)
        v, a, gap = g.uniform(2.4, 3.8), g.uniform(0.3, 1.2), g.uniform(0.8, 1.2) * r
        way, yellow_rolls = int(g.choice([-1, 1])), bool(g.integers(2))
        if kind == "along_view":
            gap = g.uniform(2.0, 3.0) * r
        start = (np.sqrt(v * v + 2 * a * gap) - v) / a
        flat = [one_pass(v, a, start, d, r, way) for d in OFFSETS[kind]]
        place = lambda m: on_floor(m[:, :1] * u + m[:, 1:] * side, r)
        scene = dict(
            i=i,
            kind=kind,
            r=r,
            u=u,
            side=side,
            way=way,
            yellow_rolls=yellow_rolls,
            offsets=OFFSETS[kind],
            motion=np.stack([np.stack([place(x), place(y)], 1) for x, y in flat]),
        )
        if kind == "one_camera":
            cameras = [draw_camera(g, r, [*(2 * r * u + way * g.uniform(0, 3.3) * r * side), r])]
        else:
            cameras = two_heights(g, scene)
        last_offset, closest = dict(one_camera=(1.9, 1.5), two_cameras=(1.8, 0.0), along_view=(1.9, 1.9))[kind]
        radius = [accept(c, scene, last_offset, closest) for c in cameras]
        if None in radius:
            continue
        if kind == "two_cameras":  # three misses: the balls overlap in the low image, never in the high one
            low, high = ([overlap(c, scene, d) for d in (2.4, 2.8, 3.2)] for c in cameras)
            if low[0] > 1.3 or low[2] > 1.6 or min(high) < 2.0:
                continue
        points, cam = fan(r, u, side), cameras[0]
        back = draw_background(
            g, cam, [*(2 * r * u), r], r, points, r, cam.focal * r / np.maximum(cam.pixels(points)[1], 1)
        )
        if len(cameras) == 2:
            back["objects"] = [o for o in back["objects"] if is_clear(cameras[1], o, points, r)]
        return scene | dict(cameras=cameras, radius_px=radius, background=back)
    raise RuntimeError("no scene")


def draw_films(scene):
    """(cameras, offsets, 16 images, size, size, 3). The light is set once, for the first camera."""
    import render

    colours = [1, 0] if scene["yellow_rolls"] else [0, 1]  # the red ball comes first in render.py
    motion, first = scene["motion"][:, :, colours], scene | dict(camera=scene["cameras"][0])
    render.set_light(first, motion[0, SEEN - 1 : SEEN])
    return np.stack([[render.draw(scene | dict(camera=c), places) for places in motion] for c in scene["cameras"]])


def films(kind, n):
    from make_films import save
    from render import check_version, pack

    check_version()
    start, scenes = time.time(), []
    for i in range(int(n)):
        scene = draw_near_misses(kind, i)
        scenes.append(scene | dict(images=[pack(x) for x in draw_films(scene)]))
    save(scenes, f"{HERE}/data/test/near_misses_{kind}.pkl", start)


# ---------------------------------------------------------------- what the networks imagine
def find(kind, networks):
    """Strongest spot of each ball in the imagined images: (scene, camera, offset, 8 images, rolls or waits, (x, y,
    strength)). And "seen": centre of each ball in the 8 images seen, read in the vectors of the encoder (for
    closest_film.py)."""
    import torch

    from decoder import Decoder
    from read_networks import find_centre, find_spots
    from render import unpack
    from vjepa2 import Imaginer

    imaginer, scenes = Imaginer(), pickle.load(open(f"{HERE}/data/test/near_misses_{kind}.pkl", "rb"))
    decoder, networks = Decoder(imaginer.device), networks.split(",")
    found, seen = {n: [] for n in ("truth", *networks)}, []

    def look(vectors, scene, radius, finer=False):
        x = torch.cat([decoder.draw(v[None])[0] for v in vectors]).float() / 255
        colours = ("yellow", "red") if scene["yellow_rolls"] else ("red", "yellow")
        places = [find_centre(x, c, radius) if finer else find_spots(x, c, 0.8 * radius, 1)[:, 0] for c in colours]
        return torch.stack(places, 1).reshape(len(vectors), FUTURE, 2, -1).cpu().numpy()

    for k, scene in enumerate(scenes):
        films = [unpack(p) for p in scene["images"]]
        encode = lambda x: torch.cat([imaginer.encode(x[b : b + 4]) for b in range(0, len(x), 4)])
        pasts = [encode(x[:, :SEEN]) for x in films]
        seen.append([look(v, scene, radius, finer=True) for v, radius in zip(pasts, scene["radius_px"])])
        for name in found:
            if name == "truth":
                vectors = [encode(x[:, SEEN:]) for x in films]
            else:
                imaginer.use(None if name == "published" else f"{HERE}/weights/{name}.pt")
                vectors = [torch.cat([imaginer.imagine(z[b : b + 4]) for b in range(0, len(z), 4)]) for z in pasts]
            found[name].append(np.stack([look(v, scene, radius) for v, radius in zip(vectors, scene["radius_px"])]))
        print(kind, k + 1, "of", len(scenes), flush=True)
    facts = {k: np.array([s[k] for s in scenes]) for k in ("i", "r", "u", "side", "way", "radius_px", "offsets")}
    facts["cameras"] = np.array(
        [[[*c.target, c.azimuth, c.elevation, c.distance, c.fov] for c in s["cameras"]] for s in scenes]
    )
    file = f"{READINGS}/near_misses_{kind}.npz"
    already = dict(np.load(file)) if os.path.exists(file) else {}
    new = facts | {"seen": np.array(seen)} | {f"balls/{n}": np.array(x) for n, x in found.items()}
    np.savez_compressed(file, **already | new)


# ---------------------------------------------------------------- the tables
def resting_places(data):
    """Where the ball at rest is, on the table: (scene, offset, 2)."""
    ahead, across = 2 * data["r"][:, None] * data["u"], (data["way"] * data["r"])[:, None] * data["side"]
    return ahead[:, None] + data["offsets"][:, :, None] * across[:, None]


def leaves(data, network):
    """For the ball at rest: does it leave? (scene, camera, offset), and its angle on the table, in degrees (nan if it
    does not leave)."""
    balls, truth, rest = data[f"balls/{network}"].astype(float), data["balls/truth"].astype(float), resting_places(data)
    balls = balls[:, :, :, -2:]
    seen = balls[..., 1, 2] / np.median(truth[..., 1, 2]) > VISIBLE  # scene, camera, offset, image
    weight = seen[..., None] + 1e-9
    place = (balls[..., 1, :2] * weight).sum(3) / weight.sum(3)  # mean of the images where it is visible
    left, angle = np.zeros(place.shape[:3], bool), np.full(place.shape[:3], np.nan)
    for k in range(len(place)):
        r, u, across = data["r"][k], data["u"][k], data["side"][k] * data["way"][k]
        for c, x in enumerate(data["cameras"][k]):
            cam = Camera(x[:3], *x[3:])
            start = cam.pixels(on_floor(rest[k], r))[0]
            left[k, c] = seen[k, c].any(-1) & (
                np.linalg.norm(place[k, c] - start, axis=-1) / data["radius_px"][k, c] >= 1
            )
            move = cam.on_table(place[k, c], r) - rest[k]
            angle[k, c] = np.where(left[k, c], np.degrees(np.arctan2(move @ across, move @ u)), np.nan)
    return left, angle


def decreasing(y):
    """The closest curve that never goes up: neighbours in the wrong order take their mean."""
    groups = [[v, 1] for v in y]
    k = 0
    while k < len(groups) - 1:
        (a, n), (b, m) = groups[k], groups[k + 1]
        if a < b - 1e-12:
            groups[k : k + 2] = [[(a * n + b * m) / (n + m), n + m]]
            k = max(k - 1, 0)
        else:
            k += 1
    return np.concatenate([[v] * n for v, n in groups])


def limit(offsets, share):
    """The offset where the share of balls that leave falls below one half."""
    y = decreasing(share)
    if y[0] < 0.5:
        return offsets[0]
    if y[-1] >= 0.5:
        return offsets[-1]
    k = np.flatnonzero(y >= 0.5)[-1]
    return offsets[k] + (y[k] - 0.5) / (y[k] - y[k + 1]) * (offsets[k + 1] - offsets[k])


def gaps_in_image(data, c, fine):
    """(scene, len(fine)): for these offsets, shortest distance in the image between the centre of the ball and the line
    of the other one, in radii."""
    result = []
    for k in range(len(data["r"])):
        cam, r, u = Camera(data["cameras"][k, c, :3], *data["cameras"][k, c, 3:]), data["r"][k], data["u"][k]
        line, z = cam.pixels(on_floor(np.linspace(-3, 8, 2201)[:, None] * u, r))
        centres = 2 * r * u + (fine * r * data["way"][k])[:, None] * data["side"][k]
        ball, depth = cam.pixels(on_floor(centres, r))
        radius = (cam.focal * r / z[None] + cam.focal * r / depth[:, None]) / 2
        distance = np.linalg.norm(line[None] - ball[:, None], axis=-1) / radius
        result.append(distance[:, z > 0.5].min(1))
    return np.array(result)


def with_interval(f, draws, digits=2):
    """f(numbers of the scenes) on all the scenes, and its 95 % interval over scenes drawn again at random. A draw where no
    ball leaves has no angle: it does not count."""
    values = [f(d) for d in draws]
    return [half_up(v, digits) for v in (f(np.arange(draws.shape[1])), *np.nanquantile(values, [0.025, 0.975]))]


def read():
    """All the tables."""
    warnings.filterwarnings("ignore", "All-NaN slice")  # see with_interval
    result, fine = {}, np.linspace(0, 6, 61)
    for kind, cameras in CAMERAS.items():
        data = dict(np.load(f"{READINGS}/near_misses_{kind}.npz"))
        offsets, n = data["offsets"][0], len(data["i"])
        draws = np.random.default_rng(0).integers(0, n, (4000, n))
        print(f"\n{kind}: {n} scenes, offsets {offsets.tolist()}")
        left = {}
        for network in (k[6:] for k in data if k.startswith("balls/")):
            left[network], angle = leaves(data, network)
            for c, camera in enumerate(cameras):
                share, gaps = left[network][:, c], gaps_in_image(data, c, fine)
                f = lambda k: limit(offsets, share[k].mean(0))
                in_image = lambda k: np.median([np.interp(f(k), fine, g) for g in gaps[k]])
                row = dict(
                    leaves=[int(half_up(100 * x)) for x in share.mean(0)],
                    limit=with_interval(f, draws),
                    limit_in_image=with_interval(in_image, draws[:1000]),
                )
                hits = [j for j, d in enumerate(offsets) if d < 2 and share[:, j].sum() > 5]
                row["angle"] = {
                    str(offsets[j]): with_interval(lambda k: np.nanmedian(angle[k, c, j]), draws[:1000], 1)
                    for j in hits
                }
                result[f"{kind}/{camera}/{network}"] = row
                show = lambda v: f"{v[0]:.2f} [{v[1]:.2f}; {v[2]:.2f}]"
                print(
                    f"{camera} camera, {network}: limit {show(row['limit'])} radii, in the image "
                    f"{show(row['limit_in_image'])}\n    leaves, % of films for each offset: {row['leaves']}\n"
                    f"    angle in degrees for each hit: { ({d: v[0] for d, v in row['angle'].items()}) }"
                )
        if len(cameras) == 2:
            for network in left:
                f = lambda k: np.subtract(*(limit(offsets, left[network][k, c].mean(0)) for c in (0, 1)))
                result[f"{kind}/low minus high/{network}"] = with_interval(f, draws)
                print(f"limit, low camera minus high camera, {network}: {show(with_interval(f, draws))} radii")
    result["true angle"] = {str(d): half_up(np.degrees(np.arcsin(d / 2)), 1) for d in OFFSETS["one_camera"] if d < 2}
    print("\ntrue angle in degrees for each hit:", result["true angle"])
    json.dump(result, open(OUTPUT, "w"), indent=1)


if __name__ == "__main__":
    dict(films=films, find=find, read=read)[sys.argv[1]](*sys.argv[2:])
