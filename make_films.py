"""Makes the films. Every scene is drawn from its seed and its number: the same command always gives the same scenes.

python make_films.py test NAME NUMBER
    a test: head_on, angle_9_27, angle_30_40, bigger_balls, camera_above, cube, blue_ball, block or movable_block;
    head_on_4fps: the scenes of head_on, with 4 images per second instead of 8
    -> data/test/NAME.pkl
python make_films.py obstacles NUMBER
    the same scenes with ten obstacles -> data/test/obstacle_*.pkl
python make_films.py training SEED NUMBER
    training films -> data/training/SEED.pkl
    SEED: hits 40000 to 40023, blocks 50000 to 50003, movable blocks 54000 to 54003, new colours 60000 to 60002,
    hits and misses closer to the contact 42000 to 42023, the same with three camera heights 43000 to 43023,
    three camera heights alone 44000 to 44023, the hits of 40000 to 40023 with balls of random colours 62000 to 62023;
    for probe.py, head-on hits 10000 to 10002 and off-centre hits 30000 to 30002
python make_films.py decoder SEED NUMBER
    balls that move at random, for the decoder -> data/decoder/SEED.pkl
python make_films.py decoder SEED NUMBER whole
    the same with 16 images, for the target of Meta -> data/decoder_whole/SEED.pkl"""

import os
import pickle
import sys
import time

import numpy as np

import render
from scenes import (
    HERE,
    OBSTACLES,
    SEEN,
    SITUATIONS,
    at_4_images_per_second,
    draw_block,
    draw_decoder_scene,
    draw_hit,
    draw_obstacles,
    draw_training_block,
    draw_three_heights,
    draw_training_colours,
)


def save(scenes, path, start):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pickle.dump(scenes, open(path, "wb"))
    print(
        f"{path}: {len(scenes)} scenes, {os.path.getsize(path) / 1e6:.0f} MB, {time.time() - start:.0f} s", flush=True
    )


def test(name, n):
    start, scenes = time.time(), []
    for i in range(n):
        if name == "block":
            scene = draw_block(0, i)
        elif name == "movable_block":
            scene = draw_training_block(57000, i, movable=True, test=True)
        elif name == "head_on_4fps":
            scene = at_4_images_per_second(draw_hit(0, i))
        else:
            scene = draw_hit(0, i, name)
        scenes.append(scene | dict(images=render.pack(render.film(scene))))
    save(scenes, f"{HERE}/data/test/{name}.pkl", start)


def obstacles(n, seed=54000):
    """Only the obstacle and the ball that waits change: the camera, the light and the motion are the same in the ten
    films."""
    start, scenes, i = time.time(), {name: [] for name in OBSTACLES}, -1
    while len(scenes[OBSTACLES[0]]) < n:
        i += 1
        scene = draw_obstacles(seed, i)
        if scene is None:
            continue
        back, first = scene["background"], scene["obstacle"]["block"]["hit"]
        with_block = render.with_object(scene, first)
        render.set_light(with_block, scene["motion"]["hit"][0, SEEN - 1 : SEEN])
        back |= {k: with_block["background"][k] for k in ("sun_light", "front_light", "ambient")}
        for name in OBSTACLES:
            shape, colour, other = name.split("-")
            images = []
            for situation in SITUATIONS:
                # film 0: the red ball rolls, so the "ball colour" of the obstacle is yellow; film 1: the opposite
                for f in (0, 1):
                    places = scene["motion"][situation][f].copy()
                    if other == "alone":
                        places[:, 1 - f, 2] = -40.0  # the other ball is under the floor
                    paint = (back["yellow"], back["red"])[f] if colour == "ball_colour" else first["colour"]
                    images.append(
                        render.draw(
                            render.with_object(scene, scene["obstacle"][shape][situation] | dict(colour=paint)), places
                        )
                    )
            kept = {k: v for k, v in scene.items() if k not in ("block", "obstacle")}
            scenes[name].append(
                kept
                | dict(
                    obstacle=scene["obstacle"][shape],
                    images=render.pack(np.stack(images).reshape(2, 2, *images[0].shape)),
                )
            )
    for name in OBSTACLES:
        save(scenes[name], f"{HERE}/data/test/obstacle_{name}.pkl", start)


def draw_training(seed, i):
    """The seed says what is in the films."""
    if seed < 30000:
        return draw_hit(seed, i, "head_on", training=True)  # for probe.py only
    if seed < 40000:
        return draw_hit(seed, i, "for_probe", training=True)
    if seed < 42000:
        return draw_hit(seed, i, "training", training=True)
    # the random numbers of 40000 to 40023: the same scenes with other hits, misses or cameras, unless a scene is
    # refused and drawn again
    if seed < 43000:
        return draw_hit(seed - 2000, i, "narrow_gap", training=True)
    if seed < 50000:
        return draw_three_heights(40000 + seed % 1000, i, close=seed < 44000)
    if seed < 54000:
        return draw_training_block(seed, i)
    if seed < 60000:
        return draw_training_block(seed - 4000, i, movable=True)  # in the same way, from 50000 to 50003
    if seed < 62000:
        return draw_training_colours(seed, i)
    return draw_training_colours(seed - 22000, i)  # the scenes of 40000 to 40023: only the two colours change


def training(seed, n):
    start, scenes = time.time(), []
    for i in range(n):
        scene = draw_training(seed, i)
        images = render.pack(render.film(scene))
        scenes.append({k: scene[k] for k in ("i", "seed", "pixels", "radius_px")} | dict(images=images))
    save(scenes, f"{HERE}/data/training/{seed}.pkl", start)


def decoder(seed, n, whole=""):
    start, scenes = time.time(), []
    for i in range(n):
        scene = draw_decoder_scene(seed, i, whole=bool(whole))
        render.set_light(scene, scene["motion"]["hit"][0, SEEN - 1 : SEEN])
        scenes.append(
            dict(i=i, images=render.pack(np.concatenate([render.draw(scene, clip) for clip in scene["clips"]])))
        )
    save(scenes, f"{HERE}/data/decoder{'_whole' if whole else ''}/{seed}.pkl", start)


if __name__ == "__main__":
    render.check_version()
    what, *values = sys.argv[1:]
    dict(test=test, obstacles=obstacles, training=training, decoder=decoder)[what](
        *(int(v) if v.isdigit() else v for v in values)
    )
