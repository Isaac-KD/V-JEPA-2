"""Draws the scenes: the balls, the obstacle, the camera and the background. The motion is an exact formula. No image is
made here (see render.py).

Every scene gives two situations with the same background: "hit" (something is in the way) and "miss" (the same thing
stands aside).
Each situation gives two films: in film 0 the red ball rolls, in film 1 the yellow ball rolls. Everything else is the
same.
The camera, the walls, the objects and the light never depend on what happens after the last image that is seen. One
exception: with a movable block, the objects also leave room for the place where the block stops.
"""

import colorsys
import json
import os

import numpy as np

FPS, SEEN, FUTURE, SIZE = 8, 8, 8, 256  # images per second, images seen, images to imagine, width of an image in pixels
TIMES = (np.arange(SEEN + FUTURE) - (SEEN - 1)) / FPS  # in seconds; 0 is the last image seen
SITUATIONS = ("hit", "miss")
BALL_BOUNCE, BLOCK_BOUNCE = 0.95, 0.9
SLOWEST, FASTEST = 0.9, 5.0  # speed of the ball at the contact, in metres per second
HERE = os.path.dirname(os.path.abspath(__file__))
TEXTURE_NAMES = json.load(open(f"{HERE}/textures.json"))

# hits between balls. The number is the random seed of the kind.
# In ball radii: offset, how far off-centre the hit is (0: head-on); gap, the free space between the balls in the last
# image. latest: the hit comes at most this many seconds after this image.
HITS = {
    "head_on": (60, {}),
    "angle_9_27": (68, dict(offset=(0.3, 0.9))),
    "angle_30_40": (69, dict(offset=(1.0, 1.3))),
    "bigger_balls": (62, dict(radius=(0.40, 0.50), camera_radius=0.31)),
    "camera_above": (66, dict(tilt=(80, 88))),
    "cube": (63, dict(cube=True)),
    "blue_ball": (64, dict(blue=True)),
    "training": (68, dict(offset=(0.0, 0.9), gap=(0.2, 3.0), latest=0.5)),  # hits from 0 to 27 degrees
    # the same films, except the distance between the line of the ball and the ball that waits, in radii: up to 1.9 for a
    # hit, from 2.1 for a miss (up to 0.9 and from 2.35 in "training")
    "narrow_gap": (68, dict(offset=(0.0, 1.9), misses=(2.1, 3.3), gap=(0.2, 3.0), latest=0.5)),
    "for_probe": (68, dict(offset=(0.0, 0.9))),  # probe.py only
}


# ---------------------------------------------------------------- motion
def travel(v, a, t):
    """Distance after t seconds for a ball that starts at speed v and slows down by a."""
    v = max(v, 0.0)
    t = np.minimum(np.maximum(t, 0), v / a)
    return v * t - a * t * t / 2


def before(v, a, t):
    """Position before the contact (t < 0), measured back from the contact, where the speed is v."""
    t = np.minimum(t, 0)
    return v * t - a * t**2 / 2


def draw_speed(g, r, gap=(0.8, 1.2)):
    """Speed at the contact, friction, and time left before the contact.
    We draw the gap between the balls on the last image, not the time: otherwise a wide gap would mean a fast ball, and
    one image would be enough."""
    v, a, e = g.uniform(SLOWEST, FASTEST), g.uniform(0.3, 1.2), g.uniform(*gap) * r
    return v, a, (np.sqrt(v * v + 2 * a * e) - v) / a


def two_balls(v, a, contact, d, r, times=TIMES):
    """Both balls before and after a hit that is d metres off-centre. Axes: along the way of the first ball, then
    across."""
    n = np.array([np.sqrt(1 - (d / (2 * r)) ** 2), d / (2 * r)])  # the struck ball leaves along the line of the centres
    t = times - contact
    struck = (1 + BALL_BOUNCE) / 2 * v * n[0]
    rest = np.array([v, 0.0]) - struck * n
    speed = np.linalg.norm(rest)
    first = before(v, a, t)[:, None] * np.array([[1.0, 0.0]]) + travel(speed, a, t)[:, None] * rest / speed
    return first, 2 * r * n + travel(struck, a, t)[:, None] * n


def draw_direction(g):
    angle = g.uniform(0, 2 * np.pi)
    u = np.array([np.cos(angle), np.sin(angle)])
    return angle, u, np.array([-u[1], u[0]])


def on_floor(xy, r):
    return np.concatenate([xy, np.full((len(xy), 1), r)], 1)


def two_films(rolls, waits):
    """(2 films, times, [red, yellow], 3)."""
    return np.stack([np.stack([rolls, waits], 1), np.stack([waits, rolls], 1)])


# ---------------------------------------------------------------- camera
class Camera:
    def __init__(self, target, azimuth, elevation, distance, fov):
        self.target, self.azimuth, self.elevation, self.distance, self.fov = (
            np.asarray(target, float),
            azimuth,
            elevation,
            distance,
            fov,
        )
        a, e = np.radians(azimuth), np.radians(elevation)
        self.forward = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        self.right = np.array([np.sin(a), -np.cos(a), 0])
        self.up = np.cross(self.right, self.forward)
        self.place = self.target - distance * self.forward
        self.focal = SIZE / 2 / np.tan(np.radians(fov) / 2)

    def pixels(self, points):
        """Places in the image, and depths."""
        d = np.asarray(points, float) - self.place
        z = d @ self.forward
        return np.stack(
            [SIZE / 2 + self.focal * (d @ self.right) / z, SIZE / 2 - self.focal * (d @ self.up) / z], -1
        ), z

    def on_plane(self, x, y, point, normal):
        """The point of a plane that is seen at pixel (x, y)."""
        d = (
            self.forward * self.focal
            + np.multiply.outer(np.asarray(x, float) - SIZE / 2, self.right)
            - np.multiply.outer(np.asarray(y, float) - SIZE / 2, self.up)
        )
        d = d / np.linalg.norm(d, axis=-1, keepdims=True)
        return self.place + d * (((np.asarray(point) - self.place) @ normal) / (d @ normal))[..., None]

    def on_table(self, xy, r):
        """From pixels to metres on the table, for the centre of a ball of radius r."""
        return self.on_plane(xy[..., 0], xy[..., 1], [0, 0, r], np.array([0, 0, 1.0]))[..., :2]


def draw_camera(g, r, centre, tilt=(26, 62)):
    """The aim falls anywhere in the central half of the image, with a random zoom."""
    c = Camera(centre, g.uniform(0, 360), -g.uniform(*tilt), 1.0, g.uniform(34, 50))
    distance = c.focal * r / g.uniform(7, 11.5)
    x, y = g.uniform(-SIZE / 4, SIZE / 4, 2)
    return Camera(
        np.asarray(centre) - (x * c.right - y * c.up) * distance / c.focal, c.azimuth, c.elevation, distance, c.fov
    )


def blind(cam, r, u, side, d, test, gap):
    """Is this camera fine for every speed and both sides, and not only for the true film? In a test, the fastest ball
    must stay in the image, whatever happens."""
    e = 0.8 * r
    contact = (np.sqrt(FASTEST**2 + 0.6 * e) - FASTEST) / 0.3
    # from the first image seen, 7/8 second before the last one, with the smallest braking (0.3)
    p = [np.array([[-FASTEST * 7 / 8 - 0.3 * 0.49 - max(gap[1], 1.2) * r, 0.0], [2 * r, 0.0]])]
    if test:
        p += [np.array([[0.99 * FASTEST, 0.0]])] + [
            x for s in (-1, 1) for x in two_balls(FASTEST, 0.3, contact, s * abs(d), r)
        ]
    p = np.concatenate(p)
    x = cam.pixels(on_floor(p[:, :1] * u + p[:, 1:] * side, r))[0]
    margin = cam.focal * r / cam.distance
    return x.min() > margin and x.max() < SIZE - margin


def balls_apart(cam, r, u, side):
    """At the contact, no ball hides the other, whatever the offset: the view does not tell the side of the hit."""
    s = np.linspace(-1.3, 1.3, 9) / 2
    n = np.sqrt(1 - s**2)[:, None] * u + s[:, None] * side
    q, z = cam.pixels(np.concatenate([[[0, 0, r]], on_floor(2 * r * n, r)]))
    return np.linalg.norm(q[1:] - q[0], axis=1).min() > 1.6 * cam.focal * r / z[0]


def fan(r, u, side, misses=(2.35, 3.3)):
    """Every place a ball could reach, at any speed and in any direction. Walls and objects stay out of this fan."""
    asides = np.linspace(*misses, 4) if misses[1] - misses[0] > 1 else misses
    p = [-s * u for s in np.arange(0, FASTEST * 1.3, 0.3)] + [
        2 * r * u + c * b * r * side for c in (-1, 1) for b in (0, *asides)
    ]
    for angle in np.radians(np.arange(-75, 76, 7.5)):
        p += [
            s * (np.cos(angle) * u + np.sin(angle) * side)
            for s in np.arange(0.3, (FASTEST if abs(angle) < 0.8 else 0.7 * FASTEST) + 0.3, 0.3)
        ]
    return on_floor(np.array(p), r)


# ---------------------------------------------------------------- background
OBJECT_COLOURS = [
    "0.15 0.35 0.75",
    "0.1 0.55 0.3",
    "0.45 0.45 0.48",
    "0.35 0.22 0.12",
    "0.9 0.9 0.88",
    "0.42 0.2 0.55",
    "0.1 0.5 0.55",
    "0.12 0.12 0.14",
    "0.55 0.75 0.9",
]
BLUISH = ("0.15 0.35 0.75", "0.55 0.75 0.9", "0.1 0.5 0.55")


def textures(kind, training):
    """Photos of floors or walls. One in four is never used to train the predictor (our small decoder has seen them
    all)."""
    names = sorted(n for n in TEXTURE_NAMES if n.startswith(kind))
    return [n for k, n in enumerate(names) if k % 4 != 3] if training else names


def draw_background(g, cam, target, target_size, points, r, radii_px, training=False):
    """Floor, walls, light, and up to four objects that stand far from the paths and never in front of them."""
    ahead = cam.forward[:2] / np.linalg.norm(cam.forward[:2])
    turn = np.radians(g.uniform(-30, 30))
    n1 = -np.array(
        [ahead[0] * np.cos(turn) - ahead[1] * np.sin(turn), ahead[0] * np.sin(turn) + ahead[1] * np.cos(turn)]
    )
    floor = np.concatenate([points[:, :2], [target[:2]]])
    wall1 = -n1 * ((floor @ -n1).max() + g.uniform(1.0, 4.0))
    n2 = g.choice([-1, 1]) * np.array([-n1[1], n1[0]])
    wall2 = -n2 * ((floor @ -n2).max() + g.uniform(1.2, 5.0))
    seen, target_px = cam.pixels(points)[0], cam.pixels(np.array(target)[None])[0][0]
    objects = []
    for _ in range(g.integers(0, 5)):
        for _ in range(40):
            half, height, shape = (
                g.uniform(0.18, 0.55),
                g.uniform(0.25, 1.3),
                str(g.choice(["cylinder", "box", "sphere"])),
            )
            height = 2 * half if shape == "sphere" else height
            x, size = floor.mean(0) + g.uniform(-4.5, 4.5, 2), half * 1.42
            too_close = (
                np.linalg.norm(floor - x, axis=1).min() < r + size + 0.25
                or np.linalg.norm(x - np.array(target[:2])) < target_size + size + 0.3
                or any(np.linalg.norm(x - np.array(o["place"][:2])) < size + o["size"] + 0.1 for o in objects)
                or (x - wall1) @ n1 < size + 0.1
                or (x - wall2) @ n2 < size + 0.1
            )
            if too_close:
                continue
            s, z = cam.pixels(np.array([[x[0], x[1], h] for h in np.linspace(0, height, 5)]))
            if z.min() < 1:
                continue
            room = min(
                np.linalg.norm(seen[:, None] - s[None], axis=-1).min() - radii_px.max(),
                np.linalg.norm(s - target_px, axis=1).min() - cam.focal * target_size / z.min(),
            )
            if room < cam.focal * size / z.min() + 3 or not (0 < s[:, 0].mean() < SIZE and -20 < s[:, 1].mean() < SIZE):
                continue
            objects.append(
                dict(
                    shape=shape,
                    half=[half, half, height / 2],
                    place=[*x, height / 2],
                    angle=g.uniform(0, np.pi),
                    colour=str(g.choice(OBJECT_COLOURS)),
                    size=size,
                )
            )
            break
    around, height = g.uniform(0, 2 * np.pi), np.radians(g.uniform(48, 78))
    colour = lambda *ranges: " ".join(f"{g.uniform(*x):.3f}" for x in ranges)
    sky = lambda *ranges: " ".join(f"{g.uniform(*x):.2f}" for x in ranges)
    return dict(
        floor=str(g.choice(textures("floor", training))),
        walls=[str(x) for x in g.choice(textures("wall", training), 2)],
        floor_repeat=g.uniform(0.25, 0.6),
        wall_repeat=g.uniform(0.25, 0.5),
        wall_places=[(wall1.tolist(), n1.tolist()), (wall2.tolist(), n2.tolist())],
        wall_height=g.uniform(2.2, 5),
        objects=objects,
        sun=[-np.cos(height) * np.cos(around), -np.cos(height) * np.sin(around), -np.sin(height)],
        sun_light=g.uniform(0.45, 0.8),
        front_light=g.uniform(0.1, 0.3),
        ambient=g.uniform(0.2, 0.38),
        sky=[sky((0.5, 0.9), (0.6, 0.9), (0.75, 1)), sky((0.2, 0.5), (0.3, 0.6), (0.5, 0.8))],
        centre=floor.mean(0).tolist(),
        red=colour((0.78, 0.95), (0.03, 0.12), (0.03, 0.1)),
        yellow=colour((0.92, 1), (0.76, 0.86), (0.02, 0.12)),
        shine=g.uniform(0, 0.5),
    )


# ---------------------------------------------------------------- what makes a scene acceptable
def closest(px):
    return min(np.linalg.norm(x[:, :, 0] - x[:, :, 1], axis=-1).min() for x in px.values())


def inside(px, margin, images=slice(None)):
    return all(x[:, images].min() > margin and x[:, images].max() < SIZE - margin for x in px.values())


def last_step(px):
    """How far the rolling ball moves between the last two images seen, in pixels."""
    return np.linalg.norm(px["miss"][0, SEEN - 1, 0] - px["miss"][0, SEEN - 2, 0])


def radii(cam, r, motion):
    return cam.focal * r / cam.pixels(np.concatenate([x.reshape(-1, 3) for x in motion.values()]))[1]


# ---------------------------------------------------------------- a ball hits a ball
def play(r, u, side, v, a, contact, offset, aside, times=TIMES):
    """The motion of a scene of draw_hit at these times: {situation: (2 films, times, 2 balls, 3)}. offset, aside: in
    metres."""
    place = lambda m: on_floor(m[:, :1] * u + m[:, 1:] * side, r)
    first, struck = two_balls(v, a, contact, offset, r, times)
    t = times - contact
    straight = (before(v, a, t) + travel(v, a, t))[:, None] * np.array([[1.0, 0.0]])
    return dict(
        hit=two_films(place(first), place(struck)),
        miss=two_films(place(straight), place(np.tile([[2 * r, aside]], (len(t), 1)))),
    )


def draw_hit(seed, i, test="head_on", training=False, **changes):
    """A ball rolls towards a ball at rest. In a test, both balls stay in the image to the end, so that we can measure
    them. changes: settings that replace those of HITS."""
    number, own = HITS[test]
    o = (
        dict(
            offset=None,
            misses=(2.35, 3.3),
            radius=(0.26, 0.36),
            camera_radius=None,
            tilt=(26, 62),
            cube=False,
            blue=False,
            gap=(0.8, 1.2),
            latest=None,
        )
        | own
        | changes
    )
    g = np.random.default_rng([seed, number, i, 1])
    for _ in range(20000):
        r = g.uniform(*o["radius"])
        angle, u, side = draw_direction(g)
        v, a, contact = draw_speed(g, r, o["gap"])
        d = g.choice([-1, 1]) * g.uniform(*o["offset"]) * r if o["offset"] else 0.0
        if o["latest"] and contact > o["latest"]:
            continue  # the hit must leave time to see what follows
        aside = g.choice([-1, 1]) * g.uniform(*o["misses"]) * r
        cam = draw_camera(g, o["camera_radius"] or r, [*(2 * r * u + g.choice([0, 1]) * aside * side), r], o["tilt"])
        if (
            cam.place[2] < 0.6
            or not blind(cam, r, u, side, d, not training, o["gap"])
            or not balls_apart(cam, r, u, side)
        ):
            continue
        motion = play(r, u, side, v, a, contact, d, aside)
        px = {k: cam.pixels(x)[0].astype(np.float32) for k, x in motion.items()}
        size = radii(cam, r, motion)
        if not inside(px, size.mean(), slice(0, SEEN)) or last_step(px) < 2.5:
            continue
        if not training and not (inside(px, size.mean()) and size.min() > 6 and closest(px) > 1.5 * size.mean()):
            continue
        points = fan(r, u, side, o["misses"])
        back = draw_background(
            g, cam, [*(2 * r * u), r], r, points, r, cam.focal * r / np.maximum(cam.pixels(points)[1], 1), training
        )
        if o["blue"]:
            back["yellow"] = " ".join(f"{g.uniform(*x):.3f}" for x in ((0.05, 0.15), (0.25, 0.4), (0.8, 0.95)))
            back["objects"] = [x for x in back["objects"] if x["colour"] not in BLUISH]
        scene = dict(
            i=i,
            seed=seed,
            test=test,
            r=r,
            u=u,
            side=side,
            v=v,
            a=a,
            contact=contact,
            offset=float(d / r),
            aside=aside,
            camera=cam,
            motion=motion,
            pixels=px,
            radius_px=float(size.mean()),
            background=back,
        )
        return scene | dict(cube_angle=float(angle)) if o["cube"] else scene
    raise RuntimeError("no scene")


def at_4_images_per_second(scene):
    """The same head-on scene, with one image every 0.25 second, as in the films V-JEPA 2 first learned on. The last
    image seen is the same. We only read the first second that follows (4 images): later, a ball may leave the image."""
    known = {k: scene[k] for k in ("r", "u", "side", "v", "a", "contact", "aside")}
    motion = play(**known, offset=scene["offset"] * scene["r"], times=2 * TIMES)
    pixels = {k: scene["camera"].pixels(x)[0].astype(np.float32) for k, x in motion.items()}
    return scene | dict(motion=motion, pixels=pixels)


def draw_three_heights(seed, i, close):
    """Training films with the camera at three heights, in equal parts. In two scenes of three, the ball crosses the
    image from side to side, to within 20 degrees. close: most hits and all misses are near the contact (2 radii)."""
    tilt, crosses = ((26, 38), (38, 50), (50, 62))[i % 3], (i // 9) % 3 < 2
    offset, misses = (0.0, 0.9), (2.35, 3.3)
    if close:
        offset, misses = (0.0, 1.6) if (i // 3) % 3 == 0 else (1.6, 1.9), (2.1, 2.4)
    for k in range(1000):
        scene = draw_hit(seed, i + 1000 * k, "training", True, offset=offset, misses=misses, tilt=tilt)
        view = scene["camera"].forward[:2]
        if not crosses or abs(view @ scene["u"]) < np.sin(np.radians(20)) * np.linalg.norm(view):
            return scene
    raise RuntimeError("no scene")


# ---------------------------------------------------------------- a ball hits a block
TEST_BLOCK_COLOURS = ["0.45 0.45 0.48", "0.35 0.22 0.12", "0.15 0.35 0.75", "0.1 0.55 0.3", "0.55 0.5 0.45"]
# none of the test
TRAINING_BLOCK_COLOURS = [
    "0.90 0.90 0.88",
    "0.08 0.08 0.09",
    "0.45 0.20 0.55",
    "0.05 0.45 0.50",
    "0.80 0.55 0.62",
    "0.08 0.10 0.32",
    "0.74 0.74 0.76",
]


def make_block(centre, depth, half_width, height, angle, colour=None):
    return dict(
        shape="box",
        half=[depth / 2, half_width, height / 2],
        place=[*centre, height / 2],
        angle=float(angle),
        colour=colour,
        size=float(np.hypot(depth / 2, half_width)),
    )


def hides_a_ball(cam, block, points, along, across, r, slide=0.0):
    """Does the block stand between the camera and a ball? slide: how far the block has moved, for each point."""
    s = np.linspace(0, 0.97, 80)[:, None, None]
    q = cam.place + s * (points + np.array([0, 0, -0.5 * r]) - cam.place) - np.array(block["place"]) - slide
    half = block["half"]
    return bool(
        (
            (np.abs(q[..., :2] @ along) < half[0] + 0.5 * r)
            & (np.abs(q[..., :2] @ across) < half[1] + 0.5 * r)
            & (np.abs(q[..., 2]) < half[2])
        ).any()
    )


def corners(blocks, along, across):
    return np.array(
        [
            [*(np.array(b["place"][:2]) + x * b["half"][0] * along + y * b["half"][1] * across), z]
            for b in blocks
            for x in (-1, 1)
            for y in (-1, 1)
            for z in (0, 2 * b["half"][2])
        ]
    )


def finish_block_scene(g, scene, blocks, half_width, points, colours, training):
    """Background and colour of the block, once the scene is accepted."""
    cam, r = scene["camera"], scene["r"]
    back = draw_background(
        g,
        cam,
        blocks["hit"]["place"],
        2.2 * half_width,
        points,
        r,
        cam.focal * r / np.maximum(cam.pixels(points)[1], 1),
        training,
    )
    colour = str(g.choice(colours))
    return scene | dict(background=back, block={k: dict(b, colour=colour) for k, b in blocks.items()})


def draw_block(seed, i):
    """The test: the block faces the ball, which comes straight back. The other ball waits aside and never moves."""
    g = np.random.default_rng([seed, 67, i, 1])
    for _ in range(20000):
        r = g.uniform(0.26, 0.36)
        angle, u, side = draw_direction(g)
        v, a, contact = draw_speed(g, r)
        half_width, depth, height = g.uniform(2.5, 4) * r, g.uniform(0.4, 0.8), g.uniform(1.5, 2.6) * r
        way, t = g.choice([-1, 1]), TIMES - contact
        cam = draw_camera(g, r, [0, 0, r], (30, 62))
        shift = dict(hit=0.0, miss=-way * (half_width + g.uniform(1.4, 2.4) * r))
        other = g.uniform(-3, 3) * r * u + way * (half_width + g.uniform(1.6, 3) * r) * side
        rolls = dict(hit=before(v, a, t) - travel(v * BLOCK_BOUNCE, a, t), miss=before(v, a, t) + travel(v, a, t))
        waits = np.tile(np.append(other, r), (len(t), 1))
        motion = {k: two_films(on_floor(rolls[k][:, None] * u, r), waits) for k in SITUATIONS}
        px = {k: cam.pixels(x)[0].astype(np.float32) for k, x in motion.items()}
        size = radii(cam, r, motion)
        if (
            cam.place[2] < 0.6
            or not blind(cam, r, u, side, 0.0, True, (0.8, 1.2))
            or size.min() < 6
            or not inside(px, size.mean())
            or last_step(px) < 2.5
            or closest(px) < 2 * size.mean()
        ):
            continue
        blocks = {
            k: make_block((r + depth / 2) * u + shift[k] * side, depth, half_width, height, angle) for k in SITUATIONS
        }
        if any(hides_a_ball(cam, blocks[k], motion[k][0].reshape(-1, 3), u, side, r) for k in SITUATIONS):
            continue
        points = np.concatenate(
            [
                fan(r, u, side) - np.array([*(2 * r * u), 0]),
                np.append(other, r)[None],
                corners(blocks.values(), u, side),
            ]
        )
        scene = dict(
            i=i,
            seed=seed,
            test="block",
            r=r,
            u=u,
            side=side,
            v=v,
            a=a,
            contact=contact,
            aside=float(shift["miss"]),
            camera=cam,
            motion=motion,
            pixels=px,
            radius_px=float(size.mean()),
        )
        return finish_block_scene(g, scene, blocks, half_width, points, TEST_BLOCK_COLOURS, False)
    raise RuntimeError("no scene")


def turned(w, a):
    return np.array([np.cos(a) * w[0] - np.sin(a) * w[1], np.sin(a) * w[0] + np.cos(a) * w[1]])


def draw_push(seed, i, attempt, v):
    """A movable block: 0.2 to 3 times the weight of the ball. They leave together and stop after 0.7 to 4 seconds.
    Gives how far they go after t seconds. It has its own random numbers: the other draws are the same for a fixed block
    and for a movable one."""
    g = np.random.default_rng([seed, 73, i, attempt])
    weight = np.exp(g.uniform(np.log(0.2), np.log(3)))
    together = v / (1 + weight)  # the momentum of the ball is now shared
    braking = together / np.exp(g.uniform(np.log(0.7), np.log(4)))
    return lambda t: travel(together, braking, t)


def draw_training_block(seed, i, movable=False, test=False):
    """Training: other sizes and other colours than in the test above, turned by up to 20 degrees, and the ball does not
    always hit the middle.
    The block is fixed, or movable: then the ball pushes it. test: new scenes of the same kind, where the balls stay in
    the image."""
    g = np.random.default_rng([seed, 71, i, 1])
    gap, latest = HITS["training"][1]["gap"], HITS["training"][1]["latest"]
    small_or_large = lambda small, large: g.uniform(*(small if g.random() < 0.5 else large))
    for attempt in range(20000):
        r = g.uniform(0.26, 0.36)
        angle, u, side = draw_direction(g)
        v, a, contact = draw_speed(g, r, gap)
        if contact > latest:
            continue
        half_width = small_or_large((1.6, 2.4), (4.1, 5.5)) * r
        depth = small_or_large((0.2, 0.38), (0.85, 1.2))
        height = small_or_large((1.1, 1.45), (2.7, 3.6)) * r
        tilt, way, s = np.radians(g.uniform(-20, 20)), g.choice([-1, 1]), g.uniform(-0.6, 0.6) * half_width
        into, along = turned(u, tilt), turned(side, tilt)
        half_seen = half_width * np.cos(tilt) + depth / 2 * abs(np.sin(tilt))
        centre = (r + depth / 2) * into + s * along
        aside = (centre @ u) * u - way * (half_seen + g.uniform(1.4, 2.4) * r) * side
        other = g.uniform(-3, 3) * r * u + way * (way * (centre @ side) + half_seen + g.uniform(1.6, 3) * r) * side
        # like light on a mirror, a little slower
        back = -BLOCK_BOUNCE * v * np.cos(tilt) * into - v * np.sin(tilt) * along
        speed = np.linalg.norm(back)
        path = dict(
            hit=lambda t: before(v, a, t)[:, None] * u + travel(speed, a, t)[:, None] * back / speed,
            miss=lambda t: (before(v, a, t) + travel(v, a, t))[:, None] * u,
        )
        fine, slide = np.linspace(TIMES[0], TIMES[-1], 160) - contact, np.zeros((len(TIMES), 3))
        if movable:
            push = draw_push(seed, i, attempt, v)
            path["hit"] = lambda t: (before(v, a, t) + push(t))[:, None] * u
            slide[:, :2] = push(TIMES - contact)[:, None] * u
            q = other - centre - push(fine)[:, None] * u  # the other ball, seen from the block
            to_block = np.hypot(
                np.maximum(np.abs(q @ into) - depth / 2, 0), np.maximum(np.abs(q @ along) - half_width, 0)
            )
            if to_block.min() < 1.3 * r:
                continue
        if min(np.linalg.norm(path[k](fine) - other, axis=1).min() for k in SITUATIONS) < 2.3 * r:
            continue  # the two balls never touch
        cam = draw_camera(g, r, [0, 0, r], (30, 62))
        if cam.place[2] < 0.6 or not blind(cam, r, u, side, 0.0, test, gap):
            continue
        motion = {
            k: two_films(on_floor(path[k](TIMES - contact), r), np.tile(np.append(other, r), (len(TIMES), 1)))
            for k in SITUATIONS
        }
        px = {k: cam.pixels(x)[0].astype(np.float32) for k, x in motion.items()}
        size = radii(cam, r, motion)
        if (
            not inside(px, size.mean(), slice(None) if test else slice(0, SEEN))
            or last_step(px) < 2.5
            or closest(px) < 1.5 * size.mean()
            or size.min() < 5
        ):
            continue
        blocks = dict(
            hit=make_block(centre, depth, half_width, height, angle + tilt),
            miss=make_block(aside, depth, half_width, height, angle + tilt),
        )
        if any(
            hides_a_ball(
                cam, blocks[k], motion[k][0].reshape(-1, 3), into, along, r, np.repeat(slide, 2, 0) if k == "hit" else 0
            )
            for k in SITUATIONS
        ):
            continue
        points = [
            fan(r, u, side) - np.array([*(2 * r * u), 0]),
            np.append(other, r)[None],
            corners(blocks.values(), into, along),
        ]
        points = np.concatenate(points + ([corners([blocks["hit"]], into, along) + slide[-1]] if movable else []))
        scene = dict(
            i=i,
            seed=seed,
            test="movable_block" if movable else "training_block",
            r=r,
            u=u,
            side=side,
            v=v,
            a=a,
            contact=contact,
            camera=cam,
            motion=motion,
            pixels=px,
            radius_px=float(size.mean()),
        )
        if movable:
            scene["slide"] = slide
        return finish_block_scene(g, scene, blocks, half_width, points, TRAINING_BLOCK_COLOURS, not test)
    raise RuntimeError("no scene")


# ---------------------------------------------------------------- training scenes
def not_blue(g):
    """Any colour but blue: no cyan, no blue, no purple. One in five is grey."""
    if g.random() < 0.2:
        return None, (g.uniform(0.05, 0.95),) * 3
    hue = g.uniform(315, 520) % 360
    return hue, colorsys.hsv_to_rgb(hue / 360, g.uniform(0.65, 1), g.uniform(0.55, 1))


def draw_training_colours(seed, i):
    """The same hits, with two balls of any two different colours but blue."""
    scene, g = draw_hit(seed, i, "training", True), np.random.default_rng([seed, 72, i])
    while True:
        (h1, c1), (h2, c2) = not_blue(g), not_blue(g)
        if h1 is None and h2 is None:
            different = abs(c1[0] - c2[0]) > 0.4
        else:
            different = h1 is None or h2 is None or min((h1 - h2) % 360, (h2 - h1) % 360) > 50
        if different:
            break
    scene["background"]["red"], scene["background"]["yellow"] = (" ".join(f"{x:.3f}" for x in c) for c in (c1, c2))
    return scene


# ---------------------------------------------------------------- the same scene with ten obstacles
OBSTACLES = [
    f"{shape}-{colour}-{other}"
    for other in ("alone", "ball_aside")
    for shape in ("ball", "cube", "block")
    for colour in ("ball_colour", "new_colour")
    if (shape, other) != ("ball", "ball_aside")
]


def draw_obstacles(seed, i):
    """A block scene, with a cube or a ball of the size of our balls that can stand in the place of the block. None if
    the cube would hide a ball."""
    s = draw_block(seed, i)
    r, u, side, block = s["r"], s["u"], s["side"], s["block"]
    # the same free space as for the block
    aside = np.sign(s["aside"]) * (r + abs(s["aside"]) - block["hit"]["half"][1])
    cube = {
        k: dict(
            shape="box",
            half=[r, r, r],
            place=[*(2 * r * u + d * side), r],
            angle=block["hit"]["angle"],
            size=float(np.hypot(r, r)),
        )
        for k, d in (("hit", 0.0), ("miss", aside))
    }
    if any(hides_a_ball(s["camera"], cube[k], s["motion"][k][0].reshape(-1, 3), u, side, r) for k in SITUATIONS):
        return None
    return s | dict(
        obstacle=dict(block=block, cube=cube, ball={k: dict(o, shape="sphere", size=r) for k, o in cube.items()})
    )


# ---------------------------------------------------------------- films for the decoder: no physics at all
def fit_camera(points, r, azimuth, elevation, fov, fill):
    """A camera that sees all the points; together they fill this part of the image."""
    target, margin = (points.min(0) + points.max(0)) / 2, SIZE * (1 - fill) / 2
    for _ in range(3):
        near, far = 1.0, 60.0
        for _ in range(40):
            d = (near + far) / 2
            c = Camera(target, azimuth, elevation, d, fov)
            q, z = c.pixels(points)
            e = c.focal * r / np.maximum(z, 0.1)
            fits = (
                z.min() > 0.5
                and np.ptp(np.concatenate([q - e[:, None], q + e[:, None]]), axis=0).max() < SIZE - 2 * margin
            )
            near, far = (near, d) if fits else (d, far)
        c = Camera(target, azimuth, elevation, far, fov)
        q, z = c.pixels(points)
        b = (q.min(0) + q.max(0)) / 2 - SIZE / 2
        target = target + (b[0] * c.right - b[1] * c.up) * np.mean(z) / c.focal
    return Camera(target, azimuth, elevation, far, fov)


def draw_place(seed, i):
    """A table, a camera and a background for the decoder (four kinds: ordinary, bigger balls, camera above, slower
    balls)."""
    kind = i % 4
    g = np.random.default_rng([seed, (60, 62, 66, 65)[kind], i])
    for _ in range(5000):
        r = g.uniform(0.40, 0.50) if kind == 1 else g.uniform(0.26, 0.36)
        _, u, side = draw_direction(g)
        v, a = g.uniform(1.0, 2.0) if kind == 3 else g.uniform(2.2, 3.8), g.uniform(0.3, 1.2)
        contact, aside = g.uniform(0.08, 0.30), g.choice([-1, 1]) * g.uniform(2.35, 3.3) * r
        t = TIMES - contact
        stops, goes = before(v, a, t) + travel(v * (1 - BALL_BOUNCE) / 2, a, t), before(v, a, t) + travel(v, a, t)
        stays, leaves = np.full(len(t), 2 * r), 2 * r + travel(v * (1 + BALL_BOUNCE) / 2, a, t)
        place = lambda s, d: on_floor(s[:, None] * u + d * side, r)
        motion = dict(
            hit=two_films(place(stops, 0), place(leaves, 0)), miss=two_films(place(goes, 0), place(stays, aside))
        )
        points = np.concatenate(
            [
                x.reshape(-1, 3)
                for x in (
                    *motion.values(),
                    two_films(place(goes, 0), place(leaves, 0)),
                    two_films(place(goes, 0), place(leaves, aside)),
                )
            ]
        )
        cam = fit_camera(
            points,
            r,
            g.uniform(0, 360),
            -g.uniform(80, 88) if kind == 2 else -g.uniform(26, 62),
            g.uniform(34, 50),
            g.uniform(0.8, 0.93),
        )
        px = {k: cam.pixels(x)[0].astype(np.float32) for k, x in motion.items()}
        size = cam.focal * r / cam.pixels(points)[1]
        if (
            size.min() < 7
            or cam.place[2] < 0.6
            or last_step(px) < (3 if kind == 3 else 6)
            or closest(px) < 1.75 * size.mean()
        ):
            continue
        return dict(
            i=i,
            seed=seed,
            r=r,
            camera=cam,
            motion=motion,
            radius_px=float(size.mean()),
            background=draw_background(g, cam, [*(2 * r * u), r], r, points, r, size),
        )
    raise RuntimeError("no scene")


def draw_decoder_scene(seed, i, clips=4, whole=False):
    """Two balls that move at random and roll through each other: the decoder never sees a hit. scene["clips"]: (clips,
    8 images, 2 balls, 3), or 16 images if whole."""
    times, tries = np.arange(-SEEN if whole else 0, FUTURE) - FUTURE / 2, 2000 if whole else 500
    g, scene = np.random.default_rng([seed, 90, i]), draw_place(seed + 700000, i)
    cam, back, r, scene["clips"] = scene["camera"], scene["background"], scene["r"], []
    if i % 5 == 4:
        # a blue ball
        back["yellow"] = " ".join(f"{g.uniform(*x):.3f}" for x in ((0.05, 0.15), (0.25, 0.4), (0.8, 0.95)))
    outside = [0, 0, -5.0]
    for _ in range(clips):
        balls = []
        for _ in range(2):
            for _ in range(tries):
                height = r if g.random() < 0.8 else g.uniform(r, 2.2)
                speed, angle = 0 if g.random() < 0.3 else g.uniform(2, 15), g.uniform(0, 2 * np.pi)
                p = g.uniform(8, SIZE - 8, 2) + np.outer(times, [speed * np.cos(angle), speed * np.sin(angle)])
                q = cam.on_plane(p[:, 0], p[:, 1], np.array([0, 0, height]), np.array([0, 0, 1.0]))
                if ((q - cam.place) @ cam.forward).min() < 1:
                    continue
                in_wall = any(
                    ((q[:, :2] - np.array(m)[:2]) @ np.array(n)[:2]).min() < r + 0.02 for m, n in back["wall_places"]
                )
                if not in_wall and not any(
                    np.linalg.norm(q[:, :2] - np.array(o["place"][:2]), axis=1).min() < r + o["size"]
                    for o in back["objects"]
                ):
                    break
            else:
                q = np.tile(outside, (len(times), 1))
            balls.append(q)
        if g.random() < 0.15:
            balls[g.integers(2)][:] = outside  # sometimes one ball only
        scene["clips"].append(np.stack(balls, 1))
    return scene
