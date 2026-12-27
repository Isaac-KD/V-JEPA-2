"""Every number about the simulated films, from the places read by read_networks.py. A few seconds, no graphics card.

python tables.py              prints the tables and writes results/tables.json
python tables.py check        compares with the saved results/tables.json instead of writing it

In place: the centre of each imagined ball falls inside the true ball, and the ball is visible, from 0.6 to 1 second
after the last image seen. Both balls must be in place, except in the table "one ball".
A quarter of a second: does the rolling ball go on as if nothing was in its way? Only films where the struck ball has
already left. Our films have 8 images per second; V-JEPA 2 first learned on 4, so we also show the same scenes at 4.
Angle: direction of the struck ball after one second, on the table, from the path of the rolling ball.
Rolls through: one second after the last image, a spot in the colour of the rolling ball is past the obstacle, and none
is left in front of it.
64 [59; 70] is the value and its 95 % interval, found by drawing the scenes again at random."""

import json
import sys

import numpy as np

from scenes import FUTURE, HERE, OBSTACLES, SEEN, Camera, draw_block, draw_hit

READINGS, OUTPUT = f"{HERE}/results/readings", f"{HERE}/results/tables.json"
NETWORKS = (
    "published",
    "no_hits",
    "ball_hits",
    "ball_hits_2",
    "from_scratch",
    "paper_loss",
    "half_the_films",
    "narrow_gap",
    "three_heights",
    "close_calls",
    "hits_and_cameras",
    "hits_and_cameras_2",
    "hits_longer",
    "hits_again",
    "hits_and_blocks",
    "hits_and_blocks_2",
    "movable_blocks",
    "movable_blocks_2",
)
# a ball is visible if its colour is at least 35 % as strong as in the true future, redrawn; with 20 % or
# 50 % instead, the score of ball_hits on head-on hits is 65 or 59 % (64 with 35 %)
VISIBLE = 0.35
ORDINARY_RADIUS = 0.31  # metres; the bigger balls are allowed the same error as the others
OUTCOMES = ("rolls through", "inside the obstacle", "one stays, one goes on", "stays in front", "gone")


def half_up(x, digits=0):
    """x with this number of digits. A half goes up; "round" of Python takes the closest even number."""
    return float(np.floor(float(x) * 10**digits + 0.5 + 1e-9)) / 10**digits


def cell(v):
    """A value and its interval as text, without decimals."""
    return "" if v is None else "{:.0f} [{:.0f}; {:.0f}]".format(*map(half_up, v))


def interval(x, draws=10000):
    """Mean over the scenes and 95 % interval, in percent. x: (scenes, ...)."""
    x = np.asarray(x, float).reshape(len(x), -1).mean(1)
    means = x[np.random.default_rng(0).integers(0, len(x), (draws, len(x)))].mean(1)
    return [half_up(100 * v, 2) for v in (x.mean(), *np.quantile(means, [0.025, 0.975]))]


def by_role(x):
    """(scene, situation, film, image, ball, ...): from (red, yellow) to (rolls, waits). In film 1 the yellow ball
    rolls."""
    x = x.astype(float)
    x[:, :, 1] = x[:, :, 1, :, ::-1].copy()
    return x


def each_ball(data, network, tolerance=1.0):
    """(scene, hit or miss, film, rolls or waits): is this ball visible and in place in the last four images? tolerance:
    the error allowed, in radii of the ball (one number, or one per scene)."""
    read, truth = by_role(data[f"balls/{network}"]), by_role(data["balls/truth"])
    strength = read[..., 2] / np.median(truth[..., 2], axis=(0, 1, 2, 3))
    error = np.linalg.norm(read[..., :2] - by_role(data["true"][:, :, :, SEEN:]), axis=-1)
    limit = np.broadcast_to(tolerance * data["radius_px"], len(error))[:, None, None, None, None]
    good = (strength > VISIBLE) & (error < limit)
    return good[:, :, :, FUTURE // 2 :].all(3)


def in_place(data, network, tolerance=1.0):
    """(scene, hit or miss, film): are both balls in place?"""
    return each_ball(data, network, tolerance).all(-1)


def as_if_nothing(data, network, shown="hit", images_per_second=8):
    """0.25 second after the last image, in the films where the struck ball has left: is the rolling ball where it would
    be without the hit?
    shown="miss": the network watches the same scenes without a hit, so this place is the right one."""
    true, read, truth = (
        by_role(data["true"]),
        by_role(data[f"balls/{network}"])[:, ("hit", "miss").index(shown)],
        by_role(data["balls/truth"])[:, :, :, :images_per_second],  # at most one second after the last image
    )
    image = images_per_second // 4 - 1
    radius = data["radius_px"][:, None]
    far = lambda a, b: np.linalg.norm(a - b, axis=-1) / radius
    left = far(true[:, 0, :, SEEN + image, 1], true[:, 0, :, SEEN - 1, 1]) > 1.5
    good = (far(read[:, :, image, 0, :2], true[:, 1, :, SEEN + image, 0]) < 1) & (
        read[:, :, image, 0, 2] / np.median(truth[..., 0, 2]) > VISIBLE
    )
    kept = left.any(1)
    good, left = (good & left)[kept].sum(1), left[kept].sum(1)
    draws = np.random.default_rng(0).integers(0, len(good), (4000, len(good)))
    return [
        half_up(100 * v, 2)
        for v in (good.sum() / left.sum(), *np.quantile(good[draws].sum(1) / left[draws].sum(1), [0.025, 0.975]))
    ]


def mean_angle(data, network):
    """True and imagined angle of the struck ball in degrees, mean over the films where it is visible and has moved."""
    true, read, truth = (
        by_role(data["true"])[:, 0],
        by_role(data[f"balls/{network}"])[:, 0],
        by_role(data["balls/truth"]),
    )
    visible = read[:, :, -2:, 1, 2].mean(-1) / np.median(truth[..., 1, 2]) > VISIBLE
    angles = []
    for k in range(len(true)):
        cam, axes = Camera(data["camera"][k][:3], *data["camera"][k][3:]), np.array([data["u"][k], data["side"][k]])
        for f in (0, 1):
            start = cam.on_table(true[k, f, SEEN - 1, 1][None], data["r"][k])[0]
            t, i = (
                axes @ (cam.on_table(xy.mean(0)[None], data["r"][k])[0] - start)
                for xy in (true[k, f, -2:, 1], read[k, f, -2:, 1, :2])
            )
            if visible[k, f] and np.linalg.norm(i) / data["r"][k] > 1.5:
                angles.append([np.degrees(np.arctan2(x[1], x[0])) for x in (t, i)])
    t, i = np.array(angles).T
    return [half_up(v, 1) for v in (np.abs(t).mean(), (np.sign(t) * i).mean())]


def outcome(before, inside, past):
    """What happened to the ball that rolls: is there a spot of its colour before the obstacle, inside it, past it?"""
    if before:
        return "one stays, one goes on" if inside or past else "stays in front"
    if past:
        return "rolls through"
    return "inside the obstacle" if inside else "gone"


def outcomes(data, network):
    """(scene, film): one of the OUTCOMES for each film where something is in the way, from the four strongest spots of
    the last image."""
    truth, spots, result = data["spots/truth"], data[f"spots/{network}"], []
    strength = [np.nanmedian(truth[:, f, :, f, 0, 2]) for f in (0, 1)]
    for k, spot in enumerate(spots):
        cam, r, row = Camera(data["camera"][k][:3], *data["camera"][k][3:]), data["r"][k], []
        for f in (0, 1):
            s = spot[f, -1, f].astype(float)
            d = (cam.on_table(s[:, :2], r) - data["middle"][k][f]) / r  # from the middle of the obstacle, in radii
            along, across, face = d @ data["u"][k], d @ data["side"][k], data["half_depth"][k] / r
            seen = (s[:, 2] / strength[f] > VISIBLE) & (np.abs(across) <= 3)
            where = along[seen]
            row.append(
                outcome(
                    before=(where < -face).any(),
                    inside=((where >= -face) & (where < face)).any(),
                    past=(where >= face).any(),
                )
            )
        result.append(row)
    return np.array(result)


def load(test):
    return np.load(f"{READINGS}/{test}.npz")


def names(data, kind):
    return [n for n in NETWORKS if f"{kind}/{n}" in data]


def table_in_place():
    table = {}
    for test in (
        "head_on",
        "angle_9_27",
        "angle_30_40",
        "bigger_balls",
        "camera_above",
        "cube",
        "blue_ball",
        "block",
        "movable_block",
    ):
        data = load(test)
        limit = ORDINARY_RADIUS / data["r"] if test == "bigger_balls" else 1.0
        good = {n: in_place(data, n, limit) for n in ("truth", *names(data, "balls"))}
        table[test] = {n: interval(g[:, 0]) for n, g in good.items()}
        if test == "head_on":
            table["head_on, no contact"] = {n: interval(g[:, 1]) for n, g in good.items()}
            table["head_on, half the error"] = {n: interval(in_place(data, n, 0.5)[:, 0]) for n in good}
            thirds = np.array_split(np.argsort(data["speed"]), 3)
            table["head_on, by speed"] = {n: [interval(g[third, 0])[0] for third in thirds] for n, g in good.items()}
        if test == "angle_9_27":
            wide = np.array([abs(draw_hit(0, i, test)["offset"]) >= 0.7 for i in data["i"]])  # 0.7 radius: 20 degrees
            table["angle_20_27"] = {n: interval(g[wide, 0]) for n, g in good.items()}
    return table


def table_outcomes():
    table, effects, through = {}, {}, {}
    for test in ("head_on", "block", *(f"obstacle_{o}" for o in OBSTACLES)):
        data = load(test)
        table[test] = {}
        for n in names(data, "spots"):
            o = outcomes(data, n)
            through[test.removeprefix("obstacle_"), n] = (o == "rolls through").mean(1)
            table[test][n] = dict(
                films=o.size,
                rolls_through=interval(o == "rolls through", 4000),
                counts={name: int((o == name).sum()) for name in OUTCOMES},
            )
    for n in NETWORKS[1:]:
        if (OBSTACLES[0], n) not in through:
            continue
        mean = lambda keep: np.mean([through[o, n] for o in OBSTACLES if keep(*o.split("-"))], 0)
        effects[n] = dict(
            size=interval(mean(lambda s, c, b: s == "block") - mean(lambda s, c, b: s == "cube"), 4000),
            colour=interval(
                mean(lambda s, c, b: s != "ball" and c == "new_colour")
                - mean(lambda s, c, b: s != "ball" and c == "ball_colour"),
                4000,
            ),
            shape=interval(
                mean(lambda s, c, b: s == "cube" and b == "alone") - mean(lambda s, c, b: s == "ball"), 4000
            ),
            ball_aside=interval(
                mean(lambda s, c, b: s != "ball" and b == "ball_aside")
                - mean(lambda s, c, b: s != "ball" and b == "alone"),
                4000,
            ),
        )
    return table, effects


def table_one_ball():
    """The scores of one ball only, as for the guess of guess.py: the struck ball, or the ball that comes back from the
    block."""
    struck, back = (
        lambda test, n: interval(each_ball(load(test), n)[:, 0, :, 1]),
        lambda n: interval(each_ball(load("block"), n)[:, 0, :, 0]),
    )
    table = {
        f"{test}, struck ball": {n: struck(test, n) for n in ("ball_hits", "ball_hits_2")}
        for test in ("head_on", "angle_30_40", "camera_above")
    }
    return table | {"block, ball that comes back": {n: back(n) for n in ("hits_and_blocks", "hits_and_blocks_2")}}


def table_meta_target():
    """The published predictor, read with the target of Meta: the whole film is encoded, then we keep the future. The
    decoder learned on this target too."""
    data = load("head_on_whole")
    both = {n: in_place(data, n) for n in ("truth", "published")}
    table = {n: {"head_on": interval(g[:, 0]), "head_on, no contact": interval(g[:, 1])} for n, g in both.items()}
    table["published"] |= {
        "quarter": as_if_nothing(data, "published"),
        "quarter, no contact": as_if_nothing(data, "published", "miss"),
    }
    return table


def time_before_contact():
    """Shortest and longest time between the last image seen and the contact, in the four main tests, in seconds."""
    draw = dict(
        head_on=draw_hit, angle_30_40=draw_hit, camera_above=draw_hit, block=lambda seed, i, test: draw_block(seed, i)
    )
    times = [draw[test](0, i, test)["contact"] for test in draw for i in load(test)["i"]]
    return [round(float(t), 3) for t in (min(times), max(times))]


def show(title, rows):
    """rows: {row: {column: [value, low, high] or a list of values}}"""
    columns = sorted({c: 0 for r in rows.values() for c in r}, key=lambda c: NETWORKS.index(c) if c in NETWORKS else -1)
    width = max(16, *(len(c) for c in columns)) + 2
    for some in (columns[:7], columns[7:]):  # at most seven columns side by side
        if some:
            print(f"\n{title}\n{'':32s}" + "".join(f"{c:>{width}s}" for c in some))
            for name, r in rows.items():
                print(f"{name:32s}" + "".join(f"{cell(r.get(c)) or '-':>{width}s}" for c in some))


def main(check=False):
    place = table_in_place()
    through, effects = table_outcomes()
    head_on, slower, wide = load("head_on"), load("head_on_4fps"), load("angle_30_40")
    quarter = {n: as_if_nothing(head_on, n) for n in names(head_on, "balls")}
    quarter_miss = {n: as_if_nothing(head_on, n, "miss") for n in names(head_on, "balls")}
    quarter["published, 4 images per second"] = as_if_nothing(slower, "published", images_per_second=4)
    quarter_miss["published, 4 images per second"] = as_if_nothing(slower, "published", "miss", 4)
    angle = {n: mean_angle(wide, n) for n in ("truth", "ball_hits", "ball_hits_2")}
    one_ball, meta, times = table_one_ball(), table_meta_target(), time_before_contact()
    new = dict(
        in_place=place,
        one_ball=one_ball,
        quarter=quarter,
        quarter_no_contact=quarter_miss,
        meta_target=meta,
        angle=angle,
        outcomes=through,
        effects=effects,
        time_before_contact=times,
    )
    show("Both balls in place, % of films", {k: v for k, v in place.items() if k != "head_on, by speed"})
    print(
        "\nHead-on hits: slow, middle and fast thirds of the balls, % in place\n   ",
        {n: [half_up(x) for x in v] for n, v in place["head_on, by speed"].items() if n in ("truth", "ball_hits")},
    )
    show("One ball only, % of films in place", one_ball)
    show(
        "0.25 second after the last image: the ball goes on as if nothing was in its way, % of films",
        {n: {"hit": quarter[n], "nothing in its way": quarter_miss[n]} for n in quarter},
    )
    show("The published predictor, read with the target of Meta, %", meta)
    print("\nTime between the last image seen and the contact, in seconds:", times)
    print(
        "\nAngles of 30 to 40 degrees, never shown: mean angle of the struck ball\n   ",
        {n: f"true {v[0]}, imagined {v[1]}" for n, v in angle.items()},
    )
    show(
        "The ball rolls through, % of films",
        {k.replace("obstacle_", ""): {n: v["rolls_through"] for n, v in r.items()} for k, r in through.items()},
    )
    show(
        "What makes the ball roll through, difference in points. size: block minus cube. colour: new colour minus the "
        "colour of the ball. shape: cube minus ball. ball_aside: another ball stands beside, minus nobody",
        effects,
    )
    if check:
        same = json.loads(json.dumps(new)) == json.load(open(OUTPUT))
        print("\nSame numbers as the saved results:", "yes" if same else "NO")
        return sys.exit(0 if same else 1)
    json.dump(new, open(OUTPUT, "w"), indent=1)


if __name__ == "__main__":
    main("check" in sys.argv)
