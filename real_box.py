"""Real objects that hit a light box: Physics 101 (Wu et al., BMVC 2016, http://phys101.csail.mit.edu). An object slides
down a ramp of 20 degrees and pushes a box. The camera is above; 25 images per second.
We show 8 images, the last one two images before the contact. The network receives them as if they were 8 images per
second, so the film is slowed down 3.1 times.

python real_box.py films
    takes the films we need from the official page (993 films, 0.5 GB)
python real_box.py follow
    finds the box, the object and the contact; keeps the films where they are clear
python real_box.py endings
    makes 22 possible endings of each film by cutting out the object and the box
python real_box.py measure
    distance from what each network imagines to each ending (graphics card; needs the weights of all NETWORKS)
python real_box.py read
    which ending is the closest? A few seconds, from results/real_box.npz"""

import glob
import io
import json
import os
import re
import sys
import urllib.request
import zipfile
from multiprocessing import Pool

import cv2
import numpy as np

from scenes import HERE
from tables import cell, half_up

URL, FOLDER, PLACES, DISTANCES = (
    "https://phys101.csail.mit.edu/data/phys101_v1.0.zip",
    f"{HERE}/data/physics101",
    f"{HERE}/data/physics101/places.json",
    f"{HERE}/results/real_box.npz",
)
# images seen; size of an image for the network; side of the square we cut in the film (1920 x 1080)
SEEN, SIZE, FRAME = 8, 256, 720
NETWORKS = (
    "published",
    "no_hits",
    "ball_hits",
    "ball_hits_2",
    "hits_and_blocks",
    "hits_and_blocks_2",
    "movable_blocks",
    "movable_blocks_2",
    "hits_again",
)

PUSH, BACK, TWO = (0.6, 0.3), (0.9, 0.45), ((0.9, 1), (0.9, 0.75), (0.45, 1), (0.45, 0.75))
ENDINGS = [  # name, and what we call it in the table
    ("the real film", None),
    *((f"goes on at {g}", "past the box") for g in (1, 0.75, 0.5)),
    ("stops at the box", "other"),
    *((f"comes back at {g}", "sent back") for g in BACK),
    ("disappears", "other"),
    ("does not move", "other"),
    *((f"pushes the box at {g}", "the box moves") for g in PUSH),
    *((f"stops, the box leaves at {g}", "the box moves") for g in (1, 0.5)),
    *((f"stops, a copy leaves at {g} in place of the box", "other") for g in (1, 0.5)),
    ("stops, the box stays, a copy leaves", "other"),
    *((f"splits in two at {g}", "other") for g in (1, 0.75, 0.5)),
    *((f"comes back at {g}, a copy goes on at {p}", "other") for g, p in TWO),
]
WITHOUT_BOX = 9  # when the box is erased, only the first endings make sense


# ---------------------------------------------------------------- the films
class RemoteFile(io.RawIOBase):
    """A file read from the web piece by piece: we take the films we need from a zip of 4.8 GB."""

    def __init__(self):
        self.position = 0
        self.size = int(
            urllib.request.urlopen(urllib.request.Request(URL, method="HEAD"), timeout=60).headers["Content-Length"]
        )

    seekable = readable = lambda self: True

    def tell(self):
        return self.position

    def seek(self, offset, start=0):
        self.position = (0, self.position, self.size)[start] + offset
        return self.position

    def readinto(self, buffer):
        if self.position >= self.size:
            return 0
        end = min(self.position + len(buffer), self.size) - 1
        data = urllib.request.urlopen(
            urllib.request.Request(URL, headers={"Range": f"bytes={self.position}-{end}"}), timeout=120
        ).read()
        buffer[: len(data)] = data
        self.position += len(data)
        return len(data)


def films():
    archive = zipfile.ZipFile(io.BufferedReader(RemoteFile(), 1 << 20))
    for i in archive.infolist():
        m = re.fullmatch(r"phys101/scenarios/ramp/([a-z_0-9]+)/(20_0[12])/([0-9]+)/Camera_2\.mp4", i.filename)
        f = m and f"{FOLDER}/{m[1]}/{m[2]}/{m[3]}.mp4"
        if f and not os.path.exists(f):
            os.makedirs(os.path.dirname(f), exist_ok=True)
            open(f, "wb").write(archive.read(i))
    print(len(glob.glob(f"{FOLDER}/*/*/*.mp4")), "films")


def read_film(path):
    video, images = cv2.VideoCapture(path), []
    while True:
        ok, image = video.read()
        if not ok:
            return np.stack(images)[..., ::-1]
        images.append(image)


# ---------------------------------------------------------------- where is the object, and when does it touch the box?
def difference(a, b):
    return np.abs(a.astype(np.float32) - np.asarray(b, np.float32)).max(-1)


def pieces(mask):
    """Connected pieces of a mask: image of the numbers, (left, top, width, height, area) of each, centres. Number 0 is
    the outside."""
    _, numbers, boxes, centres = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    return numbers, boxes, centres


def close_holes(mask):
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))


def find_box(image):
    """The end of the ramp (a black line) and the box just after it: left, top, width, height."""
    line = 300 + int(np.argmin(image[420:660, 300:700].astype(np.float32).mean((0, 2))))
    table = image[:, line + 14 : line + 420].astype(np.float32)
    _, boxes, centres = pieces(cv2.GaussianBlur(difference(table, np.median(table, 0, keepdims=True)), (0, 0), 2) > 22)
    good = [k for k in range(1, len(boxes)) if 3000 < boxes[k, 4] < 60000 and 250 < centres[k][1] < 830]
    if not good:
        return line, None
    k = max(good, key=lambda k: boxes[k, 4])
    return line, (int(boxes[k, 0]) + line + 14, *(int(v) for v in boxes[k, 1:4]))


def speed(front, last, line, n=7):
    """Speed of the front of the object at the last image, in pixels per image, from its last places. The place is not
    known on the black line."""
    t = np.array(
        [k for k in range(max(last - n + 1, 0), last + 1) if front[k] > 0 and not line - 14 <= front[k] <= line + 13]
    )
    y = np.asarray(front, float)
    if len(t) < 3:
        return float(front[last] - front[last - 2]) / 2
    a, v = np.polyfit(t - last, y[t], 2)[:2] if len(t) > 3 else (0, np.polyfit(t - last, y[t], 1)[0])
    return float(v) if 0 <= 2 * a <= 8 else float(np.polyfit(t[-3:] - last, y[t[-3:]], 1)[0])


def follow_one(path):
    """The places of one film, or the reason why we leave it out. Sizes are in pixels of the film (1920 x 1080), and
    differences between images in grey levels."""
    images = read_film(path)
    first = np.median(images[:3], 0).astype(np.uint8)
    line, box = find_box(first)
    e = dict(film=os.path.relpath(path, FOLDER), images=len(images))
    if box is None:
        return e | dict(out="no box found")
    x, y, w, h = box
    rows = slice(max(y - 90, 0), y + h + 90)
    ramp = np.median(first[rows, 300 : line - 25].reshape(-1, 3), 0)
    held = (difference(first[rows, : line - 15], ramp) > 30).sum(0) >= 6  # the object and the hand at the start
    start = int(np.max(np.nonzero(held)[0], initial=0)) + 12
    e |= dict(line=line, box=[x, y, w, h], start=start)
    if start > x - 200:
        return e | dict(out="the object starts too close to the box")
    moved = np.stack([difference(i[rows, start : x - 3], first[rows, start : x - 3]) for i in images]) > 35
    moved[:, :, max(line - 12 - start, 0) : max(line + 12 - start, 0)] = 0  # the black line shakes by one pixel
    # right side of the object
    front = np.array([np.max(np.nonzero(m.sum(0) >= 6)[0], initial=-1) for m in moved]) + start
    front = np.where(front < start, 0, front)
    half = np.s_[y : y + h, x + w // 2 : x + w + 8]
    pushed = np.array([difference(i[half], first[half]).mean() for i in images])
    touch = np.nonzero((front >= x - 10) | (pushed > max(8, 2.5 * np.median(pushed[:4]))))[0]
    if not len(touch):
        return e | dict(out="the object does not reach the box")
    contact, last = int(touch[0]), int(touch[0]) - 2
    e |= dict(contact=contact, front=[int(v) for v in front])
    if last < 4 or front[last - 3] == 0:
        return e | dict(out="less than four images of motion before the contact")
    if front[last] > x - 12:
        return e | dict(out="the contact is not clear")
    if last + 8 > len(images) - 1:
        return e | dict(out="the film stops too early after the contact")
    # last image with the whole object on the ramp
    cut = max([t for t in range(last - 3, last + 1) if 0 < front[t] <= line - 12], default=None)
    if cut is None:
        return e | dict(out="never whole on the ramp just before the contact")
    _, boxes, _ = pieces(close_holes(moved[cut]))
    if len(boxes) < 2:
        return e | dict(out="object lost")
    left, top, width, height, area = (int(v) for v in boxes[1 + int(np.argmax(boxes[1:, 4]))])
    top += rows.start
    v = speed(front, last, line)
    e |= dict(cut=cut, object=[left + start, top, width, height], speed=v)
    if min(width, height) < 24 or area < 500:
        return e | dict(out="object too small")
    if v < 20:
        return e | dict(out="object too slow")
    if abs(top + height / 2 - y - h / 2) > (height + h) / 2 - 12:
        return e | dict(out="the object passes beside the box")
    return e


def follow():
    with Pool(2) as pool:
        found = pool.map(follow_one, sorted(glob.glob(f"{FOLDER}/*/*/*.mp4")), chunksize=8)
    json.dump(found, open(PLACES, "w"), indent=0)
    kept = [e for e in found if "out" not in e]
    print(len(found), "films;", len(kept), "kept;", len({e["film"].split("/")[0] for e in kept}), "objects")


def chosen():
    """One film per object and per box: the first one that is clear."""
    first = {}
    for e in json.load(open(PLACES)):
        if "out" not in e:
            first.setdefault(tuple(e["film"].split("/")[:2]), e)
    return [first[k] for k in sorted(first)]


# ---------------------------------------------------------------- cutting and pasting
def empty_table(image, x0, y0, x1, y1, line):
    """The table without the box: a smooth colour fitted around it, and the grain of the table a little further."""
    h, w = image.shape[:2]
    Y, X = np.mgrid[:h, :w].astype(np.float32)
    A = np.stack([np.ones_like(X), X / w, Y / h, X * Y / w / h, (X / w) ** 2, (Y / h) ** 2], -1)
    around = (
        (X > line + 16)
        & ~((X >= x0) & (X < x1) & (Y >= y0) & (Y < y1))
        & (X < x1 + 220)
        & (Y > y0 - 120)
        & (Y < y1 + 120)
    )
    new, hole = image.astype(np.float32).copy(), np.s_[max(y0, 0) : y1, x0:x1]
    smooth = np.stack(
        [A @ np.linalg.lstsq(A[around][::7], new[..., c][around][::7], rcond=None)[0] for c in range(3)], -1
    )
    grain = np.roll(new - smooth, -(x1 - x0 + 12), 1)[hole]
    new[hole] = smooth[hole] + np.clip(grain, -8, 8)
    return np.clip(new, 0, 255).astype(np.uint8)


def cut_out(image, empty, place, line, y0, is_box=False):
    """Colours of the object, its opacity, its shadow, its left and right sides. place: left, top, width, height;
    nothing is taken after the line."""
    image, empty = image.astype(np.float32), empty.astype(np.float32)
    d, ratio = np.abs(image - empty).max(-1), (image + 4) / (empty + 4)
    shadow = (
        (np.abs(ratio - ratio.mean(-1, keepdims=True)).max(-1) < 0.05) & (ratio.mean(-1) > 0.55) & (ratio.mean(-1) < 1)
    )
    x, y, w, h = place
    here = np.zeros(d.shape, np.uint8)
    here[max(y - 60 - y0, 0) : y + h + 60 - y0, max(x - 260, 0) : line - 10] = 1
    numbers, boxes, _ = pieces(close_holes(((d > 26) & ~shadow).astype(np.uint8) * here))
    large = [k for k in range(1, len(boxes)) if boxes[k, 4] > 300]
    if len(boxes) < 2:
        return None
    if is_box:  # its two visible faces and all between them (one face has almost the colour of the table)
        faces = np.isin(numbers, [k for k in large if boxes[k, 0] >= x - 12]).astype(np.uint8)
        mask = cv2.fillConvexPoly(np.zeros_like(here), cv2.convexHull(cv2.findNonZero(faces)), 1)
    else:  # the object is on the right, the hand stays on the left
        right = [k for k in large if boxes[k, 0] + boxes[k, 2] > x + w - 60]
        if not right:
            return None
        mask = (numbers == max(right, key=lambda k: boxes[k, 4])).astype(np.uint8)
        cv2.drawContours(mask, cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, 1, -1)
    opacity = np.clip(
        1.25 * cv2.GaussianBlur(cv2.erode(mask, np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), 1.5) - 0.2, 0, 1
    )
    a = opacity[..., None]
    colours = np.where(a > 0.1, np.clip((image - (1 - a) * empty) / np.maximum(a, 0.1), 0, 255), image)
    outside = (cv2.dilate(mask, np.ones((7, 7), np.uint8)) == 0).astype(np.float32)
    blur = lambda v: cv2.GaussianBlur(v, (0, 0), 5)
    dark = np.where(
        blur(outside) > 0.02, blur(np.clip(ratio.mean(-1), 0.5, 1) * outside) / np.maximum(blur(outside), 1e-3), 1
    )
    near = cv2.GaussianBlur(cv2.dilate(mask, np.ones((41, 41), np.uint8)).astype(np.float32) * here, (0, 0), 7)
    columns = np.nonzero(mask.any(0))[0]
    return colours, opacity, 1 + (dark - 1) * near, int(columns[0]), int(columns[-1])


def paste(table, piece, shift):
    """The table, then the shadow and the object, moved to the right by shift pixels."""
    colours, opacity, shadow = piece[:3]
    move, size = np.float32([[1, 0, shift], [0, 1, 0]]), opacity.shape[::-1]
    dark = table.astype(np.float32) * cv2.warpAffine(shadow, move, size, borderValue=1.0)[..., None]
    a = cv2.warpAffine(opacity, move, size)[..., None]
    return np.clip(
        dark * (1 - a) + a * cv2.warpAffine(colours, move, size, borderMode=cv2.BORDER_REPLICATE), 0, 255
    ).astype(np.uint8)


def make_endings(e, erased=False):
    """Images (1 + endings, 8, 256, 256, 3): what the network sees, the real film, then the edited endings. None if the
    object or the box is not cut well.
    erased: the box is taken away from all images; there is no real film then, "goes on" takes its place."""
    contact, front, line, (x, y, w, h) = e["contact"], e["front"], e["line"], e["box"]
    last = contact - 2
    if min(front[last - 1 : last + 1]) == 0:
        return None
    v = speed(front, last, line)
    if not 8 <= v <= 90:
        return None
    y0, x0 = int(np.clip(y + h / 2 - FRAME / 2, 0, 1080 - FRAME)), int(np.clip(x - 290, 0, 1920 - FRAME))
    a0 = max(min(x0, e["object"][0] - 270), 0)  # we work on a band: the square, and the object where we cut it
    film = read_film(f"{FOLDER}/{e['film']}")[:, y0 : y0 + FRAME, a0 : x0 + FRAME]
    x, line, start = x - a0, line - a0, max(e["start"] - a0, 0)
    table, late = (
        np.median(film[:3], 0).astype(np.uint8),
        np.median(film[min(contact + 3, len(film) - 3) :], 0).astype(np.uint8),
    )
    table[:, :start] = late[:, :start]  # where the hand and the object were
    thing = cut_out(film[e["cut"]], table, [e["object"][0] - a0, *e["object"][1:]], line, y0)
    if thing is None or thing[4] - thing[3] > 330:  # the hand still holds it
        return None
    back, nose = thing[3:]
    frame = (x - 22, y - y0 - 30, x + w + 22, y - y0 + h + 22)
    empty = empty_table(table, *frame, line)
    box = cut_out(table, empty, [x, y, w, h], x + w + 30, y0, is_box=True)
    if box is None or not 0.8 * w < box[4] - box[3] < 1.25 * w:
        return None

    now = front[last] - front[e["cut"]]  # from the image where we cut the object to the last image seen
    gap = max(x - 2 - nose - now, 0)  # what is left before the box
    small = lambda image: cv2.resize(image[:, x0 - a0 : x0 - a0 + FRAME], (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    way = v * np.arange(1, SEEN + 1)  # straight on, at its last speed
    if erased:
        film = film.copy()
        film[: contact - 1, frame[1] : frame[3], frame[0] : frame[2]] = empty[frame[1] : frame[3], frame[0] : frame[2]]
        table = empty
    else:
        table = paste(empty, box, 0.0)  # the box is pasted back at its place: the same small defects in all endings

    def real(times):
        return [small(film[int(np.clip(t, 0, len(film) - 1))]) for t in times]

    def put(on, shift):
        """The object pasted on a table, shift pixels after its place in the last image seen."""
        return paste(on, thing, float(now + shift))

    def moves(shifts):
        return [small(put(table, s)) for s in shifts]

    def comes_back(g):
        """How far the object is if it leaves the box at g times its speed."""
        return np.where(way <= gap, way, gap - g * (way - gap))

    seen = real(last - np.arange(SEEN - 1, -1, -1))
    simple = [
        moves(way),
        moves(0.75 * way),
        moves(0.5 * way),
        moves(np.minimum(way, gap)),
        *(moves(comes_back(g)) for g in BACK),
        [small(table)] * SEEN,
        moves(0 * way),
    ]
    if erased:
        return np.stack([seen, moves(way), *simple])

    after = np.maximum(way - gap, 0)  # what is left of the way once the object is at the box
    to_box = np.minimum(way, gap)
    middle = x + w / 2 - (back + nose) / 2 - now  # shift that puts the object in the middle of the box

    def box_moves(g, object_follows):
        """The box leaves at g times the speed of the object, which follows it or stops."""
        return [small(put(paste(empty, box, float(g * d)), s + g * d * object_follows)) for s, d in zip(to_box, after)]

    def copy_leaves(g, on):
        """The object stops, and a copy of it leaves from the middle of the box."""
        return [small(put(put(on, middle + g * d) if d > 0 else table, s)) for s, d in zip(to_box, after)]

    def splits(g):
        """The object stops at the box and also goes on, at g times its speed."""
        return [small(put(put(table, g * s) if g * s > gap else table, min(g * s, gap))) for s in way]

    def back_and_on(g, p):
        """The object comes back at g times its speed and also goes on at p times its speed."""
        return [small(put(put(table, p * s) if p * s > gap else table, b)) for s, b in zip(way, comes_back(g))]

    pairs = [
        box_moves(1, False),
        box_moves(0.5, False),
        copy_leaves(1, empty),
        copy_leaves(0.5, empty),
        copy_leaves(1, table),
        splits(1),
        splits(0.75),
        splits(0.5),
    ]
    return np.stack(
        [
            seen,
            real(last + np.arange(1, SEEN + 1)),
            *simple,
            *(box_moves(g, True) for g in PUSH),
            *pairs,
            *(back_and_on(g, p) for g, p in TWO),
        ]
    )


def one(job):
    return make_endings(*job)


def endings():
    films = chosen()
    for name, erased in (("hit", False), ("box_erased", True)):
        images, objects = [], []
        with Pool(3) as pool:
            for e, x in zip(films, pool.imap(one, [(e, erased) for e in films], chunksize=2)):
                what = e["film"].split("/")[0]
                if x is not None and not (erased and what in objects):  # without the box: one film per object
                    images.append(x)
                    objects.append(what)
        np.save(f"{FOLDER}/{name}.npy", np.stack(images))
        json.dump(objects, open(f"{FOLDER}/{name}.json", "w"))
        print(name, len(images), "films,", len(set(objects)), "objects", flush=True)


# ---------------------------------------------------------------- what the networks imagine
def where_they_differ(endings):
    """(endings, 8, 256, 256, 3) -> (4 slices of two images, 256 patches): the patches where two edited endings differ
    by more than ten grey levels."""
    # ending, slice, image, row of patches, row, column of patches, column, colour
    p = endings.astype(np.float32).reshape(len(endings), 4, 2, 16, 16, 16, 16, 3)
    p = p.transpose(0, 1, 3, 5, 2, 4, 6, 7).reshape(len(endings), 4, 256, -1)
    return np.max([np.abs(p[a] - p[b]).mean(-1) for a in range(len(p)) for b in range(a)], 0) > 10


def measure():
    """Mean distance between the imagined vectors and those of each ending, on the last half second, on the patches
    where the endings differ."""
    import torch

    from vjepa2 import Imaginer, normalise

    model, result = Imaginer(), {}
    for name in ("hit", "box_erased"):
        X = np.load(f"{FOLDER}/{name}.npy", mmap_mode="r")
        result[f"{name}/objects"] = np.array(json.load(open(f"{FOLDER}/{name}.json")))
        distance = {n: [] for n in ("truth", *NETWORKS)}
        for k in range(len(X)):
            x = np.array(X[k])
            z = torch.cat([model.encode(x[i : i + 6]) for i in range(0, len(x), 6)])
            future = normalise(z[1:])
            differ = where_they_differ(x[2:])
            differ[:2] = False
            for n in distance:
                if n != "truth":
                    model.use(None if n == "published" else f"{HERE}/weights/{n}.pt")
                guess = future[:1] if n == "truth" else normalise(model.imagine(z[:1]))
                d = (guess - future).abs().mean(-1).cpu().numpy()
                distance[n].append((d * differ).sum((-1, -2)) / max(differ.sum(), 1))
            print(name, k + 1, "of", len(X), flush=True)
        result |= {f"{name}/{n}": np.stack(d).astype(np.float32) for n, d in distance.items()}
    np.savez_compressed(DISTANCES, **result)


def read():
    data, table, columns = np.load(DISTANCES), {}, ("past the box", "sent back", "the box moves", "other")
    kinds, random = np.array([k for _, k in ENDINGS[1:]]), np.random.default_rng(0)
    closest = lambda name, n, last=None: kinds[data[f"{name}/{n}"][:, 1:last].argmin(1)]
    for name in ("hit", "box_erased"):
        objects, which = np.unique(data[f"{name}/objects"], return_inverse=True)  # an object has one or two films
        draws = random.integers(0, len(objects), (10000, len(objects)))

        def percent(x):
            x = np.bincount(which, x) / np.bincount(which)
            return [half_up(100 * v, 2) for v in (x.mean(), *np.quantile(x[draws].mean(1), [0.025, 0.975]))]

        table[name] = dict(objects=len(objects), films=len(which))
        print(f"\n{name}: {len(objects)} objects, {len(which)} films; the closest edited ending, % of objects")
        print(" " * 20 + "".join(f"{c:>18s}" for c in columns))
        for n in (("truth",) if name == "hit" else ()) + NETWORKS:
            found = closest(name, n, WITHOUT_BOX if name == "box_erased" else None)
            table[name][n] = {c: percent(found == c) for c in columns}
            cells = [cell(v) for v in table[name][n].values()]
            print(f"{'the real film' if n == 'truth' else n:20s}" + "".join(f"{x:>18s}" for x in cells))
    table["by chance"] = {c: half_up(100 * (kinds == c).mean(), 2) for c in columns}
    # does it look at the object? the films where the real box does not move
    still = closest("hit", "truth") != "the box moves"
    share = {n: half_up(100 * (closest("hit", n)[still] == "the box moves").mean(), 2) for n in NETWORKS}
    table["the box moves, in the films where the real one does not"] = dict(films=int(still.sum()), **share)
    print("\nBy chance, %:", table["by chance"])
    print(f"The box moves, in % of the {still.sum()} films where the real one does not:", share)
    json.dump(table, open(f"{HERE}/results/real_box.json", "w"), indent=1)


if __name__ == "__main__":
    dict(films=films, follow=follow, endings=endings, measure=measure, read=read)[sys.argv[1]]()
