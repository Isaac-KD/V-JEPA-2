"""Makes the images of a scene with MuJoCo. MuJoCo only draws: the motion comes from scenes.py.

python render.py textures      downloads the photos of floors and walls (Poly Haven, licence CC0) into data/textures"""

import io
import os
import sys
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from scenes import HERE, SEEN, SITUATIONS, SIZE, TEXTURE_NAMES

TEXTURES = os.path.join(HERE, "data", "textures")
MUJOCO = "4.2.0"  # the version of our films


def check_version():
    import mujoco

    if mujoco.__version__ != MUJOCO:
        print(
            f"WARNING: this is MuJoCo {mujoco.__version__}, our films were made with {MUJOCO}. "
            f"Older versions place the photo of the floor differently: pip install mujoco=={MUJOCO}",
            file=sys.stderr,
        )


def download_textures():
    from PIL import Image

    os.makedirs(TEXTURES, exist_ok=True)

    def one(name):
        path, photo = f"{TEXTURES}/{name}.png", name.split("_", 1)[1]
        if not os.path.exists(path):
            url = f"https://dl.polyhaven.org/file/ph-assets/Textures/jpg/1k/{photo}/{photo}_diff_1k.jpg"
            data = urllib.request.urlopen(
                urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60
            ).read()
            Image.open(io.BytesIO(data)).convert("RGB").resize((512, 512), Image.LANCZOS).save(path)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(one, TEXTURE_NAMES))
    print(len(TEXTURE_NAMES), "photos in", TEXTURES)


def numbers(v):
    return " ".join(f"{x:.6f}" for x in v)


def fixed(o):
    half = o["half"]
    size = {"box": half, "cylinder": [half[0], half[2]], "sphere": [half[0]]}[o["shape"]]
    return f'<geom type="{o["shape"]}" size="{numbers(size)}" pos="{numbers(o["place"])}" euler="0 0 {np.degrees(o["angle"]):.4f}" rgba="{o["colour"]} 1"/>'


def wall(place, normal, height, material):
    m, n = place, normal
    return f'<geom type="plane" size="20 {height / 2:.4f} .1" pos="{m[0]:.5f} {m[1]:.5f} {height / 2:.5f}" xyaxes="{-n[1]:.6f} {n[0]:.6f} 0 0 0 1" material="{material}"/>'


def moving_block(o):
    """A movable block, that the ball pushes."""
    return f'<body mocap="true">{fixed(o | dict(place=[0, 0, 0]))}</body>'


def ball(scene, k):
    cube = k == 1 and "cube_angle" in scene
    size = " ".join([f"{scene['r']:.6f}"] * (3 if cube else 1))
    return f'<body mocap="true"><geom type="{"box" if cube else "sphere"}" size="{size}" material="{("red", "yellow")[k]}"/></body>'


def model(scene, size):
    """The scene in the language of MuJoCo."""
    b = scene["background"]
    photo = lambda name, file: f'<texture name="{name}" type="2d" file="{TEXTURES}/{file}.png"/>'
    material = lambda name, repeat, shine: (
        f'<material name="{name}" texture="{name}" texuniform="true" texrepeat="{repeat:.4f} {repeat:.4f}" specular="{shine}"/>'
    )
    paint = lambda name: f'<material name="{name}" rgba="{b[name]} 1" specular="{b["shine"]:.3f}" shininess="0.5"/>'
    a, f, sun, centre = b["ambient"], b["front_light"], b["sun"], b["centre"]
    return f"""<mujoco><visual><global offwidth="{size}" offheight="{size}" fovy="{scene["camera"].fov:.5f}"/><quality shadowsize="4096" offsamples="8"/>
<map shadowclip="9" shadowscale="0.9" znear="0.01" zfar="60"/><headlight ambient="{a:.3f} {a:.3f} {a:.3f}" diffuse="{f:.3f} {f:.3f} {f:.3f}" specular="0 0 0"/></visual>
<asset><texture type="skybox" builtin="gradient" rgb1="{b["sky"][0]}" rgb2="{b["sky"][1]}" width="256" height="256"/>
{photo("floor", b["floor"])}{photo("wall1", b["walls"][0])}{photo("wall2", b["walls"][1])}
{material("floor", b["floor_repeat"], "0.05")}{material("wall1", b["wall_repeat"], "0")}{material("wall2", b["wall_repeat"], "0")}{paint("red")}{paint("yellow")}</asset>
<worldbody><light directional="true" castshadow="true" pos="{centre[0] - 8 * sun[0]:.5f} {centre[1] - 8 * sun[1]:.5f} {-8 * sun[2]:.5f}" dir="{numbers(sun)}" diffuse="{b["sun_light"]:.3f} {b["sun_light"]:.3f} {b["sun_light"] * 0.96:.3f}" specular="0.3 0.3 0.3"/>
<geom type="plane" size="30 30 .1" material="floor"/>{wall(*b["wall_places"][0], b["wall_height"], "wall1")}{wall(*b["wall_places"][1], b["wall_height"], "wall2")}
{"".join(fixed(o) for o in b["objects"])}{ball(scene, 0)}{ball(scene, 1)}{moving_block(scene["moving"]) if "moving" in scene else ""}</worldbody></mujoco>"""


def draw(scene, places, size=SIZE):
    """Images (n, size, size, 3) of the two balls at these places (n, 2, 3). With a movable block: (n, 3, 3), its centre
    comes last."""
    import mujoco

    m = mujoco.MjModel.from_xml_string(model(scene, size))
    data, renderer, view, c = mujoco.MjData(m), mujoco.Renderer(m, size, size), mujoco.MjvCamera(), scene["camera"]
    view.lookat[:], view.distance, view.azimuth, view.elevation = c.target, c.distance, c.azimuth, c.elevation
    if "cube_angle" in scene:
        half = scene["cube_angle"] / 2
        data.mocap_quat[1] = [np.cos(half), 0, 0, np.sin(half)]
    images = []
    for p in places:
        data.mocap_pos[:] = p
        mujoco.mj_forward(m, data)
        renderer.update_scene(data, view)
        images.append(renderer.render().copy())
    renderer.close()
    return np.stack(images)


def set_light(scene, places):
    """Changes the light until the last image seen is neither dark nor burnt."""
    b = scene["background"]
    for _ in range(4):
        grey = draw(scene, places)[0].mean()
        if 95 <= grey <= 165:
            break
        f = np.clip((112 if grey < 95 else 150) / grey, 0.6, 2.2)
        b["sun_light"], b["front_light"], b["ambient"] = (
            min(b["sun_light"] * f, 1.6),
            min(b["front_light"] * f, 0.7),
            min(b["ambient"] * f, 0.75),
        )


def with_object(scene, o):
    return scene | dict(background=scene["background"] | dict(objects=scene["background"]["objects"] + [o]))


def film(scene):
    """The four films of a scene: (hit or miss, red or yellow rolls, 16 images, size, size, 3)."""
    versions, places = (
        {k: with_object(scene, scene["block"][k]) if "block" in scene else scene for k in SITUATIONS},
        dict(scene["motion"]),
    )
    set_light(versions["hit"], scene["motion"]["hit"][0, SEEN - 1 : SEEN])
    for name in ("sun_light", "front_light", "ambient"):
        versions["miss"]["background"][name] = scene["background"][name] = versions["hit"]["background"][name]
    if "slide" in scene:
        block = scene["block"]["hit"]
        centre = np.array(block["place"]) + scene["slide"]
        versions["hit"], places["hit"] = (
            scene | dict(moving=block),
            [np.concatenate([p, centre[:, None]], 1) for p in places["hit"]],
        )
    return np.stack([np.concatenate([draw(versions[k], p) for p in places[k]]) for k in SITUATIONS]).reshape(
        2, 2, -1, SIZE, SIZE, 3
    )


def pack(images):
    """No loss: difference with the last image seen, then zlib."""
    reference = images.reshape(-1, *images.shape[-3:])[SEEN - 1]
    return dict(shape=images.shape, reference=reference, data=zlib.compress((images - reference).tobytes(), 3))


def unpack(p):
    return np.frombuffer(zlib.decompress(p["data"]), np.uint8).reshape(p["shape"]) + p["reference"]


if __name__ == "__main__":
    if sys.argv[1:] == ["textures"]:
        download_textures()
