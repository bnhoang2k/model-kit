"""The comparison's plain-Python parts: the lights file, the PNG reader and the CLI flags."""

import contextlib
import json
import struct
import zlib

import numpy as np
import pytest
from run_limits import HANG

from model_kit import cli, compare
from model_kit.core import png as core_png
from model_kit.core.errors import ManifestError
from model_kit.core.manifest import load_stage


def test_lights_file_reads_layer_values(tmp_path):
    path = tmp_path / "lights.json"
    path.write_text(json.dumps({"lamp": {"color": [1, 0.5, 0], "strength": 2}, "sun": {}}))
    assert compare.read_values(path, ("lamp", "sun")) == {
        "lamp": {"color": [1.0, 0.5, 0.0], "strength": 2.0, "glow": 0.0},
        "sun": {"color": [1.0, 1.0, 1.0], "strength": 1.0, "glow": 0.0}}
    assert compare.read_values(None, ("lamp",)) == {}


def test_lights_file_reads_glow(tmp_path):
    path = tmp_path / "l.json"
    path.write_text('{"lamp": {"color": [1, 0.5, 0.25], "strength": 2, "glow": 0.5}}')
    assert compare.read_values(path, ("lamp", "sky")) == {
        "lamp": {"color": [1.0, 0.5, 0.25], "strength": 2.0, "glow": 0.5}}


def test_lights_file_refuses_a_negative_glow(tmp_path):
    path = tmp_path / "l.json"
    path.write_text('{"lamp": {"glow": -0.1}}')
    with pytest.raises(ManifestError, match=r"layer 'lamp'.*non-negative"):
        compare.read_values(path, ("lamp",))


def evening_stage(tmp_path):
    path = tmp_path / "stage.json"
    path.write_text(json.dumps({
        "stage": 2, "layout": "room", "mode": "full", "texels_per_m": 16, "samples": 16,
        "seed": 1, "layers": ["sky", "lamp"], "live": [],
        "lights": {"sun": {"kind": "sun", "position": [0, 5, 0], "direction": [0, -1, 0], "layer": "sky"},
                   "bulb": {"kind": "point", "position": [0, 2, 0], "layer": "lamp"}},
        "cameras": {"top": {"position": [0, 3, 0], "target": [0, 0, 0], "fov_deg": 60,
                            "aspect": 1}},
        "looks": {"evening": {"sky": {"color": [0.1, 0.2, 0.4], "strength": 0.5},
                              "lamp": {"color": [1, 0.5, 0.25], "strength": 3, "glow": 2}}}}))
    return load_stage(path)


def test_look_values_reads_the_stage_look(tmp_path):
    assert compare.look_values(evening_stage(tmp_path), "evening") == {
        "sky": {"color": [0.1, 0.2, 0.4], "strength": 0.5, "glow": 0.0},
        "lamp": {"color": [1.0, 0.5, 0.25], "strength": 3.0, "glow": 2.0}}


def test_look_values_refuses_a_name_the_stage_lacks(tmp_path):
    with pytest.raises(ManifestError, match=r"'dusk'.*\['evening'\]"):
        compare.look_values(evening_stage(tmp_path), "dusk")


@pytest.mark.parametrize("text, words", [
    ('{"moon": {"strength": 1}}', "no layer"),
    ('{"lamp": {"color": [1, 1], "strength": 1}}', "non-negative"),
    ('{"lamp": {"strength": -1}}', "non-negative"),
    ("[1]", "object"),
    ("{", "cannot read"),
])
def test_lights_file_refuses_a_bad_file(tmp_path, text, words):
    path = tmp_path / "lights.json"
    path.write_text(text)
    with pytest.raises(ManifestError, match=words):
        compare.read_values(path, ("lamp",))


def png(rows: np.ndarray, kinds: list[int]) -> bytes:
    """An 8-bit RGB or RGBA PNG of `rows` (h, w, 3 or 4 uint8), each row written with the given
    filter."""
    height, width, n = rows.shape
    raw, prev = b"", np.zeros(width * n, dtype=np.int64)
    for line, kind in zip(rows.reshape(height, -1).astype(np.int64), kinds, strict=True):
        left = np.concatenate([np.zeros(n, dtype=np.int64), line[:-n]])
        corner = np.concatenate([np.zeros(n, dtype=np.int64), prev[:-n]])
        guess = {0: 0 * line, 1: left, 2: prev, 3: (left + prev) // 2}.get(kind)
        if kind == 4:
            p = left + prev - corner
            pa, pb, pc = abs(p - left), abs(p - prev), abs(p - corner)
            guess = np.where((pa <= pb) & (pa <= pc), left, np.where(pb <= pc, prev, corner))
        raw += bytes([kind]) + ((line - guess) & 255).astype(np.uint8).tobytes()
        prev = line

    def chunk(name, body):
        return (struct.pack(">I", len(body)) + name + body
                + struct.pack(">I", zlib.crc32(name + body)))
    head = struct.pack(">IIBBBBB", width, height, 8, 2 if n == 3 else 6, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head)
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


@pytest.mark.parametrize("channels", [3, 4])
def test_png_reader_undoes_every_filter(channels):
    rows = np.random.default_rng(1).integers(0, 256, (5, 4, channels), dtype=np.uint8)
    assert compare.read_png is core_png.read_png  # compare keeps the name it always had
    got = core_png.read_png(png(rows, [0, 1, 2, 3, 4]))
    assert got.shape == (5, 4, 4)
    assert np.allclose(got[:, :, :channels], rows / 255.0)
    if channels == 3:
        assert (got[:, :, 3] == 1).all()  # an RGB picture covers every pixel


def picture(rgb, alpha) -> np.ndarray:
    """A (h, w, 4) picture of one colour per pixel and an alpha mask (h, w), 0 to 1."""
    return np.concatenate([np.asarray(rgb, float), np.asarray(alpha, float)[..., None]], axis=2)


def test_difference_measures_only_pixels_covered_in_both():
    """The background differs wildly (white sky against nothing) and the scene matches to 0.1:
    the number is the scene's 0.1, not the background's. A half-covered edge pixel is dropped."""
    h, w = 4, 5
    alpha_a = np.zeros((h, w))
    alpha_a[1:3, 1:4] = 1.0  # the scene: 6 pixels
    alpha_b = alpha_a.copy()
    alpha_b[1, 4] = 1.0  # one pixel only the browser covers
    alpha_b[2, 3] = 0.5  # an anti-aliased edge: not covered fully, so dropped
    rgb_a = np.ones((h, w, 3))  # Blender: white sky everywhere ...
    rgb_a[1:3, 1:4] = 0.5  # ... and a grey scene
    rgb_b = np.zeros((h, w, 3))  # the browser: black where nothing is drawn ...
    rgb_b[1:3, 1:4] = 0.4  # ... and the scene 0.1 darker
    rgb_b[2, 3] = 0.0  # the edge pixel is far off, but dropped
    got = compare.masked_difference(picture(rgb_a, alpha_a), picture(rgb_b, alpha_b))
    assert got.mean == pytest.approx(0.1)
    assert got.both == pytest.approx(5 / 20)
    assert got.only_one == pytest.approx(2 / 20)  # (1, 4) in the browser, (2, 3) in Blender


def test_difference_with_nothing_covered_in_both():
    alpha = np.zeros((2, 2))
    alpha[0, 0] = 1.0
    got = compare.masked_difference(picture(np.zeros((2, 2, 3)), alpha),
                                    picture(np.zeros((2, 2, 3)), np.zeros((2, 2))))
    assert got.mean is None and got.both == 0 and got.only_one == pytest.approx(0.25)


def test_difference_refuses_pictures_of_different_sizes():
    with pytest.raises(ManifestError, match="differ in size"):
        compare.masked_difference(np.zeros((2, 2, 4)), np.zeros((2, 3, 4)))


def test_lights_flags_need_compare(tmp_path):
    assert cli.main(["bake", str(tmp_path), "--stage", "s.json", "--lights", "l.json"]) == 2


@pytest.mark.blender
@pytest.mark.browser
def test_compare_draws_a_mirror_with_its_reflection(tmp_path, capsys):
    """`bake --compare` on the `mirror` scene (`test/blender/bake_fixtures.py`: a full-metal
    mirror facing an area light, one reflection point): the page draws through the shipped mixer,
    so the mirror, black under baked light alone, shows its reflection."""
    from blender.bake_fixtures import make_scene, mirror_stage

    from model_kit import bake

    bar = make_scene(tmp_path, "mirror")
    stage = mirror_stage(bar / "stage.json")
    bake.run_bake(bake.plan_bake(bar / "scene", stage), replace=True, timeout=HANG)
    rows = compare.compare(bar / "scene", stage, tmp_path / "compared")
    shot = core_png.read_png((tmp_path / "compared" / "three-front.png").read_bytes())
    covered = shot[..., 3] >= 1.0
    with capsys.disabled():
        print(f"\nmirror compare: {rows}; browser mean {shot[covered, :3].mean():.4f} (sRGB)")
    assert covered.any()
    assert shot[covered, :3].min() > 0


# `compare` prints a note when a stage camera stands in the plane of a part's vertices with the part
# reaching in front of it: the software renderer draws those triangles wrong. Two scenes: a slab
# (`box_on_slab`, its +z face at z = 1) and a ball beside a sheet (`mixed`, the ball's top at
# y = 0.3). Each scene is baked once; each test draws it from one camera.
EDGE_SCENES = {
    # name: (the camera in the part's plane as (position, target), the axis the plane's normal
    # lies on and the side the camera is moved to, the camera in the plane looking away from the
    # part, the mesh the note names)
    "box_on_slab": (([0, 0.1, 1], [0, 0.1, 0]), (2, 1), ([0, 0.1, 1], [0, 0.1, 2]), "slab/body"),
    "mixed": (([0.6, 0.3, 0], [0.6, 0, 0]), (1, 1), ([0.6, 0.3, 0], [0.6, 0.6, 0]), "ball/body"),
}


@contextlib.contextmanager
def edge_page():
    """The shipped compare page, loaded."""
    with compare.serve({"/js/": compare.JS_DIR}) as base, compare.browser_page() as page:
        page.goto(f"{base}/js/compare.html")
        page.wait_for_function("window.compareReady === true")
        yield page


def edge_bound(bar, name, mesh):
    """How near a vertex of the scene's mesh `mesh` must stand to the eye plane for the page to
    name it: the page's ratio times the mesh's longest triangle edge."""
    from model_kit.core.glb import glb_mesh_attributes

    attrs = glb_mesh_attributes(bar / "scene" / "bake" / f"{name}.glb", mesh)
    tri = attrs["POSITION"][attrs["indices"].reshape(-1, 3)]
    longest = max(np.linalg.norm(tri[:, i] - tri[:, (i + 1) % 3], axis=1).max() for i in range(3))
    with edge_page() as page:
        return page.evaluate("window.EDGE_ON_RATIO") * float(longest)


@pytest.fixture(scope="module", params=sorted(EDGE_SCENES))
def edge_scene(request, tmp_path_factory):
    from blender.bake_fixtures import make_scene, write_stage

    from model_kit import bake

    name = request.param
    tmp = tmp_path_factory.mktemp(name)
    bar = make_scene(tmp, name)
    stage = write_stage(bar / "stage.json", name)
    bake.run_bake(bake.plan_bake(bar / "scene", stage), replace=True, timeout=HANG)
    return name, bar, tmp


def edge_notes(edge_scene, which, capsys):
    """Compare the scene from one camera (the `which`th of `EDGE_SCENES`); the printed note lines."""
    from blender.bake_fixtures import write_stage

    name, bar, tmp = edge_scene
    position, target = EDGE_SCENES[name][0]
    if which == 1:  # moved off the plane by ten times the bound, the target with it
        axis, side = EDGE_SCENES[name][1]
        shift = 10 * edge_bound(bar, name, EDGE_SCENES[name][3])
        position, target = list(position), list(target)
        position[axis] += side * shift
        target[axis] += side * shift
    if which == 2:
        position, target = EDGE_SCENES[name][2]
    cameras = {"eye": {"position": position, "target": target, "fov_deg": 90, "aspect": 1}}
    stage = write_stage(tmp / f"stage-{which}.json", name, cameras=cameras)
    capsys.readouterr()
    compare.compare(bar / "scene", stage, tmp / f"compared-{which}", long_side=64, samples=1)
    return [line for line in capsys.readouterr().out.splitlines() if "stands in the plane" in line]


@pytest.mark.blender
@pytest.mark.browser
def test_a_camera_in_a_parts_plane_is_named(edge_scene, capsys):
    notes = edge_notes(edge_scene, 0, capsys)
    mesh = EDGE_SCENES[edge_scene[0]][3]
    want = (f"COMPARE note: camera 'eye' stands in the plane of a vertex of {mesh}: a software "
            "renderer draws those triangles wrong; move the camera or the part.")
    assert notes == [want]


@pytest.mark.blender
@pytest.mark.browser
def test_a_camera_clear_of_every_part_gets_no_note(edge_scene, capsys):
    assert edge_notes(edge_scene, 1, capsys) == []


@pytest.mark.blender
@pytest.mark.browser
def test_a_part_behind_the_camera_gets_no_note(edge_scene, capsys):
    assert edge_notes(edge_scene, 2, capsys) == []


# `edgeOn` in the page, on scenes built there. The camera stands at the origin looking along -z
# (40 degrees, near 0.01). A box is 0.2 m by 0.2 m by 2 m, its front face `gap` from the eye plane
# (a gap of 0: in it) and its long sides reaching 2 m in front. `longest` is its longest triangle
# edge, the unit of the page's bound (`EDGE_ON_RATIO` times it).
EDGE_PRELUDE = """
const THREE = await import('three');
const root = new THREE.Scene();
const geometry = new THREE.BoxGeometry(0.2, 0.2, 2);
const corners = geometry.getAttribute('position');
const ids = geometry.index;
let longest = 0;
for (let t = 0; t < ids.count; t += 3) {
  for (let k = 0; k < 3; k++) {
    const a = ids.getX(t + k), b = ids.getX(t + (k + 1) % 3);
    longest = Math.max(longest, Math.hypot(corners.getX(a) - corners.getX(b),
      corners.getY(a) - corners.getY(b), corners.getZ(a) - corners.getZ(b)));
  }
}
const bound = window.EDGE_ON_RATIO * longest;
const box = (name, gap, x = 0, parent = root) => {
  const m = new THREE.Mesh(geometry);
  m.name = name; m.userData.name = name; m.position.set(x, 0, -(1 + gap)); parent.add(m);
  return m;
};
const camera = new THREE.PerspectiveCamera(40, 1, 0.01, 1000);
"""


@pytest.fixture
def eye_page():
    with edge_page() as page:
        page.run = lambda body: page.evaluate(f"async () => {{ {EDGE_PRELUDE} {body} }}")
        yield page


@pytest.mark.browser
def test_edge_on_names_only_a_mesh_reaching_in_front_of_its_plane(eye_page):
    """One box with its front face in the eye plane, one wholly in front, one wholly behind."""
    got = eye_page.run("""
      box('flush', 0); box('ahead', 3, 0.5); box('behind', -5);
      return window.edgeOn(root, camera);""")
    assert got == ["flush"]


@pytest.mark.browser
def test_edge_on_bound_is_the_ratio_of_the_longest_edge(eye_page):
    """A box whose front face is at half the bound is named; one at twice the bound is not."""
    got = eye_page.run("""
      box('half', 0.5 * bound); box('twice', 2 * bound, 0.5);
      return window.edgeOn(root, camera);""")
    assert got == ["half"]


@pytest.mark.browser
def test_edge_on_names_a_vertex_behind_the_plane_too(eye_page):
    got = eye_page.run("""
      box('back_half', -0.5 * bound); box('back_twice', -2 * bound, 0.5);
      return window.edgeOn(root, camera);""")
    assert got == ["back_half"]


@pytest.mark.browser
def test_edge_on_ignores_a_part_wholly_outside_the_view(eye_page):
    """A box with its face in the eye plane, 5 m to the side of a 40 degree view: not named."""
    got = eye_page.run("box('aside', 0, 5); box('flush', 0); return window.edgeOn(root, camera);")
    assert got == ["flush"]


@pytest.mark.browser
def test_edge_on_skips_a_mesh_hidden_by_its_parent(eye_page):
    got = eye_page.run("""
      const hidden = new THREE.Group(); hidden.visible = false; root.add(hidden);
      box('hidden', 0, 0, hidden); box('shown', 0, 0.5);
      return window.edgeOn(root, camera);""")
    assert got == ["shown"]


@pytest.mark.browser
def test_edge_on_names_a_mesh_by_its_kit_name(eye_page):
    """GLTFLoader strips `/` from `name`; the kit's name stays in `userData.name`."""
    got = eye_page.run("""
      const m = box('slabbody', 0); m.userData.name = 'slab/body';
      return window.edgeOn(root, camera);""")
    assert got == ["slab/body"]


@pytest.mark.browser
def test_a_floor_grid_seen_level_names_nothing(eye_page):
    """A floor of 10 cm squares, 4 m wide, and a level camera 1.6 m above it, 5 mm off a grid
    line and exactly over one. The triangles with a vertex in the eye plane lie 1.6 m below the
    camera and within 0.1 m of its plane, so none reaches into a 60 degree view: not named."""
    got = eye_page.run("""
      const floor = new THREE.Mesh(new THREE.PlaneGeometry(4, 4, 40, 40).rotateX(-Math.PI / 2));
      floor.name = floor.userData.name = 'floor'; root.add(floor);
      const named = (z) => {
        const cam = new THREE.PerspectiveCamera(60, 1, 0.01, 1000);
        cam.position.set(0, 1.6, z);
        return window.edgeOn(root, cam);
      };
      return { off: named(0.005), on: named(0) };""")
    assert got == {"off": [], "on": []}
