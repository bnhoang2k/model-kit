"""What the browser half of `--compare` draws: the page behind the scene, its smoothed edges and
the renderer that draws them.

The pictures are drawn by the shipped page's own `pageRenderer` and `picture`, on scenes built there.
"""

import base64
import contextlib
import json
import re
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from core.test_exr import encode
from core.test_glb import write_glb
from run_limits import HANG
from test_compare import edge_page, png

from model_kit import cli, compare
from model_kit.blender import runner
from model_kit.core.errors import ManifestError
from model_kit.core.png import read_png

REPO = Path(__file__).resolve().parents[1]
BAR05 = REPO / "bars" / "05-lamp"
CARD = "ANGLE (Apple, ANGLE Metal Renderer: Apple M2 Max, Unspecified Version)"
SOFTWARE = "ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device (LLVM 10.0.0)), SwiftShader driver)"


def drawn(page, body, *, smooth=False, size=120):
    """The pictures (8-bit RGBA) that `body` returns the data URLs of. It adds meshes to `root` with
    `add(geometry, material, x, z)`; the camera stands at z 3 looking along -z, 40 degrees high, and
    `shot()` is the page's `picture`. `smooth` leaves the edges to the browser's own smoothing."""
    urls = page.evaluate(f"""async () => {{
      const THREE = await import('three');
      const root = new THREE.Scene();
      const add = (geometry, material, x = 0, z = 0) => {{
        const m = new THREE.Mesh(geometry, material);
        m.position.set(x, 0, z); root.add(m); return m;
      }};
      const camera = new THREE.PerspectiveCamera(40, 1, 0.01, 100);
      camera.position.z = 3;
      const renderer = window.pageRenderer(document.createElement('canvas'), {json.dumps(smooth)});
      renderer.setSize({size}, {size}, false);
      const shot = () => window.picture(renderer, root, camera);
      {body} }}""")
    return [np.round(read_png(base64.b64decode(url.split(",", 1)[1])) * 255).astype(int)
            for url in urls]


GLASS = """
const box = new THREE.BoxGeometry(0.4, 0.4, 0.1);
const glass = () => new THREE.MeshPhysicalMaterial({ transmission: 1, roughness: 0,
                                                     side: THREE.DoubleSide });
const white = new THREE.MeshBasicMaterial({ color: 0xffffff });
add(box, glass(), -0.6); add(box, white, 0);
add(box, glass(), 0.6); add(box, white, 0.7, -0.5);
return [shot(), shot()];
"""


@pytest.mark.browser
def test_clear_glass_shows_what_stands_behind_it_in_every_picture():
    """From the left: unlit clear glass with nothing behind it, a white box, and the same glass
    with a white box behind it. The first glass shows the black page and covers its pixels, the
    other shows white, and the page between them stays empty. The page draws each stage camera in
    turn, so a second picture of the same scene is the same."""
    with edge_page() as page:
        first, second = drawn(page, GLASS)
    column = lambda x: round(60 + x * 60 / (3 * np.tan(np.radians(20))))
    empty_glass, page_between, white, full_glass = (
        first[60, column(x)] for x in (-0.6, -0.3, 0.0, 0.6))
    assert empty_glass.tolist() == [0, 0, 0, 255]
    assert page_between.tolist() == [0, 0, 0, 0]
    assert white.tolist() == [255, 255, 255, 255]
    assert full_glass[3] == 255 and full_glass[:3].min() > 200  # 245: the glass mirrors the rest
    assert np.array_equal(first, second)


def glass_glb(path, scale=1):
    """A .glb of one part, `glass/box`: clear glass 1 m square and 0.1 m thick at the origin, its
    thickness along z, `scale` units to the metre."""
    corners = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.05, .05)],
                       dtype="<f4")
    sides = np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4],
                      [1, 5, 7, 3]])
    points = corners[sides].reshape(-1, 3)
    faces = (np.arange(6)[:, None] * 4 + [0, 1, 2, 0, 2, 3]).ravel().astype("<u2")
    normals = np.repeat(np.array([[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1],
                                  [0, 0, 1]], dtype="<f4"), 4, axis=0)
    blob = points.tobytes() + normals.tobytes() + faces.tobytes()
    return write_glb(path, {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
        "extensionsUsed": ["KHR_materials_transmission"],
        "nodes": [{"name": "glass/box", "mesh": 0, "scale": [scale] * 3}],
        "meshes": [{"name": "glass/box", "primitives": [
            {"attributes": {"POSITION": 0, "NORMAL": 1}, "indices": 2, "material": 0}]}],
        "materials": [{"name": "glass", "doubleSided": True, "pbrMetallicRoughness": {
            "metallicFactor": 0, "roughnessFactor": 0},
            "extensions": {"KHR_materials_transmission": {"transmissionFactor": 1}}}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 24, "type": "VEC3",
             "min": corners.min(0).tolist(), "max": corners.max(0).tolist()},
            {"bufferView": 1, "componentType": 5126, "count": 24, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5123, "count": 36, "type": "SCALAR"}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 288},
                        {"buffer": 0, "byteOffset": 288, "byteLength": 288},
                        {"buffer": 0, "byteOffset": 576, "byteLength": 72}],
        "buffers": [{"byteLength": 648}]}, binary=blob)


# One stage light and whether clear glass before the empty page then shows it in (Blender, the
# browser). `z` is above 0 on the camera's side of the glass, where the glass can only mirror it.
GLASS_LIGHTS = {
    "a sky": ({"kind": "hemisphere", "z": 1}, (True, False)),
    "an area light behind": ({"kind": "area", "z": -3}, (True, False)),
    "a sun behind": ({"kind": "sun", "z": -3}, (True, False)),
    "a point light behind": ({"kind": "point", "z": -3}, (True, True)),
    "a spot behind": ({"kind": "spot", "z": -3}, (True, True)),
    "a point light with no radius": ({"kind": "point", "z": -3, "radius_m": 0}, (False, True)),
    "an area light in front": ({"kind": "area", "z": 3}, (True, False)),
    "a point light in front": ({"kind": "point", "z": 3}, (True, True)),
    "a spot in front": ({"kind": "spot", "z": 3}, (True, True)),
}


@pytest.mark.blender
@pytest.mark.browser
@pytest.mark.parametrize("case", GLASS_LIGHTS)
def test_the_text_names_each_light_that_blender_shows_in_clear_glass(tmp_path, case):
    """REFERENCE.md ("`bake --compare`") says which stage lights clear glass with nothing behind it
    shows. Each renderer draws one glass box and one live light. A glass pixel over code 1 (the
    PNG's rounding) shows the light, and the text names the kind of each that Blender shows."""
    given, want = GLASS_LIGHTS[case]
    z = given["z"]
    light = {"id": "one", "layer": "one", "kind": given["kind"], "position": [0, 0, z],
             "direction": [0, 0, -1 if z > 0 else 1], "size": [1, 1],
             "radius_m": given.get("radius_m", 0.3), "cone_deg": 40, "blend": 0,
             "sky_ground": "sky", "scale": 50, "glow": [], "live": True}
    glb = glass_glb(tmp_path / "glass.glb")
    cam = {"id": "eye", "position": [0, 0, 3], "target": [0, 0, 0], "fov_deg": 40, "width": 60,
           "height": 60}  # the camera of `drawn`
    result = runner.run_blender(compare.SCRIPT, [json.dumps({
        "glb": str(glb), "cameras": [cam], "lights": [light], "values": {}, "out": str(tmp_path),
        "samples": 16, "near": 0.01, "far": 1000})], timeout=HANG)
    assert result.ok, result.log[-2000:]
    blender = read_png((tmp_path / "blender-eye.png").read_bytes()) * 255
    with edge_page() as page:
        (browser,) = drawn(page, f"""
            const {{ GLTFLoader }} = await import('./vendor/loaders/GLTFLoader.js');
            const file = await fetch('data:;base64,{base64.b64encode(glb.read_bytes()).decode()}');
            root.add((await new GLTFLoader().parseAsync(await file.arrayBuffer(), '')).scene);
            root.add(...window.liveLights([{json.dumps(light)}], {{}}).made);
            return [shot()];""", size=60)
    glass = [p[p[..., 3] > 254.5][:, :3] for p in (blender, browser)]
    assert all(len(p) > 500 for p in glass)
    assert tuple(bool(p.max() > 1.5) for p in glass) == want
    text = " ".join((REPO / "REFERENCE.md").read_text().split())
    (stated,) = re.findall(r"clear glass with nothing behind it (.*?) A large \"in only one\"", text,
                           flags=re.IGNORECASE)
    assert not want[0] or re.search(rf"\b{given['kind']}\b", stated), stated


@pytest.mark.parametrize("bar, units", [("05-lamp", 1.0), ("07-room", 0.747)])
def test_the_clip_distances_follow_the_units(tmp_path, monkeypatch, bar, units):
    """Both sides get the same near and far, which are lengths in metres in the layout's units."""
    configs, specs = [], []
    monkeypatch.setattr(compare, "browser_page", lambda *, gpu=False: contextlib.nullcontext(
        ComparePage(SOFTWARE, configs)))

    def run_blender(script, args, *, timeout):
        specs.append(json.loads(args[0]))
        for cam in specs[0]["cameras"]:
            (tmp_path / f"blender-{cam['id']}.png").write_bytes(blank(cam))
        return runner.RunResult(True, 0, "")

    monkeypatch.setattr(compare.runner, "run_blender", run_blender)
    folder = REPO / "bars" / bar
    compare.compare(folder / "scene", folder / "stage.json", tmp_path)
    for given in (*configs, *specs):
        assert (given["near"], given["far"]) == pytest.approx((0.01 * units, 1000 * units))


@pytest.mark.blender
@pytest.mark.browser
@pytest.mark.parametrize("units", [1, 1000])
def test_a_scene_in_any_unit_is_drawn_whole(tmp_path, units):
    """A 1 m box 3 m from the camera, in metres and in millimetres, covers the same pixels on both
    sides. With one fixed far distance the box in millimetres is past it and is not drawn."""
    cam = {"id": "eye", "position": [0, 0, 3 * units], "target": [0, 0, 0], "fov_deg": 40,
           "width": 60, "height": 60}
    light = {"id": "one", "layer": "x", "kind": "sun", "position": [0, 0, 3 * units],
             "direction": [0, 0, -1], "size": None, "radius_m": 0, "cone_deg": None,
             "blend": None, "sky_ground": None, "scale": 1, "glow": [], "live": True}
    given = {"cameras": [cam], "lights": [light], "values": {},
             "near": compare.NEAR_M * units, "far": compare.FAR_M * units}
    glb = glass_glb(tmp_path / "glass.glb", units)
    (tmp_path / "x.exr").write_bytes(encode(np.zeros((2, 2, 3), np.float16)))
    (tmp_path / "bake.json").write_text(json.dumps({
        "bake": 1, "units": "irradiance/pi", "layout": "glass", "mode": "indirect", "size": 2,
        "uv_channel": {}, "unseen": [], "layers": {"x": {"picture": "x.exr"}}}))
    result = runner.run_blender(compare.SCRIPT, [json.dumps(
        given | {"glb": str(glb), "out": str(tmp_path), "samples": 1})], timeout=HANG)
    assert result.ok, result.log[-2000:]
    with (compare.serve({"/js/": compare.JS_DIR, "/bake/": tmp_path}) as base,
          compare.browser_page() as page):
        page.goto(f"{base}/js/compare.html")
        page.wait_for_function("window.compareReady === true")
        shot = compare.page_pictures(page, given | {"bake": "/bake/bake.json", "gpu": False}, HANG)
    browser = read_png(base64.b64decode(shot["pictures"]["eye"].split(",", 1)[1]))
    blender = read_png((tmp_path / "blender-eye.png").read_bytes())
    full = [(p[..., 3] >= 1).mean() for p in (blender, browser)]
    assert full == pytest.approx([0.217, 0.217], abs=0.01)


@pytest.mark.browser
@pytest.mark.parametrize("body", ["new Promise(() => {})",
                                  "(() => { const end = Date.now() + 20000; while (Date.now() < end); })()"])
def test_a_page_that_never_finishes_is_stopped(body):
    """The page waits for ever, or its script holds the page: the compare stops at its limit."""
    with edge_page() as page:
        page.evaluate(f"() => {{ window.renderCompare = async () => {body}; }}")
        began = time.monotonic()
        with pytest.raises(Exception, match="Timeout 1000ms"):
            compare.page_pictures(page, {}, 1)
    assert time.monotonic() - began < 15  # the browser is closed too


@pytest.mark.browser
def test_an_error_on_the_page_reaches_the_person():
    with edge_page() as page:
        page.evaluate("() => { window.renderCompare = async () => { throw new Error('no bake'); }; }")
        with pytest.raises(ManifestError, match="no bake"):
            compare.page_pictures(page, {}, 30)


# Three flat sheets, one behind another, each turned so that its edges cross the pixels at a slant.
SHEETS = """
const sheet = (color, z, turn) => {
  add(new THREE.PlaneGeometry(1, 1), new THREE.MeshBasicMaterial({ color }), 0, z).rotation.z = turn;
};
sheet(0x808080, -1, 0.3); sheet(0xffffff, 0, 0.7); sheet(0x000000, 0.5, 1.1);
const gl = renderer.getContext(), read = gl.readPixels.bind(gl);
window.reads = [];  // the bytes of each draw, as `picture` reads them
gl.readPixels = (...args) => { read(...args); window.reads.push(Array.from(args[6])); };
return [shot()];
"""


def in_pairs(four):
    """The mean of four draws (4, ...) as Chromium's software renderer takes it on an x86
    processor: of two pairs, then of the two means, each a byte rounded up at the half."""
    up = lambda a, b: (a + b + 1) // 2
    return up(up(four[0], four[1]), up(four[2], four[3]))


@pytest.mark.browser
def test_four_draws_smooth_an_edge_as_the_browser_does():
    """Flat sheets hide nothing close behind them, so the browser's own smoothing draws them
    right. The mean of the page's four draws is the same picture to the byte: it looks at the same
    four places in a pixel and averages the same sRGB bytes. On an Apple M2 the browser takes the
    exact mean, as the page does. On an x86 processor its software renderer averages bytes in pairs
    and rounds up twice (three white places and a black one give 192, not 191), so there its bytes
    must be that mean of the page's four draws, every one of them."""
    with edge_page() as page:
        (own,), own_reads = drawn(page, SHEETS, smooth=True, size=200), page.evaluate("reads")
        (four,), reads = drawn(page, SHEETS, size=200), page.evaluate("reads")
    assert {64, 191} <= set(four[..., 3].ravel()) and {64, 191} <= set(four[..., 0].ravel())
    # the colour's picture, then the cover's: one read each when smoothed, else four
    draws = np.array(reads).reshape(2, 4, 200, 200, 4)[:, :, ::-1]  # bottom row first
    colour, cover = np.round(draws.mean(axis=1))
    assert np.array_equal(four[..., 3], cover[..., 3])
    solid = cover[..., 3] == 255  # elsewhere the picture holds the colour over the cover
    assert np.array_equal(four[solid][:, :3], colour[solid][:, :3])
    own_bytes = np.array(own_reads).reshape(2, 200, 200, 4)[:, ::-1]
    assert np.array_equal(own, four) or np.array_equal(own_bytes, [in_pairs(d) for d in draws])


@pytest.mark.browser
def test_an_edge_before_the_empty_page_keeps_the_scenes_colour():
    """The page behind the edge of a white sheet is black. The picture holds the sheet's own white
    there, and in alpha how much of the pixel it covers, as Blender's file does."""
    with edge_page() as page:
        (got,) = drawn(page, "add(new THREE.PlaneGeometry(1, 1), new THREE.MeshBasicMaterial())"
                             ".rotation.z = 0.7; return [shot()];")
    edge = got[(got[..., 3] > 0) & (got[..., 3] < 255)]
    assert len(edge) > 100
    assert (edge[:, :3] == 255).all()


# A cloth of two layers 1.5 mm apart: a white one, folded in 50 steps, and a red one behind it.
FOLDED = """
const layer = (behind, color) => {
  const g = new THREE.PlaneGeometry(0.6, 1.2, 50, 60), p = g.getAttribute('position');
  const turns = 2 * Math.PI / 0.12;
  for (let i = 0; i < p.count; i++) {
    const x = p.getX(i), slope = 0.04 * turns * Math.cos(x * turns), long = Math.hypot(1, slope);
    p.setX(i, x + behind * slope / long);
    p.setZ(i, 0.04 * Math.sin(x * turns) - behind / long);
  }
  add(g, new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide }));
};
layer(0, 0xffffff); layer(0.0015, 0xff0000);
camera.position.set(0.15, 0.1, 1.2); camera.lookAt(0, 0, 0);
return [shot()];
"""


@pytest.mark.browser
def test_a_folded_cloth_hides_its_back_layer():
    """Three pixels or more inside its outline the cloth is white. The software renderer's own
    smoothing lets the red layer through there in 487 pixels; a graphics card shows none."""
    with edge_page() as page:
        (got,) = drawn(page, FOLDED, size=800)
    inside = full = got[..., 3] == 255
    for step in (1, 2, 3):
        for axis in (0, 1):
            inside = inside & np.roll(full, step, axis) & np.roll(full, -step, axis)
    assert inside.sum() > 50_000
    assert int((got[inside] != 255).any(axis=1).sum()) == 0


# The way of `--compare-gpu`: the command line, `compare`, the browser, the page's renderer.

class NamedPage:
    """A page whose WebGL a renderer of this name draws (None: it has no WebGL)."""

    def __init__(self, name):
        self.evaluate = lambda js: name


class ComparePage:
    """The compare page in a browser that `name` draws. It answers with blank pictures and adds the
    config it was given to `configs`."""

    def __init__(self, name, configs):
        self.name, self.configs = name, configs

    def on(self, event, call):
        pass

    def goto(self, url):
        pass

    def wait_for_function(self, js):
        pass

    def expect_console_message(self, predicate, *, timeout):
        return contextlib.nullcontext()

    def evaluate(self, js, config=None):
        if js == compare.RENDERER_JS:
            return self.name
        if config is not None:  # the call that starts the drawing gives nothing back
            self.configs.append(config[0])
            return None
        config = self.configs[-1]
        url = "data:image/png;base64," + base64.b64encode(blank(config["cameras"][0])).decode()
        return {"shot": {"pictures": {cam["id"]: url for cam in config["cameras"]},
                "skipped": ["sky"],
                "applied": 1, "baked": 1, "edge_on": {"near": ["desk/top"]}}}


def blank(cam):
    return png(np.zeros((cam["height"], cam["width"], 4), dtype=np.uint8), [0] * cam["height"])


@pytest.mark.parametrize("gpu", [False, True])
def test_the_flag_reaches_every_page_and_the_name_printed_is_the_pictures(tmp_path, monkeypatch,
                                                                          capsys, gpu):
    """`bake --compare` on bar 05, with the browser and Blender replaced. With `--compare-gpu`
    every browser it opens is asked for the card and the page is told so; without it none is. The
    note on the software renderer's eye-plane fault prints only where that renderer drew."""
    opened, configs = [], []

    def browser_page(*, gpu=False):
        opened.append(gpu)
        return contextlib.nullcontext(ComparePage(CARD if gpu else SOFTWARE, configs))

    def run_blender(script, args, *, timeout):
        spec = json.loads(args[0])
        for cam in spec["cameras"]:
            (Path(spec["out"]) / f"blender-{cam['id']}.png").write_bytes(blank(cam))
        return runner.RunResult(True, 0, "")

    monkeypatch.setattr(compare, "browser_page", browser_page)
    monkeypatch.setattr(compare.runner, "run_blender", run_blender)
    flag = ["--compare-gpu"] if gpu else []
    assert cli.main(["bake", str(BAR05 / "scene"), "--stage", str(BAR05 / "stage.json"),
                     "--compare", "--compare-out", str(tmp_path), *flag]) == 0
    assert len(opened) >= 2 and set(opened) == {gpu}
    assert [config["gpu"] for config in configs] == [gpu]
    out = capsys.readouterr().out
    assert f"COMPARE renderer: {CARD if gpu else SOFTWARE}\n" in out
    assert ("stands in the plane" in out) is not gpu
    assert "light 'sky' (hemisphere) has no live stand-in" in out  # the light's own kind


@pytest.mark.parametrize("gpu", [False, True])
def test_pictures_another_renderer_drew_are_refused_with_the_flag(tmp_path, monkeypatch, gpu):
    """The first page finds a card and the page that draws gets the software renderer: with the
    flag that stops the compare, and without it nothing was promised."""
    names = iter([CARD, SOFTWARE])
    monkeypatch.setattr(compare, "browser_page", lambda *, gpu=False: contextlib.nullcontext(
        ComparePage(next(names), [])))
    monkeypatch.setattr(compare.runner, "run_blender", lambda script, args, *, timeout: [
        (tmp_path / f"blender-{cam['id']}.png").write_bytes(blank(cam))
        for cam in json.loads(args[0])["cameras"]] and runner.RunResult(True, 0, ""))
    refused = pytest.raises(ManifestError, match="no graphics card") if gpu else (
        contextlib.nullcontext())
    with refused:
        compare.compare(BAR05 / "scene", BAR05 / "stage.json", tmp_path, gpu=gpu)


@pytest.mark.parametrize(("gpu", "args"), [(False, "CHROMIUM_ARGS"), (True, "GPU_ARGS")])
def test_the_browser_starts_on_the_renderer_asked_for(monkeypatch, gpu, args):
    seen = []

    def launch(*, args):
        seen.append(args)
        return SimpleNamespace(new_page=lambda: "page", close=lambda: None)

    play = SimpleNamespace(chromium=SimpleNamespace(launch=launch))
    monkeypatch.setattr(compare, "_playwright", lambda: lambda: contextlib.nullcontext(play))
    with compare.browser_page(gpu=gpu) as page:
        assert page == "page"
    assert seen == [getattr(compare, args)]
    assert "--use-angle=swiftshader" in compare.CHROMIUM_ARGS
    assert "--use-angle=swiftshader" not in compare.GPU_ARGS


@pytest.mark.browser
@pytest.mark.parametrize("gpu", [False, True])
def test_the_page_leaves_the_smoothing_to_a_card_and_is_named_by_its_own_canvas(gpu):
    """The shipped page after it drew bar 05's bake: `config.gpu` alone turns the browser's own
    smoothing on. `RENDERER_JS` asks the canvas that drew, whose one context it gets again: a
    second canvas would answer with the smoothing it is given here, the other way round."""
    bake = BAR05 / "scene" / "bake"
    with compare.serve({"/js/": compare.JS_DIR, "/bake/": bake}) as base, \
            compare.browser_page() as page:
        page.goto(f"{base}/js/compare.html")
        page.wait_for_function("window.compareReady === true")
        page.evaluate("config => window.renderCompare(config)", {
            "bake": "/bake/bake.json", "values": {}, "lights": [], "cameras": [], "gpu": gpu})
        asked = compare.RENDERER_JS.split("const names")[0].replace(
            "getContext('webgl2')", f"getContext('webgl2', {{ antialias: {json.dumps(not gpu)} }})")
        assert page.evaluate(asked + "return gl.getContextAttributes().antialias; }") is gpu


@pytest.mark.parametrize("name", [
    None, SOFTWARE, "ANGLE (Mesa, llvmpipe (LLVM 15.0.7, 256 bits), OpenGL 4.5)",
    "ANGLE (Microsoft, Microsoft Basic Render Driver Direct3D11 vs_5_0 ps_5_0)",
    "ANGLE (Apple, Apple Software Renderer, OpenGL 4.1)"])
def test_a_graphics_card_that_is_not_there_stops_the_compare(name):
    with pytest.raises(ManifestError, match=r"--compare-gpu.*no graphics card.*Leave the flag out"):
        compare.renderer_name(NamedPage(name), gpu=True)


def test_a_graphics_card_is_taken_by_its_name():
    assert compare.renderer_name(NamedPage(CARD), gpu=True) == CARD


@pytest.mark.browser
def test_a_browser_without_a_card_is_refused(monkeypatch):
    monkeypatch.setattr(compare, "GPU_ARGS", [*compare.GPU_ARGS, "--disable-gpu"])
    with compare.browser_page(gpu=True) as page, pytest.raises(ManifestError, match="no graphics"):
        compare.renderer_name(page, gpu=True)


@pytest.mark.browser
def test_the_software_renderer_draws_by_default():
    with compare.browser_page() as page:
        assert "swiftshader" in compare.renderer_name(page, gpu=False).lower()


def test_a_missing_card_stops_before_the_bake(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(compare, "browser_page",
                        lambda *, gpu: contextlib.nullcontext(NamedPage(None)))
    monkeypatch.setattr(cli.bake_module, "plan_bake", lambda *a: pytest.fail("the bake was planned"))
    assert cli.main(["bake", str(tmp_path), "--stage", "s.json", "--compare", "--compare-gpu"]) == 2
    assert "no graphics card" in capsys.readouterr().err


def test_compare_gpu_needs_compare(tmp_path, capsys):
    assert cli.main(["bake", str(tmp_path), "--stage", "s.json", "--compare-gpu"]) == 2
    assert "--compare-gpu go with --compare" in capsys.readouterr().err


def test_three_js_still_blurs_a_see_through_surface_by_a_number_of_pixels():
    """REFERENCE.md ("`bake --compare`") states a limit: a rough see-through surface changes with
    the camera's distance and the picture's size, because three.js takes its blur from the picture's
    width alone. When this fails, a newer copy of three.js may have changed that: measure it again
    and correct the text there, in AGENTS.md and in the bars that quote it."""
    source = (compare.JS_DIR / "vendor" / "three.module.min.js").read_text()
    line = ("float lod = log2( transmissionSamplerSize.x ) * "
            "applyIorToRoughness( roughness, ior );")
    assert source.count(line) == 1
