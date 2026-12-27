"""The kit's light mixer (`js/bake-mixer.js`) in headless Chromium.

Each test loads the shipped page `js/compare.html` (it holds the import map for three.js), builds
a tiny bake in the page (two 4x4 layers of known values) and reads the light map back.
"""

import json
import struct

import numpy as np
import pytest
from core.test_bake_record import bad_records

from model_kit import compare
from model_kit.core.manifest.stage import LIGHT_KINDS

pytestmark = pytest.mark.browser

# Shared by every test: three.js, the mixer, a renderer, a 4x4 two-layer bake and a mesh to put a
# light map on. Pictures are RGBA float32, top row first.
PRELUDE = """
const THREE = await import('three');
const m = await import('/js/bake-mixer.js');
const renderer = new THREE.WebGLRenderer({ canvas: document.createElement('canvas') });
const picture = (f) => {
  const data = new Float32Array(4 * 4 * 4);
  for (let i = 0; i < 16; i++) data.set([...f(i), 1], i * 4);
  return { width: 4, height: 4, data };
};
const pictures = {
  x: picture((i) => [i * 0.02, 0.1, 0.3]),
  y: picture((i) => [0.05, i * 0.01, 0.2]),
};
const makeInfo = (extra) => ({ bake: 1, units: 'irradiance/pi', layout: 't', mode: 'full', size: 4, uv_channel: { 'a/body': 1 },
  unseen: [], layers: { x: {}, y: {} }, ...extra });
const mesh = (name) => {
  const geometry = new THREE.PlaneGeometry(2, 2);
  geometry.setAttribute('uv1', geometry.attributes.uv);
  const made = new THREE.Mesh(geometry, new THREE.MeshLambertMaterial({ color: 0xffffff }));
  made.name = name;
  return made;
};
const expected = (values) => {
  const out = new Float32Array(64);
  for (const [name, pic] of Object.entries(pictures)) {
    const { color = [1, 1, 1], strength = 1 } = values[name] || {};
    for (let i = 0; i < 16; i++) for (let c = 0; c < 3; c++) {
      out[i * 4 + c] += pic.data[i * 4 + c] * color[c] * strength * m.UNITS;
    }
  }
  return out;
};
const worst = (a, b) => {
  let w = 0;
  for (let i = 0; i < 16; i++) for (let c = 0; c < 3; c++) w = Math.max(w, Math.abs(a[i * 4 + c] - b[i * 4 + c]));
  return w;
};
const biggest = (a) => Math.max(...a.filter((_, i) => i % 4 < 3));
const setup = (info, nodes) => {
  const root = new THREE.Group();
  nodes.forEach((n) => root.add(n));
  const bake = m.makeBake(info, pictures, renderer);
  m.applyBake(root, bake);
  return { root, bake };
};
"""

VALUES = ("{ x: { color: [1, 0.5, 0.25], strength: 1.5 }, "
          "y: { color: [0.5, 1, 0.75], strength: 2 } }")

# For the reflection tests, after PRELUDE: a 64 x 32 reflection picture per layer for one point
# `p`, which placement `a` (the part `a/body`) takes; a panel of a given material facing a camera
# from `facing`; and the linear colour drawn at the middle of the picture. `refl` builds a bake
# with reflection pictures `pics` ({layer: picture}), or none when `pics` is null.
REFLECT = """
const W = 64, H = 32;
const filled = (f) => {
  const data = new Float32Array(W * H * 4);
  for (let row = 0; row < H; row++) for (let col = 0; col < W; col++) {
    data.set([...f(row, col), 1], (row * W + col) * 4);
  }
  return { width: W, height: H, data };
};
const even = (v) => filled(() => [v, v, v]);
const reflInfo = () => makeInfo({ reflection_units: 'radiance', reflections: { p: {
  position: [0, 0, 1], size: W, placements: ['a'],
  pictures: { x: 'reflect-p-x.exr', y: 'reflect-p-y.exr' } } } });
const refl = (pics, nodes, values) => {
  const root = new THREE.Group();
  nodes.forEach((n) => root.add(n));
  const bake = pics === null ? m.makeBake(makeInfo(), pictures, renderer)
                             : m.makeBake(reflInfo(), pictures, renderer, { p: pics });
  bake.values = values;
  m.applyBake(root, bake);
  return { root, bake };
};
// a 2 m panel at the origin whose front faces `normal`, its light map on UV set 1
const panel = (material, normal = [0, 0, 1], name = 'a/body') => {
  const geometry = new THREE.PlaneGeometry(2, 2);
  geometry.setAttribute('uv1', geometry.attributes.uv);
  const made = new THREE.Mesh(geometry, material);
  made.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1),
                                     new THREE.Vector3(...normal).normalize());
  made.name = name;
  return made;
};
const metal = (roughness) => new THREE.MeshStandardMaterial({ color: 0xffffff, metalness: 1, roughness });
// the linear RGBA float32 pixels of an 8 x 8 picture of `root` seen from 4 m along `from`, and
// the middle one's colour
const draw = (root, from = [0, 0, 1]) => {
  const scene = new THREE.Scene();
  scene.add(root);
  const camera = new THREE.PerspectiveCamera(20, 1, 0.1, 100);
  camera.position.set(...from.map((c) => 4 * c));
  camera.lookAt(0, 0, 0);
  const target = new THREE.WebGLRenderTarget(8, 8, { type: THREE.FloatType });
  renderer.setRenderTarget(target);
  renderer.render(scene, camera);
  const out = new Float32Array(8 * 8 * 4);
  renderer.readRenderTargetPixels(target, 0, 0, 8, 8, out);
  renderer.setRenderTarget(null);
  return { all: Array.from(out), middle: Array.from(out.slice((4 * 8 + 4) * 4, (4 * 8 + 4) * 4 + 3)) };
};
const XONLY = { x: { color: [1, 1, 1], strength: 1 }, y: { color: [1, 1, 1], strength: 0 } };
"""


def run_reflect(page, body):
    return page.run_js(REFLECT + body)


def equirect_direction(row: int, col: int, width: int) -> np.ndarray:
    """The direction a pixel of a reflection picture (`width` x `width / 2`, top row first) looks
    along: the middle column along +x, a column further right toward +z, the top row up. The
    inverse of where `test/blender/test_bake_reflect.py` (`patch_offset`) expects a light, a
    layout that test checks against a real Cycles bake."""
    phi = ((col + 0.5) / width - 0.5) * 2 * np.pi  # atan2(z, x)
    lat = (0.5 - (row + 0.5) / (width // 2)) * np.pi  # asin(y)
    return np.array([np.cos(lat) * np.cos(phi), np.sin(lat), np.cos(lat) * np.sin(phi)])


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    return tmp_path_factory.mktemp("data")


@pytest.fixture(scope="module")
def page(data):
    routes = {"/js/": compare.JS_DIR, "/data/": data}
    with compare.serve(routes) as base, compare.browser_page() as page:
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto(f"{base}/js/compare.html")
        page.wait_for_function("window.compareReady === true")
        page.run_js = lambda body: page.evaluate(f"async () => {{ {PRELUDE} {body} }}")
        yield page
        assert errors == []


def test_mixer_sums_layers(page):
    got = page.run_js(f"""
      const values = {VALUES};
      const {{ bake }} = setup(makeInfo(), [mesh('a/body')]);
      m.setLights(bake, values);
      const want = expected(values);
      return {{ error: worst(m.readTarget(bake, 1), want), size: biggest(want) }};""")
    assert got["size"] > 0.5  # a sum worth reading, not a row of zeros
    assert got["error"] < 1e-3


def test_mixer_scales_by_strength(page):
    got = page.run_js("""
      const { bake } = setup(makeInfo(), [mesh('a/body')]);
      const once = (strength) => {
        const values = { x: { color: [1, 1, 1], strength }, y: { color: [1, 1, 1], strength: 0 } };
        m.setLights(bake, values);
        return { error: worst(m.readTarget(bake, 1), expected(values)), top: biggest(m.readTarget(bake, 1)) };
      };
      return [once(0.5), once(1), once(3)];""")
    assert [round(g["top"] / got[1]["top"], 3) for g in got] == [0.5, 1.0, 3.0]
    assert max(g["error"] for g in got) < 1e-3


def test_mixer_zero_strength_gives_zero(page):
    got = page.run_js("""
      const { bake } = setup(makeInfo(), [mesh('a/body')]);
      const off = { x: { color: [1, 1, 1], strength: 0 }, y: { color: [1, 1, 1], strength: 0 } };
      m.setLights(bake, off);
      const dark = biggest(m.readTarget(bake, 1));
      const onlyY = { x: { color: [1, 1, 1], strength: 0 }, y: { color: [1, 1, 1], strength: 1 } };
      m.setLights(bake, onlyY);
      return { dark, error: worst(m.readTarget(bake, 1), expected(onlyY)) };""")
    assert got["dark"] == 0
    assert got["error"] < 1e-3


def test_mixer_uses_the_recorded_channel(page):
    got = page.run_js("""
      const info = makeInfo({ uv_channel: { 'a/body': 1, 'a/plain': 0 } });
      const one = mesh('a/body'), zero = mesh('a/plain');
      setup(info, [one, zero]);
      return [one.material.lightMap.channel, zero.material.lightMap.channel,
              one.material.lightMap === zero.material.lightMap];""")
    assert got == [1, 0, False]


def test_mixer_counts_the_baked_parts_it_found(page):
    """`applyBake` returns how many baked parts got a light map: a part the bake names and the
    scene lacks is not counted; a part with two meshes (a group) counts once."""
    got = page.run_js("""
      const info = makeInfo({ uv_channel: { 'a/body': 1, 'a/lid': 1, 'a/missing': 1 } });
      const group = new THREE.Group();
      group.name = 'a/lid';
      group.add(mesh('lid-top'), mesh('lid-side'));
      const root = new THREE.Group();
      root.add(mesh('a/body'), group, mesh('b/moves'));
      return m.applyBake(root, m.makeBake(info, pictures, renderer));""")
    assert got == 2


def test_mixer_skips_unseen(page):
    got = page.run_js("""
      const info = makeInfo({ unseen: ['a/hidden'] });
      const hidden = mesh('a/hidden'), live = mesh('b/moves');
      const held = live.material;
      const { bake } = setup(info, [mesh('a/body'), hidden, live]);
      m.setLights(bake, {});
      return [hidden.material.lightMap, live.material.lightMap, live.material === held];""")
    assert got == [None, None, True]


def test_mixer_full_mode_turns_live_light_off_on_still_meshes(page):
    got = page.run_js("""
      const shade = (mode, name) => {
        const info = makeInfo({ mode });
        const scene = new THREE.Scene();
        const light = new THREE.DirectionalLight(0xffffff, 1);
        light.position.set(0, 0, 5);
        scene.add(light, light.target);
        const { root, bake } = setup(info, [mesh(name)]);
        scene.add(root);
        m.setLights(bake, { x: { color: [1, 1, 1], strength: 1 }, y: { color: [1, 1, 1], strength: 0 } });
        const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 100);
        camera.position.set(0, 0, 4);
        const target = new THREE.WebGLRenderTarget(8, 8);
        const pixel = () => {
          renderer.setRenderTarget(target);
          renderer.render(scene, camera);
          const out = new Uint8Array(4 * 8 * 8);
          renderer.readRenderTargetPixels(target, 0, 0, 8, 8, out);
          renderer.setRenderTarget(null);
          return Array.from(out.slice((4 * 8 + 4) * 4, (4 * 8 + 4) * 4 + 3));
        };
        light.intensity = 1;
        const lit = pixel();
        light.intensity = 0;
        return { lit, unlit: pixel() };
      };
      return { still: shade('full', 'a/body'), live: shade('full', 'b/moves'),
               indirect: shade('indirect', 'a/body') };""")
    still, live, indirect = got["still"], got["live"], got["indirect"]
    assert still["lit"] == still["unlit"] and max(still["lit"]) > 0  # light map only
    assert live["lit"] != live["unlit"]
    assert indirect["lit"] != indirect["unlit"]


COATED = {
    "a clear coat": "{ clearcoat: 1, clearcoatRoughness: 0.3 }",
    "a sheen": "{ sheen: 1, sheenRoughness: 0.8, sheenColor: 0xffffff }",
    "both": "{ clearcoat: 1, clearcoatRoughness: 0.3, sheen: 1, sheenRoughness: 0.8, sheenColor: 0xffffff }",
}


@pytest.mark.parametrize("finish", COATED)
def test_full_mode_turns_live_light_off_on_a_coat_and_a_sheen(page, finish):
    """A coat and a sheen gather their direct light in sums of their own. In a `full` bake a live
    light changes no pixel of such a part, seen head on or from the side (a sheen is close to
    nothing head on). In an `indirect` bake it does."""
    got = run_reflect(page, f"""
      const shade = (mode, from) => {{
        const part = panel(new THREE.MeshPhysicalMaterial({{ roughness: 0.6, ...{COATED[finish]} }}));
        const {{ root }} = setup(makeInfo({{ mode }}), [part]);
        const light = new THREE.DirectionalLight(0xffffff, 3);
        light.position.set(0.5, 0, 5);
        root.add(light, light.target);
        const lit = draw(root, from).all;
        light.intensity = 0;
        const unlit = draw(root, from).all;
        return Math.max(...lit.map((v, i) => Math.abs(v - unlit[i])));
      }};
      return [[0, 0, 1], [0.8, 0, 0.6]].map((from) => [shade('full', from), shade('indirect', from)]);""")
    assert [full for full, _ in got] == [0, 0]
    assert max(live for _, live in got) > 1e-3


def test_a_bake_with_more_layers_than_the_card_reads_is_refused(page):
    """`maxTextures` layers still sum right; one more would draw a black map and say nothing."""
    got = page.run_js("""
      const most = renderer.capabilities.maxTextures;
      const many = (count) => {
        const names = Array.from({ length: count }, (_, i) => `l${i}`);
        const info = makeInfo({ layers: Object.fromEntries(names.map((n) => [n, {}])) });
        const root = new THREE.Group();
        root.add(mesh('a/body'));
        const bake = m.makeBake(info, Object.fromEntries(names.map((n) => [n, pictures.y])), renderer);
        m.applyBake(root, bake);
        return m.readTarget(bake, 1)[2] / (0.2 * count * m.UNITS);
      };
      const out = { most, sum: many(most) };
      try { many(most + 1); } catch (e) { out.over = e.message; }
      return out;""")
    assert got["sum"] == pytest.approx(1, abs=1e-3)
    assert f"{got['most'] + 1} layers" in got["over"] and f"reads {got['most']}" in got["over"]


def test_a_layer_picture_of_another_size_is_refused(page):
    got = page.run_js("""
      try { m.makeBake(makeInfo({ size: 8 }), pictures, renderer); } catch (e) { return e.message; }
      return 'went on';""")
    assert 'layer "x" is 4x4, not 8x8' in got


def write_exr(path, rows):
    """An uncompressed half-float EXR of `rows` ((h, w, 3) floats, top row first)."""
    height, width, _ = rows.shape

    def attr(name, kind, data):
        return name.encode() + b"\0" + kind.encode() + b"\0" + struct.pack("<i", len(data)) + data

    chans = b"".join(c.encode() + b"\0" + struct.pack("<i", 1) + b"\0\0\0\0"
                     + struct.pack("<ii", 1, 1) for c in "BGR") + b"\0"
    box = struct.pack("<iiii", 0, 0, width - 1, height - 1)
    head = (b"\x76\x2f\x31\x01" + struct.pack("<i", 2) + attr("channels", "chlist", chans)
            + attr("compression", "compression", b"\0") + attr("dataWindow", "box2i", box)
            + attr("displayWindow", "box2i", box) + attr("lineOrder", "lineOrder", b"\0")
            + attr("pixelAspectRatio", "float", struct.pack("<f", 1))
            + attr("screenWindowCenter", "v2f", struct.pack("<ff", 0, 0))
            + attr("screenWindowWidth", "float", struct.pack("<f", 1)) + b"\0")
    size = 3 * width * 2
    at = len(head) + 8 * height
    body, table = b"", b""
    for y in range(height):
        table += struct.pack("<Q", at + len(body))
        body += struct.pack("<ii", y, size)
        for c in (2, 1, 0):  # B, G, R
            body += rows[y, :, c].astype("<f2").tobytes()
    path.write_bytes(head + table + body)


def write_two_by_two(data):
    """`bake.json` and its one layer `x.exr`, a 2 x 2 picture, in `data`; returns the picture."""
    rows = np.array([[[0.25, 0.5, 1], [0.5, 0.5, 1]], [[0.75, 0.5, 1], [1.0, 0.5, 1]]])
    write_exr(data / "x.exr", rows)
    (data / "bake.json").write_text(json.dumps({
        "bake": 1, "units": "irradiance/pi",
        "layout": "t", "mode": "full", "size": 2, "uv_channel": {"a/body": 0}, "unseen": [],
        "layers": {"x": {"picture": "x.exr"}}}))
    return rows


def test_mixer_reads_a_picture_top_row_first(page, data):
    """A real EXR file through `loadBake`: the picture's top row is row 0 of the light map."""
    rows = write_two_by_two(data)
    got = page.evaluate("""async () => {
      const THREE = await import('three');
      const m = await import('/js/bake-mixer.js');
      const renderer = new THREE.WebGLRenderer({ canvas: document.createElement('canvas') });
      const bake = await m.loadBake('/data/bake.json', renderer);
      const geometry = new THREE.PlaneGeometry(1, 1);
      const root = new THREE.Group();
      const mesh = new THREE.Mesh(geometry, new THREE.MeshLambertMaterial());
      mesh.name = 'a/body';
      root.add(mesh);
      m.applyBake(root, bake);
      m.setLights(bake, { x: { color: [1, 1, 1], strength: 1 / m.UNITS } });
      return Array.from(m.readTarget(bake, 0));
    }""")
    mixed = np.array(got).reshape(2, 2, 4)[:, :, :3]
    assert np.allclose(mixed, rows, atol=1e-3)


def test_a_bake_from_file_bytes_matches_the_fetched_one(page, data):
    """`bakeFromFiles` takes the .exr bytes a page holds itself: same light map as `loadBake`."""
    write_two_by_two(data)  # its own files: the tests run in any order
    got = page.evaluate("""async () => {
      const THREE = await import('three');
      const m = await import('/js/bake-mixer.js');
      const renderer = new THREE.WebGLRenderer({ canvas: document.createElement('canvas') });
      const info = await (await fetch('/data/bake.json')).json();
      const bytes = await (await fetch('/data/x.exr')).arrayBuffer();
      const read = (bake) => {
        const mesh = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.MeshLambertMaterial());
        mesh.name = 'a/body';
        const root = new THREE.Group();
        root.add(mesh);
        m.applyBake(root, bake);
        m.setLights(bake, { x: { color: [1, 1, 1], strength: 1 / m.UNITS } });
        return Array.from(m.readTarget(bake, 0));
      };
      let refused = '';
      try { m.bakeFromFiles(info, {}, renderer); } catch (e) { refused = e.message; }
      return [read(m.bakeFromFiles(info, { x: bytes }, renderer)),
              read(await m.loadBake('/data/bake.json', renderer)), refused];
    }""")
    assert got[0] == got[1] and max(got[0]) > 0.9
    assert 'no picture file for the layer "x"' in got[2]


def test_strength_from_a_three_js_intensity(page):
    """A layer's `strength` is Blender's: a three.js sun of 1 is strength 1, a three.js point or
    spot of 1 candela is 4 pi watts, a three.js hemisphere of 1 is a world of 1 / pi. An area
    light has no factor and is refused."""
    got = page.run_js("""
      const kinds = ['sun', 'point', 'spot', 'hemisphere'];
      const out = Object.fromEntries(kinds.map((k) => [k, m.strengthFromThree(k, 2)]));
      try { m.strengthFromThree('area', 1); out.area = null; } catch (e) { out.area = e.message; }
      return out;""")
    assert got["sun"] == pytest.approx(2.0)
    assert got["point"] == pytest.approx(8 * np.pi) and got["spot"] == pytest.approx(8 * np.pi)
    assert got["hemisphere"] == pytest.approx(2 / np.pi)
    assert '"area"' in got["area"]


def test_the_mixer_knows_every_kind_of_light_a_stage_may_hold(page):
    """Each kind has a factor from three.js, but for an area light, which has no live stand-in."""
    assert sorted(page.run_js("return Object.keys(m.STRENGTH_PER_THREE);")) == sorted(
        set(LIGHT_KINDS) - {"area"})


def test_mixer_refuses_a_key_that_is_no_layer(page):
    got = page.run_js("""
      const { bake } = setup(makeInfo(), [mesh('a/body')]);
      try { m.setLights(bake, { z: { color: [1, 1, 1], strength: 1 } }); return null; }
      catch (e) { return e.message; }""")
    assert '"z"' in got and "x, y" in got


def test_a_live_stand_in_takes_the_lights_scale(page):
    got = page.run_js("""
      const base = { position: [0, 1, 0], direction: [0, -1, 0], cone_deg: 30, blend: 0.2,
                     size: null, radius_m: null, sky_ground: null, layer: 'x', glow: [] };
      const lights = [{ ...base, id: 'p', kind: 'point', direction: null, scale: 0.25 },
                      { ...base, id: 's', kind: 'spot', scale: 0.25 },
                      { ...base, id: 'u', kind: 'sun', scale: 1 }];
      const { made } = window.liveLights(lights, { x: { color: [1, 1, 1], strength: 4 * Math.PI } });
      return made.filter((o) => o.isLight).map((o) => [o.type, o.intensity]);""")
    assert got == [["PointLight", pytest.approx(0.25)], ["SpotLight", pytest.approx(0.25)],
                   ["DirectionalLight", pytest.approx(4 * np.pi)]]


def test_tune_lights_gives_made_lights_the_values_a_fresh_make_would(page):
    """A page that changes its look retunes the lights it already made: each ends at the colour
    and intensity `liveLights` gives a new light at those values, the hemisphere in its half."""
    got = page.run_js("""
      const base = { position: [0, 1, 0], direction: [0, -1, 0], cone_deg: 30, blend: 0.2,
                     size: null, radius_m: null, glow: [] };
      const lights = [{ ...base, id: 'p', kind: 'point', direction: null, sky_ground: null, layer: 'a', scale: 0.25 },
                      { ...base, id: 'u', kind: 'sun', sky_ground: null, layer: 'b', scale: 1 },
                      { ...base, id: 'g', kind: 'hemisphere', sky_ground: 'ground', layer: 'b', scale: 1 }];
      const day = { a: { color: [1, 1, 1], strength: 2 }, b: { color: [1, 0.5, 0.25], strength: 3 } };
      const night = { a: { color: [1, 0.5, 0], strength: 8 }, b: { color: [0.2, 0.4, 1], strength: 0.5 } };
      const read = (made) => made.filter((o) => o.isLight).map((o) =>
        [o.name, o.intensity, o.color.toArray(), o.groundColor ? o.groundColor.toArray() : null]);
      const { made } = m.liveLights(lights, day);
      const before = read(made);
      m.tuneLights(made, lights, night);
      let refused = '';
      try { m.tuneLights(made, lights.slice(1), night); } catch (e) { refused = e.message; }
      return [before, read(made), read(m.liveLights(lights, night).made), refused];""")
    before, tuned, fresh, refused = got
    assert tuned == fresh and tuned != before
    assert tuned[2][2] == [0, 0, 0] and tuned[2][3] == pytest.approx([0.2, 0.4, 1])
    assert '"p"' in refused


def test_a_light_the_bake_holds_gets_no_live_stand_in(page):
    """A record with `live: false` is on one of the stage's `full_layers`: the bake holds its
    direct light, so a live light for it would light every still piece twice."""
    got = page.run_js("""
      const base = { position: [0, 1, 0], direction: [0, -1, 0], cone_deg: null, blend: null,
                     size: null, radius_m: null, glow: [], scale: 1 };
      const lights = [{ ...base, id: 'sky', kind: 'hemisphere', sky_ground: 'sky', layer: 'sky', live: false },
                      { ...base, id: 'sun', kind: 'sun', sky_ground: null, layer: 'sun', live: true }];
      const { made, skipped, baked } = m.liveLights(lights);
      return [made.filter((o) => o.isLight).map((o) => o.name), skipped, baked];""")
    assert got == [["sun"], [], ["sky"]]


def test_a_live_stand_in_is_named_by_its_light_and_carries_its_layer(page):
    got = page.run_js("""
      const base = { position: [0, 1, 0], direction: [0, -1, 0], cone_deg: 30, blend: 0.2,
                     size: [1, 1], radius_m: null, sky_ground: 'sky', glow: [], scale: 1 };
      const lights = [{ ...base, id: 'lamp.bulb', kind: 'spot', layer: 'lamp' },
                      { ...base, id: 'sky', kind: 'hemisphere', layer: 'sky' },
                      { ...base, id: 'pane', kind: 'area', layer: 'sky' }];
      const { made, skipped } = m.liveLights(lights);
      return [made.filter((o) => o.isLight).map((o) => [o.name, o.userData.layer, o.intensity]), skipped];""")
    assert got == [[["lamp.bulb", "lamp", pytest.approx(1 / (4 * np.pi))],
                    ["sky", "sky", pytest.approx(np.pi)]], ["pane"]]


# For the glow tests, after PRELUDE: one light per layer, `x`'s listing the shade `a/shade` and
# `y`'s listing it too, so the light that reaches the shade is the sum of both layers, and the
# shade (`cloth`) has a base colour that is not white, so its glow is that sum times its own
# colour; `emissive` reads a mesh's emissive and `shown` the linear colour drawn at the middle of
# a picture of it with no light at all, so what shows is the glow alone.
GLOW = """
const record = (id, layer, glow) => ({ id, kind: 'point', layer, glow, position: [0, 1, 0],
  direction: null, size: null, cone_deg: null, blend: null, radius_m: null, sky_ground: null,
  scale: 1, live: false });
const lights = [record('a.bulb', 'x', ['a/shade']), record('b.bulb', 'y', ['a/shade'])];
const lit = { x: { color: [1, 0.5, 0.25], strength: 0, glow: 0.4 },
              y: { color: [0.5, 1, 0.75], strength: 0, glow: 0.2 } };
const unlit = { x: { color: [1, 0.5, 0.25], strength: 0, glow: 0 },
                y: { color: [0.5, 1, 0.75], strength: 0 } };
const BASE = [0.9, 0.6, 0.3];
const reach = [1 * 0.4 + 0.5 * 0.2, 0.5 * 0.4 + 1 * 0.2, 0.25 * 0.4 + 0.75 * 0.2];
const want = reach.map((c, i) => c * BASE[i]);
const cloth = (name) => {
  const made = mesh(name);
  made.material.color.setRGB(...BASE, THREE.LinearSRGBColorSpace);
  return made;
};
const emissive = (made) => made.material.emissive.toArray();
const shown = (made) => {
  const scene = new THREE.Scene();
  const parent = made.parent;
  scene.add(made);
  const camera = new THREE.PerspectiveCamera(20, 1, 0.1, 100);
  camera.position.set(0, 0, 4);
  camera.lookAt(0, 0, 0);
  const target = new THREE.WebGLRenderTarget(8, 8, { type: THREE.FloatType });
  renderer.setRenderTarget(target);
  renderer.render(scene, camera);
  const out = new Float32Array(8 * 8 * 4);
  renderer.readRenderTargetPixels(target, 0, 0, 8, 8, out);
  renderer.setRenderTarget(null);
  if (parent) parent.add(made);
  return Array.from(out.slice((4 * 8 + 4) * 4, (4 * 8 + 4) * 4 + 3));
};
"""


def run_glow(page, body):
    return page.run_js(GLOW + body)


def test_a_glow_part_shows_its_layers_colour_times_glow_times_its_own_colour(page):
    """The shade's emissive, and what a picture of it with no light shows, is the sum over both
    layers of colour times `glow`, times the shade's own base colour: light through a cloth takes
    the cloth's colour."""
    got = run_glow(page, """
      const shade = cloth('a/shade');
      const root = new THREE.Group();
      root.add(shade);
      const made = m.glowParts(root, lights, lit);
      return { made: made.map((o) => o.name), emissive: emissive(shade), drawn: shown(shade), want };""")
    assert got["made"] == ["a/shade"]
    assert got["emissive"] == pytest.approx(got["want"], abs=1e-6)
    assert got["drawn"] == pytest.approx(got["want"], abs=1e-3)


def test_a_part_that_shares_the_glow_parts_material_stays_dark(page):
    got = run_glow(page, """
      const shade = cloth('a/shade');
      const base = mesh('a/base');
      base.material = shade.material;
      const root = new THREE.Group();
      root.add(shade, base);
      m.glowParts(root, lights, lit);
      return { own: shade.material !== base.material, base: emissive(base), drawn: shown(base),
               shade: emissive(shade) };""")
    assert got["own"]
    assert got["base"] == [0, 0, 0] and got["drawn"] == [0, 0, 0]
    assert max(got["shade"]) > 0


def test_a_look_with_no_glow_turns_the_glow_part_dark_again(page):
    got = run_glow(page, """
      const shade = cloth('a/shade');
      const root = new THREE.Group();
      root.add(shade);
      const made = m.glowParts(root, lights, lit);
      const before = shown(shade);
      m.tuneGlow(made, lights, unlit);
      return { before, after: shown(shade), emissive: emissive(shade) };""")
    assert max(got["before"]) > 0.3
    assert got["emissive"] == [0, 0, 0]
    assert got["after"] == [0, 0, 0]


def test_a_page_that_opens_with_no_glow_lights_up_when_its_look_changes(page):
    """A glow part starts dark (the page's first look has no glow) and still has a material of its
    own, so a later look with glow lights it, and only it."""
    got = run_glow(page, """
      const shade = cloth('a/shade');
      const base = mesh('a/base');
      base.material = shade.material;
      const root = new THREE.Group();
      root.add(shade, base);
      const made = m.glowParts(root, lights, unlit);
      const before = shown(shade);
      m.tuneGlow(made, lights, lit);
      return { made: made.map((o) => o.name), before, after: shown(shade), base: emissive(base),
               want };""")
    assert got["made"] == ["a/shade"]
    assert got["before"] == [0, 0, 0]
    assert got["after"] == pytest.approx(got["want"], abs=1e-3)
    assert got["base"] == [0, 0, 0]


@pytest.mark.parametrize("order", ["glow first", "bake first"])
def test_glow_and_light_map_both_hold_in_either_order(page, order):
    """`applyBake` clones a material and `Material.clone` drops `onBeforeCompile`: whichever call
    comes second, the shade keeps its light map, its full-mode shader (its cache key) and its
    glow."""
    first, second = (("glow", "bake") if order == "glow first" else ("bake", "glow"))
    got = run_glow(page, f"""
      const shade = cloth('a/shade');
      const root = new THREE.Group();
      root.add(shade);
      const info = makeInfo({{ uv_channel: {{ 'a/shade': 1 }}, lights }});
      const bake = m.makeBake(info, pictures, renderer);
      bake.values = lit;
      const steps = {{ glow: () => m.glowParts(root, lights, lit), bake: () => m.applyBake(root, bake) }};
      steps['{first}']();
      steps['{second}']();
      return {{ light_map: shade.material.lightMap === bake.targets.get(1).texture,
               key: shade.material.customProgramCacheKey(), emissive: emissive(shade), want }};""")
    assert got["light_map"]
    assert got["key"] == "bake-still"
    assert got["emissive"] == pytest.approx(got["want"], abs=1e-6)


def test_a_glow_parts_base_picture_colours_its_glow(page):
    """A glow part with a base picture (`map`) shows it in its glow too (`emissiveMap`): an even
    picture of 0.5 halves the drawn glow."""
    got = run_glow(page, """
      const shade = cloth('a/shade');
      const map = new THREE.DataTexture(new Float32Array([0.5, 0.5, 0.5, 1]), 1, 1,
                                        THREE.RGBAFormat, THREE.FloatType);
      map.needsUpdate = true;
      shade.material.map = map;
      const root = new THREE.Group();
      root.add(shade);
      m.glowParts(root, lights, lit);
      return { same: shade.material.emissiveMap === map, drawn: shown(shade), want };""")
    assert got["same"]
    assert got["drawn"] == pytest.approx([0.5 * w for w in got["want"]], abs=1e-3)


def test_a_glow_name_that_is_no_mesh_throws_and_names_it(page):
    got = run_glow(page, """
      const root = new THREE.Group();
      root.add(mesh('a/shade'));
      const ghost = [...lights, record('c.bulb', 'x', ['c/ghost'])];
      try { m.glowParts(root, ghost, lit); } catch (e) { return e.message; }
      return 'no error';""")
    assert '"c/ghost"' in got and "no mesh" in got


def test_page_unpacks_the_png_picture_as_python_does(page, data):
    """`decodeHdrPng` in the page reads the PNG `core/hdr_png.py` wrote to the same floats."""
    from model_kit.core import hdr_png

    rng = np.random.default_rng(3)
    rgb = (10.0 ** rng.uniform(-4, 1.5, (5, 7, 3))).astype(np.float32)
    rgb[0, 0] = 0.0
    hdr_png.write_hdr_png(data / "p.png", rgb)
    want = hdr_png.read_hdr_png(data / "p.png")
    got = page.run_js("""
      const pic = await m.decodeHdrPng(await (await fetch('/data/p.png')).arrayBuffer());
      return { width: pic.width, height: pic.height, data: [...pic.data] };""")
    assert (got["width"], got["height"]) == (7, 5)
    back = np.array(got["data"], dtype=np.float32).reshape(5, 7, 4)
    assert np.array_equal(back[..., :3], want)  # top row first, the same floats
    assert np.all(back[..., 3] == 1.0)


def test_page_refuses_a_filtered_png(page, data):
    """A PNG from another writer (its rows filtered) must stop, not load as wrong light."""
    import struct as st
    import zlib

    def chunk(kind, body):
        return st.pack(">I", len(body)) + kind + body + st.pack(">I", zlib.crc32(kind + body))

    rows = bytes([1, 10, 20, 30, 200, 1, 2, 3, 4])  # one row, two pixels, filter 1 (Sub)
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", st.pack(">IIBBBBB", 2, 1, 8, 6, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))
    (data / "f.png").write_bytes(png)
    got = page.run_js("""
      try { await m.decodeHdrPng(await (await fetch('/data/f.png')).arrayBuffer()); return 'read'; }
      catch (e) { return e.message; }""")
    assert "filter 0" in got


def test_no_reflections_no_environment(page):
    """A bake with no reflection points gives its meshes no environment and no shader change."""
    got = run_reflect(page, """
      const parts = [panel(metal(0.2)), mesh('a/body')];
      const { root } = refl(null, parts, XONLY);
      const scene = new THREE.Scene();
      scene.add(root);
      return [parts.map((p) => [p.material.envMap, p.material.customProgramCacheKey()]),
              scene.environment];""")
    assert got == [[[None, "bake-still"], [None, "bake-still"]], None]


def test_metal_draws_its_reflection(page):
    """A full-metal panel draws black under baked light alone (a light map lights no metal); with
    a reflection picture it draws the reflection. Its material takes the point's environment and
    the program key of the patched shader; the scene takes no environment."""
    got = run_reflect(page, """
      const plain = panel(metal(0.5));
      const black = draw(refl(null, [plain], XONLY).root).middle;
      const shiny = panel(metal(0.5));
      const { root, bake } = refl({ x: even(0.5), y: even(0.5) }, [shiny], XONLY);
      const scene = new THREE.Scene();
      scene.add(root);
      const lit = draw(root).middle;
      return { black, lit, env: shiny.material.envMap === bake.reflections.p.env.texture,
               intensity: shiny.material.envMapIntensity, key: shiny.material.customProgramCacheKey(),
               environment: scene.environment };""")
    assert got["black"] == [0, 0, 0]
    assert min(got["lit"]) > 0
    assert got["env"] is True and got["intensity"] == 1 and got["key"] == "bake-still-env"
    assert got["environment"] is None


def test_a_mirror_draws_the_pictures_radiance(page):
    """A white mirror (metal 1, roughness 0) facing the camera draws the radiance a uniform
    picture holds, within the 1% of `test/blender/test_bake_units.py`: the pictures take factor
    1, not the light map's UNITS."""
    got = run_reflect(page, """
      const mirror = panel(metal(0));
      const { root } = refl({ x: even(0.5), y: even(0.25) }, [mirror], XONLY);
      return draw(root).middle;""")
    print(f"mirror draws {got} under a picture of 0.5")
    assert got == pytest.approx([0.5, 0.5, 0.5], rel=0.01), got


def test_a_matte_surface_is_unchanged(page):
    """A matte surface with no shine at all (metal 0, `specularIntensity` 0, no sheen, no clear
    coat) draws the same floats, bit for bit, with and without reflections: the light map holds
    all its matte light, and the environment's matte line is gone from its shader.

    An ordinary matte (`MeshStandardMaterial`, metal 0, roughness 1, three.js's default specular)
    keeps its specular term, so it gains a little of the environment: measured, 0.0165 per unit of
    radiance, straight on. The second half shows that gain is there and is less than a metal's
    under the same picture."""
    got = run_reflect(page, """
      const matte = () => panel(new THREE.MeshPhysicalMaterial({ color: 0xb08050, metalness: 0,
        roughness: 0.5, specularIntensity: 0, sheen: 0, clearcoat: 0 }));
      const values = { x: { color: [1, 0.8, 0.6], strength: 1 }, y: { color: [1, 1, 1], strength: 0.5 } };
      const without = matte();
      const a = draw(refl(null, [without], values).root).all;
      const withRefl = matte();
      const b = draw(refl({ x: even(0.5), y: even(2) }, [withRefl], values).root).all;
      const gain = (material) => {
        const off = draw(refl(null, [panel(material())], XONLY).root).middle[0];
        return draw(refl({ x: even(1), y: even(0) }, [panel(material())], XONLY).root).middle[0] - off;
      };
      const ordinary = gain(() => new THREE.MeshStandardMaterial({ color: 0xffffff, metalness: 0, roughness: 1 }));
      return { a, b, env: withRefl.material.envMap !== null, ordinary, metal: gain(() => metal(1)) };""")
    print(f"under radiance 1: an ordinary matte gains {got['ordinary']:.5f}, a metal {got['metal']:.5f}")
    assert got["env"] is True
    assert max(got["a"]) > 0
    assert got["a"] == got["b"]
    assert 0 < got["ordinary"] < got["metal"]


def test_a_part_with_no_placement_in_its_name_stops_a_bake_with_reflections(page):
    """The bake names every baked part `<placement>/<part>`. A part named without the "/" cannot
    say its placement: with reflections `applyBake` throws, naming it (it must not take the point
    of the placement its name happens to start with); with none it is drawn as before."""
    got = run_reflect(page, """
      const info = (extra) => ({ ...reflInfo(), uv_channel: { 'a/body': 1, ab: 1 }, ...extra });
      const out = {};
      try {
        const root = new THREE.Group();
        root.add(panel(metal(0)), panel(metal(0), [0, 0, 1], 'ab'));
        m.applyBake(root, m.makeBake(info(), pictures, renderer, { p: { x: even(0.5), y: even(0.5) } }));
        out.with = 'went on';
      } catch (e) { out.with = e.message; }
      const plain = panel(metal(0), [0, 0, 1], 'ab');
      const root = new THREE.Group();
      root.add(plain);
      m.applyBake(root, m.makeBake(info({ reflections: undefined, reflection_units: undefined }),
                                   pictures, renderer));
      out.without = [plain.material.lightMap !== null, plain.material.envMap];
      return out;""")
    assert '"ab"' in got["with"] and "<placement>/<part>" in got["with"], got["with"]
    assert got["without"] == [True, None]


@pytest.mark.parametrize("units", ["'irradiance'", "undefined", "null"])
def test_reflections_in_another_unit_are_refused(page, units):
    """The pictures are read as radiance, factor 1. A bake that lists reflections without
    `reflection_units: 'radiance'` stops `makeBake` (as the Python reader does), naming the
    unit; with the unit given it goes on."""
    got = run_reflect(page, f"""
      const pics = {{ x: even(0.5), y: even(0.5) }};
      const out = {{}};
      try {{
        m.makeBake({{ ...reflInfo(), reflection_units: {units} }}, pictures, renderer, {{ p: pics }});
        out.other = 'went on';
      }} catch (e) {{ out.other = e.message; }}
      try {{
        m.makeBake(reflInfo(), pictures, renderer, {{ p: pics }});
        out.radiance = 'went on';
      }} catch (e) {{ out.radiance = e.message; }}
      return out;""")
    assert "reflection_units" in got["other"] and "radiance" in got["other"], got["other"]
    assert got["radiance"] == "went on"


def test_a_file_the_server_lacks_is_named(page, data):
    good, _ = bad_records()
    good["layers"]["x"]["picture"] = "gone.exr"
    (data / "nopicture.json").write_text(json.dumps(good))
    got = page.run_js("""
      const said = [];
      for (const url of ['/data/nopicture.json', '/data/nosuch.json']) {
        try { await m.loadBake(url, renderer); said.push('went on'); } catch (e) { said.push(e.message); }
      }
      return said;""")
    for name, said in zip(("gone.exr", "nosuch.json"), got, strict=True):
        assert f"/data/{name}: 404" in said, said


def test_every_way_in_refuses_the_records_the_python_reader_refuses(page, data):
    """Each record of `fixtures/bad_bake_records.json` stops every function that takes one, before
    it looks at a picture, naming what is wrong; the good record goes on to the pictures.
    `test/core/test_bake_record.py` runs the same file through the Python reader."""
    good, bad = bad_records()
    for i, (record, _) in enumerate([(good, ""), *bad]):
        (data / f"record{i}.json").write_text(json.dumps(record))
    got = run_reflect(page, f"""
      const out = [];
      for (const [i, info] of {json.dumps([good, *(r for r, _ in bad)])}.entries()) {{
        const said = [];
        for (const start of [() => m.makeBake(info, pictures, renderer, {{ p: {{ x: even(1), y: even(1) }} }}),
                             () => m.bakeFromFiles(info, {{}}, renderer),
                             () => m.bakeFromPngFiles(info, {{}}, renderer),
                             () => m.loadBake(`/data/record${{i}}.json`, renderer)]) {{
          try {{ await start(); said.push('went on'); }} catch (e) {{ said.push(e.message); }}
        }}
        out.push(said);
      }}
      return out;""")
    assert got[0][0] == "went on"
    assert "no picture file for the layer" in got[0][1] and "no picture file" in got[0][2]
    for (_, says), said in zip(bad, got[1:], strict=True):
        assert len(said) == 4 and all(says in message for message in said), (says, said)


def test_a_layers_colour_tints_its_reflection(page):
    """A layer's colour and strength reach its reflection: one layer red draws a red mirror;
    every layer at strength 0 draws 0, with no NaN."""
    got = run_reflect(page, """
      const mirror = panel(metal(0));
      const { root, bake } = refl({ x: even(0.5), y: even(0.25) }, [mirror], XONLY);
      m.setLights(bake, { x: { color: [1, 0, 0], strength: 1 }, y: { color: [1, 1, 1], strength: 0 } });
      const red = draw(root).middle;
      m.setLights(bake, { x: { color: [1, 1, 1], strength: 0 }, y: { color: [1, 1, 1], strength: 0 } });
      const off = draw(root).all;
      return { red, off: off.filter((_, i) => i % 4 < 3), nan: off.some(Number.isNaN) };""")
    assert got["red"][0] == pytest.approx(0.5, rel=0.01)
    assert got["red"][1:] == [0, 0]
    assert got["nan"] is False and max(got["off"]) == 0


def test_a_moved_shader_line_throws(page):
    """A three.js whose `lights_physical_pars_fragment` no longer holds the line the mixer removes
    stops `applyBake` on a bake with reflections, quoting the line; one with none goes on."""
    got = run_reflect(page, """
      const held = THREE.ShaderChunk.lights_physical_pars_fragment;
      const out = { held: held.includes(m.ENV_DIFFUSE_LINE) };
      try {
        THREE.ShaderChunk.lights_physical_pars_fragment = held.replace(m.ENV_DIFFUSE_LINE, '');
        try { refl({ x: even(0.5), y: even(0.5) }, [panel(metal(0))], XONLY); out.with = null; }
        catch (e) { out.with = e.message; }
        try { refl(null, [panel(metal(0))], XONLY); out.without = 'went on'; }
        catch (e) { out.without = e.message; }
      } finally {
        THREE.ShaderChunk.lights_physical_pars_fragment = held;
      }
      out.restored = THREE.ShaderChunk.lights_physical_pars_fragment === held;
      out.line = m.ENV_DIFFUSE_LINE;
      return out;""")
    assert got["held"] is True and got["restored"] is True
    assert got["line"] == "reflectedLight.indirectDiffuse += diffuse * cosineWeightedIrradiance;"
    assert got["with"] is not None and got["line"] in got["with"]
    assert got["without"] == "went on"


# CHOICE: the block is every pixel within 30 degrees of its direction: many pixels of a 64 px
# turn (5.6 degrees a pixel), far wider than three.js's blur at its least roughness, and far from
# the opposite direction. A turn or a flip of the picture moves it 90 or 180 degrees.
BLOCK_DEG = 30


@pytest.mark.parametrize("toward, camera", [
    ((1, 0, 0), (0, 0, 1)),  # +x: the middle column
    ((0, 1, 0), (0, 0, 1)),  # +y: the top rows; a picture flipped top to bottom puts it down
    ((0, 0, 1), (1, 0, 0)),  # +z: right of the middle; a picture mirrored puts it at -z
])
def test_a_reflection_lands_where_its_light_is(page, toward, camera):
    """A picture bright in one block (radiance 1) and black elsewhere, laid out as the bake lays
    its pictures (`equirect_direction`). A mirror seen from `camera` whose reflected ray points at
    the block reads more than half its radiance; the mirror whose ray points the opposite way
    reads less than half."""
    width = 64
    d = np.array(toward, float)
    rows = np.zeros((width // 2, width, 3))
    for row in range(width // 2):
        for col in range(width):
            if equirect_direction(row, col, width) @ d >= np.cos(np.radians(BLOCK_DEG)):
                rows[row, col] = 1.0
    c = np.array(camera, float)
    normals = [(c + d) / np.linalg.norm(c + d), (c - d) / np.linalg.norm(c - d)]
    got = run_reflect(page, f"""
      const rows = {json.dumps(rows.tolist())};
      const block = filled((row, col) => rows[row][col]);
      const read = (normal) => {{
        const mirror = panel(metal(0), normal);
        const {{ root }} = refl({{ x: block, y: even(0) }}, [mirror], XONLY);
        return draw(root, {json.dumps(list(camera))}).middle[0];
      }};
      return {json.dumps([n.tolist() for n in normals])}.map(read);""")
    lit, dark = got
    print(f"toward {toward}: lit {lit:.4f}, dark {dark:.4f}")
    assert lit > 0.5 > dark, (lit, dark)


def test_file_bytes_carry_reflections(page, data):
    """`bakeFromFiles` (the .exr bytes) and `bakeFromPngFiles` (the PNGs `bake-web` writes) give
    the drawing `loadBake` gives; a missing reflection file throws, naming it."""
    from model_kit.core import hdr_png

    width = 16
    # a picture whose every pixel differs, each value exact in half float and in the PNG packing
    grey = (np.arange(width * width // 2, dtype=np.float32) + 1) / 256
    rows = np.repeat(grey.reshape(width // 2, width, 1), 3, axis=2)
    write_exr(data / "rx.exr", np.full((2, 2, 3), 0.25))
    write_exr(data / "reflect-p-x.exr", rows)
    hdr_png.write_hdr_png(data / "rx.png", np.full((2, 2, 3), 0.25, dtype=np.float32))
    hdr_png.write_hdr_png(data / "reflect-p-x.png", rows)
    (data / "r.json").write_text(json.dumps({
        "bake": 1, "units": "irradiance/pi",
        "layout": "t", "mode": "full", "size": 2, "uv_channel": {"a/body": 1}, "unseen": [],
        "layers": {"x": {"picture": "rx.exr"}}, "reflection_units": "radiance",
        "reflections": {"p": {"position": [0, 0, 1], "size": width, "placements": ["a"],
                              "pictures": {"x": "reflect-p-x.exr"}}}}))
    got = run_reflect(page, """
      const bytes = async (name) => (await fetch(`/data/${name}`)).arrayBuffer();
      const info = await (await fetch('/data/r.json')).json();
      const look = (bake) => {
        const mirror = panel(metal(0), [0.3, 0.2, 1]);
        const root = new THREE.Group();
        root.add(mirror);
        bake.values = { x: { color: [1, 1, 1], strength: 1 } };
        m.applyBake(root, bake);
        return draw(root, [0.3, 0.2, 1]).all;
      };
      const exr = { x: await bytes('rx.exr'), 'reflect-p-x.exr': await bytes('reflect-p-x.exr') };
      const png = { x: await bytes('rx.png'), 'reflect-p-x.png': await bytes('reflect-p-x.png') };
      const refused = [];
      try { m.bakeFromFiles(info, { x: exr.x }, renderer); } catch (e) { refused.push(e.message); }
      try { await m.bakeFromPngFiles(info, { x: png.x }, renderer); } catch (e) { refused.push(e.message); }
      return { fetched: look(await m.loadBake('/data/r.json', renderer)),
               files: look(m.bakeFromFiles(info, exr, renderer)),
               pngs: look(await m.bakeFromPngFiles(info, png, renderer)), refused };""")
    assert max(got["fetched"]) > 0
    assert got["files"] == got["fetched"]
    assert got["pngs"] == got["fetched"]
    assert len(got["refused"]) == 2
    assert 'no reflection picture file "reflect-p-x.exr"' in got["refused"][0]
    assert 'no reflection picture file "reflect-p-x.png"' in got["refused"][1]
