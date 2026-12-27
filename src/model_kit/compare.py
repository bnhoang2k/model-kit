"""The Blender against three.js comparison: `model-kit bake <scene> --stage FILE --compare`.

`compare` renders each stage camera of a baked scene twice: in Blender (Cycles, the stage's lights
at each layer's colour and strength) and in headless Chromium (`js/compare.html`, which loads the
bake through the shipped mixer and lights the live pieces with three.js lights). It writes both
pictures as PNG and returns, per camera, the mean absolute difference of the two in sRGB, 0 to 1,
over the pixels the scene covers in both (`masked_difference`). Both draw the scene before black
and keep the scene's cover in alpha, so the number measures the scene, not the sky behind it. It
prints a number and never judges one: a difference is where to look, not a failure. The Blender
side is Cycles at 64 samples with no denoise, so its own noise sets a floor under the number. The
browser draws with a software renderer, or on this machine's graphics card with `gpu`.

Needs Blender (`MODEL_KIT_BLENDER`) and Playwright with its Chromium (`uv sync --extra browser`,
then `playwright install chromium` once). `serve` and `browser_page` are the pieces the mixer's
tests use to load the shipped page in the same browser.
"""

from __future__ import annotations

import base64
import contextlib
import functools
import http.server
import json
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from model_kit.blender import runner
from model_kit.core.bake_data import BAKE_DIR
from model_kit.core.bake_record import MANIFEST, read_record
from model_kit.core.errors import ManifestError
from model_kit.core.manifest import Stage, check_stage, load_stage
from model_kit.core.png import read_png
from model_kit.core.scene import load_scene
from model_kit.core.stage_lights import lights_spec, record_differences, resolve_lights

JS_DIR = Path(__file__).resolve().parent / "js"
SCRIPT = Path(__file__).resolve().parent / "blender" / "compare_render.py"
COMPARE_TIMEOUT = 1800  # seconds, for each side: the Blender renders, then the page's pictures
# How near and how far the compare cameras draw, in metres. Both sides take the same two, so a
# part cut off by them is missing from both pictures and the number does not show it.
NEAR_M, FAR_M = 0.01, 1000.0
PAGE_DONE = "model-kit compare: done"  # what the page writes on its console when it has drawn
# Software GL, so the page draws on a machine with no graphics card and draws the same on every one.
CHROMIUM_ARGS = ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
                 "--ignore-gpu-blocklist"]
# The machine's own graphics card. No `--ignore-gpu-blocklist` here: a card that Chromium refuses
# draws no visitor's page either.
GPU_ARGS = ["--use-gl=angle", "--use-angle=default"]
# How the software renderers name themselves in WebGL: Chromium's, Mesa's two, Windows' and macOS'
# own. Without a card Chromium takes its own and says nothing, so `renderer_name` looks for these.
# Only the first was seen here. One with another name passes, and `COMPARE renderer:` shows it.
SOFTWARE_RENDERERS = ("swiftshader", "llvmpipe", "softpipe", "microsoft basic render",
                      "apple software renderer")
# The page's own canvas when it has drawn one (`#view`, whose context a canvas gives again when
# asked), so the name is that of the pictures' renderer.
RENDERER_JS = """() => {
  const canvas = document.getElementById('view') ?? document.createElement('canvas');
  const gl = canvas.getContext('webgl2');
  if (!gl) return null;
  const names = gl.getExtension('WEBGL_debug_renderer_info');
  return gl.getParameter(names ? names.UNMASKED_RENDERER_WEBGL : gl.RENDERER);
}"""
TYPES = {".js": "text/javascript", ".html": "text/html", ".json": "application/json",
         ".glb": "model/gltf-binary", ".exr": "application/octet-stream", ".png": "image/png"}


def read_values(path: Path | None, layers: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    """The `--lights` file: {layer name: {"color": [r, g, b], "strength": s, "glow": g}}, colour
    in linear RGB, `glow` the display strength of the layer's glow parts (default 0). A layer
    the file lacks is white at 1. A name that is no layer of the bake raises."""
    if path is None:
        return {}
    try:
        raw = json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        raise ManifestError(f"{path}: cannot read the lights file: {exc}") from exc
    if not isinstance(raw, dict):
        raise ManifestError(f"{path}: expected an object of layer name to colour and strength")
    values = {}
    for name, value in raw.items():
        if name not in layers:
            raise ManifestError(f"{path}: {name!r} is no layer of this bake (it has {list(layers)})")
        color = value.get("color", [1, 1, 1]) if isinstance(value, dict) else None
        strength = value.get("strength", 1) if isinstance(value, dict) else None
        glow = value.get("glow", 0) if isinstance(value, dict) else None
        ok = (isinstance(color, list) and len(color) == 3
              and all(isinstance(c, (int, float)) and c >= 0 for c in color)
              and all(isinstance(x, (int, float)) and x >= 0 for x in (strength, glow)))
        if not ok:
            raise ManifestError(f"{path}: layer {name!r} needs {{\"color\": [r, g, b], "
                                "\"strength\": s, \"glow\": g} with non-negative numbers")
        values[name] = {"color": [float(c) for c in color], "strength": float(strength),
                        "glow": float(glow)}
    return values


def look_values(stage: Stage, name: str) -> dict[str, dict[str, Any]]:
    """The stage's look `name` as layer values, the shape `read_values` gives: each layer's
    "color", "strength" and "glow" (0 when the look gives none). A name the stage lacks raises."""
    if name not in stage.looks:
        raise ManifestError(f"the stage has no look {name!r} (it has {sorted(stage.looks)})")
    return {layer: {"color": list(look.color), "strength": look.strength,
                    "glow": look.glow or 0.0}
            for layer, look in stage.looks[name].items()}


@dataclass(frozen=True)
class Difference:
    """One camera's comparison. `mean` is the mean absolute difference of red, green and blue
    (sRGB, 0 to 1) over the pixels both pictures cover fully, or None when they share none.
    `both` is the share of the picture's pixels covered fully in both; `only_one` the share
    covered fully in one picture and not fully in the other."""

    mean: float | None
    both: float
    only_one: float


def masked_difference(a: np.ndarray, b: np.ndarray) -> Difference:
    """Compare two (height, width, 4) pictures (`read_png`) on the pixels both cover fully.

    A pixel counts when its alpha is 1 (255 in the file) in both pictures. Alpha is how much of the
    pixel the scene covers (Blender renders with a transparent film, the page draws the cover on
    its own), so this drops the background. It also drops the anti-aliased silhouette edges, where each renderer
    blends the edge its own way. A large `only_one` share says the two pictures do not frame the
    same scene: a camera or a placement that differs.
    """
    if a.shape != b.shape or a.ndim != 3 or a.shape[2] != 4:
        raise ManifestError(f"the two pictures differ in size or channels ({a.shape} against "
                            f"{b.shape}); each needs (height, width, 4)")
    full_a, full_b = a[:, :, 3] >= 1.0, b[:, :, 3] >= 1.0
    both = full_a & full_b
    total = both.size
    mean = float(np.abs(a[both, :3] - b[both, :3]).mean()) if both.any() else None
    return Difference(mean=mean, both=float(both.sum()) / total,
                      only_one=float((full_a ^ full_b).sum()) / total)


class _Handler(http.server.SimpleHTTPRequestHandler):
    """Serves each route prefix from its folder; reads nothing else."""

    routes: ClassVar[dict[str, Path]] = {}

    def translate_path(self, path: str) -> str:
        path = path.split("?", 1)[0].split("#", 1)[0]
        for prefix, folder in self.routes.items():
            if path.startswith(prefix):
                target = (folder / path[len(prefix):].lstrip("/")).resolve()
                if folder.resolve() in (target, *target.parents):
                    return str(target)
        return str(Path("/nonexistent"))

    def guess_type(self, path: str) -> str:
        return TYPES.get(Path(path).suffix, "application/octet-stream")

    def log_message(self, *args: Any) -> None:
        pass


@contextlib.contextmanager
def serve(routes: dict[str, Path]) -> Iterator[str]:
    """Serve `{"/js/": folder, ...}` on a free local port for the length of the block; yields
    the base URL (`http://127.0.0.1:<port>`)."""
    handler = type("Handler", (_Handler,), {"routes": {k: Path(v) for k, v in routes.items()}})
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def _playwright():
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise ManifestError("the comparison needs Playwright: run `uv sync --extra browser`, then "
                            "`playwright install chromium` once") from exc
    return sync_playwright


@contextlib.contextmanager
def browser_page(*, gpu: bool = False) -> Iterator[Any]:
    """A page of headless Chromium with software WebGL, or with `gpu` on the machine's graphics
    card. A browser that will not start raises `ManifestError` naming what to run."""
    sync_playwright = _playwright()
    with sync_playwright() as play:
        try:
            browser = play.chromium.launch(args=GPU_ARGS if gpu else CHROMIUM_ARGS)
        except Exception as exc:
            raise ManifestError("Chromium would not start (run `playwright install chromium` "
                                f"once): {str(exc).splitlines()[0]}") from exc
        try:
            yield browser.new_page()
        finally:
            browser.close()


def renderer_name(page: Any, *, gpu: bool) -> str:
    """What draws WebGL on `page`, as the browser names it; on the compare page after it drew, what
    drew the pictures. With `gpu`, a page with no WebGL or one a software renderer draws raises: the
    person asked for a card, and a picture from anything else would pass for one."""
    name = page.evaluate(RENDERER_JS)
    if gpu and (name is None or any(s in name.lower() for s in SOFTWARE_RENDERERS)):
        raise ManifestError("--compare-gpu: Chromium finds no graphics card it can use here (it "
                            f"draws with {name or 'nothing'}). Leave the flag out to draw with the "
                            "software renderer")
    if name is None:
        raise ManifestError("Chromium has no WebGL here, so the page cannot draw")
    return name


def check_gpu() -> None:
    """Raise unless Chromium draws WebGL on a graphics card here."""
    with browser_page(gpu=True) as page:
        renderer_name(page, gpu=True)


@functools.cache
def chromium_problem() -> str | None:
    """Why Playwright's Chromium does not start here, with what to run; None when it starts."""
    try:
        with browser_page():
            return None
    except ManifestError as exc:
        return str(exc)


def _sizes(cameras: dict[str, Any], long_side: int) -> list[dict[str, Any]]:
    out = []
    for cam in cameras.values():
        wide = cam.aspect >= 1
        width = long_side if wide else max(1, round(long_side * cam.aspect))
        height = max(1, round(long_side / cam.aspect)) if wide else long_side
        out.append({"id": cam.id, "position": list(cam.position), "target": list(cam.target),
                    "fov_deg": cam.fov_deg, "aspect": cam.aspect, "width": width,
                    "height": height})
    return out


def page_pictures(page: Any, config: dict[str, Any], timeout: float) -> dict[str, Any]:
    """What `window.renderCompare(config)` gives on the compare page. A page that is not done
    after `timeout` seconds raises: `page.evaluate` alone waits for ever."""
    # The page says on its console that it is done. A script that holds the page would hold a
    # question to it too, whatever its time limit, and the drawing is such a script: so it starts
    # after this call has returned, and nothing is asked until it has ended.
    with page.expect_console_message(lambda message: message.text == PAGE_DONE,
                                     timeout=timeout * 1000):
        page.evaluate("""([config, done]) => {
          const end = (result) => { window.compareShot = result; console.log(done); };
          setTimeout(() => window.renderCompare(config).then(
            (shot) => end({ shot }), (error) => end({ error: String(error) })));
        }""", [config, PAGE_DONE])
    done = page.evaluate("window.compareShot")
    if "error" in done:
        raise ManifestError(done["error"])
    return done["shot"]


def compare(scene: Path, stage_path: Path, out: Path, lights: Path | None = None, *,
            look: str | None = None, long_side: int = 320, samples: int = 64,
            gpu: bool = False) -> list[tuple[str, Difference]]:
    """Render each camera of the stage in Blender and in Chromium into `out`
    (`blender-<camera>.png`, `three-<camera>.png`) and return `(camera, Difference)` for each
    (`masked_difference`). `lights` is a file of layer values (`read_values`); `look` names a
    look of the stage instead (`look_values`), and both together raise. A stage whose lights,
    layers, mode or live pieces are not the ones the bake was made with raises too
    (`stage_lights.record_differences`); its cameras may differ. A glow part (an object a
    light lists in its `glow`) shows its layers' colour times `glow` times its own base colour in
    both pictures and lights nothing. `gpu` draws the page on the machine's graphics card and
    raises, before the Blender render, where Chromium finds none; the default is a software
    renderer. Prints which renderer drew the page, and how many
    of the bake's parts the page gave a light map: fewer than all means the page and the bake
    disagree on part names, and the number then measures parts drawn with no bake."""
    scene, out = Path(scene), Path(out)
    bake_dir = scene / BAKE_DIR
    if look is not None and lights is not None:
        raise ManifestError("a look and a lights file both set the layer values: give one")
    info_path = bake_dir / MANIFEST
    if not info_path.is_file():
        raise ManifestError(f"{info_path}: no bake there; run `model-kit bake` first")
    info = read_record(info_path)
    stage = load_stage(Path(stage_path))
    if stage.layout != info["layout"]:
        raise ManifestError(f"{stage_path} places layout {stage.layout!r}, but the bake is of "
                            f"{info['layout']!r}")
    ctx = load_scene(scene, bake=False)
    check_stage(stage, ctx.layouts)
    stage_lights = lights_spec(resolve_lights(
        stage, ctx.layouts[stage.layout], ctx.packs,
        units_per_metre=ctx.style.units_per_metre))
    changed = record_differences(info, stage, stage_lights)
    if changed:
        raise ManifestError(f"{info_path} was not baked from {stage_path} as it is now: "
                            f"{'; '.join(changed)}. The two pictures would show different light: "
                            "bake again with --replace")
    values = (look_values(stage, look) if look is not None
              else read_values(lights, tuple(info["layers"])))
    cameras = _sizes(stage.cameras, long_side)
    spec = {"glb": str(bake_dir / f"{info['layout']}.glb"), "cameras": cameras,
            "lights": stage_lights, "values": values, "out": str(out), "samples": samples,
            "near": NEAR_M * ctx.style.units_per_metre, "far": FAR_M * ctx.style.units_per_metre}
    with browser_page(gpu=gpu) as page:  # fail before the long Blender render, not after it
        renderer_name(page, gpu=gpu)
    out.mkdir(parents=True, exist_ok=True)
    result = runner.run_blender(SCRIPT, [json.dumps(spec)], timeout=COMPARE_TIMEOUT)
    if not result.ok:
        raise ManifestError(f"the Blender render failed:\n{result.log[-3000:]}")
    config = {"bake": "/bake/bake.json", "values": values, "lights": spec["lights"],
              "cameras": cameras, "gpu": gpu, "near": spec["near"], "far": spec["far"]}
    with serve({"/js/": JS_DIR, "/bake/": bake_dir}) as base, browser_page(gpu=gpu) as page:
        errors: list[str] = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.goto(f"{base}/js/compare.html")
        page.wait_for_function("window.compareReady === true")
        try:
            shot = page_pictures(page, config, COMPARE_TIMEOUT)
        except Exception as exc:
            raise ManifestError(f"the page failed: {str(exc).splitlines()[0]}; "
                                f"{'; '.join(errors)}") from exc
        renderer = renderer_name(page, gpu=gpu)
    print(f"COMPARE renderer: {renderer}", flush=True)
    kinds = {light["id"]: light["kind"] for light in spec["lights"]}
    for light in shot["skipped"]:
        print(f"COMPARE note: light {light!r} ({kinds[light]}) has no live stand-in in the browser; "
              "live pieces get no light from it", flush=True)
    for name, parts in ({} if gpu else shot["edge_on"]).items():  # a card draws these right
        print(f"COMPARE note: camera {name!r} stands in the plane of a vertex of "
              f"{', '.join(parts)}: a software renderer draws those triangles wrong; move the "
              "camera or the part.", flush=True)
    print(f"COMPARE light maps: {shot['applied']} of {shot['baked']} baked parts", flush=True)
    rows = []
    for cam in cameras:
        data = shot["pictures"][cam["id"]].split(",", 1)[1]
        mine = out / f"three-{cam['id']}.png"
        mine.write_bytes(base64.b64decode(data))
        a = read_png((out / f"blender-{cam['id']}.png").read_bytes())
        b = read_png(mine.read_bytes())
        if a.shape != b.shape:
            raise ManifestError(f"camera {cam['id']!r}: the two pictures differ in size "
                                f"({a.shape} against {b.shape})")
        rows.append((cam["id"], masked_difference(a, b)))
    return rows
