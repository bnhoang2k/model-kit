"""The light bake's driver: plan a run in plain Python, then start one Blender script.

    model-kit bake <scene> --stage FILE [--replace] [--compare [--lights FILE] [--compare-out DIR]]

`plan_bake` reads the scene folder and the stage file, checks the stage against the scene's
layouts (so a bad stage stops here, before Blender starts) and collects what the Blender script
needs into a `BakePlan`. `run_bake` hands the plan to `blender/bake_render.py` as one JSON
argument. That script places the stage's layout, finds the triangles a stage camera sees,
unwraps a lightmap UV on every still piece, bakes each light layer, and writes `<scene>/bake/`:
the placed layout as `<layout>.glb`, one `<layer>.exr` per layer and `bake.json`. It writes them
into `<scene>/bake.partial/`, which takes the place of `bake/` only when the run succeeds.

Where the .glb files are: a scene folder holds no .glb, so a pack's .glb is read from beside the
scene folder, as `<scene>/../<pack>.glb`, the way a bar keeps its `scene/` next to its `.glb`.

Units: the layout, the pack's .glb and the stage's lights and cameras (positions, `size`,
`radius_m`) share the project's units and go to Blender unconverted; only the density is in real
metres, so a piece's pixels per project unit are its pixels per metre divided by the style's
`units_per_metre`. A version 2 stage file multiplies a point, spot or area light's strength by
`units_per_metre` squared, tested at 0.747 in `test/blender/test_bake_scale.py`.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from model_kit.blender import runner
from model_kit.core.bake_record import MANIFEST, read_record
from model_kit.core.errors import ManifestError
from model_kit.core.exr import read_exr
from model_kit.core.hdr_png import write_hdr_png
from model_kit.core.manifest import check_stage, load_stage
from model_kit.core.scene import load_scene
from model_kit.core.stage_lights import lights_spec, resolve_lights

SCRIPT = Path(__file__).resolve().parent / "blender" / "bake_render.py"
BAKE_DIR = "bake"
PARTIAL = ".partial"  # `bake.partial/`: where Blender writes until the run succeeds
OLD = ".old"  # `bake.old/`: the old bake, for the moment the new one takes its place
BAKE_TIMEOUT = 3600
# "GPU" (the default) or "CPU". On "GPU" the script uses the first GPU backend Blender finds and
# falls back to the CPU when there is none; a GPU run that crashes is run again on the CPU.
DEVICE_ENV = "MODEL_KIT_DEVICE"


@dataclass(frozen=True)
class BakePlan:
    """What one bake run does: the JSON spec the Blender script reads (`spec()`)."""

    scene: Path
    layout: str
    mode: str
    placements: tuple[dict[str, Any], ...]  # id, glb, piece, position, quaternion, px_per_unit
    live: tuple[str, ...]  # placement ids the bake leaves out
    cameras: tuple[dict[str, Any], ...]
    lights: tuple[dict[str, Any], ...]
    layers: tuple[str, ...]
    texels_per_m: float
    samples: int
    seed: int
    out: Path
    full_layers: tuple[str, ...] = ()  # layers whose direct light an `indirect` stage bakes too
    units_per_metre: float = 1.0  # the style's, so the bake can report areas in square metres
    reflections: tuple[dict[str, Any], ...] = ()  # id, position, size, samples (resolved)
    placement_reflection: Mapping[str, str] = field(default_factory=dict)  # placement: point id

    def spec(self) -> dict[str, Any]:
        return {
            "units_per_metre": self.units_per_metre,
            "layout": self.layout, "mode": self.mode, "placements": list(self.placements),
            "live": list(self.live), "cameras": list(self.cameras), "lights": list(self.lights),
            "layers": list(self.layers), "full_layers": list(self.full_layers),
            "texels_per_m": self.texels_per_m,
            "samples": self.samples, "seed": self.seed, "out": str(self.out),
            "reflections": list(self.reflections),
            "placement_reflection": dict(self.placement_reflection),
            "device": bake_device(),
        }


def plan_bake(scene: Path, stage_path: Path) -> BakePlan:
    """Plan a bake of `scene` by the stage file. A stage that names a layout, light layer or
    live piece the scene lacks, a still piece with no `view`, or a pack with no .glb raises
    `ManifestError`, naming it."""
    scene, stage_path = Path(scene), Path(stage_path)
    ctx = load_scene(scene, bake=False)  # an old or half-written bake never stops a new one
    stage = load_stage(stage_path)
    check_stage(stage, ctx.layouts)
    layout = ctx.layouts[stage.layout]
    per_unit = 1.0 / ctx.style.units_per_metre  # metres in one project unit
    placements = []
    for pid, place in layout.placements.items():
        glb = scene.parent / f"{place.pack}.glb"
        if not glb.is_file():
            raise ManifestError(f"{glb}: no .glb for pack {place.pack!r} (placement {pid!r}); "
                                "the bake reads it from beside the scene folder")
        px_per_unit = 0.0
        if pid not in stage.live:
            view = ctx.packs[place.pack].pieces[place.piece].view
            if view is None:
                raise ManifestError(
                    f"pack {place.pack!r}: piece {place.piece!r} (placement {pid!r}) has no "
                    "view, so its lightmap density has no viewing distance to follow; rebuild "
                    "the pack with a view")
            # pixels per metre at the doubled size, then per project unit
            px_per_unit = 2 * stage.texels_per_m_of(pid) / view.nearest_m * per_unit
        placements.append({
            "id": pid, "pack": place.pack, "piece": place.piece, "glb": str(glb),
            "position": list(place.position), "quaternion": list(place.quaternion),
            "px_per_unit": px_per_unit,
        })
    cameras = [{"id": c.id, "position": list(c.position), "target": list(c.target),
                "fov_deg": c.fov_deg, "aspect": c.aspect} for c in stage.cameras.values()]
    lights = lights_spec(resolve_lights(stage, layout, ctx.packs,
                                        units_per_metre=ctx.style.units_per_metre))
    reflections = [{"id": r.id, "position": list(r.position), "size": r.size,
                    "samples": stage.samples if r.samples is None else r.samples}
                   for r in stage.reflections.values()]
    return BakePlan(
        scene=scene, layout=stage.layout, mode=stage.mode, placements=tuple(placements),
        live=tuple(sorted(stage.live)), cameras=tuple(cameras), lights=tuple(lights),
        layers=stage.layers, full_layers=tuple(sorted(stage.full_layers)),
        texels_per_m=stage.texels_per_m, samples=stage.samples,
        seed=stage.seed, out=scene / BAKE_DIR, units_per_metre=ctx.style.units_per_metre,
        reflections=tuple(reflections),
        placement_reflection=dict(stage.placement_reflection))


def bake_device() -> str:
    """The device from `MODEL_KIT_DEVICE`: "GPU" when unset. Any other value raises."""
    value = os.environ.get(DEVICE_ENV, "GPU").strip().upper()
    if value not in ("GPU", "CPU"):
        raise ManifestError(f"{DEVICE_ENV}={value}: use GPU or CPU")
    return value


def crashed(result: runner.RunResult) -> bool:
    """Blender died by a signal (an abort or a fault), not by a Python error or the timeout."""
    return result.code < 0 and "Blender timed out" not in result.log[-200:]


def run_bake(plan: BakePlan, *, replace: bool, timeout: float,
             cpu_timeout: float | None = None) -> Path:
    """Run the plan in Blender and return `<scene>/bake`. A scene that already has the folder
    raises, naming it, unless `replace` is true.

    Blender writes into `<scene>/bake.partial/`, which a stopped earlier run may have left and
    is cleared first. Only when Blender finishes and wrote `bake.json` does the new folder take
    the place of `bake/`: a failed or stopped run leaves the old bake as it was, and never half a
    bake under `bake/`. `timeout` and `cpu_timeout` go to `runner.run_blender`."""
    out = plan.out
    partial = out.with_name(out.name + PARTIAL)
    old = out.with_name(out.name + OLD)
    if old.exists() and not out.exists():  # a run stopped mid-swap: the old bake goes back
        old.rename(out)
    if out.exists() and not replace:
        raise ManifestError(f"{out}: already exists; run with --replace to bake over it")
    for stale in (partial, old):  # left by a run that stopped before it finished
        if stale.exists():
            shutil.rmtree(stale)
    spec = {**plan.spec(), "out": str(partial)}
    result = runner.run_blender(SCRIPT, [json.dumps(spec)], timeout=timeout,
                                    cpu_timeout=cpu_timeout)
    if spec["device"] == "GPU" and crashed(result):
        # A Metal kernel compile has aborted Blender while another Blender ran.
        print(f"model_kit: the GPU bake crashed (exit {result.code}); baking again on the CPU")
        shutil.rmtree(partial, ignore_errors=True)
        spec["device"] = "CPU"
        result = runner.run_blender(SCRIPT, [json.dumps(spec)], timeout=timeout,
                                    cpu_timeout=cpu_timeout)
    manifest = partial / MANIFEST
    if not result.ok or not manifest.is_file():
        shutil.rmtree(partial, ignore_errors=True)  # never leave half a bake for a later run
        kept = f"; {out} is left as it was" if out.exists() else ""
        if result.ok:
            raise ManifestError(f"the bake run wrote no {manifest.name}{kept}")
        log = result.log.replace(runner.REPORT_MARK, "")
        raise ManifestError(f"the bake run failed{kept}:\n{log[-3000:]}")
    if out.exists():  # the old bake steps aside only once the new one is whole
        out.rename(old)
        partial.rename(out)
        shutil.rmtree(old)
    else:
        partial.rename(out)
    for line in runner.reported(result.log):
        print(line)
    size = read_record(out / MANIFEST)["size"]
    print(f"atlas {size} px square (packed at {2 * size} px, each island padded 4 px)")
    for line in write_web_pictures(out):
        print(line)
    return out


def write_web_pictures(bake: Path) -> list[str]:
    """Write each layer's picture, and each reflection picture, again as a `.png` beside its
    `.exr`, packed by `core/hdr_png.py`, for a page on a host that serves no `.exr`. `bake.json`
    is not changed: the PNG's name is the picture's name with `.png`. Returns one line per file."""
    bake = Path(bake)
    manifest = bake / MANIFEST
    if not manifest.is_file():
        raise ManifestError(f"{manifest}: no bake here; run `model-kit bake` first")
    record = read_record(manifest)
    sources = [(f"the picture of layer {name!r}", layer["picture"])
               for name, layer in record["layers"].items()]
    sources += [(f"the reflection picture of point {point!r}, layer {layer!r}", picture)
                for point, entry in record.get("reflections", {}).items()
                for layer, picture in entry["pictures"].items()]
    lines = []
    for what, picture in sources:
        source = bake / picture
        if not source.is_file():
            raise ManifestError(f"{source}: {what} is missing")
        target = source.with_suffix(".png")
        size = write_hdr_png(target, read_exr(source))
        lines.append(f"WEB PICTURE {target.name} {size} bytes")
    return lines
