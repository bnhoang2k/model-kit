"""The light bake's driver: plan a run in plain Python, then start one Blender script.

    model-kit bake <scene> --stage FILE [--replace] [--compare [--lights FILE] [--compare-out DIR]]

`plan_bake` reads the scene folder and the stage file, checks the stage against the scene's
layouts (so a bad stage stops here, before Blender starts) and collects what the Blender script
needs into a `BakePlan`. `run_bake` hands the plan to `blender/bake_render.py` as one JSON
argument. That script places the stage's layout, finds the triangles a stage camera sees,
unwraps a lightmap UV on every still piece, bakes each light layer, and writes `<scene>/bake/`:
the placed layout as `<layout>.glb`, one `<layer>.exr` per layer and `bake.json`. It writes them
into a work folder of its own, `<scene>/bake.partial-<process>-<run>/`, which takes the place of
`bake/` only when the run succeeds.

Where the .glb files are: a scene folder holds no .glb, so a pack's .glb is read from beside the
scene folder, as `<scene>/../<pack>.glb`, the way a bar keeps its `scene/` next to its `.glb`.

Units: the layout, the pack's .glb and the stage's lights and cameras (positions, `size`,
`radius`) share the project's units and go to Blender unconverted; only the density is in real
metres, so a piece's pixels per project unit are its pixels per metre divided by the style's
`units_per_metre`. A version 2 stage file multiplies a point, spot or area light's strength by
`units_per_metre` squared, tested at 0.747 in `test/blender/test_bake_scale.py`.
"""

from __future__ import annotations

import itertools
import json
import os
import re
import shutil
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from model_kit.blender import runner
from model_kit.core.bake_data import BAKE_DIR, baked_boxes, box_of, box_rounding, placement_of
from model_kit.core.bake_record import BOX_OFF, MANIFEST, read_record
from model_kit.core.errors import ManifestError
from model_kit.core.exr import read_exr
from model_kit.core.glb import GlbFile
from model_kit.core.glb_shape import not_compared, shape_changes
from model_kit.core.hdr_png import write_hdr_png
from model_kit.core.manifest import check_stage, load_stage
from model_kit.core.scene import load_scene, piece_key
from model_kit.core.stage_lights import lights_spec, resolve_lights

SCRIPT = Path(__file__).resolve().parent / "blender" / "bake_render.py"
# Each run has two folders of its own beside `bake/`, named by its process and its number in that
# process: `bake.partial-<process>-<run>/`, where Blender writes until the run succeeds, and
# `bake.old-<process>-<run>/`, the old bake for the moment the new one takes its place. Two bakes
# of one scene with one folder would mix their pictures. Each holds the file `MARK`, which names its
# run: a folder without it is the person's own, whatever it is called, and is never touched.
PARTIAL = ".partial"
OLD = ".old"
MARK = ".model-kit-run"
WORK_NAME = re.compile(rf"(?:{re.escape(PARTIAL)}|{re.escape(OLD)})-(\d+-\d+)")
BAKE_TIMEOUT = 3600  # seconds; `bake --timeout` sets another limit
_RUNS = itertools.count()
_LIVE: set[str] = set()  # this process's runs that have not ended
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
    notes: tuple[str, ...] = ()  # what the plan could not compare, one printed line each
    # each still part's box where the scene folder puts it, and the rounding it may be off by
    boxes: Mapping[str, tuple[Any, float]] = field(default_factory=dict)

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
    live piece the scene lacks, a still piece with no `view`, or a pack with no .glb, or with one
    whose shape is not the scene's, raises `ManifestError`, naming it."""
    scene, stage_path = Path(scene), Path(stage_path)
    ctx = load_scene(scene, bake=False)  # an old or half-written bake never stops a new one
    stage = load_stage(stage_path)
    check_stage(stage, ctx.layouts)
    layout = ctx.layouts[stage.layout]
    per_unit = 1.0 / ctx.style.units_per_metre  # metres in one project unit
    placements, notes = [], []
    files: dict[Path, GlbFile] = {}
    compared: set[tuple[str, str]] = set()
    boxes: dict[str, tuple[Any, float]] = {}
    for pid, place in layout.placements.items():
        glb = scene.parent / f"{place.pack}.glb"
        if not glb.is_file():
            raise ManifestError(f"{glb}: no .glb for pack {place.pack!r} (placement {pid!r}); "
                                "the bake reads it from beside the scene folder")
        if (place.pack, place.piece) not in compared:
            compared.add((place.pack, place.piece))
            if glb not in files:
                files[glb] = GlbFile(glb)
            key = piece_key(place.pack, place.piece)
            notes += check_shape(files[glb], place.piece, ctx.pieces[key].stored())
        if pid not in stage.live:
            move = place.placement().to_world
            for part, tris in ctx.pieces[piece_key(place.pack, place.piece)].stored().items():
                if len(tris):
                    boxes[f"{pid}/{part}"] = (box_of(move(tris)), box_rounding(tris, place.position))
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
        placement_reflection=dict(stage.placement_reflection), notes=tuple(notes), boxes=boxes)


def check_shape(glb: GlbFile, piece: str, parts: Mapping[str, Any]) -> list[str]:
    """Refuse a .glb whose shape for `piece` is not `parts`, the triangles the scene folder holds
    and the checks measured: the bake would light another shape. Returns the note to print when
    the file's corners could not be compared: it is compressed, or this reader cannot read it and
    Blender may."""
    why = not_compared(glb)
    note = [f"SHAPE {piece}: not compared with the scene folder: {glb.path.name} {why}"] if why else []
    changes = shape_changes(glb, piece, parts)
    if changes:
        more = f"; and {len(changes) - 3} more" if len(changes) > 3 else ""
        raise ManifestError(f"{glb.path}: its shape is not the one the scene folder holds, so no check "
                            f"has measured it: {'; '.join(changes[:3])}{more}. Build the pack "
                            "again, so that both come from one build")
    return note


def bake_device() -> str:
    """The device from `MODEL_KIT_DEVICE`: "GPU" when unset. Any other value raises."""
    value = os.environ.get(DEVICE_ENV, "GPU").strip().upper()
    if value not in ("GPU", "CPU"):
        raise ManifestError(f"{DEVICE_ENV}={value}: use GPU or CPU")
    return value


def crashed(result: runner.RunResult) -> bool:
    """Blender died by a signal (an abort or a fault), not by a Python error or the timeout."""
    return result.code < 0 and "Blender timed out" not in result.log[-200:]


def _ended(run: str) -> bool | None:
    """Whether `run` (`<process>-<number>`, as a work folder names it) has ended; None when this
    machine cannot say."""
    process = int(run.split("-")[0])
    if process == os.getpid():
        return run not in _LIVE
    if sys.platform == "win32":
        return None  # `os.kill(pid, 0)` asks on Unix, and stops the process on Windows
    try:
        os.kill(process, 0)
    except ProcessLookupError:
        return True
    except PermissionError:  # it runs, as another user
        return False
    return False


def _mark(folder: Path, run: str) -> None:
    (folder / MARK).write_text(run, encoding="utf-8")


def _run_of(path: Path, name: str) -> str | None:
    """The run that made `path` as a work folder beside the folder `name`; None for any other
    folder: one of another name, or one that does not hold the mark of the run its name says."""
    said = WORK_NAME.fullmatch(path.name[len(name):])
    mark = path / MARK
    if said is None or path.is_symlink() or not mark.is_file():
        return None
    return said[1] if mark.read_text(encoding="utf-8") == said[1] else None


def _remove(path: Path) -> None:
    """Take away a folder of the kit's own, or a link to a folder: never what the link leads to."""
    if path.is_symlink():
        path.unlink()
    else:
        shutil.rmtree(path)


def _clear_ended(out: Path) -> None:
    """Remove what ended runs left beside `out`. When `out` is missing and an ended run left the
    old bake it had set aside, that run stopped before its new bake took the place: the old bake
    goes back first. A folder of a run that still goes is left alone, and so is every folder that
    no run marked as its own (`_run_of`)."""
    for path in (out.with_name(out.name + PARTIAL), out.with_name(out.name + OLD)):
        if path.is_dir():
            _say(f"model_kit: {path} is no work folder of this bake: it is yours, or an older kit's "
                 "bake was stopped and left it. It is not touched")
    ended = []
    for path in out.parent.glob(f"{out.name}.*"):
        run = _run_of(path, out.name)
        if run is None:
            continue
        state = _ended(run)
        if state is None:
            print(f"model_kit: {path} is another bake's work folder; delete it if no bake of "
                  "this scene runs")
        elif state:
            ended.append(path)
    kept = sorted((p for p in ended if p.name.startswith(out.name + OLD)),
                  key=lambda p: p.stat().st_mtime)
    if kept and not os.path.lexists(out):
        kept[-1].rename(out)
        (out / MARK).unlink()
        ended.remove(kept[-1])
    for path in ended:
        shutil.rmtree(path)


def _say(text: str) -> None:
    """Print `text` at once. A reader that has gone (`model-kit bake ... | head`) does not stop a
    bake: what is left to say goes nowhere."""
    try:
        print(text, flush=True)
    except BrokenPipeError:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())


def _print_reported(line: str) -> None:
    """Print one line of Blender's log if the script marked it for the person (`runner.report`)."""
    for text in runner.reported(line):
        _say(text)


def run_bake(plan: BakePlan, *, replace: bool, timeout: float,
             cpu_timeout: float | None = None) -> Path:
    """Run the plan in Blender and return `<scene>/bake`. A scene that already has the folder
    raises, naming it, unless `replace` is true.

    Blender writes into a work folder that no other run uses, and what ended runs left is cleared
    first (`_clear_ended`). The lines the script reports are printed as they come. Only when
    Blender has finished, the record reads, and every picture it names is there and written again
    for a web host does the folder take the place of `bake/`: a failed or stopped run leaves the
    old bake as it was, and never half a bake under `bake/`. A finished bake that cannot take the
    place stays in its work folder, and the error says where. A bake that another run finished in
    the meantime is refused as an older one is, unless `replace` is true. `timeout` and
    `cpu_timeout` go to `runner.run_blender`."""
    out = plan.out
    _clear_ended(out)
    refusal = f"{out}: already exists; run with --replace to bake over it"
    if os.path.lexists(out) and not replace:
        raise ManifestError(refusal)
    for note in plan.notes:
        _say(note)
    run, partial = _work_folder(out)
    whole = False
    try:
        size = _bake_into(plan, partial, run, timeout=timeout, cpu_timeout=cpu_timeout)
        whole = True
        web = [*_record_boxes(plan, partial), *write_web_pictures(partial)]
        if os.path.lexists(out) and not replace:
            raise ManifestError(refusal)
        _swap(partial, out, out.with_name(f"{out.name}{OLD}-{run}"), run)
    except BaseException:
        if whole and partial.is_dir():
            (partial / MARK).unlink(missing_ok=True)  # the person's from now on
            print("model_kit: the bake finished but did not take its place; it is kept in "
                  f"{partial}. To use it, move {out} away and give that folder its name; else "
                  "delete it", file=sys.stderr)
        else:
            shutil.rmtree(partial, ignore_errors=True)
        raise
    finally:
        _LIVE.discard(run)
    _say(f"atlas {size} px square (packed at {2 * size} px, each island padded 4 px)")
    for line in web:
        _say(line)
    return out


def _work_folder(out: Path) -> tuple[str, Path]:
    """A new run and its work folder, made and marked. A number whose folder is there already is
    passed over: a finished bake that was kept has no mark, and in a container the next process often
    has the last one's number."""
    out.parent.mkdir(parents=True, exist_ok=True)
    while True:
        run = f"{os.getpid()}-{next(_RUNS)}"
        partial = out.with_name(f"{out.name}{PARTIAL}-{run}")
        if os.path.lexists(out.with_name(f"{out.name}{OLD}-{run}")):
            continue
        _LIVE.add(run)  # before the folder is there, or another bake here would clear it
        try:
            partial.mkdir()
        except FileExistsError:
            _LIVE.discard(run)
            continue
        _mark(partial, run)
        return run, partial


def _record_boxes(plan: BakePlan, partial: Path) -> list[str]:
    """Write into the record how far the parts of each still placement stand from where the scene
    folder puts them, where that is more than one rounding (`BOX_OFF`, empty when none is), and
    return one line for each. The .glb of a pack that was built far from the origin holds coarser numbers, and a
    compressed one moves its corners. `bake-files` allows that much when it asks later whether the
    scene has changed since the bake."""
    manifest = partial / MANIFEST
    record = read_record(manifest)
    baked = (baked_boxes(GlbFile(partial / f"{plan.layout}.glb"), record["uv_channel"])
             if plan.boxes else {})
    off: dict[str, float] = {}
    for node, (want, rounding) in plan.boxes.items():
        if node in baked:
            far = float(abs(baked[node] - want).max())
            pid = placement_of(node)
            if far > rounding:
                off[pid] = max(far, off.get(pid, 0.0))
    manifest.write_text(json.dumps({**record, BOX_OFF: off}, indent=1), encoding="utf-8")
    return [f"SHAPE {pid}: its baked parts stand up to {far:.3g} from the scene folder's"
            for pid, far in off.items()]


def _bake_into(plan: BakePlan, partial: Path, run: str, *, timeout: float,
               cpu_timeout: float | None) -> int:
    """Run Blender into the empty folder `partial`, marked as `run`'s. Returns the picture size. A run that failed
    or wrote no record raises."""
    spec = {**plan.spec(), "out": str(partial)}
    limits = {"timeout": timeout, "cpu_timeout": cpu_timeout, "on_line": _print_reported}
    result = runner.run_blender(SCRIPT, [json.dumps(spec)], **limits)
    if spec["device"] == "GPU" and crashed(result):
        # A Metal kernel compile has aborted Blender while another Blender ran.
        print(f"model_kit: the GPU bake crashed (exit {result.code}); baking again on the CPU")
        shutil.rmtree(partial)
        partial.mkdir()
        _mark(partial, run)
        spec["device"] = "CPU"
        result = runner.run_blender(SCRIPT, [json.dumps(spec)], **limits)
    manifest = partial / MANIFEST
    if not result.ok or not manifest.is_file():
        kept = f"; {plan.out} is left as it was" if plan.out.exists() else ""
        if result.ok:
            raise ManifestError(f"the bake run wrote no {manifest.name}{kept}")
        log = result.log.replace(runner.REPORT_MARK, "")
        raise ManifestError(f"the bake run failed{kept}:\n{log[-3000:]}")
    return read_record(manifest)["size"]


def _swap(partial: Path, out: Path, old: Path, run: str) -> None:
    """Give the whole bake in `partial` the place of `out`. An old bake steps aside to `old`
    first, marked as `run`'s, and goes back if the new one cannot take the place. Where `out` is a
    link, only the link goes."""
    aside = os.path.lexists(out)
    linked = out.is_symlink()
    if aside:
        if not linked:
            _mark(out, run)
        try:
            out.rename(old)
        except OSError:
            if not linked:
                (out / MARK).unlink()
            raise
    try:
        partial.rename(out)
    except OSError:
        if aside and not os.path.lexists(out):
            old.rename(out)
            if not linked:
                (out / MARK).unlink()
        raise
    (out / MARK).unlink()
    if aside:
        _remove(old)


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
