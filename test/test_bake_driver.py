"""The bake driver's refusal and pass-through, with no Blender: the Blender run is replaced."""

import dataclasses
import itertools
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from core.test_exr import encode

from model_kit import bake
from model_kit.blender import runner
from model_kit.compare import Difference
from model_kit.core.checks.bake_files import STALE, BakeFiles
from model_kit.core.errors import ManifestError
from model_kit.core.exr import read_exr
from model_kit.core.geom import is_closed
from model_kit.core.glb import GlbFile, glb_mesh_attributes
from model_kit.core.manifest import PieceLight
from model_kit.core.scene import load_scene, save_scene

BAR05 = Path(__file__).resolve().parents[1] / "bars" / "05-lamp"


def marked(*lines: str) -> str:
    """A log's text for lines the Blender script gave to `runner.report`."""
    return "".join(f"{runner.REPORT_MARK}{line}\n" for line in lines)


def said(on_line, log: str) -> runner.RunResult:
    """A good run that wrote `log`, each line given to `on_line` as `run_blender` gives it."""
    for line in log.splitlines(keepends=True):
        on_line(line)
    return runner.RunResult(True, 0, log)


def ended_process() -> int:
    """The number of a process that has ended."""
    process = subprocess.Popen([sys.executable, "-c", ""])
    process.wait()
    return process.pid


# the least `bake.json` the kit reads: what the driver's own readers need of the real one
RECORD = {"bake": 1, "layout": "room", "mode": "full", "size": 8, "units": "irradiance/pi",
          "layers": {}}
WRITTEN = {**RECORD, "box_off": {}}  # as the driver leaves it: every bake says what stood off


def plan_for(scene: Path) -> bake.BakePlan:
    return bake.BakePlan(
        scene=scene, layout="room", mode="full", placements=(), live=(), cameras=(), lights=(),
        layers=("lamp",), texels_per_m=16, samples=16, seed=1, out=scene / bake.BAKE_DIR)


@pytest.fixture
def fake_blender(monkeypatch):
    """Replace the Blender run. It records what the folder held when Blender would have
    started, and writes a bake.json and one picture line, as the real script does."""
    seen = {}

    def run_blender(script, args, *, timeout, blend=None, cpu_timeout=None,
                    on_line=None):
        out = Path(json.loads(args[0])["out"])
        seen["held"] = sorted(p.name for p in out.iterdir())
        seen["old_kept_while_running"] = (out.parent / bake.BAKE_DIR).exists()
        (out / "bake.json").write_text(json.dumps(RECORD))
        return said(on_line, "noise\n" + marked("PICTURE lamp.exr 1234 bytes (8 px square)"))

    monkeypatch.setattr(bake.runner, "run_blender", run_blender)
    return seen


def test_existing_bake_refused(tmp_path, fake_blender):
    """A scene with a `bake/` folder is refused, naming the folder, before Blender starts; the
    folder and what it holds are left alone. With `replace=True` Blender writes into an empty
    work folder, and the old bake is still there while it runs; the new bake then takes its
    place."""
    plan = plan_for(tmp_path)
    (tmp_path / "bake").mkdir()
    (tmp_path / "bake" / "old.exr").write_bytes(b"old")
    with pytest.raises(ManifestError, match=str(tmp_path / "bake")):
        bake.run_bake(plan, replace=False, timeout=1)
    assert "held" not in fake_blender
    assert (tmp_path / "bake" / "old.exr").read_bytes() == b"old"
    bake.run_bake(plan, replace=True, timeout=1)
    assert fake_blender["held"] == [bake.MARK]
    assert fake_blender["old_kept_while_running"] is True
    assert not (tmp_path / "bake" / "old.exr").exists()
    assert [p.name for p in (tmp_path / "bake").iterdir()] == ["bake.json"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["bake"]  # no partial or old left


def stopped_blender(monkeypatch, *, write_manifest: bool = False):
    """A Blender run that stops part way: it writes one picture into its folder (and, with
    `write_manifest`, a bake.json) and is not ok, as a killed or crashed run is."""
    def run_blender(script, args, *, timeout, blend=None, cpu_timeout=None,
                    on_line=None):
        out = Path(json.loads(args[0])["out"])
        (out / "window.exr").write_bytes(b"half")
        if write_manifest:
            (out / "bake.json").write_text("{}")
        return runner.RunResult(False, -1, "model_kit: Blender timed out after 1 s\n")
    monkeypatch.setattr(bake.runner, "run_blender", run_blender)


@pytest.mark.parametrize("write_manifest", [False, True])
def test_a_stopped_bake_leaves_the_old_bake(tmp_path, monkeypatch, write_manifest):
    """Blender stops after one picture: the old bake is left as it was, the half-written folder
    is cleared, and the error says the old bake was kept."""
    (tmp_path / "bake").mkdir()
    (tmp_path / "bake" / "bake.json").write_text('{"old": true}')
    stopped_blender(monkeypatch, write_manifest=write_manifest)
    with pytest.raises(ManifestError, match="left as it was"):
        bake.run_bake(plan_for(tmp_path), replace=True, timeout=1)
    assert (tmp_path / "bake" / "bake.json").read_text() == '{"old": true}'
    assert sorted(p.name for p in tmp_path.iterdir()) == ["bake"]


def work_folder(scene: Path, kind: str, process: int) -> Path:
    """The folder of a run by `process`, as `run_bake` makes and marks it, with one file in it."""
    folder = scene / f"bake{kind}-{process}-1"
    folder.mkdir()
    (folder / bake.MARK).write_text(f"{process}-1")
    return folder


def test_a_folder_an_ended_run_left_is_cleared(tmp_path, fake_blender):
    """A run stopped by a restart left its work folder with a picture and no bake.json: the next
    run clears it. The folder of a run that still goes is left alone."""
    stale = work_folder(tmp_path, bake.PARTIAL, ended_process())
    going = work_folder(tmp_path, bake.PARTIAL, os.getppid())
    for folder in (stale, going):
        (folder / "window.exr").write_bytes(b"half")
    bake.run_bake(plan_for(tmp_path), replace=False, timeout=1)
    assert fake_blender["held"] == [bake.MARK]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["bake", going.name]
    assert sorted(p.name for p in (tmp_path / "bake").iterdir()) == ["bake.json"]


OWN_FOLDERS = ("bake.old", "bake.partial", "bake.old-good", "bake.old_2", "bake.older",
               "bake.partial notes", "bake.old-20250101", "bake.old-20261226120000",
               "bake.old-{ended}-1", "bake.partial-{ended}-1")


@pytest.mark.parametrize("baked", [False, True])
@pytest.mark.parametrize("replace", [False, True])
def test_a_folder_the_person_made_is_never_touched(tmp_path, fake_blender, baked, replace):
    """Folders with a name like a work folder's, and none of them marked by a run: a bake that runs
    and one that is refused both leave each as it was, and none takes the place of a missing
    `bake/`."""
    names = [name.format(ended=ended_process()) for name in OWN_FOLDERS]
    for name in names + ["bake"] * baked:
        (tmp_path / name).mkdir()
        (tmp_path / name / "bake.json").write_text(name)
    if baked and not replace:
        with pytest.raises(ManifestError, match="already exists"):
            bake.run_bake(plan_for(tmp_path), replace=replace, timeout=1)
    else:
        bake.run_bake(plan_for(tmp_path), replace=replace, timeout=1)
        assert json.loads((tmp_path / "bake" / "bake.json").read_text()) == WRITTEN
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(["bake", *names])
    assert all((tmp_path / name / "bake.json").read_text() == name for name in names)


@pytest.mark.parametrize("whole", [True, False])
def test_a_bake_that_is_a_link_is_replaced_and_what_it_leads_to_is_kept(tmp_path, fake_blender,
                                                                       whole):
    scene, elsewhere = tmp_path / "scene", tmp_path / "elsewhere"
    scene.mkdir()
    if whole:
        elsewhere.mkdir()
        (elsewhere / "bake.json").write_text("mine")
    (scene / "bake").symlink_to(elsewhere)
    with pytest.raises(ManifestError, match="already exists"):
        bake.run_bake(plan_for(scene), replace=False, timeout=1)
    bake.run_bake(plan_for(scene), replace=True, timeout=1)
    assert [p.name for p in scene.iterdir()] == ["bake"] and not (scene / "bake").is_symlink()
    if whole:
        assert [p.name for p in elsewhere.iterdir()] == ["bake.json"]


def test_a_reader_that_goes_away_does_not_lose_the_bake(tmp_path):
    """`model-kit bake ... | head -1`: the pipe closes while the bake runs."""
    script = tmp_path / "run.py"
    script.write_text(f"""
import json, sys, time
from pathlib import Path
sys.path[:0] = {[p for p in sys.path if p]!r}
from model_kit import bake
from model_kit.blender import runner
def run_blender(script, args, *, timeout, blend=None, cpu_timeout=None, on_line=None):
    out = Path(json.loads(args[0])["out"])
    for i in range(30):
        on_line(runner.REPORT_MARK + f"LINE {{i}}\\n")
        time.sleep(0.02)
    (out / "bake.json").write_text({json.dumps(json.dumps(RECORD))})
    return runner.RunResult(True, 0, "")
bake.runner.run_blender = run_blender
scene = Path(sys.argv[1])
bake.run_bake(bake.BakePlan(scene=scene, layout="room", mode="full", placements=(), live=(),
    cameras=(), lights=(), layers=("lamp",), texels_per_m=16, samples=16, seed=1,
    out=scene / "bake"), replace=False, timeout=1)
print("a line after it")
""")
    scene = tmp_path / "scene"
    scene.mkdir()
    process = subprocess.Popen([sys.executable, str(script), str(scene)], stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True)
    assert process.stdout.readline() == "LINE 0\n"
    process.stdout.close()
    assert process.stderr.read() == "" and process.wait() == 0
    assert [p.name for p in scene.iterdir()] == ["bake"]
    assert [p.name for p in (scene / "bake").iterdir()] == ["bake.json"]


def test_a_finished_bake_that_cannot_take_its_place_is_kept(tmp_path, fake_blender, monkeypatch,
                                                            capsys):
    """The swap fails: the old bake goes back, and the new one, whole, stays where it was made. It
    is the person's then: the next bake leaves it alone."""
    (tmp_path / "bake").mkdir()
    (tmp_path / "bake" / "bake.json").write_text('{"old": true}')
    rename = Path.rename

    def stuck(self, target):
        if self.name.startswith("bake" + bake.PARTIAL):
            raise PermissionError("the folder is open elsewhere")
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", stuck)
    with pytest.raises(PermissionError):
        bake.run_bake(plan_for(tmp_path), replace=True, timeout=1)
    monkeypatch.undo()
    old, kept = sorted(tmp_path.iterdir())
    assert [p.name for p in old.iterdir()] == ["bake.json"]
    assert (old / "bake.json").read_text() == '{"old": true}'
    assert str(kept) in capsys.readouterr().err
    assert json.loads((kept / "bake.json").read_text()) == WRITTEN
    with pytest.raises(ManifestError, match="already exists"):
        bake.run_bake(plan_for(tmp_path), replace=False, timeout=1)
    assert kept.is_dir()


def test_a_kept_bake_outlives_a_run_with_its_number(tmp_path, monkeypatch, fake_blender):
    """In a container the next process often has the last one's number. A run that meets a kept bake
    under its own number takes the next, whether it ends well or not."""
    kept = tmp_path / f"bake{bake.PARTIAL}-{os.getpid()}-1"
    aside = tmp_path / f"bake{bake.OLD}-{os.getpid()}-2"
    for folder in (kept, aside):
        folder.mkdir()
        (folder / "bake.json").write_text("mine")
    monkeypatch.setattr(bake, "_RUNS", itertools.count(1))
    bake.run_bake(plan_for(tmp_path), replace=True, timeout=1)
    monkeypatch.setattr(bake, "_RUNS", itertools.count(1))
    stopped_blender(monkeypatch)
    with pytest.raises(ManifestError, match="left as it was"):
        bake.run_bake(plan_for(tmp_path), replace=True, timeout=1)
    assert [(folder / "bake.json").read_text() for folder in (kept, aside)] == ["mine", "mine"]
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(["bake", kept.name, aside.name])


def test_an_old_bake_that_cannot_step_aside_keeps_no_mark(tmp_path, fake_blender, monkeypatch,
                                                          capsys):
    (tmp_path / "bake").mkdir()
    (tmp_path / "bake" / "bake.json").write_text('{"old": true}')
    rename = Path.rename

    def stuck(self, target):
        if self.name == "bake":
            raise PermissionError("the folder is open elsewhere")
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", stuck)
    with pytest.raises(PermissionError):
        bake.run_bake(plan_for(tmp_path), replace=True, timeout=1)
    assert [p.name for p in (tmp_path / "bake").iterdir()] == ["bake.json"]
    assert "To use it, move" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["bake.old", "bake.partial"])
def test_a_folder_an_older_kit_left_is_named(tmp_path, fake_blender, capsys, name):
    (tmp_path / name).mkdir()
    bake.run_bake(plan_for(tmp_path), replace=False, timeout=1)
    assert f"{tmp_path / name} is no work folder of this bake" in capsys.readouterr().out


def test_a_run_stopped_mid_swap_puts_the_old_bake_back(tmp_path, fake_blender):
    """Stopped after the old bake stepped aside and before the new one took its place: the old
    bake goes back first, so without --replace it is refused as any kept bake is."""
    old = work_folder(tmp_path, bake.OLD, ended_process())
    (old / "bake.json").write_text('{"old": true}')
    with pytest.raises(ManifestError, match="already exists"):
        bake.run_bake(plan_for(tmp_path), replace=False, timeout=1)
    assert (tmp_path / "bake" / "bake.json").read_text() == '{"old": true}'
    assert sorted(p.name for p in tmp_path.iterdir()) == ["bake"]


def two_layer_blender(monkeypatch, *, between=lambda folder: None):
    """A Blender run that writes two layer pictures and their record, and calls `between` with its
    folder after the first picture. Each run's pictures hold its own number, from 1."""
    count = itertools.count(1)

    def run_blender(script, args, *, timeout, blend=None, cpu_timeout=None, on_line=None):
        out, run = Path(json.loads(args[0])["out"]), next(count)
        for layer in ("a", "b"):
            out.mkdir(parents=True, exist_ok=True)  # Blender makes a picture's folder again
            (out / f"{layer}.exr").write_bytes(encode(np.full((8, 8, 3), run, np.float16)))
            if layer == "a":
                between(out)
        (out / "bake.json").write_text(json.dumps({**RECORD, "layers": {
            layer: {"picture": f"{layer}.exr"} for layer in ("a", "b")}}))
        return runner.RunResult(True, 0, "")

    monkeypatch.setattr(bake.runner, "run_blender", run_blender)


def runs_in(folder: Path) -> list[float]:
    """Which run made each picture of the bake in `folder`."""
    return [float(read_exr(folder / f"{layer}.exr").max()) for layer in ("a", "b")]


@pytest.mark.parametrize("replace", [False, True])
def test_two_bakes_at_once_never_mix(tmp_path, monkeypatch, replace):
    """A second bake of the scene runs from start to end while the first one is between two
    pictures. `bake/` never holds pictures of both, and the first one, when it was not told to
    replace, is refused: a bake took the place in the meantime. It stays in its own folder then."""
    inner = []

    def between(folder):
        if not inner:
            inner.append(True)
            bake.run_bake(plan_for(tmp_path), replace=False, timeout=1)
            assert runs_in(tmp_path / "bake") == [2.0, 2.0]

    two_layer_blender(monkeypatch, between=between)
    if replace:
        bake.run_bake(plan_for(tmp_path), replace=True, timeout=1)
        assert runs_in(tmp_path / "bake") == [1.0, 1.0]
    else:
        with pytest.raises(ManifestError, match="already exists"):
            bake.run_bake(plan_for(tmp_path), replace=False, timeout=1)
        assert runs_in(tmp_path / "bake") == [2.0, 2.0]
        assert runs_in(next(tmp_path.glob("bake.partial-*"))) == [1.0, 1.0]
    assert len(list(tmp_path.iterdir())) == (1 if replace else 2)


def test_a_blender_that_outlived_its_bake_cannot_write_into_the_next(tmp_path, monkeypatch):
    """The process that ran a bake was stopped, and its Blender goes on writing into the folder it
    was given. The next bake has another folder, so it holds none of those pictures."""
    first = []
    two_layer_blender(monkeypatch, between=first.append)
    bake.run_bake(plan_for(tmp_path), replace=False, timeout=1)

    def between(_folder):
        first[0].mkdir(parents=True, exist_ok=True)
        (first[0] / "a.exr").write_bytes(encode(np.full((8, 8, 3), 9, np.float16)))

    two_layer_blender(monkeypatch, between=between)
    bake.run_bake(plan_for(tmp_path), replace=True, timeout=1)
    assert runs_in(tmp_path / "bake") == [1.0, 1.0]


def test_a_web_picture_that_cannot_be_written_leaves_the_old_bake(tmp_path, monkeypatch):
    """The disk is full at the second web picture: the old bake is still there, whole, and the
    new one's own pictures are kept beside it."""
    (tmp_path / "bake").mkdir()
    (tmp_path / "bake" / "bake.json").write_text('{"old": true}')
    two_layer_blender(monkeypatch)
    written = []

    def write(target, _pixels):
        written.append(target)
        if len(written) == 2:
            raise OSError("No space left on device")
        target.write_bytes(b"png")
        return 3

    monkeypatch.setattr(bake, "write_hdr_png", write)
    with pytest.raises(OSError, match="No space left"):
        bake.run_bake(plan_for(tmp_path), replace=True, timeout=1)
    assert (tmp_path / "bake" / "bake.json").read_text() == '{"old": true}'
    (kept,) = tmp_path.glob("bake.partial-*")
    assert runs_in(kept) == [1.0, 1.0]


def test_plan_ignores_a_half_written_bake(tmp_path):
    """A scene whose `bake/` holds one picture and no bake.json (a run stopped before this fix
    could leave one): the gate cannot read it, but `plan_bake` reads the scene without its bake,
    so `--replace` can bake over it."""
    bar = tmp_path / "05-lamp"
    shutil.copytree(BAR05, bar, ignore=shutil.ignore_patterns("bake"))
    (bar / "scene" / "bake").mkdir()
    (bar / "scene" / "bake" / "window.exr").write_bytes(b"half")
    with pytest.raises(ManifestError, match="no bake.json"):
        load_scene(bar / "scene")
    plan = bake.plan_bake(bar / "scene", bar / "stage.json")
    assert plan.layout == "desk" and plan.out == bar / "scene" / "bake"


def test_a_glb_of_another_shape_is_refused(tmp_path):
    """One corner of the pack's .glb moved by a millimetre, inside the piece's box: no check reads
    the .glb, so the bake would light a shape that none measured."""
    bar = bar_copy(tmp_path)
    assert bake.plan_bake(bar / "scene", bar / "stage.json").notes == ()
    glb = GlbFile(bar / "lamp.glb")
    js, data = glb.json, bytearray(glb.data)
    node = next(n for n in js["nodes"] if n["name"] == "Lamp/shade")
    corners = js["accessors"][js["meshes"][node["mesh"]]["primitives"][0]["attributes"]["POSITION"]]
    start = data.index(b"BIN\0") + 4 + corners.get("byteOffset", 0)
    start += js["bufferViews"][corners["bufferView"]].get("byteOffset", 0)
    y = np.frombuffer(data, dtype="<f4", count=1, offset=start + 4)[0]
    data[start + 4:start + 8] = np.float32(y - 0.001 * np.sign(y)).tobytes()
    (bar / "lamp.glb").write_bytes(data)
    with pytest.raises(ManifestError, match="Lamp/shade: its triangles are not where"):
        bake.plan_bake(bar / "scene", bar / "stage.json")


def test_a_corner_s_copies_a_rounding_apart_are_no_other_shape(tmp_path):
    """The build stored one of a corner's copies a little off, in the .glb and in the scene folder
    alike. Loading the scene joins the copies, for the checks; the bake and `bake-files` compare what
    the two files hold."""
    bar = bar_copy(tmp_path)
    glb = GlbFile(bar / "lamp.glb")
    js, data = glb.json, bytearray(glb.data)
    desk = bar / "scene" / "pieces" / "lamp" / "Desk.npz"
    held = dict(np.load(desk))
    corners = np.concatenate([t.reshape(-1, 3) for t in held.values()])
    size = float(np.linalg.norm(np.ptp(corners, axis=0)))
    part = next(iter(held))
    node = next(n for n in js["nodes"] if n["name"] == f"Desk/{part}")
    points = glb_mesh_attributes(glb, f"Desk/{part}")["POSITION"]
    far = int(np.lexsort(points.T)[-1])  # one of the copies of an outer corner, moved further out
    where = js["accessors"][js["meshes"][node["mesh"]]["primitives"][0]["attributes"]["POSITION"]]
    start = data.index(b"BIN\0") + 4 + where.get("byteOffset", 0) + 12 * far
    start += js["bufferViews"][where["bufferView"]].get("byteOffset", 0)
    data[start:start + 4] = np.float32(points[far, 0] + 6e-6 * size).tobytes()
    (bar / "lamp.glb").write_bytes(data)
    mesh = glb_mesh_attributes(GlbFile(bar / "lamp.glb"), f"Desk/{part}")
    raw = mesh["POSITION"][mesh["indices"]].reshape(-1, 3, 3)
    held[part] = raw.astype(held[part].dtype)
    np.savez_compressed(desk, **held)

    ctx = load_scene(bar / "scene")
    assert is_closed(ctx.pieces["lamp:Desk"].parts[part]) and not is_closed(held[part])
    plan = bake.plan_bake(bar / "scene", bar / "stage.json")
    assert plan.notes == ()
    again = tmp_path / "again"  # the scene, loaded and saved, still matches the .glb
    save_scene(load_scene(bar / "scene", bake=False), again / "scene")
    for name in ("lamp.glb", "stage.json"):
        shutil.copy(bar / name, again / name)
    assert bake.plan_bake(again / "scene", again / "stage.json").notes == ()

    shipped = load_scene(BAR05 / "scene")  # its bake, with the desk as Blender would now bake it
    layout = shipped.layouts[shipped.bake.layout]
    pid, place = next((k, p) for k, p in layout.placements.items() if p.piece == "Desk")
    placed = place.placement().to_world(raw.astype(float)).astype(np.float32).astype(float)
    want, _ = plan.boxes[f"{pid}/{part}"]  # what the bake measures its own .glb against
    exact = place.placement().to_world(raw.astype(float)).reshape(-1, 3)
    assert np.array_equal(want, [exact.min(axis=0), exact.max(axis=0)])
    lit = dataclasses.replace(shipped.bake, box_off={}, positions={**shipped.bake.positions,
                                                                   f"{pid}/{part}": placed})
    found = BakeFiles().run(dataclasses.replace(shipped, pieces=ctx.pieces, bake=lit))
    assert [f.item for f in found if f.rule == STALE] == []


@pytest.mark.held("bars/01-strat")
def test_a_compressed_glb_is_named_as_not_compared(tmp_path, fake_blender, capsys):
    strat = GlbFile(BAR05.parent / "01-strat" / "strat.glb")
    parts = load_scene(BAR05.parent / "01-strat" / "scene", bake=False).pieces["strat:Strat"].parts
    notes = bake.check_shape(strat, "Strat", parts)
    assert notes == [("SHAPE Strat: not compared with the scene folder: strat.glb is "
                      "Draco-compressed")]
    bake.run_bake(dataclasses.replace(plan_for(tmp_path), notes=tuple(notes)), replace=False,
                  timeout=1)
    assert notes[0] in capsys.readouterr().out.splitlines()


@pytest.mark.held("bars/01-strat")
def test_a_compressed_glb_with_another_part_is_refused():
    strat = GlbFile(BAR05.parent / "01-strat" / "strat.glb")
    parts = load_scene(BAR05.parent / "01-strat" / "scene", bake=False).pieces["strat:Strat"].parts
    with pytest.raises(ManifestError, match="the .glb has no such mesh"):
        bake.check_shape(strat, "Strat", {**parts, "strap": next(iter(parts.values()))})


def test_plan_carries_the_full_layers_and_marks_their_lights(tmp_path):
    """A stage's `full_layers` reach Blender in the spec, and each light on one is `live: false`
    there, so the bake's record tells a page to make no live light for it."""
    bar = tmp_path / "05-lamp"
    shutil.copytree(BAR05, bar, ignore=shutil.ignore_patterns("bake"))
    assert bake.plan_bake(bar / "scene", bar / "stage.json").spec()["full_layers"] == []
    style = load_scene(bar / "scene", bake=False).style
    assert bake.plan_bake(bar / "scene", bar / "stage.json").spec()[
        "units_per_metre"] == style.units_per_metre
    stage = json.loads((bar / "stage.json").read_text())
    (bar / "stage.json").write_text(json.dumps(stage | {"full_layers": ["sky", "ground"]}))
    spec = bake.plan_bake(bar / "scene", bar / "stage.json").spec()
    assert spec["full_layers"] == ["ground", "sky"]
    assert {li["id"] for li in spec["lights"] if not li["live"]} == {"sky", "ground"}


def test_picture_bytes_pass_through(tmp_path, fake_blender, capsys):
    bake.run_bake(plan_for(tmp_path), replace=False, timeout=1)
    out = capsys.readouterr().out
    assert "PICTURE lamp.exr 1234 bytes (8 px square)" in out
    assert "noise" not in out


def test_the_bake_relays_every_reported_line(tmp_path, monkeypatch, capsys):
    """Each line the Blender script reports reaches the person as it was written, whatever it
    starts with; a line it only prints does not."""
    lines = ["NORMALS lamp/body: file normals not kept (the file stores no NORMAL for it)",
             "CUT proposed 5 polygons, kept 3", "CUT lamp: 3 polygons cut, 0.2 m2 hidden",
             "SEE ring added 2 polygons beside seen ones, 1 more by aimed rays",
             "REGIONS lamp/body: disk 2; tube 1",
             "STRIPS lamp: 2 bands, 1 stretched, 0 widened", "STRIPS lamp: not laid: an island",
             "ROWS lamp/shade region 0: laid straight, 3 rings, area x1.2, inner ring x1.5",
             "ROWS lamp/cap region 1: left as unrolled: a polygon would flip",
             "BAKE samples: 4 baked (two bakes of 2); the stage asked for 5", "BAKE device CPU",
             "REFLECT mid lamp: mean radiance 0.25, 64x32, 900 bytes",
             "A-LINE-OF-A-NEW-KIND 1"]

    def run_blender(script, args, *, timeout, blend=None, cpu_timeout=None,
                    on_line=None):
        out = Path(json.loads(args[0])["out"])
        (out / "bake.json").write_text(json.dumps(RECORD))
        return said(on_line, "noise\nUNWRAP atlas 8 px square\n" + marked(*lines))

    monkeypatch.setattr(bake.runner, "run_blender", run_blender)
    bake.run_bake(plan_for(tmp_path), replace=False, timeout=1)
    out = capsys.readouterr().out.splitlines()
    assert out[:-1] == lines and out[-1].startswith("atlas 8 px square")


def test_a_failed_bake_shows_its_log_without_the_marks(tmp_path, monkeypatch):
    monkeypatch.setattr(bake.runner, "run_blender", lambda *a, **k: runner.RunResult(
        False, 1, marked("BAKE device CPU") + "RuntimeError: boom\n"))
    with pytest.raises(ManifestError, match="\nBAKE device CPU\nRuntimeError: boom"):
        bake.run_bake(plan_for(tmp_path), replace=False, timeout=1)


def test_web_pictures_cover_the_reflection_pictures(tmp_path):
    """A PNG is written beside each reflection picture, and unpacking it gives the `.exr`'s
    values as it does for a layer picture: the packer's own rounding, nothing more."""
    from model_kit.core.hdr_png import pack_rgbe, read_hdr_png, unpack_rgbe

    rng = np.random.default_rng(5)
    pictures = {"lamp.exr": rng.random((8, 8, 3)) * 4,
                "reflect-mid-lamp.exr": rng.random((16, 32, 3)) * 40}
    for name, rows in pictures.items():
        (tmp_path / name).write_bytes(encode(rows.astype(np.float16)))
    (tmp_path / "bake.json").write_text(json.dumps({
        **RECORD, "layers": {"lamp": {"picture": "lamp.exr"}}, "reflection_units": "radiance",
        "reflections": {"mid": {"position": [0, 1, 0], "size": 32, "placements": [],
                                "pictures": {"lamp": "reflect-mid-lamp.exr"}}}}))
    lines = bake.write_web_pictures(tmp_path)
    assert len(lines) == 2 and lines[1].startswith("WEB PICTURE reflect-mid-lamp.png ")
    for name in pictures:
        exr = read_exr(tmp_path / name)
        png = read_hdr_png((tmp_path / name).with_suffix(".png"))
        assert png.shape == exr.shape
        assert np.array_equal(png, unpack_rgbe(pack_rgbe(exr)))
    (tmp_path / "reflect-mid-lamp.exr").unlink()
    with pytest.raises(ManifestError, match="reflection picture of point 'mid', layer 'lamp'"):
        bake.write_web_pictures(tmp_path)


def test_compare_paths(tmp_path, monkeypatch, capsys):
    """`bake --compare`: no bake yet, bake then compare; a bake and no --replace, compare the
    kept bake without touching it; --replace, bake again then compare."""
    from model_kit import cli

    calls = []
    plan = plan_for(tmp_path)
    monkeypatch.setattr(bake, "plan_bake", lambda scene, stage: plan)
    monkeypatch.setattr(bake, "run_bake", lambda p, *, replace, timeout: (
        calls.append(("bake", replace)) or p.out))
    monkeypatch.setattr(cli.compare_module, "compare", lambda *a, **k: (
        calls.append(("compare",)) or [("top", Difference(0.5, 0.9, 0.01)),
                                       ("side", Difference(None, 0.0, 0.2))]))
    monkeypatch.setattr(cli.tones_module, "surface_tones", lambda out: [])  # no .glb here
    argv = ["bake", str(tmp_path), "--stage", "s.json", "--compare"]
    assert cli.main(argv) == 0
    assert calls == [("bake", False), ("compare",)]
    calls.clear()
    (tmp_path / "bake").mkdir()
    assert cli.main(argv) == 0
    assert calls == [("compare",)]
    printed = capsys.readouterr().out
    assert "top 0.5000 (covered in both 90.0%, in only one 1.0%)" in printed
    assert "side no pixel covered in both (covered in both 0.0%, in only one 20.0%)" in printed
    calls.clear()
    assert cli.main([*argv, "--replace"]) == 0
    assert calls == [("bake", True), ("compare",)]
    calls.clear()
    assert cli.main(["bake", str(tmp_path), "--stage", "s.json"]) == 0  # no --compare: as before
    assert calls == [("bake", False)]


def test_tones_print_before_the_comparison(tmp_path, monkeypatch, capsys):
    from model_kit import cli
    from model_kit.core.tones import Tone

    plan = plan_for(tmp_path)
    monkeypatch.setattr(bake, "plan_bake", lambda scene, stage: plan)
    monkeypatch.setattr(bake, "run_bake", lambda p, *, replace, timeout: p.out)
    monkeypatch.setattr(cli.tones_module, "surface_tones", lambda out: [
        Tone("shell/wall", "Wall", (0.9, 0.9, 0.9), 0.9, "factor"),
        Tone("shell/floor", "Floor", (0.2, 0.2, 0.2), 0.2, "factor")])

    def compare(*args, **kwargs):
        print("COMPARE light maps: stand-in")
        return [("top", Difference(0.5, 0.9, 0.01))]

    monkeypatch.setattr(cli.compare_module, "compare", compare)
    assert cli.main(["bake", str(tmp_path), "--stage", "s.json", "--compare"]) == 0
    out = capsys.readouterr().out.splitlines()
    first_compare = next(i for i, line in enumerate(out) if line.startswith("COMPARE "))
    assert max(i for i, line in enumerate(out) if line.startswith("TONE ")) < first_compare
    assert any(line.startswith("top ") for line in out[first_compare:])


def test_tones_print_after_the_kept_bake_line_and_before_the_comparison(
        tmp_path, monkeypatch, capsys):
    from model_kit import cli
    from model_kit.core.tones import Tone

    plan = plan_for(tmp_path)
    (tmp_path / "bake").mkdir()
    monkeypatch.setattr(bake, "plan_bake", lambda scene, stage: plan)
    monkeypatch.setattr(bake, "run_bake", lambda p, *, replace, timeout: 1 / 0)
    monkeypatch.setattr(cli.tones_module, "surface_tones", lambda out: [
        Tone("shell/wall", "Wall", (0.9, 0.9, 0.9), 0.9, "factor")])

    def compare(*args, **kwargs):
        print("COMPARE light maps: stand-in")
        return [("top", Difference(0.5, 0.9, 0.01))]

    monkeypatch.setattr(cli.compare_module, "compare", compare)
    assert cli.main(["bake", str(tmp_path), "--stage", "s.json", "--compare"]) == 0
    out = capsys.readouterr().out.splitlines()
    kept = [i for i, line in enumerate(out) if line.startswith("comparing the existing")]
    tone = [i for i, line in enumerate(out) if line.startswith("TONE ")]
    first_compare = [i for i, line in enumerate(out) if line.startswith("COMPARE ")]
    assert len(kept) == 1 and len(tone) == 1 and first_compare, out
    assert kept[0] < tone[0] < first_compare[0]


def test_a_tones_error_does_not_fail_the_bake(tmp_path, monkeypatch, capsys):
    from model_kit import cli
    from model_kit.core.errors import ManifestError

    plan = plan_for(tmp_path)
    ran = []
    monkeypatch.setattr(bake, "plan_bake", lambda scene, stage: plan)
    monkeypatch.setattr(bake, "run_bake", lambda p, *, replace, timeout: p.out)

    def broken(out):
        raise ManifestError("x")

    monkeypatch.setattr(cli.tones_module, "surface_tones", broken)
    monkeypatch.setattr(cli.compare_module, "compare", lambda *a, **k: (
        ran.append(1) or [("top", Difference(0.5, 0.9, 0.01))]))
    assert cli.main(["bake", str(tmp_path), "--stage", "s.json", "--compare"]) == 0
    assert "TONE: cannot read x" in capsys.readouterr().err
    assert ran == [1]


BULB = [0.3785, 0.2395, -0.0003]


def bar_copy(tmp_path):
    bar = tmp_path / "05-lamp"
    shutil.copytree(BAR05, bar, ignore=shutil.ignore_patterns("bake"))
    return bar


def with_a_lamp_light(monkeypatch):
    """Make `bake.load_scene` give the Lamp piece one point light at the bulb."""
    real = bake.load_scene

    def load_scene(*args, **kwargs):
        ctx = real(*args, **kwargs)
        pack = ctx.packs["lamp"]
        light = PieceLight(id="bulb", kind="point", point=tuple(BULB), part="Bulb", glow=(),
                           why="the bulb", radius=0.012)
        lamp = dataclasses.replace(pack.pieces["Lamp"], lights=(light,))
        packs = {**ctx.packs, "lamp": dataclasses.replace(pack, pieces={**pack.pieces,
                                                                          "Lamp": lamp})}
        return dataclasses.replace(ctx, packs=packs)

    monkeypatch.setattr(bake, "load_scene", load_scene)


def without_lamp_lights(monkeypatch, units_per_metre=None):
    """Make `bake.load_scene` give the Lamp piece no lights, and, when given, the style that
    `units_per_metre`."""
    real = bake.load_scene

    def load_scene(*args, **kwargs):
        ctx = real(*args, **kwargs)
        pack = ctx.packs["lamp"]
        lamp = dataclasses.replace(pack.pieces["Lamp"], lights=())
        packs = {**ctx.packs, "lamp": dataclasses.replace(pack, pieces={**pack.pieces,
                                                                          "Lamp": lamp})}
        changes = {"packs": packs}
        if units_per_metre is not None:
            changes["style"] = dataclasses.replace(ctx.style, units_per_metre=units_per_metre)
        return dataclasses.replace(ctx, **changes)

    monkeypatch.setattr(bake, "load_scene", load_scene)


def stage_v1(bar):
    """The bar's stage as version 1, its bulb light moved from `piece_lights` to `lights`."""
    data = json.loads((bar / "stage.json").read_text())
    data["stage"] = 1
    del data["piece_lights"]
    data["lights"]["bulb"] = {"kind": "point", "position": BULB, "radius": 0.012,
                              "layer": "bulb"}
    path = bar / "stage1.json"
    path.write_text(json.dumps(data))
    return path


V1_KEYS = {"id", "kind", "position", "direction", "size", "cone_deg", "blend", "radius_m",
           "sky_ground", "layer"}


@pytest.mark.parametrize("units", [None, 0.747])
def test_a_version_1_stage_plans_as_before(tmp_path, monkeypatch, units):
    bar = bar_copy(tmp_path)
    without_lamp_lights(monkeypatch, units)
    stage = stage_v1(bar)
    plan = bake.plan_bake(bar / "scene", stage)
    data = json.loads(stage.read_text())["lights"]
    assert [li["id"] for li in plan.lights] == ["window", "sky", "ground", "bulb"]
    for li in plan.lights:
        assert set(li) == V1_KEYS | {"glow", "scale", "live"}
        assert li["scale"] == 1.0 and li["glow"] == [] and li["live"] is True
        assert li["position"] == pytest.approx(data[li["id"]]["position"])
        assert li["kind"] == data[li["id"]]["kind"] and li["layer"] == data[li["id"]]["layer"]


def test_bar_05_bulb_is_on_the_shade_axis():
    plan = bake.plan_bake(BAR05 / "scene", BAR05 / "stage.json")  # the shipped bar
    assert [li["id"] for li in plan.lights] == ["window", "sky", "ground", "lamp.bulb"]
    bulb = plan.lights[3]
    pack = json.loads((BAR05 / "lamp.pack.json").read_text())
    declared = pack["pieces"]["Lamp"]["lights"][0]
    assert bulb["position"] == pytest.approx(declared["point"])  # the lamp stands at the origin, unturned
    assert bulb["position"][2] == pytest.approx(0.0, abs=1e-6)  # the lamp's arm lies in the z = 0 plane
    assert bulb["kind"] == "point" and bulb["radius_m"] == 0.012 and bulb["layer"] == "bulb"
    assert declared["part"] == "shade" and declared["glow"] == []


def test_plan_carries_a_piece_light(tmp_path, monkeypatch):
    """A version 2 stage with no `bulb` light still lights the bake from the lamp piece's own
    light, at the bulb, on the layer the stage names."""
    bar = bar_copy(tmp_path)
    with_a_lamp_light(monkeypatch)
    plan = bake.plan_bake(bar / "scene", bar / "stage.json")
    light = next(li for li in plan.lights if li["id"] == "lamp.bulb")
    assert light["kind"] == "point" and light["layer"] == "bulb"
    assert light["position"] == pytest.approx(BULB)


def test_plan_refuses_a_version_1_stage_over_a_piece_with_a_light(tmp_path, monkeypatch):
    """The same lamp under a version 1 stage would lose its light: the plan is refused."""
    bar = bar_copy(tmp_path)
    with_a_lamp_light(monkeypatch)
    with pytest.raises(ManifestError, match="version 2"):
        bake.plan_bake(bar / "scene", stage_v1(bar))


def test_compare_hands_on_the_resolved_lights(tmp_path, monkeypatch):
    """`compare` gives Blender and the page the same list the plan holds: the lights
    `resolve_lights` gives for the scene and stage. Blender and the browser are replaced."""
    import contextlib

    from model_kit import compare as compare_module

    bar = bar_copy(tmp_path)
    with_a_lamp_light(monkeypatch)
    monkeypatch.setattr(compare_module, "load_scene", bake.load_scene)
    scene = bar / "scene"
    (scene / "bake").mkdir()
    plan = bake.plan_bake(scene, bar / "stage.json")
    (scene / "bake" / "bake.json").write_text(json.dumps(
        {**RECORD, "layout": "desk", "mode": plan.mode, "lights": plan.lights,
         "live": plan.live, "full_layers": plan.full_layers,
         "layers": {name: {"picture": f"{name}.exr"} for name in plan.layers}}))
    seen = {}

    def run_blender(script, args, *, timeout, blend=None, cpu_timeout=None,
                    on_line=None):
        seen["lights"] = json.loads(args[0])["lights"]
        return runner.RunResult(False, 1, "stop here")

    monkeypatch.setattr(compare_module.runner, "run_blender", run_blender)
    page = SimpleNamespace(evaluate=lambda js: "a renderer")
    monkeypatch.setattr(compare_module, "browser_page", lambda *, gpu: contextlib.nullcontext(page))
    with pytest.raises(ManifestError, match="Blender render failed"):
        compare_module.compare(scene, bar / "stage.json", tmp_path / "out")
    assert [li["id"] for li in seen["lights"]] == ["window", "sky", "ground", "lamp.bulb"]


BAR07 = Path(__file__).resolve().parents[1] / "bars" / "07-room"


def test_bar_07_lamp_shines_through_its_bulb_and_shade():
    plan = bake.plan_bake(BAR07 / "scene", BAR07 / "stage.json")
    lights = {li["id"]: li for li in plan.lights}
    assert list(lights) == ["sky", "window", "lamp.bulb"]
    assert lights["lamp.bulb"]["glow"] == ["lamp/bulb", "lamp/shade"]
    assert lights["lamp.bulb"]["scale"] == pytest.approx(0.747 ** 2)
    assert lights["window"]["scale"] == pytest.approx(0.747 ** 2)
    assert lights["sky"]["scale"] == 1.0
    assert plan.live == ("figure",)


def test_plan_carries_the_reflection_block(tmp_path):
    """Both keys are in the spec: empty without a block; with one, `samples` is the point's own
    or else the stage's."""
    bar = bar_copy(tmp_path)
    spec = bake.plan_bake(bar / "scene", bar / "stage.json").spec()
    assert spec["reflections"] == [] and spec["placement_reflection"] == {}
    data = json.loads((bar / "stage.json").read_text())
    placement = next(iter(load_scene(bar / "scene", bake=False).layouts[data["layout"]].placements))
    why = "the middle of the room"
    data |= {"mode": "full", "samples": 48,
             "reflections": {"mid": {"position": [0.1, 0.2, 0.3], "why": why, "size": 256},
                             "own": {"position": [1, 2, 3], "why": why, "samples": 8}},
             "placement_reflection": {placement: "mid"}}
    (bar / "stage.json").write_text(json.dumps(data))
    spec = bake.plan_bake(bar / "scene", bar / "stage.json").spec()
    assert spec["reflections"] == [
        {"id": "mid", "position": [0.1, 0.2, 0.3], "size": 256, "samples": 48},
        {"id": "own", "position": [1.0, 2.0, 3.0], "size": 512, "samples": 8}]
    assert spec["placement_reflection"] == {placement: "mid"}
