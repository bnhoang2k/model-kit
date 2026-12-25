"""The bake driver's refusal and pass-through, with no Blender: the Blender run is replaced."""

import dataclasses
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from model_kit import bake
from model_kit.blender import runner
from model_kit.compare import Difference
from model_kit.core.errors import ManifestError
from model_kit.core.manifest import PieceLight
from model_kit.core.scene import load_scene

BAR05 = Path(__file__).resolve().parents[1] / "bars" / "05-lamp"


def marked(*lines: str) -> str:
    """A log's text for lines the Blender script gave to `runner.report`."""
    return "".join(f"{runner.REPORT_MARK}{line}\n" for line in lines)


# the least `bake.json` the kit reads: what the driver's own readers need of the real one
RECORD = {"bake": 1, "layout": "room", "size": 8, "units": "irradiance/pi", "layers": {}}


def plan_for(scene: Path) -> bake.BakePlan:
    return bake.BakePlan(
        scene=scene, layout="room", mode="full", placements=(), live=(), cameras=(), lights=(),
        layers=("lamp",), texels_per_m=16, samples=16, seed=1, out=scene / bake.BAKE_DIR)


@pytest.fixture
def fake_blender(monkeypatch):
    """Replace the Blender run. It records what the folder held when Blender would have
    started, and writes a bake.json and one picture line, as the real script does."""
    seen = {}

    def run_blender(script, args, *, timeout, blend=None, cpu_timeout=None):
        out = Path(json.loads(args[0])["out"])
        seen["folder_existed"] = out.exists()
        seen["old_kept_while_running"] = (out.parent / bake.BAKE_DIR).exists()
        out.mkdir(parents=True)
        (out / "bake.json").write_text(json.dumps(RECORD))
        return runner.RunResult(True, 0, 
                                "noise\n" + marked("PICTURE lamp.exr 1234 bytes (8 px square)"))

    monkeypatch.setattr(bake.runner, "run_blender", run_blender)
    return seen


def test_existing_bake_refused(tmp_path, fake_blender):
    """A scene with a `bake/` folder is refused, naming the folder, before Blender starts; the
    folder and what it holds are left alone. With `replace=True` Blender writes into an empty
    `bake.partial/`, and the old bake is still there while it runs; the new bake then takes its
    place."""
    plan = plan_for(tmp_path)
    (tmp_path / "bake").mkdir()
    (tmp_path / "bake" / "old.exr").write_bytes(b"old")
    with pytest.raises(ManifestError, match=str(tmp_path / "bake")):
        bake.run_bake(plan, replace=False, timeout=1)
    assert "folder_existed" not in fake_blender
    assert (tmp_path / "bake" / "old.exr").read_bytes() == b"old"
    bake.run_bake(plan, replace=True, timeout=1)
    assert fake_blender["folder_existed"] is False
    assert fake_blender["old_kept_while_running"] is True
    assert not (tmp_path / "bake" / "old.exr").exists()
    assert (tmp_path / "bake" / "bake.json").is_file()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["bake"]  # no partial or old left


def stopped_blender(monkeypatch, *, write_manifest: bool = False):
    """A Blender run that stops part way: it writes one picture into its folder (and, with
    `write_manifest`, a bake.json) and is not ok, as a killed or crashed run is."""
    def run_blender(script, args, *, timeout, blend=None, cpu_timeout=None):
        out = Path(json.loads(args[0])["out"])
        out.mkdir(parents=True)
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


def test_a_stale_partial_folder_is_cleared_before_blender(tmp_path, fake_blender):
    """A run stopped by Ctrl-C or a restart left `bake.partial/` with a picture and no
    bake.json: the next run clears it, and Blender starts on an empty folder."""
    (tmp_path / "bake.partial").mkdir()
    (tmp_path / "bake.partial" / "window.exr").write_bytes(b"half")
    bake.run_bake(plan_for(tmp_path), replace=False, timeout=1)
    assert fake_blender["folder_existed"] is False
    assert sorted(p.name for p in (tmp_path / "bake").iterdir()) == ["bake.json"]


def test_a_run_stopped_mid_swap_puts_the_old_bake_back(tmp_path, fake_blender):
    """Stopped after the old bake stepped aside and before the new one took its place: the old
    bake goes back first, so without --replace it is refused as any kept bake is."""
    (tmp_path / "bake.old").mkdir()
    (tmp_path / "bake.old" / "bake.json").write_text('{"old": true}')
    with pytest.raises(ManifestError, match="already exists"):
        bake.run_bake(plan_for(tmp_path), replace=False, timeout=1)
    assert (tmp_path / "bake" / "bake.json").read_text() == '{"old": true}'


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

    def run_blender(script, args, *, timeout, blend=None, cpu_timeout=None):
        out = Path(json.loads(args[0])["out"])
        out.mkdir(parents=True)
        (out / "bake.json").write_text(json.dumps(RECORD))
        return runner.RunResult(True, 0, "noise\nUNWRAP atlas 8 px square\n" + marked(*lines))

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
    from core.test_exr import encode

    from model_kit.core.exr import read_exr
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
    data["lights"]["bulb"] = {"kind": "point", "position": BULB, "radius_m": 0.012,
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
    (scene / "bake" / "bake.json").write_text(json.dumps(
        {**RECORD, "layout": "desk", "layers": {"bulb": {"picture": "bulb.exr"}}}))
    seen = {}

    def run_blender(script, args, *, timeout, blend=None, cpu_timeout=None):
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
