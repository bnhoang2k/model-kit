"""The gate never says `passed` for a scene it could not measure in full.

One honest scene of each kind is taken from the shipped bars: a baked assembly in a layout, a rigged
body with a clip, and a grown tree. Each passes its check. Then one fault at a time is planted in
the files of a copy: a part left out, a value that is no number, or nothing left to measure. The
gate must refuse the scene, fail it or call it `partial`, with a line that names the fault. The
checks named here are quick ones that do not look at the fault themselves, so it is the gate that has
to see it.

The look-alikes at the end are as honest as the scenes they come from, and must go on passing.
"""

import ast
import json
import math
import shutil
import struct
from pathlib import Path

import numpy as np
import pytest

from model_kit.core import gate, strict_json
from model_kit.core.bake_record import _LIGHT_NEEDS, read_record
from model_kit.core.checks.pieces import unrigged
from model_kit.core.errors import ManifestError
from model_kit.core.exr import read_exr
from model_kit.core.glb import read_glb_json
from model_kit.core.manifest.stage import LIGHT_KINDS
from model_kit.core.scene import load_scene, save_scene

from .scenes import make_ctx, whole
from .test_exr import encode

ROOT = Path(__file__).resolve().parents[2]
CORE = ROOT / "src/model_kit/core"
LAMP, BODY, TREE = "05-lamp", "03-chibi", "02-redbud"
CHECKS = {LAMP: "done,bake-files", BODY: "done", TREE: "taper"}
PIECES = {LAMP: ("lamp/Lamp", "lamp/Desk", "lamp/Strip"), BODY: ("chibi/chibi",),
          TREE: ("redbud/Redbud", "redbud/Redbud_Lite", "redbud/Redbud_Cards")}
SAMPLES = "samples/idle.npz"
RIG = "rigs/chibi/chibi.json"
REST = "rigs/chibi/chibi.rest.npz"
RECORD = "bake/bake.json"
NOT_NUMBERS = (math.nan, math.inf, -math.inf)


# --- the scenes and the ways to change a file --------------------------------------------------


@pytest.fixture(scope="module")
def honest(tmp_path_factory):
    """The three scenes, the body's clip cut to three samples so that a copy is cheap to write."""
    root = tmp_path_factory.mktemp("honest")
    for bar in CHECKS:
        shutil.copytree(ROOT / "bars" / bar / "scene", root / bar)
    path = root / BODY / SAMPLES
    n = len(arrays(path)["times"])
    kept = [0, n // 2, n - 1]
    change_arrays(path, lambda held: held.update(
        {k: v[kept] for k, v in held.items() if k[:2] not in ("f:", "l:")}))
    return root


@pytest.fixture
def scene_of(honest, tmp_path):
    """A fresh copy of one of the scenes."""
    def copy(bar):
        return Path(shutil.copytree(honest / bar, tmp_path / bar))
    return copy


def arrays(path):
    with np.load(path) as held:
        return {k: held[k] for k in held.files}


def change_arrays(path, change):
    held = arrays(path)
    change(held)
    np.savez(path, **held)


def change_json(path, change):
    held = json.loads(path.read_text())
    change(held)
    path.write_text(json.dumps(held))


def spoil(array, value=math.nan):
    """`array` with one number, in its middle, replaced."""
    out = np.array(array, dtype=float)
    out.flat[out.size // 2] = value
    return out


def numbers(value, at=()):
    """The place of each number in a JSON value."""
    if isinstance(value, dict):
        for key, inner in value.items():
            yield from numbers(inner, (*at, key))
    elif isinstance(value, list):
        for i, inner in enumerate(value):
            yield from numbers(inner, (*at, i))
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        yield at


def put(value, at, new):
    for key in at[:-1]:
        value = value[key]
    value[at[-1]] = new


def run(scene, checks, capsys):
    """The gate's status line and what it said on the way."""
    capsys.readouterr()
    code = gate.main([str(scene), "--checks", checks])
    out, err = capsys.readouterr()
    status = out.strip() or f"exit {code}"
    assert (code == 0) == (status == "passed")
    return status, err


def not_passed(scene, checks, capsys, *names):
    status, said = run(scene, checks, capsys)
    assert status != "passed", f"{scene.name} passed with a fault in it"
    for name in names:
        assert name in said, f"{status}, and no line names {name!r}:\n{said}"
    return status


def refused(scene, *names):
    """The scene does not load, which is where the gate stops (`test_gate_says_...` below shows
    the way from here to its last line)."""
    with pytest.raises(ManifestError) as stop:
        load_scene(scene)
    for name in names:
        assert name in str(stop.value)


@pytest.mark.parametrize("bar", CHECKS)
def test_each_honest_scene_passes(scene_of, capsys, bar):
    status, said = run(scene_of(bar), CHECKS[bar], capsys)
    assert status == "passed", said


def test_gate_says_cannot_start_for_a_scene_that_does_not_load(scene_of, capsys):
    scene = scene_of(LAMP)
    change_arrays(scene / "pieces/lamp/Lamp.npz", lambda held: held.pop("cable"))
    assert not_passed(scene, "done", capsys, "cannot start", "cable") == "exit 2"


# --- a missing part ----------------------------------------------------------------------------


@pytest.mark.parametrize("bar, piece", [(b, p) for b, ps in PIECES.items() for p in ps])
def test_a_part_that_is_missing_empty_or_not_a_number_is_refused(scene_of, bar, piece):
    scene = scene_of(bar)
    path = scene / "pieces" / f"{piece}.npz"
    whole, before = arrays(path), path.read_bytes()
    for part, tris in whole.items():
        for fault in (None, tris[:0], *(spoil(tris, v) for v in NOT_NUMBERS)):
            np.savez(path, **{k: v if k != part else fault for k, v in whole.items()
                              if k != part or fault is not None})
            refused(scene, path.name, part)
    path.write_bytes(before)
    load_scene(scene)


@pytest.mark.parametrize("bar, piece", [(b, p) for b, ps in PIECES.items() for p in ps])
def test_a_piece_whose_file_is_gone_does_not_pass(scene_of, capsys, bar, piece):
    scene = scene_of(bar)
    (scene / "pieces" / f"{piece}.npz").unlink()
    not_passed(scene, CHECKS[bar], capsys, piece.split("/")[1])
    everything = "bearing,floaters,coverage"  # and with checks that do read the geometry
    not_passed(scene, everything, capsys, piece.split("/")[1])


def test_a_skeleton_that_is_gone_does_not_pass(scene_of, capsys):
    scene = scene_of(TREE)
    (scene / "pieces/redbud/Redbud.skeleton.npz").unlink()
    not_passed(scene, CHECKS[TREE], capsys, "Redbud")


def test_a_rig_file_that_is_gone_does_not_pass(scene_of, capsys):
    scene = scene_of(BODY)
    shutil.rmtree(scene / "rigs")
    shutil.rmtree(scene / "samples")
    (scene / "clips.json").write_text('{"clips": {}}')
    assert len(unrigged(load_scene(scene), "any")) == 1
    for check in ("bend-quality", "stress-poses"):
        assert not_passed(scene, check, capsys, "chibi:chibi") == "partial"
        # beside a check that does have something to judge
        assert not_passed(scene, f"done,{check}", capsys, "chibi:chibi") == "partial"


# --- what a clip samples -----------------------------------------------------------------------


def test_a_track_that_is_missing_empty_or_not_a_number_is_refused(scene_of):
    scene = scene_of(BODY)
    path = scene / SAMPLES
    whole = arrays(path)
    kinds = {k[:2] for k in whole if ":" in k}
    assert {"b:", "g:", "v:"} <= kinds
    for kind in sorted(kinds - {"f:", "l:"}):  # those two hold whole numbers
        keys = [k for k in whole if k.startswith(kind)]
        for key in {keys[0], keys[-1]}:
            faults = {"gone": None, "nan": spoil(whole[key]), "inf": spoil(whole[key], math.inf)}
            if kind == "g:":
                faults["empty"] = whole[key][:, :0]
            for fault in faults.values():
                np.savez(path, **{k: v if k != key else fault for k, v in whole.items()
                                  if k != key or fault is not None})
                refused(scene, path.name, key[2:])
    np.savez(path, **{**whole, "times": spoil(whole["times"])})
    refused(scene, path.name, "times")


def test_a_carried_prop_with_no_track_is_refused(tmp_path):
    scene = tmp_path / "scene"
    save_scene(whole(make_ctx(tool=True)), scene)
    load_scene(scene)
    change_arrays(scene / "samples/reach.npz", lambda held: held.pop("p:stick"))
    refused(scene, "reach.npz", "p:stick")


@pytest.mark.parametrize("keys", ["f", "vflwj"])
def test_a_body_part_with_no_surface_is_refused(scene_of, keys):
    """In the samples, in the rest shells, or in both."""
    scene = scene_of(BODY)
    paths = (scene / SAMPLES, scene / REST)
    before = [p.read_bytes() for p in paths]
    parts = [k[2:] for k in arrays(scene / REST) if k.startswith("f:")]

    def bare(held, part):
        for key in keys:
            if (name := f"{key}:{part}") in held:
                sampled = key == "v"  # (samples, vertices, 3)
                held[name] = held[name][:, :0] if sampled else held[name][:0]

    for part in (parts[0], parts[-1]):
        for hit in (paths[:1], paths[1:], paths):
            for path in hit:
                change_arrays(path, lambda held, part=part: bare(held, part))
            refused(scene, part)
            for path, data in zip(paths, before, strict=True):
                path.write_bytes(data)


def test_a_clip_with_no_samples_does_not_pass(scene_of, capsys):
    scene = scene_of(BODY)
    (scene / SAMPLES).unlink()
    for check in ("clip-hygiene", "coverage"):
        not_passed(scene, check, capsys, "idle")


# --- the rig -----------------------------------------------------------------------------------


@pytest.mark.parametrize("value", [math.nan, math.inf, None, "0", True])
def test_a_rig_number_that_is_no_number_is_refused(scene_of, value):
    scene = scene_of(BODY)
    path = scene / RIG
    text = path.read_text()
    held = json.loads(text)
    for key in ("rest", "world", "effector_mid"):
        places = [(key, *at) for at in numbers(held[key])]
        assert places
        for at in (places[0], places[-1]):
            change_json(path, lambda raw, at=at: put(raw, at, value))
            refused(scene, path.name, key)
            path.write_text(text)


def test_a_rest_shell_that_is_no_number_is_refused(scene_of):
    scene = scene_of(BODY)
    path = scene / REST
    whole = arrays(path)
    for key in (k for k in whole if k.startswith("v:")):
        np.savez(path, **{**whole, key: spoil(whole[key])})
        refused(scene, path.name, key[2:])


# --- the JSON files ----------------------------------------------------------------------------


@pytest.mark.parametrize("bar", CHECKS)
def test_a_json_number_that_is_no_number_is_refused_in_every_file(scene_of, bar):
    """`NaN` and `Infinity` are not JSON, and Python's own reader takes both."""
    scene = scene_of(bar)
    tried = set()
    for path in sorted(scene.rglob("*.json")):
        text = path.read_text()
        places = list(numbers(json.loads(text)))
        if not places:
            continue
        for at in {places[0], places[len(places) // 2], places[-1]}:
            for value in (math.nan, math.inf):
                change_json(path, lambda raw, at=at, value=value: put(raw, at, value))
                refused(scene, path.name)
                path.write_text(text)
        tried.add(path.relative_to(scene).parts[0])
    assert {"packs", "nodes", "style.json"} <= tried


@pytest.mark.parametrize("value", [None, "1", True])
def test_a_material_number_that_is_no_number_is_refused(tmp_path, value):
    """Each kind of field once, whatever part of the scene it stands on."""
    scene = Path(shutil.copytree(ROOT / "bars/08-swatches/scene", tmp_path / "scene"))
    (path,) = (scene / "materials").glob("*.json")
    text = path.read_text()
    held = json.loads(text)
    fields = {}
    for at in numbers(held):
        fields.setdefault(tuple(k for k in at[2:] if isinstance(k, str)), at)
    assert {("values", "roughness"), ("pictures", "stats", "mean_linear")} <= set(fields)
    for at in fields.values():
        change_json(path, lambda raw, at=at: put(raw, at, value))
        with pytest.raises(ManifestError, match=path.name):
            load_scene(scene)
        path.write_text(text)


def test_a_json_number_too_large_for_a_float_is_refused_with_its_place():
    assert strict_json.loads('{"a": [1, 2.5, null]}') == {"a": [1, 2.5, None]}
    for word in ("NaN", "Infinity", "-Infinity", "1e999", "-1e999"):
        with pytest.raises(ValueError, match=r"^a\.b\[1\]: \S+ is not a finite number$"):
            strict_json.loads(f'{{"a": {{"b": [1, {word}]}}}}')


def test_every_reader_in_core_takes_only_real_numbers():
    """A new reader of a scene's files that calls `json` itself would let NaN in again."""
    # the writer reads back its own text, written with NaN refused
    allowed = {"strict_json.py": 1, "writer.py": 1}
    found = {}
    for path in sorted(CORE.rglob("*.py")):
        tree = ast.parse(path.read_text())
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Attribute)
                 and n.attr in ("load", "loads", "JSONDecoder")
                 and isinstance(n.value, ast.Name) and n.value.id == "json"]
        named = [n for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module == "json"]
        if calls or named:
            found[path.name] = len(calls) + len(named)
    assert found == allowed


# --- the bake ----------------------------------------------------------------------------------


def lights_of(record):
    """The place of each number a check reads from the record's lights."""
    for i, light in enumerate(record["lights"]):
        for key in ("position", "direction", "size", "scale"):
            if light.get(key) is not None:
                yield ("lights", i, key) + ((0,) if isinstance(light[key], list) else ())
    for name, layer in record["layers"].items():
        for lid in layer["baked_lights"]:
            yield ("layers", name, "baked_lights", lid, "strength")
            yield ("layers", name, "baked_lights", lid, "color", 0)


@pytest.mark.parametrize("value", [math.nan, math.inf, None, "1", True])
def test_a_bake_light_that_is_no_number_is_refused(scene_of, value):
    path = scene_of(LAMP) / RECORD
    text = path.read_text()
    record = read_record(path)
    places = list(lights_of(record))
    assert {at[0] for at in places} == {"lights", "layers"}
    for at in places:
        if value is None and at[0] == "lights" and len(at) == 3:
            continue  # a field the kind can do without: null is how the bake writes it
        change_json(path, lambda raw, at=at: put(raw, at, value))
        with pytest.raises(ManifestError, match="lights"):
            read_record(path)
        path.write_text(text)


def test_a_light_without_a_field_its_kind_needs_is_refused(scene_of):
    path = scene_of(LAMP) / RECORD
    text = path.read_text()
    assert set(_LIGHT_NEEDS) == set(LIGHT_KINDS)
    for i, light in enumerate(json.loads(text)["lights"]):
        for key in _LIGHT_NEEDS[light["kind"]]:
            for change in (lambda raw, i=i, key=key: put(raw, ("lights", i, key), None),
                           lambda raw, i=i, key=key: raw["lights"][i].pop(key)):
                change_json(path, change)
                with pytest.raises(ManifestError, match=f"{key} of a {light['kind']} light"):
                    read_record(path)
                path.write_text(text)


def test_a_bake_whose_glb_holds_no_number_is_refused(scene_of):
    """One corner and one light map place of the baked model."""
    scene = scene_of(LAMP)
    path = scene / "bake/desk.glb"
    js, data = read_glb_json(path), path.read_bytes()
    blob = 20 + struct.unpack_from("<I", data, 12)[0] + 8  # past both chunk heads
    primitive = js["meshes"][0]["primitives"][0]["attributes"]
    for name in ("POSITION", "TEXCOORD_0"):
        accessor = js["accessors"][primitive[name]]
        view = js["bufferViews"][accessor["bufferView"]]
        at = blob + view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        spoiled = bytearray(data)
        struct.pack_into("<f", spoiled, at, math.nan)
        path.write_bytes(spoiled)
        refused(scene, path.name, "not a finite number")


def test_a_bake_record_that_lost_a_part_or_every_layer_is_refused(scene_of):
    """The checks go through the parts and the layers the record names."""
    scene = scene_of(LAMP)
    path = scene / RECORD
    text = path.read_text()
    held = json.loads(text)
    faults = [({"uv_channel": {k: v for k, v in held["uv_channel"].items() if k != part}}, part)
              for part in held["uv_channel"]]
    faults += [({"unseen": held["unseen"][1:]}, held["unseen"][0]),
               ({"uv_channel": {}}, "uv_channel"),
               ({"uv_channel": {}, "unseen": [*held["unseen"], *held["uv_channel"]]}, "uv_channel"),
               ({"layers": {}, "lights": []}, "no layer")]
    for change, name in faults:
        path.write_text(json.dumps({**held, **change}))
        refused(scene, path.name, name)
    path.write_text(text)
    load_scene(scene)


@pytest.mark.parametrize("fault", [None, math.nan, math.inf])
def test_a_light_picture_that_is_gone_or_holds_no_number_does_not_pass(scene_of, capsys, fault):
    """Each check that looks at the pictures, alone and with the others."""
    scene = scene_of(LAMP)
    path = scene / "bake/window.exr"
    if fault is None:
        path.unlink()
    else:
        pixels = np.array(read_exr(path), dtype=np.float16)
        pixels[: len(pixels) // 2] = fault
        path.write_bytes(encode(pixels))
    for checks in ("seam-jump", "bake-files", "seam-jump,bake-files,lightmap-density"):
        not_passed(scene, checks, capsys, "window")


@pytest.mark.parametrize("name", ["bake.json", "desk.glb", "window.exr"])
def test_a_bake_that_lacks_a_file_does_not_pass(scene_of, capsys, name):
    scene = scene_of(LAMP)
    (scene / "bake" / name).unlink()
    not_passed(scene, CHECKS[LAMP], capsys, name)


# --- nothing measured --------------------------------------------------------------------------


@pytest.mark.parametrize("check", gate.CHECKS)
def test_no_check_passes_alone_on_a_scene_with_nothing_for_it(tmp_path, capsys, check):
    """A scene that holds no piece, no clip and no layout."""
    scene = tmp_path / "scene"
    (scene / "packs").mkdir(parents=True)
    shutil.copy(ROOT / "bars" / LAMP / "scene/style.json", scene)
    (scene / "clips.json").write_text('{"clips": {}}')
    not_passed(scene, check, capsys)


@pytest.mark.parametrize("bar, check", [
    (LAMP, "leaf-angle"), (LAMP, "clip-hygiene"), (LAMP, "bend-quality"), (LAMP, "reach"),
    (TREE, "done"), (TREE, "bake-files"), (BODY, "taper"), (BODY, "lightmap-density")])
def test_a_check_with_nothing_to_judge_does_not_pass_alone(scene_of, capsys, bar, check):
    assert not_passed(scene_of(bar), check, capsys, "nothing was measured") == "partial"


def test_a_scoped_run_names_only_a_missing_piece_it_was_asked_for(scene_of, capsys):
    scene = scene_of(LAMP)
    (scene / "pieces/lamp/Strip.npz").unlink()
    for asked, named in (("lamp:Desk", False), ("lamp:Strip", True)):
        gate.main([str(scene), "--checks", "done", "--pieces", asked])
        out, err = capsys.readouterr()
        assert out == "partial\n"  # as every scoped run
        assert ("no geometry in the scene): lamp:Strip" in err) == named


def test_a_run_that_a_blind_check_stops_still_names_the_missing_piece(
        scene_of, capsys, monkeypatch):
    scene = scene_of(LAMP)
    (scene / "pieces/lamp/Strip.npz").unlink()
    monkeypatch.setattr(gate.Done, "run", lambda self, ctx, **_: [])
    assert not_passed(scene, "done", capsys, "BlindCheck",
                      "no geometry in the scene): lamp:Strip") == "exit 2"


# --- honest look-alikes ------------------------------------------------------------------------


def test_a_check_with_nothing_to_judge_beside_one_that_judges_passes(scene_of, capsys):
    status, said = run(scene_of(LAMP), "done,leaf-angle,clip-hygiene,bend-quality", capsys)
    assert status == "passed", said


def test_a_scene_lit_live_with_no_bake_passes(scene_of, capsys):
    scene = scene_of(LAMP)
    shutil.rmtree(scene / "bake")
    status, said = run(scene, CHECKS[LAMP], capsys)
    assert status == "passed", said


def test_a_bake_with_a_live_placement_passes(tmp_path, capsys):
    """The baked model holds the piece that moves, and the record names it under `live` alone."""
    scene = Path(shutil.copytree(ROOT / "bars/07-room/scene", tmp_path / "scene"))
    assert json.loads((scene / RECORD).read_text())["live"]
    status, said = run(scene, CHECKS[LAMP], capsys)
    assert status == "passed", said


def test_a_part_the_pack_does_not_list_still_loads(scene_of):
    """The part checks measure it, and say that it has no record."""
    scene = scene_of(LAMP)
    change_arrays(scene / "pieces/lamp/Strip.npz",
                  lambda held: held.update(extra=held["body"] + 1.0))
    assert "extra" in load_scene(scene).pieces["lamp:Strip"].parts


def test_the_nulls_the_format_allows_still_load(scene_of):
    """A light's `cone_deg` and `radius_m` are null where its kind has no use for them, and so is
    a style's outline width."""
    scene = scene_of(LAMP)
    record = json.loads((scene / RECORD).read_text())
    assert any(light["cone_deg"] is None for light in record["lights"])
    load_scene(scene)
