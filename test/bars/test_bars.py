"""The shipped bars, checked as a user would meet them: each bar folder that has a bar.json.

A bar folder with no bar.json yet is not one of these tests' cases (it is not a bar until it has
one), so it never shows up as a skip. Tests that need a scene run only for bars that ship one.
"""

import dataclasses
import json
import shutil
from pathlib import Path

import pytest

from model_kit.bars import Bar, load_bar
from model_kit.core import gate
from model_kit.core.glb import GlbFile, read_glb_json
from model_kit.core.glb_shape import not_compared, shape_changes
from model_kit.core.grow.buds import grow_buds
from model_kit.core.grow.rules import KIT_RULES, load_rules
from model_kit.core.grow.skeleton import load_skeleton, same_skeleton
from model_kit.core.scene import SKELETON_SUFFIX, SceneCtx, load_scene, piece_key
from model_kit.core.scope import parse_pieces

pytestmark = pytest.mark.spread_by("folder")

BARS = Path(__file__).resolve().parents[2] / "bars"


def _folders(keep=lambda folder, bar: True) -> list[Path]:
    """Bar folders with a bar.json that pass `keep`. A bar that does not load is kept: its own
    test_bar_json_loads must fail loud."""
    out = []
    for folder in sorted(BARS.glob("*/bar.json")):
        try:
            bar = load_bar(folder.parent)
        except Exception:  # noqa: BLE001 - the loading test reports it
            out.append(folder.parent)
            continue
        if keep(folder.parent, bar):
            out.append(folder.parent)
    return out


def _params(folders: list[Path]):
    return pytest.mark.parametrize("folder", folders, ids=[f.name for f in folders])


def _has_scene(folder: Path, bar: Bar) -> bool:
    return (folder / bar.files.scene).is_dir()


def _branching(folder: Path, bar: Bar) -> bool:
    return bar.cls == "branching" and _has_scene(folder, bar)


# Scripts of a bar that run around its build and make no part of it, so its scene holds no copy.
NOT_COPIED = {"export_scene.py", "rebuild.py"}


def scene_problems(folder: Path, bar: Bar) -> list[str]:
    """What a bar's scene lacks or holds in another version than the bar: the scripts and data files
    it was built from (`no-fallback` lints them), its style, and the bake a `stage.json` asks for.
    The gate cannot say these: a scene may have no sources, and may be lit live."""
    scene = folder / bar.files.scene
    name = scene.relative_to(folder).as_posix()
    out = []
    sources = sorted(p for p in (scene / "sources").glob("*")
                     if p.is_file() and not p.name.startswith("."))  # .DS_Store
    wanted = {p.name for p in folder.glob("*.py")} - NOT_COPIED
    wanted |= {p.name for p in folder.glob("materials.json")}
    out += [f"{name}/sources/{lost}: missing"
            for lost in sorted(wanted - {p.name for p in sources})]
    for path, own in [*((p, folder / p.name) for p in sources),
                      (scene / "style.json", folder / bar.files.style)]:
        if not own.is_file() or path.read_bytes() != own.read_bytes():
            out.append(f"{path.relative_to(folder).as_posix()} is not the bar's {own.name}")
    if (folder / "stage.json").is_file() and not (scene / "bake" / "bake.json").is_file():
        out.append(f"{name}/bake/bake.json: missing, and the bar has a stage.json")
    return out


def test_there_are_bars():
    assert _folders(), f"no bar folder with a bar.json under {BARS}"


@_params(_folders())
def test_bar_json_loads(folder):
    bar = load_bar(folder)
    assert bar.slug == folder.name
    assert (folder / "README.md").is_file()


# A bar whose gate does not pass yet keeps its exact output here, with why and an issue, until
# the bar is fixed. The pin is not a pass: the bar still reads failed or partial, and any change
# to its output fails the test, so a fix (or a new fault) cannot go unseen.
KNOWN = Path(__file__).resolve().parent / "known"


def _pinned(folder: Path) -> tuple[Path, list[str], list[str]] | None:
    """The pin of a bar: its file, its `# ` note lines and its pinned output lines; None when the
    bar has no pin."""
    pinned = KNOWN / f"{folder.name}.txt"
    if not pinned.exists():
        return None
    text = pinned.read_text().splitlines()
    return (pinned, [line for line in text if line.startswith("# ")],
            [line for line in text if not line.startswith("# ")])


@_params(_folders(lambda folder, bar: _pinned(folder)))
def test_the_readme_of_a_pinned_bar_says_it_does_not_pass(folder):
    # The guide sends an agent to this README to learn which findings the bar keeps.
    text = (folder / "README.md").read_text()
    assert "gate passes" not in text.lower()
    assert _pinned(folder)[2][-1] in text  # the verdict, such as `partial` or `failed: 1`


@_params(_folders(_has_scene))
def test_gate_verdict(folder, capsys):
    code = gate.main(load_bar(folder).gate_args())  # with --allow when the bar has an allowlist
    out = capsys.readouterr()
    pin = _pinned(folder)
    if pin is not None:
        pinned, notes, expected = pin
        assert any(line.startswith("# Why: ") for line in notes), pinned
        assert any(line.startswith("# Issue: https://") for line in notes), pinned
        shown = [line for line in (out.err + out.out).splitlines()
                 if not line.startswith("time: ")]  # the seconds differ on every run
        assert code == 1 and shown == expected, out.err + out.out
        return
    assert code == 0
    lines = out.out.strip().splitlines()
    assert lines and lines[-1] == "passed", out.err


def _findings(err: str) -> list[str]:
    """The failure lines of a gate run: stderr without coverage, time and allowed lines."""
    return [line for line in err.splitlines()
            if line and not line.startswith(("coverage: ", "time: ", "allowed: "))]


def _all_pieces(folder: Path) -> tuple[SceneCtx, str]:
    """The bar's scene, and the `--pieces` that names every piece in it."""
    ctx = load_scene(folder / load_bar(folder).files.scene)
    return ctx, ",".join(piece_key(name, piece) for name, pack in ctx.packs.items()
                         for piece in pack.pieces)


@_params(_folders(_has_scene))
def test_a_scene_scoped_to_every_piece_is_the_whole_scene(folder):
    """The checks are given the same records and meshes, so they find what the full run finds.
    `test_metagate.py` holds that the gate then keeps every finding, and the bars of `SCOPED` run
    the whole of it."""
    ctx, pieces = _all_pieces(folder)
    scoped = parse_pieces(pieces, ctx).scene(ctx)

    def same(a, b) -> bool:
        return a is b or (isinstance(a, dict) and isinstance(b, dict) and list(a) == list(b)
                          and all(same(a[key], b[key]) for key in a))

    def differ(a, b) -> set[str]:
        return {f.name for f in dataclasses.fields(a)
                if not same(getattr(a, f.name), getattr(b, f.name))}

    assert differ(ctx, scoped) <= {"packs"} and list(ctx.packs) == list(scoped.packs)
    assert all(not differ(pack, scoped.packs[name]) for name, pack in ctx.packs.items())


# The bars whose whole gate runs a second time, scoped: one with pinned findings, a tree, one with a
# bake, and a room of many pieces.
SCOPED = ("03-chibi", "04-sweetgum", "05-lamp", "07-room")


@_params([BARS / name for name in SCOPED])
def test_scoped_to_every_piece_the_findings_are_the_full_runs(folder, capsys):
    """The findings the bar's pin (or, with no pin, none) holds, which `test_gate_verdict` pins
    for the full run."""
    pin = _pinned(folder)
    expected = [] if pin is None else _findings("\n".join(pin[2]))
    if expected and (expected[-1] == "partial" or expected[-1].startswith("failed:")):
        expected = expected[:-1]
    code = gate.main([*load_bar(folder).gate_args(), "--pieces", _all_pieces(folder)[1]])
    scoped = capsys.readouterr()
    lines = scoped.out.strip().splitlines()
    assert code == 1 and lines and lines[-1] == "partial", scoped.err
    assert _findings(scoped.err) == expected


@_params(_folders(_has_scene))
def test_scene_pack_is_the_bar_pack(folder):
    bar = load_bar(folder)
    pack_name = bar.piece.split(":", 1)[0]
    scene_pack = folder / bar.files.scene / "packs" / f"{pack_name}.pack.json"
    assert json.loads(scene_pack.read_text()) == json.loads((folder / bar.files.pack).read_text())
    assert scene_pack.read_bytes() == (folder / bar.files.pack).read_bytes()


@_params(_folders(_has_scene))
def test_the_scene_is_whole_and_built_from_the_bars_files(folder):
    assert scene_problems(folder, load_bar(folder)) == []


# (what is done to a copy of the bar, the start of what is then said)
@pytest.mark.parametrize("fault, said", [
    ("edit a build script", "scene/sources/lamp_build.py is not the bar's"),
    ("edit the style", "scene/style.json is not the bar's"),
    ("delete a build script's copy", "scene/sources/lamp_build.py: missing"),
    ("delete the bake", "scene/bake/bake.json: missing"),
])
def test_a_scene_out_of_step_with_its_bar_is_named(tmp_path, fault, said):
    folder = tmp_path / "05-lamp"
    shutil.copytree(BARS / "05-lamp", folder)
    if fault == "edit a build script":
        (folder / "lamp_build.py").write_text((folder / "lamp_build.py").read_text() + "# new\n")
    elif fault == "edit the style":
        (folder / "style.json").write_text((folder / "style.json").read_text() + "\n")
    elif fault == "delete a build script's copy":
        (folder / "scene" / "sources" / "lamp_build.py").unlink()
    else:
        shutil.rmtree(folder / "scene" / "bake")
    (problem,) = scene_problems(folder, load_bar(folder))
    assert problem.startswith(said)


def test_a_hidden_file_of_the_system_is_no_source(tmp_path):
    folder = tmp_path / "05-lamp"
    shutil.copytree(BARS / "05-lamp", folder)
    (folder / "scene" / "sources" / ".DS_Store").write_bytes(b"Bud1")
    assert scene_problems(folder, load_bar(folder)) == []


@_params(_folders(_branching))
def test_regrows_from_rules(folder):
    """Every skeleton in the scene is exactly what the bud grower grows again from its own info,
    with the bar's species file merged with the kit file."""
    bar = load_bar(folder)
    units = json.loads((folder / bar.files.style).read_text())["units_per_metre"]
    skeletons = sorted((folder / bar.files.scene / "pieces").glob(f"*/*{SKELETON_SUFFIX}"))
    assert skeletons, f"{folder.name}: the scene holds no skeletons"
    assert bar.piece.split(":", 1)[1] in {p.name[: -len(SKELETON_SUFFIX)] for p in skeletons}
    for path in skeletons:
        saved = load_skeleton(path)
        info = saved.info
        rules = load_rules(folder / info["rules"], kit=KIT_RULES)
        fresh = grow_buds(rules, piece=info["piece"], height_m=info["height_m"], seed=info["seed"],
                     lite=saved.lite, units_per_metre=units)
        assert same_skeleton(saved, fresh), f"{path.name}: the rules no longer grow this tree"


def _glb_tris_by_root(glb: Path) -> dict[str, int]:
    """Triangles per top-level node of a .glb, from the index accessors (Draco keeps each count
    in the JSON chunk): the sum over the node's whole subtree, so a piece's meshes count under
    the piece's root."""
    doc = read_glb_json(glb)
    nodes, accessors = doc["nodes"], doc["accessors"]

    def mesh_tris(index: int) -> int:
        total = 0
        for prim in doc["meshes"][index]["primitives"]:
            assert prim.get("mode", 4) == 4, f"{glb.name}: a primitive that is not triangles"
            counted = prim["indices"] if "indices" in prim else prim["attributes"]["POSITION"]
            total += accessors[counted]["count"] // 3
        return total

    def subtree(index: int) -> int:
        node = nodes[index]
        own = mesh_tris(node["mesh"]) if "mesh" in node else 0
        return own + sum(subtree(c) for c in node.get("children", []))

    children = {c for n in nodes for c in n.get("children", [])}
    return {nodes[i]["name"]: subtree(i) for i in range(len(nodes)) if i not in children}


@_params(_folders())
def test_shipped_glb_triangles_are_the_pack_triangles(folder):
    """The .glb a page loads and the sheet renders holds the triangles its pack measured, per
    piece. Both packs record `measured.tris`, so that is the field compared."""
    bar = load_bar(folder)
    pack = json.loads((folder / bar.files.pack).read_text())
    by_root = _glb_tris_by_root(folder / bar.files.glb)
    for name, piece in pack["pieces"].items():
        assert name in by_root, f"{bar.files.glb}: no top-level node {name!r}; has {sorted(by_root)}"
        assert by_root[name] == piece["measured"]["tris"], f"{name}: glb vs pack tris"


# Bars whose .glb is Draco-compressed: the kit's reader cannot read its triangles, so these are
# compared by count alone (the test above).
COMPRESSED = {"01-strat", "02-redbud", "04-sweetgum"}


@_params(_folders(_has_scene))
def test_a_shipped_glb_has_the_shape_the_checks_measured(folder):
    """Each part of the .glb a page loads has its triangles where the scene folder has them. A
    bar whose file's corners cannot be read is named in `COMPRESSED`, and no other bar is: of it the
    names and the numbers of triangles are compared."""
    bar = load_bar(folder)
    ctx = load_scene(folder / bar.files.scene, bake=False)
    for name, pack in ctx.packs.items():
        glb = GlbFile(folder / f"{name}.glb")
        assert (not_compared(glb) is not None) == (folder.name in COMPRESSED)
        for piece in pack.pieces:
            assert shape_changes(glb, piece, ctx.pieces[piece_key(name, piece)].stored()) == []
