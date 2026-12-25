"""The materials fixture (`test/fixtures/materials/`): a real piece for the checks `material-export`
and `pattern-blank`, and the first piece placed twice and baked.

The fixture is built and baked into a temporary folder; nothing it writes is committed. Only the
two material checks are asserted: the bake checks (`lightmap-density`, `seam-jump`) measure this
tiny bake's own resolution and noise, and say so on their own lines when the whole scene is gated.
"""

import importlib.util
import json
import shutil
import struct
import time
from pathlib import Path

import pytest
from run_limits import HANG

from model_kit import bake
from model_kit.core import gate
from model_kit.core.glb import PICTURE_ROLES, glb_materials
from model_kit.core.scene import load_scene

pytestmark = pytest.mark.blender

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "materials"
CHECKS = "material-export,pattern-blank"
# The bake's CPU time, on the CPU: 33.1 s alone, over all of Blender's threads (`getrusage` of the
# run). Load moves CPU time little and clock time much: a bake of 79.5 s took 86.6-88.4 s of CPU
# time, and up to 276 s by the clock, with five bakes and 24 busy processes beside it. So this limit
# counts CPU time, and `HANG` catches only a bake that hangs without computing.
TIMEOUT = 140


def _fixture_build():
    spec = importlib.util.spec_from_file_location("materials_fixture_build", FIXTURE / "build.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build


@pytest.fixture(scope="module")
def baked(tmp_path_factory) -> Path:
    """The fixture built into a folder and baked with its own `stage.json`."""
    folder = tmp_path_factory.mktemp("materials")
    started = time.perf_counter()
    _fixture_build()(folder)
    built = time.perf_counter() - started
    started = time.perf_counter()
    bake.run_bake(bake.plan_bake(folder / "scene", FIXTURE / "stage.json"), replace=False,
                  timeout=HANG, cpu_timeout=TIMEOUT)
    print(f"BUILD {built:.1f} s, BAKE {time.perf_counter() - started:.1f} s")
    return folder


def run_gate(scene: Path, capsys, checks: str = CHECKS) -> tuple[int, str, list[str]]:
    """The gate's exit code, its last stdout line (the status) and its stderr lines that are
    neither `coverage:` nor `time:` lines."""
    capsys.readouterr()
    code = gate.main([str(scene), "--checks", checks])
    got = capsys.readouterr()
    lines = [ln for ln in got.err.splitlines() if not ln.startswith(("coverage: ", "time: "))]
    return code, got.out.strip().splitlines()[-1], lines


def baked_materials(folder: Path) -> dict:
    return glb_materials(folder / "scene" / "bake" / "room.glb")


def test_the_fixture_builds_bakes_and_passes_both_checks(baked, capsys):
    started = time.perf_counter()
    ctx = load_scene(baked / "scene")
    loaded = time.perf_counter() - started
    tables = [("pack", t) for t in ctx.materials.values()] + [("bake", ctx.bake.materials)]
    pictures = {(where, node, role): pic.stats.size for where, table in tables
                for node, entries in table.items() for m in entries if m is not None
                for role in PICTURE_ROLES if (pic := m.picture(role)) is not None}
    assert pictures, "the fixture carries no pattern picture, so pattern-blank has nothing to read"
    code, status, lines = run_gate(baked / "scene", capsys)
    with capsys.disabled():  # reported, never judged
        print(f"LOAD_SCENE {loaded:.2f} s; PICTURE_SIZES {sorted(set(pictures.values()))}")
    assert (code, status, lines) == (0, "passed", [])  # no finding from either check


def test_the_baked_file_renames_a_material_and_the_check_stays_quiet(baked, capsys):
    renamed = {m.name: m.key for entries in baked_materials(baked).values()
               for m in entries if m is not None and m.name.endswith(".001")}
    assert renamed, "no baked material name ends .001"
    for name, key in renamed.items():
        assert key == name.removesuffix(".001"), (name, key)  # the key is the name it was made with
    code, status, lines = run_gate(baked / "scene", capsys, "material-export")
    assert (code, status, lines) == (0, "passed", [])


def test_the_cushion_carries_the_same_keys_in_both_files(baked):
    pack = glb_materials(baked / "materials.glb")["Shelf/cushion"]
    placed = baked_materials(baked)
    keys = lambda entries: {m.key for m in entries if m is not None}
    print(f"PRIMITIVES pack {len(pack)}, bake shelf_a {len(placed['shelf_a/cushion'])}, "
          f"shelf_b {len(placed['shelf_b/cushion'])}")  # printed, never compared
    assert keys(pack) == {"twill", "cord"}
    assert keys(placed["shelf_a/cushion"]) == keys(placed["shelf_b/cushion"]) == keys(pack)


def test_a_pattern_still_reads_uv_set_0_after_the_bake(baked):
    info = json.loads((baked / "scene" / "bake" / "bake.json").read_text())
    placed = baked_materials(baked)
    for placement in ("shelf_a", "shelf_b"):
        node = f"{placement}/plank"
        (oak,) = [m for m in placed[node] if m is not None and m.key == "oak"]
        assert [p.role for p in oak.pictures] == list(PICTURE_ROLES)
        assert [p.tex_coord for p in oak.pictures] == [0, 0, 0], node
        assert info["uv_channel"][node] == 1, node  # the light map is the second set


def rewrite_glb_json(src: Path, dst: Path, edit) -> None:
    """Copy a .glb to `dst` with its JSON chunk changed by `edit(js)`. The JSON is padded with
    spaces to 4 bytes, the chunk and file lengths are written again and the BIN chunk is kept."""
    data = src.read_bytes()
    chunks, at = [], 12
    while at < len(data):
        size, kind = struct.unpack_from("<I4s", data, at)
        chunks.append((kind, data[at + 8:at + 8 + size]))
        at += 8 + size
    out = []
    for kind, body in chunks:
        if kind == b"JSON":
            js = json.loads(body)
            edit(js)
            body = json.dumps(js).encode()
            body += b" " * (-len(body) % 4)
        out.append(struct.pack("<I4s", len(body), kind) + body)
    dst.write_bytes(struct.pack("<4sII", b"glTF", 2, 12 + sum(map(len, out))) + b"".join(out))


def test_a_value_dropped_from_the_baked_file_fails_the_gate(baked, tmp_path, capsys):
    """The planted fault: one material of the baked file loses its clear coat."""
    scene = tmp_path / "scene"
    shutil.copytree(baked / "scene", scene)

    def plant(js):
        planted = 0
        for material in js["materials"]:
            if material.get("extras", {}).get("material") == "lacquer":
                del material["extensions"]["KHR_materials_clearcoat"]
                planted += 1
        assert planted, "no baked material has the key lacquer"

    glb = scene / "bake" / "room.glb"
    rewrite_glb_json(glb, glb, plant)
    code, status, lines = run_gate(scene, capsys)
    with capsys.disabled():
        print("PLANTED", code, status, *lines, sep="\n  ")
    assert code == 1 and status.startswith("failed: "), (code, status, lines)
    dropped = [ln for ln in lines if ln.startswith("material-export | material bake ")
               and " clear_coat." in ln and ln.split(" | ")[1].endswith(" dropped")]
    assert dropped, lines
