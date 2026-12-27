"""The bake's place, see and unwrap steps, run for real in Blender on two tiny scenes.

`box_on_slab`: a box placed twice on a slab cut into 0.25 m cells, one camera straight above.
`shelf`: a plank with a UV set, a board without, and a block behind a wall no camera sees past.
`tube`: a thin smooth tube, 5 mm across and 30 cm long, seen all round by three cameras.
`mixed`: a flat sheet (a disk region) beside a smooth closed ball (a fallback region).
`chip`: a flat tilted 6 mm sheet of 0.2 mm flat cells whose own normals carry float noise.

The stretch tests call `unfold_fault` on two made-up quads with made-up UVs, unwrap the rolled
arm's flat end panel (`PANEL`), and bake the rolled arm fixture (`test/fixtures/upholstery/`).
"""

import ast
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest
from bake_fixtures import TUBE, make_scene, write_stage
from run_limits import HANG

from model_kit import bake
from model_kit.blender import runner
from model_kit.core import cloth
from model_kit.core.bake_data import load_bake, texels
from model_kit.core.glb import glb_mesh_attributes, glb_nodes
from model_kit.core.islands import NORMAL_DIGITS, part_seams
from model_kit.core.manifest import View
from model_kit.core.sight import Sight, view_floor
from model_kit.core.units import load_style

pytestmark = pytest.mark.blender


@pytest.fixture(scope="module")
def box_on_slab(tmp_path_factory) -> Path:
    return make_scene(tmp_path_factory.mktemp("slab"), "box_on_slab")


@pytest.fixture(scope="module")
def shelf(tmp_path_factory) -> Path:
    return make_scene(tmp_path_factory.mktemp("shelf"), "shelf")


@pytest.fixture(scope="module")
def tube(tmp_path_factory) -> Path:
    return make_scene(tmp_path_factory.mktemp("tube"), "tube")


@pytest.fixture(scope="module")
def mixed(tmp_path_factory) -> Path:
    return make_scene(tmp_path_factory.mktemp("mixed"), "mixed")


@pytest.fixture(scope="module")
def chip(tmp_path_factory) -> Path:
    return make_scene(tmp_path_factory.mktemp("chip"), "chip")


def run(bar: Path, name: str, doll_live: bool = True, **stage) -> tuple[Path, dict]:
    """Bake fixture `name` (over any earlier bake) and return the bake folder and bake.json. The
    slab scene's rigged `doll` is live, unless `doll_live` is false."""
    if name == "box_on_slab" and doll_live:
        stage["live"] = [*stage.get("live", ()), "doll"]
    stage_file = write_stage(bar / "stage.json", name, **stage)
    plan = bake.plan_bake(bar / "scene", stage_file)
    out = bake.run_bake(plan, replace=True, timeout=HANG)
    return out, json.loads((out / "bake.json").read_text())


def world_tris(glb: Path, node: str) -> np.ndarray:
    """A node's triangles, (n, 3, 3), in world space; the fixtures only translate."""
    table = {n.name: n for n in glb_nodes(glb)}
    shift = np.zeros(3)
    at = table[node]
    while at is not None:
        shift += at.translation
        at = table.get(at.parent) if at.parent else None
    attrs = glb_mesh_attributes(glb, node)
    return attrs["POSITION"][attrs["indices"]].reshape(-1, 3, 3) + shift


def corner_uv(glb: Path, node: str, channel: int) -> np.ndarray:
    """A node's UV set `channel` per triangle corner, (n, 3, 2)."""
    attrs = glb_mesh_attributes(glb, node)
    return attrs[f"TEXCOORD_{channel}"][attrs["indices"]].reshape(-1, 3, 2)


def uv_areas(uv: np.ndarray) -> np.ndarray:
    a, b, c = uv[:, 0], uv[:, 1], uv[:, 2]
    return np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1])
                  - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])) / 2


def normals(tris: np.ndarray) -> np.ndarray:
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def under_box(tris: np.ndarray, boxes: tuple[float, ...]) -> np.ndarray:
    """Which triangles' centres lie inside the footprint (x +-0.25 round each box centre,
    z +-0.25)."""
    c = tris.mean(axis=1)
    return np.any([(abs(c[:, 0] - x) < 0.25) & (abs(c[:, 2]) < 0.25) for x in boxes], axis=0)


def pixels(uv: np.ndarray, size: int) -> set[tuple[int, int]]:
    """The pixels of a size x size picture that triangles (n, 3, 2) cover, sampled finely."""
    steps = np.linspace(0, 1, 40)
    out = set()
    for tri in uv:
        for s in steps:
            for t in steps:
                if s + t <= 1:
                    p = tri[0] + s * (tri[1] - tri[0]) + t * (tri[2] - tri[0])
                    out.add((int(p[0] * size), int(p[1] * size)))
    return out


def channel_of(js: dict, node: str) -> int:
    return js["uv_channel"][node]


def test_unseen_faces_have_no_area(box_on_slab):
    out, js = run(box_on_slab, "box_on_slab")
    glb = out / "box_on_slab.glb"
    pack_glb = box_on_slab / "yard.glb"
    slab = world_tris(glb, "slab/body")
    n = normals(slab)
    area = uv_areas(corner_uv(glb, "slab/body", channel_of(js, "slab/body")))
    top = (n[:, 1] > 0.9) & (abs(slab[:, :, 1] - 0.2).max(axis=1) < 1e-4)
    covered = top & under_box(slab, (-0.5, 0.5))
    seen = top & ~covered
    assert covered.sum() == 16 and seen.sum() == 128 - 16  # eight triangles under each box
    assert (area[covered] == 0).all()
    assert (area[n[:, 1] < -0.9] == 0).all()  # the underside
    assert (area[seen] > 0).all()
    for box in ("Box/body", "box_b/body"):  # a box's top is seen, its bottom is not
        tris = world_tris(glb, box)
        bn = normals(tris)
        barea = uv_areas(corner_uv(glb, box, channel_of(js, box)))
        assert (barea[bn[:, 1] > 0.9] > 0).all()
        assert (barea[bn[:, 1] < -0.9] == 0).all()
    # the exported mesh keeps every triangle, seen or not
    for node, pack_node in (("slab/body", "Slab/body"), ("Box/body", "Box/body")):
        assert (len(glb_mesh_attributes(glb, node)["indices"])
                == len(glb_mesh_attributes(pack_glb, pack_node)["indices"]))
    assert js["size"] % 2 == 0 and js["size"] > 0
    assert js["unseen"] == []


def test_live_placement_has_no_lightmap(box_on_slab):
    out, js = run(box_on_slab, "box_on_slab", live=["box_b"])
    glb = out / "box_on_slab.glb"
    attrs = glb_mesh_attributes(glb, "box_b/body")
    assert not [k for k in attrs if k.startswith("TEXCOORD")]
    assert "box_b/body" not in js["uv_channel"]
    assert js["live"] == ["box_b", "doll"]
    assert "TEXCOORD_0" in glb_mesh_attributes(glb, "Box/body")  # the still box has one


def test_live_placement_does_not_occlude(box_on_slab):
    # A live piece moves, so the slab under it may be seen at another beat: it keeps its area.
    out, js = run(box_on_slab, "box_on_slab", live=["box_b"])
    glb = out / "box_on_slab.glb"
    slab = world_tris(glb, "slab/body")
    area = uv_areas(corner_uv(glb, "slab/body", channel_of(js, "slab/body")))
    top = (normals(slab)[:, 1] > 0.9) & (abs(slab[:, :, 1] - 0.2).max(axis=1) < 1e-4)
    assert (area[top & under_box(slab, (0.5,))] > 0).all()
    assert (area[top & under_box(slab, (-0.5,))] == 0).all()


def test_two_placements_get_two_regions(box_on_slab):
    out, js = run(box_on_slab, "box_on_slab")
    glb = out / "box_on_slab.glb"
    regions = []
    for box in ("Box/body", "box_b/body"):
        uv = corner_uv(glb, box, channel_of(js, box))
        uv = uv[uv_areas(uv) > 0]
        regions.append(pixels(uv, 2 * js["size"]))
    assert regions[0] and regions[1]
    assert not regions[0] & regions[1]


def test_existing_uv_is_kept(shelf):
    out, js = run(shelf, "shelf")
    glb = out / "shelf.glb"
    assert js["uv_channel"]["plank/body"] == 1
    assert js["uv_channel"]["board/body"] == 0
    kept = corner_uv(glb, "plank/body", 0)
    original = corner_uv(shelf / "stock.glb", "Plank/body", 0)
    assert kept.tobytes() == original.tobytes()
    assert (uv_areas(corner_uv(glb, "plank/body", 1)) > 0).any()
    assert "TEXCOORD_1" not in glb_mesh_attributes(glb, "board/body")


def test_unseen_piece_listed(shelf):
    out, js = run(shelf, "shelf")
    assert js["unseen"] == ["hidden/body"]
    assert "hidden/body" not in js["uv_channel"]
    attrs = glb_mesh_attributes(out / "shelf.glb", "hidden/body")
    assert not [k for k in attrs if k.startswith("TEXCOORD")]
    assert len(attrs["indices"]) == 36  # the model keeps its faces


def test_density_follows_view(box_on_slab):
    # texels_per_m 16, seen from 1 m: 16 px a metre shipped, 32 at the doubled size.
    out, js = run(box_on_slab, "box_on_slab", texels_per_m=16)
    glb = out / "box_on_slab.glb"
    for node in ("slab/body", "Box/body", "box_b/body"):
        uv = corner_uv(glb, node, channel_of(js, node))
        tris = world_tris(glb, node)
        lit = uv_areas(uv) > 0
        world = np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]),
                               axis=1) / 2
        px = uv_areas(uv)[lit].sum() * (2 * js["size"]) ** 2
        assert px / world[lit].sum() == pytest.approx(32 ** 2, rel=0.02)


def test_rigged_placement_is_placed_live_or_still(box_on_slab, capsys):
    # The toy figure's armature sits under its root and is not named `toy/<part>`.
    out, js = run(box_on_slab, "box_on_slab")
    names = {n.name for n in glb_nodes(out / "box_on_slab.glb")}
    assert {"doll", "doll/body", "doll/toy_rig"} <= names
    assert "doll/body" not in js["uv_channel"]
    assert not [k for k in glb_mesh_attributes(out / "box_on_slab.glb", "doll/body")
                if k.startswith("TEXCOORD")]
    capsys.readouterr()
    out, js = run(box_on_slab, "box_on_slab", doll_live=False)  # still: out of view, so unseen
    assert js["unseen"] == ["doll/arm_L", "doll/arm_R", "doll/body"]
    assert "doll" not in js["live"]
    # the skinned meshes come in at their bind pose, so their loops are not the file's corners:
    # each says it keeps no file normals, and the box and slab say nothing (red if silent)
    rigged = ("file normals not kept (a rigged mesh: the import moved its corners into the bind "
              "pose, so its loops cannot be matched to the file's corners)")
    said = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("NORMALS ")]
    assert said == [f"NORMALS doll/{part}: {rigged}" for part in ("arm_L", "arm_R", "body")]


def test_placement_named_like_its_piece(box_on_slab):
    # Placement `Box` of piece `Box`, then `box_b` of the same piece: two imports of one name.
    out, js = run(box_on_slab, "box_on_slab")
    for node in ("Box/body", "box_b/body"):
        assert (uv_areas(corner_uv(out / "box_on_slab.glb", node, channel_of(js, node))) > 0).any()


def test_instanced_parts_get_their_own_regions(shelf):
    out, js = run(shelf, "shelf")
    glb = out / "shelf.glb"
    regions = []
    for node in ("twin/left", "twin/right"):
        assert js["uv_channel"][node] == 0  # no stray second set
        assert "TEXCOORD_1" not in glb_mesh_attributes(glb, node)
        uv = corner_uv(glb, node, 0)
        uv = uv[uv_areas(uv) > 0]
        assert len(uv)
        regions.append(pixels(uv, 2 * js["size"]))
    assert not regions[0] & regions[1]


def test_a_face_narrower_than_the_rays_is_still_seen(shelf):
    # `wire` is 4 mm across and sits between two grid rays (spacing about 11 mm there).
    out, js = run(shelf, "shelf")
    assert "wire/body" not in js["unseen"]
    area = uv_areas(corner_uv(out / "shelf.glb", "wire/body", js["uv_channel"]["wire/body"]))
    assert (area > 0).sum() == 2  # its front face, two triangles


def islands(tris: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Each triangle's lightmap island: triangles joined through an edge whose two ends sit at
    one place in the world (to a millionth of the extent) and at one place in the UV (to a
    thousandth of a texel, `uv` in texels) on both sides."""
    step = 1e-6 * float(np.ptp(tris.reshape(-1, 3), axis=0).max())
    keys = np.round(tris / step).astype(np.int64)
    parent = list(range(len(tris)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    edges: dict[tuple, tuple[int, int, int]] = {}
    for t in range(len(tris)):
        for a in range(3):
            b = (a + 1) % 3
            ka, kb = tuple(keys[t, a]), tuple(keys[t, b])
            key = (min(ka, kb), max(ka, kb))
            if key not in edges:
                edges[key] = (t, a, b)
                continue
            s, sa, sb = edges[key]
            if tuple(keys[s, sa]) != ka:
                sa, sb = sb, sa
            if max(np.abs(uv[s, sa] - uv[t, a]).max(), np.abs(uv[s, sb] - uv[t, b]).max()) < 1e-3:
                parent[find(s)] = find(t)
    return np.array([find(t) for t in range(len(tris))])


def narrowest(points: np.ndarray) -> float:
    """The smallest width of a point set (n, 2): over the edges of its convex hull, the least
    reach of the points along the edge's normal (the narrow side of the tightest box)."""
    pts = sorted(map(tuple, np.unique(points, axis=0)))

    def turn(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    hull: list = []
    for seq in (pts, pts[::-1]):
        half: list = []
        for p in seq:
            while len(half) >= 2 and turn(half[-2], half[-1], p) <= 0:
                half.pop()
            half.append(p)
        hull += half[:-1]
    hull = np.array(hull)
    widths = []
    for i in range(len(hull)):
        d = hull[(i + 1) % len(hull)] - hull[i]
        n = np.array([-d[1], d[0]]) / np.hypot(*d)
        reach = hull @ n
        widths.append(reach.max() - reach.min())
    return float(min(widths))


TUBE_TEXELS = 512  # texels a metre: the tube's 15.6 mm round is 8 texels


def test_a_thin_tube_unrolls_into_one_strip(tube):
    # Peeled like a label off a can: one lengthwise cut, so the side's island is as wide as the
    # whole round. Smart UV Project cuts it into strips a few faces wide.
    out, js = run(tube, "tube", texels_per_m=TUBE_TEXELS)
    glb = out / "tube.glb"
    tris = world_tris(glb, "tube/body")
    uv = corner_uv(glb, "tube/body", channel_of(js, "tube/body")) * js["size"]  # shipped texels
    side = np.abs(normals(tris)[:, 0]) < 0.5
    area = uv_areas(uv)
    assert side.sum() == 2 * TUBE["TUBE_SIDES"] * TUBE["TUBE_RINGS"]
    assert (area[side] > 0).all()  # every face round the tube is seen and has room
    lit = area > 0
    assert len(set(islands(tris[lit], uv[lit]))) == 1
    sides = TUBE["TUBE_SIDES"]
    round_m = sides * 2 * TUBE["TUBE_RADIUS"] * math.sin(math.pi / sides)  # the mesh's own round
    across = narrowest(uv[lit].reshape(-1, 2))
    # The packer may change an island's area by DENSITY_TOL (1e-3), its width by half of that.
    assert across >= round_m * TUBE_TEXELS * (1 - 5e-4), (across, round_m * TUBE_TEXELS)
    # The seam-jump check finds one flat seam edge a ring: the cut, and nothing else (the caps'
    # seams are at a bend).
    seams, _ = part_seams(load_bake(tube / "scene"), "tube/body")
    assert sum(s.flat for s in seams) == TUBE["TUBE_RINGS"]


def test_regions_follow_the_exported_normals(chip):
    # Blender's own normals on the chip's tiny cells differ by float noise (float32 corners 0.8 m
    # out make a 0.2 mm cell's normal noisy by up to about 2.4e-4, more than the exporter's
    # 4-decimal rounding); the seam-jump check reads the rounded ones. The bake joins its smooth
    # regions by the check's own rule (`islands.same_normal`: the rounding plus each face's
    # float32 tilt, `normal_noise`), so the flat chip is one region with no lightmap seam, and
    # none the check calls flat.
    out, js = run(chip, "chip", texels_per_m=2048)
    area = uv_areas(corner_uv(out / "chip.glb", "chip/body", channel_of(js, "chip/body")))
    assert (area > 0).all()  # every cell is seen and has room
    seams, _ = part_seams(load_bake(chip / "scene"), "chip/body")
    assert sum(s.flat for s in seams) == 0, f"{sum(s.flat for s in seams)} flat seam edges"
    assert len(seams) == 0, f"{len(seams)} seam edges on a flat sheet"


def test_the_exporter_rounds_normals_as_the_check_assumes(tmp_path):
    # The check's rule for one normal rests on the exporter's rounding; bake_render refuses to
    # start when they differ, and this names the two numbers.
    script = tmp_path / "digits.py"
    script.write_text("from io_scene_gltf2.io.com.constants import ROUNDING_DIGIT\n"
                      "from model_kit.blender import runner\n"
                      "print('DIGITS', ROUNDING_DIGIT)\nrunner.done()\n")
    out = runner.run_blender(script, [], timeout=HANG)
    got = [line.split()[1] for line in out.log.splitlines() if line.startswith("DIGITS ")]
    assert out.ok and got == [str(NORMAL_DIGITS)], out.log[-2000:]


def test_every_island_is_packed_apart(mixed):
    # The sheet unwraps whole; the closed ball falls back to Smart UV Project. Both kinds of island
    # are packed with the margin: no doubled texel centre lies in two islands, no shipped texel
    # holds two, and no empty shipped texel (the 2 rings the bake fills) touches two.
    out, js = run(mixed, "mixed", texels_per_m=64)
    glb, size = out / "mixed.glb", js["size"]
    claims, shipped = [], np.full(size * size, -1, dtype=np.int64)
    twice = 0
    n_islands = 0
    for node, ch in js["uv_channel"].items():
        uv = corner_uv(glb, node, ch)
        lit = uv_areas(uv) > 0
        isl = islands(world_tris(glb, node)[lit], uv[lit] * size)
        for one in np.unique(isl):
            mine = uv[lit][isl == one]
            claims.append(texels(mine, 2 * size))
            ids = texels(mine, 2 * size, edges=True)
            blocks = np.unique((ids // (2 * size)) // 2 * size + (ids % (2 * size)) // 2)
            twice += int((shipped[blocks] >= 0).sum())
            shipped[blocks] = n_islands
            n_islands += 1
    assert n_islands >= 2
    counts = np.bincount(np.concatenate(claims), minlength=4 * size * size)
    assert (counts <= 1).all(), f"{int((counts > 1).sum())} doubled texels in two islands"
    assert twice == 0, f"{twice} shipped texels hold two islands"
    grid = np.pad(shipped.reshape(size, size), 1, constant_values=-1)
    near = np.stack([grid[1 + dy:1 + dy + size, 1 + dx:1 + dx + size]
                     for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx])
    lo = np.where(near >= 0, near, n_islands).min(axis=0)
    hi = np.where(near >= 0, near, -1).max(axis=0)
    empty = shipped.reshape(size, size) < 0
    mixed_ring = empty & (hi >= 0) & (lo != hi)
    assert not mixed_ring.any(), f"{int(mixed_ring.sum())} empty texels touch two islands"


# --- stretch is judged by length -------------------------------------------------------------

STRETCH_SCRIPT = """
import json
import math
from pathlib import Path

import numpy as np

from model_kit.blender import runner

source, cases = runner.script_args()
code = Path(source).read_text().rstrip()
assert code.endswith("main()")
ns = {"__name__": "bake_render_under_test", "__file__": source}
exec(compile(code[: -len("main()")], source, "exec"), ns)

# Part A is a 0.1 m square in the xy plane, its UV its plane position. Part B lies in a plane
# tilted 30 degrees about x, far from the origin; its UV is the case's, turned 20 degrees and
# placed clear of A.
SQUARE = [(0.0, 0.0), (0.1, 0.0), (0.1, 0.1), (0.0, 0.1)]
tilt = math.radians(30.0)
e1, e2 = np.array([1.0, 0.0, 0.0]), np.array([0.0, math.cos(tilt), math.sin(tilt)])
turn = math.radians(20.0)
rot = np.array([[math.cos(turn), -math.sin(turn)], [math.sin(turn), math.cos(turn)]])
out = {}
for name, case in json.loads(cases).items():
    plane, b_uv = np.array(case["plane"]), np.array(case["uv"])
    k = len(plane)
    a_co = np.column_stack([SQUARE, np.zeros(4)])
    b_co = np.array([2.0, 3.0, 1.0]) + plane[:, :1] * e1 + plane[:, 1:] * e2
    co = np.vstack([a_co, b_co]).astype(np.float32)
    uv = np.vstack([SQUARE, np.array([0.5, 0.0]) + b_uv @ rot.T])
    uv = uv.astype(np.float32).astype(np.float64)
    verts = np.arange(4 + k)
    loop_poly = np.repeat([0, 1], [4, k])
    nxt = np.concatenate([[1, 2, 3, 0], 4 + (np.arange(k) + 1) % k])
    tris = np.array([[0, 1, 2], [0, 2, 3]] + [[4 + i for i in tri] for tri in case["tris"]])
    tri_poly = np.repeat([0, 1], [2, len(case["tris"])])
    signed = ns["signed_uv_areas"](uv, nxt, loop_poly)
    scales = ns["stretch_scales"](co, uv, verts, tris, tri_poly, 2, case["texels"])
    out[name] = ns["unfold_fault"](uv, verts, nxt, signed, np.array([0, 1]), np.arange(4 + k),
                                   np.ones(2, dtype=bool), np.full(2, 0.01), scales, set())
print("FAULTS " + json.dumps(out), flush=True)
runner.done()
"""

TEXELS = 128.0  # shipped texels a metre in the made-up cases


def square_case(m, size: float = 0.1) -> dict:
    """Part B a square of `size` metres split along its diagonal from corner 0 to corner 2, its
    UV its plane position mapped by the 2 x 2 matrix `m` (UV per world length)."""
    plane = np.array([(0.0, 0.0), (size, 0.0), (size, size), (0.0, size)])
    return {"plane": plane.tolist(), "uv": (plane @ np.asarray(m).T).tolist(),
            "tris": [[0, 1, 2], [0, 2, 3]], "texels": TEXELS}


def sliver_case(scale: float) -> dict:
    """Part B a sliver triangle 0.1 m long and 0.5 mm high, times `scale`, its apex moved along
    the base by 0.15 of its length in UV: its edges read 1, 1.3 and 0.7 (1.86 apart, under the
    limit), but the map shears 30 heights along for each height across, about 900 to 1."""
    plane = np.array([(0.0, 0.0), (0.1, 0.0), (0.05, 0.0005)]) * scale
    uv = np.array([(0.0, 0.0), (0.1, 0.0), (0.065, 0.0005)]) * scale
    return {"plane": plane.tolist(), "uv": uv.tolist(), "tris": [[0, 1, 2]], "texels": TEXELS}


# a squeeze by 3 along the diagonal the split does not run along: (1, -1)
_DIAG = np.array([[1.0, 1.0], [1.0, -1.0]]) / math.sqrt(2.0)
STRETCH_CASES = {
    "even": square_case(np.eye(2)),
    "twice": square_case(2.0 * np.eye(2)),
    "squeezed": square_case(np.diag([1.0, 1.0 / 3.0])),
    # 4 mm cells: their least height, 2.8 mm, is under a texel (7.8 mm), so only edges judge them
    "squeezed_fine": square_case(np.diag([1.0, 1.0 / 3.0]), size=0.004),
    "wide": square_case(2.6 * np.eye(2)),
    "diagonal": square_case(_DIAG @ np.diag([1.0, 1.0 / 3.0]) @ _DIAG.T),
    "sliver": sliver_case(1.0),  # 0.5 mm high: 0.06 texel
    "sliver_large": sliver_case(20.0),  # 10 mm high: 1.3 texels
}


@pytest.fixture(scope="module")
def stretch_faults(tmp_path_factory) -> dict:
    """`unfold_fault` on each case of `STRETCH_CASES`, run once in Blender."""
    script = tmp_path_factory.mktemp("stretch") / "faults.py"
    script.write_text(STRETCH_SCRIPT)
    result = runner.run_blender(script, [str(bake.SCRIPT), json.dumps(STRETCH_CASES)],
                                timeout=HANG)
    assert result.ok, result.log[-2000:]
    line = next(ln for ln in result.log.splitlines() if ln.startswith("FAULTS "))
    return json.loads(line[len("FAULTS "):])


def test_an_even_map_is_kept(stretch_faults):
    assert stretch_faults["even"] is None


def test_a_part_scaled_alike_both_ways_is_kept_within_the_limit(stretch_faults):
    # Twice the length both ways is four times the area: an angle-keeping unwrap does this, and
    # a texel grid is as even along each direction as on a map half the size.
    assert stretch_faults["twice"] is None


def test_a_part_squeezed_one_way_is_stretch(stretch_faults):
    assert stretch_faults["squeezed"] == "stretch"


def test_cells_under_a_texel_squeezed_one_way_are_stretch_by_their_edges(stretch_faults):
    assert stretch_faults["squeezed_fine"] == "stretch"


def test_a_part_scaled_past_the_limit_is_stretch(stretch_faults):
    assert stretch_faults["wide"] == "stretch"


def test_a_squeeze_between_the_edges_of_a_wide_cell_is_stretch(stretch_faults):
    # Its edges read 1.342 apart; inside the triangle the map squeezes 3 to 1.
    assert stretch_faults["diagonal"] == "stretch"


def test_a_sliver_under_a_texel_judged_by_its_edges_is_kept(stretch_faults):
    assert stretch_faults["sliver"] is None


def test_the_same_sliver_past_a_texel_wide_is_stretch(stretch_faults):
    assert stretch_faults["sliver_large"] == "stretch"


# The rolled arm's flat end panel in its own plane (metres): a fan of 20 triangles from its two
# lower corners up to the arc under the roll's nose, as the bake's stand-in held it. One sliver,
# (11, 1, 19), is 0.470 mm high and 627.6 mm long; Blender's angle-based unwrap turns its 0.044
# degree corner into 0.058 degrees, a map 38 to 1 across its width while its edges stay true.
PANEL = ((-0.700899, -0.163453), (0.005226, 0.075939), (0.025075, 0.070366), (0.043561, 0.061237),
         (0.060053, 0.048865), (0.073988, 0.033670), (0.084890, 0.016172), (0.092389, -0.003033),
         (0.096228, -0.023289), (0.096276, -0.043906), (0.092531, -0.064180),
         (-0.601919, 0.187195), (0.034529, 0.066229), (0.067372, 0.041590), (0.089084, 0.006743),
         (0.096729, -0.033596), (0.008021, -0.363566), (0.052093, 0.055433),
         (0.094777, -0.013072), (0.015279, 0.073611), (0.079844, 0.025173), (0.094873, -0.054129))
PANEL_TRIS = ((16, 0, 11), (11, 1, 19), (19, 2, 12), (12, 3, 17), (17, 4, 13), (13, 5, 20),
              (20, 6, 14), (14, 7, 18), (18, 8, 15), (15, 9, 21), (21, 10, 16), (16, 11, 19),
              (19, 12, 17), (17, 13, 20), (20, 14, 18), (18, 15, 21), (21, 16, 19), (19, 17, 20),
              (20, 18, 21), (19, 20, 21))
# The arm's own density, in pixels a metre at the doubled size: its stage's 128 texels a metre
# at its view's nearest 0.5 m is 256 shipped texels a metre (3.9 mm a texel).
UNWRAP_PX_PER_M = 512.0

UNWRAP_SCRIPT = """
import json
from pathlib import Path

import bmesh
import bpy
import numpy as np

from model_kit.blender import runner

source, meshes, px_per_unit = runner.script_args()
code = Path(source).read_text().rstrip()
assert code.endswith("main()")
ns = {"__name__": "bake_render_under_test", "__file__": source}
exec(compile(code[: -len("main()")], source, "exec"), ns)

bpy.ops.wm.read_factory_settings(use_empty=True)
obs = []
for mesh in json.loads(Path(meshes).read_text()):
    bm = bmesh.new()
    vs = [bm.verts.new(p) for p in mesh["points"]]
    for face in mesh["faces"]:
        bm.faces.new([vs[i] for i in face]).smooth = mesh["smooth"]
    me = bpy.data.meshes.new(mesh["name"])
    bm.to_mesh(me)
    bm.free()
    obs.append(bpy.data.objects.new(mesh["name"], me))
    bpy.context.scene.collection.objects.link(obs[-1])
bpy.context.view_layer.update()
ns["unwrap"]({"placements": [{"id": "p", "px_per_unit": float(px_per_unit)}], "cameras": []},
             {"p": obs},
             {ob.name: np.ones(len(ob.data.polygons), dtype=bool) for ob in obs})
runner.done()
"""


def unwrap_regions_of(tmp_path: Path, *meshes: dict,
                      px_per_unit: float = UNWRAP_PX_PER_M) -> list[str]:
    """The REGIONS lines the bake's own `unwrap` prints for `meshes` (each name, points, faces,
    smooth), one object each, every polygon seen, at `px_per_unit` (pixels a metre at the doubled
    size)."""
    script = tmp_path / "unwrap.py"
    script.write_text(UNWRAP_SCRIPT)
    # in a file: Linux refuses a single argument over 128 KiB (MAX_ARG_STRLEN)
    listed = tmp_path / "meshes.json"
    listed.write_text(json.dumps(meshes))
    result = runner.run_blender(script, [str(bake.SCRIPT), str(listed), str(px_per_unit)],
                                timeout=HANG)
    assert result.ok, result.log[-2000:]
    return [ln for ln in runner.reported(result.log) if ln.startswith("REGIONS ")]


def test_a_flat_panel_with_a_sliver_is_kept(tmp_path):
    # The slivers are far under a texel high (3.9 mm), so the light map cannot show the stretch
    # across them; their edges, which the rule reads, stay true.
    mesh = {"name": "panel", "points": [(x, y, 0.0) for x, y in PANEL], "faces": PANEL_TRIS,
            "smooth": False}
    assert unwrap_regions_of(tmp_path, mesh) == ["REGIONS panel: disk 1"]


def holed_ball(rings: int = 12, segments: int = 24, radius: float = 0.3,
               closed: bool = False) -> dict:
    """A smooth UV ball with the fan round its bottom pole left out: a disk with one small hole
    (15 degrees round the pole), which no flat map lays out evenly. `closed` keeps the fan: a
    closed ball."""
    points = [(0.0, 0.0, radius)]
    for i in range(1, rings):
        lat = math.pi * i / rings
        points += [(radius * math.sin(lat) * math.cos(2 * math.pi * j / segments),
                    radius * math.sin(lat) * math.sin(2 * math.pi * j / segments),
                    radius * math.cos(lat)) for j in range(segments)]

    def at(i: int, j: int) -> int:  # ring i (1 to rings - 1), segment j
        return 1 + (i - 1) * segments + j % segments

    faces = [(0, at(1, j), at(1, j + 1)) for j in range(segments)]
    faces += [(at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1))
              for i in range(1, rings - 1) for j in range(segments)]
    if closed:
        points.append((0.0, 0.0, -radius))
        faces += [(at(rings - 1, j), len(points) - 1, at(rings - 1, j + 1))
                  for j in range(segments)]
    return {"name": "ball", "points": points, "faces": faces, "smooth": True}


def test_a_holed_ball_falls_back_on_stretch(tmp_path):
    # The rule reads the real mesh's loop triangles: a ball opened by one small hole is a disk,
    # and its own unwrap crushes the far side round the hole.
    regions = unwrap_regions_of(tmp_path, holed_ball())
    assert regions == ["REGIONS ball: fallback: the disk unwrap has stretch 1"], regions


def test_a_ball_still_falls_back(tmp_path):
    # A closed ball has no border and Euler characteristic 2: no cut lays it flat in one piece
    # without a cone of stretch, so it keeps Smart UV Project.
    regions = unwrap_regions_of(tmp_path, holed_ball(closed=True))
    assert regions == ["REGIONS ball: fallback: 0 border loops, Euler characteristic 2 1"], regions


def needled_sheet(length: float = 1.0, strip: float = 2.5e-4) -> dict:
    """A flat sheet 1 m by 0.1 m with a strip 0.25 mm wide along one side, the shape a contact cut
    leaves beside a long edge: the strip's sharp corners are `strip / length` radians."""
    points = [(0.0, 0.0, 0.0), (length, 0.0, 0.0), (length, strip, 0.0), (0.0, strip, 0.0),
              (length, strip + 0.1, 0.0), (0.0, strip + 0.1, 0.0)]
    return {"name": "sheet", "points": points, "smooth": False,
            "faces": [(0, 1, 2), (0, 2, 3), (3, 2, 4), (3, 4, 5)]}


def needled_rod(length: float = 2.0, radius: float = 0.0125, sides: int = 24,
                strip: float = 1e-4) -> dict:
    """A smooth open rod 2 m long, five rings, with one line of corners `strip` beside another."""
    turns = sorted([2 * math.pi * k / sides for k in range(sides)] + [strip / radius])
    rings = (0.0, 0.2 * length, 0.2 * length + 0.0254, 0.65 * length, length)
    points = [(x, radius * math.cos(a), radius * math.sin(a)) for x in rings for a in turns]
    n = len(turns)
    faces = [(i * n + k, i * n + (k + 1) % n, (i + 1) * n + (k + 1) % n, (i + 1) * n + k)
             for i in range(len(rings) - 1) for k in range(n)]
    return {"name": "rod", "points": points, "faces": faces, "smooth": True}


def needled_ball() -> dict:
    """`holed_ball` with a second ring of corners 0.02 mm under its fourth."""
    ball = holed_ball()
    at, n = 1 + 3 * 24, len(ball["points"])
    ball["points"] += [(x, y, z - 2e-5) for x, y, z in ball["points"][at:at + 24]]
    below = {at + j: n + j for j in range(24)}
    ball["faces"] = [tuple(below.get(v, v) for v in f) if min(f) >= at else f
                     for f in ball["faces"]]
    ball["faces"] += [(at + j, n + j, n + (j + 1) % 24, at + (j + 1) % 24) for j in range(24)]
    return ball


def no_area_sheet(strip: float = 2.5e-4) -> dict:
    """`needled_sheet` with a fifth corner at the middle of the strip's long edge and a triangle
    of the three corners on that edge: it has no area, as one the cut could not mend."""
    sheet = needled_sheet(strip=strip)
    sheet["points"] = [*sheet["points"], (0.5, strip, 0.0)]
    sheet["faces"] = [(0, 1, 2), (0, 2, 3), (3, 2, 6), (3, 6, 5), (6, 2, 4), (6, 4, 5)]
    return sheet


def slit_sheet(gap: float = 1e-3, strip: float = 5e-4) -> dict:
    """A flat sheet shaped as a C: two arms 1 m long and 0.1 m wide, joined at one end, with a
    slit `gap` wide between them, and along the slit a strip `strip` wide on one arm. The
    strip's sharp corners are `strip` radians: a solver that lays it fatter closes the slit."""
    xs, ys = (-0.05, 0.0, 1.0), (-0.1, -strip, 0.0, gap, gap + 0.1)
    points = [(x, y, 0.0) for y in ys for x in xs]
    faces = []
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            if i == 1 and ys[j] == 0.0:
                continue  # the slit
            a, b, c, d = (j * 3 + i, j * 3 + i + 1, (j + 1) * 3 + i + 1, (j + 1) * 3 + i)
            faces += [(a, b, c), (a, c, d)]
    return {"name": "slit", "points": points, "faces": faces, "smooth": False}


def test_a_flat_or_rolled_region_with_needles_is_kept(tmp_path):
    # Blender's solver turns a corner under 0.001 radians into 0.001, so it lays each strip up to
    # nine times its width, and the region stretches or folds round it.
    regions = unwrap_regions_of(tmp_path, needled_sheet(), needled_rod())
    assert regions == ["REGIONS sheet: disk 1", "REGIONS rod: tube 1"], regions


def test_a_face_wound_against_its_neighbours_is_not_laid_over_them(tmp_path):
    # The needled sheet with one more triangle on its long edge, smooth so that the triangle stays
    # in the sheet's region, once wound as the sheet is and once the other way. Laid by its own
    # winding, the second would lie on the sheet with no area negative and no crossing.
    sheets = []
    for name, leaf in (("right", (5, 4, 6)), ("wrong", (5, 6, 4))):
        sheet = needled_sheet()
        sheet["points"] = [*sheet["points"], (0.5, sheet["points"][4][1] + 0.05, 0.0)]
        sheets.append({**sheet, "name": name, "smooth": True, "faces": [*sheet["faces"], leaf]})
    regions = unwrap_regions_of(tmp_path, *sheets)
    assert regions == ["REGIONS right: disk 1",
                       "REGIONS wrong: fallback: the disk unwrap has a fold 1"], regions


def test_a_ball_with_needles_still_falls_back_on_stretch(tmp_path):
    # No order of its polygons lays a ball flat: the same test refuses the unrolled region.
    regions = unwrap_regions_of(tmp_path, needled_ball())
    assert regions == ["REGIONS ball: fallback: the disk unwrap has stretch 1"], regions


def test_a_needle_beside_a_triangle_of_no_area_is_kept(tmp_path):
    # A triangle of three corners on one line has no plane of its own to be laid in.
    regions = unwrap_regions_of(tmp_path, no_area_sheet())
    assert regions == ["REGIONS sheet: disk 1"], regions


def test_a_needle_that_makes_the_outline_cross_is_kept(tmp_path):
    # Laid fatter than it is, the strip closes the slit: the outline crosses, with the stretch
    # still within the limit.
    regions = unwrap_regions_of(tmp_path, slit_sheet())
    assert regions == ["REGIONS slit: disk 1"], regions


def two_holed_slab(half: float = 0.004) -> dict:
    """A smooth slab 5 by 3 cells of 0.1 m, `half` thick each way, with two square holes through
    it (cells (1, 1) and (3, 1)): a closed surface with two handles, Euler characteristic -2."""
    holes = {(1, 1), (3, 1)}
    cells = [(i, j) for i in range(5) for j in range(3) if (i, j) not in holes]
    points = ([(0.1 * i, 0.1 * j, half) for j in range(4) for i in range(6)]
              + [(0.1 * i, 0.1 * j, -half) for j in range(4) for i in range(6)])

    def at(i: int, j: int, low: bool = False) -> int:
        return j * 6 + i + (24 if low else 0)

    top = [(at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)) for i, j in cells]
    faces = top + [tuple(f + 24 for f in reversed(t)) for t in top]
    edges = {(t[k], t[(k + 1) % 4]) for t in top for k in range(4)}
    faces += [(b, a, a + 24, b + 24) for a, b in edges if (b, a) not in edges]  # the walls
    return {"name": "pretzel", "points": points, "faces": faces, "smooth": True}


def test_a_two_holed_torus_still_falls_back(tmp_path):
    regions = unwrap_regions_of(tmp_path, two_holed_slab())
    assert regions == ["REGIONS pretzel: fallback: 0 border loops, Euler characteristic -2 1"], \
        regions


CLOTH = Path(__file__).resolve().parents[1] / "fixtures" / "cloth"
# CHOICE: shipped texels a metre at the piece's nearest view. 256 is the density the upholstery
# fixture's stage asks for (`test/fixtures/upholstery/stage.json`): the piped armchair these cords
# are made for. At 128 and at 512 the cords read the same verdicts and spreads: their faces are
# under a texel wide at all three, so their edges alone judge them.
CORD_TEXELS = 256


def fixture_values(source: Path, names: tuple[str, ...], scope: dict) -> dict:
    """The values the module-level assignments of `names` in `source` give, read without running
    the file (a fixture's Blender script imports bpy, which pytest has not). Each assignment is
    evaluated in file order, in `scope` plus the names read before it. A name the file no longer
    assigns fails the test, so the file stays the one home of each value."""
    tree = ast.parse(source.read_text(), filename=str(source))
    found = dict(scope)
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id in names):
            code = compile(ast.Expression(node.value), str(source), "eval")
            found[node.targets[0].id] = eval(code, {"__builtins__": {}}, found)
    missing = [n for n in names if n not in found]
    assert not missing, f"{source.name} no longer assigns {missing}"
    return {n: found[n] for n in names}


def cloth_cords() -> list[dict]:
    """The cloth fixture's cushion cords and pillow cord, cut from the sizes and view its own
    Blender script holds (`cloth_build.py`: MM, CUSHION, PILLOW, VIEW), as meshes for
    `unwrap_regions_of`."""
    got = fixture_values(CLOTH / "cloth_build.py", ("MM", "CUSHION", "PILLOW", "VIEW"),
                         {"View": View})
    style = load_style(CLOTH / "style.json")
    sight = Sight(view_floor(got["VIEW"], style.units_per_metre), style.crease_deg)
    cords = [("cushion", cloth.box_cushion(**got["CUSHION"], sight=sight).piping),
             ("pillow", cloth.knife_pillow(**got["PILLOW"], sight=sight).piping)]
    return [{"name": name, "points": cord.verts.tolist(), "faces": cord.faces, "smooth": True}
            for name, cord in cords]


def cloth_px_per_unit(texels_per_m: float) -> float:
    """`texels_per_m` at the cloth fixture's nearest view, in pixels a pack unit at the doubled
    size (`bake.plan_bake`)."""
    view = fixture_values(CLOTH / "cloth_build.py", ("VIEW",), {"View": View})["VIEW"]
    return 2 * texels_per_m / view.nearest_m / load_style(CLOTH / "style.json").units_per_metre


def test_a_cord_is_a_torus_and_unrolls_whole(tmp_path):
    # A piping cord is a closed ring of tube: no border, Euler characteristic 0. Cut once round
    # it and once along it, it opens into one strip, so its own unwrap is kept.
    regions = unwrap_regions_of(tmp_path, *cloth_cords(),
                                px_per_unit=cloth_px_per_unit(CORD_TEXELS))
    assert regions == ["REGIONS cushion: torus 2", "REGIONS pillow: torus 1"], regions


TORUS_SCRIPT = """
import json
import math
from pathlib import Path

import bmesh
import numpy as np

from model_kit.blender import runner

source, cases = runner.script_args()
code = Path(source).read_text().rstrip()
assert code.endswith("main()")
ns = {"__name__": "bake_render_under_test", "__file__": source}
exec(compile(code[: -len("main()")], source, "exec"), ns)

RINGS, SIDES = 24, 12  # quads along the ring, and round the cord
out = {}
for name, case in json.loads(cases).items():
    bm = bmesh.new()
    vs = []
    for i in range(RINGS):
        a = 2 * math.pi * i / RINGS
        for k in range(SIDES):
            b = 2 * math.pi * k / SIDES
            r = 0.2 + 0.03 * math.cos(b)
            vs.append(bm.verts.new((r * math.cos(a), r * math.sin(a), 0.03 * math.sin(b))))
    at = lambda i, k: vs[(i % RINGS) * SIDES + k % SIDES]
    for i in range(RINGS):
        for k in range(SIDES):
            bm.faces.new([at(i, k), at(i + 1, k), at(i + 1, k + 1), at(i, k + 1)])
    for seq in (bm.verts, bm.edges, bm.faces):  # new elements carry no index until this
        seq.index_update()
    bm.faces.ensure_lookup_table()
    seen = np.ones(len(bm.faces), dtype=bool)
    for f in bm.faces:  # faces are made ring by ring
        i, k = divmod(f.index, SIDES)
        if i in case["unseen_rings"] or k in case["unseen_sides"]:
            seen[f.index] = False
    # each seen face shows one: the cut keeps to the unseen faces, which show nothing
    region, shapes, cuts = ns["smooth_regions"](bm, seen, lambda f: np.ones(len(f)))
    bm.edges.ensure_lookup_table()
    cut = {bm.edges[e] for e in cuts[0]}
    # the cut graph's Euler characteristic, and the faces joined across uncut edges
    ends = {v for e in cut for v in e.verts}
    parent = list(range(len(bm.faces)))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for e in bm.edges:
        if e not in cut:
            f, g = e.link_faces
            parent[find(f.index)] = find(g.index)
    out[name] = {"shapes": shapes,
                 "seen_beside_cut": sum(int(seen[f.index]) for e in cut for f in e.link_faces),
                 "cut_euler": len(ends) - len(cut),
                 "pieces": len({find(f.index) for f in bm.faces})}
    bm.free()
print("TORUS " + json.dumps(out), flush=True)
runner.done()
"""
TORUS_CASES = {
    "all_seen": {"unseen_rings": [], "unseen_sides": []},
    # two bands two faces wide, one round the cord and one along it, away from vertex 0: the
    # only loops that border no seen face run down their middles
    "banded": {"unseen_rings": [9, 10], "unseen_sides": [5, 6]},
}


@pytest.fixture(scope="module")
def torus_cuts(tmp_path_factory) -> dict:
    """`smooth_regions` on a smooth torus for each case of `TORUS_CASES`, run once in Blender."""
    script = tmp_path_factory.mktemp("torus") / "cuts.py"
    script.write_text(TORUS_SCRIPT)
    result = runner.run_blender(script, [str(bake.SCRIPT), json.dumps(TORUS_CASES)],
                                timeout=HANG)
    assert result.ok, result.log[-2000:]
    line = next(ln for ln in result.log.splitlines() if ln.startswith("TORUS "))
    return json.loads(line[len("TORUS "):])


def test_a_torus_cut_opens_it_into_one_disk(torus_cuts):
    # Two loops from one vertex: a graph of Euler characteristic -1. With the faces still joined
    # into one piece across the edges it leaves, the torus (Euler characteristic 0) is cut into
    # a surface of Euler characteristic 0 - (-1) = 1: a disk.
    for case in torus_cuts.values():
        assert case["shapes"] == ["torus"]
        assert (case["cut_euler"], case["pieces"]) == (-1, 1), case


def test_a_torus_is_cut_where_no_camera_looks(torus_cuts):
    banded = torus_cuts["banded"]
    assert banded["shapes"] == ["torus"] and banded["seen_beside_cut"] == 0, banded


ARM = Path(__file__).resolve().parents[1] / "fixtures" / "upholstery"


def test_the_rolled_arm_keeps_its_roll(tmp_path, capsys):
    # The rule reads the roll's UV length per world length, along its loop triangles' edges and
    # across those a shipped texel high or more, as spreading 1.6487, under the limit of 2.459;
    # its area spread, 2.515, is over it. The unwrap is judged by length, so the roll stays one
    # disk. Samples are few: the regions are decided before the bake.
    spec = importlib.util.spec_from_file_location("upholstery_fixture_build", ARM / "build.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.build(tmp_path)
    stage = json.loads((ARM / "stage.json").read_text())
    stage["samples"] = 4
    (tmp_path / "stage.json").write_text(json.dumps(stage))
    capsys.readouterr()
    bake.run_bake(bake.plan_bake(tmp_path / "scene", tmp_path / "stage.json"), replace=False,
                  timeout=HANG)
    regions = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("REGIONS arm/")]
    assert regions == ["REGIONS arm/arm: disk 3; tube 1; unseen 4"], regions
