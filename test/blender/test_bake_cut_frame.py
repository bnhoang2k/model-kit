"""The contact cut places each new corner on the plane of the polygon it cuts, whatever corners a
neighbour's cut gave that polygon first (`bake_cut.plane_frame`), and joins a region to its
neighbour only when it is thinner than the tolerance.

The cut works in a 2D frame of each polygon and lifts each new point back by `o + u x + v y`. A
frame read from the polygon's first edge tilts with that edge when a neighbour's cut has made it a
short piece whose corner float32 rounded a hair off the plane: every new point then lies off the
plane in proportion to its distance from `o`. On a table lamp's shade this lifted the hidden
strips under its bindings tens of micrometres off the shade, past the weld tolerance, so the keep
test found them not held and undid the cut. The sliver join once took any region whose area was
small beside the whole polygon's perimeter: the hidden tip of each gore under the shade's top tape
(110 um wide) and a drawing pin's 2 mm footprint on a desk quad were joined to the seen piece, and
kept texels under the part that hides them.

Four scenes, each cut by `cut_and_see` with a stand-in for the cameras (`cut_frame_probe.py`):
`bound_shade`, the table lamp bar's faceted shade with its two bindings (`bake_fixtures.BOUND_SHADE`),
and `tilted_desk`, a drafting table's slanted top of two quads with a straightedge lying across
their shared edge, its far edge 0.5 mm from the top so that the second quad's first edge becomes a
0.5 mm piece, and a drawing pin standing on the first quad. `far_desk` is that desk 17 m from the
origin and `small_far_desk` the desk at 1/20 of its size 4.5 m from it: there a float32 step
outgrows the weld tolerance, and the keep test (`bake_cut.Surfaces.held`) holds each hidden piece
only because it allows what float32 storage can move the points it compares.

The finish (`bake_cut.triangulate_cdt`) triangulates a polygon only when its triangles cover it.

A corner the cut places lies on its polygon's plane, computed in float64, and only float32 storage
moves it: each coordinate by at most half a unit in the last place, `FLOAT32_EPS / 2 x |c|`, so the
corner by at most `FLOAT32_EPS / 2 x |p|`, `p` its place. The test holds each new corner to that bound
from the plane of the nearest polygon of the part before the cut.
"""

import itertools
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest
from bake_fixtures import BOUND_SHADE
from run_limits import HANG

from model_kit.blender import runner
from model_kit.core.tolerances import FLOAT32_EPS

pytestmark = pytest.mark.blender

PROBE = Path(__file__).resolve().parent / "cut_frame_probe.py"


def lathe(profile, segs, offset, closed) -> tuple[list, list]:
    """A lathe part's corners and triangles, as the table lamp bar's pack holds them (each quad
    cut along one diagonal, as the glTF export cuts it)."""
    verts, rings = [], []
    for r, y in profile:
        rings.append(list(range(len(verts), len(verts) + segs)))
        verts += [(r * math.cos(2 * math.pi * k / segs + offset), y,
                   r * math.sin(2 * math.pi * k / segs + offset)) for k in range(segs)]
    if closed:
        rings.append(rings[0])
    faces = []
    for lo, hi in itertools.pairwise(rings):
        for k in range(segs):
            a, b, c, d = lo[k], hi[k], hi[(k + 1) % segs], lo[(k + 1) % segs]
            faces += [(a, b, c), (a, c, d)]
    return verts, faces


# CHOICE: a drafting table's top, 1.2 m by 0.8 m, slanted 17 degrees and turned 9 degrees, with a
# straightedge 0.6 m by 0.08 m by 6 mm lying across its two quads. Its far edge is 0.5 mm from the
# top edge, so the second quad's first edge (from its top corner down the shared edge) becomes a
# 0.5 mm piece once the first quad's cut splits the shared edge; the old first-edge frame then
# lifts the straightedge's far corners, 0.3 m away, past the weld tolerance. A drawing pin's head,
# 2 mm square and 1 mm thick, stands on the first quad: a region of the quad far smaller than the
# quad, and as wide as it is long.
DESK_TILT, DESK_TURN = 17.0, 9.0
DESK_AT = (0.3, 0.74, -0.2)
DESK_S, DESK_T, DESK_SPLIT = 1.2, 0.8, 0.6
RULE = ((0.3, 0.9), (0.7195, 0.7995), 0.006)
PIN = ((0.2, 0.202), (0.4, 0.402), 0.001)


# CHOICE: the same desk 17 m from the origin, about 14 of its extents (1.2 m) away: past 16 m a
# float32 coordinate steps by 2^-19 = 1.91e-6 m, over the weld tolerance (1e-6 x 1.3 m extent),
# so a keep test that allows nothing for float32 storage undoes its cuts. And the desk at 1/20 of
# its size (a top 6 cm by 4 cm, a pin 0.1 mm across), as a small part of a room stands metres
# from the origin, moved 3, 4 and 5 m along each axis in turn: from 2 m to 8 m a coordinate steps
# by 2.4e-7 m to 9.5e-7 m, 3.5 to 14 times its tolerance (1e-6 x 6.8 cm). Along z (0.96 of the
# top's normal) the rounding lifts the pieces off the desk's plane, so a proposal that allows
# nothing for float32 proposes no cut; along y (0.29) a keep test that allows nothing undoes it.
FAR_DESK_AT = (17.0, 0.74, -0.2)
SMALL_DESK = 0.05
SMALL_DESK_MOVES = [(axis, metres) for axis in "xyz" for metres in (3.0, 4.0, 5.0)]


def moved(axis: str, metres: float, base=DESK_AT) -> tuple:
    return tuple(metres if "xyz"[i] == axis else c for i, c in enumerate(base))


def desk_parts(where=DESK_AT, scale: float = 1.0) -> dict:
    tilt, turn = math.radians(DESK_TILT), math.radians(DESK_TURN)
    rx = np.array([[1, 0, 0], [0, math.cos(tilt), -math.sin(tilt)],
                   [0, math.sin(tilt), math.cos(tilt)]])
    rz = np.array([[math.cos(turn), -math.sin(turn), 0], [math.sin(turn), math.cos(turn), 0],
                   [0, 0, 1]])
    rot = rz @ rx

    def at(s, t, h=0.0):
        return tuple(float(x) for x in rot @ (scale * np.array([s, t, h])) + np.array(where))

    top = [at(0, 0), at(DESK_SPLIT, 0), at(DESK_SPLIT, DESK_T), at(0, DESK_T), at(DESK_S, 0),
           at(DESK_S, DESK_T)]
    def block(where):
        (s0, s1), (t0, t1), h = where
        return {"verts": [at(s, t, z) for z in (0.0, h)
                          for s, t in ((s0, t0), (s1, t0), (s1, t1), (s0, t1))],
                "faces": [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6),
                          (3, 0, 4, 7)]}

    return {"desk": {"verts": top, "faces": [(0, 1, 2, 3), (2, 1, 4, 5)]},
            "rule": block(RULE), "pin": block(PIN)}


def shade_parts(where=(0.0, 0.0, 0.0), scale: float = 1.0) -> dict:
    out = {}
    for name, (profile, segs, offset, closed) in BOUND_SHADE.items():
        verts, faces = lathe(profile, segs, offset, closed)
        out[name] = {"verts": [tuple(float(scale * c + w) for c, w in zip(v, where, strict=True))
                               for v in verts], "faces": faces}
    return out


# CHOICE: the shade with its bindings at a quarter of its size (10 cm), 4 m along x: a second
# piece far from the origin, of triangles, its bindings thin strips. There the rounding also
# splits binding polygons that a shade face lies across, and those cuts part no seen piece from
# a hidden one: the keep test undoes them, so not every proposed cut is kept.
FAR_SHADE_AT, FAR_SHADE = (4.0, 0.0, 0.0), 0.25


def hover_parts() -> dict:
    """A strip 1 m by 0.5 mm, slanted 30 degrees, 4 m up, and a 1 cm cube hovering 10 um over
    its middle, its bottom face parallel to the strip and across it."""
    tilt = math.radians(HOVER["tilt_deg"])
    u = np.array([math.cos(tilt), 0.0, math.sin(tilt)])  # along the strip
    v = np.array([0.0, 1.0, 0.0])  # across it
    n = np.cross(u, v)
    mid = np.array(HOVER["at"])
    half_l, half_w, side, gap = (HOVER["length"] / 2, HOVER["width"] / 2, HOVER["cube"],
                                 HOVER["gap"])

    def at(s, t, h):
        return tuple(float(x) for x in mid + s * u + t * v + h * n)

    strip = [at(-half_l, -half_w, 0), at(half_l, -half_w, 0), at(half_l, half_w, 0),
             at(-half_l, half_w, 0)]
    cube = [at(s, t, gap + h) for h in (0.0, side) for s, t in (
        (-side / 2, -side / 2), (side / 2, -side / 2), (side / 2, side / 2), (-side / 2, side / 2))]
    return {"strip": {"verts": strip, "faces": [(0, 1, 2, 3)]},
            "cube": {"verts": cube, "faces": [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5),
                                              (2, 3, 7, 6), (3, 0, 4, 7)]}}


# CHOICE: a strip 0.5 mm wide is a polygon whose plane its float32 corners hold loosely: 4 m up,
# each corner may be about 9e-7 m off, so the plane may tilt by 2 x 9e-7 / 0.5 mm and lie 2.6e-5 m
# off the true one 7 mm from the strip's middle (`bake_cut.plane_slack`). A cube 10 um over it is
# within that bound but farther than float32 blurs two points there (about 3e-6 m): the proposal
# takes it, and the keep test must undo it.
HOVER = {"at": (0.3, 4.0, -0.2), "tilt_deg": 30.0, "length": 1.0, "width": 5e-4, "cube": 0.01,
         "gap": 1e-5}

# name: (parts, the part cut, every proposed cut is kept)
SCENES = {"bound_shade": (shade_parts, "shade", True),
          "tilted_desk": (desk_parts, "desk", True),
          "far_desk": (lambda: desk_parts(FAR_DESK_AT), "desk", True),
          **{f"small_desk_{axis}{int(m)}": (
              lambda axis=axis, m=m: desk_parts(moved(axis, m), SMALL_DESK), "desk", True)
             for axis, m in SMALL_DESK_MOVES},
          "far_shade": (lambda: shade_parts(FAR_SHADE_AT, FAR_SHADE), "shade", False)}


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    """Each scene cut once: {name: what it printed}."""
    root = tmp_path_factory.mktemp("cut_frame")
    out = {}
    for name, (make, *_) in {**SCENES, "hover": (hover_parts,)}.items():
        parts = root / f"{name}.parts.json"
        parts.write_text(json.dumps(make()))
        result = root / f"{name}.out.json"
        run = runner.run_blender(PROBE, [str(parts), str(result)], timeout=HANG)
        assert run.ok, run.log[-3000:]
        out[name] = json.loads(result.read_text())
    return out


@pytest.mark.parametrize("name", list(SCENES))
def test_every_hidden_piece_is_kept(probe, name):
    """Every polygon the cut proposes has a piece under the other part, which no ray reaches, and a
    piece a ray reaches: the keep test keeps every one, and none is skipped. On the far shade some
    proposed cuts part no hidden piece from a seen one, and only those may be undone: the next
    test holds the hidden area to the area lying on the part."""
    lines = probe[name]["lines"]
    said = [m for line in lines if (m := re.fullmatch(r"CUT proposed (\d+) polygons, kept (\d+)",
                                                       line))]
    assert len(said) == 1, lines
    proposed, kept = (int(x) for x in said[0].groups())
    assert proposed > 0 and (kept == proposed if SCENES[name][2] else 0 < kept <= proposed), lines
    assert not [line for line in lines if line.startswith("CUT skipped")], lines
    assert not [line for line in lines if "changed the part's area" in line], lines


@pytest.mark.parametrize("name", list(SCENES))
def test_the_hidden_area_is_the_area_lying_on_the_part(probe, name):
    """What the cut leaves unseen on the part is the area of the other parts' faces that lie on
    it: no hidden piece is joined to a seen one. The cut may move a point by its tolerance, and a
    boundary moved by `tol` changes an area by at most `tol` times its length; the boundary runs
    along those faces' edges, no longer than the sum of their perimeters."""
    part = SCENES[name][1]
    hidden = probe[name]["hidden"][part]
    area, outline, tol = probe[name]["contact"][part]
    assert area > 0.0
    assert abs(hidden - area) <= tol * outline, (hidden, area, tol * outline, probe[name]["lines"])


@pytest.mark.parametrize("name", list(SCENES))
def test_the_cut_places_its_corners_on_the_source_polygon(probe, name):
    """Each corner the cut made lies on the plane of its polygon before the cut, to within what
    float32 storage of the corner can move it: `FLOAT32_EPS / 2 x |p|`."""
    rows = np.array(probe[name]["corners"][SCENES[name][1]], dtype=np.float64)
    assert len(rows), probe[name]["lines"]
    off, reach = rows[:, 0], rows[:, 1]
    bound = FLOAT32_EPS / 2.0 * reach
    worst = int(np.argmax(off / bound))
    assert (off <= bound).all(), (f"{int((off > bound).sum())} of {len(off)} corners off; worst "
                                  f"{off[worst]:.3g} m against {bound[worst]:.3g} m")


def test_a_face_off_the_part_is_proposed_and_undone(probe):
    """The proposal allows what float32 can move a thin polygon's plane, so it takes the cube
    hovering 10 um over the strip, and cuts the strip along it; the keep test measures points and
    finds the piece under the cube not lying against it, so it undoes the cut: the strip keeps no
    hidden area. The same holds the other way, for the cube's bottom under the strip."""
    lines = probe["hover"]["lines"]
    said = [m for line in lines if (m := re.fullmatch(r"CUT proposed (\d+) polygons, kept (\d+)",
                                                       line))]
    assert len(said) == 1, lines
    proposed, kept = (int(x) for x in said[0].groups())
    # the bound takes the hovering cube (and the strip under the cube's bottom): the case this
    # test is for
    assert proposed == 2, lines
    assert kept == 0 and not any(probe["hover"]["hidden"].values()), lines
    # nothing lies on the strip, and nothing on the cube
    assert probe["hover"]["contact"]["strip"][0] == probe["hover"]["contact"]["cube"][0] == 0.0


HELD = '''
import json
from pathlib import Path
import bpy
import numpy as np
from model_kit.blender import bake_cut, runner

out = {}
for name, parts in json.loads(Path(runner.script_args()[0]).read_text()).items():
    objs = []
    for part, (verts, faces) in parts.items():
        me = bpy.data.meshes.new(f"{name}/{part}")
        me.from_pydata(verts, [], faces)
        me.update()
        objs.append(bpy.data.objects.new(f"{name}/{part}", me))
        bpy.context.scene.collection.objects.link(objs[-1])
    bpy.context.view_layer.update()
    surfaces = bake_cut.Surfaces(objs)
    under = objs[0].name
    held = surfaces.held(under, surfaces.geo[under], np.arange(len(objs[0].data.polygons)))
    out[name] = held.tolist()
Path(runner.script_args()[1]).write_text(json.dumps(out))
runner.done()
'''
# (length, depth, turn about the vertical in degrees, where): the foot of a wall 3.048 m long on a
# floor, and a plinth 2.4 m long on another, both turned
LONG_FEET = {"wall": (3.048, 0.114, 35.0, (0.0, 0.407, -0.6)),
             "plinth": (2.4, 0.09, 20.0, (0.3, -0.2, 0.0))}


def long_foot(length: float, depth: float, turn: float, where, gap: float) -> dict:
    """A box's two foot triangles, `gap` over triangles of the floor that lie wholly under it, cut
    by a line that leaves one of them long and thin."""
    c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))

    def at(x, y, z=0.0):
        return (where[0] + c * x - s * y, where[1] + s * x + c * y, where[2] + z)

    a, b = length / 2, depth / 2
    split = -0.45 * length  # where the floor's own edge crosses the foot's front line
    floor = [at(-a, -b), at(split, -b), at(a, -b), at(a, b), at(-a, b)]
    foot = [at(-a, -b, gap), at(a, -b, gap), at(a, b, gap), at(-a, b, gap)]
    return {"floor": (floor, [(0, 1, 4), (1, 3, 4), (1, 2, 3)]),
            "foot": (foot, [(0, 2, 1), (0, 3, 2)])}


def test_a_floor_under_a_long_thin_foot_is_held(tmp_path):
    """Every triangle of a floor that lies under a long thin foot lies against it, and none does
    when the foot stands 20 um clear of the floor. Blender's float32 nearest-point search puts
    the foot's surface up to 1e-5 m from a point on it, over the 3e-6 m a triangle may be off."""
    scenes = {f"{name} {gap}": long_foot(*spec, gap) for name, spec in LONG_FEET.items()
              for gap in (0.0, 2e-5)}
    (tmp_path / "held.py").write_text(HELD)
    (tmp_path / "in.json").write_text(json.dumps(scenes))
    run = runner.run_blender(tmp_path / "held.py", [str(tmp_path / "in.json"),
                                                   str(tmp_path / "out.json")], timeout=HANG)
    assert run.ok, run.log[-3000:]
    out = json.loads((tmp_path / "out.json").read_text())
    assert out == {name: [name.endswith(" 0.0")] * 3 for name in scenes}


FINISH = '''
import itertools
import json
from pathlib import Path
import bmesh
from mathutils import Vector
from model_kit.blender import bake_cut, runner

out = {}
for name, pts in json.loads(Path(runner.script_args()[0]).read_text()).items():
    bm = bmesh.new()
    nl = bm.loops.layers.float_vector.new("n")
    corners = [bm.verts.new((x, y, 0.3)) for x, y in pts]
    face = bm.faces.new(corners)
    if name == "pentagon_filled":  # other faces already fill each triangle it could need
        for three in itertools.combinations(corners, 3):
            bm.faces.new(three)
    for loop in face.loops:
        loop[nl] = Vector((0.0, 0.0, 1.0))
    bm.faces.index_update()
    _, whole = bake_cut.triangulate_cdt(bm, [face], nl)
    out[name] = {"whole": whole, "corners": [len(f.verts) for f in bm.faces],
                 "area": sum(f.calc_area() for f in bm.faces)}
Path(runner.script_args()[1]).write_text(json.dumps(out))
runner.done()
'''
# CHOICE: a U whose outline runs back along its own bottom line (a constrained Delaunay
# triangulation of it leaves a hole), and a plain pentagon, a 2 m square with a corner on its top.
OUTLINES = {"u_on_one_line": [(0, 0), (3, 0), (3, 2), (2, 2), (2, 0), (1, 0), (1, 2), (0, 2)],
            "pentagon": [(0, 0), (2, 0), (2, 2), (1, 2), (0, 2)],
            "pentagon_filled": [(0, 0), (2, 0), (2, 2), (1, 2), (0, 2)],
            "on_one_line": [(0, 0), (1, 0), (2, 0), (3, 0)]}


def test_the_finish_keeps_whole_a_polygon_its_triangles_do_not_cover(tmp_path):
    """The finish triangulates a polygon only when its triangles cover it: the U, whose
    triangulation covers half of it, stays whole and is named; the pentagon is triangulated."""
    script, outlines, result = (tmp_path / "finish.py", tmp_path / "outlines.json",
                                tmp_path / "out.json")
    script.write_text(FINISH)
    outlines.write_text(json.dumps(OUTLINES))
    run = runner.run_blender(script, [str(outlines), str(result)], timeout=HANG)
    assert run.ok, run.log[-3000:]
    out = json.loads(result.read_text())
    u = out["u_on_one_line"]
    assert u["corners"] == [8] and len(u["whole"]) == 1, u
    index, covered, area = u["whole"][0]
    assert index == 0 and covered < area and area == pytest.approx(4.0), u
    plain = out["pentagon"]
    assert plain["whole"] == [] and plain["corners"] == [3, 3, 3], plain
    assert plain["area"] == pytest.approx(4.0), plain
    # A polygon that cannot be triangulated is named and kept, never dropped: one whose triangles
    # other faces already fill, and one with no plane.
    filled = out["pentagon_filled"]
    assert filled["corners"][0] == 5 and filled["whole"] == [[0, 0.0, pytest.approx(4.0)]], filled
    flat = out["on_one_line"]
    assert flat["corners"] == [4] and [w[0] for w in flat["whole"]] == [0], flat


CUT = '''
import json
from pathlib import Path
import bpy
import numpy as np
from model_kit.blender import bake_cut, runner

lines = []
runner.report = lines.append
out = {}
for name, case in json.loads(Path(runner.script_args()[0]).read_text()).items():
    me = bpy.data.meshes.new(name)
    me.from_pydata(case["verts"], [], case["faces"])
    me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.update()
    line = [(np.array(p, float), np.array(q, float)) for p, q in case["segments"]]
    lines.clear()
    before = [len(p.vertices) for p in me.polygons], sum(p.area for p in me.polygons)
    # `near` gives each polygon only the segments that pass it, as `contact_segments` does
    near = case.get("near")
    cut, _, _ = bake_cut.cut_faces(
        ob, {i: line if near is None else [line[k] for k in near[i]]
             for i in range(len(me.polygons))}, None)
    out[name] = {"cut": cut, "corners": [before[0], [len(p.vertices) for p in me.polygons]],
                 "area": [before[1], sum(p.area for p in me.polygons)], "said": list(lines)}
Path(runner.script_args()[1]).write_text(json.dumps(out))
runner.done()
'''
# CHOICE: two outlines that run back along their own bottom line, a U and a comb of three legs,
# each cut across its first leg from every first corner; a plain square, cut the same way; and two
# cards of two faces, one a side, cut along one line on both: a square and a hexagon, each with
# the two faces on the same corners and with corners of their own.
LEGS = {"u": [(0, 0), (3, 0), (3, 2), (2, 2), (2, 0), (1, 0), (1, 2), (0, 2)],
        "three_legs": [(0, 0), (5, 0), (5, 2), (4, 2), (4, 0), (3, 0), (3, 2), (2, 2), (2, 0),
                       (1, 0), (1, 2), (0, 2)]}
CARDS = {"card": [(0.0, 0.0), (0.4, 0.0), (0.4, 0.3), (0.0, 0.3)],
         "hex_card": [(0.3 * math.cos(k * math.pi / 3), 0.3 * math.sin(k * math.pi / 3))
                      for k in range(6)]}


def card(outline, shared: bool) -> dict:
    n = len(outline)
    verts = [(x, y, 0.0) for x, y in outline]
    back = list(range(n))[::-1] if shared else [n + k for k in range(n)][::-1]
    return {"verts": verts if shared else verts + verts, "faces": [list(range(n)), back],
            "segments": [((0.13, -1.0, 0.0), (0.13, 1.0, 0.0))]}


# CHOICE: a right triangle with 1 cm legs, 16 m and 64 m from its own origin, tilted and cut once
# across: there float32 moves a new corner farther than the weld tolerance (1e-8 m for this part),
# so its area changes by more than the tolerance alone allows, with nothing lost.
FAR = (16.0, 64.0)
FAR_TURNS = (0.3, 1.1, 1.9, 2.7)


def far_triangle(far: float, turn: float) -> dict:
    c, s = math.cos(turn), math.sin(turn)
    spin = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    lean = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    at = far * np.array([2.0, -1.0, 2.0]) / 3.0

    def put(x, y):
        return (spin @ lean @ np.array([x, y, 0.0]) + at).tolist()

    return {"verts": [put(0, 0), put(0.01, 0), put(0, 0.01)], "faces": [[0, 1, 2]],
            "segments": [(put(0.0033, -0.01), put(0.0033, 0.02))]}


def far_cases() -> dict:
    return {f"far_{int(far)}_{k}": far_triangle(far, turn)
            for far in FAR for k, turn in enumerate(FAR_TURNS)}


# CHOICE: the square card again, its two sides on shared corners, in one mesh with a floor of 10 by
# 10 quads 2 m on a side, every one of them cut: the card loses 0.04 m2, under the 0.05 m2 or so
# that all those cuts together could move an area of 400 m2.
def card_on_a_floor() -> dict:
    cells, size = 10, 2.0
    verts = [(i * size, j * size, 0.0) for j in range(cells + 1) for i in range(cells + 1)]
    faces = [(k, k + 1, k + cells + 2, k + cells + 1)
             for j in range(cells) for k in [j * (cells + 1) + i for i in range(cells)]]
    n = len(verts)
    verts += [(1.0, 1.0, 0.5), (1.2, 1.0, 0.5), (1.2, 1.2, 0.5), (1.0, 1.2, 0.5)]
    faces += [(n, n + 1, n + 2, n + 3), (n + 3, n + 2, n + 1, n)]
    segments = [((i * size + 0.3, -1.0, 0.0), (i * size + 0.3, cells * size + 1.0, 0.0))
                for i in range(cells)] + [((1.07, 0.0, 0.5), (1.07, 2.0, 0.5))]
    near = [[i] for _ in range(cells) for i in range(cells)] + [[cells], [cells]]
    return {"verts": verts, "faces": faces, "segments": segments, "near": near}


# CHOICE: one quad 0.2 m on a side with a corner 5 mm up, as cloth or a swept profile has, cut
# across its middle. The pieces lie on the quad's mean plane, so their areas do not add up to the
# quad's, with nothing lost.
WARPED = {"verts": [(0.0, 0.0, 0.0), (0.2, 0.0, 0.0), (0.2, 0.2, 0.005), (0.0, 0.2, 0.0)],
          "faces": [[0, 1, 2, 3]], "segments": [((0.1, -1.0, 0.0), (0.1, 1.0, 0.0))]}


# Three polygons of hung cloth and the cuts on two of them, as measured on a curtain, in the part's
# own frame: the last is a sliver 5 mm wide, whose edge the other cut splits first. The cut leaves
# its top piece wound the other way, and its two pieces still cover it. The loose vertex gives the
# mesh the part's extent, which sets the weld tolerance.
CLOTH_VERTS = [
    (-0.816522479057312, -0.13059331476688385, 1.8768999576568604),
    (-0.8118863701820374, -0.13202010095119476, 1.8768999576568604),
    (-0.8070611357688904, -0.13250553607940674, 1.8768999576568604),
    (-0.8087009191513062, -0.13047237694263458, 2.4992001056671143),
    (-0.8038721084594727, -0.1309402585029602, 2.4992001056671143),
    (-0.8087009191513062, -0.13047237694263458, 2.4992001056671143 - 2.4892001058906317)]
CLOTH_CUTS = [
    ((-0.8087659478187561, -0.13049234449863434, 2.4791998863220215),
     (-0.8039746284484863, -0.13095420598983765, 2.4791998863220215)),
    ((-0.8039746284484863, -0.13095420598983765, 2.4791998863220215),
     (-0.8038721084594727, -0.13090389966964722, 2.4992363452911377)),
    ((-0.8038721084594727, -0.13090389966964722, 2.4992363452911377),
     (-0.8087659478187561, -0.13049234449863434, 2.4791998863220215)),
    ((-0.8087659478187561, -0.13049234449863434, 2.4791998863220215),
     (-0.8039746284484863, -0.13095420598983765, 2.4791998863220215)),
    ((-0.8039746284484863, -0.13095420598983765, 2.4791998863220215),
     (-0.8038721084594727, -0.13090389966964722, 2.4992363452911377)),
    ((-0.8038721084594727, -0.13090389966964722, 2.4992363452911377),
     (-0.808759331703186, -0.13042393326759338, 2.4992363452911377)),
    ((-0.808759331703186, -0.13042393326759338, 2.4992363452911377),
     (-0.8087659478187561, -0.13049234449863434, 2.4791998863220215))]
CLOTH = {"verts": CLOTH_VERTS, "faces": [[3, 1, 0], [4, 2, 1], [3, 4, 1]], "segments": CLOTH_CUTS,
         "near": [[], [0, 1, 2], [3, 4, 5, 6]]}


def leg_cases() -> dict:
    """Each outline from every first corner, and the square, cut along y = 1 m."""
    def case(points, wide):
        return {"verts": [(x, y, 0.3) for x, y in points], "faces": [list(range(len(points)))],
                "segments": [((0.0, 1.0, 0.3), (wide, 1.0, 0.3))]}
    out = {f"{name}_{turn}": case(pts[turn:] + pts[:turn], 1.0)
           for name, pts in LEGS.items() for turn in range(len(pts))}
    return {**out, "square": case([(0, 0), (2, 0), (2, 2), (0, 2)], 2.0)}


@pytest.fixture(scope="module")
def cuts(tmp_path_factory):
    """Each made outline and card cut once by `cut_faces`: {name: what it left and said}."""
    root = tmp_path_factory.mktemp("cut_faces")
    cases = {**leg_cases(), **far_cases(), **{f"{name}_{kind}": card(outline, kind == "shared")
                               for name, outline in CARDS.items() for kind in ("shared", "own")},
             "floor_card": card_on_a_floor(), "warped": WARPED, "cloth": CLOTH}
    (root / "cut.py").write_text(CUT)
    (root / "in.json").write_text(json.dumps(cases))
    run = runner.run_blender(root / "cut.py", [str(root / "in.json"), str(root / "out.json")],
                             timeout=HANG)
    assert run.ok, run.log[-3000:]
    return json.loads((root / "out.json").read_text())


def test_a_cut_that_cannot_part_an_outline_on_one_line_names_it(cuts):
    """The triangulation's flood can start outside an outline that runs along one line twice and
    own no triangle of it: the polygon stays whole, and the cut says so from every first corner.
    A square cut the same way is cut, and nothing is said."""
    square = cuts["square"]
    assert square["cut"] == 1 and square["said"] == [], square
    outlines = [name for name in leg_cases() if name != "square"]
    for name in outlines:
        got = cuts[name]
        assert got["cut"] == 0 and got["corners"][0] == got["corners"][1], (name, got)
    silent = [name for name in outlines if [line.split(":")[0] for line in cuts[name]["said"]]
              != [f"CUT skipped {name} polygon 0"]]
    assert not silent, {name: cuts[name]["said"] for name in silent}


def lost_by_the_lines(got: dict, name: str) -> float:
    """The area that the `changed polygon` lines say was lost, in all; every line must be one."""
    said = [re.fullmatch(rf"CUT {name}: the cut changed polygon (\d+)'s area from (\S+) to (\S+)",
                         line) for line in got["said"]]
    assert said and all(said), got
    assert len({m[1] for m in said}) == len(said), got
    return sum(float(m[2]) - float(m[3]) for m in said)


def test_a_cut_that_loses_area_says_so(cuts):
    """Two faces on the same corners, cut along one line, come out of the join as one set of
    pieces: half the card is gone, which no test of the pieces as planned can see. The faces each
    polygon still holds say so. With corners of its own on each side, the card keeps both and
    nothing is said."""
    for name in CARDS:
        lost, kept = cuts[f"{name}_shared"], cuts[f"{name}_own"]
        assert lost["area"][1] == pytest.approx(lost["area"][0] / 2), lost
        assert lost_by_the_lines(lost, f"{name}_shared") == pytest.approx(
            lost["area"][0] - lost["area"][1], rel=1e-5), lost
        assert kept["cut"] == 2 and kept["said"] == [], kept
        assert kept["area"][1] == pytest.approx(kept["area"][0]), kept


def test_a_loss_is_named_however_many_polygons_were_cut_beside_it(cuts):
    """Each polygon is held to its own bound. Held to one bound for the whole part, the floor's
    hundred cuts would excuse the card."""
    got = cuts["floor_card"]
    assert got["cut"] == 102, got["cut"]
    assert lost_by_the_lines(got, "floor_card") == pytest.approx(0.04, rel=1e-3), got["said"]


def test_a_warped_polygon_is_cut_with_no_line(cuts):
    """Its pieces lie on its mean plane, so their areas do not add up to its own; seen along its
    normal it covers what it did, and nothing was lost."""
    got = cuts["warped"]
    assert got["cut"] == 1 and got["said"] == [], got


def test_a_piece_wound_the_other_way_is_no_loss(cuts):
    """The line is about surface lost or doubled, so a piece counts for its size however it is
    wound: counted by its winding, this sliver reads 13 % or 6 % short."""
    got = cuts["cloth"]
    assert got["cut"] == 2 and got["said"] == [], got


def test_a_cut_far_from_the_origin_loses_nothing(cuts):
    """The corners a cut adds are stored in float32, which far from the origin moves them past
    the weld tolerance: the area then differs a little, and that is no loss."""
    for name in far_cases():
        assert cuts[name]["cut"] == 1 and cuts[name]["said"] == [], (name, cuts[name])
