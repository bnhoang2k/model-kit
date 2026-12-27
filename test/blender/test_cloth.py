"""Cloth goods in Blender (`blender.cloth`): sewn parts and a draped, fringed throw."""

import json
from pathlib import Path

import pytest
from run_limits import HANG

from model_kit.blender.runner import run_blender

pytestmark = pytest.mark.blender

PRELUDE = '''
import json, math
import bpy, numpy as np
from model_kit.blender import build, cloth, runner
from model_kit.core import cloth as cut, geom
from model_kit.core.sight import Sight

build.reset()
MATS = build.slots({"Wood": (0.4, 0.3, 0.2), "Canvas": (0.8, 0.7, 0.6), "Pipe": (0.7, 0.6, 0.5),
                    "Wool": (0.5, 0.2, 0.1), "Yarn": (0.7, 0.4, 0.2)})
ROOT = build.piece("Seat")
SIGHT = Sight(1.08 * math.tan(math.radians(1 / 60)), 35.0)

def tris(ob):
    """The object's triangles as evaluated (a bevel modifier applied), in the piece frame."""
    ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
    me = ev.to_mesh()
    me.calc_loop_triangles()
    mw = ROOT.matrix_world.inverted() @ ob.matrix_world
    v = np.array([build.G3(mw @ p.co) for p in me.vertices])
    out = np.array([[v[i] for i in t.vertices] for t in me.loop_triangles])
    ev.to_mesh_clear()
    return out

def uv_area_ratio(ob, skip_rim=False):
    me = ob.data
    me.calc_loop_triangles()
    uv = me.uv_layers["UVMap"].data
    real = flat = 0.0
    for t in me.loop_triangles:
        p = [np.array(me.vertices[i].co) for i in t.vertices]
        real += 0.5 * np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0]))
        q = [np.array(uv[li].uv) for li in t.loops]
        d1, d2 = q[1] - q[0], q[2] - q[0]
        a_real = 0.5 * np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0]))
        a_flat = 0.5 * abs(d1[0] * d2[1] - d1[1] * d2[0])
        if skip_rim and a_flat < 0.01 * a_real:  # the rim: its UV is the hem line itself
            real -= a_real
            continue
        flat += a_flat
    return flat / real

def show(**kw):
    print("RESULT " + json.dumps(kw, default=float))
'''


def _run(tmp_path: Path, body: str) -> dict:
    script = tmp_path / "script.py"
    script.write_text(PRELUDE + body + "\nrunner.done()\n")
    result = run_blender(script, [], timeout=HANG)
    assert "Traceback" not in result.log, result.log[-4000:]
    assert result.ok, result.log[-4000:]
    lines = [ln for ln in result.log.splitlines() if ln.startswith("RESULT ")]
    assert len(lines) == 1, result.log[-4000:]
    return json.loads(lines[0][len("RESULT "):])


SEWN = """
mats = {"face": MATS["Canvas"], "band": MATS["Canvas"], "piping": MATS["Pipe"]}
base = build.slab("base", -0.4, 0.4, 0.0, 0.3, -0.4, 0.4, MATS["Wood"], ROOT, crisp=True,
                  props={"listed": "b", "group": "b", "shape": "box"})
c = cloth.box_cushion("cushion", ROOT, mats, width=0.56, depth=0.56, height=0.10, corner=0.04,
                      crown=0.015, crown_bottom=0.012, pinch=0.008, piping=0.0015, sight=SIGHT,
                      pose=cut.pose((0.0, 0.3, 0.0)), listed="c", on="base")
p = cloth.knife_pillow("pillow", ROOT, {"face": MATS["Canvas"], "piping": MATS["Pipe"]},
                       width=0.4, height=0.4, thick=0.12, waist=0.02, corner=0.025,
                       piping=0.0015, sight=SIGHT, pose=cut.pose((0.0, 0.6, 0.0), yaw_deg=20),
                       listed="p", on="cushion")
out = {}
for ob in (c, p):
    t = tris(ob)
    out[ob.name] = {
        "props": {k: ob.get(k) for k in ("listed", "group", "shape", "on")},
        "mats": [m.name for m in ob.data.materials],
        "regions": sorted({poly.material_index for poly in ob.data.polygons}),
        "closed": geom.is_closed(t), "volume": geom.signed_volume(t),
        "uv": uv_area_ratio(ob), "low": float(t[..., 1].min())}
show(**out)
"""


def test_sewn_parts(tmp_path):
    r = _run(tmp_path, SEWN)
    assert sorted(r) == ["Seat/cushion", "Seat/pillow"]  # a cover and its cords are one part
    body = r["Seat/cushion"]
    assert body["props"] == {"listed": "c", "group": "c", "shape": "box", "on": "base"}
    assert body["mats"] == ["Canvas", "Canvas", "Pipe"] and body["regions"] == [0, 1, 2]
    assert r["Seat/pillow"]["props"]["on"] == "cushion"
    assert r["Seat/pillow"]["mats"] == ["Canvas", "Pipe"]
    for part in r.values():
        assert part["closed"] and part["volume"] > 0
        assert part["uv"] == pytest.approx(1.0, abs=0.03)  # core's area tolerance
    assert body["low"] == pytest.approx(0.3, abs=1e-6)  # its bottom on the base's top


# A small throw over a rounded block, twice, with a fringe on both ends.
DRAPE = """
arm = build.slab("arm", -0.07, 0.07, 0.0, 0.62, -0.25, 0.25, MATS["Wood"], ROOT, r=0.02, seg=4,
                 props={"listed": "a", "group": "a", "shape": "box"})
runs = []
for name in ("throw_a", "throw_b"):
    d = cloth.drape(name, ROOT, MATS["Wool"], size=(0.50, 0.20), thickness=0.012, cell=0.01,
                    pose=cut.pose((-0.05, 0.62, 0.0)), colliders=[arm],
                    hold=cloth.Hold((0.0, 0.08), (-1.0, 1.0)), sight=SIGHT, frames=40,
                    listed="t", on="arm")
    runs.append(d)
a, b = runs
same = bool(np.array_equal(a.mid, b.mid))
bpy.data.objects.remove(b.ob)
ob, count = cloth.fringe("fringe", a, MATS["Yarn"], edges=("s0", "s1"), length=0.05,
                         thick=0.004, knot=0.008, pitch=0.012, sight=SIGHT)
t_arm, t_cloth, t_fringe = tris(arm), tris(a.ob), tris(ob)
shells = geom.closest_points(t_arm, t_cloth.reshape(-1, 3))
show(same=same, seconds=a.seconds, levels=a.levels, count=count,
     want=2 * len(cut.fringe_spots(0.20, 0.012)),
     closed=geom.is_closed(t_cloth), volume=geom.signed_volume(t_cloth),
     fringe_closed=geom.is_closed(t_fringe), fringe_volume=geom.signed_volume(t_fringe),
     cloth_in_arm=int(geom.inside(t_arm, t_cloth.reshape(-1, 3)).sum()),
     arm_in_cloth=int(geom.inside(t_cloth, t_arm.reshape(-1, 3)).sum()),
     nearest=float(shells.dist.min()), uv=uv_area_ratio(a.ob, skip_rim=True),
     props={k: ob.get(k) for k in ("listed", "group", "shape", "on")},
     low=float(t_cloth[..., 1].min()), under=a.under, over=a.over)
"""


def test_drape_is_repeatable_touching_and_fringed(tmp_path):
    r = _run(tmp_path, DRAPE)
    assert r["same"], "two runs of one drape differ"
    assert r["closed"] and r["volume"] > 0
    assert r["cloth_in_arm"] == 0 and r["arm_in_cloth"] == 0
    # it touches its support within the contact length (the eye limit at 1.08 m, 0.314 mm)
    assert 0.0 < r["nearest"] <= 1.08 * 0.000290888
    assert r["low"] < 0.62 - 0.05  # it fell: the ends hang below the arm's top
    assert r["under"] == r["over"] == pytest.approx(0.006)  # half the 12 mm cloth to each side
    # the shell's two faces carry the flat sheet's metres (the rim's UV is the hem line, left
    # out); the cloth stretches a little under its weight
    assert r["uv"] == pytest.approx(1.0, abs=0.05)
    assert r["count"] == r["want"] == 32
    assert r["fringe_closed"] and r["fringe_volume"] > 0
    assert r["props"] == {"listed": "t", "group": "t", "shape": "lathe", "on": "throw_a"}


UNITS = """
from model_kit.core.errors import ManifestError
def hung(name, u):
    root = build.piece(name + "Seat")
    arm = build.slab("arm", -0.07*u, 0.07*u, 0.0, 0.62*u, -0.25*u, 0.25*u, MATS["Wood"], root, r=0.02*u,
                     seg=4, props={"listed": "a", "group": "a", "shape": "box"})
    before = tuple(bpy.context.scene.gravity)
    d = cloth.drape("throw", root, MATS["Wool"], size=(0.50*u, 0.20*u), thickness=0.012*u,
                    cell=0.01*u, pose=cut.pose((-0.05*u, 0.62*u, 0.0)), colliders=[arm],
                    hold=cloth.Hold((0.0, 0.08), (-1.0, 1.0)), frames=40, listed="t", on="arm",
                    sight=Sight(SIGHT.gap*u, 35.0), units_per_metre=u)
    assert tuple(bpy.context.scene.gravity) == before
    return d
one, half = hung("one", 1.0), hung("half", 0.5)
apart = {}
for u in (0.5, 0.001, 39.37):  # half metres, a thousandth of a unit to a metre, inches
    d = half if u == 0.5 else hung("u" + str(u).replace(".", "_"), u)
    apart[u] = float(np.abs(d.grid / u - one.grid).max())
# A stranger in the sheet's way, with a Collision modifier of its own: only what is named is met.
stands = build.slab("stranger", -0.4, -0.1, 0.45, 0.55, -0.25, 0.25, MATS["Wood"], build.piece("Other"), r=0.02,
                    seg=4, props={"listed": "b", "group": "b", "shape": "box"})
stands.modifiers.new("own", "COLLISION")
beside = float(np.abs(hung("beside", 1.0).grid - one.grid).max())
told = None
try:
    cloth.fringe("fringe", half, MATS["Yarn"], edges=("s0",), length=0.025, thick=0.002, knot=0.004,
                 pitch=0.006, sight=Sight(SIGHT.gap*0.5, 35.0))
except ManifestError as exc:
    told = str(exc)
show(apart=apart, beside=beside, told=told, left=[o.name for o in bpy.data.objects if "drape_tmp" in o.name],
     fell=float(np.ptp(one.grid[..., 1])))
"""


def test_a_throw_hangs_the_same_in_any_unit(tmp_path):
    r = _run(tmp_path, UNITS)
    assert r["fell"] > 0.1
    assert max(r["apart"].values()) < 0.001, r  # metres: a tenth of a cell of the sheet
    assert r["beside"] == 0.0, "the sheet met an object that is no collider of it"
    assert r["left"] == []
    assert "units_per_metre" in r["told"] and "0.5" in r["told"]


# A sheet's point hanging far outside a leaning knife-edge pillow, as beside an armchair, and one point inside the pillow. The point outside has its nearest point on the
# pillow's sharp seam, and the nearest face there looks away from it.
SUNK = """
p = cut.knife_pillow(0.44, 0.44, 0.13, waist=0.02, corner=0.03, sight=SIGHT, piping=0.003)
m = cut.pose((0.06, 0.6782, -0.1835), pitch_deg=65.0, yaw_deg=-8.0)
t = p.body.posed(m).tris()
tree = cloth._tree(t)
_, near_far = cloth._settle(np.array([[-0.447, 0.166, 0.326]]), [tree], [t], 0.008)
_, near_in = cloth._settle(np.array([[0.06, 0.6782, -0.1835]]), [tree], [t], 0.008)
show(near_far=near_far, near_in=near_in)
"""


def test_a_point_outside_a_sharp_seam_is_not_sunk(tmp_path):
    r = _run(tmp_path, SUNK)
    assert r["near_far"] > 0.4       # far outside: a plain distance, never a depth
    assert r["near_in"] < 0.0        # inside the pillow: sunk


# A sheet folded back on itself round a half pipe, with the fold's outside on each of the
# sheet's two faces in turn. The cloth is 8 mm thick.
FOLD = """
def hairpin(radius, flip, step=0.0005, leg=0.02, width=0.02, cols=5):
    arc = np.linspace(0.0, math.pi, round(math.pi * radius / step) + 1)
    n = round(leg / step)
    line = np.array([(-radius, -leg + k * step) for k in range(n)]
                    + [(-radius * math.cos(a), radius * math.sin(a)) for a in arc]
                    + [(radius, -k * step) for k in range(1, n + 1)])
    pts = np.array([(x, y, z) for x, y in line for z in np.linspace(0.0, width, cols)])
    idx = np.arange(len(pts)).reshape(len(line), cols)
    faces = [(idx[i, j], idx[i, j + 1], idx[i + 1, j + 1], idx[i + 1, j])
             for i in range(len(line) - 1) for j in range(cols - 1)]
    return pts, [f[::-1] for f in faces] if flip else faces

out = {}
for name, radius, flip in (("gentle", 0.006, False), ("gentle_flipped", 0.006, True),
                           ("tight", 0.003, False)):
    pts, faces = hairpin(radius, flip)
    shell, polys, _, _ = cloth._thicken(pts, faces, np.zeros((len(pts), 2)), 0.008)
    out[name] = cloth._self_crossing(cloth._tris_of(shell, polys))
show(**out)
"""


def test_a_fold_wider_than_the_cloth_does_not_cross_itself(tmp_path):
    r = _run(tmp_path, FOLD)
    # a 6 mm fold of an 8 mm cloth: tighter than its thickness, wider than half of it
    assert r["gentle"] == 0 and r["gentle_flipped"] == 0
    assert r["tight"] > 0  # a 3 mm fold is tighter than half the cloth: the build must refuse it


# A cushion whose regions name table materials: `face` and `band` one, `piping` another.
TABLE_CUSHION = """
from pathlib import Path
from model_kit.core.manifest import Listed, Material, Recipe, View
from model_kit.core.glb import read_glb_json

TABLE = {
    "twill": Material(name="twill", base=(0.8, 0.7, 0.6), metal=0.0, roughness=0.9,
                      why="a woven cover"),
    "cord": Material(name="cord", base=(0.7, 0.6, 0.5), metal=0.0, roughness=0.8,
                     why="a twisted cord"),
}
table_mats = build.materials(TABLE)
pack = build.PackBuilder("seat", 1.0, Path(OUT), None, crease_deg=35, materials=TABLE)
c = cloth.box_cushion("cushion", ROOT, {"face": table_mats["twill"], "band": table_mats["twill"],
                                         "piping": table_mats["cord"]},
                      width=0.56, depth=0.56, height=0.10, corner=0.04, crown=0.015,
                      crown_bottom=0.012, pinch=0.008, piping=0.0015, sight=SIGHT,
                      pose=cut.pose((0.0, 0.0, 0.0)), listed="c")
pack.register(ROOT, view=View(1.0, "a test piece, seen from arm's length"), origin="floor",
              recipe=Recipe("assembly", "build_seat.py"), done="One cushion.",
              listed=[Listed("c", "A cushion", "a catalogue", 0.01, None)],
              size_class="prop", kind="furniture")
written = pack.finish(["Seat"])
glb = read_glb_json(Path(OUT) / "seat.glb")
node = next(n for n in glb["nodes"] if n["name"] == "Seat/cushion")
prims = glb["meshes"][node["mesh"]]["primitives"]
show(parts=list(written.pieces["Seat"].parts[0].materials),
     prims=[glb["materials"][p["material"]]["extras"]["material"] for p in prims])
"""


def test_a_cushion_regions_name_table_materials(tmp_path):
    r = _run(tmp_path, TABLE_CUSHION.replace("OUT", repr(str(tmp_path / "out"))))
    assert r["parts"] == ["twill", "cord"]
    assert r["prims"] == ["twill", "twill", "cord"]  # one primitive per slot: face, band, piping
