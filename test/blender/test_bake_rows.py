"""A turned band's rings lie on one texel row (`bake_render.lay_rows`, `bake_render.pack_at`).

The angle-based unwrap unrolls a cone's face into an annular sector, so a ring is an arc across
the texel rows. Where another part stands on the cone (a tape on a lampshade), the contact shadow
along that ring is sharper than a texel; stepping from row to row, the bilinear lookup drew it as
a row of beads 9 mm apart on a table lamp's shade. Laid straight, and turned by quarter turns only
when packed, the ring stays on one row (or one column) of the atlas.

Turned pieces, each unwrapped by the bake's own `unwrap` (as `test_bake_unwrap.py` runs it):
`cone`, the table lamp bar's shade face, 120 facets, with a ring at the height of its top tape's
lower edge (where the contact cut puts one); `sleeve`, a 38-facet cylinder with a ring in its
middle, its axis tilted off every world axis; `spout`, a cone seen only at its narrow end; `oval`, a
band whose rings are ellipses; and `rolled`, a band whose lip turns back down. The measure is the edge's drift across the rows: how
far, in shipped texels, the ring's points spread across the direction the ring runs in the atlas.
"""

import json
import math

import numpy as np
import pytest
from run_limits import HANG

from model_kit import bake
from model_kit.blender import runner
from model_kit.core.tolerances import FLOAT32_EPS

pytestmark = pytest.mark.blender

# CHOICE: the table lamp bar's density at its view's nearest 0.5 m, 256 shipped texels a metre,
# in pixels a metre at the doubled size.
PX_PER_M = 512.0

SCRIPT = """
import json
from pathlib import Path

import bmesh
import bpy
import numpy as np

from model_kit.blender import runner

source, meshes, px_per_unit, out = runner.script_args()
code = Path(source).read_text().rstrip()
assert code.endswith("main()")
ns = {"__name__": "bake_render_under_test", "__file__": source}
exec(compile(code[: -len("main()")], source, "exec"), ns)

bpy.ops.wm.read_factory_settings(use_empty=True)
obs = []
for mesh in json.loads(meshes):
    bm = bmesh.new()
    vs = [bm.verts.new(p) for p in mesh["points"]]
    for face in mesh["faces"]:
        bm.faces.new([vs[i] for i in face]).smooth = True
    me = bpy.data.meshes.new(mesh["name"])
    bm.to_mesh(me)
    bm.free()
    obs.append(bpy.data.objects.new(mesh["name"], me))
    bpy.context.scene.collection.objects.link(obs[-1])
bpy.context.view_layer.update()
size, channel = ns["unwrap"]({"placements": [{"id": "p", "px_per_unit": float(px_per_unit)}],
                              "cameras": []}, {"p": obs},
                             {ob.name: np.array(mesh["seen"], dtype=bool)
                              for ob, mesh in zip(obs, json.loads(meshes))})
result = {"size": size}
for ob in obs:
    me = ob.data
    verts = np.empty(len(me.loops), dtype=np.int64)
    me.loops.foreach_get("vertex_index", verts)
    uv = np.empty(len(me.loops) * 2)
    me.uv_layers[channel[ob.name]].data.foreach_get("uv", uv)
    result[ob.name] = {"verts": verts.tolist(), "uv": uv.reshape(-1, 2).tolist()}
Path(out).write_text(json.dumps(result))
runner.done()
"""


def turned(name: str, profile: list[tuple[float, float]], facets: int, edge: int,
           turn: np.ndarray, at: tuple[float, float, float], seen_from: int = 0,
           flat: float = 1.0) -> dict:
    """A faceted turned face (no ends) from `profile` [(radius, height)], its axis along z before
    `turn` (a rotation matrix) and the move to `at`; `edge` names the ring of the contact edge. The
    faces from ring `seen_from` on are flagged seen; `flat` scales y (a ring becomes an ellipse)."""
    points = []
    for r, h in profile:
        for k in range(facets):
            t = 2 * math.pi * k / facets
            points.append((turn @ np.array([r * math.cos(t), flat * r * math.sin(t), h]) + at).tolist())
    faces = []
    for i in range(len(profile) - 1):
        for k in range(facets):
            a, b = i * facets + k, i * facets + (k + 1) % facets
            faces.append([a, b, b + facets, a + facets])
    ring = list(range(edge * facets, (edge + 1) * facets))
    seen = [i >= seen_from for i in range(len(profile) - 1) for _ in range(facets)]
    return {"name": name, "points": points, "faces": faces, "edge": ring, "seen": seen}


def tilt(about_x: float, about_z: float) -> np.ndarray:
    a, b = math.radians(about_x), math.radians(about_z)
    rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    rz = np.array([[math.cos(b), -math.sin(b), 0], [math.sin(b), math.cos(b), 0], [0, 0, 1]])
    return rz @ rx


# CHOICE: the table lamp bar's shade face (0.41 m across its foot, 0.27 m across its top, 0.30 m
# tall, 120 facets) with a ring 4 mm below its top, where its top tape's lower edge lies; and its
# lampholder's sleeve (17 mm radius, 15 mm long, 38 facets) with a ring in its middle, tilted 35
# degrees about x and 20 about z and moved 0.6 m off, as a part of a tilted piece stands.
_INCH = 0.0254
_R0, _R1, _H = 16 * _INCH / 2, 0.66 * 16 * _INCH / 2, 11.8 * _INCH


def _cone_r(h: float) -> float:
    return _R0 + (_R1 - _R0) * h / _H


MESHES = [
    turned("cone", [(_cone_r(h), h) for h in (0.0, _H - 0.004, _H)], 120, 1, np.eye(3),
           (0.0, 0.0, 0.45)),
    turned("sleeve", [(0.017, 0.0), (0.017, 0.0075), (0.017, 0.015)], 38, 1, tilt(35.0, 20.0),
           (0.6, 0.2, 0.3)),
]
# CHOICE: a cone 0.4 m across its foot that narrows to 50 mm, seen only on its last 40 mm, where it
# goes from 60 mm across to 50 mm (as a funnel's spout under a table edge). 40 mm is 10 shipped
# texels, so the strip layout for thin islands leaves it alone.
SPOUT = turned("spout", [(0.2, 0.0), (0.03, 0.34), (0.025, 0.38)], 48, 2, np.eye(3),
               (1.0, 0.0, 0.0), seen_from=1)
# CHOICE: two bands `lay_rows` must leave alone: a ring 0.1 m by 0.07 m, and a cup whose lip turns
# back down inside its rim, so its rings do not follow each other in height.
LEFT = [
    turned("oval", [(0.05, 0.0), (0.05, 0.02), (0.05, 0.04)], 48, 1, np.eye(3), (1.6, 0.0, 0.0),
           flat=0.7),
    turned("rolled", [(0.05, 0.0), (0.05, 0.04), (0.04, 0.03)], 48, 1, np.eye(3),
           (2.0, 0.0, 0.0)),
]


@pytest.fixture(scope="module")
def laid(tmp_path_factory) -> dict:
    """Every piece unwrapped once: the shipped atlas side and each piece's loops and UVs."""
    root = tmp_path_factory.mktemp("rows")
    script, out = root / "rows.py", root / "out.json"
    script.write_text(SCRIPT)
    meshes = [{k: m[k] for k in ("name", "points", "faces", "seen")}
              for m in (*MESHES, SPOUT, *LEFT)]
    result = runner.run_blender(script, [str(bake.SCRIPT), json.dumps(meshes), str(PX_PER_M),
                                         str(out)], timeout=HANG)
    assert result.ok, result.log[-3000:]
    data = json.loads(out.read_text())
    data["lines"] = [ln for ln in runner.reported(result.log) if ln.startswith("ROWS ")]
    return data


def drift(laid: dict, mesh: dict) -> float:
    """How far the contact edge's points spread across the direction the edge runs, in shipped
    texels: the smaller of their spreads along u and along v."""
    one = laid[mesh["name"]]
    verts = np.array(one["verts"])
    uv = np.array(one["uv"]) * laid["size"]
    on = uv[np.isin(verts, mesh["edge"])]
    return float(min(np.ptp(on[:, 0]), np.ptp(on[:, 1])))


@pytest.mark.parametrize("mesh", MESHES, ids=[m["name"] for m in MESHES])
def test_a_contact_edge_round_a_turned_part_lies_on_one_texel_row(laid, mesh):
    """The ring's points lie on one row of the atlas, to within one float32 step of a UV (which
    lies in [0, 1]) in texels: `FLOAT32_EPS x size`. Unrolled as a sector, the cone's ring spans tens
    of texels across the rows; a free turn in the packer tilts even a straight one."""
    bound = FLOAT32_EPS * laid["size"]
    assert drift(laid, mesh) <= bound, (drift(laid, mesh), bound, laid["lines"])
    assert any(ln.startswith(f"ROWS {mesh['name']} ") and "laid straight" in ln
               for ln in laid["lines"]), laid["lines"]


def polygon_area(points: np.ndarray) -> float:
    """The area of a flat polygon (n, 2) or (n, 3)."""
    p = np.zeros((len(points), 3))
    p[:, :points.shape[1]] = points
    return 0.5 * float(np.linalg.norm(np.cross(p[1:-1] - p[0], p[2:] - p[0]).sum(axis=0)))


def test_a_wide_end_no_camera_sees_does_not_widen_the_seen_one(laid):
    """The spout is seen only where it goes from 30 mm to 25 mm in radius, so its texels may grow by
    at most 30 / 25 over its world area at the density asked. Laid as wide as its unseen 0.2 m
    foot, they grew over 7 times (and a bigger piece ran out of atlas)."""
    one = laid["spout"]
    uv = np.array(one["uv"]).reshape(-1, 4, 2) * laid["size"]
    points = np.array(SPOUT["points"])
    seen = np.nonzero(SPOUT["seen"])[0]
    texels = sum(polygon_area(uv[f]) for f in seen)
    world = sum(polygon_area(points[SPOUT["faces"][f]]) for f in seen)
    grown = texels / (world * (PX_PER_M / 2) ** 2)
    assert any(ln.startswith("ROWS spout ") and "laid straight" in ln
               for ln in laid["lines"]), "; ".join(laid["lines"])
    # `unwrap` itself holds the packed area to `DENSITY_TOL`, under the 1 % allowed here
    assert 1 / 1.01 <= grown <= 30 / 25 * 1.01, (grown, laid["lines"])


@pytest.mark.parametrize("name", [m["name"] for m in LEFT])
def test_a_band_that_is_no_plain_turned_band_is_left_and_says_why(laid, name):
    lines = [ln for ln in laid["lines"] if ln.startswith(f"ROWS {name} ")]
    assert lines and all("left as unrolled: " in ln for ln in lines), laid["lines"]
