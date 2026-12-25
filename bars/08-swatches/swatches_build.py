"""Build bar 08, the swatch bar, in Blender. Run it through `model_kit.blender.runner.run_blender`
(bars/08-swatches/build.py does):

    blender --background --python swatches_build.py -- <out folder> <scene folder> <style.json> \
        <materials.json>

Two pieces in one pack, `swatches`:

- `Board`: a slotted rail (the part `rail`) and one thin sample panel per entry of
  `materials.json`, in file order (the parts `panel_<Entry>`, for example `panel_Oak`). Each panel
  is flat for its lower part and curls back through a quarter turn at its top; its lower end
  stands in its own slot in the rail.
- `Floor`: a plain slab under the board and behind it, where the panels' shadows fall.

The layout `bench` (written into the scene folder) puts the board on the floor.

Units. The style says 1 unit per metre, so every length below is metres and is a pack unit.
Axes: X right, Y up, Z front (glTF); the panels face +z, the curl leans toward -z. Every size is a
modelling choice (marked `CHOICE`), with its reason in the bar's README.
"""

import math
from pathlib import Path

import bmesh

from model_kit.blender import build, runner
from model_kit.blender.export import export_pieces
from model_kit.core.manifest import Layout, LayoutPlacement, Listed, Recipe, View
from model_kit.core.manifest.pack import load_materials
from model_kit.core.tolerances import EYE_RESOLUTION_ARCMIN
from model_kit.core.units import load_style
from model_kit.core.writer import write_layout

PACK = "swatches"
LAYOUT = "bench"
U = 1.0  # units per metre; main() checks it against the style
SPACING = 4.0  # metres between pieces in the pack: the floor is 3.4 m wide

# Colours of the plain parts (linear, 0 to 1). The panels take their look from `materials.json`.
ROLES = {
    "Rail": (0.10, 0.10, 0.11),  # CHOICE: a dark rail, so a panel's own colour stands out
    "Floor": (0.30, 0.30, 0.30),  # CHOICE: a mid-grey floor: a shadow shows on it, light does too
}

# --- the panel (metres) -------------------------------------------------------------------------
PANEL_W = 0.20  # CHOICE: a sample a person holds in one hand and compares, as wide as a hand
PANEL_T = 0.006  # CHOICE: a thin sheet; not looked up
FLAT_H = 0.25  # CHOICE: the flat part above the rail: a hand-sized square-ish tile of pattern
CURL_R = 0.06  # CHOICE: the curl's inside radius: the quarter turn takes 0.1 m of the panel

# --- the rail (metres) --------------------------------------------------------------------------
GAP = 0.05  # CHOICE: a gap that lets light reach the floor between the panels' shadows
RAIL_D = 0.04  # CHOICE: the slot's walls are (0.04 - 0.006) / 2 = 0.017 m thick
SLOT_DEPTH = 0.02  # CHOICE: the depth a panel stands in its slot
RAIL_BASE = 0.01  # CHOICE: the rail under the slot's floor
# CHOICE: twice the contact length at the nearest distance, 0.145 mm (1 arcminute at 0.5 m), so
# float noise cannot put a panel end back on a slot wall
SLOT_CLEAR = 0.0003
RAIL_H = SLOT_DEPTH + RAIL_BASE

# --- the floor (metres) -------------------------------------------------------------------------
FLOOR_T = 0.05  # CHOICE: it only needs a top to stand on
FLOOR_MARGIN = 0.30  # CHOICE: floor beyond each end of the rail
FLOOR_BEHIND = 0.90  # CHOICE: floor behind the panels, where their shadows fall
# CHOICE: as far in front of the panels as behind them (FLOOR_BEHIND), so a viewer at the nearest
# distance (0.5 m) stands on the slab, and no stage camera stands in the plane of the slab's edge,
# which a software renderer draws wrong
FLOOR_FRONT = 0.90

# --- how the board is seen ----------------------------------------------------------------------
NEAREST = 0.5
NEAREST_WHY = (
    "The board's first users are the rooms built at one unit per metre (bar 07 and the room "
    "after it). Their nearest look at a piece is about an arm's length, 0.5 m, as for a person "
    "who reaches for it. A sample panel is picked up and held at about that distance. This is an "
    "estimate from that use, not a measured study.")
FARTHEST = 4.05
FARTHEST_WHY = (
    "Taken from bar 07's room, whose floor diagonal seen from a standing eye (1.6 m up) in one "
    "corner is 4.05 m; the board's first users are rooms like it, so their farthest look is "
    "used. The board is smaller than that room: it is 2.8 m long, and every part lies inside "
    "that distance. This is an estimate from that use, to be confirmed.")

DONE_BOARD = ("A slotted dark rail 2.8 m long holding eleven thin sample panels, each flat for "
              "its lower 0.25 m and curled back through a quarter turn at its top.")
DONE_FLOOR = ("A plain grey slab, 3.4 m wide and 1.8 m deep, under the board and 0.9 m on each "
              "side of it: behind, where the panels' shadows fall, and in front, where a viewer stands.")


def segments(radius: float) -> int:
    """Facets round a circle of `radius` metres: the fewest whose gap to the curve is half what
    the eye resolves at the nearest viewing distance. Even."""
    limit = NEAREST * math.tan(math.radians(EYE_RESOLUTION_ARCMIN / 60))
    n = math.ceil(math.pi / math.acos(1 - limit / 2 / radius))
    return n + n % 2


def centres(count: int) -> list[float]:
    """The panels' middle x, centred on 0."""
    pitch = PANEL_W + GAP
    return [(i - (count - 1) / 2) * pitch for i in range(count)]


def rail_length(count: int) -> float:
    return count * PANEL_W + (count + 1) * GAP


def panel_points(base_y: float) -> list[tuple[float, float, float]]:
    """The panel's side profile as (z, y, 0) points, round once: up the front face (+z), the
    outside of the curl, down the back to the foot. The curl bends toward -z, so the front face
    is its outside. `base_y` is the foot's height."""
    top_flat = RAIL_H + FLAT_H
    zc = -PANEL_T / 2 - CURL_R  # the curl's centre: behind the panel, level with the flat's top
    n = math.ceil(segments(CURL_R + PANEL_T) / 4)
    pts = [(-PANEL_T / 2, base_y), (PANEL_T / 2, base_y)]
    for r, order in ((CURL_R + PANEL_T, range(0, n + 1)), (CURL_R, range(n, -1, -1))):
        for k in order:
            a = math.pi / 2 * k / n
            pts.append((zc + r * math.cos(a), top_flat + r * math.sin(a)))
    return [(z, y, 0.0) for z, y in pts]


def rail_mesh(count: int):
    """The rail: a slab with one pocket per panel, each exactly the panel's width and thickness.
    Built as the outside faces of a grid of cells, so the mesh is one closed shell."""
    xs = [-rail_length(count) / 2]
    for cx in centres(count):
        xs += [cx - PANEL_W / 2 - SLOT_CLEAR, cx + PANEL_W / 2 + SLOT_CLEAR]
    xs.append(rail_length(count) / 2)
    zs = [-RAIL_D / 2, -PANEL_T / 2, PANEL_T / 2, RAIL_D / 2]
    ys = [0.0, RAIL_BASE, RAIL_H]
    nx, ny, nz = len(xs) - 1, len(ys) - 1, len(zs) - 1

    def filled(i, j, k):
        if not (0 <= i < nx and 0 <= j < ny and 0 <= k < nz):
            return False
        return not (j == 1 and k == 1 and i % 2 == 1)  # an odd x cell is a panel's pocket

    bm = bmesh.new()
    vert = {}

    def v(i, j, k):
        if (i, j, k) not in vert:
            vert[i, j, k] = bm.verts.new(build.B(xs[i], ys[j], zs[k]))
        return vert[i, j, k]

    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                if not filled(i, j, k):
                    continue
                for axis, step in ((0, -1), (0, 1), (1, -1), (1, 1), (2, -1), (2, 1)):
                    at = [i, j, k]
                    at[axis] += step
                    if filled(*at):
                        continue
                    lo = [i, j, k]
                    lo[axis] += (step + 1) // 2
                    a, b = [x for x in range(3) if x != axis]
                    ring = []
                    for da, db in ((0, 0), (1, 0), (1, 1), (0, 1)):
                        c = list(lo)
                        c[a] += da
                        c[b] += db
                        ring.append(v(*c))
                    bm.faces.new(ring)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


def box_bm(x0, x1, y0, y1, z0, z1):
    bm = bmesh.new()
    c = {(i, j, k): bm.verts.new(build.B(x, y, z)) for i, x in enumerate((x0, x1))
         for j, y in enumerate((y0, y1)) for k, z in enumerate((z0, z1))}
    for quad in (
        ((0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1)), ((1, 0, 0), (1, 0, 1), (1, 1, 1), (1, 1, 0)),
        ((0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 0, 0)), ((0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1)),
        ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)), ((0, 0, 1), (0, 1, 1), (1, 1, 1), (1, 0, 1)),
    ):
        bm.faces.new([c[q] for q in quad])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


def part_props(row: str, shape: str, on: str | None, group: str, **more) -> dict:
    return {"listed": row, "group": group, "shape": shape, "on": on, **more}


def build_board(mats, table):
    """The Board: origin at the centre of the rail's underside, on the floor (y 0)."""
    root = build.piece("Board")
    names = list(table)
    build.mesh_obj("rail", rail_mesh(len(names)), mats["Rail"], root,
                   props=part_props("w01", "box", None, "rail"))
    for name, cx in zip(names, centres(len(names)), strict=True):
        part = f"panel_{name}"
        build.extrude_profile(
            part, panel_points(RAIL_BASE), "ZY", cx - PANEL_W / 2, cx + PANEL_W / 2,
            mats[name], root, props=part_props("w02", "extrude", "rail", part), uv=U,
            bevel=0.0)  # a hard, square edge: the light map cannot hold a 1 mm bevel, and the
        # kit's default bevel is wider than the panel is thick
    return root


def build_floor(mats, count):
    root = build.piece("Floor")
    half = rail_length(count) / 2 + FLOOR_MARGIN
    build.mesh_obj("floor", box_bm(-half, half, -FLOOR_T, 0.0, -FLOOR_BEHIND, FLOOR_FRONT),
                   mats["Floor"], root, props=part_props("f01", "box", None, "floor"))
    return root


def rows() -> tuple[list[Listed], list[Listed]]:
    board = [
        Listed("w01", "Rail, a slab with one slot for each panel", "A modelling choice: see the "
               "bar's README. Each slot is as thick as its panel and 0.3 mm longer at each end, so "
               "the slot's long walls touch the panel and its end walls do not. min_thickness is "
               "the rail under the slots' floor.",
               RAIL_BASE, None),
        Listed("w02", "Sample panels, each standing in its own slot", "A modelling choice: see "
               "the bar's README. Each panel is pushed into a slot exactly as thick as itself, so "
               "the slot's two long walls grip its foot and hold it upright; the slot is 0.3 mm "
               "longer than the panel at each end, so the end walls do not touch it. It is held "
               "by that grip, not by resting on one patch, so the row is bonded. min_thickness "
               "is the panel.", PANEL_T, None, held="bonded"),
    ]
    floor = [Listed("f01", "Floor, a plain slab under and behind the board", "A modelling "
                    "choice: see the bar's README. min_thickness is the slab.", FLOOR_T, None)]
    return board, floor


def main() -> None:
    out, scene, style_path, materials_path = (Path(a) for a in runner.script_args())
    style = load_style(style_path)
    if style.units_per_metre != U:
        raise ValueError(f"this build turns metres into units at {U}: the style must say so")
    table = load_materials(materials_path)

    build.reset()
    mats = {**build.slots(ROLES), **build.materials(table)}
    build.selftest_axes()

    builder = build.PackBuilder(PACK, U, out, SPACING * U, crease_deg=style.crease_deg,
                                materials=table)
    board = build_board(mats, table)
    floor = build_floor(mats, len(table))
    board_rows, floor_rows = rows()
    view = View(NEAREST, NEAREST_WHY, farthest_m=FARTHEST, farthest_why=FARTHEST_WHY)
    recipe = "bars/08-swatches/swatches_build.py"
    builder.register(board, origin="centre of the rail's underside, on the floor (y 0)",
                     recipe=Recipe("assembly", recipe), listed=board_rows, done=DONE_BOARD,
                     size_class="piece", kind="board", snap="free", hosts=["rail"], view=view)
    builder.register(floor, origin="the floor's top face (y 0), at the centre of the rail",
                     recipe=Recipe("assembly", recipe), listed=floor_rows, done=DONE_FLOOR,
                     size_class="piece", kind="floor", snap="free", hosts=["floor"],
                     view=View(NEAREST, NEAREST_WHY, hidden=("bottom",),
                               hidden_why="the slab lies on the ground, so its underside is "
                                          "never seen", farthest_m=FARTHEST,
                               farthest_why=FARTHEST_WHY))
    names = ["Board", "Floor"]
    pack = builder.finish(names)
    export_pieces(pack, scene, pieces=names)

    layout = Layout(
        name=LAYOUT, frame="gltf",
        placements={
            "floor": LayoutPlacement("floor", PACK, "Floor", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
            "board": LayoutPlacement("board", PACK, "Board", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0),
                                     rests_on="floor"),
        },
        stands={})
    (scene / "layouts").mkdir(parents=True, exist_ok=True)
    write_layout(layout, scene / "layouts" / f"{LAYOUT}.json")
    runner.done()


main()
