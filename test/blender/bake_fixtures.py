"""Tiny scene folders for the bake tests, written through the kit's own exporter.

`box_on_slab`: one box piece placed twice (`Box`, `box_b`) on a slab whose faces are cut into
0.25 m cells, so some slab triangles lie wholly under a box. One camera hangs above, looking
straight down.

`box_off_grid`, `box_flush`, `box_lifted`, `sheet_seen_below`, `slab_twice` (`CONTACT_SCENES`):
a 0.4 m block on a slab or a one-polygon sheet, for the bake's contact cut (`test_bake_cut.py`
and `test_bake_cut_scenes.py`, whose shared helpers are at the end of this file).
The slab here has one UV set (`uv_cells=1`) and its cell lines (0.25 m) do not meet the block's
footprint, so the block cuts the cells it touches.

`shelf`: a plank with a UV set of its own (`plank`), a board with none (`board`), and a small
block (`hidden`) behind a wall (`wall`) that the one camera cannot see past.

`tube`: one thin smooth tube with flat ends (`tube`), 5 mm across and 30 cm long, lying along x,
with three cameras round it 120 degrees apart, so every face of its side is seen.

`mixed`: a flat sheet (`sheet`, one disk region) beside a smooth closed ball (`ball`, which falls
back to Smart UV Project), both seen by one camera above.

`chip`: a flat 6 mm sheet of 0.2 mm flat-shaded cells (`chip`), tilted, far from its piece's
origin, so float32 positions put noise in each cell's normal; one camera faces it.

`room`: a 2 m floor (`floor`), a wall behind it (`wall`) and a lamp (`lamp`) whose bulb light
sits in a closed box shade; built at the style's `units_per_metre`, with three cameras
(`room_cameras`).

`curled_panel`, `washer`, `eight_frame` (`STRIP_SCENES`): thin parts for the strip layout
(`test_bake_strips.py`), each under one area light (`STRIP_LIGHTS`) and seen by one camera: a 6 mm
panel flat for its lower two thirds and curled back through 60 degrees in 6 flat-shaded steps, a
flat ring face 4 mm wide, and a flat figure-eight frame 4 mm wide (one face region, three boundary
loops).

`sliver_cap`, `plaque` (`SLIVER_MESHES`): flat faces holding sliver triangles normal to an axis
(`test_bake_slivers.py`): the swatch bar's panel cap with its ears, and a round plaque whose front
the exporter cuts into ears, with a back and a rim side at a right angle to the front.
`draco_cap`: the sliver cap with its pack written with Draco, which the bake cannot read normals
from.

`taped_cone`, `ringed_tube` (`BANDED_SCENES`): a faceted lathe part with a band whose inner face
lies on its facets (`test_bake_cut_slivers.py`): a tape round a cone, and a ring on a tube, each
seen by one camera that sees the band and the part above and below it.

`slots` (`SLOTS`): two parts each seen only through a narrow slot between two boards
(`test_bake_seen.py`): a flat panel of tall narrow quads (`panel`) and a smooth faceted roll
(`roll`), the slot opening just above a row of quads, so the far half of each quad there shows
only a thin corner. One camera in front sees both.

`mirror`: one flat mirror (`mirror`, a polygon facing +z) whose material is the record `MIRROR`
(metal 1, roughness 0), facing one large area light (`MIRROR_LIGHTS`), with one camera between
them and one reflection point in front of the mirror (`mirror_stage`). The light fills the half of
the sphere the mirror faces on purpose: an even field, where both terms read the light's face.

`arc_on_panel` (`ARC`): an open smooth tube the size of a piping cord, bent along a flat arc and
floating over a panel (`test_bake_cut_shows.py`). A near camera above the arc's inner side sees it
close; three far ones see the rest, two of them from the panel's height beyond its edge, so every
face of the tube is seen and its underside only at a graze. One area light lights it from the
side (`ARC_LIGHTS`).

Each folder has the bar's layout: `<name>/scene/` (the scene folder), `<name>/<pack>.glb`,
`<name>/<pack>.pack.json`. Nothing is committed: `make_scene` builds into `tmp_path`.
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
import shutil
import zlib
from pathlib import Path

import numpy as np
from run_limits import HANG

from model_kit import bake
from model_kit.bars_build import install_bar
from model_kit.blender import runner
from model_kit.core.bake_data import load_bake
from model_kit.core.checks.lightmap_density import LightmapDensity
from model_kit.core.glb import glb_mesh_attributes
from model_kit.core.scene import load_scene

FIXTURES = Path(__file__).resolve().parent.parent / "core" / "fixtures"

BUILD = '''
import dataclasses
import math
import bmesh
import bpy
from mathutils import Vector
from pathlib import Path
from model_kit.blender import build, runner, soft
from model_kit.blender.export import export_pieces
from model_kit.core.manifest import (
    Layout, LayoutPlacement, Listed, Recipe, View, load_materials, load_pack)
from model_kit.core.writer import write_layout
from model_kit.core.units import load_style

out, scene, style_path, which, toy_path, toy_style = runner.script_args()
style = load_style(Path(style_path))
build.reset()
mats = build.slots({"Fill": (0.8, 0.45, 0.2)})
table = load_materials(Path(MATERIALS_PATH)) if MATERIALS_PATH else {}
records = build.materials(table)
pack_name = PACK_NAMES[which]
pack = build.PackBuilder(pack_name, style.units_per_metre, Path(out), 10.0,
                         crease_deg=style.crease_deg, materials=table)
view = View(1.0, "a test piece, seen from arm's length")
PROPS = {"listed": "body", "group": "body", "shape": "box"}


def add(name, bm, uv=False, smooth=False):
    root = build.piece(name)
    build.mesh_obj("body", bm, mats["Fill"], root, smooth=smooth, props=PROPS)
    pack.register(root, view=view, origin="floor, under the middle",
                  recipe=Recipe("assembly", "build.py"),
                  listed=[Listed("body", "A box", "a drawing", 0.01, None)],
                  done="A box.", size_class="piece", kind="box")
    return root


def box(x0, x1, y0, y1, z0, z1, cuts=0, uv_cells=0):
    bm = build.box_bm(x0, x1, y0, y1, z0, z1)
    if cuts:
        bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=cuts, use_grid_fill=True)
    if uv_cells:
        layer = bm.loops.layers.uv.new("UVMap")
        for face in bm.faces:
            for loop in face.loops:
                # exact in float32 both ways: the plank's corners land on 0 and 1
                loop[layer].uv = (loop.vert.co.x * 4 + 0.5, loop.vert.co.z * 4)
    return bm


if which in CONTACT_SCENES:
    # a block standing on (or above) a slab or a one-polygon sheet, at off-grid spots
    if which == "sheet_seen_below":
        sheet = bmesh.new()
        corners = [(-1, 0, 1), (1, 0, 1), (1, 0, -1), (-1, 0, -1)]  # the one polygon faces up
        sheet.faces.new([sheet.verts.new(build.B(*c)) for c in corners])
        add("Sheet", sheet)
    else:
        add("Slab", box(-1, 1, 0, 0.2, -1, 1, cuts=7, uv_cells=1))
    add("Block", box(-0.2, 0.2, 0, 0.5, -0.2, 0.2))
    names = ["Sheet" if which == "sheet_seen_below" else "Slab", "Block"]
    placements = {}
    for pid, (piece, at, rests) in CONTACT_SCENES[which].items():
        placements[pid] = LayoutPlacement(pid, pack_name, piece, at, (0, 0, 0, 1), rests_on=rests)
elif which == "box_on_slab":
    add("Slab", box(-1, 1, 0, 0.2, -1, 1, cuts=7))
    add("Box", box(-0.25, 0.25, 0, 0.5, -0.25, 0.25))
    # a rigged piece (the kit's toy figure): its armature sits under the root and is not
    # named `toy/<part>`, as a rigged character's is not
    toy = load_pack(Path(toy_path), load_style(Path(toy_style)))
    toy = dataclasses.replace(toy, units_per_metre=style.units_per_metre, pieces={
        n: dataclasses.replace(p, view=view) for n, p in toy.pieces.items()})
    toy_piece = toy.pieces["toy"]
    soft.build_piece(pack, toy_piece, {p.name: mats["Fill"] for p in toy_piece.parts})
    names = ["Slab", "Box", "toy"]
    placements = {
        "slab": LayoutPlacement("slab", pack_name, "Slab", (0.0, 0.0, 0.0), (0, 0, 0, 1)),
        "Box": LayoutPlacement("Box", pack_name, "Box", (-0.5, 0.2, 0.0), (0, 0, 0, 1),
                                 rests_on="slab"),
        "box_b": LayoutPlacement("box_b", pack_name, "Box", (0.5, 0.2, 0.0), (0, 0, 0, 1),
                                 rests_on="slab"),
        "doll": LayoutPlacement("doll", pack_name, "toy", (3.0, 0.0, 0.0), (0, 0, 0, 1)),
    }
elif which in STRIP_SCENES:
    bm = bmesh.new()

    def vert(x, y, z):
        return bm.verts.new(build.B(x, y, z))

    if which == "curled_panel":
        # the profile's two faces, as (y, z) points from the foot to the curl's tip, solid between
        # x = -W / 2 and W / 2; quads for the faces, bottom and tip, one polygon for each cap
        half = PANEL["width"] / 2
        ring = {s: [[vert(s * half, y, z) for y, z in face] for face in (PANEL_FRONT, PANEL_BACK)]
                for s in (-1, 1)}
        for face in (0, 1):
            for i in range(len(PANEL_FRONT) - 1):
                bm.faces.new([ring[-1][face][i], ring[-1][face][i + 1], ring[1][face][i + 1],
                              ring[1][face][i]])
        for s in (-1, 1):
            front, back = ring[s]
            bm.faces.new(front + back[::-1])
        for i in (0, len(PANEL_FRONT) - 1):
            bm.faces.new([ring[-1][0][i], ring[1][0][i], ring[1][1][i], ring[-1][1][i]])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        piece, shown = "Panel", "panel"
    elif which == "washer":
        # a flat ring face, WASHER["inner"] to WASHER["outer"] from its centre, facing up
        sides = WASHER["sides"]
        inner, outer = ([vert(r * math.cos(2 * math.pi * k / sides), 0.0,
                              -r * math.sin(2 * math.pi * k / sides)) for k in range(sides)]
                        for r in (WASHER["inner"], WASHER["outer"]))
        for k in range(sides):
            n = (k + 1) % sides
            bm.faces.new([inner[k], outer[k], outer[n], inner[n]])
        piece, shown = "Washer", "washer"
    else:
        # a flat frame of FRAME_CELL cells facing up: 9 by 5 cells with a 3 by 3 hole at each
        # side, so one face region has an outline and two holes
        corners = {}
        for i in range(FRAME_CELLS[0] + 1):
            for j in range(FRAME_CELLS[1] + 1):
                corners[i, j] = vert((i - FRAME_CELLS[0] / 2) * FRAME_CELL, 0.0,
                                     -(j - FRAME_CELLS[1] / 2) * FRAME_CELL)
        for i in range(FRAME_CELLS[0]):
            for j in range(FRAME_CELLS[1]):
                if any(a <= i < a + 3 for a in (1, 5)) and 1 <= j < 4:
                    continue
                bm.faces.new([corners[i, j], corners[i + 1, j], corners[i + 1, j + 1],
                              corners[i, j + 1]])
        piece, shown = "Frame", "frame"
    add(piece, bm)
    names = [piece]
    placements = {shown: LayoutPlacement(shown, pack_name, piece, (0.0, 0.0, 0.0), (0, 0, 0, 1))}
elif which in SLIVER_MESHES or which == "draco_cap":
    # a flat face of sliver triangles normal to an axis (and, for the plaque, its back and rim);
    # `draco_cap` is the cap again, its pack written with Draco
    corners, faces = SLIVER_MESHES["sliver_cap" if which == "draco_cap" else which]
    bm = bmesh.new()
    made = [bm.verts.new(build.B(*c)) for c in corners]
    for face in faces:
        bm.faces.new([made[i] for i in face])
    piece, shown = ("Plaque", "plaque") if which == "plaque" else ("Cap", "cap")
    add(piece, bm)
    names = [piece]
    placements = {shown: LayoutPlacement(shown, pack_name, piece, (0.0, 0.0, 0.0), (0, 0, 0, 1))}
elif which in BANDED_SCENES:
    # a faceted lathe part and a band whose inner face lies on its facets, in one piece, built as
    # a lamp's lathe parts are (`BANDED_SCENES`)
    parts = BANDED_SCENES[which]

    def lathe(profile, segs, offset, closed):
        bm = bmesh.new()
        rings = []
        for r, y in profile:
            ring = []
            for k in range(segs):
                t = 2 * math.pi * k / segs
                ring.append(bm.verts.new(build.B(r * math.cos(t + offset), y,
                                                 r * math.sin(t + offset))))
            rings.append(ring)
        if closed:
            rings.append(rings[0])
        for lo, hi in zip(rings, rings[1:]):
            for k in range(segs):
                bm.faces.new((lo[k], hi[k], hi[(k + 1) % segs], lo[(k + 1) % segs]))
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-7)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        return bm

    root = build.piece("Banded")
    for part, (profile, segs, offset, closed) in parts.items():
        build.mesh_obj(part, lathe(profile, segs, offset, closed), mats["Fill"], root,
                       props={"listed": part, "group": part, "shape": "lathe"})
    pack.register(root, view=view, origin="the axis, at y 0",
                  recipe=Recipe("assembly", "build.py"),
                  listed=[Listed(part, "A lathe part", "a drawing", 0.001, None)
                          for part in parts],
                  done="A banded lathe.", size_class="piece", kind="box")
    names = ["Banded"]
    placements = {
        "banded": LayoutPlacement("banded", pack_name, "Banded", (0.0, 0.0, 0.0), (0, 0, 0, 1)),
    }
elif which == "slots":
    # a panel and a roll, each behind two boards with a slot between them (`SLOTS`)
    hw = SLOTS["half_width"]
    panel = bmesh.new()
    cols, rows = SLOTS["panel_cells"]
    y0, y1 = SLOTS["panel_y"]
    grid = [[panel.verts.new(build.B(-hw + 2 * hw * i / cols, y0 + (y1 - y0) * j / rows, 0.0))
             for i in range(cols + 1)] for j in range(rows + 1)]
    for j in range(rows):
        for i in range(cols):  # counter-clockwise seen from +z: the panel faces the camera
            panel.faces.new([grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]])
    add("Panel", panel)
    roll = bmesh.new()
    sides, rings, r, ya = (SLOTS[k] for k in ("roll_sides", "roll_rings", "roll_radius",
                                               "roll_axis_y"))
    # corner k of a ring at angle 2 pi k / sides from +z toward +y: corner 0 faces the camera
    ring = [[roll.verts.new(build.B(-hw + 2 * hw * i / rings,
                                    ya + r * math.sin(2 * math.pi * k / sides),
                                    r * math.cos(2 * math.pi * k / sides)))
             for k in range(sides)] for i in range(rings + 1)]
    for i in range(rings):
        for k in range(sides):  # outward: along +x, then round toward +y
            roll.faces.new([ring[i][k], ring[i + 1][k], ring[i + 1][(k + 1) % sides],
                            ring[i][(k + 1) % sides]])
    add("Roll", roll, smooth=True)
    bw = SLOTS["board_half_width"]
    boards = {}
    for part in ("panel", "roll"):
        lo, hi = SLOTS[f"{part}_slot"]
        b0, b1 = SLOTS[f"{part}_board_y"]
        z0, z1 = SLOTS[f"{part}_board_z"]
        boards[f"{part}_low"] = box(-bw, bw, b0, lo, z0, z1)
        boards[f"{part}_high"] = box(-bw, bw, hi, b1, z0, z1)
    for name, bm in boards.items():
        add(name.title().replace("_", ""), bm)
    names = ["Panel", "Roll", *(name.title().replace("_", "") for name in boards)]
    placements = {n.lower(): LayoutPlacement(n.lower(), pack_name, n, (0.0, 0.0, 0.0),
                                             (0, 0, 0, 1)) for n in names}
elif which == "mirror":
    # one polygon in the plane z = 0, facing +z (counter-clockwise seen from +z), its material
    # the record `mirror`
    x0, x1, y0, y1 = MIRROR_RECT
    bm = bmesh.new()
    bm.faces.new([bm.verts.new(build.B(x, y, 0.0))
                  for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))])
    root = build.piece("Mirror")
    build.mesh_obj("body", bm, records["mirror"], root, smooth=False, props=PROPS)
    pack.register(root, view=view, origin="the middle of its bottom edge's line, at y 0",
                  recipe=Recipe("assembly", "build.py"),
                  listed=[Listed("body", "A mirror", "a drawing", 0.01, None)],
                  done="A mirror.", size_class="piece", kind="box")
    names = ["Mirror"]
    placements = {
        "mirror": LayoutPlacement("mirror", pack_name, "Mirror", (0.0, 0.0, 0.0), (0, 0, 0, 1)),
    }
elif which == "tube":
    # a smooth round tube along x with flat ends: TUBE_SIDES faces round, one ring a centimetre
    bm = bmesh.new()
    rings = []
    for i in range(TUBE_RINGS + 1):
        x = -TUBE_LENGTH / 2 + TUBE_LENGTH * i / TUBE_RINGS
        rings.append([bm.verts.new(build.B(
            x, TUBE_RADIUS * (1 + math.cos(2 * math.pi * k / TUBE_SIDES)),
            TUBE_RADIUS * math.sin(2 * math.pi * k / TUBE_SIDES))) for k in range(TUBE_SIDES)])
    for lo, hi in zip(rings, rings[1:]):
        for k in range(TUBE_SIDES):
            bm.faces.new((lo[k], lo[(k + 1) % TUBE_SIDES], hi[(k + 1) % TUBE_SIDES], hi[k]))
    bm.faces.new(rings[0])
    bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    root = build.piece("Tube")
    build.mesh_obj("body", bm, mats["Fill"], root, smooth=True, props=PROPS)
    pack.register(root, view=view, origin="floor, under the middle",
                  recipe=Recipe("assembly", "build.py"),
                  listed=[Listed("body", "A tube", "a drawing", 0.001, None)],
                  done="A tube.", size_class="piece", kind="box")
    names = ["Tube"]
    placements = {
        "tube": LayoutPlacement("tube", pack_name, "Tube", (0.0, 0.5, 0.0), (0, 0, 0, 1)),
    }
elif which == "mixed":
    # a flat sheet (one disk region) beside a smooth ball (closed: Smart UV Project's fallback)
    sheet = bmesh.new()
    bmesh.ops.create_grid(sheet, x_segments=4, y_segments=4, size=0.25)
    for v in sheet.verts:
        v.co = Vector(build.B(v.co.x, 0.0, v.co.y))
    add("Sheet", sheet)
    ball = bmesh.new()
    bmesh.ops.create_uvsphere(ball, u_segments=16, v_segments=8, radius=0.15)
    root = build.piece("Ball")
    build.mesh_obj("body", ball, mats["Fill"], root, smooth=True, props=PROPS)
    pack.register(root, view=view, origin="its centre",
                  recipe=Recipe("assembly", "build.py"),
                  listed=[Listed("body", "A ball", "a drawing", 0.01, None)],
                  done="A ball.", size_class="piece", kind="box")
    names = ["Sheet", "Ball"]
    placements = {
        "sheet": LayoutPlacement("sheet", pack_name, "Sheet", (0.0, 0.0, 0.0), (0, 0, 0, 1)),
        "ball": LayoutPlacement("ball", pack_name, "Ball", (0.6, 0.15, 0.0), (0, 0, 0, 1)),
    }
elif which == "chip":
    # a flat, tilted sheet of tiny flat-shaded cells far from its piece's origin: float32
    # positions put noise in each cell's own normal, as on a small decal
    bm = bmesh.new()
    c, u, w = (CHIP[k] for k in ("CHIP_CENTRE", "CHIP_U", "CHIP_V"))
    n, step = CHIP["CHIP_CELLS"], CHIP["CHIP_STEP"]
    grid = [[bm.verts.new(build.B(*(c[a] + (i - n / 2) * step * u[a] + (j - n / 2) * step * w[a]
                                    for a in range(3))))
             for j in range(n + 1)] for i in range(n + 1)]
    for i in range(n):
        for j in range(n):
            bm.faces.new((grid[i][j], grid[i + 1][j], grid[i + 1][j + 1], grid[i][j + 1]))
    root = build.piece("Chip")
    build.mesh_obj("body", bm, mats["Fill"], root, smooth=False, props=PROPS)
    pack.register(root, view=view, origin="floor, under the middle",
                  recipe=Recipe("assembly", "build.py"),
                  listed=[Listed("body", "A chip", "a drawing", 0.001, None)],
                  done="A chip.", size_class="piece", kind="box")
    names = ["Chip"]
    placements = {
        "chip": LayoutPlacement("chip", pack_name, "Chip", (0.0, 0.0, 0.0), (0, 0, 0, 1)),
    }
elif which == "arc_on_panel":
    # an open smooth tube bent along a flat arc, floating over a panel (`ARC`)
    add("Panel", box(*ARC_PANEL))
    corners, faces = ARC_MESH
    bm = bmesh.new()
    made = [bm.verts.new(build.B(*c)) for c in corners]
    for face in faces:
        bm.faces.new([made[i] for i in face])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    add("Arc", bm, smooth=True)
    names = ["Panel", "Arc"]
    placements = {
        "panel": LayoutPlacement("panel", pack_name, "Panel", (0.0, 0.0, 0.0), (0, 0, 0, 1)),
        "arc": LayoutPlacement("arc", pack_name, "Arc", (0.0, 0.0, 0.0), (0, 0, 0, 1)),
    }
elif which == "room":
    # a floor, a wall and a lamp, every length in metres times ROOM_U (the style's units per
    # metre): the lamp's shade is a closed shell round its bulb, whose light is declared on it
    U = ROOM_U

    def part_props(name):
        return {"listed": name, "group": name, "shape": "box"}

    def shell(half, wall, centre):
        """Two nested boxes in one mesh; the inner one's normals point into the cavity."""
        bm = bmesh.new()
        for h, inside in ((half, False), (half - wall, True)):
            made = bmesh.ops.create_cube(bm, size=1.0)["verts"]
            for v in made:
                sx, sy, sz = (1 if c > 0 else -1 for c in v.co)
                v.co = Vector(build.B(sx * h * U, (centre + sz * h) * U, -sy * h * U))
            if inside:
                bmesh.ops.reverse_faces(bm, faces=list({f for v in made for f in v.link_faces}))
        return bm

    add("Floor", box(-1 * U, 1 * U, -0.2 * U, 0, -1 * U, 1 * U, cuts=7))
    add("Wall", box(-1 * U, 1 * U, 0, 1.5 * U, -1.1 * U, -1 * U))
    lamp = build.piece("Lamp")
    for part, bm in (("base", box(-0.03 * U, 0.03 * U, 0, 1.05 * U, -0.03 * U, 0.03 * U)),
                     ("shade", shell(0.15, 0.01, 1.2)),
                     ("bulb", box(-0.03 * U, 0.03 * U, 1.17 * U, 1.23 * U, -0.03 * U, 0.03 * U))):
        build.mesh_obj(part, bm, mats["Fill"], lamp, smooth=False, props=part_props(part))
    pack.register(lamp, view=view, origin="floor, under the base",
                  recipe=Recipe("assembly", "build.py"),
                  listed=[Listed(part, "A box", "a drawing", 0.01, None)
                          for part in ("base", "shade", "bulb")],
                  done="A lamp.", size_class="piece", kind="box")
    pack.light(lamp, "bulb", kind="point", point=(0.0, 1.2 * U, 0.0), part="bulb",
               glow=("bulb", "shade"), radius=0.02 * U, why="a test bulb at the shade's centre")
    names = ["Floor", "Wall", "Lamp"]
    placements = {
        "floor": LayoutPlacement("floor", pack_name, "Floor", (0.0, 0.0, 0.0), (0, 0, 0, 1)),
        "wall": LayoutPlacement("wall", pack_name, "Wall", (0.0, 0.0, 0.0), (0, 0, 0, 1)),
        "lamp": LayoutPlacement("lamp", pack_name, "Lamp", (0.5 * U, 0.0, 0.3 * U),
                                (0, 0, 0, 1), rests_on="floor"),
    }
else:
    add("Plank", box(-0.125, 0.125, 0, 0.25, -0.125, 0.125, uv_cells=1))
    add("Board", box(-0.125, 0.125, 0, 0.25, -0.125, 0.125))
    add("Hidden", box(-0.125, 0.125, 0, 0.25, -0.125, 0.125))
    add("Wall", box(-3, 3, 0, 4, -0.05, 0.05))
    # two parts that share one mesh (an instance), and a face narrower than the ray spacing
    twin = build.piece("Twin")
    left = build.mesh_obj("left", box(-0.05, 0.05, 0, 0.2, -0.05, 0.05), mats["Fill"], twin,
                          smooth=False, props=PROPS)
    right = bpy.data.objects.new("Twin/right", left.data)
    bpy.context.scene.collection.objects.link(right)
    right.parent = twin
    right.location = (0.3, 0, 0)
    build.tag(right, "Twin", "right", listed="body", group="body", shape="box")
    pack.register(twin, view=view, origin="floor, under the left part",
                  recipe=Recipe("assembly", "build.py"),
                  listed=[Listed("body", "A box", "a drawing", 0.01, None)],
                  done="Two boxes.", size_class="piece", kind="box")
    add("Wire", box(-0.002, 0.002, 0, 0.004, -0.002, 0.002))
    names = ["Plank", "Board", "Hidden", "Wall", "Twin", "Wire"]
    placements = {
        "wall": LayoutPlacement("wall", pack_name, "Wall", (0.0, 0.0, 0.0), (0, 0, 0, 1)),
        "plank": LayoutPlacement("plank", pack_name, "Plank", (-0.6, 1.0, 1.0), (0, 0, 0, 1)),
        "board": LayoutPlacement("board", pack_name, "Board", (0.6, 1.0, 1.0), (0, 0, 0, 1)),
        "hidden": LayoutPlacement("hidden", pack_name, "Hidden", (0.0, 1.0, -1.0), (0, 0, 0, 1)),
        "twin": LayoutPlacement("twin", pack_name, "Twin", (-0.15, 2.0, 1.0), (0, 0, 0, 1)),
        # 4 mm across, centred on the camera's axis: between two grid rays
        "wire": LayoutPlacement("wire", pack_name, "Wire", (0.0, 1.498, 1.0), (0, 0, 0, 1)),
    }
built = pack.finish(names, glb_options=build.DRACO if which == "draco_cap" else None)
export_pieces(built, Path(scene), pieces=names)
(Path(scene) / "layouts").mkdir(parents=True, exist_ok=True)
write_layout(Layout(name=which, frame="gltf", placements=placements, stands={}),
             Path(scene) / "layouts" / f"{which}.json")
runner.done()
'''

# The contact scenes: placement id -> (piece, position, rests_on). The block is 0.4 m square, so
# its footprint edges lie at its position's x and z, plus or minus 0.2. CHOICE: every footprint
# edge, in the slab's own frame, is off the slab's 0.25 m cell lines, so each cell it touches is
# cut by it (the slab's own x and z run -1 to 1).
CONTACT_SCENES = {
    # footprint x -0.13 to 0.27, z -0.09 to 0.31
    "box_off_grid": {"slab": ("Slab", (0.0, 0.0, 0.0), None),
                     "block": ("Block", (0.07, 0.2, 0.11), "slab")},
    # CHOICE: x to 1.0, the slab's rim, so the footprint's far edge runs along the polygon's edge
    "box_flush": {"slab": ("Slab", (0.0, 0.0, 0.0), None),
                  "block": ("Block", (0.8, 0.2, 0.11), "slab")},
    # CHOICE: 0.1 m above the slab, so nothing touches and nothing is cut
    "box_lifted": {"slab": ("Slab", (0.0, 0.0, 0.0), None),
                   "block": ("Block", (0.07, 0.3, 0.11), None)},
    "sheet_seen_below": {"sheet": ("Sheet", (0.0, 0.0, 0.0), None),
                         "block": ("Block", (0.07, 0.0, 0.11), "sheet")},
    # CHOICE: two slabs 4 m apart, a block on each, at different off-grid spots in the slab's frame
    # (footprint x -0.13 to 0.27, z -0.09 to 0.31; and x -0.39 to 0.01, z -0.33 to 0.07)
    "slab_twice": {"slab_a": ("Slab", (-2.0, 0.0, 0.0), None),
                   "slab_b": ("Slab", (2.0, 0.0, 0.0), None),
                   "block_a": ("Block", (-1.93, 0.2, 0.11), "slab_a"),
                   "block_b": ("Block", (1.81, 0.2, -0.13), "slab_b")},
}
STRIP_SCENES = ("curled_panel", "washer", "eight_frame")
PACK_NAMES = {"box_on_slab": "yard", "shelf": "stock", "tube": "pipe", "chip": "decal",
              "mixed": "lot", "room": "hall", "box_off_grid": "yard", "box_flush": "yard",
              "box_lifted": "yard", "sheet_seen_below": "film", "slab_twice": "yard",
              "curled_panel": "swatch", "washer": "ring", "eight_frame": "loop",
              "sliver_cap": "cap", "plaque": "sign", "draco_cap": "cap", "mirror": "glass",
              "taped_cone": "shade", "ringed_tube": "holder", "slots": "gaps",
              "arc_on_panel": "rail"}
PACKS = PACK_NAMES
# The slot scene. CHOICE: a panel 0.2 m wide and 0.4 m tall of 20 x 10 quads, each 1 cm wide and
# 4 cm tall, facing +z at z = 0; a roll 0.2 m long of radius 5 cm, 12 facets round (each 2.6 cm
# across) and 20 rings 1 cm apart, its axis along x at y 0.3. Each sits behind two boards 2 cm
# deep with a 5 mm slot between them; the camera (`CAMERAS["slots"]`) stands 2.9 m in front at
# y 0.5, 20 degrees across, so its 256 rays a side are 2 x 2.9 x tan(10 deg) / 256 = 4.0 mm apart
# there, and the boards stand clear of each part (1 cm), so nothing touches and nothing is cut.
# Past the board edges a ray reaches the panel from 1.7 to 8.2 mm above its row of quads at
# y 0.70 ((0.701 - 0.5) x 0.01 / 2.89 above the low board, (0.706 - 0.5) x 0.03 / 2.87 above the
# high one), and the roll from 1.9 to 8.3 mm above its axis, on the facet whose lower edge is the
# axis: the row below is hidden, and the far half of each quad shows a corner at most
# 8.2 x 1 / 4 = 2 mm wide, under the ray spacing, while its centroid, 2/3 of the quad up, is
# behind the high board.
SLOTS = {"half_width": 0.1, "panel_y": (0.5, 0.9), "panel_cells": (20, 10),
         "panel_slot": (0.701, 0.706), "panel_board_y": (0.45, 0.95), "panel_board_z": (0.01, 0.03),
         "roll_axis_y": 0.3, "roll_radius": 0.05, "roll_sides": 12, "roll_rings": 20,
         "roll_slot": (0.304, 0.309), "roll_board_y": (0.2, 0.4), "roll_board_z": (0.06, 0.08),
         "board_half_width": 0.12}
# The mirror scene. Its one material: white, full metal, and roughness 0, the least the loader
# takes (`_blend` in `core/manifest/fields.py`: a roughness from 0 to 1).
MIRROR = {"mirror": {"base": [1.0, 1.0, 1.0], "metal": 1.0, "roughness": 0.0,
                     "why": "a test mirror: full metal at the least roughness the loader takes"}}
MATERIALS = {"mirror": MIRROR}
# CHOICE: the mirror is 0.4 m square, x -0.2 to 0.2 and y 0.8 to 1.2, in the plane z = 0.
MIRROR_RECT = (-0.2, 0.2, 0.8, 1.2)
# CHOICE: the camera looks straight at the mirror's middle from 0.35 m, 10 degrees across, so the
# mirror fills its picture (it sees 0.03 m either side) and every ray it reflects runs within
# 5 degrees of +z. The light is a 4 m square 0.5 m in front of the mirror, facing it: a reflected
# ray meets the light's plane within 0.5 tan(5 deg) + 0.03 = 0.08 m of its middle (from the
# reflection point, 0.4 tan(5 deg) = 0.04 m), against a 2 m half side, so every reflected ray,
# in Cycles and in the browser, lands on the light's uniform face, far from its edge.
# CHOICE, on purpose: the light also fills the half of the sphere the mirror faces (its edge lies
# 79 degrees off the normal at the point), the one case where three.js's two reflection terms
# both read the face, so `test_reflect_units.py` measures the pictures' units; a smaller light
# reads darker in the browser, as that file records.
MIRROR_LIGHTS = {"key": {"kind": "area", "position": [0.0, 1.0, 0.5], "direction": [0, 0, -1],
                         "size": [4.0, 4.0], "layer": "key"}}
# CHOICE: the point is 0.1 m in front of the mirror's middle, between the mirror and the light.
# `size` 64 (a 64 x 32 picture, 5.6 degrees a pixel): the reflected rays lie within 5 degrees of
# +z and the light's edge 79 degrees out, so no pixel the mirror reads is near an edge. `samples`
# 4: a pixel wholly on a light's uniform face takes the face's value at any count (as in
# `test_bake_reflect.py`).
MIRROR_POINT = {"front": {"position": [0.0, 1.0, 0.1], "size": 64, "samples": 4,
                          "why": "in front of the mirror's middle, where the mirror is seen"}}
# The strip scenes (`test_bake_strips.py`): thin parts, each lit by one area light and seen by one
# camera, at the default 16 texels per metre.
# `curled_panel`: a panel `thick` (6 mm) thick and `width` wide, flat for `flat` metres from its
# foot, then curled back (toward -z) through `turn` degrees in `steps` flat-shaded steps over
# `curl` metres of its middle line, as the swatch bar's panels are. The curl's steps are 10 degrees
# apart, so a seam between two has a bend of 0.17, under 1.
PANEL = {"width": 0.4, "thick": 0.006, "flat": 0.4, "curl": 0.2, "turn": 60, "steps": 6}
# `washer`: a flat ring face, 4 mm wide, 32 sides round.
WASHER = {"inner": 0.096, "outer": 0.1, "sides": 32}
# `eight_frame`: a flat frame of 4 mm cells, 9 by 5, with a 3 by 3 hole at each side of the middle
# bar.
FRAME_CELL = 0.004
FRAME_CELLS = (9, 5)
# The banded scenes (`test_bake_cut_slivers.py`): a faceted lathe part with a band whose inner face
# lies on its facets, so the contact cut splits each facet's straight side edges at the band's two
# heights. CHOICE: the sizes, facet counts and heights of the table lamp bar's shade and pale hem
# tape (`taped_cone`) and of its lampholder's threaded sleeve and shade ring (`ringed_tube`), built
# with the same float arithmetic, because on those parts the cut once left triangles of three
# corners on one edge. Each part: ([(radius, y)], facets, turn of the first facet, closed loop).
_INCH, _MM = 0.0254, 0.001
_SHADE_H = 11.8 * _INCH
_R0, _R1 = 16 * _INCH / 2, 0.66 * 16 * _INCH / 2
_FOOT = 29.5 * _INCH - _SHADE_H
_COS = _SHADE_H / math.hypot(_SHADE_H, _R0 - _R1)


def _cone_r(y: float) -> float:
    return _R0 + (_R1 - _R0) * y / _SHADE_H


_TAPE = [(_cone_r(y), y) for y in (1 * _MM, 1 * _MM + 8 * _MM)]
_SLEEVE_R, _BODY_TOP = 17 * _MM, _FOOT - 2 * _MM
_HOLDER = _BODY_TOP - 40 * _MM - 10 * _MM
BANDED_SCENES = {
    "taped_cone": {
        "shade": ([(r, _FOOT + y) for r, y in ((_R0 - 2 * _MM / _COS, 0.0), (_R0, 0.0),
                                               (_R1, _SHADE_H), (_R1 - 2 * _MM / _COS, _SHADE_H))],
                  120, -math.pi / 120, True),
        "tape": ([(r, _FOOT + y) for r, y in (
            (_TAPE[0][0], _TAPE[0][1]), (_TAPE[0][0] + 1 * _MM / _COS, _TAPE[0][1]),
            (_TAPE[1][0] + 1 * _MM / _COS, _TAPE[1][1]), (_TAPE[1][0], _TAPE[1][1]))],
                 120, -math.pi / 120, True),
    },
    "ringed_tube": {
        "sleeve": ([(r, _HOLDER + y) for r, y in ((0.0, 50 * _MM), (_SLEEVE_R, 50 * _MM),
                                                  (_SLEEVE_R, 50 * _MM + 15 * _MM),
                                                  (0.0, 50 * _MM + 15 * _MM))], 38, 0.0, False),
        "ring": ([(r, _BODY_TOP + 3 * _MM + y) for r, y in (
            (_SLEEVE_R, 0.0), (_SLEEVE_R + 5.5 * _MM, 0.0), (_SLEEVE_R + 5.5 * _MM, 3.5 * _MM),
            (_SLEEVE_R, 3.5 * _MM))], 38, 0.0, True),
    },
}
# The table lamp bar's shade with both its bindings (`test_bake_cut_frame.py`): the shade and its
# lower tape as in `taped_cone`, and the upper tape from 5 mm to 1 mm below the shade's top, 1 mm
# thick, as the bar builds it.
_TOP_TAPE = [(_cone_r(y), y) for y in (_SHADE_H - 5 * _MM, _SHADE_H - 1 * _MM)]
BOUND_SHADE = {
    "shade": BANDED_SCENES["taped_cone"]["shade"],
    "hem_low": BANDED_SCENES["taped_cone"]["tape"],
    "hem_top": ([(r, _FOOT + y) for r, y in (
        (_TOP_TAPE[0][0], _TOP_TAPE[0][1]), (_TOP_TAPE[0][0] + 1 * _MM / _COS, _TOP_TAPE[0][1]),
        (_TOP_TAPE[1][0] + 1 * _MM / _COS, _TOP_TAPE[1][1]), (_TOP_TAPE[1][0], _TOP_TAPE[1][1]))],
                120, -math.pi / 120, True),
}


def panel_profile() -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """The panel's two faces as (y, z) points from the foot to the curl's tip: (front, back).

    The middle line rises `flat` metres, then turns toward -z by `turn / steps` degrees more at
    each of `steps` joints, each step `curl / steps` long. Each face is `thick / 2` off the middle
    line, joined with a mitre so every step is exactly `thick` thick."""
    angles = [0.0] + [math.radians(PANEL["turn"] * (k + 1) / PANEL["steps"])
                      for k in range(PANEL["steps"])]
    lengths = [PANEL["flat"]] + [PANEL["curl"] / PANEL["steps"]] * PANEL["steps"]
    mid = [np.zeros(2)]
    for a, ln in zip(angles, lengths):
        mid.append(mid[-1] + ln * np.array([math.cos(a), -math.sin(a)]))
    normals = [np.array([math.sin(a), math.cos(a)]) for a in angles]  # toward +z
    front, back = [], []
    for i, p in enumerate(mid):
        if i in (0, len(mid) - 1):
            n = normals[min(i, len(normals) - 1)]
            shift = n * PANEL["thick"] / 2
        else:
            n = normals[i - 1] + normals[i]
            n = n / np.linalg.norm(n)
            shift = n * PANEL["thick"] / 2 / float(n @ normals[i])
        front.append(tuple((p + shift).tolist()))
        back.append(tuple((p - shift).tolist()))
    return front, back


PANEL_FRONT, PANEL_BACK = panel_profile()

# The sliver scenes (`test_bake_slivers.py`): a flat face holding sliver triangles, on a plane
# normal to an axis, so every corner lies exactly on it and the .glb stores each triangle's normal
# exactly as the face's. Blender's import holds those normals as encoded custom normals, and
# reading them back tilts a sliver's: measured on these scenes' .glb, the stored front normals
# are exact while the read ones move by up to 2.7e-4 on the cap's ears and 2.9e-4 on the plaque's
# (`test_a_sliver_stays_in_its_face` fails on both when the bake reads them). Each flat face is
# one polygon that the exporter cuts into triangles, as the bar's cap is: built as separate
# triangles, the plaque's front came out of the export with its file normals already tilted by up
# to 3e-4, a different fault that these scenes do not test.
# `sliver_cap`: the swatch bar's panel cap (`board/panel_Velvet`): ear triangles of two 6.096 mm
# sides, 0.2815 mm high over their chord, along the outer side of a band 6 mm wide (the panel's
# thickness), 1.35 m out along x, as the bar's cap lies in the plane x = 1.35 of its mesh.
EAR = {"side": 6.096e-3, "height": 0.2815e-3, "band": 0.006, "ears": 6, "out": 1.35}
# `plaque`: a round plaque 5 mm thick, a different kind of piece: its front is one polygon of 128
# rim corners, which the exporter cuts into triangles, among them ears of three rim corners in a
# row; its rim side meets the front at a right angle (a real crease). Its radius gives an ear of
# three rim corners the swatch ear's altitude, so only the shape and the place differ:
# R = height / (1 - cos(2 pi / 128)), about 0.234 m; the ears' sides are 2 R sin(pi / 128).
PLAQUE = {"sides": 128, "thick": 0.005, "out": 0.9}
PLAQUE["radius"] = EAR["height"] / (1 - math.cos(2 * math.pi / PLAQUE["sides"]))
SLIVER_NORMALS = {"sliver_cap": (1.0, 0.0, 0.0), "plaque": (0.0, 1.0, 0.0)}


def plane_frame(normal) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(n, u, v): a unit normal and two unit directions spanning its plane, u x v = n."""
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    u = np.cross([0.3, 1.0, 0.0], n)
    u /= np.linalg.norm(u)
    return n, u, np.cross(n, u)


def sliver_mesh(name: str) -> tuple[list, list, list[int]]:
    """(corners in glTF metres, faces as corner indices counter-clockwise seen from the plane's
    normal, the indices of the faces in the flat face) of sliver scene `name`."""
    n, u, v = plane_frame(SLIVER_NORMALS[name])
    if name == "sliver_cap":
        centre = EAR["out"] * n
        turn = 2 * math.asin(EAR["height"] / EAR["side"])  # the outline's turn at each ear's tip
        outer, heading = [np.zeros(2)], 0.0
        for _ in range(2 * EAR["ears"]):
            outer.append(outer[-1] + EAR["side"] * np.array([math.cos(heading), math.sin(heading)]))
            heading += turn
        inner = []
        for i in range(0, len(outer), 2):  # 6 mm in, along the outline's left normal
            ahead = outer[min(i + 1, len(outer) - 1)] - outer[max(i - 1, 0)]
            inner.append(outer[i] + EAR["band"] * np.array([-ahead[1], ahead[0]])
                         / np.linalg.norm(ahead))
        flat = outer + inner
        k = len(outer)
        # one polygon, as the bar's cap is: out along the outline, back along the inside; the
        # exporter triangulates it
        faces = [list(range(k)) + list(range(len(flat) - 1, k - 1, -1))]
        corners = [centre + x * u + y * v for x, y in flat]
        return [c.tolist() for c in corners], faces, list(range(len(faces)))
    sides, radius = PLAQUE["sides"], PLAQUE["radius"]
    centre = PLAQUE["out"] * n
    rim = [centre + radius * (math.cos(2 * math.pi * j / sides) * u
                              + math.sin(2 * math.pi * j / sides) * v) for j in range(sides)]
    corners = rim + [r - PLAQUE["thick"] * n for r in rim]
    faces = [list(range(sides))]  # the front, one polygon; the exporter triangulates it
    front = [0]
    faces.append(list(range(2 * sides - 1, sides - 1, -1)))  # the back, facing -n
    for j in range(sides):
        nj = (j + 1) % sides
        faces.append([nj, j, sides + j, sides + nj])  # the rim, facing out
    return [c.tolist() for c in corners], faces, front


SLIVER_MESHES = {name: sliver_mesh(name)[:2] for name in SLIVER_NORMALS}
STRIP_LIGHTS = {
    "curled_panel": {"key": {"kind": "area", "position": [-0.3, 1.0, 1.0],
                             "direction": [0.3, -0.7, -1.0], "size": [1.0, 1.0],
                             "layer": "key"}},
    "washer": {"key": {"kind": "area", "position": [0.0, 0.6, 0.0], "direction": [0, -1, 0],
                       "size": [0.5, 0.5], "layer": "key"}},
    "eight_frame": {"key": {"kind": "area", "position": [0.0, 0.6, 0.0], "direction": [0, -1, 0],
                            "size": [0.5, 0.5], "layer": "key"}},
}
# The chip: 30 x 30 cells of 0.2 mm (a 6 mm sheet), about 0.8 m from its piece's origin, on a plane
# tilted off every axis. Its normal is CHIP_N; CHIP_U and CHIP_V span it (U x V = N).
_N = np.array([0.2, 0.15, 1.0]) / np.linalg.norm([0.2, 0.15, 1.0])
_U = np.cross([0.3, 1.0, 0.0], _N)
_U /= np.linalg.norm(_U)
CHIP = {"CHIP_CENTRE": [0.6, 0.4, 0.3], "CHIP_U": _U.tolist(), "CHIP_V": np.cross(_N, _U).tolist(),
        "CHIP_N": _N.tolist(), "CHIP_CELLS": 30, "CHIP_STEP": 0.0002}
# The tube: 5 mm across, 30 cm long, 16 faces round, 30 rings along.
TUBE = {"TUBE_RADIUS": 0.0025, "TUBE_LENGTH": 0.3, "TUBE_SIDES": 16, "TUBE_RINGS": 30}
# Its axis runs along x at this height; three cameras 120 degrees apart round it, 0.5 m off.
TUBE_AXIS_Y = 0.5 + TUBE["TUBE_RADIUS"]


def _round_tube(angle_deg: float) -> dict:
    a = math.radians(angle_deg)
    return {"position": [0, TUBE_AXIS_Y + 0.5 * math.cos(a), 0.5 * math.sin(a)],
            "target": [0, TUBE_AXIS_Y, 0], "fov_deg": 40, "aspect": 1}




def bent_tube(centre, frame, radius: float, sides: int, steps: int,
              closed: bool) -> tuple[list, list]:
    """A smooth round tube's corners and triangles (glTF axes) along a centre line: `centre(t)`
    and `frame(t)` (two unit vectors square to the line) for t in [0, 1], `steps` sections along
    (the last joined to the first when `closed`), `sides` corners round each. Each quad between
    two sections is split in two along one diagonal, as a cord's mesh is."""
    count = steps if closed else steps + 1
    points = []
    for i in range(count):
        t = i / steps
        c, (u, v) = np.asarray(centre(t)), frame(t)
        for k in range(sides):
            a = 2 * math.pi * k / sides
            points.append((c + radius * (math.cos(a) * np.asarray(u)
                                         + math.sin(a) * np.asarray(v))).tolist())
    faces = []
    for i in range(steps):
        j = (i + 1) % count
        for k in range(sides):
            a, b = i * sides + k, j * sides + k
            c, d = j * sides + (k + 1) % sides, i * sides + (k + 1) % sides
            faces += [[a, b, c], [a, c, d]]
    return points, faces


def _flat_arc(bend: float, turn_deg: float, y: float):
    """The centre line and frame of an arc of radius `bend` round the y axis at height `y`, from
    -turn/2 to turn/2 about +x: (outward, up) is the frame."""
    half = math.radians(turn_deg) / 2

    def at(t):
        return -half + 2 * half * t

    return (lambda t: (bend * math.cos(at(t)), y, bend * math.sin(at(t))),
            lambda t: ((math.cos(at(t)), 0.0, math.sin(at(t))), (0.0, 1.0, 0.0)))


# The arc scene and the cord ring (`test_bake_cut_shows.py`). CHOICE: both tubes are the armchair
# bar's piping cord, 2.5 mm in radius (`piping` in its `armchair_build.py`), 12 corners round;
# the arc is 120 degrees of a 0.15 m radius in 40 steps, the ring a whole turn of that radius in
# 64 steps. The arc floats 2 cm over a 0.6 m panel 2 cm thick: clear of it, so nothing is cut or
# held, and low enough that the panel's far cameras see its underside only at a graze.
ARC = {"radius": 0.0025, "sides": 12, "bend": 0.15, "turn": 120, "steps": 40, "gap": 0.02,
       "panel": 0.3, "panel_thick": 0.02, "ring_steps": 64}
ARC_MESH = bent_tube(*_flat_arc(ARC["bend"], ARC["turn"], ARC["gap"] + ARC["radius"]),
                     ARC["radius"], ARC["sides"], ARC["steps"], closed=False)
ARC_PANEL = (-ARC["panel"], ARC["panel"], -ARC["panel_thick"], 0.0, -ARC["panel"], ARC["panel"])
# The cord ring lies on a cushion slab (the panel), touching it; the raised ring floats at the
# arc's height over it.
CORD_MESH = bent_tube(*_flat_arc(ARC["bend"], 360, ARC["radius"]), ARC["radius"], ARC["sides"],
                      ARC["ring_steps"], closed=True)
RAISED_CORD_MESH = bent_tube(*_flat_arc(ARC["bend"], 360, ARC["gap"] + ARC["radius"]),
                             ARC["radius"], ARC["sides"], ARC["ring_steps"], closed=True)
# CHOICE: the arc's cameras. `near` stands 0.37 m from the arc's middle, above its inner side and
# 40 degrees across; `far` 2.4 m out past its outer side, and `low_in`, `low_out` 2.5 m out on
# either side at 5 mm over the panel's top, beyond its edge, each 10 degrees across. The low ones
# are the only cameras under the tube (its underside is 2 cm up): they see that underside at about
# a third of a degree.
_ARC_MID = [ARC["bend"], ARC["gap"] + ARC["radius"], 0.0]
ARC_CAMERAS = {
    "near": {"position": [-0.1, 0.25, 0.0], "target": _ARC_MID, "fov_deg": 40, "aspect": 1},
    "far": {"position": [2.55, 0.4, 0.0], "target": _ARC_MID, "fov_deg": 10, "aspect": 1},
    "low_in": {"position": [-2.35, 0.005, 0.0], "target": [ARC["bend"], 0.02, 0.0],
               "fov_deg": 10, "aspect": 1},
    "low_out": {"position": [2.65, 0.005, 0.0], "target": [ARC["bend"], 0.02, 0.0],
                "fov_deg": 10, "aspect": 1},
}
# CHOICE: the cord ring's cameras: eight round it, 0.8 m from its middle and 35 degrees up, 40
# degrees across; none sees under the slab's top, so the ring's underside, against the slab, shows
# nothing.
CORD_CAMERAS = {
    f"round{i}": {"position": [0.8 * math.cos(math.radians(35)) * math.cos(math.radians(a)),
                               0.8 * math.sin(math.radians(35)),
                               0.8 * math.cos(math.radians(35)) * math.sin(math.radians(a))],
                  "target": [0.0, 0.0, 0.0], "fov_deg": 40, "aspect": 1}
    for i, a in enumerate(range(0, 360, 45))}
# CHOICE: the raised ring's cameras: those eight, and four 2.5 m out at 5 mm over the slab's top,
# 90 degrees apart, 10 degrees across, which see its underside at a graze, as the arc's low ones.
RAISED_CORD_CAMERAS = {**CORD_CAMERAS, **{
    f"low{i}": {"position": [2.5 * math.cos(math.radians(a)), 0.005,
                             2.5 * math.sin(math.radians(a))],
                "target": [0.0, 0.02, 0.0], "fov_deg": 10, "aspect": 1}
    for i, a in enumerate(range(0, 360, 90))}}
# CHOICE: one area light 0.6 m off the arc's inner side, a little above it, facing it: it lights
# the inner side and leaves the underside to the panel's bounce.
ARC_LIGHTS = {"key": {"kind": "area", "position": [-0.45, 0.25, 0.0],
                      "direction": [0.6, -0.23, 0.0], "size": [0.3, 0.3], "layer": "key"}}

# The room: a 2 m square floor, a wall behind it, a lamp whose bulb sits in a closed shade (a
# 0.3 m box, 0.01 m wall) at (0.5, 1.2, 0.3). It is built at ROOM_U units per metre.
_SHADE = (0.5, 1.2, 0.3)
_CAVITY = 0.14 + 0.005  # the cavity's half side (0.28 m across), grown by half the wall
# A world box round the shade's cavity, min and max corner, in metres at one unit per metre.
ROOM_SHADE_CAVITY = (tuple(c - _CAVITY for c in _SHADE), tuple(c + _CAVITY for c in _SHADE))


def room_cameras(u: float) -> dict:
    """The room's cameras at `u` units per metre: `top` and `front` see the floor and the wall;
    `inside` hangs in the shade's cavity, 0.12 m from its centre along -x, looking along +x at
    the bulb and the cavity's +x wall."""
    def cam(position, target, fov):
        return {"position": [c * u for c in position], "target": [c * u for c in target],
                "fov_deg": fov, "aspect": 1}
    return {"top": cam((0, 3, 0), (0, 0, 0), 60),
            "front": cam((0, 0.75, 2), (0, 0.75, -1), 60),
            "inside": cam((_SHADE[0] - 0.12, _SHADE[1], _SHADE[2]), _SHADE, 90)}


CAMERAS = {
    "room": room_cameras(1.0),
    "box_on_slab": {"top": {"position": [0, 3, 0], "target": [0, 0, 0], "fov_deg": 60,
                            "aspect": 1}},
    "box_off_grid": {"top": {"position": [0, 3, 0], "target": [0, 0, 0], "fov_deg": 60,
                             "aspect": 1}},
    "box_flush": {"top": {"position": [0, 3, 0], "target": [0, 0, 0], "fov_deg": 60,
                          "aspect": 1}},
    "box_lifted": {"top": {"position": [0, 3, 0], "target": [0, 0, 0], "fov_deg": 60,
                           "aspect": 1}},
    # the second camera hangs under the sheet and sees its underside, the footprint included
    "sheet_seen_below": {"top": {"position": [0, 3, 0], "target": [0, 0, 0], "fov_deg": 60,
                                 "aspect": 1},
                         "below": {"position": [0, -3, 0], "target": [0, 0, 0], "fov_deg": 60,
                                   "aspect": 1}},
    # One camera 8 m straight over each block's centre, so a block hides only a thin strip of slab
    # beside it from its own camera (0.2 m x 0.5 m / 7.3 m, about 1.4 cm); together the two see
    # both whole slabs.
    "slab_twice": {"over_a": {"position": [-1.93, 8, 0.11], "target": [-1.93, 0, 0.11],
                              "fov_deg": 60, "aspect": 1},
                   "over_b": {"position": [1.81, 8, -0.13], "target": [1.81, 0, -0.13],
                              "fov_deg": 60, "aspect": 1}},
    # from the front, left and above: it sees the front faces, the left cap and the curl's tip
    "curled_panel": {"view": {"position": [-0.5, 0.7, 1.0], "target": [0, 0.3, 0],
                              "fov_deg": 50, "aspect": 1}},
    "washer": {"top": {"position": [0, 0.5, 0], "target": [0, 0, 0], "fov_deg": 30, "aspect": 1}},
    "eight_frame": {"top": {"position": [0, 0.2, 0], "target": [0, 0, 0], "fov_deg": 30,
                            "aspect": 1}},
    "shelf": {"front": {"position": [0, 1.5, 5], "target": [0, 1.5, 0], "fov_deg": 40,
                        "aspect": 1}},
    "tube": {f"round{i}": _round_tube(angle) for i, angle in enumerate((0, 120, 240))},
    "mixed": {"above": {"position": [0.3, 1.5, 0.4], "target": [0.3, 0.0, 0.0], "fov_deg": 50,
                        "aspect": 1}},
    "chip": {"face": {"position": (np.array(CHIP["CHIP_CENTRE"]) + 0.1 * _N).tolist(),
                      "target": CHIP["CHIP_CENTRE"], "fov_deg": 20, "aspect": 1}},
    "slots": {"front": {"position": [0.0, 0.5, 2.9], "target": [0.0, 0.5, 0.0], "fov_deg": 20,
                        "aspect": 1}},
    "mirror": {"front": {"position": [0.0, 1.0, 0.35], "target": [0.0, 1.0, 0.0], "fov_deg": 10,
                         "aspect": 1}},
    # the lamp bar's near camera, 0.5 m in front of the shade's foot; and one 0.25 m in front of
    # the ring: each sees the band and the part above and below it, not the part under it
    "taped_cone": {"near": {"position": [0.0, 0.42, 0.5], "target": [0.0, 0.42, 0.0],
                            "fov_deg": 50, "aspect": 1}},
    "ringed_tube": {"near": {"position": [0.0, 0.455, 0.25], "target": [0.0, 0.455, 0.0],
                             "fov_deg": 30, "aspect": 1}},
    "arc_on_panel": ARC_CAMERAS,
}
# each sliver scene's camera `face` faces its flat face: the cap's corners' mean from 0.15 m, the
# plaque's front centre (the mean of its front corners) from 0.8 m
for _name, _back in (("sliver_cap", 0.15), ("plaque", 0.8)):
    _corners = np.array(SLIVER_MESHES[_name][0])
    _mid = _corners[:PLAQUE["sides"]].mean(axis=0) if _name == "plaque" else _corners.mean(axis=0)
    _n, _u, _ = plane_frame(SLIVER_NORMALS[_name])
    CAMERAS[_name] = {"face": {"position": (_mid + _back * _n).tolist(), "target": _mid.tolist(),
                               "fov_deg": 40, "aspect": 1}}
# and a second plaque camera, low over its front from the +u side, sees the rim side there too
CAMERAS["plaque"]["edge"] = {
    "position": (_mid + 0.8 * _u + 0.1 * _n).tolist(), "target": _mid.tolist(), "fov_deg": 40,
    "aspect": 1}
CAMERAS["draco_cap"] = CAMERAS["sliver_cap"]


def make_scene(tmp_path: Path, name: str, *, units_per_metre: float = 1.0) -> Path:
    """Build fixture `name` into `tmp_path/<name>/`; returns that folder (its `scene/` holds the
    scene). The style carries `units_per_metre`; only `room` builds its sizes from it."""
    bar = tmp_path / name
    bar.mkdir()
    work = tmp_path / f"{name}-work"
    work.mkdir()
    style = work / "style.json"
    data = json.loads((FIXTURES / "shop.style.json").read_text())
    data["units_per_metre"] = units_per_metre
    style.write_text(json.dumps(data))
    table = ""
    if name in MATERIALS:
        table = str(work / "materials.json")
        Path(table).write_text(json.dumps({"materials": MATERIALS[name]}))
    script = work / "build_fixture.py"
    script.write_text(f"MATERIALS_PATH = {table!r}\nMIRROR_RECT = {MIRROR_RECT!r}\n"
                      + "".join(f"{k} = {v!r}\n" for k, v in TUBE.items())
                      + f"CHIP = {CHIP!r}\nROOM_U = {units_per_metre!r}\n"
                      + f"PACK_NAMES = {PACK_NAMES!r}\nCONTACT_SCENES = {CONTACT_SCENES!r}\n"
                      + f"STRIP_SCENES = {STRIP_SCENES!r}\nPANEL = {PANEL!r}\n"
                      + f"PANEL_FRONT = {PANEL_FRONT!r}\nPANEL_BACK = {PANEL_BACK!r}\n"
                      + f"WASHER = {WASHER!r}\nFRAME_CELL = {FRAME_CELL!r}\n"
                      + f"FRAME_CELLS = {FRAME_CELLS!r}\n"
                      + f"SLIVER_MESHES = {SLIVER_MESHES!r}\n"
                      + f"BANDED_SCENES = {BANDED_SCENES!r}\n"
                      + f"SLOTS = {SLOTS!r}\n"
                      + f"ARC_MESH = {ARC_MESH!r}\nARC_PANEL = {ARC_PANEL!r}\n"
                      + BUILD)
    install_bar(bar, PACKS[name], tmp=work / "tmp", script=script, style=style,
                args=lambda out, scene: [str(out), str(scene), str(style), name,
                              str(FIXTURES / "toy.pack.json"),
                              str(FIXTURES / "shop.style.json")],
                sources=[script], timeout=HANG)
    return bar


def write_stage(path: Path, name: str, *, live=(), texels_per_m: float = 16,
                mode: str = "full", cameras: dict | None = None, layers=("lamp",),
                lights: dict | None = None, seed: int = 1, version: int = 1,
                piece_lights: dict | None = None, full_layers=()) -> Path:
    """A stage file for fixture `name`: by default one layer `lamp` with one point light. A
    version 2 file also writes `piece_lights` and `full_layers`."""
    extra = ({"piece_lights": piece_lights or {}, "full_layers": list(full_layers)}
             if version == 2 else {})
    path.write_text(json.dumps({
        **extra, "stage": version, "layout": name, "mode": mode, "texels_per_m": texels_per_m,
        "samples": 16, "seed": seed, "layers": list(layers), "live": list(live),
        "lights": lights if lights is not None else {
            "bulb": {"kind": "point", "position": [0, 2.5, 0], "layer": "lamp"}},
        "cameras": cameras if cameras is not None else CAMERAS[name],
    }))
    return path


def mirror_stage(path: Path) -> Path:
    """The `mirror` scene's stage file: version 2, `full`, one layer `key` holding the area
    light, the camera `front` and the reflection point `front`."""
    path.write_text(json.dumps({
        "stage": 2, "layout": "mirror", "mode": "full", "texels_per_m": 16, "samples": 4,
        "seed": 1, "layers": ["key"], "live": [], "lights": MIRROR_LIGHTS,
        "cameras": CAMERAS["mirror"], "piece_lights": {}, "full_layers": [],
        "reflections": MIRROR_POINT}))
    return path


def read_exr(path: Path) -> np.ndarray:
    """An EXR written as half-float, ZIP (16 scanlines a block), channels B G R or R G B, as a
    (height, width, 3) float32 array in R, G, B order, top row first. Reads nothing else."""
    data = Path(path).read_bytes()
    assert data[:4] == b"\x76\x2f\x31\x01", "not an OpenEXR file"
    at, header = 8, {}
    while data[at] != 0:
        end = data.index(b"\0", at)
        name = data[at:end].decode()
        at = data.index(b"\0", end + 1) + 1
        size = int.from_bytes(data[at:at + 4], "little")
        header[name] = data[at + 4:at + 4 + size]
        at += 4 + size
    at += 1
    box = np.frombuffer(header["dataWindow"], dtype="<i4")
    width, height = int(box[2] - box[0] + 1), int(box[3] - box[1] + 1)
    assert header["compression"][0] == 3, "not ZIP"
    names, raw = [], header["channels"]
    i = 0
    while raw[i] != 0:
        end = raw.index(b"\0", i)
        names.append(raw[i:end].decode())
        assert int.from_bytes(raw[end + 1:end + 5], "little") == 1, "not half-float"
        i = end + 1 + 16
    blocks = -(-height // 16)
    table = np.frombuffer(data[at:at + 8 * blocks], dtype="<u8")
    out = np.zeros((height, width, len(names)), dtype=np.float32)
    for off in table:
        y = int.from_bytes(data[off:off + 4], "little", signed=True) - int(box[1])
        length = int.from_bytes(data[off + 4:off + 8], "little")
        packed = np.frombuffer(zlib.decompress(data[off + 8:off + 8 + length]), dtype=np.uint8)
        deltas = packed.astype(np.int64) - 128
        deltas[0] = packed[0]
        flat = (np.cumsum(deltas) % 256).astype(np.uint8)
        half = (len(flat) + 1) // 2
        joined = np.empty(len(flat), dtype=np.uint8)
        joined[0::2], joined[1::2] = flat[:half], flat[half:]
        rows = min(16, height - y)
        pixels = joined.view("<f2").astype(np.float32).reshape(rows, len(names), width)
        out[y:y + rows] = pixels.transpose(0, 2, 1)
    order = [names.index(c) for c in "RGB"]
    return out[:, :, order]


# --- the contact cut tests' shared helpers --------------------------------------------------------

SUN = {"sun": {"kind": "sun", "position": [0, 5, 0], "direction": [0, -1, 0], "layer": "sun"}}
SLAB_TOP = 0.2  # the slab's top face height, from the fixture
# float32 holds a UV near 4.5 to about 5e-7; the bound is 20 times that
UV_ATOL = 1e-5
# the fixture's shape, as `BUILD` and `CONTACT_SCENES` make it: a block 0.4 m square and 0.5 m high on the slab,
# seen from a camera 8 m up
HALF, BLOCK_HEIGHT, CAMERA_HEIGHT = 0.2, 0.5, 8.0
GRID = 1e5  # world positions are compared to 1e-5 m: float32 holds a metre to about 1e-7


def cut_world(root: Path):
    """The contact scenes under `root`: each scene is built once and each (scene, skip, live,
    only) baked once. Returns `bake_of`, with `bake_of.scene(name)` for the built folder."""
    built: dict[str, Path] = {}
    baked: dict[tuple, tuple[Path, str]] = {}

    def scene(name: str) -> Path:
        if name not in built:
            built[name] = make_scene(root, name)
        return built[name]

    def bake_of(name: str, skip: tuple = (), live: tuple = (),
                only: tuple | None = None) -> tuple[Path, str]:
        """(a folder holding `bake/`, Blender's log) for scene `name` baked with `skip` set, `live`
        placements live, and, with `only`, just the cameras it names."""
        key = (name, skip, live, only)
        if key not in baked:
            bar = scene(name)
            cameras = {k: v for k, v in CAMERAS[name].items() if only is None or k in only}
            stage = write_stage(bar / "stage.json", name, mode="full", lights=SUN,
                                layers=("sun",), live=list(live), cameras=cameras,
                                texels_per_m=16)
            spec = bake.plan_bake(bar / "scene", stage).spec()
            folder = root / (f"{name}-{'-'.join(skip) or 'cut'}-{'-'.join(live) or 'still'}"
                             f"-{'-'.join(only or ()) or 'all'}")
            spec["out"] = str(folder / "bake")
            spec["device"] = "CPU"  # the cut is geometry: the same on any device
            if skip:
                spec["skip"] = list(skip)
            result = runner.run_blender(bake.SCRIPT, [json.dumps(spec)], timeout=HANG)
            assert result.ok, result.log[-2000:]
            baked[key] = (folder, result.log)
        return baked[key]

    bake_of.scene = scene
    return bake_of


def pack_tris(world, name: str, node: str) -> int:
    pack = PACKS[name]
    return len(glb_mesh_attributes(world.scene(name) / f"{pack}.glb", node)["indices"])


def proposals(log: str) -> tuple[int, int]:
    """(polygons proposed, polygons kept) from the bake's `CUT proposed n polygons, kept m` line."""
    found = re.search(r"CUT proposed (\d+) polygons, kept (\d+)", log)
    assert found, "the bake printed no CUT line"
    return int(found[1]), int(found[2])


def baked_tris(folder: Path, name: str, node: str) -> int:
    return len(glb_mesh_attributes(folder / "bake" / f"{name}.glb", node)["indices"])


def top_of(data, node: str) -> np.ndarray:
    """Which of a node's triangles are on the slab's top: facing up, at the top height."""
    p = data.positions[node]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    up = n[:, 1] > 0
    return up & (np.abs(p[:, :, 1] - SLAB_TOP).max(axis=1) < 1e-5)


def collapsed(data, node: str) -> np.ndarray:
    """Which triangles have all three lightmap corners at one UV point."""
    uv = data.uv[node]
    return (uv[:, 0] == uv[:, 1]).all(axis=1) & (uv[:, 0] == uv[:, 2]).all(axis=1)


def groups(corners: np.ndarray, grid: float) -> int:
    """How many groups of triangles (n, 3, d) are joined by a shared corner (to 1/grid)."""
    parent = list(range(len(corners)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    owner: dict = {}
    for i, tri in enumerate(corners):
        for c in tri:
            k = tuple(np.round(c * grid).astype(np.int64))
            if k in owner:
                parent[find(i)] = find(owner[k])
            else:
                owner[k] = i
    return len({find(i) for i in range(len(corners))})


def swatch_floor_findings(tmp_path: Path, skip: tuple) -> list[str]:
    """Bake bar 08 with `skip` set and return the items `lightmap-density` finds. The board stands
    on the floor, and the floor's loss sits at its contact edge unless the bake cuts away the
    hidden area under it."""
    bar = Path(__file__).resolve().parents[2] / "bars" / "08-swatches"
    copy = tmp_path / "swatches"
    shutil.copytree(bar, copy, ignore=shutil.ignore_patterns("bake", "bake.partial"))
    plan = bake.plan_bake(copy / "scene", copy / "stage.json")
    ctx = load_scene(copy / "scene", bake=False)
    spec = plan.spec()
    spec["out"] = str(tmp_path / f"out-{'-'.join(skip) or 'cut'}" / "bake")
    if skip:
        spec["skip"] = list(skip)
    result = runner.run_blender(bake.SCRIPT, [json.dumps(spec)], timeout=HANG)
    assert result.ok, result.log[-2000:]
    data = load_bake(tmp_path / f"out-{'-'.join(skip) or 'cut'}")
    findings = LightmapDensity().run(dataclasses.replace(ctx, bake=data))
    print(f"skip={skip}: {[f.line() for f in findings]}")
    return [f.item for f in findings]
