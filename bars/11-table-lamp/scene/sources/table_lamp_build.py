"""Build bar 11, a table lamp with a turned glass base and a cone cloth shade, in Blender, in flat
colour. Run it through `model_kit.blender.runner.run_blender` (bars/11-table-lamp/build.py does):

    blender --background --python table_lamp_build.py -- <out folder> <scene folder> <style.json> \
        <materials.json>

Three pieces in one pack, `table_lamp`:

- `Lamp`: a blown glass base turned in the shape of a slender bottle (a short foot, a belly, a
  long fluted neck and a collar of rings, on a round turned foot), a short turned brass neck on
  its collar, a lampholder turned as a brass bud with a sleeve above it, the shade fitter (a hub
  ring clamped on the lampholder's shoulder by a shade ring, and three flat spokes out from the
  hub), a cone cloth shade with a pale hem at its lower edge and a dark one at its top, standing
  on the spokes, and a globe bulb inside it. Threads and sockets are simplified to flush contact:
  the neck and the sleeve are solid, and the bulb stands on the sleeve's top face.
- `Table`: a plain block side table. It is not a product.
- `Room`: a floor slab and one back wall, as bar 10 builds its room, so the clear glass shows a
  wall behind it and the brass mirrors a room, not an empty void.

The layout `table` (written into the scene folder) stands the room at the back, the table on the
room's floor in front of its wall (`rests_on`), and the lamp on the table (`rests_on`).

Units. glTF metres (`units_per_metre` is 1). Axes: X right, Y up, Z front. Every size below is
either published (the page named next to it) or a modelling choice (marked `CHOICE`, with its
reason). The glass, the brass, the fitter's steel and the shade's cloth take their look from
`materials.json` (each record has its `why`); the hems, the bulb and the table are flat colour.

The sizes. Which number comes from where:

- The page. One published lamp of this kind: Frontgate, "Elsie Blown Glass Table Lamp with Fluted
  Texture & White Linen Shade" (FRONTGATE_URL). A web search returned its dimensions; the page
  itself answered a direct fetch with HTTP 403, so they were not read on the page. This bar takes
  two numbers from it: the lamp's overall height, 29-1/2 in, which sets the scale, and the shade's
  bottom diameter, 16 in, which the picture confirms to 5 mm. Every other proportion comes from
  the reference picture of the lamp this bar is to look like, because the picture binds the shape.
- The picture. A picture of a furnished corner with the lamp in it; it is not in this repository.
  Measured on an enlarged crop of it, at the scale the overall height gives (749.3 mm over 825
  pixels, so one pixel is 0.908 mm): the shade's height (330 pixels, 11.8 in), its top and bottom
  diameters, the glass base's profile, the height of its collar, the brass bud's width and height.
  The page's 11 in shade height and 13-3/4 in top diameter are not used.
- Published, for one part each: the E27 screw base, 27 mm (SCREW_URL); the bulb's globe, 60 mm
  (BULB_URL); a lamp nipple, M10 x 1.0
  (METRIC_NIPPLE_URL), the 1/8 IP nipple being 3/8 in across (US_NIPPLE_URL); the glass foot's
  width, from the base width of glass bottle lamps (FOOT_URLS).
- Every other size is marked `CHOICE` where it is set, with its reason.

The glass base is blown, so it is a hollow shell; its wall is a choice.
"""

import math
from itertools import pairwise
from pathlib import Path

import bmesh
import numpy as np
from mathutils import Vector

from model_kit.blender import build, runner
from model_kit.blender.export import export_pieces
from model_kit.core.manifest import Layout, LayoutPlacement, Listed, Recipe, View
from model_kit.core.manifest.pack import load_materials
from model_kit.core.tolerances import EYE_RESOLUTION_ARCMIN
from model_kit.core.units import load_style
from model_kit.core.writer import write_layout

PACK = "table_lamp"
SPACING = 4.0  # metres between pieces in the pack: the room is about 3 m wide (as bar 10)
LAYOUT = "table"
INCH = 0.0254
MM = 0.001
FRONTGATE_URL = "https://frontgate.com/elsie-blown-glass-table-lamp/1741121"
SCREW_URL = "https://en.wikipedia.org/wiki/Edison_screw"
CODE_URL = ("https://www.minneapolismn.gov/media/-www-content-assets/documents/"
            "Attic-bedrooms-1-2-family-dwellings.pdf")
BULB_URL = "https://en.wikipedia.org/wiki/Incandescent_light_bulb"
METRIC_NIPPLE_URL = "https://grandbrass.com/nipples-fully-threaded-pipe/fully-threaded-pipe/metric-threaded-nipples/"
US_NIPPLE_URL = "https://www.antiquelampsupply.com/products/1-8-ip-solid-brass-all-thread-nipples-pipe"
FOOT_URLS = ("https://www.1800lighting.com/safavieh-bottle-glass-29-inch-table-lamp-4446634.html "
             "(29 in lamp, base 7 in wide), "
             "https://www.lampsplus.com/c/40X49 (29 in lamp, base width 7.00 in), and the page "
             "named above (base diameter 7-1/2 in)")

# Colours of the flat roles, from sRGB (0 to 255); a part picks one by name. Every value is a
# CHOICE read from the reference picture of the lamp: a cream hem and a dark brown hem, a warm
# white bulb, a mid-brown wooden table, the picture's warm olive wall (its mean colour above the
# shade, taken as the wall's own colour) and a darker wood floor. The glass, the brass, the steel
# and the cloth are records of `materials.json`, made by `build.materials`.


def _linear(c: int) -> float:
    c = c / 255
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


ROLES = {
    "HemPale": tuple(_linear(c) for c in (238, 226, 196)),
    "HemDark": tuple(_linear(c) for c in (82, 58, 32)),
    "Bulb": tuple(_linear(c) for c in (246, 238, 206)),
    "Wood": tuple(_linear(c) for c in (140, 92, 56)),
    "RoomWall": tuple(_linear(c) for c in (123, 104, 75)),
    "RoomFloor": tuple(_linear(c) for c in (96, 68, 46)),
}

# --- the lamp: the page's two numbers, and the picture's proportions -----------------------------
OVERALL_H = 29.5 * INCH  # THE PAGE: "Overall height 29-1/2 in"; the top of the shade is the top
# The picture's scale is that height: its lamp measures 825 pixels from the foot to the shade's
# top, so one pixel is 0.908 mm. Each size marked PICTURE below was measured on it at that scale.
SHADE_H = 11.8 * INCH  # PICTURE: the shade spans 330 pixels, 300 mm (the page says 11 in: not used)
SHADE_BOTTOM_D = 16 * INCH  # THE PAGE: "Bottom Diameter 16 in", 406 mm. The picture reads 442
#   pixels, 401 mm, 5 mm less
SHADE_TOP_D = 0.66 * SHADE_BOTTOM_D  # PICTURE: the top edge is 290 pixels across, the bottom 442, a
#   ratio of 0.656 (the page's 13-3/4 in would be 0.86: not used)

# --- the shade: modelling choices --------------------------------------------------------------
SHADE_WALL = 2 * MM  # CHOICE: a cloth cover laminated on a stiff backing, 2 mm; no page gives it
HEM_PALE_H = 8 * MM  # PICTURE: the pale hem at the lower edge is 8 pixels (7 mm), taken as 8 mm
HEM_DARK_H = 4 * MM  # PICTURE: and its dark hem at the top about 4 pixels (3.6 mm), taken as 4 mm
HEM_T = 0.71 * MM  # CHOICE: one layer of cotton twill tape; makers list 0.6 to 0.71 mm (figures
# seen in listings, the data sheets not read); no source found for a lampshade's own tape.
# A binding folds over the cloth's edge: one leg on the outside face, one on the inside face, and the
# fold across the edge itself, each HEM_T thick. The cloth ends inside the fold, HEM_T in from
# the binding's edge, so the binding's edge is the shade's edge and no cloth shows past it.

# --- the lampholder, the fitter and the bulb ---------------------------------------------------
NIPPLE_R = 5 * MM  # PUBLISHED: a lamp nipple is M10 x 1.0, 10 mm across (METRIC_NIPPLE_URL); the
#                    US 1/8 IP nipple is 3/8 in, 9.5 mm (US_NIPPLE_URL)
NIPPLE_H = 10 * MM  # CHOICE: the picture's bud is 55 pixels, 50 mm tall in all; the nipple is its
#                    lowest 10 mm and the cover above it the other 40
BODY_R = 20 * MM  # the bud's cap, 40 mm across, a millimetre wider than its belly (see BUD): the
#                    PICTURE's bud is 43 pixels, 39 mm across at its widest
BODY_H = 40 * MM  # PICTURE: see NIPPLE_H: the cover is 50 mm less the nipple's 10 mm
SLEEVE_R = 17 * MM  # CHOICE: a sleeve 34 mm across: a real one takes the bulb's 27 mm screw
#                    (SCREW_URL) with a 3.5 mm wall all round. Drawn solid, with no thread
SLEEVE_UP = 15 * MM  # CHOICE: the sleeve stands 15 mm above the cover's top, enough thread for a
#                    ring, a hub's thickness and a spoke's under the shade
HUB_R = 19.5 * MM  # CHOICE: the fitter's hub ring, inside the cover's top shoulder (radius 20 mm)
HUB_H = 3 * MM  # CHOICE: a steel ring, thick enough to stay flat
FITTER_PLAY = 1 * MM  # CHOICE: the hub slides over the sleeve with this much play all round
RING_OUTER = SLEEVE_R + 5.5 * MM  # CHOICE: the threaded shade ring, 45 mm across, screwed down
RING_H = 3.5 * MM  # the sleeve onto the hub: a ring as thick as a nut for a 34 mm thread
SPOKE_W = 2 * MM  # CHOICE: three flat steel spokes, 2 mm by 2 mm: thin, as the picture shows none
SPOKE_H = 2 * MM
NECK_R = 13.5 * MM  # PUBLISHED: an E27 screw base is 27 mm across (SCREW_URL): the bulb's neck
NECK_H = 25 * MM  # CHOICE: the screw base and collar under the globe
GLOBE_R = 30 * MM  # PUBLISHED: the general-service bulb for 230 V is the A60, 60 mm across (its
#                    number is the diameter in millimetres; BULB_URL, "Bulb shapes"). The picture
#                    hides the bulb. The light's radius is this globe's: the whole bulb shines

# --- the glass base and the brass neck: modelling choices, read from the picture -----------------
# Each number below was measured on the picture at its scale (heights above the foot, radii from
# the axis) and then rounded to a millimetre, except where marked.
WALL = 5 * MM  # CHOICE: mouth-blown glass is a hollow shell; the page gives no wall thickness
BORE_R = 9 * MM  # CHOICE: the bore the cord passes through, up the collar
FLUTES = 16  # PICTURE: long vertical flutes; about eight show across the front
FLUTE_DEPTH = 0.03  # CHOICE: the flutes' amplitude as a share of the radius there (1.9 mm at
#                      the belly); the picture shows them as soft ridges
FLUTE_FROM = 40 * MM  # CHOICE: the foot and the stem are plain; the flutes grow from here ...
FLUTE_FULL = 70 * MM  # ... to full depth here, and fade out well before the collar
NECK_TALL = 12 * MM  # PICTURE: a short brass neck. The picture shows 64 mm between the glass
#                      collar and the shade's foot; the 50 mm of lampholder and 2 mm of spoke under
#                      the shade leave 12 mm
SHADE_FOOT = OVERALL_H - SHADE_H  # the shade's lower edge (449.6 mm)
GLASS_TOP = SHADE_FOOT - SPOKE_H - BODY_H - NIPPLE_H - NECK_TALL  # the collar's top: 385.6 mm,
#   where the picture reads 387 mm. Nothing is stretched to reach it.
COLLAR_LEN = 46  # mm: PICTURE: the collar of beads and a flange is 46 mm tall
COLLAR_FROM = GLASS_TOP - COLLAR_LEN * MM  # the glass is turned to the collar from here
FLUTE_FADE = (COLLAR_FROM - 45 * MM, COLLAR_FROM - 8 * MM)  # CHOICE: the flutes die out over 37 mm
#                      and are gone 8 mm under the collar, so no flute meets it
CAVITY_FLOOR = 36 * MM  # CHOICE: a solid foot under the hollow, 36 mm thick
CAVITY_TOP = 330 * MM  # CHOICE: the hollow ends about 10 mm under the collar; only the bore goes on
FOOT_R = 88.9 * MM  # PUBLISHED, as a foot: glass bottle lamps 29 in tall give a base 7 in wide
#   (FOOT_URLS). Their pages give the base's width and not its foot's, and this picture's foot is
#   behind the white object, so 7 in is taken as the foot's width, 177.8 mm. It is wider than the
#   picture's belly (124 mm), as a foot under a slender bottle is.
# (height, radius) controls of the outer profile, in mm: a round foot spreading under a short
# narrow stem 16.5 mm in radius, a belly 62 mm in radius at 98 mm, a long neck narrowing to 26 mm
# under the collar. One natural cubic spline runs through all of them.
FOOT_HOLLOW = 1.5 * MM  # CHOICE: how deep the foot's underside is ground hollow. A flat one lies
#   in the table top's plane, and clear glass there draws black in Cycles
FOOT_RIM = 3 * MM  # CHOICE: the width of the ring the hollow leaves for the lamp to stand on
OUTER = [(0, FOOT_R / MM), (5, FOOT_R / MM), (11, 70), (17, 44), (23, 27), (30, 18), (38, 16.5),
         (48, 21), (60, 37), (80, 56), (98, 62), (120, 60), (144, 56), (190, 46), (236, 37.5),
         (281, 32), (322, 27), (COLLAR_FROM / MM, 26)]
COLLAR = [(29, 0), (29, 8), (26, 8), (26, 16), (29, 16), (29, 22), (26, 22), (26, 32), (31, 32),
          (31, COLLAR_LEN)]  # (radius, height above COLLAR_FROM) in mm: beads and a top flange
NECK_PROFILE = [(0, 0), (22, 0), (22, 3), (13, 3), (13, 6), (17, 6), (17, 9), (12, 9), (12, 12),
                (0, 12)]  # (radius, height) in mm: a turned brass cap. CHOICE: its radii and its
#   steps (the picture gives only its 12 mm height: see NECK_TALL). Drawn solid
# The lampholder's cover, turned as a brass bud (PICTURE: round, like an acorn, with a thin waist
# below and one above): (height above the nipple's top, radius) in mm. The belly is 19.5 mm in
# radius, the waist under the cap 12.5 mm; the cap's top, 40 mm up, is the flat shoulder the
# fitter's hub sits on.
BUD = [(0, 7.5), (5, 8), (11, 13), (18, 18), (24, 19.5), (29, 17.5), (32.5, 13.5), (34.5, 12.5),
       (36.5, 16), (38.5, 19), (40, 20)]


# --- the table: modelling choices ----------------------------------------------------------------
TABLE_SIDE = 0.50  # CHOICE: a plain block side table, its top 0.50 m square
TABLE_H = 0.60  # CHOICE: the top stands 0.60 m above the floor, about a sofa arm's height, where a
#                 side table beside a seat holds a lamp; no page was opened for it

# --- the room: as bar 10 (the least a habitable room may be), placed behind the table ------------
# 2015 Minnesota Residential Code as quoted in the Minneapolis guide (CODE_URL): a habitable room is
# not under 7 ft (2134 mm) in any horizontal dimension and 70 square feet (6.5 m2) in floor area.
ROOM_D = 7 * 12 * INCH  # 2.134 m, the wall to the open side
ROOM_W = 70 * 12 * INCH * 12 * INCH / ROOM_D  # 3.048 m
WALL_T = 0.114  # CHOICE: a wood-stud wall with plasterboard on both sides (as bars 07 and 10)
FLOOR_T = 0.10  # CHOICE: it only needs a top to stand on (as bar 10)
WALL_H = 9 * 12 * INCH  # CHOICE: a 9 ft ceiling height, as bar 10; no ceiling is drawn
WALL_GAP = 0.10  # CHOICE: a side table stands a hand's width out from the wall behind it, so a
#                  lamp's cord can pass; the table's back edge is 0.10 m from the wall

# --- how the lamp is seen ----------------------------------------------------------------------
# One story, which the stage's cameras follow: a person at the side table, seated beside it or
# standing at it, in front or at either side (the wall is behind), who leans in to the switch.
NEAREST = 0.5
NEAREST_WHY = (
    "A table lamp, seen by a person at the table. The nearest they come to it is when they reach "
    "under the shade for the switch on the lampholder, leaning in with the eyes about an arm's "
    "length, 0.5 m, from the shade's edge, the lamp's nearest part. This is an estimate from that "
    "use, not a measured study.")
TABLE_NEAREST_WHY = (
    "A side table beside a seat. The nearest a person looks at it is when they put something down "
    "on its top, with the eyes about an arm's length, 0.5 m, from it. This is an estimate from "
    "that use, not a measured study.")
EYE_FROM_TABLE = 0.5  # CHOICE: an estimate, as bar 05's chair: the eyes 0.5 m out from the edge
EYE_OUT = TABLE_SIDE / 2 + EYE_FROM_TABLE  # 0.75 m from the lamp's axis, on the level
EYE_SEATED, EYE_STANDING = 1.0, 1.6  # CHOICE: the eyes above the floor, estimates
EYES = [(x, up - TABLE_H, z) for up in (EYE_SEATED, EYE_STANDING)
        for x, z in ((0.0, EYE_OUT), (-EYE_OUT, 0.0), (EYE_OUT, 0.0))]  # the six stage cameras


def farthest(points) -> float:
    """The farthest any of `points` is from any of EYES, rounded up to a centimetre. Both are in
    the layout's frame: the lamp's axis at x 0, z 0 and the table's top at y 0."""
    return math.ceil(100 * max(math.dist(eye, p) for eye in EYES for p in points)) / 100


EYES_SAY = (f"A person sits or stands at the table, in front of it or at either side, with the "
            f"eyes {EYE_FROM_TABLE} m out from its edge and {EYE_SEATED:.1f} or "
            f"{EYE_STANDING:.1f} m above the floor. ")
ESTIMATE = " This is an estimate from that use, to be confirmed."


def around(r: float, y: float) -> list:
    """The points of a level circle about the lamp's axis nearest to and farthest from EYES."""
    return [(r, y, 0.0), (-r, y, 0.0), (0.0, y, r), (0.0, y, -r)]


LAMP_FARTHEST = farthest(around(FOOT_R, 0.0) + around(SHADE_BOTTOM_D / 2, SHADE_FOOT)
                         + around(SHADE_TOP_D / 2, OVERALL_H))
LAMP_FARTHEST_WHY = (f"{EYES_SAY}The lamp stands in the table's middle; its farthest point, the "
                     f"far side of its foot from a standing eye, is {LAMP_FARTHEST:.2f} m away."
                     + ESTIMATE)
# From each place the person sees the top and the side that faces them, down to the floor.
_FACE_FOOT = math.hypot(EYE_FROM_TABLE, TABLE_SIDE / 2, EYE_STANDING)  # a corner of its foot
TABLE_FARTHEST = max(farthest([(x, 0.0, z) for x in (-TABLE_SIDE / 2, TABLE_SIDE / 2)
                               for z in (-TABLE_SIDE / 2, TABLE_SIDE / 2)]),
                     math.ceil(100 * _FACE_FOOT) / 100)
TABLE_FARTHEST_WHY = (f"{EYES_SAY}The farthest they see of it is the foot of the side that faces "
                      f"them, at a corner, {TABLE_FARTHEST:.2f} m from a standing eye." + ESTIMATE)


DONE_LAMP = ("A table lamp 0.75 m tall: a blown glass base turned as a slender bottle on a round "
             "foot, with long flutes and a collar of rings, a short brass neck, a brass bud "
             "lampholder, a cone cloth shade 0.41 m across "
             "its lower edge, a hem at each edge, and a globe bulb inside it.")
DONE_TABLE = ("A plain block side table, 0.50 m square and 0.60 m tall, for the lamp to stand "
              "on.")
DONE_ROOM = ("A floor 3.05 m wide and 2.23 m deep with one back wall 2.74 m high, the wall the "
             "table stands in front of.")
# The room's view: walked up to, as the table; seen farthest from the same eyes.
WALL_Z = -(TABLE_SIDE / 2 + WALL_GAP)  # the wall's front face in the layout
ROOM_FARTHEST = farthest([(x, y - TABLE_H, WALL_Z + z) for x in (-ROOM_W / 2, ROOM_W / 2)
                          for y, z in ((0.0, 0.0), (0.0, ROOM_D), (WALL_H, 0.0))])
ROOM_FARTHEST_WHY = (
    f"{EYES_SAY}The farthest point of the room from those eyes is a front corner of the floor, "
    f"seen from the table's far side, {ROOM_FARTHEST:.2f} m away." + ESTIMATE)


# --- geometry helpers ---------------------------------------------------------------------------


def V(*p) -> Vector:
    return Vector(p)


def vert(bm, p: Vector):
    return bm.verts.new(build.B(p.x, p.y, p.z))


def finished(bm):
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-7)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


def segments(radius: float, step: int = 2) -> int:
    """Facets round a circle of `radius` metres: the fewest whose gap to the curve is half what
    the eye resolves at the nearest viewing distance (`detail`'s rule 1 with room to spare; half
    as many would be past it, so its rule 2 holds too). A multiple of `step`: even, so a sphere's
    arc has a middle, or a multiple of 6 where three spokes meet a facet's middle."""
    n = math.ceil(math.pi / math.acos(1 - EYE_LIMIT / 2 / radius))
    return n + (-n) % step


EYE_LIMIT = NEAREST * math.tan(math.radians(EYE_RESOLUTION_ARCMIN / 60))  # metres


def add_rings(bm, rows, segs: int, offset: float = 0.0, closed: bool = False):
    """`rows` are lists of (radius, y, amplitude); each is spun round the Y axis into a ring of
    `segs` points, vertex k at angle 2 pi k / segs + offset. A ring's radius is
    `radius + amplitude cos(FLUTES * angle)`, and a ring of radius 0 is the axis."""
    rings = []
    for r, y, amp in rows:
        ring = []
        for k in range(segs):
            t = 2 * math.pi * k / segs
            rr = r + amp * math.cos(FLUTES * (t - offset)) if amp else r
            ring.append(vert(bm, V(rr * math.cos(t + offset), y, rr * math.sin(t + offset))))
        rings.append(ring)
    if closed:
        rings.append(rings[0])
    for lo, hi in pairwise(rings):
        for k in range(segs):
            bm.faces.new((lo[k], hi[k], hi[(k + 1) % segs], lo[(k + 1) % segs]))


def lathe(profile, y0: float, segs: int, offset: float = 0.0, closed: bool = False):
    """[(radius, y)] spun about the Y axis, from `y0`. A profile that starts and ends on radius 0
    closes on the axis (finished() welds the zero-area quads into fans); a `closed` profile is a
    loop, its last point joined to its first. `offset` turns the facets."""
    bm = bmesh.new()
    add_rings(bm, [(r, y0 + y, 0.0) for r, y in profile], segs, offset, closed)
    return finished(bm)


def cone_uv(ob) -> None:
    """The shade's UV set 0 in real metres: its cloth as the flat sheet it is cut from, before it
    is wrapped. Each facet of the outer and of the inner cone unrolls about the cone's tip with no
    stretch, the front facet upright, so the cloth's join runs down the back. The two rims, inside
    the bindings, are laid flat."""
    me = ob.data
    n = len(me.polygons) // 4  # the outer cone, the inner cone and two rims, one facet each round
    slope = (SHADE_BOTTOM_D - SHADE_TOP_D) / 2 / SHADE_H  # the radius lost per metre of height
    layer = me.uv_layers.new(name="UVMap")
    for poly in me.polygons:
        pts = [me.vertices[me.loops[i].vertex_index].co for i in poly.loop_indices]
        if max(p.z for p in pts) - min(p.z for p in pts) < SHADE_H / 2:  # a rim: level
            for i, p in zip(poly.loop_indices, pts, strict=True):
                layer.data[i].uv = (p.x, p.y)
            continue
        # The angle round the axis from the front (-Y in Blender), of the facet's middle.
        middle = math.atan2(sum(p.x for p in pts), -sum(p.y for p in pts))
        for i, p in zip(poly.loop_indices, pts, strict=True):
            radius = math.hypot(p.x, p.y)
            slant = math.hypot(radius, (radius / slope))  # from the tip, along the facet's edge
            half = math.asin(radius * math.sin(math.pi / n) / slant)  # half a facet, unrolled
            side = 1 if math.sin(math.atan2(p.x, -p.y) - middle) > 0 else -1
            turn = 2 * half * middle / (2 * math.pi / n) + side * half
            layer.data[i].uv = (slant * math.sin(turn), -slant * math.cos(turn))


def box_bm(x0, x1, y0, y1, z0, z1):
    bm = bmesh.new()
    c = {(i, j, k): vert(bm, V(x, y, z)) for i, x in enumerate((x0, x1))
         for j, y in enumerate((y0, y1)) for k, z in enumerate((z0, z1))}
    for quad in (
        ((0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1)), ((1, 0, 0), (1, 0, 1), (1, 1, 1), (1, 1, 0)),
        ((0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 0, 0)), ((0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1)),
        ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)), ((0, 0, 1), (0, 1, 1), (1, 1, 1), (1, 0, 1)),
    ):
        bm.faces.new([c[q] for q in quad])
    return finished(bm)


def spoke(r0: float, r1: float, y0: float, theta: float):
    """A flat spoke from radius r0 to r1 along the angle `theta`, SPOKE_W wide and SPOKE_H tall
    from y0: its two ends are square to the radius."""
    bm = bmesh.new()
    radial, side = V(math.cos(theta), 0.0, math.sin(theta)), V(-math.sin(theta), 0.0,
                                                               math.cos(theta))
    c = {(i, j, k): vert(bm, r * radial + s * side + V(0.0, y, 0.0))
         for i, r in enumerate((r0, r1)) for j, y in enumerate((y0, y0 + SPOKE_H))
         for k, s in enumerate((-SPOKE_W / 2, SPOKE_W / 2))}
    for quad in (
        ((0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1)), ((1, 0, 0), (1, 0, 1), (1, 1, 1), (1, 1, 0)),
        ((0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 0, 0)), ((0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1)),
        ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)), ((0, 0, 1), (0, 1, 1), (1, 1, 1), (1, 0, 1)),
    ):
        bm.faces.new([c[q] for q in quad])
    return finished(bm)


def bulb_profile():
    """(radius, y) round the bulb, from the face it screws into: the neck, then the globe."""
    lean = math.asin(NECK_R / GLOBE_R)  # where the globe meets the neck, from its bottom
    centre = globe_offset()
    steps = segments(GLOBE_R) // 2  # the arc is half a circle's facets
    arc_pts = [(GLOBE_R * math.sin(lean + (math.pi - lean) * i / steps),
                centre - GLOBE_R * math.cos(lean + (math.pi - lean) * i / steps))
               for i in range(steps + 1)]
    arc_pts[-1] = (0.0, centre + GLOBE_R)
    return [(0.0, 0.0), (NECK_R, 0.0), *arc_pts]


def globe_offset() -> float:
    """How far the globe's centre lies from the face the bulb screws into."""
    return NECK_H + math.sqrt(GLOBE_R ** 2 - NECK_R ** 2)


# --- the glass base's profile --------------------------------------------------------------------


def natural_spline(xs, ys):
    """A natural cubic spline through the points (xs strictly increasing): one smooth curve, its
    second derivative continuous and zero at the two ends. Returns f(x) for an array x."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    n = len(xs)
    h = np.diff(xs)
    a = np.zeros((n, n))
    rhs = np.zeros(n)
    a[0, 0] = a[-1, -1] = 1.0
    for i in range(1, n - 1):
        a[i, i - 1:i + 2] = (h[i - 1], 2 * (h[i - 1] + h[i]), h[i])
        rhs[i] = 6 * ((ys[i + 1] - ys[i]) / h[i] - (ys[i] - ys[i - 1]) / h[i - 1])
    m = np.linalg.solve(a, rhs)  # the second derivative at each point

    def f(x):
        x = np.asarray(x, float)
        i = np.clip(np.searchsorted(xs, x) - 1, 0, n - 2)
        d0, d1 = xs[i + 1] - x, x - xs[i]
        return (m[i] * d0 ** 3 + m[i + 1] * d1 ** 3) / (6 * h[i]) \
            + (ys[i] / h[i] - m[i] * h[i] / 6) * d0 + (ys[i + 1] / h[i] - m[i + 1] * h[i] / 6) * d1

    return f


def smooth_curve(points, per: int = 400) -> np.ndarray:
    """A natural cubic spline through `points` [(x, y)] in order, however it turns, as (n, 2)
    dense samples: each coordinate is a spline of the chord length along the points."""
    p = np.asarray(points, float)
    t = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    tt = np.linspace(0.0, t[-1], per * (len(p) - 1) + 1)
    return np.column_stack([natural_spline(t, p[:, 0])(tt), natural_spline(t, p[:, 1])(tt)])


def rdp(points: np.ndarray, eps: float) -> np.ndarray:
    """The Ramer-Douglas-Peucker simplification of a polyline: the fewest of its points whose
    chords stay within `eps` of it. `points` is (n, 2); the ends are kept."""
    keep = np.zeros(len(points), bool)
    keep[[0, -1]] = True
    stack = [(0, len(points) - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        p, q = points[a], points[b]
        chord = q - p
        norm = np.hypot(*chord)
        rel = points[a + 1:b] - p
        dist = np.abs(chord[0] * rel[:, 1] - chord[1] * rel[:, 0]) / norm
        i = int(np.argmax(dist))
        if dist[i] > eps:
            keep[a + 1 + i] = True
            stack += [(a, a + 1 + i), (a + 1 + i, b)]
    return points[keep]


def flute_amp(h: float, r: float) -> float:
    """The flute amplitude at height `h` (metres) on the outer wall of radius `r`: it grows from
    FLUTE_FROM to FLUTE_FULL and fades out over FLUTE_FADE, each on a smooth step."""
    def smooth(t):
        t = min(max(t, 0.0), 1.0)
        return t * t * (3 - 2 * t)

    grow = smooth((h - FLUTE_FROM) / (FLUTE_FULL - FLUTE_FROM))
    lo, hi = FLUTE_FADE
    return FLUTE_DEPTH * r * grow * smooth((hi - h) / (hi - lo))


def glass_rows():
    """The glass base's profile as rows of (radius, y, amplitude), in one loop from the axis at
    the foot's hollow, over the ring it stands on, up the outside, over the collar, down the bore
    and the cavity, to the axis at the cavity's floor. The outside is the spline through OUTER, cut to the fewest points whose chords
    stay within 0.4 of the eye's resolution, and a row every 2 mm where the flutes grow or fade, so
    their depth changes by small steps; the hollow follows it a wall inside."""
    spline = natural_spline([hh * MM for hh, _r in OUTER], [r * MM for _h, r in OUTER])

    def f(x):  # the spline swells past its two equal points at the foot: the foot stays its width
        return np.minimum(spline(x), FOOT_R)

    h = np.linspace(0.0, COLLAR_FROM, 3501)
    r = f(h)
    outer = rdp(np.column_stack([h, r]), 0.4 * EYE_LIMIT)
    ramps = [(FLUTE_FROM, FLUTE_FULL), FLUTE_FADE]
    extra = [x for lo, hi in ramps for x in np.arange(lo, hi, 2 * MM)]
    extra = [x for x in extra if np.min(np.abs(outer[:, 0] - x)) > 0.5 * MM]
    outer = np.vstack([outer, np.column_stack([extra, f(np.array(extra))])])
    outer = outer[np.argsort(outer[:, 0])]
    slope = np.gradient(r, h)
    inner_h = np.linspace(CAVITY_TOP, CAVITY_FLOOR, 3001)
    inner_r = f(inner_h) - WALL * np.sqrt(1 + np.interp(inner_h, h, slope) ** 2)
    inner = rdp(np.column_stack([inner_h, inner_r]), 0.4 * EYE_LIMIT)
    rim = FOOT_R - FOOT_RIM
    rows = [(0.0, FOOT_HOLLOW, 0.0), (rim - FOOT_HOLLOW, FOOT_HOLLOW, 0.0), (rim, 0.0, 0.0)]
    rows += [(float(rr), float(hh), flute_amp(hh, rr)) for hh, rr in outer]
    rows += [(rr * MM, COLLAR_FROM + hh * MM, 0.0) for rr, hh in COLLAR]
    rows += [(BORE_R, GLASS_TOP, 0.0), (BORE_R, CAVITY_TOP, 0.0)]
    rows += [(float(rr), float(hh), 0.0) for hh, rr in inner]
    rows += [(0.0, CAVITY_FLOOR, 0.0)]
    return rows


def bud_profile():
    """(radius, y) of the lampholder's cover, the nipple under it and the sleeve above, from the
    lampholder's foot: the bud's outline is the smooth curve through BUD, cut to the fewest points
    whose chords stay within 0.4 of the eye's resolution."""
    curve = smooth_curve([(r * MM, (NIPPLE_H / MM + hh) * MM) for hh, r in BUD])
    bud = rdp(curve, 0.4 * EYE_LIMIT)
    top = NIPPLE_H + BODY_H
    return ([(0.0, 0.0), (NIPPLE_R, 0.0), (NIPPLE_R, NIPPLE_H)] + [(float(r), float(y))
            for r, y in bud] + [(SLEEVE_R, top), (SLEEVE_R, top + SLEEVE_UP),
                                (0.0, top + SLEEVE_UP)])


def flute_facets(rows) -> int:
    """The facets round the glass base: a multiple of FLUTES, the fewest per flute whose worst
    gap to the curve (over every fluted row) is under 0.45 of what the eye resolves."""
    worst = 0.0
    for per in range(2, 80):
        segs = FLUTES * per
        worst = 0.0
        for r, _h, amp in rows:
            if not amp:
                continue
            a = np.arange(segs) * 2 * math.pi / segs
            rad = r + amp * np.cos(FLUTES * a)
            pts = np.column_stack([rad * np.cos(a), rad * np.sin(a)])
            mid = (pts + np.roll(pts, -1, axis=0)) / 2
            am = a + math.pi / segs
            true = r + amp * np.cos(FLUTES * am)
            worst = max(worst, float(np.max(true - np.hypot(mid[:, 0], mid[:, 1]))))
        if worst <= 0.45 * EYE_LIMIT:
            return segs
    raise ValueError(f"no facet count of up to {segs} holds the flutes (worst gap {worst:.6f} m)")


# --- the heights ---------------------------------------------------------------------------------


def heights() -> dict:
    """The lamp's heights from the foot of the glass, from the published height down: the shade's
    top is the lamp's top, its foot rests on the fitter's spokes, which stand on the lampholder
    body's top beside the hub; the lampholder stands on the brass neck, the neck on the glass."""
    foot = OVERALL_H - SHADE_H
    body_top = foot - SPOKE_H
    holder = body_top - BODY_H - NIPPLE_H
    neck = holder - NECK_TALL
    sleeve_top = body_top + SLEEVE_UP
    globe_c = sleeve_top + globe_offset()
    if globe_c + GLOBE_R >= OVERALL_H:
        raise ValueError("the bulb stands out of the shade")
    return {"foot": foot, "body_top": body_top, "holder": holder, "neck": neck,
            "sleeve_top": sleeve_top, "globe_c": globe_c}


SPOKE_ANGLES = (0.0, 2 * math.pi / 3, 4 * math.pi / 3)


# --- the pieces ---------------------------------------------------------------------------------


def part_props(row: str, shape: str, on: str | None, group: str | None = None, **more) -> dict:
    return {"listed": row, "group": group or row, "shape": shape, "on": on, **more}


def binding(edge: float, end: float, wall: float, hem: float) -> list[tuple[float, float]]:
    """[(radius, y)] round a hem binding folded over the shade's edge at height `edge`: its outer
    leg on the cloth's outside face and its inner leg on the inside face, from `edge` to `end`,
    and the fold across the edge, HEM_T thick, where the cloth ends. `wall` and `hem` are the
    cloth's and the tape's thickness across a level cut."""
    cloth = edge + math.copysign(HEM_T, end - edge)  # where the cloth ends, inside the fold
    s = shade_radius
    return [(s(edge) - wall - hem, edge), (s(edge) + hem, edge), (s(end) + hem, end), (s(end), end),
            (s(cloth), cloth), (s(cloth) - wall, cloth), (s(end) - wall, end),
            (s(end) - wall - hem, end)]


def shade_radius(y: float) -> float:
    """The shade's outer radius `y` above its foot."""
    r0, r1 = SHADE_BOTTOM_D / 2, SHADE_TOP_D / 2
    return r0 + (r1 - r0) * y / SHADE_H


def build_lamp(mats):
    """The Lamp: origin at the centre of the glass base's underside, on the table top (y 0)."""
    root = build.piece("Lamp")
    h = heights()

    rows = glass_rows()
    segs_glass = flute_facets(rows)
    glass = bmesh.new()
    add_rings(glass, rows, segs_glass)
    build.mesh_obj("glass", finished(glass), mats["Glass"], root,
                   props=part_props("l01", "lathe", None, group="base"))
    neck_n = segments(22 * MM)
    build.mesh_obj("neck", lathe([(r * MM, y * MM) for r, y in NECK_PROFILE], h["neck"], neck_n),
                   mats["Brass"], root, props=part_props("l02", "lathe", "glass", group="base"))

    socket = bud_profile()
    socket_n = segments(BODY_R)  # the threaded ring's bore takes the sleeve's facets
    build.mesh_obj("socket", lathe(socket, h["holder"], socket_n), mats["Brass"], root,
                   props=part_props("l03", "lathe", "neck", group="head"))

    # The fitter: a hub ring on the lampholder body's top, clamped there by a threaded ring
    # screwed down the sleeve onto it; three spokes out from the hub under the shade's foot. The
    # hub and the shade have a multiple of 6 facets, turned so a facet's middle faces each spoke:
    # a spoke's inner end lies flat on a hub facet, and its outer end stops half a
    # wall inside the shade's outer facet, so the shade's foot rests on it.
    hole = SLEEVE_R + FITTER_PLAY
    m = segments(HUB_R, 6)
    hub = [(hole, 0.0), (HUB_R, 0.0), (HUB_R, HUB_H), (hole, HUB_H)]
    build.mesh_obj("hub", lathe(hub, h["body_top"], m, offset=-math.pi / m, closed=True),
                   mats["Steel"], root, props=part_props("l04", "lathe", "socket", group="head"))
    ring = [(SLEEVE_R, 0.0), (RING_OUTER, 0.0), (RING_OUTER, RING_H), (SLEEVE_R, RING_H)]
    build.mesh_obj("ring", lathe(ring, h["body_top"] + HUB_H, socket_n, closed=True),
                   mats["Steel"], root,
                   props=part_props("l05", "lathe", "socket", group="head", retains=("hub",)))
    n = segments(SHADE_BOTTOM_D / 2, 6)
    names = []
    for i, theta in enumerate(SPOKE_ANGLES):
        name = f"spoke_{'abc'[i]}"
        names.append(name)
        build.mesh_obj(name, spoke(HUB_R * math.cos(math.pi / m),
                                   SHADE_BOTTOM_D / 2 * math.cos(math.pi / n) - SHADE_WALL / 2,
                                   h["body_top"], theta),
                       mats["Steel"], root, props=part_props("l06", "box", "hub", group="head"))

    # The shade: a thin cone shell. Its wall is SHADE_WALL measured square to the cloth, so it is
    # wider than that across a level cut. Its cloth ends HEM_T inside each binding's fold.
    cos_cone = SHADE_H / math.hypot(SHADE_H, SHADE_BOTTOM_D / 2 - SHADE_TOP_D / 2)
    wall = SHADE_WALL / cos_cone
    lo, hi = HEM_T, SHADE_H - HEM_T
    shell = [(shade_radius(lo) - wall, lo), (shade_radius(lo), lo), (shade_radius(hi), hi),
             (shade_radius(hi) - wall, hi)]
    off = -math.pi / n
    hem = HEM_T / cos_cone
    # The lower binding's fold is the shade's foot: it rests on the spokes' ends.
    build.mesh_obj("hem_low", lathe(binding(0.0, HEM_PALE_H, wall, hem), h["foot"], n, offset=off,
                                    closed=True), mats["HemPale"], root,
                   props=part_props("l08", "lathe", None, group="head", rests_on=names))
    cone_uv(build.mesh_obj("shade", lathe(shell, h["foot"], n, offset=off, closed=True),
                           mats["Cloth"], root,
                           props=part_props("l07", "lathe", "hem_low", group="head")))
    build.mesh_obj("hem_top", lathe(binding(SHADE_H, SHADE_H - HEM_DARK_H, wall, hem), h["foot"],
                                    n, offset=off, closed=True), mats["HemDark"], root,
                   props=part_props("l08", "lathe", "shade", group="head"))

    build.mesh_obj("bulb", lathe(bulb_profile(), h["sleeve_top"], segments(GLOBE_R)),
                   mats["Bulb"], root, props=part_props("l09", "lathe", "socket", group="head"))
    return root, V(0.0, h["globe_c"], 0.0)


def build_table(mats):
    """The Table: a plain block side table, its top face at y 0 and its centre at x 0, z 0, standing
    on the floor at y -TABLE_H. It is not a product; it gives the lamp a top to stand on, at a side
    table's height. One block, so no part of it overhangs another."""
    root = build.piece("Table")
    s = TABLE_SIDE / 2
    build.mesh_obj("top", box_bm(-s, s, -TABLE_H, 0.0, -s, s), mats["Wood"], root,
                   props=part_props("t01", "box", None))
    return root


def build_room(mats):
    """The Room, as bar 10 builds its own: a floor slab and one back wall standing on it. Origin
    at the floor's top face (y 0), at the wall's front face (z 0), in the middle of the wall."""
    root = build.piece("Room")
    half = ROOM_W / 2
    build.mesh_obj("floor", box_bm(-half, half, -FLOOR_T, 0.0, -WALL_T, ROOM_D), mats["RoomFloor"],
                   root, props=part_props("r01", "box", None))
    build.mesh_obj("wall", box_bm(-half, half, 0.0, WALL_H, -WALL_T, 0.0), mats["RoomWall"], root,
                   props=part_props("r02", "box", "floor"))
    return root


# --- rows ---------------------------------------------------------------------------------------

FRONTGATE = (f"Frontgate Elsie blown glass table lamp page ({FRONTGATE_URL}), as a web search "
             "quoted it (the page itself answered a fetch with HTTP 403)")


def lamp_rows() -> list[Listed]:
    return [
        Listed("l01", "Blown glass base turned as a slender bottle, on a round foot, with long "
               "flutes and a collar of rings", f"{FRONTGATE}: overall height 29-1/2 in, "
               "which sets the scale, and mouth-blown glass with a fluted texture. The "
               "profile, the 16 flutes, the collar and the 5 mm wall are read from the reference "
               f"picture or chosen, as the comments in the build say. The foot is 7 in wide: "
               f"glass bottle lamps 29 in tall publish a base 7 in wide ({FOOT_URLS}); the "
               "picture hides the foot. A blown base is a hollow shell, so it is drawn as one. "
               "min_thickness is the wall.", WALL, None),
        Listed("l02", "Short turned brass neck, on the glass collar", "A modelling choice: a "
               "cap 44 mm across, its 12 mm height read from the picture. It stands for a cap "
               "screwed and cemented to the glass collar, so the row is bonded; threads are "
               "simplified to flush contact and the cap is solid. min_thickness is the cap's "
               "flange.",
               3 * MM, None, held="bonded"),
        Listed("l03", "Lampholder turned as a brass bud, with a sleeve above it, on the neck",
               f"The bud's outline, 39 mm across its belly, 40 mm across its cap "
               f"and 50 mm tall with the nipple, is read from the "
               f"reference picture; the nipple is M10 x 1.0, 10 mm across ({METRIC_NIPPLE_URL}); "
               f"the sleeve is 34 mm across, as a real one that takes the E27 bulb's 27 mm screw "
               f"({SCREW_URL}) with a 3.5 mm wall (a choice), and stands 15 mm above the bud (a "
               "choice). Threads and sockets are simplified to flush contact: the sleeve is solid. "
               "It stands for a holder screwed onto the neck, so the row is bonded. "
               "min_thickness is the nipple's "
               "diameter.", 2 * NIPPLE_R, None, held="bonded"),
        Listed("l04", "Fitter hub, a ring on the lampholder body round the sleeve", "A modelling "
               "choice: a steel ring 39 mm across and 3 mm thick that slides over the sleeve "
               "with 1 mm of play and sits on the body. The shade ring above clamps it there, so "
               "it is held by the clamp and the row rests. min_thickness is the ring.", HUB_H,
               None),
        Listed("l05", "Shade ring, screwed down the sleeve onto the hub", "A modelling "
               "choice: a steel ring 45 mm across and 3.5 mm thick, its bore the sleeve's 34 mm. "
               "It stands for a threaded ring that is screwed on and clamps the hub against the "
               "lampholder's body, so the row is bonded; no thread is drawn. "
               "min_thickness is the ring's height.", RING_H, None, held="bonded"),
        Listed("l06", "Three fitter spokes, welded to the hub, out under the shade's foot",
               "A modelling choice: flat steel spokes 2 mm by 2 mm. Welded, so the row is "
               "bonded. min_thickness is the spoke.", SPOKE_W, None, held="bonded"),
        Listed("l07", "Cone cloth shade, 0.41 m across its lower edge, its foot on the three "
               "spokes", f"Read from the reference picture at the scale of {FRONTGATE}'s overall "
               "height: 300 mm tall, and its top two thirds of its bottom. The bottom is the "
               "page's 16 in, 406 mm (the picture reads 401 mm). The page's 11 in "
               "height and 13-3/4 in top are not "
               "used. The 2 mm wall is a modelling choice. Its cloth ends inside the two "
               "bindings' folds, stitched to the lower one, so the row is bonded. min_thickness "
               "is the wall.",
               SHADE_WALL, None, held="bonded"),
        Listed("l08", "Hem binding folded over the shade's lower edge (pale) and its top "
               "(dark)", "A modelling choice: tape folded over the edge, covering the cloth's "
               "outside and inside faces. Its heights, 8 mm at the lower edge and 4 mm at the top, "
               "are read from the picture and rounded up. Its thickness is not: 0.71 mm is one "
               "layer of cotton twill tape, whose makers list 0.6 to 0.71 mm (figures seen in "
               "listings, the data sheets not read). Stitched through the cloth, "
               "so the row is bonded. The "
               "lower binding's fold is crimped to the spokes' ends with the shade's foot ring. "
               "min_thickness is the tape.",
               HEM_T, None, held="bonded"),
        Listed("l09", "Globe bulb, on the lampholder, inside the shade",
               f"{SCREW_URL}: E27 is a 27 mm screw base, which is the neck. {BULB_URL}, \"Bulb "
               "shapes\": the 230 V general-service bulb is the A60, 60 mm across, which is the "
               "globe. It stands for a bulb screwed in, so the row is bonded; the socket is "
               "simplified to flush contact, the neck's end on the sleeve's top. "
               "min_thickness is the neck.",
               2 * NECK_R, None, held="bonded"),
    ]


def table_rows() -> list[Listed]:
    return [
        Listed("t01", "Side table, a plain block, with the lamp standing on its top", "No "
               "source: a modelling choice. A block 0.50 m square and 0.60 m tall, so the lamp "
               "has a top to stand on at a side table's height beside a seat. min_thickness is "
               "the block's side.", TABLE_SIDE, None),
    ]


def room_rows() -> list[Listed]:
    return [
        Listed("r01", "Floor, a plain slab", "A modelling choice, as bar 10: the room is the least "
               f"the code allows ({CODE_URL}), 3.05 by 2.13 m. min_thickness is the slab.",
               FLOOR_T, None),
        Listed("r02", "Wall, a plain slab standing on the floor", f"{CODE_URL}: the room is the "
               "least the code allows, as bars 07 and 10. The wall's height and thickness are "
               "modelling choices. min_thickness is the slab.", WALL_T, None),
    ]


# --- main ---------------------------------------------------------------------------------------


def main() -> None:
    out, scene, style_path, materials_path = (Path(a) for a in runner.script_args())
    style = load_style(style_path)
    if style.units_per_metre != 1.0:
        raise ValueError("this build is written in metres: the style must say units_per_metre 1")

    build.reset()
    records = load_materials(materials_path)
    mats = {**build.slots(ROLES), **build.materials(records)}
    build.selftest_axes()

    builder = build.PackBuilder(PACK, 1.0, out, SPACING, crease_deg=style.crease_deg,
                                materials=records)
    lamp, bulb = build_lamp(mats)
    table = build_table(mats)
    room = build_room(mats)

    recipe = "bars/11-table-lamp/table_lamp_build.py"
    builder.register(lamp, origin="centre of the glass base's underside, on the table top (y 0)",
                     recipe=Recipe("assembly", f"{recipe}, from {FRONTGATE_URL}"),
                     listed=lamp_rows(), done=DONE_LAMP, size_class="prop", kind="lamp",
                     snap="free", hosts=["glass"],
                     view=View(NEAREST, NEAREST_WHY, hidden=("bottom",),
                               hidden_why="the base stands on the table top, so its underside is "
                               "never seen", farthest_m=LAMP_FARTHEST,
                               farthest_why=LAMP_FARTHEST_WHY))
    builder.register(table, origin="centre of the top face, on the table top (y 0)",
                     recipe=Recipe("assembly", f"{recipe}: a plain block, no product"),
                     listed=table_rows(), done=DONE_TABLE, size_class="piece", kind="table",
                     snap="free", hosts=["top"],
                     view=View(NEAREST, TABLE_NEAREST_WHY, hidden=("bottom",),
                               hidden_why="the block stands on the floor, so its underside is "
                               "never seen", farthest_m=TABLE_FARTHEST,
                               farthest_why=TABLE_FARTHEST_WHY))
    builder.register(room, origin="the floor's top face (y 0) at the wall's front face (z 0), at "
                     "the middle of the wall",
                     recipe=Recipe("assembly", f"{recipe}: a plain room, as bar 10, no product"),
                     listed=room_rows(), done=DONE_ROOM, size_class="piece", kind="floor",
                     snap="free", hosts=["floor"],
                     view=View(NEAREST, "A person walks up to the wall as to the table, an arm's "
                               "length from it. An estimate from that use.", hidden=("bottom",),
                               hidden_why="the slab lies on the ground, so its underside is never "
                               "seen", farthest_m=ROOM_FARTHEST, farthest_why=ROOM_FARTHEST_WHY))
    builder.light(lamp, "bulb", kind="point", point=tuple(bulb), part="bulb",
                  glow=("bulb", "shade", "hem_low", "hem_top"), radius=GLOBE_R,
                  why="The light is at the centre of the bulb's globe, inside the shade. It "
                      "shines through the bulb's glass and through the cloth and its hems, so "
                      "those are glow parts. Its radius is the globe's, 30 mm: an A60 bulb is "
                      f"60 mm across ({BULB_URL}, \"Bulb shapes\"), and its whole frosted "
                      "globe shines.")
    pack = builder.finish(["Lamp", "Table", "Room"])
    export_pieces(pack, scene, pieces=["Lamp", "Table", "Room"])
    layout = Layout(
        name=LAYOUT, frame="gltf",
        placements={
            "room": LayoutPlacement("room", PACK, "Room",
                                    (0.0, -TABLE_H, WALL_Z),
                                    (0.0, 0.0, 0.0, 1.0)),
            "table": LayoutPlacement("table", PACK, "Table", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0),
                                     rests_on="room"),
            "lamp": LayoutPlacement("lamp", PACK, "Lamp", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0),
                                    rests_on="table"),
        },
        stands={})
    (scene / "layouts").mkdir(parents=True, exist_ok=True)
    write_layout(layout, scene / "layouts" / f"{LAYOUT}.json")
    runner.done()


main()
