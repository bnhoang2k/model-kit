"""Build bar 07, a small room with a floor lamp, a chair and a stand-in figure, in Blender. Run it
through `model_kit.blender.runner.run_blender` (bars/07-room/build.py does):

    blender --background --python room_build.py -- <out folder> <scene folder> <style.json>

Four pieces in one pack, `room`:

- `Shell`: the room itself, a floor and three walls (back, left, right), no ceiling. The open side
  faces +z, toward the cameras: it stands in for the fourth wall.
- `FloorLamp`: a floor lamp, a round base, a pole, and a round cloth ball shade that the pole
  enters from below, with a bulb on a socket at the pole's top inside it. The bulb's light shines
  through the bulb's glass and the cloth.
- `Chair`: one still chair, four legs, a seat and a back.
- `Figure`: the live stand-in for a character, a plain column as tall as a published average man.

The layout `room` (written into the scene folder) stands the lamp, the chair and the figure on
the floor (`rests_on` the shell).

Units. Every length below is written in metres; the build turns it into pack units once, by the
style's `units_per_metre` (0.747): `vert` scales each point, and the light's point, the layout
and the stage use the same factor. Axes: X right, Y up, Z front (glTF). Every size is either
published (the page named next to it, opened when the bar was written) or a modelling choice
(marked `CHOICE`, with its reason).

The lamp, the chair and the figure are generic: their sizes come from published sheets, not
their designs.
"""

import math
from itertools import pairwise
from pathlib import Path

import bmesh
from mathutils import Vector

from model_kit.blender import build, runner
from model_kit.blender.export import export_pieces
from model_kit.core.manifest import Layout, LayoutPlacement, Listed, Recipe, View
from model_kit.core.tolerances import EYE_RESOLUTION_ARCMIN
from model_kit.core.units import load_style
from model_kit.core.writer import write_layout

PACK = "room"
LAYOUT = "room"
INCH = 0.0254
FOOT = 12 * INCH
MM = 0.001
U = 0.747  # units per metre; main() checks it against the style

CODE_URL = ("https://www.minneapolismn.gov/media/-www-content-assets/documents/"
            "Attic-bedrooms-1-2-family-dwellings.pdf")
LAMP_URL = "https://www.ikea.com/au/en/p/vindkast-floor-lamp-white-70539087/"
CHAIR_URL = "https://www.ikea.com/us/en/p/teodores-chair-white-30486156/"
BODY_URL = "https://www.cdc.gov/nchs/fastats/body-measurements.htm"
SPACING = 4.0  # metres between pieces in the pack: the shell spans about 3.3 m of X

# Colours of the roles (linear, 0 to 1). The look is flat colour; a part picks one by name.
ROLES = {
    "Plaster": (0.45, 0.42, 0.38),  # CHOICE: a warm mid-grey wall, darker than white so lamp
    #                                 light shows on it (a near-white room cannot show it)
    "Wood": (0.30, 0.20, 0.12),  # CHOICE: a mid-brown wooden floor
    "Metal": (0.10, 0.10, 0.11),  # CHOICE: the lamp's dark base and pole
    "Cloth": (0.80, 0.76, 0.66),  # CHOICE: an off-white cloth shade
    "Glass": (0.90, 0.90, 0.88),  # CHOICE: an opal glass bulb
    "Plastic": (0.55, 0.55, 0.53),  # CHOICE: the chair, a light grey plastic
    "Figure": (0.25, 0.32, 0.45),  # CHOICE: a blue-grey stand-in, plainly not a surface of the room
}

# --- the room: published sizes (2015 Minnesota Residential Code, quoted in the Minneapolis guide)
# "Habitable rooms shall have a floor area of not less than 70 square feet (6.5 m2) and shall not
# be less than 7 feet (2134 mm) in any horizontal dimension" (R304.2 to R304.3), and "a minimum
# ceiling height of 7 feet (2134 mm)" (R305.1). The smallest room the code allows is 7 ft by 10 ft.
ROOM_D = 7 * FOOT  # 2.134 m deep, back wall to the open side: the least horizontal dimension
ROOM_W = 70 * FOOT * FOOT / ROOM_D  # 3.048 m wide: 70 sq ft over the 7 ft depth
ROOM_H = 7 * FOOT  # the walls' height: the least ceiling height (there is no ceiling)
GLAZING_SHARE = 0.08  # "aggregate glazing area of not less than 8 percent of the floor" (R303)

# --- the room: modelling choices ----------------------------------------------------------------
WALL_T = 0.114  # CHOICE: a wood-stud wall with plasterboard on both sides is about 4.5 in thick;
#                 no source was opened for it
FLOOR_T = 0.10  # CHOICE: the floor slab only needs a top to stand on; its thickness is not seen
EYE = 1.6  # CHOICE: a standing eye about 0.15 m under the top of the 1.75 m figure's head

# --- the lamp: published form and sizes (IKEA AU product page, "Measurements" and its text) ------
# The page shows "a round shade", a "sewn shade" of recycled polyester "like a white fluffy cloud",
# and one recommended "LED bulb E27 globe opal white": a cloth ball round one bulb, which the pole
# enters from below. The ruffles are not drawn: the shade is a smooth ball of the published size.
LAMP_H = 1.44  # "Total height 144 cm"; the ball's top is the lamp's top
LAMP_BASE_D = 0.36  # "Base diameter 36 cm"; a disc stands for the page's open tube ring
LAMP_SHADE_D = 0.38  # "Shade diameter 38 cm"; a ball, so it is as tall as it is wide
NECK_R = 13.5 * MM  # E27 names a 27 mm screw base (the page's recommended bulb); the neck is it

# --- the lamp: modelling choices (the page gives none of these) ---------------------------------
BASE_H = 25 * MM  # CHOICE: a low weighted disc
POLE_R = 10 * MM  # CHOICE: a 20 mm metal tube
HOLE_R = POLE_R  # the shade's hole fits the tube it slides over: the cloth touches the pole all
#                  round (a real hole may be looser)
CLOTH = 2 * MM  # CHOICE: a sewn polyester shell over a wire frame is about 2 mm thick
SOCKET_R = 20 * MM  # CHOICE: a lamp socket about 40 mm across
SOCKET_H = 40 * MM  # CHOICE
NIPPLE_R = 5 * MM  # a lamp nipple is M10 x 1.0: "M10 x 1.0 ... ideal for lamp building"
#                    (https://grandbrass.com/nipples-fully-threaded-pipe/fully-threaded-pipe/
#                    metric-threaded-nipples/), and the M in a metric thread is its nominal outer
#                    diameter in mm, so 10 mm across
#                    (https://en.wikipedia.org/wiki/ISO_metric_screw_thread)
NIPPLE_H = 10 * MM  # CHOICE
NECK_H = 25 * MM  # CHOICE
GLOBE_R = 30 * MM  # CHOICE: a 60 mm round bulb; its centre is the ball's centre (below)

# --- the chair: published sizes (IKEA US product page, "Measurements") --------------------------
CHAIR_W = (18 + 1 / 8) * INCH  # "Width 18 1/8 in"
CHAIR_D = (21 + 1 / 4) * INCH  # "Depth 21 1/4 in"
CHAIR_H = (31 + 1 / 2) * INCH  # "Height 31 1/2 in"
SEAT_W = (15 + 3 / 4) * INCH  # "Seat width 15 3/4 in"
SEAT_D = (14 + 5 / 8) * INCH  # "Seat depth 14 5/8 in"
SEAT_H = (17 + 3 / 4) * INCH  # "Seat height 17 3/4 in"

# --- the chair: modelling choices ---------------------------------------------------------------
LEG = 25 * MM  # CHOICE: a 25 mm square leg; the legs stand straight under the seat's corners,
#                so the published width and depth (which take in the legs' splay and the back's
#                rake) are not drawn: this generic chair has neither
SEAT_T = 20 * MM  # CHOICE: a 20 mm seat shell
BACK_T = 20 * MM  # CHOICE: a 20 mm back, standing on the seat's rear edge

# --- the figure: published size (CDC FastStats, body measurements, adults 20 and over) ----------
FIGURE_H = 68.9 * INCH  # men, "Height in inches: 68.9"; the taller of the two published means
FIGURE_R = 0.18  # CHOICE: a column about as wide as a man's shoulders; a stand-in, not a body

# --- the layout: modelling choices (metres, in the shell's frame: y 0 is the floor top, the room's
# inside spans x -W/2 to W/2 and z -D/2 to D/2, the open side at z D/2) -------------------------
LAMP_AT = (-1.15, -0.70)  # CHOICE: the back left corner; the ball clears the left wall by
#                           0.184 m and the back wall by 0.177 m (measured from these values)
CHAIR_AT = (-0.55, -0.45)  # CHOICE: beside the lamp, facing the open side
FIGURE_AT = (0.65, 0.10)  # CHOICE: standing in the right half, clear of the chair

# --- how the room is seen -----------------------------------------------------------------------
NEAREST = 0.5
NEAREST_WHY = (
    "A room seen by a person standing or sitting in it. The nearest they look at a piece is about "
    "an arm's length, 0.5 m: reaching for the lamp's switch, pulling out the chair, standing at a "
    "wall or beside another person. This is an estimate from that use, not a measured study.")
FARTHEST = math.sqrt(ROOM_W ** 2 + ROOM_D ** 2 + EYE ** 2)
FARTHEST_WHY = (
    f"Everything in the room lies within its diagonal: a standing eye ({EYE} m up) in one corner "
    f"sees the far floor corner across the {ROOM_W:.3f} by {ROOM_D:.3f} m floor, "
    f"{FARTHEST:.2f} m away. The far camera stands outside the open side at that distance. This "
    "is an estimate from that use, to be confirmed.")


def view(hidden=(), hidden_why=""):
    return View(NEAREST, NEAREST_WHY, hidden=hidden, hidden_why=hidden_why,
                farthest_m=round(FARTHEST, 3), farthest_why=FARTHEST_WHY)


DONE_SHELL = ("A small room, 3.05 m by 2.13 m inside, the least a habitable room may be: a floor "
              "and three walls 2.13 m high, open on the front side.")
DONE_LAMP = ("A floor lamp 1.44 m tall: a round base, a pole and a round cloth ball shade 0.38 m "
             "across, with a globe bulb on a socket at the pole's top inside it.")
DONE_CHAIR = "A plain chair: four square legs, a seat at 0.45 m and a back up to 0.80 m."
DONE_FIGURE = "A plain column 1.75 m tall, standing in for a person who moves through the room."


# --- geometry helpers (metres, glTF; vert() scales to pack units and maps to Blender's axes) ----


def V(*p) -> Vector:
    return Vector(p)


def vert(bm, p: Vector):
    return bm.verts.new(build.B(p.x * U, p.y * U, p.z * U))


def finished(bm):
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-7)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


def add_box(bm, x0, x1, y0, y1, z0, z1) -> None:
    c = {(i, j, k): vert(bm, V(x, y, z)) for i, x in enumerate((x0, x1))
         for j, y in enumerate((y0, y1)) for k, z in enumerate((z0, z1))}
    for quad in (
        ((0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1)), ((1, 0, 0), (1, 0, 1), (1, 1, 1), (1, 1, 0)),
        ((0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 0, 0)), ((0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1)),
        ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)), ((0, 0, 1), (0, 1, 1), (1, 1, 1), (1, 0, 1)),
    ):
        bm.faces.new([c[q] for q in quad])


def box(x0, x1, y0, y1, z0, z1):
    bm = bmesh.new()
    add_box(bm, x0, x1, y0, y1, z0, z1)
    return finished(bm)


def segments(radius: float) -> int:
    """Facets round a circle of `radius` metres: the fewest whose gap to the curve is half what
    the eye resolves at the nearest viewing distance (`detail`'s rule 1 with room to spare; half
    as many would be past it, so its rule 2 holds too). Even, so a sphere's arc has a middle."""
    limit = NEAREST * math.tan(math.radians(EYE_RESOLUTION_ARCMIN / 60))
    n = math.ceil(math.pi / math.acos(1 - limit / 2 / radius))
    return n + n % 2


def add_lathe(bm, profile, y0: float, segs: int, inward: bool = False) -> None:
    """[(radius, y)] spun about the Y axis, from `y0`. A profile that starts and ends on radius 0
    closes on the axis (finished() welds the zero-area quads into fans). `inward` turns the
    faces to look into the surface: a cavity's wall."""
    rings = [[vert(bm, V(r * math.cos(2 * math.pi * k / segs), y0 + y,
                         r * math.sin(2 * math.pi * k / segs))) for k in range(segs)]
             for r, y in profile]
    for lo, hi in pairwise(rings):
        for k in range(segs):
            quad = (lo[k], hi[k], hi[(k + 1) % segs], lo[(k + 1) % segs])
            bm.faces.new(quad[::-1] if inward else quad)


def lathe(profile, y0: float, segs: int):
    bm = bmesh.new()
    add_lathe(bm, profile, y0, segs)
    return finished(bm)


def cylinder(radius: float, y0: float, height: float):
    return lathe([(0.0, 0.0), (radius, 0.0), (radius, height), (0.0, height)], y0,
                 segments(radius))


# --- the pieces ---------------------------------------------------------------------------------


def part_props(row: str, shape: str, on: str | None, group: str | None = None, **more) -> dict:
    return {"listed": row, "group": group or row, "shape": shape, "on": on, **more}


def build_shell(mats):
    """The Shell: the floor's top face is y 0 and the room's inside is centred on x 0, z 0."""
    root = build.piece("Shell")
    hw, hd, t = ROOM_W / 2, ROOM_D / 2, WALL_T
    build.mesh_obj("floor", box(-hw - t, hw + t, -FLOOR_T, 0.0, -hd - t, hd), mats["Wood"], root,
                   props=part_props("s01", "box", None))
    build.mesh_obj("wall_back", box(-hw - t, hw + t, 0.0, ROOM_H, -hd - t, -hd), mats["Plaster"],
                   root, props=part_props("s02", "box", "floor"))
    build.mesh_obj("wall_left", box(-hw - t, -hw, 0.0, ROOM_H, -hd, hd), mats["Plaster"], root,
                   props=part_props("s03", "box", "floor"))
    build.mesh_obj("wall_right", box(hw, hw + t, 0.0, ROOM_H, -hd, hd), mats["Plaster"], root,
                   props=part_props("s04", "box", "floor"))
    return root


def lamp_heights() -> dict:
    """The lamp's heights from its base's underside, from the published height down. The bulb's
    globe is centred in the ball; the socket and its nipple stand under it on the pole's top."""
    shade_c = LAMP_H - LAMP_SHADE_D / 2  # the ball's top is the lamp's top
    globe_c = shade_c
    socket_top = globe_c - math.sqrt(GLOBE_R ** 2 - NECK_R ** 2) - NECK_H
    pole_top = socket_top - SOCKET_H - NIPPLE_H
    inner = LAMP_SHADE_D / 2 - CLOTH
    if pole_top <= shade_c - inner or globe_c + GLOBE_R >= shade_c + inner:
        raise ValueError("the socket and the bulb do not fit inside the shade")
    return {"shade_c": shade_c, "pole_top": pole_top, "socket_top": socket_top,
            "globe_c": globe_c}


def shade_profile(h: dict):
    """(radius, y) round the cloth ball, from the floor: down the outside from the top, in at the
    hole the pole enters by, and up the inside to the top. Both ends lie on the axis, so the lathe
    closes into one surface with the cavity inside the cloth."""
    r_out, r_in = LAMP_SHADE_D / 2, LAMP_SHADE_D / 2 - CLOTH
    steps = segments(r_out) // 2
    out_end = math.pi - math.asin(HOLE_R / r_out)
    in_end = math.pi - math.asin(HOLE_R / r_in)
    c = h["shade_c"]
    outer = [(r_out * math.sin(out_end * i / steps), c + r_out * math.cos(out_end * i / steps))
             for i in range(steps + 1)]
    inner = [(r_in * math.sin(in_end * i / steps), c + r_in * math.cos(in_end * i / steps))
             for i in range(steps, -1, -1)]
    outer[0], inner[-1] = (0.0, c + r_out), (0.0, c + r_in)
    outer[-1], inner[0] = (HOLE_R, outer[-1][1]), (HOLE_R, inner[0][1])  # the hole's wall
    return outer + inner


def bulb_profile(h: dict):
    """(radius, y) round the bulb, from the socket's top: the neck, then the globe, to its top."""
    lean = math.asin(NECK_R / GLOBE_R)  # where the globe meets the neck, from its bottom
    centre = h["globe_c"] - h["socket_top"]
    steps = segments(GLOBE_R) // 2  # the arc is half a circle's facets
    arc = [(GLOBE_R * math.sin(lean + (math.pi - lean) * i / steps),
            centre - GLOBE_R * math.cos(lean + (math.pi - lean) * i / steps))
           for i in range(steps + 1)]
    arc[-1] = (0.0, centre + GLOBE_R)
    return [(0.0, 0.0), (NECK_R, 0.0), *arc]


def build_lamp(mats):
    """The FloorLamp: origin at the centre of the base's underside, on the floor (y 0)."""
    root = build.piece("FloorLamp")
    h = lamp_heights()
    build.mesh_obj("base", cylinder(LAMP_BASE_D / 2, 0.0, BASE_H), mats["Metal"], root,
                   props=part_props("f01", "lathe", None))
    build.mesh_obj("pole", cylinder(POLE_R, BASE_H, h["pole_top"] - BASE_H), mats["Metal"], root,
                   props=part_props("f02", "lathe", "base", group="head"))
    # the shade: a cloth ball with a hole for the pole and a cavity inside the cloth
    build.mesh_obj("shade", lathe(shade_profile(h), 0.0, segments(LAMP_SHADE_D / 2)),
                   mats["Cloth"], root, props=part_props("f03", "lathe", "pole", group="head"))
    socket = [(0.0, 0.0), (NIPPLE_R, 0.0), (NIPPLE_R, NIPPLE_H), (SOCKET_R, NIPPLE_H),
              (SOCKET_R, NIPPLE_H + SOCKET_H), (0.0, NIPPLE_H + SOCKET_H)]
    build.mesh_obj("socket", lathe(socket, h["pole_top"], segments(SOCKET_R)), mats["Metal"],
                   root, props=part_props("f04", "lathe", "pole", group="head"))
    build.mesh_obj("bulb", lathe(bulb_profile(h), h["socket_top"], segments(GLOBE_R)),
                   mats["Glass"], root, props=part_props("f05", "lathe", "socket", group="head"))
    return root, V(0.0, h["globe_c"], 0.0)


def build_chair(mats):
    """The Chair: origin at the centre of the floor under the seat; the back is toward -z."""
    root = build.piece("Chair")
    hw, hd = SEAT_W / 2, SEAT_D / 2
    leg_top = SEAT_H - SEAT_T
    for name, x, z in (("leg_fl", hw - LEG, hd - LEG), ("leg_fr", -hw, hd - LEG),
                       ("leg_bl", hw - LEG, -hd), ("leg_br", -hw, -hd)):
        build.mesh_obj(name, box(x, x + LEG, 0.0, leg_top, z, z + LEG), mats["Plastic"], root,
                       props=part_props("c01", "box", None))
    build.mesh_obj("seat", box(-hw, hw, leg_top, SEAT_H, -hd, hd), mats["Plastic"], root,
                   props=part_props("c02", "box", None,
                                    rests_on=["leg_fl", "leg_fr", "leg_bl", "leg_br"]))
    build.mesh_obj("back", box(-hw, hw, SEAT_H, CHAIR_H, -hd, -hd + BACK_T), mats["Plastic"],
                   root, props=part_props("c03", "box", "seat"))
    return root


def build_figure(mats):
    """The Figure: origin at the centre of its foot, on the floor."""
    root = build.piece("Figure")
    build.mesh_obj("body", cylinder(FIGURE_R, 0.0, FIGURE_H), mats["Figure"], root,
                   props=part_props("p01", "lathe", None))
    return root


# --- rows ---------------------------------------------------------------------------------------

CODE = f"2015 Minnesota Residential Code, quoted in the Minneapolis attic bedroom guide, {CODE_URL}"
LAMP_SHEET = f"IKEA AU floor lamp product page, Measurements and text, {LAMP_URL}"
CHAIR_SHEET = f"IKEA US chair product page, Measurements, {CHAIR_URL}"


def shell_rows() -> list[Listed]:
    return [
        Listed("s01", "Floor, a slab under the room and its walls", f"{CODE}: a habitable room is "
               "at least 70 sq ft and 7 ft in any horizontal dimension, so 7 ft by 10 ft inside. "
               "The slab's 0.10 m thickness is a modelling choice. min_thickness is the slab.",
               FLOOR_T, None),
        Listed("s02", "Back wall, standing on the floor", f"{CODE}: a ceiling height of at "
               "least 7 ft, so the wall is 7 ft high. The 0.114 m thickness is a modelling choice "
               "(a stud wall with plasterboard). It is built on the floor, so the row is bonded. "
               "min_thickness is the wall.", WALL_T, None, held="bonded"),
        Listed("s03", "Left wall, standing on the floor", f"{CODE}: 7 ft high. The thickness is a "
               "modelling choice. Bonded, as the back wall. min_thickness is the wall.", WALL_T,
               None, held="bonded"),
        Listed("s04", "Right wall, standing on the floor", f"{CODE}: 7 ft high. The thickness is "
               "a modelling choice. Bonded, as the back wall. min_thickness is the wall.", WALL_T,
               None, held="bonded"),
    ]


def lamp_rows() -> list[Listed]:
    return [
        Listed("f01", "Round base, a weighted disc 36 cm across", f"{LAMP_SHEET}: base diameter "
               "36 cm. A disc stands for the page's open tube ring; the 25 mm height is a "
               "modelling choice. min_thickness is the height.", BASE_H, None),
        Listed("f02", "Pole, a metal tube standing on the base and up into the shade",
               f"{LAMP_SHEET}: total height 144 cm; a tube in the materials list. The 20 mm "
               "diameter is a modelling choice. It screws into the base, so the row is bonded. "
               "min_thickness is the diameter.", 2 * POLE_R, None, held="bonded"),
        Listed("f03", "Round cloth ball shade, 38 cm across, the pole entering it from below",
               f"{LAMP_SHEET}: shade diameter 38 cm, a round sewn polyester shade, a shade ring "
               "and bracket in the materials list. It is drawn as a smooth ball (the ruffles are "
               "left out); the 2 mm cloth is a modelling choice. The shade ring holds it on the "
               "pole, so the row is bonded. min_thickness is the cloth.", CLOTH, None,
               held="bonded"),
        Listed("f04", "Socket, screwed onto a threaded nipple at the pole's top, inside the shade",
               "The socket's size is a modelling choice (40 mm across, 40 mm tall). The nipple is "
               "M10 x 1.0, 10 mm across (grandbrass.com metric threaded nipples; the M of a "
               "metric thread is its outer diameter, Wikipedia, ISO metric screw thread). It is "
               "screwed on, so the row is bonded. min_thickness is the nipple's diameter.",
               2 * NIPPLE_R, None, held="bonded"),
        Listed("f05", "Globe bulb, screwed into the socket", f"{LAMP_SHEET}: the page recommends "
               "an E27 globe bulb; E27 names a 27 mm screw base, which is the neck. The 60 mm "
               "globe is a modelling choice. It is screwed in, so the row is bonded. "
               "min_thickness is the neck.", 2 * NECK_R, None, held="bonded"),
    ]


def chair_rows() -> list[Listed]:
    return [
        Listed("c01", "Four square legs, standing on the floor", f"{CHAIR_SHEET}: seat height 17 "
               "3/4 in, the legs run up to the seat's underside. The 25 mm square section and the "
               "straight legs are modelling choices. min_thickness is the leg.", LEG, None),
        Listed("c02", "Seat, resting across the four legs", f"{CHAIR_SHEET}: seat width 15 3/4 "
               "in, seat depth 14 5/8 in, seat height 17 3/4 in. The 20 mm thickness is a "
               "modelling choice. min_thickness is the seat.", SEAT_T, None),
        Listed("c03", "Back, standing on the seat's rear edge", f"{CHAIR_SHEET}: height 31 1/2 in "
               "overall. The 20 mm thickness is a modelling choice. It is fixed to the seat, so "
               "the row is bonded. min_thickness is the back.", BACK_T, None, held="bonded"),
    ]


def figure_rows() -> list[Listed]:
    return [
        Listed("p01", "A column as tall as an average man, standing on the floor", f"{BODY_URL}: "
               "average height of men 20 and over, 68.9 in. The 0.36 m width is a modelling "
               "choice; the column stands in for a moving character and is not a body. "
               "min_thickness is the width.", 2 * FIGURE_R, None),
    ]


# --- main ---------------------------------------------------------------------------------------


def main() -> None:
    out, scene, style_path = (Path(a) for a in runner.script_args())
    style = load_style(style_path)
    if style.units_per_metre != U:
        raise ValueError(f"this build turns metres into units at {U}: the style must say so")

    build.reset()
    mats = build.slots(ROLES)
    build.selftest_axes()

    builder = build.PackBuilder(PACK, U, out, SPACING * U, crease_deg=style.crease_deg)
    shell = build_shell(mats)
    lamp, bulb = build_lamp(mats)
    chair = build_chair(mats)
    figure = build_figure(mats)

    recipe = "bars/07-room/room_build.py"
    builder.register(shell, origin="the floor's top face (y 0), at the centre of the room inside",
                     recipe=Recipe("assembly", f"{recipe}, from {CODE_URL}"),
                     listed=shell_rows(), done=DONE_SHELL, size_class="piece", kind="room",
                     snap="free", hosts=["floor"],
                     view=view(("bottom",), "the floor slab lies on the ground, so its underside "
                                            "is never seen"))
    builder.register(lamp, origin="centre of the base underside, on the floor (y 0)",
                     recipe=Recipe("assembly", f"{recipe}, from {LAMP_URL}"),
                     listed=lamp_rows(), done=DONE_LAMP, size_class="prop", kind="lamp",
                     snap="free", hosts=["base"],
                     view=view(("bottom",), "the base stands on the floor, so its underside is "
                                            "never seen"))
    builder.register(chair, origin="centre of the floor under the seat, back toward -z",
                     recipe=Recipe("assembly", f"{recipe}, from {CHAIR_URL}"),
                     listed=chair_rows(), done=DONE_CHAIR, size_class="piece", kind="chair",
                     snap="free", hosts=["leg_fl", "leg_fr", "leg_bl", "leg_br"], view=view())
    builder.register(figure, origin="centre of the foot, on the floor (y 0)",
                     recipe=Recipe("assembly", f"{recipe}, from {BODY_URL}"),
                     listed=figure_rows(), done=DONE_FIGURE, size_class="piece",
                     kind="figure", snap="free", hosts=["body"],
                     view=view(("bottom",), "the figure stands on the floor, so its underside "
                                            "is never seen"))
    builder.light(lamp, "bulb", kind="point", point=tuple(c * U for c in bulb), part="bulb",
                  glow=("bulb", "shade"), radius=GLOBE_R * U,
                  why="The light is at the centre of the bulb's globe, at the centre of the cloth "
                      "ball shade that encloses it. It shines through the bulb's glass and "
                      "through the cloth shade, so both are glow parts.")
    names = ["Shell", "FloorLamp", "Chair", "Figure"]
    pack = builder.finish(names)
    export_pieces(pack, scene, pieces=names)

    def at(x, z):
        return (x * U, 0.0, z * U)

    layout = Layout(
        name=LAYOUT, frame="gltf",
        placements={
            "shell": LayoutPlacement("shell", PACK, "Shell", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
            "lamp": LayoutPlacement("lamp", PACK, "FloorLamp", at(*LAMP_AT), (0.0, 0.0, 0.0, 1.0),
                                    rests_on="shell"),
            "chair": LayoutPlacement("chair", PACK, "Chair", at(*CHAIR_AT), (0.0, 0.0, 0.0, 1.0),
                                     rests_on="shell"),
            "figure": LayoutPlacement("figure", PACK, "Figure", at(*FIGURE_AT),
                                      (0.0, 0.0, 0.0, 1.0), rests_on="shell"),
        },
        stands={})
    (scene / "layouts").mkdir(parents=True, exist_ok=True)
    write_layout(layout, scene / "layouts" / f"{LAYOUT}.json")
    print("ROOM CAMERAS", stage_cameras(bulb))
    runner.done()


def stage_cameras(bulb: Vector) -> dict:
    """The two stage cameras, in layout units, printed so stage.json can be checked against the
    build: `near` is the nearest distance from the shade's centre, `far` the farthest distance
    from the foot of the back wall, from outside the open side at eye height."""
    shade_c = V(LAMP_AT[0], LAMP_H - LAMP_SHADE_D / 2, LAMP_AT[1])
    look = V(0.6, 0.0, 0.8)
    near = shade_c + look * NEAREST
    target = V(0.0, 0.0, -ROOM_D / 2)
    far = V(0.0, EYE, target.z + math.sqrt(FARTHEST ** 2 - EYE ** 2))
    return {"near": {"position": [round(c * U, 4) for c in near],
                     "target": [round(c * U, 4) for c in shade_c]},
            "far": {"position": [round(c * U, 4) for c in far],
                    "target": [round(c * U, 4) for c in target]},
            "bulb": [round(c * U, 4) for c in bulb]}


main()
