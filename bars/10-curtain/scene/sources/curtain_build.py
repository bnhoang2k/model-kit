"""Build bar 10, the curtain bar, in Blender. Run it through `model_kit.blender.runner.run_blender`
(bars/10-curtain/build.py does):

    blender --background --python curtain_build.py -- <out folder> <scene folder> <style.json>
        <materials.json>

Two pieces in one pack, `curtain`:

- `Room`: a floor slab and one wall (the part `wall`), a plain room corner for the curtain to hang
  in. The wall publishes the rest mount `rod_wall`, where the middle bracket's plate meets it.
- `Curtain`: a rod on three brackets, an end piece on each end of the rod, and two panels hung on
  it: a heavy cloth (right) and a sheer one (left). Each panel hangs from a ring at each side edge
  and one between each two folds (7 and 8 rings for 6 and 7 folds). Each ring carries one small
  clip (a short hook down to a clip a centimetre wide whose two jaws pinch the cloth's top edge),
  and the clip is bonded to the cloth.

The layout `wall` (written into the scene folder) puts the Curtain on the Room's mount.

How each part is held, read from the geometry (the pack says the same in its rows):

- the three brackets are fixed to the wall: their plates lie against it. They are the piece's
  anchors (`hosts`), and the layout places the piece `on` the wall's mount through the middle one;
- the rod rests in a cradle on each bracket, between two lips that clear it by 1 mm, so it cannot
  roll off;
- an end piece is fixed to the rod's end: its neck is the rod's own section and touches the rod's
  end face. Its head is wider than the rings' bore, so no ring leaves over it;
- a ring hangs on the rod: the flat at the top of its bore lies on the flat at the top of the rod;
- two screw heads lie on each bracket's plate, one above the arm and one below, fixed there;
- a clip hangs from its ring: its hook is a wire bent into an eye round the ring's foot, and the eye
  lies on the flat at the bottom of the ring's bore. The hook is bonded to the ring (a hook through
  an eye is a joint the checks cannot read);
- the clip's two jaws stand 0.25 of `sight.gap` (`cloth.PIPING_CLEAR_OF_EYE`, as the piping on
  upholstery does) off the cloth's two faces and its bridge off the cloth's top edge: under what the
  eye sees and inside the contact length, so the cloth touches the clip as far as the eye can tell
  and no sliver of it lies inside a jaw to float noise. The clip is bonded to the cloth, which is
  held by that pinch and not by resting on a patch;
- a panel is held by all its clips together (`rests_on`, bonded).

The cloth is cut wider than it hangs (fullness 1.8 and 2) and gathered to the width the pictures
show, so its folds are open and shallow; `hung_cloth` gives no more than that.

What `core.upholstery.hung_cloth` gives, and what the pictures show that it does not: a plain
folded sheet, folds straight down. It has no heading (the cloth above the rings, pleated), no
break at the floor, and no knots in the cloth. The clips take the cloth's top edge as it is.

Units. The style says 1 unit per metre, so every length below is metres and is a pack unit.
Axes: X right, Y up, Z front (glTF, toward the room). Every size is either published (the page
named next to it, opened when the bar was written) or a modelling choice (marked `CHOICE`).
"""

import math
from itertools import pairwise
from pathlib import Path

import bmesh
import numpy as np

from model_kit.blender import build, runner, upholstery
from model_kit.blender.export import export_pieces
from model_kit.core import cloth as cloth_core
from model_kit.core import edges
from model_kit.core import upholstery as upholstery_core
from model_kit.core.manifest import Layout, LayoutPlacement, Listed, Recipe, Ref, View
from model_kit.core.manifest.pack import load_materials
from model_kit.core.sight import Sight, view_floor
from model_kit.core.units import load_style
from model_kit.core.writer import write_layout

PACK = "curtain"
LAYOUT = "wall"
U = 1.0  # units per metre; main() checks it against the style
INCH = 0.0254
SPACING = 4.0  # metres between pieces in the pack: the room is about 3 m wide

MAJGULL_URL = ("https://www.ikea.com/us/en/p/majgull-room-darkening-curtains-1-pair-beige-yellow-"
               "with-heading-tape-40586023/")
TERESIA_URL = ("https://www.ikea.com/us/en/p/teresia-sheer-curtains-1-pair-white-with-rod-pocket-"
               "90232331/")
HUGAD_URL = "https://www.ikea.com/us/en/p/hugad-curtain-rod-black-30217135/"
BRACKET_URL = "https://www.ikea.com/us/en/p/betydlig-wall-ceiling-bracket-black-60217228/"
RING_URL = "https://www.ikea.com/us/en/p/syrlig-curtain-ring-with-clip-and-hook-black-80224096/"
HEM_URL = ("https://www.diy.com/ideas--advice/home--furnishing/curtains-blinds--shutters/"
           "how-to-measure-for-curtains")
CODE_URL = ("https://www.minneapolismn.gov/media/-www-content-assets/documents/"
            "Attic-bedrooms-1-2-family-dwellings.pdf")

# --- the room: published sizes (as bar 07: the least a habitable room may be) ---------------------
# 2015 Minnesota Residential Code as quoted in the Minneapolis guide: a habitable room is not under
# 7 ft (2134 mm) in any horizontal dimension and 70 square feet (6.5 m2) in floor area.
ROOM_D = 7 * 12 * INCH  # 2.134 m, the wall to the open side
ROOM_W = 70 * 12 * INCH * 12 * INCH / ROOM_D  # 3.048 m
EYE = 1.6  # CHOICE: a standing eye (as bar 07)
WALL_T = 0.114  # CHOICE: a wood-stud wall with plasterboard on both sides (as bar 07)
FLOOR_T = 0.10  # CHOICE: it only needs a top to stand on
# CHOICE: a 9 ft ceiling. The curtain is 98 in long and hangs from a rod above its top, so the
# wall must clear 2.5 m; no source was opened for a ceiling height.
WALL_H = 9 * 12 * INCH

# --- the cloth: one published scale, the rest read from the pictures ----------------------------
# The IKEA US pages (MAJGULL, the heavy cloth; TERESIA, the sheer) list "Length 98 in" for a panel,
# the one scale taken for the cloth: DROP. A panel's width is not taken from them: it follows from
# the gathered width read from the pictures and the page's fullness, "multiply the rod/track width
# by 1.5 for a full look, or 2 for an extra full look" (TERESIA, "Good to know"): the heavy cloth
# takes 1.8 (between full and extra full) and the sheer 2 (extra full).
DROP = 98 * INCH  # "Length 98 in": the heading's top to the hem
# B&Q's guide: floor-length curtains sit "1-2cm above the floor for a sleek finish", and the drop
# is measured to 1 cm above the floor ("subtract 1cm for clearance").
HEM_CLEAR = 0.01
FULL_HEAVY = 1.8  # CHOICE: between IKEA's "1.5 for a full look" and "2 for an extra full look"
FULL_SHEER = 2.0  # IKEA: "2 for an extra full look"

# The rest is read from the picture of a sheer pair on a rod (width against the rod's 2.11 m, which
# is the other published scale): a panel's gathered top is about 0.27 of the rod's length, 0.56 m;
# it falls almost straight (about 1.05 times as wide at the hem), in 7 folds; the heavy cloth's
# folds, in its own picture, are 5 or 6, wide and uneven, opening toward the hem.
GATHER = 0.56  # CHOICE: a panel's gathered width at the rod, read from the picture
HEAVY = {"gathered_top": GATHER, "gathered_hem": 0.73, "folds": 6, "thick": 0.0015, "seed": 7,
         "cloth_width": FULL_HEAVY * GATHER}
# CHOICE (heavy): hem 1.3 times the top (the picture's cloth opens toward the hem); 1.5 mm is the
# velvet's thickness in the earlier fixture (unmeasured).
SHEER = {"gathered_top": GATHER, "gathered_hem": 0.59, "folds": 7, "thick": 0.0005, "seed": 12,
         "cloth_width": FULL_SHEER * GATHER}
# CHOICE (sheer): 7 folds, nearly straight down (0.03 m wider at the hem); a voile is about half a
# millimetre through (unmeasured). Seeds: of seeds 1 to 12 the most uneven crest spacing is 7
# (heavy 0.17, sheer 0.19 of the mean), and the heavy cloth takes it. On the sheer, seeds 6 and 7
# each give one crest so flat that a clip there has no fold to sit on (the `detail` check pointed
# it out); seed 12 (0.18) is the most uneven of the rest.
CLIP_W = 0.01  # CHOICE: a plain clip a centimetre wide, at each crest and each side edge

# --- the rod, end pieces and brackets: published sizes (IKEA US product pages) --------------------
ROD_LENGTH = 83 * INCH  # HUGAD "47-83 in" rod at its longest, with 3 brackets (55 to 83 in)
ROD_R = 0.020  # CHOICE: read from the picture: the rod is about 0.019 of its own length across,
#                0.040 m of the 2.108 m (HUGAD's 1 1/8 in rod is thinner than the picture's)
RING_ID = 2 * ROD_R + 0.010  # CHOICE: the bore is 1 cm wider than the rod (5 mm all round if
#                              centred; a ring hangs, touching at the top). SYRLIG: "pick a ring
#                              diameter larger than the curtain rod diameter"; its own ring size
#                              was not used
BRACKET_PROJ = 5.75 * INCH  # BETYDLIG "5 3/4 in long"; read as the projection from the wall
#                             (the front lip's outer face stands there)
BRACKET_PLATE = 4.25 * INCH  # BETYDLIG "4 1/4 in wide"; read as the plate's height up the wall
BRACKET_ARM = 1.0 * INCH  # BETYDLIG "1 in high"; read as the arm's width along the rod

# --- choices the pages do not give ---------------------------------------------------------------
N = 32  # sides of every round part: the sagitta of the largest (the end head) is 1.1e-4 m
RING_T = 0.004  # CHOICE: a ring's radial thickness
RING_W = 0.006  # CHOICE: its width along the rod
HEAD_R = 0.030  # CHOICE: an end piece's head, wider than the rings' bore so none slides off
NECK_L = 0.004  # CHOICE: the end piece's neck on the rod
HEAD_L = 0.030  # CHOICE: its head's length
TIP_L = 0.006  # CHOICE: its chamfered end
TIP_R = 0.022  # CHOICE: the chamfer's small radius
BRACKET_X = 0.99  # CHOICE: the outer brackets stand 0.064 m inside the rod's ends
PLATE_T = 0.008  # CHOICE: the wall plate's thickness
ARM_T = 0.006  # CHOICE: the arm's thickness under the cradle
LIP_T = 0.004  # CHOICE: the back lip's thickness; the front lip reaches BRACKET_PROJ
LIP_H = 0.012  # CHOICE: a lip stands this far above the rod's centre line
LIP_CLEAR = 0.001  # CHOICE: a lip clears the rod by 1 mm, so it touches nothing but the floor
ROD_Z = 0.12  # CHOICE: the rod's axis stands 0.12 m from the wall, inside the bracket's 0.146 m
HOOK_DROP = 0.012  # CHOICE: a short hook: it drops from the ring's underside to the clip's bridge
HOOK_W = 0.0015  # CHOICE: the hook is one 1.5 mm wire, bent into an eye round the ring's foot
EYE_CLEAR = 0.0005  # CHOICE: the eye clears the ring's two sides and its underside by 0.5 mm
EYE_BEND = 4  # CHOICE: steps round each outer corner of the eye
SCREW_R = 0.004  # CHOICE: a round head 8 mm across, for the two screws a bracket takes
SCREW_N = 20  # CHOICE: its sides, in fours as its cross is. At 24 an edge is one the eye cannot see
#               from `NEAREST` (taking it out leaves 0.136 mm, under the 0.145 mm it resolves there)
SCREW_H = 0.0025  # CHOICE: how far the head stands off the plate
SCREW_SLOT = 0.0012  # CHOICE: the width of its cross recess
SCREW_DEEP = 0.0012  # CHOICE: and the recess's depth
SCREW_IN = 0.018  # CHOICE: each screw stands this far in from the plate's end
JAW_T = 0.0008  # CHOICE: a steel clip's sheet, 0.8 mm
JAW_H = 0.02  # CHOICE: the jaws grip 2 cm of the cloth
BRIDGE_T = 0.0008  # CHOICE: the clip's bridge is the same sheet
CLIP_ROUNDS = 4  # at most this many halvings of a clip's steps to satisfy the eye
RIGHT_EDGE = 0.93  # CHOICE: the heavy panel's gathered top ends here, 0.06 m inside the bracket
LEFT_EDGE = -0.93  # CHOICE: and the sheer's begins here

# --- how the curtain is seen --------------------------------------------------------------------
NEAREST = 0.5
NEAREST_WHY = (
    "A curtain is seen nearest by a person who walks up to it and draws it by hand, about half a "
    "metre away, an arm's length, as for the rolled arm and bar 07's lamp. The rings and clips at "
    "its top are seen from a little further, but never nearer. This is an estimate from that use, "
    "not a measured study.")
FARTHEST = round(math.sqrt(ROOM_W ** 2 + ROOM_D ** 2 + EYE ** 2), 3)
FARTHEST_WHY = (
    f"The room's corner-to-corner diagonal with a standing eye: from an eye {EYE} m up in one "
    f"corner to the opposite floor corner of the {ROOM_W:.3f} by {ROOM_D:.3f} m floor is "
    f"{FARTHEST:.2f} m, as in bar 07. No point of the room is farther than that from an eye in it. "
    "This is an estimate from the room's size, to be confirmed.")

DONE_ROOM = ("A floor 3.05 m wide and 2.25 m deep (2.13 m clear of the wall) with one back wall "
             "2.74 m high, the wall the curtain hangs on.")
DONE_CURTAIN = ("A 2.11 m rod 0.04 m across on three brackets 0.146 m deep, with an end "
                "piece on each end and 15 rings on it. The right panel is a heavy mustard cloth in "
                "six open folds, the left a sheer off-white cloth in seven. Each panel is floor "
                "length (2.49 m, its hem 1 cm above the floor) and hangs from a ring at each side "
                "edge and one between each two folds, each holding the panel's top edge in a small "
                "clip.")


# --- meshes (glTF metres; `solid` maps them into Blender) -----------------------------------------


def solid(name, verts, polys, mat, parent, props):
    """A part from vertex positions and polygons (index tuples), wound any way: the normals are
    recalculated outward. The caller must pass one closed surface (or several)."""
    bm = bmesh.new()
    made = [bm.verts.new(build.B(*map(float, p))) for p in verts]
    for poly in polys:
        bm.faces.new([made[i] for i in poly])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return build.mesh_obj(name, bm, mat, parent, props=props)


def ring_points(x, y, z, r, n=N):
    """`n` points round the x axis through (x, y, z) at radius `r`, the first at half a step from
    straight up, so that a flat faces straight up and one straight down (n a multiple of 4)."""
    a = (np.arange(n) + 0.5) * 2 * math.pi / n
    return [(x, y + r * math.cos(t), z + r * math.sin(t)) for t in a]


def lathe_x(profile, y, z, n=N):
    """A closed solid turned about the line through (., y, z) along x. `profile` is [(x, radius)]
    from one end to the other; a radius 0 end is a point. Rings of equal count are joined by
    quads; a ring of radius 0 becomes the fan's centre."""
    verts, polys, rings = [], [], []
    for xx, r in profile:
        if r == 0.0:
            rings.append(len(verts))
            verts.append((xx, y, z))
        else:
            rings.append(len(verts))
            verts.extend(ring_points(xx, y, z, r, n))
    for a, b in zip(range(len(profile) - 1), range(1, len(profile)), strict=True):
        ra, rb = profile[a][1], profile[b][1]
        for k in range(n):
            k1 = (k + 1) % n
            if ra == 0.0:
                polys.append((rings[a], rings[b] + k, rings[b] + k1))
            elif rb == 0.0:
                polys.append((rings[a] + k, rings[a] + k1, rings[b]))
            else:
                polys.append((rings[a] + k, rings[a] + k1, rings[b] + k1, rings[b] + k))
    return verts, polys


def annulus_x(x0, x1, y, z, r_in, r_out, n=N):
    """A ring about the x axis through (., y, z): a band of width x1 - x0 between two radii."""
    verts, polys = [], []
    for x in (x0, x1):
        verts.extend(ring_points(x, y, z, r_out, n))
        verts.extend(ring_points(x, y, z, r_in, n))
    o0, i0, o1, i1 = 0, n, 2 * n, 3 * n
    for k in range(n):
        k1 = (k + 1) % n
        polys.append((o0 + k, o0 + k1, o1 + k1, o1 + k))  # the outside
        polys.append((i0 + k, i1 + k, i1 + k1, i0 + k1))  # the bore
        polys.append((o0 + k, i0 + k, i0 + k1, o0 + k1))  # the near face
        polys.append((o1 + k, o1 + k1, i1 + k1, i1 + k))  # the far face
    return verts, polys


def prism(top, bottom):
    """A closed solid of two quads: `top` and `bottom` are 4 corners each, in the same order round
    (their sides are the quads between them)."""
    verts = list(top) + list(bottom)
    polys = [(0, 1, 2, 3), (7, 6, 5, 4)]
    polys += [(k, (k + 1) % 4, 4 + (k + 1) % 4, 4 + k) for k in range(4)]
    return verts, polys


def eye_loop(x, z, y_top, y_foot, seat, half_x, wire, bend=EYE_BEND):
    """The hook's eye: a loop of square wire in the plane along the rod, round the ring's section.
    Its hole is `half_x` wide either side of `x`, from `y_top` down to `y_foot`. At `y_top` it lies
    on the ring's bore over `seat` either side of `x`; from there it rises to its own corners, so it
    bears on the ring and not past the ring's sides. Its outer corners are bent."""
    rise = half_x - seat
    hole = [(half_x, y_top + rise), (seat, y_top), (-seat, y_top), (-half_x, y_top + rise),
            (-half_x, y_foot), (half_x, y_foot)]
    corner = [hole[0], hole[3], hole[4], hole[5]]
    outer = [(cx + wire * math.cos(t), cy + wire * math.sin(t))
             for c, (cx, cy) in enumerate(corner)
             for t in (math.pi / 2 * (c + q / bend) for q in range(bend + 1))]
    m, n = len(outer), len(outer) + len(hole)
    verts = [(x + a, b, z + dz) for dz in (-wire / 2, wire / 2) for a, b in (*hole, *outer)]
    first = [0, 3, 4, 5]                    # each outer corner's own corner of the hole
    polys = [(c, n + c, n + (c + 1) % 6, (c + 1) % 6) for c in range(6)]
    for k in range(m):
        k1, c = (k + 1) % m, k // (bend + 1)
        a, b = 6 + k, 6 + k1
        polys.append((a, b, n + b, n + a))
        side = [first[c], a, b]
        if k1 // (bend + 1) != c:           # a straight side: the hole's points to the next corner
            step = first[(c + 1) % 4]
            side += [step] + ([2, 1] if c == 0 else [])
        polys += [tuple(side), tuple(n + v for v in side)]
    return verts, polys


def screw_head(x, y, z):
    """A screw's plain round head, straight-sided and flat on top, with a cross recess: its back on
    the plate at `z`, facing +z."""
    n, w, arm = SCREW_N, SCREW_SLOT / 2, 0.6 * SCREW_R
    turn = (np.arange(n) + 0.5) * 2 * math.pi / n
    rim = [(math.cos(t), math.sin(t)) for t in turn]
    cross = [(arm, -w), (arm, w), (w, w), (w, arm), (-w, arm), (-w, w), (-arm, w), (-arm, -w),
             (-w, -w), (-w, -arm), (w, -arm), (w, -w)]
    rings = [(SCREW_R, 0.0), (SCREW_R, SCREW_H)]
    verts = [(x + r * c, y + r * s, z + h) for r, h in rings for c, s in rim]
    top, floor = len(verts), len(verts) + len(cross)
    verts += [(x + c, y + s, z + h) for h in (SCREW_H, SCREW_H - SCREW_DEEP) for c, s in cross]
    polys = [tuple(range(n))]
    polys += [tuple(floor + k for k in part) for part in (
        (2, 5, 8, 11), (0, 1, 2, 11), (3, 4, 5, 2), (6, 7, 8, 5), (9, 10, 11, 8))]
    for a in range(len(rings) - 1):
        polys += [(a * n + k, a * n + (k + 1) % n, (a + 1) * n + (k + 1) % n, (a + 1) * n + k)
                  for k in range(n)]
    polys += [(top + k, top + (k + 1) % 12, floor + (k + 1) % 12, floor + k) for k in range(12)]
    # the face between the rim and the cross: both go round once, joined in order of angle
    out, inn = ([(math.atan2(s, c) % (2 * math.pi), start + k) for k, (c, s) in enumerate(line)]
                for line, start in ((rim, (len(rings) - 1) * n), (cross, top)))
    out, inn = (sorted(line) for line in (out, inn))
    out, inn = (line + [(line[0][0] + 2 * math.pi, line[0][1])] for line in (out, inn))
    i = j = 0
    while i < len(out) - 1 or j < len(inn) - 1:
        if j == len(inn) - 1 or (i < len(out) - 1 and out[i + 1][0] <= inn[j + 1][0]):
            polys.append((out[i][1], out[i + 1][1], inn[j][1]))
            i += 1
        else:
            polys.append((out[i][1], inn[j + 1][1], inn[j][1]))
            j += 1
    return verts, polys


def ear_clip(points2):
    """Triangles (index triples) of a simple polygon given as 2-D points, by ear clipping."""
    idx = list(range(len(points2)))
    area = sum(points2[i][0] * points2[(i + 1) % len(idx)][1]
               - points2[(i + 1) % len(idx)][0] * points2[i][1] for i in idx)
    sign = 1.0 if area > 0 else -1.0
    out = []

    def cross(a, b, c):
        return ((points2[b][0] - points2[a][0]) * (points2[c][1] - points2[a][1])
                - (points2[b][1] - points2[a][1]) * (points2[c][0] - points2[a][0])) * sign

    def inside(p, a, b, c):
        return cross(a, b, p) > 0 and cross(b, c, p) > 0 and cross(c, a, p) > 0

    while len(idx) > 3:
        for i in range(len(idx)):
            a, b, c = idx[i - 1], idx[i], idx[(i + 1) % len(idx)]
            if cross(a, b, c) <= 1e-18:
                continue
            if any(inside(p, a, b, c) for p in idx if p not in (a, b, c)):
                continue
            out.append((a, b, c))
            idx.pop(i)
            break
        else:
            raise ValueError("ear clipping found no ear: the polygon is not simple")
    out.append(tuple(idx))
    return out


# --- the cloth and its clips -----------------------------------------------------------------------


def crest_columns(z):
    """The columns of the top row at the crest of each fold: the row's local maxima of z (toward
    the room). A fold that stays under 90 degrees of turn has one crest and no other maximum."""
    peaks = [i for i in range(1, len(z) - 1) if z[i] > z[i - 1] and z[i] >= z[i + 1]]
    return peaks


class Panel:
    """One hung panel: its cloth mesh in the piece frame, its front and rear face grids and the
    top row, ready to cut clips from."""

    def __init__(self, sizes, x_edge, side, sight, z_rod):
        self.sizes = dict(drop=DROP, **sizes)
        mesh = upholstery_core.hung_cloth(sight=sight, units_per_metre=U, **self.sizes)
        ids = sorted({i for f, r in zip(mesh.faces, mesh.regions, strict=True) if r == "face"
                      for i in f})
        rows = len(np.unique(mesh.verts[ids, 1].round(9)))
        half = len(ids) // 2
        # `hung_cloth` starts and ends every fold on one straight line, its two side edges with
        # them, and lets the folds stand out from that line by unequal depths. The panel hangs from
        # that line: turned half round, it faces the room, so each clip is straight under its
        # ring and the panel's two side edges are clipped too.
        self.front = np.array(ids[half:]).reshape(rows, -1)[:, ::-1]
        self.rear = np.array(ids[:half]).reshape(rows, -1)[:, ::-1]
        # the panel's gathered top spans x -g/2 .. g/2 on its own frame; the outer edge goes at
        # `x_edge`, and the line it hangs from (z 0 in the cloth's frame) on the rod's axis
        g = sizes["gathered_top"]
        dx = x_edge - g / 2 if side > 0 else x_edge + g / 2
        self.pose = cloth_core.pose((dx, HEM_CLEAR, z_rod), yaw_deg=180.0)
        self.mesh = mesh
        self.verts = mesh.verts @ self.pose[:3, :3].T + self.pose[:3, 3]
        last = self.front.shape[1] - 1
        self.crests = [0, *crest_columns(self.top_line()[:, 2]), last]
        if len(self.crests) != sizes["folds"] + 1:
            raise ValueError(f"the top row has {len(self.crests)} crests for {sizes['folds']} "
                             "folds: a fold leans over its trough, so a crest is not one column")

    def grid(self, which):
        return self.verts[which]

    def top_line(self):
        """The middle of the top row, (columns, 3)."""
        return (self.grid(self.front)[-1] + self.grid(self.rear)[-1]) / 2

    def windows(self):
        """For each crest, the run [first, last] of columns a clip covers (those within `CLIP_W / 2`
        along the top line of its middle, at least one column either side) and its middle, a point
        of the top line: the crest, or on a side edge half a clip in from the edge."""
        line = self.top_line()
        arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(line[:, [0, 2]], axis=0).T))])
        out = []
        for c in self.crests:
            at = min(max(arc[c], CLIP_W / 2), arc[-1] - CLIP_W / 2)
            near = np.flatnonzero(np.abs(arc - at) <= CLIP_W / 2 + cloth_core.EDGE_WELD)
            first, last = min(near.min(), c - 1), max(near.max(), c + 1)
            middle = np.array([np.interp(at, arc, line[:, k]) for k in range(3)])
            out.append((int(max(first, 0)), int(min(last, len(arc) - 1)), middle))
        return out


def catmull(points, j, t):
    """The uniform Catmull-Rom curve through `points` (N, 3) at parameter `t` of step `j` (from
    point j to point j + 1); the two ends repeat."""
    p0, p1, p2, p3 = (points[min(max(j + k, 0), len(points) - 1)] for k in (-1, 0, 1, 2))
    return 0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                  + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3)


def clip_cut(panel: Panel, first, last, split, clear):
    """One cut of the clip's sleeve over columns first..last of the top row: two jaw plates along
    the cloth's two faces and a bridge over its top edge, one closed shell. Its inner faces lie on
    the cloth's own faces (the top row, and the cloth `JAW_H` lower on the cloth's own column lines:
    between the top two rows the cloth is the straight blend, cut here on its diagonal), each
    standing `clear` off the cloth, which is more than the blend's twist. Its outer faces stand `JAW_T`
    further out,
    each on the curve through the columns' outer points, and step j (between column j and j + 1)
    is cut in `split[j]` pieces. Returns (vertices, polygons, for each vertex ring its step)."""
    fgrid, rgrid = panel.grid(panel.front), panel.grid(panel.rear)
    top_y = fgrid[-1, 0, 1]
    share = JAW_H / (top_y - fgrid[-2, 0, 1])
    cols = list(range(first, last + 1))
    f_skin, r_skin = fgrid[-1, cols], rgrid[-1, cols]
    across = f_skin - r_skin
    across /= np.linalg.norm(across, axis=1)[:, None]
    lift = np.array([0.0, clear, 0.0])
    # the clip's inner faces and the underside of its bridge stand `clear` off the cloth's faces
    # and top edge, so that no sliver of the cloth lies inside a jaw to float noise
    f_top, r_top = f_skin + clear * across + lift, r_skin - clear * across + lift
    f_low = f_skin + share * (fgrid[-2, cols] - f_skin) + clear * across
    r_low = r_skin + share * (rgrid[-2, cols] - r_skin) - clear * across
    out_f, out_r = f_top + JAW_T * across, r_top - JAW_T * across
    up = np.array([0.0, BRIDGE_T, 0.0])
    verts, rings, steps = [], [], []
    for j in range(len(cols) - 1 if len(cols) > 1 else 0):
        for q in range(split[j]):
            t = q / split[j]
            ft, rt, fl, rl = (a[j] + t * (a[j + 1] - a[j]) for a in (f_top, r_top, f_low, r_low))
            of, orr = catmull(out_f, j, t), catmull(out_r, j, t)
            rings.append(len(verts))
            steps.append((j, q))
            verts.extend([fl + (of - ft), of, of + up, orr + up, orr, rl + (orr - rt), rl, rt,
                          ft, fl])
    rings.append(len(verts))  # the last column
    steps.append((len(cols) - 1, 0))
    verts.extend([f_low[-1] + (out_f[-1] - f_top[-1]), out_f[-1], out_f[-1] + up, out_r[-1] + up,
                  out_r[-1], r_low[-1] + (out_r[-1] - r_top[-1]), r_low[-1], r_top[-1], f_top[-1],
                  f_low[-1]])
    # Each end of the sleeve is cut square to the jaws: a sheet-steel clip's ends are cut square to
    # its sheet. The end ring stands on the cloth's column, which is not square to the way the
    # jaws run along the top edge, so each end ring's corners slide in, each along its own line to
    # the next ring, onto the plane square to the sweep through the ring's innermost corner. An
    # inner corner so stays over the cloth's own face, and no end stands past the cloth's side edge.
    ends = {}
    for end, nxt in ((rings[0], rings[1]), (rings[-1], rings[-2])):
        ring, to = np.array(verts[end:end + 10]), np.array(verts[nxt:nxt + 10])
        sweep = (to[1] - ring[1]) + (to[4] - ring[4])
        sweep[1] = 0.0
        reach = ring @ sweep
        share_in = (reach.max() - reach) / ((to - ring) @ sweep)
        if share_in.max() >= 1.0:
            raise ValueError(f"clip over columns {first} to {last}: an end cut square runs past "
                             "the next cut of its jaws")
        ends[end] = ring + share_in[:, None] * (to - ring)
    for end, ring in ends.items():
        verts[end:end + 10] = list(ring)
    polys = []
    for c0, c1 in pairwise(rings):
        for k in range(10):
            k1 = (k + 1) % 10
            if k in (6, 8):  # an inner face: cut on the cloth's diagonal, low right to high left
                lo, hi = (9, 8) if k == 8 else (6, 7)
                polys.append((c0 + lo, c1 + lo, c0 + hi))
                polys.append((c1 + lo, c1 + hi, c0 + hi))
            else:
                polys.append((c0 + k, c0 + k1, c1 + k1, c1 + k))
    for c in (rings[0], rings[-1]):  # the end caps: the U cut into triangles
        col = [c + i for i in range(10)]
        p = np.array([verts[i] for i in col])
        axis = p[1] - p[4]  # across the clip: horizontal, from the rear plate to the front
        axis /= np.linalg.norm(axis)
        pts2 = [(float(np.dot(q - p[0], axis)), float(q[1])) for q in p]
        polys.extend(tuple(col[i] for i in tri) for tri in ear_clip(pts2))
    return verts, polys, rings, steps


def clip_shell(panel: Panel, first, last, sight: Sight):
    """The clip's sleeve (see `clip_cut`), cut finer where a smooth edge of its outer faces is
    blockier than the eye sees at `sight.gap`, by the `detail` check's own measure: the faces stand
    out from the cloth's, so a bend's outer circle is wider than the cloth's. Each round halves the
    steps either side of a blocky joint, up to `CLIP_ROUNDS` rounds."""
    split = [1] * (last - first)
    clear = cloth_core.PIPING_CLEAR_OF_EYE * sight.gap
    for _ in range(CLIP_ROUNDS + 1):
        verts, polys, rings, steps = clip_cut(panel, first, last, split, clear)
        tris = np.array([[verts[i] for i in (p[0], p[k], p[k + 1])] for p in polys
                         for k in range(1, len(p) - 1)])
        es = edges.interior_edges(tris, cloth_core.EDGE_WELD)
        over = (es.turn_deg < sight.crease_deg) & (edges.sagittas(tris, es) > sight.gap)
        if not over.any():
            return verts, polys
        outer = np.array([verts[r + 1] for r in rings])
        for e in np.flatnonzero(over):
            mid = (es.points[es.v[e, 0]] + es.points[es.v[e, 1]]) / 2
            at = int(np.argmin(np.hypot(outer[:, 0] - mid[0], outer[:, 2] - mid[2])))
            for j in (steps[at][0] - 1, steps[at][0]):
                if 0 <= j < len(split):
                    split[j] = min(split[j] * 2, 2 ** CLIP_ROUNDS)
    raise ValueError(f"clip over columns {first} to {last}: still blocky after {CLIP_ROUNDS} "
                     "rounds of finer steps")


# --- the pieces ------------------------------------------------------------------------------------


def part_props(row, shape, on, group, **more):
    return {"listed": row, "group": group, "shape": shape, "on": on, **more}


def build_room(mats):
    root = build.piece("Room")
    half = ROOM_W / 2
    verts, polys = box_mesh(-half, half, -FLOOR_T, 0.0, -WALL_T, ROOM_D)
    solid("floor", verts, polys, mats["RoomFloor"], root, part_props("r01", "box", None, "floor"))
    verts, polys = box_mesh(-half, half, 0.0, WALL_H, -WALL_T, 0.0)
    solid("wall", verts, polys, mats["RoomWall"], root, part_props("r02", "box", "floor", "wall"))
    return root


def box_mesh(x0, x1, y0, y1, z0, z1):
    verts = [(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]
    polys = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return verts, polys


def heights(y_rod, clear):
    """The heights the stack hangs at, all from the rod's axis `y_rod`: the ring's axis, the ring's
    underside, the clip's bridge top and the cloth's top edge, which stands `clear` under the bridge."""
    cos = math.cos(math.pi / N)
    ring_ri = RING_ID / 2
    ring_ro = ring_ri + RING_T
    y_ring = y_rod + (ROD_R - ring_ri) * cos  # the bore's top flat on the rod's top flat
    y_under = y_ring - ring_ro * cos
    y_bridge = y_under - HOOK_DROP
    return {"ring": y_ring, "under": y_under, "bridge": y_bridge,
            "cloth": y_bridge - BRIDGE_T - clear, "ri": ring_ri, "ro": ring_ro}


def build_curtain(mats, sight):
    root = build.piece("Curtain")
    cos = math.cos(math.pi / N)
    # the cloth hangs from the floor up: its hem 1 cm up, its top at HEM_CLEAR + DROP, the clip's
    # bridge just over it, the ring on the hook, the rod on the ring
    y_cloth = HEM_CLEAR + DROP
    # solve the stack's top downward: y_rod such that heights(y_rod)["cloth"] == y_cloth
    clear = cloth_core.PIPING_CLEAR_OF_EYE * sight.gap
    y_rod = y_cloth - heights(0.0, clear)["cloth"]
    h = heights(y_rod, clear)
    half = ROD_LENGTH / 2

    # the rod and its end pieces
    verts, polys = lathe_x([(-half, 0.0), (-half, ROD_R), (half, ROD_R), (half, 0.0)], y_rod,
                           ROD_Z)
    solid("rod", verts, polys, mats["PaintedMetal"], root,
          part_props("c02", "lathe", None, "hardware",
                     rests_on=("bracket_l", "bracket_m", "bracket_r")))
    for name, sign in (("finial_l", -1.0), ("finial_r", 1.0)):
        x0 = sign * half
        prof = [(x0, 0.0), (x0, ROD_R), (x0 + sign * NECK_L, ROD_R),
                (x0 + sign * NECK_L, HEAD_R), (x0 + sign * (NECK_L + HEAD_L), HEAD_R),
                (x0 + sign * (NECK_L + HEAD_L + TIP_L), TIP_R),
                (x0 + sign * (NECK_L + HEAD_L + TIP_L), 0.0)]
        verts, polys = lathe_x(prof, y_rod, ROD_Z)
        solid(name, verts, polys, mats["PaintedMetal"], root,
              part_props("c03", "lathe", "rod", "hardware"))

    # the brackets: a wall plate, an arm and a cradle with two lips, one profile across x
    yf = -ROD_R * cos  # the cradle's floor, under the rod's lowest flat (rod axis at 0)
    z_n1, z_f1 = ROD_Z - ROD_R - LIP_CLEAR, ROD_Z + ROD_R + LIP_CLEAR
    z_n, z_f = z_n1 - LIP_T, BRACKET_PROJ  # so the front lip is about 1 mm thicker than LIP_T
    half_plate = BRACKET_PLATE / 2
    prof = [(0.0, -half_plate), (PLATE_T, -half_plate), (PLATE_T, yf - ARM_T),
            (z_f, yf - ARM_T), (z_f, LIP_H), (z_f1, LIP_H), (z_f1, yf), (z_n1, yf),
            (z_n1, LIP_H), (z_n, LIP_H), (z_n, yf), (PLATE_T, yf), (PLATE_T, half_plate),
            (0.0, half_plate)]
    for name, x in (("bracket_l", -BRACKET_X), ("bracket_m", 0.0), ("bracket_r", BRACKET_X)):
        build.extrude_profile(
            name, [(z, y + y_rod, 0.0) for z, y in prof], "ZY", x - BRACKET_ARM / 2,
            x + BRACKET_ARM / 2, mats["PaintedMetal"], root, bevel=0.0,
            props=part_props("c01", "extrude", None, "hardware"))
        for end, y in (("top", y_rod + half_plate - SCREW_IN),
                       ("low", y_rod - half_plate + SCREW_IN)):
            verts, polys = screw_head(x, y, PLATE_T)
            solid(f"screw{name[7:]}_{end}", verts, polys, mats["PaintedMetal"], root,
                  part_props("c08", "lathe", name, "hardware"))

    # the panels, their clips and rings
    panels = {"heavy": Panel(HEAVY, RIGHT_EDGE, 1, sight, ROD_Z),
              "sheer": Panel(SHEER, LEFT_EDGE, -1, sight, ROD_Z)}
    rows = {"heavy": ("c06", "h", "MustardVelvet"), "sheer": ("c07", "s", "Sheer")}
    slants = {}
    for kind, panel in panels.items():
        row, tag, mat = rows[kind]
        clips = []
        for k, (first, last, crest) in enumerate(panel.windows()):
            n = f"{k + 1:02d}"
            x_ring = float(crest[0])
            ring_name, clip_name = f"ring_{tag}{n}", f"clip_{tag}{n}"
            verts, polys = annulus_x(x_ring - RING_W / 2, x_ring + RING_W / 2, h["ring"], ROD_Z,
                                     h["ri"], h["ro"])
            solid(ring_name, verts, polys, mats["PaintedMetal"], root,
                  part_props("c04", "lathe", "rod", kind))
            sv, sp = clip_shell(panel, first, last, sight)
            half_hook = HOOK_W / 2
            # the eye goes round the ring's foot and lies on the flat at the bottom of its bore
            y_hole = h["under"] - EYE_CLEAR
            eye = eye_loop(x_ring, ROD_Z, h["ring"] - h["ri"] * cos, y_hole,
                           RING_W / 2 - EYE_CLEAR, RING_W / 2 + EYE_CLEAR, HOOK_W)
            top = [(x_ring + sx * half_hook, y_hole - HOOK_W, ROD_Z + sz * half_hook)
                   for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            bottom = [(crest[0] + sx * half_hook, h["bridge"], crest[2] + sz * half_hook)
                      for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            verts, polys = list(sv), list(sp)
            for more_v, more_p in (eye, prism(top, bottom)):
                base = len(verts)
                verts += more_v
                polys += [tuple(i + base for i in poly) for poly in more_p]
            solid(clip_name, verts, polys, mats["PaintedMetal"], root,
                  part_props("c05", "box", ring_name, kind))
            clips.append(clip_name)
            slants[clip_name] = (float(crest[0] - x_ring), float(crest[2] - ROD_Z))
        upholstery.hung_cloth(
            f"cloth_{kind}", root, mats[mat], pose=panel.pose, listed=row, group=kind,
            rests_on=clips, sight=sight, units_per_metre=U, **panel.sizes)
    return root, y_rod, slants


def rows():
    room = [
        Listed("r01", "Floor, a plain slab", "A modelling choice: see the bar's README. "
               "min_thickness is the slab.", FLOOR_T, None),
        Listed("r02", "Wall, a plain slab standing on the floor", f"{CODE_URL}: the room is the "
               "least the code allows, as bar 07. The wall's height and thickness are modelling "
               "choices. min_thickness is the slab.", WALL_T, None),
    ]
    curtain = [
        Listed("c01", "Brackets, a plate on the wall, an arm and a cradle for the rod",
               f"{BRACKET_URL}: 4 1/4 in wide, 1 in high, 5 3/4 in long, read as the plate's "
               "height, the arm's width and the projection; the shape is a modelling choice. They "
               "are fixed to the wall, so they are the piece's anchors. min_thickness is the arm.",
               ARM_T, None),
        Listed("c02", "Rod, resting in the three brackets' cradles",
               f"{HUGAD_URL}: 47 to 83 in long with 3 brackets from 55 in; here 0.04 m across, read "
               "from the picture (the page's rod is 1 1/8 in), and solid (the real one is a tube). It lies on each cradle's floor between two lips "
               "that clear it. min_thickness is its diameter.", 2 * ROD_R, None),
        Listed("c03", "End pieces, one fixed to each end of the rod",
               "A modelling choice (the page sells finials separately). The neck is the rod's own "
               "section and its face lies on the rod's end face; it is fixed there, so the row is "
               "bonded. The head is wider than the rings' bore, its far end "
               "chamfered. min_thickness is the neck's length.", NECK_L, None, held="bonded"),
        Listed("c04", "Rings, each hanging on the rod",
               f"{RING_URL}: a ring larger than the rod; its sizes are modelling choices, and the page's own ring "
               "size was not used. The flat at the top of the bore lies on the flat at the top of the "
               "rod; the ring hangs there. min_thickness is the ring's wall.", RING_T, None),
        Listed("c05", "Clips, each hanging from a ring by a hook and pinching the cloth's top edge",
               "A modelling choice: a steel sheet 0.8 mm thick. The hook is a 1.5 mm wire whose eye "
               "goes round the ring's foot and lies on the flat at the bottom of its bore, and it "
               "is bonded to the ring; the jaws stand off the "
               "cloth's two faces, and the bridge off its top edge, by a quarter of the eye's gap. "
               "min_thickness is the sheet.",
               JAW_T, None, held="bonded"),
        Listed("c06", "Heavy panel, hung from 7 clips",
               f"{MAJGULL_URL}: one panel is 98 in long, 100 % polyester. Its width is its "
               f"gathered width ({GATHER} m, read from the pictures) times a fullness of "
               f"{FULL_HEAVY}, between the 1.5 and 2 of {TERESIA_URL} (\"Good to know\"). Hung in "
               "6 folds by `hung_cloth`; the folds and the 1 cm hem clearance are choices (the "
               "clearance from " + HEM_URL + "). It is held by the pinch of its 7 clips, not by "
               "resting, so the row is bonded. min_thickness is the cloth.", HEAVY["thick"], None,
               held="bonded"),
        Listed("c07", "Sheer panel, hung from 8 clips",
               f"{TERESIA_URL}: one panel is 98 in long, 100 % polyester. Its width is its "
               f"gathered width ({GATHER} m, read from the pictures) times the page's 2 (\"an "
               "extra full look\"). Hung in 7 folds by `hung_cloth`; the folds and thickness are "
               "choices. It is held by the pinch of its 8 clips, not by resting, so the row is "
               "bonded. min_thickness is the cloth.", SHEER["thick"], None, held="bonded"),
        Listed("c08", "Screws, two heads on each bracket's plate",
               "A bracket of this kind takes two screws, one over the other. The head's shape and "
               "size are modelling choices; its shank, inside the plate and the wall, is not "
               "built. The head is fixed to the plate, so the row is bonded. min_thickness is the "
               "head's height.", SCREW_H, None, held="bonded"),
    ]
    return room, curtain


def main():
    out, scene, style_path, materials_path = (Path(a) for a in runner.script_args())
    style = load_style(style_path)
    if style.units_per_metre != U:
        raise ValueError(f"this build lays out metres at {U} unit each: the style must say so")
    table = load_materials(materials_path)
    build.reset()
    mats = build.materials(table)
    build.selftest_axes()
    view = View(NEAREST, NEAREST_WHY, farthest_m=FARTHEST, farthest_why=FARTHEST_WHY)
    sight = Sight(view_floor(view, style.units_per_metre), style.crease_deg)

    builder = build.PackBuilder(PACK, U, out, SPACING * U, crease_deg=style.crease_deg,
                                materials=table)
    room = build_room(mats)
    curtain, y_rod, slants = build_curtain(mats, sight)
    room_rows, curtain_rows = rows()
    recipe = "bars/10-curtain/curtain_build.py"
    builder.register(
        room, origin="the floor's top face (y 0) at the wall's front face (z 0), at the middle of "
        "the wall", recipe=Recipe("assembly", recipe), listed=room_rows, done=DONE_ROOM,
        size_class="piece", kind="floor", snap="free", hosts=["floor"],
        view=View(NEAREST, NEAREST_WHY, hidden=("bottom",), hidden_why="the slab lies on the "
                  "ground, so its underside is never seen", farthest_m=FARTHEST,
                  farthest_why=FARTHEST_WHY))
    builder.mount(room, "rod_wall", kind="rest", point=(0.0, y_rod, 0.0), axis=(0.0, 0.0, 1.0),
                  takes="bracket_m", part="wall")
    builder.register(
        curtain, origin="the floor's level (y 0) at the wall's front face (z 0), at the middle of "
        "the rod; the room toward +z", recipe=Recipe("assembly", recipe), listed=curtain_rows,
        done=DONE_CURTAIN, size_class="piece", kind="decor", snap="free",
        hosts=["bracket_l", "bracket_m", "bracket_r"], view=view)
    names = ["Room", "Curtain"]
    pack = builder.finish(names)
    export_pieces(pack, scene, pieces=names)

    layout = Layout(
        name=LAYOUT, frame="gltf",
        placements={
            "room": LayoutPlacement("room", PACK, "Room", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
            "curtain": LayoutPlacement("curtain", PACK, "Curtain", (0.0, 0.0, 0.0),
                                       (0.0, 0.0, 0.0, 1.0), on=Ref(PACK, "room", "rod_wall")),
        },
        stands={})
    (scene / "layouts").mkdir(parents=True, exist_ok=True)
    write_layout(layout, scene / "layouts" / f"{LAYOUT}.json")
    worst = max(slants.items(), key=lambda kv: math.hypot(*kv[1]))
    print(f"CLIPS {len(slants)}: hook slant (x, z) largest {worst[1][0]:.4f}, {worst[1][1]:.4f} "
          f"at {worst[0]}; rod axis at y {y_rod:.4f} m", flush=True)
    runner.done()


main()
