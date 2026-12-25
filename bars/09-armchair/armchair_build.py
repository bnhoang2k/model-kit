"""Build bar 09, the armchair bar, in Blender. Run it through `model_kit.blender.runner.run_blender`
(bars/09-armchair/build.py does):

    blender --background --python armchair_build.py -- <out folder> <scene folder> <style.json> \
        <materials.json>

Two pieces in one pack, `armchair`:

- `Armchair`: an upholstered wing-back lounge chair in mustard velvet, its piping cords a shade
  darker, on oak legs (the materials are in `materials.json`). Four round, tapered, splayed
  wooden legs (`leg_fl`, `leg_fr`, `leg_bl`, `leg_br`) carry a boxed seat rail (`rail`). Two
  rolled arms (`arm_l`, and `arm_r`, its mirror) are fixed to the rail's sides and run the whole
  side, from the back's rear face to a flat padded front with a cord round it; each narrows from
  its roll toward its foot and bears on the rail by a flat cleat. A
  padded lower back (`back_low`) stands upright on the rail's rear between the arms; a wing back
  (`back`) stands on the lower back's top, leans back, touches each arm's rear top, and is fixed
  to all three. A loose box cushion (`cushion`), piped on both seams, rests on the rail between the
  arms and stands out past their fronts; a piped knife-edge pillow (`pillow`) stands on the
  cushion and leans on the wing back.
- `Room`: a floor slab and one wall behind the chair (as bar 10's `Room`), what the chair needs
  round it to be judged: a floor to stand on and cast its shade on, and a wall behind it, as in
  the owner's picture.

The layout `room` (written into the scene folder) stands the chair on the room's floor.

Units. The style says 1 unit per metre, so every length below is metres and is a pack unit.
Axes: X right, Y up, Z front (glTF); the sitter faces +z. The origin is on the floor under the
middle of the back's rear face at its foot.

Sizes. The picture the owner picked binds the shape, and so every proportion. The one scale
comes from a measured chair: a Danish wingback armchair with beech legs, second half of the 20th
century, sold on InCollect (the page below), 83 cm wide.

https://www.incollect.com/listings/furniture/seating/wingback-armchair-with-beech-legs-denmark-second-half-of-the-20th-century-840011

Only that width binds. The page also gives a depth of 92 cm, a height of 104 cm, a seat height
of 45.5 cm, a seat depth of 53 cm and an arm height of 60 cm; the picture's chair is broader and
lower over all than that, so those numbers do not bind and the build does not use them. Every length
below is marked CHOICE; the build then scales them all by one factor, so the chair's widest point
spans the page's width. Each is read from the picture against the others, but for three of the
arm's, which the limits of the maker (`core.upholstery.rolled_arm`) set or bound: `arm_roll`,
`arm_overhang` and `arm_thick_foot`. Their comments say how. The arm's flat padded front
(`arm_pad`) is the owner's pick.

The back is two parts, because a wing back's cut is one trapezoid: it cannot stand between the
arms and then widen over them. The lower back fills the space between the arms, `gap` clear of
each, with its foot flat on the rail. The wing back stands on it, its foot's rear half sunk into
the lower back's top, and each wing comes down until it just touches the arm's rear top.

Maker limits, where the picture has a shape the makers do not cut: the arm's front is a flat
pad that narrows straight to its foot, where the picture's front flares out into a scroll; the roll can be no slimmer than the maker takes at this arm's width (`arm_roll`); and
the wing back's edges are one trapezoid bent into wings, where the picture's are sculpted.

The second arm is the first's exact mirror (x negated, faces reversed, from the first's own
triangles), but a part of shape `box` takes no `form`, so `mirror-exact` does not pair them.
"""

import math
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import bmesh
import bpy
import numpy as np

from model_kit.blender import build, runner, soft
from model_kit.blender import cloth as bcloth
from model_kit.blender import upholstery as bup
from model_kit.blender.export import export_pieces
from model_kit.core import cloth, geom, upholstery
from model_kit.core.manifest import Layout, LayoutPlacement, Listed, Recipe, View
from model_kit.core.manifest.pack import load_materials
from model_kit.core.sight import Sight, view_floor
from model_kit.core.tolerances import WELD_OF_PIECE_SIZE
from model_kit.core.units import load_style
from model_kit.core.writer import write_layout

PACK, LAYOUT = "armchair", "room"
U = 1.0  # units per metre; main() checks it against the style
SPACING = 3.0  # metres between pieces in the pack: the floor is 2.4 m wide

# --- the measured chair (metres; the InCollect page in the docstring) ---------------------------
WIDTH = 0.83  # the chair's widest point; the one size that binds
# A part fitted to its neighbours is in place when its gap is within the weld of a piece this size:
# the kit's own length for two points that are one (`core.tolerances`).
FIT = WELD_OF_PIECE_SIZE * WIDTH

# --- lengths read from the picture, before the one scale (metres) --------------------------------
# Each CHOICE below says how it was read. "The band" is the cushion's band, the picture's unit.
LENGTHS = {
    "leg_h": 0.20,  # CHOICE: the near front leg shows about twice the rail's band
    "leg_r_top": 0.022,  # CHOICE: the leg is about 45 mm across under the rail, 1/5 of its length
    "leg_r_foot": 0.012,  # CHOICE: the leg tapers to about half its width at the foot
    "leg_inset": 0.06,  # CHOICE: each leg's top stands this far in from the rail's side and end
    "splay_out": 0.06,  # CHOICE: each foot stands this far out past its top, about 17 degrees
    "front_forward": 0.02,  # CHOICE: the front legs lean forward a little, about 6 degrees
    "back_rake": 0.08,  # CHOICE: the back legs rake backward, about 22 degrees
    "rail_h": 0.102,  # CHOICE: the rail's band shows about as tall as the cushion's band
    "rail_corner": 0.06,  # CHOICE: the rail's front corners are rounded about as the cushion's
    "rail_pinch": 0.006,  # CHOICE: the band bulges a little, as a stuffed band does
    "rail_setback": 0.03,  # CHOICE: the rail's front stands a little behind the cushion's
    "cush_band": 0.108,  # CHOICE: the band, seam to seam
    "cush_crown": 0.045,  # CHOICE: a full crown, about 0.4 of the band
    "cush_crown_bottom": 0.012,  # CHOICE: the underside domes a little at its edge
    "cush_corner": 0.07,  # CHOICE: rounded front corners
    "cush_pinch": 0.01,  # CHOICE: the band bulges past its seams
    "cush_d": 0.55,  # CHOICE: the seat's depth, from the back to the cushion's front seam; the
    # cushion's own cut is shorter by what its rear band bulges and the lower back is set in
    "cush_proud": 0.10,  # CHOICE: the cushion's front stands this far past the arms' fronts
    "seat_w": 0.54,  # CHOICE: the rail's width between the arms' feet: the cushion's front
    # shows about five times as wide as an arm's roll
    "gap": 0.004,  # CHOICE: a hair between the cushion and the arms and the back, as a loose
    # cushion; and between the back's sides and the arms
    "arm_thick": 0.10,  # CHOICE: a slim arm, a little under the cushion's band across
    "arm_roll": 0.056,  # CHOICE: the slimmest roll the maker takes at this width: a thinner
    # one leaves the inside crease turning under the crease angle
    "arm_overhang": 0.021,  # CHOICE: the roll hardly passes the outside panel; the maker
    # takes 0.020 at the least with this taper (a smaller notch turns under the crease angle)
    "arm_thick_foot": 0.035,  # CHOICE: the outside panel leans in to a thin foot, as in the
    # picture; the cord needs a foot of about 0.027 at this overhang
    "arm_pad": 0.010,  # CHOICE: the arm's front is flat and padded, and stands about two cords
    # out from the arm's own cut front
    "arm_rise": 0.15,  # CHOICE: the arm's crown at the front stands about 1.4 bands over the
    # cushion's top at its front
    "arm_back_drop": 0.14,  # CHOICE: the roll is this much lower at its back end than at its front
    "piping": 0.0025,  # CHOICE: a thin cord, about 5 mm across
    "back_thick": 0.06,  # CHOICE: a slim edge
    "back_crown": 0.03,  # CHOICE: the padded front stands about 3 cm proud of its seam
    "back_height": 0.855,  # CHOICE: the back's highest point; its visible height over the
    # cushion is about half its width at the top
    "back_foot": 0.60,  # CHOICE: the wing back's foot, across the arms' crowns: its wings come
    # down onto the arms' rear tops
    "back_top": 0.80,  # CHOICE: the cut's top width; bent into wings it spans about the width
    "back_corner": 0.08,  # CHOICE: round top corners, small enough that the sides stay widest
    # near the top
    "back_foot_corner": 0.04,  # CHOICE: small foot corners
    "wing": 0.05,  # CHOICE: the wings come forward a little, about half an arm's width
    "wing_radius": 0.20,  # CHOICE: one gentle sweep
    "pillow_w": 0.52,  # CHOICE: most of the seat's width
    "pillow_h": 0.22,  # CHOICE: under half its width: its top ends under the middle of the back
    "pillow_t": 0.18,  # CHOICE: a plump pillow
    "pillow_waist": 0.015,  # CHOICE: its sides bow in a little
    "pillow_corner": 0.05,  # CHOICE: soft corners
}
CLEAT = 0.0005  # CHOICE, metres as built: each arm stands this far off the rail on a flat cleat, as
# a bolted arm bears on its rail's side and not with its whole tall panel; over the contact length,
# so the cleat alone bears, and too thin a gap to notice
CLEAT_H = 0.25  # CHOICE: the cleat's height as a share of the rail's: it lies at the widest line of
# the rail's bulge
ARM_LEAN = 0.0  # CHOICE: the inside panel stands upright; the outside panel leans in by the taper
BACK_LEAN = 14.0  # CHOICE: the back leans a little, and its top edge stands nearly straight; as
# built, its top stands 10.2 cm behind the arms' rear ends
WING_DEG = 20.0  # CHOICE: each wing turns forward gently, under a quarter of a right angle
CUSH_FLAT = 0.8  # CHOICE: the middle of the cushion's underside is pressed flat on the rail
CUSH_PLUMP = 3.0  # CHOICE: the crown keeps its height toward the seam, a full cushion
PILLOW_PLUMP = 3.0  # CHOICE: a plump pillow, full toward its seam
PILLOW_TILT = 14.0  # CHOICE: the pillow stands nearly upright, leaning a little more than the back

# --- the room -------------------------------------------------------------------------------------
FLOOR_T = 0.05  # CHOICE: it only needs a top to stand on
FLOOR_HALF = 1.2  # CHOICE: the slab reaches about 0.8 m past the chair to each side and in front
WALL_T = 0.114  # CHOICE: a wood-stud wall with plasterboard on both sides (as bars 07 and 10)
WALL_H = 8 * 12 * 0.0254  # CHOICE: an 8 ft ceiling; no source was opened for a ceiling height
WALL_GAP = 36 * 0.0254  # CHOICE: a person walks round the chair, so the wall stands a passage's
# width behind it: 36 in, the least hallway width of the International Residential Code (R311.6),
# recalled and not looked up for this bar

# --- the materials (materials.json) --------------------------------------------------------------
VELVET, CORD, OAK, WALL, FLOOR = "MustardVelvet", "MustardCord", "Oak", "RoomWall", "RoomFloor"

# --- how the chair is seen ------------------------------------------------------------------------
NEAREST = 0.5
NEAREST_WHY = (
    "A person who sits down in the chair rests a hand on the arm's roll: the eye is then about "
    "half a metre from the roll and the cushion's front, an arm's length. This is an estimate "
    "from that use, not a measured study.")
ROOM_NEAREST_WHY = (
    "A person who walks round the chair passes between it and the wall, a passage 0.91 m wide, so "
    "the eye comes to about half a metre from the wall. Someone standing at the chair looks down "
    "at the floor beside it from farther, about 1.6 m, so the wall sets the distance. This is an "
    "estimate from that use, not a measured study.")
FARTHEST = 4.05
FARTHEST_WHY = (
    "A person walks up to the chair across a room like bar 07's, whose floor diagonal seen from "
    "a standing eye (1.6 m up) in one corner is 4.05 m. This is an estimate from that use, to "
    "be confirmed.")
HIDDEN_WHY = "the chair stands on the floor, so its underside faces the floor and is never seen"

SRC = ("A modelling choice read from the picture the owner picked; see "
       "bars/09-armchair/armchair_build.py.")


def scaled(k: float) -> SimpleNamespace:
    """Every picture length times `k`."""
    return SimpleNamespace(**{name: value * k for name, value in LENGTHS.items()})


def arm_sizes(z: SimpleNamespace, length: float, height_front: float, sight: Sight) -> dict:
    """The rolled arm's sizes (`core.upholstery.rolled_arm`) for an arm `length` long whose
    crown stands `height_front` over its foot at the front."""
    return {"length": length, "height_back": height_front - z.arm_back_drop,
            "height_front": height_front, "thick": z.arm_thick, "front_pad": z.arm_pad,
            "roll": z.arm_roll, "overhang": z.arm_overhang, "lean_deg": ARM_LEAN,
            "thick_foot": z.arm_thick_foot,
            "sight": sight, "piping": z.piping, "cord_ends": "round"}


def back_sizes(z: SimpleNamespace, height: float, width_foot: float, sight: Sight) -> dict:
    """The wing back's sizes (`core.upholstery.wing_back`)."""
    return {"width_top": z.back_top, "width_foot": width_foot, "height": height,
            "thick": z.back_thick, "wing": z.wing, "wing_radius": z.wing_radius,
            "wing_deg": WING_DEG, "corner": z.back_corner, "foot_corner": z.back_foot_corner,
            "lean_deg": BACK_LEAN, "crown": z.back_crown, "piping": z.piping,
            "cord_ends": "round", "sight": sight}


def _verts(sewn) -> np.ndarray:
    return sewn.whole().verts


def _tris(mesh, at=(0.0, 0.0, 0.0)) -> np.ndarray:
    v = mesh.verts + np.asarray(at)
    return v[[(f[0], f[k], f[k + 1]) for f in mesh.faces for k in range(1, len(f) - 1)]]


def _signed(points: np.ndarray, tris: np.ndarray) -> float:
    """The least signed distance from `points` to the closed surface `tris` (negative inside)."""
    if len(points) == 0:
        return math.inf
    d = geom.closest_points(tris, points).dist
    return float(np.where(geom.inside(tris, points), -d, d).min())


def _gap(a_mesh, a_at, b_mesh, b_at, box, spacing: float) -> float:
    """The least gap between two meshes inside `box` (lo, hi), read both ways on surface samples
    `spacing` apart (negative where they cross)."""
    lo, hi = box
    at, bt = _tris(a_mesh, a_at), _tris(b_mesh, b_at)
    pick = lambda t: t[((t.max(1) > lo) & (t.min(1) < hi)).all(1)]
    sa, sb = geom.surface_samples(pick(at), spacing), geom.surface_samples(pick(bt), spacing)
    return min(_signed(sa, bt), _signed(sb, at))


def unsettled(part: str, left: float) -> ValueError:
    """The error for a fit that ran out of steps, naming the part and the gap still to close."""
    return ValueError(f"{part}: the fit did not converge: {left * 1000:.4f} mm are left, over the "
                      f"{FIT * 1000:.4f} mm it must come within")


@dataclass(frozen=True)
class Plan:
    """Every place and size of the chair, in metres (x right, y up, z front)."""

    width: float  # the chair's widest span
    rail_top: float
    rail_w: float
    rail_front: float
    rail_rear: float
    arm_x: float  # the inside panel's distance from the middle
    arm_h: float  # the crown at the front, over the arm's foot
    arm_len: float
    arm_at: np.ndarray  # the left arm's place
    panel_w: float  # the lower back
    panel_len: float
    panel_pose: np.ndarray
    back_h: float  # the wing back's cut
    back_at: np.ndarray
    seat_rear: float  # `gap` in front of the lower back's crown, were it not set in
    cush_w: float
    cush_d: float  # the cushion's cut, rear seam to front seam
    cush_h: float  # its whole height, crowns included
    cush_z: float  # its middle
    # the parts the pillow is fitted to, in their places
    back: cloth.ClothMesh
    panel: cloth.ClothMesh
    cushion: cloth.ClothMesh


def plan(z: SimpleNamespace, sight: Sight, spacings=(0.004, 0.002)) -> Plan:
    """Every place and size, in numbers, before any part is made. The back is fitted to the arms
    on surface samples `spacings` apart, coarse to fine (None: not fitted, the first guess kept).
    A fit that does not settle within `FIT` raises."""
    rail_top = z.leg_h + z.rail_h
    lean = math.tan(math.radians(ARM_LEAN))
    b_sin = math.sin(math.radians(BACK_LEAN))
    rail_w = z.seat_w - 2.0 * z.rail_pinch  # the rail's bulge spans the seat's width
    # the arms: the inside panel's foot where the arm's cleat just touches the rail's band
    probe = cloth.box_cushion(rail_w, 0.5, z.rail_h, corner=z.rail_corner, crown=0.0,
                              crown_bottom=0.0, pinch=z.rail_pinch, sight=sight).body.verts
    side = probe[np.abs(probe[:, 2]) < 0.25 - z.rail_corner]
    arm_x = float((np.abs(side[:, 0]) - (side[:, 1] + z.rail_h / 2.0) * lean).max()) + CLEAT
    cush_h = z.cush_band + z.cush_crown + z.cush_crown_bottom
    arm_h = rail_top + cush_h + z.arm_rise - z.leg_h  # the crown at the front, over the arm's foot

    # The lower back: a padded panel standing upright on the rail's rear between the arms, its
    # foot flat on the rail's top (so its band has no bulge) and set in from the rail's rear so that
    # it lies wholly on it (`inset`, below). The wing back leans and stands on the panel's top; its
    # foot is square to its lean and its middle stands at the panel's top, so its rear half sinks
    # into the panel. The panel's length is what sets the
    # wing back's foot: it is the length at which the wing back just touches the arms.
    sink = z.back_thick * b_sin / 2.0
    up = np.array([0.0, 1.0, 0.0])
    foot0 = np.array([0.0, rail_top, 0.0])  # the wing back's rear face, over the rail's rear
    seat_rear = z.back_thick + z.back_crown + z.gap  # the seat's rear, were the panel not set in
    arm_front = seat_rear + z.cush_d - z.cush_proud
    panel_len = z.leg_h + arm_h - z.arm_back_drop - rail_top
    box = (np.array([-arm_x - z.arm_thick - 0.05, rail_top - 0.02, -0.3]),
           np.array([-arm_x + 0.05, z.leg_h + arm_h + 0.05, 0.3]))

    def wing_back_to(rise: float):
        """The wing back whose highest point stands `rise` over its foot, and its cut's height."""
        h = rise
        for _ in range(8):
            sewn = upholstery.wing_back(**back_sizes(z, h, z.back_foot, sight)).whole()
            top = float(sewn.verts[:, 1].max())
            if abs(top - rise) <= FIT:
                return sewn, h
            h *= rise / top
        raise unsettled("back's height", rise - top)

    def fitted(panel_len: float, spacing: float | None) -> tuple:
        """The wing back on a panel `panel_len` long, its top at back_height; the arm that the
        back's place sets; and the gap between the back and the arm."""
        back_at = foot0 + (panel_len - sink) * up
        arm_back = float(back_at[2])  # the arm's back end flush with the wing back's rear foot
        back, h = wing_back_to(z.back_height - float(back_at[1]))
        arm = upholstery.rolled_arm(**arm_sizes(z, arm_front - arm_back, arm_h, sight)).whole()
        arm_at = np.array([-arm_x, z.leg_h, arm_back])
        g = 0.0 if spacing is None else _gap(back, back_at, arm, arm_at, box, spacing)
        print(f"BACK on a panel {panel_len:.4f} long, cut height {h:.4f}: gap to the arm "
              f"{g * 1000:.4f} mm", flush=True)
        return back_at, h, back, arm, arm_at, g

    # the gap grows by about the move up: step the panel's length by it
    for spacing in spacings:
        for _ in range(12):
            back_at, back_h, back, arm, arm_at, g = fitted(panel_len, spacing)
            if abs(g) <= FIT:
                break
            panel_len -= g
        else:
            raise unsettled("back, to the arms", g)
    arm_back = float(arm_at[2])

    # the panel as wide as it goes between the arms, `gap` clear of each (the roll bulges in a
    # little past the inside panel near the panel's top). The rail's rear corners are round in plan
    # and the panel's foot is straight, so the panel stands `inset` in from the rail's rear: where
    # the rail's top edge, on its corner, passes the end of the foot's straight run.
    cush_front = seat_rear + z.cush_d
    rail_front = cush_front - z.rail_setback
    rail = cloth.box_cushion(rail_w, rail_front - arm_back, z.rail_h, corner=z.rail_corner,
                             crown=0.0, crown_bottom=0.0, pinch=z.rail_pinch, sight=sight).body.verts
    edge = rail[np.isclose(rail[:, 1], z.rail_h) & (rail[:, 0] > 0.0)]  # the top's right half
    edge = edge - [0.0, 0.0, rail[np.isclose(rail[:, 1], z.rail_h), 2].min()]  # z from its rear
    edge = edge[edge[:, 2] <= z.rail_corner * (1.0 + 1e-9)]
    edge = edge[np.lexsort((edge[:, 2], edge[:, 0]))]
    panel_w = 2.0 * arm_x
    for _ in range(12):
        inset = float(np.interp(panel_w / 2.0 - z.back_foot_corner, edge[:, 0], edge[:, 2]))
        panel_pose = cloth.pose((0.0, rail_top + panel_len / 2.0, arm_back + inset), pitch_deg=90.0)
        panel = cloth.box_cushion(panel_w, panel_len, z.back_thick, corner=z.back_foot_corner,
                                  crown=z.back_crown, crown_bottom=0.0, pinch=0.0,
                                  sight=sight).whole().posed(panel_pose)
        off = _gap(panel, (0.0, 0.0, 0.0), arm, arm_at, box, 0.002) - z.gap
        if abs(off) <= FIT:
            break
        panel_w += 2.0 * off
    else:
        raise unsettled("back_low, to the arms", off)
    print(f"PANEL {panel_w:.4f} wide, set in {inset * 1000:.3f} mm from the rail's rear", flush=True)

    # the cushion, its front seam in its place, as wide and as deep as it goes `gap` clear of the
    # arms and of the two backs: its rear band bulges toward them, so the gap is measured
    cush_w, cush_d = z.seat_w, z.cush_d - z.cush_pinch - inset
    reach = z.gap + z.cush_pinch + 0.01
    rear_box = (np.array([-arm_x, rail_top, z.back_thick]),
                np.array([arm_x, rail_top + cush_h, seat_rear + inset + reach]))
    for _ in range(12):
        cush = cloth.box_cushion(cush_w, cush_d, z.cush_band, corner=z.cush_corner,
                                 crown=z.cush_crown, crown_bottom=z.cush_crown_bottom,
                                 pinch=z.cush_pinch, piping=z.piping, flat_bottom=CUSH_FLAT,
                                 plump=CUSH_PLUMP, sight=sight).whole()
        cush_z = cush_front - cush_d / 2.0
        cush_at = np.array([0.0, rail_top, cush_z])
        cv = cush.verts
        side_off = float((arm_x + (cv[:, 1] + rail_top - z.leg_h) * lean
                          - np.abs(cv[:, 0])).min()) - z.gap
        rear_off = min(_gap(cush, cush_at, panel, (0.0, 0.0, 0.0), rear_box, 0.002),
                       _gap(cush, cush_at, back, back_at, rear_box, 0.002)) - z.gap
        print(f"CUSHION {cush_w:.4f} x {cush_d:.4f}: gap to the arms "
              f"{(side_off + z.gap) * 1000:.4f} mm, to the backs "
              f"{(rear_off + z.gap) * 1000:.4f} mm", flush=True)
        if max(abs(side_off), abs(rear_off)) <= FIT:
            break
        cush_w += 2.0 * side_off
        cush_d += rear_off
    else:
        raise unsettled("cushion, to the arms and the backs",
                        max(side_off, rear_off, key=abs))
    width = 2.0 * max(float(np.abs((back.verts + back_at)[:, 0]).max()),
                      float(np.abs((arm.verts + arm_at)[:, 0]).max()))
    return Plan(width=width, rail_top=rail_top, rail_w=rail_w,
                rail_front=rail_front, rail_rear=arm_back, arm_x=arm_x,
                arm_h=arm_h, arm_len=arm_front - arm_back, arm_at=arm_at, panel_w=panel_w,
                panel_len=panel_len, panel_pose=panel_pose, back_h=back_h, back_at=back_at,
                seat_rear=seat_rear, cush_w=cush_w, cush_d=cush_d, cush_h=cush_h, cush_z=cush_z,
                back=back.posed(cloth.pose(tuple(back_at))), panel=panel,
                cushion=cush.posed(cloth.pose(tuple(cush_at))))


def pillow_sizes(z: SimpleNamespace, sight: Sight) -> dict:
    """The pillow's sizes (`core.cloth.knife_pillow`)."""
    return {"width": z.pillow_w, "height": z.pillow_h, "thick": z.pillow_t,
            "waist": z.pillow_waist, "corner": z.pillow_corner, "piping": z.piping,
            "plump": PILLOW_PLUMP, "sight": sight}


def pillow_pose(z: SimpleNamespace, p: Plan, sight: Sight) -> np.ndarray:
    """The pillow stood up and leant back, then moved down onto the cushion and back onto the wing
    back until its least gap to each is within `FIT`. Raises when it does not settle, or when it
    meets the lower back."""
    origin = (0.0, 0.0, 0.0)
    turn = cloth.pose(origin, pitch_deg=-90.0 - PILLOW_TILT)
    pillow = cloth.knife_pillow(**pillow_sizes(z, sight)).whole().posed(turn)
    lean = math.radians(BACK_LEAN)
    down = np.array([0.0, -1.0, 0.0])
    to_back = np.array([0.0, -math.sin(lean), -math.cos(lean)])  # square to the wing back
    # a start clear of both, a little above the cushion and in front of the back
    at = np.array([0.0, p.rail_top + p.cush_h + z.pillow_h / 2.0 + 0.02,
                   p.seat_rear + z.pillow_t / 2.0 + 0.10])

    def gap(host) -> float:
        near = (pillow.verts.min(0) + at - 0.05, pillow.verts.max(0) + at + 0.05)
        return _gap(pillow, at, host, origin, near, 0.002)

    for _ in range(40):
        g_c, g_b = gap(p.cushion), gap(p.back)
        if max(abs(g_c), abs(g_b)) <= FIT:
            break
        at = at + down * g_c
        at = at + to_back * gap(p.back)
    else:
        raise unsettled("pillow, to the cushion and the back", max(g_c, g_b, key=abs))
    g_l = gap(p.panel)
    if g_l < 0.0:
        raise ValueError(f"pillow: it sinks {-g_l * 1000:.4f} mm into back_low")
    print(f"PILLOW gap to cushion {g_c * 1000:.4f} mm, to the wing back {g_b * 1000:.4f} mm, to "
          f"the lower back {g_l * 1000:.4f} mm, at {tuple(round(float(c), 4) for c in at)}",
          flush=True)
    return cloth.pose(tuple(at), pitch_deg=-90.0 - PILLOW_TILT)


def legs(z: SimpleNamespace, rail_front: float, rail_rear: float, rail_w: float):
    """The four legs: (name, top centre (x, z), foot offset (dx, dz))."""
    x = rail_w / 2.0 - z.leg_inset
    zf, zb = rail_front - z.leg_inset, rail_rear + z.leg_inset
    return [("leg_fl", (-x, zf), (-z.splay_out, z.front_forward)),
            ("leg_fr", (x, zf), (z.splay_out, z.front_forward)),
            ("leg_bl", (-x, zb), (-z.splay_out, -z.back_rake)),
            ("leg_br", (x, zb), (z.splay_out, -z.back_rake))]


PLANK_MIDDLE = 0.08  # metres: half the Oak record's plank_m (materials.json), which one leg's girth fits in


def leg_mesh(z: SimpleNamespace, top, off, sight: Sight):
    """A tapered round leg with a flat top at the leg's height and a flat foot on the floor; each
    ring is a level circle, the rings' centres on the leg's slanted axis.

    UV set 0 is in real metres with the grain along the leg, as a turned leg is cut: u runs up the
    slanted axis from the foot, v round each ring by its own arc length, counted both ways from the
    leg's front (+z), so the grain runs straight down the front and leans at most half the taper's
    turn beside the unroll's seam at the back. The front lies on the middle of the oak's plank
    (`PLANK_MIDDLE`), so no groove between planks reaches a leg; each cap keeps its own x and z
    (end grain)."""
    n = cloth.ring_sides(z.leg_r_top, sight)
    bm = bmesh.new()
    rings = []
    for y, r, (cx, cz) in ((0.0, z.leg_r_foot, (top[0] + off[0], top[1] + off[1])),
                           (z.leg_h, z.leg_r_top, top)):
        rings.append([bm.verts.new(build.B(cx + r * math.cos(2 * math.pi * k / n), y,
                                           cz + r * math.sin(2 * math.pi * k / n)))
                      for k in range(n)])
    lo, hi = rings
    axis = math.sqrt(off[0] ** 2 + off[1] ** 2 + z.leg_h ** 2)
    seam = round(3 * n / 4)  # the vertex at angle 3 pi / 2, whose z is least: the leg's back
    layer = bm.loops.layers.uv.new(build.UV_LAYER)
    for k in range(n):
        face = bm.faces.new((lo[k], lo[(k + 1) % n], hi[(k + 1) % n], hi[k]))
        a = (k - seam) % n
        for loop, (step, u, r) in zip(face.loops, ((a, 0.0, z.leg_r_foot),
                                                   (a + 1, 0.0, z.leg_r_foot),
                                                   (a + 1, axis, z.leg_r_top),
                                                   (a, axis, z.leg_r_top)), strict=True):
            loop[layer].uv = (u, PLANK_MIDDLE + 2 * math.pi * r * (step / n - 0.5))
    for ring in (lo[::-1], hi):
        face = bm.faces.new(ring)
        for loop in face.loops:
            p = build.G3(loop.vert.co)
            loop[layer].uv = (p[0], p[2])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


def add_cleat(arm, z: SimpleNamespace, p: Plan, sight: Sight, mat: str) -> None:
    """The flat cleat on the arm's inside panel by which it bears on the rail's side: a thin box of
    the part's own, a hair clear of the panel as the cords are, its face at the rail's widest
    line. `arm` is the left arm (its panel looks to +x)."""
    x0, x1 = -p.arm_x + cloth.PIPING_CLEAR_OF_EYE * sight.gap, -p.arm_x + CLEAT
    y, half = z.leg_h + z.rail_h / 2.0, CLEAT_H * z.rail_h / 2.0
    z0, z1 = float(p.arm_at[2]) + z.rail_corner, float(p.arm_at[2]) + p.arm_len - z.rail_corner
    slot = [m.name for m in arm.data.materials].index(mat)
    bm = bmesh.new()
    bm.from_mesh(arm.data)
    uv = bm.loops.layers.uv.active
    at = [[[bm.verts.new(build.B(px, py, pz)) for pz in (z0, z1)] for py in (y - half, y + half)]
          for px in (x0, x1)]
    (a, b), (c, d) = at[0]
    (e, f), (g, h) = at[1]
    for loop, i, j in (((e, g, h, f), 2, 1), ((a, b, d, c), 2, 1), ((b, f, h, d), 0, 1),
                       ((a, c, g, e), 0, 1), ((c, d, h, g), 0, 2), ((a, e, f, b), 0, 2)):
        face = bm.faces.new(loop)
        face.material_index, face.smooth = slot, True
        for corner in face.loops:
            q = build.G3(corner.vert.co)
            corner[uv].uv = (q[i], q[j])
    bm.to_mesh(arm.data)
    bm.free()


def mirror_x(name: str, src, root, props: dict):
    """`name`, the X-mirror of the built part `src`: its triangles (split by Blender's BEAUTY
    rule first) with x negated and each face reversed, so it stays wound outward. Materials, UVs
    and smooth flags follow each face."""
    soft.beauty_triangulate(src)
    me = src.data.copy()
    bm = bmesh.new()
    bm.from_mesh(me)
    for v in bm.verts:
        v.co.x = -v.co.x
    bmesh.ops.reverse_faces(bm, faces=bm.faces, flip_multires=False)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob.parent = root
    build.tag(ob, root.name, name, **props)
    return ob


def main() -> None:
    out, scene, style_path, materials_path = (Path(a) for a in runner.script_args())
    style = load_style(style_path)
    if style.units_per_metre != U:
        raise ValueError(f"this build turns metres into units at {U}: the style must say so")
    table = load_materials(materials_path)
    build.reset()
    mats = build.materials(table)
    build.selftest_axes()
    view = View(NEAREST, NEAREST_WHY, hidden=("bottom",), hidden_why=HIDDEN_WHY,
                farthest_m=FARTHEST, farthest_why=FARTHEST_WHY)
    sight = Sight(view_floor(view, U), style.crease_deg)
    fabric = {"face": mats[VELVET], "band": mats[VELVET], "piping": mats[CORD]}

    # The one scale: every picture length times k, so the widest point spans the page's width.
    # The widest point scales with k (only the facet counts do not), so one step finds k; the
    # back's place hardly moves its width, so that step skips fitting the back to the arms.
    k = WIDTH / plan(scaled(1.0), sight, (None,)).width
    z = scaled(k)
    p = plan(z, sight)
    print(f"SCALE {k:.5f}: widest {p.width:.5f} (page {WIDTH})", flush=True)
    rail_top = p.rail_top
    rail_d = p.rail_front - p.rail_rear
    rail_z = (p.rail_front + p.rail_rear) / 2.0
    print(f"LAYOUT rail {p.rail_w:.4f} x {rail_d:.4f}, cushion {p.cush_w:.4f} x {p.cush_d:.4f} "
          f"middle at z {p.cush_z:.4f}; arm x {p.arm_x:.4f} back "
          f"{p.arm_at[2]:.4f} length {p.arm_len:.4f} crown {z.leg_h + p.arm_h:.4f}; lower back "
          f"{p.panel_w:.4f} wide, {p.panel_len:.4f} long; wing back's foot at y "
          f"{p.back_at[1]:.4f}, its cut {p.back_h:.4f} high", flush=True)

    root = build.piece("Armchair")
    leg_set = legs(z, p.rail_front, p.rail_rear, p.rail_w)
    for name, top, off in leg_set:
        build.mesh_obj(name, leg_mesh(z, top, off, sight), mats[OAK], root,
                       props={"listed": "l01", "shape": "lathe", "on": None, "group": name,
                              "round": True})
    leg_names = [n for n, _, _ in leg_set]
    bcloth.box_cushion("rail", root, fabric, width=p.rail_w, depth=rail_d, height=z.rail_h,
                       corner=z.rail_corner, crown=0.0, crown_bottom=0.0, pinch=z.rail_pinch,
                       sight=sight, pose=cloth.pose((0.0, z.leg_h, rail_z)), listed="r01",
                       group="rail", rests_on=leg_names)
    arm_l = bup.rolled_arm("arm_l", root, fabric, listed="a01", group="arm_l", on="rail",
                           pose=cloth.pose(tuple(p.arm_at)),
                           **arm_sizes(z, p.arm_len, p.arm_h, sight))
    add_cleat(arm_l, z, p, sight, VELVET)
    mirror_x("arm_r", arm_l, root, {"listed": "a01", "group": "arm_r", "shape": "box",
                                    "on": "rail"})
    bcloth.box_cushion(
        "back_low", root, fabric, width=p.panel_w, depth=p.panel_len, height=z.back_thick,
        corner=z.back_foot_corner, crown=z.back_crown, crown_bottom=0.0,
        pinch=0.0, sight=sight, pose=p.panel_pose, listed="i01",
        group="back_low", on="rail")
    bup.wing_back("back", root, fabric, listed="b01", group="back",
                  rests_on=("back_low", "arm_l", "arm_r"),
                  pose=cloth.pose(tuple(p.back_at)),
                  **back_sizes(z, p.back_h, z.back_foot, sight))
    bcloth.box_cushion(
        "cushion", root, fabric, width=p.cush_w, depth=p.cush_d, height=z.cush_band,
        corner=z.cush_corner, crown=z.cush_crown, crown_bottom=z.cush_crown_bottom,
        pinch=z.cush_pinch, piping=z.piping, flat_bottom=CUSH_FLAT, plump=CUSH_PLUMP,
        sight=sight, pose=cloth.pose((0.0, rail_top, p.cush_z)),
        listed="c01", group="cushion", on="rail")

    bcloth.knife_pillow("pillow", root, fabric, **pillow_sizes(z, sight),
                        pose=pillow_pose(z, p, sight), listed="p01", group="pillow",
                        rests_on=("cushion", "back"))
    bpy.context.view_layer.update()

    lo = np.min([np.array([build.G3(ob.matrix_world @ v.co) for v in ob.data.vertices]).min(0)
                 for ob in root.children], axis=0)
    hi = np.max([np.array([build.G3(ob.matrix_world @ v.co) for v in ob.data.vertices]).max(0)
                 for ob in root.children], axis=0)
    print(f"EXTENT width {hi[0] - lo[0]:.4f}, depth {hi[2] - lo[2]:.4f}, height {hi[1]:.4f}; "
          f"cushion top at its front {rail_top + p.cush_h:.4f}", flush=True)

    # The room: the wall's front face WALL_GAP behind the chair's rearmost point (the leaning
    # back's top), standing on the floor's rear edge, as bar 10's wall does.
    wall_z = float(lo[2]) - WALL_GAP
    room = build.piece("Room")
    build.slab("floor", -FLOOR_HALF, FLOOR_HALF, -FLOOR_T, 0.0, wall_z - WALL_T, FLOOR_HALF,
               mats[FLOOR], room, crisp=True,
               props={"listed": "r01", "group": "floor", "shape": "box", "on": None})
    build.slab("wall", -FLOOR_HALF, FLOOR_HALF, 0.0, WALL_H, wall_z - WALL_T, wall_z,
               mats[WALL], room, crisp=True,
               props={"listed": "r02", "group": "wall", "shape": "box", "on": "floor"})
    print(f"ROOM wall's front face at z {wall_z:.4f}, {WALL_GAP:.3f} m behind the chair",
          flush=True)
    weave = 1.0 - z.back_crown / (z.wing_radius - z.back_thick)
    print(f"WEAVE the back's padded front, worst factor at least {weave:.4f}", flush=True)

    recipe = Recipe("assembly", "bars/09-armchair/armchair_build.py")
    rows = [
        Listed("l01", "Legs, four round tapered splayed wooden legs under the rail's corners",
               SRC + " min_thickness is a leg's foot.", 2 * z.leg_r_foot, None),
        Listed("r01", "Seat rail, a boxed band on the legs", SRC + " min_thickness is the "
               "rail's band.", z.rail_h, None),
        Listed("a01", "Rolled arms with flat padded fronts, fixed to the rail's sides, piped "
               "under the roll and round the front", SRC +
               " The frame of each arm is fixed to the seat rail's side by a thin cleat, so the "
               "row is bonded. The cords are sewn into the seams. min_thickness is a cord's "
               "diameter; the cleat, shut in between the arm and the rail, is thinner.",
               2 * z.piping, None, held="bonded"),
        Listed("i01", "Lower back, a padded panel standing on the rail's rear between the arms",
               SRC + " The panel stands upright, its foot flat on the seat rail's rear, and its "
               "frame is fixed to the rail's, as the lower rail of a wing chair's back frame "
               "is. The row is bonded. min_thickness is the panel's band.",
               z.back_thick, None, held="bonded"),
        Listed("b01", "Wing back, standing on the lower back and touching the arms, piped on its front "
               "seam", SRC + " The wing back's frame stands on the lower back's frame, meets "
               "both arms' frames at their rear tops, and is fixed to all three, as a wing "
               "chair's frame is joined. It leans and its foot is square to it, so the foot's rear "
               "half sits into the lower back's top. Each wing only touches "
               "its arm near one point, so the joints hold it there. The row is bonded. "
               "min_thickness is the cord's diameter.", 2 * z.piping, None, held="bonded"),
        Listed("c01", "Loose box cushion on the rail, piped on both seams", SRC +
               " min_thickness is the cord's diameter.", 2 * z.piping, None),
        Listed("p01", "Knife-edge pillow standing on the cushion, leaning on the back",
               SRC + " min_thickness is the cord's diameter.", 2 * z.piping, None),
    ]
    builder = build.PackBuilder(PACK, U, out, SPACING * U, crease_deg=style.crease_deg,
                                materials=table)
    builder.register(root, origin="on the floor under the middle of the back's rear face at "
                     "its foot; the sitter faces +z", recipe=recipe, listed=rows,
                     done="An upholstered wing-back lounge chair on four splayed oak legs: "
                     "a wing back on a lower back that stands between two rolled arms, a boxed seat "
                     "rail, a piped box cushion and a pillow, in mustard velvet with darker "
                     "piping.",
                     size_class="piece", kind="seat",
                     snap="free", view=view)
    builder.register(room, origin="the floor's top face (y 0), under the chair's origin",
                     recipe=recipe,
                     listed=[Listed("r01", "Floor, a plain slab under the chair",
                                    "A modelling choice. min_thickness is the slab.", FLOOR_T,
                                    None),
                             Listed("r02", "Wall, a plain slab standing on the floor behind the "
                                    "chair", "A modelling choice, as bar 10's wall: its height "
                                    "and thickness are choices. min_thickness is the slab.",
                                    WALL_T, None)],
                     done=f"A dark wooden floor {2 * FLOOR_HALF:.1f} m wide with a warm tan "
                     f"wall {WALL_H:.2f} m high along its rear edge, {WALL_GAP:.2f} m behind "
                     "the chair.", size_class="piece", kind="floor", snap="free", hosts=["floor"],
                     view=View(NEAREST, ROOM_NEAREST_WHY, hidden=("bottom",), hidden_why="the slab "
                               "lies on the ground, so its underside is never seen",
                               farthest_m=FARTHEST, farthest_why=FARTHEST_WHY))
    names = ["Armchair", "Room"]
    pack = builder.finish(names)
    export_pieces(pack, scene, pieces=names)
    layout = Layout(name=LAYOUT, frame="gltf", placements={
        "room": LayoutPlacement("room", PACK, "Room", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
        "chair": LayoutPlacement("chair", PACK, "Armchair", (0.0, 0.0, 0.0),
                                 (0.0, 0.0, 0.0, 1.0), rests_on="room")}, stands={})
    (scene / "layouts").mkdir(parents=True, exist_ok=True)
    write_layout(layout, scene / "layouts" / f"{LAYOUT}.json")
    runner.done()


main()
