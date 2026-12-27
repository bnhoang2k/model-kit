"""Check clearance, the side a held contact lies on: what a placement `rests_on` lies under it, and a
contact on another side is named in `against`.

Every scene is a piece `top` on or beside a piece `host` in the layout `yard`, seen so that its
contact length is 1 mm. The scenes come from `test_clearance`. Metres, y up.
"""

import dataclasses

import numpy as np
import pytest

from model_kit.core.checks import clearance
from model_kit.core.checks.clearance import AGAINST, CARRIED, SIDE, Clearance
from model_kit.core.checks.standing import Standing
from model_kit.core.errors import BlindCheck
from model_kit.core.geom import is_closed, signed_volume, surface_gap
from model_kit.core.manifest import Ref
from model_kit.core.metagate import Unmeasured, run_gate
from model_kit.core.scene import PieceGeom

from ..shapes import box, cylinder, prism
from .bearing_scenes import lathe
from .sight_scenes import viewed
from .test_clearance import (
    FINE,
    HALF_FEET,
    Q_ID,
    RUG,
    at,
    fixed_to_wall,
    ground,
    legged,
    pad,
    plugged,
    stacked,
    units_of,
    welded_slab,
    woven,
    yard,
)

HOST = "yard top rests on host"
BOTH = {"against": ("host",)}  # beside `rests_on` the same host


def turn(axis, degrees):
    half = np.radians(degrees) / 2
    q = [0.0, 0.0, 0.0, float(np.cos(half))]
    q["xyz".index(axis)] = float(np.sin(half))
    return tuple(q)


def both_turns(p, q):
    """The turn `q`, then the turn `p`."""
    v, w = np.array(p[:3]), p[3]
    u, s = np.array(q[:3]), q[3]
    return (*(float(k) for k in w * u + s * v + np.cross(v, u)), float(w * s - v @ u))


def on_ramp(steep, yaw, sunk=0.0):
    q = both_turns(turn("y", yaw), turn("z", steep))
    return held({"seat": CUBE["seat"] - [0.0, sunk, 0.0]}, SLAB, q=q, host_q=q)


def held(top, host, y=0.0, x=0.0, q=Q_ID, host_q=Q_ID, **joins):
    """The piece of parts `top` at (x, y), which `rests_on` the piece of parts `host`."""
    geometry = {"kit:Chair": PieceGeom("Chair", top), "kit:Room": PieceGeom("Room", host)}
    return viewed(yard(at("host", "Room", quaternion=host_q),
                       at("top", "Chair", x, y, 0.0, q, **{"rests_on": "host", **joins}),
                       geometry=geometry), FINE)


def said(ctx):
    """The (item, rule) of each finding of the check."""
    return [(f.item, f.rule) for f in Clearance().run(ctx)]


CUBE = {"seat": box((-0.1, 0.0, -0.1), (0.1, 0.2, 0.1))}
SLAB = {"floor": box((-0.3, -0.05, -0.3), (0.3, 0.0, 0.3))}
DEEP = {"floor": box((-0.3, -0.5, -0.3), (0.3, 0.0, 0.3))}
BAR = {"seat": np.stack([cylinder((0, 0), 0.05, -0.2, 0.2, sides=48)[..., k] for k in (0, 2, 1)],
                        axis=-1)[:, ::-1]}  # lying along z
CUP = {"seat": lathe([(0.0, 0.0), (0.03, 0.0), (0.045, 0.12), (0.043, 0.12), (0.028, 0.002),
                      (0.0, 0.002)], sides=32)}  # a wall 2 mm thick, its sides 83 degrees steep


def room(x):
    """A floor and a wall whose face stands at `x`, as one mesh."""
    return {"floor": welded_slab(beam=(x, x + 0.1), top=2.0)}


def groove(steep, deep=0.1):
    """A block with a V groove along z, `deep`, whose two walls rise `steep` degrees."""
    w = deep / np.tan(np.radians(steep))
    left = [(-w - 0.05, -0.05), (0.0, -0.05), (0.0, 0.0), (-w, deep), (-w - 0.05, deep)]
    return {"floor": np.concatenate([prism(left, -0.2, 0.2),
                                     prism([(-x, y) for x, y in left[::-1]], -0.2, 0.2)])}


def in_groove(steep, deep=0.1, **joins):
    """The bar in the groove, its facets' corners on the walls."""
    return held(BAR, groove(steep, deep), y=0.05 / np.cos(np.radians(steep)), **joins)


def wedge_in_groove(sunk, **joins):
    """A wedge that fits a 70 degree groove and stands over its rim, let down `sunk` into both walls."""
    w = 0.15 / np.tan(np.radians(70))
    return held({"seat": prism([(0.0, 0.0), (w, 0.15), (-w, 0.15)], -0.1, 0.1)}, groove(70), y=-sunk,
                **joins)


def solid_of(tris):
    """The mesh to 11 digits, so that corners a turn has parted by float noise meet again."""
    return np.round(tris, 11)


def cleat(steep):
    """A panel hung on a wall cleat whose slope falls `steep` degrees to the wall's face at x = 0:
    (the panel, the wall)."""
    fall = 0.02 * np.tan(np.radians(steep))
    wall = [box((0.0, -1.0, -0.5), (0.1, 1.0, 0.5)), prism(
        [(-0.02, -0.15), (0.01, -0.15), (0.01, -fall), (0.0, -fall), (-0.02, 0.0)], -0.3, 0.3)]
    panel = [box((-0.04, -0.4, -0.2), (-0.02, 0.06, 0.2)), prism(
        [(-0.025, 0.03), (-0.025, 0.001), (-0.02, 0.0), (0.0, -fall), (0.0, 0.03)], -0.19, 0.19)]
    return {"seat": np.concatenate(panel)}, {"floor": np.concatenate(wall)}


def on_cleat(steep, yaw=0, **joins):
    return held(*cleat(steep), q=turn("y", yaw), host_q=turn("y", yaw), **joins)


def slope_and_wall(steep, **joins):
    """The bar between a slope of `steep` degrees and an upright face at x = 0."""
    w = 0.7 / np.tan(np.radians(steep))
    host = [prism([(-w - 0.05, -0.05), (0.0, -0.05), (0.0, 0.0), (-w, 0.7), (-w - 0.05, 0.7)],
                  -0.25, 0.25), box((0.0, -0.06, -0.26), (0.05, 0.75, 0.26))]
    s = np.radians(steep)
    return held(BAR, {"floor": np.concatenate(host)}, x=-0.05,
                y=0.05 * (1 + np.sin(s)) / np.cos(s), **joins)


def on_small_feet(spread, tip):
    """A board on four turned feet `tip` across at the floor, `spread` from its middle."""
    foot = lathe([(0.0, 0.0), *([(tip, 0.0)] if tip else []), (0.01, 0.11), (0.0, 0.11)], sides=24)
    legs = {f"leg{i}": foot + [sx * spread, 0.0, sz * spread]
            for i, (sx, sz) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)])}
    edge = spread + 0.02
    return held({"seat": box((-edge, 0.1, -edge), (edge, 0.12, edge)), **legs},
                {"floor": box((-2.0, -0.1, -2.0), (2.0, 0.0, 2.0))})


def crossed_rods(sunk):
    """Two round rods 40 mm thick, one across the other. Their facets' corners meet."""
    rod = np.stack([cylinder((0, 0), 0.02, -0.15, 0.15)[..., k] for k in (0, 2, 1)], axis=-1)[:, ::-1]
    return held({"seat": rod}, {"floor": solid_of(rod @ np.array(
        [[0.0, 0, 1], [0, 1, 0], [-1, 0, 0]]))}, y=0.04 - sunk)


def over_an_edge(sunk):
    """A plank tilted 15 degrees over the edge of a crate, its underside `sunk` into the edge."""
    c, s = np.cos(np.radians(15)), np.sin(np.radians(15))
    plank = box((-0.3, 0.0, -0.05), (0.3, 0.02, 0.05)) @ np.array([[c, s, 0.0], [-s, c, 0.0], [0, 0, 1]])
    return held({"seat": solid_of(plank)}, {"floor": box((-0.1, -0.5, -0.1), (0.1, 0.0, 0.1))},
                y=0.1 * s / c - sunk)


def over_a_corner(sunk):
    """A plank tilted 10 degrees and turned 21, laid over a corner of a crate: let down from above
    until it touches, then `sunk` more. Its own rim lies on the rim of the crate."""
    c, s = np.cos(np.radians(10)), np.sin(np.radians(10))
    d, r = np.cos(np.radians(21)), np.sin(np.radians(21))
    tilt = np.array([[c, -s, 0.0], [s, c, 0.0], [0, 0, 1]])
    plank = box((-0.3, -0.01, -0.05), (0.3, 0.01, 0.05)) @ tilt.T @ np.array(
        [[d, 0.0, -r], [0, 1, 0], [r, 0.0, d]]) + [0.104, 0.0, -0.099]
    crate = box((-0.1, -0.5, -0.1), (0.1, 0.0, 0.1))
    low, high = 0.0, 0.2
    for _ in range(40):
        middle = (low + high) / 2
        apart = surface_gap(plank + [0.0, middle, 0.0], crate, 1e-7) > 0.0
        low, high = (low, middle) if apart else (middle, high)
    return held({"seat": solid_of(plank + [0.0, high, 0.0])}, {"floor": crate}, y=-sunk)


def on_pins(sunk, yaw=0):
    """A board on four legs 4 mm thick, their ends `sunk` into a slab."""
    legs = {f"leg{i}": box((x - 0.002, 0.0, z - 0.002), (x + 0.002, 0.05, z + 0.002))
            for i, (x, z) in enumerate([(-0.08, -0.08), (-0.08, 0.08), (0.08, -0.08), (0.08, 0.08)])}
    return held({"seat": box((-0.1, 0.05, -0.1), (0.1, 0.07, 0.1)), **legs}, SLAB, y=-sunk,
                q=turn("y", yaw))


def in_a_corner(into, high):
    """The cube `into` two walls of a corner, each `high` and a part of its own."""
    x = 0.1 - into
    return held(CUBE, {"floor": box((-2.0, -0.1, -2.0), (2.0, 0.0, 2.0)),
                       "wall": box((x, 0.0, -2.0), (x + 0.1, high, 2.0)),
                       "other": box((-2.0, 0.0, x), (x, high, x + 0.1))}, y=0.0)


def leaned_plank(degrees):
    """A plank 2 m long, leaned `degrees` off upright onto a wall whose face stands at x = 0."""
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    p = box((-0.02, 0.0, -0.2), (0.0, 2.0, 0.2)) @ np.array([[c, -s, 0.0], [s, c, 0.0], [0, 0, 1]])
    return {"seat": p - [p[..., 0].max(), p[..., 1].min(), 0.0]}


def bookcase(over):
    """A closed shelf round the cube, its upper board `over` above the cube's top."""
    top = 0.2 + over
    return {"floor": np.concatenate([
        box((-0.2, -0.02, -0.15), (0.2, 0.0, 0.15)), box((-0.2, top, -0.15), (0.2, top + 0.02, 0.15)),
        box((-0.22, -0.02, -0.15), (-0.2, top + 0.02, 0.15)),
        box((0.2, -0.02, -0.15), (0.22, top + 0.02, 0.15))])}


def welded(xs, ys, cells, half):
    """The cells (column, row) of the grid of lines `xs` and `ys`, run along z `half` either way, as
    one closed mesh. No two cells may meet at a corner alone."""
    tris = []
    for i, k in cells:
        a, b, c, d = ((xs[i + p], ys[k + q]) for p, q in ((0, 0), (1, 0), (1, 1), (0, 1)))
        for z, *ring in ((half, a, b, c, d), (-half, b, a, d, c)):
            tris += [[(*ring[0], z), (*ring[m], z), (*ring[m + 1], z)] for m in (1, 2)]
        for (di, dk), p, q in (((0, -1), a, b), ((1, 0), b, c), ((0, 1), c, d), ((-1, 0), d, a)):
            if (i + di, k + dk) not in cells:
                tris += [[(*p, -half), (*q, -half), (*q, half)], [(*p, -half), (*q, half), (*p, half)]]
    tris = np.array(tris)
    assert is_closed(tris) and signed_volume(tris) > 0.0
    return {"floor": tris}


def at_a_step(high, sunk=0.0, yaw=0, into=0.0, top=None, **joins):
    """The cube, `sunk` in a floor and flush with (or `into`) a step of the floor's mesh, `high`."""
    x = 0.1 - into
    host = welded((-2.0, x, x + 0.1), (-0.1, 0.0, high), {(0, 0), (1, 0), (1, 1)}, 1.5)
    q = turn("y", yaw)
    return held(top or CUBE, host, y=-sunk, q=q, host_q=q, **joins)


def between_arms(high, sunk=0.0, **joins):
    """The cube exactly between two arms of its host."""
    return held(CUBE, welded((-0.2, -0.1, 0.1, 0.2), (-0.1, 0.0, high),
                             {(0, 0), (1, 0), (2, 0), (0, 1), (2, 1)}, 0.5), y=-sunk, **joins)


def jammed(by, yaw=0, tall=0.05, board=0.02, **joins):
    """A block on the lower board of a shelf of one mesh, its top `by` into the board over it."""
    shelf = welded((-0.22, -0.2, 0.2, 0.22), (-0.02, 0.0, tall - by, tall - by + board),
                   {(0, 0), (1, 0), (2, 0), (0, 1), (0, 2), (1, 2), (2, 2)}, 0.15)
    return held({"seat": box((-0.15, 0.0, -0.12), (0.15, tall, 0.12))}, shelf, q=turn("y", yaw),
                host_q=turn("y", yaw), **joins)


def round_in_a_dish(sunk=0.0, yaw=0.0, sides=48, radius=0.03, places=None, **joins):
    """A round peg in a dish of its own radius, the rim 20 mm high. With `places`, the peg's corners
    are rounded to that many decimals, so its sides and the dish's lie in one plane to that only."""
    out = radius + 0.02
    dish = lathe([(0.0, -0.02), (out, -0.02), (out, 0.02), (radius, 0.02), (radius, 0.0), (0.0, 0.0)],
                 sides=sides)
    peg = turned(radius, 0.1, sides)
    return held({"seat": peg if places is None else np.round(peg, places)}, {"floor": dish}, y=-sunk,
                q=turn("y", yaw), **joins)


def on_a_stub(cuts, yaw=0, **joins):
    """A ring 9 mm down on the shoulder of a post, fitted round a stub that stands 7 mm over the ring's
    foot once it is raised clear. Both are cut finely, so no triangle is so high as the ring is sunk."""
    post = lathe([(0.0, -0.05), (0.06, -0.05), (0.06, 0.0), (0.03, 0.0), (0.03, 0.016), (0.0, 0.016)],
                 sides=10)
    ring = lathe([(0.03, 0.0), (0.055, 0.0), (0.055, 0.017), (0.03, 0.017)], sides=10)
    return held({"seat": finely(ring, cuts)}, {"floor": finely(post, cuts)}, y=-0.009,
                q=turn("y", yaw), host_q=turn("y", yaw), **joins)


def turned(radius, high, sides, low=0.0):
    return lathe([(0.0, low), (radius, low), (radius, low + high), (0.0, low + high)], sides=sides)


def board_under(thick):
    return {"floor": box((-0.5, -thick, -0.5), (0.5, 0.0, 0.5))}


def sheet(half, facing_up):
    """An open sheet in the plane y = 0."""
    tris = half * np.array([[(-1.0, 0, -1), (-1, 0, 1), (1, 0, 1)], [(-1, 0, -1), (1, 0, 1), (1, 0, -1)]])
    return tris if facing_up else tris[:, ::-1]


def cushion(by, sunk=0.0, wide=0.2, **joins):
    """The cube, `sunk` in a seat and pressed `by` into both arms of it."""
    x = wide / 2 - by
    return held(CUBE, welded((-x - 0.1, -x, x, x + 0.1), (-0.1, 0.0, 0.15),
                             {(0, 0), (1, 0), (2, 0), (0, 1), (2, 1)}, 0.5), y=-sunk, **joins)


def lamp_at_kerb(yaw=0.0, kerb=0.15, **joins):
    """A lamp whose pole goes 20 mm down into the floor and whose base plate lies on the floor, its
    side on a kerb 15 mm high that stands `kerb` from the pole."""
    q = turn("y", yaw)
    lamp = {"plate": box((-0.15, 0.0, -0.15), (0.15, 0.03, 0.15)),
            "pole": box((-0.015, -0.02, -0.015), (0.015, 1.0, 0.015))}
    return held(lamp, {"floor": box((-1.0, -0.2, -1.0), (1.0, 0.0, 1.0)),
                       "kerb": box((kerb, -0.1, -1.0), (kerb + 0.1, 0.015, 1.0))},
                q=q, host_q=q, **joins)


def legs_apart(wall=None, **joins):
    """A chair whose legs go 0, 2, 5 and 9 mm into the floor, its seat `wall` metres into a wall."""
    host = {"floor": box((-2.0, -0.1, -2.0), (2.0, 0.0, 2.0))}
    top = legged(0.15, 0.4, (0.0, -0.002, -0.005, -0.009))
    if wall is not None:
        x = max(float(p[..., 0].max()) for p in top.values()) - wall
        host["wall"] = box((x, -0.1, -2.0), (x + 0.1, 2.0, 2.0))
    return held(top, host, **joins)


def finely(tris, cuts):
    for _ in range(cuts):
        tris = clearance._split(tris)
    return tris


def lamp_in_rug(edge, **joins):
    """A lamp whose base, a plate 6 mm thick, lies 10 mm down in a rug 12 mm thick, `edge` from the
    side of the rug. The plate is cut finely, so that places by the side are read on their own."""
    return held({"plate": finely(box((-0.1, 0.0, -0.1), (0.1, 0.006, 0.1)), 4),
                 "pole": box((-0.01, 0.0, -0.01), (0.01, 1.0, 0.01))},
                {"floor": box((-0.5, -0.012, -0.5), (0.1 + edge, 0.0, 0.5))}, y=-0.01, **joins)


def on_pads(**joins):
    """A chair on pads 5 mm thick, each a part of its own, 8 mm down in a rug 10 mm thick."""
    top = legged(0.15, 0.4)
    legs = [p for name, p in top.items() if name != "seat"]
    pads = {f"pad{i}": box((*(p.min(axis=(0, 1)) * [1, 0, 1] - [0, 0.005, 0]),),
                           (*(p.max(axis=(0, 1)) * [1, 0, 1]),)) for i, p in enumerate(legs)}
    return held({**top, **pads}, {"floor": box((-0.5, -0.01, -0.5), (0.5, 0.0, 0.5))}, y=-0.003,
                **joins)


def on_a_skid(**joins):
    """A plate with a thin skid under it that runs from corner to corner, 9 mm down in the floor.
    The plate's side is on a kerb 5 mm high, which the skid's box covers and the skid does not."""
    c = 2 ** -0.5
    skid = box((-0.19, -0.009, -0.01), (0.19, 0.0, 0.01)) @ np.array([[c, 0, c], [0, 1, 0], [-c, 0, c]])
    return held({"plate": box((-0.15, 0.0, -0.15), (0.15, 0.03, 0.15)), "skid": skid},
                {"floor": box((-1.0, -0.2, -1.0), (1.0, 0.0, 1.0)),
                 "kerb": box((0.15, -0.1, 0.02), (0.25, 0.005, 0.07))}, **joins)


def on_boxes(sunk=0.0):
    """The cube on two closed boxes of one part that meet along an edge alone."""
    return held(CUBE, {"floor": np.concatenate([box((-0.3, -0.1, -0.3), (0.0, 0.0, 0.0)),
                                                box((0.0, -0.1, 0.0), (0.3, 0.0, 0.3))])}, y=-sunk)


def soft_board(x0, x1, along, down):
    """A board 50 mm thick, its top at 0, whose two upper edges along z are quarter rounds that take
    `along` of the top and `down` of the side."""
    t = np.radians(np.linspace(0, 90, 7))
    right = [(x1 - along + along * np.sin(a), down * (np.cos(a) - 1.0)) for a in t[::-1]]
    left = [(x0 + along - along * np.sin(a), down * (np.cos(a) - 1.0)) for a in t]
    return prism([(x0, -0.05), (x1, -0.05), *right, *left], -0.3, 0.3)


def over_a_round(sunk, along=0.003, down=0.003, **joins):
    """The cube, half over the softened edge of a board."""
    return held(CUBE, {"floor": soft_board(-0.5, 0.1, along, down)}, x=0.1, y=-sunk, **joins)


def on_slats(sunk, **joins):
    """The cube over boards with rounded edges, 6 mm apart. Its own sides stand at the edge of one."""
    return held(CUBE, {"floor": np.concatenate([soft_board(x, x + 0.094, 0.003, 0.003)
                                                for x in (-0.3, -0.2, -0.1, 0.0, 0.1, 0.2)])}, y=-sunk, **joins)


def wire(x, radius, y=None, sides=12, half=0.2):
    """A round rod along z at `x`, its top at 0 when no `y` is given."""
    tris = cylinder((0.0, 0.0), radius, -half, half, sides=sides)
    return np.stack([tris[..., 0] + x, tris[..., 2] + (-radius if y is None else y), tris[..., 1]],
                    axis=-1)[:, ::-1]


def on_wires(sunk, **joins):
    """The cube on six wires 3 mm thick."""
    return held(CUBE, {"floor": np.concatenate([wire(0.03 * k - 0.075, 0.0015) for k in range(6)])},
                y=-sunk, **joins)


def tray_over_an_arm(sunk, press, **joins):
    """A tray whose two sides hang down past the arm of a sofa, each `press` into it."""
    x = 0.075 - press
    return held({"seat": welded((-0.09, -x, x, 0.09), (-0.08, 0.0, 0.01),
                                {(0, 0), (2, 0), (0, 1), (1, 1), (2, 1)}, 0.15)["floor"]},
                {"floor": box((-0.075, -0.6, -0.5), (0.075, 0.0, 0.5))}, y=-sunk, **joins)


def cupboard(press, up, **joins):
    """A cupboard in the air, `press` in the wall and `up` in the ceiling of a room of one mesh whose
    floor and ceiling run on past the wall."""
    return held({"seat": box((0.6 + press, 1.7 + up, -0.3), (1.0 + press, 2.4 + up, 0.3))},
                welded((-1.0, 1.0, 1.1, 2.0), (-0.1, 0.0, 2.4, 2.5),
                       {(0, 0), (1, 0), (2, 0), (1, 1), (0, 2), (1, 2), (2, 2)}, 1.0), **joins)


def table_at_a_platform(leg, press, high=0.012, **joins):
    """A table on four legs, two of them `press` into the edge of a platform `high`, on no floor."""
    reach = float(leg[leg[..., 1] < 0.001][:, 0].max())
    legs = {f"leg{i}": leg + [x, 0.0, z] for i, (x, z) in enumerate(
        ((-0.3, -0.2), (-0.3, 0.2), (0.3, -0.2), (0.3, 0.2)))}
    return held({**legs, "seat": box((-0.35, 0.7, -0.25), (0.35, 0.73, 0.25))},
                {"floor": box((0.3 + reach - press, 0.0, -1.0), (1.5, high, 1.0))}, **joins)


TAPERED = lathe([(0.0, 0.0), (0.01, 0.0), (0.02, 0.7), (0.0, 0.7)], sides=24)
SQUARE = box((-0.02, 0.0, -0.02), (0.02, 0.7, 0.02))


def on_sharp_feet(sunk, **joins):
    """A board on two feet cut to an edge, both by a side that leans the same way."""
    foot = [(0.0, 0.0), (0.03, 0.1), (0.0, 0.1)]
    return held({"seat": box((-0.2, 0.1, -0.1), (0.2, 0.12, 0.1)),
                 **{f"foot{i}": prism([(x + a, b) for a, b in foot], -0.08, 0.08)
                    for i, x in enumerate((-0.15, 0.1))}}, SLAB, y=-sunk, **joins)


def pot_in_a_ring(sunk, **joins):
    """A pot whose side leans out 27 degrees, let into a ring down to where it fits, and `sunk` more."""
    ring = lathe([(0.08, -0.01), (0.11, -0.01), (0.11, 0.0), (0.08, 0.0)], sides=36)
    return held({"seat": lathe([(0.0, -0.1), (0.03, -0.1), (0.105, 0.05), (0.0, 0.05)], sides=36)},
                {"floor": ring}, y=-sunk, **joins)


def ring_at_a_rail(press, **joins):
    """A ring that hangs in the air, the inside of its side `press` in a rail."""
    ring = lathe([(0.02, -0.002), (0.024, -0.002), (0.024, 0.002), (0.02, 0.002)],
                 sides=32)
    return held({"seat": np.stack([ring[..., 0], -ring[..., 2], ring[..., 1]], axis=-1)},
                {"floor": wire(0.0, 0.006, 0.0, sides=24)}, x=0.014 + press, **joins)


def on_crossed_beams(sunk, **joins):
    return held(CUBE, {"floor": np.concatenate([box((-0.3, -0.04, -0.04), (0.3, 0.0, 0.04)),
                                                box((-0.04, -0.04, -0.3), (0.04, 0.0, 0.3))])},
                y=-sunk, **joins)


# A piece its host carries and touches nowhere else: right when the layout names one contact, and a
# missing second contact when it names two.
ONE_SIDED = {
    **{f"half over a round of {along} by {down} mm, sunk {mm} mm":
       lambda along=along, down=down, mm=mm, **j: over_a_round(mm / 1000, along / 1000, down / 1000, **j)
       for along, down in ((2, 2), (3, 3), (2, 6)) for mm in (0.4, 0.9, 3)},
    **{f"on slats with rounded edges, sunk {mm} mm": lambda mm=mm, **j: on_slats(mm / 1000, **j)
       for mm in (0.9, 3)},
    **{f"on 3 mm wires, sunk {mm} mm": lambda mm=mm, **j: on_wires(mm / 1000, **j)
       for mm in (0, 0.9, 1.4)},
    **{f"a tray over an arm, 2 mm clear, sunk {mm} mm":
       lambda mm=mm, **j: tray_over_an_arm(mm / 1000, -0.002, **j) for mm in (0.9, 3)},
    **{f"on feet cut to an edge, sunk {mm} mm": lambda mm=mm, **j: on_sharp_feet(mm / 1000, **j)
       for mm in (0, 0.9, 6)},
    **{f"on beams that cross in one plane, sunk {mm} mm":
       lambda mm=mm, **j: on_crossed_beams(mm / 1000, **j) for mm in (0.9, 3)},
    "2 mm in a 25 degree ramp": lambda **j: held({"seat": CUBE["seat"] - [0.0, 0.002, 0.0]}, SLAB,
                                                 q=turn("z", 25), host_q=turn("z", 25), **j),
}

COAT = {"seat": np.concatenate([box((-0.1, 0.0, -0.05), (0.1, 0.02, 0.005)),
                                box((-0.1, -0.3, 0.005), (0.1, 0.02, 0.02))])}
PEG = {"floor": box((-0.02, -0.02, -0.1), (0.02, 0.0, 0.0))}
BEVELLED = {"seat": prism([(-0.099, 0.0), (0.099, 0.0), (0.1, 0.001), (0.1, 0.2), (-0.1, 0.2),
                           (-0.1, 0.001)], -0.1, 0.1)}  # the cube, its long lower edges cut by 1 mm
SHELL_ROOM = {"floor": box((-1.0, 0.0, -1.0), (1.0, 2.0, 1.0))[:, ::-1]}  # its faces look in
ROUNDED = {"floor": prism([(-0.3, -0.05), (0.1, -0.05), *(
    (0.097 + 0.003 * np.cos(t), -0.003 + 0.003 * np.sin(t)) for t in np.radians(range(0, 91, 10))),
    (-0.3, 0.0)], -0.3, 0.3)}  # a slab whose edge at x = 0.1 is a 3 mm round

# A piece that stands on its host and touches it beside or from above too: right when the layout names
# both contacts, and a touch on another side when it names one.
TWO_SIDED = {
    **{f"flush with a step {high} high, sunk {mm} mm, turned {yaw}":
       lambda high=high, mm=mm, yaw=yaw, **j: at_a_step(high, mm / 1000, yaw, **j)
       for high in (0.02, 0.1, 0.19) for mm, yaw in ((0, 0), (0, 37), (0.5, 90), (0.5, 37), (3, 37))},
    "flush with a step 5 mm high, sunk 9 mm": lambda **j: at_a_step(0.005, 0.009, **j),
    "flush with a step, 1 mm bevels, sunk 2 mm": lambda **j: at_a_step(
        0.1, 0.002, 37, top=BEVELLED, **j),
    "a hair into a step, sunk 3 mm": lambda **j: at_a_step(0.1, 0.003, 37, into=0.0008, **j),
    **{f"pressed {by} mm into two arms, sunk {mm} mm":
       lambda by=by, mm=mm, **j: cushion(by / 1000, mm / 1000, **j)
       for by, mm in ((0.4, 5), (2, 0.4), (4, 1.2), (4, 9))},
    **{f"a lamp on its plate at a kerb, its pole in the floor, turned {yaw}":
       lambda yaw=yaw, **j: lamp_at_kerb(yaw, **j) for yaw in (0, 30, 45)},
    "a plate on a skid 9 mm in the floor, its side at a low kerb": on_a_skid,
    **{f"a chair with four depths, {mm} mm in a wall": lambda mm=mm, **j: legs_apart(mm / 1000, **j)
       for mm in (0.0, 0.8, 3.0)},
    **{f"a ring sunk round a stub, cut {cuts} times": lambda cuts=cuts, **j: on_a_stub(cuts, 31, **j)
       for cuts in (0, 2)},
    "a wedge in a groove of its own slope": lambda **j: wedge_in_groove(0.0, **j),
    "the same wedge, sunk 5 mm": lambda **j: wedge_in_groove(0.005, **j),
    "between two arms": lambda **j: between_arms(0.1, **j),
    "between two arms, sunk 0.5 mm": lambda **j: between_arms(0.1, 0.0005, **j),
    "a peg in a dish of its size": round_in_a_dish,
    "the same, sunk 0.5 mm": lambda **j: round_in_a_dish(0.0005, **j),
    "the same, turned half a side": lambda **j: round_in_a_dish(0.0005, 3.75, **j),
    "a peg of 33 sides rounded to 0.1 microns, sunk 0.5 mm": lambda **j: round_in_a_dish(
        0.0005, 0.0, 33, 0.0634567891, 7, **j),
    "a peg of 8 sides rounded to 0.1 microns": lambda **j: round_in_a_dish(
        0.0, 0.0, 8, 0.0634567891, 7, **j),
    **{f"jammed {mm} mm into the board over it, turned {yaw}":
       lambda mm=mm, yaw=yaw, **j: jammed(mm / 1000, yaw, **j)
       for mm, yaw in ((0.2, 0), (0.5, 30), (5, 0), (5, 30))},
    "a cube jammed 0.5 mm in a bookcase": lambda **j: held(CUBE, bookcase(-0.0005), **j),
    "a block 3 mm into the ceiling of its room": lambda **j: jammed(
        0.003, tall=0.25, board=0.1, **j),
    **{f"a tray over an arm, its sides {press} mm in it, sunk {mm} mm":
       lambda press=press, mm=mm, **j: tray_over_an_arm(mm / 1000, press / 1000, **j)
       for press, mm in ((0, 0), (0.2, 0.9), (3, 1.5), (0.5, 3))},
}

VALID = {
    "a cube on a slab": lambda: held(CUBE, SLAB),
    "turned on it": lambda: held(CUBE, SLAB, q=turn("y", 30)),
    "both turned": lambda: held(CUBE, SLAB, q=turn("y", 37), host_q=turn("y", 37)),
    "over a rounded edge": lambda: held(CUBE, ROUNDED, x=0.08),
    "sunk 3 mm": lambda: held(CUBE, SLAB, y=-0.003),
    "sunk 40 of 50 mm": lambda: held(CUBE, SLAB, y=-0.04),
    "a wide slab sunk on a cube": lambda: held(
        {"seat": box((-0.3, 0.195, -0.3), (0.3, 0.22, 0.3))},
        {"floor": box((-0.1, 0.0, -0.1), (0.1, 0.2, 0.1))}),
    "planks laid across, sunk": lambda: held(
        {"seat": box((-0.3, -0.003, -0.05), (0.3, 0.02, 0.05))},
        {"floor": box((-0.05, -0.05, -0.3), (0.05, 0.0, 0.3))}),
    "a 30 degree ramp": lambda: held(CUBE, SLAB, q=turn("z", 30), host_q=turn("z", 30)),
    "a bar on a slab": lambda: held(BAR, SLAB, y=0.05 * np.cos(np.pi / 48)),
    "a bar in a 40 degree groove": lambda: in_groove(40),
    "a bar 0.5 mm into a 40 degree groove": lambda: held(
        BAR, groove(40), y=0.05 / np.cos(np.radians(40)) - 0.0005),
    "a chair with four depths": legs_apart,
    "a lamp whose thin base is deep in a rug, by its side": lambda: lamp_in_rug(0.003),
    "a chair on pads in a rug": on_pads,
    # places by a corner, where a slanted way out is short and no face pushes along it
    **{f"a finely cut cube over an edge, sunk 9 mm, turned {yaw}": lambda yaw=yaw: held(
        {"seat": finely(CUBE["seat"], 5) + [0.25, 0.0, 0.0]}, SLAB, y=-0.009, q=turn("y", yaw),
        host_q=turn("y", yaw)) for yaw in (0, 22.5)},
    "a finely cut leg 5 mm through a rug": lambda: held(
        {"seat": finely(box((-0.01, 0.0, -0.01), (0.01, 0.03, 0.01)), 3)}, board_under(0.006), y=-0.011),
    "a pin 6 mm down in a floor of strips 2 mm wide": lambda: held(
        {"seat": box((-0.002, -0.006, -0.002), (0.002, 0.1, 0.002))},
        {f"strip{k}": box((k * 0.002 - 0.011, -0.1, -0.1), (k * 0.002 - 0.009, 0.0, 0.1))
         for k in range(10)}),
    "a pin 5 mm down by the wall of a room of one shell": lambda: held(
        {"seat": box((0.994, -0.005, -0.002), (0.998, 0.3, 0.002))}, SHELL_ROOM),
    "a lamp clear of the kerb, its pole in the floor": lambda: lamp_at_kerb(30, kerb=0.17),
    "a cube on two boxes that share an edge": on_boxes,
    "the same, sunk 3 mm": lambda: on_boxes(0.003),
    "a bar in a 60 degree groove, both": lambda: in_groove(60, **BOTH),
    "a cup in a cup, both": lambda: held(CUP, CUP, y=0.016, **BOTH),
    "a book 1.2 mm under a shelf": lambda: held(CUBE, bookcase(0.0012)),
    "a book 2.4 mm under a shelf": lambda: held(CUBE, bookcase(0.0024)),
    "a chair on a woven floor": lambda: held(
        legged(0.15, 0.4), {"floor": woven(40, 0.0015) - [0.0, RUG, 0.0]}, y=0.0002),
    "a chair with a leg 5 mm in the floor": lambda: held(
        legged(0.15, 0.4, (-0.005, 0.0, 0.0, 0.0)), SLAB),
    "a plank leaned on the wall, both": lambda: held(leaned_plank(15), room(1e-12), **BOTH),
    "a plank leaned far over, both": lambda: held(leaned_plank(60), room(1e-12), **BOTH),
    "a sofa at the wall, both": lambda: held(CUBE, room(0.1), **BOTH),
    "a coat over a peg": lambda: held(COAT, PEG),
    "an open sheet on a slab": lambda: held({"seat": sheet(0.1, True)}, SLAB),
    "a cube on an open plane": lambda: held(CUBE, {"floor": sheet(0.5, True)}),
    "a cube on an open plane wound down": lambda: held(CUBE, {"floor": sheet(0.5, False)}),
    "a cube in a room of one shell facing in": lambda: held(
        CUBE, {"floor": box((-1.0, 0.0, -1.0), (1.0, 2.0, 1.0))[:, ::-1]}),
    **{f"a cube sunk {mm} mm": lambda mm=mm: held(CUBE, SLAB, y=-mm / 1000)
       for mm in (0.3, 0.45, 0.5, 0.9, 1.0, 1.1)},
    "a chair sunk 0.5 mm": lambda: held(legged(0.15, 0.4), SLAB, y=-0.0005),
    "a sofa at the wall sunk 0.5 mm, both": lambda: held(CUBE, room(0.1), y=-0.0005, **BOTH),
    "a board on feet 1 mm wide, far apart": lambda: on_small_feet(0.8, 0.001),
    "a board on feet that end in a point": lambda: on_small_feet(0.15, 0.0),
    **{f"a panel on a {deg} degree cleat, both": lambda deg=deg: on_cleat(deg, **BOTH)
       for deg in (30, 45, 46, 60, 75)},
    **{f"a panel on a 45 degree cleat turned {yaw}, both": lambda yaw=yaw: on_cleat(45, yaw, **BOTH)
       for yaw in (40, 80, 120, 160)},
    "a bar in an 85 degree groove, both": lambda: in_groove(85, 0.7, **BOTH),
    **{f"a bar on a {deg} degree slope at a wall, both": lambda deg=deg: slope_and_wall(deg, **BOTH)
       for deg in (48, 60, 80)},
    **{f"rods crossed, sunk {mm} mm": lambda mm=mm: crossed_rods(mm / 1000)
       for mm in (0.5, 1.2, 3.0)},
    **{f"a cube on a 45 degree ramp turned {yaw}": lambda yaw=yaw: on_ramp(45, yaw)
       for yaw in (0, 10, 30, 50)},
    "a board on pins, sunk 10 mm": lambda: on_pins(0.01),
    "the same, turned": lambda: on_pins(0.01, 30),
    **{f"a plank over a corner, sunk {mm} mm": lambda mm=mm: over_a_corner(mm / 1000)
       for mm in (0.5, 4.0, 10.0)},
    **{f"a plank over an edge, sunk {mm} mm": lambda mm=mm: over_an_edge(mm / 1000)
       for mm in (0.5, 2.0, 8.0)},
    **{f"{name}, both": lambda make=make: make(**BOTH) for name, make in TWO_SIDED.items()},
    **ONE_SIDED,
    **{f"a pot in a ring, sunk {mm} mm, both": lambda mm=mm: pot_in_a_ring(mm / 1000, **BOTH)
       for mm in (0, 0.9, 6)},
    "a cupboard in wall and ceiling, named in against alone": lambda: cupboard(
        0.0005, 0.0005, rests_on=None, against=("host",)),
    **{f"a cube sunk {mm} mm in a room of one shell": lambda mm=mm: held(
        CUBE, SHELL_ROOM, y=-mm / 1000) for mm in (0.5, 3.0)},
    "a cube sunk 0.5 mm in an open plane": lambda: held(
        CUBE, {"floor": sheet(0.5, True)}, y=-0.0005),
}

FAULTY = {
    "a cube on a cube's side": (CARRIED, lambda: held(
        CUBE, {"floor": box((0.1, -0.1, -0.1), (0.3, 0.1, 0.1))})),
    "a cube 5 mm into that side": (CARRIED, lambda: held(
        CUBE, {"floor": box((0.095, -0.1, -0.1), (0.3, 0.1, 0.1))})),
    "a table by its end, 0.3 m up": (CARRIED, lambda: held(
        legged(0.15, 0.4), {"floor": box((0.17, 0.0, -0.3), (0.5, 1.5, 0.3))}, y=0.3)),
    "a cube under a slab": (CARRIED, lambda: held(CUBE, SLAB, y=-0.25)),
    "a cube just past the edge": (CARRIED, lambda: held(CUBE, SLAB, x=0.4001)),
    # its side leans over the slab by 0.1 mm in a metre: no more than float noise lies on the slab
    "a block with a hair of draft at the edge": (CARRIED, lambda: held({"seat": prism(
        [(0.3, -0.1), (0.5, -0.1), (0.5, 0.1), (0.29998, 0.1)], -0.1, 0.1)}, DEEP)),
    "a cube on a 60 degree ramp": (CARRIED, lambda: held(
        CUBE, SLAB, q=turn("z", 60), host_q=turn("z", 60))),
    "a sofa at the wall": (SIDE, lambda: held(CUBE, room(0.1))),
    "a sofa 60 mm into the wall": (SIDE, lambda: held(CUBE, room(0.04))),
    "a sofa into the wall of a turned room": (SIDE, lambda: held(
        CUBE, room(0.04), q=turn("y", 25), host_q=turn("y", 25))),
    "a cube with its edge on the wall": (SIDE, lambda: held(
        CUBE, room(0.1 * 2 ** 0.5), q=turn("y", 45))),
    "a plank leaned on the wall": (SIDE, lambda: held(leaned_plank(15), room(1e-12))),
    "a book that touches the shelf over it": (SIDE, lambda: held(CUBE, bookcase(0.0005))),
    "a cube against the rim of its tray": (SIDE, lambda: held(CUBE, {"floor": np.concatenate(
        [SLAB["floor"], box((0.1, 0.0, -0.3), (0.12, 0.01, 0.3))])})),
    "a bar in a 60 degree groove": (SIDE, lambda: in_groove(60)),
    "a cup in a cup": (SIDE, lambda: held(CUP, CUP, y=0.016)),
    # it lies on the floor: the finding is the post's touch, not that nothing carries it
    "a rug that a post runs through": (SIDE, lambda: held(
        pad(RUG), {"floor": np.concatenate([
            box((-2.0, -0.1, -2.0), (2.0, 0.0, 2.0)), box((0.3, -0.05, 0.0), (0.35, 2.0, 0.05))])})),
    "a rug over a beam higher than it": (SIDE, lambda: held(
        pad(RUG), {"floor": welded_slab()})),
    "a chair with a knob wholly inside the wall": (SIDE, lambda: held(
        {**legged(0.15, 0.4), "knob": box((0.33, 0.2, -0.02), (0.37, 0.24, 0.02))},
        {"floor": np.concatenate([box((-2.0, -0.1, -2.0), (2.0, 0.0, 2.0)),
                                  box((0.3, 0.0, -2.0), (0.4, 2.0, 2.0))])})),
    "both named, the wall far": (AGAINST, lambda: held(CUBE, room(1.5), **BOTH)),
    "both named, the wall far, sunk 0.5 mm": (AGAINST, lambda: held(
        CUBE, room(1.5), y=-0.0005, **BOTH)),
    "a sofa 0.8 mm into the wall, sunk 0.5 mm": (SIDE, lambda: held(CUBE, room(0.0992), y=-0.0005)),
    "a panel on a 60 degree cleat": (SIDE, lambda: on_cleat(60)),
    "a cube on a 46 degree ramp": (CARRIED, lambda: held(
        CUBE, SLAB, q=turn("z", 46), host_q=turn("z", 46))),
    # between two of the level ways up is the shortest way out of so steep a face
    "a cube 3 mm in a 46 degree ramp turned 22.5": (CARRIED, lambda: on_ramp(46, 22.5, 0.003)),
    "a cube a hair into a low corner": (SIDE, lambda: in_a_corner(0.0005, 0.08)),
    "a cube 3 mm into a low corner": (SIDE, lambda: in_a_corner(0.003, 0.08)),
    **{name: (SIDE, make) for name, make in TWO_SIDED.items()},
    **{f"{name}, both": (AGAINST, lambda make=make: make(**BOTH)) for name, make in ONE_SIDED.items()},
    # at the ends of the cut every level way is askew to the round: that is no hold either
    "a round canister 8 mm in the side of a low wall": (CARRIED, lambda: held(
        {"seat": finely(turned(0.05, 0.2, 48), 2)}, {"floor": box((0.042, -0.5, -1.0), (0.2, 0.0, 1.0))},
        y=-0.1)),
    "a cube on the side of a slab with a round edge": (CARRIED, lambda: held(
        CUBE, ROUNDED, x=0.2, y=-0.02)),
    "a cube 3 mm up into the slab over it": (CARRIED, lambda: held(CUBE, SLAB, y=-0.247)),
    "a cube 5 mm down on 3 mm of a ledge": (CARRIED, lambda: held(CUBE, SLAB, x=0.397, y=-0.005)),
    "a post through a board": (CARRIED, lambda: held(
        {"seat": box((-0.02, -0.2, -0.02), (0.02, 0.8, 0.02))}, board_under(0.02))),
}


@pytest.mark.parametrize("name", VALID)
def test_a_piece_on_its_host_is_quiet_and_its_plants_are_caught(name):
    ctx = VALID[name]()
    assert said(ctx) == []
    verdict = run_gate([Clearance()], ctx, None)  # a plant it cannot catch raises BlindCheck
    assert verdict.status == "passed"


@pytest.mark.parametrize("name", FAULTY)
def test_a_piece_its_host_does_not_carry_or_touches_elsewhere_is_found(name):
    rule, make = FAULTY[name]
    ctx = make()
    item = "yard top against host" if rule == AGAINST else HOST
    assert said(ctx) == [(item, rule)]
    assert run_gate([Clearance()], ctx, None).status == "failed"


HANGING = {
    **{f"a cupboard {press} mm in the wall and {up} mm in the ceiling":
       lambda press=press, up=up, **j: cupboard(press / 1000, up / 1000, **j)
       for press, up in ((0, 0), (0.2, 0.2), (6, 3))},
    **{f"a table, its {name} legs 5 mm into the edge of a low platform":
       lambda leg=leg, **j: table_at_a_platform(leg, 0.005, **j)
       for name, leg in (("square", SQUARE), ("tapered", TAPERED), ("finely cut", finely(TAPERED, 2)))},
    **{f"a ring by its side, {mm} mm in a rail": lambda mm=mm, **j: ring_at_a_rail(mm / 1000, **j)
       for mm in (0, 0.5)},
}


@pytest.mark.parametrize("name", HANGING)
def test_a_piece_in_the_air_is_found_however_its_layout_names_the_host(name):
    assert said(HANGING[name]()) == [(HOST, CARRIED)]
    assert said(HANGING[name](**BOTH)) == [(HOST, CARRIED), ("yard top against host", AGAINST)]


# --- what a layout may say --------------------------------------------------------------------


def half_on_rug(wall, **joins):
    """A chair with two legs on a rug and two on the floor of a one-mesh room, its wall at `wall`."""
    geometry = {"kit:Chair": PieceGeom("Chair", legged(0.15, 0.4, HALF_FEET)),
                "kit:Rug": PieceGeom("Rug", pad(RUG, -0.6, 0.0, 0.6)),
                "kit:Room": PieceGeom("Room", room(wall))}
    return viewed(yard(at("room", "Room"), at("rug", "Rug", rests_on="room"),
                       at("chair", "Chair", **joins), geometry=geometry), FINE)


def picture(**joins):
    """A picture whose cleat lies over a nail in the wall, its back flat on the wall."""
    cleat = [box((0.15, 1.3, -0.05), (0.17, 1.32, 0.05)), box((0.15, 1.25, -0.05), (0.17, 1.3, -0.03)),
             box((0.15, 1.25, 0.03), (0.17, 1.3, 0.05))]
    frame = np.concatenate([box((0.15, 1.0, -0.2), (0.17, 1.25, 0.2)), *cleat])
    geometry = {"kit:Chair": PieceGeom("Chair", {"seat": frame}),
                "kit:Rug": PieceGeom("Rug", {"pad": box((0.14, 1.28, -0.01), (0.17, 1.3, 0.01))}),
                "kit:Room": PieceGeom("Room", room(0.17))}
    return viewed(yard(at("room", "Room"), at("nail", "Rug", on=Ref("kit", "room", "bracket")),
                       at("chair", "Chair", **joins), geometry=geometry), FINE)


def wall_shelf(**joins):
    """A board whose end lies flat on the wall, a metre up."""
    geometry = {"kit:Chair": PieceGeom("Chair", {"seat": box((-0.1, 1.0, -0.2), (0.17, 1.03, 0.2))}),
                "kit:Room": PieceGeom("Room", room(0.17))}
    return viewed(yard(at("room", "Room"), at("chair", "Chair", **joins), geometry=geometry), FINE)


def slat(shoulder=True, **joins):
    """A slat on two rebated posts: each has a ledge under it and, the right one only with
    `shoulder`, a shoulder at its end."""
    def post(side, shoulder):
        def block(x0, x1, y0, y1):
            return box((min(side * x0, side * x1), y0, -0.03), (max(side * x0, side * x1), y1, 0.03))
        ledge = block(0.2, 0.26, -0.5, 0.0)
        return np.concatenate([ledge, block(0.22, 0.26, 0.0, 0.04)]) if shoulder else ledge

    geometry = {"kit:Chair": PieceGeom("Chair", {"seat": box((-0.22, 0.0, -0.03), (0.22, 0.02, 0.03))}),
                "kit:Rug": PieceGeom("Rug", {"pad": post(-1, True)}),
                "kit:Room": PieceGeom("Room", {"floor": post(1, shoulder)})}
    return viewed(yard(at("right", "Room"), at("left", "Rug"), at("chair", "Chair", **joins),
                       geometry=geometry), FINE)


@pytest.mark.parametrize("make", [
    lambda: half_on_rug(0.17, rests_on="room", against=("rug", "room")),
    lambda: half_on_rug(1.8, rests_on="rug", against=("room",)),
    lambda: picture(rests_on="nail", against=("room",)),
    lambda: wall_shelf(on=Ref("kit", "room", "bracket")),
    lambda: slat(rests_on="left", against=("left", "right", "right")),
], ids=["chair on rug and floor at the wall", "the wall far", "picture on a nail",
        "shelf on a mount", "slat on two rebated posts"])
def test_a_layout_can_say_how_a_piece_is_held(make):
    ctx = make()
    assert said(ctx) == [] and Standing().run(ctx) == []
    assert run_gate([Clearance()], ctx, None).status == "passed"


@pytest.mark.parametrize(("make", "found"), [
    (lambda: half_on_rug(0.17, rests_on="rug", against=("room",)), ("against room", SIDE)),
    (lambda: half_on_rug(0.17, rests_on="room", against=("rug",)), ("rests on room", SIDE)),
    (lambda: wall_shelf(rests_on="room"), ("rests on room", CARRIED)),
    (lambda: slat(rests_on="left", against=("left", "right")), ("against right", SIDE)),
    (lambda: slat(False, rests_on="left", against=("left", "right", "right")),
     ("against right", AGAINST)),
], ids=["wall not named", "room named once", "shelf resting on a wall", "post named once",
        "no shoulder on a post named twice"])
def test_the_same_piece_with_a_word_missing_is_found(make, found):
    where, rule = found
    assert said(make()) == [(f"yard chair {where}", rule)]


def test_a_shelf_that_names_its_wall_in_against_alone_stands_on_nothing():
    ctx = wall_shelf(against=("room",))
    assert said(ctx) == []  # one contact, on one side: right as far as it goes
    assert [f.item for f in Standing().run(ctx)] == ["yard chair stands on nothing"]


# --- depth is said, not judged ----------------------------------------------------------------


@pytest.mark.parametrize(("make", "depth"), [
    (lambda: held(CUBE, DEEP, y=-0.199), 0.199),
    (lambda: held(legged(0.15, 0.4, (-0.005, 0.0, 0.0, 0.0)), SLAB), 0.005),
    (lambda: held(CUBE, {"floor": np.concatenate([  # pushed 40 mm into a step 15 mm high
        box((-1.0, -0.1, -1.0), (1.0, 0.0, 1.0)), box((0.06, 0.0, -1.0), (1.0, 0.015, 1.0))])}), 0.015),
    (lambda: crossed_rods(0.0012), 0.0012),  # two ridges cross between the corners of both meshes
    (lambda: crossed_rods(0.003), 0.003),
    (lambda: over_an_edge(0.008), 0.008),
    (lambda: over_a_corner(0.004), 0.004),
    (lambda: on_pins(0.01), 0.01),
    (lambda: held(legged(0.15, 0.4), board_under(0.002), y=-0.0022), 0.0022),  # right through
    (lambda: held(legged(0.15, 0.4), board_under(0.006), y=-0.009), 0.009),
    (lambda: held(CUBE, board_under(0.02), y=-0.022), 0.022),
    (lambda: held(CUBE, SHELL_ROOM, y=-0.003), 0.003),
], ids=["cube", "one leg", "step", "rods", "rods deeper", "plank over an edge",
        "plank over a corner", "pins", "a rug", "a thicker rug", "a board", "a room of one shell"])
def test_how_deep_a_resting_piece_is_sunk_is_said_and_not_judged(make, depth):
    ctx = make()
    verdict = run_gate([Clearance()], ctx, None)
    assert verdict.status == "passed"
    (line,) = [x for x in verdict.coverage if "sunk" in x]
    assert line == (f"clearance: {HOST}: it is sunk {depth:.4f} into its host, which is said and "
                    "not judged")


def test_a_piece_that_is_not_sunk_has_no_depth_line():
    for y in (0.0, 0.0005, -0.0005):  # within the contact length either way
        assert not [x for x in Clearance().coverage(held(CUBE, SLAB, y=y)) if "sunk" in x]


@pytest.mark.parametrize(("top", "host"), [
    (CUBE, {"floor": sheet(0.5, True)}), (legged(0.15, 0.4), {"floor": SLAB["floor"][:2]})],
    ids=["cube in a plane", "chair in a slab's top face"])
def test_a_piece_sunk_in_an_open_mesh_is_unmeasured_not_passed(top, host):
    assert not is_closed(host["floor"])
    ctx = held(top, host, y=-0.003)
    assert said(ctx) == []
    (line,) = [x for x in Clearance().coverage(ctx) if isinstance(x, Unmeasured)]
    assert "a part of them is open" in line and line.endswith(HOST)
    assert run_gate([Clearance()], ctx, None).status == "partial"


# --- plants -----------------------------------------------------------------------------------


PLANTED = {
    "chair in a room": lambda: held(legged(0.15, 0.4), room(1.8)),
    "slab on a block": lambda: stacked(0.0),
    "chair on a rug and the floor": lambda: half_on_rug(
        1.8, rests_on="rug", against=("room",)),
    "slab on two blocks and a wall": fixed_to_wall,
}
TWICE = {
    "sofa at the wall": VALID["a sofa at the wall, both"],
    "plank on the wall": VALID["a plank leaned on the wall, both"],
    "slat": lambda: slat(rests_on="left", against=("left", "right", "right")),
}


@pytest.mark.parametrize("name", PLANTED)
@pytest.mark.parametrize(("core", "says", "rule"), [
    ("_carried", True, CARRIED), ("_carried", False, SIDE), ("_beside", False, SIDE)])
def test_each_rule_made_blind_stops_the_gate(name, core, says, rule, monkeypatch):
    ctx = PLANTED[name]()
    assert run_gate([Clearance()], ctx, None).status == "passed"
    monkeypatch.setattr(clearance, core, lambda *a, **k: says)
    with pytest.raises(BlindCheck, match=rf"\({rule} rule\)"):
        run_gate([Clearance()], ctx, None)


@pytest.mark.parametrize("name", TWICE)
def test_a_missing_second_contact_made_blind_stops_the_gate(name, monkeypatch):
    ctx = TWICE[name]()
    assert run_gate([Clearance()], ctx, None).status == "passed"
    monkeypatch.setattr(clearance, "_beside", lambda *a, **k: True)
    with pytest.raises(BlindCheck, match=rf"against \w+ \({AGAINST} rule\)"):
        run_gate([Clearance()], ctx, None)


def test_a_plant_changes_the_hosts_placement_and_no_other_of_its_piece():
    # a crate on a crate of the same piece: the wall must not be added to the upper one too
    crate = {"body": box((0.0, 0.0, 0.0), (0.2, 0.2, 0.2))}
    ctx = viewed(yard(at("host", "Block"), at("top", "Block", 0.0, 0.2, 0.0, rests_on="host"),
                      geometry={"kit:Block": PieceGeom("Block", crate)}), FINE)
    assert run_gate([Clearance()], ctx, None).status == "passed"
    for unit in units_of(ctx, CARRIED, SIDE):
        (plant,) = unit.candidates
        placed = plant.ctx.layouts["yard"].placements
        assert placed["top"].piece == "Block" != placed["host"].piece
        np.testing.assert_array_equal(plant.ctx.pieces["kit:Block"].parts["body"], crate["body"])


def test_a_wall_in_a_part_of_its_own_or_a_shell_of_its_own_reads_the_same():
    parts = ground(0.1)
    for host in (parts, {"floor": np.concatenate(list(parts.values()))}):
        assert said(held(CUBE, host)) == [(HOST, SIDE)]
        assert said(held(CUBE, host, **BOTH)) == []


def cord_on_strip(connector=True, **parts):
    """The cord, which `rests_on` the strip its plug is seated in, with `parts` in place of the
    strip's own."""
    ctx = plugged(connector=connector, plug_y=(0.03, 0.05))
    layout = ctx.layouts["yard"]
    cord = dataclasses.replace(layout.placements["cord"], rests_on="strip")
    layout = dataclasses.replace(layout, placements={**layout.placements, "cord": cord})
    pieces = {**ctx.pieces, "kit:Strip": PieceGeom("Strip", parts)} if parts else ctx.pieces
    return dataclasses.replace(ctx, layouts={"yard": layout}, pieces=pieces)


HOUSING = box((0, 0, 0), (0.4, 0.03, 0.05))


@pytest.mark.parametrize(("make"), [
    lambda: cord_on_strip(), lambda: cord_on_strip(connector=False),
    lambda: cord_on_strip(housing=HOUSING)], ids=["seated", "not seated", "a strip of one part"])
def test_a_cord_that_rests_on_the_strip_it_is_plugged_in_has_its_plants_caught(make):
    ctx = make()
    assert said(ctx) == []
    assert run_gate([Clearance()], ctx, None).status == "passed"


def against_a_step(into, named, connector=True):
    """The cord lies on the strip's housing and its plug stands `into` a block of it, the cord
    `rests_on` the piece `named`."""
    ctx = plugged(connector=connector, plug_y=(0.03, 0.05))
    strip = ctx.pieces["kit:Strip"].parts
    step = box((0.12 - into, 0.03, 0.0), (0.2, 0.06, 0.05))  # at 0 its face is flush with the plug's end
    strip = {**strip, "housing": np.concatenate([strip["housing"], step])}
    layout = ctx.layouts["yard"]
    cord = dataclasses.replace(layout.placements["cord"], rests_on=named)
    layout = dataclasses.replace(layout, placements={**layout.placements, "cord": cord})
    return dataclasses.replace(ctx, layouts={"yard": layout}, pieces={
        **ctx.pieces, "kit:Strip": PieceGeom("Strip", strip)})


@pytest.mark.parametrize("into", [0.0, 0.004], ids=["flush", "4 mm in"])
def test_a_plug_seated_in_the_host_is_no_touch_beside(into):
    # the seat of the plug is the connector's to judge
    assert said(against_a_step(into, "strip", connector=False)) == [("yard cord rests on strip", SIDE)]
    assert said(against_a_step(into, "strip")) == []


@pytest.mark.parametrize("into", [0.0, 0.004], ids=["flush", "4 mm in"])
def test_a_plug_that_touches_two_faces_is_not_sunk_where_no_contact_is_named(into):
    assert said(against_a_step(into, None)) == []


@pytest.mark.parametrize("named, item", [("strip", "yard cord rests on strip"), (None, "yard cord x strip")])
def test_a_plug_sunk_into_one_of_the_two_faces_it_touches_is_found(named, item):
    (found,) = Clearance().run(against_a_step(0.015, named))
    assert (found.item, found.rule) == (item, "plug depth")
    assert "share 0.0150 of depth" in found.detail


def test_a_neighbour_named_for_one_contact_beside_is_quiet():
    # flush with it over a whole face: one side, whatever the depth, which is said
    for x in (0.2, 0.15):
        block = {"kit:Block": PieceGeom("Block", {"body": box((0.0, 0.0, 0.0), (0.2, 0.2, 0.2))})}
        ctx = viewed(yard(at("a", "Block"), at("b", "Block", x, against=("a",)), geometry=block), FINE)
        assert said(ctx) == []
        (line,) = [s for s in Clearance().coverage(ctx) if "not how deep" in s]
        assert "yard b against a" in line


def test_the_against_rule_reads_the_naming_piece_wherever_it_is_listed():
    ctx = held(CUBE, room(0.1), **BOTH)
    layout = ctx.layouts["yard"]
    back = dict(reversed(layout.placements.items()))
    ctx = dataclasses.replace(ctx, layouts={"yard": dataclasses.replace(layout, placements=back)})
    assert said(ctx) == [] and {u.item for u in units_of(ctx)} == {HOST, "yard top against host"}


# --- the reading of the pushes, and of many triangles ----------------------------------------


def test_pushes_add_up_and_never_pull():
    def slope(deg, way=1.0):
        return [way * np.sin(np.radians(deg)), np.cos(np.radians(deg)), 0.0]

    push = clearance._push_up
    assert push(np.array([slope(60)])) == pytest.approx(np.cos(np.radians(60)))
    assert push(np.array([slope(60), slope(60, -1.0)])) == pytest.approx(1.0)
    assert push(np.array([slope(85), [-1.0, 0.0, 0.0]])) == pytest.approx(1.0)
    assert push(np.array([slope(85), [1.0, 0.0, 0.0]])) == pytest.approx(np.cos(np.radians(85)))
    assert push(np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])) == 0.0  # clamped between two walls
    assert push(np.array([[0.0, -1.0, 0.0]])) == 0.0


def test_the_push_nearest_to_up_is_no_less_than_any_other():
    rng = np.random.default_rng(3)
    for _ in range(60):
        normals = rng.normal(size=(rng.integers(1, 7), 3))
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        sums = np.concatenate([normals, (rng.exponential(size=(4000, len(normals)))
                                         * (rng.random((4000, len(normals))) < 0.6)) @ normals])
        long = np.linalg.norm(sums, axis=1)
        best = (sums[long > 0, 1] / long[long > 0]).max()
        got = clearance._push_up(normals)
        assert got >= max(best, 0.0) - 1e-9
        assert got <= max(best, 0.0) + 0.1  # it is one the faces can give


def test_work_grows_with_the_triangles_and_not_with_their_square(monkeypatch):
    # a finely cut board on a finely cut floor: four times the triangles may take four times the
    # pairs, with room for the edges, and never sixteen
    pairs = []
    heights = clearance.heights_over

    def counted(low, high):
        for chunk in heights(low, high):
            pairs[-1] += len(chunk[1])
            yield chunk

    monkeypatch.setattr(clearance, "heights_over", counted)
    monkeypatch.setattr(clearance, "ray_hits", lambda tris, points, ways: pytest.fail(
        "every triangle is tested against every ray"))
    for cuts in (2, 3):
        pairs.append(0)
        ctx = held({"seat": finely(CUBE["seat"], cuts)}, {"floor": finely(SLAB["floor"], cuts)},
                   y=-0.002)
        assert said(ctx) == []
    assert 0 < pairs[1] < 6 * pairs[0]


def test_the_way_out_is_read_at_each_place_and_not_for_the_piece():
    # a chair 9 mm in the floor by one leg, 3 mm in the wall by its seat: each place has its own answer
    ctx = legs_apart(0.003, **BOTH)
    scan = clearance._Scan(ctx)
    a, b = (scan.body(ctx.layouts["yard"], ctx.layouts["yard"].placements[p]) for p in ("top", "host"))
    shared = clearance._shared(a, b, 1e-7)
    assert clearance._beside(a, b, 0.001, 1e-7, shared)
    assert sorted({round(float(d), 4) for d in shared.depth}) == [0.002, 0.005, 0.009]
    (line,) = [x for x in Clearance().coverage(ctx) if "sunk" in x and "0.0090" in x]
    assert HOST in line


def test_a_push_on_a_steep_face_is_read_where_the_two_share_space():
    # the wedge 5 mm down lies on no wall of the groove: the two walls it is sunk in push it
    ctx = wedge_in_groove(0.005, **BOTH)
    scan = clearance._Scan(ctx)
    a, b = (scan.body(ctx.layouts["yard"], ctx.layouts["yard"].placements[p]) for p in ("top", "host"))
    shared = clearance._shared(a, b, 1e-7)
    assert not len(shared.depth) and clearance._beside(a, b, 0.001, 1e-7, shared)
    assert clearance._push_up(shared.pushes) == pytest.approx(1.0)
    assert np.abs(shared.pushes[:, 1]) == pytest.approx(np.cos(np.radians(70)))
    assert said(ctx) == []


def test_a_line_over_a_shared_edge_does_not_slip_out_between_two_small_triangles():
    # far from the origin the float rounding of a place is no small share of a triangle 0.1 mm wide
    cube = finely(box((-0.001, -0.001, -0.001), (0.001, 0.001, 0.001)), 4)
    top = cube[(cube[..., 1] == 0.001).all(axis=1)]
    under = (top + np.roll(top, 1, axis=1)).reshape(-1, 3) / 2 - [0.0, 0.0005, 0.0]
    under = under[(np.abs(under) < 0.00095).all(axis=1)]
    turned_by = np.array([[np.cos(0.3), 0, np.sin(0.3)], [0, 1, 0], [-np.sin(0.3), 0, np.cos(0.3)]])
    away = [614.263, 0.394, -905.018]
    solid = clearance._Solid(cube @ turned_by + away, "seat", True, solid=True)
    points = under @ turned_by + away
    assert np.isinf(solid.index.along(points, clearance.UP)).any()
    assert clearance._reach([solid], points, clearance.UP, 1e-7) == pytest.approx(0.0005, abs=1e-6)


def test_the_stuff_round_a_room_of_one_shell_goes_on_for_ever():
    room = clearance._Solid(SHELL_ROOM["floor"], "floor", True, solid=True)
    below, inside = [0.1, -0.5, 0.2], [0.1, 0.5, 0.2]
    far = clearance._reach([room], np.array([below, inside]), -clearance.UP, 1e-7)
    assert np.isinf(far[0]) and far[1] == 0.0


@pytest.mark.parametrize("sunk", [0.003, 0.008])
def test_the_face_a_panel_is_sunk_in_and_the_wall_it_only_touches_hold_it_together(sunk):
    ctx = held(*cleat(60), y=-sunk, **BOTH)
    scan = clearance._Scan(ctx)
    a, b = (scan.body(ctx.layouts["yard"], ctx.layouts["yard"].placements[p]) for p in ("top", "host"))
    assert clearance._push_up(clearance._shared(a, b, 1e-7).pushes) == pytest.approx(0.5, abs=0.01)
    assert said(ctx) == []
