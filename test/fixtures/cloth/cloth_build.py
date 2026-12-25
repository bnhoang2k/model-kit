"""The cloth-goods proving scene, built in Blender. Run it through `build.py` beside it:

    blender --background --python cloth_build.py -- <out folder> <scene folder> <style.json>

One piece, `cloth:Seat`: a block arm and a seat base standing on the floor, a box seat cushion
with piping on the base, a knife-edge pillow with piping lying on the cushion, and a woven throw
draped over the arm by the cloth simulation, with a knotted fringe on both short ends. It proves
the makers of `model_kit.blender.cloth` pass the gate together; it is not a bar (no measured
product stands behind it). Every size is a CHOICE, read loosely from a lounge armchair: an arm
0.62 m high, a seat base 0.30 m high, a 0.56 m cushion. glTF metres, X right, Y up, Z front.
"""

from pathlib import Path

from model_kit.blender import build, cloth, runner
from model_kit.blender.export import export_pieces
from model_kit.core import cloth as cut
from model_kit.core.manifest import Layout, LayoutPlacement, Listed, Recipe, View
from model_kit.core.sight import Sight, view_floor
from model_kit.core.units import load_style
from model_kit.core.writer import write_layout

PACK, PIECE, LAYOUT = "cloth", "Seat", "room"
MM = 0.001
SRC = "CHOICE: a proving scene for the cloth makers, sized loosely on a lounge armchair."

ARM = (-0.07, 0.07, 0.0, 0.62, -0.40, 0.40)       # x0 x1 y0 y1 z0 z1
ARM_ROUND = 0.02  # the arm board's top edges are rounded, as an armchair's are
BASE = (0.07, 0.75, 0.0, 0.30, -0.36, 0.36)
CUSHION = {"width": 0.56, "depth": 0.56, "height": 0.10, "corner": 0.04, "crown": 0.015,
           "crown_bottom": 0.012, "pinch": 0.008, "piping": 1.5 * MM}
CUSHION_X = 0.43   # its centre: 5 cm clear of the arm's inside face past its bulge and piping
PILLOW = {"width": 0.40, "height": 0.40, "thick": 0.12, "waist": 0.02, "corner": 0.025,
          "piping": 1.5 * MM}
THROW = {"size": (0.80, 0.40), "thickness": 12 * MM, "cell": 0.01, "frames": 90}
THROW_X = -0.19    # the sheet's centre: 0.52 m falls outside the arm, 0.14 m inside
TASSEL = {"length": 0.06, "thick": 4 * MM, "knot": 8 * MM, "pitch": 12 * MM}

VIEW = View(1.08, "CHOICE: the study-room armchair's nearest camera, 1.08 m, the first consumer",
            farthest_m=3.0, farthest_why="CHOICE: across a small room")


def main():
    out, scene, style_path = (Path(a) for a in runner.script_args())
    style = load_style(style_path)
    build.reset()
    mats = build.slots({"Wood": (0.45, 0.30, 0.18), "Canvas": (0.80, 0.72, 0.58),
                        "Pipe": (0.70, 0.62, 0.48), "Blue": (0.25, 0.35, 0.50),
                        "Wool": (0.55, 0.22, 0.10), "Yarn": (0.75, 0.45, 0.20)})
    build.selftest_axes()
    root = build.piece(PIECE)
    sight = Sight(view_floor(VIEW, style.units_per_metre), style.crease_deg)
    print(f"EYE limit {sight.gap * 1000:.3f} mm at {VIEW.nearest_m} m")

    props = lambda row: {"listed": row, "group": row, "shape": "box"}
    arm = build.slab("arm", *ARM, mats["Wood"], root, r=ARM_ROUND,
                     seg=cut.facets(ARM_ROUND, 90.0, sight), props=props("c01"))
    base = build.slab("base", *BASE, mats["Wood"], root, crisp=True, props=props("c02"))

    seat = cloth.box_cushion("cushion", root, {"face": mats["Canvas"], "band": mats["Canvas"],
                                               "piping": mats["Pipe"]},
                             **CUSHION, sight=sight, pose=cut.pose((CUSHION_X, BASE[3], 0.0)),
                             listed="c03", on="base")
    top = BASE[3] + CUSHION["crown_bottom"] + CUSHION["height"] + CUSHION["crown"]
    cloth.knife_pillow("pillow", root, {"face": mats["Blue"], "piping": mats["Blue"]},
                                **PILLOW, sight=sight,
                                pose=cut.pose((CUSHION_X, top + PILLOW["thick"] / 2, 0.0),
                                              yaw_deg=20.0),
                                listed="c04", on="cushion")

    hold_x = (ARM[0] - THROW_X + 0.02, ARM[1] - THROW_X - 0.02)  # the arm's top, 2 cm in
    throw = cloth.drape("throw", root, mats["Wool"], size=THROW["size"],
                        thickness=THROW["thickness"], cell=THROW["cell"],
                        pose=cut.pose((THROW_X, ARM[3], 0.0)),
                        colliders=[arm, base, seat],
                        hold=cloth.Hold(hold_x, (-1.0, 1.0)), sight=sight,
                        frames=THROW["frames"], listed="c05", on="arm")
    print(f"DRAPE {throw.seconds:.1f} s, {throw.levels} smoothing levels, underside "
          f"{throw.under * 1000:.2f} mm, top {throw.over * 1000:.2f} mm")
    _, count = cloth.fringe("fringe", throw, mats["Yarn"], edges=("s0", "s1"), sight=sight,
                            **TASSEL)
    print(f"FRINGE {count} tassels")

    rows = [
        Listed("c01", "A block arm standing on the floor", SRC + " min_thickness is its width.",
               0.14, None),
        Listed("c02", "A seat base standing on the floor against the arm",
               SRC + " min_thickness is its height.", 0.30, None),
        Listed("c03", "A box seat cushion with piping along both seams, lying on the base",
               SRC + " The cord is sewn into the seams, so it is held with the cushion. "
               "min_thickness is the cord's diameter.", 2 * CUSHION["piping"], None),
        Listed("c04", "A knife-edge pillow with piping, lying flat on the cushion",
               SRC + " min_thickness is the cord's diameter.", 2 * PILLOW["piping"], None),
        Listed("c05", "A folded wool throw draped over the arm, with a knotted fringe on both "
               "short ends", SRC + " Cloth is held over the arm by its own tension and friction, "
               "not by resting on one patch, so the row is bonded (the bearing rule is for rigid "
               "parts). min_thickness is a tassel's thickness.", TASSEL["thick"], None,
               held="bonded"),
    ]
    builder = build.PackBuilder(PACK, style.units_per_metre, out, 3.0, crease_deg=style.crease_deg)
    builder.register(root, origin="the floor under the arm's middle, front toward +z",
                     recipe=Recipe("assembly", "test/fixtures/cloth/cloth_build.py"),
                     listed=rows, done="A block arm and seat base with a piped box cushion, a "
                     "piped knife-edge pillow and a fringed wool throw draped over the arm.",
                     size_class="piece", kind="seat", snap="free", view=VIEW)
    pack = builder.finish([PIECE])
    export_pieces(pack, scene, pieces=[PIECE])
    layout = Layout(name=LAYOUT, frame="gltf",
                    placements={"seat": LayoutPlacement("seat", PACK, PIECE, (0.0, 0.0, 0.0),
                                                        (0.0, 0.0, 0.0, 1.0))},
                    stands={})
    (scene / "layouts").mkdir(parents=True, exist_ok=True)
    write_layout(layout, scene / "layouts" / f"{LAYOUT}.json")
    runner.done()


main()
