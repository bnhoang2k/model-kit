"""The materials proving scene, built in Blender. Run it through `build.py` beside it:

    blender --background --python materials_build.py -- <out folder> <scene folder> <style.json> \
        <materials.json>

Two pieces in pack `materials`. `Shelf` is four parts that stand on the floor side by side: a plank
of oak with a painted wood-grain pattern, a block of clear-coated lacquer with a tinted specular, a
bar of brushed steel (anisotropy), and a piped cushion whose face and band are one table material
(`twill`, with a sheen) and whose piping is another (`cord`). `Floor` is a plain slab. Layout
`room` places `Shelf` twice and `Floor` once. It is a fixture for the checks `material-export` and
`pattern-blank`, not a bar (no measured product stands behind it): every size is a CHOICE, read
loosely from small household objects. glTF metres, X right, Y up, Z front.

The pattern's tile is 0.06 x 0.03 m at 1000 px per metre (a 60 x 30 picture) with two planks of
0.015 m, the smallest tile that keeps an inner plank edge to hold the wrap against. A pixel is
1 mm, a third of the 3 mm grain spacing, so a grain line shows. The tile's sides are not binary
fractions, so `1 / tile_m` (the texture transform's scale) is a number float32 must round. The
plank is 0.14 m deep and the piece is seen from 1 m, where the eye's limit is 0.29 mm: the picture
is coarser than the eye, a test value chosen to exercise the field, not a look.
"""

from pathlib import Path

from model_kit.blender import build, cloth, runner
from model_kit.blender.export import export_pieces
from model_kit.core import cloth as cut
from model_kit.core.manifest import (
    Layout,
    LayoutPlacement,
    Listed,
    Recipe,
    View,
    load_materials,
)
from model_kit.core.sight import Sight, view_floor
from model_kit.core.units import load_style
from model_kit.core.writer import write_layout

PACK, SHELF, FLOOR, LAYOUT = "materials", "Shelf", "Floor", "room"
SRC = "CHOICE: a proving scene for the material checks, sized loosely on small household objects."

PLANK = (-0.40, 0.00, 0.0, 0.03, -0.07, 0.07)     # x0 x1 y0 y1 z0 z1
BLOCK = (0.06, 0.16, 0.0, 0.10, -0.05, 0.05)
BAR = (0.22, 0.26, 0.0, 0.04, -0.15, 0.15)
CUSHION = {"width": 0.20, "depth": 0.20, "height": 0.05, "corner": 0.03, "crown": 0.008,
           "crown_bottom": 0.006, "pinch": 0.005, "piping": 0.0015}
CUSHION_X = 0.43   # its centre: 0.07 m clear of the bar
SLAB = (-1.0, 1.0, -0.05, 0.0, -1.0, 1.0)         # the floor: 2 m square, 5 cm thick

VIEW = View(1.0, "a test piece, seen from arm's length", farthest_m=3.0,
            farthest_why="CHOICE: across a small room")


def main():
    out, scene, style_path, table_path = (Path(a) for a in runner.script_args())
    style = load_style(style_path)
    table = load_materials(table_path)
    build.reset()
    plain = build.slots({"Tile": (0.55, 0.55, 0.5)})
    mats = build.materials(table)
    build.selftest_axes()
    sight = Sight(view_floor(VIEW, style.units_per_metre), style.crease_deg)

    props = lambda row: {"listed": row, "group": row, "shape": "box"}
    shelf = build.piece(SHELF)
    plank = build.slab("plank", *PLANK, mats["oak"], shelf, crisp=True, props=props("m01"))
    build.uv_box(plank, style.units_per_metre)
    build.slab("block", *BLOCK, mats["lacquer"], shelf, crisp=True, props=props("m02"))
    build.slab("bar", *BAR, mats["steel"], shelf, crisp=True, props=props("m03"))
    cloth.box_cushion("cushion", shelf, {"face": mats["twill"], "band": mats["twill"],
                                         "piping": mats["cord"]},
                      **CUSHION, sight=sight, pose=cut.pose((CUSHION_X, 0.0, 0.0)),
                      listed="m04")
    floor = build.piece(FLOOR)
    build.slab("slab", *SLAB, plain["Tile"], floor, crisp=True, props=props("f01"))

    shelf_rows = [
        Listed("m01", "A plank of oak lying on the floor", SRC + " min_thickness is its height.",
               0.03, None),
        Listed("m02", "A block of red lacquer standing on the floor",
               SRC + " min_thickness is its width.", 0.10, None),
        Listed("m03", "A bar of brushed steel lying on the floor",
               SRC + " min_thickness is its height.", 0.04, None),
        Listed("m04", "A piped cushion lying on the floor",
               SRC + " The cord is sewn into the seams, so it is held with the cushion. "
               "min_thickness is the cord's diameter.", 2 * CUSHION["piping"], None),
    ]
    builder = build.PackBuilder(PACK, style.units_per_metre, out, 3.0,
                                crease_deg=style.crease_deg, materials=table)
    builder.register(shelf, origin="the floor under the middle, front toward +z",
                     recipe=Recipe("assembly", "test/fixtures/materials/materials_build.py"),
                     listed=shelf_rows, done="A patterned oak plank, a clear-coated block, a "
                     "brushed steel bar and a piped cushion, side by side.",
                     size_class="piece", kind="box", snap="free", view=VIEW)
    builder.register(floor, origin="the floor's top face, under the middle",
                     recipe=Recipe("assembly", "test/fixtures/materials/materials_build.py"),
                     listed=[Listed("f01", "A slab for the floor", SRC + " min_thickness is its "
                                    "height.", 0.05, None)],
                     done="A 2 m square slab.", size_class="piece", kind="box", snap="free",
                     view=VIEW)
    pack = builder.finish([SHELF, FLOOR])
    export_pieces(pack, scene, pieces=[SHELF, FLOOR])
    still = (0.0, 0.0, 0.0, 1.0)
    layout = Layout(name=LAYOUT, frame="gltf", stands={}, placements={
        "floor": LayoutPlacement("floor", PACK, FLOOR, (0.0, 0.0, 0.0), still),
        "shelf_a": LayoutPlacement("shelf_a", PACK, SHELF, (0.0, 0.0, -0.3), still,
                                   rests_on="floor"),
        "shelf_b": LayoutPlacement("shelf_b", PACK, SHELF, (0.0, 0.0, 0.3), still,
                                   rests_on="floor")})
    (scene / "layouts").mkdir(parents=True, exist_ok=True)
    write_layout(layout, scene / "layouts" / f"{LAYOUT}.json")
    runner.done()


main()
