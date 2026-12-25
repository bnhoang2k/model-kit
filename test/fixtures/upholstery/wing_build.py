"""Two wing backs, built in Blender for the bake's region test. Run it through `build.py` beside
it (`build_wings`):

    blender --background --python wing_build.py -- <out folder> <scene folder> <style.json>

Two pieces in the pack `wings`, each one upholstered wing back (`core.upholstery.wing_back`): a
front panel, a rear panel, a band round the edge and a cord on the front seam. `Shallow` turns
its wings forward by half a right angle, and its large top corners run back over the bends, as the
look the owner picked shows; `Square` turns them a full right angle, its corners on the straight
wings. The layout `room` stands them side by side, apart. It tests whether a wing back's panels,
band and cord each bake as one region of their own shape; it is not a bar. glTF metres, X right,
Y up, Z front.

Sizes. They are of the order of the measured chair the rolled arm's sizes come from (the 1stDibs
wingback in `upholstery_build.py`: height 100 cm, width 80 cm, depth 89 cm, seat height 45 cm).
The bar sets its own sizes later; each size here is a CHOICE of that order, and none was picked
so that a check passes.
"""

from pathlib import Path

from model_kit.blender import build, runner, upholstery
from model_kit.blender.export import export_pieces
from model_kit.core.manifest import Layout, LayoutPlacement, Listed, Recipe, View
from model_kit.core.sight import Sight, view_floor
from model_kit.core.units import load_style
from model_kit.core.writer import write_layout

# --- the backs (metres) -------------------------------------------------------------------------
COMMON = {
    "height": 0.62,  # CHOICE: from the foot, under the seat cushion near 0.35 m, to the chair's
    # top at 1.00 m, less the lean
    "thick": 0.10,  # CHOICE: a padded back about a tenth of a metre through
    "lean_deg": 12.0,  # CHOICE: a lounge chair's recline, of the order the look shows
    "crown": 0.02,  # CHOICE: the padding stands about 2 cm proud of the seam
    "piping": 0.002,  # the rolled arm's cord, about 4 mm across
}
SHAPES = {
    # CHOICE: the look's wings sweep forward in a shallow wrap, with large top corners on short
    # wings, so the corners run back over the bends; the back spans about the chair's 0.80 m
    "Shallow": {**COMMON, "width_top": 0.92, "width_foot": 0.80, "wing": 0.12,
                "wing_radius": 0.18, "wing_deg": 45.0, "corner": 0.15},
    # CHOICE: wings turned a full right angle, about 0.4 of the chair's 0.89 m depth deep (the
    # bend alone reaches 0.26 m), with small top corners on the straight wings
    "Square": {**COMMON, "width_top": 1.10, "width_foot": 0.90, "wing": 0.35,
               "wing_radius": 0.14, "wing_deg": 90.0, "corner": 0.08},
}
APART = 1.2  # CHOICE: the backs stand this far apart in x, centre to centre, clear of each other

# --- how a back is seen -------------------------------------------------------------------------
NEAREST = 0.5
NEAREST_WHY = (
    "A chair's back is seen nearest by a person beside the chair, a hand on its wing or its top, "
    "about half a metre from it, an arm's length, as for the rolled arm. This is an estimate "
    "from that use, not a measured study.")
FARTHEST = 4.05
FARTHEST_WHY = ("Taken from the rolled arm's view: bar 07's room diagonal seen from a standing "
                "eye. This is an estimate from that use, to be confirmed.")
HIDDEN_WHY = "the back stands on its foot, so its underside is never seen"

COLOURS = {
    "Fabric": (0.55, 0.38, 0.04),  # CHOICE: the rolled arm's mustard yellow
    "Pipe": (0.40, 0.27, 0.03),  # CHOICE: the rolled arm's piping, a shade darker
}
PACK, LAYOUT = "wings", "room"
SPACING = 2.0  # metres between pieces in the pack
SRC = ("A modelling choice for a test scene; the sizes are of the order of a measured chair "
       "(see test/fixtures/upholstery/wing_build.py).")


def main():
    out, scene, style_path = (Path(a) for a in runner.script_args())
    style = load_style(style_path)
    if style.units_per_metre != 1.0:
        raise ValueError("this build lays out metres: the style must say 1 unit per metre")
    build.reset()
    mats = build.slots(COLOURS)
    build.selftest_axes()
    view = View(NEAREST, NEAREST_WHY, hidden=("bottom",), hidden_why=HIDDEN_WHY,
                farthest_m=FARTHEST, farthest_why=FARTHEST_WHY)
    sight = Sight(view_floor(view, style.units_per_metre), style.crease_deg)
    recipe = Recipe("assembly", "test/fixtures/upholstery/wing_build.py")
    builder = build.PackBuilder(PACK, style.units_per_metre, out, SPACING,
                                crease_deg=style.crease_deg)
    for name, sizes in SHAPES.items():
        root = build.piece(name)
        upholstery.wing_back("back", root, {"face": mats["Fabric"], "band": mats["Fabric"],
                                            "piping": mats["Pipe"]},
                             listed="b01", sight=sight, **sizes)
        builder.register(root, origin="on the foot at the middle of the rear face; the sitter "
                         "toward +z", recipe=recipe,
                         listed=[Listed("b01", "An upholstered wing back: a front and a rear "
                                        "panel bent forward into wings, a band round the edge "
                                        "and a cord on the front seam", SRC + " The cord is "
                                        "sewn into the seam, so it is held with the back. "
                                        "min_thickness is the cord's diameter.",
                                        2 * sizes["piping"], None)],
                         done="One upholstered wing back, its wings bent forward, piped on the "
                         "front seam.", size_class="piece", kind="seat", snap="free", view=view)
    pack = builder.finish(list(SHAPES))
    export_pieces(pack, scene, pieces=list(SHAPES))
    layout = Layout(name=LAYOUT, frame="gltf", placements={
        name.lower(): LayoutPlacement(name.lower(), PACK, name,
                                      ((i - 0.5) * APART, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
        for i, name in enumerate(SHAPES)}, stands={})
    (scene / "layouts").mkdir(parents=True, exist_ok=True)
    write_layout(layout, scene / "layouts" / f"{LAYOUT}.json")
    runner.done()


if __name__ == "__main__":
    main()
