"""A hung curtain's cloth, built in Blender for the bake's region test. Run it through `build.py`
beside it (`build_curtain`):

    blender --background --python curtain_build.py -- <out folder> <scene folder> <style.json>

One piece in the pack `curtain`: one panel of velvet hung in deep folds
(`core.upholstery.hung_cloth`), its hem on the floor. The rod and the rings are not built. The
layout `room` stands it alone. It tests whether the cloth's faces and edges each bake as one
region of their own; it is not a bar. glTF metres, X right, Y up, Z front (toward the room).

Sizes. The panel is a common ready-made size, 54 x 95 in (1.37 x 2.41 m; for one, the "54 in W x
95 in L" panels at https://homedepot.com/p/304949854). Sellers advise hanging 1.5 to 3 times the
window's width of cloth; this one is gathered to half its width at the rod, 2 times. The rest
are CHOICEs of that order, and none was picked so that a check passes.
"""

from pathlib import Path

from model_kit.blender import build, runner, upholstery
from model_kit.blender.export import export_pieces
from model_kit.core.manifest import Layout, LayoutPlacement, Listed, Recipe, View
from model_kit.core.sight import Sight, view_floor
from model_kit.core.units import load_style
from model_kit.core.writer import write_layout

# --- the cloth (metres) -------------------------------------------------------------------------
SIZES = {
    "cloth_width": 1.37,  # one 54 in panel, flat
    "drop": 2.41,  # its 95 in length, hem to rod
    "gathered_top": 0.685,  # gathered 2 times at the rod
    "gathered_hem": 0.80,  # CHOICE: the folds open a little toward the hem, as in the look
    "folds": 8,  # CHOICE: of the order of the 8 rings or grommets a 54 in panel carries
    "thick": 0.0015,  # CHOICE: an unlined velvet about 1.5 mm through, pile included (unmeasured)
    "seed": 1,
}

# --- how the cloth is seen ----------------------------------------------------------------------
NEAREST = 0.5
NEAREST_WHY = (
    "A curtain is seen nearest by a person drawing it by hand, about half a metre from it, an "
    "arm's length, as for the rolled arm. This is an estimate from that use, not a measured study.")
FARTHEST = 4.05
FARTHEST_WHY = ("Taken from the rolled arm's view: bar 07's room diagonal seen from a standing "
                "eye. This is an estimate from that use, to be confirmed.")
HIDDEN_WHY = "the hem stands on the floor, so its underside is never seen"

COLOURS = {"Velvet": (0.55, 0.38, 0.04)}  # CHOICE: the rolled arm's mustard yellow
PACK, LAYOUT = "curtain", "room"
SPACING = 2.0  # metres between pieces in the pack
SRC = ("A modelling choice for a test scene; the sizes are of a common ready-made panel (see "
       "test/fixtures/upholstery/curtain_build.py).")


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
    recipe = Recipe("assembly", "test/fixtures/upholstery/curtain_build.py")
    builder = build.PackBuilder(PACK, style.units_per_metre, out, SPACING,
                                crease_deg=style.crease_deg)
    root = build.piece("Curtain")
    upholstery.hung_cloth("cloth", root, mats["Velvet"], listed="c01", sight=sight, **SIZES)
    builder.register(root, origin="on the floor at the middle of the hem, at the back of its "
                     "folds; the room toward +z", recipe=recipe,
                     listed=[Listed("c01", "One velvet curtain panel hung in deep folds", SRC
                                    + " min_thickness is the cloth's thickness.",
                                    SIZES["thick"], None)],
                     done="One velvet curtain panel in deep folds, its hem on the floor.",
                     size_class="piece", kind="decor", snap="free", view=view)
    pack = builder.finish(["Curtain"])
    export_pieces(pack, scene, pieces=["Curtain"])
    layout = Layout(name=LAYOUT, frame="gltf", placements={
        "curtain": LayoutPlacement("curtain", PACK, "Curtain", (0.0, 0.0, 0.0),
                                   (0.0, 0.0, 0.0, 1.0))}, stands={})
    (scene / "layouts").mkdir(parents=True, exist_ok=True)
    write_layout(layout, scene / "layouts" / f"{LAYOUT}.json")
    runner.done()


if __name__ == "__main__":
    main()
