"""The `grained` scene for `test_bake_normals.py`, built in Blender (not a test file):

    blender --background --python grained_build.py -- <out> <scene> <style.json> <materials.json>

One flat slab, 1 m across, in pack `grained`, layout `plot`, carrying oak with a wood-grain
pattern, so the pack's .glb has a `normalTexture`. Every size is the fixture's CHOICE: the planks
are 0.1 m wide and the tile 0.5 m, so a plank seam is a groove several shipped texels apart at the
stage's density, where the light map can see what the normal picture does to the light.
"""

from pathlib import Path

from model_kit.blender import build, runner
from model_kit.blender.export import export_pieces
from model_kit.core.manifest import (
    Layout,
    LayoutPlacement,
    Listed,
    Recipe,
    View,
    load_materials,
)
from model_kit.core.units import load_style
from model_kit.core.writer import write_layout

PACK, PIECE, LAYOUT = "grained", "Board", "plot"
SRC = "CHOICE: a proving scene for the bake's normals, a flat 1 m slab."
SLAB = (-0.5, 0.5, -0.05, 0.0, -0.5, 0.5)  # CHOICE: 1 m across, 5 cm thick
VIEW = View(1.0, "a test piece, seen from arm's length")


def main():
    out, scene, style_path, table_path = (Path(a) for a in runner.script_args())
    style = load_style(style_path)
    table = load_materials(table_path)
    build.reset()
    mats = build.materials(table)
    root = build.piece(PIECE)
    slab = build.slab("slab", *SLAB, mats["oak"], root, crisp=True,
                      props={"listed": "s01", "group": "s01", "shape": "box"})
    build.uv_box(slab, style.units_per_metre)
    builder = build.PackBuilder(PACK, style.units_per_metre, out, 3.0,
                                crease_deg=style.crease_deg, materials=table)
    builder.register(root, origin="the floor under the middle", view=VIEW,
                     recipe=Recipe("assembly", "test/blender/grained_build.py"),
                     listed=[Listed("s01", "A slab of patterned oak", SRC, 0.05, None)],
                     done="A 1 m slab of patterned oak.", size_class="piece", kind="box",
                     snap="free")
    pack = builder.finish([PIECE])
    export_pieces(pack, scene, pieces=[PIECE])
    layout = Layout(name=LAYOUT, frame="gltf", stands={}, placements={
        "slab": LayoutPlacement("slab", PACK, PIECE, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))})
    (scene / "layouts").mkdir(parents=True, exist_ok=True)
    write_layout(layout, scene / "layouts" / f"{LAYOUT}.json")
    runner.done()


main()
