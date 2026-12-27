"""The rolled-arm proving scene, built in Blender. Run it through `build.py` beside it:

    blender --background --python upholstery_build.py -- <out folder> <scene folder> <style.json>

Two pieces in the pack `upholstery`: `Arm`, one upholstered chair arm with a padded roll along its
top and down its front, piped where the roll meets the outside panel; and `Floor`, a plain slab it
stands on. The layout `room` stands the arm on the floor. It tests whether a sewn cloth piece
whose roll bends two ways at the nose bakes clean; it is not a bar. glTF metres, X right, Y up,
Z front.

Sizes. The chair is the 1stDibs listing "Vintage 1950s British wingback armchair upholstered in
quality yellow textile" (the page below): height 100 cm, width 80 cm, depth 89 cm, seat height
45 cm. It gives no arm sizes. Each arm size below is
a CHOICE read from the look the owner picked, against the chair's height (about 3.8 picture
pixels per centimetre near the arm's front); each says how it was read.

https://www.1stdibs.com/furniture/seating/wingback-chairs/vintage-1950s-british-wingback-armchair-upholstered-quality-yellow-textile/id-f_31696472

The prediction, written before any bake. Outside panel, roll and inside panel: three disks; cord:
one tube; back end, foot and the two cord ends: four unseen, because both cameras stand in front
and the foot and the cord's low end face the floor. The line should read `disk 3; tube 1;
unseen 4`. No fallback.

The roll's stretch, measured before any bake: the roll alone, at these sizes and faceted for
0.5 m, unwrapped by the bake's own call (`bpy.ops.uv.unwrap`, angle based, fill holes, correct
aspect, margin 0) with every face counted as seen. Its largest UV area per world area over its
smallest is 2.433. The bake's limit is `SMART_STRETCH`, 1 / cos 66 degrees = 2.459. The roll is
under it by 1 %, so no stretch fallback is expected, by a thin margin.

What happened, written after the bakes. The first bake, at a stage `texels_per_m` of 128, printed
`disk 2; fallback: the disk unwrap has stretch 1; tube 1; unseen 4`: the roll fell back. The
stretch above was measured on the roll's quads; the bake reads the exported triangles, whose area
spread is 2.515, over the limit. The bake now judges stretch by length (UV length per world
length along each triangle's edges, and in every direction across a triangle one shipped texel
high or more), so an unwrap that keeps angles is held to the limit and not to its square root.
The roll reads 1.6487 by that rule, and the next bake printed the predicted line, `disk 3; tube 1;
unseen 4`, with no fallback. `seam-jump`, which now counts the lamp's real direction, found
nothing.

The density. The stage's `texels_per_m` is divided by the view's nearest distance (0.5 m), so 128
gave the arm 256 shipped texels a metre, a texel 3.9 mm wide. At 128, `lightmap-density` found the
arm's light still changing with density: loss 0.0001191 over noise 7.146e-05. No smooth bevel on
the arm is narrower than a texel. Its narrowest smooth part is the cord, 4 mm across, and the
finding stays with the cord left off (loss 0.0001047 over noise 7.148e-05). With the
floor cut 0.1 m past the arm it is found as well: loss 0.0001089 over noise 6.049e-05. So, as `AGENTS.md`
step 6 says, the density was doubled and the arm baked again: the stage's `texels_per_m` is 256,
512 shipped texels a metre. That number is the check's answer, not a guess. At 256 the gate on the
whole scene passes.
"""

from pathlib import Path

from model_kit.blender import build, runner, upholstery
from model_kit.blender.export import export_pieces
from model_kit.core.manifest import Layout, LayoutPlacement, Listed, Recipe, View
from model_kit.core.sight import Sight, view_floor
from model_kit.core.units import load_style
from model_kit.core.writer import write_layout

# --- the arm (metres) ---------------------------------------------------------------------------
LENGTH = 0.76  # CHOICE: the roll runs about 0.85 of the chair's side, from the wing's back edge to
# the arm's front: 0.85 x 0.89 m
HEIGHT_BACK = 0.37  # CHOICE: the crown at the back end stands 131 px over the arm's foot, against
# 377 px for the chair's 1.00 m: 0.35 m as drawn. The back corner is farther from the eye than the
# front, so it is drawn smaller; 0.37 m allows about 6 % for that, a judgement and not a measure
HEIGHT_FRONT = 0.44  # CHOICE: the crown at the front stands 167 px over the arm's foot, against
# 377 px for the chair's 1.00 m
THICK = 0.10  # CHOICE: the seat between the arms reads about 0.60 m of the chair's 0.80 m width
# once the chair's turn to the eye is undone, leaving about 0.10 m across each arm
ROLL = 0.055  # CHOICE: the roll reads about 0.09 m deep from its crown to the piping; a round
# roll that passes the panel by OVERHANG is that deep, ROLL x (1 + sin 43 degrees), at 0.055 m
OVERHANG = 0.015  # CHOICE: the roll stands proud of the outside panel by about 5 px at the back end
NOSE = 0.135  # CHOICE: the crown turns from level to plumb over about 51 px of height at the front
LEAN_DEG = 12.0  # CHOICE: the outside panel's front edge leans out toward its top by 12 degrees in
# the look, its back edge by 15. The front edge's reading is taken: the chair's width runs near
# level across the eye there, so its slope reads the lean; the back edge lies farther round the
# chair's turn from the eye, so its slope mixes the lean with that turn
PIPING = 0.002  # CHOICE: the piping reads as a line about 1.5 px wide, a cord about 4 mm across

# --- the floor (metres) -------------------------------------------------------------------------
FLOOR_T = 0.05  # CHOICE: it only needs a top to stand on
REACH = 0.18  # how far out the arm's top reaches from its inside foot (x 0): typed in, rounded from
# the built arm's 0.1802 m; it only places the slab's edge, so the slab does not follow the arm
# CHOICE: the slab reaches 0.1 m past the arm all round. The arm is what the bake is judged on, and
# the slab takes a share of the light map's texels by its size: at 0.45 m it took most of them, and the
# bake cost 970 s of processor time, not 406 s
FLOOR = (-REACH - 0.1, 0.1, -FLOOR_T, 0.0, -0.1, LENGTH + 0.1)  # x0 x1 y0 y1 z0 z1

# --- how the arm is seen ------------------------------------------------------------------------
NEAREST = 0.5
NEAREST_WHY = (
    "A chair's arm is seen nearest by the person sitting in the chair: a hand rests on it and the "
    "eye is about half a metre from it, an arm's length, as for a person who reaches for a "
    "piece. This is an estimate from that use, not a measured study.")
FARTHEST = 4.05
FARTHEST_WHY = (
    "Taken from bar 07's room, whose floor diagonal seen from a standing eye (1.6 m up) in one "
    "corner is 4.05 m; a chair's first users are rooms like it. This is an estimate from that "
    "use, to be confirmed.")
HIDDEN_WHY = "the piece stands on the floor, so its underside is never seen"
# The stage (stage.json): one soft area light, 1 m square, above and in front of the arm; two
# cameras in front of it, one off the outside and one off the inside, each 0.5 m (NEAREST) from
# the arm's nearest point; 256 texels per metre, the density `lightmap-density` asked for (see
# the docstring), and bar 08's 256 samples.

COLOURS = {
    "Fabric": (0.55, 0.38, 0.04),  # CHOICE: the mustard yellow of the look, in flat colour
    "Pipe": (0.40, 0.27, 0.03),  # CHOICE: the piping a shade darker, as in the look
    "Floor": (0.30, 0.30, 0.30),  # CHOICE: a mid-grey floor: a shadow shows on it, light does too
}
PACK, LAYOUT = "upholstery", "room"
SPACING = 2.0  # metres between pieces in the pack
SRC = ("A modelling choice for a proving scene; the sizes are read from a measured chair (see "
       "test/fixtures/upholstery/upholstery_build.py).")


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
    print(f"EYE limit {sight.gap * 1000:.3f} mm at {NEAREST} m")

    arm = build.piece("Arm")
    upholstery.rolled_arm("arm", arm, {"face": mats["Fabric"], "band": mats["Fabric"],
                                       "piping": mats["Pipe"]},
                          listed="a01", length=LENGTH, height_back=HEIGHT_BACK,
                          height_front=HEIGHT_FRONT, thick=THICK, nose=NOSE, roll=ROLL,
                          overhang=OVERHANG, lean_deg=LEAN_DEG, sight=sight, piping=PIPING)
    floor = build.piece("Floor")
    build.slab("floor", *FLOOR, mats["Floor"], floor, crisp=True,
               props={"listed": "f01", "group": "floor", "shape": "box"})

    recipe = Recipe("assembly", "test/fixtures/upholstery/upholstery_build.py")
    builder = build.PackBuilder(PACK, style.units_per_metre, out, SPACING,
                                crease_deg=style.crease_deg)
    builder.register(arm, origin="on the floor at the arm's back end, where its inside panel "
                     "meets the floor; front toward +z, outside toward -x", recipe=recipe,
                     listed=[Listed("a01", "An upholstered rolled arm: two flat panels and a "
                                    "padded roll over its top and down its front, piped in the "
                                    "notch under the roll", SRC + " The cord is sewn into the "
                                    "seam, so it is held with the arm. min_thickness is the "
                                    "cord's diameter.", 2 * PIPING, None)],
                     done="One upholstered chair arm, leaning out from its foot, with a padded "
                     "roll along its top and down its front and piping under the roll.",
                     size_class="piece", kind="seat", snap="free", view=view)
    builder.register(floor, origin="the floor's top face (y 0), under the arm's back end",
                     recipe=recipe,
                     listed=[Listed("f01", "Floor, a plain slab under and round the arm",
                                    SRC + " min_thickness is the slab.", FLOOR_T, None)],
                     done="A plain grey slab under the arm.", size_class="piece", kind="floor",
                     snap="free", hosts=["floor"], view=view)
    names = ["Arm", "Floor"]
    pack = builder.finish(names)
    export_pieces(pack, scene, pieces=names)
    layout = Layout(name=LAYOUT, frame="gltf", placements={
        "floor": LayoutPlacement("floor", PACK, "Floor", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
        "arm": LayoutPlacement("arm", PACK, "Arm", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0),
                               rests_on="floor")}, stands={})
    (scene / "layouts").mkdir(parents=True, exist_ok=True)
    write_layout(layout, scene / "layouts" / f"{LAYOUT}.json")
    runner.done()


if __name__ == "__main__":
    main()
