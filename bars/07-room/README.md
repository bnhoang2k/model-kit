# Bar 07: a small room with a floor lamp, baked

The reference for a walled room built as a kit layout and baked at a scale other than 1 unit per
metre (0.747, a scale other than 1 on purpose, so the bake's scale factor is exercised; bar 03
uses the same 0.747). A floor lamp piece carries its own light into the
room: the bulb sits inside a round cloth ball shade, and its light shines through
the bulb's glass and the cloth, its glow parts. A chair stands on the floor, and a plain column
stands in for a person who moves (a `live` placement, left out of the bake).

The room is the smallest habitable room a residential code allows. The lamp, the chair and the
figure are generic: their sizes come from published sheets, not their designs. Everything the
sources do not publish is a modelling choice, listed below.

## Reads as

A small room seen through its open front: a brown wooden floor and three warm grey walls 2.13 m
high, no ceiling. In the back left corner stands a floor lamp 1.44 m tall, a dark round base and a
thin pole under an off-white cloth ball 0.38 m across; a globe bulb sits on a socket at the
pole's top, inside the ball. Beside it stands a plain light grey chair facing the open side, and in the right
half a blue-grey column 1.75 m tall stands in for a person.

## Fits

A walled room built as a kit layout at a scale other than 1 and baked: a lamp piece that carries
its own light into the room, whose bulb shines through its glow parts, still furniture resting on
the floor, and a live placement the bake leaves out.

## Wrong for

- A room with a ceiling, a door or a window opening. The fourth wall is open, and the window is
  only an area light in the stage file.
- More than one look of the light (the stage has no `looks`) and lit work areas (no
  `work_areas`).
- A character: the figure is a plain column. The lamp has no switch, cord or plug.

## What is in the folder

- `bar.json`: the bar's record, with the four source links and a pointer to the choices below.
- `room_build.py`: builds the four pieces in Blender (`room:Shell`, `room:FloorLamp`,
  `room:Chair`, `room:Figure`) and writes the layout `room` into the scene. Every length is
  written in metres and turned into pack units once, by the style's `units_per_metre`.
- `build.py`: runs it, installs the result and bakes `stage.json`
  (`MODEL_KIT_BLENDER=/path/to/blender uv run python bars/07-room/build.py`, from the repository
  root).
- `style.json`: bar 05's style at 0.747 units per metre.
- `stage.json`: the light bake (see "Light bake").
- `room.pack.json` and `room.glb`: the pack and its packed file.
- `scene/`: the saved scene the gate reads (`uv run model-kit gate bars/07-room/scene`), with its
  bake in `scene/bake/`. Its `layouts/room.json` places the shell at the origin and the lamp,
  the chair and the figure `rests_on` it.
- `sheet.png`: `FloorLamp` beside bar 05's lamp at one scale, with the 1 m post.

## The pieces

| Piece | Parts | Notes |
| --- | --- | --- |
| `Shell` | floor, wall_back, wall_left, wall_right | The floor's top is y 0; the walls stand on it. The open side faces +z, toward the cameras. |
| `FloorLamp` (the bar) | base, pole, shade, socket, bulb | One light, `bulb`: a point at the centre of the bulb's globe, `part` `bulb`, `glow` `bulb` and `shade`. |
| `Chair` | leg_fl, leg_fr, leg_bl, leg_br, seat, back | The seat `rests_on` the four legs. |
| `Figure` | body | A column; the placement `figure` is `live`. |

How each part is held: the walls are `on` the floor; the lamp's pole is `on` the base, the shade
and the socket are `on` the pole (the shade by its ring round the tube, the socket screwed onto a
nipple at the pole's top) and the bulb is `on` the socket, all in rows held `bonded` (built in, clamped or screwed), so the
rest and sink rules of `bearing` do not apply to them; the seat rule still does. The chair's seat
rests across its four legs (`rests`), and its back is bonded to the seat. The pole, the shade, the
socket and the bulb are one group (`head`): the socket is wider than the shade's hole and the bulb
sits inside the ball, so they come away together. `bearing`'s seat rule prints not-applicable for
the shade: it meets the pole only round its hole, a band with no face in the contact plane.

## The modelling choices

Published sizes: a room at least 70 sq ft and 7 ft in any horizontal dimension, a ceiling at
least 7 ft high, glazing at least 8 percent of the floor (the 2015 Minnesota Residential Code, as
the Minneapolis guide quotes it); a floor lamp 144 cm tall with a 36 cm base and a round
sewn polyester shade 38 cm across, one E27 globe bulb recommended (a floor lamp's product page); a chair 31 1/2 in tall with a seat
15 3/4 x 14 5/8 in at 17 3/4 in (a chair's product page); men's average height 68.9 in (CDC
FastStats). These are not published, so each is a choice:

| Choice | Value | Reason |
| --- | --- | --- |
| Room plan | 10 ft wide, 7 ft deep inside (3.048 x 2.134 m) | The code's least dimension, 7 ft, as the depth, and 70 sq ft over it as the width: the smallest room the code allows. |
| Walls | 0.114 m thick, 2.134 m high | The height is the code's least ceiling height (no ceiling is built). A wood-stud wall with plasterboard on both sides is about 4.5 in thick; no source was opened for it. |
| Floor slab | 0.10 m thick | It only gives the room a top to stand on; its underside is never seen. |
| Lamp base | a disc 25 mm tall | The page's base is an open tube ring 36 cm across; a disc of that size stands for it. The height is not published. |
| Lamp pole | 20 mm across | Not published. |
| Lamp shade | a smooth ball, 2 mm cloth, a hole 20 mm across for the pole | The page gives a round sewn shade 38 cm across, so the ball is 38 cm tall too; its ruffles are not drawn. The cloth's thickness is not published. The hole is as wide as the 20 mm tube, so the cloth touches the pole all round; a real hole may be looser. `crossings` reads the hole's wall on the pole as contact. |
| Socket | 40 mm across, 40 mm tall, on a nipple 10 mm across and 10 mm tall at the pole's top | The socket's size is not published. The nipple is M10 x 1.0, a lamp-building size (https://grandbrass.com/nipples-fully-threaded-pipe/fully-threaded-pipe/metric-threaded-nipples/), and the M of a metric thread is its outer diameter in mm (https://en.wikipedia.org/wiki/ISO_metric_screw_thread). Its 10 mm height is a choice. |
| Bulb | a 27 mm neck, 25 mm long, under a 60 mm globe centred in the ball | E27 names a 27 mm screw base; the globe's size is not published. The pole's height is set so the globe's centre is the ball's centre. |
| Chair legs | 25 mm square, straight under the seat's corners | Not published. The published 18 1/8 x 21 1/4 in footprint takes in the legs' splay and the back's rake; this generic chair has neither. |
| Seat and back | 20 mm thick; the back stands on the seat's rear edge up to 31 1/2 in | Not published. |
| Figure | a column 0.36 m across | A stand-in for a moving character, about as wide as a man's shoulders, not a body. |
| Colours | warm grey walls (luminance 0.42), a brown floor (0.22), an off-white shade | A near-white room cannot show lamp light; the `TONE` lines below give each surface. |
| Places | lamp at (-1.15, -0.70) m, chair at (-0.55, -0.45) m, figure at (0.65, 0.10) m | The lamp in the back left corner, its ball 0.184 m off the left wall and 0.177 m off the back wall (measured from these values); the chair beside it, facing the open side; the figure clear of both. |
| Eye height | 1.6 m | About 0.15 m under the top of the 1.75 m figure's head; it sets the farthest distance and the far camera. |
| `view.nearest_m` | 0.5 m for the four pieces | An estimate from use, not a measured study: a person in the room looks at a piece from about an arm's length when they reach for the lamp's switch, pull out the chair, stand at a wall or beside another person. To be confirmed. |
| `view.farthest_m` | 4.05 m for the four pieces | An estimate from use, to be confirmed: everything in the room lies within its diagonal, so a standing eye (1.6 m up) in one corner sees the far floor corner across the 3.048 x 2.134 m floor 4.05 m away. |

## Light bake

`stage.json` (version 2) bakes the `room` layout's light into `scene/bake/` in `indirect` mode
(light that bounced at least once), at 256 samples, seed 1. `build.py` runs the bake after it
installs the scene, so a build replaces the bake. The layers:

- `sky`: a hemisphere light, its sky half.
- `window`: an area light in the plane of the open side, standing in for a window in the room's
  fourth wall. It is 0.721 m square, 8 percent of the floor (the code's least glazing), its centre
  1.3 m up (a choice), aimed at the middle of the floor.
- `lamp`: the lamp piece's own light, `lamp.bulb`. The stage file only gives it a layer
  (`piece_lights`); the light is written on the piece, at the centre of the bulb's globe, which
  the build computes from its own sizes.

The bulb and the shade are the light's glow parts. The point lies inside the bulb's globe, so the
bulb must be one, or its glass would block its own light; the ball encloses the bulb, so without it the
bulb would light nothing. In the bake a glow part neither shadows nor receives its own light; it
still shadows the sky and the window. `live` is `["figure"]`: the figure is left out of the bake.

Scale. The layout is at 0.747 units per metre, so the bake multiplies the point and area lights'
strength by 0.747 squared: `bake.json` records 0.558 for `lamp.bulb` and `window`, and 1 for the
hemisphere.

The density is 64 texels per metre (`texels_per_m`), so a piece seen from 0.5 m gets 128 in the
shipped picture. Two placements bake at their own density (`placement_texels_per_m`), each raised
by doubling where the gate named it:

- The chair bakes at 128. At 64, `lightmap-density` named it (`window` layer: error 0.0002426,
  noise 0.0001546, loss 0.0002023, loss over noise 1.31).
- The lamp bakes at 256. At 64 the gate read `partial`: `seam-jump` could not read 20 of the
  ball's 184 seam edges (an island too thin for a bilinear read inside it); at 128 it could not
  read 2. At 256 it reads them all.

The bulb and the socket sit inside the ball, where no camera sees them, so they are `unseen` and
get no lightmap. The cameras: `near` 0.5 m from the ball's centre (`view.nearest_m`); `far` 4.05 m
from the foot of the back wall (`view.farthest_m`), outside the open side at eye height.

The pictures are 1000 pixels square (the islands packed at 2000 and shipped at half), three
layers, 5.7 MB in all (`bake.json` and the three `.exr`). One recorded `model-kit bake --replace`
run on the machine that baked it: 71 s. The whole-scene gate took 100 s.

`model-kit bake` prints one `TONE` line per still surface. They printed:

```
TONE lamp/bulb Glass.001 base [0.900, 0.900, 0.880] luminance 0.899 (factor)
TONE lamp/shade Cloth.001 base [0.800, 0.760, 0.660] luminance 0.761 (factor)
TONE chair/back Plastic.002 base [0.550, 0.550, 0.530] luminance 0.549 (factor)
TONE chair/leg_bl Plastic.002 base [0.550, 0.550, 0.530] luminance 0.549 (factor)
TONE chair/leg_br Plastic.002 base [0.550, 0.550, 0.530] luminance 0.549 (factor)
TONE chair/leg_fl Plastic.002 base [0.550, 0.550, 0.530] luminance 0.549 (factor)
TONE chair/leg_fr Plastic.002 base [0.550, 0.550, 0.530] luminance 0.549 (factor)
TONE chair/seat Plastic.002 base [0.550, 0.550, 0.530] luminance 0.549 (factor)
TONE shell/wall_back Plaster base [0.450, 0.420, 0.380] luminance 0.423 (factor)
TONE shell/wall_left Plaster base [0.450, 0.420, 0.380] luminance 0.423 (factor)
TONE shell/wall_right Plaster base [0.450, 0.420, 0.380] luminance 0.423 (factor)
TONE shell/floor Wood base [0.300, 0.200, 0.120] luminance 0.215 (factor)
TONE lamp/base Metal.001 base [0.100, 0.100, 0.110] luminance 0.101 (factor)
TONE lamp/pole Metal.001 base [0.100, 0.100, 0.110] luminance 0.101 (factor)
TONE lamp/socket Metal.001 base [0.100, 0.100, 0.110] luminance 0.101 (factor)
```

`uv run --extra browser model-kit bake bars/07-room/scene --stage bars/07-room/stage.json
--compare` compares the existing bake with three.js light and does not rewrite it. With every
layer at white, strength 1, it printed (each number is the mean sRGB difference, 0 to 1, between
Blender and three.js, over the pixels both renders cover):

```
COMPARE renderer: ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device (LLVM 10.0.0) (0x0000C0DE)), SwiftShader driver)
COMPARE note: light 'window' (area) has no live stand-in in the browser; live pieces get no light from it
COMPARE light maps: 13 of 13 baked parts
near 0.0844 (covered in both 100.0%, in only one 0.0%)
far 0.0890 (covered in both 96.7%, in only one 0.0%)
```

At strength 1 the sky outweighs the lamp (the lamp picture's mean is about 4 percent of the
sky's), so the lamp's light is hard to see in those pictures. Lit by the lamp alone (sky and
window at strength 0, the lamp in [1, 0.8, 0.5] at strength 30, through `--lights`), the far pictures
show the bulb lighting the back left corner's walls and floor through the shade, and the chair and
the figure casting shadows in the Blender render. The shade itself reads dark there: a glow part
receives none of its own light, and its display strength is a look's `glow`, which these lights
leave at 0. Those numbers were near 0.0107 and far 0.0264.

Each number says where to look. It is never a pass, and no check reads it.

## Gate

`uv run model-kit gate bars/07-room/scene` reads `passed` on the whole scene, after the bake, with
no allow file. Every check that reads the bake measured it: no coverage line says a seam was
not read.
