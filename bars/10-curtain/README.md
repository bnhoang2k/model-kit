# Bar 10: the curtain bar

Two floor-length panels hung by rings on a rod, over a wall and a floor, lit by one soft area
light and baked. It shows hung cloth (`core.upholstery.hung_cloth`) held by real hardware. Copy it
when a piece hangs from rings on a rod.

## Reads as

A tan wall 3.05 m wide and 2.74 m high on a dark brown floor 2.25 m deep, 2.13 m clear of the
wall. A dark bronze rod 2.11 m long and 0.04 m across lies in three brackets 0.146 m deep, its
axis 2.55 m up, with a round end piece on each end. A ring sits at each side edge of a panel and
between each two folds, and carries a small clip on a short hook, so the cloth's top stands close
under the rod. The right
panel is a heavy mustard velvet with a soft sheen, in six open, uneven folds, 0.56 m across at the
rod and 0.73 m at the hem. The left is a pale warm-white sheer in seven folds, 0.56 m at the rod
and 0.59 m at the hem, which throws a soft grey shade where the velvet throws a dark one. Each
panel is 2.49 m long, its hem 1 cm above the floor. The folds are shallow: you see into each
trough.

## Fits

A comparison bar for hung cloth with a real hold (rings on a rod, clips that pinch, brackets fixed
to a wall), for a piece placed `on` a rest mount of a wall (`receiver`), for a row of small
hanging parts (15 rings, 15 clips), and for a `full` bake under a soft area light with a cloth
that transmits light (`Sheer`) beside one with a sheen (`MustardVelvet`).

## Wrong for

- Cloth that drapes, bunches or lies on something: the maker gives a folded sheet only.
- What a curtain shows beyond a plain folded sheet. The cloth has no pleated heading above the
  rings, no break or puddle at the floor, no knots or soft billows, and its folds run straight
  down, so it looks stiffer than a real curtain.
- A window: the wall has no opening, and the sheer has no light behind it, only the room's light
  in front of it.
- How a curtain hangs, seen from close: the cloth's top edge is level from clip to clip, where a real
  one sags a little.
- A lined curtain: the maker takes one sheet.
- A hard light (a small point, a sun): the stage has one soft area light.
- Judging how closely the browser matches Blender on the sheer: the browser's sheer cloth gets
  lighter with distance (item 6 under "What still differs from the pictures").

## What is in the folder

- `bar.json`, `materials.json` (five materials, each with a `why`), `style.json` (1 unit per
  metre, as bar 08), `curtain.pack.json`, `curtain.glb`.
- `curtain_build.py` builds the pieces and the layout. `build.py` runs it and installs the result:
  `MODEL_KIT_BLENDER=/path/to/blender uv run python bars/10-curtain/build.py`, from the repository
  root.
- `stage.json`: the stage file the bake reads.
- `scene/`: the saved scene the gate reads, with its bake in `scene/bake/`. It does not ship in
  the wheel. The `.png` copy of the bake's picture is ignored by git; `model-kit bake-web
  bars/10-curtain/scene` writes it again.
- `sheet.png`: `Curtain` beside the lamp of bar 05 at five views.

## Parts

- `Room`: `floor` and `wall` (`on` the floor). `wall` publishes the rest mount `rod_wall` at the
  middle bracket's plate.
- `Curtain`: `bracket_l`, `bracket_m`, `bracket_r`; `rod`; `finial_l`, `finial_r`; for each panel
  `ring_<h|s>NN` and `clip_<h|s>NN` (7 heavy, 8 sheer), `cloth_heavy` and `cloth_sheer`; on each
  bracket `screw_<l|m|r>_top` and `screw_<l|m|r>_low`.
- Layout `wall`: placements `room` and `curtain` (`on` the mount `rod_wall`).

## How each part is held

Each hold below is in the geometry, and each part's row in the pack says the same.

- The brackets are fixed to the wall: each plate lies flat against it. They are the piece's
  anchors (`hosts`). The layout places the whole piece `on` the wall's mount through the middle
  bracket (`receiver` reads that touch).
- Two screw heads lie on each bracket's plate, one above the arm and one below (`on` the bracket,
  `bonded`). The shank inside the plate and the wall is not built.
- The rod rests on the floor of a cradle on each bracket (`rests_on` all three). The cradle's two
  lips clear the rod by 1 mm, so they hold it from rolling and touch nothing.
- An end piece is fixed to the end of the rod (`bonded`). Its neck is the rod's own section, and
  its face lies on the rod's end face. Its head is wider than a ring's bore.
- A ring hangs on the rod (`on` the rod): the flat at the top of its bore lies on the flat at the
  top of the rod.
- A clip hangs from its ring (`on` the ring, `bonded`): its hook is a 1.5 mm wire bent into an eye
  round the ring's foot, which lies on the flat at the bottom of the ring's bore, and it runs
  straight down to the clip (at a side edge at most 1 mm out of plumb). A hook through an eye is a
  joint the checks cannot read, so the row is bonded.
- A clip pinches the cloth. Its two jaw plates stand a quarter of the eye's gap (`sight.gap`) off
  the cloth's two faces and its bridge off the cloth's top edge (`cloth.PIPING_CLEAR_OF_EYE`):
  under what the eye sees and inside the contact length, so the cloth touches the clip as far as
  the eye can tell. Each end of the clip is cut square to its jaws, as a sheet-steel clip's ends
  are: each corner slides in along the cloth, so a clip at a side edge stays inside that edge
  (every edge between an end and a jaw or the bridge, on all 15 clips, reads 90 degrees to within
  0.1).
- A panel is held by all its clips together (`rests_on`, `bonded`): it hangs by that pinch, not
  by resting on one patch.

## The materials

Every value is a look choice judged in the pictures, except that `Sheer` copies bar 08's record.
None was fitted to a check or to the browser. The velvet is the owner's pick from three versions
on the armchair, which takes the same record.

| Material | Used by | What it sets |
| --- | --- | --- |
| `MustardVelvet` | `cloth_heavy` | a `brushed_pile` pattern (a fine nap under faint 0.08 m patches) whose mean colour is [0.55, 0.26, 0.0033], `metal` 0, a `sheen` of [0.9, 0.54, 0.008] at roughness 0.5 |
| `Sheer` | `cloth_sheer` | bar 08's values: a pale base, roughness 0.5, `transmission` 0.8 |
| `PaintedMetal` | rod, end pieces, brackets, rings, clips | a dark bronze paint (`metal` 0, as bar 08's `DarkMetal`), roughness 0.4 |
| `RoomWall` | `wall` | a warm tan matt paint, lighter than the velvet |
| `RoomFloor` | `floor` | a dark brown, plain, no grain |

## Sizes

One scale is published for each thing; every proportion else is read from the pictures the owner
chose (and marked `CHOICE` in `curtain_build.py`).

| Size | Value | Source |
| --- | --- | --- |
| Panel drop | 98 in = 2.489 m | "Length 98 in" on the MAJGULL (heavy) and TERESIA (sheer) pages, IKEA US |
| Fullness | 1.8 (heavy), 2 (sheer) | TERESIA, "Good to know": "multiply the rod/track width by 1.5 for a full look, or 2 for an extra full look" |
| Hem above the floor | 0.01 m | B&Q: floor-length curtains sit "1-2cm above the floor"; the drop is measured "subtract 1cm" |
| Rod length | 83 in = 2.108 m, with 3 brackets | HUGAD, "47-83 in", 3 brackets for 55 to 83 in |
| Bracket | 4 1/4 in wide, 1 in high, 5 3/4 in long | BETYDLIG; read here as the plate's height, the arm's width and the projection (the page does not say which is which) |
| Room | 3.048 m wide, 2.134 m deep | as bar 07 (the least a habitable room may be) |

Read from the pictures: a panel's gathered width at the rod is 0.56 m (about 0.27 of the rod's
length), so its cloth is 1.0 m (heavy) and 1.12 m (sheer) wide; 6 and 7 folds; the heavy cloth
opens to 1.3 times its top width at the hem and the sheer to 1.05. From the picture with the
window (a sheer pair on a rod): the rod is 0.04 m across, about 0.019 of its length (HUGAD's
1 1/8 in rod is thinner than this reading and was not used).

Choices: the ring's bore is 1 cm wider than the rod. That is 5 mm all round only if centred: a
ring hangs, touching the rod at the top. The SYRLIG page's own ring size was not used. The end
pieces are 0.06 m across, with a chamfer at the far end (6 mm long, down to a 22 mm radius). The
hook drops 12 mm and the clip covers up to 10 mm (7 to 9.3 mm with its ends cut square). The cloth's thickness (1.5 mm heavy, 0.5 mm sheer),
the clip's 0.8 mm sheet, the wall's 9 ft, the rod's axis 0.12 m off the wall and the colours are
choices too.

The seeds are 7 (heavy) and 12 (sheer). Of seeds 1 to 12, seed 7 gives the most uneven crest
spacing, and the heavy cloth takes it. On the sheer, seeds 6 and 7 each give one crest so flat
that a clip there has no fold to sit on (the `detail` check pointed it out). Seed 12 is the most
uneven of the rest.

`view.nearest_m` is 0.5 m: a person who walks up to the curtain and draws it by hand, an arm's
length. It is an estimate from use. `view.farthest_m` is 4.05 m: the room's corner-to-corner
diagonal with a standing eye, as bar 07, so the farthest any point of the room can be from an eye
in it.

The build is at 1 unit per metre.

## The bake

Bake after a build (a build replaces `scene/`): `uv run model-kit bake bars/10-curtain/scene
--stage bars/10-curtain/stage.json`. Add `--replace` to bake over an existing bake.

The stage is `full` mode with one area light 2.4 by 1.2 m, 2.2 m up and 2.0 m in front of the
wall, aimed down toward it, and thirteen cameras. Density is `texels_per_m` 128 (a texel is 7.8 mm),
raised once from 64 (the start value of bars 07 and 08) because at 64 `lightmap-density` named the
curtain at 256 samples (a loss over noise of 1.174 in an earlier bake; under 1 passes). `samples` is 256, for the grain a person sees on the wall beside the sheer's
shade, not for a check (at 128 samples the wall read speckled there on a graphics card). The
light, cameras and density are choices: a wide soft light gives each shade a soft edge.

A face that no camera sees is `unseen` and gets one texel, which reads dark. So the cameras stand
in front of each panel and beside each one, and each looks at the middle of a panel (x, 1.25 m,
0.1 m) or straight ahead, never at a fold; the last four look at a panel's outer edge. The three far cameras stand past the room's open side
(the floor ends 2.13 m out from the wall), at the `view.farthest_m` limit. The other ten stand
where a person stands. No camera is nearer to a cloth than `view.nearest_m` or farther from the
wall than `view.farthest_m`. The eye height is 1.4 m for `near` and `near_sheer` and 1.6 m for
the rest. Every position is a choice:

| Camera | Stands | Reason |
| --- | --- | --- |
| `near` | in front of the heavy panel, 0.7 m from the wall (about 0.6 m from the cloth) | reading the velvet's folds close up |
| `near_sheer` | the same in front of the sheer | the same for the sheer |
| `far` | the middle of the wall, 4.05 m out, past the open side | the whole wall at the farthest view |
| `far_heavy`, `far_sheer` | in front of each panel, 4.05 m out, past the open side | the same, square to the cloth |
| `left_of_sheer`, `right_of_sheer` | 0.75 m to each side of the sheer's middle, 0.7 m from the wall | a person at the panel's side, who sees the fold sides that face that way |
| `left_of_heavy`, `right_of_heavy` | 0.75 m to each side of the heavy's middle | the same for the velvet |
| `edge_of_sheer`, `edge_of_heavy` | before each panel's outer edge, 1.2 m from the wall | a person who looks past the clip at the side edge, which stands out under the rod, into the fold behind it |
| `end_of_sheer`, `end_of_heavy` | beside each outer end, 0.4 m from the wall | a person who looks along the wall at the back of the cloth between the last trough and the side edge |

0.75 m is a choice: it is past the panel's edge (0.28 to 0.37 m from its middle), so the person
looks along the cloth.

A layer bakes at white and strength 1. The pictures below show it at strength 50, an exposure
judged by eye so the wall reads tan (a `--lights` file `{"key": {"color": [1, 1, 1], "strength":
50}}`).

`scene/bake/` holds `wall.glb`, `bake.json` and the layer picture `key.exr` (and its `.png` copy,
ignored by git). Of the lines the bake prints, these say where to look; none is a pass:

```
CUT proposed 231 polygons, kept 14
SEE ring added 395 polygons beside seen ones, 84 more by aimed rays, 110 held against another part kept out; unseen 10244 of 22348 polygons
STRIPS curtain: 157 bands, 3 stretched, 178 widened
STRIPS curtain: not laid: curtain/bracket_l: an island of 12 polygons is thin, is no band, and cannot be widened (its hull is 54.1 by 83.4 px, the strip 6.0)
PICTURE key.exr 4512993 bytes (1674 px square)
```

The `not laid` line prints twice for each of the three brackets;
`seam-jump` still reads those islands and finds nothing.

How many room-facing triangles of each cloth no stage camera sees (`unseen`: each cloth's
room-facing triangles whose three UV corners are equal), counted from the bake's UV set:

| Cloth | Room-facing triangles | Unseen | Share of its room-facing area |
| --- | --- | --- | --- |
| `cloth_sheer` | 2208 | 97 | 4.1 % |
| `cloth_heavy` | 3712 | 13 | 0.3 % |

The unseen triangles are steep fold sides that face away from all thirteen places.

## Light behind each panel

Two readings: how much baked light reaches the wall and the floor behind each panel, the heavy
against the sheer. They are readings, never a pass. Method: from `scene/bake/key.exr` and the
lightmap UV in `wall.glb`, the mean luminance of the picture over points on the wall's front face
(x across each cloth's full width, y 0.3 to 2.3 m) and on the floor's top face (the same x, z
from the wall to the cloth's nearest point, 0.044 m). The open wall and floor between the panels
(x -0.305 to 0.235) are the control. The values are irradiance over pi for a light at strength 1
(`bake.json` `units`), so they scale with the light.

| Behind | Wall, mean | Wall, share of open wall | Floor, mean | Floor, share of open floor |
| --- | --- | --- | --- | --- |
| the sheer panel | 0.00570 | 0.38 | 0.00253 | 0.30 |
| the open gap | 0.01499 | 1 | 0.00839 | 1 |
| the heavy panel | 0.00178 | 0.12 | 0.00042 | 0.05 |

The wall behind the sheer gets about three times the light of the wall behind the heavy panel, and
the floor about six times. Most of the heavy panel's light comes in round its edges: 0.1 m or
more inside them the wall's mean is 0.00024, under 2 % of the open wall. The velvet's colour does
not change these readings: they count the light the cloth stops, not its colour. The sheer's
`transmission` is 0.8; why it passes the share it does was not tested.

## Compared with Blender

`--compare` renders the existing bake in Blender and in three.js and does not rewrite it. With the
`--lights` file above and `--compare-size 1000 --compare-samples 128` it printed, one number per
camera:

```
COMPARE renderer: ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device (LLVM 10.0.0) (0x0000C0DE)), SwiftShader driver)
COMPARE note: light 'key' (area) has no live stand-in in the browser; live pieces get no light from it
COMPARE light maps: 46 of 46 baked parts
near 0.0679 (covered in both 100.0%, in only one 0.0%)
far 0.0276 (covered in both 47.0%, in only one 0.2%)
near_sheer 0.0731 (covered in both 100.0%, in only one 0.0%)
far_sheer 0.0323 (covered in both 47.0%, in only one 0.2%)
far_heavy 0.0289 (covered in both 47.0%, in only one 0.2%)
left_of_sheer 0.0360 (covered in both 98.9%, in only one 0.0%)
right_of_sheer 0.0407 (covered in both 77.7%, in only one 0.1%)
left_of_heavy 0.0379 (covered in both 77.7%, in only one 0.1%)
right_of_heavy 0.0335 (covered in both 98.9%, in only one 0.0%)
edge_of_sheer 0.0250 (covered in both 72.8%, in only one 0.1%)
edge_of_heavy 0.0305 (covered in both 72.8%, in only one 0.1%)
end_of_sheer 0.0213 (covered in both 66.6%, in only one 0.2%)
end_of_heavy 0.0208 (covered in both 66.6%, in only one 0.2%)
```

A graphics card (`--compare-gpu`) gave the same thirteen numbers to within 0.0002, and the browser
pictures described here were drawn on one. Each number says where to look and is never a pass. Seen
in the pictures:

- No wide dark bar or black patch shows on either cloth from the thirteen places. Thin lines do show
  in the browser, 1 to 3 pixels wide, along the edges of folds: a dark one down the velvet's last
  fold from `near`, where Blender draws a pale one, and fainter ones on the sheer from
  `near_sheer`. From `right_of_sheer` the sheer's far edge has a thin broken pale line. Their
  cause was not traced.
- The velvet is darker and more saturated in the browser than in Blender, and the hardware lacks
  the soft highlight Blender draws along the rod: a light map carries no highlight, and the area
  light has no live stand-in in the browser.
- In the browser the wall's shade beside the sheer is speckled and its edge is wavy
  (`left_of_sheer`, `right_of_sheer`), where Blender's edge is smooth under its grain. The velvet's
  shade has a smooth edge in both.
- Blender's grain on the sheer is Cycles noise on a thin transmitting cloth under an area light;
  it falls with more samples or a denoise.
- At the command's own size (320 px) the default software renderer leaves a few faint dashes on the
  sheer from `far`, which a graphics card does not draw. They are never a reason to change the cloth.

## The rod and the rings, with the baked light

From 0.8 m in the browser (on a graphics card, 1000 by 714 pixels) the rod is one even dark band
that darkens toward its top and bottom edges and beside each ring. No seam or blotch shows on the
rod, the rings or the clips.

## What still differs from the pictures

1. The sheer reads grey and grainy (Blender), or changes with distance (browser, item 6), not the
   pale glowing white of the picture: it has no light behind it, and no window.
2. The folds still run straight down, with no pleated heading at the rings and no billow at the
   hem.
3. The heavy velvet is the owner's pick and reads as a deep mustard next to the picture. Its
   orange in the folds is the light bouncing inside them, as in Blender. Its nap shows close up.
4. The rod's and end pieces' thickness are rough reads. In the picture with the window the bare rod
   is about 7 px across and 385 px long (0.018), close to the bar's 0.019. That picture looks at
   the rod from a slant, which shortens its length, so the real rod may be thinner than the bar's.
5. No floor break or puddle, no knots.
6. In the browser the sheer gets lighter with distance. three.js blurs what shows through a rough
   see-through cloth by a number of pixels, not a distance in metres, so from far (where the panel
   is only about 120 px wide) the blur takes in the bright wall beside the cloth's shade
   ("`bake --compare`" in REFERENCE.md states the limit). Neither the cloth's record nor the stage
   is at fault, so neither was changed. Mean luminance of the sheer's middle (x -0.80 to -0.50 m, y
   1.15 to 1.45 m) and of the open wall at the same height (x -0.20 to 0 m), seen square on,
   with the light above at strength 50 (the browser at 800 px on a graphics card):

   | Distance from the wall | 0.7 m | 1.5 m | 2.5 m | 4.05 m |
   | --- | --- | --- | --- | --- |
   | the sheer's middle, Blender | 0.226 | 0.224 | 0.222 | 0.222 |
   | the sheer's middle, browser | 0.156 | 0.157 | 0.182 | 0.212 |
   | the open wall, Blender | not in view | 0.278 | 0.278 | 0.278 |
   | the open wall, browser | not in view | 0.270 | 0.270 | 0.270 |

   So from near the browser's sheer is darker than Blender's, and from far it is close to it. At
   4.05 m it also changes with the picture's size: 0.228 at 400 px, 0.212 at 800 px and 0.177 at
   1600 px. The software renderer reads within 0.002 of the card.

## Gate

The shape checks read `passed` on the built scene (`--checks
floaters,receiver,standing,bearing,detail,coplanar,topology,done,sides,no-fallback,clearance`).
The whole gate (`uv run model-kit gate bars/10-curtain/scene`, no allow file) on the baked scene
reads `passed`, with no finding and no unmeasured line.

`lightmap-density` records, in `scene/bake/bake.json`, the noise, the error and the loss over
noise (under 1 passes). The loss over noise is 0.57 for `curtain` and 0.10 for `room`.
