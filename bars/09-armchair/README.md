# Bar 09: the armchair bar

An upholstered wing-back lounge chair in mustard velvet on oak legs, standing on a floor in front of
a wall, lit by one soft area light and baked. It shows soft parts built from the upholstery makers
that sit on each other (a loose cushion on a rail, a pillow on the cushion and the back, a wing back
on a lower back), piping cords, and a patterned wood finish along a turned leg. It is the bar to
copy for an upholstered seat.

## Reads as

An upholstered wing-back lounge chair 0.83 m wide, 0.84 m deep and 0.96 m high. Its cover is a deep
golden mustard velvet with a soft sheen; the piping cords on the cushion, the pillow, the arms and
the back are a shade darker. Four round oak legs, a warm mid oak with a fine darker grain along
their length, taper to the foot and splay
out, the back ones raking backward. They carry a boxed seat rail. Two slim rolled arms run the whole
side, from the back to a flat padded front with a cord round it, each narrowing from its roll to a
thin foot. A loose box cushion
with a full crown rests on the rail between the arms and stands out past their fronts. A plump
knife-edge pillow stands on the cushion and leans on the wing back, whose edges turn gently forward.
The chair stands on a dark brown floor, 0.91 m in front of a tan wall. One wide soft light stands in
front of the chair, to its left and above, so the chair's left side and the cushion's top are lit
and its shade falls behind it and to its right.

## Fits

A comparison bar for upholstered furniture: soft parts that rest on each other and on a rail,
piping cords, a velvet with a sheen and a `brushed_pile` pattern, a `wood_grain` pattern laid along a turned leg, and a baked
scene in `full` mode under one soft area light, seen by stage cameras from every side a person
walks round the chair.

## Wrong for

- A piece that must pass the gate: this bar does not. `lightmap-density` and `seam-jump` name its
  piping cords' light. It is kept as the bar for the upholstered shape and its holds (see "Gate").
- A sculpted or scrolled arm front, or sculpted wing edges: the makers cut one flat pad that
  narrows straight to its foot, and one trapezoid bent into wings (`armchair_build.py`, "Maker
  limits").
- A tufted, buttoned or channelled back.
- How a piping cord ends, seen from close: each open cord is rounded over to a small flat tip (at the
  wing's lower corner, the arm's rear and the arm's foot), where an upholsterer tucks it into the seam.
- A velvet stroked one way, or a fabric weave: the velvet's nap and patches are a picture that
  repeats every 0.5 m, and they do not change with the side one looks from.
- Judging the velvet's sheen in a browser: three.js takes the sheen's energy from the base and
  draws no lamp highlight on it, so the velvet reads darker and more saturated there than in
  Blender (see "Compared with Blender").
- A browser view from an eye below 1.2 m, the lowest stage camera: small black teeth show in the
  4.5 mm gap round the loose cushion and in the joints behind it (see "Faces no camera sees").

## What is in the folder

- `bar.json`: the bar's record.
- `armchair_build.py`: builds the pieces `Armchair` and `Room` in Blender and writes the layout
  `room` into the scene.
- `build.py`: runs it and installs the result (`MODEL_KIT_BLENDER=/path/to/blender uv run python
  bars/09-armchair/build.py`, from the repository root).
- `materials.json`: the five materials, each with a `why`.
- `style.json`: 1 unit per metre.
- `armchair.pack.json` and `armchair.glb`: the pack and its packed file.
- `stage.json`: the stage file the bake reads: one area light, 21 cameras.
- `scene/`: the saved scene the gate reads, with its bake in `scene/bake/`. It does not ship in
  the wheel. The `.png` copy of the picture in `scene/bake/` is ignored by git; `model-kit
  bake-web bars/09-armchair/scene` writes it again.
- `sheet.png`: `Armchair` beside the lamp bar at one scale. It draws each material's base colour and
  not its pattern. `Oak`'s base is white, so the legs look light grey there; the bake shows the oak.

## Parts

- `Armchair`: `leg_fl`, `leg_fr`, `leg_bl`, `leg_br`; `rail`; `arm_l`, `arm_r`; `back_low`;
  `back`; `cushion`; `pillow`.
- `Room`: `floor` and `wall` (`on` the floor).
- Layout `room`: placements `room` and `chair` (`rests_on` the room).

## How each part is held

Each hold below is in the geometry, and each part's row in the pack says the same.

- The legs stand on the floor; the rail rests on all four (`rests_on`).
- Each arm is fixed to the rail's side (`on` the rail, `bonded`) and runs the whole side. It bears
  on the rail by a thin flat cleat on its inside panel, along the widest line of the rail's bulge, so
  the tall panel stands 0.5 mm off the rail. The cleat is shut in between the two and is not seen.
- Each arm's front is a pad on the arm's flat cut front, with a cord round it in the step between
  the pad and the arm's edge: shells of the arm's own part, a hair clear of each other, as every
  cord here is of its seam.
- The lower back stands upright with its foot flat on the rail's rear (`on` the rail, `bonded`),
  between the arms and 4.5 mm clear of each. The rail's rear corners are round and the foot is
  straight, so the panel stands 5.0 mm in from the rail's rear: its whole foot then lies on the rail.
- The wing back stands on the lower back and is fixed to it and to both arms (`rests_on` all three,
  `bonded`). It leans and its foot is square to its lean, so the rear half of the foot sits
  into the lower back's top, about 7 mm at the most. The foot's rear edge stands over the rail's
  rear, so it hangs 5.0 mm behind the lower back as a small lip. Each wing only touches its arm,
  near one point at the arm's rear top.
  The arms do not carry it: the joints hold it there.
- The loose cushion rests on the rail between the arms (`on` the rail), 4.5 mm clear of the arms
  and of the lower back, as a loose cushion is.
- The pillow stands on the cushion and leans on the wing back (`rests_on` both).

## Sizes

One size is published: the width of a measured chair, a Danish wingback armchair with beech legs
(second half of the 20th century), 83 cm wide on its InCollect listing (reference `I` in
`bar.json`). Every other proportion is marked `CHOICE` in `armchair_build.py`. All but three are read
from the picture that binds the shape. The limits of the arm's maker set or bound these three (metres,
before the one scale):

| Size | Value | The maker's limit | The picture |
| --- | --- | --- | --- |
| `arm_roll` | 0.056 | the slimmest roll it takes at this arm's width | no separate reading |
| `arm_overhang` | 0.021 | at least 0.020 with this taper | the roll hardly passes the outside panel |
| `arm_thick_foot` | 0.035 | at least about 0.027, for the cord | the outside panel leans in to a thin foot |

The whole chair is then scaled by one factor (1.12011) so its widest
point spans 0.83 m. The listing's other sizes (a depth of 92 cm, a height of 104 cm, a seat height
of 45.5 cm) do not bind: the picture's chair is broader and lower over all. The build prints its extent:
width 0.8299 m, depth 0.8339 m, height 0.9577 m. Its seat and arms stand higher than the listing's:
the cushion's crown is at 0.523 m (15 % higher; a loose cushion sinks under a person) and the arm's
highest point at 0.691 m (15 % higher). A figure that sits in it may need shorter legs.

The room is what the chair needs round it to be judged, built as bar 10's `Room`: a floor slab
2.4 m wide and 0.05 m thick, and one wall 0.114 m thick (a wood-stud wall with plasterboard on
both sides, as bars 07 and 10) and 8 ft (2.438 m) high. The wall's front face stands 36 in
(0.914 m) behind the chair, a passage's width, because a person walks round an armchair: 36 in is
the least hallway width of the International Residential Code (R311.6), recalled and not looked
up for this bar. The 8 ft ceiling is a choice; no source was opened for it.

`view.nearest_m` is 0.5 m (a person who sits down rests a hand on the arm's roll, an arm's length
from the roll and the cushion's front) and `view.farthest_m` 4.05 m (bar 07's room diagonal from a
standing eye), both estimates from use. The `Room` keeps the same two distances: a person who walks
round the chair passes about half a metre from the wall.

The build is at 1 unit per metre.

## The materials

`materials.json` holds five records, each with a `why`. The chair's three were read from the
owner's picture and chosen by the owner beside two other versions, in pictures of the bake in the
browser and in Blender. None was fitted to a check, to the browser or to Blender. Bar 10's
`MustardVelvet` takes this bar's record, value for value.

| Material | Used by | What it sets |
| --- | --- | --- |
| `MustardVelvet` | the cover of the arms, backs, cushion, pillow and rail | a `brushed_pile` pattern (a fine nap under faint 0.08 m patches) whose mean colour is [0.55, 0.26, 0.0033], a `sheen` [0.9, 0.54, 0.008] at roughness 0.5: the picture's mid-tone velvet for the base and its brightest velvet's hue for the sheen |
| `MustardCord` | the piping cords | the velvet's mean colour times about 0.76, roughness 0.9 and the velvet's sheen; no pattern |
| `Oak` | the four legs | a `wood_grain` pattern, light [0.34, 0.16, 0.055] and dark [0.21, 0.088, 0.028], read along the picture's lit front leg; the grain runs along the leg; 6875 px per metre, bar 08's eye limit at 0.5 m |
| `RoomWall` | `wall` | bar 10's warm tan matt paint, so the two bars' rooms read alike |
| `RoomFloor` | `floor` | bar 10's dark brown, plain, no grain |

The legs' UV set 0 is in metres, laid along each leg (u along the leg's axis, v round it from
the front, with the seam at the leg's back), so the grain runs straight down the leg's front. The leg
tapers, so the grain leans up to about 8 degrees beside the seam and meets there in a shallow V.

## The bake

Bake after a build (a build replaces `scene/`): `uv run model-kit bake bars/09-armchair/scene
--stage bars/09-armchair/stage.json`. Add `--replace` to bake over an existing bake.

The stage is `full` mode with one area light 1.5 by 1.5 m, 2.1 m up, 1.3 m to the chair's left and
1.3 m in front of the origin, aimed down at the chair. It is a choice: a wide soft light from the
front left, as the owner's picture is lit. Density is `texels_per_m` 256, so the chair ships at
512 texels per metre at `view.nearest_m` (a texel of about 2 mm), with 256 samples. "The light
check" below says what `lightmap-density` reads at this density.

A stage camera decides which faces get a light-map island: a face that no camera sees is
`unseen` and draws dark. The cameras stand where a person walks up to the chair, walks round it or
sits beside it, each with a plain reason. Every camera looks at the middle of the chair
(0, 0.45, 0.31), never at a part. No camera is in the seat, so the view of a person who sits in the
chair is not covered: a face seen only from there is unseen and draws dark. How many such faces
there are was not counted.

| Cameras | Stand | Reason |
| --- | --- | --- |
| 8 near places, each `_stand` and `_sit` (16) | front, front left, left, back left, back, back right, right, front right, each 0.5 m (`view.nearest_m`) out from the chair's box; eye 1.6 m standing, 1.2 m seated | a person who walks round the chair, standing, or seated beside it |
| `front_far`, `front_left_far`, `front_right_far`, `left_far`, `right_far` | 4.05 m (`view.farthest_m`) from the chair's middle, eye 1.6 m | a person who walks up to the chair from across the room; none stands behind it, where the wall is |

The near cameras have a 70 degree field of view and the far ones 30 degrees, so each frames the
whole chair. The five far cameras stand past the 2.4 m slab, as in a larger room: `left_far` and
`right_far` at x 3.88 m where the slab ends at 1.2 m, and the three front ones at z 3.06 to 4.19 m
where it ends at 1.2 m. No camera stands inside a part. The `back` cameras stand 0.41 m and the
`back_left` and `back_right` cameras 0.56 m in front of the wall.

`bars/09-armchair/scene/bake/` holds `room.glb`, `bake.json` and the layer picture `key.exr` (and
its `.png` copy, ignored by git).

The bake prints (the `REGIONS`, `ROWS` and `TONE` lines left out):

```
SEE grid-marked 19151, centroid-marked 18222, unseen 26532 of 63905 polygons
CUT room/floor: cut made 2 triangles of no area: 0 turned, 2 dropped, 0 left
CUT proposed 659 polygons, kept 95
SEE grid-marked 19151, centroid-marked 18222, unseen 25957 of 63330 polygons
CUT room: 2 polygons cut, 0.275852547 m2 hidden
CUT chair: 93 polygons cut, 0.0208938758 m2 hidden
SEE ring added 1840 polygons beside seen ones, 207 more by aimed rays, 181 held against another part kept out; unseen 24074 of 63542 polygons
STRIPS room: 0 bands, 0 stretched, 0 widened
STRIPS chair: 1 bands, 0 stretched, 6 widened
PICTURE key.exr 9349162 bytes (2788 px square)
```

There is no `NORMALS`, `CUT skipped` or `not laid` line. No part falls back. The two cuts on the
room hide 0.276 m2 of the floor under the chair. The lines say where to look; none is a pass.

### The light check

`lightmap-density` names the chair. It fails when the light lost by shipping the picture at its
density is larger than the bake's noise; its limit is a ratio of 1. In two test bakes at this stage
and this density, before the arms had their flat fronts and the cord round each, the chair read
about 3.0 with its piping cords and 0.63 with every cord taken off (the pillow lowered to rest
again, nothing else changed). The final bake reads 3.29 (loss 0.0002399 over a noise
of 7.292e-05); the room reads 0.26. The lit cords cause it. A cord is 5.6 mm across, and where the
lamp lights it, the light turns round the cord faster than one texel can follow: one texel spans
about 40 degrees of the cord's round. The cords stay, because the chair is piped.

From the stage's own near cameras the cords, the cushion and the back read smooth in the browser. Up
close the pillow's top cord has a fine ragged edge that Blender does not show. The check measures the
light map, not what a person sees.

`seam-jump` names two parts: 35 of 444 read seam edges step past their line on `chair/back`, and 5
of 170 on `chair/pillow`. Most of these steps are real light on the thin cords: one side of the seam
faces the lamp and the other faces away. In a test bake at double density the pillow's were quiet and
the back had fewer. The check cannot judge 98 of 444 edges on the back, 33 of 65 on the cushion and
1 of 170 on the pillow, because the light climbs too steeply out of the dark beside a cord, nor 10 and
6 of 23 on the arms, where the cord round the front turns faster than the texels follow. No allow
line excuses either finding.

### Faces no camera sees

The final bake prints 24074 unseen polygons of 63542. How many of them a person can see was
not counted for this bake. In an earlier bake they lay in three places, and none of the 21 cameras
saw the middle of any of them:

- the 4.5 mm gap round the loose cushion: under the cushion's lower piping above the rail, and
  between the cushion's sides and the arms (`cushion`, `rail`, `back_low`);
- behind the pillow, where it meets the wing back (`pillow`, `back`);
- small slivers under each arm's outer roll and on the legs.

A person sees each one only through a narrow slot, from few places: the six places that saw most of
them, added as cameras, left about half of them unseen. The final bake also bakes each polygon
beside a seen one (the `SEE ring` line).

From the 16 near stage cameras no black teeth show in the browser; `back_left_sit` and
`back_right_sit` show a small dark kink at each end of the joint between the wing back and
the lower back. From an eye below them (0.75 to
1.0 m) these show, on a graphics card too, and Blender, which lights the scene live, does not show
them:

- black teeth in the slot between the cushion and the left arm, under the upper cord and above the
  lower one, and a smaller one in the slot by the right arm;
- a few black lines behind the pillow's lower corners;
- from behind, a row of fine black ticks where the wing back meets the lower back, and a black line in
  the slot beside the lower back.

## Compared with Blender

`uv run model-kit bake bars/09-armchair/scene --stage bars/09-armchair/stage.json --compare`
compares the existing bake with three.js and does not rewrite it. With a stage file that holds the
five picture cameras below in place of the 21, a `--lights` file that sets `key` to strength 100 (a
display choice), 1000 px and 128 samples, it printed:

```
COMPARE renderer: ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device (LLVM 10.0.0) (0x0000C0DE)), SwiftShader driver)
COMPARE note: light 'key' (area) has no live stand-in in the browser; live pieces get no light from it
COMPARE note: camera 'pillow' stands in the plane of a vertex of room/floor: a software renderer draws those triangles wrong; move the camera or the part.
COMPARE light maps: 13 of 13 baked parts
ref 0.0519 (covered in both 78.1%, in only one 0.1%)
behind 0.0618 (covered in both 61.5%, in only one 0.1%)
armclose 0.0621 (covered in both 100.0%, in only one 0.0%)
far 0.0326 (covered in both 58.9%, in only one 0.2%)
pillow 0.0790 (covered in both 100.0%, in only one 0.0%)
```

Each camera's position, target, field of view and aspect:

- `ref`: [-2.815, 1.06, 2.92], [0, 0.44, 0.3], 20, 1. Near the owner's picture's angle.
- `behind`: [0.55, 1.6, -0.9], [0, 0.5, 0.1], 60, 1.
- `armclose`: [-0.45, 0.95, 1.3], [-0.3, 0.45, 0.6], 40, 1. The left arm's front and the cushion.
- `far`: the stage's `front_left_far`.
- `pillow`: [-0.42, 0.98, 0.58], [-0.27, 0.62, 0.2], 45, 1. The pillow's left cord.

A graphics card (`--compare-gpu`) gave the same five numbers to within 0.0004. Each number says
where to look and is never a pass. Seen in the pictures:

- The velvet reads a deeper, more saturated mustard in the browser and a paler, warmer gold in
  Blender. About half of Blender's paleness is the sheen's pale colour, which the browser takes
  from the base instead of adding; the rest, and all of the floor's paleness in Blender, is the
  lamp's highlight, which the browser does not draw.
- The oak legs read a warm mid oak with a fine grain along the leg in both.

## What still differs from the owner's picture

1. The arm's front is a flat pad that narrows straight to its foot; the picture's flares into a
   scroll. The wing back's edges are a bent trapezoid; the picture's are sculpted.
2. The velvet's nap and patches are only colour and small bumps; the picture's pile also catches the
   light along its folds and edges.
3. The velvet is a little more orange than the picture's golden yellow in both. In the browser its
   saturation is close to the picture's; in Blender it is paler.
4. From a low eye, black teeth show by the left arm in the browser (see "Faces no camera sees"); the
   picture shows a soft shaded line there.
5. From behind, the arms end in flat, cut-off slabs, and an open slot 4.5 mm wide stands on each
   side of the lower back.
6. The picture's room (a rug, a side table, a lamp, a skirting board) is not built.

## Gate

This bar does not pass the gate. `uv run model-kit gate bars/09-armchair/scene`, with no allow file,
reads:

```
lightmap-density | lightmap chair density | placement 'chair' still changes with density: layer 'key': error 0.0002481, noise 7.292e-05, loss 0.0002399
seam-jump | seam chair/back jump | light steps across a lightmap seam of chair/back: layer 'key': 35 of 444 read seam edges step past their line; the worst steps by 0.004799 over a line of 0.002613 (bend 0.235) at (0.3408, 0.6691, 0.06833)
seam-jump | seam chair/pillow jump | light steps across a lightmap seam of chair/pillow: layer 'key': 5 of 170 read seam edges step past their line; the worst steps by 0.002184 over a line of 0.001383 (bend 0.109) at (0.2646, 0.7049, 0.1434)
partial
```

Every other check raised no finding. `coverage` also names the seam edges `seam-jump` cannot judge
(above) and 17 it cannot read (6 on `chair/arm_l`, 7 on `chair/arm_r`, 3 on `chair/back`, 1 on
`chair/pillow`), where the unwrap is too thin. The bar is kept because its shape, holds and materials raise no finding, and both
findings come mostly from light on piping cords that the chair needs. "The light check" says more.
