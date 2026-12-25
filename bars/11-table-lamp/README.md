# Bar 11: a table lamp with a turned glass base, lit by its own bulb

A table lamp: a blown glass base turned as a slender bottle on a round foot, a short
brass neck, a lampholder turned as a brass bud, a fitter that clamps a cone cloth shade, and a
globe bulb inside it. It is a model for
a part clamped between two others (the fitter's hub), for a hollow shell with a fluted wall, and
for a thin cone with hems. It is also a model for a piece that lights itself: the
bulb's light is declared on the piece, the shade glows, and the light is baked in a small room.

## Reads as

A lamp 0.75 m tall on a plain square side table, in front of a plain wall. The base is clear,
faintly amber glass: a round foot 0.18 m across, a short narrow stem (33 mm) rising from it, a belly low down
(about 0.12 m across), a long neck that narrows to 0.05 m, fluted except under the collar, and a
small collar of beads under a flat top. On the collar stands a brass neck 12 mm tall and the brass
lampholder, turned as a bud (a round belly 39 mm across, a thin waist, and a small cap 40 mm across), and above them the shade: a plain cone 0.41 m across its lower edge and about two thirds of
that at its top, a little wider than it is tall (0.30 m), with a thin pale binding folded over
its lower edge and a thin dark one over its top. A globe bulb stands inside. Lit, the shade glows a warm amber and
the room around it is dim.

## Fits

A comparison bar for hard-surface pieces with a clamped part: a shade fitter whose hub is held
between the lampholder's body and a threaded ring (`retains`). Also a turned glass piece with
long flutes, a cone cloth shade, and a piece that declares its own light (`lights`, with the shade,
its hems and the bulb listed in `glow`).

## Wrong for

- A piece that must pass the gate. `lightmap-density` fails once, for the room light on the lamp, and
  no allow line excuses it (see "The gate" below).
- Judging glass in the browser or on the sheet. In the browser, before the wall, the base is one
  smooth amber shape: its outline and its collar rings show, its flutes do not. Blender, drawn
  beside it from 0.6 m in front of the collar, shows every flute. The likely cause is that three.js
  draws clear glass as one surface laid over the screen behind it. A glTF `thickness` set to the
  5 mm wall did not change it. `sheet.png` draws the glass as an opaque solid, so it shows the shape
  only.
- A page with a see-through background: three.js fills the empty part behind clear glass with half
  white when the canvas has no opaque clear colour, so the base turns a solid cream wherever no wall
  stands behind it. Give the page an opaque background or the scene a full room. `--compare` draws
  on an opaque black page: from `right_seated`, where no wall stands behind it, the glass is dark and
  its flutes show, as in Blender.
- A lamp seen from across a room: its view and its cameras are a person at the table.
- How a lamp is screwed together: threads and sockets are simplified to flush contact.
- Rigged characters, branching plants, rooms. The room here is only a backdrop.
- A lamp switch, a cord or a plug: none is drawn. The view speaks of a switch on the lampholder;
  it is implied. The table is a plain block, not a product.

## What is in the folder

- `bar.json`: the bar's record: what it fits, what it is wrong for, and its sources.
- `table_lamp_build.py`: builds the pieces `Lamp`, `Table` and `Room` in Blender and writes the
  layout `table` into the scene.
- `materials.json`: the material records for the glass, the brass, the steel and the cloth, each
  with its `why`. The other colours are flat slots in the build.
- `stage.json`: the light bake's stage (see "Light" below).
- `build.py`: runs it and installs the result (`MODEL_KIT_BLENDER=/path/to/blender uv run python
  bars/11-table-lamp/build.py`, from the repository root).
- `style.json`: 1 unit per metre; the page camera is ortho at turn 14, tilt 52; crease angle 35.
  It declares the reference camera for depth, as bar 05 does.
- `table_lamp.pack.json` and `table_lamp.glb`: the pack and its packed file.
- `scene/`: the saved scene the gate reads (`uv run model-kit gate bars/11-table-lamp/scene`).
- `scene/bake/`: the light bake: `table.glb`, `bake.json`, one picture per layer (`lamp.exr`,
  `room.exr`) and the reflection pictures (`reflect-neck-*.exr`). Their `.png` copies are ignored
  by git. A build removes this folder; bake again after it.
- `sheet.png`: `Lamp` beside the lamp of bar 05 at five views.

## Parts

| Piece | Parts | Notes |
| --- | --- | --- |
| `Lamp` | glass, neck, socket, hub, ring, spoke_a, spoke_b, spoke_c, shade, hem_low, hem_top, bulb | The light `bulb` sits at the globe's centre; its `glow` lists bulb, shade, hem_low and hem_top. |
| `Table` | top | A stand, not part of the piece: a plain block 0.50 m square and 0.60 m tall that holds the lamp at a side table's height. |
| `Room` | floor, wall | A floor and one back wall, built as bar 10 builds its room. |

The layout `table`: the table at the origin (its top is y 0), on the room's floor (`rests_on`)
with its back edge 0.10 m from the wall, and the lamp on it (`rests_on`).

## How each part is held

Threads and sockets are simplified to flush contact. The neck and the lampholder are solid, no
thread is drawn, and a part that is really screwed in stands on a flat face. Its row is `bonded`.

- `glass` stands on the table (it is the piece's host). It is a hollow shell with a 5 mm wall, a
  bore up its collar, and a solid foot whose underside is ground 1.5 mm hollow, so it stands on a ring
  3 mm wide. A flat underside in the table top's plane drew black in Blender.
- `neck` sits on the glass collar's flat top, screwed and cemented: its row is `bonded`.
- `socket` (the lampholder) stands on the neck by its nipple: `bonded`.
- `hub` sits on the lampholder body's shoulder. It is held by the clamp, not by a bond.
- `ring` is the shade ring round the sleeve (`bonded`; a real one is screwed on). It `retains` the hub, so
  the hub is clamped between the lampholder's body and the ring: `bearing` prints that the clamp is
  judged in place of the rest and seat rules.
- `spoke_a`, `spoke_b`, `spoke_c` are welded to the hub's side (`bonded`).
- `hem_low` is a binding folded over the shade's lower edge: a leg on the cloth's outside face, a
  leg on its inside face, and the fold across the edge, each 0.71 mm thick: one layer of cotton
  twill tape, whose makers list 0.6 to 0.71 mm (figures seen in listings, the data sheets not
  read); no source was found for a lampshade's own tape. Its
  fold is the shade's foot and rests on the three spokes' ends (`rests_on`, `bonded`: the foot ring is crimped on).
- `shade` (the cloth) ends 0.71 mm inside each binding's fold and stands on `hem_low` (`bonded`,
  stitched through).
- `hem_top` is the same binding folded over the shade's top edge, on the shade (`bonded`).
- `bulb` stands on the sleeve's flat top (`bonded`; a real one is screwed into it).

The sleeve and the ring's bore share the lampholder's facet count; the hub and the shade have a
multiple of 6 facets, turned so a facet's middle faces each spoke.

## Sizes

Two numbers come from the page of one published lamp of this kind, Frontgate's Elsie blown glass
table lamp (the build's docstring has the link): the overall height, 29-1/2 in, and the shade's
bottom diameter, 16 in. The page could not be fetched directly, so its numbers come from a web
search's quotation of it.

Every other proportion comes from the reference picture. That is a picture of a furnished reading
corner with a lamp like this one, lit, on a side table. It looks like a photo; where it comes from
was not checked. It is not in this repository, so a reader cannot check the readings against it.
The lamp was measured on an enlarged crop, where it is 825 pixels tall, so one pixel is
749.3 / 825 = 0.908 mm. Enlarging adds no detail: a reading of a few pixels is rough.

| Size | Value | Source |
| --- | --- | --- |
| Overall height | 29-1/2 in (0.749 m) | the page, as quoted; it sets the scale |
| Shade height | 300 mm (11.8 in) | the picture (the page says 11 in: not used) |
| Shade bottom diameter | 16 in (0.406 m) | the page, as quoted; the picture reads 442 pixels, 401 mm |
| Shade top diameter | 0.268 m (two thirds of the bottom) | the picture (the page says 13-3/4 in: not used) |
| Glass base height | 386 mm to the collar's top | follows from the shade's foot less the 64 mm the picture shows for the neck and lampholder; the picture reads 387 mm |
| Glass profile, flutes, collar | see `table_lamp_build.py` | the picture, by proportion |
| Foot width | 177.8 mm (7 in) | published: glass bottle lamps 29 in tall list a base 7 in wide (links in the docstring); the picture hides the foot |
| Lamp nipple | 10 mm (M10 x 1.0) | published (links in the docstring) |
| Bulb neck | 27 mm (E27) | published (Wikipedia, Edison screw) |
| Lampholder bud | 39 mm across its belly, 40 mm across its cap, 50 mm tall with the nipple | the picture (43 and 55 pixels: 39 and 50 mm); the cap is a millimetre wider by choice |
| Hem bindings | 8 mm tall below, 4 mm above, 0.71 mm thick | heights: the picture (about 7 and 3.6 mm), rounded up; thickness: twill tape makers' listings |
| Sleeve, hub, ring, spokes, globe, wall thicknesses | see `table_lamp_build.py` | each marked CHOICE there, with its reason |

The glass is mouth-blown, so the base is a shell. Its wall (5 mm) is a CHOICE: the page gives none.
The foot is wider than the picture's belly (124 mm). A published base width may belong to the base's
widest part and not to its foot, so the foot's width is the least certain size here.

## Materials

`materials.json` holds four records. Glass: crown glass's index 1.52 (the record cites it) with
full transmission; its faint amber tint and its smoothness are look choices. Brass and steel: base
colours from the Physically Based database (brass, and iron for the fitter's steel); their
roughness is a look choice. Cloth: a `plain_weave` pattern, a coarse linen of 0.6 mm threads whose
shade wanders, after the uneven grain of the picture's shade; the tile's mean is the picture's shade
colour. `cone_uv` in the build lays it on as the flat sheet a shade is cut from, wrapped round the
cone with its join at the back, so the threads run straight at the front and lean toward the join.
The hems have no pattern. The wall, the floor, the table, the hems and the bulb are flat slots in the build, each a
look choice read from the picture.

## Light

The bulb's light (`bulb`) is declared on the lamp: a point light at the globe's centre, its size
the A60 globe's 30 mm radius (published), its power the Blender manual's 800 lm LED bulb (2.1 W).
Its `glow` lists the bulb, the shade and both hems, so they show the lamp's light without
lighting anything else. The stage puts it on the layer `lamp`. A soft area light on the layer
`room` stands for the room's other light, so the lamp can be switched off (set the layer `lamp`
to 0).

The room light has no source: it is not measured, and it does not copy the reference picture,
where daylight seems to come from the right. Each of its values is a CHOICE:

| Value | Choice | Reason |
| --- | --- | --- |
| Position | (-0.8, 1.5, 1.2): 2.1 m above the floor, in front of the lamp and to its left | high in the open room, under the wall's 2.74 m top; from one side, so round parts shade across |
| Direction | (0.8, -1.1, -1.2) | it points at the lamp's axis, 0.4 m above the table, at the brass neck |
| Size | 1 m square | a broad light, for soft-edged shadows; no lamp or window was measured for it |
| Colour | [1, 0.9, 0.8] | a mild warm white by eye, to sit with the lamp's light |

The stage bakes in `full` mode with one reflection point, `neck`, 60 mm in front of the brass
neck and bud, in open air (its `why` is in the file).

The look `evening` is a look choice, not a measurement:

- The lamp layer's colour is a pale warm white, [1.153, 0.98, 0.75], with the same luminance (1.0)
  as the bulb's measured 2700 K colour, [1.929, 0.805, 0.193]. A meter reads a 2700 K bulb as deep
  orange. The reference looks like a photo balanced for a warm room: its bulb light
  is a pale warm white. The look is chosen to read like that picture. It is not fitted to a compare
  number.
- The room light's strength (37.5) is read from the picture's wall. Its linear luminance, above
  and left of the shade, is 0.1472. Seen from the picture's angle in Blender, the wall here read
  0.0661 with both lights on and the room light at strength 14, and 0.0484 with the lamp off. So
  the lamp's share is 0.0661 - 0.0484 = 0.0177, the room light must give
  0.1472 - 0.0177 = 0.1295, and its strength is 14 x 0.1295 / 0.0484 = 37.5.
- The glow (0.13) is read from the picture's shade. Its linear luminance is 0.44, amber
  [1, 0.51, 0.10] by channel. With the room at 37.5, the cloth seen from the picture's angle reads
  0.385 lit by the room alone, and the glow brings it to the picture's 0.44. The lamp's strength
  stays the bulb's 2.1 W. The pale hem stays brighter than the cloth, as in the picture.
- Neither is fitted to a check or to a compare number.
- These readings were taken on earlier bakes and renders. They are how the values were chosen.

The stage bakes at 64 texels per metre (`texels_per_m`) and 256 samples. Both are start values,
bar 08's: the kit names none. The lamp's placement has its own density, 256
(`placement_texels_per_m`), raised from 64 as `AGENTS.md` step 6 says. At 64 and at 128,
`lightmap-density` found the room light lost on the lamp, nearly all of it at the top binding's
lower edge. That is true light: the binding stands a tape's thickness proud of the cloth, and the
room light comes from above, so it casts a shadow about as wide as the tape is thick. A Cycles
render with live light shows the same shadow. No part that shows a light map has a smooth bevel
narrower than a texel.

The bake leaves the glass, the brass and the steel out of the light map (`left_out` in
`scene/bake/bake.json`: clear glass and metal do not show one). So `lightmap-density` judges none of
them: on the lamp it speaks for the shade, the two bindings and the bulb only.

### The cameras

One story sets the view and the cameras: a person at the side table, seated beside it or standing
at it, who leans in to reach the switch. Nobody stands behind it, because the wall is there. Every
distance is an estimate from that use.

- `view.nearest_m` is 0.5 m, an arm's length, from the shade's edge, the lamp's nearest part. Bar 05
  measures from the shade too.
- The eyes of a person at the table are 0.5 m out from its edge, as at bar 05's desk. The table is
  0.50 m square with the lamp in its middle, so they are 0.75 m from the lamp's axis on the level.
  A seated eye is 1.0 m above the floor and a standing one 1.6 m.
- `view.farthest_m` is the farthest part of each piece from those eyes, rounded up to a centimetre:
  1.31 m for the lamp (the far side of its foot), 1.70 m for the table (the foot of the side that
  faces them) and 3.31 m for the room (a front corner of the floor). The build works them out.

| Camera | Where | Why |
| --- | --- | --- |
| `near` | in front, 0.704 m from the axis (0.50 m from the shade's edge), at the switch's height | the person leans in to reach the switch |
| `front_seated`, `left_seated`, `right_seated` | 0.75 m from the axis, the eye 1.0 m above the floor | the person seated at the table |
| `front_standing`, `left_standing`, `right_standing` | 0.75 m from the axis, the eye 1.6 m above the floor | the person standing at the table |

The six see 75 degrees: from the seat, the whole lamp and the table's top take 74. A face that no
stage camera sees gets no light map and draws dark in the browser, so do not judge the bake by a
picture from elsewhere.

### The gate

The whole gate on the baked scene reads `failed: 1`: `lightmap-density`, for the `room` layer on the
lamp. The bar keeps no allow line for it.

- The lamp: loss over noise 1.37 (the check fails over 1). On an earlier bake most of the loss lay in
  the 2 mm of cloth beside the bindings' edges, where the contact shadow is narrower than a texel;
  with both bindings removed it fell well under 1. Seen from 0.5 m, that bake drew the shadow as an
  even soft line, wider and paler than Cycles' sharp one.
- Raising the lamp to 512 texels per metre was measured before the shade had its weave: the reading
  went from 1.30 to 1.07, still over 1, and the two light maps took 2.4 times the room on disk. So
  the lamp stays at 256.
- The other five readings pass: the lamp's own light 0.32 on the lamp, 0.28 on the table and 0.15 on
  the room; the room light 0.87 on the table and 0.48 on the room.

## What differs from the reference picture

- The glass has no gold swirl at the belly, and in the browser its flutes do not show before the wall.
- The picture's foot is hidden behind a white object, so the foot cannot be compared.
- The table is a plain square block, a stand for the lamp: the picture's is round and wooden.
- The picture's brass shines gold; here the brass mirrors the dim room and reads dark.
- The picture's brass bud is a lumpy cast shape; the bud here is a smooth turned one.
- The picture's lamp leans about 15 pixels to the left at the base; this one stands straight.
