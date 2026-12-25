# Bar 08: the swatch bar

A board of eleven thin sample panels, one per entry of `materials.json`, standing in a slotted
rail over a plain floor, lit by one area light and baked. It shows every surface the kit's
material records describe (cloth, wood, metal, glass, paint) on one shape under one light, and it
is the bar that measures the baked-light work: the contact cut, the strip layout, the stored
normals and the reflection picture.

## Reads as

A dark rail 2.8 m long and 0.03 m high, with eleven slots. In each slot stands a panel 0.20 m wide
and 0.006 m thick: flat for its lower 0.25 m, then curled back (away from the viewer) through a
quarter turn at its top: the curl is a 0.1 m quarter arc, and only its end faces up. The panels stand 0.05 m
apart, in file order from the left: a dark red velvet with a soft sheen, a tan woven cloth, a pale
sheer, oak planks with five planks across and four seams, brass, a near-black painted metal, a
warm grey wall paint, a cream glazed ceramic, clear glass, a near-black vinyl and an off-white
paper. The rail stands on a grey floor 3.4 m wide and 1.8 m deep, 0.9 m behind the board and 0.9 m
in front of it. One wide area light stands in front of and above the board, so each panel's shadow
falls on the floor behind it.

## Fits

Checking that a look reads, in the browser, as it reads in Blender, for each kind of surface the
material record has: a plain colour, a sheen, a clear coat, a pattern picture, a metal, a
transmitting surface, anisotropy. A comparison bar for a baked scene of thin pieces that stand
on or in another piece, lit by a soft light in `full` mode with one reflection point.

## Wrong for

- Judging how closely a mirror or a rough metal in the browser matches Blender. The numbers below
  are from two cameras on one scene, and they do not cover a part far from its reflection point.
- A scene lit by a hard light (a small point, a sun): it has one soft area light.
- A piece with a smooth bevel narrower than a shipped texel. The panels have square edges for that
  reason (see "The modelling choices").
- Rigged characters, branching plants, rooms, a ceiling or a window.
- Anything the readings below leave open. Four things are seen or measured and not explained:
  the lower part of the Brass panel on camera `front` (below row 740 of the 1067 rows of a
  picture 1600 pixels wide) reads 7.436 against Blender's 8.544 (13 % low); Brass on camera
  `over` reads 9 % high; Vinyl and Glass read 15 % and 12 % high on `over`, under one code
  each; and the browser's software renderer shows faint steps in the brass gradient (seen, not
  measured).

## What is in the folder

- `bar.json`: the bar's record.
- `swatches_build.py`: builds the pieces `Board` and `Floor` in Blender and writes the layout
  `bench` into the scene. It makes one panel and one slot per entry of `materials.json`, in file
  order.
- `build.py`: runs it and installs the result (`MODEL_KIT_BLENDER=/path/to/blender uv run python
  bars/08-swatches/build.py`, from the repository root).
- `materials.json`: the eleven materials, each with a `why`.
- `style.json`: 1 unit per metre; the page camera is ortho at turn 14, tilt 52; crease angle 35;
  the reference camera for depth is a three.js perspective camera, near 0.1 m, far 2000 m,
  24-bit depth (the 24 bits to confirm; `depth_why` has the sources).
- `swatches.pack.json` and `swatches.glb`: the pack and its packed file.
- `stage.json`: the stage file the bake reads: one area light, two cameras, one reflection point.
- `scene/`: the saved scene the gate reads, with its bake in `scene/bake/`. It does not ship in
  the wheel. The `.png` copies of the pictures in `scene/bake/` are ignored by git; `model-kit
  bake-web bars/08-swatches/scene` writes them again.
- `sheet.png`: `Board` beside the lamp of bar 05 at five views. The board is the row of eleven
  coloured panels on the dark rail; each panel is a flat sheet with a curl at its top, and the
  rail is far lower than the 1 m post beside it.

## Parts

- `Board`: `rail` and one part `panel_<Entry>` per entry of `materials.json` (for example
  `panel_Oak`), in file order. Each panel is `on` the rail.
- `Floor`: the part `floor`.
- Layout `bench`: placements `floor` and `board` (the board `rests_on` the floor).

## How a panel is held

A panel is pushed into a slot exactly as thick as itself, so the slot's two long walls grip its
foot. The slot is 0.3 mm longer than the panel at each end, so the end walls do not touch it: a
bake must not have a panel end on a slot wall. The row is declared `held: bonded`: it is held by
that grip, not by resting on one patch. The slot's floor also carries its weight, but the walls
are what keep it upright.

## The materials

Every value is a look choice, judged in the swatch picture, except one. Glass's `ior` is 1.52,
"Typical crown glass" in HyperPhysics, Index of Refraction
(https://hyperphysics.gsu.edu/hbase/tables/indrf.html).

| Panel | What `materials.json` sets beyond `base`, `metal` and `roughness` |
| --- | --- |
| `Velvet` | `sheen` |
| `Woven` | nothing |
| `Sheer` | `transmission` 0.8 |
| `Oak` | a `wood_grain` pattern picture, tile 0.20 by 0.25 m |
| `Brass` | nothing (`metal` 1) |
| `DarkMetal` | nothing (`metal` 0: it reads as painted metal) |
| `WallPaint` | nothing |
| `Ceramic` | `clear_coat` |
| `Glass` | `transmission` 1, `ior` 1.52 |
| `Vinyl` | `anisotropy` |
| `Paper` | nothing |

## The modelling choices

No size here has an outside source. Each is a choice with a reason from use or making.

| Choice | Value | Reason |
| --- | --- | --- |
| Panel width | 0.20 m | A sample a person holds in one hand and compares. |
| Panel thickness | 0.006 m | A thin sheet, as a sample of sheet material is. Not looked up. |
| Flat part | 0.25 m above the rail | A tile large enough to show a pattern at real size. The oak tile (0.20 by 0.25 m) is the panel's flat part: its grain runs across the panel's 0.20 m width and its five planks stack up the panel's height. |
| Curl | inside radius 0.06 m, one quarter turn | Turns the top to face up, so finishes that change with the view show. The radius is a choice. |
| Panel edges | square, no bevel | A hard edge. Measured on this board: a smooth 1 mm bevel, narrower than a 3.9 mm texel, left `lightmap-density` over its limit in the bakes with it, and not without it (the readings are in `kinds/assembly/rules.md`, "Baked pieces"). |
| Gap between panels | 0.05 m | Lets light reach the floor between the panels' shadows. |
| Rail depth | 0.04 m | The slot walls are 0.017 m thick on each side. |
| Slot | 0.2006 m by 0.006 m, 0.02 m deep | As thick as a panel, and 0.0003 m longer than it at each end, so the end walls do not touch it. The 0.3 mm is twice the contact length at 0.5 m (0.145 mm), so float noise cannot put a panel end back on a slot wall. The depth is a choice. |
| Rail base | 0.01 m under the slot | A floor for the slot. |
| Rail length | 2.8 m | Eleven panels, ten gaps and a 0.05 m margin at each end. |
| Floor | 3.4 by 1.8 m, 0.05 m thick | 0.30 m beyond each end, 0.9 m behind the panels (where shadows fall), 0.9 m in front: as far in front as behind, so a viewer at the nearest distance (0.5 m) stands on it and camera `front` does not stand in the plane of the slab's edge, which a software renderer draws wrong. It only needs a top to stand on. |
| Colours | rail dark (0.10), floor mid-grey (0.30) | Choices: a dark rail so a panel stands out, a mid-grey floor so a shadow shows on it. The panels take theirs from `materials.json`. |
| `view.nearest_m` | 0.5 m | The board's first users are rooms. A person looks at a piece from about an arm's length, as for bar 07. An estimate from use, not a study. |
| `view.farthest_m` | 4.05 m | Bar 07's value (its floor diagonal seen from a standing eye), taken because the first users are rooms like it. An estimate, to be confirmed. |
| Oak tile | 0.20 by 0.25 m, 6875 px per metre | The tile is the panel's flat part, so one tile fills a panel. 6875 px per metre is one pixel per 0.145 mm, the smallest gap the eye resolves (1 arcminute) at the nearest distance, 0.5 m: 1 / (0.5 m x tan 1 arcminute). |
| Oak plank width | 0.05 m | A look choice, not looked up: it divides the 0.25 m side into five planks, so four seams show. |
| Stage light | one area light 3.0 by 1.0 m, centre 1.6 m up and 1.4 m in front, aimed at the board | A look choice: wide as the board so every panel casts a like shadow, above and in front so the shadows fall on the floor behind. `full` mode, because light through a panel is direct light. |
| Stage cameras | `front` 0.5 m from the middle panel; `over` 4.05 m from the floor behind the board, at 60 degrees up | The distances are `view.nearest_m` and `view.farthest_m`. The 60 degrees is a choice: steep enough to see the floor behind the panels past their tops. |
| Light-map density | `texels_per_m` 64; `placement_texels_per_m` 128 for the board | 64 is a start value: the one bar 07's stage uses (the kit names none). A piece seen from 0.5 m ships at twice a density, so 64 ships at 128 per metre. With the board at 64, `lightmap-density` named it (error 0.0002099, noise 0.0001404, ratio 1.219), so, as `AGENTS.md` step 6 says, the board's own density was raised, to 128 (256 shipped, a 3.9 mm texel). At 128 the board's ratio is 0.625, computed from `scene/bake/bake.json` (error 2.0291e-4, noise 1.9000e-4). |
| Reflection point | one, `panels`, at (0, 0.178, 0.103), 512 wide | A choice: about 0.10 m in front of the panels' faces, at about their mid height, where the shiny panels are. Both placements take it, because it is the only point. A picture is exact only at its point, so a panel at either end of the board shows a shifted reflection. |

The build is at 1 unit per metre, as the rooms are.

## The bake

Bake after a build (a build replaces `scene/`): `uv run model-kit bake bars/08-swatches/scene
--stage bars/08-swatches/stage.json`. Add `--replace` to bake over an existing bake.

`bars/08-swatches/scene/bake/` holds `bench.glb`, `bake.json`, the layer picture `key.exr` and
the reflection picture `reflect-panels-key.exr` (and their `.png` copies, ignored by git). The bake
prints these lines, with others such as `TONE`, on the machine that baked it (build 34 s):

```
CUT proposed 112 polygons, kept 31
CUT floor: 2 polygons cut, 0.111999998 m2 hidden
CUT board: 29 polygons cut, 0.0580299876 m2 hidden
SEE ring added 31 polygons beside seen ones, 0 more by aimed rays, 33 held against another part kept out; unseen 1295 of 2306 polygons
STRIPS floor: 0 bands, 0 stretched, 0 widened
STRIPS board: 20 bands, 0 stretched, 0 widened
PICTURE key.exr 477407 bytes (770 px square)
REFLECT panels key: mean radiance 0.00675524, 512x256, 209634 bytes
```

The cut splits a polygon where one piece stands on another (the board on the floor, the panels
in the rail), so the hidden part takes no room in the light map; 31 of the 112 proposed cuts
stayed. The strip layout lays the board's thin islands (the 6 mm sides of
the panels) as strips wide enough for `seam-jump` to read. The reflection line says where to look.
The mean is a plain mean over the picture's pixels, not a physical average.

## Compared with Blender

`uv run model-kit bake bars/08-swatches/scene --stage bars/08-swatches/stage.json --compare
--compare-size 1600 --compare-samples 256` compares the existing bake with three.js and does not
rewrite it. It printed:

```
COMPARE renderer: ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device (LLVM 10.0.0) (0x0000C0DE)), SwiftShader driver)
COMPARE note: light 'key' (area) has no live stand-in in the browser; live pieces get no light from it
COMPARE light maps: 13 of 13 baked parts
front 0.0037 (covered in both 71.9%, in only one 0.1%)
over 0.0022 (covered in both 29.7%, in only one 0.1%)
```

Each number says where to look and is never a pass. Measured in those pictures, the mean
8-bit sRGB code (red, green and blue together) over the pixels that show each panel, those within 2
pixels of its outline left out, Blender then browser:

| Camera | Panel | Blender | Browser |
| --- | --- | --- | --- |
| `front` | Brass | 8.872 | 8.582 |
| `front` | DarkMetal | 3.856 | 3.676 |
| `front` | WallPaint | 18.831 | 19.042 |
| `front` | rail | 5.269 | 5.153 |
| `front` | floor | 10.766 | 11.063 |
| `over` | Velvet | 7.792 | 7.557 |
| `over` | Woven | 15.794 | 16.134 |
| `over` | Sheer | 14.854 | 14.018 |
| `over` | Oak | 13.837 | 14.516 |
| `over` | Brass | 14.765 | 16.146 |
| `over` | DarkMetal | 4.643 | 4.772 |
| `over` | WallPaint | 19.773 | 20.043 |
| `over` | Ceramic | 29.090 | 30.421 |
| `over` | Glass | 6.858 | 7.687 |
| `over` | Vinyl | 5.760 | 6.599 |
| `over` | Paper | 26.204 | 26.688 |

The density row's 0.0002099, 0.0001404 and 1.219, this table and the figures under "Wrong for"
are a record of runs not kept in this repository. From the repository a reader can check the
0.625 (from `scene/bake/bake.json`), the `COMPARE` lines (the command above prints them) and the
table's browser column (`test/bars/test_swatch_readings.py` measures it).

A full-metal panel (Brass here) needs a reflection point to show anything under baked light
alone: without one it draws black in the browser. The differences that are not explained are
listed under "Wrong for".

## Gate

`uv run model-kit gate bars/08-swatches/scene` reads `passed` on the whole scene, with no allow
file. The four bake checks read `passed`.
