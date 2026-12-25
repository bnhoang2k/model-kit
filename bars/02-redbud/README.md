# Bar 02: the redbud

The reference for branching (grown) pieces: an eastern redbud grown bud by bud, year by year,
from botany facts. A new tree is compared against it at the page camera, so you can see at a
glance whether the crown, trunk, limbs and leaves read right at the same scale.

## What is in this folder

- `redbud.rules.json`: the species file. 23 rows (each a rule, a value and its source), 10
  sources, one cited range and 17 params, each tagged. The grower merges it with the kit file
  (`src/model_kit/kinds/branching/botany.rules.json`), which holds the facts true of every tree
  and the constants of the growth model. A species file may not set a kit key.
- `build.py`: grows the two trees (and makes `Redbud_Cards` from `Redbud`'s skeleton) with `model_kit.core.grow.buds.grow_buds`, runs Blender
  through `model_kit/blender/grow_build.py`, and writes `redbud.pack.json`, `redbud.glb` and
  `scene/`. Run it with `MODEL_KIT_BLENDER` set: `uv run python bars/02-redbud/build.py`.
- `style.json`: 0.5 units per metre; `dials.cards` (`ball_m` 0.5, `normal_mix` 0.5, `sky` 3.0; budget, a render choice); the page camera is ortho at turn 14, tilt 52;
  `min_thickness` is 0.018 m; `dials.leaves` is the leaf-normal lean (a render dial).
  It also declares the reference camera for depth: a three.js perspective camera, near 0.1 m,
  far 2000 m, 24-bit depth (the 24 bits to confirm; `depth_why` has the sources).
- `redbud.pack.json` and `redbud.glb` (Draco): the pack with its three pieces.
- `scene/`: the saved scene the gate reads: each piece's triangles and skeleton (`Redbud_Cards` has no skeleton of its own), the node table
  of the .glb, and `rules/redbud.rules.json` (the copy `reference-range` reads). It does not
  ship in the wheel.
- `sheet.png`: `Redbud_Cards` (row one) beside `Redbud` (row two) at one scale, at the page camera and four more views, with a 1 m post.

## The pieces

| Piece | Grown as | Grow time | Triangles | Nearest view (intended) |
| --- | --- | --- | --- | --- |
| `Redbud` (the bar) | 5.0 m, seed 6, full | 286 s | 305,232 | 5 m |
| `Redbud_Lite` | 5.0 m, seed 7, lite | 271 s | 131,386 | 20 m |
| `Redbud_Cards` | the card copy of `Redbud` (same skeleton) | none: shares `Redbud`'s | 36,490 | 10 m |

Grow time is `perf_counter` around one `grow_buds` call, as `build.py` prints it, on a 4-core cloud
machine that ran other work beside it. The budget is 60 s for `Redbud`; this machine does not meet
it.

Triangles are report-only: no target, no pass or fail. By part, `Redbud`: trunk and roots 7,854,
leaders 11,434, branches 39,276, twigs 58,584, shoots 84,644, leaves 103,440. `Redbud_Lite`:
1,398, 5,012, 19,142, 33,810, 45,852 and 26,172.

`Redbud_Cards` is the game-weight copy of `Redbud`: the same wood levels plus leaf cards (a painted
leaf image on squares, alpha-cut), from the same seed-6 skeleton. Its build prints 22,553 vertices
(wood 18,937, leaves 3,616), the vertices its .glb holds, which a game loads; its wood is shaded
smooth, with no crease, and its leaf part holds 904 cards (1,808 triangles). By part, in
triangles: trunk and roots 3,398, leaders 4,996, branches 9,624, twigs 8,980, shoots 7,684, cards
1,808. These counts are report-only: no target, no pass or fail. The cards come from rules ported
from Razel's "Just a simple tree" (credit in `REFERENCE.md`). Its outline is off
(`outlined_why` in `build.py`): the shipping look draws it without lines.
`tools/tree_cards_page/index.html` draws it beside `Redbud` in three.js.

A viewer must not flip a card's back-face normal: both faces use the clump normal. glTF
`doubleSided` makes a stock viewer flip it before lighting, so the shared normal holds only in a
viewer that turns the flip off. In three.js, set `material.onBeforeCompile` on a card material to:

```js
o.material.onBeforeCompile = (s) => {
  s.fragmentShader = s.fragmentShader.replace('#include <normal_fragment_begin>',
    'float faceDirection = 1.0; vec3 normal = normalize( vNormal ); vec3 nonPerturbedNormal = normal;')
}
```

`tools/tree_cards_page/index.html` does this, and so does Razel's viewer.

A viewer should sample the leaf texture with anisotropic filtering (three.js:
`texture.anisotropy = renderer.capabilities.getMaxAnisotropy()`); glTF has no field for it. A
slanted card then picks its mip level from the short axis of its footprint, not the long one,
which would land on a level where no texel passes the alpha cut. The atlas bleeds leaf colour
under clear texels, so far mips keep the leaf colour. The page `tools/tree_cards_page/index.html`
sets the anisotropy too.

Nearest view is the distance the detail check reads (`view.nearest_m`):
- `Redbud`, 5 m: the bar scene is the page camera framing the whole 5 m tree, and a person in a
  scene stands back about one tree height to see a small tree whole.
- `Redbud_Lite`, 20 m: lite is the copy for scenes that repeat many trees, seen as a backdrop.
  It takes over from the full tree at about four tree heights, where single leaves no longer
  read.

Farthest view (`view.farthest_m`): `Redbud`, 20 m, where `Redbud_Lite` takes over. `Redbud_Lite`,
50 m: an estimate from how it is used, to be confirmed (the far end of the backdrop; the text
above says only where the backdrop begins).

`Redbud_Cards`, 10 m to 70 m: proposed from a scene's close-up on one building with trees beside
it (10 m) and its orthographic overview (70 m). Not measured; the pack's `view.why` says so.

## How it was grown

Each year every bud reads its light from a shadow grid, resource flows from the base by the
extended Borchert-Honda model, and shoots bend toward light and their gravity set-point angle.
The redbud has no terminal bud, so each year its top side bud carries the shoot on (the relay),
and its leaves are two-ranked, 180 degrees apart. Together they make the zigzag twigs; no
zigzag angle is written. Shaded limbs are shed. After growth the pipe model gives the radii, and
a limb stops short of a thicker limb it would grow through. A limb in the skeleton is a
continuation chain: at each fork it runs on through the thickest child.

Seeds make a tree repeatable: the bar's test regrows each saved skeleton from the rules and the
kit file and compares them array for array.

Each limb is a tube and each leaf a folded blade on a short stalk. The Blender step makes one
mesh per level (trunk and roots, leaders, branches, twigs, shoots) and one leaf mesh, and leans
each leaf normal outward along the line from the crown centre (the `dials.leaves` render dial in
`style.json`), so the crown shades as one mass.

**The dark leaf patch** in some views is not a defect in the tree. The lean is baked into the
leaf normals of `redbud.glb`, and the sheet's light turns with the camera and comes from the
upper left, so leaves that lean away from it darken on one side.

## The inputs and their tags

`measured` cites a source or a photo. `fitted` was fitted to a cited range on seeds 1 to 4.
`budget` is a page cost, or a choice with no species fact behind it.

| Param | Value | Tag | Source |
| --- | --- | --- | --- |
| `leaves.divergence_deg` | 180 | measured | [OE] orthodistichous |
| `leaves.per_node` | 1 | measured | [W][UF] "alternate" |
| `buds.terminal` | absent | measured | [NRC] "Terminal bud absent" |
| `internode.length_m` | 0.04 | budget | an assumed value; [WK] measured 2.0 cm on one cultivar, which grows only 2.5 m in 10 years with the kit's constants |
| `branch.angle_deg` | 44 to 54 | measured | [DM], beech and ash: a stand-in, no redbud value found |
| `gsa.by_order_deg` | 180, 135, 125 | measured | [DM], beech and ash: a stand-in (assumed values) |
| `age.height_points` | 2.3 m at 4 years, 5.0 m at 10 | measured | [WK] (a cultivar); [W] |
| `twig.tip_radius_m` | 0.001 | budget | no shoot-tip radius found; it gives a trunk about 15 cm across, as photo [P3] shows |
| `levels.names` | 5 part names | budget | page budget |
| `apical.control` | 0.49 | fitted | fitted to `spread_of_height`, seeds 1 to 4 |
| `leaves.angle_beta` | a 2.1984, b 2.2862 | measured | [CH] Cercis siliquastrum, a same-genus stand-in |
| `leaves.outline` | a 10-point heart | measured | [W] "heart shaped" |
| `leaves.length_m` | 0.07 to 0.12 | measured | [W] 7-12 cm |
| `leaves.petiole_of_blade` | 0.35 | measured | photo [P5] |
| `roots.count` | 5 | measured | photo [P3] |
| `lite.leaf_thin` | 2 | budget | page budget |
| `lite.leaf_outline` | a 6-point heart | budget | page budget |

The tube sides are not inputs. The rules file has no `tubes.sides` or `lite.tube_sides`: the mesh
chooses a tube's sides and axis rings when it is cut, from the piece's `view.nearest_m` (the
fewest sides whose gap to the curve the eye cannot see at that distance, and enough to be round
at the style's crease angle), so a skeleton serves a full piece and its lite piece. A bend that
would show is rounded by an arc wider than the tube; the arc may take the whole of a band its
neighbour does not need. A bend whose bands leave no room for such an arc stays the skeleton's
sharp crease where it does not show from the piece's view, as a limb can turn sharply where it grew so: `Redbud_Lite`'s trunk keeps two, of
41 and 53 degrees. The detail check judges their edges like any other edge, and the
whole gate passes, so the bar has no pinned output.

The species tags have no "guess" tag. A stand-in from other species is tagged `measured`, and
its row says it is a stand-in.

## The range and the fit

`spread_of_height` is 0.67 to 1.67. The low end is the one young tree measured: about 5 ft wide
and 7.5 ft tall at about 4 years [WK] (a semi-compact cultivar). The high end is the widest
mature ratio, 10 m over 6 m [W]. A 10-year tree lies between the two ages; no wild 10-year tree
was found. Every seed below also lies in the mature band alone (0.89 to
1.67); the wider range stays because the piece is a young tree. There is no `crown_base_of_height` range: the photo read (0.30 to
0.45) is unverified, so the gate prints a not-judged line for it.

`apical.control` was fitted on seeds 1 to 4 (spread 1.20, 1.26, 1.29 and 1.26 at 0.49).
Held-out seeds 5 to 8 (all inside the range):

| Seed | Spread / height, full | Lite | Crown base / height, full (report-only) |
| --- | --- | --- | --- |
| 5 | 1.240 | 1.246 | 0.100 |
| 6 | 1.282 | 1.286 | 0.037 |
| 7 | 1.217 | 1.223 | 0.151 |
| 8 | 1.225 | 1.229 | 0.065 |

One low limb of seed 5 would reach into the soil, full and lite, so the grower turns it up to
stand clear. No limb of the other three needs it.

Seed 6 (full) and seed 7 (lite) are the bar's pieces, so the two are different trees.

## Parked items, rechecked

- Buried root ends below y = 0: roots are buried limbs whose tips must be in the soil, and
  `floor-organic` passes on both pieces.
- The lite listed text and `on:` links: each lite part lists its own rows plus the `lite` rows,
  and the lite leaf part lists `leaves.blade` (the bud grower reads the blade length in lite mode
  too). Every tube part sits `on:` the level below it, and the leaves on `Twigs`.

## What the page camera shows

Looking down 52 degrees, turned 14 degrees: a loose, irregular dome of leaf clusters, a little
wider than tall, on a short trunk that forks low and flares into the soil. Gaps between the
clusters show dark limbs. The twig and shoot levels, and the leaves, are marked to skip the
outline.

## Instancing

The bar is one mesh per level. A page that draws many trees should instance those meshes (one
draw per level and shade, many transforms). That is the page's job, not the pack's.

## Compare a new branching piece against it

```
uv run model-kit sheet new.pack.json --piece Tree --style style.json --bar auto --out sheet.png
```

`--bar auto` picks this bar for any branching piece. The sheet puts the new piece in row one and
`Redbud` in row two, at one scale, with a 1 m post beside each. Then run
`uv run model-kit gate <scene>`: with no `--checks` it runs every registered check, the eight
branching ones included (limb seats, floor, crossings, near misses, the skeleton match,
reference ranges, taper and leaf angle).

On the bar's own scene the gate prints `passed`. Its coverage notes: leaf cards have no inside,
so the crossing and near-miss checks leave them out; the crown-base range is not judged (there
is none); `taper` leaves out the few limbs with fewer than 4 points.

## Sources

- [W] Wikipedia, Cercis canadensis: https://en.wikipedia.org/wiki/Cercis_canadensis
- [NC] NC State Extension: https://plants.ces.ncsu.edu/plants/cercis-canadensis/
- [UF] UF/IFAS ST145: https://ask.ifas.ufl.edu/publication/ST145
- [NRC] Natural Resources Canada, Trees of Canada: https://tidcf.nrcan.gc.ca/en/trees/factsheet/415
- [OE] Owens & Ewers 1991, Can. J. Bot. 69: 1956-1963: https://doi.org/10.1139/b91-245
- [CH] Chianucci et al. 2018, leaf inclination data: https://doi.org/10.1007/s13595-018-0730-x
- [WK] Werner & Kenealy, USPP35080: https://patents.google.com/patent/USPP35080P2/en
- [DM] Demol et al., lidar QSMs of beech and ash (CC-BY 4.0): https://doi.org/10.5281/zenodo.4557401
- Photos [P3] and [P5], Wikimedia Commons (links in `redbud.rules.json`).
- The kit file's sources: Eloy 2011 (Leonardo's rule), Palubicki et al. 2009 (the growth model)
  and Barthelemy & Caraglio 2007 (plagiotropic shoots).

## Taste read

On the sheet the pieces read as good enough for scenery. Two things are noted, neither broken: the redbud crown sits a little off the trunk in two clumps, and the sweetgum forks low into several stems. Outline: none (`dials.edges.outline` stays null), because an outline on every leaf turns a crown solid ink.

## Look fixes

- Limbs bend smoothly: relay shoots left at the full branch angle, so limbs kinked every year and looped. A relay now leaves at `RELAY_SHARE_OF_ANGLE` (0.25) of it, for every species (`core/grow/shape.py`).
- No antlers at the top: the beech and ash set-points (135, 125) stood the top shoots up as spikes. The redbud's set-points are now 115 and 100 (`gsa.by-order`), its spreading habit; spread / height is now about 1.2 to 1.3.
- A limb whose wood would sink into the soil as it thickens turns up from its seat until it clears it (`core/grow/buds.py`). Seeds 5 and 12 have one; the bar's trees have none. Triangles are roughly three times the earlier count (report-only).
