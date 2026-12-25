# Bar 04: the sweetgum

A second branching bar: a young sweetgum (*Liquidambar styraciflua*) grown bud by bud from the
same kit-wide rules as bar 02, with its own species file. It shows the grower on a spiral,
terminal-bud species. It is scenery, not a botanical portrait. Bar 02 stays the class default
(`default: false` here).

## What is in this folder

- `sweetgum.rules.json`: the species file, merged with the kit file
  (`model_kit/kinds/branching/botany.rules.json`) when it is loaded. Every param has a tag and
  cites a row; every row cites a source or says it has none.
- `build.py`: grows the two trees with the bud grower, runs Blender through
  `model_kit/blender/grow_build.py`, and writes `sweetgum.pack.json`, `sweetgum.glb` and
  `scene/`. It also copies the species file into `scene/rules/`, where `reference-range` reads
  it. Run it with `MODEL_KIT_BLENDER` set: `uv run python bars/04-sweetgum/build.py`.
- `style.json`: bar 02's style (0.5 units per metre, the page camera at ortho, turn 14, tilt 52,
  the `dials.leaves` lean), plus `dials.edges.crease_deg` 35 with its `crease_why`, for the edge checks.
  It also declares the reference camera for depth: a three.js perspective camera, near 0.1 m,
  far 2000 m, 24-bit depth (the 24 bits to confirm; `depth_why` has the sources).
- `sweetgum.pack.json` and `sweetgum.glb` (Draco): the pack with its two pieces.
- `scene/`: the saved scene the gate reads. It does not ship in the wheel.
- `sheet.png`: the piece alone at the page camera and four more views.

## The pieces

Triangle counts and grow times are report-only: no target, no pass or fail.

| Piece | Grown as | Years | Triangles | Grow time | Leaves | Spread / height |
| --- | --- | --- | --- | --- | --- | --- |
| `Sweetgum` (the bar) | 3.87 m, seed 6, full | 6 | 76,992 | 15.1 s | 2,119 | 0.809 |
| `Sweetgum_Lite` | 3.17 m, seed 6, lite | 5 | 16,676 | 7.4 s | 591 | 0.707 |

By part, in triangles, `Sweetgum`: trunk and roots 5,932, leaders 5,894, branches 13,626, twigs
17,460, shoots 8,652, leaves 25,428. `Sweetgum_Lite`: 1,026, 1,816, 3,136, 3,828, 3,324 and
3,546.

Grow time is the wall time of `grow_buds` in the build (system Python, one run). `sweetgum.glb`
is 607 kB with Draco. `Sweetgum` has 5 trunk and root limbs, 12 leaders, 57 branches, 92 twigs
and 52 shoots; its crown base is at 0.20 of the height (reported; no cited range).

Viewing distance, for the detail check:

- `Sweetgum`: intended `nearest_m` 4.0. In the bar scene a viewer stands about one tree height
  away, the nearest distance at which the whole 3.9 m tree fits in view.
- `Sweetgum_Lite`: intended `nearest_m` 15.0. It takes over where many copies stand in a
  backdrop row, about four tree heights away, where a coarser leaf no longer shows.

Farthest view (`view.farthest_m`): `Sweetgum`, 15 m, where `Sweetgum_Lite` takes over.
`Sweetgum_Lite`, 40 m: an estimate from how it is used, to be confirmed (the far end of the
backdrop row; the text above says only where the row begins).

## Inputs and their tags

| Param | Value | Tag | Source |
| --- | --- | --- | --- |
| `age.height_points` | 0.46, 1.77, 3.87 m at 1, 3, 6 years | measured | Krinard & Johnson 1985, DEF site (planted, 10 x 10 ft) |
| `buds.terminal` | present | measured | Virginia Tech dendrology |
| `leaves.divergence_deg` | 137.5 | measured | Orwa et al. 2009 (spiral); Okabe 2016 (golden angle) |
| `leaves.per_node` | 1 | measured | spiral arrangement |
| `leaves.angle_beta` | 6.1932, 1.8352 | measured | Chianucci et al. 2018 data, method of moments |
| `leaves.length_m` | 0.10 to 0.15 | measured | Virginia Tech (width; length taken equal) |
| `leaves.outline` | five-pointed star | measured | Virginia Tech (star-like lobes); points drawn for this bar |
| `apical.control` | 0.50 | fitted | spread / height, seeds 1 to 4 |
| `branch.angle_deg` | 40 to 50 | measured | an assumed value: beech and ash QSM medians, other species |
| `gsa.by_order_deg` | 180, 135, 125 | measured | an assumed value: beech and ash, other species |
| `internode.length_m` | 0.05 | model | an assumed value; no source opened |
| `leaves.petiole_of_blade` | 0.6 | model | an assumed value; no source opened |
| `twig.tip_radius_m` | 0.004 | budget | the thinnest tube the page draws |
| `roots.count` | 4 | budget | root flares the page draws |
| `levels.names`, `lite.*` | as bar 02 | budget | page cost |

A species file allows the tags `measured`, `fitted`, `budget` and `model`, and a `measured` param
must cite a source on every row it names. `budget` is a cost limit (what the page draws), not a
fact. Guesses with no source (internode, petiole) carry `model`. The branch angle and set-point angles stay `measured`: they cite the
beech and ash QSM medians [DM], other species, and their rows say so.

The tube sides are not inputs. The rules file has no `tubes.sides` or `lite.tube_sides`: the mesh
chooses a tube's sides and axis rings when it is cut, from the piece's `view.nearest_m`. A kink
that would show is rounded by an arc that may take the whole of a band its neighbour does not
need, so the detail check is quiet and the bar has no pinned output. A bend whose bands leave no
room for an arc wider than the tube would stay the skeleton's sharp crease where it does not show,
as a limb can turn sharply; neither sweetgum piece has one.

## Ranges and the fit

One range: `spread_of_height` 0.47 to 0.83, from NC State Extension (40 to 50 ft over 60 to 100
ft) and UF/IFAS ST358 (35 to 50 ft over 60 to 75 ft). These are mature trees; young trees grow
in a narrow pyramid, so a young tree may sit low in the band. No source gives a crown base or a
codominant fork for a young sweetgum, so those ranges are left out and `reference-range`
reports them as not judged.

`apical.control` is the one fitted input. At 0.54 (fitted with alpha 18), the kit's
alpha 16.75 grows a 9.5 to 9.7 m tree in 6 years, outside the grower's scale guard. On seeds 1
to 4 at 3.87 m:

| apical.control | seed 1 | seed 2 | seed 3 | seed 4 |
| --- | --- | --- | --- | --- |
| 0.48 | 0.722 | 0.777 | 0.593 | 0.884 (out) |
| 0.50 | 0.813 | 0.794 | 0.828 | 0.771 |
| 0.52 | 0.642 | 0.644 | 0.663 | 0.666 |

0.50 passes on all four seeds with a scale of 0.76; 0.52 also passes but scales the tree by
0.56, which shrinks each leaf to 56% of its cited size. So 0.50.

Held-out seeds 5 to 8 at 0.50 (spread / height):

| Seed | Full, 3.87 m | Lite, 3.17 m |
| --- | --- | --- |
| 5 | 0.915 (out) | 0.863 (out) |
| 6 | 0.809 | 0.707 |
| 7 | 0.766 | 0.802 |
| 8 | 0.765 | 0.683 |

Seed 5 misses the band's top at both sizes. The full trees of seeds 6, 7 and 8 pass every check.
The bar uses seed 6, the first of them, for both sizes. The two are
different trees: the full one grows 6 years and the lite one 5, with the coarser lite inputs.

## What the page camera shows

An open young tree, taller than wide, with star leaves on upright limbs. The trunk forks low into
several upright leaders rather than one straight central leader, and four root flares spread at
the base. A real young sweetgum keeps one leader in a narrow pyramid; this grower does not reach
that form at this age.

## Checks

`uv run model-kit gate bars/04-sweetgum/scene` prints `passed`. The plant checks
`reference-range`, `taper` and `leaf-angle` are registered with bar 02's rebuild; on this
scene they were run directly, with their plants, and passed.

## Sources

- Krinard, R. M. and Johnson, R. L. 1985. Eighteen-year development of sweetgum plantings on two
  sites. Tree Planters' Notes 36(3): 6-8.
- NC State Extension, Liquidambar styraciflua.
- Gilman, E. F. et al. UF/IFAS ST358, Liquidambar styraciflua.
- Virginia Tech dendrology fact sheet, sweetgum.
- Orwa, C. et al. 2009. Agroforestree Database 4.0.
- Okabe, T. 2016. Acta Societatis Botanicorum Poloniae, doi 10.5586/asbp.3527.
- Chianucci, F. et al. 2018. Annals of Forest Science, doi 10.1007/s13595-018-0730-x.
- Demol, M. et al. QSM trees, doi 10.5281/zenodo.4557401 (CC-BY 4.0).

## Taste read

On the sheet the pieces read as good enough for scenery. Two things are noted, neither broken: the redbud crown sits a little off the trunk in two clumps, and the sweetgum forks low into several stems. Outline: none (`dials.edges.outline` stays null), because an outline on every leaf turns a crown solid ink.
