# model-kit: instructions for coding agents

Follow these steps for any 3D piece you build or check with Blender: a prop, a part of a stage, a
character or a tree. A piece is one object a game loads. Never pick a size, a viewing distance or
a limit so that a check passes. Measure it, cite it, or ask the person.

`model-kit guide --where` prints where this install keeps its bars, its kind rules, its
browser files and [REFERENCE.md](REFERENCE.md). Paths below that start with `bars/`, `kinds/` or
`js/` are inside those folders. If the shell does not find `model-kit`, the kit is a dependency of
this project: write `uv run model-kit` in every command below.

## 1. Name the piece and its kind

Write down what the piece is, how big it is in real metres, and how it is used. Then name its kind:

- an assembly: a hard-surface piece built from parts that sit on each other (a lamp, a guitar, a
  truss). Read `kinds/assembly/rules.md`.
- a branching piece: a plant whose limbs fork from a parent and carry leaves. Read
  `kinds/branching/rules.md`. Trees are grown, not modelled: see "The tree grower" in
  [REFERENCE.md](REFERENCE.md).
- a rigged piece: a body with bones, a skin and clips. It follows the assembly rules and the body
  and clip checks.

## 2. Find the nearest bar

A bar is a finished reference piece. Most pass every check; the README of one that does not says
which findings stay and why. `bars/INDEX.md` lists each bar with what it fits and what it is wrong
for. Pick the bar that fits the piece and read its `README.md`.

- **Copy:** the bar's folder shape fits. Copy every file its README lists under "What is
  in the folder", but not its pack, .glb, sheet and scene, which the build writes. Put them in one
  folder of the project and change what the piece needs. `build.py` runs in plain Python
  (`model-kit build build.py`) and starts Blender itself; the Blender script builds the parts and
  writes the pack, the .glb and a scene folder. `03-chibi`, the rigged bar, differs: its pack is
  written by hand, so copy that too, and `rebuild.py` is the script to give to `model-kit build`.
- **Build:** no bar fits. Use only the kind's rules, and tell the person that no bar covers this
  piece.

## 3. Say how the piece is seen

Before building, write the piece's `view` in its pack: `nearest_m` and `farthest_m`, each with a
why from how the piece is used (`why` and `farthest_why`). A held instrument is seen from about
half a metre; a tree from its path. If you do not know, ask the person. Never pick a distance so
that `detail` or `coplanar` passes.

## 4. Build, then run the gate

A flat-colour piece needs no material records: make its materials with `build.slots`. A piece
whose surface is more (a clear coat, a brushed highlight, a painted wood grain) gets a `materials`
table in its pack. Write each record, with a `why`, in a file `{"materials": {...}}` (one key per
material), never in the pack by hand. Load it with `load_materials`, make the Blender materials
with `build.materials(table)` and pass the table to `PackBuilder(materials=table)`, which writes
it into the pack. A
patterned material also needs the part's UV set 0 in real metres: call `build.uv_box` or pass
`uv=` to `extrude_profile`. [REFERENCE.md](REFERENCE.md) lists the fields and what the loader
refuses. Never put a value in a record that you chose so that a check passes.

Set `MODEL_KIT_BLENDER` to the Blender executable and run the piece's `build.py` with
`model-kit build`, which uses the Python that has the kit. (In a copy of `03-chibi` the script is
`rebuild.py`.) Then run the gate on the scene folder it wrote:

```bash
model-kit build build.py
model-kit gate <scene>
```

It prints `passed`, `partial` or `failed: n`. A partial run is not a pass: a check could not
measure something or could not show that one of its rules can fail, or the run had nothing to judge,
and the lines above it say what is left out. `cannot start` with a file's name means that the gate
refuses that file, for example because it lacks a part or holds a value that is not a number. The line
gives the reason: fix the build and run it again, never edit the scene. Fix each failure, build
again and run the gate again. An allow line (`check | item | reason`, in a file named by
`--allow FILE`) excuses one finding and needs a reason
a stranger would accept, never "it passes this way". A bar may keep its allow file beside its
`bar.json`, named in `files.allow` (a `.allow` file); the bar tests then gate its scene with it.

While you edit one piece, gate the whole scene folder with `--pieces <pack>:<piece>`. Never
build one piece over the whole scene's folder. The part checks then measure only that piece; the
layout, clip and export checks still run on the whole scene. A scoped run always prints `partial`:
it is never a pass. Before you show the piece or merge, run the gate on the whole scene once,
without `--pieces`. Only a gate run on the whole scene is a pass.

The failure lines are the last lines on stderr, above the status line. Each check prints a
`time:` line; `--timing FILE` appends the times to a file. A run that stops with
`cannot start: BlindCheck` has printed its real findings above that line: fix those too.

If the pack cannot say how a part is really held, stop and tell the person what is missing. Never
remove a part's `on` or `rests_on`, or list it as an anchor in `hosts`, to make a check pass.

## 5. Look at the piece

The gate checks numbers. It cannot tell whether the piece looks right. After it passes, draw the
piece beside its bar at one scale:

```bash
model-kit sheet <name>.pack.json --piece <Piece> --style style.json --bar <slug> --out sheet.png
```

`<slug>` is the folder name of the bar you picked in step 2, such as `09-armchair`. Write
`--bar none` when no bar fits. Without `--bar` the sheet draws the default bar of the piece's
class, which may be another object.

Read `sheet.png`. Compare the piece with the bar: its size against the 1 m post, its outline, its
parts. Fix what looks wrong, then run the gate and the sheet again.

## 6. Bake the light

Skip this step when the scene is lit live. To bake light into a scene, write a stage file for one
layout: its lights, grouped in layers, its stage cameras and the placements that move (`live`).
[REFERENCE.md](REFERENCE.md) lists the fields. A light that sits in a fixture (a lamp, a
lantern) is declared on that piece, and the stage file gives it a layer. A light with no fixture
(a window, a sky, a sun) is written in the stage file, with its place and kind taken from the
scene's real light. Take each camera's distance from the piece's `view`. Never pick a density or a
sample count so that a check passes.

A shiny surface (metal, clear coat, glass) in a `full` bake reflects a picture, not the light map.
Declare it with a `reflections` block in a version 2 stage file (an `indirect` stage refuses it):
each point is a place in the layout where the bake takes a 360 degree picture of the lit scene,
and each needs a `why` for its place. A picture is exact only at its point, so a part far from
its point shows a shifted reflection: put the point near the parts that mirror it, and add a
point for a part far from the rest. `placement_reflection` names a placement's point; a
placement it leaves out takes the point nearest the middle of its box. Never put a point inside
a closed part: the bake stops. `size` is the picture's width in pixels (the height is half) and
is optional (default 512), and `samples` is optional.

```bash
model-kit bake <scene> --stage stage.json
```

Run it on the scene folder after the build has written it, because a build replaces the folder.
The bake writes `<scene>/bake/`: one picture per layer and `bake.json`. It refuses a folder that
already has one; add `--replace` to bake over it. Read the picture sizes it prints.
Read the `TONE` lines too: each still surface's base colour, brightest first. They say where to
look and are never a pass.

The bake prints more lines. None is a pass. Each says where to look:

- `CUT proposed N polygons, kept M` and `CUT <placement>: n polygons cut, A m2 hidden`: the bake
  cut a polygon that a camera sees only in part, along the outline of the piece that stands on
  it, so the hidden part takes no room in the light map. `kept` is how many of the proposed cuts
  stayed; the rest were undone because they did not part a hidden piece from a seen one. A `CUT
  skipped` line names a polygon left whole because its pieces did not cover it exactly, and `CUT
  <part>: finish left polygon <i> whole` one whose triangles did not cover it. `CUT <part>: the
  cut changed polygon <i>'s area from <a> to <b>` says the cut lost or doubled some of that
  polygon (two faces on the same corners do this: give each side its own); tell the person. `CUT
  <part>: <cut|finish> made n triangles of no area: t turned, d dropped, l left`: a triangulation
  of the cut made triangles of three corners on one line, to within float32; each was turned into
  its neighbour or dropped, and one left joins no two pieces. It says where to look, never a fail.
- `ROWS <part> region <r>: laid straight, n rings, area x<a>, inner ring x<g>`: a tube of the part
  is a turned band (a lathe's cone or cylinder face), so the bake laid it straight: each ring
  round its axis is one texel row, and a contact edge round it (a tape on a shade) draws as an even
  line, not a row of beads. A smaller ring gets more texels, by the radii's ratio (`inner ring`);
  a cone that runs close to its apex can nearly double its area, and a band with a narrow neck can
  grow more. Both numbers count only what a camera sees. `ROWS <part> region <r>: left as
  unrolled: <reason>` names a tube that is no turned band (its rings are not circles round one
  axis, it is a flat ring, or a polygon would flip): it keeps the unwrap's layout, whose rings
  may cross the rows. Islands are packed turned by quarter turns only. Neither line is a pass.
- `REGIONS <part>: <shape> n; ...`: how many smooth regions of the part were unwrapped as each
  shape. It is information only.
- `BAKE device <device>`: what the light was baked on, a GPU backend's name or `CPU`. `CPU` when
  you expected a GPU means a slower bake, not a wrong one.
- `GLOW <placement>: <parts>: the material glows by itself; ...`: a part's own material carries a
  glow (a screen, a sign). The bake switches it off, so no layer and no reflection picture holds
  light from it, and the page still shows the part glowing. When the glow should light the pieces
  round it, give the piece a light there.
- `BAKE samples: N baked (two bakes of n); the stage asked for M`: the stage's `samples` cannot be
  split into two equal bakes, so the bake used N.
- `STRIPS <placement>: n bands, n stretched, n widened`: how many thin islands the bake laid as a
  straight strip, so `seam-jump` can read their seams. No island is laid longer than its own
  length plus the strip width; one that no stretch within that widens is laid on a square of that
  side ("widened"). A `STRIPS <placement>: not laid: <what>`
  line is an island left as the unwrap made it; `seam-jump` may then be unable to read its seams
  and the gate reads `partial`. `STRIPS <placement>: n flat specks laid as one point`: an island
  with no width beyond float noise takes no room and no light; no pixel of it is ever drawn.
- `SHAPE <piece>: not compared with the scene folder: <file> is Draco-compressed`: the bake refuses
  a pack's .glb whose triangles are not the ones the scene folder holds, because no check measured
  them. It cannot read a Draco-compressed file, so look at that piece yourself.
- `SHAPE <placement>: its baked parts stand up to <x> from the scene folder's`: the corners of a
  compressed .glb, or of a pack built far from the origin, are not exactly the scene's. `bake.json`
  keeps `<x>`, in project units, and `bake-files` allows that much later. A small number is
  expected. A large one means that the .glb and the scene folder do not come from one build: build
  the pack again and bake again.
- `NORMALS <part>: file normals not kept (<reason>)`: the bake could not keep the normals the
  pack's .glb stores for that part (a Draco-compressed mesh is one reason), so it reads the
  normals Blender holds after the import, which can differ from the file's by about 3e-4. A
  flat sliver may then be parted from its own face.
- `SEE grid-marked <g>, centroid-marked <c>, unseen <u> of <n> polygons`: what one camera pass
  marked seen, by a grid ray or by the ray to a polygon's centre. `SEE ring added <r> polygons
  beside seen ones, <a> more by aimed rays, <k> held against another part kept out; unseen <u> of
  <n> polygons`: the polygons that share an edge with a seen one take room in the light map too, so
  a face seen only in part between the rays does not draw black; one lying against another part does
  not. From there the bake follows a narrow gap from polygon to polygon while an aimed ray meets
  the next one.
  Each says where to look, never a pass.
- `REFLECT <point> <layer>: mean radiance <x>, <w>x<h>, <n> bytes`: one reflection picture was
  written. The mean is a plain mean over the picture's pixels, with the poles counted more than
  once, so it is not a physical average.

Then run the gate on the whole scene. Four checks read the bake: `bake-files`,
`lightmap-overlap`, `seam-jump` and `lightmap-density`. When `lightmap-density` names a
placement, first look for a smooth bevel narrower than one shipped texel on a part of it (see
"Baked pieces" in `kinds/assembly/rules.md`): remove the bevel, or widen it (a wider bevel was not
measured), and bake again; if the piece needs it, stop and tell the person. Otherwise raise
`texels_per_m`, or that placement's own `placement_texels_per_m`, and bake again. Never lower a
check's factor. In `full` mode a hard direct light (a small point, a sun) may never pass
`lightmap-density` at a usable size: use soft lights, bake `indirect`, or ask the person. When
`seam-jump` fires, stop and tell the person the finding lines. The check already allows the step
that some share of the bake's own lamps can make across a bent seam, as Cycles lights it, with
neither side given more lamp light than it holds. So a finding is a step that neither the bend
nor the lamps explain: an island lit wrong, or bounced light grazing the seam. A sky light's
direct light gets no lamp term: it counts as bounced light. What stays hidden: an island lit
wrong by less than some share of a lamp could make. Where a lamp stands wholly behind one side,
the lit side may be brighter by up to all the lamp gives it, so a lit island too bright is found
only once it holds more than the whole lamp gives it. When `seam-jump` says the picture has too few
texels to judge some seams, the run is `partial`: the surface turns too fast there for the picture
(a thin cord, or a bevel only a few texels wide). Raise `texels_per_m`, or that placement's own
`placement_texels_per_m`, and bake again, or make the cord thicker, or make the bevel wider or
leave its edge hard ("Baked pieces" in `kinds/assembly/rules.md` gives the widths measured). Do not
read the missing finding as a pass.

To see the bake against live three.js light, run `model-kit bake <scene> --stage stage.json
--compare`. It keeps an existing bake (and stops when the stage's lights, layers, mode
or live pieces changed since: add `--replace` to bake again), renders each stage camera in Blender and in a browser, and
prints one number per camera. The number says where to look. It is never a pass. Its live
stand-ins differ: the sun is measured, a point light uses the physical factor 1/(4 pi), a spot and
a hemisphere are unmeasured, and an area light has none (it prints a note). A point or spot
stand-in takes the same scale factor as the bake. `--look NAME` draws both pictures at the stage's
look of that name; a glow part (an object a light lists in its `glow`) then shows its layer's
colour times `glow` times its own base colour in both and lights nothing. `--compare-size N` sets the long side in pixels
and `--compare-samples N` the Cycles samples. A look picture is never a pass.

The browser pictures come from a software renderer, the same on every machine. To judge how the
piece looks to a visitor, add `--compare-gpu`: it draws on this machine's graphics card, and stops
where Chromium finds none.

The compare may print `COMPARE note: camera '<name>' stands in the plane of a vertex of <names>:
a software renderer draws those triangles wrong; move the camera or the part.` The software
renderer misdraws a triangle that has a vertex in the camera's eye plane and reaches into the view;
a graphics card does not. The note says where to look and is never a pass or a fail. Move the part's
edge, or the camera, so the plane misses the vertex. Never move a camera off the piece's `view` to
make a picture come out right.

A rough see-through surface changes in the browser with the camera's distance and the picture's
size, and can get lighter or darker: three.js blurs what shows through it by a number of pixels, not
a length, so it takes in the light or the dark beside what stands behind it. It is a limit of
three.js ("`bake --compare`" in [REFERENCE.md](REFERENCE.md)), never a reason to change the material.

To show the bake in a page, use the kit's light mixer, `js/bake-mixer.js`. Never write another
one: the units are easy to get wrong. Copy it with the `vendor` folder beside it, and map `three`
to the page's three.js in an import map, as `js/compare.html` does. The comment at the top of the
file shows the calls. `applyBake` returns how many parts got a light map: compare it with the
number of parts in `bake.json`'s `uv_channel`, because fewer means that some part draws with no
bake. An `indirect` bake also needs `liveLights` for its direct light, and a lamp's shade needs
`glowParts`.

## Changing the kit itself

These rules are for work on this repository, not on a project that uses it.

- `uv run pytest` runs the tests. Tests marked `blender` run only when `MODEL_KIT_BLENDER` is set.
- `uv run --extra browser pytest -q -n auto --dist loadgroup` runs the whole suite, Blender and
  browser tests included, on two of every three cores (in a clone that has the `Makefile`,
  `make test-all` runs the same). Each test file stays on one worker, so a file's shared Blender
  build or bake runs once; the cases of a file marked `spread_by` run apart. A test's id then ends
  in `@` and its group: leave that off to run it alone. pytest saves failures under those ids, so
  `--lf` finds them only with `-n` and `--dist loadgroup` again. Set `MODEL_KIT_BLENDER` first. Use
  plain `uv run pytest path::test` for one test: it starts faster and is easier to debug. With
  `MODEL_KIT_DEVICE=GPU`, run the suite one test at a time.
- A test that takes too long fails, and so does a test file whose tests take too long together. In a
  file marked `spread_by`, each case (one bar, for example) counts on its own. The message names what
  was slow. The limits are `TEST_SECONDS` and `GROUP_SECONDS` in `test/conftest.py`, set for a 4-core
  Linux machine. The shorter of clock time and processor time counts, so a test that runs on one core
  is not slow because the machine is busy.
- `uv run model-kit profile <blender script> [--blend B] [--top 30] [-- args ...]` profiles a
  script that runs inside Blender (a bar's `*_build.py`, never the `build.py` that starts Blender)
  and writes `<script>.prof` in the current folder.
- A long solve writes one flushed line per solved key to stderr (clip, key, chain, seconds). Run
  the build in the background with stderr in a log and read the log's tail. The lines come live
  when the solve runs in plain Python; a script that solves inside Blender shows them only when
  Blender ends.
- `uv run --group qsm python -I tools/qsm_to_skeleton.py <model.mat> <out.skeleton.npz>` converts
  one TreeQSM scan into a measured-tree skeleton. It needs scipy.
- After editing a `bar.json`, run `uv run model-kit bars` to rewrite `bars/INDEX.md`; `--check`
  exits 1 when the file is stale.

### Adding a check

A new check meets the standing rule:

- it rests on a general principle, with a cited source;
- its plants (faults planted on purpose) are caught on at least 2 different pieces in pytest;
- each of its rules has a name (`rules`, `Finding.rule`, `Plant.rule`) and a plant of its own, or the
  check has one rule and is listed so in `test/core/checks/test_rule_tags.py`;
- it is quiet on the known-good set;
- no limit, range, window or station set is chosen so that a check passes. A range or limit taken
  from what a model's own clips already do is tuning.

No triangle count is a pass or fail line anywhere in kit code. A count may be printed or recorded,
never compared with a limit.
