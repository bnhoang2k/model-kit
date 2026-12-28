# model-kit reference

Everything the kit does, for a person or an agent that needs the detail. Start with the
[README](https://github.com/bnhoang2k/model-kit#readme); an agent follows [AGENTS.md](AGENTS.md).

The `core` package is plain Python and numpy and never imports Blender. The `blender` package
holds the code that runs inside Blender; `model-kit` starts Blender itself, from
`MODEL_KIT_BLENDER`.

## Commands

`model-kit <command>`, or `uv run model-kit <command>` inside a clone of this repo. Exit 0 is done,
1 is a finding, 2 is a run that could not start or was not ok.

- `init [--dir D]` installs this release for a project and adds one line to its `CLAUDE.md` (made
  if missing; beside an `AGENTS.md`, the new file imports it) and to its `AGENTS.md` when it has
  one. Inside a Python project (a `pyproject.toml`) it adds the kit as a uv dependency; elsewhere
  it installs it as a uv tool. `--dir` names the project folder (default: the current one). A
  second run changes nothing.
- `guide [--where]` prints the steps a coding agent follows ([AGENTS.md](AGENTS.md)). `--where`
  prints where this install keeps its bars, its kind rules, its browser files (`js`) and this file.
- `build <build.py> [-- args ...]` runs a piece's build script in the current folder, with the
  Python the kit is installed in, and exits with the script's own code. It works for a uv tool and
  for a dependency alike; after a uv tool install, plain `python build.py` does not find the kit.
- `gate <scene> [--checks a,b] [--allow FILE] [--timing FILE] [--pieces KEYS]` runs the checks on
  a saved scene folder. With no `--checks`, every registered check runs. Stdout is one status
  line: `passed`, `partial` or `failed: n`. Stderr comes in this order: coverage lines, one
  `time: <check> | real <s> s | coverage <s> s | plants <s> s` line per check, allowed lines,
  then the failure lines last. `--timing FILE` appends one JSON line per check and phase to FILE
  (fields: scene, kit, check, phase, seconds, loadavg_1m, pieces; `pieces` is the sorted keys of
  a scoped run, or null). The file's folder must exist, or the run cannot start (exit 2). Times
  are recorded, never judged: no time is a pass or a fail. A blind check exits 2 with nothing on
  stdout. A check is blind when it misses the fault planted on the real part and, for a check that
  has one, the same fault on a dummy added beside it. When only the dummy shows the fault the run
  goes on and prints a coverage line, `<check>: self-test proved on a dummy, not on this part
  (...): <item>`. A check whose every plant was skipped, because the parts it could plant on
  already have an allowed finding, is proved on a dummy too, and with none the run reads `partial`.
  In a check with several named rules this holds for each rule.
  A rule that no plant stands for is not proven, so the run reads `partial` and prints
  `<check>: no fault planted for these rules, so a blind one would not show: ...`; a `not applicable`
  line that names the rule is the one other answer. A check that plants nothing while the scene holds
  something for it reads `partial` too, and so does a run in which no check found anything to judge
  (`gate: no check of this run had anything to judge ...`, for example a clip check on a scene with
  no clip), or a scene that holds no geometry for a piece its pack lists (`gate: skipped (no
  geometry in the scene): <pack>:<piece>`). A scene file that lacks a part, bone, contact group or
  carried prop that the pack or the clip lists, a body part with no surface, a bake record that
  leaves out a baked part, or a `NaN` or an infinity in any file but a picture is refused with its
  name and place (`cannot start`, exit 2); `bake-files` and `seam-jump` report a light picture
  that holds one. A blind run first finishes every check and prints its lines, then one
  `cannot start: BlindCheck: <check>: <item>; <check>: <item>` line naming every blind item. A
  blind run appends its timing rows too. Only a run on the whole scene is a pass. To iterate on
  one piece, add `--pieces <pack>:<piece>` (comma-separated keys; see [AGENTS.md](AGENTS.md)
  step 4): the part checks measure only those pieces, and the run always prints `partial` (exit
  1). An empty, repeated or unknown key cannot start (exit 2).
- `sheet <pack.pack.json> --piece P --style S [--bar auto|<slug>|none] [--bars DIR]
  [--out sheet.png] [--views page,front,...]` renders a piece beside its bar. It needs Blender
  (`MODEL_KIT_BLENDER`) and the sheet extra (Pillow). A part whose base colour is a picture is drawn
  in the picture's mean colour, and one painted on its corners in the mean colour of its faces by
  area. A piece that hangs under its origin is drawn whole.
- `profile <blender script> [--blend B] [--top 30] [-- args ...]` runs a script under cProfile
  inside Blender, writes `<script>.prof` in the current folder and prints the top functions by
  cumulative time. The script is one that runs inside Blender, such as a bar's `*_build.py` with its
  own arguments after `--`, and it calls `runner.done()` as its last step. A `build.py` that starts
  Blender itself (`install_bar`) stops there with a plain line.
- `bake-web <scene>` writes each layer picture and each reflection picture of an existing
  `<scene>/bake/` again as a `.png` beside its `.exr`: the float picture packed into an 8-bit PNG
  (shared exponent in alpha, off by at most 1/256 of a pixel's largest channel), for a page on a
  host that serves no `.exr`. `bake` writes these itself; this is for an older bake. A page reads
  them with `bakeFromPngFiles` in `js/bake-mixer.js` ("Light units in the mixer" below).
  The repository ignores them under `bars/*/scene/bake/`.
- `bake <scene> --stage FILE [--replace] [--timeout SECONDS] [--compare [--lights FILE | --look NAME] [--compare-size N] [--compare-samples N] [--compare-gpu] [--compare-out DIR]]` bakes a
  stage's light onto a lightmap UV of every still piece and writes `<scene>/bake/`. It refuses a
  scene that already has one unless `--replace` is given. Blender writes into
  a work folder of its own, `<scene>/bake.partial-<process>-<run>/`, which takes the place of
  `bake/` only when the run succeeds, so a failed or stopped run leaves the old bake as it was,
  and two bakes of one scene never mix. The next bake clears what a stopped one left. It knows
  that folder by the file `.model-kit-run` in it: a folder of your own (`bake.old-good`) is never
  touched. A finished bake that cannot take its place is kept, and the message says where. A bake
  that takes longer than `--timeout` (3600 seconds when left out) is stopped. The lines it
  reports are printed as they come. See "Light bake" below. It needs Blender
  (`MODEL_KIT_BLENDER`).
- `bars [--root bars] [--check]` writes `<root>/INDEX.md`. With `--check` it exits 1 when the
  file is stale and writes nothing.

## Checks

This table says what each check is for. What a check measures, its limits, their sources and its
plant (the fault it plants on purpose and must catch) are written in one place:

- A check of the parts of a piece has a section in its kind's rules: `assembly/rules.md` or
  `branching/rules.md`, in the kinds folder that `model-kit guide --where` prints.
- A body, clip, layout, bake or file check declares no kind and has no section there. Its text is
  at the top of its module, in `core/checks/` beside the kinds folder (`seam-jump` is
  `seam_jump.py`).

A new check must meet the standing rule in [AGENTS.md](AGENTS.md).

All checks, by what they judge:

| Group | Check | It fails when |
| --- | --- | --- |
| Parts and assemblies | `crossings` | a solid part is sunk more than halfway into another |
| | `take-apart` | a group cannot come out of the assembly in any direction without cutting another |
| | `floaters` | a part does not reach something that stands |
| | `bearing` | a part is not held the way ordinary assembly holds it |
| | `receiver` | a guest does not seat on the mount it names, or the mount does not take that piece |
| | `connectors` | a cable end misses the mount it plugs into, or the cable is longer than its cap |
| | `keep-off` | a mount lands on a spot its piece says to keep clear |
| | `clearance` | two pieces side by side are neither joined nor a finger's width apart, or what a piece rests on does not lie under it |
| | `standing` | a placed piece has nothing under it and no mount holds it |
| | `seat-fit` | a seat is deeper than the sitter's thigh |
| | `mirror-exact` | a declared mirror part is not the exact reflection of its twin |
| | `done` | a piece does not say what done looks like or how big it is |
| Surfaces and lines | `topology` | a part is not one closed, outward surface, so its outline would break |
| | `markings`, `markings-flush` | a print, paint film, inlay or screen image is built as a solid part |
| | `inset-seat` | a printed or inset part lifts off its host's surface or weaves through it |
| | `near-crease` | a drawn line stops mid-surface or flickers as an angle moves |
| | `detail` | a curve is blockier, or finer, than the eye sees at the nearest viewing distance |
| | `coplanar` | two faces lie closer than the depth buffer resolves, so they would flicker |
| Bodies and clips | `must-touch` | a hand, foot or held prop does not touch what it holds |
| | `reach`, `solver-error`, `trace` | a clip target is out of reach, missed, or points at a stale spot |
| | `overlap`, `stress-poses` | a posed body sinks into itself or a prop, in a clip or at a joint's range end |
| | `bend-quality` | a limb loses girth or collapses as it bends |
| | `clip-hygiene` | a planted foot slides, fast or slowly, or a clip pops, floats off the floor or uses a hidden prop |
| | `frames`, `sides`, `mirror-pair` | a point is read in the wrong frame, a hand is on the wrong side, or a mirrored clip is not mirrored |
| | `no-fallback` | a build falls back to a guess when an anchor is missing |
| Grown plants | `limb-seat`, `floor-organic` | a limb or leaf does not sit on its parent, or dips into the soil |
| | `crossing-organic`, `near-miss-organic` | two limbs grow through or graze each other |
| | `taper`, `leaf-angle` | a limb thickens toward its tip, or leaves lie at angles real crowns do not show |
| | `reference-range` | a grown tree's size and form fall outside its species' cited ranges |
| | `skeleton-match` | the shipped mesh is not the mesh the skeleton makes |
| Baked light | `bake-files` | `bake.json`, the pictures on disk, the layout that was baked and the pieces it places disagree |
| | `lightmap-overlap` | two parts claim one texel of the light map |
| | `seam-jump` | the light steps across a lightmap seam by more than the bend there explains |
| | `lightmap-density` | the light map is too coarse to hold a placement's light |
| Export | `export-hygiene` | the .glb's node table disagrees with the pack that made it |
| | `material-export` | a pack's materials and the packed or baked `.glb` that carries them disagree |
| | `pattern-blank` | a picture a material carries in the packed or baked `.glb` holds one value and draws nothing |
| | `coverage` | an exported part or clip is measured by no check in the run |

## Light bake

A bake writes the light of one layout into pictures, so a game reads the light from a texture
instead of computing it. Think of it as photographing the lamplight once and pasting the photo on
the objects. A part gets a lightmap UV (a second set of texture coordinates, one island per
smooth region of the part), and each light layer becomes one picture.

### The stage file

The stage file, of any name, passed as `--stage FILE` (bar 05 keeps `stage.json` beside its scene
folder; parsed by `core/manifest/stage.py`; the glTF frame). Positions, `size` and `radius` are in
the layout's units, as the layout's own positions are (at 0.5 units per metre, a 5 cm bulb has
`radius` 0.025); only the densities are per real metre. In
a version 2 stage, the bake multiplies a point, spot or area light's strength by `units_per_metre`
squared, because the light's falloff is measured in layout units and a look's strength is per real
metre. A sun and a hemisphere take no factor, and a version 1 stage takes none. `bake.json`'s
`baked_lights` records the strength after the factor.

- `stage`: the file version, 1 or 2. `layout`: the layout the bake lights. The six keys
  `piece_lights`, `looks`, `work_areas`, `full_layers`, `reflections` and `placement_reflection`
  (below) need version 2; a version 1 file refuses them.
- `mode`: `indirect` bakes only light that bounced at least once. `full` also bakes the direct
  light from the lamp itself. `full` needs soft lights (an area light, a big point radius) or far
  more pixels to pass `lightmap-density`: the hard shadow edge of a small light changes with every
  doubling of the density, so the bake never converges.
- `full_layers` (optional): the layers of an `indirect` stage whose direct light is baked as well.
  Name a soft light that the scene should block, such as the sky over a room with a roof: a live
  hemisphere light passes through the roof and walls, and the baked one does not. A page makes no
  live light for these layers, so a live placement gets none of their direct light. A `full`
  stage refuses the key.
- `texels_per_m` sets the density of texels on a surface, for a piece seen from 1 m: a piece
  gets `texels_per_m / view.nearest_m` texels per metre in the shipped picture (twice that on the
  doubled grid the bake renders), so a piece seen from 0.5 m gets twice the density. The optional
  `placement_texels_per_m` maps a still placement id to its own density, for a placement that
  `lightmap-density` names while the others converge; a placement not listed uses `texels_per_m`. `samples` and
  `seed` set the Cycles noise. A picture's side is not set in the stage: the bake packs the islands and
  records the side as `size` in `bake.json`.
- `layers`: one picture per name; each holds at least one light, piece light or work area.
  `live`: the placement ids that move, which the bake leaves out (at least one placement must
  stay still).
- `lights`: an id to `kind` (`sun`, `point`, `spot`, `area`, `hemisphere`), `position`, `layer`,
  and the fields the kind needs: `direction` (sun, spot, area), `size` [w, h] (area), `cone_deg`
  and `blend` (spot), `radius` (point, spot, optional), `sky_ground` (hemisphere).
  `radius_m`, its old name, is refused: the number was never in metres.
  A layer takes one `sky` and one `ground` hemisphere light: a second of either is refused.
- `cameras`: an id to `position`, `target`, `fov_deg`, `aspect`. A face no camera ray reaches
  takes no room in the light map, unless it shares an edge with a seen face of its part: the
  rays are samples, and a face seen only in part between them would draw black. A face no ray
  reaches that lies against another still part (hidden by contact) never takes room. A part no
  camera sees has no lightmap and is listed `unseen`.
- `piece_lights`: a fixture's light is written on its piece, not in `lights`. A key
  `"<placement id>.<light id>"` (two names joined by one dot) maps to `{"layer": ...}`, the layer
  that light bakes on. Every light a placed piece declares must be named here: a light with no
  entry stops the bake, and so does a key that matches no declared light. A piece light on a
  `live` placement is refused, and so is a version 1 stage file over a piece that declares a
  light.
- `looks`: a look name to, for every layer of `layers`, `color` (linear RGB, each 0 or above),
  `strength` (0 or above, per real metre) and an optional `glow` (0 or above): the display
  strength of that layer's glow parts, the parts a piece light lists in its `glow`. A look must
  name every layer, because the mixer would otherwise light a forgotten layer at white and
  strength 1. `model-kit bake --compare --look NAME` reads a look: both pictures draw
  each layer at the look's colour and strength, and each glow part at its layer's colour times
  `glow` times the part's own base colour (light through a cloth takes the cloth's colour).
- `work_areas`: an id (not the id of a light) to a region lit for the figures in it: `subjects`
  (placement ids) and `points` (fixed points), at least one of the two, in the layout's units;
  `height` (above 0), `margin` (0 or above), `blend` (0 to 1), `layer`, and optionally
  `direction` (y below 0, default straight down) and `radius` (above 0). An area becomes one
  spot light, `height` above the centre of its subjects and points, aimed along `direction`, with
  a cone that holds each of them and a level circle of radius `margin` round it, whatever their
  heights and the tilt. An area whose subjects stand on one spot with `margin` 0 is refused, and
  so is one with a subject at or above the light, or one that needs a cone of 90 degrees or more
  to a side.
- `reflections` (`full` mode only; an `indirect` stage refuses it, because its page keeps live
  direct light and a baked reflection of the lit scene would count that light twice): a point id
  to `position` (layout units and axes, as a light's), `why` (required: why the point stands
  there), and optionally `size` and `samples`. At each point the bake renders one 360 degree
  picture per layer, a picture of the lit scene, which a shiny surface in a page mirrors.
  `size` is the picture's long side, its width in pixels; the height is half. It is an even whole
  number of at least 2, 512 when left out. `samples` is 1 or above, the stage's `samples` when left
  out. A reflection picture is exact only at the point it is taken from: a part far from its point
  shows a shifted reflection.
- `placement_reflection`: a still placement id to the id of the point it mirrors. It needs
  `reflections`, names a point of it, and cannot name a live placement (a live placement takes no
  point). A still placement it leaves out takes the point nearest the middle of the box round its
  meshes, as placed; on a tie, the point listed first. A point that lies inside a closed still
  part stops the bake, naming both; an open mesh (a sheet, an open shade) has no inside and never
  stops it.

A layer bakes at white and strength 1. The colour and strength it shows are set outside the
bake: in the `--lights` file of `--compare` (per layer `color`, `strength` and `glow`), in a
look of the stage file (`--compare --look NAME`), or by the page that mixes the layers.

### What the bake does

`bake` runs these steps in Blender, in order. Each prints a line that says what it did. None of
the lines is a pass.

- Compare the shape: before Blender starts, each piece's triangles in its pack's .glb are compared
  with the ones in the scene folder, to within float32. The checks measure the scene folder and
  the bake lights the .glb, so a .glb that was exported again or edited after the build is
  refused: build the pack again. `SHAPE <piece>: not compared with the scene folder: <file> is
  Draco-compressed` says that the kit cannot read the triangles of that file. The bake still runs.
- Place: it imports each placement's piece from its pack's .glb. For each mesh it keeps the normal
  the .glb stores at each corner (the file normal). Blender gives an imported normal back moved by
  up to about 3e-4, which is more than `seam-jump`'s precision rule allows, so the bake decides
  smooth regions from the file's normals, not Blender's. A mesh whose file normals cannot be kept
  reads Blender's, and `NORMALS <part>: file normals not kept (<reason>)` says why: a
  Draco-compressed mesh (the kit's .glb reader does not decode it), no stored `NORMAL`, shape
  keys (the exporter drops a kept normal on such a mesh), a rigged mesh, corners that do not match the file's, a name the import changed, or the reader's own
  refusal. The bake still runs.
  The .glb it writes carries the same normals the bake decided with (the kept file normals,
  rounded as the exporter rounds them), so `seam-jump` reads the same numbers. A bake written
  before this rule carries Blender's own reading of them; it is still read the same way.
- Contact cut: a polygon that a camera sees only in part, because a piece stands on it, is cut
  along the outline of that piece, so the hidden part is its own polygons, which take no room in
  the light map. A cut stays only when it parts a hidden piece from a seen one; the rest are
  undone. Prints `CUT proposed <n> polygons, kept <n>`, one `CUT <placement>: <n> polygons cut,
  <area> m2 hidden` for each cut placement, and `CUT skipped <part> polygon <i>: pieces cover <a>
  of <b>` for a polygon it left whole. `CUT <part>: the cut changed polygon <i>'s area from <a>
  to <b>` says the pieces the mesh holds for that polygon, seen along its normal, cover more or
  less than it did by more than the weld tolerance and float32 storage of the new corners can move
  them: some of it was lost or doubled, as when two faces on the same corners are cut and joined
  into one. Each polygon is held to its own bound. The line may print for the proposed cut and
  again for the kept one. The baked .glb may hold more triangles than the pack's:
  each polygon the cut made is triangulated. `CUT <part>: finish left polygon <i> whole: its
  triangles cover <a> of <b>` names a polygon whose triangulation did not cover it (a hole, or two
  triangles over one place) beyond what its corners' float32 noise can move its area; it stays
  untriangulated.
  `CUT <part>: <cut|finish> made <n> triangles of no area: <t> turned, <d> dropped, <l> left`
  counts triangles of three corners on one line, to within float32, that a triangulation made.
- Seen polygons: rays from each stage camera mark the polygons it sees, a grid of rays first and
  then one ray to each polygon's centre (`SEE grid-marked <g>, centroid-marked <c>, unseen <u> of
  <n> polygons`). A polygon that shares an edge with a seen one takes room too, unless it lies
  against another part, and aimed rays follow a narrow gap from there (`SEE ring added ...`).
- Unwrap and strip layout: a tube is cut open along itself, and a closed ring (a piping cord)
  round and along, where the cameras see it least. Each smooth region gets a lightmap UV at its density, and `REGIONS
  <part>: <shape> <n>; ...` counts a part's regions by the shape each was unwrapped as. A disk, tube
  or torus whose unwrap folds, crosses itself or stretches too far (`fallback: ...` in that line)
  goes to Smart UV Project. Before that, when it holds a needle (a triangle with an angle over 179
  degrees or under 0.001 radians, which Blender's solver changes before it solves), it is laid
  polygon by polygon at true shape, and kept when it passes the same test; a region where one
  polygon is wound against its neighbour is not laid this way. An island
  narrower than `strips.strip_texels()` shipped texels (3 today), the narrowest `seam-jump` can
  read inside, is then laid as a straight strip that wide: a band (an island with 4 corners), a
  stretched island (scaled across its width, its length kept), or, when no stretch within its
  own length plus the strip width widens it, an island laid on a square of that side. Prints
  `STRIPS <placement>: <n> bands, <n> stretched, <n> widened`, and `STRIPS <placement>: not
  laid: <what>` for each island it could not lay; that island keeps the unwrap's shape.
  `STRIPS <placement>: <n> flat specks laid as one point` counts islands with no width beyond
  float noise: they take no room and no light. A tube that is a turned band (rings that are
  circles round one axis) is laid with one straight row of texels per ring, so an even contact
  shadow round it draws as an even line: `ROWS <part> region <r>: laid straight, ...`, or `left as
  unrolled: <reason>`. The packer turns an island by quarter turns only, which keeps the rows
  straight.
- Light: `BAKE device <device>` names what Cycles bakes on (a GPU backend or `CPU`), and `BAKE samples: <n> baked (two bakes
  of <half>); the stage asked for <m>` says so when the stage's `samples` is not even. For each
  layer, two bakes at the doubled size, shrunk to the shipped size. The bake
  bakes light on the mesh's own normal: for the bake, every link into a material's `Normal` or
  `Coat Normal` input is cut and put back after, because a light map is far too coarse to hold a
  pattern's bumps. A material that glows by itself (`emissiveFactor` or `emissiveTexture` in the
  .glb) has its glow switched off for the layers and the reflection pictures: a layer holds the
  light of its own lights alone, and a page adds the layers, so the glow would count once per
  layer. The exported .glb keeps the glow, so the part still shines in the page; it lights nothing
  round it. `GLOW <placement>: <parts>: ...` names the parts. To light the pieces round one, give
  the piece a light. A part that a light lists in its `glow` takes the look's glow in place of its
  material's own (`glowParts`). `--compare` shows a material's own glow to the camera, through glass too, and to no surface.
  The two pictures differ where the glowing part is see-through itself. A hollow glass shade that glows
  is twice as bright in Blender, which sees its far wall through its near one; the browser does not. And
  a glow behind glass of `transmission` 0.8 measured up to 0.22 (of 1) darker in Blender.
  Prints `PICTURE <layer>.exr <bytes> bytes (<size> px square)`.
- Reflections: after each layer's light bake, one picture per reflection point, with that layer's
  lights as the bake set them and visible to the camera, and the pattern's bumps back in. Each
  picture is equirectangular (`size` wide, half as high): the middle column looks along the
  layout's +x, a column further right turns toward +z, and the top row looks up (+y), the layout of
  three.js's equirectangular map. It holds scene-linear radiance, with no denoiser and no clamp.
  Prints `REFLECT <point> <layer>: mean radiance <x>, <w>x<h>, <n> bytes`. The mean is a plain
  mean over the picture's pixels and channels, with the poles counted more than once (an
  equirectangular picture over-counts them), so it says where to look and is not a physical
  average.
- Export: the placed layout as `<layout>.glb`, and `bake.json`. The bake then writes a `.png` of
  each layer picture and each reflection picture beside its `.exr` (`bake-web`).

### `bake.json`

Written next to `<layout>.glb` and one half-float `<layer>.exr` per layer. Every reader, the
kit's (`core/bake_record.py`) and the page's mixer, refuses a record whose `bake` is not 1,
whose `mode` is not `indirect` or `full`, or whose `units` is not `irradiance/pi`: bake the scene
again. The kit's also refuses a layer, a light, a reflection point, `live` or `full_layers` that is
out of shape, and a `box_off` that is not a distance. It holds:

- `bake` (the version, 1), `layout`, `mode`, `full_layers` (the layers whose picture also holds
  direct light in an `indirect` bake), `size` (the pictures' side in pixels), `uv_channel`
  (which UV set holds each part's lightmap), `unseen`, `live`, `samples` (the samples baked: two
  bakes of half each), `seed`, `blender` (the version that baked).
- `left_out`: the parts whose texels the bake keeps out of `noise` and `error`, each with the
  reason: a browser shows no light map on clear glass or bare metal. A record from an older bake
  has none, and `lightmap-density` then says what a pass there does not prove.
- `box_off`: per placement, how far its baked parts stood from where the scene folder puts them,
  where that was more than a rounding: a compressed .glb moves its corners, and a pack built far
  from the origin holds coarser numbers. `bake-files` allows that much when it looks for a scene
  that changed after the bake. Every bake writes it, empty when nothing stood off. With an older
  record that has none, `bake-files` cannot tell a changed scene from such a .glb: a part that
  stands off is then not compared, and the run is `partial` until the scene is baked again.
- `format`: `exr-half-zip`, half-float EXR with ZIP compression.
- `units`: `irradiance/pi`. A texel holds the irradiance its layer gives at strength 1, divided by
  pi; the mixer multiplies by `UNITS` (pi) to give three.js its `lightMap` irradiance.
- `lights`: the stage's lights as placed, one record per light: `id`, `kind`, `layer`,
  `position`, `direction`, `size`, `cone_deg`, `blend`, `radius_m` (the
  stage file's `radius`, in the layout's units), `sky_ground`, `glow` (the
  glow parts' object names), `scale` and `live` (false for a light on one of `full_layers`). A
  piece light stands at its placement, with the id
  `<placement id>.<light id>`; a work area is its spot. A page builds its live lights from this
  list with the mixer's `liveLights`, so no light is typed twice. A bake written before this key
  has none: bake again to get it.
- `layers`: per layer its `picture` file, `lights` (the light ids it holds), `seed` (the first of
  its two bakes' seeds), `baked_lights` (per light the `kind`, `color` and `strength` Blender baked
  it at, and `half` for a hemisphere), and, per placement, the `noise` and `error` the density
  check reads. `noise` is the RMS noise of the mean of the two bakes at the doubled grid; `error`
  is the RMS, over the 4 phases of the 2 x 2 block grid, of the picture shrunk at that phase and
  grown back against that mean (phase 0 is the shipped picture), so it does not depend on where
  the packer lands an island.
- `reflection_units` and `reflections`, present only when the stage has reflection points.
  `reflection_units` is `radiance`: a pixel is the radiance Cycles renders at the point, each light
  at strength 1 times its `scale`, and the mixer uses it as it is (it applies no `UNITS`, which is
  for irradiance). A record that lists `reflections` without `"reflection_units": "radiance"` is
  refused. `reflections` maps each point id to `position` (as the stage gives it: the layout's
  units and axes), `size`, `placements` (the still placements that mirror it) and `pictures` (one
  `reflect-<point>-<layer>.exr` per layer). A still placement with meshes is in one point's list.

### Light units in the mixer

`js/` is the folder that `model-kit guide --where` prints. A page keeps `bake-mixer.js` and the
`vendor` folder beside it together, because the mixer imports `./vendor/loaders/EXRLoader.js`, and
maps the bare name `three` to its copy of three.js in an import map, as `js/compare.html` does.

`js/bake-mixer.js` takes each layer's colour (linear RGB) and `strength`. The strength is
Blender's for that light kind, not three.js's intensity: a sun's irradiance in W/m^2, a point's or
spot's power in W, a hemisphere's world strength. A page that holds three.js intensities converts
each with `strengthFromThree(kind, intensity)`; the kind is in `baked_lights`. The factors
(`STRENGTH_PER_THREE`, Blender strength per unit of three.js intensity):

| Kind | Factor | How it is known |
|---|---|---|
| sun | 1 | Measured: a white plane, `test/blender/test_bake_units.py`. |
| point | 4 pi | Physical watt-to-candela factor; `--compare` matched a live slab to 1%. |
| spot | 4 pi | Derived: a Blender spot keeps the point's intensity inside its cone. |
| hemisphere | 1 / pi | Derived: a uniform sky of radiance S gives irradiance pi x S. |

An area light has no factor: three.js's `RectAreaLight` takes luminance, and nothing measures the
match.

`loadBake(url, renderer)` fetches `bake.json` and its pictures. A page that holds the files
itself (one self-contained HTML file with the bake inlined) calls `bakeFromFiles(info, files,
renderer)` with `bake.json`'s content and each layer's .exr bytes (`{layer: ArrayBuffer}`).

`liveLights(lights, values)` makes the live three.js lights of a bake: one per record of
`bake.json`'s `lights`, at the intensity these factors give its layer's value (`values` as
`setLights` takes them), times the light's `scale` for a point or spot. It returns `{made,
skipped, baked}`: `made` holds the lights and the targets of the directional and spot ones, to add
to a scene; `skipped` lists the area lights, which have no stand-in; `baked` lists the lights
whose record says `live: false` (those on the stage's `full_layers`), which get no live light.
`tuneLights(made, lights, values)` sets the made lights' colour and intensity again from new
values: a page that changes its look calls it beside `setLights`. Each light is named by its id and
carries its layer in `userData.layer`. An `indirect` bake leaves the direct light out, so its
page adds these; `compare.html` lights its live stand-ins with the same call.
`glowParts(root, lights, values)` shows the glow parts of a bake: every mesh under `root` that a
record of `bake.json`'s `lights` lists in its `glow` (a lamp's shade) gets a material of its own,
whose `emissive` is the sum, over the layers whose lights list it, of that layer's `color` times
its `glow` (`values` as `setLights` takes them, plus `glow`, 0 when left out), times the part's own
base colour: light that comes through a cloth takes the cloth's colour. Its base picture (`map`),
if it has one, becomes its `emissiveMap` too. `--compare`'s Blender side draws the same product
(Emission Color = that sum times Base Color). It lights nothing,
and a part that shares the source material stays dark. Every listed mesh gets its own material
even when its sum is black, so a page that opens in a look with no glow can light it later. It
returns the meshes, and throws for a glow name that is no mesh under `root`. `tuneGlow(made,
lights, values)` sets their glow again from new values, black included: a page that changes its
look calls it beside `setLights` and `tuneLights`. Call `glowParts` before or after `applyBake`:
the mesh keeps both its light map and its glow. `compare.html` shows its glow parts with the same
call.

Reflections. When `bake.json` lists `reflections`, `applyBake(root, bake)` gives each baked mesh
an environment:

- For each point, the mixer sums that point's layer pictures, each times its layer's colour and
  strength (factor 1: the pictures hold radiance, so `UNITS` does not apply), and filters the sum
  with three.js's `PMREMGenerator`. `setLights` sums and filters again, so a point follows the
  page's look as the light map does.
- A mesh gets the point's filtered picture as `envMap`, at `envMapIntensity` 1, when its
  placement takes the point (a part `<placement>/<part>` belongs to `<placement>`) and its
  material is three.js's `MeshStandardMaterial` or `MeshPhysicalMaterial` (as a glTF loads). A
  mesh of another material, a live piece, and a part the bake lists `unseen` get none.
- On such a mesh the shader loses one line of three.js's `lights_physical_pars_fragment`
  (`ENV_DIFFUSE_LINE`), the line that adds an environment's matte light: the light map already
  holds all of it. Sheen, clear coat and both specular terms stay. A stage with no reflection
  points changes no shader.
- The mixer never sets `scene.environment`. A page that sets one in `full` mode gets it on top of
  the bake.
- Accuracy, measured on a test mirror against Cycles: where a reflection is one even brightness
  over the half of the scene the surface faces, a mirror draws Cycles' value within 1%, which
  proves the pictures' units (`test/blender/test_reflect_units.py`). Under a smaller light a
  perfect mirror draws up to 1.4% dark (0.986 of Cycles under a 0.5 m light, 0.994 under 1 m),
  because three.js reads part of a reflection from the environment's irradiance. Rough metal
  draws bright at roughness 0.5 under a 0.5 m light: 1.21 times Cycles with the point on the
  surface and 1.39 with it 0.1 m off. At roughness 0.25 it draws 0.97 of Cycles with the point on
  the surface.
- `applyBake` throws when the bake lists reflections but its mode is not `full`, and when
  three.js no longer holds `ENV_DIFFUSE_LINE` (the message quotes the line: look at that three.js
  before using reflections with it), and for a baked part whose name has no `/` (its placement,
  and so its point, is unknown). `makeBake`, `loadBake`, `bakeFromFiles` and `bakeFromPngFiles`
  throw when the record's version, mode or unit is not one they read, and when the bake lists
  reflections and its `reflection_units` is not `"radiance"`. `makeBake` throws when a reflection
  picture is missing or is not `size` wide and `size / 2` high, when a layer's picture is not
  `size` wide and high, and when the bake has more layers than the graphics card reads pictures in
  one shader (`maxTextures`; WebGL 2 promises 16, and a common card has no more). `loadBake`
  throws, naming the file and the status, when the server does not send a file; `bakeFromFiles` and
  `bakeFromPngFiles` throw, naming the file, when a reflection picture's file is missing.
  A baked part that the page's model lacks is no error: `applyBake` returns how many baked parts
  it found, and a page compares that with the number of names in `bake.json`'s `uv_channel`.

### The four checks

`bake-files`, `lightmap-overlap`, `seam-jump` and `lightmap-density` skip a scene with no `bake/`
folder and read only what is on disk. Each check's rule is at the top of its module (see
"Checks"). What to do about a finding is in [AGENTS.md](AGENTS.md), step 6.

How far to raise `texels_per_m` when `lightmap-density` names a placement is measured, not
derived: on bar 05 the per-texel noise did not change when the density doubled, and a loss held at
a hard contact edge (where a piece stands on the desk) fell only about as density^-1/2 (the desk's
loss over noise went from 1.53 at 256 to 1.15 at 512). Bake once at the next doubling and read the
new ratio.

### Surface tones

After a bake (and after "comparing the existing" bake), `model-kit bake` prints one `TONE` line
for each still surface, brightest first: `TONE <placement>/<part> <material> base [r, g, b]
luminance Y (<source>)`. A surface is one triangle primitive of a part of a placement that is not
`live`, read from the placed `<layout>.glb`. Its base colour is the material's `baseColorFactor`
(linear, default white) times the area-weighted mean of that primitive's vertex colours when it
has them (the mean is per primitive, one surface of a part, not over the whole part). Luminance is the ITU-R BT.709 weighting of that colour. A base-colour picture that is an 8-bit PNG
is read: its mean linear colour (sRGB decoded) multiplies the colour, and the source says
`factor x picture mean` (`factor x vertex colours x picture mean` with vertex colours too). A
base-colour texture of any other kind is not read, and the source says `; texture not read`.
The lines print before any `--compare` number. They never pass or fail:
no source for a good range exists, and a near-white room cannot show lamp light, so the lines
only say where to look.

### `bake --compare`

`model-kit bake <scene> --stage FILE --compare` renders each stage camera twice, in Blender and in
headless Chromium through the shipped mixer, and prints one line per camera: its id, the mean
absolute difference in sRGB (0 to 1), the share of pixels the scene covers in both pictures and the
share it covers in only one. Both draw the scene before black and write how much of each pixel the
scene covers as alpha (Blender with a transparent film, the browser with a second draw), and the
mean counts only pixels with alpha 255 in both pictures, so the background and the anti-aliased
silhouette edges drop out. The browser draws the colour on an opaque page, because on a page with a
see-through background three.js fills the empty part behind clear glass with half white. Give your
own page an opaque background or the scene a full room for the same reason. Clear glass with nothing
behind it shows that empty page, black, in both. On top of it Blender shows the stage's lights:
through the glass the sky or the ground of a hemisphere light (at strength 0.5 it reads 188 of 255)
and an area light, a sun, or a point or spot light that stands behind; mirrored in the glass an
area, point or spot light in front (a point or spot light only when it has a radius). The browser
shows a light there in two cases only: a live sun, point or spot light leaves a highlight, and a
light that the bake holds stands in its reflection pictures, where the stage has a reflection point.
The number counts what one side lacks as a difference, and it is a large one where a window
light stands behind a glass piece or faces it. A large "in only one" share means the
two sides do not frame the same scene. It also prints `light maps: N of M baked parts`: fewer than
all means the page did not find some baked part by name, and that part was drawn with no bake.
On a scene that already has a bake it compares that bake and
does not rewrite it; `--replace` bakes again first. A stage whose lights, layers, mode,
`full_layers` or `live` pieces are not the ones the bake was made with is refused, each difference
named, because the two pictures would show different light; its cameras may differ. The two pictures go to `compare/` beside the
scene folder, or to `--compare-out`. `--lights FILE` gives a layer's colour and strength (a JSON
object of layer to `{color, strength, glow}`, where `glow` is optional, 0 or above: the display
strength of that layer's glow parts); the default is every layer white at 1 with no glow. `--look NAME`
takes the layers from a look of the stage file instead and is not used with `--lights`.
`--compare-size N` sets the long side of each picture in pixels (default 320).

The browser draws with a software renderer unless you ask for the graphics card. The software
renderer needs no card and draws the same whichever card the machine has. Its own edge smoothing lets
a layer hidden 1.5 mm behind another show through at steep folds, which draws dark streaks on a thin
two-sided cloth. So the page turns that smoothing off, draws each picture four times, each time moved
by part of a pixel (the standard sample locations for four samples of the Vulkan specification), and
takes the mean. The mean is of the sRGB values and not of linear light, as in the browser's own
smoothing: flat sheets drawn both ways are the same to the byte. three.js itself smooths what shows
through a see-through surface, so a few faint dashes can stay on a sheer cloth. One fault stays: the
triangles that the second note below names.

`--compare-gpu` draws on this machine's graphics card, with the browser's own smoothing, as a
visitor's page does. Use it to judge how a piece looks. Where Chromium finds no card it can use, the
command stops before the Blender render and says so; it never draws with the software renderer in the
card's place. `COMPARE renderer: <name>` says what drew the pictures, read from the page that drew
them.

The number says where to look. It is never a pass and no check reads it. The Blender side is
Cycles with no denoise, at 64 samples unless `--compare-samples N` says otherwise, so its own noise sets a floor under the number. The live light in the
browser is a stand-in, and its match to Blender differs by kind: the sun is measured; a point
light uses the physical watt-to-candela factor 1/(4 pi); a spot reuses the point factor and a
hemisphere is derived, both unmeasured; an area light has no live stand-in, and `compare` prints
a note that names it.

A second note, `COMPARE note: camera '<name>' stands in the plane of a vertex of <names>: a
software renderer draws those triangles wrong; move the camera or the part.`, prints when a
drawn triangle has a vertex within one thousandth of that triangle's longest edge of the camera's
eye plane (the plane through the camera at right angles to its view direction), and the triangle
reaches into the view. The default browser pictures come from a software renderer, which misdraws
such a triangle; a graphics card does not, so `--compare-gpu` prints no such note. The note says
where to look and is never a pass or a fail. Move the part's edge or the camera so the plane misses
the vertex; a camera never leaves the piece's `view` to make a picture come out right.

A limit of three.js, in every page that uses it: a see-through surface with a roughness changes with
the camera's distance and with the picture's size. three.js blurs what shows through it by a number
of pixels, about W^(r x min(1, 2 x ior - 2)) for a picture W pixels wide and a roughness r (28
pixels at W 800, r 0.5, ior 1.5), whatever the distance. A pixel far away covers more of the scene,
so from far a rough see-through cloth takes in the light or the dark beside the thing behind it, and
gets lighter or darker. In the smallest case (a white wall, a black strip 0.1 m wide on it, and
0.09 m before it a clear cloth of roughness 0.5; 800 pixels, 50 degrees) the cloth before the strip
shows 0.00 of the wall's light from 0.7 m and 0.51 from 4.05 m, where Blender shows 0.06 from both.
With a white strip on a black wall it falls from 0.97 to 0.46, where Blender stays within 0.87 and
0.88. Before an even wall nothing changes. Look at such a surface from the nearest and the farthest
distance of the piece's `view`, at the size your page draws. Do not change the material's roughness,
ior or transmission to hide it.

## Manifest fields

A field is required unless its line says that it is optional. An older pack without them still loads; where a field has parts of its
own (`view` needs `nearest_m` and `why`; `farthest_m` needs `farthest_why`) or a case needs it (a rig with several roots needs
`root`), the field says so below. A check that needs a
field the pack leaves out makes the run `partial` (`Unmeasured`), or prints a not-applicable line
when the rule does not apply by design.

A name in one of these files is a bare id (`worn`), unless its line says that it is a ref. A ref
reads `<pack>:<placement>.<id>`: the id of a use, hold, seat or mount on the piece that a placement
of that clip or layout puts there. In a clip, the middle word for a carried prop is its piece's name.

In `pack.json`, on the pack:

- `pack`: the pack's name. `units_per_metre`: the same number as the style's. `pieces`: the pieces
  by name. `spacing`, optional: the grid the builder laid the pieces on.
- `materials`, optional: a table of named materials, each key a name of letters, digits, `_` or `-`. A pack
  with none builds as before; a flat-colour piece needs none. A material is an object with these
  fields, and any other field is refused (the loader names it):
  - `base`: the base colour, three numbers from 0 to 1. Required.
  - `metal`, `roughness`: each a number from 0 to 1. Required.
  - `why`: a non-empty string saying where the values come from. Required.
  - `clear_coat`: `amount` and `roughness`, each from 0 to 1. A roughness within 1e-5 of 0.03 is
    refused, because the exporter drops that value from the file.
  - `sheen`: `color` (three numbers from 0 to 1) and `roughness` (0 to 1).
  - `anisotropy`: `strength` (0 to 1) and `rotation_deg` (any finite number, in degrees).
  - `transmission`: a number from 0 to 1.
  - `specular`: `amount` (0 to 1) and `color` (three numbers from 0 to 1).
  - `ior`: a number of at least 1. It is refused with no `transmission` and no `specular`, and an
    `ior` other than 1.5 is refused unless the `transmission` is above 0 or the `specular` is off
    its defaults (amount 1, white): the exporter writes an `ior` only then.
  - `pattern`: `name` (`wood_grain`, `plain_weave` or `brushed_pile`), `tile_m` (two numbers above 0: the tile's real size
    in metres along U and along V), `px_per_m` (above 0: pixels per metre) and `params` (an object,
    the pattern's own settings, checked at load, see "Materials and patterns"). A tile needs at
    least one pixel on each side.
  - `law`: a non-empty string naming the rule the values follow. Free text.

  The loader refuses a value the exporter would drop, so a record never says more than its file can
  hold. That is a rule of the schema at load, not a gate check.

In `pack.json`, on a piece. Every point and direction is glTF (Y up), in the piece's own frame and
the pack's units, but for a connector's end that plugs into another placement. `uses`, `holds`,
`seats` and `mounts` are required and may be empty lists:

- `frame`: `axes` (always `gltf`) and `origin`, words that say where the frame's origin sits.
- `recipe`: `kind` (`assembly` or `branching`, which decides the checks that run) and `source`.
- `listed`: the parts list, and `parts`: the parts, both below. `rig`, optional, makes the piece
  rigged (below).
- `measured`: what the builder measured. The builder writes it; do not write it by hand.
- `size_class`: `prop`, `piece` or `hero`. `done` says in words what the finished piece looks like.
- `uses`: places where a person uses the piece, each an `id`, a `point`, a `facing` and a `posture`
  (`stand` or `sit`).
- `holds`: places a hand or foot holds, each an `id`, the `use` it belongs to (the bare id of one
  of this piece's `uses`), a `side` (`L`, `R` or `both`), the parts it lies on (`surface`), a
  `point` on them and `off`, the direction away from the surface. `sub_box`, optional, is the box of
  the surface that counts, as its low and its high corner. `grip` is true for a hand that closes
  round the part and false for one that does not.
- `seats`: seat tops, each an `id`, its `use` (a bare id, as on a hold), a `point`, a `facing` and
  the parts of its `surface`.
- `mounts`: places that take a part of another piece, each with an `id` and a `point`. `kind` is `rest`, `power` or `signal`; `axis`
  points out of this piece; `takes` is the guest's part; `fits`, optional, lists the pieces that
  may plug in; `part`, optional, is this piece's own part the mount is cut in. A mount with no `part` makes the
  joint checks `Unmeasured`.
- `connectors`, optional: cables between two mounts, each with an `id` and a `why`. `part` is this
  piece's part of shape `cable`, `cap` its greatest length, and `ends` its two ends, of one of two
  kinds. An end that plugs into another placement has a `layout`, a `point` in that layout's frame
  (not the piece's own), a `host`, the ref of the mount with the placement's id in the middle, and
  a `plug`, the part of this piece that seats in the mount (with none, the joint checks read
  `Unmeasured`). An end attached to this piece has a `point` in the piece's own frame and the
  `host` `self.<mount>`, and no `layout` and no `plug`.
- `keep_off`, optional: points a mount stays clear of, each an `id`, a `point`, a `radius` and a
  `why`.
- `cards_of`, optional: on a card copy of a grown tree, the piece of this pack it copies.
- `view`, optional: how close an eye comes to the piece. `nearest_m` is the nearest distance in real
  metres, and `why` says how the piece is used (a held instrument, a tree seen from its path).
  `hidden` lists sides never seen (`front`, `back`, `left`, `right`, `top`, `bottom`, in the
  piece frame: front is +z, top is +y), and `hidden_why` says why. `hidden` defaults to none, and
  a `hidden_why` needs a side to explain.
  `farthest_m` is the farthest distance in real metres, with a `farthest_why` saying how the piece
  is used; it is never nearer than `nearest_m`. It is optional, but `coplanar` reads it: the depth
  buffer is coarsest at the far end, so a piece without it reads `Unmeasured` there.
- `outlined`, optional: whether the piece's shipping look draws outlines. It defaults to `true`, so the
  kit stays strict. `false` needs an `outlined_why` saying how the look draws the piece without
  lines, and the near-crease check then skips the piece and prints a not-applicable line. An
  `outlined_why` with `outlined` true or missing is refused. Only near-crease reads it.
- `lights`, optional: the lights the piece carries, such as a lamp's bulb. Each has an `id`, a `kind`
  (`point` or `spot`), a `point` in the piece's glTF frame, a `part` (required: the part of the
  piece that holds the bulb) and a `why`. `glow` lists the parts the light shines through; it may
  be empty, as for an opaque shade. In the bake and in `--compare`'s Blender render, a glow part
  neither shadows nor receives its own light; it still shadows every other light. A part that
  holds the bulb inside its mesh (a bulb's glass) must be listed too, or it blocks its own light.
  `radius` is optional: the bulb's size, above 0. A `spot` also needs `axis` (the direction it
  points), `cone_deg` (the half angle, above 0 and below 90) and `blend` (0 to 1); a `point`
  refuses all three. Lengths are in the pack's units, as the piece's other points are. A sun, a
  hemisphere or an area light has no fixture on a piece: it goes in the stage file.

On a listed row, one line of the piece's parts list (`id`, `text`, and `source`, where the row comes
from):

- `id`, `text` and `source`: as above.
- `min_thickness`: the least thickness of the row's parts, in real metres.
- `owner`: optional, a note no check reads.
- `finish`, optional: `solid` (the default), `print`, `paint`, `inlay` or `display`. Every part of a row
  that is not `solid` has shape `decal`, and the reverse (`markings`).
- `held`, optional: `rests` (the default) or `bonded`. `bonded` is glued, welded or moulded in, so the
  gravity rule of `bearing` does not apply to it.

On a part:

- `name`: the part's name, its own in the piece.
- `listed` and `group`: the id of its parts-list row, and the group it comes away with (`take-apart`).
- `shape`: how it was made, such as `box`, `lathe`, `cable` or `decal`. `role` is `solid`,
  `eyes` or `decal` (both printed on a surface) or `skip_outline`.
- `on`: the part it sits on, or null for one that stands on the ground or is listed in the piece's
  `measured.hosts`.
- `form`, optional: the numbers of a soft shape built from the pack (bar `03-chibi`).
- `fastener`, optional: true for a bolt, screw or pin. Its `on` names the part it fastens into (`bearing`).
- `retains`, optional: parts of the same piece this part holds down or in, such as a string tree, a strap
  or a jaw. Each must touch it (`bearing`). A retained part whose `on` host and retainer clamp it
  from opposite sides, with their contact patches overlapping and the retainer's own `on` chain
  reaching that host, every link of it held (a `bonded` row, or a fastener that engages its host)
  and touching the part it is on, is held by the clamp: `bearing` judges the clamp in place of its
  rest and seat rules.
- `rests_on`, optional: two or more parts of the same piece this part rests across, such as a pallet's top
  board on its three stringers. It replaces `on` for that part (never both: `on` is then null). It must touch each
  (`floaters`), balance over all of them together, and not sink into any (`bearing`).
- `materials`, optional: the names of the pack's `materials` this part is made of, each once, as a non-empty
  list. A name the pack's table lacks is refused, and the refusal names the part. The builder
  writes it from the mesh's own material slots; do not write it by hand (see "Materials and
  patterns").

A part of a rigged piece says nothing of its bones here: they stand in the rig's `bind`.

In a piece's `rig`:

- `armature`: the armature object's name. `bones`: each a `name`, its `parent` (null for one with
  none, and listed before its children) and `length`, and optionally its `rest`: `head`, `tail`,
  `roll`, `deform` (whether it moves vertices) and an optional `why`.
- `bind`: by part name, one entry for every part of the piece: its `bones` and a `mode`, `rigid` (one bone) or
  `chain` (two or more). A `chain` may have a `falloff`, which says where the weight passes from
  each bone to the next: `along` an axis from `start` to `end`, with one low and high share in
  `bands` for each pair of bones.
- `contact_groups`: by name, the parts or bones whose points touch things (a hand, a foot).
- `chains`: by name, a line of bones the solver turns. `root` is a bone above the first of `bones`,
  `effector` is the last, `effector_radius` its size, `dofs` the axes each bone turns on (such as
  `xyz`), `limits` a low and a high in radians by `<bone>:<axis>`, and `effector_group` the contact
  group that touches.
- `avoid`, optional: shapes the solver keeps arms out of, each an `id`, a `bone`, a `kind` (`box` or
  `ellipsoid`), a `centre` and a `half` size in the bone's rest frame, and a `why`.
  The clearance is the true distance to the shape's nearest surface point.
- `mirror`, optional: `pairs` of left and right bones and the `axis` they mirror across.
- `outline_modifiers`, optional: the names of the outline shell's modifiers, which the exporters switch off.
- `sit`, optional, for a body that sits: `below_seat` and `forward` say where the root sits from a
  seat's point. `past_edge`, optional: the bones whose heads must lie past a seat's front edge, the
  knees of a person (`seat-fit`).
- `supports`, optional: the contact groups that bear the body's weight when it stands (two feet, four
  paws). Clip hygiene reads them instead of guessing the feet. How far one may slide while it stays
  planted is read from the breadth of its own footprint in the rest file.
- `joints`, optional: each bending joint's range of motion, by bone. `range_deg` gives a low and a high in
  degrees per axis, as euler angles in the bone's rest frame, and `why` cites the table or the
  design. A chain limit must lie inside its joint's range. `stress-poses` takes the joints to
  the ends of these ranges.
- `root`, optional: the bone a seat and the side rules measure from. It defaults to the one parentless
  bone, and a rig with several parentless bones must name it.

In `clips.json`, on a clip:

- `frames` and `fps`: the first and last frame, and the rate. `frame`, optional, is always `gltf`.
  `loop`, optional, says it repeats, from
  `loop_from` when that is given.
- `authoring`: `solved` (its targets were solved and are checked against the poses) or `keyed` (by
  hand: `reach`, `solver-error` and the baked points of `trace` leave it out).
- `floor_gear`, optional: pieces that stand in the clip, by placement id: `pack`, `piece`, `position` and
  `quaternion` ([x, y, z, w]). `props`, optional: by an id, a `pack` and
  `piece` that a `bone` carries, with an `offset_position` and an
  `offset_quaternion` from it, and the frame windows it is shown in (`show_frames`).
- `holds`: what touches what, and an empty list when nothing does. `ref` is the hold (a ref), `who`
  the contact group or the prop, and `when` the frame windows. The rest is optional. `who_box` keeps only the part of the prop inside a box. `budget` is the largest
  gap allowed; without it the gap is a share of the effector's radius. `dangle` (a `budget` and a
  `why`) is for a hand that only hangs near. `cross` (a `why`) excuses a hand on the other side.
- `targets`: at frame `key`, `chain` reaches for `ref`, a ref to a place or `rig:<bone>`. A solved
  clip needs them, and a keyed clip has none. The rest is optional: an `offset` from the ref,
  the `tool`, the prop whose tip does the reaching, and `baked`, the point it was solved for. A `why`
  is required beside an offset or a bone.
- `mirror_of`, optional: the clip this one is the left-right mirror of.
- `seat`, optional: the seat it sits on (a ref), in the frame windows `seat_when` (all of it without them).
- `posture`, optional: `stand`, `sit`, `lie` or `free`. A clip with a `seat` is `sit`, and a `sit` clip
  names a seat. A clip with no `posture` is one written before it existed.
- `lifts`, optional: supports that may leave the floor in a `stand` clip, each with `support` (a contact
  group of `rig.supports`), `when` (frame windows inside the clip) and `why`. Outside them a
  loaded support rests on the floor (clip hygiene).
- `on_the_spot`, optional: for a clip that walks or runs without leaving its place, how the game moves
  the body while it plays: `velocity`, two numbers along x and z in the pack's units per second, and
  a `why`. Clip hygiene then reads each planted foot where the game shows it, so a foot that keeps
  pace stands still, and one that does not is a slide. Take the speed from the game, never from the
  clip: a speed taken from a foot that slides hides the slide. A coverage line gives the speed used.
  Not on a clip with a `seat`.

In a layout file:

- `layout`: its name. `frame`: always `gltf`. `placements`: the pieces by placement id, below.
- `stands`: by id, the places where a performer plays `clip`: a `position`, a `facing` (one unit
  long, level) and a `posture` (`stand` or `sit`). It may be empty.

On a placement:

- `pack`, `piece`, `position` and `quaternion` ([x, y, z, w]) place it. `on`, optional, is the ref of
  a mount of another placement that it is plugged into; it keeps its own position, so `receiver` can compare the two.
- `rests_on`, optional: the id of another placement of the same layout that this one sits on with no mount
  (gear on a deck, a box on a table). A placement has `on` or `rests_on`, not both. `clearance`
  measures that it touches its host, that a face of the host lies under it (or several steep ones
  hold it up together, as a groove does), and that the host touches it nowhere else. A chain of `rests_on` (a chair on a rug, the rug on the
  floor) fills the gap between its ends: `clearance` leaves out the near places of the chair and
  the floor whose line runs through the rug, or has an end within the piece's contact length of
  the rug, and judges the rest against 25 mm. A jamb welded into the floor's one mesh is judged as
  one that is a part of its own is. A slope of under 45 degrees that starts beside the piece is not:
  it is part of the floor. A chair that stands on the rug and on the floor
  names the floor in `against`. Naming a placement in `against` (or `rests_on`) makes the whole
  pair a meant contact, which the 25 mm rule leaves alone. A chair that names the room in
  `against` is reported when it touches the room's wall too, but not when it stands a few
  millimetres from it: leave a wall in its own placement to have that gap judged.
- `against`, optional: a list of further contacts this placement has by design, by the id of the other
  placement of the same layout: a second support, the wall it is fixed to, a neighbour it stands
  flush with. Not itself nor its `on` host. One name is one contact, under the piece or beside it. A
  host that carries the piece and also touches it from the side is named in `rests_on` and once
  here (a sofa at a wall of the room it stands in), or, when something else holds the piece, twice
  here. `clearance` measures that each touches, and on how many sides; how deep the two sink into
  each other is said, not judged, but for a plug that a connector seats: it may touch the part its
  socket sits in, not sink into it, as without the name (`rests_on` too). The clearance section of
  `src/model_kit/kinds/assembly/rules.md` lists what to write for common holds.
  A placement with no `on` and no `rests_on` is judged by `standing`, whatever its `against`
  holds. No chain of `rests_on` and `on` loops back on itself: `load_layout` refuses a circle.

In the style file:

- `dials.edges.crease_deg`, with a `crease_why`: the angle over which two faces shade as a hard
  edge. The runtime outline draws an edge over it. `near-crease` and `detail` read it.
- `dials.edges.outline`: `"runtime"` when the page draws an outline, `"none"` or null when it draws
  none. Write it beside every `crease_deg`: with no such key `near-crease` cannot tell whether a
  line is drawn, and the run reads `partial`.
- `dials.edges.borders_only: true`, with a `borders_why`: the look draws outlines and no fold
  lines. Use it instead of `crease_deg`; a style that declares both is refused. `near-crease`
  prints a not-applicable line with the reason. A style that declares neither reads `Unmeasured`.
- `page_camera` depth fields, read by `coplanar` for the depth step: `depth_projection` (only
  `"perspective"` is supported), `near_m` and `far_m` (the camera's near and far planes, in real
  metres), `depth_bits` (the integer depth buffer's width) and `depth_why` (where those numbers
  come from). All five are declared together or none; a style with none reads `Unmeasured`.
- `dials.leaves` (`normal_lean`, `centre_drop`) needs a `why`. A style checks its dials when it is
  built, so one made in code is as legal as one read from a file.

### The allow file

`gate --allow FILE` reads one excused finding a line: `check | item | reason`. The item is the
finding's own, as the failure line prints it. A line with no reason allows nothing and is a failure
itself, and so is one that matches no finding. `check` and `item` may hold the wildcards `*` and
`?`. An item with square brackets (`dj holds[0]: ...`) is written as it is printed.

### Build scripts

`model_kit.blender.build` runs inside Blender. `PackBuilder(name, units_per_metre, out_dir, spacing,
crease_deg=...)` collects a pack:

- `build.tag(ob, piece, part, listed=..., group=..., shape=..., on=...)` sets a part's fields on its
  object. The shape helpers take the same fields as `props`.
- `register(root, origin=, recipe=, listed=, done=, size_class=, kind=, view=)` adds the piece under
  `root`. `listed` is a list of `Listed(id, text, source, min_thickness)` rows. `hosts` names the
  parts that stand on nothing, and `rig` makes the piece rigged.
- `use`, `hold`, `seat`, `mount`, `light`, `keep_off` and `connector` add the records above.
- `.finish(order)` lays the pieces out, measures them, and writes the pack and the .glb into
  `out_dir`. It writes nothing when the loader would refuse the pack.

`model_kit.bars_build.install_bar(bar, pack, tmp=, script=, style=, args=, sources=, timeout=)` runs
in plain Python. It starts Blender on `script`, stages the scene folder, loads it whole, and only
then puts it in place of `scene/`. A `build.py` catches `(BuildFailed, ManifestError)` and prints it.
A bake in the old scene goes with it, and a line says so.

`model_kit.core.scene` also writes and joins scenes with no Blender: `load_scene(folder)` gives a
`SceneCtx`, and `save_scene(ctx, folder)` writes one to an empty folder and refuses what
`load_scene` would refuse. It does not write a bake: save without it, then bake the new folder.
`model_kit.core.writer.clips_json(clips)` gives a clip set as the JSON that `clips.json` holds.

For a script that poses a rig:

- `model_kit.blender.build.seated_root(seat_point, facing, sit)` gives the root of a seated rig from
  a seat's `point` and `facing` and the rig's `sit`, by the rule the `trace` check reads.
- `model_kit.blender.keys` keeps a clip keyed by hand. `action_keys(action, bones)` reads an
  action's bone curves into a dict and lists the curves it left out, `write_keys` and `read_keys`
  keep the dict in a JSON file, and `key_action` keys it onto an armature again.

### The clip solver

`model_kit.core.solve.solve_clip(rig, spec, clip, resolve, base=, args=, solids=, skin=, chunks=)`
turns each chain so that its effector reaches the clip's targets, and gives a `SolveResult` (`pose`,
`err`, `point`) by (frame, chain). The caller gives three functions: `resolve(target, pose)` is the
target's world point, `base(frame)` the pose of everything the solve leaves alone, and
`args(target, pose)` a `ChainArgs`: a `level` to turn the effector toward, a `tool` in the fist, a
`plane` to stay in front of. Each `Solid` is a closed mesh the arm's `skin` keeps out of, by a margin
per bone in `margins`. The caller sets the margins: `tolerances.SOLID_MARGIN_OF_EFFECTOR` times the
effector's radius from a body or a head, and minus `tolerances.PRESS_MARGIN_SHARE` times the
budget where a hand presses. No shipped bar solves a clip; `solver-error` checks one that is solved.

## Materials and patterns

Think of a material record as a paint label, and of `build.materials` as the shop that mixes the
paint from it. The record says what a surface is made of (`base`, `roughness`, a clear coat, a
pattern). The maker makes a Blender material whose glTF export carries those values, so the file
says what the pack says. The fields are under "Manifest fields". A piece with only flat colours
needs none of this: `build.slots` makes plain style materials, and a pack with no `materials`
builds as before.

### The maker

```python
table = load_materials(path)             # a file {"materials": {...}}, read as load_pack reads it
build.reset()
mats = build.materials(table)            # {name: Blender material}, one per table entry
part = build.slab("plank", ..., mats["oak"], piece, ...)
build.uv_box(part, units_per_metre)      # only a patterned material needs a UV set 0
builder = build.PackBuilder(name, units_per_metre, out, spacing, crease_deg=..., materials=table)
```

`build.materials(table)` makes one Blender material per entry, named by its key (a name Blender
changes raises), and bakes each pattern. Call it after `reset()`. `PackBuilder(materials=table)`
writes the table into the pack. The fixture's `test/fixtures/materials/materials_build.py` is a
whole build.

A part's `materials` come from its mesh. The builder reads the table materials on the mesh's slots,
in slot order, each once, and writes them to the part. A slot no face uses is not listed, because the
exporter writes no primitive for it. A slot whose material has no `material` property is a plain
style slot and is not listed. `finish` raises when a slot a face uses names a material the table lacks, and
when a table material is carried by no part.

A rule never finds a material by the file's own material name or by a primitive's index. The bake
renames materials (`oak.001`) and merges primitives. The maker writes the key into the glTF
material's `extras` (`{"material": name}`, with `"law"` added only when the record has a `law`),
and every rule matches by that.

### Patterns

A pattern is one tile of stated real size that repeats. The build bakes it to three 8-bit RGB PNG
pictures, `base` (colour), `roughness` and `normal`, named `<name>.<role>` and packed in the file.
Each picture is `round(tile_m[0] * px_per_m)` by `round(tile_m[1] * px_per_m)` pixels. The fixture's
oak is 0.06 by 0.03 m at 1000 px per metre, so each picture is 60 by 30 pixels. A tile that rounds
to under one pixel on a side is refused. A picture that holds one value is refused at the bake, and
`pattern-blank` reads the same fault in a finished file.

The tile maps UV set 0, read in metres, through a Mapping scale of `1 / tile_m`, so it shows at its
stated size. A part with a patterned material needs a first UV layer named `UVMap` (UV set 0, in
real metres), or `finish` raises. A light map goes after it, as UV set 1.

- `build.uv_box(ob, units_per_metre)` adds that layer to any part. It projects each face flat onto
  the axis plane nearest its normal, on the mesh as it is: X faces map (y, z), Y faces (x, z) and Z
  faces (x, y). Call it on a mesh at scale 1, in build units.
- `build.extrude_profile(..., uv=units_per_metre)` unrolls a profile instead: v runs along the
  profile and u across the extrusion. A cap keeps the profile's own two coordinates.
- The cloth makers write their own UV set 0 in metres (see "Cloth goods").

A material with no pattern needs no UV.

The first pattern, `wood_grain`, needs these `params`, checked when the record is made, so at load too:

- `light`, `dark`: the two wood colours, each three numbers from 0 to 1.
- `plank_m`: the width of one plank, above 0. It must divide `tile_m[1]` into whole planks, or the
  tile would not wrap. The planks stack along V and the grain runs along U.

The second, `plain_weave`, is a linen: threads along U and along V, each passing over and under the
next, with a shade and a thickness that wander along each thread. It takes these `params`:

- `light`, `dark`: the two thread colours, each three numbers from 0 to 1.
- `thread_m`: the distance between two threads, above 0. It must divide each side of `tile_m` into an
  even number of threads, or the tile would not wrap. The picture needs at least two pixels a thread
  (`px_per_m` x `thread_m`), or the record is refused: fewer cannot hold the weave.

Lay UV set 0 as the cloth lies: bar 11's `cone_uv` unrolls a lampshade as the flat sheet it is cut
from.

The third, `brushed_pile`, is a velvet: a fine nap under soft patches, where a hand has left the pile
leaning one way or another. It takes these `params`:

- `light`, `dark`: the two pile colours, each three numbers from 0 to 1.
- `patch_m`: the size of a patch, above 0 and no longer than a side of `tile_m`.

The nap's clumps are 2 mm across, a fixed size, so `px_per_m` must be at least 1000 (two pixels a
clump), or the record is refused.

A missing or unknown param raises, naming it. The record's own `base` and `roughness` tint and
scale the pictures.

### What the first version leaves out

- Glow strength as a material value.
- Thin film and subsurface.
- A picture made for one part. A pattern is one repeating tile, not a picture per part.

### The checks and the fixture

`material-export` and `pattern-blank` read what a build wrote.

The two checks have a real fixture in the repository, `test/fixtures/materials/`: pack
`materials`, piece `Shelf` (an oak plank with a painted wood-grain pattern, a clear-coated block with a tinted
specular, a brushed steel bar, and a piped cushion whose face and band use one table material and
whose piping uses another) and piece `Floor`, with layout `room` placing `Shelf` twice. The bake
renames the materials of a piece placed twice: the baked file holds `oak.001` and `oak.002`, one
per placement, so both placements are renamed; the checks do not read the name. Build and bake it,
then gate the two material checks:

    MODEL_KIT_BLENDER=/path/to/blender uv run python test/fixtures/materials/build.py <folder>
    uv run model-kit bake <folder>/scene --stage test/fixtures/materials/stage.json
    uv run model-kit gate <folder>/scene --checks material-export,pattern-blank

The fixture's bake is a small test bake (16 texels per metre, 16 samples). A gate of every check
on it exits 1: `lightmap-density` reports the floor.
`test/blender/test_materials_fixture.py` builds and bakes it into a temporary folder and runs the
same two checks; nothing the build writes is committed.

## The tree grower

`model_kit.core.grow.grow_buds` grows one tree from a species rules file and a seed. It is the
only grower. Each year the tree adds nodes and buds, a bud wakes or sleeps by its light and its
leader, and the result is a skeleton: limbs, radii and leaves. `load_rules(path)` reads a species
file and merges the kit file `kinds/branching/botany.rules.json`; every number in either file
names the source rows behind it. Growing never runs in Blender: the skeleton is saved as
`.skeleton.npz`, and `model_kit.blender.grow` builds the mesh from it. Leaves sit on the twig
level, or on the highest level a young tree grew.

The checks measure the result against four lidar-scanned trees (Demol, Gielen and Verbeeck 2021,
CC-BY 4.0; credits in `test/fixtures/qsm/CREDITS.md`). A tree is judged by the facts the rules
cite, never by a number fitted until the trees pass.

**The card copy.** A grown tree has a game-weight copy: a piece with `cards_of` naming the grown
piece (`blender.grow.add_cards`, `core.grow.cards`). It has no skeleton of its own and shares its
source's. It ships the source's wood levels plus one `Cards_<shade>` part of leaf cards that carries
a painted leaf image (packed into the .glb as an alpha-cut material). The leaves are gathered into
round balls (the style's `dials.cards.ball_m`), each ball is covered with cards that sit on real
leaf centres and face the sky or the ground, and a card buried in a neighbouring ball and dark is
dropped. The dials are `ball_m`, `normal_mix` and `sky`, each with one `why`. A card piece is
`outlined: false` with an `outlined_why`. The bar `bars/02-redbud/` ships `Redbud_Cards`, and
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

The card rules are ported from Razel's "Just a simple tree",
github.com/MikeFernandez-Pro/just-a-simple-tree, MIT License, Copyright (c) 2026 Mike Fernandez.
The MIT permission notice is at the top of `core/grow/cards.py`. Razel's constants (card tilt,
roundness, burial, hidden share, rays, ambient-occlusion mix, fade-in, clump light) are kept as
named constants there.

## Cloth goods

Cushions, pillows and throws are not hand-modelled. A cushion or a pillow is cut from its sizes
(`model_kit.core.cloth`, plain numpy); a throw is dropped onto its supports by Blender's cloth
simulation and frozen (`model_kit.blender.cloth`). Think of the first as a pattern cut and sewn,
the second as a photograph of a cloth that has just settled. A stuffed cushion is not simulated:
a cushion filled by cloth pressure blew apart in both of two test runs.

Every maker takes a `Sight` (`core.sight`): `gap`, the eye limit in the pack's units
(`view_floor(view, units_per_metre)`), and `crease_deg`, the style's crease angle. Facet counts
come from it (`edges.segments_for`, never fewer than keep each joint under the crease angle), so
a nearer view gives more facets. Lengths are in the pack's units; `units_per_metre` turns UVs into
metres. A pose is a 4x4 glTF matrix (`core.cloth.pose(at, yaw_deg=, pitch_deg=, roll_deg=)`).

### The makers

```python
from model_kit.blender import cloth
from model_kit.core import cloth as cut
from model_kit.core.sight import Sight, view_floor

sight = Sight(view_floor(view, style.units_per_metre), style.crease_deg)

seat = cloth.box_cushion("cushion", root, {"face": canvas, "band": canvas, "piping": cord},
                         width=0.56, depth=0.56, height=0.10, corner=0.04, crown=0.015,
                         crown_bottom=0.012, pinch=0.008, piping=0.0015, sight=sight,
                         pose=cut.pose((0.43, 0.30, 0.0)), listed="c03", on="base")
pillow = cloth.knife_pillow("pillow", root, {"face": blue, "piping": blue}, width=0.40,
                            height=0.40, thick=0.12, waist=0.02, corner=0.025, piping=0.0015,
                            sight=sight, pose=cut.pose((0.43, 0.497, 0.0), yaw_deg=20),
                            listed="c04", on="cushion")
throw = cloth.drape("throw", root, wool, size=(0.80, 0.40), thickness=0.012, cell=0.01,
                    pose=cut.pose((-0.19, 0.62, 0.0)), colliders=[arm, base, seat],
                    hold=cloth.Hold((0.14, 0.24), (-1.0, 1.0)), sight=sight, frames=90,
                    listed="c05", on="arm")
fringe, count = cloth.fringe("fringe", throw, yarn, edges=("s0", "s1"), length=0.06,
                             thick=0.004, knot=0.008, pitch=0.012, sight=sight)
```

- `box_cushion(name, root, mats, *, width, depth, height, corner, crown, pinch, sight,
  crown_bottom=None, piping=None, plump=2.0, flat_bottom=0.0, pose=None, listed, group=None,
  on=None, rests_on=(), units_per_metre=1.0)` returns the cushion's one part. In its own frame x runs across `width`, z along `depth`, y up; the origin
  is the footprint's centre and y 0 the lowest point of the bottom face, so a pose at a support's
  top sets it on that support. `height` is the band, seam to seam; `crown` domes the top face
  above its seam, `crown_bottom` (default `crown`) the bottom face below its seam. `pinch` is how
  far the band's middle bulges past its seams. `corner` rounds the footprint. `piping` is a cord
  radius; a cord then runs along both seams. `plump` shapes the top face's section, `crown * (1 -
  rho^plump)` from the centre (rho 0) to the seam (rho 1): 2 is a parabola, and more keeps the
  middle full and rolls the edge down nearer the seam. `flat_bottom` is the share of the bottom
  face, from its centre, pressed flat at y 0, as a cushion's weight presses it on a board. A fully
  domed bottom touches the board over a small patch, the part of it within the contact length, and
  the `bearing` check judges the cushion on that patch: it stands while its centre of mass lies
  over it.
- `knife_pillow(name, root, mats, *, width, height, thick, waist, corner, sight, piping=None,
  plump=2.0, pose=None, listed, group=None, on=None, rests_on=(), units_per_metre=1.0)` returns
  the pillow's one part. It lies flat in its own frame: centred, its seam in y 0, `thick` through
  the middle. Each side bows in by `waist`, and `corner` rounds the soft points where the sides
  meet. `plump` shapes both faces.

Both makers measure the cover they cut as the `detail` check will (`core.edges.sagittas`) and cut
it finer, more rings or more outline points, until no smooth facet shows at the eye limit. A
maker raises when the seam's turn crosses the crease angle part way round, or when eight
fitting rounds still leave a facet the eye sees.
- `drape(name, root, mat, *, size, thickness, cell, pose, colliders, hold, sight, frames,
  sim=None, listed, group=None, on=None, rests_on=(), units_per_metre=1.0)` returns a `Drape`.
  The flat sheet is `size` (length along its x, width along its z) in cells about `cell` across.
  `pose` lays it: its centre at the pose's origin, its underside (local -y) on the support under
  the hold. `hold` is a `Hold(s=(from, to), t=(from, to))` rectangle in metres from the sheet's
  centre (s along the length, t across): its vertices are pinned where the pose lays them, as
  friction would keep them. The rest falls for `frames` frames onto `colliders`. `sim` is a
  `ClothSim`; its defaults were tuned by eye on one sheet (1 cm cells, 90 frames). The sizes are in
  the pack's units; `hold` and the settings of `sim` are in metres, and the fall is the same in any
  unit, to about half a millimetre. The sheet meets the `colliders` and no other object.
- `fringe(name, drape, mat, *, edges, length, thick, knot, pitch, sight, listed=None,
  group=None, units_per_metre=1.0)` returns the part and the tassel count. `edges` names some of
  `s0` and `s1` (the sheet's two ends) and `t0` and `t1` (its two sides). Tassels stand `pitch`
  apart, centred on each edge (`core.cloth.fringe_spots`: as many as fit). Each is `length` past
  the hem, `thick` across, with a round knot `knot` across just under the hem, and continues the
  cloth's line where the edge leaves it, so a hanging end hangs. `units_per_metre` must be the drape's. Its yarn runs half the eye limit
  into the hem: it touches the hem as the kit defines touching, no deeper.

`core.cloth.box_cushion`, `knife_pillow` and `tassel` give the same meshes without Blender (a
`Sewn` of `body` and `piping`, whose `whole()` is the one mesh a build makes of them, or a
`ClothMesh`), for tests and other tools.

### Parts, regions and paint

A cushion or pillow is one part: its cover and its piping cords, each a closed shell, with one
material per region: `face`, `band` (a cushion only) and `piping`. A cord is sewn to its cover,
so the two rest, touch and come apart as one; a cushion that leans on its cord touches its
support. Each cord lies outside the cover along its seam, a quarter of the eye limit clear of it
(`core.cloth.PIPING_CLEAR_OF_EYE`), and shares no space with it. Its section does not twist along
the seam, so the outline draws no line on it. A throw is one closed part (region `face`) and its
fringe one part `on` it, every tassel a closed shell. `mats` maps each region the part uses to a
material; a region with no material raises. A `mats` value may come from `build.slots` or from
`build.materials` (see "Materials and patterns"); the part then lists the table materials its
regions use. Shapes are `box` for cushions, pillows and throws
and `lathe` for a fringe.

Every face corner carries a UV (layer `UVMap`, glTF `TEXCOORD_0`) in real metres on the cloth's
grain, so a tiling cloth picture of known real size maps at its size; a lightmap UV goes after
it. A face panel is unrolled along each ray from its centre (the warp along x), a band along its
run (u) and down its height (v), a cord along its run and round its girth, a tassel along its
yarn. A throw's UV is the flat sheet's coordinates from its `s0`, `t0` corner, before the
simulation. A domed panel cannot lie flat without stretch: the tests hold each region's UV area
within 3 % of its real area, and a band stretches most at a bulging corner, as the real cloth
does.

### How the drape is made

1. The simulated sheet is the cloth's middle. The contact distance, where the solver holds it
   off a collider, is half the `thickness` plus half the eye limit, split evenly between the
   cloth's collision distance and the colliders' outer thickness. The flat sheet starts in
   contact: lifted off its pose by that distance.
2. Blender's cloth solver steps `frames` frames with the hold pinned. The colliders get a
   Collision modifier for the run, which is taken off again; the scene's frame range comes back.
3. The frozen sheet gets the fewest Catmull-Clark levels (at most 3) that bring every smooth
   facet of the thickened cloth under `sight.gap`; more than that raises (use a finer `cell`).
4. The solver holds cloth off a collider by a soft spring, so a sheet pulled round a corner comes
   in under its distance. Each point nearer a collider than the contact distance is moved out to
   it (`_settle`); a point inside a collider raises.
5. The sheet is thickened by half the `thickness` to each side, so its underside stands half
   the eye limit off the nearest collider and touches every support it lies on within the
   contact length. A corner of the thickened cloth inside a collider, or a collider's corner
   inside it, raises; so does a fold that crosses itself, which is a bend tighter than half the
   thickness (all the thickness on one side crossed at any bend tighter than the whole of it). A face grazing a curved support between corners stays under the eye
   limit at the chosen smoothing, and the gate's `crossings` measures it.

A drape is the same on every run with the same inputs (two test runs gave one vertex hash, and
`test/blender/test_cloth.py` compares two runs). It is the slow step: about 11 to 17 s for an
0.8 m by 0.4 m sheet in 1 cm cells over 90 frames. Self-collision is on, at a self
distance of 4 mm; a self distance of a whole 12 mm thickness took two minutes on the same sheet.
A fringe raises when a knot is as wide as the pitch or a tassel crosses one of the throw's
colliders.

A cloth row is held by tension and friction, not by resting on one patch: declare a throw's row
`held="bonded"` with that reason, as the proving scene does.

### What they cannot do yet

- A throw folded on itself before it falls (a blanket folded in half) is one sheet of the given
  thickness; fold it in the sizes instead.
- A throw laid bunched, so it hangs in deep folds, is not made. The solver creases a bunched
  sheet at single cells (turns of 110 to 160 degrees) whatever its stiffness, mass or quality,
  and a cloth 8 mm thick crosses itself there (measured on a 0.8 m by 0.64 m sheet).
- Two layers of one sheet are held twice `ClothSim.self_distance` (8 mm) apart at their
  middles, so a cloth thicker than that crosses itself where it lies doubled, and raises.
- Tassels are straight; they do not swing, splay or settle on what is under them.
- A cushion's piping cord is round and even; it does not wave as a sewn cord does.
- A pillow leaning on a cushion is placed by its pose; no maker settles it against its supports.
- The `ClothSim` defaults are tuned by eye on one test sheet in 1 cm cells. The per-vertex mass
  and the stiffnesses act per cell, so another cell size needs its own settings.

The proving scene `test/fixtures/cloth/` (build it with `uv run python
test/fixtures/cloth/build.py <folder>`) puts every maker in one piece for the gate.

### Upholstered parts

`model_kit.blender.upholstery` cuts three more parts from sizes, each one closed mesh with its UVs
in real metres. The arguments not listed below are `box_cushion`'s (`pose`, `listed`, `group`,
`on`, `rests_on`, `units_per_metre`). The docstrings in `model_kit.core.upholstery` hold the full
shape rules. Bar 09 uses the arm and the back, bar 10 the hung cloth.

```python
from model_kit.blender import upholstery

arm = upholstery.rolled_arm("arm", root, {"face": velvet, "band": velvet, "piping": velvet},
                            length=0.8, height_back=0.55, height_front=0.6, thick=0.14, nose=0.16,
                            roll=0.08, overhang=0.03, lean_deg=5, piping=0.003, sight=sight,
                            listed="c01")
```

- `rolled_arm(name, root, mats, *, length, height_back, height_front, thick, roll, overhang, lean_deg,
  sight, nose=None, front_pad=None, thick_foot=None, piping=None, piece_size=None,
  cord_ends="flat", ...)`: two flat panels with a padded roll along the top. Give `nose` for a roll
  that turns down the front, or `front_pad` for a flat front with a pad that stands that far out and
  a cord round it (it needs `piping`). `thick` is the width at the roll, `thick_foot` at
  the foot (None: no taper), `roll` the section's radius, `nose` the radius where the crown turns
  down the front, `overhang` how far the roll passes the outside panel. Frame: x across with the
  outside at -x, y up from the foot, z along with the front at +z; the origin is on the floor at the
  back end, under the inside panel. Refused: `thick` of 2 x `roll` or more, a `thick_foot` over
  `thick`, a `nose` too tight for the roll or the cord, a `front_pad` no thicker than the cord round
  it, a foot too thin for a pad between two cords, an `overhang` too small for the cord or for
  the crease to draw a line, a taper too steep for the overhang, and an arm with a nose whose panels
  fold just under the crease angle. An arm with a nose is measured after it is made, and cut finer
  where a facet would show.
- `wing_back(name, root, mats, *, width_top, width_foot, height, thick, wing, wing_radius, wing_deg,
  corner, lean_deg, crown, sight, foot_corner=None, piping=None, piece_size=None,
  cord_ends="flat", ...)`: a back
  whose sides bend forward into wings. `width_top` must be more than `width_foot`. `wing` is how
  far forward the wing's front edge stands, `wing_radius` the rear face's tightest bend, `wing_deg`
  its turn (over 0, up to 90), `crown` the front's padding. Frame: x across, y up from the foot, z
  toward the sitter; the origin is at the middle of the rear face's foot. Refused: a `wing_radius`
  of `thick` or less, a `wing` under the bend's own reach, and a corner too small for the eye limit,
  the cord or a clean cut; the message names the least corner found that builds. That search can
  take minutes on rare sizes, so the refusal is printed on stderr before it starts; from a script
  run in Blender through `runner`, that line shows only when Blender ends.
- `hung_cloth(name, root, mat, *, cloth_width, drop, gathered_top, gathered_hem, folds, thick, seed,
  sight, ...)`: a flat cloth hung in deep folds, as a curtain falls, in one material. `cloth_width`
  is gathered into `gathered_top` at the top and falls open to `gathered_hem`. `seed` draws the
  folds' own widths. Frame: x along the rod, y up from the hem, z toward the room. Refused: a row
  gathered so tight that the cloth folds through itself (the message names the least widths that
  fit), and a fold that would hang flat.

The regions in `mats` are `face`, `band` and `piping` for the arm and the back. `cord_ends` (the arm
and the back) is `"flat"`, each cord cut square, or `"round"`, each rounded over to a small
flat tip. `piece_size` is the diagonal of the whole piece's box; it sets how far a cord stands clear of its seam.
