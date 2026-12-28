# Changelog

Each version starts with a short list in plain words, then the details.

## 0.5.0

### In plain words

- The gate no longer says `passed` when something it should have measured was missing or broken. A scene file that lacks a part, or that holds a value which is not a number, is refused with the file and the place. A run that found nothing to judge reads `partial`. So a scene that passed with 0.4.0 can stop now: build it again, and bake it again when the message names the bake.
- A planted foot that slides slowly across the floor is now found: a man's foot may get about 1.7 cm from where it stood while it stays down, and no further. So a clip that passed with 0.4.0 can fail.
- For a clip that walks or runs on the spot, you can now write down how fast the game moves the body. Its feet are then judged as the game shows them. Without that speed, such feet can read as sliding.

### Details

- `load_scene` refuses these, so `gate` and `bake` print `cannot start` with the file and end with exit code 2, and `save_scene` raises (a fault in an old `bake/` folder does not stop a new bake):
  - a piece file that lacks a part the pack lists (before, only a part that a hold or a seat names), or that holds a part with no triangle;
  - the samples of a clip that a rig poses, when they lack a bone or a contact group of the rig or a prop of the clip; samples that hold an empty one; and a body part with no triangle;
  - a `bake.json` that lists no layer or no part in `uv_channel`, or that leaves out a still part of the baked .glb: each stands in `uv_channel` or in `unseen`;
  - `NaN` or an infinity in the triangles, samples, rest shells, the baked .glb or any JSON file of the scene (`core/strict_json.py`). Every comparison with NaN is false, so a check that read one found no fault;
  - `null`, text or `true` in place of a number in a rig's matrices, the materials table, and the lights and `uv_channel` of `bake.json`.
- `seam-jump` says when a layer's picture is missing, of another size or holds pixels that are not numbers, so a run of it alone is `partial`.
- `gate` prints `gate: skipped (no geometry in the scene): <pack>:<piece>` for a piece with no file, whatever checks run, and `gate: no check of this run had anything to judge in the scene, so nothing was measured` when that is so. Both make the run `partial`. `bend-quality` and `stress-poses` say when a rigged piece has no rig file, and the run is `partial`.
- `clip-hygiene` has a new rule, `drift`: while a support stays planted, its steps across the floor are followed one after the other, and the two places furthest apart on that path may be at most `tolerances.DRIFT_OF_EFFECTOR` times half the breadth of its own footprint (`supports.footprint_radius`) apart: about 1.7 cm on a man's foot. As with the slide rule, a drift too small to see from the piece's nearest `view` distance is counted in a coverage line, not reported. A leg chain's `effector_radius` does not count here. In a looping clip a plant goes on over the join. A foot that stands, rocks, rolls or pivots adds nothing. A rig that names supports and has no rest file leaves the rule not measured, so the run is `partial`.
- What `drift` does not find: a slide made while the foot also turns, even by a small part of a degree in each sample; and one made with the foot a few millimetres off the floor, steadily or again and again. In a `stand` clip the `stand` rule reports a foot that is off the floor by more than its limit, outside a `lifts` window. What `drift` can find wrongly: a foot that comes down or leaves low and at full speed, with no slowing, in a finely sampled clip (from about 50 to 60 samples a second); and a looping clip that snaps back at its join can count its slide twice.
- A clip takes `on_the_spot`: `velocity`, two numbers along x and z in the pack's units per second, and a `why`. The slide and drift rules then read each foot where the game shows it, and a coverage line gives the speed. Take the speed from the game: one taken from a foot that slides hides the slide. A clip with a `seat` cannot have it.

## 0.4.0

### In plain words

- The kit now works with every Python version it allows. Before, a project with another version than the one inside Blender (3.12, for example) could not start any command that uses Blender.
- The checks find more and give fewer false alarms. A part that was hidden where two shapes overlap is now found. So is a plug pushed too deep into its socket when the layout says that the two pieces touch. A foot that rocks or turns in place is no longer called sliding. So a model that passed with 0.3.0 can fail with this version, and the other way round.
- Baked light is safer, and a piece with a glowing screen or sign can be baked. If a baked piece glows, bake it again: its glow was counted too often, and no check finds that. The kit may ask you to bake other older scenes again too.
- A request that cannot be made now stops with the reason. Before, the kit sometimes made something else without a word, such as a narrower bevel. Some older files are refused too. In a stage file, write `radius` in place of `radius_m`. For a tree with the older `buds-v1` branches, take the tube-side settings out of its rules file and grow it again. A build script of your own can stop as well, because some Python names are gone, and the cloth's `Hold` is now in metres.
- Growing a tree takes less than half the time: the full redbud takes about 46 seconds of work for the processor instead of 113. An arm now keeps the distance you ask for from a small round shape, such as a knee or a microphone, so some poses can move by centimetres.

### Details

- Stage file: `radius` in place of `radius_m` for a point or spot light and for a work area. The number stays the same, in the layout's units. `bake.json` keeps its key `radius_m`, so a finished bake is read as before.
- `avoid` shapes of kind `ellipsoid`: the clearance is a real length for every size of shape. A point 1 cm outside a ball of 1 cm was read as 28 cm away on an arm of 20 cm. It is the distance to the nearest point of the surface, on an oblong shape too. `tolerances.AVOID_HEAD_SCALE_OF_REACH` is gone.
- `clearance` judges how deep a seated plug sinks when the layout names the two placements in `rests_on` or `against` too. Before, a coverage line said that it was not judged. A host with no `view` in such a pair stopped the gate with an error; its plug's depth now reads as not measured. The depth is now the shortest move that takes the two parts apart, with or without such a name. A plug that only touches a floor and a wall no longer reads as sunk by its own thickness. A plug that fills a block of its own section, and a thin pin driven in deeper than the limit, are now found; the pin read as deep as it is thick. `geom.overlap_depth` is gone.
- `tubes.sides` and `lite.tube_sides` in a tree's rules file, and a skeleton whose mesh is `buds-v1`, are refused by name. A tube's sides come from the `Sight` (the eye's distance), so `grown_parts` on a grown skeleton needs one. `buds.MESH_V1`, `RuleReader.int_choices`, `buds.V1_LITE_SWAPS` and the shape constants only the old mesh read are gone.
- `bake` switches off the glow of a still material (`emissiveFactor`, `emissiveTexture`) for the layers and the reflection pictures, keeps it in the exported .glb, and prints `GLOW <placement>: <parts>: ...`. This changes nothing for a scene with no such material. `--compare` shows the glow to the camera, through glass too, and lights nothing with it, as the browser does; the glow of a light's `glow` parts now shows through glass as well; a part a light lists in its `glow` shows the look's glow in place of its own.
- The grower measures a new limb only against the pieces near it. The gate takes about a tenth less time on the sorter bar.
- `model-kit build <build.py>` builds a copied piece, however the kit was installed.
- Two bakes of one scene at the same time keep their pictures apart, and a bake that cannot write its web pictures leaves the old bake in place. Each run works in a folder of its own, `bake.partial-<process>-<run>/`, and only a folder that a bake marked as its own is cleared. A finished bake that cannot take its place is kept, and no later run removes it. A `bake.partial` or `bake.old` that an older kit left is named, not touched. Where `bake` is a link, the link goes and a real folder takes its place. A closed pipe (`model-kit bake ... | head`) no longer stops a bake.
- `bake --compare` refuses a stage whose lights, layers, mode or live pieces are not the ones the bake was made with (the place of a sun or a sky, and a light's name, change nothing). Before, it compared two different scenes and printed a number. Another camera is still fine.
- `bake-files` has a new rule, `stale`: a piece that moved, or changed its parts, after the bake is found. It compares boxes, so a half turn of a piece where it stands is not. `bake.json` has a new field, `box_off`: how far the baked parts stood off when it was made. With an older bake that lacks it, a part that stands off is not compared and the run is `partial`: bake again.
- A work area's light cone reaches every subject and the margin round it, also when they stand at different heights or the light is tilted. Such a cone can be wider or narrower than before, so a stage with one bakes differently. A subject level with the light, or a cone of 90 degrees or more, is refused.
- A stage with two sky lights, or two ground lights, on one layer is refused: the bake used one of them.
- A bake record with an unknown `mode`, or with `live`, `full_layers` or `lights` out of shape, is refused.
- The page's light mixer clears a live light's highlight from a clear coat and a sheen in a `full` bake, names a file that the server does not send, and refuses a bake with more layers than the graphics card can read or a picture of another size.
- The compare cameras' near and far follow the style's units, so a scene in millimetres is drawn whole. A page that never finishes is stopped.
- `bake --timeout SECONDS` sets how long a bake may take (3600 seconds when left out), and a bake prints its lines as they come.
- A bake is refused when a pack's .glb does not hold the shape the scene folder holds: no check has measured that shape. Of a .glb with compressed or rounded corners only the parts and their numbers of triangles are compared, and the bake says so.
- A rigged piece that stands still in a bake is lit at rest, as the scene folder holds it. It was lit in the first pose of its clip.
- A bake starts and finishes its preparation sooner, and gives the same light maps. A reflection picture file no longer holds the date it was written, so the same bake gives the same file.
- `rolled_arm` with a `nose` cuts the arm finer where a facet would show, and refuses an arm whose panels fold just under the crease angle. Before, some narrowing arms came out blocky and the gate's `detail` check said so. Other arms keep their points, but for a few narrowing ones (25 of 1,129 random arms), which are cut finer too.
- Every check gives one answer to whether a part is closed. Copies of a corner that lie a rounding apart are joined when a scene is loaded, where that closes the part. So a part some checks read as open is read as closed, and can show a fault that was hidden. The files are not changed, and `save_scene` writes the corners as the scene's own file held them. A reflection point inside such a part now stops a bake.
- The Python names `bars.BarClass`, `lamp_light.KINDS` and `floaters.Y` are gone.
- Blender uses its own numpy, never the one installed beside the kit.
- `model-kit init --dir X` adds the kit to the project in X. Before, it changed the project of the current folder and said that X was done.
- A copy of the chibi bar (`03-chibi`) is built with `model-kit build rebuild.py`, in any project. Its README's commands worked in this repository only.
- `model-kit guide --where` also prints the folder of the browser files, and the guide says how a page uses the light mixer.
- The guide's sheet command names the bar to compare with. Without a name, the sheet draws the class's default bar.
- `init`, `guide` and `gate` no longer need a module that Windows lacks. The kit has not been tested on Windows.
- `from model_kit.core.grow import *` works.
- Gone, because nothing in the kit used them: the modules `core.export_compare`, `core.compare` and `blender.shells`; `build.add_face`; the plane cuts of `core.slices` (its ring cuts stay); `solve.AvoidShape`; `Stage.bakes_direct`; and `metres`, `metres_range` and `int_range` of `RuleReader`.
- Gone too, from inside the checks and the tree grower: `bearing.areas`, `seat_fit.front_edge`, `markings_flush.standoff`, `pieces.with_part_record`, `_pairs.place_pair` and `_pairs.related`; `reference_range.SCALE_MATCH` and `SCALE_STEPS`; `REACH_MIN_M`, `REACH_CAP_M`, `REACH_FAR_F`, `REACH_STEP_M` and `WOBBLE_BOX` of `grow.shape`; and `EMPTY` of `grow.mesh`.
- Parameters that changed nothing are gone: `style` of `edges.position_step`, `seg_a` and `seg_b` of `grow.segments.left_out`, `capped` of `_contact.solid_of` and `_contact.made_of`, `two` of `bake_strips.ring_cut`, and `thick` of `bake_strips.stretch_island`.
- `Placement.turn()` gives a placement's rotation, and `LayoutPlacement.placement()` the placement a layout row makes.
- `Listed` needs no `owner`: it is a note that no check reads.
- A layout that would not read back as written now names the field that differs, as a pack does.
- `build.lathe_into` refuses fewer than 3 segments by name. Before, it left an empty mesh.
- `bars_build.install_bar` stops by name when it is called inside Blender, and says so when the scene it replaces held a bake.
- `compare.chromium_problem()` says why the browser cannot start; it replaces `compare.chromium_available`.
- `metagate.catches(check, plant)` is public: it says whether a check reports a planted fault, for a test of a new check.
- The guides name every field of a pack's records, the allow file's line format, and what `profile` expects.
- `clip-hygiene` measures a slide by the place of the planted foot that moves least across the floor, not by its lowest point. A clip that fails today because a foot rocks, rolls or pivots now passes. So does one whose planted foot spins about its own middle, or slides a little in the same step as it turns: the check no longer finds these. Two planted samples with no point of the foot down at both leave the slide unmeasured, and the run is `partial`: sample the clip finer. A seat on a carried prop counts as using the prop.
- `near-crease` reads a style with a `crease_deg` and no `outline` key as unmeasured, so the run is `partial`; it used to pass with the check off. Write `"outline": "runtime"`, `"none"` or null in `dials.edges`. Any other value is refused.
- An allow line matches an item with square brackets (`dj holds[0]: ...`) as it is printed.
- `export-hygiene` has two new rules, `root-turn` and `root-scale`, and `PackBuilder.finish` refuses such a root.
- `no-fallback` has two new rules, `conditional-set` and `caught-miss`, and its old rules read a table that comes from another table, a call or an `or`. A build script of yours that sets a point when a lookup misses can fail now.
- `bend-quality` names a clip that has no samples, and the run is `partial`.
- `load_scene` refuses samples that do not reach from a clip's first frame to its last or have a hole in between (a gap of more than four of the clip's own steps), and a rig file whose bones rest elsewhere than the pack's. `export_rig` refuses such an armature. `save_scene` refuses a scene with a bake; it used to leave the bake out without a word.
- A part made of closed shells that overlap (a lap joint, a post through a rail) is solid where they do. Before, a part sunk there passed `crossings`, and every check that asks what lies inside a part read a hole.
- `topology` reads the volume of each shell of a part, so one shell that faces in is found. A hollow still passes.
- `floaters` takes the floor from the parts that can carry the piece, so not from a cable. A lamp whose cord hangs below its base passes. `floaters` no longer finds a lamp whose base stands clear above the table its cord lies on. `clearance` finds it when the lamp `rests_on` the table in a layout; a lamp with no layout around it is not checked for this.
- `inset-seat` finds a printed patch whose middle is buried in a curved host.
- `bearing` leaves a fastener in an open mesh unmeasured, not failed.
- `clearance` finds a piece wholly inside another however near its walls are.
- `lightmap-overlap` names every pair of three or more parts on one texel, and `coplanar` no longer depends on the order of a part's triangles.
- `bend-quality` finds each ring once, at rest, and follows it. A sleeve with an inner and an outer wall no longer reads one wall against the other. `core.slices` has `find_ring` and `find_rings` in place of `ring_loop` and `ring_slices`.
- `mirror-pair` reads where a mirrored target aims, and with which tool, not its key and chain alone. A mirrored clip whose arms aim at the unmirrored places now fails. The mirrored tool is the one on the mirrored bone, so each hand may have its own. An aim it cannot mirror (on a carried prop, or with no `view`) is unmeasured, and the run is `partial`.
- `material-export` has a new rule, `extra`: a primitive in the .glb with a material its part does not name.
- `bake-files` has a new rule, `placement`: a placement of the baked layout that does not move and is not in the baked .glb. `material-export` and `pattern-blank` read the layout that was baked, not every layout.
- `clearance` says so when two placements name each other, because it judges only one of the two contacts.
- The solver reads a whole clip: what a solid passes through between two keys, and a key whose depth a later key changes. A clip it called clear can now report a depth. The keys it adds between two of yours stay when they leave the chain less deep at the whole frames a player shows, and go when they leave it deeper. It does not read a body that moves between two keys of an arm, nor the way from the last key of a loop back to its first. A solid whose `offset` is scaled is refused. A tool tip that misses its aim keeps the nearest of its tries that is no deeper in a solid than the last, not always the last.
- `sheet` draws a part painted with a picture, or on its corners, in the mean colour of its surface, not white, and draws a piece that hangs under its origin whole. A sheet of a piece that reaches a little under its origin, such as the desk of `05-lamp`, is framed a little differently. A pack that stands in its stage frame can be drawn too.
- `soft.build_piece` writes every field and record of the authored piece. It used to leave out `outlined`, the uses, holds, seats, mounts and lights, and a part's flags. A part given another material than the one it names is refused.
- `cloth.drape` falls the same in any unit, to about half a millimetre: the fall is simulated in metres, and `Hold` is in metres. The sheet meets its `colliders` only. At 1 unit a metre it also met any other object with a Collision modifier. A build with other than 1 unit a metre that gave its `Hold` in units must give it in metres. `cloth.fringe` refuses other units than its drape's.
- A metaball element is its written size at every threshold, not only at 0.6, and at every size: Blender used to cut an ellipsoid longer than about a metre. A threshold of 2 or more is refused, for no element reaches it.
- `keys` refuses a key with ELASTIC or BACK interpolation (but for a curve's last, which moves nothing) and a frame rate that is no whole number: a key file cannot hold them.
- Copies of a part whose custom normals are equal can share one mesh in the .glb. They used to get one each.
- A tree rules file whose fit `seeds` have a fraction is refused. The fraction used to be cut off.
- `build.slab` keeps the bevel it is asked for, and refuses one that does not fit under half the thinnest side. It used to narrow it without a word.
- `build.rounded_profile` gives no point twice. `measured.fill` counts the piece's own parts only, whatever stands beside it. A material on the object's slot, not its mesh's, is the one recorded.
- `bind.effector_radius` gives a vertex with equal weights to the group the export gives it.
- A cord with round ends keeps its line where it bends near an end, and crosses itself nowhere there. An arm with a padded front refuses a foot too thin for its cord. A `lite` tree that thins no leaves keeps its full leaf area. A flatten whose end is under its start, or that changes nothing, is refused.
- The tree cards page draws with the kit's own three.js and loads nothing from another site.

## 0.3.0

### In plain words

- Three new pieces to copy from, each with baked light: a wing-back armchair, a curtain on a rod, and a table lamp lit by its own bulb. The curtain passes every check. The other two say in their README which light findings stay.
- New makers cut soft furniture from sizes, and parts can show wood grain, linen weave, brushed velvet and reflections in the browser.
- The checks find more. A part set just past the edge of what holds it, or a piece that rests on nothing, used to go unreported and is now named. So a model that passed with 0.2.1 can fail with this version.
- A model with many parts can be checked in full. One with 81 parts now takes about half an hour; before, the check was not done after two and a half hours.
- One seed grows the same tree on different computers, but a different tree than before. A tree made with an earlier version keeps its shape, but the checks can now reject it: grow it again, or stay on the version that made it.

### Details

- The chibi's README said that the gate passes. It reads `partial`; the README now lists the 18 findings the bar keeps.
- `model-kit init` says when another version is installed and prints the command that changes it. Before, it said "already installed" and nothing more. When uv fails, init shows what uv said.
- `model-kit bake` also writes each layer as a `.png` beside its `.exr`, for a page on a host that serves no `.exr`. `model-kit bake-web <scene>` does the same for a bake made before.
- `bake --compare` takes `--look`, `--compare-size`, `--compare-samples` and `--compare-gpu`.
- Skeleton-match can reject a tree grown with 0.2.1: the root flare of the grown mesh changed. The redbud of 0.2.1 fails on its `Trunk_Roots`; the sweetgum still passes.
- Shiny parts can show a reflection rendered in Blender, and the browser draws it.
- Models get their materials from a material table, including baked wood-grain, linen-weave and brushed-velvet patterns, and a check makes sure each part's materials and files agree.
- Baked light handles thin parts and objects that stand on a surface better.
- New makers cut soft furniture from sizes: rolled arms, wing backs, piped cushions and hung curtains. A size that cannot be built is refused, with a size that can. A rolled arm's front can be round or a flat pad with a cord round it, and cords can end round.
- Baked light no longer leaves black specks beside narrow gaps, and joins in the light map go where people see them least.
- Damaged or zero-size pictures are refused instead of read.
- The browser pictures of `bake --compare` come closer to what a visitor sees: clear glass no longer turns cream, folded cloth no longer shows dark streaks, and `--compare-gpu` draws them on the graphics card.
- One seed grows the same tree on different processors. A seed grows a different tree than it did before, so a tree made with an earlier version keeps its skeleton file but does not regrow from its rules.
- Trees with a trunk that bends sharply near the ground can now be built.
- The gate tests itself by planting faults. It tries each fault on the real part first. When the part's own shape hides the fault, it uses a small dummy with the fault built in, and says so.
- A run is `partial` when the gate could not show that one of its rules can fail. Before, such a run could read `passed`.
- A cap, ring or sleeve that fits a round post exactly passes bearing and clearance when both parts have the shape `lathe` and turn about one axis.
- A light bake whose record does not state the light unit this version reads is refused, with a message to bake again. Bakes made with 0.2.0 or 0.2.1 state it and still load.
- A bake stops before it renders any light when two pieces of its light map lie on each other, and the gate finds the same fault inside one part.
- A low limb of a grown tree no longer sinks into the soil.
- Setting up the kit in a project keeps the project's own `AGENTS.md` in force.
- A part set just past the edge of what it rests on or hangs from, or touching it only along an edge, is reported. Before, bearing called it not applicable. Legs and sides that widen to the floor are read too. Where the support's edge has a chamfer or a round wider than about the smallest gap a viewer can see, such a part can still go unreported.
- A post, a jamb or a beam modelled in one mesh with the floor is found when it stands too near a low piece on a rug. Before, clearance took the floor under the rug for the nearest place and said nothing.
- A placed piece that `rests_on` another must have it underneath. A shelf that rests on a wall is reported, and so is a sofa that touches the wall of the room it stands in when the layout does not say so. Before, any touch passed. Name such a room in `rests_on` and in `against`. A panel hung on a sloped cleat of a wall can be named the same way. How deep a piece is sunk into what it rests on is now said in the report, and is not judged. A piece that stands a little in the floor and is pressed a little into a wall is read at each of those places on its own, so its legs, its back and its arms may each be off by a different amount. A softened or rounded edge under a piece is not a second contact.
- The take-apart check is faster on a piece with many parts. It finds the same faults.
- Baked reflections: the stage file takes a reflections block; the bake renders a reflection picture per point and layer, and the mixer draws them as each mesh's environment. Bar 08, the swatch bar, enters.
- Materials: Blender materials come from the pack's table, a part carries only the materials its faces use, UV set 0 is in metres, and patterns bake without changing the scene. Three patterns: `wood_grain`, `plain_weave` and `brushed_pile`; a picture too coarse for a cloth's threads or nap is refused. New checks: `material-export` and `pattern-blank`.
- Bake: a contact cut along the outline of what stands on a surface, thin islands laid as straight strips, smooth regions grown from the stored normals, and light held on the mesh's own normal.
- Seam-jump takes each seam's bend as the picture sees it.
- Two faces a few millionths of a radian from flush cross only where they meet. Before, two that stood apart could read as a crossing (the cord along a cushion's nearly straight side), and a real one could be missed.
- Grower: a bud on the face between two shadow cells takes the upper one, whatever its last bit; directions are computed without BLAS and rounded where they are made; pipe radii come from a count of tips, so equal siblings tie exactly.
- The redbud and sweetgum bars are rebuilt with trees from this grower. The full sweetgum is now seed 6.
- Grown mesh: a bend with no room for its arc used to stay a sharp crease even where it showed, which stopped the build in a trunk's root flare and failed `detail` on a limb. The node that crowds it is now dropped, the arc clears the root lobes, and the flare's rings no longer cross. Two rings closer than the pack's weld are one ring. A tree that already meshed with nothing showing keeps its mesh, apart from such a doubled ring or a flare whose rings crossed.
- Clip-hygiene: the slide rule follows one point of a flat sole, not whichever of its equally low points float noise puts lowest.
- Standing: a new check; a placed piece with no `on` and no `rests_on` must have its lowest point at the layout's floor. A layout whose placements rest on or plug into each other in a circle is refused.
- Bars 09 (armchair), 10 (curtain) and 11 (table lamp) enter. Each README states what the light check still reports.
- Upholstery and cloth: rolled arm, wing back, piping cord and hung cloth. Each result is checked in float32 for zero-area faces, self-cuts and creases before it is returned.
- Bake, what is seen: every polygon beside a seen one is baked, and aimed rays follow a narrow gap from there. A polygon that lies against another part stays out. That rule is one, shared with the contact cut, and measures in float64.
- Bake, unwrap: a closed cord unrolls whole; a tube or cord is cut open where the cameras see it least; a turned band is laid straight, so a ring round it is one texel row. The bake prints `ROWS` lines. The light map's layout of any piece can change at its next bake.
- Bake, cut: points lie on each polygon's own plane, only thin regions are joined, triangles of no area are mended, and a polygon that cannot be triangulated is kept whole and named, never dropped.
- Bake, unwrap: a flat or rolled region that the unwrap spoiled because of a very thin triangle is now laid polygon by polygon and stays one island. A light map's layout can change at its next bake.
- Bake, cut: a polygon whose outline runs back along itself is now named from every first corner when it cannot be cut, and a polygon whose area the cut changed is named.
- Seam-jump allows the step a baked lamp makes across a bent seam, holds edge light at zero or above, and says when a dark side cannot be judged. It also says when the picture is too coarse to judge a seam (a thin cord, a bevel only a few texels wide), and the run is then `partial`; before, it skipped those seams without a word.
- Lightmap-density and seam-jump judge only surfaces that show the light map; `bake.json` names the parts left out in `left_out`.
- Clearance, bearing and take-apart: a gap counts only where nothing fills it; a part clamped by a retainer is judged by the clamp; layout placements can name further meant contacts with `against`; large parts are measured without sampling them whole.
- Glow: a light's glow part shows on any page that uses the shipped mixer, tinted by its own base colour.
- Bake-files: a picture with a pixel that is not a finite number is a finding, and so is a seen placement with no finite `error`, as with no finite `noise`.
- Pictures: every malformed or zero-size picture is refused, with bounds on two memory and file-name risks.
- Docs: rules and reference for the baked-light steps; kit texts state measured facts and how they were measured.
- Gate: a plant can carry a dummy, tried only when no fault on the real part is caught. The gate prints `self-test proved on a dummy, not on this part`, and still stops when the check misses the dummy too.
- Gate: each rule of a check with several rules has a name, and only that rule's own finding counts for its plant. A rule with no plant and no `not applicable` line is `Unmeasured`, so the run is `partial`. So is a check whose every plant was skipped behind allowed findings, when it has no dummy.
- Bearing: a part that meets its host by an edge alone is judged on that edge and tips off or swings off; before, its line read not applicable. With the centre of mass between the edges it stays not applicable, and so does a part set lower than the top beside it, or one slid off a support whose chamfer or round is wider than about the contact length. A support whose sides lean out to the floor no longer hides a slid part. A support outline with no width now prints the true distance to it, where it printed 0.00 mm.
- Bearing and clearance: when both parts of a pair are declared `lathe` and their meshes are closed, full rounds about one shared axis, a finding is dropped if the true rounds share no space, or if the seat lies wholly on the round it bears on. Any other pair is read as its facets are drawn, so an exact fit can still be a finding there.
- Clearance: a gap that is too small and a plug that is sunk too deep are reported apart, so one no longer hides the other.
- Bake record: the Python readers share one reader of `bake.json`. It refuses a `bake` version other than 1, `units` other than `irradiance/pi`, and a layer or reflection point out of shape. The browser mixer checks the version and the units too.
- Lightmap-overlap: two islands of one part on one texel are a finding. The bake runs the same check after packing and stops there.
- Bake: the baked .glb carries the normals the unwrap compared, so seam-jump reads the same ones. The `BAKE device` and `BAKE samples` lines now reach the person.
- Grower: a limb whose wood would reach into the soil turns up from its seat until it is a twig's radius clear. No limb is dropped.
- Records: materials, patterns, piece lights, keep-offs and clip windows check themselves, also when built in code. A pattern with a missing, unknown or bad setting is refused when the pack loads, not in the Blender build.
- Pictures: an EXR whose header claims more pixels than its bytes can hold is refused before memory is set aside.
- Init: a new `CLAUDE.md` beside an `AGENTS.md` imports it, the install includes the `sheet` extra, and the wheel ships `REFERENCE.md`.
- Take-apart: the ways out are read side by side and the one that cuts least so far is read on, so only the least deep way is read to its end; along a way the group pairs are tried cheapest first. A pair that cannot be read on a way that was left has no `Unmeasured` line; before, it could have one, by the order the ways were tried in. The way out of a mesh is read through its search tree when the points are many. Findings and coverage lines are identical on every bar.

## 0.2.1

### In plain words

- Trees can ship a light "card" version for games, with leaves drawn as flat cards that keep their colour from far away.
- Light can be baked into a model, and a new check catches light that jumps across texture seams.
- The browser sums the baked light live, and a compare tool checks it against Blender's render.

### Details

- Cards: the card piece and its leaf image ship in the .glb; leaf colour is bled under clear texels so far mips keep it; each card material is named for its piece. The redbud bar ships `Redbud_Cards`.
- Bake: unwrap each smooth region whole, pack on smooth stand-ins, fill 2 rings of margin at the shipped size, and bake into `bake.partial/`, swapping it in only on success. A still placement can bake at its own `texels_per_m`.
- New gate checks: `seam-jump` (light jumping across lightmap seams) and lightmap density, with plants.
- Mixer: sums the bake's layers live in three.js and refuses unknown layers or a GPU that cannot draw floats. Compare measures only pixels both pictures cover.
- glb: refuse an accessor that runs past its buffer view or the file.
- Bar 05 commits an indirect light bake.

Earlier versions are listed on the repo's GitHub tags.
