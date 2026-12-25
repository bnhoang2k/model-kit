# Changelog

Each version starts with a short list in plain words, then the details.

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
