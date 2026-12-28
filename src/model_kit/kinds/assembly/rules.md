# Assembly pieces: what each check measures

An assembly piece is put together from parts by a build script. A check lists here only if its
`kinds` names `assembly`. Each heading below is the name of a registered check, with what it
measures and the plant that proves it can fail. A joint can cancel a plant on a real part (a panel
lifted along its slot still touches), so the plants of floaters, topology, frames, near-crease,
inset-seat, bearing, coplanar and the two bake checks that compare islands fall back to a dummy: a small specimen
added to the piece or beside it, with the same fault built in. The gate then prints `self-test proved
on a dummy, not on this part`, and it stops when the check misses the dummy too. Of the clip
and layout checks below, `overlap`, `clip-hygiene`, `sides`, `receiver` and `connectors` have dummies
as well: a box that moves with a carried piece, a copy of the clip, the piece or the layout, and one
more connector.

A check of several rules names each. Every rule has a plant, a dummy or a `not applicable` line that says
why the scene gives it nothing to judge. A rule with none of these is not proven: the gate says so and the
run is `partial`. It says the same of a run in which no check had anything to judge, and of a piece the
pack lists and the scene has no geometry for. A listed part with no geometry, or a value that is not a
finite number, stops the run before any check.

The body, clip, layout and scene checks (`must-touch`, `reach`, `trace`, `sides`, `mirror-pair`,
`no-fallback`, `overlap`, `solver-error`, `clip-hygiene`, `stress-poses`, `bend-quality`,
`seat-fit`, `receiver`, `connectors`, `export-hygiene`, `bake-files`, `lightmap-overlap`,
`seam-jump`, `lightmap-density`, `material-export`, `pattern-blank`, `coverage`) measure a posed body, a clip, a layout, a pack's packed file, a light bake or the
whole scene, not a recipe, so they declare no kind and have
no heading here. The last section, "Baked pieces", is a rule for a piece that will be baked, not a
check.

## crossings

Two parts of one piece must not sink into each other. Each pair of parts whose boxes overlap and
whose surfaces meet is measured for how far they share space (the shortest move that separates
them, the penetration depth of collision detection, read from samples of both surfaces) and for
the thickness of the thinner part there (a cone of rays, the shape diameter). A pair fails when the shared depth is over half the thinner
part's thickness: a part sunk more than halfway into another is embedded, not resting. The limit
follows the parts and not the pack. Flush contact shares nothing, and neither do two parts that
meet on one curve and cross by no more than their facets lie off it (see "Facets of a round" below).
A part that is open cannot be
measured and leaves the run `partial`. A designed join, such as a pin in its socket, a tenon in
its mortise or a bolt through a plate, is an allowlist line with a reason. Plant: a copy of one
part sunk twice the limit into its neighbour. The check must flag the pair.

## take-apart

Each group of a piece must come away from the others without cutting them. The groups are
taken apart one at a time, the last one built first, and a group taken off earlier is gone, as in
a real teardown: the moving group is measured only against the groups still on the piece, as
built. A group is tried first along its pull, the line from the piece's centre to its own centre.
If that cuts, it is tried along each of 26 fixed ways (the 13 directions crossings reads, both
signs), the ways nearest its pull first, and it comes away when any one is clear. A group at the
piece's centre has no pull and is tried along the 26. Along a way the group moves out in 21 equal
shares of the piece size from 0 to 1. Each pair is measured as `crossings` does, with the same
limit (half the thinner part's thickness), and cuts when the space it shares is deeper than that
limit and, for a pair that shares space at rest, deeper than at rest by more than the finer sample
spacing of the two (a seat at rest is `crossings`' to allow). So the check is never
stricter than the pull alone, for a group that has one. When every way cuts, the finding names the
way that cuts least deep as a unit vector. Only that way is read to its end: the
others are left once they cut as deep, so a pair that could not be read later on one of them has no
line. A part whose whole surface would pass the sample cap (a hung cloth) is sampled for each pair alone, at each share, on its triangles that meet the other
part's box. A pair still over the cap there is its own `Unmeasured` line naming the pair (never its
group), and a way along which a pair was not measured is never read as clear: with no cut found on
it, the group gets no finding, only the line. A cable (a part that bends) neither moves nor blocks:
only its rigid plugs are tried, and it says so in a `not applicable` line. A piece in one group
has nothing to take apart. Source: Wilson and Latombe 1994 (read, section 5.3 and p. 372), a part comes
out along a direction nothing blocks. Plant: six slabs around one group, a gap clear of it and as
thick as the piece is large, in a group of their own that is built first and so comes off last. No
way out is free, so the check must flag the pair of groups. The group is the one with the fewest
sample points whose parts stay under the sample cap against every slab in every move of the
sweep (and its pull); with none there is no plant, an `Unmeasured` line says so, and the gate does not stop on a blind check.

## floaters

Each part reaches something that stands. A part with `on` must touch its `on` part, and a part
with no `on` must rest on the piece's floor or be named an anchor in `measured.hosts`. The floor is
the lowest point of the parts that can carry the piece: a cable may hang below it, past the edge of
what the piece stands on, and a printed part sets none (a cloth sets it, as any solid does);
touching means within the piece's contact length: one arcminute (`EYE_RESOLUTION_ARCMIN`) at the
piece's `view.nearest_m`, in project units through `units_per_metre` (`sight.contact_length`).
A gap a viewer can tell apart is a float, and a smaller one touches. A side the view lists as
`hidden` changes nothing here: a float is a physical fault. A piece with no `view` has no contact
length and is `Unmeasured`. A part with `rests_on` must touch each support it names (`<part> off
<support>`). The `on` part, the support and the floor are rules of their own, and so is a part with no
triangles (`empty`); each plant counts only when its own rule reports it. Plants: for each of the
three, lift one small part twice the contact length off what holds it. Where no part can be lifted
for a rule, a real part's record is made wrong instead: it names a part it does not touch, or loses
its hold while it stands clear of the floor. A part on several supports is also tilted off the one it
shares least contact with, and made to name a support it does not touch. The smallest part that holds
no other loses its triangles.

## topology

Each part is one closed surface the runtime outline can follow. Corners within a small share of the
piece size (the diagonal of the box of all its parts) are welded. Where that weld closes a part, the
scene is loaded with its corners joined, so every other check reads it as closed too. Then a part must have no zero-area
face (a face with a repeated corner, or with an area under a small share of its own longest edge
squared), no open edge, no edge on 3 or more faces, a consistent winding and a positive volume, each
closed shell of it on its own. A shell that lies wholly in the part's outward shells is a hollow,
and faces in by design. Only a face with a repeated corner is dropped before the edges are counted,
so a thin sliver never opens an edge. Parts of shape `leaf`, `cable` or `decal`, and of role
`skip_outline`, are left out. Each fault is a rule of its own with its own finding, and a part with
nothing to measure (no triangles, no extent, no face left) breaks the `empty` rule. Plants, each
counted only when its own rule reports it: one face of every part flipped, and on the part with the
fewest triangles a zero-area face added, a face taken out, a face given twice, every face turned
over, every face taken out, and a second, smaller shell added that is inside out. A box with the
same fault stands in where a broken part hides it.

## frames

Each point and direction in a piece's manifest is read in the frame it is written in, and lies
where it says. Every clip and layout that places the piece must name its `frame.axes`; every hold,
seat and mount point must lie within the piece's contact length of its surface parts (a mount: of
any part; a piece with no `view` has no contact length, so this rule is `Unmeasured`); and a
hold's `off` must lie within an angle of the outward normal at the nearest surface point. Plant: a copy of the piece in another frame, a copy with y and z swapped,
and a copy with one `off` turned past the angle. The check must flag each. The three are rules of
their own, and one that the scene gives nothing to judge (no hold, no layout) prints a `not applicable` line.

## done

Each piece says what done looks like and how big it is: `done` is text with something in it and
`size_class` is one of the allowed classes. The pack loader already refuses both, so this guards
a pack built in code. Plant: a copy with `done` emptied, and one with `size_class` blanked. The
check must flag each.

## keep-off

A mount stays clear of the features its piece says to keep off: a truss coupler, a brace node,
any spot where a mount would land on something it must not sit on. A piece lists `keep_off`
points, each with a radius. Every mount of the piece is measured against every point, and a mount
nearer than the radius fails. The check reads the manifest, so a piece with no geometry in the
scene is measured too. Plant: a copy with one mount moved onto a keep-off point. The check must
flag the pair.

## mirror-exact

A mirrored part is its source's exact image, triangle for triangle. A reflection keeps every
vertex, so a part and its mirror hold the same triangles; a quad split along its other diagonal on
one side draws a different crease there. A pair is a part whose `form` is `mirror_of` another, or
two parts whose bones swap under the rig's mirror map. The source's triangles, reflected and with
their corners welded, must be the target's triangles. When each side holds the same number of
parts on those bones, each source pairs with the target it matches best; when the counts differ,
the group is `Unmeasured`. Plant: one quad's diagonal flipped on the target of each pair. The
check must flag the pair.

## clearance

Two separate pieces placed side by side keep a gap a finger fits through, or they are joined. In
each layout, every pair of placements with no `on`, `rests_on` or `against` between them is measured for the
nearest distance between their solid parts at the placed transforms, and a pair that touches,
overlaps or sits under 25 mm (`MIN_GAP_M`, ISO 13854's finger gap, in real metres times
`units_per_metre`) fails. A placement that `rests_on` another must touch it instead, within the
resting piece's contact length, and so must each placement it names in `against` (the further
contacts it has by design: a second support, the wall it is fixed to). Which side each lies on is
judged too; see "What a layout says of a held piece" below. Parts of
shape `cable` are left out, and so are branching pieces. Plant: one placement moved toward its
nearest unjoined neighbour to half the minimum gap, and one resting placement lifted twice the
contact length off its host; one placement moved clear of a contact it names in `against`; one held
by a wall of its host with nothing under it, and one with a wall of its host beside it that no name
covers; for a host named for two contacts, one with only a ledge of it underneath; and one
seated plug moved into its host part, or, where a hollow host part still shares nothing with it, two
cubes on one centre in place of the two parts. The gap, the rest, the contact named in `against`,
the carrying, the other side and
the plug's depth are rules of their own: each plant counts only when its own rule reports it.

A gap is a gap only where nothing fills it. A chair on a rug, the rug on the floor: the chair's
feet are 18 mm off the floor, but the rug is in that gap. When one piece reaches another through
a chain of `rests_on`, a near place between them (a point of a solid within 25 mm of the other
piece, with its nearest point on it) is left out when the straight line between them runs through
a closed solid of a placement strictly between them in the chain, never one of the pair, or when
one end of the line lies within the contact length of such a solid (a foot flush with the rug's
edge, or the floor at its rim). A line along a face or an edge of that solid lies in it; a line
that only touches it at a point does not. Every other near place is still judged against 25 mm: a
foot that overhangs the rug's edge by more than the contact length, a leg 10 mm from the wall.
The search cuts the top piece's triangles down to the contact length and drops those that are too
far or proven filled (every place on them filled, by a proof). The proof reads a flat region (the
coplanar triangles that meet, out to their border edges) as one face, so a flat base on a flat rug
over a flat floor costs the same however finely they are cut; a woven rug or a floor with relief
costs work along its triangles near the gap, since each of its slopes is a face of its own. Each
island of a part (a post or a beam that is a second shell of the floor's part) is a place of its
own, as one that is a part of its own is. So is a post or a jamb welded into the floor's one mesh:
the floor is parted at the height of the lowest point of the piece's part, and each connected run of
faces that rises beside the piece is searched alone. A face rises beside the piece when it reaches
above that height and does not look up more than sideways (45 degrees, `BEARING_WALL_COSINE`). A
floor that climbs gently past a rug so stays one floor, however it is cut. The price is a slope of
under 45 degrees that starts beside a low piece: it is no place of its own, and goes unread where
the filled floor under the piece is nearer. Up is the way up of what the piece stands on, so a room
and its rug tilted together read as level ones do. The search stops at the true gap within a contact
length. A pair whose search passes the kit's sample cap reads from the best place found when that is
under 25 mm (the line says a nearer place may
lie past the cap), and is `Unmeasured` otherwise; the gate goes on. A pair none of whose plants can
be measured reads `Unmeasured` and the next nearest pair is planted.
A pair that touches or crosses is never excused, and needs no `view` to be found. A rug that
covers the whole of a pair has no place left: the plant moves the rug out of the pair's box, so
the bare gap must fire. A pair never closer than 25 mm at a corner has no plant and a plain
line. A part that is not a closed mesh fills nothing. A piece that stands partly on the rug and
partly on the floor names the floor in `against`; the pair is then a meant contact, and the 25 mm
rule no longer reads the floor's other parts. A wall of the same placement that the chair touches is
still found (the other side, above); one it stands a few millimetres from is not. Keep a wall in a
placement of its own to have that gap judged too.

A plug seated in a socket is the one contact between unjoined pieces that is meant, and a power
mount refuses a placed piece (`receiver`), so a connector end joins it. A connector end that names
a layout and a host placement seats the cable piece's plug part (the end's `plug` record and every
part resting `on` it, such as its blades) in the part of the host the mount names (the mount's
`part` record). Only those pairs of parts are not judged; the plug against the host's other parts,
and every other part of the two pieces, still are. A cable piece with more than one placement in
the layout seats nothing, as in `connectors`; so does an end with no `plug` or a mount with no
`part`, and a plain coverage line says so (the parts are never guessed from the geometry). A
coverage line names each pair it excuses. An excused pair is still a finding when the shortest
move that takes the two apart is longer than the shorter of the two pieces' contact lengths (a plug
sunk into, or driven through, the host part); contact is excused, penetration is not. A plug that only
touches two faces of the host, a step's floor and its wall, needs no move. A plug a hair too big for
its hole all round is held by the walls, so its move is the whole way out: cut the hole to clear it.
That holds as well when the layout names the two placements in `rests_on` or `against`. It is reported
beside a gap that is too small, not in its place. A part of the pair that is open leaves its depth unmeasured. A round plug that fits its socket exactly can be
a finding too: see "Facets of a round" below.

### What a layout says of a held piece

A contact only pushes, along the normal of the face it acts on; it never holds like glue (Baraff's
course notes, which `bearing` cites). So `rests_on` says "this lies under me and carries me", and
the check holds the layout to it. A name is one contact, on one side.

- **carried**: a face of the host that looks up more than sideways (within 45 degrees of level) lies
  under the piece, or the pushes of several steeper faces add up to one that near to up: the two
  walls of a groove, or a hook's slope and the wall behind it. How small the faces are and how far
  apart they lie does not count, so four small feet carry a table. A shelf that `rests_on` a wall,
  or a lamp that `rests_on` the ceiling it hangs from, fails: nothing lies under it. When it is fixed
  there, put it `on` a mount of the wall's or the ceiling's piece.
- **other side**: the host touches the piece from the side or from below as well, or on a seat
  steeper than 45 degrees, and the layout names it once. Move the piece clear, or name the second
  contact when it is meant.

| The piece | What the layout says |
| --- | --- |
| stands on a floor, clear of the walls | `rests_on` the room |
| a sofa or a leaned ladder at a wall of the room it stands in | `rests_on` the room, `against` the room |
| a chair half on a rug, half on the floor | `rests_on` the rug, `against` the room |
| the same chair, touching the room's wall too | `rests_on` the room, `against` the rug and the room |
| a carpet laid up to the walls | `rests_on` the room, `against` the room |
| a shelf or a picture fixed to a wall | `on` a mount of the wall's piece |
| a picture hung over a nail that is a placement | `rests_on` the nail, `against` the room |
| a slat between two posts, a ledge and a shoulder on each | `rests_on` one post, `against` it once and the other twice |
| a bar in a groove steeper than 45 degrees, a cup in a cup | `rests_on` the host, `against` the host |
| a panel hung on a cleat (a sloped rail) of the wall, its back or its hook flat on that wall | `rests_on` the wall, `against` the wall |

`against` names a host twice only when something else holds the piece (`rests_on` or `on`); it must
then touch both under the piece and beside it. The 45 degree split is the kit's own, not the
source's; a face at 45 degrees exactly is under the piece.

A piece that stands a little in its host, or is pressed into it, is held as its exact twin is. One
question finds the other side for both: raised out of what lies under it, does the piece still touch a
face of the host that does not look up? A sofa sunk 5 mm in a carpet and pressed 1 mm into the wall
still does, so it has one contact of each kind. A crate over the rounded edge of a board does not, and
has one.

What lies under a sunk piece is read place by place: at each spot where the two share space, the
shortest way out tells which face pushes there. Up, through a face within 45 degrees of level, means
the host is under it, so a chair with one leg deeper than the others is read right at each leg. A steep
side of the piece that only runs past such a face is not held up by it: a table whose legs are pressed
into the edge of a low platform is not carried. A steep side that ends there is, as at the point of a
foot. This reading of a sunk contact is the kit's own, not the source's.

How deep a piece is sunk is said, not judged, but for a plug seated in a socket: a coverage line gives the depth of a resting piece when
it is over the contact length, and says of each `against` pair that its depth is not measured. Read
those lines: a chair pushed half into the floor passes. The depth is the longest way up at a place that
holds the piece. So a piece flush beside a step, a skirting or an arm of its host is not sunk by the
height of that step. A chair whose legs go through a rug is sunk by the way back up to the rug's top.

Known limits.

- A piece that has gone right through its host further than it is wide there is not carried by it. The
  width is read off the middle of the piece, so it is a little under the full one: pins 4 mm square fail
  `carried` from about 3 mm out below a rug, and so does a pole through a board.
- A piece sunk deeper than its strip of bearing is wide is read as beside that strip: a board 9 mm down
  into a ledge that it covers by 5 mm. Sideways is the shorter way out there. A step beside the piece
  that is lower than the piece is pushed into it is read as under it, for the same reason.
- A side of the piece that reaches less far down past its host than the piece is sunk is not found
  beside it: a tray with a lip 5 mm deep, set 6 mm into the arm of a sofa. Raised by 6 mm the lip is
  clear of the arm.
- The level ways out are read at the middle of the height that the two share at a place. A piece whose
  shape changes within that height can be read by its middle alone. A foot that is widest at the floor,
  as on a raked leg or a flared skirt, is misread this way when it is sunk in the floor and pressed by
  much less than that into a low upright of the same host, such as a skirting, that is lower than the
  floor slab is thick. The skirting then reads as under the foot: named once, the touch beside is not
  reported; named in both fields, the pair fails `against`. Measured on a leg that leans out 45 mm in
  450, at a skirting 90 mm high on a slab 100 mm thick: 0.9 mm down, a press of 0.2 mm or less is
  misread and one of 0.5 mm is not. At a kerb as high as the slab is thick, or on a slab 20 mm thick,
  none was. An exact touch is read right.
- A round piece sunk in a close cradle that wraps it past 45 degrees can fail `other side`, though its
  exact twin has one contact: a barrel of 198 mm radius in a cradle of 200 mm fails from 1.5 mm down
  where the cradle wraps 60 degrees to each side, from 0.5 mm down at 80, and not at 30. Name the host
  in `rests_on` and in `against`.
- Where the two cross and one part is an open mesh, the side cannot be read and the pair is
  `Unmeasured`. Closed boxes set edge to edge in one part have an inside and are read.
- The level ways out are eight, 45 degrees apart, so a side is at most 1 / cos 22.5 degrees (8%)
  further than the shortest one. A place where up and sideways are that near to equal can read either
  way.
- When the lower piece of a pair is the one that names the other in `against`, the two read as side by
  side; let the upper piece name the lower.

## standing

A placed piece has something under it, or it is held. `floaters` asks it of a part inside a piece;
this asks it of a placement inside a layout. A placement with no `on` and no `rests_on` is free,
and must have its lowest point within its own contact length of the layout's floor: the lowest
point of any free placement, at its placed transform. Only free placements set the floor, because
a held one hangs from a chain that ends at a free one, so its own height says nothing about the
floor; the finding names the free placement that sets it. A piece hung on a wall is `on` a mount
of the wall's piece, and a piece set on another has `rests_on`, so neither is judged (`clearance`
asks that the host in `rests_on` lies under the piece). `against`
names a further contact, not what holds the piece, so a placement with only `against` is free. The lowest point
is read over the solid parts that are not cables. A branching piece (its roots go into the soil)
and a rigged piece (a clip moves it) are not judged and do not set the floor; each is named in a
plain line, and a piece with no geometry, or a free one with no `view`, is `Unmeasured`. The cited
principle is that a body at rest has a force under it that carries its weight (Baraff's course
notes, which `bearing` cites). Plant: the smallest placement with `rests_on`, with that field
dropped, and the smallest free placement that is not the only one at the floor, each lifted until
it stands 2 contact lengths (`CALIBRATION_FAIL`) over the lowest of the other free placements, or
left where it is when it already stands higher. The check must flag each. A layout with neither has
no plant and says so; a resting placement with no `view` cannot be lifted, and when that leaves no
plant the line is `Unmeasured`.

## markings

A print, a paint film, an inlay or a screen image is a change of colour on a surface, not an
object: ink and paint films are microns thick. A listed row says how it is made in `finish`
(`solid` by default, or `print`, `paint`, `inlay`, `display`), and a marked row's parts are
decals. Two rules. Every part of a marked row has shape `decal`. Every part of shape `decal`
belongs to a marked row. A third rule, for solid rows that are really markings (a part so low
over its `on` host that it shows only as a colour change), is the markings-flush check, which reads the piece's `view`:
it is judged by the eye's resolution (1 arcmin) at the piece's nearest viewing distance. Plant: a decal
rebuilt as a solid box, and a decal's row made solid. The check must flag each.

## near-crease

A drawn line follows a real edge. The runtime outline draws an edge when the turn between its two
faces is over the style's one crease angle (`dials.edges.crease_deg`). Two faults follow, on
every part but those of shape `cable` or `decal` and of the roles that draw no outline (`eyes`,
`skip_outline`):

- **Rule A, an ambiguous edge.** An edge whose turn lies within its band of the crease angle can
  flip between builds. The band is how far the position rounding of the shipped file
  (`measured.export.position_bits`: a Draco step over the part's own box, or float32 spacing when
  it is null) can move the turn, from the dihedral angle's gradient. On a part bound to more than
  one bone the turn is also read at every clip sample of its rig: an edge fails when its drawn
  state differs between two samples (or the rest pose), or a sample brings it within its band. A
  band wider than `CREASE_BAND_CAP_OF_ANGLE` x the crease angle belongs to a sliver face: the part
  gets one `sliver` finding and the edge is not called a near crease. A piece with no
  `measured.export` is `Unmeasured` for this rule.
- **Rule B, a dangling dash.** The drawn edges of a part join into lines. A vertex with exactly
  one drawn edge, not on an open boundary (a leaf card's rim has one), is a line end, and it
  fails at any angle. It is read at rest and, on a part bound to more than one bone, at every
  clip sample. It is judged only as it will be seen: a line end whose stub (the drawn edges from
  the end to the next junction or the other end) is shorter than one arcminute at the piece's
  `view.nearest_m` (`EYE_RESOLUTION_ARCMIN`) is dropped and counted in a coverage line, and so is
  one whose stub lies wholly on a side the view lists as `hidden`. A piece with no `view` is
  judged at every line end, however short or hidden its stub.

A piece that declares `outlined: false` (with an `outlined_why`) is skipped with a
not-applicable line: its shipping look draws no outline on it, so no line can dash or flip.

Limit and sources: the crease angle is the style's; the band is the dihedral gradient of
Bridson, Marino and Fedkiw 2003, Section 4 (https://www.cs.ubc.ca/~rbridson/docs/cloth2003.pdf),
with each corner moved by sqrt(3) / 2 of a step; the cap is `CREASE_BAND_CAP_OF_ANGLE` (a stated
design share, set before any bar was measured). Drafting leaves tangent edges out of orthographic
views (Ford, Engineering Graphics and Design; SolidWorks help) as supporting evidence.

Items: `<pack>:<piece> <part> edge <i> near`, `... edge <i> bends across`, `... sliver` and
`... line end <v>`. A style that draws no outline prints a not-applicable line; a style with no
`crease_deg`, or with one and no `outline`, is `Unmeasured`. An edge in its band, a sliver and a line end at rest, and an edge that
crosses the angle, one that comes within its band and a line end at a clip sample, are six rules, and
each plant counts only when its own rule reports it. Plants, one per rule per piece: an edge folded to
half its band over the crease angle; a face split into a sliver along the longest edge of a part; a
plate with one raised vertex and a bent tube, each added to the piece, on which lines stop; a skinned
edge bent across the angle, and one bent into its band, at one clip sample; and a vertex of a skinned
part raised at one sample until some of the edges round it draw and a line stops. Where no raise does
that, a flat plate bound to two bones is raised instead. A scene with nothing that bends says so.

## inset-seat

A part printed on a surface or set into it meets that surface along one closed line. It reads
every part of role `eyes` or `decal` and its `on` host, by the part's fill shape (eyes draw no
outline).

- **Printed.** An open patch, or a closed part with no corner or face centre deeper inside its
  host than the piece's contact length (`sight.contact_length`), is printed. Every corner must
  lie within that distance of the host's surface, else `lifts off`. In a host with an inside, no
  face centre or edge middle may lie deeper than that either: a flat face spans a curve as a chord,
  and a patch too coarse for its host is buried in the middle. A middle that stands off a hollow host
  is not judged.
- **Inset.** A closed part deeper inside a closed host than that is set into it. It must cut the
  host in exactly one closed loop (`geom.cut_loops`), else `meets <host> in <n> loops`. Its rim
  is its outline seen from outside the host: the edges between a face that looks out (a positive
  dot product with the host's outward normal at the part) and one that does not. Each rim loop is
  judged on its own, and `weaves across` when it has corners inside the host by more than the
  contact length and others outside by more than that. The contact length is the seen floor:
  `EYE_RESOLUTION_ARCMIN` (one arcminute) at the piece's `view.nearest_m`, in project units
  through `units_per_metre`. A box or disc set deep with its top proud is quiet. No crease angle
  is read.

Limit and sources: the contact length is the piece's seen floor, shared with every contact
check (`sight.contact_length`). A print is microns thick
(pad-print ink dries to about 4 microns, Inkcups ICN-B150 manual,
https://tagless.inkcups.com/wp-content/uploads/2017/08/ICN-B150-Manual-Compressed.pdf). One
arcminute is the resolution of normal sight (EyeWiki, Visual Acuity Testing in Adults,
https://eyewiki.aao.org/Visual_Acuity_Testing_in_Adults, secondary).

Items: `<pack>:<piece> <part> lifts off <host>`, `... meets <host> in <n> loops`, `... weaves
across <host>`. A part with no `on` host, a closed part on an open host, any part of a piece with
no `view` (no contact length), one whose host faces cancel and one with no rim edge are
`Unmeasured`. Plants, one per rule per piece, each counted only when its own rule reports it: half
a printed part's rim pushed into its host (or lifted off a thin one); an inset part sunk wholly
inside its host; half an inset part's rim moved out of the host and half into it. A piece with parts
of one kind only shows the other rules on them: a printed part is made a closed body and sunk or
woven, with a box in a block behind it for a host too thin to hold it, and an inset part is set beside
its host.

## bearing

A part is held the way an ordinary assembly holds it, in the piece's frame (y up). Five rules. A
part with an `on` host that is not a fastener rests on, or hangs from, the host's contact patch:
where the part touches the host, each part face cut to the host face it looks at, at that face's
edges (to float noise) and where the gap opens past the contact length. So a host face counts at the
area the part touches, never at its whole area, and a dome on a flat face touches a small patch. The
patch is read as a whole, its host normals weighted by those areas: if it faces up, the part must
keep its centre of mass over the convex hull of its upward pieces, and if it faces down it must hang
under it (a patch that faces sideways, or up and down in equal measure, prints a not-applicable
line). A contact along a line or at a point, its area as it lies on the host's faces no more than
float noise times its extent, is a support polygon with no width and is judged too: if a host face
it touches looks up it is a rest, else if one looks down a hang. A part that meets its host by an
edge alone, with no part of the contact wider than float noise on the host's faces (just past the
edge of the host's top or underside by less than the contact length, or along an upright edge), is
judged on that edge: it tips off or swings off, and the line says "by an edge alone"; or, when its
centre of mass lies inside the outline those edges span (a board short of both its supports), it
prints a not-applicable line that says it meets its host by edges alone. The rule never counts an
edge reading as a pass; the gate only prints the line, and can still read `passed`. A side contact
wider than float noise, however small and however finely its faces are cut (a round foot), may be a
joint and stays not applicable. One such contact is no joint: the strip along the top of a side that
leans out to the floor (a tapered leg, a chamfer), beside a part that ends there. Its width says
only how far past the edge the part is, so the part is judged on the edge. Where a side of the host
and a face of the part lie on each other, it may be a joint again. Rule 1 is not applicable to a
part of a row listed `held: bonded` (a glued joint), or to any part of a rigged piece.

Known limits of the first rule. A part just past an edge that is also lower than the top it
should rest on (or higher than the underside it should hang from), so that its side lies along the
support's, prints the not-applicable line for a patch that faces sideways: the two may be joined
there. A board exactly as long as the gap between its two supports, flush with both, passes.

An eased edge on the support (a chamfer or a round) wider than about the contact length can hide a
part that has slid off it: the gap to the top is then past the contact length before the part is
past the side, and the line says the patch faces neither up nor down, so the gate can read `passed`.
Measured on a bench whose contact length is 0.87 mm, with a seat set at eight places, 0.1 mm apart,
from 0.4 mm inside to 0.3 mm past a trestle's side face:

- a 45 degree chamfer of 0.2, 0.3, 0.4, 0.5 or 0.7 mm was judged at all eight places, and one of
  0.6, 0.8, 1.0 or 1.5 mm at 7, 5, 3 and 0 of them;
- a round of 0.2, 0.5 or 1.0 mm radius in 2 to 6 chords was judged at all eight, one of 1.5 mm at
  all eight but in 3 chords at 5, one of 2 mm at 5 (in 3 chords at 3), and one of 5 or 10 mm at none.

A side that leans out to the floor from a sharp top edge does not hide it: with sides 0 to 35
degrees from upright, a seat from 0.3 contact lengths inside to 0.8 past the edge was failed at
every place, on straight trestles and on turned legs. At 44 degrees, turned legs left two places
unjudged.

A chamfer or round on the resting part itself does not do this: with that seat's lower edge eased
(0.1 to 2 mm, 30 to 60 degrees or 2 to 12 chords) over square trestles, at places from 0.4 mm
inside to 0.8 mm past, the gate failed every one.

A `fastener` part must sit inside its `on` host along its own axis
for at least its shank diameter (1 x, Nord-Lock's rule of thumb for steel; NASA RP-1228 gives the
pull-out physics). A host that is an open mesh has no inside, so a part that its wall alone does not
ring for that length is `Unmeasured`.

The contact of a part and its host follows Baraff's contact model: points of the part, each with
the normal of the face it meets (the host's, or the part's own where the host meets it with an
edge or corner) and its depth along it. The part's contact direction is the mean of those normals,
each point an equal share of the part's surface, so a host face counts only where the part
touches it. Rule 3 and rule 5 read this one direction.

A part with an `on` host must have its seat face wholly over the host's surface it bears on: the
faces it meets that turn from the seat by less than the style's crease angle, and every face that
joins them across an edge turned less than that angle (a smooth curve, such as a lathed base or a
radiused board, faceted). A bevel or an edge turned more than the crease angle ends that surface.
Holes inside it are counted in. The seat is read at the level of that surface, to the contact
length, over its extent padded by the contact length; only float noise is let go. The surface is read
as it is drawn, so a cap as wide as the circle its post stands for overhangs the flats (see "Facets of
a round" below). A seat read nowhere is no pass. A style with no crease angle cannot judge a seat.
Rule 3 is not applicable to a
part of a rigged piece whose bones differ from its host's. A part with `retains` must touch each
part it retains, to float noise.

A part with an `on` host that is not a fastener, in a row held `rests`, must lie on its host's
surface: no point of it is deeper inside the host than the contact length, else `<part> sinks
into <host> <mm> mm`. The depth is the shortest move that takes every point of it out of the host
(the penetration depth), over the contact direction and crossings' 13 directions, so a fret that
hangs over a board's end reads its depth under the top and not its run along the board. Its
contact window is the contact length plus crossings' limit (half the thinner part): a part pushed
past the contact length keeps its contact there, and the two limits meet with no gap. A part sunk
past crossings' limit is reported by both checks; rule 5 never passes it. It is judged by depth
and not by the up or down test of the first rule, so a part on a patch that faces sideways is
judged too. A row held `bonded` is not judged (a bond may be set into its host), and a designed
embed is an allowlist line with a reason. The sink rule is not applicable to a part of a rigged
piece whose bones differ from its host's, nor to a pair where half the thinner part's thickness
is not over the contact length (no depth lies between a seat and crossings' limit). Parts printed
on a surface are left out.

A part with `rests_on` (two or more supports, a tabletop on its legs) is held by all of them
together. Rule 1 reads its centre of mass over the support polygon, the convex hull of its
patch's upward pieces on every support
(https://en.wikipedia.org/wiki/Support_polygon); else `<part> tips off <s1>, <s2>, ...`, naming
every support in `rests_on` order, touched or not. Rule 3 is not applicable (no single surface
holds its whole seat). Rule 5 runs once per support. A row held `bonded` skips rules 1 and 5. The
rest and sink plants run on the smallest such part.

A part clamped between its `on` host and a part that retains it is held by the clamp: a shade
fitter's hub between a socket's shoulder and the threaded ring above it, or a plate between a
collar and a nut. It is clamped when the host and the retainer touch it from opposite sides; the
retainer's own chain of `on` hosts reaches the host without passing through the part, every link
of it held to the part it is on by more than gravity (a row held `bonded`, or a fastener that
engages its host) and touching it; and the two contact patches overlap, seen along the clamp's
axis. A contact along a line has no area, so it never clamps. The clamp is then judged in place
of the first and the third rules, and the line names the host, the retainer and the overlap. If
any of the three fails, nothing clamps it and every rule judges it: a retainer lifted off, one on
the host's own side, one held only by the part, one pressing where the host does not bear, or a
loose link, or one apart from its host, in the retainer's chain.

The source is Nguyen (1986 and 1988), as restated by Jabalameli and others (2018): a planar grasp
by two point contacts with friction is force closure if and only if the segment between them
points out of one friction cone and into the other. The kit's clamp is two patches in 3D, not a
planar grasp. The kit assumes enough preload and friction and measures neither: the 45 degree
limit on the patches' normals stands in for the friction cones. A turning moment on a clamped
part (its weight far out on an arm) is carried by that preload, and no rule checks it.

Plant: slide a resting or hanging part past its host's whole extent, then lower it until it
touches again (raise it, for a hang), as a crowned part slid over a crowned host falls back onto
it; pull a fastener out to half the engagement it needs, slide a mounted part until its seat face
overhangs, lift a retainer off what it retains by twice the contact length, and push a resting
part into its host along its contact direction to twice the contact length deep (less, when the
part or its host is too thin to take it and keep the contact; a seat with a small gap goes that
gap further). Give a hanging part a weight of twice its
volume over its host, so that its centre of mass is over its patch. The check must flag each. A clamped part has no rest or seat plant: the retainer's
plant stands for it, and a lift counts only when it undoes the clamp, so the plain rules judge the
part on the planted copy. A part
that tips, one that swings and one that hangs above its patch are three rules to the gate. A rule
that judges no part of the scene prints a `not applicable` line with the reason.

## detail

A curve has the facets the eye can see at the distance the piece is seen from, and no more. An
edge under the style's crease angle shades smooth, so it stands for a curve; the two flat faces
that meet there differ from that curve by a gap, the sagitta `(w / 2) tan(turn / 4)`, with `w`
the narrower face's height over the edge. Each piece declares `view.nearest_m`, the nearest
distance in real metres its viewer's eye comes from, and why. Every smooth edge of every part but
those of shape `decal` and of the roles that draw no outline is judged at rest in real metres
(`units_per_metre`); no camera is assumed, and an edge whose two faces both look toward a side
the `view` lists as `hidden` is left out.

- **Rule 1, blocky.** The worst edge's sagitta is over `nearest_m x tan(EYE_RESOLUTION_ARCMIN)`.
- **Rule 2, finer than the eye.** Take an edge out and its two faces become one chord; the old
  corner then stands off it by the edge's merged gap. For a ring of equal faces that is
  `4 cos^2(turn / 4)` times the sagitta (a ring with half its segments); for unequal faces, such
  as a string kinked over a nut, it is `a b sin(turn) / sqrt(a^2 + b^2 + 2 a b cos(turn))` with
  `a` and `b` the faces' heights over the edge, which is more. A part fails when its largest
  merged gap still passes rule 1 and its largest smooth turn doubled stays under the crease angle
  (past it, halving would add a drawn line). It is measured by gap, never by triangle size, so
  the small triangles at a sphere's pole are not waste.

An edge is smooth when its turn is under the crease angle and over the rounding a float32 mesh
carries (the rounding band at the float32 step), so a flat quad's diagonal is not smooth and a
finely cut curve is, whatever the piece's size.

Limit and source: `EYE_RESOLUTION_ARCMIN` (1.0), the minimum angle of resolution of normal sight
(EyeWiki, https://eyewiki.aao.org/Visual_Acuity_Testing_in_Adults, secondary; a design call of
this kit); about 0.29 mm a metre. No triangle count is compared with a limit. A part with no smooth
edge (a box) is not applicable; a piece with no `view` or a style with no `crease_deg` is
`Unmeasured`. Items: `<pack>:<piece> <part> blocky at <D> m` and
`... finer than the eye at <D> m`. Plants, one per rule for each part with a smooth edge, each counted
only when its own rule reports it: the part scaled about its centroid until its worst sagitta is twice
the limit, and the piece declared from so far away that the part's largest merged gap is half of it.
Where halving any part's segments would turn an edge past the crease angle, no part can break rule 2
and one line says so.

## markings-flush

Rule 3 of the markings check, judged by eye. A solid part whose largest outward
stand-off from its `on` host is under what the eye resolves at the piece's nearest viewing
distance (`view.nearest_m`, real metres through `units_per_metre`) shows only as a change of
colour, so it is a marking built as an object. The limit is `nearest_m x
tan(EYE_RESOLUTION_ARCMIN)`: about 0.29 mm at 1 m, 2.9 mm at 10 m. A 1.5 mm float on an
instrument held at 1 m is over it and stays a part; hardware 0.5 to 1.5 mm proud is quiet there.

The stand-off is the largest outward distance of the part's vertices from the host's surface. A
closed host tells inside from outside by ray parity; an open host has no inside, so the distance
is unsigned. A part buried deeper than the limit inside a closed host is hidden, not a marking,
and is left to the crossing checks. A part of a row whose `finish` is not `solid`, a decal, a part
with no `on` host and a part whose outermost faces all look toward a side the `view` lists as
`hidden` are left out. A piece with a hosted part and no `view` is `Unmeasured`.

Limit and sources: `EYE_RESOLUTION_ARCMIN` (a design call of this kit; EyeWiki, secondary) and ink and
paint films under 0.1 mm. Item: `<pack>:<piece> <part> flush with <host>: a
marking?`. A real flush part is answered by its row's `finish` or an allow line with a reason.
Plant: one solid part pushed straight toward its host, as a rigid body, until its outermost vertex
stands half the limit off; a part no rigid push brings flush is pressed onto the host instead.

## coplanar

Two faces that face the same way, overlap and lie closer than one depth step draw in the same
stored depth, and a perspective depth buffer picks between them by noise: they flicker. The step
at a distance `z` is `z^2 (f - n) / (f n 2^bits)`, from the style's reference camera (`near_m`,
`far_m`, `depth_bits` in `page_camera`, with `units.depth_step`). It is coarsest at the farthest
view, so the gap is one step at the piece's `view.farthest_m`, in the pack's units. No number is
chosen.

Two items. `<pack>:<piece> <a> x <b> flicker`: a face of part `a` and a face of part `b` whose
normals agree to `COPLANAR_NORMAL_COS` (0.9999, so a steep crossing is not a shared
plane), overlap, and stay within the gap of one plane over the whole overlap. `<layout> <a>
x <b> flicker`: the same between a part of one placement and a part of another, at their placed
transforms; the pair takes the larger of the two pieces' `farthest_m`. A joined pair (`on`,
`rests_on`) is judged too. The overlap, summed over the pair, must cover more than one resolvable
spot (the contact length squared); a smaller patch is not a flicker anyone sees.
A face pair whose whole overlap one closed solid part other than the two hides on both faces (inside
it, or flush on its surface with the face turned into it) is left out: a face behind a nearer surface is not
drawn. A patch partly in the open stays a finding.

A decal is lifted off its host by the piece's contact length (`sight.decal_lift`), the largest
lift no viewer can see, and the build raises when that is under the gap: the piece's view range is
then too wide for a lifted decal. A piece with no `farthest_m`, or a style with no depth camera,
reads `Unmeasured`. A piece of another recipe kind is not judged.

Limit and sources: Khronos, "Depth Buffer Precision" (OpenGL Wiki; see
`core/checks/coplanar.py`). Plants: a face of one part is copied, in the plane it lies in,
into another part of the piece (its dummy: two equal boxes in one place); one placement of a layout is copied in place under a new id.

## Surface samples

`crossings`, `take-apart` and `bearing` read a part's surface at sample points a quarter of its
thickness apart, and never make more than 10 million points for one surface. `bearing` refuses a seat
that would need more: an `Unmeasured` line names the part and where it reads thin (a thin spot, or the
thin wall of a hollow), and the run is `partial`.

`crossings` and `take-apart` sample a part whose whole surface would pass the cap (a hung cloth) for
each pair alone, only on its triangles whose box meets the other part's box (`take-apart`: at each
share of the sweep, on the part moved there), and cap that pair. A pair over the cap is its own
`Unmeasured` line that names the pair and the part, and only that pair: `take-apart` still judges the
group's other pairs, and a way along which a pair was not measured is never read as clear, so with no
cut found on it the group gets no finding. Plants: where no copy and host (`crossings`), or no
group's parts against every slab of its cage (`take-apart`), can be shown to stay under the cap in
every move of the plant, the piece has no plant. An `Unmeasured` line says so, and the gate does not
stop on a blind check.

## Facets of a round

A round post is built from flat facets, so a sleeve that fits it exactly crosses it by slivers, and a
cap as wide as its circle hangs past the edges of its top. The mesh does not say whether twelve sides
are a coarse round or a prism that is meant to have them, so the checks do not guess:

- `crossings` and `take-apart` look for a part sunk past half its thickness. They let two surfaces
  go that cross by no more than their facets lie off the curve they stand for.
- `bearing` and `clearance` judge by the contact length and read the facets as they are drawn. An
  exactly fitting cap, ring or sleeve on a faceted round post can therefore be a finding of theirs:
  a cap `overhangs` by the gap between the circle and a flat, and a ring or a sleeve `sinks into` its
  post, or a plug into its socket, by far more than the slivers that cross.

Say it in the record. A part of shape `lathe` stands for its profile turned about its axis. When both
parts of such a pair are lathes, `bearing` and `clearance` work out the true rounds and drop a finding
that is zero there: the two rounds share no space, or the seat lies wholly on the round it bears on.
Nothing else is let go. The meshes must bear the record out: every corner on a full ring of equal
steps about one axis that both parts share, each step turned less than the style's crease angle, and
the surface closed, its profile one outline that nowhere meets itself (two solids that overlap and
meet on the axis are not one round). A lathe that was cut, bent, moved off the axis or scaled
unevenly, a fit a tenth of a millimetre too tight, and a disc over the hollow end of a tube all keep
their findings.

If a finding stays and the contact is meant, give it an allow line that says why it is right. (The
same facets on both parts, lined up, do not always end it: the last digit of a corner can still
cross.)

## Baked pieces

A piece that will be baked has no smooth bevel narrower than one shipped texel. A shipped texel
is `view.nearest_m / texels_per_m` metres wide, with the stage's `texels_per_m` or the
placement's own `placement_texels_per_m`. Leave such an edge hard, or make its bevel at least a
texel wide.

A bevel from one to a few texels wide can still leave `seam-jump` unable to judge a cut inside it,
and the run is then `partial`: make it wider, or leave the edge hard. Along a straight right-angle
bevel three texels are enough where the mesh edges along the bevel are about three texels or longer:
measured with the cut at its middle and each side's island landing on the grid on its own, some
landings are not judged up to 2.5 texels, and none of those tried from 3. A bevel cut finer along
its length needs more. On one three texels wide, at 16 by 16 landings, these cut edges were not
judged with the island turned by 15, 30 and 45 degrees: 41, 39 and 88 of 3072 with edges one texel
long, 3, 8 and 41 of 2048 at 1.5 texels, 0, 1 and 0 of 1536 at 2, and none from 3. At four texels
wide, none of 972 with edges one texel long. Where three bevels meet at a corner the surface turns
two ways and needs more: a baked box with every edge bevelled left 7 of its 60 seam edges unjudged
at 2.5 texels and 4 at 3, all in the corner patches, and none at 4.

The light map cannot hold a bevel narrower than a texel: the light turns across it faster than
the picture samples it, so `lightmap-density` counts that light as lost. The check's factor is never
lowered to excuse it.

Measured on the swatch bar's board at `texels_per_m` 128, where a shipped texel is 3.9 mm
(seen from 0.5 m). Each reading is the board's loss over its noise; over 1 is a finding. Two
pairs of bakes, each pair with the 1 mm smooth bevel against no bevel and the other steps the
same: with the bake's contact cut, 1.918 against 0.691; with the strip layout (and the cut made
in the model), 1.993 against 0.842. The bar as it ships has no bevel and has both the contact cut
and the strip layout, so it is not one of those runs: its `bake.json` gives the board error
2.0291e-4 and noise 1.9000e-4, a loss over noise of 0.625 (`sqrt(error^2 - 3/4 noise^2)` over the
noise). A bevel wider than a texel was not measured. The four bevel readings (1.918, 0.691, 1.993
and 0.842) are a record of runs not kept in this repository: from the repository a reader can
check the 0.625, in the bar's `bake.json`.
