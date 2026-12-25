"""The bake's contact cut: a polygon partly hidden by a piece that stands on it is cut along the
outline of that piece, so the hidden part is its own polygons.

The bake marks a polygon seen when any camera ray hits it, so a floor's one big top quad is seen
even where a lamp stands on it. The black patch under the lamp and its hard edge then land inside
the light map, where the check `lightmap-density` finds a loss the picture cannot hold. The cut
splits that quad into the lamp's footprint and the rest. The bake already gives an unseen polygon
no room in the light map, so the footprint takes none.

`cut_and_see` runs the steps below in place of the bake's `see` (which `main` passes in; this
module imports nothing from `bake_render`, which runs `main` when imported):

    segments   for each still polygon P, the faces of other still parts that lie on P's plane
               (within the weld tolerance) and face it. The outline of their union, as segments
               inside P, is where P would be cut. A pair of parts is tried only when their boxes
               touch, and a polygon only when its box touches the other part's, so a part with
               many polygons costs little when nothing touches it.
    cut        every proposed polygon is cut along its segments (a constrained Delaunay
               triangulation of P's outline and the segments), and `see` runs on the result.
    keep       a cut stays only when it parts a piece no ray reaches, lying against the other
               part, from a piece a ray reaches. Every other cut is undone: a polygon seen whole
               is not cut. The kept cuts are made again on the original meshes.
    finish     `see` runs once more; each polygon the cut made, or that gained a vertex on a
               shared edge, is triangulated by a constrained Delaunay triangulation of its own
               corners, each triangle keeping its polygon's flag. A triangle of three corners of
               one straight edge (the cut split the edge, and float32 rounded the new corners a
               hair off it) has no area beyond the noise of its own coordinates
               (`strips.flat_triangles`); the unwrap would lay it as a speck and the strip layout
               scale it by the strip width over a width near zero. Each is mended
               (`strips.mend_flat`): turned into its neighbour across its longest edge, so the two
               become two of real area that cover the same region exactly, or dropped when that
               edge is on the polygon's outline (it then covers nothing). The cut's own
               triangulation is mended the same way before its pieces are found, so such a
               triangle never joins the piece on one side of what stands on P to the piece on the
               other. The bake prints `CUT <object>: <step> made <n> triangles of no area: <n>
               turned, <n> dropped, <n> left` when the cut or the finish made any.

The cut changes only the meshes the bake imported, in the Blender session. Care for the mesh, each
against a fault seen on a baked piece: corner normals are written from P (interpolated normals blacken a
panel); each new point is placed on P's own plane, read from P's corners before any cut, in a
frame that a short or tilted edge cannot tilt (`plane_frame`: a hidden strip lifted off P is not
held, and its cut is undone); a point within the tolerance of a corner is that corner; a piece
thinner than the tolerance, by its mean width, joins a neighbour (a piece small beside P but as
wide as it is long stays a piece: under a tape it is hidden); no fill is used that can make a
zero-area triangle, and a triangle either triangulation makes of three corners on one line is
mended (`mend_flat`); a polygon the finish's triangles do not cover stays whole; the edge a
neighbour shares is split on both sides, so no gap opens; a polygon whose area the cut changed by
more than the tolerance and float32 storage can move it is named. The pack's UV set 0 is
interpolated onto the new corners.

The tolerance is the bake's weld rule, `seam_jump.WELD` times an extent. In `cut_faces` the extent
is the largest extent of the mesh being cut; where two parts are compared (`contact_segments`, and
the keep test in `cut_and_see`) it is the larger of the two parts' extents. Both add what float32
storage can move what they compare: the keep test (`Surfaces.held`, which the bake's ring also
uses) two points, the proposal a point and a plane read from rounded corners (`plane_slack`). So
a part far from the origin is cut and held as one near it.
"""

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt

from model_kit.blender import runner
from model_kit.core.checks.seam_jump import F32_EPS, WELD
from model_kit.core.geom import SurfaceIndex
from model_kit.core.strips import mean_width, mend_flat, noise_height

CDT_CONSTRAINTS = 2  # delaunay_2d_cdt's output type: the faces of the input, constraints kept


def area2(poly) -> float:
    """The area of a 2D polygon (a list of `Vector`), signed."""
    return 0.5 * sum(poly[i].x * poly[i - 1].y - poly[i - 1].x * poly[i].y
                     for i in range(len(poly)))


def source_plane(corners) -> tuple[np.ndarray, np.ndarray] | None:
    """A polygon's plane from its corners, in float64: (the mean of its corners, its unit normal by
    Newell's sum, facing as its winding), or None for a polygon of no area."""
    c = np.asarray(corners, dtype=np.float64)
    centre = c.mean(axis=0)
    q = c - centre
    n = np.cross(q, np.roll(q, -1, axis=0)).sum(axis=0)
    length = float(np.linalg.norm(n))
    return (centre, n / length) if length > 0.0 else None


def plane_frame(n: np.ndarray, corners) -> tuple[np.ndarray, np.ndarray] | None:
    """Two unit axes (u, v) of the plane normal to the unit `n`, in float64: u along the longest
    edge of `corners` with its part along `n` taken out, v = n x u. None when that edge runs
    along `n`.

    Taken out, a tilt of the edge (its corners rounded off the plane, a short edge most) cannot
    lift `o + u x + v y` off the plane through `o`; the longest edge keeps u far from `n`, so the
    taking out loses no digits."""
    c = np.asarray(corners, dtype=np.float64)
    e = np.roll(c, -1, axis=0) - c
    e = e[int(np.argmax(np.einsum("ij,ij->i", e, e)))]
    u = e - (e @ n) * n
    length = float(np.linalg.norm(u))
    if length == 0.0:
        return None
    u /= length
    return u, np.cross(n, u)


def part_geometry(ob) -> dict:
    """A mesh object's polygons in world space, as numpy arrays: corners `w`, each polygon's first
    loop `ls` and loop count `lt`, loop vertices `lv`, unit normals `n`, boxes `lo` and `hi`, and
    the part's largest extent `ext`."""
    me = ob.data
    m = np.array(ob.matrix_world)
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    w = co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
    ls = np.empty(len(me.polygons), dtype=np.int64)
    lt = np.empty(len(me.polygons), dtype=np.int64)
    me.polygons.foreach_get("loop_start", ls)
    me.polygons.foreach_get("loop_total", lt)
    lv = np.empty(len(me.loops), dtype=np.int64)
    me.loops.foreach_get("vertex_index", lv)
    pn = np.empty(len(me.polygons) * 3)
    me.polygons.foreach_get("normal", pn)
    pn = pn.reshape(-1, 3) @ np.linalg.inv(m[:3, :3])  # normals move by the inverse transpose
    pn /= np.maximum(np.linalg.norm(pn, axis=1, keepdims=True), 1e-30)
    if len(ls):
        lo = np.minimum.reduceat(w[lv], ls, axis=0)
        hi = np.maximum.reduceat(w[lv], ls, axis=0)
    else:
        lo = hi = np.zeros((0, 3))
    ext = float(np.ptp(w, axis=0).max()) if len(w) else 0.0
    return {"w": w, "ls": ls, "lt": lt, "lv": lv, "n": pn, "lo": lo, "hi": hi, "ext": ext,
            "box": (w.min(axis=0), w.max(axis=0)) if len(w) else (np.zeros(3), np.zeros(3)),
            "local": co.reshape(-1, 3), "m": m}


def triangle_corners(ob) -> np.ndarray:
    """(n, 3) the vertex indices of the triangles of a mesh object's polygons."""
    ob.data.calc_loop_triangles()
    v = np.empty(len(ob.data.loop_triangles) * 3, dtype=np.int64)
    ob.data.loop_triangles.foreach_get("vertices", v)
    return v.reshape(-1, 3)


def f32_reach(local: np.ndarray, m: np.ndarray, stored: int) -> np.ndarray:
    """(n,) the sum of the magnitudes at which float32 holds each corner (n, 3) of a part on its
    way into the enclosure test. Each float32 rounding moves a coordinate x by at most
    `F32_EPS / 2 x |x|` (IEEE 754 round to nearest), so a point p by at most `F32_EPS / 2 x |p|`;
    times `F32_EPS / 2`, the sum bounds how far all its roundings can move the corner. A point
    between corners (a middle, a centre, a nearest point) is a mix of them with weights that sum
    to 1, so it moves by at most what the corner of the most reach does.

    The roundings: `stored` times in its mesh, at its local place (`stored` is 1 for a corner as
    the pack holds it, 2 for a sample the cut placed on a plane read from such corners); the
    placement's location (`m`'s translation, `|t|`); and the placement's rotation, whose float32
    entries (each row a unit vector, each entry within `F32_EPS / 2` of its value) move a point
    by at most `sqrt(3) x F32_EPS / 2 x |p_local|`. World places are worked in float64, so none
    is added there."""
    return ((stored + np.sqrt(3.0)) * np.linalg.norm(local, axis=1)
            + float(np.linalg.norm(m[:3, 3])))


class Surfaces:
    """The still parts' surfaces for the enclosure test (`held`), read once: each part's
    `part_geometry`, its triangles' corners, and the index of those triangles in world space
    (`geom.SurfaceIndex`), built the first time a test needs it.

    The index works in float64. Blender's own nearest-point search does not: its float32 working
    puts the nearest point on a long thin triangle up to about 1e-5 m from a point that lies on
    the triangle (measured 1.02e-5 m on one 2.9 m by 0.11 m), past the tolerance, so a floor
    under a wall's foot read as clear of the wall."""

    def __init__(self, objs: list):
        self.geo = {ob.name: part_geometry(ob) for ob in objs}
        self.corners = {ob.name: triangle_corners(ob) for ob in objs}
        self.indexes: dict[str, SurfaceIndex] = {}
        self.reach = {name: f32_reach(g["local"], g["m"], 1) for name, g in self.geo.items()}

    def index(self, name: str) -> SurfaceIndex:
        if name not in self.indexes:
            self.indexes[name] = SurfaceIndex(self.geo[name]["w"][self.corners[name]])
        return self.indexes[name]

    def held(self, name: str, g: dict, which) -> np.ndarray:
        """For each polygon `which` of part `name` (its mesh now: `g`, its `part_geometry`),
        whether it lies against the other still parts: every corner, edge middle and centre of it
        lies within the weld tolerance of one of them (not always the same one), plus what
        float32 can move the two points. It samples: a polygon touched at just those points and
        clear between them reads as held.

        The tolerance is `seam_jump.WELD` times the larger of the two parts' extents. A sample
        and its nearest point on the other part are each allowed `F32_EPS / 2` times the most
        `f32_reach` of the corners they lie between (the sample's as the cut may have placed
        them, stored twice; the other's as the pack holds them), so a part far from the origin,
        whose float32 step outgrows the tolerance, still lies against what it lies on. The
        distance itself is worked in float64, so its own rounding is far under both."""
        half = F32_EPS / 2.0
        which = np.asarray(which, dtype=np.int64)
        if not len(which):
            return np.zeros(0, dtype=bool)
        corner_reach = f32_reach(g["local"], g["m"], 2)
        samples, owner, reach = [], [], np.zeros(len(which))
        for k, p in enumerate(which):
            s, t = int(g["ls"][p]), int(g["lt"][p])
            ids = g["lv"][s:s + t]
            w = g["w"][ids]
            samples += [w, (w + np.roll(w, 1, axis=0)) / 2, w.mean(axis=0)[None]]
            owner.append(np.full(2 * t + 1, k))
            reach[k] = corner_reach[ids].max()
        world, owner = np.concatenate(samples), np.concatenate(owner)
        found = np.zeros(len(world), dtype=bool)
        for other, h in self.geo.items():
            if other == name or not len(self.corners[other]):
                continue
            tol = WELD * max(g["ext"], h["ext"])
            lo, hi = h["box"]
            pad = (tol + half * (reach + self.reach[other].max()))[:, None]  # the most it can be
            near = ((g["lo"][which] <= hi + pad) & (g["hi"][which] >= lo - pad)).all(axis=1)
            ask = np.nonzero(near[owner] & ~found)[0]
            if not len(ask):
                continue
            got = self.index(other).closest(world[ask])
            theirs = self.reach[other][self.corners[other][got.face]].max(axis=1)
            found[ask] = got.dist <= tol + half * (reach[owner[ask]] + theirs)
        out = np.ones(len(which), dtype=bool)
        np.logical_and.at(out, owner, found)
        return out


def polygon_areas(g: dict) -> np.ndarray:
    """World area of each polygon of `part_geometry` `g`."""
    if not len(g["ls"]):
        return np.zeros(0)
    nxt = np.arange(len(g["lv"])) + 1
    nxt[g["ls"] + g["lt"] - 1] = g["ls"]  # the last loop of a polygon runs back to its first
    cross = np.cross(g["w"][g["lv"]], g["w"][g["lv"][nxt]])
    return 0.5 * np.linalg.norm(np.add.reduceat(cross, g["ls"], axis=0), axis=1)


def merge_collinear(segs: list, tol: float) -> list:
    """Join segments that lie on one line (within `tol`) and touch or overlap into one, so a long
    straight outline made of many cells is one segment."""
    segs = [(np.array(p, float), np.array(q, float)) for p, q in segs
            if np.linalg.norm(np.array(q) - np.array(p)) > tol]
    i = 0
    while i < len(segs):
        merged = True
        while merged:
            merged = False
            p, q = segs[i]
            d = q - p
            length = np.linalg.norm(d)
            d = d / length
            for j in range(i + 1, len(segs)):
                r, s = segs[j]

                def off(x, p=p, d=d):
                    return np.linalg.norm((x - p) - ((x - p) @ d) * d)

                if off(r) > tol or off(s) > tol:
                    continue
                tr, ts = sorted(((r - p) @ d, (s - p) @ d))
                if tr > length + tol or ts < -tol:
                    continue  # on the line but apart
                lo, hi = min(0.0, tr), max(length, ts)
                segs[i] = (p + lo * d, p + hi * d)
                del segs[j]
                merged = True
                break
        i += 1
    return segs


def corner_slack(g: dict) -> np.ndarray:
    """(n,) how far float32 can have moved each corner of a part (`part_geometry` `g`) from its
    true place: `F32_EPS / 2` times its `f32_reach`, a corner as the pack holds it."""
    return F32_EPS / 2.0 * f32_reach(g["local"], g["m"], 1)


def plane_slack(corners: np.ndarray) -> tuple[np.ndarray, np.ndarray, float] | None:
    """A polygon's plane from its stored corners (`source_plane`) and how fast its height above
    the true plane can grow with distance from its middle: (middle, unit normal, rate), or None
    for a polygon of no area.

    If float32 moved each corner by at most `slack`, the height of the stored plane above the
    true plane at a point `r` from the middle is at most `slack x (1 + rate x r)`. A move within
    the true plane leaves Newell's normal on it, so only each corner's height h_i (|h_i| <= slack)
    above the true plane counts. The middle, the mean of the corners, rises by at most `slack`. Newell's sum, `N = sum q_i x q_i+1` (|N| twice the
    area A), gains `z x sum h_i (q_i+1 - q_i-1)` (the h_i h_i+1 terms are z x z = 0), at most
    `slack x 2 x perimeter P`: the normal tilts by at most `slack x P / A = 2 slack / w`, `w` the
    polygon's mean width (`strips.mean_width`, 2A / P). So `rate = 2 / w`: a thin polygon's plane
    is held loosely by its corners, a wide one's firmly. The bound leaves out terms in slack^2
    (a tilt times an in-plane move), smaller than it by slack over an edge."""
    c = np.asarray(corners, dtype=np.float64)
    plane = source_plane(c)
    if plane is None:
        return None
    q = c - plane[0]
    area = float(np.linalg.norm(np.cross(q, np.roll(q, -1, axis=0)).sum(axis=0))) / 2.0
    perimeter = float(np.linalg.norm(np.roll(c, -1, axis=0) - c, axis=1).sum())
    return plane[0], plane[1], 2.0 / mean_width(area, perimeter)


def contact_segments(objs: list) -> dict[str, dict[int, list]]:
    """For each object, {polygon index: [(a, b) world segments]}: the outline of the region where
    another still part's faces lie on that polygon (coplanar within the weld tolerance, facing it).
    Only outline edges count: an edge two contact faces of the other part share is inside the
    region.

    Coplanar allows float32 too. A face's corner y lies on polygon P when its height above P's
    plane, read in float64 from P's stored corners, is at most the tolerance plus how far float32
    can have moved y (`corner_slack`) plus how far the plane can lie off the true one at y
    (`plane_slack`, from P's own corners and mean width). A face that lies within that bound but
    not on P (hovering by less than float32 can resolve there, or near a thin P whose plane its
    corners hold loosely) is proposed, and its cut undone by the keep test (`Surfaces.held`),
    which measures points, not a plane carried out past P's corners."""
    geo = {ob.name: part_geometry(ob) for ob in objs}
    slack = {name: corner_slack(g) for name, g in geo.items()}
    most = {name: float(s.max(initial=0.0)) for name, s in slack.items()}
    out: dict[str, dict[int, list]] = {ob.name: {} for ob in objs}
    for a_ob in objs:
        a = geo[a_ob.name]
        for b_ob in objs:
            if b_ob is a_ob:
                continue
            b = geo[b_ob.name]
            tol = WELD * max(a["ext"], b["ext"])
            # a face lying on P overlaps it, so their stored boxes meet within the tolerance plus
            # what float32 moved a corner of each
            pad = tol + most[a_ob.name] + most[b_ob.name]
            (a_lo, a_hi), (b_lo, b_hi) = a["box"], b["box"]
            if (a_lo > b_hi + pad).any() or (a_hi < b_lo - pad).any():
                continue  # the parts' boxes do not touch
            # only the polygons of each part whose box touches the other part's box
            mine = np.nonzero(((a["lo"] <= b_hi + pad) & (a["hi"] >= b_lo - pad)).all(1))[0]
            theirs = np.nonzero(((b["lo"] <= a_hi + pad) & (b["hi"] >= a_lo - pad)).all(1))[0]
            for pi in mine:
                near = ((a["lo"][pi] <= b["hi"][theirs] + pad)
                        & (a["hi"][pi] >= b["lo"][theirs] - pad)).all(1)
                fs = theirs[near]
                n = a["n"][pi]
                fs = fs[b["n"][fs] @ n < 0]  # faces that face this polygon
                if not len(fs):
                    continue
                corners = a["lv"][a["ls"][pi]:a["ls"][pi] + a["lt"][pi]]
                plane = plane_slack(a["w"][corners])
                if plane is None:
                    continue
                middle, normal, rate = plane
                p_slack = float(slack[a_ob.name][corners].max())
                keep = []
                for f in fs:
                    vs = b["lv"][b["ls"][f]:b["ls"][f] + b["lt"][f]]
                    d = b["w"][vs] - middle
                    bound = (tol + slack[b_ob.name][vs]
                             + p_slack * (1.0 + rate * np.linalg.norm(d, axis=1)))
                    if (np.abs(d @ normal) <= bound).all():
                        keep.append(vs)
                if not keep:
                    continue
                # the outline of the union of these faces (an edge is named by its rounded ends)
                count: dict = {}

                def key(x, tol=tol):
                    return tuple(np.round(x / tol).astype(np.int64))

                for vs in keep:
                    for i in range(len(vs)):
                        p, q = b["w"][vs[i]], b["w"][vs[(i + 1) % len(vs)]]
                        k = tuple(sorted((key(p), key(q))))
                        if k in count:
                            count[k][1] += 1
                        else:
                            count[k] = [(p, q), 1]
                segs = [pq for pq, c in count.values() if c == 1]
                out[a_ob.name].setdefault(int(pi), []).extend(merge_collinear(segs, tol))
    return out


def area_along(face, normal: np.ndarray) -> float:
    """The area `face` covers seen along the unit `normal` (negative when wound the other way), by
    Newell's sum in float64 from the corners as stored."""
    q = np.array([tuple(v.co) for v in face.verts], dtype=np.float64)
    q -= q[0]  # about a corner: a part far from its origin loses no digits
    return 0.5 * float(np.cross(q, np.roll(q, -1, axis=0)).sum(axis=0) @ normal)


def cut_faces(ob, segs_by_face: dict, only: set | None) -> tuple[int, int, list[int]]:
    """Cut each listed polygon of `ob` along its segments (world), in place; with `only`, just
    those polygon indices. Returns (polygons cut, polygons made, [flat triangles turned, dropped,
    left] by `mend_flat`). Three face attributes are left
    on the mesh for the caller to read and remove: `cut_orig` (each polygon's original index),
    `cut_region` (the piece a new polygon belongs to, else -1) and `cut_touch` (1 for a polygon the
    cut made or that gained a vertex on a shared edge)."""
    me = ob.data
    inv = np.array(ob.matrix_world.inverted())
    corner = np.array([tuple(c.vector) for c in me.corner_normals])
    bm = bmesh.new()
    bm.from_mesh(me)
    orig = bm.faces.layers.int.get("cut_orig") or bm.faces.layers.int.new("cut_orig")
    region = bm.faces.layers.int.get("cut_region") or bm.faces.layers.int.new("cut_region")
    touch = bm.faces.layers.int.get("cut_touch") or bm.faces.layers.int.new("cut_touch")
    nl = bm.loops.layers.float_vector.new("cut_n")
    bm.faces.ensure_lookup_table()
    k = 0
    for f in bm.faces:
        f[orig] = f.index
        f[region] = -1
        f[touch] = 0
        for loop in f.loops:
            loop[nl] = Vector(tuple(corner[k]))
            k += 1
    new_verts: set = set()
    set_loops: set = set()  # (face, vert) corners whose normal the cut has set
    tol = WELD * max(1e-9, float(np.ptp(np.array([tuple(v.co) for v in bm.verts]), axis=0).max()))
    jobs = [(bm.faces[i], segs) for i, segs in segs_by_face.items() if only is None or i in only]
    # Each polygon's plane is read from its own corners before any cut: a neighbour's cut later
    # gives it corners rounded a hair off that plane, and a frame read from them tilts with them.
    planes = [source_plane([tuple(x.co) for x in face.verts]) for face, _ in jobs]
    cut = made = 0
    areas: list = []  # per polygon cut: (index, area before, its bound, [(piece, area)])
    mended = [0, 0, 0]  # flat triangles turned, dropped, left (`mend_flat`)
    next_region = 0
    for (face, segs), plane in zip(jobs, planes):
        loop_verts = [loop.vert for loop in face.loops]
        frame = plane and plane_frame(plane[1], [tuple(x.co) for x in loop_verts])
        if not frame:
            continue
        # The frame is P's own plane, in float64: a point placed by it lies on that plane to
        # float64, and only float32 storage moves it off (by at most 2^-24 of its distance from
        # the object's origin), whatever corners a neighbour's cut gave P before.
        o, n64 = plane
        u, v = frame
        n = Vector(tuple(n64))

        def to2(p, o=o, u=u, v=v):
            d = np.asarray(tuple(p), dtype=np.float64) - o
            return Vector((float(d @ u), float(d @ v)))

        def lift(p, o=o, u=u, v=v):
            """The point of P's plane at 2D `p`, as the mesh stores it (float32)."""
            return Vector(tuple(o + u * p.x + v * p.y))

        pts = [to2(x.co) for x in loop_verts]
        edges = []
        for p, q in segs:
            pts += [to2(inv[:3, :3] @ p + inv[:3, 3]), to2(inv[:3, :3] @ q + inv[:3, 3])]
            edges.append((len(pts) - 2, len(pts) - 1))
        nv = len(loop_verts)
        vo, eo, fo, ov, oe, of = delaunay_2d_cdt(pts, edges, [list(range(nv))],
                                                 CDT_CONSTRAINTS, tol)
        if len(fo) <= 1:  # one triangle in all: nothing parts P
            continue
        fo = [f for f, o_ in zip(fo, of) if 0 in o_]  # only what lies inside P
        # the pieces must tile P exactly: the same area, to what the 2D frame can hold
        area_p = abs(area2([pts[i] for i in range(nv)]))
        area_f = sum(abs(area2([vo[i] for i in f])) for f in fo)
        perim = sum((pts[(i + 1) % nv] - pts[i]).length for i in range(nv))
        if abs(area_f - area_p) > 2.0 * tol * perim:  # the CDT may move a point by `tol`
            runner.report(f"CUT skipped {ob.name} polygon {face.index}: pieces cover "
                          f"{area_f:.6g} of {area_p:.6g}")
            continue
        if len(fo) <= 1:  # the pieces cover P, and one of them is all of it
            continue
        # A triangle of three points on one line, to within float32 (a straight edge of P that a
        # neighbour's cut split, its new corners rounded a hair off it), is no piece of P: it is
        # turned into its neighbour, or left out when it lies along P's outline (`mend_flat`).
        # Left in, it can join the pieces on either side of what stands on P into one region.
        # A turn across a segment hands the segment's role to the two edges that now draw its line,
        # so the regions it parts stay parted. The test reads each corner as the mesh will store
        # it: a corner of P as it is, any other point as `lift` places it.
        def corner_of(i, vo=vo, ov=ov, pts=pts, nv=nv):
            """The corner of P that output point `i` is, or None."""
            at = next((j for j in ov[i] if j < nv), None)
            if at is None:  # a point within the tolerance of a corner is that corner
                at = next((j for j in range(nv) if (vo[i] - pts[j]).length <= tol), None)
            return at

        constraint = {tuple(sorted(e)) for e, o_ in zip(eo, oe) if o_}
        if all(len(f) == 3 for f in fo):
            at3 = np.array([tuple(loop_verts[c].co if (c := corner_of(i)) is not None
                                  else lift(p)) for i, p in enumerate(vo)])
            fo, constraint, *counts = mend_flat(fo, at3, constraint)
            mended = [m + c for m, c in zip(mended, counts, strict=True)]
        # Regions: triangles joined across every edge that is not on a segment. A segment that
        # splits nothing (it ends inside P, or runs along P's outline) leaves one region.
        parent = list(range(len(fo)))

        def find(x, parent=parent):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        across: dict = {}
        for ti, f in enumerate(fo):
            for a_i, b_i in zip(f, list(f[1:]) + [f[0]]):
                key = (min(a_i, b_i), max(a_i, b_i))
                if key in constraint:
                    continue
                if key in across:
                    parent[find(ti)] = find(across[key])
                else:
                    across[key] = ti
        # A region thinner than the tolerance (a sliver, where two lines meet within `tol`) is no
        # piece of P: it joins a neighbour across any edge. Thin is read by the region's mean
        # width, twice its area over its own perimeter (`strips.mean_width`). A region whose
        # every point lies within `tol / 2` of its outline has area at most its perimeter times
        # `tol / 2`, so a region thinner than `tol` always has a mean width of at most `tol`; a
        # long strip `w` wide has a mean width near `w`, a triangle its inradius (between a third
        # and a half of its least height), an L of two arms `w` wide about `w`. Its size beside P
        # says nothing: a small region as wide as it is long is a piece.
        tri_area = [abs(area2([vo[i] for i in f])) for f in fo]

        def widths(fo=fo, tri_area=tri_area, vo=vo, find=find):
            """Each region's mean width: {root: 2 x area / its own perimeter}."""
            area: dict = {}
            sides: dict = {}  # (region, edge) -> how many of the region's triangles hold it
            for ti, f in enumerate(fo):
                r = find(ti)
                area[r] = area.get(r, 0.0) + tri_area[ti]
                for a_i, b_i in zip(f, list(f[1:]) + [f[0]]):
                    key = (r, min(a_i, b_i), max(a_i, b_i))
                    sides[key] = sides.get(key, 0) + 1
            outline: dict = {}
            for (r, a_i, b_i), uses in sides.items():
                if uses == 1:
                    outline[r] = outline.get(r, 0.0) + (vo[a_i] - vo[b_i]).length
            return {r: mean_width(a_r, outline[r]) if outline.get(r) else 0.0
                    for r, a_r in area.items()}

        for _ in range(len(fo)):
            width = widths()
            tiny = [r for r, w_r in width.items() if w_r <= tol]
            if not tiny or len(width) == 1:
                break
            joined = False
            for ti, f in enumerate(fo):
                if find(ti) != tiny[0]:
                    continue
                for a_i, b_i in zip(f, list(f[1:]) + [f[0]]):
                    for tj, g in enumerate(fo):
                        if find(tj) != tiny[0] and a_i in g and b_i in g:
                            parent[find(ti)] = find(tj)
                            joined = True
                            break
                    if joined:
                        break
                if joined:
                    break
            if not joined:
                break
        region_of = [find(ti) for ti in range(len(fo))]
        if len(set(region_of)) < 2:
            continue
        # where each output vertex goes: a corner of P, a point on one of P's edges, or a new
        # point inside
        used = sorted({i for f in fo for i in f})
        target: dict = {}
        splits: dict = {}  # loop index -> [(t, output index)]
        for i in used:
            at = corner_of(i)
            if at is not None:
                target[i] = loop_verts[at]
                continue
            p = vo[i]
            on = None
            for e_at in range(nv):
                a2, b2 = pts[e_at], pts[(e_at + 1) % nv]
                e = b2 - a2
                length2 = e.length_squared
                t = (p - a2).dot(e) / length2 if length2 > 0 else 0.0
                if 0.0 < t < 1.0 and (a2 + e * t - p).length <= tol:
                    on = (e_at, t)
                    break
            if on is None:
                target[i] = bm.verts.new(lift(p))
            else:
                splits.setdefault(on[0], []).append((on[1], i))
        # P's area before its outline is split, along its own normal: that follows from the
        # outline alone, so a polygon that is not flat, whose pieces do not lie where it did,
        # reads no change.
        index, was = face[orig], area_along(face, n64)
        loops = list(face.loops)
        corner_n = [Vector(loop[nl]) for loop in loops]

        def normal_at(p, corner_n=corner_n, nv=nv, pts=pts):
            """P's own corner normals at a point of P (a fan of its corners, barycentric)."""
            best = None
            for j in range(1, nv - 1):
                a2, b2, c2 = pts[0], pts[j], pts[j + 1]
                den = (b2 - a2).x * (c2 - a2).y - (b2 - a2).y * (c2 - a2).x
                if abs(den) < 1e-30:
                    continue
                wb = ((p - a2).x * (c2 - a2).y - (p - a2).y * (c2 - a2).x) / den
                wc = ((b2 - a2).x * (p - a2).y - (b2 - a2).y * (p - a2).x) / den
                wa = 1 - wb - wc
                score = min(wa, wb, wc)
                if best is None or score > best[0]:
                    best = (score, corner_n[0] * wa + corner_n[j] * wb + corner_n[j + 1] * wc)
            return best[1].normalized()

        for e_at, items in splits.items():  # the edge a neighbour shares is split on both sides
            a_v, b_v = loops[e_at].vert, loops[(e_at + 1) % nv].vert
            edge = loops[e_at].edge
            cur, prev = a_v, 0.0
            for t, i in sorted(items):
                _edge, vert = bmesh.utils.edge_split(edge, cur, (t - prev) / (1.0 - prev))
                p = vo[i]
                vert.co = lift(p)
                edge = next(e for e in vert.link_edges if e.other_vert(vert) is b_v)
                cur, prev = vert, t
                target[i] = vert
        new = []
        by_region: dict = {}
        for f, rg in zip(fo, region_of):
            vs = [target[i] for i in f]
            try:
                nf = bm.faces.new(vs, face)
            except ValueError:
                continue
            if nf.normal.dot(n) < 0 and len(vs) > 2:
                nf.normal_flip()
            for loop in nf.loops:
                loop.copy_from_face_interp(face)
            for loop in nf.loops:
                loop[nl] = normal_at(to2(loop.vert.co))
                set_loops.add((nf, loop.vert))
            nf[orig] = face[orig]
            by_region.setdefault(rg, []).append(nf)
        bmesh.ops.delete(bm, geom=[face], context="FACES_ONLY")
        for tris in by_region.values():
            next_region += 1
            faces = tris
            if len(tris) > 1:  # one polygon per region where bmesh can hold it (not an annulus)
                try:
                    res = bmesh.ops.dissolve_faces(bm, faces=tris, use_verts=False)
                    faces = res["region"] if res["region"] else [t for t in tris if t.is_valid]
                except Exception:  # noqa: BLE001 - bmesh refuses a region it cannot join
                    faces = [t for t in tris if t.is_valid]
            for nf in faces:
                nf[region] = next_region
                nf[touch] = 1
                for loop in nf.loops:
                    set_loops.add((nf, loop.vert))
            new += faces
        new_verts.update(vert for vert in target.values() if vert not in loop_verts)
        cut += 1
        made += len(new)
        # Along P's outline, on P's side and on its neighbours', a point may move by `tol` (the
        # CDT's) and by half `noise_height` (float32 storage of a new corner, `m` P's largest
        # coordinate magnitude): a part far from its origin moves more by the second.
        m = max(abs(x) for vert in loop_verts for x in vert.co)
        areas.append((index, was, perim * (2.0 * tol + float(noise_height(m))),
                      [(nf, area_along(nf, n64)) for nf in new]))
    # The cover test reads P before its polygons are made. A later step can still lose area: a
    # face bmesh refuses, a join that leaves one of two faces with the same corners (the join of a
    # card's back on shared corners hands back its front). So each polygon is measured from the
    # faces made for it that the mesh still holds and no polygon before it has counted, each at
    # the size it had when made. One polygon at a time, so that no number of cuts elsewhere
    # widens a bound.
    counted: set = set()
    for index, was, bound, pieces in areas:
        now = 0.0
        for nf, a in pieces:
            if nf.is_valid and nf not in counted:
                counted.add(nf)
                now += abs(a)
        if abs(now - was) > bound:
            runner.report(f"CUT {ob.name}: the cut changed polygon {index}'s area from "
                          f"{was:.6g} to {now:.6g}")
    # A neighbour that gained a vertex on a shared edge: its normal there is the line between its
    # own corners on that edge.
    for x in new_verts:
        if not x.is_valid:
            continue
        for loop in x.link_loops:
            loop.face[touch] = 1
            if (loop.face, x) in set_loops:
                continue
            a_l, b_l = loop.link_loop_prev, loop.link_loop_next
            while a_l.vert in new_verts and a_l is not loop:
                a_l = a_l.link_loop_prev
            while b_l.vert in new_verts and b_l is not loop:
                b_l = b_l.link_loop_next
            da = (x.co - a_l.vert.co).length
            db = (x.co - b_l.vert.co).length
            if da + db <= 0:
                continue
            loop[nl] = (Vector(a_l[nl]) * db + Vector(b_l[nl]) * da).normalized()
    bm.normal_update()
    bm.to_mesh(me)
    me.update()
    bm.free()
    write_normals(me, "cut_n")
    return cut, made, mended


def write_normals(me, name: str) -> None:
    """Make the corner attribute `name` the mesh's custom normals, and remove it."""
    att = me.attributes[name]
    vals = np.empty(len(me.loops) * 3)
    att.data.foreach_get("vector", vals)
    me.attributes.remove(att)
    me.normals_split_custom_set(vals.reshape(-1, 3).tolist())
    me.update()


def triangulate_cdt(bm, faces: list, nl) -> tuple[list[int], list[tuple[int, float, float]]]:
    """Triangulate each face by a constrained Delaunay triangulation of its own corners (a beauty
    fill can join three corners of one straight edge). Every triangle inside the face is kept, so
    the triangles cover the face exactly; one whose corners lie on one line to within float32
    (corners the cut split onto a straight edge, rounded off it) is mended by `mend_flat`. Every
    loop layer is interpolated from the face; the normal layer `nl` is copied per corner.

    A face whose kept triangles do not cover it (a triangulation that left a hole or laid two
    triangles over one place) stays whole, and so does one with no plane, one whose triangulation
    needs a corner it does not have, and one with a triangle another face already fills: the area
    covered is then 0. Covering is read in the face's plane (`plane_frame`),
    from the corners as stored: the sum of the triangles' areas against the face's, which may
    differ by `perimeter x noise_height(m) / 2` (`m` the face's largest stored coordinate
    magnitude). Each corner is within half of `noise_height` of its true place, and an edge whose
    ends move by `e` sweeps at most its length times `e`, so this is the most the corners' own
    float32 noise can move the face's area; past it, the triangles do not cover the face.

    Returns ([flat triangles turned, dropped, left], [(face index, area covered, face area)] for
    each face left whole because its triangles did not cover it)."""
    mended = [0, 0, 0]
    whole = []
    for face in faces:
        lv = [loop.vert for loop in face.loops]
        normal_of = {loop.vert: Vector(loop[nl]) for loop in face.loops}
        co = np.array([tuple(x.co) for x in lv], dtype=np.float64)
        plane = source_plane(co)
        frame = plane and plane_frame(plane[1], co)
        if not frame:  # no plane: its corners lie on one line
            whole.append((face.index, 0.0, 0.0))
            continue
        n = Vector(tuple(plane[1]))
        flat2 = np.stack([(co - plane[0]) @ frame[0], (co - plane[0]) @ frame[1]], axis=1)
        pts = [Vector(tuple(p)) for p in flat2]
        _vo, _eo, fo, ov, _oe, of = delaunay_2d_cdt(pts, [], [list(range(len(lv)))],
                                                    CDT_CONSTRAINTS, 0.0)
        tris = []
        for f, o_ in zip(fo, of):
            if 0 not in o_:
                continue
            idx = [next(iter(ov[i])) if ov[i] else None for i in f]
            if None in idx:
                tris = None
                break
            if len(set(idx)) < 3:
                continue  # two corners of one point: no triangle
            tris.append(idx)
        area = 0.5 * abs(float(np.cross(flat2, np.roll(flat2, -1, axis=0)).sum()))
        if not tris:  # a corner the face does not have, or no triangle at all
            whole.append((face.index, 0.0, area))
            continue
        idx_tris, _segments, *counts = mend_flat(tris, co)
        e = flat2[[t[1] for t in idx_tris]] - flat2[[t[0] for t in idx_tris]]
        f = flat2[[t[2] for t in idx_tris]] - flat2[[t[0] for t in idx_tris]]
        covered = 0.5 * float(np.abs(np.cross(e, f)).sum()) if idx_tris else 0.0
        perimeter = float(np.linalg.norm(np.roll(co, -1, axis=0) - co, axis=1).sum())
        if abs(covered - area) > perimeter * float(noise_height(np.abs(co).max())) / 2.0:
            whole.append((face.index, covered, area))
            continue
        if any(bm.faces.get([lv[i] for i in t]) for t in idx_tris):
            whole.append((face.index, 0.0, area))  # another face lies there: a second is refused
            continue
        mended = [m + c for m, c in zip(mended, counts, strict=True)]
        for t in idx_tris:
            nf = bm.faces.new([lv[i] for i in t], face)
            if nf.normal.dot(n) < 0:
                nf.normal_flip()
            for loop in nf.loops:
                loop.copy_from_face_interp(face)
                loop[nl] = normal_of[loop.vert]
        bmesh.ops.delete(bm, geom=[face], context="FACES_ONLY")
    return mended, whole


def print_mended(name: str, step: str, mended: list[int]) -> None:
    """Print `CUT <object>: <step> made <n> triangles of no area: <n> turned, <n> dropped, <n>
    left` when the step (`cut` or `finish`) made any (`mend_flat`)."""
    turned, dropped, left = mended
    if turned or dropped or left:
        runner.report(f"CUT {name}: {step} made {turned + dropped + left} triangles of no area: {turned} "
                      f"turned, {dropped} dropped, {left} left")


def face_attribute(me, name: str) -> np.ndarray:
    out = np.empty(len(me.polygons), dtype=np.int64)
    me.attributes[name].data.foreach_get("value", out)
    return out


def cut_and_see(spec: dict, still: dict[str, list], see) -> tuple[dict[str, np.ndarray],
                                                                   dict[str, dict]]:
    """Cut every still polygon along the outline of what stands on it, run `see`, keep a cut only
    where it parts an unseen piece lying against the other part from a seen piece, and run `see`
    again on the result. Returns what `see` returns (for the cut meshes) and, for each placement
    with a cut, `{"polygons": cut polygons, "hidden_area": area in square metres of the unseen
    pieces}`. With `"contact_cut"` in the spec's `skip`, it is `see(spec, still)` and no report."""
    if "contact_cut" in spec.get("skip", []):
        return see(spec, still), {}
    objs = [ob for obs in still.values() for ob in obs]
    segs = contact_segments(objs)
    if not any(segs.values()):
        runner.report("CUT proposed 0 polygons, kept 0")
        return see(spec, still), {}
    surfaces = Surfaces(objs)  # each part's surface for the enclosure test, before any cut
    backup, first_normals = {}, {}
    proposed = 0
    for ob in objs:
        if not segs[ob.name]:
            continue
        first_normals[ob.name] = np.array([tuple(c.vector) for c in ob.data.corner_normals])
        bm = bmesh.new()
        bm.from_mesh(ob.data)
        backup[ob.name] = bm
        cut, _made, _mended = cut_faces(ob, segs[ob.name], None)
        proposed += cut
    bpy.context.view_layer.update()
    first = see(spec, still)
    mixed: dict[str, set] = {}
    for ob in objs:
        if ob.name not in backup:
            continue
        me = ob.data
        orig = face_attribute(me, "cut_orig")
        piece = face_attribute(me, "cut_region")
        flags = first[ob.name]
        # A piece is seen when any of its polygons is. It is enclosed when each of its polygons
        # lies against another still part (`Surfaces.held`). A polygon keeps its cut when one
        # piece is enclosed and unseen and another is seen.
        seen_piece: dict[int, bool] = {}
        held: dict[int, bool] = {}
        origin: dict[int, int] = {}
        cut_polys = np.nonzero(piece >= 0)[0]
        lies = surfaces.held(ob.name, part_geometry(ob), cut_polys)
        for i, against in zip(cut_polys, lies, strict=True):
            r = int(piece[i])
            seen_piece[r] = seen_piece.get(r, False) or bool(flags[i])
            origin[r] = int(orig[i])
            held[r] = held.get(r, True) and bool(against)
        by_origin: dict[int, list] = {}
        for r, was_seen in seen_piece.items():
            by_origin.setdefault(origin[r], []).append((was_seen, held[r]))
        mixed[ob.name] = {o for o, rs in by_origin.items()
                          if any(s for s, _ in rs) and any((not s) and e for s, e in rs)}
    kept = 0
    for ob in objs:
        if ob.name not in backup:
            continue
        backup[ob.name].to_mesh(ob.data)
        backup[ob.name].free()
        ob.data.update()
        ob.data.normals_split_custom_set(first_normals[ob.name].tolist())
        ob.data.update()
        if mixed[ob.name]:
            cut, _made, mended = cut_faces(ob, segs[ob.name], mixed[ob.name])
            kept += cut
            print_mended(ob.name, "cut", mended)
    bpy.context.view_layer.update()
    runner.report(f"CUT proposed {proposed} polygons, kept {kept}")
    seen = see(spec, still)
    per_metre = spec.get("units_per_metre", 1.0)  # scene units in a metre; an old spec has none
    report: dict[str, dict] = {}
    for pid, obs in still.items():
        for ob in obs:
            me = ob.data
            if "cut_region" not in me.attributes:
                continue
            piece = face_attribute(me, "cut_region")
            cut_polys = len(set(face_attribute(me, "cut_orig")[piece >= 0].tolist()))
            hidden = (piece >= 0) & ~seen[ob.name]
            if cut_polys:
                area = float(polygon_areas(part_geometry(ob))[hidden].sum()) / per_metre ** 2
                row = report.setdefault(pid, {"polygons": 0, "hidden_area": 0.0})
                row["polygons"] += cut_polys
                row["hidden_area"] += area
    for ob in objs:
        me = ob.data
        if "cut_region" not in me.attributes:
            continue
        # every polygon the cut made, or gave a vertex, is triangulated, each triangle keeping its
        # polygon's flag: a vertex on a straight edge must never end in a zero-area triangle the
        # unwrap can open up
        touched = face_attribute(me, "cut_touch") == 1
        for name in ("cut_orig", "cut_region", "cut_touch"):
            me.attributes.remove(me.attributes[name])
        if not touched.any():
            continue
        corner = np.array([tuple(c.vector) for c in me.corner_normals])
        bm = bmesh.new()
        bm.from_mesh(me)
        sl = bm.faces.layers.int.new("cut_seen")
        tl = bm.faces.layers.int.new("cut_touched")
        nl = bm.loops.layers.float_vector.new("cut_n")
        bm.faces.ensure_lookup_table()
        k = 0
        for f in bm.faces:
            f[sl] = int(seen[ob.name][f.index])
            f[tl] = int(touched[f.index])
            for loop in f.loops:
                loop[nl] = Vector(tuple(corner[k]))
                k += 1
        mended, whole = triangulate_cdt(bm, [f for f in bm.faces if f[tl] and len(f.verts) > 3],
                                        nl)
        print_mended(ob.name, "finish", mended)
        for index, covered, area in whole:
            runner.report(f"CUT {ob.name}: finish left polygon {index} whole: its triangles cover "
                          f"{covered:.6g} of {area:.6g}")
        bm.faces.ensure_lookup_table()
        flags = np.array([bool(f[sl]) for f in bm.faces])
        bm.faces.layers.int.remove(sl)
        bm.faces.layers.int.remove(tl)
        bm.to_mesh(me)
        bm.free()
        write_normals(me, "cut_n")
        seen[ob.name] = flags
    bpy.context.view_layer.update()
    for pid, row in report.items():
        runner.report(f"CUT {pid}: {row['polygons']} polygons cut, "
                      f"{row['hidden_area']:.9g} m2 hidden")
    return seen, report
