"""Check topology, topology for outline: each part is one closed, outward, well-formed surface.

The runtime outline is drawn from the mesh, so a hole, a doubled edge or a flipped face shows
as a break in the line. Each part's triangles are welded (`geom.weld`: corners within
`WELD_OF_PIECE_SIZE` times the piece size merge; the size is the diagonal of the box of all the
piece's parts), then:

- a face with a repeated corner, or with an area under `ZERO_AREA_OF_LONGEST_EDGE_SQUARED` times
  its own longest edge squared, is a zero-area face: a face that has collapsed to a line. Only
  a face with a repeated corner is dropped before the edges are counted, so a thin sliver
  never opens an edge;
- an edge on one face is open, and an edge on 3 or more faces is non-manifold;
- an edge whose two faces both run along it the same way is a flipped neighbour (winding is
  not consistent);
- each shell of a closed, consistent surface (triangles joined through shared corners) must enclose
  a positive volume, or it is inside out. A shell that lies wholly in the part's outward shells is a
  hollow and faces in by design.

Open surfaces (`Part.open_surface`: shape `leaf`, `cable` or `decal`) and solid parts that skip
their outline (role `skip_outline`) are not measured: a leaf is a sheet, a cable an open tube and
a decal an open patch printed on its host, and a `skip_outline` part draws no outline. They
are listed in coverage. The item is `<pack>:<piece> <part>`.

Each fault is a rule of its own and gives one finding, so a part with an open edge and a zero-area
face gives two on its one item. A part with no triangles, one with no extent and one whose every face
has a repeated corner have nothing to measure: the `empty` rule. The volume is read only on a part
with none of the other faults.

Plants, built from the part's triangles alone, never from whether the part is clean. On every
measured part with triangles one face is flipped (the first, then the last). Each other rule has one
unit per piece, on the measured part with the fewest triangles: a face with a repeated corner added,
one face taken out, one face given twice, every face turned over, and every face taken out. One more
gives that part a second shell that is inside out, of half its volume, beside the piece: the part's
volume as a whole stays positive. A part
that is broken already can hide a fault (an open one has no volume to read), so each unit but the
last has a dummy: a box added beside the piece with the same fault. A part with no triangles is
reported by the check itself, so it is not planted on.

Coverage lists each part left out as `not applicable (<shape or role> part)`.
"""

from __future__ import annotations

from collections.abc import Callable, Collection

import numpy as np

from model_kit.core.checks import pieces
from model_kit.core.checks.pieces import PartMesh, item_of
from model_kit.core.geom import SurfaceIndex, shell_ids, signed_volume, weld
from model_kit.core.metagate import Finding, Plant, PlantUnit
from model_kit.core.scene import SceneCtx
from model_kit.core.tolerances import WELD_OF_PIECE_SIZE, ZERO_AREA_OF_LONGEST_EDGE_SQUARED

NAME = "topology"
# Its rules: each is one way a part's surface breaks its outline.
ZERO_AREA, OPEN, NON_MANIFOLD = "zero area", "open edge", "non-manifold"
FLIPPED, INSIDE_OUT, EMPTY = "flipped neighbour", "inside out", "empty"


def _exempt(part: PartMesh) -> str | None:
    """What kind of part this is, when topology does not apply to it: an open surface by shape,
    or a solid part that opts out of the outline (role `skip_outline`). A printed part with a
    closed shape (role `eyes`) is measured."""
    if not (part.open_surface or (part.solid and part.skips_outline)):
        return None
    return part.shape if part.open_surface else part.role


def problems(tris: np.ndarray, size: float) -> list[tuple[str, str]]:
    """What is wrong with one part's surface, each as (rule, phrase); empty when it is clean. `size`
    is the part's piece size."""
    if len(tris) == 0:
        return [(EMPTY, "has no triangles")]
    if not size > 0.0:
        return [(EMPTY, "has no extent")]
    verts, faces = weld(tris, WELD_OF_PIECE_SIZE * size)
    corners = verts[faces]
    sides = np.roll(corners, -1, axis=1) - corners
    area = 0.5 * np.linalg.norm(np.cross(sides[:, 0], -sides[:, 2]), axis=1)
    longest = np.max(np.sum(sides**2, axis=2), axis=1)
    repeated = ((faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2])
                | (faces[:, 2] == faces[:, 0]))
    flat = repeated | (area < ZERO_AREA_OF_LONGEST_EDGE_SQUARED * longest)
    out = [(ZERO_AREA, f"{int(flat.sum())} zero-area faces")] if flat.any() else []
    faces, corners = faces[~repeated], corners[~repeated]
    if len(faces) == 0:
        return [*out, (EMPTY, "has no faces left")]
    directed = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    low, high = directed.min(axis=1), directed.max(axis=1)
    edges, inverse, count = np.unique(low * len(verts) + high, return_inverse=True,
                                      return_counts=True)
    along = np.where(directed[:, 0] < directed[:, 1], 1.0, -1.0)
    run = np.bincount(inverse, weights=along, minlength=len(edges))
    open_edges = int((count == 1).sum())
    many = int((count >= 3).sum())
    flipped = int(((count == 2) & (np.abs(run) == 2)).sum())
    if open_edges:
        out.append((OPEN, f"{open_edges} open edges"))
    if many:
        out.append((NON_MANIFOLD, f"{many} edges on 3 or more faces"))
    if flipped:
        out.append((FLIPPED, f"{flipped} flipped edges (winding is not consistent)"))
    return out or _inside_out(corners, WELD_OF_PIECE_SIZE * size)


def _inside_out(tris: np.ndarray, near: float) -> list[tuple[str, str]]:
    """The shells of a closed, consistent surface that face in and are no hollow of the part."""
    shell, count = shell_ids(tris)
    volume = np.array([signed_volume(tris[shell == k]) for k in range(count)])
    inward = np.flatnonzero(~(volume > 0.0))
    if count == 1:
        return [(INSIDE_OUT, f"volume {volume[0]:.6f}, not positive (inside out)")
                ] if len(inward) else []
    outward = tris[~np.isin(shell, inward)]
    solid = SurfaceIndex(outward) if len(outward) else None
    wrong = [k for k in inward if solid is None or not _hollow(tris[shell == k], solid, near)]
    if not wrong:
        return []
    return [(INSIDE_OUT, (f"{len(wrong)} of its {count} shells inside out (the largest of volume "
                         f"{volume[wrong].min():.6f}, not positive)"))]


def _hollow(shell: np.ndarray, solid: SurfaceIndex, near: float) -> bool:
    """Whether the shell lies wholly in the solid. A corner or a face centre on the solid's surface,
    to the weld, says nothing (a box set against another), so the others are asked."""
    points = np.concatenate([shell.reshape(-1, 3), shell.mean(axis=1),
                             shell.mean(axis=(0, 1))[None]])
    clear = points[solid.closest(points).dist > near]
    return bool(len(clear)) and bool(solid.inside(clear).all())


def _flipped(tris: np.ndarray, face: int) -> np.ndarray:
    out = tris.copy()
    out[face] = out[face][[0, 2, 1]]
    return out


# One fault for each rule but `FLIPPED` and `EMPTY`, made on any closed mesh with no other fault: how it
# reads in a plant's label, and the faulted triangles.
FAULTS = {
    ZERO_AREA: ("a face with a repeated corner added",
                lambda t: np.concatenate([t, t[:1][:, [0, 0, 1]]])),
    OPEN: ("one face taken out", lambda t: t[1:]),
    NON_MANIFOLD: ("one face given twice", lambda t: np.concatenate([t, t[:1]])),
    INSIDE_OUT: ("every face turned over", lambda t: t[:, ::-1]),
}


def _one_shell_out(tris: np.ndarray, at: np.ndarray) -> np.ndarray:
    """The part with one more shell, a box of half its volume with its corner `at`, inside out."""
    side = float(np.cbrt(abs(signed_volume(tris)) / 2.0))
    return np.concatenate([tris, pieces.box_mesh(at, at + side)[:, ::-1]])


def _dummy(ctx: SceneCtx, view: pieces.PieceView, rule: str,
           fault: Callable[[np.ndarray], np.ndarray]) -> Plant:
    """A box added beside the piece, as wide as the piece, with the fault in its triangles."""
    (name,) = pieces.dummy_names(view, "box")
    item, lo = item_of(view, name), pieces.beside(view, view.size)
    mesh = fault(pieces.box_mesh(lo, lo + view.size))
    return Plant(f"dummy: {item}", item, pieces.with_dummy(ctx, view, {name: mesh}), rule=rule)


def _units(ctx: SceneCtx, view: pieces.PieceView) -> list[PlantUnit]:
    """The piece's units (see the module note); none when no measured part has triangles."""
    parts = [p for p in view.parts if _exempt(p) is None and len(p.tris)]
    if not parts:
        return []
    geometry = {p.name: p.tris for p in view.parts}

    def planted(label: str, part: PartMesh, rule: str, tris: np.ndarray) -> Plant:
        item = item_of(view, part.name)
        return Plant(f"{label}: {item}", item,
                     pieces.with_geometry(ctx, view, geometry | {part.name: tris}), rule=rule)

    # a single point has no extent for a dummy to take its size from
    sized = view.size > 0.0
    turned = _dummy(ctx, view, FLIPPED, lambda t: _flipped(t, 0)) if sized else None
    out = [PlantUnit(item_of(view, part.name), tuple(
        planted(f"flipped face {face}", part, FLIPPED, _flipped(part.tris, face))
        for face in dict.fromkeys((0, len(part.tris) - 1))), dummy=turned) for part in parts]
    small = min(parts, key=lambda p: len(p.tris))
    item = item_of(view, small.name)
    out += [PlantUnit(item, (planted(label, small, rule, fault(small.tris)),),
                      dummy=_dummy(ctx, view, rule, fault) if sized else None)
            for rule, (label, fault) in FAULTS.items()]
    if sized and signed_volume(small.tris) != 0.0:
        apart = pieces.beside(view, view.size)
        out.append(PlantUnit(item, (planted(
            "a second shell, inside out", small, INSIDE_OUT, _one_shell_out(small.tris, apart)),),
            dummy=_dummy(ctx, view, INSIDE_OUT,
                         lambda t: _one_shell_out(t, t.reshape(-1, 3).max(axis=0) + view.size))))
    return [*out, PlantUnit(item, (planted("every face taken out", small, EMPTY,
                                           small.tris[:0]),))]


class Topology:
    name = NAME
    kinds: frozenset[str] = frozenset({"assembly"})
    scope = "piece"
    rules = (ZERO_AREA, OPEN, NON_MANIFOLD, FLIPPED, INSIDE_OUT, EMPTY)

    def plants(self, ctx: SceneCtx) -> list[PlantUnit]:
        return [unit for view in pieces.measured_pieces(ctx, self.kinds)
                for unit in _units(ctx, view)]

    def measured(self, ctx: SceneCtx) -> set[str]:
        """Every part with triangles except the open surfaces and `skip_outline` parts it leaves out
        by design."""
        return {item_of(view, p.name) for view in pieces.measured_pieces(ctx, self.kinds)
                for p in view.parts if _exempt(p) is None and len(p.tris)}

    def run(self, ctx: SceneCtx, only: Collection[str] | None = None,
            samples: frozenset[int] = frozenset()) -> list[Finding]:
        # No per-sample work here: `samples` is accepted and ignored.
        found = []
        for view in pieces.measured_pieces(ctx, self.kinds, only):
            size = view.size
            for part in view.parts:
                item = item_of(view, part.name)
                skipped = _exempt(part) is not None or (only is not None and item not in only)
                if not skipped:
                    found += [Finding(NAME, item, why, rule)
                              for rule, why in problems(part.tris, size)]
        return found

    def coverage(self, ctx: SceneCtx) -> list[str]:
        skipped = [f"{NAME}: not applicable ({kind} part): {view.key} {part.name}"
                   for view in pieces.measured_pieces(ctx, self.kinds) for part in view.parts
                   if (kind := _exempt(part)) is not None]
        return pieces.coverage(ctx, NAME, self.kinds) + skipped
