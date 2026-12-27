"""The per-run memos of the piece checks: inside one `memo.session()` a check gives the findings
it gives with no memo, on the real scene and on every scene a plant moves, and a second pass over
an unchanged piece is served from the memo (coverage's ghost copy of the scene is such a pass)."""
import dataclasses
from pathlib import Path

import numpy as np
import pytest

from model_kit.core import memo
from model_kit.core.checks import _contact, near_crease, pieces
from model_kit.core.checks.bearing import Bearing
from model_kit.core.checks.crossings import Crossings
from model_kit.core.checks.near_crease import NearCrease
from model_kit.core.checks.take_apart import TakeApart
from model_kit.core.tolerances import CALIBRATION_FAIL

from .bearing_scenes import hanging_clamp, tabletop_on_legs
from .piece_scenes import CROSS, make_ctx, post_on_base
from .sight_scenes import viewed
from .test_near_crease import planted_lathe, rest_stubs
from .test_take_apart import GROUPS


def moved(ctx, shifts):
    """The scene with the named parts of its one piece moved by `shifts` (part -> (3,) vector):
    a new array for each moved part, the same arrays and manifest record for the rest, as a
    plant builds it."""
    view = next(v for v in pieces.measured_pieces(ctx, frozenset({"assembly"})))
    geometry = {p.name: p.tris + np.asarray(shifts[p.name]) if p.name in shifts else p.tris
                for p in view.parts}
    return pieces.with_geometry(ctx, view, geometry)


def planted(check_cls, ctx):
    """Every scene the check's own plants build from `ctx`."""
    return [p.ctx for u in check_cls().plants(ctx) for p in u.candidates]


def said(found):
    return [(f.check, f.item, f.detail) for f in found]


def agrees(check_cls, scenes):
    """Run a fresh check on each scene with no memo, then one check on all of them in one memo
    session, followed by a copy of the first scene (a new scene object holding the same pieces).
    Both must say the same; returns the session's memo stats."""
    want = [said(check_cls().run(ctx)) for ctx in scenes]
    assert any(w != want[0] for w in want[1:]), "no scene changes the verdict: the test has no teeth"
    with memo.session():
        check = check_cls()
        got = [said(check.run(ctx)) for ctx in [*scenes, dataclasses.replace(scenes[0])]]
        stats = memo.stats()
    assert got == [*want, want[0]]
    return stats


def test_crossings_reuses_its_parts_and_cuts_and_sees_a_moved_part():
    clean = make_ctx(post_on_base())
    sunk = moved(clean, {"post": (0.0, -CALIBRATION_FAIL * CROSS, 0.0)})
    stats = agrees(Crossings, [clean, sunk, *planted(Crossings, clean)])
    misses = stats["crossings.cuts"][1]
    assert stats["crossings.cuts"] == (1, misses)  # the copy of the clean scene hits
    view = next(pieces.measured_pieces(clean, Crossings.kinds))
    with memo.session():
        first = _contact.made_of(view, 35)
        again = _contact.made_of(view, 35)
        assert memo.stats()["contact.part"] == (2, 2)
    assert first.solids == again.solids


def test_take_apart_reuses_its_layout_and_sweep_and_sees_a_planted_piece():
    clean = make_ctx(post_on_base(), GROUPS)
    stats = agrees(TakeApart, [clean, *planted(TakeApart, clean)])
    misses = stats["take_apart.sweep"][1]
    assert misses >= 2 and stats["take_apart.sweep"] == (1, misses)
    with memo.session():
        measured = TakeApart().measured(clean)
        assert TakeApart().measured(dataclasses.replace(clean)) == measured
        assert memo.stats()["take_apart.layout"] == (1, 1)
    assert measured == TakeApart().measured(clean)


@pytest.mark.parametrize("scene", [tabletop_on_legs, hanging_clamp])
def test_bearing_reuses_its_plans_and_entries_and_sees_a_moved_part(scene):
    clean = scene()
    stats = agrees(Bearing, [clean, *planted(Bearing, clean)])
    for table in ("bearing.plans", "bearing.entries"):
        misses = stats[table][1]
        assert misses >= 2 and stats[table] == (1, misses)


def test_near_crease_coverage_reuses_the_unscoped_run_and_says_the_same(monkeypatch):
    base = planted_lathe()
    under = viewed(base, 1.001 * min(rest_stubs(base, "dash_plant").values()))
    want = NearCrease().coverage(under)  # no run first: coverage makes its own pass
    assert any(" under 1 arcmin " in str(x) and not str(x).startswith("near-crease: 0 ")
               for x in want), "no line end is dropped: the counts have no teeth"
    check = NearCrease()
    check.run(under)
    calls = []
    real = near_crease.NearCrease._part_findings
    monkeypatch.setattr(near_crease.NearCrease, "_part_findings",
                        lambda *a, **k: calls.append(1) or real(*a, **k))
    assert [str(x) for x in check.coverage(under)] == [str(x) for x in want]
    assert calls == []


def test_a_scoped_near_crease_run_leaves_coverage_its_own_pass(monkeypatch):
    base = planted_lathe()
    under = viewed(base, 1.001 * min(rest_stubs(base, "dash_plant").values()))
    want = [str(x) for x in NearCrease().coverage(under)]
    item = next(f.item for f in NearCrease().run(base))
    check = NearCrease()
    check.run(under, only={item})
    calls = []
    real = near_crease.NearCrease._part_findings
    monkeypatch.setattr(near_crease.NearCrease, "_part_findings",
                        lambda *a, **k: calls.append(1) or real(*a, **k))
    assert [str(x) for x in check.coverage(under)] == want
    assert calls  # the scoped run stored nothing, so coverage made the whole pass itself


def test_a_loaded_scene_refuses_a_write_into_its_part_and_skeleton_arrays(tmp_path):
    """The memos key on array identity, so `load_scene` makes the loaded arrays read-only: a
    write in place raises instead of leaving a stale result."""
    from model_kit.core.scene import load_scene, save_scene

    from ..test_scene import branching_ctx
    save_scene(branching_ctx(), tmp_path / "scene")
    ctx = load_scene(tmp_path / "scene")
    parts = [a for g in ctx.pieces.values() for a in g.parts.values()]
    skeleton = [v for sk in ctx.skeletons.values() for v in vars(sk).values()
                if isinstance(v, np.ndarray)]
    assert parts and skeleton
    for a in parts + skeleton:
        assert not a.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        parts[0] += 1.0
    assert (parts[0] + 1.0).flags.writeable  # a plant's new array is its own


def test_a_loaded_bake_refuses_a_write_into_its_part_arrays():
    """The seam reads are kept by the identity of these arrays (`seam_jump._reads`)."""
    from model_kit.core.scene import load_scene

    bake = load_scene(Path(__file__).parents[3] / "bars" / "05-lamp" / "scene").bake
    arrays = [a for table in (bake.uv, bake.positions, bake.normals, bake.stored)
              for a in table.values()]
    assert arrays and not any(a.flags.writeable for a in arrays)


def test_a_view_works_out_its_size_once_and_a_planted_view_its_own():
    clean = make_ctx(post_on_base())
    view = next(pieces.measured_pieces(clean, Crossings.kinds))
    joined, real = [], np.concatenate

    def counted(arrays, *args, **kwargs):
        joined.append(1)
        return real(arrays, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(np, "concatenate", counted)
        first, again = view.size, view.size
    assert first == again > 0.0 and len(joined) == 1
    taller = dataclasses.replace(view, parts=tuple(
        dataclasses.replace(p, tris=p.tris * 2.0) for p in view.parts))
    assert taller.size == pytest.approx(2.0 * first) and view == dataclasses.replace(view)
