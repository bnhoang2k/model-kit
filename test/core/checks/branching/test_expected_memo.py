"""The skeleton-match memo: the parts a skeleton makes are grown once per run for each skeleton,
piece, style and scale, and never reused when one of them differs."""

import dataclasses

import numpy as np

from model_kit.core import memo
from model_kit.core.checks.branching._pieces import Grown, grown
from model_kit.core.checks.branching.skeleton_match import SkeletonMatch, _expected, _grow_expected

from model_kit.core.manifest import View

from .branching_scene import (
    CARD_STYLE,
    UPM,
    card_ctx,
    grown_ctx,
    plants_caught,
    small_tree,
    tube_skeleton,
    viewed_ctx,
)
from .tiny_trees import SPECIES, tiny_tree


def named(ctx, name):
    return next(g for g in grown(ctx, cards=True) if g.name == name)


def uncached(ctx, g):
    return _grow_expected(ctx, g, ctx.packs[g.pack].units_per_metre)


def same_parts(a, b):
    return a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)


def differs(a, b):
    return not same_parts(a, b)


def test_one_run_grows_each_input_once():
    ctx = grown_ctx(small_tree())
    g = next(iter(grown(ctx)))
    want = uncached(ctx, g)
    assert same_parts(_expected(ctx, g), want)
    assert memo.stats() == {}  # outside a session nothing is stored
    with memo.session():
        first = _expected(ctx, g)
        assert _expected(ctx, g) is first
        assert same_parts(first, want)
        assert memo.stats()["expected"] == (1, 1)


def test_a_planted_skeleton_is_not_the_stored_one():
    sk = small_tree()
    ctx = grown_ctx(sk)
    g = next(iter(grown(ctx)))
    pts = np.array(sk.pts)
    pts[sk.start[1]:sk.start[2]] += np.array([0.0, 0.0, 0.05])
    other = g.with_skeleton(ctx, dataclasses.replace(sk, pts=pts))
    g2 = next(iter(grown(other)))
    assert differs(uncached(ctx, g), uncached(other, g2))
    with memo.session():
        assert same_parts(_expected(ctx, g), uncached(ctx, g))
        assert same_parts(_expected(other, g2), uncached(other, g2))
        assert memo.stats()["expected"] == (0, 2)


def test_a_card_copy_and_its_tree_share_a_skeleton_but_not_a_key():
    ctx = card_ctx(tiny_tree(SPECIES[0], 1))
    tree, cards = named(ctx, "Tree"), named(ctx, "Tree_Cards")
    assert tree.skeleton is cards.skeleton and cards.card and not tree.card
    assert differs(uncached(ctx, tree), uncached(ctx, cards))
    with memo.session():
        assert same_parts(_expected(ctx, tree), uncached(ctx, tree))
        assert same_parts(_expected(ctx, cards), uncached(ctx, cards))


def test_a_different_style_is_not_the_stored_one():
    sk = tiny_tree(SPECIES[0], 1)
    ctx = card_ctx(sk)
    leaned = dataclasses.replace(CARD_STYLE, dials={**CARD_STYLE.dials, "cards": {
        **CARD_STYLE.dials["cards"], "ball_m": 0.1}})
    other = dataclasses.replace(ctx, style=leaned)
    g = named(ctx, "Tree_Cards")
    assert differs(uncached(ctx, g), uncached(other, g))
    with memo.session():
        assert same_parts(_expected(ctx, g), uncached(ctx, g))
        assert same_parts(_expected(other, g), uncached(other, g))


def test_a_different_scale_is_not_the_stored_one():
    sk = tiny_tree(SPECIES[0], 1)
    ctx = card_ctx(sk)
    pack = ctx.packs["grove"]
    other = dataclasses.replace(ctx, packs={"grove": dataclasses.replace(
        pack, units_per_metre=UPM * 2.0)})
    g = named(ctx, "Tree_Cards")
    assert differs(uncached(ctx, g), uncached(other, g))
    with memo.session():
        assert same_parts(_expected(ctx, g), uncached(ctx, g))
        assert same_parts(_expected(other, g), uncached(other, g))


def test_a_check_run_reads_the_parts_once_across_its_plants():
    ctx = grown_ctx(small_tree())
    check = SkeletonMatch()
    with memo.session():
        found = check.run(ctx)
        caught = plants_caught(check, ctx)
        hits, misses = memo.stats()["expected"]
    assert found == [] and all(ok for _, ok in caught)
    assert misses == 1 and hits >= 2


def test_a_piece_seen_from_elsewhere_is_not_the_stored_one():
    """A tube skeleton takes its sides from the piece's view: two pieces over one skeleton, style
    and scale (the same card flag) make different parts."""
    ctx = viewed_ctx(tube_skeleton(0.02))
    g = next(iter(grown(ctx)))
    far = Grown(g.pack, g.name, dataclasses.replace(g.piece, view=View(
        30.0, "seen from the far end of the path")), g.skeleton)
    assert g.skeleton is far.skeleton and g.card == far.card
    assert differs(uncached(ctx, g), uncached(ctx, far))
    with memo.session():
        assert same_parts(_expected(ctx, g), uncached(ctx, g))
        assert same_parts(_expected(ctx, far), uncached(ctx, far))
