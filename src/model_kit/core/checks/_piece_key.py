"""The memo key of a piece's per-piece work: what the work reads of the scene, by identity.

Several checks (bearing, crossings, take-apart) measure a piece from its `PieceView` and the
style alone. Coverage runs them again on a copy of the scene that holds the same piece objects,
so their results can be kept per gate run (`memo`) on the identity of those inputs instead of on
the scene object."""
from __future__ import annotations

from collections.abc import Hashable

from model_kit.core.checks.pieces import PieceView


def view_identity(view: PieceView) -> tuple[Hashable, tuple]:
    """`(key, hold)` for `memo.cached` on work that reads nothing of the scene but this view: its
    pack and name, its manifest record, its contact length and each part's record fields and
    triangle array. The record and the arrays are keyed by identity and returned in `hold`. A
    plant that changes a part builds a new array (and a new record when it changes the manifest),
    so it never shares a key with the real piece; `scene.load_scene` makes the loaded arrays
    read-only, so no write can make a key stale."""
    key = (view.pack, view.name, id(view.piece), view.contact,
           tuple((p.name, id(p.tris), p.role, p.shape, p.group, p.on, p.rests_on)
                 for p in view.parts))
    return key, (view.piece, *(p.tris for p in view.parts))
