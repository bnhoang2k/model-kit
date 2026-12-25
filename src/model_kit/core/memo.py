"""Run-scoped memo tables for work a gate run repeats on the same inputs.

`run_gate` opens one `session()` per run. Inside it, `cached(table, key, compute, hold=...)`
computes a value once per key and returns the stored value after that. Outside a session it
always computes and stores nothing, so a check called directly (as many tests do) behaves exactly
as before and no memory outlives a run.

A key built from `id()` of an object is only sound while that object lives, so pass every such
object in `hold`: the table keeps a reference until the session ends, and an id cannot be reused
while it is held. A key that is the object's content (bytes, numbers) needs no `hold`.

A memo may only wrap a function whose result depends on nothing but its key. `scene.load_scene`
marks the loaded part arrays read-only, so a write that would make an id-keyed result stale
raises instead."""
from __future__ import annotations

from collections.abc import Callable, Hashable, Iterator
from contextlib import contextmanager
from typing import Any, TypeVar

T = TypeVar("T")

_session: dict[str, dict[Hashable, tuple[Any, tuple]]] | None = None
_stats: dict[str, list[int]] | None = None


@contextmanager
def session() -> Iterator[None]:
    """Open a fresh set of tables until the block ends. Nested sessions each get their own."""
    global _session, _stats
    saved = (_session, _stats)
    _session, _stats = {}, {}
    try:
        yield
    finally:
        _session, _stats = saved


def active() -> bool:
    return _session is not None


def cached(table: str, key: Hashable, compute: Callable[[], T], *, hold: tuple = ()) -> T:
    """`compute()` once per `key` in `table` for this session; outside a session, just `compute()`."""
    if _session is None:
        return compute()
    rows = _session.setdefault(table, {})
    counts = _stats.setdefault(table, [0, 0])
    if key in rows:
        counts[0] += 1
        return rows[key][0]
    counts[1] += 1
    value = compute()
    rows[key] = (value, hold)
    return value


def stats() -> dict[str, tuple[int, int]]:
    """(hits, misses) per table in the open session, for tests."""
    return {} if _stats is None else {k: (v[0], v[1]) for k, v in _stats.items()}
