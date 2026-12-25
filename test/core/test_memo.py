from model_kit.core import memo
from model_kit.core.metagate import Finding, Plant, PlantUnit, run_gate


def test_outside_a_session_computes_every_time():
    calls = []
    for _ in range(2):
        memo.cached("t", 1, lambda: calls.append(1) or len(calls))
    assert calls == [1, 1]
    assert not memo.active()


def test_inside_a_session_computes_once_per_key():
    calls = []
    with memo.session():
        a = memo.cached("t", "k", lambda: calls.append(1) or "v")
        b = memo.cached("t", "k", lambda: calls.append(1) or "w")
        c = memo.cached("t", "other", lambda: calls.append(1) or "x")
        assert memo.stats() == {"t": (1, 2)}
    assert (a, b, c) == ("v", "v", "x")
    assert len(calls) == 2


def test_tables_do_not_share_keys_and_sessions_do_not_leak():
    with memo.session():
        assert memo.cached("a", 1, lambda: "a") == "a"
        assert memo.cached("b", 1, lambda: "b") == "b"
        with memo.session():
            assert memo.cached("a", 1, lambda: "inner") == "inner"
        assert memo.cached("a", 1, lambda: "again") == "a"
    with memo.session():
        assert memo.cached("a", 1, lambda: "fresh") == "fresh"


def test_held_objects_stay_alive_so_their_ids_stay_unique():
    with memo.session():
        for _ in range(50):
            obj = [0] * 8
            key = id(obj)
            assert memo.cached("ids", key, lambda: object(), hold=(obj,)) is not None
            del obj
        hits, misses = memo.stats()["ids"]
    assert (hits, misses) == (0, 50)


class SeesActive:
    """Fails each item; records whether a memo session was open in each phase."""
    name = "sees_active"

    def __init__(self):
        self.seen = []

    def plants(self, ctx):
        self.seen.append(("plants", memo.active()))
        return [PlantUnit("planted", (Plant("bad", "planted", [*ctx, "planted"]),))]

    def run(self, ctx, only=None, samples=frozenset()):
        self.seen.append(("run", memo.active()))
        return [Finding(self.name, i, "bad") for i in ctx if only is None or i in only]

    def coverage(self, ctx):
        self.seen.append(("coverage", memo.active()))
        return []


def test_run_gate_runs_inside_one_session_and_closes_it():
    check = SeesActive()
    run_gate([check], [], None)
    assert check.seen and all(active for _, active in check.seen)
    assert not memo.active()
