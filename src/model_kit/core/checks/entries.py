"""What the checks that measure items one by one (frames, sides, mirror-pair, receiver,
connectors) share, and the units and gaps of any check with several rules.

An `Entry` is one measured item: whether it passes now and why not. It holds no plant. Each of
those checks builds its plant units in `plants`, from the manifest and the geometry alone, and
never from an `Entry`: an entry carries the verdict, and a plant built from it would be blind
only as far as the check is. `unit` turns an item and its candidate copies of the scene, in the
order to try, into a `PlantUnit`. The clip and rig checks (clip hygiene, seat fit, solver error,
overlap, stress poses, bend quality, coverage's no-hold rule) build theirs the same way, adding the
sample indexes each fault touches. No candidate is a unit that the gate cannot satisfy, so it
stops the run unless the real check already fails the item.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from model_kit.core.metagate import Plant, PlantUnit, Unmeasured


@dataclass(frozen=True)
class Entry:
    item: str
    ok: bool
    detail: str = ""
    rule: str = ""  # the rule that judges it (`Finding.rule`)


@dataclass(frozen=True)
class Gap:
    """A rule with nothing to judge on one item, and why. Not `measured` when the scene leaves out
    something the rule needs, so the run is partial. Its line and its unit give one reason, and the
    gate prints it once."""

    rule: str
    why: str
    item: str
    measured: bool = True

    def line(self, check: str) -> str:
        if self.measured:
            return f"{check}: not applicable ({self.why}): {self.item}"
        return Unmeasured(f"{check}: skipped ({self.why}): {self.item}")

    def unit(self) -> PlantUnit:
        return PlantUnit(self.item, (), not_applicable=self.why, rules=(self.rule,))


# One candidate: (label, the planted scene), and for a clip check the sample indexes the fault
# touches (`Plant.samples`) as a third member.
Candidate = tuple[str, Any] | tuple[str, Any, Collection[int]]


def unit(item: str, candidates: Iterable[Candidate], *, rule: str = "",
         dummy: Plant | None = None) -> PlantUnit:
    """The plant unit of `item`: each candidate is one plant, in the order to try, then the
    `dummy` (`PlantUnit.dummy`). `rule` is the rule that must catch them (`Plant.rule`)."""
    return PlantUnit(item, tuple(
        Plant(f"{label}: {item}", item, planted, rule=rule,
              samples=frozenset(rest[0]) if rest else frozenset())
        for label, planted, *rest in candidates), dummy=dummy)


def first_middle_last(ids: Sequence[int]) -> list[int]:
    """The first, the middle and the last of `ids`, without repeats, in that order: the samples a
    clip check's plant goes at. Empty for no ids."""
    return list(dict.fromkeys([ids[0], ids[len(ids) // 2], ids[-1]])) if len(ids) else []
