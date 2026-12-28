"""The meta-gate: the real checks run first, then every check's planted fault, and a check that
cannot see its plant stops the run. A check that passes on a known fault would pass on anything,
so its silence on the real build means nothing. A blind run still tries every plant of every
check and keeps its findings: `BlindCheck` lists every blind item and carries the verdict, and
the gate command prints those lines before it stops. Then the verdict prints.

A plant is scoped. It names the items it planted (`Plant.scope`, at least its own item), and
the meta-gate measures only those items on the planted copy. The finding must still be on the
plant's item. The real run measures every item. So the plants cost one item each, not the
whole check, and a plant whose fault shows only on another item is still blind.

A check builds plants as units (`PlantUnit`), from geometry or its record, never from its own
verdict on the planted copy. A check may use its real verdict to choose where to plant: a plant
on an item that already fails is caught trivially and proves nothing (`lightmap-density` plants on
a placement whose real data passes).
A unit holds one item and the candidate plants to try, in order. `run_gate` runs the real checks
first and skips a unit whose item already has a real finding. Otherwise it accepts the first
candidate the check catches.

The candidates fault a real part, and that part's own shape can cancel the fault: a panel lifted
along its slot opens no gap. So a unit may also carry a **dummy** (`PlantUnit.dummy`): a small
specimen added to the copy with the fault built in by construction, judged by the same check with
the same lengths. It is tried last, only when no real candidate is caught. When the dummy is
caught the gate goes on and prints a coverage line that says the self-test was proved on a dummy
and not on that part: the substitute is never silent. A unit none of whose candidates is caught,
nor its dummy, is blind. `run_gate` still tries every unit, then raises `BlindCheck` once, with
the verdict and every blind item. A unit that does not apply says why
(`PlantUnit.not_applicable`), and the gate prints that reason as a coverage line.

A skipped unit proves nothing by itself. When every unit of a check was skipped and the findings
behind that are all allowed, no fault was planted and nothing fails the run. The gate then tries a
skipped unit's dummy. With no dummy it prints an `Unmeasured` line, so the run is `partial` and never
reads as proven. One tried unit is enough: a check proven on another item gets no line.

`Verdict.judged` says whether any check had a finding or a unit to try. The verdict of a run with
neither says only that no check applies: `gate` calls such a run `partial`, because it measured nothing.

A scoped run (`run_gate(..., scope=...)`, see `core.scope`) measures only the named pieces in
the checks marked `scope = "piece"` (`scope_of`): they judge each piece alone. Every other check
reads the whole scene and runs on it. The first coverage line is an `Unmeasured`, so a scoped run
is `partial`, never `passed`: a gate on the whole scene is the pass.

A rule can be named (`Finding.rule`, `Plant.rule`). Two rules of one check may report on one item,
so an item alone lets a sibling answer for a blind rule. A plant that names its rule is caught only
by a finding of that rule, is skipped only when that rule already reports the item, and proves only
that rule. The pattern for a check of several rules:

- a module constant for each rule (`FLOATS = "floats"`), and all of them in the check's `rules`;
- each `Finding` names one of them as its fourth field: a check that joins several faults in one
  detail gives one finding for each;
- `plants` gives, for each rule, a unit whose plants name it. Where the real part may not show the
  fault, the unit's `dummy` does: a small specimen with the fault built in;
- where the scene gives a rule nothing to judge, a not-applicable unit names the rule in
  `PlantUnit.rules`. When a line of the check's own coverage already ends with the same
  `(<reason>): <item>`, whatever word it starts with, the gate does not print it twice.

A listed rule that no unit stands for is not proven, so the gate says so in an `Unmeasured` line and
the run is `partial`. The same holds for a check that gives no unit at all, unless the scene holds
nothing for it: the table it reads (`Check.reads`) is empty, or its own coverage says why and it
measured no part. A check of one rule names none: any plant it catches proves it.

A plant can also name the samples it touched (`Plant.samples`, indexes into the clip's
samples). A check that works per sample measures just those; empty means every sample. Items
and samples are apart: items are what findings name, samples are how much of a clip to read.

Each check is timed in three phases: its real run, its coverage and its plants. `run_gate` reads
an injected clock around each and keeps the result in `Verdict.timings`; `emit_lines` prints one
`time:` line per check to stderr, after the coverage lines. A caller can pass `on_timing` to
hear each timing the moment its phase ends. Timing is recorded, never judged: no time passes or
fails a run. The gate command writes the log, not this module.

Output: coverage, time, allowed and failure lines to stderr, in that order so the failures are
the last lines above the status (`emit_lines`), then exactly one
stdout line (`passed`, `partial` or `failed: n`). Exit 0 passed, 1 failed or partial,
2 cannot start.

`partial` means a check could not measure something, so the run cannot vouch for the build:
a check marks such a coverage line `Unmeasured` (an item skipped for missing data, such as a
clip with no samples). Any one makes the run partial, whatever the findings.
A plain coverage line (a skip the spec allows, such as a keyed clip's targets) does not.

The coverage check needs to know which exported parts the other checks measured. A piece check
says so through the optional hook `measured(ctx) -> set[str]` (`Measures`). Its keys are
`scene.part_key(pack, piece, part)`: `<pack>:<piece> <part>`, the item of floaters and topology.
A check lists a part when it could judge it, not when it passed it: a part it leaves out by
design (a printed part for crossings, a leaf card for the limb checks), a piece of another recipe
kind and a piece with no geometry are not listed. A check that does not measure parts (a clip
check, a layout check) has no hook.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

from . import memo
from .errors import BlindCheck, ManifestError

if TYPE_CHECKING:
    from .allow import Allowlist
    from .scope import Scope


class Unmeasured(str):
    """A coverage line for an item a check could not measure for want of data. It reads and
    compares as the plain line; `run_gate` makes the run `partial` when it sees one."""

    __slots__ = ()


@dataclass(frozen=True)
class Finding:
    check: str
    item: str
    detail: str
    rule: str = ""
    """The rule of the check that reports it, for a check whose rules share an item. It is not in
    `line()`: an allow line and a pin name the check and the item."""

    def line(self) -> str:
        return f"{self.check} | {self.item} | {self.detail}"


@dataclass
class Plant:
    """A faulted copy of the context. The check must report a finding on `item`.

    A finding on any other item does not count, so a real fault elsewhere cannot hide a blind plant.
    `scope` names the items the meta-gate measures on the copy; it always holds `item`.
    `samples` names the sample indexes the fault touches; empty means every sample.
    `rule` names the rule that must report it (`Finding.rule`); empty means any rule of the check.
    """
    label: str
    item: str
    ctx: Any
    scope: frozenset[str] = frozenset()
    samples: frozenset[int] = frozenset()
    rule: str = ""

    def __post_init__(self) -> None:
        self.scope = frozenset(self.scope) | {self.item}
        self.samples = frozenset(self.samples)


@dataclass(frozen=True)
class PlantUnit:
    """One item to plant, with the candidate plants to try in order.

    The candidates are built from geometry only, never from the check's own verdict. The gate
    accepts the first candidate the check catches and stops; none caught is a `BlindCheck`.
    `dummy` is a plant on an added specimen, so its item is the specimen's own. The gate tries it
    only when no candidate is caught, and says so in a coverage line.
    `not_applicable` set means the item has no candidates: the gate prints the reason.
    `rules` names the rules a unit with no plant speaks for: those that do not apply, or those a
    unit that found nothing to plant on should have planted. A unit's plants name its rule instead.
    """
    item: str
    candidates: tuple[Plant, ...]
    not_applicable: str = ""
    dummy: Plant | None = None
    rules: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.not_applicable and (self.candidates or self.dummy):
            raise ValueError(f"{self.item}: a not-applicable unit holds no candidates")
        if self.rules and self._plants:
            raise ValueError(f"{self.item}: its plants name its rule, so `rules` must be empty")
        for plant in self.candidates:
            if plant.item != self.item:
                raise ValueError(f"{self.item}: candidate plants {plant.item}; a fault that "
                                 "shows on another item is the blindness the gate rules out")
        if len({plant.rule for plant in self._plants}) > 1:
            raise ValueError(f"{self.item}: its plants name different rules; one unit proves one")

    @property
    def _plants(self) -> tuple[Plant, ...]:
        return self.candidates if self.dummy is None else (*self.candidates, self.dummy)

    @property
    def rule(self) -> str:
        """The one rule its plants name; empty when they name none."""
        return next((plant.rule for plant in self._plants), "")

    @property
    def name(self) -> str:
        """The item, and the rule when the plants name one, for a coverage or a blind line."""
        return f"{self.item} ({self.rule} rule)" if self.rule else self.item


class Check(Protocol):
    """A check. `kinds` names the recipe kinds whose pieces it measures (`core.kinds`); a check
    that measures no piece's recipe, such as a clip check, holds the empty set. A check that
    measures parts may also define `measured` (see `Measures`)."""

    name: str
    kinds: frozenset[str]
    principle: str = ""
    """The physical or geometric fact the check stands on, in one sentence. Optional: the checks
    written earlier have none; a newer check must (a test fails one without)."""
    source: str = ""
    """Where the fact and its numbers come from: a link or a citation. Optional like `principle`."""
    scope: Literal["piece", "scene", "split"] = "scene"
    """How a scoped run treats the check (`scope_of`). Optional: the default is `scene`."""

    rules: tuple[str, ...] = ()
    """Every rule its findings name (`Finding.rule`). A check of one rule has none. A rule no unit
    stood for makes the run `partial`, so an untested rule is never a silent pass."""

    reads: str = ""
    """The field of the scene that holds all it judges (`clips`, `rigs`, `bake`, `materials`). When
    that is empty the check has nothing to judge, and need not say so. Optional."""

    def plants(self, ctx: Any) -> Iterable[PlantUnit]:
        """The plant units, from geometry only."""
        ...
    def run(self, ctx: Any, only: Collection[str] | None = None,
            samples: frozenset[int] = frozenset()) -> list[Finding]:
        """The findings. With `only`, measure just the items it names; None measures every item.

        With `samples`, a check that works per sample measures just those sample indexes; empty
        means every sample. A check with no per-sample work accepts the keyword and ignores it.
        """
        ...
    def coverage(self, ctx: Any) -> list[str]:
        """Lines naming what was skipped; a line for missing data is an `Unmeasured`."""
        ...


def scope_of(check: Any) -> Literal["piece", "scene", "split"]:
    """How a scoped run treats a check. `piece`: it judges each piece alone, so a scoped run
    measures only the named pieces. `scene` (the default): it reads the whole scene. `split`:
    coverage, which reads the whole scene but must not report a dropped piece as unmeasured."""
    return getattr(check, "scope", "scene")


@runtime_checkable
class Measures(Protocol):
    """The optional hook of a check that measures parts: the part keys it measured in `ctx`."""

    def measured(self, ctx: Any) -> set[str]: ...


@dataclass(frozen=True)
class Timing:
    """Seconds one phase of one check took: its real run, its coverage or its plants."""
    check: str
    phase: Literal["real", "coverage", "plants"]
    seconds: float


@dataclass
class Verdict:
    status: Literal["passed", "partial", "failed"]
    failed: int
    lines: list[str]
    coverage: list[str]
    allowed: list[str] = field(default_factory=list)
    timings: list[Timing] = field(default_factory=list)
    judged: bool = True  # whether any check had a finding or a unit to try

    def __post_init__(self) -> None:
        if self.status == "passed" and self.failed:
            raise ValueError(f"a verdict with {self.failed} finding(s) is not `passed`")


EXIT = {"passed": 0, "failed": 1, "partial": 1}


def run_gate(checks: list[Check], ctx: Any, allow: Allowlist | None,
             clock: Callable[[], float] = time.perf_counter, *,
             scope: Scope | None = None,
             on_timing: Callable[[Timing], None] | None = None) -> Verdict:
    """Run the real checks, then every plant unit. A unit whose item already has a real finding
    is skipped; a check whose units were all skipped behind allowed findings is proved on a dummy or
    reads `Unmeasured`. Every other unit is tried; when any is blind (none of its candidates is caught, nor its
    dummy), the run raises one `BlindCheck` that lists them all and carries the verdict the run would have had.
    With `scope`, each `piece` check runs its real run, coverage and plants on `scope.scene(ctx)`,
    built once; every other check runs on `ctx`. `scope.line()` leads the coverage, so the run is
    `partial`. The allowlist hears every check as having run, but a line whose pattern matches a
    `piece` or `split` check is never judged stale, because the full run may use it.
    `Verdict.timings` holds the real, coverage and plants seconds of each check, read from
    `clock`. `on_timing` hears each `Timing` the moment its phase ends, in the order of
    `Verdict.timings`, so a run that stops keeps the phases that ended.
    The whole run is one `memo.session()`: checks share repeated work and nothing outlives it."""
    with memo.session():
        return _run_gate(checks, ctx, allow, clock, scope=scope, on_timing=on_timing)


def _run_gate(checks: list[Check], ctx: Any, allow: Allowlist | None,
              clock: Callable[[], float], *, scope: Scope | None,
              on_timing: Callable[[Timing], None] | None) -> Verdict:
    if not checks:
        return Verdict("partial", 0, ["no checks ran"], [])
    timings: list[Timing] = []

    def timed(check: Check, phase: str, start: float) -> None:
        timing = Timing(check.name, phase, clock() - start)
        timings.append(timing)
        if on_timing is not None:
            on_timing(timing)

    scoped = scope.scene(ctx) if scope is not None else ctx

    def seen(check: Check) -> Any:
        return scoped if scope_of(check) == "piece" else ctx

    real = {}
    for check in checks:
        start = clock()
        real[id(check)] = check.run(seen(check))
        timed(check, "real", start)
    findings = [f for check in checks for f in real[id(check)]]
    allowed: list[str] = []
    if allow is not None:
        findings, allowed_pairs = allow.apply(findings)
        allowed = [f"allowed: {f.line()} (reason: {reason})" for f, reason in allowed_pairs]
    standing = {(f.check, f.item) for f in findings}  # the findings that fail the run
    coverage: list[str] = [scope.line()] if scope is not None else []
    blind: list[str] = []
    judged = bool(findings or allowed)
    for check in checks:
        start = clock()
        said = list(check.coverage(seen(check)))
        coverage.extend(said)
        timed(check, "coverage", start)
        reported = {(f.item, rule) for f in real[id(check)] for rule in (f.rule, "")}
        caught = _Catcher(check)
        named: set[str] = set()  # the rules some unit stands for
        proven: set[str] = set()
        skipped: dict[str, list[PlantUnit]] = {}  # by rule
        start = clock()
        units = list(check.plants(seen(check)))
        judged = judged or any(not unit.not_applicable for unit in units)
        for unit in units:
            named |= {unit.rule, *unit.rules}
            if unit.not_applicable:
                why = f"({unit.not_applicable}): {unit.item}"
                # the check's own coverage may say it already, as `skipped` or `not judged`
                if not any(line.startswith(f"{check.name}: ") and line.endswith(f" {why}")
                           for line in coverage):
                    coverage.append(f"{check.name}: not applicable {why}")
                continue
            if (unit.item, unit.rule) in reported:
                skipped.setdefault(unit.rule, []).append(unit)
            elif any(caught(p) for p in unit.candidates):
                proven.add(unit.rule)
            elif unit.dummy is not None and caught(unit.dummy):
                line = (f"{check.name}: self-test proved on a dummy, not on this part (no fault "
                        f"planted on the part itself showed): {unit.name}")
                if line not in coverage:  # two units can share an item
                    coverage.append(line)
                proven.add(unit.rule)
            else:
                blind.append(f"{check.name}: {unit.name}")
        # A finding that is not allowed fails the run, so only allowed ones can leave a check that
        # was never tried behind a pass.
        for rule, behind in skipped.items():
            if rule not in proven and not any((check.name, u.item) in standing for u in behind):
                _prove_skipped(check, caught, behind, coverage, blind)
        bare = [rule for rule in getattr(check, "rules", ()) if rule not in named]
        if units and bare:
            coverage.append(Unmeasured(f"{check.name}: no fault planted for these rules, so a blind "
                                       f"one would not show: {', '.join(bare)}"))
        elif not units and _should_plant(check, seen(check), said):
            coverage.append(Unmeasured(f"{check.name}: no fault planted and no reason given, so a "
                                       "blind check would not show"))
        timed(check, "plants", start)
    if allow is not None:
        spared = [check.name for check in checks
                  if scope is not None and scope_of(check) != "scene"]
        findings = findings + allow.problems(ran=[check.name for check in checks], spared=spared)
    unmeasured = any(isinstance(line, Unmeasured) for line in coverage)
    status = "partial" if unmeasured else "failed" if findings else "passed"
    verdict = Verdict(status, len(findings), [f.line() for f in findings], coverage, allowed,
                      timings, judged)
    if blind:
        raise BlindCheck("; ".join(blind), verdict=verdict, blind=tuple(blind))
    return verdict


def _should_plant(check: Check, ctx: Any, said: list[str]) -> bool:
    """Whether a check that gave no unit owes one: the scene holds what it reads, and it measured
    a part or did not say why it judged nothing."""
    table = getattr(check, "reads", "")
    if table and not getattr(ctx, table):
        return False
    return not said or (isinstance(check, Measures) and bool(check.measured(ctx)))


def _prove_skipped(check: Check, caught: _Catcher, skipped: list[PlantUnit], coverage: list[str],
                   blind: list[str]) -> None:
    """The proof of a check (or of one rule of it) none of whose units was tried, because each unit's item already has an
    allowed finding. A dummy still shows that the check can see its fault. With none to try, the
    check's catch is not shown, and an `Unmeasured` line says so."""
    unit = next((u for u in skipped if u.dummy is not None), None)
    if unit is None:
        items = ", ".join(dict.fromkeys(u.name for u in skipped))
        coverage.append(Unmeasured(f"{check.name}: self-test not run (every part it could plant on "
                                   f"already has an allowed finding): {items}"))
    elif caught(unit.dummy):
        coverage.append(f"{check.name}: self-test proved on a dummy, not on this part (it already "
                        f"has an allowed finding): {unit.name}")
    else:
        blind.append(f"{check.name}: {unit.name}")


def catches(check: Check, plant: Plant) -> bool:
    """Whether the check catches the plant, by the gate's own rule: run on the planted copy over the
    plant's scope and samples, it reports the plant's rule on the plant's item."""
    return _Catcher(check)(plant)


class _Catcher:
    """`catches` for one check and many plants. The last copy's findings are kept, so that units of several
    rules that share one planted copy measure it once."""

    def __init__(self, check: Check) -> None:
        self._check = check
        self._last: tuple[Plant, list[Finding]] | None = None

    def __call__(self, plant: Plant) -> bool:
        if self._last is None or not (
                self._last[0].ctx is plant.ctx and self._last[0].scope == plant.scope
                and self._last[0].samples == plant.samples):
            self._last = (plant, self._check.run(plant.ctx, only=plant.scope,
                                                 samples=plant.samples))
        return any(f.item == plant.item and plant.rule in ("", f.rule) for f in self._last[1])


def emit_lines(verdict: Verdict) -> None:
    """Print the stderr lines: coverage, time, allowed, then failures, so failures are last."""
    for line in verdict.coverage:
        print(f"coverage: {line}", file=sys.stderr)
    seconds = {(t.check, t.phase): t.seconds for t in verdict.timings}
    for name in dict.fromkeys(t.check for t in verdict.timings):
        phases = " | ".join(f"{phase} {seconds[name, phase]:.1f} s"
                            for phase in ("real", "coverage", "plants"))
        print(f"time: {name} | {phases}", file=sys.stderr)
    for line in verdict.allowed:
        print(line, file=sys.stderr)
    for line in verdict.lines:
        print(line, file=sys.stderr)


def emit(verdict: Verdict) -> int:
    """Print the stderr lines (`emit_lines`) and one status line to stdout."""
    emit_lines(verdict)
    print(f"failed: {verdict.failed}" if verdict.status == "failed" else verdict.status)
    return EXIT[verdict.status]


def exit_code_for(exc: BaseException) -> int:
    """Exit code for an error that stops the run before a verdict: 2, cannot start."""
    if isinstance(exc, (ManifestError, BlindCheck)):
        return 2
    raise exc
