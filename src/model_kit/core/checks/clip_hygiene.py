"""Check clip-hygiene: six rules on a clip's samples.

Items are `<clip> floor`, `<clip> slide <support>`, `<clip> drift <support>`,
`<clip> stand <support>`, `<clip> pop` and `<clip> prop <prop id>`, so one allow line covers a whole clip and rule. A finding carries the worst
excess over the clip. The body's feet are the rig's `supports` (`core.supports`), never a guess from
the top bone. A support has a radius `r` (a chain's effector radius, or its own footprint: see
`core.supports`). The floor rule and the pop rule use `base`, the smallest radius over the rig's
chains and supports (the strictest, as pose overlap takes it for its skin); slide and stand use the
support's own, and drift half the breadth of its footprint, chain or not. The length factors are reference lengths over the mitt radius, so on the
reference rig they give those lengths back.

- **floor**: no body vertex of any sampled part under y 0 of the clip's world, less
  `FLOOR_OF_EFFECTOR` times `base`.
- **slide**: a clip's supports do not slide while it stands. A standing sample is one outside the
  clip's seat windows (`seat_windows`: the `seat_when` windows, the whole clip when there are
  none); a clip with no `seat` stands at every sample. Only pairs of consecutive samples that both
  stand are measured. A support is planted at a standing sample when its lowest point is within
  `FLOOR_OF_EFFECTOR` times its `r` of y 0, and each of its points that low is on the floor. Friction
  holds a planted foot, so between two planted samples some place of the patch that is on the
  floor at both stays where it is: the heel or the toe of a foot that rocks or rolls, the ball of
  one that pivots. The slide is the travel across the floor (x and z) of the place that moves
  least, and it may be at most `SLIDE_OF_EFFECTOR` times `r`. The place may lie between the mesh's
  points, so the answer does not hang on how the sole is cut: a patch that moves as one flat body
  carries a mix of its points by the same mix of their steps, so the slide is the distance from no
  step at all to the convex hull of the points' steps. A foot that turns about a place inside its own
  patch, its middle too, is therefore no slide, nor is a small slide made in the same step as a
  turn about such a place. Points that do not move as one flat body, to within the slide limit (the
  two feet of one support, a heel and a toe that part), have no place between them: there the point
  that moves least is read. A pair with no point on the floor at both samples (a roll faster than the
  samples) shows neither a slide nor its absence, so it is `Unmeasured`: sample the clip finer.
- **drift**: the same friction holds a planted foot for as long as it is planted, so a slide made
  slowly is a slide too. While a support stays planted, the drift is the sum of its steps, each the
  step across the floor that the slide rule reads (the place that moves least), and the furthest
  apart that sum ever gets within one unbroken planted run may be at most `DRIFT_OF_EFFECTOR` times
  half the breadth of the support's footprint. A leg chain's radius is a reach along the bone, about
  3 times that, and would let an adult's foot glide 5 cm. A foot that stands, rocks, rolls or pivots
  adds nothing to it. The sum does not hang on how finely the clip is sampled, as one step does. A
  run ends when the support leaves the floor (the stand rule's band), at a seated sample, at a pair
  with no point on the floor at both samples, and at a step the slide rule reports, so one jump is
  one finding. Only travel with the support down counts, within `SKIN_OF_EFFECTOR` of half its
  footprint's breadth of its lowest height in the run, so what a low step travels in the air is no
  drift. In a `loop` clip a run that reaches the last sample goes on from the loop's start.
  What it does not find: a slide made while the foot also turns, step by step, about places in or near
  its own patch, for each step alone could be a pivot; and a foot that slides a little above the
  floor or bounces as it goes, which the stand rule finds past its band, outside a `lifts` window. What it can find wrongly: a foot that
  comes down or leaves at full travel speed, with no slowing, on a clip sampled finely (from about
  60 samples a second on an adult's foot), whose last millimetres of air count.
- A clip that walks on the spot moves its planted feet backwards on purpose: the game moves the body.
  It says so with `on_the_spot`, whose `velocity` is how the game moves the body. The slide and
  drift rules then read each foot where the game shows it, so a foot that keeps pace with that
  velocity stands still, and one that does not is found. A coverage line gives the velocity: a wrong
  one can hide a slide at just that speed.
- **stand**: gravity loads a standing body's supports, so one off the ground is held up by effort
  and lifts only on purpose. In a `stand` clip, at each sample
  outside the support's `lifts` windows (a step, a hop, with a why), the support's lowest point is
  at most `SKIN_OF_EFFECTOR` times its `r` above y 0: a loaded sole touches the floor, and the only
  slack is mesh noise, the overlap check's skin budget. The planted-foot band of the slide rule
  would miss a 0.006-unit lift (about 8 mm at 0.747 units per metre).
- **pop**: a `loop` clip's last sample matches the sample at `loop_from` (the first, with none)
  within `POP_OF_EFFECTOR` times `base`, at every body vertex.
- **prop**: the clip uses a carried prop only while it is shown, inside its `show_frames`
  windows. The samples hold no show flag (a player may hide a prop by visibility, and the kit
  writes every prop pose at every sample), so the rule reads what the clip asks of the prop. A
  sample uses the prop when a clip hold names it (its `ref` is on the prop, or its `who` is the
  prop), a target names it (its `ref` is on the prop, or it is the target's `tool`), or the body sits on
  it (the clip's `seat` is on the prop): a hold at the samples of its `when` windows, a target at
  the sample nearest its `key`, a seat at the samples of its seat windows. Every using sample
  must lie in a show window. Being shown while unused is not a finding.

The floor, slide, drift and pop rules are judged only as they will be seen (a design call of this kit),
by the `view` of the rig's piece. A finding whose measured size (the depth under y 0, the travel
of the planted foot, the jump of the loop) is smaller than one arcminute at `view.nearest_m`
(`sight.seen_floor`) is dropped and counted in a coverage line per piece. The limits do not
move, and the stand and prop rules are not touched: stand is gravity and prop is a flag, neither a
length the eye measures. The rules read no faces, so a side the view lists as `hidden` changes
nothing here. A piece with no `view` is judged as before, with no floor and no line.

Plants, one unit per measured item, built from the clip's samples and manifest alone (never from a
rule's verdict): sink one body vertex `CALIBRATION_FAIL` floor tolerances under y 0; slide one
planted support sample by `CALIBRATION_FAIL` slide tolerances (away from the slide it already has),
or, for a support that turns so fast that this leaves a place still, set it down as it stood a
sample before and slide that; creep a support evenly over its longest planted run, by
`CALIBRATION_FAIL` drift tolerances in all, or less in a short run, each step too short for the slide
rule (or, where it
turns or moves as it stands, hold it still for that run and creep that);
lift one support by `CALIBRATION_FAIL` times its stand band at its first judged sample (a support
sunk too far for that is set that high above the floor instead); move one vertex of the last sample
`CALIBRATION_FAIL` pop tolerances from its start (away from where it is); narrow the prop's show
windows so one using sample falls outside (or drop them all). A unit holds the faults to try, at
the middle, first and last sample, and the gate keeps the first the rule catches. Under a view the
floor, slide, drift and pop plants move by `CALIBRATION_FAIL` times the larger of the tolerance and the
seen floor, so they stay visible. Each unit has a dummy: the same fault on a still copy of the clip
under a new name. An item that already fails is skipped by the gate, and when that finding is
allowed, the dummy shows that the rule still works. A fault no
candidate makes fail stops the run (`BlindCheck`).

Coverage. A rule with nothing to measure in a clip is a plain `not applicable` line: no loop, no
props, a clip seated at every sample for the slide rule, a rig that names no supports, a support
never planted in two consecutive samples (slide), or not in more than two where the slide limit is
no larger than the drift limit (drift: the slide rule reads that one step), a clip whose posture is not `stand` (stand), a support
lifted at every sample, a prop no hold, target, tool or seat uses, a loop that starts at its last
sample (its seam has no jump). Missing data is `Unmeasured`: a clip
with no samples or no rig, no body shells (floor, pop), no radius to measure by (no chain and no
support to size it), a support with no footprint at rest (drift), a support with no sampled points or with a planted pair that has no point on
the floor at both samples, and, for the stand rule, a clip with no
posture or a `stand` clip on a rig that names no supports.

The check measures clips, not a recipe, so `kinds` is empty.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Collection, Iterator
from dataclasses import dataclass
from functools import partial
from itertools import pairwise

import numpy as np

from model_kit.core.checks.entries import Gap, first_middle_last, unit
from model_kit.core.checks.pieces import Sight, free_name, sight_of, under_floor_line
from model_kit.core.errors import Unmeasurable
from model_kit.core.manifest import Clip, Ref, RigSpec, anchor, seat_windows
from model_kit.core.metagate import Finding, PlantUnit, Unmeasured
from model_kit.core.scene import ClipSamples, RigRest, SceneCtx, due, rig_spec, with_clip_copy
from model_kit.core.strips import convex_hull
from model_kit.core.supports import body_radius, footprint_radius, support_radius
from model_kit.core.targets import sample_at
from model_kit.core.tolerances import (
    CALIBRATION_FAIL,
    DRIFT_OF_EFFECTOR,
    FLOOR_OF_EFFECTOR,
    POP_OF_EFFECTOR,
    SKIN_OF_EFFECTOR,
    SLIDE_OF_EFFECTOR,
)

NAME = "clip-hygiene"
FLOOR, SLIDE, DRIFT, STAND, POP, PROP = "floor", "slide", "drift", "stand", "pop", "prop"
RIGHT = np.array([1.0, 0.0, 0.0])  # the way a plant moves when there is no better direction


@dataclass(eq=False)
class _Clip:
    ctx: SceneCtx
    clip: Clip
    samples: ClipSamples
    spec: RigSpec
    # The smallest radius over the rig's chains and supports, None for a rig with neither.
    base: float | None
    radii: dict[str, float]  # support -> its own radius
    unsized: dict[str, str]  # support -> why it has no radius (a support with no footprint)
    prints: dict[str, float]  # support -> half the breadth of its own footprint, for the drift rule
    unprinted: dict[str, str]  # support -> why it has no footprint to measure
    # How the rig's piece will be seen, or None when it declares no `view`. It is shared by every
    # clip of the rig, and keeps the tally of what the floor dropped.
    sight: Sight | None = None
    # Support -> what `_planted` read: the slide and the drift rule read the same steps.
    read: dict[str, tuple[dict[int, np.ndarray], list[int]]] = dataclasses.field(
        default_factory=dict)

    @property
    def floor(self) -> float:
        return FLOOR_OF_EFFECTOR * self.base

    def planted_within(self, group: str) -> float:
        """How high a support's lowest point may be and count as planted: its own floor limit."""
        return FLOOR_OF_EFFECTOR * self.radii[group]

    def band(self, group: str) -> float:
        """How high a standing support's lowest point may be: the skin budget of its own radius."""
        return SKIN_OF_EFFECTOR * self.radii[group]

    def seen_as(self, tolerance: float) -> float:
        """The size a travel must pass to be a finding: the tolerance, or the seen floor if larger."""
        return max(tolerance, 0.0 if self.sight is None else self.sight.floor)

    def lifted(self, group: str) -> np.ndarray:
        """Per sample: True inside a window where the clip lets this support leave the floor."""
        mask = np.zeros(len(self.samples.times), dtype=bool)
        for lift in self.clip.lifts:
            if lift.support == group:
                mask[due(self.samples.times, lift.when)] = True
        return mask

    def standing(self) -> np.ndarray:
        """Per sample: True when the clip stands there, outside its seat windows."""
        mask = np.ones(len(self.samples.times), dtype=bool)
        if self.clip.seat is not None:
            mask[due(self.samples.times, seat_windows(self.clip))] = False
        return mask

    def carried(self) -> np.ndarray:
        """Per sample: how far the game has moved the body by then (S, 3), for a clip that walks
        on the spot; 0 for any other clip."""
        out = np.zeros((len(self.samples.times), 3))
        if self.clip.on_the_spot is not None:
            out[:, [0, 2]] = (self.samples.times[:, None] / self.clip.fps
                              * np.array(self.clip.on_the_spot.velocity))
        return out

    def body(self) -> np.ndarray:
        """Every body vertex of every sample: (S, V, 3)."""
        return np.concatenate([np.asarray(a, dtype=float) for a in self.samples.shells.values()],
                              axis=1)


def _sight(ctx: SceneCtx, key: str) -> Sight | None:
    """The sight of the piece that a rig key names: its floor, from its `view`."""
    pack_name, _, name = key.partition(":")
    pack = ctx.packs[pack_name]
    return sight_of(pack.pieces[name], pack.units_per_metre)


def _prepare(ctx: SceneCtx, clip: Clip, sights: dict[str, Sight | None]) -> _Clip | Unmeasured:
    samples = ctx.samples.get(clip.name)
    if samples is None:
        return Unmeasured(f"{NAME}: skipped (no samples): {clip.name}")
    if clip.name not in ctx.rig_of_clip:
        return Unmeasured(f"{NAME}: skipped (no rig): {clip.name}")
    spec = rig_spec(ctx, clip.name)
    rest: RigRest | None = ctx.rests.get(ctx.rig_of_clip[clip.name])
    radii: dict[str, float] = {}
    unsized: dict[str, str] = {}
    prints: dict[str, float] = {}
    unprinted: dict[str, str] = {}
    for group in spec.supports:
        for read, sizes, lost in ((support_radius, radii, unsized),
                                  (footprint_radius, prints, unprinted)):
            try:
                sizes[group] = read(spec, rest, group)
            except Unmeasurable as err:
                lost[group] = str(err)
    key = ctx.rig_of_clip[clip.name]
    if key not in sights:
        sights[key] = _sight(ctx, key)
    return _Clip(ctx, clip, samples, spec, body_radius(spec, rest, radii), radii, unsized,
                 prints, unprinted, sights[key])


def _ids(c: _Clip, samples: frozenset[int]) -> list[int]:
    return [s for s in range(len(c.samples.times)) if not samples or s in samples]


def _seen(c: _Clip, item: str, size: float) -> bool:
    """Whether a finding of this measured size is one a viewer could see. Under a `view`, a size
    smaller than one arcminute at its nearest distance is dropped and tallied; with no `view`,
    every finding is kept."""
    if c.sight is None:
        return True
    if size < c.sight.floor:
        c.sight.under.add(item)
        return False
    c.sight.shown.add(item)
    return True


def _push(c: _Clip, tolerance: float) -> float:
    """How far a plant moves a body to break a rule: `CALIBRATION_FAIL` times the larger of the
    rule's tolerance and the seen floor, so the fault is a finding under a view too."""
    return CALIBRATION_FAIL * c.seen_as(tolerance)


# --- the rules: what each measures -----------------------------------------------------------------
# A rule reads a prepared clip and returns its worst finding for one item (or None). A
# `gap` says first why the item cannot be measured, or None when it can.


def _body_gap(c: _Clip) -> str | None:
    """Why no body vertex can be measured (the floor and pop rules), or None when one can."""
    if not c.samples.shells:
        return "no body shells"
    return "no radius to measure by" if c.base is None else None


def _floor(c: _Clip, ids: list[int]) -> Finding | None:
    body = c.body()
    low = body[:, :, 1].min(axis=1)
    worst = None
    for s in ids:
        if -low[s] > c.floor and (worst is None or low[s] < low[worst]):
            worst = s
    if worst is None or not _seen(c, f"{c.clip.name} floor", float(-low[worst])):
        return None
    return Finding(NAME, f"{c.clip.name} floor",
                   f"lowest body vertex y {low[worst]:.4f}, under the floor limit "
                   f"{-c.floor:.4f} at frame {c.samples.times[worst]:g}", FLOOR)


def _one_body(before: np.ndarray, after: np.ndarray, give: float) -> bool:
    """Whether one flat turn and shift carries the points (n, 2) to within `give` of where they went."""
    was, now = ((p - p.mean(axis=0)) @ (1.0, 1j) for p in (before, after))
    turn = (was.conj() * now).sum()
    return bool(np.abs(now - was * (turn / abs(turn) if turn else 1.0)).max() <= give)


def _least_step(before: np.ndarray, after: np.ndarray, give: float) -> np.ndarray:
    """The shortest step (x, 0, z) across the floor of any place of a patch whose points (n, 3) move
    from `before` to `after`: for a patch that moves as one flat body, to within `give`, the point
    nearest 0 of the convex hull of the steps, and for any other the step of the point that moves least."""
    before, after = before[:, [0, 2]], after[:, [0, 2]]
    steps = after - before
    if not _one_body(before, after, give):
        x, z = steps[np.argmin((steps * steps).sum(axis=1))]
        return np.array([x, 0.0, z])
    ring = convex_hull(steps)
    edge = np.roll(ring, -1, axis=0) - ring
    if len(ring) > 2 and (edge[:, 0] * ring[:, 1] <= edge[:, 1] * ring[:, 0]).all():
        return np.zeros(3)  # 0 is inside: left of every edge of a counter-clockwise ring
    long = (edge * edge).sum(axis=1)
    t = np.clip(-(ring * edge).sum(axis=1) / np.where(long > 0, long, 1.0), 0.0, 1.0)
    near = ring + t[:, None] * edge
    x, z = near[np.argmin((near * near).sum(axis=1))]
    return np.array([x, 0.0, z])


def _planted(c: _Clip, group: str) -> tuple[dict[int, np.ndarray], list[int]]:
    """({s: the step across the floor of the place that moves least, of the patch on the floor at
    both samples of the pair (s - 1, s)}, the pairs planted at both samples with no such patch).
    Only pairs that stand at both samples. Read once per clip and support."""
    if group in c.read:
        return c.read[group]
    pts = np.asarray(c.samples.groups[group], dtype=float)
    down = (pts[:, :, 1] <= c.planted_within(group)) & c.standing()[:, None]
    if c.clip.on_the_spot is not None:  # where the game shows the foot; its height stays
        pts = pts + c.carried()[:, None]
    give = SLIDE_OF_EFFECTOR * c.radii[group]  # less than this is no slide: the give of a skin
    steps: dict[int, np.ndarray] = {}
    rolled: list[int] = []
    for s in range(1, len(pts)):
        if not (down[s].any() and down[s - 1].any()):
            continue
        both = down[s] & down[s - 1]
        if not both.any():
            rolled.append(s)
            continue
        steps[s] = _least_step(pts[s - 1, both], pts[s, both], give)
    c.read[group] = steps, rolled
    return steps, rolled


def _slide(c: _Clip, group: str, ids: list[int]) -> Finding | None:
    steps, _ = _planted(c, group)
    tol = SLIDE_OF_EFFECTOR * c.radii[group]
    keep = set(ids)
    worst = None
    for s, step in steps.items():
        if s not in keep and s - 1 not in keep:
            continue
        d = float(np.linalg.norm(step))
        if d > tol and (worst is None or d > worst[0]):
            worst = (d, s)
    if worst is None or not _seen(c, f"{c.clip.name} slide {group}", worst[0]):
        return None
    d, s = worst
    t = c.samples.times
    return Finding(NAME, f"{c.clip.name} slide {group}",
                   f"planted support moved {d:.4f} between frames {t[s - 1]:g} and {t[s]:g}, "
                   f"over the allowed {tol:.4f}", SLIDE)


def _runs(c: _Clip, group: str) -> list[tuple[int, np.ndarray]]:
    """Each unbroken planted run of a support: its first sample, and where the support has
    drifted to at each of its samples (n, 2), from 0. A step the slide rule reports ends a run, and
    so does a sample over the stand rule's `band`, where the support has left the floor.

    Only travel with the support down counts: at both samples of the step within the skin budget of
    its own footprint of its lowest height in the run (of the floor, when it sinks). What a foot
    travels in the air on its way to and from the floor, or in a step low enough to count as planted, is
    no drift. A run is cut back to its first and last sample that is down."""
    steps, _ = _planted(c, group)
    slides = c.seen_as(SLIDE_OF_EFFECTOR * c.radii[group])
    low = np.asarray(c.samples.groups[group], dtype=float)[:, :, 1].min(axis=1)
    on = low <= c.band(group)
    pairs = [s for s in sorted(steps)
             if on[s - 1] and on[s] and float(np.linalg.norm(steps[s])) <= slides]
    found: list[tuple[int, np.ndarray]] = []
    for run in np.split(np.array(pairs, dtype=int), np.nonzero(np.diff(pairs) > 1)[0] + 1):
        if not len(run):
            continue
        high = low[run[0] - 1:run[-1] + 1]
        down = high <= max(float(high.min()), 0.0) + SKIN_OF_EFFECTOR * c.prints[group]
        went = np.array([steps[s][[0, 2]] for s in run]) * (down[1:] & down[:-1])[:, None]
        path = np.concatenate([np.zeros((1, 2)), np.cumsum(went, axis=0)])
        first, *_, last = at if len(at := np.nonzero(down)[0]) > 1 else (0, 0)
        if last > first:
            found.append((int(run[0]) - 1 + int(first), path[first:last + 1] - path[first]))
    return found


def _plants(c: _Clip, group: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """The planted runs as the clip plays, each as its samples and its path. The last sample of a
    `loop` clip is its start again, so a run that reaches it goes on in the one planted there."""
    runs = [(np.arange(first, first + len(path)), path) for first, path in _runs(c, group)]
    if not c.clip.loop:
        return runs
    start, end = _loop_sample(c), len(c.samples.times) - 1
    before = [run for run in runs if run[0][-1] == end]
    after = [(ids[ids >= start], path[ids >= start]) for ids, path in runs
             if ids[0] <= start < ids[-1]]
    return runs + [(np.concatenate([a, b[1:]]), np.concatenate([p, p[-1] + q[1:] - q[0]]))
                   for a, p in before for b, q in after]


def _furthest(path: np.ndarray) -> tuple[float, int, int]:
    """(distance, a, b): the two places of `path` (n, 2) furthest apart, a before b, as close in
    time as the path has them."""
    ring = convex_hull(path)
    gaps = np.linalg.norm(ring[:, None] - ring[None], axis=2)
    i, j = np.unravel_index(np.argmax(gaps), gaps.shape)
    at_i, at_j = (np.nonzero((path == ring[k]).all(axis=1))[0] for k in (i, j))
    after = np.searchsorted(at_j, at_i)  # the nearest of `at_j` is the one after or the one before
    pairs = np.concatenate([np.stack([at_i, at_j[np.clip(k, 0, len(at_j) - 1)]], axis=1)
                            for k in (after - 1, after)])
    a, b = sorted(pairs[np.argmin(np.abs(pairs[:, 0] - pairs[:, 1]))].tolist())
    return float(gaps[i, j]), a, b


def _drift(c: _Clip, group: str, ids: list[int]) -> Finding | None:
    """The furthest drift of a planted run. One made in a single step over the slide limit is the
    slide rule's to judge."""
    tol = DRIFT_OF_EFFECTOR * c.prints[group]
    slide = SLIDE_OF_EFFECTOR * c.radii[group]
    worst = None
    for at, path in _plants(c, group):
        if not np.isin(at, ids).any():
            continue
        d, a, b = _furthest(path)
        if b == a + 1 and d > slide:
            continue
        if d > tol and (worst is None or d > worst[0]):
            worst = (d, at[a], at[b], bool((np.diff(at[a:b + 1]) < 1).any()))
    if worst is None or not _seen(c, f"{c.clip.name} drift {group}", worst[0]):
        return None
    d, a, b, looped = worst
    t = c.samples.times
    until = f"{t[b]:g}{' of the next loop' if looped else ''}"
    return Finding(NAME, f"{c.clip.name} drift {group}",
                   f"planted support drifted {d:.4f} between frames {t[a]:g} and {until} without "
                   f"leaving the floor, over the allowed {tol:.4f}", DRIFT)


def _creep(c: _Clip, group: str, steps: int) -> float | None:
    """How far a plant creeps a support over a planted run of so many steps: `CALIBRATION_FAIL` times
    what the drift rule lets pass, or, in a run too short for that, halfway from there to all that the
    slide rule lets pass. None when the slide rule lets no more pass than this rule does."""
    drift = c.seen_as(DRIFT_OF_EFFECTOR * c.prints[group])
    slides = steps * c.seen_as(SLIDE_OF_EFFECTOR * c.radii[group])
    return min(CALIBRATION_FAIL * drift, (drift + slides) / 2) if slides > drift else None


def _judged(c: _Clip, group: str) -> list[int]:
    """The samples the stand rule judges for a support: those outside its lift windows."""
    return np.nonzero(~c.lifted(group))[0].tolist()


def _stand(c: _Clip, group: str, ids: list[int]) -> Finding | None:
    low = np.asarray(c.samples.groups[group], dtype=float)[:, :, 1].min(axis=1)
    band = c.band(group)
    keep = set(ids)
    worst = None
    for s in _judged(c, group):
        if s in keep and low[s] > band and (worst is None or low[s] > low[worst]):
            worst = s
    if worst is None:
        return None
    return Finding(NAME, f"{c.clip.name} stand {group}",
                   f"lowest point of {group} is {low[worst]:.4f} above the floor at frame "
                   f"{c.samples.times[worst]:g}, over the allowed {band:.4f}, and no lift names "
                   "that frame", STAND)


def _loop_sample(c: _Clip) -> int:
    return sample_at(c.samples, c.clip.frames[0] if c.clip.loop_from is None else c.clip.loop_from)


def _pop(c: _Clip, ids: list[int]) -> Finding | None:
    last, first = len(c.samples.times) - 1, _loop_sample(c)
    if last not in ids and first not in ids:
        return None
    body = c.body()
    d = float(np.linalg.norm(body[last] - body[first], axis=1).max())
    tol = POP_OF_EFFECTOR * c.base
    if d <= tol or not _seen(c, f"{c.clip.name} pop", d):
        return None
    t = c.samples.times
    start = "its first sample" if c.clip.loop_from is None else f"loop_from {c.clip.loop_from}"
    return Finding(NAME, f"{c.clip.name} pop",
                   f"the last sample (frame {t[last]:g}) is {d:.4f} from {start} (frame "
                   f"{t[first]:g}), over the allowed {tol:.4f}", POP)


def _on_prop(c: _Clip, ref: Ref, prop_id: str) -> bool:
    return (not ref.is_bone
            and anchor(c.ctx.packs, ref, clip=c.clip).placed_by == f"prop:{prop_id}")


def _uses(c: _Clip, prop_id: str) -> list[int]:
    """The samples where a hold, a target, a tool or the seat of the clip is on the prop."""
    used: set[int] = set()
    prop, seat = c.clip.props[prop_id], c.clip.seat
    if (seat is not None and (seat.pack, seat.piece) == (prop.pack, prop.piece)
            and _on_prop(c, seat, prop_id)):
        used |= set(due(c.samples.times, seat_windows(c.clip)).tolist())
    for hold in c.clip.holds:
        if hold.who == prop_id or _on_prop(c, hold.ref, prop_id):
            used |= set(due(c.samples.times, hold.when).tolist())
    for target in c.clip.targets:
        if target.tool == prop_id or _on_prop(c, target.ref, prop_id):
            used.add(sample_at(c.samples, target.key))
    return sorted(used)


def _outside(c: _Clip, prop_id: str, ids: list[int] | None = None) -> list[int]:
    """The using samples (among `ids`, when given) outside every one of the prop's windows."""
    inside = set(due(c.samples.times, c.clip.props[prop_id].show_frames).tolist())
    return [s for s in _uses(c, prop_id) if s not in inside and (ids is None or s in ids)]


def _prop(c: _Clip, prop_id: str, ids: list[int]) -> Finding | None:
    bad = _outside(c, prop_id, ids)
    if not bad:
        return None
    windows = [list(w) for w in c.clip.props[prop_id].show_frames]
    return Finding(NAME, f"{c.clip.name} prop {prop_id}",
                   f"the clip uses it at frame {c.samples.times[bad[0]]:g}, outside its show "
                   f"windows {windows}: {len(bad)} sample{'s' if len(bad) > 1 else ''} outside",
                   PROP)


# --- what a clip has to measure ---------------------------------------------------------------------


@dataclass
class _Work:
    """The items measurable in one clip, and why the rest are not."""

    floor: bool = False
    slides: list[str] = dataclasses.field(default_factory=list)  # supports
    drifts: list[str] = dataclasses.field(default_factory=list)  # supports
    stands: list[str] = dataclasses.field(default_factory=list)  # supports
    pop: bool = False
    props: list[str] = dataclasses.field(default_factory=list)
    gaps: list[Gap] = dataclasses.field(default_factory=list)
    lines: list[str] = dataclasses.field(default_factory=list)  # what a measured item leaves out


def _support_gap(c: _Clip, group: str) -> str | None:
    """Why a support cannot be measured (no radius, no points), or None when it can."""
    if group in c.unsized:
        return f"no radius for support {group}: {c.unsized[group]}"
    return f"no points for group {group}" if group not in c.samples.groups else None


def _work(c: _Clip) -> _Work:
    w = _Work()
    name = c.clip.name

    def gap(rule: str, why: str, item: str, measured: bool = True) -> None:
        w.gaps.append(Gap(rule, why, f"{name} {item}", measured))

    if (why := _body_gap(c)) is not None:
        gap(FLOOR, why, "floor", measured=False)
    else:
        w.floor = True
    # slide
    supports = c.spec.supports
    if not c.standing().any():
        gap(SLIDE, "seated clip: it is seated at every sample", "slide")
        gap(DRIFT, "seated clip: it is seated at every sample", "drift")
    elif not supports:
        gap(SLIDE, "the rig names no supports", "slide")
        gap(DRIFT, "the rig names no supports", "drift")
    else:
        for group in supports:
            if (why := _support_gap(c, group)) is not None:
                gap(SLIDE, why, f"slide {group}", measured=False)
                gap(DRIFT, why, f"drift {group}", measured=False)
                continue
            steps, rolled = _planted(c, group)
            if steps:
                w.slides.append(group)
            if rolled:
                times = c.samples.times
                why = (f"{len(rolled)} planted pair(s) with no point of the support on the floor at "
                       f"both samples, the first at frames {times[rolled[0] - 1]:g} and "
                       f"{times[rolled[0]]:g}: sample the clip finer")
                if steps:
                    w.lines.append(Unmeasured(f"{NAME}: skipped ({why}): {name} slide {group}"))
                else:
                    gap(SLIDE, why, f"slide {group}", measured=False)
            elif not steps:
                gap(SLIDE, "the support is never planted in two samples in a row", f"slide {group}")
            if group in c.unprinted:
                gap(DRIFT, c.unprinted[group], f"drift {group}", measured=False)
                continue
            longest = max((len(path) - 1 for _, path in _runs(c, group)), default=0)
            if not longest:
                gap(DRIFT, "the support is never planted, and down, for two samples in a row "
                           "with no slide between them", f"drift {group}")
            elif _creep(c, group, longest) is None:
                gap(DRIFT, "the support is never planted for more than two samples in a row, so the "
                           "slide rule reads all of its travel", f"drift {group}")
            else:
                w.drifts.append(group)
    if (spot := c.clip.on_the_spot) is not None:
        w.lines.append(f"{NAME}: planted supports are read with the body moved by "
                       f"({spot.velocity[0]:g}, {spot.velocity[1]:g}) units a second along x and z, as "
                       f"`on_the_spot` says ({spot.why}); one that slides at just that speed reads "
                       f"as still: {name}")
    # stand
    posture = c.clip.posture
    if posture is None:
        gap(STAND, "the clip has no posture", "stand", measured=False)
    elif posture != "stand":
        gap(STAND, f"{posture} clip: only a standing body's supports bear its weight", "stand")
    elif not supports:
        gap(STAND, "the rig names no supports", "stand", measured=False)
    else:
        for group in supports:
            if (why := _support_gap(c, group)) is not None:
                gap(STAND, why, f"stand {group}", measured=False)
            elif not _judged(c, group):
                gap(STAND, "the support is inside a lift window at every sample", f"stand {group}")
            else:
                w.stands.append(group)
    # pop
    if not c.clip.loop:
        gap(POP, "no loop", "pop")
    elif (why := _body_gap(c)) is not None:
        gap(POP, why, "pop", measured=False)
    elif _loop_sample(c) == len(c.samples.times) - 1:
        gap(POP, "the loop starts at the last sample, so its seam has no jump", "pop")
    else:
        w.pop = True
    # props
    if not c.clip.props:
        gap(PROP, "no props", "prop")
    for prop_id in c.clip.props:
        if _uses(c, prop_id):
            w.props.append(prop_id)
        else:
            gap(PROP, "not used by a hold, target, tool or seat", f"prop {prop_id}")
    return w


def _findings(ctx: SceneCtx, only: Collection[str] | None, samples: frozenset[int],
              sights: dict[str, Sight | None] | None = None) -> list[Finding]:
    """The findings of every clip. `sights` collects, per rig piece, the sight that tallied what
    the seen floor dropped (a caller that wants the tally passes an empty dict)."""
    found: list[Finding] = []
    sights = {} if sights is None else sights
    for clip in ctx.clips.values():
        c = _prepare(ctx, clip, sights)
        if isinstance(c, Unmeasured):
            continue
        w = _work(c)
        ids = _ids(c, samples)

        def wanted(item: str) -> bool:
            return only is None or item in only

        results = []
        if w.floor and wanted(f"{clip.name} floor"):
            results.append(_floor(c, ids))
        for group in w.slides:
            if wanted(f"{clip.name} slide {group}"):
                results.append(_slide(c, group, ids))
        for group in w.drifts:
            if wanted(f"{clip.name} drift {group}"):
                results.append(_drift(c, group, ids))
        for group in w.stands:
            if wanted(f"{clip.name} stand {group}"):
                results.append(_stand(c, group, ids))
        if w.pop and wanted(f"{clip.name} pop"):
            results.append(_pop(c, ids))
        for prop_id in w.props:
            if wanted(f"{clip.name} prop {prop_id}"):
                results.append(_prop(c, prop_id, ids))
        found += [f for f in results if f is not None]
    return found


# --- plants -----------------------------------------------------------------------------------------
# A plant is built from the clip's samples and manifest alone, never from a rule's verdict: each
# unit names its item and the faults to try, and the gate keeps the first one the rule catches.


def _with(ctx: SceneCtx, clip: str, **fields) -> SceneCtx:
    moved = dataclasses.replace(ctx.samples[clip], **fields)
    return dataclasses.replace(ctx, samples={**ctx.samples, clip: moved})


def _direction(away: np.ndarray) -> np.ndarray:
    size = float(np.linalg.norm(away))
    return away / size if size > 0 else RIGHT


def _offset(c: _Clip, away: np.ndarray, factor: float, radius: float) -> np.ndarray:
    """How far a plant moves a body along the unit `away` to break a rule whose tolerance is
    `factor` times `radius`: `CALIBRATION_FAIL` tolerances, or `CALIBRATION_FAIL` seen floors when
    the floor is the larger, so the fault is a finding under a view too. With no view, or a
    tolerance past the floor, the product keeps its original order (`away * C * factor * radius`),
    so the bits of the plant do not depend on the view code."""
    if c.sight is None or factor * radius >= c.sight.floor:
        return away * CALIBRATION_FAIL * factor * radius
    return away * (CALIBRATION_FAIL * c.sight.floor)



def _body_part(c: _Clip) -> str:
    """The first body part that holds a vertex."""
    return next(part for part, shell in c.samples.shells.items() if np.asarray(shell).shape[1])


def _floor_unit(c: _Clip) -> PlantUnit:
    """Sink the first vertex of the body `CALIBRATION_FAIL` floor tolerances under y 0, at the
    middle sample, then the first, then the last."""
    part = _body_part(c)
    item = f"{c.clip.name} floor"
    n = len(c.samples.times)
    cands = []
    for s in dict.fromkeys([n // 2, 0, n - 1]):
        sunk = np.array(c.samples.shells[part])
        sunk[s, 0, 1] = -_push(c, c.floor)
        cands.append(("under the floor",
                      _with(c.ctx, c.clip.name, shells={**c.samples.shells, part: sunk}), {s}))
    return unit(item, cands, rule=FLOOR)


def _slide_unit(c: _Clip, group: str) -> PlantUnit:
    """Move the planted support away from the slide it already has, at the first, the middle and
    the last sample that completes a planted pair. A support that turns there can be left with a
    place that stays still, so the same samples follow with the support as it stood one sample
    before, moved whole."""
    steps, _ = _planted(c, group)
    cands = []
    for whole, s in [(whole, s) for whole in (False, True) for s in first_middle_last(list(steps))]:
        pts = np.array(c.samples.groups[group], dtype=float)
        if whole:
            pts[s] = pts[s - 1]
        pts[s] += _offset(c, _direction(steps[s]), SLIDE_OF_EFFECTOR, c.radii[group])
        cands.append(("slides", _with(c.ctx, c.clip.name, groups={**c.samples.groups, group: pts}),
                      {s}))
    return unit(f"{c.clip.name} slide {group}", cands, rule=SLIDE)


def _drift_unit(c: _Clip, group: str) -> PlantUnit:
    """Creep the support along its longest planted run (`_creep`), evenly over its steps, first the
    way it already drifts, then the other way. A support that turns or moves on its own there may
    take the creep up, so last it is held as it stood at the run's start (where the game shows it,
    for a clip on the spot) and crept."""
    first, path = max(_runs(c, group), key=lambda run: len(run[1]))
    run = slice(first, first + len(path))
    way = _direction(np.array([path[-1, 0] - path[0, 0], 0.0, path[-1, 1] - path[0, 1]]))
    creep = (np.linspace(0.0, 1.0, len(path))[:, None, None]
             * way * _creep(c, group, len(path) - 1))
    points = np.asarray(c.samples.groups[group], dtype=float)
    held = points[first] - (c.carried()[run] - c.carried()[first])[:, None]
    cands = []
    for moved in (points[run] + creep, points[run] - creep, held + creep):
        pts = np.array(points)
        pts[run] = moved
        cands.append(("drifts", _with(c.ctx, c.clip.name, groups={**c.samples.groups, group: pts}),
                      set(range(run.start, run.stop))))
    return unit(f"{c.clip.name} drift {group}", cands, rule=DRIFT)


def _stand_unit(c: _Clip, group: str) -> PlantUnit:
    """Lift the support `CALIBRATION_FAIL` bands at the first sample the rule judges; then, for a
    support sunk so far there that this leaves it under the band, set its lowest point
    `CALIBRATION_FAIL` bands above the floor, at the first, middle and last judged sample."""
    judged = _judged(c, group)
    band = c.band(group)
    cands = []
    for s, absolute in [(judged[0], False)] + [(s, True) for s in first_middle_last(judged)]:
        pts = np.array(c.samples.groups[group], dtype=float)
        pts[s, :, 1] += (CALIBRATION_FAIL * band - pts[s, :, 1].min()) if absolute \
            else CALIBRATION_FAIL * band
        cands.append(("hovers",
                      _with(c.ctx, c.clip.name, groups={**c.samples.groups, group: pts}), {s}))
    return unit(f"{c.clip.name} stand {group}", cands, rule=STAND)


def _pop_unit(c: _Clip) -> PlantUnit:
    """Move the first vertex of the body at the last sample `CALIBRATION_FAIL` pop tolerances away
    from where it is at the loop's start."""
    last, first = len(c.samples.times) - 1, _loop_sample(c)
    part = _body_part(c)
    moved = np.array(c.samples.shells[part])
    away = _direction(moved[last, 0].astype(float) - moved[first, 0].astype(float))
    moved[last, 0] = moved[last, 0] + _offset(c, away, POP_OF_EFFECTOR, c.base)
    return unit(f"{c.clip.name} pop",
                [("pops", _with(c.ctx, c.clip.name, shells={**c.samples.shells, part: moved}),
                  {last})], rule=POP)


def _unshown_instant(c: _Clip) -> float | None:
    """A frame the clip's manifest can name (inside its frames) at which no sample is due, or
    None: the middle of two neighbouring samples, else an end of the clip. A one-frame window
    there hides the prop at every sample."""
    times = c.samples.times
    gaps = [float((a + b) / 2) for a, b in pairwise(times)]
    for t in [*gaps, float(c.clip.frames[0]), float(c.clip.frames[1])]:
        if not len(due(times, ((t, t),))):
            return t
    return None


def _prop_unit(c: _Clip, prop_id: str) -> PlantUnit:
    """Narrow the show windows to the samples before the first using one (or, when that is the
    first sample, to the samples after it), so that using sample falls outside; then show the prop
    only at a frame no sample reaches, which no slack in the sample times can bring back. Each is
    a state the manifest loader accepts: a window is forward, inside the clip's frames and never
    empty."""
    first = _uses(c, prop_id)[0]
    times, frames = c.samples.times, c.clip.frames
    shows = []
    if first > 0:
        shows.append(((frames[0], float(times[first - 1])),))
    elif len(times) > 1:
        shows.append(((float(times[1]), frames[1]),))
    if (hidden := _unshown_instant(c)) is not None:
        shows.append(((hidden, hidden),))
    cands = []
    for show in shows:
        prop = dataclasses.replace(c.clip.props[prop_id], show_frames=show)
        clip = dataclasses.replace(c.clip, props={**c.clip.props, prop_id: prop})
        cands.append(("used while hidden",
                      dataclasses.replace(c.ctx, clips={**c.ctx.clips, clip.name: clip})))
    return unit(f"{c.clip.name} prop {prop_id}", cands, rule=PROP)


def _still(c: _Clip) -> _Clip:
    """A copy of the clip under a new name that holds its first sample throughout, with the body and
    each support raised or lowered onto the floor, and that the game does not move. No floor, slide,
    drift, stand or pop fault of the real clip is left in it."""
    def held(points: np.ndarray, low: float) -> np.ndarray:
        first = np.array(points[:1])
        first[..., 1] -= low
        return np.repeat(first, len(c.samples.times), axis=0)

    lowest = min((float(np.asarray(v)[0, :, 1].min()) for v in c.samples.shells.values()
                  if np.asarray(v).shape[1]), default=0.0)
    samples = dataclasses.replace(
        c.samples, shells={k: held(v, lowest) for k, v in c.samples.shells.items()},
        groups={k: held(v, float(np.min(np.asarray(v)[0, :, 1], initial=np.inf)))
                for k, v in c.samples.groups.items()})
    name = free_name(c.ctx.clips, c.clip.name)
    ctx = with_clip_copy(c.ctx, dataclasses.replace(c.clip, on_the_spot=None), samples, name)
    return dataclasses.replace(c, ctx=ctx, clip=ctx.clips[name], samples=ctx.samples[name],
                               read={})


def _units(c: _Clip, w: _Work) -> Iterator[PlantUnit]:
    """The unit of each measured item, with the same fault on a still copy of the clip as its dummy:
    an allowed finding of the real clip then does not leave the rule untried."""
    makes = [*([_floor_unit] if w.floor else []), *(partial(_slide_unit, group=g) for g in w.slides),
             *(partial(_drift_unit, group=g) for g in w.drifts),
             *(partial(_stand_unit, group=g) for g in w.stands), *([_pop_unit] if w.pop else []),
             *(partial(_prop_unit, prop_id=p) for p in w.props)]
    still = _still(c) if makes else c
    for make in makes:
        shown = next(iter(make(still).candidates), None)
        yield dataclasses.replace(make(c), dummy=None if shown is None else dataclasses.replace(
            shown, label=f"dummy, a still copy of the clip: {shown.label}"))


class ClipHygiene:
    name = NAME
    kinds: frozenset[str] = frozenset()  # a clip check: it measures no piece's recipe
    reads = "clips"
    rules = (FLOOR, SLIDE, DRIFT, STAND, POP, PROP)

    def plants(self, ctx: SceneCtx) -> list[PlantUnit]:
        units: list[PlantUnit] = []
        sights: dict[str, Sight | None] = {}
        for clip in ctx.clips.values():
            c = _prepare(ctx, clip, sights)
            if isinstance(c, Unmeasured):
                continue
            w = _work(c)
            units += _units(c, w)
            units += [gap.unit() for gap in w.gaps]
        return units

    def run(self, ctx: SceneCtx, only: Collection[str] | None = None,
            samples: frozenset[int] = frozenset()) -> list[Finding]:
        return _findings(ctx, only, samples)

    def coverage(self, ctx: SceneCtx) -> list[str]:
        lines: list[str] = []
        sights: dict[str, Sight | None] = {}
        for clip in ctx.clips.values():
            c = _prepare(ctx, clip, sights)
            if isinstance(c, Unmeasured):
                lines.append(c)
                continue
            work = _work(c)
            lines += [*(gap.line(NAME) for gap in work.gaps), *work.lines]
        return list(dict.fromkeys(lines + self._floor_lines(ctx)))

    def _floor_lines(self, ctx: SceneCtx) -> list[str]:
        """The coverage line of the seen floor for each rig piece with a `view`: how many floor,
        slide, drift and pop findings it dropped for being smaller than the eye resolves. One unscoped
        pass over every clip. None for a piece with no view."""
        sights: dict[str, Sight | None] = {}
        _findings(ctx, None, frozenset(), sights)
        lines: list[str] = []
        for key, sight in sights.items():
            if sight is not None:
                pack_name, _, name = key.partition(":")
                piece = ctx.packs[pack_name].pieces[name]
                lines.append(under_floor_line(NAME, sight, piece, key))
        return lines
