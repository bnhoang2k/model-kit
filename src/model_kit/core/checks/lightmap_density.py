"""Check lightmap-density: the baked light does not change when the lightmap density doubles.

The bake runs each layer twice on a grid of 2 x `size` pixels with two seeds
(`blender.bake_render`).
Per placement it records two numbers in `bake.json`:

- `noise`: the RMS of (A - B) / 2 over the placement's seen texels, the noise of the mean of the
  two bakes, per doubled texel.
- `error`: the RMS of (the picture shrunk and grown back by 2 - the mean) over the same seen
  doubled texels AND over the 4 phases of the 2 x 2 block grid (`core.bake_grid.phase_error`).
  Each shrunk texel is the mean of the seen (covered) doubled texels of its 2 x 2 block: 4 of
  them inside an island, 1 to 3 at an island's edge. Phase (0, 0) is the shipped picture; the
  others start the blocks one doubled texel lower, to the right, or both.

Why the phase mean: a verdict must not depend on where the packer lands an island. A hard light
edge on a block border loses nothing to the shrink, and the same edge one doubled texel over is
averaged across a block. On bar 05's desk, moving the block grid by one doubled texel moved the
window layer's loss from 0.81 to 2.2 times its noise, and a repack for another placement flipped
the desk's verdict. The mean over the 4 phases is the loss at an average landing, and it does
not change when the island moves by a doubled texel. The noise part of the derivation below holds
at every phase, so the 3/4 share is unchanged.

Derivation. Let each doubled texel be `signal + noise`, the noise independent with RMS `n`. A
shipped texel holds the mean of its block's `k` covered texels, so each of them differs from it by
its own noise minus the mean of `k`: variance `n^2 (1 - 1/k)`. Inside an island `k = 4`, giving
`3/4 n^2`; at an island's edge `k` is 1 to 3, giving 0, 1/2 or 2/3 of `n^2`. The check takes the
inside value for every texel: for pure noise, `error = sqrt(3/4) x noise` at most. Any more error is
signal the block's average smoothed away, light the shipped density cannot hold:

    loss = sqrt(max(0, error^2 - 3/4 noise^2))

Taking 3/4 for the edge texels too subtracts more noise than they carry, so the check is a little
lenient on a placement with many edge texels (a thin island).

A placement is reported when `loss > noise` in ANY layer: the light lost at the shipped density is
larger than the noise the bake cannot resolve either. One item per placement,
`lightmap <placement> density`, with a detail line per failing layer naming the layer, `error`,
`noise` and `loss`.

A placement a layer records an `error` for but no `noise` is not judged in that layer. A scene with
no bake has no finding, no plant and no coverage line.

Parts that show no light map. A page multiplies the light map by its surface's diffuse share, and a
part whose every material has a share of exactly 0 (a pure metal or clear glass, as
`bake_data.diffuse_free` proves it, with its citations) shows no pixel of it, in a `full` bake and
an `indirect` one alike. The bake reads the same rule (`bake_data.hidden_reason`) on the pack's
materials, leaves those parts' texels out of their placement's `noise` and `error`, and records
them in `bake.json` as `left_out`. So a placement whose every seen part is such a part has no
reading: it is not judged, no finding, no plant, and one not-applicable line per material names
its parts. In a placement with both kinds of part, only the parts that show their light map are
measured, and one not-applicable line per material names the parts left out. The check trusts
`left_out` because `bake-files` fails a record whose `left_out` names a part that the baked .glb
does not hold, or one whose materials there show the light map.

A `bake.json` without `left_out` comes from a bake that counted every seen texel of a placement.
It reads as before: a placement whose every part shows no light map keeps a reading, which is not
judged (its line says so), and one with both kinds is judged whole. Its verdict is the sign of `sum over texels of (e^2 - (1 + 3/4) n^2)`
(the loss is over the noise when `error^2 > 1.75 noise^2`, both RMS over the same texels), and the
hidden parts' texels add their own term to that sum: a negative term can hide a fault on a seen
part and a positive one can make one. The check keeps every finding such a placement has, and one
line per placement names the hidden parts and says that a pass there does not prove the seen parts
have converged. `bake_data.counted_hidden` finds these placements; it also finds a part the check
reads as dark that a newer bake did not leave out.

The plant is one unit, on a placement whose real data passes: in layer order, the first placement
(sorted) with a positive `noise` in that layer and no real finding in any layer. Its `error` is set
to 4 x `noise` in that layer, from the record alone; the real verdict only picks the placement. A
plant on a placement that already fails would be caught trivially and prove nothing, and the gate
skips such a unit, so an allowed finding on the first placement would leave the check unproven.
When every placement with a noise above 0 already fails, there is no plant and the coverage holds
one unmeasured line that says no clean placement is left, so the run reads `partial`. A bake that
records no noise above 0 has one not-applicable unit that says so (an informational coverage line,
not an unmeasured one).
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Collection

from model_kit.core.bake_data import BakeData, by_reason, counted_hidden, no_light_map
from model_kit.core.checks.entries import unit
from model_kit.core.metagate import Finding, PlantUnit, Unmeasured
from model_kit.core.scene import SceneCtx
from model_kit.core.tolerances import DENSITY_PURE_NOISE_SHARE

NAME = "lightmap-density"
PRINCIPLE = ("A bake whose light still changes when its lightmap density doubles has not "
             "converged, so the picture holds less light than the surface has.")
SOURCE = ("A bake has converged when a doubled density changes the light by no more than the bake "
          "noise (a design call of this kit). The derivation of sqrt(3/4) x noise is in this module's "
          "docstring (the variance of a sum of independent terms is the sum of their variances: "
          "https://en.wikipedia.org/wiki/Variance). A part with a diffuse share of 0 shows no "
          "light map: glTF 2.0 Appendix B.3.5 and KHR_materials_transmission "
          "(core/bake_data.py, diffuse_free).")
PLANT_FACTOR = 4.0  # the plant's error as a multiple of its noise: loss = sqrt(15.25) x noise


def _placement(node: str) -> str:
    return node.rsplit("/", 1)[0]


def _hidden(bake: BakeData) -> tuple[dict[str, str], set[str]]:
    """The seen parts that show no light map, with why (`bake_data.no_light_map`), and the
    placements whose every seen part is one: those placements are not judged."""
    hidden = no_light_map(bake)
    parts: dict[str, list[str]] = {}
    for node in bake.uv:
        parts.setdefault(_placement(node), []).append(node)
    dark = {p for p, nodes in parts.items() if all(n in hidden for n in nodes)}
    return hidden, dark


def _loss(error: float, noise: float) -> float:
    return math.sqrt(max(0.0, error * error - DENSITY_PURE_NOISE_SHARE * noise * noise))


def _unconverged(bake: BakeData) -> list[tuple[str, str, float, float, float]]:
    """(placement, layer, error, noise, loss) for each placement whose loss exceeds its noise in a
    layer, in placement then layer order."""
    _, dark = _hidden(bake)
    out = []
    for layer, one in bake.layers.items():
        for placement, error in one.error.items():
            if placement not in one.noise or placement in dark:
                continue
            noise = one.noise[placement]
            loss = _loss(error, noise)
            if loss > noise:
                out.append((placement, layer, error, noise, loss))
    return sorted(out, key=lambda row: (row[0], list(bake.layers).index(row[1])))


def _item(placement: str) -> str:
    return f"lightmap {placement} density"


def _noisy(bake: BakeData) -> set[str]:
    """The judged placements with a noise above 0 in some layer: the ones a plant could go on."""
    _, dark = _hidden(bake)
    return {p for one in bake.layers.values() for p, noise in one.noise.items()
            if noise > 0.0 and p not in dark}


def _plant_site(bake: BakeData) -> tuple[str, str] | None:
    """(layer, placement) of the plant: in layer order, the first placement (sorted) with a noise
    above 0 in that layer and no real finding in any layer. None when no such placement is left."""
    failing = {row[0] for row in _unconverged(bake)}
    _, dark = _hidden(bake)
    for layer, one in bake.layers.items():
        clean = sorted(p for p, noise in one.noise.items()
                       if noise > 0.0 and p not in failing and p not in dark)
        if clean:
            return layer, clean[0]
    return None


def _planted(ctx: SceneCtx, layer: str, placement: str) -> SceneCtx:
    one = ctx.bake.layers[layer]
    error = {**one.error, placement: PLANT_FACTOR * one.noise[placement]}
    layers = {**ctx.bake.layers, layer: dataclasses.replace(one, error=error)}
    return dataclasses.replace(ctx, bake=dataclasses.replace(ctx.bake, layers=layers))


class LightmapDensity:
    name = NAME
    kinds: frozenset[str] = frozenset()  # a scene check: it measures no piece's recipe
    reads = "bake"
    principle = PRINCIPLE
    source = SOURCE

    def plants(self, ctx: SceneCtx) -> list[PlantUnit]:
        if ctx.bake is None:
            return []
        site = _plant_site(ctx.bake)
        if site is not None:
            layer, placement = site
            return [unit(_item(placement),
                         [(f"its {layer} error is {PLANT_FACTOR:g} x its noise",
                           _planted(ctx, layer, placement))])]
        if _noisy(ctx.bake):
            return []  # coverage() says no clean placement is left
        _, dark = _hidden(ctx.bake)
        shown = " that shows its light map" if dark else ""
        return [PlantUnit("lightmap density", (), not_applicable=(
            f"no layer records a noise above 0 for any placement{shown}"))]

    def run(self, ctx: SceneCtx, only: Collection[str] | None = None,
            samples: frozenset[int] = frozenset()) -> list[Finding]:
        # No per-sample work here: `samples` is accepted and ignored.
        if ctx.bake is None:
            return []
        lines: dict[str, list[str]] = {}
        for placement, layer, error, noise, loss in _unconverged(ctx.bake):
            lines.setdefault(placement, []).append(
                f"layer {layer!r}: error {error:.4g}, noise {noise:.4g}, loss {loss:.4g}")
        return [Finding(NAME, _item(p), f"placement {p!r} still changes with density: "
                                        + "; ".join(rows))
                for p, rows in sorted(lines.items()) if only is None or _item(p) in only]

    def coverage(self, ctx: SceneCtx) -> list[str]:
        if ctx.bake is None:
            return []
        return _shown_lines(ctx.bake) + _unplanted(ctx.bake)


def _shown_lines(bake: BakeData) -> list[str]:
    """One informational line per placement and material for the parts that show no light map:
    not applicable when the placement has no other part, or when the bake left them out of its
    noise and error; a caveat when the record still counts them (`counted_hidden`)."""
    hidden, dark = _hidden(bake)
    counted = counted_hidden(bake)
    recorded = {p for one in bake.layers.values() for p in one.noise}
    groups: dict[str, dict[str, str]] = {}
    for part, why in hidden.items():
        groups.setdefault(_placement(part), {})[part] = why
    out = []
    for placement, parts in sorted(groups.items()):
        for why, names in by_reason(parts).items():
            listed = ", ".join(names)
            if placement in dark:
                # an older record (no left_out) still holds a reading for it: one not judged
                reading = ("its density reading is not judged" if placement in recorded
                           else "its density has no reading")
                out.append(f"{NAME}: not applicable (no pixel shows the light map: {why}; "
                           f"placement {placement!r} has no part that does, so {reading}): "
                           f"{listed}")
            elif placement not in counted:
                out.append(f"{NAME}: not applicable (no pixel shows the light map: {why}; the "
                           f"bake left their texels out of the noise and error of placement "
                           f"{placement!r}): {listed}")
    for placement, parts in sorted(counted.items()):
        older = ("this bake.json has no left_out (an older bake)" if bake.left_out is None
                 else "the bake did not leave them out")
        named = "; ".join(f"{', '.join(names)} ({why})" for why, names in by_reason(parts).items())
        out.append(f"{NAME}: placement {placement!r}: no pixel of {named} shows the light map, "
                   f"but {older}, so its noise and error still count their texels: a pass there "
                   "does not prove its other parts have converged; bake again to measure them "
                   "apart")
    return out


def _unplanted(bake: BakeData) -> list[str]:
    """The unmeasured line when every judged placement with a noise above 0 already fails."""
    if not _noisy(bake) or _plant_site(bake) is not None:
        return []
    return [Unmeasured(f"{NAME}: no clean placement left to plant on (every placement with "
                       "a noise above 0 already fails, so the check's catch is not shown): "
                       + ", ".join(sorted(_noisy(bake))))]
