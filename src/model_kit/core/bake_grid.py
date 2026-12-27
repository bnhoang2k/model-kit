"""The light bake's grid arithmetic, in plain numpy: the shipped picture's 2 x 2 shrink and the
resolution error the density check reads. `blender/bake_render.py` calls these; tests call them
with no Blender.

The bake renders each layer at twice the shipped size (the doubled grid). A shipped texel is the
mean of the covered doubled texels of its 2 x 2 block (`shrink_covered`). Where the block borders
fall on a surface depends on where the packer put its island: moving the island by one doubled
texel moves every border across it. A hard light edge that lies on a border loses nothing to the
shrink; the same edge one doubled texel over is averaged across a block. On bar 05's desk this
alone moved the window layer's loss from 0.81 to 2.2 times its noise
(measured by moving the 2 x 2 block grid by one doubled pixel). So `phase_error` measures the
error with the block grid at each of its 4 phases and takes their RMS: a verdict must not depend
on where the packer lands an island.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping

import numpy as np

from model_kit.core.bake_data import placement_of


def shrink_covered(pic: np.ndarray, covered: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A picture (n2, n2, 3) at half the side, and which of its texels are filled (n, n). Each
    texel is the mean of the texels of its 2x2 block that `covered` (n2, n2) marks; a block with
    none stays empty (0). A plain 2x2 mean would average an island's edge with the black outside
    it, and a bilinear read there would show a dark rim at every seam."""
    n = pic.shape[0] // 2
    weight = covered.reshape(n, 2, n, 2).sum(axis=(1, 3)).astype(np.float64)
    total = (pic * covered[:, :, None]).reshape(n, 2, n, 2, pic.shape[2]).sum(axis=(1, 3))
    filled = weight > 0
    out = np.zeros((n, n, pic.shape[2]), dtype=np.float64)
    np.divide(total, weight[:, :, None], out=out, where=filled[:, :, None])
    return out, filled


def phase_error(mean: np.ndarray, covered: np.ndarray,
                judged: Mapping[str, np.ndarray]) -> dict[str, float]:
    """For each entry of `judged`, the flat ids of some texels, the RMS over the 4 grid phases and
    those texels of
    (the shrunk picture grown back by 2 - `mean`), `mean` (n2, n2, 3) being the doubled bake.

    Phase (dy, dx) starts the 2 x 2 blocks at doubled row dy and column dx. Each phase shrinks
    the picture as the shipped one is shrunk (`shrink_covered` over `covered`, then a float16
    cast) and grows it back by 2. Phase (0, 0) is the shipped picture itself.

    The shifted grid wraps: its last block row pairs the picture's last doubled row with its
    first, and likewise for columns. No covered texel is ever in that block, because the packer
    keeps every island its margin away from the atlas edge, so the wrap adds nothing to any entry.
    A `covered` that reaches the picture's edge raises `ValueError` rather than wrap an island
    onto itself."""
    if covered[0].any() or covered[-1].any() or covered[:, 0].any() or covered[:, -1].any():
        raise ValueError("a covered texel lies on the picture's edge, so a shifted block grid "
                         "would wrap it onto the other side")
    where = {pid: ids for pid, ids in judged.items() if len(ids)}
    squares = {pid: 0.0 for pid in where}
    for dy in (0, 1):
        for dx in (0, 1):
            pic = np.roll(mean, (-dy, -dx), axis=(0, 1))
            small, _ = shrink_covered(pic, np.roll(covered, (-dy, -dx), axis=(0, 1)))
            shipped = small.astype(np.float16).astype(np.float32)
            back = shipped.repeat(2, axis=0).repeat(2, axis=1)
            diff = np.roll(back.astype(np.float64) - pic, (dy, dx), axis=(0, 1))
            flat = diff.reshape(-1, diff.shape[2])
            for pid, at in where.items():
                squares[pid] += float(np.mean(flat[at] ** 2))
    return {pid: float(np.sqrt(total / 4.0)) for pid, total in squares.items()}


def judged_texels(parts: Mapping[str, np.ndarray],
                  left_out: Collection[str]) -> dict[str, np.ndarray]:
    """For each placement, the texels its `noise` and `error` are measured over, as flat ids,
    ascending: those of its parts together (`parts`, keyed `<placement>/<part>`), less the parts
    in `left_out`, which show no pixel of their light map (`bake_data.hidden_reason`). A placement
    whose every part is left out gets none, so it gets no reading. The picture itself is shrunk
    over every part's texels (`covered`), so the shipped bytes do not depend on this."""
    held: dict[str, list[np.ndarray]] = {}
    for node, ids in parts.items():
        into = held.setdefault(placement_of(node), [np.zeros(0, dtype=np.int64)])
        if node not in left_out:
            into.append(ids)
    return {placement: np.unique(np.concatenate(ids)) for placement, ids in held.items()}


def layer_record(a: np.ndarray, b: np.ndarray, covered: np.ndarray,
                 judged: Mapping[str, np.ndarray]) -> tuple[dict[str, float], dict[str, float]]:
    """(noise, error) of one layer, per placement with a texel in `judged` (`judged_texels`):
    `noise` the RMS of (a - b) / 2 over those texels, `error` the 4-phase RMS of `phase_error` on
    the mean of the two bakes `a` and `b` (n2, n2, 3), shrunk over `covered`."""
    half_diff = ((a - b) / 2).reshape(-1, a.shape[2])
    noise = {pid: float(np.sqrt(np.mean(half_diff[ids] ** 2)))
             for pid, ids in judged.items() if len(ids)}
    return noise, phase_error((a + b) / 2, covered, judged)
