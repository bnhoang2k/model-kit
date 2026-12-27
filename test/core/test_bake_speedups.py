"""The faster bake readers and bake maths give the bytes the slow ones gave.

Each section keeps the slow code as a reference (copied from before the speed-up) and compares the
live code against it with `np.array_equal`, dtype included, on random inputs and on the real bar
pictures. The reference is the spec here: a change to the live code that moves one value fails.
Pure numpy, no Blender.
"""

import itertools
import struct
import zlib
from pathlib import Path

import numpy as np
import pytest

from model_kit.core import bake_data, bake_grid, exr, memo, png
from model_kit.core.bake_data import any_texel, load_bake, texels
from model_kit.core.bake_grid import phase_error, shrink_covered
from model_kit.core.checks import bake_files
from model_kit.core.errors import ManifestError
from model_kit.core.strips import merge_collinear

from .checks.bake_scenes import SCENES

BARS = Path(__file__).resolve().parents[2] / "bars"


# ---- texels and any_texel -------------------------------------------------------------------

def texels_ref(uv, size, *, edges=False):
    """`bake_data.texels` before the bitmap: one `np.unique` over every triangle's ids."""
    out = []
    px = uv * size
    for tri, area in zip(px, bake_data.area2(px), strict=True):
        if area == 0.0:
            continue
        lo = np.maximum(np.ceil(tri.min(axis=0) - 0.5), 0).astype(int)
        hi = np.minimum(np.floor(tri.max(axis=0) - 0.5), size - 1).astype(int)
        if (hi < lo).any():
            continue
        xs = np.arange(lo[0], hi[0] + 1) + 0.5
        ys = np.arange(lo[1], hi[1] + 1) + 0.5
        gx, gy = np.meshgrid(xs, ys)
        inside = np.ones(gx.shape, dtype=bool)
        for i in range(3):
            p, q = tri[i], tri[(i + 1) % 3]
            edge = (q[0] - p[0]) * (gy - p[1]) - (q[1] - p[1]) * (gx - p[0])
            inside &= edge * area >= 0.0 if edges else edge * area > 0.0
        rows, cols = np.nonzero(inside)
        out.append((rows + lo[1]) * size + cols + lo[0])
    return np.unique(np.concatenate(out)) if out else np.zeros(0, dtype=np.int64)


def same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)


def random_uv(rng, n, spread=1.0, lo=-0.1):
    """n triangles, some beyond the picture, some of zero area, some tiny, some sharing edges."""
    uv = rng.random((n, 3, 2)) * spread + lo
    uv[0::7, 2] = uv[0::7, 1]  # a zero-area triangle: two corners coincide
    uv[1::11] = uv[1::11, :1] + rng.random((len(uv[1::11]), 3, 2)) * 0.01  # tiny
    uv[2::13, :, 1] = uv[2::13, :1, 1]  # three corners on one row: zero area
    return uv


@pytest.mark.parametrize("size", [1, 7, 16, 33, 64])
@pytest.mark.parametrize("edges", [False, True])
def test_texels_equal_the_reference_on_random_triangles(size, edges):
    rng = np.random.default_rng(size)
    for _ in range(6):
        uv = random_uv(rng, 40, spread=1.2)
        for s in (size, 2 * size):
            assert same(texels(uv, s, edges=edges), texels_ref(uv, s, edges=edges))
            assert any_texel(uv, s) == bool(len(texels_ref(uv, s)))


def test_texels_of_nothing_is_an_empty_int64_array():
    none = np.zeros((0, 3, 2))
    flat = np.zeros((3, 3, 2))
    for uv in (none, flat):
        assert same(texels(uv, 8), texels_ref(uv, 8))
        assert texels(uv, 8).dtype == np.int64 and not any_texel(uv, 8)


def test_any_texel_is_false_for_a_triangle_smaller_than_a_texel():
    tiny = np.array([[[0.5, 0.5], [0.5001, 0.5], [0.5, 0.5001]]])
    assert not any_texel(tiny, 16) and len(texels(tiny, 16)) == 0
    assert any_texel(tiny, 16 * 4096)


def test_a_centre_on_an_edge_is_not_strictly_inside():
    """The one texel centre (0.5, 0.5) lies on the triangle's long edge: `edges` counts it, the
    default and `any_texel` do not."""
    edge = np.array([[[0.0, 0.0], [1.0, 1.0], [0.0, 1.0]]])
    assert texels_ref(edge, 1, edges=True).tolist() == [0] and len(texels_ref(edge, 1)) == 0
    assert texels(edge, 1, edges=True).tolist() == [0] and len(texels(edge, 1)) == 0
    assert not any_texel(edge, 1)


def _real_baked_parts(bar):
    bake = load_bake(BARS / bar / "scene")
    return bake


@pytest.mark.parametrize("bar", ["08-swatches", "07-room"])
def test_texels_equal_the_reference_on_a_real_bar(bar):
    bake = _real_baked_parts(bar)
    for name, uv in bake.uv.items():
        for s in (bake.size, 2 * bake.size):
            for edges in (False, True):
                assert same(texels(uv, s, edges=edges), texels_ref(uv, s, edges=edges)), name
            assert any_texel(uv, s) == bool(len(texels_ref(uv, s))), name


@pytest.mark.parametrize("bar", ["08-swatches", "07-room"])
def test_seen_equals_the_set_the_full_texel_count_gave(bar):
    bake = _real_baked_parts(bar)
    before = sorted({part.rsplit("/", 1)[0] for part, uv in bake.uv.items()
                     if part not in bake.unseen and len(texels_ref(uv, 2 * bake.size))})
    assert bake_files._seen(bake) == before and before


@pytest.mark.parametrize("name", list(SCENES))
def test_seen_is_computed_once_per_session(name):
    bake = SCENES[name]().bake
    outside = bake_files._seen(bake)
    with memo.session():
        first = bake_files._seen(bake)
        first.append("changed by a caller")
        again = bake_files._seen(bake)
        assert again == outside and memo.stats()["bake-files-seen"] == (1, 1)


def test_two_bakes_in_one_session_keep_their_own_seen_placements():
    first, second = (SCENES[name]().bake for name in list(SCENES)[:2])
    with memo.session():
        a, b = bake_files._seen(first), bake_files._seen(second)
    assert a == bake_files._seen(first) and b == bake_files._seen(second)
    assert a != b or first.uv.keys() == second.uv.keys()


# ---- read_png -------------------------------------------------------------------------------

def unfilter_ref(raw, height, width, channels):
    """The per-byte loop `read_png` ran before: filters 1, 3 and 4 one byte at a time."""
    stride = width * channels
    out = np.zeros((height, stride), dtype=np.int64)
    for y in range(height):
        row = raw[y * (stride + 1):(y + 1) * (stride + 1)]
        kind, line = row[0], np.frombuffer(row[1:], dtype=np.uint8).astype(np.int64)
        up = out[y - 1] if y else np.zeros(stride, dtype=np.int64)
        if kind == 0:
            cur = line
        elif kind == 2:
            cur = (line + up) & 255
        else:
            cur = np.zeros(stride, dtype=np.int64)
            for i in range(stride):
                a = cur[i - channels] if i >= channels else 0
                b = up[i]
                c = up[i - channels] if i >= channels else 0
                if kind == 1:
                    guess = a
                elif kind == 3:
                    guess = (a + b) // 2
                elif kind == 4:
                    p = a + b - c
                    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                    guess = a if pa <= pb and pa <= pc else (b if pb <= pc else c)
                else:
                    raise ManifestError(f"PNG filter {kind} unknown")
                cur[i] = (line[i] + guess) & 255
        out[y] = cur
    return out


def chunk(kind, body):
    return (struct.pack(">I", len(body)) + kind + body
            + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF))


def png_of(raw, width, height, color):
    head = struct.pack(">IIBBBBB", width, height, 8, color, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head)
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def raw_with_kinds(rng, kinds, width, channels):
    """Inflated scanlines: random bytes under the given filter byte per row. Any bytes are valid
    filtered data, so this exercises every filter on every byte value."""
    stride = width * channels
    rows = rng.integers(0, 256, (len(kinds), stride), dtype=np.uint8)
    return b"".join(bytes([k]) + rows[i].tobytes() for i, k in enumerate(kinds))


def read_png_ref(data):
    live = png._unfilter
    png._unfilter = unfilter_ref
    try:
        return png.read_png(data)
    finally:
        png._unfilter = live


@pytest.mark.parametrize("channels", [3, 4])
@pytest.mark.parametrize("width", [1, 2, 3, 5, 17, 31])
@pytest.mark.parametrize("height", [1, 2, 7, 12])
def test_every_filter_type_reads_as_the_reference_does(channels, width, height):
    rng = np.random.default_rng(width * 100 + height * 10 + channels)
    pattern = [0, 1, 2, 3, 4, 4, 3, 1, 2, 0, 4, 3]
    for kinds in (pattern[:height], [k for k in (1, 3, 4, 2, 0, 4)][:1] * height,
                  rng.integers(0, 5, height).tolist()):
        raw = raw_with_kinds(rng, kinds, width, channels)
        data = png_of(raw, width, height, 2 if channels == 3 else 6)
        got, want = png.read_png(data), read_png_ref(data)
        assert same(got, want), (kinds, width, channels)
        assert same(png._unfilter(raw, height, width, channels),
                    unfilter_ref(raw, height, width, channels))


@pytest.mark.parametrize("kind", [1, 2, 3, 4])
def test_one_filter_over_a_whole_picture(kind):
    rng = np.random.default_rng(kind)
    for channels in (3, 4):
        raw = raw_with_kinds(rng, [kind] * 9, 13, channels)
        assert same(png._unfilter(raw, 9, 13, channels), unfilter_ref(raw, 9, 13, channels))


def test_an_unknown_filter_names_the_first_such_row():
    rng = np.random.default_rng(0)
    raw = raw_with_kinds(rng, [0, 3, 5, 9, 1], 4, 3)
    data = png_of(raw, 4, 5, 2)
    with pytest.raises(ManifestError, match="PNG filter 5 unknown") as live:
        png.read_png(data)
    with pytest.raises(ManifestError) as old:
        read_png_ref(data)
    assert str(live.value) == str(old.value)


def _inflated(data):
    """(width, height, colour type, inflated scanlines) of a PNG file's bytes."""
    at, idat = 8, []
    while at < len(data):
        size, kind = struct.unpack(">I4s", data[at:at + 8])
        body = data[at + 8:at + 8 + size]
        at += 12 + size
        if kind == b"IHDR":
            width, height, _, color, *_ = struct.unpack(">IIBBBBB", body)
        elif kind == b"IDAT":
            idat.append(body)
    return width, height, color, zlib.decompress(b"".join(idat))


REAL_PNGS = ["01-strat/sheet.png", "02-redbud/sheet.png", "03-chibi/char-07.png",
             "05-lamp/sheet.png", "07-room/sheet.png"]


@pytest.mark.parametrize("name", [pytest.param(name, marks=pytest.mark.held(f"bars/{name}"))
                                  for name in REAL_PNGS])
def test_rows_of_a_real_bar_picture_read_as_the_reference_does(name):
    """40 rows from the top, the middle and the bottom of a real picture, filter bytes kept. (The
    reference takes about 10 s a full picture; every full picture is checked once by hand.)"""
    width, height, color, raw = _inflated((BARS / name).read_bytes())
    stride = width * (3 if color == 2 else 4) + 1
    seen = set()
    for first in (0, height // 2, height - 40):
        piece = raw[first * stride:(first + 40) * stride]
        seen |= {piece[i * stride] for i in range(40)}
        data = png_of(piece, width, 40, color)
        assert same(png.read_png(data), read_png_ref(data))
    assert seen <= {0, 1, 2, 3, 4}


# ---- read_exr -------------------------------------------------------------------------------

def undo_zip_ref(packed):
    """`exr._undo_zip` before the uint8 cumsum."""
    raw = np.frombuffer(zlib.decompress(packed), dtype=np.uint8)
    deltas = raw.astype(np.int64) - 128
    deltas[0] = raw[0]
    flat = (np.cumsum(deltas) % 256).astype(np.uint8)
    half = (len(flat) + 1) // 2
    joined = np.empty(len(flat), dtype=np.uint8)
    joined[0::2], joined[1::2] = flat[:half], flat[half:]
    return joined


@pytest.mark.parametrize("length", [1, 2, 3, 255, 256, 257, 4097, 99999])
def test_a_block_undoes_to_the_reference_bytes(length):
    rng = np.random.default_rng(length)
    for fill in (rng.integers(0, 256, length), np.zeros(length), np.full(length, 255),
                 np.arange(length) % 256):
        packed = zlib.compress(np.asarray(fill, dtype=np.uint8).tobytes())
        assert same(exr._undo_zip(packed), undo_zip_ref(packed))


@pytest.mark.parametrize("bar,name", [("05-lamp", "bulb.exr"), ("05-lamp", "sky.exr"),
                                      ("07-room", "lamp.exr"), ("08-swatches", "key.exr"),
                                      ("08-swatches", "reflect-panels-key.exr")])
def test_a_real_bar_picture_decodes_as_the_reference_does(bar, name):
    path = BARS / bar / "scene" / "bake" / name
    live = exr.read_exr(path)
    exr._undo_zip, kept = undo_zip_ref, exr._undo_zip
    try:
        want = exr.read_exr(path)
    finally:
        exr._undo_zip = kept
    assert same(live, want)


# ---- shrink_covered and phase_error ---------------------------------------------------------

def shrink_ref(pic, covered):
    n = pic.shape[0] // 2
    weight = covered.reshape(n, 2, n, 2).sum(axis=(1, 3)).astype(np.float64)
    total = (pic * covered[:, :, None]).reshape(n, 2, n, 2, pic.shape[2]).sum(axis=(1, 3))
    filled = weight > 0
    out = np.zeros((n, n, pic.shape[2]), dtype=np.float64)
    out[filled] = total[filled] / weight[filled, None]
    return out, filled


def phase_ref(mean, covered, masks):
    if covered[0].any() or covered[-1].any() or covered[:, 0].any() or covered[:, -1].any():
        raise ValueError("edge")
    squares = {pid: 0.0 for pid in masks}
    for dy in (0, 1):
        for dx in (0, 1):
            pic = np.roll(mean, (-dy, -dx), axis=(0, 1))
            small, _ = shrink_ref(pic, np.roll(covered, (-dy, -dx), axis=(0, 1)))
            shipped = small.astype(np.float16).astype(np.float32)
            back = shipped.repeat(2, axis=0).repeat(2, axis=1)
            diff = np.roll(back.astype(np.float64) - pic, (dy, dx), axis=(0, 1))
            for pid, mask in masks.items():
                if mask.any():
                    squares[pid] += float(np.mean(diff[mask] ** 2))
    return {pid: float(np.sqrt(total / 4.0)) for pid, total in squares.items()
            if masks[pid].any()}


def grid_case(rng, n2, dtype):
    pic = (rng.random((n2, n2, 3)) * rng.choice([0.01, 1.0, 300.0])).astype(dtype)
    covered = np.zeros((n2, n2), dtype=bool)
    covered[3:n2 - 3, 3:n2 - 3] = rng.random((n2 - 6, n2 - 6)) > 0.35
    left = covered.copy()
    left[:, n2 // 2:] = False
    return pic, covered, {"left": left, "all": covered, "none": np.zeros_like(covered),
                          "dot": np.eye(n2, dtype=bool) & covered}


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n2", [8, 30, 64])
def test_shrink_and_phase_error_equal_the_reference(n2, dtype):
    rng = np.random.default_rng(n2)
    for _ in range(4):
        pic, covered, masks = grid_case(rng, n2, dtype)
        got, want = shrink_covered(pic, covered), shrink_ref(pic, covered)
        assert same(got[0], want[0]) and same(got[1], want[1])
        judged = {name: np.flatnonzero(mask) for name, mask in masks.items()}
        assert phase_error(pic, covered, judged) == phase_ref(pic, covered, masks)
        assert "none" not in phase_error(pic, covered, judged)


def test_a_block_with_no_covered_texel_stays_zero():
    pic = np.full((4, 4, 3), 7.0, dtype=np.float32)
    covered = np.zeros((4, 4), dtype=bool)
    covered[0, 0] = True
    small, filled = shrink_covered(pic, covered)
    assert filled.tolist() == [[True, False], [False, False]]
    assert same(small, shrink_ref(pic, covered)[0]) and not small[1].any()


def test_bake_grid_module_is_the_one_blender_imports():
    assert bake_grid.phase_error is phase_error


# ---- merge_collinear ------------------------------------------------------------------------

def merge_ref(segs, tol):
    """`merge_collinear` one pair at a time: the first later segment that joins, then again."""
    segs = [(np.array(p, float), np.array(q, float)) for p, q in segs
            if np.linalg.norm(np.array(q) - np.array(p)) > tol]
    i = 0
    while i < len(segs):
        merged = True
        while merged:
            merged = False
            p, q = segs[i]
            d = q - p
            length = np.linalg.norm(d)
            d = d / length
            for j in range(i + 1, len(segs)):
                r, s = segs[j]

                def off(x, p=p, d=d):
                    return np.linalg.norm((x - p) - ((x - p) @ d) * d)

                if off(r) > tol or off(s) > tol:
                    continue
                tr, ts = sorted(((r - p) @ d, (s - p) @ d))
                if tr > length + tol or ts < -tol:
                    continue
                segs[i] = (p + min(0.0, tr) * d, p + max(length, ts) * d)
                del segs[j]
                merged = True
                break
        i += 1
    return segs


def outline_cells(rng, lines, cells, wobble):
    """Segments along `lines` random lines, cut into cells, some missing, in random order and
    direction, each end moved by up to `wobble`."""
    out = []
    for _ in range(lines):
        start, along = rng.random(3) * 4, rng.normal(size=3)
        marks = np.sort(rng.random(cells + 1))
        for a, b in itertools.pairwise(marks):
            if rng.random() > 0.15:
                ends = [start + t * along + rng.uniform(-wobble, wobble, 3) for t in (a, b)]
                out.append(tuple(ends if rng.random() > 0.5 else ends[::-1]))
    return [out[i] for i in rng.permutation(len(out))]


@pytest.mark.parametrize("wobble", [0.0, 1e-6, 0.9e-5, 3e-5])  # under, near and over the tolerance
def test_joined_segments_equal_the_reference(wobble):
    rng = np.random.default_rng(7)
    joined = 0
    for lines, cells in ((1, 1), (1, 30), (4, 12), (12, 5)):
        for _ in range(5):
            segs = outline_cells(rng, lines, cells, wobble)
            got, want = merge_collinear(segs, 1e-5), merge_ref(segs, 1e-5)
            assert np.array_equal(np.array(got), np.array(want))
            joined += len(segs) - len(got)
    assert joined > 50 or wobble == 3e-5


def test_joining_nothing_gives_nothing():
    dot = (np.zeros(3), np.zeros(3))
    assert merge_collinear([], 1e-5) == [] == merge_collinear([dot], 1e-5)
