"""Where the unwrap cuts a tube or a cord open: along the faces the stage's cameras see least.

A seam's light step shows where a person looks at it (Sheffer and Hart, "Seamster: Inconspicuous
Low-Distortion Texture Seam Layout", IEEE Visualization 2002: seams are placed where they are
least visible). `cut_tube` and `cut_torus` weigh each edge by its length times the picture share
at its two ends (`vertex_shows`: the mean over the faces round a vertex of what `Shows` gives). Two pieces of `bake_fixtures.py`:

`cord`: the cord ring (`CORD_MESH`) lying on a cushion slab, seen by eight cameras above it. Every
face is flagged seen, as the rays and the ring flag an armchair cord's faces; the underside,
against the slab, shows nothing. The shortest loop along it runs round its inner side, which the
cameras see well.
`raised_cord`: the same ring floating 2 cm over the slab, with four more cameras at the slab's
height beyond its edge: flags from the bake's own `see` and `add_ring`, and every face shows
something, its underside only at a graze.
`arc`: the open arc tube (`ARC_MESH`) floating over a panel (`arc_on_panel`): flags from the
bake's own `see` and `add_ring`, every face seen; its underside shows only at a graze. The
shortest path along it runs on its inner side, which `near` sees close.

The planted faults are the old cost (a seen face or not, then the length), the length alone, and
a face the flags call seen counted as shown though no ray reaches it (a ring face).
"""

import json
from pathlib import Path

import numpy as np
import pytest
from bake_fixtures import (
    ARC_CAMERAS,
    ARC_LIGHTS,
    ARC_MESH,
    ARC_PANEL,
    CORD_CAMERAS,
    CORD_MESH,
    RAISED_CORD_CAMERAS,
    RAISED_CORD_MESH,
    make_scene,
    write_stage,
)
from run_limits import HANG

from model_kit import bake
from model_kit.blender import runner
from model_kit.core.bake_data import load_bake
from model_kit.core.checks import seam_jump

pytestmark = pytest.mark.blender

SCRIPT = """
import heapq
import json
import math
from pathlib import Path

import bmesh
import bpy
import numpy as np

from model_kit.blender import runner

source, cases = runner.script_args()
code = Path(source).read_text().rstrip()
assert code.endswith("main()")
ns = {"__name__": "bake_render_under_test", "__file__": source}
exec(compile(code[: -len("main()")], source, "exec"), ns)
B = lambda p: (p[0], -p[2], p[1])  # glTF to Blender axes


def made(name, points, faces, smooth):
    bm = bmesh.new()
    vs = [bm.verts.new(B(p)) for p in points]
    for f in faces:
        bm.faces.new([vs[i] for i in f]).smooth = smooth
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def box(x0, x1, y0, y1, z0, z1):
    pts = [(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]
    faces = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
    return pts, faces


def old_cost(flags):  # the cost before: how many seen faces an edge borders, then its length
    return lambda e, at: (sum(1 for f in e.link_faces if flags[f.index]), e.calc_length())


def shown_along(e, rho):
    # what a cut along edge `e` shows, measured here and not by the code under test: its length
    # times the mean of its two ends' shares, each end's share the area-weighted mean of the
    # picture shares `rho` of the faces round it
    ends = []
    for v in e.verts:
        area = [f.calc_area() for f in v.link_faces]
        ends.append(sum(a * rho[f.index] for a, f in zip(area, v.link_faces)) / sum(area))
    return e.calc_length() * (ends[0] + ends[1]) / 2


def least(bm, cost, sources, goal):
    # the least summed `cost` from `sources` to a vertex in `goal(vertex, lift)`, over states
    # (vertex, lift): an edge across the half-plane at angle pi round the ring axis (Blender z)
    # changes the lift by one, so a path from (v, 0) to (v, 1) is a closed path once along.
    # Lifts past one either way are left out: edges that show nothing would go round for ever.
    ang = {v.index: math.atan2(v.co.y, v.co.x) for v in bm.verts}
    dist = {s: 0.0 for s in sources}
    heap = [(0.0, s) for s in sources]
    while heap:
        d, (v, lift) = heapq.heappop(heap)
        if d > dist[(v, lift)]:
            continue
        if goal(v, lift):
            return d
        for e in bm.verts[v].link_edges:
            if e not in cost:
                continue
            w = e.other_vert(bm.verts[v]).index
            step = ang[w] - ang[v]
            nl = lift + (1 if step < -math.pi else -1 if step > math.pi else 0)
            if abs(nl) > 1:  # a closed path once along needs no more
                continue
            nd = d + cost[e]
            if nd < dist.get((w, nl), math.inf):
                dist[(w, nl)] = nd
                heapq.heappush(heap, (nd, (w, nl)))
    return math.inf


def branches(cut_edges):
    # the cut graph's branches between its vertices of degree 3 or more: (ends, edges)
    at = {}
    for e in cut_edges:
        for v in e.verts:
            at.setdefault(v.index, []).append(e)
    nodes = {v for v, es in at.items() if len(es) != 2}
    out, used = [], set()
    for n in nodes:
        for e in at[n]:
            if e in used:
                continue
            path, v = [], n
            while True:
                used.add(e)
                path.append(e)
                v = e.other_vert(e.verts[0] if e.verts[0].index == v else e.verts[1]).index
                if v in nodes:
                    break
                e = next(x for x in at[v] if x not in used)
            out.append(((n, v), path))
    return out


def turns(bm, path, start):
    # how many times a path from vertex `start` along `path` goes round the ring axis
    total, v = 0.0, start
    for e in path:
        w = e.other_vert(bm.verts[v]).index
        a, b = bm.verts[v].co, bm.verts[w].co
        d = math.atan2(b.y, b.x) - math.atan2(a.y, a.x)
        total += (d + math.pi) % (2 * math.pi) - math.pi
        v = w
    return round(total / (2 * math.pi))


out = {}
for name, case in json.loads(Path(cases).read_text()).items():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    body = made("body", *box(*case["body"]), smooth=False)
    tube = made("tube", case["points"], case["faces"], smooth=True)
    bpy.context.view_layer.update()
    still = {"p": [body, tube]}
    spec = {"cameras": list(case["cameras"].values())}
    if case["flags"] == "see":
        flags = ns["add_ring"](spec, still, ns["see"](spec, still))["tube"]
    else:
        flags = np.ones(len(tube.data.polygons), dtype=bool)
    truth = ns["Shows"](spec, still)
    rho = truth(tube, np.arange(len(tube.data.polygons)))
    weighs = {
        "shows": lambda f: truth(tube, f),
        "old": lambda f: np.ones(len(f)),
        "length": lambda f: np.zeros(len(f)),
        # a face the flags call seen, though no ray reaches it, counted as a seen face shows
        "ring_full": lambda f: np.where(rho[f] > 0, rho[f], rho[rho > 0].mean()),
    }
    real_cost = ns["edge_cost"]
    result = {"flags_seen": int(flags.sum()), "faces": len(flags),
              "unshown": int((rho == 0).sum()), "variants": {}}
    for variant, weigh in weighs.items():
        ns["edge_cost"] = old_cost(flags) if variant == "old" else real_cost
        bm = bmesh.new()
        bm.from_mesh(tube.data)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        region, shapes, cuts = ns["smooth_regions"](bm, flags, weigh)
        ns["edge_cost"] = real_cost
        shown = {e: shown_along(e, rho) for e in bm.edges}
        cut = [bm.edges[i] for i in cuts[0]]
        got = {"shapes": shapes, "cut_shown": sum(shown[e] for e in cut),
               "cut_length": sum(e.calc_length() for e in cut)}
        if case["kind"] == "tube":
            ends = ns["border_loops"]([e for e in bm.edges if len(e.link_faces) == 1])
            inner = {e: c for e, c in shown.items() if len(e.link_faces) == 2}
            got["least"] = least(bm, inner, [(v, 0) for v in ends[0]],
                                 lambda v, lift, goal=ends[1]: v in goal)
        else:
            along = []
            for (a, b), path in branches(cut):
                along.append((turns(bm, path, a), sum(shown[e] for e in path), a, b))
            # the cut's loops: a figure eight (one node, two loop branches) or a theta (two
            # nodes, three branches, each pair a loop); the long cut is the cheapest loop that
            # goes once along the ring
            loops = []
            if all(a == b for _, _, a, b in along):
                loops = [(t, s) for t, s, _, _ in along]
            else:
                for i in range(len(along)):
                    for j in range(i + 1, len(along)):
                        loops.append((along[i][0] - along[j][0], along[i][1] + along[j][1]))
            got["long_shown"] = min((s for t, s in loops if abs(t) == 1), default=None)
            crossing = [e for e in bm.edges
                        if abs(math.atan2(e.verts[0].co.y, e.verts[0].co.x)
                               - math.atan2(e.verts[1].co.y, e.verts[1].co.x)) > math.pi]
            sources = {v.index for e in crossing for v in e.verts}
            got["least"] = min(least(bm, shown, [(s, 0)], lambda v, lift, s=s: (v, lift) == (s, 1))
                               for s in sources)
        result["variants"][variant] = got
        bm.free()
    out[name] = result
print("SHOWS " + json.dumps(out), flush=True)
runner.done()
"""

CASES = {
    "cord": {"kind": "torus", "flags": "all", "points": CORD_MESH[0], "faces": CORD_MESH[1],
             "body": ARC_PANEL, "cameras": CORD_CAMERAS},
    "raised_cord": {"kind": "torus", "flags": "see", "points": RAISED_CORD_MESH[0],
                    "faces": RAISED_CORD_MESH[1], "body": ARC_PANEL,
                    "cameras": RAISED_CORD_CAMERAS},
    "arc": {"kind": "tube", "flags": "see", "points": ARC_MESH[0], "faces": ARC_MESH[1],
            "body": ARC_PANEL, "cameras": ARC_CAMERAS},
}
PLANTS = ("old", "length", "ring_full")


@pytest.fixture(scope="module")
def cuts(tmp_path_factory) -> dict:
    """Each case's cut, for the real cost and each planted one, run once in Blender."""
    script = tmp_path_factory.mktemp("shows") / "shows.py"
    script.write_text(SCRIPT)
    # in a file: Linux refuses a single argument over 128 KiB (MAX_ARG_STRLEN)
    cases = script.with_name("cases.json")
    cases.write_text(json.dumps(CASES))
    result = runner.run_blender(script, [str(bake.SCRIPT), str(cases)], timeout=HANG)
    assert result.ok, result.log[-2000:]
    line = next(ln for ln in result.log.splitlines() if ln.startswith("SHOWS "))
    return json.loads(line[len("SHOWS "):])


def long_cut_is_least(cord: dict) -> bool:
    """The cord's loop along it shows no more than the least any closed path along it shows."""
    return cord["long_shown"] <= cord["least"] * (1 + 1e-9)


def tube_cut_is_least(arc: dict) -> bool:
    """The tube's cut shows no more than the least any path from end to end shows."""
    return arc["cut_shown"] <= arc["least"] * (1 + 1e-9)


def test_the_cases_hold_what_they_claim(cuts):
    # every face flagged seen: the old cost has no unseen band to hide the cut in
    for name, case in cuts.items():
        assert case["flags_seen"] == case["faces"], (name, case)
        for got in case["variants"].values():
            assert got["shapes"] == [CASES[name]["kind"]], (name, got)
    # the lying cord's underside shows nothing; every face of the others shows something
    assert cuts["cord"]["unshown"] > 0, cuts["cord"]
    assert cuts["raised_cord"]["unshown"] == 0 and cuts["arc"]["unshown"] == 0, cuts


@pytest.mark.parametrize("name", ["cord", "raised_cord"])
def test_a_cord_is_cut_along_where_it_shows_least(cuts, name):
    cord = cuts[name]["variants"]["shows"]
    print(name, json.dumps({k: v for k, v in cord.items() if k != "shapes"}))
    assert long_cut_is_least(cord), cord


def test_a_tube_is_cut_where_it_shows_least(cuts):
    arc = cuts["arc"]["variants"]["shows"]
    print(json.dumps({k: v for k, v in arc.items() if k != "shapes"}))
    assert tube_cut_is_least(arc), arc


@pytest.mark.parametrize("plant", PLANTS)
def test_each_planted_cost_is_caught(cuts, plant):
    # the same assertions turn red on each planted cost. Where every face shows something (the
    # raised cord, the arc), a ring face counted as shown changes nothing, so that plant is caught
    # on the lying cord alone.
    got = {name: case["variants"][plant] for name, case in cuts.items()}
    print(plant, json.dumps(got))
    assert not long_cut_is_least(got["cord"]), got["cord"]
    if plant != "ring_full":
        assert not long_cut_is_least(got["raised_cord"]), got["raised_cord"]
        assert not tube_cut_is_least(got["arc"]), got["arc"]


# CHOICE: 512 shipped texels a metre, the density the armchair bar's cords bake at (its stage's
# 256 at its nearest view of 0.5 m); the arc's view is 1 m, so its stage says 512.
ARC_TEXELS = 512


@pytest.fixture(scope="module")
def arc_bakes(tmp_path_factory) -> dict:
    """The arc scene baked twice: with each seen face showing one (the cost before, through the
    `shows` test hook) and with the cameras' picture share. {"before"|"after": (folder, log)}."""
    root = tmp_path_factory.mktemp("arc")
    bar = make_scene(root, "arc_on_panel")
    stage = write_stage(bar / "stage.json", "arc_on_panel", mode="full", lights=ARC_LIGHTS,
                        layers=("key",), cameras=ARC_CAMERAS, texels_per_m=ARC_TEXELS)
    out = {}
    for name, skip in (("before", ["shows"]), ("after", [])):
        spec = bake.plan_bake(bar / "scene", stage).spec()
        folder = root / name
        spec["out"] = str(folder / "bake")
        spec["skip"] = skip
        result = runner.run_blender(bake.SCRIPT, [json.dumps(spec)], timeout=HANG)
        assert result.ok, result.log[-2000:]
        out[name] = (folder, result.log)
    return out


def cut_steps(folder: Path) -> np.ndarray:
    """The light step (`seam_jump`'s own measure) across each read seam edge of the arc: its
    seams are its one cut, the panel's faces meeting at hard edges."""
    data = load_bake(folder)
    reads = seam_jump._reads(data, "arc/body")
    sides = seam_jump._sides(data.layers["key"].pixels, reads)
    return seam_jump._steps(sides)[reads.read]


def test_the_light_step_across_the_cut_falls(arc_bakes):
    before, after = (cut_steps(arc_bakes[k][0]) for k in ("before", "after"))
    print(f"before: {len(before)} read edges, step mean {before.mean():.5f} max {before.max():.5f}")
    print(f"after: {len(after)} read edges, step mean {after.mean():.5f} max {after.max():.5f}")
    assert len(before) and len(after)
    assert after.max() < before.max() and after.mean() < before.mean()


def test_seam_jump_is_quiet_after(arc_bakes):
    for name, (folder, log) in arc_bakes.items():
        print(name, [ln for ln in log.splitlines() if ln.startswith(("REGIONS", "STRIPS", "SEE"))])
        print(name, seam_jump._jumps(load_bake(folder)), seam_jump._unread(load_bake(folder)))
    data = load_bake(arc_bakes["after"][0])
    assert seam_jump._jumps(data) == [] and seam_jump._unread(data) == []
