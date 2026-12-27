"""One home for verdict constants and vocabularies.

A module-level number outside `core/tolerances.py` is either a verdict limit (a check compares
a measured value against it to decide pass or fail), which belongs in `tolerances.py`, or it
is listed in REGISTRY with the category that says why it may stay. Each fact has one
authoritative home, so a limit is never copied (Hunt and Thomas, The Pragmatic Programmer, 1999,
"DRY").
"""

import ast
import symtable
import typing
from pathlib import Path
from typing import Literal

import pytest

from model_kit.core import kinds
from model_kit.core.manifest import forms as manifest_forms
from model_kit.core.manifest import records, stage

REPO = Path(__file__).resolve().parents[1]
PACKAGE = REPO / "src" / "model_kit"
HOME = "core/tolerances.py"

CATEGORIES = frozenset({
    "float guard", "sampling", "plant", "budget", "axis", "units", "version", "layout",
    "grower model", "build geometry", "card copy", "read point", "exporter value",
    "builder stop",
})

# Roots the scan walks, repo-relative: the whole package.
SCANNED: tuple[str, ...] = ("src/model_kit",)

# "<module>.<NAME>" (dotted from src/model_kit) -> category. A name whose category is unclear
# is settled by one question: does a check compare a measured value against it to decide
# pass or fail? Yes: it lives in tolerances.py, not here.
_BY_CATEGORY = {
    # Rounding and zero tests. None is compared with a measured value to decide pass or fail.
    "float guard": """
        core.checks._contact.SKIN_OF_NOISE
        core.forms._FRAME_MIN core.forms._NORMAL_STEP
        core.geom.DEGENERATE_SHARE core.geom.NO_DIRECTION core.geom.TIE_DISTANCE
        core.geom._BOUND_SLACK core.geom._CUT_WELD_OF_SIZE core.geom._NO_AREA core.geom._NO_EDGE
        core.geom._NO_SPAN core.geom._PARALLEL core.geom._PLANE_SLACK core.geom._RAY_EDGE_SLACK
        core.geom._RAY_T_MIN core.geom._SLAB_PAD
        core.grow.shape.FLAT_EPS core.grow.shape.KEEP_EPS core.grow.shape.LEAF_FRAME_EPS
        core.grow.shape.CELL_DECIMALS core.grow.shape.STATE_DECIMALS
        core.grow.shape.PIPE_DECIMALS
        core.grow.shape.PERP_EPS core.grow.shape.PETIOLE_FLAT_EPS core.grow.shape.SEAT_T_EPS
        core.grow.shape.SEGMENT_EPS core.grow.shape.TRANSPORT_EPS
        core.manifest.forms.AXIS_PARALLEL_SINE core.manifest.rig.LIMIT_SLACK_RAD
        core.scene.DUE_SLACK_FRAMES
        blender.export.STEP_TOL blender.export.UNIT_SCALE_TOL blender.build.SAME_POINT_OF_SIZE
        blender.export.ZERO_LOCATION_TOL core.grow.shape.WELD_DECIMALS
        core.grow.shape.WELD_REACH blender.soft._FRAME_MIN
        blender.bake_render.FIT_TOL blender.bake_render.VIEW_SLACK
        blender.bake_render.TIE_FLOAT32_ULPS
        core.stage_lights.STAGE_ROUNDING
        blender.bake_render.SOLVER_ANGLES
        core.checks._turned._END
        core.islands.WELD core.islands.SAME_UV core.islands.SAME_NORMAL
    """,
    # How far a Blender step's own result may be off before the step stops with a `ManifestError`:
    # an armature that moves in the world during a clip, islands the packer resized. Each is
    # compared with a measured value, but by the builder and never by a check of the gate.
    "builder stop": """
        blender.bake_render.DENSITY_TOL blender.export.WORLD_DRIFT_TOL
    """,
    # How finely a check or a measure looks: counts of probes, rings, points and samples.
    "sampling": """
        core.checks._contact.FACE_WAYS
        core.scene.HOLE_OF_STEP
        core.checks.bend_quality.SLICES core.checks.branching._pairs.PLACE_SAMPLES
        core.islands.ALONG core.islands.LANDINGS core.islands.WIDTH_STEP
        core.checks.branching.skeleton_match._OFFSETS
        core.geom.CUT_SAMPLES core.manifest.forms.MIN_RINGS core.manifest.forms.MIN_SEGMENTS
        core.pose.stress.FPS
        blender.build.FILL_GRID blender.soft.SEAT_RAY_MARGIN blender.bake_render.RAYS_LONG_SIDE
        blender.bake_render.SHOW_POINTS blender.bake_render.AIM_STEPS
        blender.bake_strips.THICK_EXACT blender.bake_strips.THICK_GRID
        blender.patterns.SAMPLES core.lamp_light.ANGLE_STEP
    """,
    # How hard a planted fault pushes, and how many it tries.
    "plant": """
        core.checks.bend_quality.PINCH_PLANT
        core.checks.lightmap_density.PLANT_FACTOR core.checks.pieces.DUMMY_SIDE
        core.checks.joints._NEAR
        core.checks.lightmap_overlap.DUMMY_TEXELS core.checks.seam_jump.DUMMY_CELL
        core.checks.seam_jump.BRIGHTEN core.checks.seam_jump.STEP_SIGMAS
        core.checks.inset_seat.SINK_STEPS
        core.checks.near_crease.BEND_OF_CREASE core.checks.near_crease.PLANT_EDGES
        core.checks.near_crease.RAISE_OF_CREASE
        core.checks.overlap.ROOM_FRACTIONS core.checks.overlap._PROBE_RATIO
        core.checks.stress_poses.PLANT_BEYOND
        core.checks.stress_poses.PLANT_VERTICES
    """,
    # Memory, time and iteration caps: they change how long a run takes, never an answer.
    # `_pairs.GRID_ENTRIES_PER_BOX` and `_pairs._INDEX_LIMIT` decide only whether the grid route
    # of `_box_pairs` runs or the x sweep does; both return the same pairs in the same order.
    "budget": """
        core.bvh.BVH_LEAF core.bvh.SEED_STRIDE core.bvh.START_PAIRS
        core.checks.branching._pairs.CHUNK core.checks.clearance.CHUNK
        core.checks.branching._pairs.GRID_ENTRIES_PER_BOX core.checks.branching._pairs._INDEX_LIMIT
        core.checks.branching.reference_range.INSIDE_HULL_OF_SPAN
        core.geom.LEAF_SIZE
        core.geom.PAIR_BLOCK core.geom.PAIR_BUDGET core.geom._MORTON_BITS core.geom.PARALLEL_SHARE
        core.geom._RANK_KEY_LIMIT
        core.checks.overlap._MOST_PROBES core.checks.seam_jump.NEAR_CHUNK
        core.grow.shape.PAIR_CHUNK core.solve.SOLID_STEPS core.solve.STEPS
        cli.PROFILE_TIMEOUT sheet.RENDER_TIMEOUT bake.BAKE_TIMEOUT compare.COMPARE_TIMEOUT
        blender.bake_render.FILL blender.bake_render.MAX_ATLAS
        blender.bake_strips.THICK_CHUNK
        blender.bake_strips.THICK_POINTS
        blender.cloth.SMOOTH_LEVELS blender.cloth.SETTLE_PASSES
    """,
    # Where a check reads the picture. Unlike a sampling count, `islands.INSETS` CHANGES the
    # answer a little (the extrapolation is exact for a linear light only), and the threshold's
    # `sqrt(5)` assumes the far read is at twice the near one's depth; changing that means
    # re-deriving the threshold.
    "read point": """
        core.islands.INSETS
    """,
    # Directions and frame conventions.
    "axis": """
        core.checks.pieces.Y
        core.grow.shape.SOIL_Y core.manifest.forms.DECAL_ALONG core.rig.AT_REST
        blender.soft._AWAY blender.soft._FRONT blender.soft._UP
    """,
    # Unit conversions, and how a value is printed.
    "units": """
        core.checks.trace._PRINT_DIGITS core.grow.shape.FULL_TURN_DEG
        core.checks.export_hygiene.QUARTER_TURN
        core.grow.shape.HALF_TURN_DEG core.grow.shape.QUARTER_TURN_DEG
        blender.soft.META_ELLIPSOID_RADIUS blender.soft.META_SIZE_LIMIT
        blender.soft.META_SURFACE_PER_RADIUS
        blender.soft.META_THRESHOLD core.manifest.forms.META_FIELD_PEAK
    """,
    # A fixed external contract (a file format, an exit code), not a verdict.
    # `units.MAX_DEPTH_BITS` is the widest integer depth format Khronos's "Depth Buffer Precision"
    # page lists (32 bits; the source is cited beside it in units.py). It bounds what a style may
    # declare, so a declaration is refused or accepted; no measured value is compared with it.
    "version": """
        core.bake_record.VERSION core.gate.CANNOT_START core.glb._CHUNK_HEAD core.glb._HEADER blender.export.MIN_BLENDER
        core.glb._WHITE
        core.units.MAX_DEPTH_BITS blender.grow.ALPHA_CUT
        blender.stage_scene.WHITE blender.stage_scene.UNIT
        core.exr._BLOCK_ROWS core.exr._DEFLATE_MOST core.exr._HALF core.exr._NOT_PLAIN core.exr._ZIP core.hdr_png.BIAS core.hdr_png.WORST
        core.islands.NORMAL_DIGITS
        core.lamp_light.SUN_ANGLE core.lamp_light.TRACK_EPS
    """,
    # The contact sheet's drawing numbers: paper, inks, cell sizes, the scale post. `sheet.py`
    # and `blender/sheet_render.py` only.
    "layout": """
        sheet.CELL sheet.HEAD_INK sheet.LABEL_COLUMN sheet.LABEL_INK sheet.MARGIN sheet.PAPER
        sheet.POST_FOOT_RADIUS sheet.POST_GAP sheet.POST_M sheet.TITLE_BAND sheet.TITLE_INK
        blender.sheet_render.CAMERA_DISTANCE blender.sheet_render.POST_COLOUR
        blender.sheet_render.POST_RADIUS
    """,
    # The builders' own modelling numbers (a bevel width). They shape a mesh; no check compares
    # a measured value against one.
    "build geometry": """
        blender.build.BEVEL core.grow.card_image._RIB_HALF_WIDTH
        blender.bake_render.COLLAPSE_AT blender.bake_render.MARGIN_PX
        blender.bake_render.SMART_STRETCH blender.bake_render.ROW_PX
        blender.bake_render.BAKE_MARGIN_PX
        blender.bake_render.DILATE_PX blender.bake_cut.CDT_CONSTRAINTS
        core.cloth.PIPING_CLEAR_OF_EYE core.cloth.RING_STEP core.cloth.ROUND_IN
        core.cloth.FIT_STEP core.cloth.FIT_ROUNDS core.cloth.EDGE_WELD core.cloth.PIECE_OF_COVER
        core.upholstery.FOLD_SPREAD core.upholstery.WIDTH_KEPT core.upholstery.LEAST_WITHIN core.upholstery.LEAST_TRIES
        core.upholstery.SAG_SAMPLES core.cloth.BALL_ROOM core.cloth.BALL_TIP core.upholstery.PAD_CORNER
        core.upholstery.PAD_EDGE core.upholstery.PAD_STEPS core.upholstery.PAD_TURN
        core.upholstery.CORD_TURN
        blender.patterns.GRAIN_LENGTH_M blender.patterns.GRAIN_SPACING_M
        blender.patterns.GRAIN_DETAIL blender.patterns.NOISE_LOW blender.patterns.NOISE_HIGH
        blender.patterns.PLANK_SLICE blender.patterns.PLANK_TONE_SPREAD
        blender.patterns.GRAIN_RELIEF_M blender.patterns.SEAM_DEPTH_M
        blender.patterns.SEAM_WIDTH_M blender.patterns.ROUGH_LINE blender.patterns.ROUGH_PORE
        blender.patterns.ROUGH_SEAM blender.patterns.WOOD_BUMP_DISTANCE
        blender.patterns.SLUB_LENGTH_M blender.patterns.SLUB_TONE blender.patterns.SLUB_WIDTH
        blender.patterns.THREAD_FILL blender.patterns.THREAD_RELIEF
        blender.patterns.UNDER_SHADE blender.patterns.ROUGH_THREAD blender.patterns.ROUGH_GAP
        core.manifest.records.NAP_M blender.patterns.NAP_SHARE blender.patterns.NAP_RELIEF_M
        blender.patterns.PATCH_DETAIL blender.patterns.ROUGH_PILE blender.patterns.ROUGH_PILE_DARK
    """,
    # A number Blender's glTF exporter owns, which a pack refuses so the file keeps what the
    # pack says. `test/blender` holds the test that it equals the add-on's own number.
    "exporter value": """
        core.manifest.records.EXPORTER_COAT_ROUGHNESS core.manifest.records.COAT_ROUGHNESS_WINDOW
        core.manifest.records.GLTF_IOR
    """,
    # The card copy: Razel's foliage.js numbers, named in `cards.py`, and the budget draws
    # around them. Not a check's limit.
    "card copy": """
        core.grow.cards.AO_BOOST core.grow.cards.AO_MIX core.grow.cards.AO_RAYS
        core.grow.cards.AO_REACH_M core.grow.cards.BURIED core.grow.cards.CARD_TILT
        core.grow.cards.FADE_IN core.grow.cards.HIDDEN
        core.grow.cards.LEAF_DENSITY core.grow.cards.ROUNDNESS core.grow.cards.SHOWN_CUT
        core.grow.cards.SIZE_DRAW core.grow.cards.SPREAD_JITTER core.grow.cards._TRIANGLES
    """,
    # The grower's own model numbers: rules-file territory.
    "grower model": """
        core.grow.buds.TERMINAL core.grow.card_image.PAINTED_SHARE core.grow.rules.FIT_SEEDS
        core.grow.shape.CLEAR_SUBSTEPS core.grow.shape.CONE_POINT_OF_RADIUS
        core.grow.shape.DOME_POINT_OF_RADIUS core.grow.shape.DOME_RINGS
        core.grow.shape.FLARE_HEIGHT_OF_RADIUS
        core.grow.shape.FILLET_RADIUS_OF_TUBE_RADIUS core.grow.shape.FLARE_RINGS
        core.grow.shape.LEAF_BLADE_CENTRE core.grow.shape.LEAF_FOLD
        core.grow.shape.LEAF_PETIOLE_HALF_WIDTH_OF_TIP_RADIUS
        core.grow.shape.LEAF_PETIOLE_TIP_OF_BLADE core.grow.shape.LOBE_MAX_HALF_WIDTH_DEG
        core.grow.shape.LOBE_OF_ROOT_RADIUS core.grow.shape.LOBE_SPREAD
        core.grow.shape.PETIOLE_START_OF_RADIUS
        core.grow.shape.RELAY_SHARE_OF_ANGLE core.grow.shape.ROOT_BELOW_HORIZONTAL_DEG
        core.grow.shape.ROOT_DROOP core.grow.shape.ROOT_JITTER_DEG
        core.grow.shape.ROOT_LENGTH_OF_RADIUS core.grow.shape.ROOT_RADIUS_OF_TRUNK
        core.grow.shape.ROOT_SEGMENTS core.grow.shape.ROOT_TIP_OF_BASE core.grow.shape.SCALE_MAX
        core.grow.shape.SCALE_MIN core.grow.shape.SELF_PIECE_OF_WINDOW
        core.grow.shape.SELF_WINDOW_OF_RADII core.grow.shape.SHADOW_CELL_OF_INTERNODE
        core.grow.shape.SIBLING_MIN_ANGLE_DEG core.grow.shape.STOP_SHORT_PASSES
        core.grow.shape.TRUNK_SINK_OF_RADIUS
        core.grow.shape.ZONE_STEP_OF_RADIUS
    """,
}
REGISTRY: dict[str, str] = {
    name: category for category, names in _BY_CATEGORY.items() for name in names.split()
}


def _is_number(node: ast.expr) -> bool:
    if isinstance(node, ast.Constant):
        return isinstance(node.value, (int, float)) and not isinstance(node.value, bool)
    return (isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd))
            and _is_number(node.operand))


def _numeric(node: ast.expr) -> bool:
    """A number, a unary minus of one, a tuple of such, or a call or binary operation whose
    operands are all such values or upper-case names."""
    if _is_number(node):
        return True
    if isinstance(node, ast.Name):
        return node.id.isupper()
    if isinstance(node, ast.Tuple):
        return bool(node.elts) and all(_numeric(e) for e in node.elts)
    if isinstance(node, ast.BinOp):
        return _numeric(node.left) and _numeric(node.right)
    if isinstance(node, ast.UnaryOp):
        return _numeric(node.operand)
    if isinstance(node, ast.Call):
        args = [*node.args, *(k.value for k in node.keywords)]
        return bool(args) and all(_numeric(a) for a in args)
    return False


def _has_number(node: ast.expr) -> bool:
    """True when the value holds a literal number (a bare alias of another name is not a
    new number)."""
    return any(isinstance(n, ast.Constant) and _is_number(n) for n in ast.walk(node))


def _dotted(rel: str) -> str:
    """The dotted module path of `rel` (below `src/model_kit`); the package root is ""."""
    path = Path(rel)
    parts = path.with_suffix("").parts if path.suffix else path.parts
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def module_level_numbers_in_source(rel: str, source: str) -> list[str]:
    """Dotted names of the module-level upper-case numbers in `source`. `rel` is the path
    below `src/model_kit`. `core/tolerances.py` is skipped: it is the home."""
    if Path(rel).as_posix() == HOME:
        return []
    module = _dotted(rel)
    names = []
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        if not (_numeric(value) and _has_number(value)):
            continue
        names += [f"{module}.{t.id}" if module else t.id for t in targets
                  if isinstance(t, ast.Name) and t.id.isupper()]
    return names


def _prefix(root: str) -> str:
    """The dotted-name prefix of every name under the repo-relative `root`; "" for the whole
    package."""
    dotted = _dotted(Path(root).relative_to("src/model_kit").as_posix())
    return f"{dotted}." if dotted else ""


def module_level_numbers(roots: tuple[str, ...]) -> list[str]:
    """Every module-level upper-case number under the repo-relative `roots`, as dotted names
    below `src/model_kit`, sorted."""
    found = []
    for root in roots:
        for path in sorted((REPO / root).rglob("*.py")):
            rel = path.relative_to(PACKAGE).as_posix()
            found += module_level_numbers_in_source(rel, path.read_text())
    return sorted(found)


def _literal(cls: type, name: str):
    """The `Literal` type of field `name` on `cls`, with an optional `| None` taken off. The
    record module names the form types only under TYPE_CHECKING, so `forms` supplies them."""
    hint = typing.get_type_hints(cls, localns=vars(manifest_forms))[name]
    if typing.get_origin(hint) is Literal:
        return hint
    members = [a for a in typing.get_args(hint) if typing.get_origin(a) is Literal]
    assert len(members) == 1, f"{cls.__name__}.{name} is {hint}, not a Literal"
    return members[0]


# Each pair is a vocabulary tuple and the `Literal` it repeats: the type of the record field
# that the loader fills from the tuple.
VOCABULARIES: list[tuple[tuple, object]] = [
    (records.RECIPES, _literal(records.Recipe, "kind")),
    (kinds.RECIPES, _literal(records.Recipe, "kind")),
    (kinds.RECIPES + ("rigged",), kinds.PieceClass),
    (records.FINISHES, _literal(records.Listed, "finish")),
    (records.HELD, _literal(records.Listed, "held")),
    (records.BIND_MODES, _literal(records.Part, "bind")),
    (records.BIND_MODES, _literal(records.Bind, "mode")),
    (records.POSTURES, _literal(records.Use, "posture")),
    (records.POSTURES, _literal(records.Stand, "posture")),
    (records.SIDES, _literal(records.Hold, "side")),
    (records.AXES, _literal(records.MirrorSpec, "axis")),
    (records.PIECE_LIGHT_KINDS, _literal(records.PieceLight, "kind")),
    (stage.LIGHT_KINDS, _literal(stage.StageLight, "kind")),
    (stage.STAGE_MODES, _literal(stage.Stage, "mode")),
    (records.SIZE_CLASSES, _literal(records.Piece, "size_class")),
    (records.AUTHORING, _literal(records.Clip, "authoring")),
    (records.CLIP_POSTURES, _literal(records.Clip, "posture")),
    (manifest_forms.CAP_KINDS, _literal(manifest_forms.Cap, "kind")),
    (manifest_forms.BLENDS, _literal(manifest_forms.RingForm, "blend")),
    (manifest_forms.ELEMENT_KINDS, _literal(manifest_forms.Element, "kind")),
    (manifest_forms.FALLOFF_AXES, _literal(manifest_forms.Falloff, "along")),
]


def vocabulary_mismatches(pairs) -> list[str]:
    """One line per `(tuple, Literal)` pair whose values differ."""
    return [f"{tuple(tup)} != {typing.get_args(lit)}" for tup, lit in pairs
            if tuple(tup) != typing.get_args(lit)]


def test_every_module_number_is_registered_or_in_tolerances():
    unregistered = sorted(set(module_level_numbers(SCANNED)) - set(REGISTRY))
    assert unregistered == []


def test_registry_names_still_exist():
    """A stale registry entry fails, so the registry cannot outlive its constants."""
    scanned = set(module_level_numbers(SCANNED))
    prefixes = tuple(_prefix(root) for root in SCANNED)
    in_scope = {n for n in REGISTRY if n.startswith(prefixes)}
    assert sorted(in_scope - scanned) == []


# Registered numbers no kit module reads, each with its reason.
STATED_FOR_READERS = {
    "core.hdr_png.WORST",  # the packing's error, stated beside it; its own test holds it to that
    # what a caller of the solver sets its margins from (REFERENCE.md): no kit module solves a clip
    "core.tolerances.PRESS_MARGIN_SHARE", "core.tolerances.SOLID_MARGIN_OF_EFFECTOR",
}


def _module_names_read(source: str) -> set[str]:
    """The plain names that `source` reads from its module or from an import. A function's own
    variable is another thing, even when a module number has the same name."""
    read, tables = set(), [symtable.symtable(source, "<source>", "exec")]
    while tables:
        table = tables.pop()
        tables += table.get_children()
        read |= {s.get_name() for s in table.get_symbols() if s.is_referenced()
                 and (table.get_type() == "module" or s.is_global() or s.is_imported())}
    # Python inlines a comprehension that stands outside a function, and its table then leaves out
    # the module names that it reads.
    outside = [ast.parse(source)]
    while outside:
        node = outside.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        outside += ast.iter_child_nodes(node)
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            names = [n for n in ast.walk(node) if isinstance(n, ast.Name)]
            read |= ({n.id for n in names if isinstance(n.ctx, ast.Load)}
                     - {n.id for n in names if isinstance(n.ctx, ast.Store)})
    return read


def _loads(tree: ast.AST, module: str, source: str) -> set[str]:
    """The dotted names, below `src/model_kit`, that the code of `module` reads: its own by plain
    name, another module's by an import of the name or as an attribute of the imported module."""
    names, modules, stars = {}, {}, set()
    package, module = module.rpartition(".")[0], module.removesuffix("__init__").rstrip(".")
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            base = (node.module or "").removeprefix("model_kit").strip(".")
            if node.level:
                parts = package.split(".")[:len(package.split(".")) - node.level + 1]
                base = ".".join([*parts, node.module] if node.module else parts)
            for a in node.names:
                if a.name == "*":
                    stars.add(base)
                    continue
                full = f"{base}.{a.name}".strip(".")
                names[a.asname or a.name] = modules[a.asname or a.name] = full
        elif isinstance(node, ast.Import):
            for a in node.names:
                if a.asname and a.name.startswith("model_kit."):
                    modules[a.asname] = a.name.removeprefix("model_kit.")
    read = set()
    for name in _module_names_read(source):
        read.add(names.get(name, f"{module}.{name}"))
        if name not in names:
            read |= {f"{base}.{name}" for base in stars}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            whole = ast.unparse(node.value)
            read.add(f"{modules.get(whole, whole.removeprefix('model_kit.'))}.{node.attr}")
    return read


def _handed_on(tree: ast.AST, package: str) -> dict[str, str]:
    """The names a package's `__init__` imports to hand on: `<package>.<name>` -> where it is from."""
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            base = (node.module or "").removeprefix("model_kit").strip(".")
            if node.level:
                base = f"{package}.{node.module or ''}".strip(".")
            out |= {f"{package}.{a.asname or a.name}".strip("."): f"{base}.{a.name}".strip(".")
                    for a in node.names}
    return out


def unread(registry, sources: dict[str, str]) -> list[str]:
    """The registered names that no source of `sources` (dotted module -> code) reads."""
    trees = {module: ast.parse(text) for module, text in sources.items()}
    read = set().union(*(_loads(tree, module, sources[module]) for module, tree in trees.items()))
    for module, tree in trees.items():
        if module.endswith("__init__"):
            handed = _handed_on(tree, module.removesuffix("__init__").strip("."))
            read |= {home for name, home in handed.items() if name in read}
    return sorted(set(registry) - read)


def test_every_registered_number_is_read_by_the_kit():
    """A number that nothing reads tells its reader about a rule the kit no longer has."""
    sources = {".".join(path.relative_to(PACKAGE).with_suffix("").parts): path.read_text()
               for path in PACKAGE.rglob("*.py")}
    limits = module_level_numbers_in_source("core/other.py", (PACKAGE / HOME).read_text())
    limits = [name.replace("core.other.", "core.tolerances.") for name in limits]
    assert len(limits) > 50
    assert unread([*REGISTRY, *limits], sources) == sorted(STATED_FOR_READERS)


def test_a_number_read_only_by_name_in_another_module_is_unread():
    """Two modules that each hold an `EMPTY` do not hide each other's."""
    sources = {"a": "EMPTY = 0\n", "b": "EMPTY = 1\nprint(EMPTY)\n",
               "c": "C = 1\nD = 2\n", "d": "from model_kit import c\nfrom .c import D\nc.C + D\n"}
    assert unread(["a.EMPTY", "b.EMPTY", "c.C", "c.D"], sources) == ["a.EMPTY"]


@pytest.mark.parametrize("reader", [
    "import model_kit.core.a as y\ny.C", "import model_kit.core.a\nmodel_kit.core.a.C",
    "from model_kit.core.a import *\nprint(C)", "from model_kit.core import C\nprint(C)",
    "from model_kit import core\ncore.C"])
def test_a_number_is_read_however_its_module_is_imported(reader):
    sources = {"core.a": "C = 1\n", "core.__init__": "from model_kit.core.a import C\n", "d": reader}
    assert unread(["core.a.C"], sources) == []
    assert unread(["core.a.C"], {**sources, "d": "print(1)"}) == ["core.a.C"]


@pytest.mark.parametrize("reader", [
    "def f(C):\n    return C", "def f():\n    C = 2\n    return C", "x = [C for C in range(3)]",
    "class K:\n    def f(self):\n        C = 2\n        return lambda: C"])
def test_a_local_variable_of_the_same_name_reads_no_number(reader):
    assert unread(["a.C"], {"a": f"C = 1\n{reader}\n"}) == ["a.C"]


@pytest.mark.parametrize("reader", [
    "def f():\n    return C", "x = [C for _ in range(3)]", "class K:\n    x = C",
    "def f():\n    return lambda: C"])
def test_a_number_read_inside_a_function_is_read(reader):
    assert unread(["a.C"], {"a": f"C = 1\n{reader}\n"}) == []
    assert unread(["a.C"], {"a": "C = 1\n", "b": f"from model_kit.a import C\n{reader}\n"}) == []


def test_a_registry_name_has_one_category():
    names = [n for names in _BY_CATEGORY.values() for n in names.split()]
    assert sorted(n for n in set(names) if names.count(n) > 1) == []


def test_registry_categories_are_known():
    assert sorted({c for c in REGISTRY.values() if c not in CATEGORIES}) == []


def test_a_planted_constant_fails():
    src = "LIMIT = 0.3\n"
    assert module_level_numbers_in_source("core/checks/x.py", src) == ["core.checks.x.LIMIT"]


def test_recopied_weight_floor_in_bind_fails():
    """A second copy of the bind weight floor in `blender/bind.py` is found."""
    assert module_level_numbers_in_source("blender/bind.py", "WEIGHT_FLOOR = 0.001\n") == [
        "blender.bind.WEIGHT_FLOOR"]


def test_the_package_root_is_scannable():
    """The widened root is the package itself, whose dotted prefix is empty."""
    assert _prefix("src/model_kit") == ""
    assert _prefix("src/model_kit/core") == "core."
    assert module_level_numbers_in_source("cli.py", "LIMIT = 3\n") == ["cli.LIMIT"]
    assert module_level_numbers_in_source("__init__.py", "LIMIT = 3\n") == ["LIMIT"]


def test_the_scan_sees_tuples_calls_and_sums_but_not_tolerances_or_lowercase():
    src = ("A = (1, 2)\nB = -1.0\nC = math.radians(5.0)\nD = A * 2\nE = A\nF: float = 2.0\n"
           "g = 1.0\nH = 'x'\nI = (1, 'a')\n")
    assert module_level_numbers_in_source("m.py", src) == ["m.A", "m.B", "m.C", "m.D", "m.F"]
    assert module_level_numbers_in_source("core/tolerances.py", "LIMIT = 0.3\n") == []


def test_vocabulary_tuples_match_their_literals():
    assert vocabulary_mismatches(VOCABULARIES) == []


def test_a_planted_vocabulary_mismatch_fails():
    assert vocabulary_mismatches([(("a", "b"), Literal["a", "c"])]) != []
