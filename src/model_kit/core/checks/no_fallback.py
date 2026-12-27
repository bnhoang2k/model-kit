"""Check no-fallback: a missed anchor stops the build; it never falls back to a point.

Two parts.

**The build scripts.** `ctx.sources` holds each build script as text (`sources/<name>.py`). Each
is read as a syntax tree, and these fail:

- `<x>.get(<key>, <default>)` where `<x>` is a name or an attribute whose lowercase name has a
  token `anchor`, `hold`, `mount`, `clamp`, `seat` or `use` (or its plural). The tokens are the
  words of a snake_case or CamelCase name, so `mount_point`, `holds` and `AnchorMap` match and
  `amount`, `house` and `threshold` do not. A table read out of another (`pack["mounts"]`)
  or returned by a call (`load_mounts()`) counts when the word is a plural: `parts["clamp"]` is one
  clamp, and `clamp(x, 0, 1)` no table. One picked with `or` counts under its own name. A default there
  turns a missed lookup into a made-up point. Item `<file> get-default <name>`.
- the same `<x>.get(<key>)` with one argument: a miss returns `None`, which the build then
  carries as if it were a point. Item `<file> get-no-default <name>`.
- `<x>[<key>] if <key> in <x> else <default>` on the same watched names: the lookup written out
  by hand, with the default in the `else`. Both sides must name the same table and the same key
  (compared as syntax trees); `in <x>.keys()` and `not in` count too. Item `<file>
  conditional-index <name>`.
- the same as an `if` statement: one branch sets a name from `<x>[<key>]` and the other sets the
  same name from something else. A branch that raises is fine. Item `<file> conditional-set
  <name>`.
- `try:` with a lookup `<x>[<key>]` on a watched name, and an `except` that takes a missed key
  (`KeyError`, `LookupError`, `Exception`, `BaseException` or bare), sets or returns a value and
  neither raises nor ends the script (`sys.exit`): the miss is caught and replaced. One that prints
  and then returns a whole number, a bool or nothing reports the miss, and is fine. Item `<file>
  caught-miss <name>`.
- a `print` whose text holds `fallback` (any case) or `MISMATCH` (as written, upper case): a
  build that announces a mismatch and goes on. Item `<file> print <word>`.
- `except Exception: pass` (`...` for `pass` is the same; and a bare `except: pass`, or `BaseException`, alone or among the
  names of a tuple such as `except (Exception, KeyError): pass`): an error swallowed. Item
  `<file> except-pass`.

A finding names every line it covers. A scene with no `sources/` has nothing to read, so it is
`Unmeasured` ("skipped (no sources)": the run is `partial`, since the lint could not read the build
code). A source that does not parse raises.

**The lookup.** `anchor()` is run on a mount ref that no piece has, and it must raise
`AnchorMissing`. Item `anchor missing-mount`. This rule needs no sources, so it runs on every
scene. Two rules share the item: the lookup must raise (`returned a value`), and what it raises
must be `AnchorMissing` (`wrong error`). The plant for each is a stand-in lookup (`with_anchor`),
one that returns a default and one that raises a `KeyError`; a scene carries it to the check as
`anchor_fn`, which only a plant sets.

The other plants add a build script that holds each fault. They are listed in `PLANT_FAULTS`,
beside the script, and not read back from the scan: a plant that asked the scan for its items
could not tell a blind scan from a clean one. A test pins the list to the script. The lookup's
plants are always built; the gate skips one when the real lookup already fails its rule.
"""

from __future__ import annotations

import ast
import dataclasses
import re
from collections.abc import Callable, Collection
from dataclasses import dataclass
from typing import Any

from model_kit.core.checks.entries import unit
from model_kit.core.errors import AnchorMissing, ManifestError
from model_kit.core.manifest import Ref, anchor
from model_kit.core.metagate import Finding, PlantUnit, Unmeasured
from model_kit.core.scene import SceneCtx

NAME = "no-fallback"

# A `.get(key, default)` on a name with one of these as a token is a fallback to a point.
WATCHED = ("anchor", "hold", "mount", "clamp", "seat", "use")
# A print that holds one of these announces a fallback or a mismatch and carries on. `fallback`
# matches in any case; `MISMATCH` matches as written, the marker the build scripts print.
ANNOUNCED = ("fallback", "MISMATCH")
ANNOUNCED_ANY_CASE = ("fallback",)
# The errors an `except` ... `pass` may not swallow (a bare `except` is the same fault).
SWALLOWED = ("Exception", "BaseException")
# The errors a missed key raises.
MISSED = ("KeyError", "LookupError", *SWALLOWED)
# The calls that end a script, as a `raise` does.
ENDS = ("exit", "quit", "_exit", "abort")

GET_DEFAULT, GET_NO_DEFAULT = "get-default", "get-no-default"
CONDITIONAL_INDEX = "conditional-index"
CONDITIONAL_SET, CAUGHT_MISS = "conditional-set", "caught-miss"
PRINT, EXCEPT_PASS = "print", "except-pass"
RETURNED, WRONG_ERROR = "returned a value", "wrong error"

ANCHOR_ITEM = "anchor missing-mount"
MISSING_ID = "missing_mount"

PLANT_SOURCE = """\
mounts = {}
clamp = mounts.get('clamp', (0, 0, 0))
print('using the fallback point')
print('MISMATCH on clamp')
spot = holds.get(key)
seat = seats[key] if key in seats else (0, 0, 0)
try:
    work()
except Exception:
    pass
if key in uses:
    use = uses[key]
else:
    use = (0, 0, 0)
try:
    grip = clamps[key]
except KeyError:
    grip = (0, 0, 0)
"""

# What PLANT_SOURCE holds, as `<rule> <name>` (the item without its file name). A test pins this
# to what the scan finds in the script.
PLANT_FAULTS = (
    "get-default mounts",
    "print fallback",
    "print MISMATCH",
    "get-no-default holds",
    "conditional-index seats",
    "except-pass",
    "conditional-set uses",
    "caught-miss clamps",
)


@dataclass(frozen=True, eq=False)
class _StandInCtx(SceneCtx):
    """A scene that carries a stand-in for `anchor()`; only a plant builds one."""

    anchor_fn: Callable[..., Any] | None = None


def with_anchor(ctx: SceneCtx, fn: Callable[..., Any]) -> SceneCtx:
    """The scene with `fn` standing in for `anchor()` in the lookup rule."""
    base = {f.name: getattr(ctx, f.name) for f in dataclasses.fields(SceneCtx)}
    return _StandInCtx(**base, anchor_fn=fn)


# --- the build scripts ------------------------------------------------------------------------


def _name_of(node: ast.AST) -> str | None:
    """The name a value goes by: its own, or for a table read from another by a fixed key the key and
    for a call the function's (each only when it names many things, as a table does), and for
    `a or b` the first watched one."""
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) \
            and isinstance(node.slice.value, str):
        return node.slice.value if _many(node.slice.value) else None
    if isinstance(node, ast.Call):
        name = _name_of(node.func)
        return name if name and _many(name) else None
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
        names = [n for v in node.values if (n := _name_of(v))]
        return next((n for n in names if _watched(n)), names[0] if names else None)
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _tokens(name: str) -> list[str]:
    """The words of a name: between underscores and at the humps of a CamelCase name."""
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).lower().split("_")


def _watched(name: str) -> bool:
    """Whether a name has a watched token, in the singular or the plural, never a piece of a word."""
    return any(t in WATCHED or t.removesuffix("s") in WATCHED for t in _tokens(name))


def _many(name: str) -> bool:
    """Whether a name has a watched token in the plural: `mounts`, not `mount`."""
    return any(t.endswith("s") and t[:-1] in WATCHED for t in _tokens(name))


def _caught(node: ast.expr) -> list[ast.expr]:
    """The error names an `except` line catches: the elements of a tuple, or the one name."""
    return list(node.elts) if isinstance(node, ast.Tuple) else [node]


def _branches(node: ast.If | ast.IfExp) -> tuple[ast.Compare, Any, Any] | None:
    """(the test, the branch where the key is there, the branch where it is not) of a condition on
    `k in T` or `k not in T`, or None for another condition."""
    test = node.test
    if not (isinstance(test, ast.Compare) and len(test.ops) == 1):
        return None
    if isinstance(test.ops[0], ast.In):
        return test, node.body, node.orelse
    return (test, node.orelse, node.body) if isinstance(test.ops[0], ast.NotIn) else None


def _looks_up(value: ast.AST, test: ast.Compare) -> bool:
    """Whether `value` is `T[k]` for the `k in T` (or `k in T.keys()`) of `test`."""
    table = test.comparators[0]
    if isinstance(table, ast.Call) and not table.args and isinstance(table.func, ast.Attribute) \
            and table.func.attr == "keys":
        table = table.func.value
    return (isinstance(value, ast.Subscript) and ast.dump(test.left) == ast.dump(value.slice)
            and ast.dump(table) == ast.dump(value.value))


def _indexed_when_present(node: ast.IfExp) -> str | None:
    """The table's name in `T[k] if k in T else d`, or None when `node` is not that form."""
    if (parts := _branches(node)) is None:
        return None
    test, there, _ = parts
    return _name_of(there.value) if _looks_up(there, test) else None


def _set_in(body: list[ast.stmt]) -> dict[str, ast.expr]:
    """What each assignment of a branch sets, by the target as a syntax tree, with its value."""
    out = {}
    for stmt in body:
        if isinstance(stmt, ast.Assign):
            out.update({ast.dump(target): stmt.value for target in stmt.targets})
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            out[ast.dump(stmt.target)] = stmt.value
    return out


def _raises(body: list[ast.stmt]) -> bool:
    """Whether a branch raises or ends the script."""
    return any(isinstance(n, ast.Raise)
               or (isinstance(n, ast.Call) and _called(n) in ENDS)
               for stmt in body for n in ast.walk(stmt))


def _reports(body: list[ast.stmt]) -> bool:
    """Whether a handler says what went wrong and returns a status, not a value to build with."""
    returns = [n for stmt in body for n in ast.walk(stmt) if isinstance(n, ast.Return)]
    sets = any(isinstance(n, (ast.Assign, ast.AnnAssign)) for stmt in body for n in ast.walk(stmt))
    return bool(returns) and not sets and all(
        r.value is None or (isinstance(r.value, ast.Constant)
                            and isinstance(r.value.value, (int, type(None)))) for r in returns) and any(
        isinstance(n, ast.Call) and _called(n) == "print" for stmt in body for n in ast.walk(stmt))


def _called(call: ast.Call) -> str | None:
    """The last word of the called name: `exit` for `sys.exit(...)`."""
    return call.func.attr if isinstance(call.func, ast.Attribute) else getattr(call.func, "id", None)


def _set_when_present(node: ast.If) -> str | None:
    """The table's name when one branch sets a name from `T[k]` and the other sets the same name,
    or None."""
    if (parts := _branches(node)) is None:
        return None
    test, there, missing = parts
    if _raises(missing):
        return None
    instead = _set_in(missing)
    return next((_name_of(value.value) for target, value in _set_in(there).items()
                 if _looks_up(value, test) and target in instead), None)


def _missed_and_replaced(node: ast.Try) -> str | None:
    """The first watched table read by key in a `try` whose handler of a missed key sets or returns
    a value and raises nothing, or None."""
    replaced = any((h.type is None or any(_name_of(t) in MISSED for t in _caught(h.type)))
                   and not _raises(h.body) and not _reports(h.body)
                   and any(isinstance(n, (ast.Assign, ast.AnnAssign, ast.Return))
                           for stmt in h.body for n in ast.walk(stmt)) for h in node.handlers)
    if not replaced:
        return None
    return next((name for stmt in node.body for n in ast.walk(stmt)
                 if isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Load)
                 and (name := _name_of(n.value)) and _watched(name)), None)


def _does_nothing(stmt: ast.stmt) -> bool:
    """`pass`, or a lone `...`."""
    return isinstance(stmt, ast.Pass) or (
        isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)
        and stmt.value.value is Ellipsis)


def _text_of(call: ast.Call) -> str:
    """Every string in a call's arguments, f-string parts included."""
    return " ".join(n.value for arg in (*call.args, *(k.value for k in call.keywords))
                    for n in ast.walk(arg) if isinstance(n, ast.Constant)
                    and isinstance(n.value, str))


def _scan_source(name: str, text: str) -> dict[str, list[int]]:
    """Item -> the lines of each fault in one build script."""
    try:
        tree = ast.parse(text, filename=name)
    except SyntaxError as exc:
        raise ManifestError(f"{name}: cannot read the build script: {exc}") from exc
    hits: dict[str, list[int]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr == "get":
                receiver = _name_of(func.value)
                if receiver and _watched(receiver):
                    if len(node.args) >= 2 or any(k.arg == "default" for k in node.keywords):
                        rule = GET_DEFAULT
                    elif len(node.args) == 1 and not node.keywords:
                        rule = GET_NO_DEFAULT
                    else:
                        continue
                    hits.setdefault(f"{name} {rule} {receiver}", []).append(node.lineno)
            elif isinstance(func, ast.Name) and func.id == "print":
                text_of = _text_of(node)
                for word in ANNOUNCED:
                    found = word.casefold() in text_of.casefold() if word in ANNOUNCED_ANY_CASE \
                        else word in text_of
                    if found:
                        hits.setdefault(f"{name} {PRINT} {word}", []).append(node.lineno)
        elif isinstance(node, ast.IfExp):
            table = _indexed_when_present(node)
            if table and _watched(table):
                hits.setdefault(f"{name} {CONDITIONAL_INDEX} {table}", []).append(node.lineno)
        elif isinstance(node, ast.If):
            table = _set_when_present(node)
            if table and _watched(table):
                hits.setdefault(f"{name} {CONDITIONAL_SET} {table}", []).append(node.lineno)
        elif isinstance(node, ast.Try):
            if (table := _missed_and_replaced(node)) is not None:
                hits.setdefault(f"{name} {CAUGHT_MISS} {table}", []).append(node.lineno)
        elif isinstance(node, ast.ExceptHandler):
            if ((node.type is None or any(_name_of(t) in SWALLOWED for t in _caught(node.type)))
                    and all(_does_nothing(b) for b in node.body)):
                hits.setdefault(f"{name} {EXCEPT_PASS}", []).append(node.lineno)
    return hits


_WHY = {
    GET_DEFAULT: "a default on a lookup of anchors, holds, mounts, clamps, seats or use stations "
                   "turns a miss into a made-up point; index it so a miss raises",
    GET_NO_DEFAULT: "a lookup of anchors, holds, mounts, clamps, seats or use stations that "
                    "returns None on a miss carries the miss on as a point; index it so a miss "
                    "raises",
    CONDITIONAL_INDEX: "`T[k] if k in T else d` is a default on a lookup of anchors, holds, "
                         "mounts, clamps, seats or use stations; index it so a miss raises",
    CONDITIONAL_SET: "an `if` on whether the key is there sets a made-up point when it is not; "
                     "index the table so a miss raises",
    CAUGHT_MISS: "a missed lookup of anchors, holds, mounts, clamps, seats or use stations is "
                 "caught and replaced; let the miss raise",
    PRINT: "the build announces a fallback or mismatch and carries on; stop it instead",
    EXCEPT_PASS: "`except Exception: pass` swallows an error; let it stop the build",
}


def _source_findings(ctx: SceneCtx, only: Collection[str] | None) -> list[Finding]:
    found = []
    for name, text in sorted(ctx.sources.items()):
        for item, lines in _scan_source(name, text).items():
            if only is not None and item not in only:
                continue
            rule = item.split(" ")[1]
            where = f"line {lines[0]}" if len(lines) == 1 else \
                f"lines {', '.join(map(str, sorted(lines)))}"
            found.append(Finding(NAME, item, f"{where}: {_WHY[rule]}", rule))
    return found


# --- the lookup -------------------------------------------------------------------------------


def _missing_ref(ctx: SceneCtx) -> Ref:
    """A mount ref that no piece has: on the first piece of the first pack, or on a pack the
    scene lacks when it holds none."""
    for pack_name, pack in sorted(ctx.packs.items()):
        for piece in pack.pieces.values():
            taken = {x.id for group in (piece.holds, piece.seats, piece.mounts, piece.uses)
                     for x in group}
            id = MISSING_ID
            while id in taken:
                id += "_"
            return Ref(pack_name, piece.name, id)
    return Ref("nopack", "Nothing", MISSING_ID)


def _anchor_findings(ctx: SceneCtx, only: Collection[str] | None) -> list[Finding]:
    if only is not None and ANCHOR_ITEM not in only:
        return []
    lookup = getattr(ctx, "anchor_fn", None) or anchor
    ref = _missing_ref(ctx)
    try:
        got = lookup(ctx.packs, ref)
    except AnchorMissing:
        return []
    except Exception as exc:  # noqa: BLE001 - any other error is the fault being reported
        return [Finding(NAME, ANCHOR_ITEM, f"anchor() on the missing mount {ref} raised "
                                           f"{type(exc).__name__}, not AnchorMissing",
                        WRONG_ERROR)]
    return [Finding(NAME, ANCHOR_ITEM, f"anchor() on the missing mount {ref} returned {got!r} "
                                       "instead of raising: a missed lookup must stop the build",
                    RETURNED)]


# --- the check --------------------------------------------------------------------------------


def _returns_none(packs: Any, ref: Ref, *, clip: Any = None) -> None:
    """A lookup that falls back to nothing."""


def _raises_key_error(packs: Any, ref: Ref, *, clip: Any = None) -> None:  # noqa: ARG001
    """A lookup whose miss is an error a build may catch as something else."""
    raise KeyError(ref.id)


def _plant_file(ctx: SceneCtx) -> str:
    name = "plant_fallback.py"
    while name in ctx.sources:
        name = "plant_" + name
    return name


class NoFallback:
    name = NAME
    kinds: frozenset[str] = frozenset()  # build scripts and the lookup, not a recipe
    rules = (GET_DEFAULT, GET_NO_DEFAULT, CONDITIONAL_INDEX, CONDITIONAL_SET, CAUGHT_MISS, PRINT,
             EXCEPT_PASS, RETURNED, WRONG_ERROR)

    def plants(self, ctx: SceneCtx) -> list[PlantUnit]:
        name = _plant_file(ctx)
        planted = dataclasses.replace(ctx, sources={**ctx.sources, name: PLANT_SOURCE})
        return [*(unit(f"{name} {fault}", [("script", planted)], rule=fault.split(" ")[0])
                  for fault in PLANT_FAULTS),
                *(unit(ANCHOR_ITEM, [("stand-in", with_anchor(ctx, fn))], rule=rule)
                  for rule, fn in ((RETURNED, _returns_none), (WRONG_ERROR, _raises_key_error)))]

    def run(self, ctx: SceneCtx, only: Collection[str] | None = None,
            samples: frozenset[int] = frozenset()) -> list[Finding]:
        # No per-sample work here: `samples` is accepted and ignored.
        return _source_findings(ctx, only) + _anchor_findings(ctx, only)

    def coverage(self, ctx: SceneCtx) -> list[str]:
        if ctx.sources:
            return []
        return [Unmeasured(f"{NAME}: skipped (no sources): {ctx.folder or 'scene'}")]
