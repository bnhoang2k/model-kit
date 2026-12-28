"""JSON as the standard has it (RFC 8259, section 6): every number is a number.

Python's own reader also takes `NaN` and `Infinity`, and reads `1e999` as infinity. Every
comparison with NaN is false, so a check that reads one finds no fault. Every reader of a scene's
files reads JSON through `loads`, so such a value stops the load, with its place in the file.

Uses the standard library only.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterator
from typing import Any


def _not_finite(value: Any, at: str = "") -> Iterator[str]:
    """The place of each number in `value` that is not finite, such as `dials.edges.crease_deg`."""
    if isinstance(value, float) and not math.isfinite(value):
        yield at or "(top)"
    elif isinstance(value, dict):
        for key, inner in value.items():
            yield from _not_finite(inner, f"{at}.{key}" if at else key)
    elif isinstance(value, list):
        for i, inner in enumerate(value):
            yield from _not_finite(inner, f"{at}[{i}]")


def loads(text: str | bytes, *,
          object_pairs_hook: Callable[[list[tuple[str, Any]]], dict] | None = None) -> Any:
    """`json.loads`, with a `ValueError` for `NaN`, `Infinity`, `-Infinity` and a number too large
    for a float. The message names the first place that holds one."""
    found: list[str] = []

    def read(word: str) -> float:
        value = float(word)
        if not math.isfinite(value):
            found.append(word)
        return value

    value = json.loads(text, parse_constant=read, parse_float=read,
                       object_pairs_hook=object_pairs_hook)
    if found:
        raise ValueError(f"{next(_not_finite(value), '(a repeated key)')}: {found[0]} is not a "
                         "finite number")
    return value
