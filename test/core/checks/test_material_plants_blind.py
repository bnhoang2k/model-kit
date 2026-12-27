"""The guard for the material-export and pattern-blank plants: a check whose rule never reports a finding cannot see
its plant, and the gate stops the run with `BlindCheck`.

Each case blinds the function one rule rests on, on a material scene of its own. A plant is built
from the manifest and the tables alone, so a blind rule leaves the plant standing and uncaught.
`SCENES` is also read by `test_every_check_is_seen_blind`.
"""

import pytest

from model_kit.core.checks import material_export, pattern_blank
from model_kit.core.checks.material_export import MaterialExport
from model_kit.core.checks.pattern_blank import PatternBlank
from model_kit.core.errors import BlindCheck
from model_kit.core.metagate import run_gate

from .material_scenes import panel_row, plank_shelf


def blind(rule, module=material_export):
    def patch(monkeypatch):
        monkeypatch.setattr(module, rule, lambda spots: [])
    return patch


# One entry per rule, on each scene.
SCENES = {f"material-export-{rule}-{make.__name__}": (MaterialExport, blind(f"_{rule}"), make)
          for rule in ("missing", "dropped", "differs", "undeclared", "moved", "extra")
          for make in (panel_row, plank_shelf)}
SCENES.update({f"pattern-blank-{make.__name__}": (PatternBlank, blind("_blank_pictures", pattern_blank),
                                                   make)
               for make in (panel_row, plank_shelf)})


@pytest.mark.parametrize("name", sorted(SCENES))
def test_a_blind_core_stops_the_run(name, monkeypatch):
    make_check, patch, make = SCENES[name]
    ctx = make()
    run_gate([make_check()], ctx, None)  # the clean scene, with its plants, does not stop
    patch(monkeypatch)
    with pytest.raises(BlindCheck, match=make_check.name):
        run_gate([make_check()], ctx, None)
