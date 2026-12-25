"""The limits of the Blender runs the tests start.

On a busy machine a healthy run takes much longer by the clock and spends about the same
processor time. So a test gives the clock one limit, `HANG`, which only a run that hangs or never
ends reaches. A test that guards the cost of a run limits its processor time (`cpu_timeout`) with a
number whose measurement is written above it. `test_run_limits.py` refuses any other clock limit.
"""

from model_kit.bake import BAKE_TIMEOUT

# Seconds by the clock: the command line's own limit for one bake, so no test stops a run that
# `model-kit bake` would let finish.
HANG = BAKE_TIMEOUT
