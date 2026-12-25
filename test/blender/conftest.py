"""The Blender tests bake on the CPU unless the run names a device: `MODEL_KIT_DEVICE=GPU pytest`
runs them on the GPU. Several Blenders compiling Metal kernels at once can abort."""

import os

from model_kit import bake

os.environ.setdefault(bake.DEVICE_ENV, "CPU")
