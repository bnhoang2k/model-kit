<p align="center">
  <img src="media/festival.webp" alt="A chibi walks across a festival at night to the front of a stage, where lasers sweep the crowd" width="100%">
</p>

# model-kit

Build 3D models for games in Blender, and check them against how real things are made.

An AI coding tool can write a Blender script that builds a model. It cannot see that a bolt floats
off its plate, that a knee bends through a thigh, or that a branch grows through its neighbour.
model-kit gives the tool finished reference pieces to start from and a gate of checks to finish
with. Each limit says where it comes from: a standard, a paper, a measured tree, or a choice of this
kit. A model is done when the gate passes and its sheet looks right beside its reference.

<sub>Above: a made-up festival scene built from kit pieces.</sub>

## What it makes

<p align="center">
  <picture><source media="(prefers-color-scheme: dark)" srcset="media/guys-dark.webp"><img src="media/guys-light.webp" alt="Three chibi characters breathing in their idle clip, one yellow in front and two in muted tints behind" width="100%"></picture>
</p>

**The guys.** One rigged chibi: a bone chain, a skin and an idle clip. Where a rig states how far its
joints bend, the checks take each joint to both ends and fail any pose where the body passes through
itself. This one states no ranges yet.

<p align="center">
  <picture><source media="(prefers-color-scheme: dark)" srcset="media/redbud-dark.webp"><img src="media/redbud-light.webp" alt="A redbud turning slowly: a loose dome of leaf clusters on a short trunk" width="49%"></picture>
  <picture><source media="(prefers-color-scheme: dark)" srcset="media/sweetgum-dark.webp"><img src="media/sweetgum-light.webp" alt="A young sweetgum turning slowly: an open crown of star leaves on upright limbs" width="49%"></picture>
</p>

**Trees are grown, not modelled.** Each year a tree adds buds, and each bud wakes or sleeps by its
light. Every number in a species file names its source, and a grown tree is measured against four
lidar-scanned trees. A redbud and a young sweetgum, from one grower.

## Use it

You need [uv](https://docs.astral.sh/uv/) and Blender. The kit is tested on macOS and Linux; it has
not been tested on Windows. Run this in your project folder:

```bash
uvx --from git+https://github.com/bnhoang2k/model-kit model-kit init
```

It installs model-kit for your project and adds one line to your `CLAUDE.md` (and to `AGENTS.md`,
if your project has one) that sends your coding agent to the kit's steps. Running it again is safe.
If another version is already there, it leaves it and prints the command that moves you to this one.
Set `MODEL_KIT_BLENDER` to your Blender executable.

Then ask for models as usual. The agent follows [AGENTS.md](AGENTS.md): it picks the nearest
reference piece, states how close the model is seen from, builds, and runs the gate until it passes.

## Check a model yourself

```bash
model-kit gate path/to/scene
model-kit sheet lamp.pack.json --piece Lamp --style style.json
```

In a Python project the kit is a dependency of the project: write `uv run model-kit` in place of
`model-kit`.

The gate prints `passed`, `partial` or `failed: n`, and a line for each finding. The sheet draws
the piece in five views beside its reference piece, at one scale, with a 1 m post.

## More

- [REFERENCE.md](REFERENCE.md): every command, check and manifest field.
- [bars/INDEX.md](bars/INDEX.md): the reference pieces and what each one fits.
- [tools/showcase.py](tools/showcase.py): renders the loops above from the reference pieces.

MIT licence. The four measured trees in `test/fixtures/qsm/` are CC-BY 4.0 (Demol, Gielen and
Verbeeck 2021); see their [CREDITS.md](test/fixtures/qsm/CREDITS.md).
