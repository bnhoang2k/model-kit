"""Forward kinematics and chain reach, in numpy.

`RigData` is the rig as the checks and the solver need it: bone rest matrices, the parent
links and the axis change to glTF. A pose is `{bone: (euler_xyz, loc)}`. A bone missing from a
pose sits at rest. All matrices are 4x4 and act on column vectors.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass

import numpy as np

from model_kit.core.errors import ManifestError
from model_kit.core.manifest import Bone, Chain
from model_kit.core.manifest.rig import bending_joints, rig_root
from model_kit.core.tolerances import (
    BONE_AXIS_SLACK,
    FLOAT32_EPS,
    NODE_FLOAT32_ULPS,
    NODE_OF_PIECE_SIZE,
)

# `bending_joints` and `rig_root` live in the manifest package (the loader needs them and cannot
# import this module); they are re-exported here, where the checks look for rig functions.
__all__ = [
    "Pose",
    "Poser",
    "RigData",
    "bending_joints",
    "chain_root",
    "effector",
    "pose_world",
    "reach",
    "rest_faults",
    "rig_root",
]


def rest_faults(bones: Iterable[Bone], rest: Mapping[str, np.ndarray]) -> list[str]:
    """What the bones' rest poses and an armature's rest matrices (`RigData.rest`) disagree on: a
    bone whose head stands elsewhere, or that points another way. A bone with no `rest` record is
    not judged, nor is the roll about the bone, which only Blender's own rule turns into a matrix.

    A head may be off by `NODE_OF_PIECE_SIZE` of the rig's size, the diagonal of the box of its
    heads and tails: what a piece's root may be off by. The rounding grows down a chain of bones
    (Blender keeps each one in its parent's frame), and a `rest` typed to 6 decimals is off too, so
    a bone's own distance from the origin does not bound it. Measured on 5.2.2 with 720 rigs of a
    standing body, 0.1 to 50 units high: at most 1.0e-7 of the size with the `rest` in full, 6.1e-6
    with it rounded to 6 decimals (the smallest rig)."""
    bones = [bone for bone in bones if bone.rest is not None]
    if not bones:
        return []
    ends = np.array([p for bone in bones for p in (bone.rest.head, bone.rest.tail)], dtype=float)
    slack = (NODE_OF_PIECE_SIZE * float(np.linalg.norm(np.ptp(ends, axis=0)))
             + NODE_FLOAT32_ULPS * FLOAT32_EPS * float(np.linalg.norm(ends, axis=1).max()))
    out = []
    for bone in bones:
        matrix = np.asarray(rest[bone.name], dtype=float)
        head, tail = (np.array([x, -z, y]) for x, y, z in (bone.rest.head, bone.rest.tail))
        gap = float(np.linalg.norm(matrix[:3, 3] - head))
        length = float(np.linalg.norm(tail - head))
        if gap > slack:
            out.append(f"bone {bone.name!r} has its head {gap:.4g} away from the pack's")
        elif np.linalg.norm(matrix[:3, 1] * length - (tail - head)) > (
                BONE_AXIS_SLACK * length + 2.0 * slack):
            out.append(f"bone {bone.name!r} points another way than the pack's")
    return out


@dataclass(eq=False)
class RigData:
    order: tuple[str, ...]  # parents before children
    parent: dict[str, str | None]
    rest: dict[str, np.ndarray]  # (4, 4) armature-space rest matrix per bone
    world: np.ndarray  # (4, 4), with the Blender-to-glTF axis change
    effector_mid: dict[str, np.ndarray]  # (3,) per effector bone, in that bone's rest frame

    def __post_init__(self) -> None:
        """A bad rig fails once, when it is built: every bone in `order` has a parent entry and
        a rest matrix, and each parent is a bone listed earlier."""
        seen: set[str] = set()
        for bone in self.order:
            if bone not in self.parent:
                raise ManifestError(f"rig bone {bone!r} has no parent entry")
            if bone not in self.rest:
                raise ManifestError(f"rig bone {bone!r} has no rest matrix")
            parent = self.parent[bone]
            if parent is not None and parent not in seen:
                if parent in self.order:
                    raise ManifestError(
                        f"rig order lists {bone!r} before its parent {parent!r}; parents come first")
                raise ManifestError(f"rig bone {bone!r}: its parent {parent!r} is not in the rig")
            seen.add(bone)


# A bone's euler angles (radians, X, Y, Z) and its local translation.
Pose = dict[str, tuple[np.ndarray, np.ndarray]]
AT_REST = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))  # what a bone missing from a pose holds


def _rotation_xyz(euler) -> np.ndarray:
    """The 3x3 matrix of Blender's 'XYZ' euler mode: `Rz @ Ry @ Rx` on column vectors.

    The X turn is applied first, then Y, then Z, each about a fixed axis.
    """
    ax, ay, az = (float(a) for a in euler)
    cx, sx = np.cos(ax), np.sin(ax)
    cy, sy = np.cos(ay), np.sin(ay)
    cz, sz = np.cos(az), np.sin(az)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


def _basis(euler, loc) -> np.ndarray:
    """`T(loc) @ R_xyz(euler)`: the pose change in a bone's own frame."""
    m = np.eye(4)
    m[:3, :3] = _rotation_xyz(euler)
    m[:3, 3] = np.asarray(loc, dtype=float)
    return m


def pose_world(rig: RigData, pose: Pose) -> dict[str, np.ndarray]:
    """The posed world matrix of every bone, in glTF axes.

    A root gets `rest @ basis`. A child gets `W[parent] @ inv(rest[parent]) @ rest[bone] @
    basis`. Every matrix is then pre-multiplied by `rig.world`. A bone listed before its
    parent, a parent outside the rig, or a pose for an unknown bone raises.
    """
    unknown = sorted(set(pose) - set(rig.order))
    if unknown:
        raise ManifestError(f"pose names bones the rig lacks: {unknown}")
    armature: dict[str, np.ndarray] = {}
    for bone in rig.order:
        euler, loc = pose.get(bone, AT_REST)
        basis = _basis(euler, loc)
        parent = rig.parent.get(bone)
        if bone not in rig.rest:
            raise ManifestError(f"rig bone {bone!r} has no rest matrix")
        if parent is None:
            armature[bone] = rig.rest[bone] @ basis
        elif parent not in armature:
            raise ManifestError(
                f"rig order lists {bone!r} before its parent {parent!r}; parents come first")
        else:
            armature[bone] = (armature[parent] @ np.linalg.inv(rig.rest[parent])
                              @ rig.rest[bone] @ basis)
    return {bone: rig.world @ m for bone, m in armature.items()}


class Poser:
    """`pose_world` for many poses of one rig that differ only in the bones `turning`, as a
    solver's do: the same matrices to the last bit, with what no such pose can change worked out
    once. Every other bone sits as `pose` has it.

    A bone moves when it turns or hangs, at any depth, under one that turns; the others' matrices
    are handed out as they are, read-only. The rig is read here and not again, so build one for
    each search and keep none on the rig, whose arrays can be written to."""

    def __init__(self, rig: RigData, pose: Pose, turning: Collection[str]) -> None:
        self._first = pose_world(rig, pose)  # refuses a bad rig or pose
        self._world = rig.world
        moves: set[str] = set()
        armature: dict[str, np.ndarray] = {}  # of the bones that stay
        # per moving bone: its parent if that moves too, the matrices before its basis (joined
        # already where nothing in them moves) and its basis (None: read from each pose)
        self._moving: list[tuple[str, str | None, tuple[np.ndarray, ...],
                                 np.ndarray | None]] = []
        for bone in rig.order:
            parent, rest = rig.parent.get(bone), rig.rest[bone]
            basis = _basis(*pose.get(bone, AT_REST))
            if parent is None:
                lead: tuple[np.ndarray, ...] = (rest,)
            elif parent in moves:
                lead = (np.linalg.inv(rig.rest[parent]), rest)
            else:
                lead = (armature[parent] @ np.linalg.inv(rig.rest[parent]) @ rest,)
            if bone in turning or parent in moves:
                moves.add(bone)
                self._moving.append((bone, parent if parent in moves else None, lead,
                                     None if bone in turning else basis))
            else:
                armature[bone] = lead[0] @ basis
                self._first[bone].flags.writeable = False

    def __call__(self, pose: Pose) -> dict[str, np.ndarray]:
        """The posed world matrix of every bone, as `pose_world` gives it. Of `pose`, only the
        turning bones are read."""
        out = dict(self._first)
        armature: dict[str, np.ndarray] = {}
        for bone, parent, lead, basis in self._moving:
            if basis is None:
                basis = _basis(*pose.get(bone, AT_REST))
            # left to right, the order `pose_world` multiplies in: another order rounds otherwise
            m = lead[0] if parent is None else armature[parent] @ lead[0] @ lead[1]
            armature[bone] = m @ basis
            out[bone] = self._world @ armature[bone]
        return out


def effector(rig: RigData, pose: Pose, chain: Chain) -> np.ndarray:
    """The chain's effector point in world space: `effector_mid` carried by the posed bone."""
    mid = rig.effector_mid.get(chain.effector)
    if mid is None:
        raise ManifestError(f"rig has no effector_mid for effector bone {chain.effector!r}")
    matrix = pose_world(rig, pose)[chain.effector]
    return matrix[:3, :3] @ np.asarray(mid, dtype=float) + matrix[:3, 3]


def chain_root(bones_world: dict[str, np.ndarray], chain: Chain) -> np.ndarray:
    """The chain's first bone's head in world space, read from posed bone matrices.

    That head is the shoulder (or hip): the point the chain turns about. `chain.root` is an
    ancestor that does not turn in a solve, so it is not the reach origin.
    """
    first = chain.bones[0]
    if first not in bones_world:
        raise ManifestError(f"no posed matrix for the chain's first bone {first!r}")
    return np.asarray(bones_world[first])[:3, 3].copy()


def reach(rig: RigData, chain: Chain) -> float:
    """How far the chain can stretch, in world units (glTF axes, `rig.world` applied).

    It is the sum of the distances between consecutive bone heads, from the head of the
    chain's first bone down to the effector bone, plus the length of `effector_mid`. The first
    bone's head is the shoulder (or hip), the true centre of the sphere the effector can reach;
    the chain root above it does not turn in a solve and adds nothing. Heads and the mid are
    measured after `rig.world`, so an armature object scale is honored, the same as in
    `chain_root` and `effector`. The pose does not matter: bone lengths do not change.
    """
    mid = rig.effector_mid.get(chain.effector)
    if mid is None:
        raise ManifestError(f"rig has no effector_mid for effector bone {chain.effector!r}")
    path = list(chain.bones)
    for bone in path:
        if bone not in rig.rest:
            raise ManifestError(f"rig bone {bone!r} has no rest matrix")
    linear, shift = rig.world[:3, :3], rig.world[:3, 3]
    heads = np.array([linear @ rig.rest[b][:3, 3] + shift for b in path], dtype=float)
    mid_world = linear @ rig.rest[chain.effector][:3, :3] @ np.asarray(mid, dtype=float)
    return float(np.linalg.norm(np.diff(heads, axis=0), axis=1).sum()
                 + np.linalg.norm(mid_world))
