"""Physical whole-cube reorientation for the full 2x2 solve (PLAN.md Step 3.10 / E2).

STATUS (2026-12-14, WIP -- NOT validated, not integrated): the physically measured
part is the in-grip roll primitive below (probes A/B verified on the pod; numbers
in the docstring body and in ``scripts/experiments/bicube/probe_reorient.py``).
The pure ``word_for_transition`` self-check FAILED on the pod for ``x+ -> x-``
("no reachable roll word", although the expected ``A B`` word should map the
world ``y`` axis to ``-y``) -- the search needs one debugging pass, and
``env_assembly_full`` has NOT been extended to execute these phases yet, so there
is no physical gate/demo with this module (the Step 3.10 kinematic placeholder is
still what runs).  Everything else below describes the intended design.

The full-solve executor has to change the cube's *presentation* between groups of
moves: a move on cube axis ``a``/side ``s`` can only be turned when that layer
axis points at the turner (world ``+y``), and consecutive groups of an optimal
solution regularly need a different axis.  The Step 3.10 executor performs that
re-presentation **kinematically** (``env_assembly_full._place_presentation``); this
module replaces it with real arm motions.

What is physically available (measured on the pod, see the numbers below)
--------------------------------------------------------------------------
The two 5-DOF SO-101 arms can rotate the held cube about the **wrist-roll axis**
only; all other in-grip wrist reorientations are either out of the reachable set
or out of the joint range:

* in-grip **pitch** about the jaw axis (world ``x``): at the E1 work pose the IK
  is infeasible (best residuals 353-429 mm, joint limits); at a lifted pose
  ``(0, +-80, 200) mm`` it *is* IK-feasible (0.57 mm / 0.74 deg) but the cube
  **slips out of the grip** during the motion (measured ``grip_lost_left`` in the
  first 0.7 s of the pitch) -- so it is not usable.
* in-grip **yaw** about the world ``z`` axis: infeasible (all ``+-90/+180`` yaw
  targets at the work pose fail; see ``probe_reorient.py --sweep``).
* in-grip **roll** about the wrist axis: feasible and stable.
  - turner, horizontal hand (tilt 0, E1 layer grasp): ``R_y(+-90)`` in place --
    a *symmetry* of the presentation (``R_y`` fixes ``+y``), so it cannot change
    the presentation, only the cube's face-down attitude.
  - holder, 45-deg-tilt hand: a 180-deg roll is a rotation about the fixed world
    axis ``(0, -1, 1)/sqrt(2)``, which **is a lattice rotation** (it maps the
    world axes onto themselves). Measured: the cube turns exactly as predicted
    (quaternion error ~0.3 deg), the presentation error goes 0.69 -> 90.20 deg,
    the holder keeps 2 pads, the cubelet weld deviation stays 0.18 mm and the
    combinatorial state stays readback-SOLVED. The cube swings 33 mm (its centre
    is ~17 mm off the roll axis) and must be re-centred afterwards.
  - turner, 45-deg-tilt hand: the mirrored 180-deg roll about ``(0, +1, 1)/sqrt(2)``
    (same kind of lattice rotation).

So the physical reorientation is a **product of in-grip wrist rolls** (two fixed
180-deg rolls ``A``/``B`` about the two 45-deg axes plus the turner's ``+-90``
y-rolls).  Writing ``A``, ``B`` for the two 180-deg rolls and ``Y+-`` for the
turner's y-rolls, the shortest words that realise each presentation-change class
are at most two rolls:

* class A (the new layer axis is the vertical one): ``A`` or ``B`` (1 roll);
* class B (a horizontal side axis faces the turner): ``A Y`` / ``B Y-`` (2 rolls);
* class C (the same axis, opposite layer): ``B A`` (2 rolls).

Each roll segment executes 9-11 phases: the holding hand rolls the cube, the
other hand takes the cube over, the rolling hand resets its wrist roll, the
holder re-grips canonically and the cube is re-centred on the work pose.  The
segments end with the holder holding the cube at the work pose in a canonical
(45-deg) grip, i.e. exactly the state the next move group's turner targets
expect.  **Zero kinematic steps**: every motion is a real arm trajectory.

Plan structure
--------------
`build_physical_full_plan` mirrors `oracle_assembly_full.build_full_plan` but
replaces the kinematic re-presentation placeholder with
`presentation_change_plan`, which is the existing safe turner retreat
(`oracle_assembly_full.presentation_change_plan` phases C1-C3: the holder pulls
the cube clear and the turner lifts and goes home, so its open pads cannot sweep
the cube) followed by the roll segments and a final measurement phase.  The
environment (`env_assembly_full`) executes the returned ``PhysicalPhase`` list
and evaluates the new phase-end checks (grips, per-roll attitude, final
presentation), exactly as it does for the move phases.

Everything here is pure logic (no simulator import): the targets are
`oracle.ArmTarget` values and the checks are labels the environment evaluates.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import product

import numpy as np

from callosum.experiments.bicube import logic, oracle, oracle_assembly_full as oaf, oracle_e1
from callosum.experiments.bicube.assembly_full_config import AssemblyFullConfig
from callosum.experiments.bicube.config import BiCubeConfig
from callosum.experiments.bicube.cube_logic import Move
from callosum.experiments.bicube.scene_xml import grasp_quat_world

# -- phase-end check labels interpreted by `env_assembly_full` -----------------
CHECK_HOLDER_GRIP_REO = "reorient_holder_grip"  # holder pads >= phase.min_pads
CHECK_TURNER_GRIP_REO = "reorient_turner_grip"  # turner pads >= phase.min_pads
CHECK_ROLLED = "reorient_rolled"  # cube attitude == expected_rotation * reference
CHECK_REORIENTED = "reorient_done"  # cube presented as requested, at the work pose

# Phase names of the whole reorientation block carry this prefix, so the env can
# relax the cube wander guard for exactly those phases.
PHASE_PREFIX = "REO_"

# The firm grip of the manipulation grasps (the lead's verified in-hand flip grip;
# the E1 grips are shallower because they only stabilise the cube).
MANIP_CLOSE_DEPTH = 0.009
# How far the non-rolling hand is pulled away from the cube while the other hand
# rolls it (the open pads must not touch the swinging cube).
AWAY_OFFSET_Y = 0.055

PITCH = BiCubeConfig().pitch
ROLL_AXIS_SITE = np.asarray(AssemblyFullConfig().wrist_roll_axis_site, dtype=float)


# -- small geometry helpers ----------------------------------------------------


def work_centre(cfg: AssemblyFullConfig) -> np.ndarray:
    """The cube centre at the working height (canonical presentation xy)."""
    x, y = cfg.presentation_xy
    return np.array([float(x), float(y), float(cfg.work_height)])


def world_quat_about(axis: np.ndarray, deg: float) -> np.ndarray:
    """Quaternion (w, x, y, z) of a rotation about an arbitrary world axis."""
    return oracle_e1.quat_about_vector(np.asarray(axis, dtype=float), math.radians(deg))


def quat_matrix(quat: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix of a (w, x, y, z) quaternion."""
    w, x, y, z = np.asarray(quat, dtype=float)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _y_dir(side: str) -> np.ndarray:
    """Approach direction of one hand (from the cube centre towards its base)."""
    return np.array([0.0, -1.0, 0.0]) if side == "left" else np.array([0.0, 1.0, 0.0])


# -- manipulation grasps -------------------------------------------------------


@dataclass(frozen=True)
class Roll:
    """One in-grip wrist-roll rotation of the whole cube.

    ``grasp`` selects the manipulation grasp the rolling hand uses:
    ``"h45"`` = the holder's 45-deg tilted E1 grip, ``"t45"`` = the turner's
    45-deg tilted E0 grip, ``"t0"`` = the turner's horizontal E1 layer grip.
    ``angle_deg`` is the wrist-roll joint rotation (the cube turns by the same
    world rotation about the roll axis).
    """

    name: str
    side: str
    grasp: str
    angle_deg: float

    @property
    def tilt_rad(self) -> float:
        """Hand pitch of the manipulation grasp (45 deg or horizontal)."""
        return 0.0 if self.grasp == "t0" else math.radians(45.0)

    @property
    def offset_y(self) -> float:
        """TCP distance from the cube centre along the approach direction (m)."""
        if self.grasp == "t0":
            return 0.5 * PITCH + AssemblyFullConfig().grasp_offset_y
        return AssemblyFullConfig().grasp_offset_y


def _roll_axis_world(cfg: AssemblyFullConfig, roll: Roll) -> np.ndarray:
    """The roll's world rotation axis (the URDF wrist-roll axis at the grasp)."""
    quat = grasp_quat_world(roll.side, 0.0, roll.tilt_rad, cfg.azimuth_rad(roll.side))
    return logic.quat_rotate(quat, ROLL_AXIS_SITE)


def roll_rotation(cfg: AssemblyFullConfig, roll: Roll) -> np.ndarray:
    """World rotation matrix (cube attitude change) of one roll."""
    axis = _roll_axis_world(cfg, roll)
    return quat_matrix(world_quat_about(axis, roll.angle_deg))


GENERATORS: tuple[Roll, ...] = (
    Roll("A", "left", "h45", -180.0),
    Roll("B", "right", "t45", -180.0),
    Roll("Y+", "right", "t0", 90.0),
    Roll("Y-", "right", "t0", -90.0),
)
ROLL_BY_NAME: dict[str, Roll] = {roll.name: roll for roll in GENERATORS}
# Relative phase cost of a roll segment: the turner rolls need one hand-over, the
# holder rolls two (its own wrist has to be reset by the other hand).
_ROLL_COST = {"A": 2.0, "B": 1.0, "Y+": 1.0, "Y-": 1.0}


def presentation_of_quat(cfg: AssemblyFullConfig, quat: np.ndarray) -> oaf.Presentation | None:
    """Presentation ``(axis, sign)`` of a cube attitude, or None if not lattice-aligned.

    The presentation is the cube axis that points along world ``+y`` (the turner
    side); ``None`` means the attitude is not a cube-lattice rotation.
    """
    matrix = quat_matrix(np.asarray(quat, dtype=float))
    for axis in (0, 1, 2):
        world = matrix @ np.eye(3)[axis]
        if abs(abs(float(world[1])) - 1.0) < 1e-6:
            sign = 1 if float(world[1]) > 0.0 else -1
            return oaf.Presentation(axis, sign)
    return None


def word_for_transition(
    cfg: AssemblyFullConfig,
    start: oaf.Presentation,
    target: oaf.Presentation,
) -> tuple[Roll, ...]:
    """Shortest (then cheapest) roll word realising ``start -> target``.

    The presentation is only defined up to a rotation about the presented layer's
    axis (a y-roll is a symmetry of the presentation), so a word is accepted when
    the composite world rotation maps the start attitude onto a valid target
    attitude.  ``ValueError`` when no word within the search depth exists.
    """
    quats = quat_matrix(oaf.presentation_quat(start))
    identity = np.eye(3)
    best: tuple[float, tuple[Roll, ...]] | None = None
    for length in range(1, 4):
        for word in product(GENERATORS, repeat=length):
            rotation = identity
            for roll in word:  # word[0] is applied first
                rotation = roll_rotation(cfg, roll) @ rotation
            attitude = rotation @ quats
            if presentation_of_quat(cfg, _matrix_to_quat(attitude)) != target:
                continue
            cost = sum(_ROLL_COST[roll.name] for roll in word)
            if best is None or cost < best[0]:
                best = (cost, word)
        if best is not None:
            return best[1]
    raise ValueError(
        f"no reachable roll word rotates presentation {start.name} to {target.name}"
    )


def _matrix_to_quat(matrix: np.ndarray) -> np.ndarray:
    """Unit (w, x, y, z) quaternion of a rotation matrix."""
    matrix = np.asarray(matrix, dtype=float)
    trace = float(matrix[0, 0] + matrix[1, 1] + matrix[2, 2])
    if trace > 0.0:
        scale = 2.0 * math.sqrt(trace + 1.0)
        quat = np.array(
            [
                0.25 * scale,
                (matrix[2, 1] - matrix[1, 2]) / scale,
                (matrix[0, 2] - matrix[2, 0]) / scale,
                (matrix[1, 0] - matrix[0, 1]) / scale,
            ]
        )
    elif matrix[0, 0] > matrix[1, 1] and matrix[0, 0] > matrix[2, 2]:
        scale = 2.0 * math.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2])
        quat = np.array(
            [
                (matrix[2, 1] - matrix[1, 2]) / scale,
                0.25 * scale,
                (matrix[0, 1] + matrix[1, 0]) / scale,
                (matrix[0, 2] + matrix[2, 0]) / scale,
            ]
        )
    elif matrix[1, 1] > matrix[2, 2]:
        scale = 2.0 * math.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2])
        quat = np.array(
            [
                (matrix[0, 2] - matrix[2, 0]) / scale,
                (matrix[0, 1] + matrix[1, 0]) / scale,
                0.25 * scale,
                (matrix[1, 2] + matrix[2, 1]) / scale,
            ]
        )
    else:
        scale = 2.0 * math.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1])
        quat = np.array(
            [
                (matrix[1, 0] - matrix[0, 1]) / scale,
                (matrix[0, 2] + matrix[2, 0]) / scale,
                (matrix[1, 2] + matrix[2, 1]) / scale,
                0.25 * scale,
            ]
        )
    return quat / np.linalg.norm(quat)


def manipulation_grasp(cfg: AssemblyFullConfig, roll: Roll) -> oracle.ArmTarget:
    """Open manipulation grasp of ``roll``'s hand around the cube at the work pose."""
    centre = work_centre(cfg)
    pos = centre + _y_dir(roll.side) * roll.offset_y
    quat = grasp_quat_world(roll.side, 0.0, roll.tilt_rad, cfg.azimuth_rad(roll.side))
    return oracle.ArmTarget(
        tuple(float(v) for v in pos), tuple(float(v) for v in quat), cfg.gripper_open_q
    )


def closed_grasp(cfg: AssemblyFullConfig, roll: Roll) -> oracle.ArmTarget:
    """The same grasp with the firm manipulation closure."""
    target = manipulation_grasp(cfg, roll)
    return oracle.ArmTarget(target.pos, target.quat, cfg.close_q(MANIP_CLOSE_DEPTH))


def rolled_target(cfg: AssemblyFullConfig, roll: Roll) -> oracle.ArmTarget:
    """The rolling hand's pose after the roll (the cube swings with it)."""
    return oaf.roll_target_deg(closed_grasp(cfg, roll), cfg, roll.angle_deg)


def recentred_target(cfg: AssemblyFullConfig, roll: Roll) -> oracle.ArmTarget:
    """The rolled pose translated so the cube centre is back on the work pose."""
    base = closed_grasp(cfg, roll)
    centre = work_centre(cfg)
    offset = np.asarray(base.pos, dtype=float) - centre
    rotation = roll_rotation(cfg, roll)
    pos = centre + rotation @ offset
    return oracle.ArmTarget(tuple(float(v) for v in pos), base.quat, base.gripper_q)


def holder_hold(cfg: AssemblyFullConfig, *, closed: bool = True) -> oracle.ArmTarget:
    """The holder's canonical work-pose grasp (firm closure for the manip phases)."""
    quat = grasp_quat_world(
        cfg.holder_side, 0.0, cfg.grasp_tilt_rad, cfg.azimuth_rad(cfg.holder_side)
    )
    pos = work_centre(cfg) + _y_dir(cfg.holder_side) * cfg.grasp_offset_y
    gripper = cfg.close_q(MANIP_CLOSE_DEPTH) if closed else cfg.gripper_open_q
    return oracle.ArmTarget(tuple(float(v) for v in pos), tuple(float(v) for v in quat), gripper)


def _away(target: oracle.ArmTarget, dy: float = -AWAY_OFFSET_Y) -> oracle.ArmTarget:
    """The same pose translated along world y (used to park an open hand clear)."""
    return oracle.ArmTarget(
        (target.pos[0], target.pos[1] + dy, target.pos[2]), target.quat, target.gripper_q
    )


def _with_gripper(target: oracle.ArmTarget, gripper_q: float) -> oracle.ArmTarget:
    return oracle.ArmTarget(target.pos, target.quat, float(gripper_q))


# -- phases --------------------------------------------------------------------


@dataclass(frozen=True)
class PhysicalPhase(oaf.FullPhase):
    """A reorientation phase: a full-solve phase plus its check payload.

    ``expected_rotation`` is the row-major 3x3 world rotation the cube must have
    accumulated at a ``CHECK_ROLLED`` phase (relative to the attitude measured at
    the previous ``CHECK_ROLLED``/``CHECK_REORIENTED``); ``presentation`` (inherited)
    is the requested presentation at ``CHECK_REORIENTED``; ``check_side`` and
    ``min_pads`` parameterise the grip checks.
    """

    expected_rotation: tuple[float, ...] = ()
    check_side: str = ""
    min_pads: int = 0


def _phase(
    cfg: AssemblyFullConfig,
    name: str,
    holder: oracle.ArmTarget,
    turner: oracle.ArmTarget,
    duration_s: float,
    *,
    check: str | None = None,
    roll: Roll | None = None,
    expected_rotation: np.ndarray | None = None,
    check_side: str = "",
    min_pads: int = 0,
    presentation: oaf.Presentation | None = None,
) -> PhysicalPhase:
    """One reorientation phase with the role-keyed side commands."""
    rotation: tuple[float, ...] = ()
    if expected_rotation is not None:
        rotation = tuple(float(v) for v in np.asarray(expected_rotation).reshape(-1))
    return PhysicalPhase(
        name=f"{PHASE_PREFIX}{name}",
        side_cmds={cfg.holder_side: holder, cfg.turner_side: turner},
        duration_s=float(duration_s),
        check=check,
        presentation=presentation,
        expected_rotation=rotation,
        check_side=check_side,
        min_pads=int(min_pads),
    )


def holder_roll_segment(cfg: AssemblyFullConfig, roll: Roll) -> list[PhysicalPhase]:
    """Phases of one roll executed by the holder (its 45-deg-tilt grip).

    The holder rolls the cube in its grip, re-centres it on the work pose, the
    turner takes the cube over, the holder opens, rotates its wrist back and
    re-grips, and the turner releases and goes home.  Ends with the holder
    holding the cube at the work pose with a canonical grip.
    """
    hold = holder_hold(cfg)
    hold_open = _with_gripper(hold, cfg.gripper_open_q)
    rolled = closed_grasp(cfg, roll)
    recentred = recentred_target(cfg, roll)
    recentred_open_away = _away(_with_gripper(recentred, cfg.gripper_open_q))
    canonical_away = _away(hold_open)
    turner_open_grasp = manipulation_grasp(cfg, Roll("handover", cfg.turner_side, "t45", 0.0))
    turner_closed_grasp = _with_gripper(turner_open_grasp, cfg.close_q(MANIP_CLOSE_DEPTH))
    home = oaf.home_targets(cfg)[cfg.turner_side]
    rotation = roll_rotation(cfg, roll)
    return [
        _phase(cfg, f"roll_{roll.name}", hold, home, 2.6),
        _phase(cfg, f"recentre_{roll.name}", recentred, home, 1.2),
        _phase(
            cfg,
            f"measure_{roll.name}",
            recentred,
            home,
            0.7,
            check=CHECK_ROLLED,
            roll=roll,
            expected_rotation=rotation,
        ),
        _phase(
            cfg,
            f"turner_grip_{roll.name}",
            recentred,
            turner_closed_grasp,
            0.6,
            check=CHECK_TURNER_GRIP_REO,
            check_side=cfg.turner_side,
            min_pads=2,
        ),
        _phase(
            cfg,
            f"holder_open_{roll.name}",
            recentred_open_away,
            turner_closed_grasp,
            0.8,
        ),
        _phase(cfg, f"holder_back_{roll.name}", canonical_away, turner_closed_grasp, 1.0),
        _phase(cfg, f"holder_approach_{roll.name}", hold_open, turner_closed_grasp, 0.8),
        _phase(
            cfg,
            f"holder_close_{roll.name}",
            hold,
            turner_closed_grasp,
            0.6,
            check=CHECK_HOLDER_GRIP_REO,
            check_side=cfg.holder_side,
            min_pads=2,
        ),
        _phase(
            cfg,
            f"turner_open_{roll.name}",
            hold,
            _with_gripper(turner_closed_grasp, cfg.gripper_open_q),
            0.5,
        ),
        _phase(cfg, f"turner_home_{roll.name}", hold, home, 1.1),
    ]


def turner_roll_segment(cfg: AssemblyFullConfig, roll: Roll) -> list[PhysicalPhase]:
    """Phases of one roll executed by the turner (tilt-0 or 45-deg-tilt grip).

    The turner grips the cube the holder is holding, the holder opens and parks
    clear, the turner rolls the cube and re-centres it, the holder re-grips
    canonically and the turner releases and goes home.
    """
    hold = holder_hold(cfg)
    hold_open = _with_gripper(hold, cfg.gripper_open_q)
    hold_open_away = _away(hold_open)
    grasp_open = manipulation_grasp(cfg, roll)
    grasp_closed = _with_gripper(grasp_open, cfg.close_q(MANIP_CLOSE_DEPTH))
    rolled = rolled_target(cfg, roll)
    recentred = recentred_target(cfg, roll)
    home = oaf.home_targets(cfg)[cfg.turner_side]
    rotation = roll_rotation(cfg, roll)
    return [
        _phase(cfg, f"turner_in_{roll.name}", hold, grasp_open, 1.2),
        _phase(
            cfg,
            f"turner_grip_{roll.name}",
            hold,
            grasp_closed,
            0.6,
            check=CHECK_TURNER_GRIP_REO,
            check_side=cfg.turner_side,
            min_pads=1 if roll.grasp == "t0" else 2,
        ),
        _phase(cfg, f"holder_open_{roll.name}", hold_open, grasp_closed, 0.5),
        _phase(cfg, f"holder_away_{roll.name}", hold_open_away, grasp_closed, 0.8),
        _phase(cfg, f"roll_{roll.name}", hold_open_away, rolled, 2.6),
        _phase(cfg, f"recentre_{roll.name}", hold_open_away, recentred, 1.2),
        _phase(
            cfg,
            f"measure_{roll.name}",
            hold_open_away,
            recentred,
            0.7,
            check=CHECK_ROLLED,
            roll=roll,
            expected_rotation=rotation,
        ),
        _phase(cfg, f"holder_back_{roll.name}", hold_open, recentred, 1.0),
        _phase(
            cfg,
            f"holder_close_{roll.name}",
            hold,
            recentred,
            0.6,
            check=CHECK_HOLDER_GRIP_REO,
            check_side=cfg.holder_side,
            min_pads=2,
        ),
        _phase(
            cfg,
            f"turner_open_{roll.name}",
            hold,
            _with_gripper(recentred, cfg.gripper_open_q),
            0.5,
        ),
        _phase(cfg, f"turner_home_{roll.name}", hold, home, 1.1),
    ]


def roll_segment(cfg: AssemblyFullConfig, roll: Roll) -> list[PhysicalPhase]:
    """Phases of one roll, dispatched to the hand that owns its grasp."""
    return (
        holder_roll_segment(cfg, roll)
        if roll.side == cfg.holder_side
        else turner_roll_segment(cfg, roll)
    )


def _retreat_prefix(cfg: AssemblyFullConfig, presentation: oaf.Presentation) -> list[PhysicalPhase]:
    """The safe turner retreat that precedes every physical re-presentation.

    Reuses the Step 3.10 pull/lift/home phases (C1-C3): the holder pulls the cube
    away from the turner, the turner lifts straight up with its rolled
    orientation and only then unwinds on the way home, and the holder brings the
    cube back to its work pose.  These are all verified real trajectories.
    """
    reused = oaf.presentation_change_plan(cfg, presentation, wrist_roll_before_deg=0.0)
    phases: list[PhysicalPhase] = []
    for phase in reused[:-1]:  # drop the kinematic CHECK_REPRESENTED phase
        phases.append(
            PhysicalPhase(
                name=f"{PHASE_PREFIX}{phase.name}",
                side_cmds=phase.side_cmds,
                duration_s=phase.duration_s,
                check=phase.check,
                presentation=phase.presentation,
            )
        )
    return phases


def presentation_change_plan(
    cfg: AssemblyFullConfig,
    start: oaf.Presentation,
    target: oaf.Presentation,
    *,
    wrist_roll_before_deg: float = 0.0,
) -> list[PhysicalPhase]:
    """The whole physical re-presentation ``start -> target`` (zero kinematic steps).

    Raises:
        ValueError: when no in-grip roll word realises the change.
    """
    word = word_for_transition(cfg, start, target)
    phases = _retreat_prefix(cfg, target)
    hold = holder_hold(cfg)
    home = oaf.home_targets(cfg)[cfg.turner_side]
    phases.append(_phase(cfg, "holder_return", hold, home, float(cfg.dur_holder_return_s)))
    for roll in word:
        phases.extend(roll_segment(cfg, roll))
    phases.append(
        _phase(
            cfg,
            "final",
            hold,
            home,
            0.7,
            check=CHECK_REORIENTED,
            presentation=target,
        )
    )
    del wrist_roll_before_deg  # the physical reorientation resets the turner's roll
    return phases


# -- full episode plan ---------------------------------------------------------


def build_physical_full_plan(
    pose: oracle_e1.CubeLay,
    cfg: AssemblyFullConfig,
    moves: Sequence[Move],
) -> list[oaf.FullPhase]:
    """The whole full-solve plan with physical (not kinematic) re-presentations.

    Mirrors `oracle_assembly_full.build_full_plan` but between presentation groups
    it appends `presentation_change_plan` (real arm motions) instead of the
    kinematic re-placement placeholder.
    """
    executable = oaf.executable_moves(cfg, moves)
    phases: list[oaf.FullPhase] = list(oaf.pick_from_table_plan(pose, cfg))
    groups = oaf.presentation_groups(executable)
    move_index = 0
    roll = 0.0
    for group_index, (presentation, group) in enumerate(groups, start=1):
        if group_index > 1:
            previous = groups[group_index - 2][0]
            phases.extend(presentation_change_plan(cfg, previous, presentation))
            roll = 0.0
        for position, move in enumerate(group):
            move_index += 1
            phases.extend(
                oaf.turn_plan_full(
                    cfg,
                    move,
                    move_index,
                    wrist_roll_before_deg=roll,
                    approach_from_home=position == 0,
                )
            )
            roll += oaf.roll_angle_deg(move)
    phases.extend(oaf.end_settle_plan(cfg, oaf.turner_final_target(cfg, roll)))
    return phases


def presentation_change_words(
    cfg: AssemblyFullConfig, moves: Sequence[Move]
) -> tuple[tuple[str, ...], ...]:
    """The roll words of every re-presentation a move list needs (for reporting)."""
    groups = oaf.presentation_groups(oaf.executable_moves(cfg, moves))
    words: list[tuple[str, ...]] = []
    for (start, _group), (target, _next) in zip(groups, groups[1:]):
        words.append(tuple(roll.name for roll in word_for_transition(cfg, start, target)))
    return tuple(words)


def iter_rolls(cfg: AssemblyFullConfig, moves: Sequence[Move]) -> Iterator[Roll]:
    """Every roll a move list's re-presentations need, in execution order."""
    groups = oaf.presentation_groups(oaf.executable_moves(cfg, moves))
    for (start, _group), (target, _next) in zip(groups, groups[1:]):
        yield from word_for_transition(cfg, start, target)


__all__ = [
    "CHECK_HOLDER_GRIP_REO",
    "CHECK_REORIENTED",
    "CHECK_ROLLED",
    "CHECK_TURNER_GRIP_REO",
    "GENERATORS",
    "MANIP_CLOSE_DEPTH",
    "PHASE_PREFIX",
    "ROLL_BY_NAME",
    "PhysicalPhase",
    "Roll",
    "build_physical_full_plan",
    "closed_grasp",
    "holder_hold",
    "holder_roll_segment",
    "iter_rolls",
    "manipulation_grasp",
    "presentation_change_plan",
    "presentation_change_words",
    "presentation_of_quat",
    "quat_matrix",
    "recentred_target",
    "roll_rotation",
    "roll_segment",
    "rolled_target",
    "turner_roll_segment",
    "word_for_transition",
    "work_centre",
]
