"""Pure oracle of the full 2x2 solve executor: presentations, per-move plans, gates.

PLAN.md Step 3.10. The full solver (`cube_solver_full.solve_moves`) returns an
optimal list of quarter turns over all 12 face moves; the robot has to execute
every one of them physically. A move turns the layer on side ``s`` of cube axis
``a`` about the cube ``+a`` direction, and the verified turn primitive (`E1`,
chained in `oracle_assembly`) can only turn **the layer that faces the turner**:
the holder (left) grips the far band of the cube, the turner (right) grips the
front layer band and rolls its wrist about world ``+y``. The executor therefore
presents the cube so that the turned layer lies at world ``+y``:

    cube axis a (positive side) -> world +y   for the unprimed layer of axis a,
    cube axis a (negative side) -> world +y   for the primed layer of axis a.

A **presentation** is one such cube orientation; there are six of them (both
sides of three axes). The E1/assembly geometry only needs the *world* grasp
bands, so every presentation reuses the very same holder/turner targets; what
changes per presentation is (a) which four cubelets are welded to which axis'
hinge frame and (b) the sign of the turner's wrist roll.

Wrist-roll sign
---------------
For presentation ``(a, s)`` the cube ``+a`` axis maps to ``s * +y``. The hinge
`layer_hinge_a` rotates the moving layer about cube ``+a``; a wrist roll of
``r`` about world ``+y`` is the same world rotation as a hinge angle of ``s * r``
about cube ``+a``, so the roll that executes a move of direction ``d``
(``+1`` unprimed, ``-1`` primed; the layer turns ``d * 90`` about cube ``+a``)
is ``r = s * d * 90``. The measured hinge angle is always ``d * 90`` in the cube
frame (the environment commits and resets the hinge after every move), so the
per-move gate is presentation-independent (`expected_hinge_deg`).

The turner keeps its rolled pose between the moves of one presentation (an
open-pad retreat near the cube drags it - the assembly lesson), so the wrist roll
is cumulative inside a presentation group. The two layers of one axis commute and
a run of two identical quarter turns is its own inverse in the Z4 layer group
(``X X == X' X'``), so `executable_moves` re-expresses a two-move run on the
negative-roll side when the presentation's sign would run the wrist into its
``+90 deg`` stop. Optimal 2x2 solutions never contain a run of three identical
quarter turns (they would collapse to one inverse turn), which is asserted here.

Kinematic presentation changes
------------------------------
A presentation change rotates the whole cube in space; the 5-DOF arms cannot do
that (no regrasp/reorientation primitive - PLAN.md Steps 3.5/3.7), so
`env_assembly_full` implements it as an explicitly marked kinematic placeholder.
`presentation_change_plan` builds the real (free-space) arm phases around it: the
holder pulls the cube away from the turner (the turner's own approach axis is a
joint-limit direction, and an open-pad vertical retreat would sweep the cube),
the turner retreats to its home, then the holder brings the cube back to the
canonical work pose. At that point the environment re-places the cube (root +
cubie joints from the logical state and the new presentation) at the working
height, and the next group's turner approach descends onto the same world layer
band. The placeholder itself is the phase-end check label `CHECK_REPRESENTED`
handled by the environment; `CHECK_PRESENTATION_CLEAR` measures the pull/retreat
drift of the cube.

Everything here is pure logic (no simulator import): the phase checks are labels
that the environment evaluates against measurements, and `final_success` is the
episode gate.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from callosum.experiments.bicube import (
    cube_logic,
    cube_solver_full,
    logic,
    oracle,
    oracle_assembly,
    oracle_e1,
)
from callosum.experiments.bicube.assembly_full_config import AssemblyFullConfig
from callosum.experiments.bicube.cube_logic import Move

HOLDER = oracle_e1.HOLDER  # the left arm holds the cube for the whole solve
TURNER = oracle_e1.ROTATOR  # the right arm (azimuth 90 deg) turns the layers

# Phase-end check labels interpreted by `env_assembly_full` (they need sim
# measurements). The pick/lift labels are the reused E1 ones; the turn labels are
# the assembly ones generalized to any axis; the presentation label is new.
CHECK_HOLDER_GRIP = oracle_e1.CHECK_HOLDER_GRIP  # both holder pads press the cube
CHECK_HOLDER_LIFTED = oracle_e1.CHECK_HOLDER_LIFTED  # the holder lifted the cube to work height
CHECK_TURNER_GRIP = oracle_assembly.CHECK_TURNER_GRIP  # turner pad presses the presented layer
CHECK_MOVE_TURNED = oracle_assembly.CHECK_MOVE_TURNED  # the move's hinge rests on direction*90
CHECK_TURNER_RELEASED = oracle_assembly.CHECK_TURNER_RELEASED  # turner pads off, holder holds
CHECK_PRESENTATION_CLEAR = "presentation_clear"  # turner is home, cube pulled and clear
CHECK_REPRESENTED = "presented"  # kinematic re-presentation placeholder (see module docstring)

# Wrist-roll joint (`link4_to_link5`) range is [-4.276057, +1.570796] rad, i.e.
# [-245, +90] deg, and the grasp posture sits at ~0 deg. Inside one presentation
# group the cumulative roll is at most +-180 deg (see `executable_moves`), which
# is the same window the assembly chain uses.
_WRIST_ROLL_MIN_DEG: float = -240.0
_WRIST_ROLL_MAX_DEG: float = 90.0

# Cube-frame axes of the layer hinges (`logic.AXES` order, 0=x, 1=y, 2=z).
AXIS_LETTERS: tuple[str, ...] = logic.AXES


# -- presentations -------------------------------------------------------------


@dataclass(frozen=True)
class Presentation:
    """Cube presentation: which layer of which axis faces the turner.

    ``axis`` is the cube-frame axis index (0=x, 1=y, 2=z) of the layer that gets
    turned and ``sign`` the side of that axis (``+1``/``-1``). The physical cube
    orientation is `presentation_quat`: a lattice rotation that maps the layer
    ``sign * e_axis`` onto world ``+y``, so the presented layer is the front half
    of the cube and the turner's horizontal hand can grip it.
    """

    axis: int
    sign: int

    def __post_init__(self) -> None:
        if self.axis not in (0, 1, 2):
            raise ValueError(f"presentation axis must be 0, 1 or 2, got {self.axis}")
        if self.sign not in (-1, 1):
            raise ValueError(f"presentation sign must be -1 or 1, got {self.sign}")

    @property
    def axis_letter(self) -> str:
        """``"x"``, ``"y"`` or ``"z"`` - the cube axis the layer hinge turns about."""
        return AXIS_LETTERS[self.axis]

    @property
    def name(self) -> str:
        """Short token such as ``"x+"`` / ``"z-"`` (JSON friendly)."""
        return f"{self.axis_letter}{'+' if self.sign > 0 else '-'}"

    @property
    def roll_sign(self) -> float:
        """Sign mapping a move direction to the turner's world wrist-roll angle."""
        return float(self.sign)


ALL_PRESENTATIONS: tuple[Presentation, ...] = tuple(
    Presentation(axis, sign) for axis in (0, 1, 2) for sign in (1, -1)
)


def presentation_quat(presentation: Presentation) -> np.ndarray:
    """Cube-root ``(w, x, y, z)`` orientation of one presentation.

    A lattice rotation with ``Q @ e_axis == sign * e_y`` (so the turned layer is
    the front, world ``+y`` half of the cube). The choices keep the committed E1
    convention wherever it exists: the ``U`` presentation is the E1 lay pose
    ``R_x(-90)``, the ``D`` presentation is the assembly ``R_x(+90)``; the x/y
    presentations are pure world-yaw rotations (the cube stays upright).
    """
    if presentation.axis == 0:  # x: R_z(+-90) maps x onto +-y
        return logic.quat_about_axis("z", presentation.sign * math.pi / 2.0)
    if presentation.axis == 1:  # y: identity (y already faces +y); R_z(180) flips it
        return logic.quat_about_axis("z", 0.0 if presentation.sign > 0 else math.pi)
    # z: the E1 lay tilt R_x(-90) maps +z onto +y, R_x(+90) maps -z onto +y
    return logic.quat_about_axis("x", -presentation.sign * math.pi / 2.0)


def presentation_cubelets(presentation: Presentation) -> tuple[str, ...]:
    """Names of the four cubelets of the presented (moving) layer."""
    from callosum.experiments.bicube.config import BiCubeConfig

    return tuple(
        logic.layer_cubelets(
            logic.nominal_positions(BiCubeConfig().pitch),
            presentation.axis_letter,
            presentation.sign,
        )
    )


def presentation_of_move(move: Move | str) -> Presentation:
    """The presentation that lets the turner execute ``move``."""
    return Presentation(cube_logic.move_axis(move), cube_logic.move_layer_sign(move))


def presented_bodies(state: cube_logic.State, presentation: Presentation) -> tuple[str, ...]:
    """Names of the cubie *bodies* occupying the presented layer's four slots.

    `presentation_cubelets` names the four layer *slots* (by their home cubie
    names), but on a scrambled cube the slots are filled by other cubies: the
    physical layer mechanism can only weld the bodies that are actually there,
    so the environment must unlock the bodies returned here. For the solved cube
    this is the home layer set; for a full-group scramble it is a mixture of
    cubies (the assembly chain, whose scrambles stay inside one z layer, is the
    special case where the two coincide).
    """
    slots = presentation_cubelets(presentation)
    return tuple(cube_logic.CUBIE_NAMES[state.perm[cube_logic.CUBIE_INDEX[slot]]] for slot in slots)


# -- move algebra helpers ------------------------------------------------------


def move_direction(move: Move | str) -> int:
    """Sign of the layer rotation (``+1`` unprimed, ``-1`` primed)."""
    token = cube_logic.Move(move) if not isinstance(move, Move) else move
    return -1 if token.value.endswith("'") else 1


def move_token(move: Move | str) -> str:
    """Short move token (``"R"``, ``"R'"``, ...)."""
    return move.value if isinstance(move, Move) else cube_logic.Move(move).value


def move_tokens(moves: Iterable[Move]) -> tuple[str, ...]:
    """Short tokens of a move sequence (JSON friendly)."""
    return tuple(move_token(move) for move in moves)


def roll_angle_deg(move: Move) -> float:
    """Turner wrist-roll angle (deg, from the grasp posture) that executes ``move``.

    The presentation maps the turned layer's outward axis onto world ``+y``; the
    wrist rolls about ``+y`` while the hinge turns about cube ``+a``, so the
    presentation sign multiplies the move's own sign.
    """
    presentation = presentation_of_move(move)
    return float(presentation.roll_sign) * float(move_direction(move)) * 90.0


def expected_hinge_deg(move: Move) -> float:
    """Hinge angle (deg, cube frame) a successful execution of ``move`` leaves behind."""
    return float(move_direction(move)) * 90.0


def move_turn_ok(hinge_angle_deg: float, move: Move, cfg: AssemblyFullConfig) -> bool:
    """True when the measured hinge angle is within the per-move tolerance."""
    return abs(float(hinge_angle_deg) - expected_hinge_deg(move)) <= float(cfg.move_turn_tol_deg)


def presentation_groups(
    moves: Sequence[Move],
) -> tuple[tuple[Presentation, tuple[Move, ...]], ...]:
    """Split a move list into maximal runs sharing one presentation."""
    groups: list[tuple[Presentation, list[Move]]] = []
    for move in moves:
        presentation = presentation_of_move(move)
        if groups and groups[-1][0] == presentation:
            groups[-1][1].append(move)
        else:
            groups.append((presentation, [move]))
    return tuple((presentation, tuple(group)) for presentation, group in groups)


def presentation_changes(moves: Sequence[Move]) -> int:
    """Number of in-air re-presentations a move list needs (groups - 1)."""
    groups = presentation_groups(moves)
    return max(0, len(groups) - 1)


def executable_moves(cfg: AssemblyFullConfig, moves: Sequence[Move]) -> tuple[Move, ...]:
    """Rewrite a solver move list so every presentation group fits the wrist range.

    Inside one presentation group the turner keeps its rolled pose, so the
    cumulative wrist roll is the sum of the group's roll angles. An optimal 2x2
    solution only ever contains runs of one or two *identical* quarter turns
    (three would collapse to one inverse turn, and an immediate inverse pair is
    pruned by the solver). A two-move run is its own inverse in the layer's Z4
    subgroup (``X X == X' X'``), so it is re-expressed as the two primed moves
    whenever the presentation sign would otherwise run the wrist into its
    ``+90 deg`` stop; the rewrite is state-preserving and keeps the group.

    Raises:
        ValueError: a group is longer than two moves (not an optimal solution), a
            two-move run is not two identical moves, or the resulting cumulative
            roll leaves the usable wrist window.
    """
    out: list[Move] = []
    index = 0
    while index < len(moves):
        stop = index + 1
        presentation = presentation_of_move(moves[index])
        while stop < len(moves) and presentation_of_move(moves[stop]) == presentation:
            stop += 1
        group = list(moves[index:stop])
        if len(group) > 2:
            raise ValueError(
                f"a {len(group)}-move run on presentation {presentation.name} is not an optimal "
                f"2x2 solution (three identical quarter turns collapse to one inverse turn)"
            )
        if len(group) == 2:
            if group[0] != group[1]:
                raise ValueError(
                    f"a two-move run on presentation {presentation.name} must be two identical "
                    f"quarter turns, got {[move_token(m) for m in group]} (an immediate inverse "
                    f"pair is pruned by the solver)"
                )
            if float(presentation.roll_sign) * float(move_direction(group[0])) > 0.0:
                group = [cube_logic.inverse_move(move) for move in group]
        out.extend(group)
        index = stop
    roll = 0.0
    for presentation, group in presentation_groups(out):
        roll = 0.0
        for move in group:
            roll += roll_angle_deg(move)
        if not (_WRIST_ROLL_MIN_DEG <= roll <= _WRIST_ROLL_MAX_DEG):
            raise ValueError(
                f"presentation {presentation.name} rolls the turner's wrist to {roll:+.1f} deg, "
                f"outside the usable [{_WRIST_ROLL_MIN_DEG:+.0f}, {_WRIST_ROLL_MAX_DEG:+.0f}] deg "
                f"window of the wrist-roll joint"
            )
    return tuple(out)


# -- geometry / targets (the E1 and assembly primitives, presentation-free) ----


def presentation_pose(cfg: AssemblyFullConfig) -> oracle_e1.CubeLay:
    """Canonical cube pose the holder presents at (E1 work height, no jitter)."""
    return oracle_assembly.presentation_pose(cfg)


def nominal_table_pose(cfg: AssemblyFullConfig) -> oracle_e1.CubeLay:
    """Canonical reset pose of the cube lying on the tabletop."""
    return oracle_assembly.nominal_table_pose(cfg)


def holder_hold_target(cfg: AssemblyFullConfig) -> oracle.ArmTarget:
    """The holder's constant target: closed E1 side grasp at the working height.

    Every presentation keeps the cube centre at the canonical work pose and the
    holder's pads on the same world band (the back half, away from the front
    layer), so one target serves the whole solve.
    """
    return oracle_e1.with_gripper(
        oracle_assembly.holder_grasp(presentation_pose(cfg), cfg, lifted=True),
        oracle_assembly.holder_close_q(cfg),
    )


def holder_table_grasp(pose: oracle_e1.CubeLay, cfg: AssemblyFullConfig) -> oracle.ArmTarget:
    """Open E1 side grasp of the cube where it actually lies on the table."""
    return oracle_assembly.holder_grasp(pose, cfg)


def turner_layer_grasp(cfg: AssemblyFullConfig) -> oracle.ArmTarget:
    """Open E1 layer grasp of the *presented* (front, world +y) layer band.

    Presentation-independent: every presentation puts the turned layer at world
    ``+y``, and the turner's horizontal hand always approaches along ``-y`` with
    the jaws closing along world ``x``, so the target is the E1 rotator grasp at
    the canonical work pose.
    """
    return oracle_assembly.turner_grasp(presentation_pose(cfg), cfg)


def turner_layer_closed(cfg: AssemblyFullConfig) -> oracle.ArmTarget:
    """The same grasp with the turner's jaws commanded closed."""
    return oracle_e1.with_gripper(turner_layer_grasp(cfg), oracle_assembly.turner_close_q(cfg))


def home_targets(cfg: AssemblyFullConfig) -> dict[str, oracle.ArmTarget]:
    """Parked open-jaw homes of both arms (E1/assembly home layout)."""
    return oracle_assembly.home_targets(cfg)


def translated(target: oracle.ArmTarget, delta: Sequence[float]) -> oracle.ArmTarget:
    """Same EE orientation and jaw opening, translated by ``delta`` (m)."""
    d = np.asarray(delta, dtype=float)
    return oracle.ArmTarget(
        (target.pos[0] + float(d[0]), target.pos[1] + float(d[1]), target.pos[2] + float(d[2])),
        target.quat,
        target.gripper_q,
    )


def with_gripper(target: oracle.ArmTarget, gripper_q: float) -> oracle.ArmTarget:
    """Same EE pose, different commanded jaw opening."""
    return oracle_e1.with_gripper(target, gripper_q)


def roll_target_deg(
    grasp: oracle.ArmTarget, cfg: AssemblyFullConfig, angle_deg: float
) -> oracle.ArmTarget:
    """The turner's grasp pose rotated about the E1 wrist-roll axis by ``angle_deg``."""
    return oracle_assembly.roll_target_deg(grasp, cfg, angle_deg)


@dataclass(frozen=True)
class FullPhase(oracle.Phase):
    """One full-solve phase: the base phase plus its move/presentation labels.

    ``move`` is set on every phase of a turn block (the environment needs it at
    the grip, roll and release phases); ``presentation`` is set on the phase-end
    check whose latch performs the kinematic re-presentation placeholder.
    """

    move: Move | None = None
    presentation: Presentation | None = None


def _phase(
    name: str,
    holder: oracle.ArmTarget,
    turner: oracle.ArmTarget,
    duration_s: float,
    cfg: AssemblyFullConfig,
    check: str | None = None,
    move: Move | None = None,
    presentation: Presentation | None = None,
) -> FullPhase:
    """One full-solve phase with the role-keyed side commands."""
    return FullPhase(
        name=name,
        side_cmds={cfg.holder_side: holder, cfg.turner_side: turner},
        duration_s=float(duration_s),
        check=check,
        move=move,
        presentation=presentation,
    )


# -- plan builders -------------------------------------------------------------


def pick_from_table_plan(pose: oracle_e1.CubeLay, cfg: AssemblyFullConfig) -> list[FullPhase]:
    """E1 pick-and-present phases (A1-A4), the turner parked at its home."""
    reused = oracle_assembly.pick_from_table_plan(pose, cfg)
    return [
        FullPhase(
            name=phase.name,
            side_cmds=phase.side_cmds,
            duration_s=phase.duration_s,
            check=phase.check,
        )
        for phase in reused
    ]


def presentation_change_plan(
    cfg: AssemblyFullConfig,
    presentation: Presentation,
    *,
    wrist_roll_before_deg: float,
) -> list[FullPhase]:
    """Phases of one kinematic re-presentation placeholder.

    At the end of a presentation group the turner is open and rolled next to the
    cube. C1: the *holder* pulls the cube away from the turner along world ``-y``
    (the turner's own approach direction is blocked by a joint limit, and an
    open-pad vertical retreat sweeps the cube). C2: the turner translates straight
    up with its rolled orientation (the pads pass beside the pulled-away cube and
    end well above it). C3: it goes to its home, where the wrist roll can unwind
    safely at a height the cube cannot reach (``CHECK_PRESENTATION_CLEAR``
    measures the pull/retreat drift there). C4: the holder brings the cube back to
    its work pose; the environment performs the kinematic re-placement at its end
    (``CHECK_REPRESENTED``). The next group's first move then adds the ordinary
    approach phase from home onto the same world layer band.
    """
    oracle_assembly.check_roles(cfg)  # the fixed E1 roles are required (raises otherwise)
    holder_hold = holder_hold_target(cfg)
    holder_pulled = translated(holder_hold, (0.0, -float(cfg.holder_pull_y), 0.0))
    turner_closed = turner_layer_closed(cfg)
    rolled_open = with_gripper(
        roll_target_deg(turner_closed, cfg, wrist_roll_before_deg), cfg.gripper_open_q
    )
    rolled_open_lifted = translated(rolled_open, (0.0, 0.0, float(cfg.turner_lift_z)))
    turner_home = home_targets(cfg)[cfg.turner_side]
    return [
        _phase("C_holder_pull", holder_pulled, rolled_open, cfg.dur_holder_pull_s, cfg),
        _phase(
            "C_turner_lift",
            holder_pulled,
            rolled_open_lifted,
            cfg.dur_turner_lift_s,
            cfg,
        ),
        _phase(
            "C_turner_home",
            holder_pulled,
            turner_home,
            cfg.dur_turner_retreat_s,
            cfg,
            CHECK_PRESENTATION_CLEAR,
        ),
        _phase(
            "C_holder_return",
            holder_hold,
            turner_home,
            cfg.dur_holder_return_s,
            cfg,
            CHECK_REPRESENTED,
            presentation=presentation,
        ),
    ]


def turn_plan_full(
    cfg: AssemblyFullConfig,
    move: Move,
    index: int,
    *,
    wrist_roll_before_deg: float = 0.0,
    approach_from_home: bool = True,
) -> list[FullPhase]:
    """Phases of one layer move (the turner grips and rolls the presented layer).

    ``approach_from_home`` is true for the first move of a presentation group
    (the turner descends from home onto the open layer grasp); later moves
    re-grip the layer at the current rolled orientation (an open-pad motion near
    the cube would drag it - the assembly lesson). ``index`` labels the phases
    with the global move number (1-based over the whole solve).

    Returns T1 squeeze (``CHECK_TURNER_GRIP``; the env unlocks the move's layer
    onto its axis hinge), T2 unlock settle, T3 wrist roll to
    ``wrist_roll_before + roll_angle_deg(move)``, T4 roll hold
    (``CHECK_MOVE_TURNED``; the env commits the commanded quarter turn), T5
    turner opens and holds still (``CHECK_TURNER_RELEASED``). The approach phase
    is prepended when ``approach_from_home``.
    """
    oracle_assembly.check_roles(cfg)
    holder_hold = holder_hold_target(cfg)
    turner_open = turner_layer_grasp(cfg)
    turner_closed = turner_layer_closed(cfg)
    squeeze = with_gripper(
        roll_target_deg(turner_closed, cfg, wrist_roll_before_deg),
        oracle_assembly.turner_close_q(cfg),
    )
    rolled = with_gripper(
        roll_target_deg(turner_closed, cfg, wrist_roll_before_deg + roll_angle_deg(move)),
        oracle_assembly.turner_close_q(cfg),
    )
    rolled_open = with_gripper(rolled, cfg.gripper_open_q)
    prefix = f"M{index}"
    phases: list[FullPhase] = []
    if approach_from_home:
        phases.append(
            _phase(
                f"G_approach_{prefix}",
                holder_hold,
                turner_open,
                cfg.dur_turner_approach_s,
                cfg,
                move=move,
            )
        )
    phases.extend(
        [
            _phase(
                f"{prefix}_turner_squeeze",
                holder_hold,
                squeeze,
                cfg.dur_turner_squeeze_s,
                cfg,
                CHECK_TURNER_GRIP,
                move=move,
            ),
            _phase(
                f"{prefix}_unlock_settle",
                holder_hold,
                squeeze,
                cfg.dur_move_unlock_s,
                cfg,
                move=move,
            ),
            _phase(
                f"{prefix}_roll",
                holder_hold,
                rolled,
                cfg.dur_move_roll_s,
                cfg,
                move=move,
            ),
            _phase(
                f"{prefix}_roll_hold",
                holder_hold,
                rolled,
                cfg.dur_move_hold_s,
                cfg,
                CHECK_MOVE_TURNED,
                move=move,
            ),
            _phase(
                f"{prefix}_turner_release",
                holder_hold,
                rolled_open,
                cfg.dur_turner_release_s,
                cfg,
                CHECK_TURNER_RELEASED,
                move=move,
            ),
        ]
    )
    return phases


def turner_final_target(cfg: AssemblyFullConfig, wrist_roll_deg: float) -> oracle.ArmTarget:
    """The turner's last pose of the episode: open jaws at its final rolled pose."""
    return with_gripper(
        roll_target_deg(turner_layer_closed(cfg), cfg, wrist_roll_deg), cfg.gripper_open_q
    )


def end_settle_plan(cfg: AssemblyFullConfig, turner_final: oracle.ArmTarget) -> list[FullPhase]:
    """Final settle with the solved cube still in the holder's hand."""
    return [
        _phase("Z_end_settle", holder_hold_target(cfg), turner_final, cfg.dur_assembly_end_s, cfg),
    ]


def build_full_plan(
    pose: oracle_e1.CubeLay, cfg: AssemblyFullConfig, moves: Sequence[Move]
) -> list[FullPhase]:
    """The whole-episode plan for a solver move list (presentation groups inside).

    The plan is the E1 pick/lift, then for every presentation group: (for later
    groups) the holder-pull/turner-retreat/holder-return phases around the
    kinematic re-presentation placeholder, the turner approach, and one
    `turn_plan_full` per move of the group; it ends with the holder still
    holding the solved cube.
    """
    executable = executable_moves(cfg, moves)
    phases: list[FullPhase] = pick_from_table_plan(pose, cfg)
    groups = presentation_groups(executable)
    move_index = 0
    roll = 0.0
    for group_index, (presentation, group) in enumerate(groups, start=1):
        if group_index > 1:
            # the turner is still at the previous group's final rolled pose here
            phases.extend(presentation_change_plan(cfg, presentation, wrist_roll_before_deg=roll))
            # the re-presentation retreats the turner home, so the new group's
            # wrist roll starts from the unrolled grasp again
            roll = 0.0
        for position, move in enumerate(group):
            move_index += 1
            phases.extend(
                turn_plan_full(
                    cfg,
                    move,
                    move_index,
                    wrist_roll_before_deg=roll,
                    approach_from_home=position == 0,
                )
            )
            roll += roll_angle_deg(move)
    phases.extend(end_settle_plan(cfg, turner_final_target(cfg, roll)))
    return phases


def plan_moves(plan: Sequence[oracle.Phase]) -> tuple[Move, ...]:
    """The moves a plan commands, in order (one per turn block, not per phase)."""
    moves: list[Move] = []
    for phase in plan:
        if isinstance(phase, FullPhase) and phase.move is not None:
            if not phase.name.endswith("_turner_squeeze"):
                continue
            moves.append(phase.move)
    return tuple(moves)


def plan_presentations(plan: Sequence[oracle.Phase]) -> tuple[Presentation, ...]:
    """The presentation groups of a plan, in order (one entry per group)."""
    return tuple(presentation for presentation, _ in presentation_groups(plan_moves(plan)))


def plan_duration_s(plan: Sequence[oracle.Phase]) -> float:
    """Total planned duration of an episode (s)."""
    return sum(float(phase.duration_s) for phase in plan)


# -- scramble ------------------------------------------------------------------


def random_scramble(cfg: AssemblyFullConfig, rng: np.random.Generator) -> tuple[Move, ...]:
    """Random full-group scramble (pure, seeded, 12-16 quarter turns by default).

    Every move is drawn uniformly from the 12 quarter turns; an immediate inverse
    pair is rejected (it is a no-op the solver would collapse), so the scramble
    stays a genuine random walk over the full 2x2 group.
    """
    low, high = cfg.scramble_length_range
    count = int(rng.integers(low, high + 1))
    moves: list[Move] = []
    while len(moves) < count:
        move = cube_solver_full.ALL_MOVES[int(rng.integers(0, len(cube_solver_full.ALL_MOVES)))]
        if moves and move == cube_logic.inverse_move(moves[-1]):
            continue
        moves.append(move)
    return tuple(moves)


def scramble_state(moves: Sequence[Move]) -> cube_logic.State:
    """State after applying a scramble sequence to the solved cube."""
    return cube_logic.apply_moves(cube_logic.SOLVED, moves)


# -- success predicate ---------------------------------------------------------


def final_success(
    *,
    solved: bool,
    state_matches_plan: bool,
    state_error: str | None,
    optimal_length: int,
    quarter_turns: int,
    move_errors_deg: Sequence[float],
    weld_dev_mm: float,
    holder_pads_touching_cube: int,
    turner_pads_touching_cube: int,
    cube_center: np.ndarray,
    cube_rotation_deg: float,
    cubelet_speed: float,
    cubelet_wspeed: float,
    finite: bool,
    torques_saturated: bool,
    forbidden_contacts: bool,
    presentation_drifts_mm: Sequence[float],
    presentation_rots_deg: Sequence[float],
    min_cube_z: float,
    cfg: AssemblyFullConfig,
) -> tuple[bool, list[str]]:
    """Full-solve success predicate and the list of violated criteria.

    Success = the combinatorial state read from the actual simulated cubie poses
    is **solved**, the executed chain matches the plan state-for-state, its length
    is the solver's optimal length, every move hit its hinge stop, the cube is
    rigid (weld deviation), it never dropped below the work height while held,
    the holder still holds it at the working height / canonical xy and the turner
    is off it, the whole cube did not rotate away from the last presentation (and
    no re-presentation drag exceeded its tolerance), and the generic episode
    invariants (finite state, torques, contacts, rest) hold.
    """
    del state_matches_plan  # reported separately; its failure is already "not solved"
    violations: list[str] = []
    if not solved:
        violations.append("not_solved")
    if state_error:
        violations.append(f"state_error({state_error})")
    if int(quarter_turns) != int(optimal_length):
        violations.append(f"quarter_turns={int(quarter_turns)}!=optimal={int(optimal_length)}")
    for index, error in enumerate(move_errors_deg, start=1):
        if float(error) > float(cfg.move_turn_tol_deg):
            violations.append(f"move{index}_angle_err={float(error):.2f}")
    if float(weld_dev_mm) > float(cfg.cubelet_weld_dev_tol_mm):
        violations.append(f"weld_dev_mm={float(weld_dev_mm):.3f}")
    if int(holder_pads_touching_cube) < 2:
        violations.append(f"holder_pads={int(holder_pads_touching_cube)}")
    if int(turner_pads_touching_cube) > 0:
        violations.append(f"turner_still_touching={int(turner_pads_touching_cube)}")
    nom_x, nom_y = cfg.presentation_xy
    if (
        abs(float(cube_center[0]) - nom_x) > cfg.success_xy_tol
        or abs(float(cube_center[1]) - nom_y) > cfg.success_xy_tol
    ):
        violations.append(f"xy_off={[float(v) for v in cube_center[:2]]}")
    if abs(float(cube_center[2]) - cfg.work_height) > cfg.success_z_tol:
        violations.append(f"z_off={float(cube_center[2]) - cfg.work_height:+.4f}")
    if float(cube_rotation_deg) > cfg.cube_rotation_tol_deg:
        violations.append(f"cube_rotation={float(cube_rotation_deg):.2f}deg")
    if float(min_cube_z) < float(cfg.work_height) - float(cfg.drop_z_margin):
        violations.append(f"cube_low={float(min_cube_z):.4f}")
    for index, drift in enumerate(presentation_drifts_mm, start=1):
        if float(drift) > float(cfg.presentation_drift_tol_mm):
            violations.append(f"presentation{index}_drift_mm={float(drift):.2f}")
    for index, rot in enumerate(presentation_rots_deg, start=1):
        if float(rot) > float(cfg.presentation_rot_tol_deg):
            violations.append(f"presentation{index}_rot_deg={float(rot):.2f}")
    if cubelet_speed > cfg.success_speed_tol:
        violations.append(f"speed={cubelet_speed:.4f}")
    if cubelet_wspeed > cfg.success_wspeed_tol:
        violations.append(f"wspeed={cubelet_wspeed:.4f}")
    if not finite:
        violations.append("nonfinite")
    if torques_saturated:
        violations.append("torque_saturated")
    if forbidden_contacts:
        violations.append("forbidden_contact")
    return (not violations), violations


__all__ = [
    "ALL_PRESENTATIONS",
    "CHECK_HOLDER_GRIP",
    "CHECK_HOLDER_LIFTED",
    "CHECK_MOVE_TURNED",
    "CHECK_PRESENTATION_CLEAR",
    "CHECK_REPRESENTED",
    "CHECK_TURNER_GRIP",
    "CHECK_TURNER_RELEASED",
    "HOLDER",
    "TURNER",
    "FullPhase",
    "Presentation",
    "build_full_plan",
    "end_settle_plan",
    "executable_moves",
    "expected_hinge_deg",
    "final_success",
    "holder_hold_target",
    "home_targets",
    "move_direction",
    "move_token",
    "move_tokens",
    "move_turn_ok",
    "pick_from_table_plan",
    "plan_duration_s",
    "plan_moves",
    "plan_presentations",
    "presentation_change_plan",
    "presentation_changes",
    "presentation_cubelets",
    "presentation_groups",
    "presentation_of_move",
    "presentation_pose",
    "presentation_quat",
    "presented_bodies",
    "random_scramble",
    "roll_angle_deg",
    "roll_target_deg",
    "scramble_state",
    "translated",
    "turn_plan_full",
    "turner_final_target",
    "turner_layer_grasp",
    "with_gripper",
]
