"""Pure CoP-assembly oracle: pick the cube, chain layer turns, check the solve.

The assembly scenario (`assembly_config.AssemblyConfig`, PLAN.md Step 3.5,
increment 2) chains the verified E1 side-layer turn: the holder takes the cube
off the tabletop and lifts it to the working height once, then the turner
executes every move of the solve plan while the holder keeps holding the cube.
A move is: the turner descends onto the presented layer band and squeezes, the
environment unlocks that layer (its four cubies move from the cube root welds to
the ``layer_frame`` welds), the turner rolls its wrist by ``direction * 90``
degrees about the E1 wrist-roll axis (the layer runs onto its hinge stop), the
environment commits the turned layer (re-welds it to the root at its commanded
quarter turn and resets the hinge), and the turner opens its jaws and keeps the
rolled pose. A later move re-grips the layer right there: an open-pad retreat or
unwind would sweep the pads through the cube's corners and drag the cube out of
the holder's grip (measured on the pod), so the turner never moves its open pads
around the cube. Between moves the cube stays where it was: the committed cube
is rigid and the same layer is presented. The wrist roll is cumulative (the
turner keeps the rolled pose), so `executable_moves` re-expresses a two-move
chain on the negative-roll side to stay inside the wrist-roll joint range.

Everything here is pure logic (no simulator import): the phase checks are labels
that `env_assembly` evaluates against measurements (pads, hinge angle, solved
state) and `final_success` is the episode gate. The E1 primitives are reused
directly (`oracle_e1.roll_target`, the lay/pose helpers, the E1 check labels and
closing law); the role-generic grasp targets here reduce to the E1 ones for the
default assignment, which `tests/experiments/bicube/test_oracle_assembly.py`
pins.

The presentation (`presented_layer`) decides the roll sign: for the ``U`` layer
the cube ``+z`` hinge axis is world ``+y`` (the E1 configuration, where +90 roll
turned the layer +90), for the ``D`` layer it is world ``-y``, so the same hinge
turn needs the opposite wrist roll (`roll_angle_deg`).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace

import numpy as np

from callosum.experiments.bicube import cube_logic, logic, oracle, oracle_e1
from callosum.experiments.bicube.assembly_config import AssemblyConfig
from callosum.experiments.bicube.cube_logic import Move
from callosum.experiments.bicube.scene_xml import grasp_quat_world

# Role names of the E1 phase machine. They are mapped to the configured sides;
# for the fixed-role increment they are the E1 arms (`left` holder, `right`
# turner) and the grasp geometry below reduces to the E1 one exactly.
HOLDER = oracle_e1.HOLDER
TURNER = oracle_e1.ROTATOR

# Phase-end check labels interpreted by `env_assembly` (they need sim
# measurements). The pick/lift labels are the E1 ones verbatim; the three turn
# labels are new (the move label carries the commanded `Move`).
CHECK_HOLDER_GRIP = oracle_e1.CHECK_HOLDER_GRIP  # both holder pads press the cube on the table
CHECK_HOLDER_LIFTED = (
    oracle_e1.CHECK_HOLDER_LIFTED
)  # the holder alone lifted the cube to work height
CHECK_TURNER_GRIP = "turner_grip"  # a turner pad presses the presented layer (then unlock it)
CHECK_MOVE_TURNED = "move_turned"  # the layer hinge rests on direction*90 (then commit it)
CHECK_TURNER_RELEASED = "turner_released"  # turner pads off the cube, holder still holds


@dataclass(frozen=True)
class AssemblyPhase(oracle.Phase):
    """One assembly phase: the E1 phase plus the move it executes (turn phases)."""

    move: Move | None = None


# -- move algebra helpers ------------------------------------------------------


def move_layer(move: Move) -> str:
    """Layer name (``"U"``/``"D"``) of a move."""
    return "U" if move in (Move.U, Move.U_PRIME) else "D"


def move_direction(move: Move) -> int:
    """Sign of the layer rotation (``+1`` for ``U``/``D``, ``-1`` for the primes)."""
    return 1 if move in (Move.U, Move.D) else -1


def move_token(move: Move) -> str:
    """Short move token (``"U"``, ``"U'"``, ``"D"``, ``"D'"``)."""
    return move.value


def move_tokens(moves: Iterable[Move]) -> tuple[str, ...]:
    """Short tokens of a move sequence (JSON friendly)."""
    return tuple(move_token(move) for move in moves)


def move_for(layer: str, direction: int) -> Move:
    """The `Move` of a (layer, direction) pair (inverse of the two helpers above)."""
    if layer not in ("U", "D"):
        raise ValueError(f"layer must be 'U' or 'D', got {layer!r}")
    if direction not in (-1, 1):
        raise ValueError(f"direction must be -1 or +1, got {direction!r}")
    token = layer if direction > 0 else layer + "'"
    return cube_logic.Move(token)


def roll_angle_deg(cfg: AssemblyConfig, move: Move) -> float:
    """Turner wrist-roll target (deg) that executes ``move`` on the presented layer.

    The E1 convention (verified on the pod, 256/256): a ``+90`` roll about the
    wrist-roll axis turns the showcased layer by ``+90`` on its hinge. For the
    ``D`` presentation the layer axis points the other way, so the roll sign
    flips (`cfg.roll_sign_for_presentation`). The hinge angle itself is always
    ``direction * 90`` (see `expected_hinge_deg`), because the environment
    commits and resets the hinge after every move.
    """
    return float(move_direction(move)) * 90.0 * float(cfg.roll_sign_for_presentation)


def expected_hinge_deg(move: Move) -> float:
    """Layer hinge angle (deg) a successful execution of ``move`` leaves behind."""
    return float(move_direction(move)) * 90.0


def move_turn_ok(hinge_angle_deg: float, move: Move, cfg: AssemblyConfig) -> bool:
    """True when the hinge angle is within ``cfg.move_turn_tol_deg`` of its target."""
    return abs(float(hinge_angle_deg) - expected_hinge_deg(move)) <= float(cfg.move_turn_tol_deg)


def check_roles(cfg: AssemblyConfig) -> None:
    """Validate that the configured roles can execute the fixed presentation.

    The turner must be the arm whose base lies on the presented layer's side of
    the cube (world ``+y`` = azimuth 90 deg = the ``right`` arm), because it has
    to grip the layer band that faces the cube's ``+y`` side. This is the E1
    geometry; swapping the roles (or putting the turner on the far side) needs
    the re-grasp/re-presentation increment and is rejected here instead of
    silently producing an unreachable plan.
    """
    turner_azimuth = math.degrees(cfg.azimuth_rad(cfg.turner_side)) % 360.0
    if abs(turner_azimuth - 90.0) > 1e-6:
        raise ValueError(
            f"the fixed-role assembly presentation needs the turner on the cube's "
            f"+y side (azimuth 90 deg, the 'right' arm); turner_side="
            f"{cfg.turner_side!r} has azimuth {turner_azimuth:.1f} deg. Role swap / "
            f"re-presentation is the later CoP increment."
        )


# -- geometry (E1 primitives, role-generic sides) ------------------------------


def presentation_pose(cfg: AssemblyConfig) -> oracle_e1.CubeLay:
    """Pose the holder presents the cube at (E1: canonical xy, work height, lay tilt)."""
    return oracle_e1.presentation_pose(cfg)


def nominal_table_pose(cfg: AssemblyConfig) -> oracle_e1.CubeLay:
    """Canonical pose of the cube lying on the tabletop (before the holder grips it)."""
    return oracle_e1.nominal_table_pose(cfg)


def _base_dir(pose: oracle_e1.CubeLay, side: str, cfg: AssemblyConfig) -> np.ndarray:
    """World unit vector from the cube centre towards the arm's base (yaws with the cube)."""
    return logic.quat_rotate(
        logic.quat_multiply(
            logic.quat_about_axis("z", pose.yaw_rad),
            logic.quat_about_axis("z", cfg.azimuth_rad(side)),
        ),
        np.array([1.0, 0.0, 0.0]),
    )


def holder_grasp(
    pose: oracle_e1.CubeLay, cfg: AssemblyConfig, *, lifted: bool = False
) -> oracle.ArmTarget:
    """Holder's E1 side grasp of the whole cube (table pose or lifted presentation).

    Reuses `oracle.grasp_target`, so for ``cfg.holder_side == "left"`` this is
    exactly `oracle_e1.holder_grasp` (the verified E1 target).
    """
    target = oracle_e1.work_pose(pose, cfg) if lifted else pose
    return oracle.grasp_target(
        oracle.CubePose(tuple(float(v) for v in target.center), target.yaw_rad),
        cfg.holder_side,
        cfg,
    )


def turner_grasp(pose: oracle_e1.CubeLay, cfg: AssemblyConfig) -> oracle.ArmTarget:
    """Turner's grasp of the presented layer band (E1 rotator grasp, role-generic).

    The E1 side grasp applied to the presented *layer centre*: the TCP sits
    ``cfg.grasp_offset_y`` from the layer centre along the turner's approach
    direction, so the pads straddle the layer's pm x faces near the presented
    face. The hand is horizontal (``cfg.rotator_tilt_rad == 0``), which makes the
    wrist-roll axis parallel to the presented layer axis. For
    ``cfg.turner_side == "right"`` this is exactly `oracle_e1.rotator_grasp`.
    """
    lifted = oracle_e1.work_pose(pose, cfg)
    pos = (
        oracle_e1.layer_center(lifted, cfg)
        + _base_dir(lifted, cfg.turner_side, cfg) * cfg.grasp_offset_y
    )
    quat = grasp_quat_world(
        cfg.turner_side,
        lifted.yaw_rad,
        cfg.rotator_tilt_rad,
        cfg.azimuth_rad(cfg.turner_side),
    )
    return oracle.ArmTarget(
        tuple(float(v) for v in pos), tuple(float(v) for v in quat), cfg.gripper_open_q
    )


def home_targets(cfg: AssemblyConfig) -> dict[str, oracle.ArmTarget]:
    """Both arms parked above their first grasp pose (open jaws, grasp orientation).

    The holder waits above its *nominal* table grasp (the plan moves it to the
    jittered table grasp itself), the turner waits above the canonical layer
    grasp it will take after the lift; both are pure vertical offsets, so neither
    wrist rotates on the approach and the homes are jitter-free. This is the E1
    home layout, role-keyed; for the default roles the targets equal
    `oracle_e1.home_targets`.
    """
    holder = holder_grasp(nominal_table_pose(cfg), cfg)
    turner = turner_grasp(presentation_pose(cfg), cfg)
    return {
        cfg.holder_side: oracle.ArmTarget(
            (holder.pos[0], holder.pos[1], holder.pos[2] + cfg.holder_home_lift_z),
            holder.quat,
            holder.gripper_q,
        ),
        cfg.turner_side: oracle.ArmTarget(
            (turner.pos[0], turner.pos[1], turner.pos[2] + cfg.turner_home_lift_z),
            turner.quat,
            turner.gripper_q,
        ),
    }


def raised(target: oracle.ArmTarget, lift_z: float) -> oracle.ArmTarget:
    """Same EE orientation and jaw opening, translated ``lift_z`` up."""
    return oracle.ArmTarget(
        (target.pos[0], target.pos[1], target.pos[2] + float(lift_z)),
        target.quat,
        target.gripper_q,
    )


def holder_close_q(cfg: AssemblyConfig) -> float:
    """Commanded `right_clamp` target of the holder grip (E1 table grip)."""
    return cfg.close_q(cfg.holder_close_depth)


def turner_close_q(cfg: AssemblyConfig) -> float:
    """Commanded `right_clamp` target of the turner's layer grip (E1 layer grip)."""
    return cfg.close_q(cfg.rotator_close_depth)


def roll_target(grasp: oracle.ArmTarget, cfg: AssemblyConfig, move: Move) -> oracle.ArmTarget:
    """The turner's EE pose after rolling the wrist for ``move``.

    Reuses the verified E1 roll geometry (`oracle_e1.roll_target`: the EE target
    is the grasp pose rotated about ``cfg.wrist_roll_axis_site``) with the roll
    angle of this move/presentation (`roll_angle_deg`).
    """
    angle = roll_angle_deg(cfg, move)
    rolled_cfg = replace(cfg, roll_deg=angle, roll_sign=1.0)
    return oracle_e1.roll_target(grasp, rolled_cfg)


# -- plan builders -------------------------------------------------------------


def _phase(
    name: str,
    holder: oracle.ArmTarget,
    turner: oracle.ArmTarget,
    duration_s: float,
    cfg: AssemblyConfig,
    check: str | None = None,
    move: Move | None = None,
) -> AssemblyPhase:
    """One assembly phase with the role-keyed side commands."""
    return AssemblyPhase(
        name=name,
        side_cmds={cfg.holder_side: holder, cfg.turner_side: turner},
        duration_s=float(duration_s),
        check=check,
        move=move,
    )


def pick_from_table_plan(pose: oracle_e1.CubeLay, cfg: AssemblyConfig) -> list[AssemblyPhase]:
    """E1 pick-and-present phases: the holder takes the cube off the table.

    A1 the holder descends from home to the measured (jittered) table grasp
       while the turner waits at its home;
    A2 it squeezes (``CHECK_HOLDER_GRIP``);
    A3 grip hold (the squeeze settles before the lift);
    A4 it lifts the cube to the canonical ``cfg.work_height`` presentation pose
       (``CHECK_HOLDER_LIFTED``), which removes the reset jitter from every
       turner target and presents the layer band;

    These are the E1 phases A1-A4 reused verbatim (same names, checks,
    durations and targets for the default roles).
    """
    homes = home_targets(cfg)
    holder_table_open = holder_grasp(pose, cfg)
    holder_air_open = holder_grasp(presentation_pose(cfg), cfg, lifted=True)
    holder_table_closed = oracle_e1.with_gripper(holder_table_open, holder_close_q(cfg))
    holder_air_closed = oracle_e1.with_gripper(holder_air_open, holder_close_q(cfg))
    turner_home = homes[cfg.turner_side]
    return [
        _phase("A1_holder_descend", holder_table_open, turner_home, cfg.dur_reach_s, cfg),
        _phase(
            "A2_holder_squeeze",
            holder_table_closed,
            turner_home,
            cfg.dur_squeeze_s,
            cfg,
            CHECK_HOLDER_GRIP,
        ),
        _phase(
            "A3_holder_grip_hold",
            holder_table_closed,
            turner_home,
            cfg.dur_grip_hold_s,
            cfg,
        ),
        _phase(
            "A4_holder_lift",
            holder_air_closed,
            turner_home,
            cfg.dur_lift_s,
            cfg,
            CHECK_HOLDER_LIFTED,
        ),
    ]


# The wrist-roll joint (`link4_to_link5`) range is [-4.276057, +1.570796] rad =
# [-245, +90] deg and the grasp posture sits at ~0 deg, so one +90 roll ends on
# the positive stop (the verified E1 turn) while negative rolls chain (two
# quarter turns reach -180). The window below keeps a small margin on the
# negative side; `executable_moves` keeps the commanded cumulative roll inside it.
_WRIST_ROLL_MIN_DEG: float = -240.0
_WRIST_ROLL_MAX_DEG: float = 90.0


def executable_moves(cfg: AssemblyConfig, moves: Sequence[Move]) -> tuple[Move, ...]:
    """Rewrite a solver move list so the turner's wrist stays in its joint range.

    Every move is executed as a wrist roll (the layer follows the hand), so the
    *cumulative* roll angle has to stay inside the wrist-roll joint range. The
    two layers commute and a two-move block is its own inverse in the Z4
    subgroup (``X^2 == X'^2``), so a block of two identical moves is re-expressed
    as the two primed moves whenever that keeps the wrist inside its range: a
    two-roll chain then runs on the negative side (``-180`` deg) instead of
    running into the positive stop at ``+90`` deg. A single move cannot be
    re-expressed and is used as given (either direction is reachable from the
    grasp posture).

    Raises:
        ValueError: a move turns a layer that is not presented, or the resulting
            cumulative roll leaves the usable wrist window (a longer chain would
            need a re-grasp of the cube).
    """
    for move in moves:
        layer = move_layer(move)
        if layer != cfg.presented_layer:
            raise ValueError(
                f"move {move_token(move)} turns the {layer!r} layer but this episode "
                f"presents the {cfg.presented_layer!r} layer; a mixed-layer sequence needs "
                f"the cube to be re-presented between moves (later CoP increment)"
            )
    out: list[Move] = []
    index = 0
    while index < len(moves):
        stop = index + 1
        while stop < len(moves) and moves[stop] == moves[index]:
            stop += 1
        block = list(moves[index:stop])
        if len(block) == 2 and roll_angle_deg(cfg, block[0]) > 0.0:
            block = [cube_logic.inverse_move(move) for move in block]
        out.extend(block)
        index = stop
    roll = 0.0
    for move in out:
        roll += roll_angle_deg(cfg, move)
        if not (_WRIST_ROLL_MIN_DEG <= roll <= _WRIST_ROLL_MAX_DEG):
            raise ValueError(
                f"the move sequence rolls the turner's wrist to {roll:+.1f} deg, outside the "
                f"usable [{_WRIST_ROLL_MIN_DEG:+.0f}, {_WRIST_ROLL_MAX_DEG:+.0f}] deg window "
                f"of the wrist-roll joint; a longer chain needs a re-grasp of the cube"
            )
    return tuple(out)


def roll_target_deg(
    grasp: oracle.ArmTarget, cfg: AssemblyConfig, angle_deg: float
) -> oracle.ArmTarget:
    """The turner's EE pose after rolling its wrist to the absolute ``angle_deg``.

    Reuses the verified E1 roll geometry (`oracle_e1.roll_target`: the EE target is
    the grasp pose rotated about ``cfg.wrist_roll_axis_site``); the assembly passes
    the *cumulative* roll angle here because the turner keeps its rolled pose
    between moves.
    """
    rolled_cfg = replace(cfg, roll_deg=float(angle_deg), roll_sign=1.0)
    return oracle_e1.roll_target(grasp, rolled_cfg)


def turn_plan(
    cfg: AssemblyConfig,
    move: Move,
    index: int = 1,
    *,
    wrist_roll_before_deg: float = 0.0,
    approach_from_home: bool = True,
) -> list[AssemblyPhase]:
    """Phases of one layer move, executed while the holder keeps holding the cube.

    The turner's wrist roll is cumulative: after a move the turner keeps the
    rolled pose and ``wrist_roll_before_deg`` says where the next move starts
    (the environment commits the layer and resets the hinge, so every move's
    *relative* hinge turn is still ``direction * 90``).

    T0 (first move only) the turner descends from home to the open layer grasp;
    T1 it squeezes (``CHECK_TURNER_GRIP``; the env then unlocks the layer welds):
       from home onto the open grasp for the first move, onto the layer band at
       the current rolled orientation otherwise (the open jaws close on the faces
       they were just pressing, so no open-pad motion near the cube);
    T2 unlock settle (the layer is held by the hinge only);
    T3 wrist roll on to ``wrist_roll_before_deg + roll_angle_deg(cfg, move)`` (the
       layer runs onto its stop);
    T4 roll hold (``CHECK_MOVE_TURNED``; the env then commits the layer);
    T5 the turner opens and holds still (``CHECK_TURNER_RELEASED``). It
       deliberately does not retreat or unwind: an open-pad unwind or vertical
       retreat sweeps the pads through the cube's corners and drags the cube out
       of the holder's grip (measured on the pod).

    ``index`` only labels the phase names (move 1, 2, ...).
    """
    if move_layer(move) != cfg.presented_layer:
        raise ValueError(
            f"move {move_token(move)} turns the {move_layer(move)!r} layer but this episode "
            f"presents the {cfg.presented_layer!r} layer; a mixed-layer sequence needs the cube "
            f"to be re-presented between moves (later CoP increment)"
        )
    check_roles(cfg)
    holder_hold = oracle_e1.with_gripper(
        holder_grasp(presentation_pose(cfg), cfg, lifted=True), holder_close_q(cfg)
    )
    turner_open = turner_grasp(presentation_pose(cfg), cfg)
    turner_closed = oracle_e1.with_gripper(turner_open, turner_close_q(cfg))
    if approach_from_home:
        squeeze_target = turner_closed
    else:
        squeeze_target = oracle_e1.with_gripper(
            roll_target_deg(turner_closed, cfg, wrist_roll_before_deg), turner_close_q(cfg)
        )
    rolled = oracle_e1.with_gripper(
        roll_target_deg(turner_closed, cfg, wrist_roll_before_deg + roll_angle_deg(cfg, move)),
        turner_close_q(cfg),
    )
    rolled_open = oracle_e1.with_gripper(rolled, cfg.gripper_open_q)
    prefix = f"M{index}"
    phases: list[AssemblyPhase] = []
    if approach_from_home:
        phases.append(
            _phase(
                f"{prefix}_turner_approach",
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
                squeeze_target,
                cfg.dur_turner_squeeze_s,
                cfg,
                CHECK_TURNER_GRIP,
                move=move,
            ),
            _phase(
                f"{prefix}_unlock_settle",
                holder_hold,
                squeeze_target,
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


def turner_final_target(cfg: AssemblyConfig, wrist_roll_deg: float) -> oracle.ArmTarget:
    """The turner's last pose of the episode: open jaws at its final rolled pose."""
    turner_open = turner_grasp(presentation_pose(cfg), cfg)
    turner_closed = oracle_e1.with_gripper(turner_open, turner_close_q(cfg))
    rolled = roll_target_deg(turner_closed, cfg, wrist_roll_deg)
    return oracle_e1.with_gripper(rolled, cfg.gripper_open_q)


def end_settle_plan(cfg: AssemblyConfig, turner_final: oracle.ArmTarget) -> list[AssemblyPhase]:
    """Final settle phase: the holder still holds the solved cube, the turner holds still."""
    holder_hold = oracle_e1.with_gripper(
        holder_grasp(presentation_pose(cfg), cfg, lifted=True), holder_close_q(cfg)
    )
    return [
        _phase("Z_end_settle", holder_hold, turner_final, cfg.dur_assembly_end_s, cfg),
    ]


def concatenate_plans(plans: Iterable[Sequence[oracle.Phase]]) -> list[oracle.Phase]:
    """Flatten a sequence of phase lists into one episode plan (order preserved)."""
    plan: list[oracle.Phase] = []
    for phases in plans:
        plan.extend(phases)
    return plan


def build_assembly_plan(
    pose: oracle_e1.CubeLay, cfg: AssemblyConfig, moves: Sequence[Move]
) -> list[oracle.Phase]:
    """The full assembly episode plan: pick the cube, execute ``moves``, settle.

    The plan is built from the cube pose measured at reset (`pose`, the E1
    convention) and the solver's move list (rewritten by `executable_moves` so
    the wrist roll stays in range). The environment executes it while switching
    and committing the layer welds around each ``CHECK_TURNER_GRIP`` /
    ``CHECK_MOVE_TURNED`` phase.
    """
    executable = executable_moves(cfg, moves)
    plans: list[Sequence[oracle.Phase]] = [pick_from_table_plan(pose, cfg)]
    wrist_roll = 0.0
    for index, move in enumerate(executable, start=1):
        plans.append(
            turn_plan(
                cfg,
                move,
                index,
                wrist_roll_before_deg=wrist_roll,
                approach_from_home=index == 1,
            )
        )
        wrist_roll += roll_angle_deg(cfg, move)
    plans.append(end_settle_plan(cfg, turner_final_target(cfg, wrist_roll)))
    return concatenate_plans(plans)


def plan_moves(plan: Sequence[oracle.Phase]) -> tuple[Move, ...]:
    """The moves a plan commands, in order (one per turn plan, not per phase).

    Every phase of a `turn_plan` carries the same ``move`` label (the environment
    needs it at the roll-hold and roll phases), so the moves are de-duplicated by
    reading only the first phase of each ``M<i>_*`` block.
    """
    moves: list[Move] = []
    for phase in plan:
        if isinstance(phase, AssemblyPhase) and phase.move is not None:
            if not phase.name.endswith("_turner_squeeze"):
                continue
            moves.append(phase.move)
    return tuple(moves)


def plan_duration_s(plan: Sequence[oracle.Phase]) -> float:
    """Total planned duration of an episode (s)."""
    return sum(float(phase.duration_s) for phase in plan)


def random_scramble(cfg: AssemblyConfig, rng: np.random.Generator) -> tuple[Move, ...]:
    """Random scramble of the presented layer's Z4 subgroup (pure, seeded).

    The turner can only turn the presented layer, so the scramble is a sequence
    of ``k`` identical-direction quarter turns of that layer with ``k`` drawn
    from ``1..cfg.scramble_length`` (and a random direction). The resulting state
    is ``U^k``/``D^k``; its optimal solve is one move for odd ``k`` and two moves
    for ``k == 2``, so the solve chains several turns when ``k == 2``.
    """
    if cfg.scramble_length <= 0:
        return ()
    count = int(rng.integers(1, int(cfg.scramble_length) + 1))
    direction = 1 if float(rng.uniform()) < 0.5 else -1
    move = move_for(cfg.presented_layer, direction)
    return tuple(move for _ in range(count))


def scramble_moves(cfg: AssemblyConfig, moves: Sequence[Move]) -> cube_logic.State:
    """State after applying a scramble sequence to the solved cube."""
    if any(move_layer(move) != cfg.presented_layer for move in moves):
        raise ValueError(f"scramble moves must turn the presented {cfg.presented_layer!r} layer")
    return cube_logic.apply_moves(cube_logic.SOLVED, moves)


# -- success predicate ---------------------------------------------------------


def final_success(
    *,
    solved: bool,
    state_matches_plan: bool,
    state_error: str | None,
    weld_dev_mm: float,
    holder_pads_touching_cube: int,
    turner_pads_touching_cube: int,
    move_errors_deg: Sequence[float],
    cube_center: np.ndarray,
    cube_rotation_deg: float,
    cubelet_speed: float,
    cubelet_wspeed: float,
    finite: bool,
    torques_saturated: bool,
    forbidden_contacts: bool,
    cfg: AssemblyConfig,
) -> tuple[bool, list[str]]:
    """Assembly success predicate and the list of violated criteria.

    Success = the cube is combinatorially **solved** as read from the actual
    simulated cubie poses (``cube_logic.is_solved``), the committed state tracks
    the solver's move list exactly, no move missed its 90 deg stop, the cube is
    still rigid (cubie weld deviation), the holder still holds it at the working
    height while the turner is off it, the whole cube did not rotate away from
    the presentation, and the generic episode invariants (finite state, torques,
    contacts, rest) hold.
    """
    violations: list[str] = []
    if not solved:
        violations.append("not_solved")
    if not state_matches_plan:
        detail = f" ({state_error})" if state_error else ""
        violations.append(f"state_mismatch{detail}")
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
