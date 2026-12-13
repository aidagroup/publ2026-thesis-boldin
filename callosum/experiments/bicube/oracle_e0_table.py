"""Pure E0-table oracle: pick the cube off the table, lift it, hand it over in the air.

E0-table is the E0 transfer primitive on the unified table scene
(`E0TableConfig`): the cube lies on the tabletop, the holder (left arm) grips it
where it lies, lifts it to the E1 working height (the old E0 stand height), the
receiver (right arm) grips it in the air, both hands hold it simultaneously, the
holder releases and retreats, and the episode ends with the receiver holding the
cube at the working height. Unlike the committed E0 v3 episode there is **no
lowering phase**: the cube is not put back down, the receiver simply keeps it.

The holder's table grasp is the E1/E0 side grasp applied to the cube at its
jittered reset pose; the lift moves it to the canonical `presentation_pose`
(`work_height`, canonical xy and yaw), which removes the reset jitter from every
receiver target - exactly the E1 trick, verified on 256/256 E1 gate episodes.
From the lift on, the dual grip is geometrically the E0 v3 one (same grasp
heights, same hand orientation, same pad bands), so the E0-verified contact
physics carries over; the only scene difference is the arms standing 20 mm
further out.

Everything here is pure logic (no simulator import): the phase checks are labels
that `env_e0_table` evaluates against measurements, and `final_success` is the
episode gate.

Verified on the pod 2026-12-13 (`run_e0_table_gate.py`): 256/256 episodes
(rate 1.0000), every episode ended in the receiver's two-pad grip at 168.3-168.9
mm, both hands held the cube together for 93-94 control ticks and the holder
finished off the cube. The E0-table scene is bit-for-bit the E1 scene, so the E0
v3 dual-grip contact physics applies unchanged (only the arms stand 20 mm
further out and the cube is lifted from the tabletop instead of a riser).
"""

from __future__ import annotations

import numpy as np

from callosum.experiments.bicube import oracle
from callosum.experiments.bicube.e0_table_config import E0TableConfig

# E0 roles: the left arm holds the cube first and hands it to the right arm.
HOLDER = oracle.HOLDER
RECEIVER = oracle.RECEIVER

# Phase-end check labels interpreted by `env_e0_table` (they need sim
# measurements). E0-table is the E0 phase machine on the unified scene, so it
# reuses the E0 check labels verbatim; only `placed_on_stand` is absent because
# the episode ends with the receiver holding the cube.
CHECK_HOLDER_GRIP = oracle.CHECK_HOLDER_GRIP  # both holder pads press the cube on the table
CHECK_HOLDER_LIFTED = oracle.CHECK_HOLDER_LIFTED  # the holder alone lifted the cube
CHECK_RECEIVER_GRIP = oracle.CHECK_RECEIVER_GRIP  # both receiver pads press the airborne cube
CHECK_JOINT_HOLD = oracle.CHECK_JOINT_HOLD  # both pad pairs held the cube simultaneously
CHECK_HOLDER_RELEASED = oracle.CHECK_HOLDER_RELEASED  # holder let go; receiver keeps the cube


def nominal_table_pose(cfg: E0TableConfig) -> oracle.CubePose:
    """Canonical reset pose: the cube upright in the middle of the tabletop."""
    return oracle.CubePose((0.0, 0.0, cfg.table_cube_center_z), 0.0)


def presentation_pose(cfg: E0TableConfig) -> oracle.CubePose:
    """Canonical pose the holder lifts the cube to (jitter-free receiver targets)."""
    x, y = cfg.presentation_xy
    return oracle.CubePose((float(x), float(y), float(cfg.work_height)), 0.0)


def holder_grasp(
    pose: oracle.CubePose, cfg: E0TableConfig, *, lifted: bool = False
) -> oracle.ArmTarget:
    """Holder's E0 side grasp of the whole cube.

    ``lifted=False`` is the grasp of the cube lying on the table (at ``pose``,
    i.e. following the reset jitter); ``lifted=True`` the same grasp at the
    canonical presentation pose (``cfg.work_height``, canonical xy/yaw), which is
    the lift target. The side grasp grips the same pair of opposite (pm x) cube
    faces whether the cube lies on the table or is held in the air: the hand
    orientation is fixed by the layout, not by the cube height.
    """
    return oracle.grasp_target(presentation_pose(cfg) if lifted else pose, HOLDER, cfg)


def receiver_grasp(cfg: E0TableConfig) -> oracle.ArmTarget:
    """Receiver's E0 side grasp of the airborne cube (canonical, jitter-free).

    The mirror-image E0 grasp on the presented cube: TCP ``cfg.grasp_offset_y``
    from the cube centre along the receiver's approach direction, same hand
    orientation as the E0 receiver grasp (the dual grip is the E0 v3 one, only
    lifted from the table by the holder instead of standing on a riser).
    """
    return oracle.grasp_target(presentation_pose(cfg), RECEIVER, cfg)


def home_targets(cfg: E0TableConfig) -> dict[str, oracle.ArmTarget]:
    """Both arms parked above their first grasp pose (same orientation, open jaws).

    The holder waits ``cfg.holder_home_lift_z`` above its *nominal* table grasp
    (the plan moves it to the jittered table grasp on its own); the receiver
    waits ``cfg.receiver_home_lift_z`` above the canonical airborne grasp it will
    take after the lift. xy and orientation equal the grasp targets, so the
    approaches are purely vertical and no wrist rotates on the way. The homes are
    jitter-free: a parked arm sees the same target every episode.
    """
    holder = holder_grasp(nominal_table_pose(cfg), cfg)
    receiver = receiver_grasp(cfg)
    return {
        HOLDER: oracle.ArmTarget(
            (holder.pos[0], holder.pos[1], holder.pos[2] + cfg.holder_home_lift_z),
            holder.quat,
            holder.gripper_q,
        ),
        RECEIVER: oracle.ArmTarget(
            (receiver.pos[0], receiver.pos[1], receiver.pos[2] + cfg.receiver_home_lift_z),
            receiver.quat,
            receiver.gripper_q,
        ),
    }


def with_gripper(target: oracle.ArmTarget, gripper_q: float) -> oracle.ArmTarget:
    """Same EE pose, different commanded jaw opening."""
    return oracle.ArmTarget(target.pos, target.quat, float(gripper_q))


def holder_close_q(cfg: E0TableConfig) -> float:
    """Commanded `right_clamp` target of the holder's table grip."""
    return cfg.close_q(cfg.holder_close_depth)


def receiver_close_q(cfg: E0TableConfig) -> float:
    """Commanded `right_clamp` target of the receiver's airborne grip."""
    return cfg.close_q(cfg.receiver_close_depth)


def build_e0_table_plan(pose: oracle.CubePose, cfg: E0TableConfig) -> list[oracle.Phase]:
    """Build the ordered E0-table phases A1-D from the cube pose measured at reset.

    A1 holder descends home -> table grasp at the measured (jittered) cube pose
       (the receiver waits at its canonical home);
    A2 holder squeezes (``CHECK_HOLDER_GRIP``);
    A3 holder lifts the cube to the canonical ``cfg.work_height`` presentation
       pose (``CHECK_HOLDER_LIFTED``), which also removes the reset jitter from
       every receiver target below;
    B1 receiver descends home -> grasp of the airborne cube;
    B2 receiver squeezes (``CHECK_RECEIVER_GRIP``);
    B3 both hold the cube (``CHECK_JOINT_HOLD``);
    C1 holder opens its jaws at the lifted pose (``CHECK_HOLDER_RELEASED``);
    C2 holder retreats back up to home;
    D  final settle with the receiver still holding the cube at the working
       height (no lowering phase).
    """
    homes = home_targets(cfg)
    holder_table_open = holder_grasp(pose, cfg)  # where the cube actually lies
    holder_air_open = holder_grasp(presentation_pose(cfg), cfg, lifted=True)
    holder_table_closed = with_gripper(holder_table_open, holder_close_q(cfg))
    holder_air_closed = with_gripper(holder_air_open, holder_close_q(cfg))
    holder_released = with_gripper(holder_air_closed, cfg.gripper_open_q)
    receiver_open = receiver_grasp(cfg)
    receiver_closed = with_gripper(receiver_open, receiver_close_q(cfg))

    def phase(
        name: str,
        holder: oracle.ArmTarget,
        receiver: oracle.ArmTarget,
        duration_s: float,
        check: str | None = None,
    ) -> oracle.Phase:
        return oracle.Phase(name, {HOLDER: holder, RECEIVER: receiver}, float(duration_s), check)

    return [
        phase("A1_holder_descend", holder_table_open, homes[RECEIVER], cfg.dur_reach_s),
        phase(
            "A2_holder_squeeze",
            holder_table_closed,
            homes[RECEIVER],
            cfg.dur_squeeze_s,
            CHECK_HOLDER_GRIP,
        ),
        phase(
            "A3_holder_lift",
            holder_air_closed,
            homes[RECEIVER],
            cfg.dur_lift_s,
            CHECK_HOLDER_LIFTED,
        ),
        phase("B1_receiver_descend", holder_air_closed, receiver_open, cfg.dur_approach_s),
        phase(
            "B2_receiver_squeeze",
            holder_air_closed,
            receiver_closed,
            cfg.dur_squeeze_s,
            CHECK_RECEIVER_GRIP,
        ),
        phase(
            "B3_joint_hold",
            holder_air_closed,
            receiver_closed,
            cfg.dur_joint_hold_s,
            CHECK_JOINT_HOLD,
        ),
        phase(
            "C1_holder_release",
            holder_released,
            receiver_closed,
            cfg.dur_release_s,
            CHECK_HOLDER_RELEASED,
        ),
        phase("C2_holder_retreat", homes[HOLDER], receiver_closed, cfg.dur_retreat_s),
        phase("D_end_settle", homes[HOLDER], receiver_closed, cfg.dur_end_s),
    ]


def plan_duration_s(plan: list[oracle.Phase]) -> float:
    """Total planned duration of an episode."""
    return sum(p.duration_s for p in plan)


def final_success(
    *,
    holder_pads_touching_cube: int,  # holder pads still on the cube (must be 0)
    receiver_pads_touching_cube: int,  # receiver pads on the cube (must be >= 2)
    joint_hold_ticks: int,  # control ticks with both pad pairs on the cube
    cube_center: np.ndarray,
    min_cube_z: float,  # lowest cube-centre height seen during the episode
    max_cube_rotation_deg: float,  # worst cube rotation drift vs the reset pose
    cubelet_speed: float,
    cubelet_wspeed: float,
    weld_drift_mm: float,
    finite: bool,
    torques_saturated: bool,
    forbidden_contacts: bool,
    cfg: E0TableConfig,
) -> tuple[bool, list[str]]:
    """E0-table success predicate and the list of violated criteria.

    Success = the cube was handed over and stays in the receiver's hand at the
    working height: both arms held it simultaneously for at least
    ``cfg.joint_hold_min_ticks`` control ticks, the receiver still has both pads
    on it, the holder let go and stayed off, the cube sits at ``cfg.work_height``
    (xy within tolerance of the presentation centre), it never sank below the
    tabletop margin, its rotation drift stayed under ``cfg.cube_rotation_tol_deg``,
    the state is finite, the torques are inside their limits, there are no
    forbidden contacts and the welds still keep the cubelets assembled.
    """
    violations: list[str] = []
    if joint_hold_ticks < cfg.joint_hold_min_ticks:
        violations.append(f"joint_hold_ticks={joint_hold_ticks}")
    if holder_pads_touching_cube > 0:
        violations.append(f"holder_still_touching={holder_pads_touching_cube}")
    if receiver_pads_touching_cube < 2:
        violations.append(f"receiver_pads={receiver_pads_touching_cube}")
    nom_x, nom_y = cfg.presentation_xy
    if (
        abs(float(cube_center[0]) - nom_x) > cfg.success_xy_tol
        or abs(float(cube_center[1]) - nom_y) > cfg.success_xy_tol
    ):
        violations.append(f"xy_off={[float(v) for v in cube_center[:2]]}")
    if abs(float(cube_center[2]) - cfg.work_height) > cfg.success_z_tol:
        violations.append(f"z_off={float(cube_center[2]) - cfg.work_height:+.4f}")
    if float(min_cube_z) < cfg.table_cube_center_z - cfg.drop_z_margin:
        violations.append(f"cube_dropped(min_z={float(min_cube_z):.4f})")
    if float(max_cube_rotation_deg) > cfg.cube_rotation_tol_deg:
        violations.append(f"cube_rotation={float(max_cube_rotation_deg):.2f}deg")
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
    if weld_drift_mm > cfg.drift_tol_mm:
        violations.append(f"weld_drift_mm={weld_drift_mm:.3f}")
    return (not violations), violations
