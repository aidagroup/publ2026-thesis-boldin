"""Pure E0 v2 oracle: simultaneous dual grip + in-air handoff, no wrist rotation.

The oracle is a code-as-policy: from the cube pose at reset it produces the
ordered phases A1-D2 as EE/gripper targets. E0 v2 requires BOTH arms to hold
the cube at the same time and one to hand it to the other without rotating
either hand: every phase keeps each arm's EE orientation equal to its side
grasp orientation, so the arms only translate vertically. The holder descends
from home onto the cube, squeezes, the receiver descends and squeezes too, both
hold, the holder opens and retreats, and the receiver lifts the cube to the
final height (see `build_e0_plan`).

Targets refresh at phase boundaries (each phase lasts >= 0.2 s, i.e. the target
rate stays around the fixed 5 Hz decision level); the env interpolates between
them at its control rate and counts the control ticks on which both pad pairs
press the cube.

Transition predicates that need the simulator (pads touching the cube, the
simultaneous hold duration, the cube actually lifted) are emitted as check
labels; the env evaluates them at phase ends. Episode success is the E0 v2
conjunction implemented in `final_success` below and evaluated by the env from
its measurements.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from callosum.experiments.bicube import logic
from callosum.experiments.bicube.scene_config import SIDES, Scene2Config
from callosum.experiments.bicube.scene_xml import grasp_quat_world

# E0 roles: the left arm grips first and hands the cube to the right arm.
HOLDER = "left"
RECEIVER = "right"

# Phase-end check labels interpreted by the env (they need sim measurements).
CHECK_HOLDER_GRIP = "holder_grip"  # both holder pads press the cube
CHECK_RECEIVER_GRIP = "receiver_grip"  # both receiver pads press the cube
CHECK_JOINT_HOLD = "both_grip"  # both pad pairs held the cube simultaneously
CHECK_HOLDER_RELEASED = "holder_released"  # holder let go; receiver keeps the cube
CHECK_LIFTED = "lifted"  # the receiver carried the cube up by lift_height


@dataclass(frozen=True)
class ArmTarget:
    """One arm's commanded EE pose and gripper opening at a phase boundary."""

    pos: tuple[float, float, float]
    quat: tuple[float, float, float, float]
    gripper_q: float


@dataclass(frozen=True)
class Phase:
    """One oracle phase: per-arm targets, duration and an end-of-phase check."""

    name: str
    side_cmds: dict[str, ArmTarget]
    duration_s: float
    check: str | None = None


@dataclass(frozen=True)
class CubePose:
    """Cube pose at reset (jittered by the env)."""

    center: tuple[float, float, float]
    yaw_rad: float


def _base_dir(cube: CubePose, side: str, cfg: Scene2Config) -> np.ndarray:
    """World unit vector from the cube centre towards the arm's base.

    The approach direction yaws with the cube, so the grasp targets follow the
    reset jitter of the cube.
    """
    return logic.quat_rotate(
        logic.quat_multiply(
            logic.quat_about_axis("z", cube.yaw_rad),
            logic.quat_about_axis("z", cfg.azimuth_rad(side)),
        ),
        np.array([1.0, 0.0, 0.0]),
    )


def grasp_target(cube: CubePose, side: str, cfg: Scene2Config, z_offset: float = 0.0) -> ArmTarget:
    """EE target for the simultaneous side grasp of one arm.

    The TCP sits ``cfg.grasp_offset_y`` from the cube centre along the arm's
    approach direction, on the cube-centre height plus ``cfg.grasp_z_offset``
    and ``z_offset``. The side grasp (the hand pitched by
    ``cfg.grasp_tilt_rad`` about the jaw axis, 45 deg at the gate config) puts
    the jaws around the same pair of opposite (pm x) faces from both sides: the
    pitch leaves the pad faces parallel to the cube faces and only moves the
    arm pose off the elbow-fold reach boundary. The two arms' contact bands are
    separated by ``2*grasp_offset_y``. The jaws are open in the returned target.
    """
    center = np.asarray(cube.center, dtype=float)
    pos = center + _base_dir(cube, side, cfg) * cfg.grasp_offset_y
    pos = pos + np.array([0.0, 0.0, cfg.grasp_z_offset + z_offset])
    quat = grasp_quat_world(side, cube.yaw_rad, cfg.grasp_tilt_rad, cfg.azimuth_rad(side))
    return ArmTarget(
        tuple(float(v) for v in pos), tuple(float(v) for v in quat), cfg.gripper_open_q
    )


def home_target(side: str, cube: CubePose, cfg: Scene2Config) -> ArmTarget:
    """Open-jaws parked pose of one arm: the grasp pose raised by home_lift_z.

    xy and orientation are exactly those of :func:`grasp_target`: the home is
    straight above the grasp, so the arm only descends to the cube and retreats
    back up - it never rotates its wrist in E0 v2.
    """
    grasp = grasp_target(cube, side, cfg)
    pos = (grasp.pos[0], grasp.pos[1], grasp.pos[2] + cfg.home_lift_z)
    return ArmTarget(pos, grasp.quat, cfg.gripper_open_q)


def descend_series(home: ArmTarget, grasp: ArmTarget, cfg: Scene2Config) -> list[ArmTarget]:
    """``cfg.descend_segments`` targets from the home pose down to the grasp pose.

    The steps are uniform in z (the descent is purely vertical), the last target
    is exactly the grasp pose, and the jaws stay open on every step.
    """
    n_seg = cfg.descend_segments
    step = (float(grasp.pos[2]) - float(home.pos[2])) / n_seg
    return [
        ArmTarget(
            (grasp.pos[0], grasp.pos[1], float(home.pos[2]) + step * (i + 1)),
            grasp.quat,
            home.gripper_q,
        )
        for i in range(n_seg)
    ]


def lift_series(grasp: ArmTarget, cfg: Scene2Config) -> list[ArmTarget]:
    """``cfg.lift_segments`` targets raising the grasp pose by ``cfg.lift_height``.

    xy, orientation and the jaw opening are copied from ``grasp`` (pass the
    closed receiver target so the cube is lifted inside the grip); the last
    target is at the full lift height.
    """
    n_seg = cfg.lift_segments
    step = cfg.lift_height / n_seg
    return [
        ArmTarget(
            (grasp.pos[0], grasp.pos[1], grasp.pos[2] + step * (i + 1)),
            grasp.quat,
            grasp.gripper_q,
        )
        for i in range(n_seg)
    ]


def _retreat_series(grasp: ArmTarget, home: ArmTarget, cfg: Scene2Config) -> list[ArmTarget]:
    """``cfg.descend_segments`` targets from the released grasp pose back up to home.

    The inverse of :func:`descend_series` (uniform z steps, same xy and
    orientation, open jaws); the last target is the home pose.
    """
    n_seg = cfg.descend_segments
    step = (float(home.pos[2]) - float(grasp.pos[2])) / n_seg
    return [
        ArmTarget(
            (grasp.pos[0], grasp.pos[1], float(grasp.pos[2]) + step * (i + 1)),
            grasp.quat,
            grasp.gripper_q,
        )
        for i in range(n_seg)
    ]


def build_e0_plan(cube: CubePose, cfg: Scene2Config) -> list[Phase]:
    """Build the ordered E0 v2 phases A1-D2 from the cube pose at reset.

    Timeline (holder = left arm, receiver = right arm):

    A1 holder descends home -> grasp in ``cfg.descend_segments`` vertical steps
       (the receiver is parked at its home the whole time);
    A2 holder squeezes (``CHECK_HOLDER_GRIP``);
    B1 receiver descends home -> grasp (the holder keeps its grip);
    B2 receiver squeezes (``CHECK_RECEIVER_GRIP``);
    B3 both hold the cube (``CHECK_JOINT_HOLD``);
    C1 holder opens its jaws (``CHECK_HOLDER_RELEASED``);
    C2 holder retreats back up to home in ``cfg.descend_segments`` steps;
    D1 receiver lifts the cube by ``cfg.lift_height`` in ``cfg.lift_segments``
       steps (``CHECK_LIFTED`` on the last one);
    D2 settle with the cube lifted (the receiver keeps it, the holder is home).

    Every target of both arms carries the same grasp orientation
    (``grasp_quat_world`` of its side and the cube yaw) - the plan contains no
    wrist-rotation phase at all.
    """
    homes = {side: home_target(side, cube, cfg) for side in SIDES}
    holder_grasp = grasp_target(cube, HOLDER, cfg)
    receiver_grasp = grasp_target(cube, RECEIVER, cfg)
    holder_close = ArmTarget(holder_grasp.pos, holder_grasp.quat, cfg.gripper_close_q)
    receiver_close = ArmTarget(receiver_grasp.pos, receiver_grasp.quat, cfg.gripper_close_q)
    holder_descend = descend_series(homes[HOLDER], holder_grasp, cfg)
    receiver_descend = descend_series(homes[RECEIVER], receiver_grasp, cfg)
    holder_retreat = _retreat_series(holder_grasp, homes[HOLDER], cfg)
    receiver_lift = lift_series(receiver_close, cfg)
    n_lift = cfg.lift_segments

    def phase(
        name: str, left: ArmTarget, right: ArmTarget, dur: float, check: str | None = None
    ) -> Phase:
        return Phase(name, {HOLDER: left, RECEIVER: right}, dur, check)

    phases: list[Phase] = []
    for i, tgt in enumerate(holder_descend, start=1):
        phases.append(phase(f"A1_holder_descend_{i}", tgt, homes[RECEIVER], cfg.dur_descend_seg))
    phases.append(
        phase(
            "A2_holder_squeeze",
            holder_close,
            homes[RECEIVER],
            cfg.dur_squeeze,
            CHECK_HOLDER_GRIP,
        )
    )
    for i, tgt in enumerate(receiver_descend, start=1):
        phases.append(phase(f"B1_receiver_descend_{i}", holder_close, tgt, cfg.dur_descend_seg))
    phases.append(
        phase(
            "B2_receiver_squeeze",
            holder_close,
            receiver_close,
            cfg.dur_squeeze,
            CHECK_RECEIVER_GRIP,
        )
    )
    phases.append(
        phase(
            "B3_joint_hold",
            holder_close,
            receiver_close,
            cfg.dur_joint_hold,
            CHECK_JOINT_HOLD,
        )
    )
    phases.append(
        phase(
            "C1_holder_release",
            holder_grasp,
            receiver_close,
            cfg.dur_release,
            CHECK_HOLDER_RELEASED,
        )
    )
    for i, tgt in enumerate(holder_retreat, start=1):
        phases.append(phase(f"C2_holder_retreat_{i}", tgt, receiver_close, cfg.dur_retreat_seg))
    for i, tgt in enumerate(receiver_lift, start=1):
        check = CHECK_LIFTED if i == n_lift else None
        phases.append(phase(f"D1_receiver_lift_{i}", homes[HOLDER], tgt, cfg.dur_lift_seg, check))
    phases.append(phase("D2_settle", homes[HOLDER], receiver_lift[-1], cfg.dur_settle))
    return phases


def plan_duration_s(plan: list[Phase]) -> float:
    """Total planned duration of an episode."""
    return sum(p.duration_s for p in plan)


def final_success(
    *,
    pads_touching_cube: int,  # receiver pads pressing the cube (0..2)
    holder_pads_touching_cube: int,  # holder pads still on the cube (must be 0)
    joint_hold_ticks: int,  # control ticks with both pad pairs on the cube
    cube_center: np.ndarray,
    grasp_center_z: float,
    cubelet_speed: float,
    cubelet_wspeed: float,
    finite: bool,
    torques_saturated: bool,
    forbidden_contacts: bool,
    weld_drift_mm: float,
    cfg: Scene2Config,
    nom_center: tuple[float, float] = (0.0, 0.0),
) -> tuple[bool, list[str]]:
    """E0 v2 success predicate and the list of violated criteria.

    Success = the receiver holds the lifted cube (both pads pressing), the two
    arms held the cube simultaneously for at least ``cfg.joint_hold_min_ticks``
    control ticks, the holder is off the cube, the cube rests at the grasp xy
    and the (lifted) grasp height, the state is finite, the torques are inside
    their limits, there are no forbidden contacts and the welds still keep the
    cubelets assembled.
    """
    violations: list[str] = []
    if pads_touching_cube < 2:
        violations.append(f"receiver_grip_contacts={pads_touching_cube}")
    if joint_hold_ticks < cfg.joint_hold_min_ticks:
        violations.append(f"joint_hold_ticks={joint_hold_ticks}")
    if holder_pads_touching_cube > 0:
        violations.append(f"holder_still_touching={holder_pads_touching_cube}")
    if (
        abs(cube_center[0] - nom_center[0]) > cfg.success_xy_tol
        or abs(cube_center[1] - nom_center[1]) > cfg.success_xy_tol
    ):
        violations.append(f"xy_off={cube_center[:2].tolist()}")
    if abs(float(cube_center[2]) - grasp_center_z) > cfg.success_z_tol:
        violations.append(f"z_off={float(cube_center[2]) - grasp_center_z:+.4f}")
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
