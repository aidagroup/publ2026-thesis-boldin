"""Pure E0 v3 oracle: a real hand-to-hand transfer without wrist rotation.

The oracle is a code-as-policy: from the cube pose at reset it produces the
ordered phases A1-D3 as EE/gripper targets. The holder takes the cube off the
stand, lifts it and presents it; the receiver takes it in the air; both hold it
simultaneously for a moment; the holder releases and retreats; the receiver
lowers the cube back onto the stand and lets go (see `build_e0_plan`). Every
phase keeps each arm's EE orientation equal to its side grasp orientation, so
the arms only translate vertically and neither wrist ever rotates.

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
CHECK_HOLDER_GRIP = "holder_grip"  # both holder pads press the cube on the stand
CHECK_HOLDER_LIFTED = "holder_lifted"  # holder alone lifted the cube off the stand
CHECK_RECEIVER_GRIP = "receiver_grip"  # both receiver pads press the airborne cube
CHECK_JOINT_HOLD = "both_grip"  # both pad pairs held the cube simultaneously
CHECK_HOLDER_RELEASED = "holder_released"  # holder let go; receiver keeps the lifted cube
CHECK_PLACED = "placed_on_stand"  # receiver set the cube back on the stand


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


def _retreat_series(
    grasp: ArmTarget, home: ArmTarget, cfg: Scene2Config, n_seg: int | None = None
) -> list[ArmTarget]:
    """Targets from one pose to another in uniform vertical steps.

    Used for the holder retreat (``cfg.descend_segments`` steps up to home) and
    for the receiver lowering (``cfg.lift_segments`` steps down to the stand),
    so the step count is explicit: the phase-end ``placed_on_stand`` check is
    attached to the last step and must follow the lowering's own segment count.
    xy, orientation and the jaw opening are copied from ``grasp``; the last
    target is the home pose.
    """
    n_seg = cfg.descend_segments if n_seg is None else n_seg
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
    """Build the ordered E0 v3 phases A1-D3 from the cube pose at reset.

    E0 v3 is a real hand-to-hand transfer (the E0 v2 demo only gripped the cube
    simultaneously; the cube never moved between the hands):

    A1 holder descends home -> grasp in ``cfg.descend_segments`` vertical steps
       (the receiver is parked at its home the whole time);
    A2 holder squeezes (``CHECK_HOLDER_GRIP``);
    A3 holder lifts the cube by ``cfg.lift_height`` in ``cfg.lift_segments``
       steps (``CHECK_HOLDER_LIFTED`` on the last one);
    B1 receiver descends home -> grasp of the *airborne* cube;
    B2 receiver squeezes (``CHECK_RECEIVER_GRIP``);
    B3 both hold the cube (``CHECK_JOINT_HOLD``);
    C1 holder opens its jaws (``CHECK_HOLDER_RELEASED``);
    C2 holder retreats back up to home in ``cfg.descend_segments`` steps;
    D1 receiver lowers the cube back onto the stand (``CHECK_PLACED``);
    D2 receiver opens its jaws - the cube is left resting on the stand;
    D3 settle (the holder is home, the receiver parks at the release pose).

    Every target of both arms carries the same grasp orientation
    (``grasp_quat_world`` of its side and the cube yaw) - the plan contains no
    wrist-rotation phase at all.
    """
    homes = {side: home_target(side, cube, cfg) for side in SIDES}
    holder_grasp = grasp_target(cube, HOLDER, cfg)
    holder_close = ArmTarget(holder_grasp.pos, holder_grasp.quat, cfg.gripper_close_q)
    # the cube pose after the holder's lift: same xy, raised by lift_height
    lifted = CubePose(
        (cube.center[0], cube.center[1], cube.center[2] + cfg.lift_height), cube.yaw_rad
    )
    receiver_grasp = grasp_target(lifted, RECEIVER, cfg)
    receiver_close = ArmTarget(receiver_grasp.pos, receiver_grasp.quat, cfg.gripper_close_q)
    receiver_back = grasp_target(cube, RECEIVER, cfg)  # same xy, stand-level height
    receiver_release = ArmTarget(receiver_back.pos, receiver_back.quat, cfg.gripper_open_q)
    holder_descend = descend_series(homes[HOLDER], holder_grasp, cfg)
    holder_lift = lift_series(holder_close, cfg)
    holder_lifted_open = ArmTarget(holder_lift[-1].pos, holder_lift[-1].quat, cfg.gripper_open_q)
    holder_retreat = _retreat_series(holder_lifted_open, homes[HOLDER], cfg)
    receiver_descend = descend_series(homes[RECEIVER], receiver_grasp, cfg)
    receiver_lower = _retreat_series(receiver_close, receiver_back, cfg, cfg.lift_segments)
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
    for i, tgt in enumerate(holder_lift, start=1):
        check = CHECK_HOLDER_LIFTED if i == n_lift else None
        phases.append(phase(f"A3_holder_lift_{i}", tgt, homes[RECEIVER], cfg.dur_lift_seg, check))
    for i, tgt in enumerate(receiver_descend, start=1):
        phases.append(phase(f"B1_receiver_descend_{i}", holder_lift[-1], tgt, cfg.dur_descend_seg))
    phases.append(
        phase(
            "B2_receiver_squeeze",
            holder_lift[-1],
            receiver_close,
            cfg.dur_squeeze,
            CHECK_RECEIVER_GRIP,
        )
    )
    phases.append(
        phase(
            "B3_joint_hold",
            holder_lift[-1],
            receiver_close,
            cfg.dur_joint_hold,
            CHECK_JOINT_HOLD,
        )
    )
    phases.append(
        phase(
            "C1_holder_release",
            holder_lifted_open,
            receiver_close,
            cfg.dur_release,
            CHECK_HOLDER_RELEASED,
        )
    )
    for i, tgt in enumerate(holder_retreat, start=1):
        phases.append(phase(f"C2_holder_retreat_{i}", tgt, receiver_close, cfg.dur_retreat_seg))
    for i, tgt in enumerate(receiver_lower, start=1):
        check = CHECK_PLACED if i == n_lift else None
        phases.append(phase(f"D1_receiver_lower_{i}", homes[HOLDER], tgt, cfg.dur_lift_seg, check))
    phases.append(phase("D2_receiver_release", homes[HOLDER], receiver_release, cfg.dur_release))
    phases.append(phase("D3_settle", homes[HOLDER], receiver_release, cfg.dur_settle))
    return phases


def plan_duration_s(plan: list[Phase]) -> float:
    """Total planned duration of an episode."""
    return sum(p.duration_s for p in plan)


def final_success(
    *,
    holder_pads_touching_cube: int,  # holder pads still on the cube (must be 0)
    receiver_pads_touching_cube: int,  # receiver pads still on the cube (must be 0: released)
    joint_hold_ticks: int,  # control ticks with both pad pairs on the cube
    cube_center: np.ndarray,
    nominal_center_z: float,
    cubelet_speed: float,
    cubelet_wspeed: float,
    finite: bool,
    torques_saturated: bool,
    forbidden_contacts: bool,
    weld_drift_mm: float,
    cfg: Scene2Config,
    nom_center: tuple[float, float] = (0.0, 0.0),
) -> tuple[bool, list[str]]:
    """E0 v3 success predicate and the list of violated criteria.

    Success = the cube was transferred from the holder to the receiver and was
    set back on the stand without falling: both arms held the cube
    simultaneously for at least ``cfg.joint_hold_min_ticks`` control ticks, both
    hands let go at the end, the cube rests on the stand (xy within tolerance,
    height at the nominal stand height), the state is finite, the torques are
    inside their limits, there are no forbidden contacts and the welds still
    keep the cubelets assembled.
    """
    violations: list[str] = []
    if joint_hold_ticks < cfg.joint_hold_min_ticks:
        violations.append(f"joint_hold_ticks={joint_hold_ticks}")
    if holder_pads_touching_cube > 0:
        violations.append(f"holder_still_touching={holder_pads_touching_cube}")
    if receiver_pads_touching_cube > 0:
        violations.append(f"receiver_still_touching={receiver_pads_touching_cube}")
    if (
        abs(cube_center[0] - nom_center[0]) > cfg.success_xy_tol
        or abs(cube_center[1] - nom_center[1]) > cfg.success_xy_tol
    ):
        violations.append(f"xy_off={cube_center[:2].tolist()}")
    if abs(float(cube_center[2]) - nominal_center_z) > cfg.success_z_tol:
        violations.append(f"z_off={float(cube_center[2]) - nominal_center_z:+.4f}")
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
