"""Pure E0 oracle: the phase plan for static hold + handoff (no mujoco).

The oracle is a code-as-policy: from the cube pose at reset it produces the
ordered phases A-E (holder grasp -> lift 5 cm -> receiver grasp -> holder
release -> settle) as EE/gripper targets. Targets refresh at phase boundaries
(each phase lasts >= 0.2 s, i.e. the target rate stays around the fixed 5 Hz
decision level); the env interpolates between them at its control rate.

Transition predicates that need the simulator (pads touching the cube, the
cube actually lifted) are emitted as check labels; the env evaluates them at
phase ends. Episode success is the E-phase conjunction implemented in
`final_success` below and evaluated by the env from its measurements.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from callosum.experiments.bicube import logic
from callosum.experiments.bicube.scene_config import SIDES, Scene2Config
from callosum.experiments.bicube.scene_xml import grasp_quat_world

# Phase-end check labels interpreted by the env (they need sim measurements).
CHECK_HOLDER_GRIP = "holder_grip"  # both holder pads touch the cube
CHECK_LIFTED = "lifted"  # the cube followed the 5 cm lift
CHECK_RECEIVER_GRIP = "receiver_grip"  # both receiver pads touch the cube
CHECK_RELEASED = "released_to_receiver"  # holder released; cube still held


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


def _arm_target_for_cube(
    cube: CubePose, side: str, offset_y: float, z_lift: float, cfg: Scene2Config, gripper_q: float
) -> ArmTarget:
    """EE pose for grasping the cube's +-x faces from the given side."""
    c = np.asarray(cube.center, dtype=float)
    r_y = logic.quat_rotate(logic.quat_about_axis("z", cube.yaw_rad), np.array([0.0, 1.0, 0.0]))
    sign = -1.0 if side == "left" else 1.0
    # grasp_z_offset shifts the grasp band on the cube faces (negative = lower
    # band: keeps the finger bodies clear of the top face for a deeper close).
    pos = c + r_y * (sign * offset_y) + np.array([0.0, 0.0, z_lift + cfg.grasp_z_offset])
    quat = grasp_quat_world(side, cube.yaw_rad, cfg.tilt_for(side))
    return ArmTarget(tuple(float(v) for v in pos), tuple(float(v) for v in quat), gripper_q)


def home_target(side: str, z: float, cfg: Scene2Config) -> ArmTarget:
    """Open-jaws home pose of one arm (no cube interaction).

    The hand is rolled 180 degrees about its own y axis relative to the grasp
    orientation: the wrist housing then hangs over the arm's OWN base instead
    of over the shared workspace, which keeps the two arms' housings clear of
    each other while one arm lifts.
    """
    sign = -1.0 if side == "left" else 1.0
    quat = grasp_quat_world(side, 0.0, cfg.tilt_for(side))
    quat = logic.quat_multiply(quat, logic.quat_about_axis("y", math.pi))
    return ArmTarget(
        (0.0, sign * cfg.home_offset_y, z), tuple(float(v) for v in quat), cfg.gripper_open_q
    )


def _grasp_and_pregrasp(
    cube: CubePose, side: str, z_lift: float, cfg: Scene2Config, gripper_q: float
) -> tuple[ArmTarget, ArmTarget]:
    """Grasp pose at the cube plus the pre-grasp pose backed off along -fingers."""
    grasp = _arm_target_for_cube(cube, side, cfg.grasp_offset_y, z_lift, cfg, gripper_q)
    fingers = -np.asarray(logic.quat_rotate(np.asarray(grasp.quat), np.array([0.0, 1.0, 0.0])))
    pre_pos = np.asarray(grasp.pos) - cfg.approach_depth * fingers
    pre = ArmTarget(tuple(float(v) for v in pre_pos), grasp.quat, gripper_q)
    return grasp, pre


def build_e0_plan(cube: CubePose, cfg: Scene2Config) -> list[Phase]:
    """Build the ordered E0 phases A-E from the cube pose at reset."""
    z0 = float(cube.center[2])
    homes = {s: home_target(s, z0 + cfg.home_lift_z, cfg) for s in SIDES}
    holder = "left"  # the left arm grasps first
    receiver = "right"

    def phase(
        name: str, left: ArmTarget, right: ArmTarget, dur: float, check: str | None = None
    ) -> Phase:
        return Phase(name, {"left": left, "right": right}, dur, check)

    grasp_left, pre_left = _grasp_and_pregrasp(cube, holder, 0.0, cfg, cfg.gripper_open_q)
    squeeze_left = ArmTarget(grasp_left.pos, grasp_left.quat, cfg.gripper_close_q)
    # Lift in short vertical segments with xy pinned to the grasp point: a
    # single 3 cm joint-space arc pulls the TCP back toward the arm mid-lift,
    # the pad press opens and the cube slips out of the fingers.
    lift_step = cfg.lift_height / 3.0
    lift_lefts = [
        ArmTarget(
            (
                grasp_left.pos[0],
                grasp_left.pos[1],
                grasp_left.pos[2] + lift_step * (i + 1),
            ),
            grasp_left.quat,
            cfg.gripper_close_q,
        )
        for i in range(3)
    ]
    lift_left = lift_lefts[-1]
    lift_left_hold = ArmTarget(lift_left.pos, lift_left.quat, cfg.gripper_close_q)
    # three control-quanta segments covering cfg.lift_height
    lift_seg_dur = round((cfg.dur_lift / 3.0) / cfg.control_dt) * cfg.control_dt
    grasp_right, pre_right = _grasp_and_pregrasp(
        cube, receiver, cfg.lift_height, cfg, cfg.gripper_open_q
    )
    squeeze_right = ArmTarget(grasp_right.pos, grasp_right.quat, cfg.gripper_close_q)
    home_left = homes[holder]
    home_right_hold = ArmTarget(homes[receiver].pos, homes[receiver].quat, cfg.gripper_close_q)

    # Hover phases: swing home->pregrasp at grasp altitude sweeps the open
    # gripper through the cube's neighbourhood and knocks the cube away, and a
    # hover ABOVE the cube is outside this arm's workspace — so the approach
    # is restructured as hover (backed off along the approach axis) ->
    # horizontal pass forward beside the faces -> 2 cm forward approach.
    hover_left = _arm_target_for_cube(
        cube, holder, cfg.grasp_offset_y + cfg.hover_backoff, 0.0, cfg, cfg.gripper_open_q
    )
    hover_right = _arm_target_for_cube(
        cube,
        receiver,
        cfg.grasp_offset_y + cfg.hover_backoff,
        cfg.lift_height,
        cfg,
        cfg.gripper_open_q,
    )

    # The receiver parks FIRST, while the holder is still at home: each arm's
    # wrist housing is a ~200 mm upright mast over its gripper, and two
    # simultaneous upright masts over a 57 mm cube cannot clear each other
    # (~200 N plate contacts blocked every after-lift approach of the
    # receiver). With the receiver already parked around the lifted-cube
    # grasp pose, the holder grasps and lifts the cube *between* the parked
    # open jaws (8.5 mm lateral clearance), the receiver closes on the lifted
    # cube, and the holder releases — the transfer stays a real air handoff.
    # Every transit keeps the plate upright and on its own side: the wrist
    # roll happens at home (rolling mid-transit tips the plate across the
    # workspace centre into the other arm's plate), and the release happens
    # in place (retreating while rolling would tip the plate the same way).
    rotate_right = ArmTarget(homes[receiver].pos, grasp_right.quat, cfg.gripper_open_q)
    swing_right = ArmTarget(
        (hover_right.pos[0], hover_right.pos[1], pre_right.pos[2]),
        grasp_right.quat,
        cfg.gripper_open_q,
    )
    park_right = ArmTarget(grasp_right.pos, grasp_right.quat, cfg.gripper_open_q)
    rotate_left = ArmTarget(home_left.pos, grasp_left.quat, cfg.gripper_open_q)
    release_left = ArmTarget(grasp_left.pos, grasp_left.quat, cfg.gripper_open_q)
    # The holder retreats in the grasp orientation (housing on its own side)
    # and rolls the wrist only at home, clear of the receiver's parked pose.
    retreat_left = ArmTarget(home_left.pos, grasp_left.quat, cfg.gripper_open_q)

    # A: the receiver rotates its wrist at home, swings in upright, and
    # parks its open jaws around the (still empty) lifted-cube grasp pose
    phases = [
        phase("A0_receiver_rotate", homes[holder], rotate_right, cfg.dur_hover),
        phase("A1_receiver_swing", homes[holder], swing_right, cfg.dur_hover),
        phase("A2_receiver_pregrasp", homes[holder], pre_right, cfg.dur_receiver_pregrasp),
        phase("A3_receiver_park", homes[holder], park_right, cfg.dur_approach),
        # B: holder rotates its wrist at home, then hover -> pregrasp ->
        # approach -> squeeze
        phase("B0_holder_rotate", rotate_left, park_right, cfg.dur_hover),
        phase("B1_holder_hover", hover_left, park_right, cfg.dur_hover),
        phase("B2_holder_pregrasp", pre_left, park_right, cfg.dur_pregrasp),
        phase("B3_holder_approach", grasp_left, park_right, cfg.dur_approach),
        phase("B4_holder_squeeze", squeeze_left, park_right, cfg.dur_squeeze, CHECK_HOLDER_GRIP),
        # C: lift the cube in three vertical segments (xy pinned); the cube
        # rises between the receiver's parked open jaws
        phase("C1_lift", lift_lefts[0], park_right, lift_seg_dur),
        phase("C2_lift", lift_lefts[1], park_right, lift_seg_dur),
        phase("C3_lift", lift_lefts[2], park_right, lift_seg_dur, CHECK_LIFTED),
        # D: the receiver closes on the lifted cube (both arms hold it)
        phase(
            "D_receiver_squeeze",
            lift_left_hold,
            squeeze_right,
            cfg.dur_squeeze,
            CHECK_RECEIVER_GRIP,
        ),
        # E: holder releases in place, retreats in the grasp orientation and
        # rolls the wrist at home; receiver holds the cube alone
        phase("E_release", release_left, squeeze_right, cfg.dur_release, CHECK_RELEASED),
        phase("E2_retreat", retreat_left, squeeze_right, cfg.dur_hover),
        phase("E3_roll_home", home_left, home_right_hold, cfg.dur_hover),
        # F: settle 2 s, then the final success gates
        phase("F_settle", home_left, home_right_hold, cfg.dur_settle),
    ]
    return phases


def plan_duration_s(plan: list[Phase]) -> float:
    """Total planned duration of an episode."""
    return sum(p.duration_s for p in plan)


def final_success(
    *,
    pads_touching_cube: int,  # receiver pads in contact with cubelets (0..2)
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
    """E-phase success predicate and the list of violated criteria.

    Success = the cube rests in the receiver's grip: pads touching, height and
    xy within tolerances of the grasp pose, everything at rest, the state
    finite, torques inside their limits, no forbidden contacts and the welds
    still holding the cubelets assembled.
    """
    violations: list[str] = []
    if pads_touching_cube < 2:
        violations.append(f"receiver_grip_contacts={pads_touching_cube}")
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
