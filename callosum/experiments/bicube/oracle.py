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
CHECK_PLACED = "placed_on_table"  # holder released; the cube rests on the table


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
    """EE pose for grasping the faces at one arm's approach azimuth.

    The TCP sits ``offset_y`` from the cube centre along the arm's base
    direction (its approach azimuth); the jaws close perpendicular to that
    direction, pressing the two opposite faces, and the fingers descend onto
    the face on the arm's side.
    """
    c = np.asarray(cube.center, dtype=float)
    # the approach direction yaws with the cube (the grasp orientation does)
    base_dir = logic.quat_rotate(
        logic.quat_multiply(
            logic.quat_about_axis("z", cube.yaw_rad),
            logic.quat_about_axis("z", cfg.azimuth_rad(side)),
        ),
        np.array([1.0, 0.0, 0.0]),
    )
    # grasp_z_offset shifts the grasp band on the cube faces (negative = lower
    # band: keeps the finger bodies clear of the top face for a deeper close).
    pos = c + base_dir * offset_y + np.array([0.0, 0.0, z_lift + cfg.grasp_z_offset])
    quat = grasp_quat_world(side, cube.yaw_rad, cfg.tilt_for(side), cfg.azimuth_rad(side))
    return ArmTarget(tuple(float(v) for v in pos), tuple(float(v) for v in quat), gripper_q)


def home_target(side: str, z: float, cfg: Scene2Config) -> ArmTarget:
    """Open-jaws home pose of one arm (no cube interaction).

    The home sits ``home_offset_y`` out along the arm's own base direction.
    The hand is rolled 180 degrees about its own y axis relative to the grasp
    orientation: the wrist housing then hangs over the arm's OWN base instead
    of over the shared workspace, which keeps the two arms' housings clear of
    each other while the other arm lifts.
    """
    base_dir = logic.quat_rotate(
        logic.quat_about_axis("z", cfg.azimuth_rad(side)), np.array([1.0, 0.0, 0.0])
    )
    quat = grasp_quat_world(side, 0.0, cfg.tilt_for(side), cfg.azimuth_rad(side))
    quat = logic.quat_multiply(quat, logic.quat_about_axis("y", math.pi))
    pos = np.asarray(
        [
            base_dir[0] * cfg.home_offset_y,
            base_dir[1] * cfg.home_offset_y,
            z,
        ]
    )
    return ArmTarget(
        tuple(float(v) for v in pos), tuple(float(v) for v in quat), cfg.gripper_open_q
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
    n_seg = cfg.lift_segments
    lift_step = cfg.lift_height / n_seg

    def vertical_series(grasp: ArmTarget) -> list[ArmTarget]:
        """Grasp z raised in pinned-xy steps (short joint arcs, no ratchet)."""
        return [
            ArmTarget(
                (grasp.pos[0], grasp.pos[1], grasp.pos[2] + lift_step * (i + 1)),
                grasp.quat,
                cfg.gripper_close_q,
            )
            for i in range(n_seg)
        ]

    lift_lefts = vertical_series(grasp_left)
    # lower the cube back onto the table (release happens at the grasp pose)
    lower_lefts = list(reversed(lift_lefts))
    lift_seg_dur = round((cfg.dur_lift / n_seg) / cfg.control_dt) * cfg.control_dt
    # the receiver grasps the cube at the table (band 0) and lifts it alone
    grasp_right, pre_right = _grasp_and_pregrasp(cube, receiver, 0.0, cfg, cfg.gripper_open_q)
    squeeze_right = ArmTarget(grasp_right.pos, grasp_right.quat, cfg.gripper_close_q)
    lift_rights = vertical_series(grasp_right)
    home_left = homes[holder]
    # G_settle keeps the receiver at its final lifted pose (see below), so the
    # receiver's home pose is only used during the holder's A-D phases.

    # Hover phases: swing home->pregrasp at grasp altitude sweeps the open
    # gripper through the cube's neighbourhood and knocks the cube away, and a
    # hover ABOVE the cube is outside this arm's workspace — so the approach
    # is restructured as hover (backed off along the approach axis) ->
    # horizontal pass forward beside the faces -> 2 cm forward approach.
    hover_left = _arm_target_for_cube(
        cube, holder, cfg.grasp_offset_y + cfg.hover_backoff, 0.0, cfg, cfg.gripper_open_q
    )
    hover_right = _arm_target_for_cube(
        cube, receiver, cfg.grasp_offset_y + cfg.hover_backoff, 0.0, cfg, cfg.gripper_open_q
    )

    # TABLE-MEDIATED TRANSFER (planner fallback (b)). The link5 wrist plate of
    # each SO-ARM101 is a ~200 mm upright mast whose collision volume hangs
    # ~85 mm over the cube centre from its TCP (measured: ~200 N plate-plate
    # contacts at any azimuth pair, in every transit and in the dual-grip pose
    # itself), so an in-air simultaneous dual-grip of a 57 mm cube is
    # geometrically impossible with the stock collision geometry. The transfer
    # therefore goes through the table: the holder grasps, demonstrates the
    # lift, lowers the cube back down and releases; only then (holder parked
    # at home, plates mutually clear) does the receiver approach, grasp and
    # lift the cube to the final height. Every wrist roll happens at home and
    # every transit keeps the plate upright on its own side.
    rotate_left = ArmTarget(home_left.pos, grasp_left.quat, cfg.gripper_open_q)
    release_left = ArmTarget(grasp_left.pos, grasp_left.quat, cfg.gripper_open_q)
    retreat_left = ArmTarget(home_left.pos, grasp_left.quat, cfg.gripper_open_q)
    rotate_right = ArmTarget(homes[receiver].pos, grasp_right.quat, cfg.gripper_open_q)

    # A: holder rotates its wrist at home, then hover -> pregrasp -> approach
    # -> squeeze (the receiver is parked at home the whole time)
    phases = [
        phase("A0_holder_rotate", rotate_left, homes[receiver], cfg.dur_hover),
        phase("A1_holder_hover", hover_left, homes[receiver], cfg.dur_hover),
        phase("A2_holder_pregrasp", pre_left, homes[receiver], cfg.dur_pregrasp),
        phase("A3_holder_approach", grasp_left, homes[receiver], cfg.dur_approach),
        phase(
            "A4_holder_squeeze", squeeze_left, homes[receiver], cfg.dur_squeeze, CHECK_HOLDER_GRIP
        ),
    ]
    # B: the holder lifts the cube (pinned-xy vertical segments)
    for i, lift_tgt in enumerate(lift_lefts, start=1):
        check = CHECK_LIFTED if i == n_seg else None
        phases.append(phase(f"B{i}_lift", lift_tgt, homes[receiver], lift_seg_dur, check))
    # C: the holder lowers the cube back onto the table
    for i, lower_tgt in enumerate(lower_lefts, start=1):
        phases.append(phase(f"C{i}_lower", lower_tgt, homes[receiver], lift_seg_dur))
    # D: holder releases in place, retreats upright, rolls home
    phases += [
        phase("D_holder_release", release_left, homes[receiver], cfg.dur_release, CHECK_PLACED),
        phase("D2_holder_retreat", retreat_left, homes[receiver], cfg.dur_hover),
        phase("D3_holder_roll_home", home_left, homes[receiver], cfg.dur_hover),
        # E: receiver rotates at home, then hover -> pregrasp -> approach ->
        # squeeze (the holder is parked at home)
        phase("E0_receiver_rotate", home_left, rotate_right, cfg.dur_hover),
        phase("E1_receiver_hover", home_left, hover_right, cfg.dur_hover),
        phase("E2_receiver_pregrasp", home_left, pre_right, cfg.dur_receiver_pregrasp),
        phase("E3_receiver_approach", home_left, grasp_right, cfg.dur_approach),
        phase(
            "E4_receiver_squeeze", home_left, squeeze_right, cfg.dur_squeeze, CHECK_RECEIVER_GRIP
        ),
    ]
    # F: the receiver lifts the cube to the final height
    for i, lift_tgt in enumerate(lift_rights, start=1):
        check = CHECK_LIFTED if i == n_seg else None
        phases.append(phase(f"F{i}_receiver_lift", home_left, lift_tgt, lift_seg_dur, check))
    # G: settle 2 s at the final lifted pose (the receiver must keep holding
    # the cube up — sending it home here would drag the cube with it)
    phases.append(phase("G_settle", home_left, lift_rights[-1], cfg.dur_settle))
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
