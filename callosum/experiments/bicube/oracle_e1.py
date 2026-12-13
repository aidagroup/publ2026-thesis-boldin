"""Pure E1 oracle: pick the cube off the table, present it, turn its side layer.

E1 is the first skill-level primitive on the unified table scene (`E1Config`):
the cube lies on the tabletop with its +z layer facing the rotator, the holder
(left arm) grips it on the table and lifts it to the working height, the rotator
(right arm, horizontal hand) grips the presented layer and rolls its wrist by
90 deg, which turns the layer about its own hinge (the wrist-roll axis is
parallel to the layer axis at hand tilt 0). The rotator then opens and holds
still - it deliberately does not retreat, because open pads drag the turned
layer - and the episode ends with the holder still holding the cube.

The holder grasps the cube where it actually lies (the jittered reset pose) but
lifts it to a fixed *presentation* pose (`presentation_pose`): the rotator's
layer-grasp targets then do not depend on the reset jitter. That matters because
the rotator's horizontal-hand layer grasp is the reach-limiting pose of the
episode (static IK residual ~2 mm at the nominal presentation; following the
+-5 mm jitter pushes it onto the reach boundary and the IK starts failing), while
the holder's grasp is the one that must track the reset pose.

A target refresh happens at every phase boundary (each phase lasts >= 0.2 s, i.e.
the target rate stays around the fixed 5 Hz decision level). Everything here is
pure logic (no simulator import): the phase checks are labels that `env_e1`
evaluates against measurements, and `final_success` is the episode gate.

Verified on the pod 2026-12-13 (probe sweep + the E1 gate, see PLAN.md Step 3):
layer hinge 89.98-90.00 deg on 256/256 episodes, cubelet deviation 0.21 mm, cube
stays in the holder at 167.1-167.4 mm, rotator pads off the cube at the end.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from callosum.experiments.bicube import logic, oracle
from callosum.experiments.bicube.config import BiCubeConfig
from callosum.experiments.bicube.e1_config import E1Config
from callosum.experiments.bicube.scene_config import EE_SITE_POS
from callosum.experiments.bicube.scene_xml import grasp_quat_world

# E1 roles: the left arm holds the cube, the right arm turns the presented layer.
HOLDER = "left"
ROTATOR = "right"

# Phase-end check labels interpreted by `env_e1` (they need sim measurements).
CHECK_HOLDER_GRIP = "holder_grip"  # both holder pads press the cube on the table
CHECK_HOLDER_LIFTED = "holder_lifted"  # the holder alone lifted the cube to work height
CHECK_ROTATOR_GRIP = "rotator_grip"  # a rotator pad presses the presented layer
CHECK_LAYER_TURNED = "layer_turned"  # the layer hinge rests on its 90 deg stop
CHECK_ROTATOR_RELEASED = "rotator_released"  # rotator pads off the cube, holder still holds

PITCH = BiCubeConfig().pitch


@dataclass(frozen=True)
class CubeLay:
    """Cube pose at reset: the cube lies on the tabletop under a fixed lay tilt.

    ``center`` is the cube centre (``cfg.table_cube_center_z`` at reset),
    ``yaw_rad`` the world yaw jitter about z and ``tilt_rad`` the lay tilt about
    world x (``cfg.cube_lay_tilt_rad``, -90 deg for the E1 side layer).
    """

    center: tuple[float, float, float]
    yaw_rad: float
    tilt_rad: float


def cube_quat(pose: CubeLay) -> np.ndarray:
    """World quaternion of the laid cube: lay tilt about x, then yaw about z."""
    return logic.quat_multiply(
        logic.quat_about_axis("z", pose.yaw_rad), logic.quat_about_axis("x", pose.tilt_rad)
    )


def cube_pose(pose: CubeLay, center: tuple[float, float, float]) -> CubeLay:
    """The same laid cube translated to another centre (yaw/tilt unchanged)."""
    return CubeLay(center, pose.yaw_rad, pose.tilt_rad)


def work_pose(pose: CubeLay, cfg: E1Config) -> CubeLay:
    """Cube pose raised to the working height (same xy/yaw/tilt)."""
    return cube_pose(pose, (float(pose.center[0]), float(pose.center[1]), float(cfg.work_height)))


def nominal_table_pose(cfg: E1Config) -> CubeLay:
    """Canonical reset pose: the cube on the tabletop, pZ layer towards the rotator."""
    return CubeLay((0.0, 0.0, cfg.table_cube_center_z), 0.0, cfg.cube_lay_tilt_rad)


def presentation_pose(cfg: E1Config) -> CubeLay:
    """Pose the holder presents the cube at: ``cfg.work_height``, canonical yaw.

    The holder lifts the cube to this fixed pose instead of the jittered reset
    pose, so every rotator target below is independent of the reset jitter: the
    rotator's horizontal-hand layer grasp is the reach-limiting pose of the
    episode and only works reliably around the nominal presentation.
    """
    x, y = cfg.presentation_xy
    return CubeLay((float(x), float(y), float(cfg.work_height)), 0.0, cfg.cube_lay_tilt_rad)


def layer_offset(cfg: E1Config) -> np.ndarray:
    """Offset of the turned layer centre from the cube centre, in the cube frame."""
    axis = np.zeros(3)
    axis[logic.AXES.index(cfg.layer_axis)] = 0.5 * PITCH * cfg.layer_sign
    return axis


def layer_center(pose: CubeLay, cfg: E1Config) -> np.ndarray:
    """World position of the centre of the turned layer."""
    return np.asarray(pose.center, dtype=float) + logic.quat_rotate(
        cube_quat(pose), layer_offset(cfg)
    )


def layer_axis_world(pose: CubeLay, cfg: E1Config) -> np.ndarray:
    """World direction of the turned layer axis (the hinge axis)."""
    axis = np.zeros(3)
    axis[logic.AXES.index(cfg.layer_axis)] = float(cfg.layer_sign)
    return logic.quat_rotate(cube_quat(pose), axis)


def layer_cubelets(cfg: E1Config) -> tuple[str, ...]:
    """Cubelet names of the turned layer (``cfg.layer_cubelets``)."""
    return cfg.layer_cubelets


def _base_dir(pose: CubeLay, side: str, cfg: E1Config) -> np.ndarray:
    """World unit vector from the cube centre towards the arm's base (yaws with the cube)."""
    return logic.quat_rotate(
        logic.quat_multiply(
            logic.quat_about_axis("z", pose.yaw_rad),
            logic.quat_about_axis("z", cfg.azimuth_rad(side)),
        ),
        np.array([1.0, 0.0, 0.0]),
    )


def holder_grasp(pose: CubeLay, cfg: E1Config, *, lifted: bool = False) -> oracle.ArmTarget:
    """Holder's E0-style side grasp of the whole cube (tilted hand, open jaws).

    ``lifted=False`` is the grasp of the cube lying on the table, ``lifted=True``
    the same grasp at the working height (the cube pose after the lift). The
    E0 grasp target is reused unchanged: the side grasp grips the same pair of
    opposite (pm x) cube faces whether the cube lies on the table or is held in
    the air, because the lay tilt is about x and keeps those faces vertical.
    """
    target = work_pose(pose, cfg) if lifted else pose
    return oracle.grasp_target(
        oracle.CubePose(tuple(float(v) for v in target.center), target.yaw_rad), HOLDER, cfg
    )


def rotator_grasp(pose: CubeLay, cfg: E1Config) -> oracle.ArmTarget:
    """Rotator's grasp of the presented layer (horizontal hand, open jaws).

    The E0 side grasp applied to the *layer centre*: the TCP sits
    ``cfg.grasp_offset_y`` from the layer centre along the rotator's approach
    direction, so the pads straddle the layer's pm x faces near the presented
    face. The hand is horizontal (``cfg.rotator_tilt_rad == 0``): its forearm
    (and thus the wrist-roll axis) is parallel to the layer axis, which is what
    makes the wrist roll turn the layer about its own hinge.
    """
    lifted = work_pose(pose, cfg)
    pos = layer_center(lifted, cfg) + _base_dir(lifted, ROTATOR, cfg) * cfg.grasp_offset_y
    quat = grasp_quat_world(
        ROTATOR,
        lifted.yaw_rad,
        cfg.rotator_tilt_rad,
        cfg.azimuth_rad(ROTATOR),
    )
    return oracle.ArmTarget(
        tuple(float(v) for v in pos), tuple(float(v) for v in quat), cfg.gripper_open_q
    )


def home_targets(cfg: E1Config) -> dict[str, oracle.ArmTarget]:
    """Both arms parked above their first grasp pose (same orientation, open jaws).

    The holder's home is ``cfg.holder_home_lift_z`` above its *nominal* table
    grasp (the plan moves it to the jittered table grasp on its own); the rotator
    waits above the canonical layer grasp it will take after the lift. xy and
    orientation equal the grasp target, so the approach is purely vertical and
    no wrist rotates on the way. The homes are jitter-free: a parked arm sees an
    identical target every episode and never moves before its phase starts.
    """
    holder = holder_grasp(nominal_table_pose(cfg), cfg)
    rotator = rotator_grasp(presentation_pose(cfg), cfg)
    return {
        HOLDER: oracle.ArmTarget(
            (holder.pos[0], holder.pos[1], holder.pos[2] + cfg.holder_home_lift_z),
            holder.quat,
            holder.gripper_q,
        ),
        ROTATOR: oracle.ArmTarget(
            (rotator.pos[0], rotator.pos[1], rotator.pos[2] + cfg.rotator_home_lift_z),
            rotator.quat,
            rotator.gripper_q,
        ),
    }


def with_gripper(target: oracle.ArmTarget, gripper_q: float) -> oracle.ArmTarget:
    """Same EE pose, different commanded jaw opening."""
    return oracle.ArmTarget(target.pos, target.quat, float(gripper_q))


def holder_close_q(cfg: E1Config) -> float:
    """Commanded `right_clamp` target of the holder grip."""
    return cfg.close_q(cfg.holder_close_depth)


def rotator_close_q(cfg: E1Config) -> float:
    """Commanded `right_clamp` target of the layer grip."""
    return cfg.close_q(cfg.rotator_close_depth)


def quat_about_vector(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Quaternion (w, x, y, z) of a rotation of ``angle_rad`` about ``axis``."""
    axis = np.asarray(axis, dtype=float)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-9:
        raise ValueError("rotation axis must be non-zero")
    axis = axis / norm
    return np.concatenate([[math.cos(0.5 * angle_rad)], math.sin(0.5 * angle_rad) * axis])


def roll_target(grasp: oracle.ArmTarget, cfg: E1Config) -> oracle.ArmTarget:
    """The rotator's EE pose after rolling the wrist by ``cfg.roll_deg``.

    A wrist-roll joint rotation by ``delta`` rotates the EE site frame by
    ``delta`` about the joint axis (expressed in that frame, MuJoCo's positive
    joint direction), i.e. the world rotation ``R(axis_world, delta) @ R_grasp``
    with ``axis_world = R_grasp @ cfg.wrist_roll_axis_site``. The site position is
    not exactly on the roll axis (the pad-frame midpoint is 0.4 mm off it), so it
    is moved by the same rotation about the joint origin - the closed form below
    lets the IK solve the roll as an ordinary EE-pose target.
    """
    quat = np.asarray(grasp.quat, dtype=float)
    axis_world = logic.quat_rotate(quat, np.asarray(cfg.wrist_roll_axis_site, dtype=float))
    delta = quat_about_vector(axis_world, math.radians(float(cfg.roll_deg) * float(cfg.roll_sign)))
    rolled = logic.quat_multiply(delta, quat)
    # site offset from the joint origin, rotated into the world; the joint origin
    # is where the arm holds the hand, so the site moves by (R - I) * offset.
    offset_world = logic.quat_rotate(quat, np.asarray(EE_SITE_POS, dtype=float))
    pos = np.asarray(grasp.pos, dtype=float) + logic.quat_rotate(delta, offset_world) - offset_world
    return oracle.ArmTarget(
        tuple(float(v) for v in pos), tuple(float(v) for v in rolled), grasp.gripper_q
    )


def build_e1_plan(pose: CubeLay, cfg: E1Config) -> list[oracle.Phase]:
    """Build the ordered E1 phases from the cube pose measured at reset.

    A1 holder descends home -> table grasp at the measured cube pose (the rotator
       waits at home);
    A2 holder squeezes (``CHECK_HOLDER_GRIP``);
    A3 grip hold (the squeeze settles before the lift);
    A4 holder lifts the cube to the canonical ``cfg.work_height`` presentation
       pose (``CHECK_HOLDER_LIFTED``), which also removes the reset jitter from
       every rotator target below;
    B1 rotator descends home -> layer grasp of the airborne cube;
    B2 rotator squeezes (``CHECK_ROTATOR_GRIP``; one pad is enough - the rotator
       closes on a layer the holder has already made rigid, and a symmetric jaw
       pair cannot put both pads on an off-centre rigid cube; the env switches
       the layer welds to the layer frame when this check passes);
    B3 unlock settle (the layer is now held by the hinge only);
    C1 wrist roll by ``cfg.roll_deg``: the layer is driven onto its 90 deg stop;
    C2 roll hold (``CHECK_LAYER_TURNED``);
    D1 rotator opens and holds still - no retreat, an open retreat drags the
       turned layer (``CHECK_ROTATOR_RELEASED``);
    D2 final settle with the holder still holding the turned cube.
    """
    homes = home_targets(cfg)
    holder_open = holder_grasp(pose, cfg)  # where the cube actually lies (jittered)
    # the lift target is the *canonical* presentation pose, not the jittered one
    holder_air_open = holder_grasp(presentation_pose(cfg), cfg, lifted=True)
    holder_closed = with_gripper(holder_air_open, holder_close_q(cfg))
    rotator_open = rotator_grasp(presentation_pose(cfg), cfg)
    rotator_closed = with_gripper(rotator_open, rotator_close_q(cfg))
    roll = with_gripper(roll_target(rotator_closed, cfg), rotator_close_q(cfg))
    released = with_gripper(roll, cfg.gripper_open_q)

    def phase(
        name: str, holder: oracle.ArmTarget, rotator: oracle.ArmTarget, dur: float, check=None
    ) -> oracle.Phase:
        return oracle.Phase(name, {HOLDER: holder, ROTATOR: rotator}, float(dur), check)

    return [
        phase("A1_holder_descend", holder_open, homes[ROTATOR], cfg.dur_reach_s),
        phase(
            "A2_holder_squeeze",
            with_gripper(holder_open, holder_close_q(cfg)),
            homes[ROTATOR],
            cfg.dur_squeeze_s,
            CHECK_HOLDER_GRIP,
        ),
        phase(
            "A3_holder_grip_hold",
            with_gripper(holder_open, holder_close_q(cfg)),
            homes[ROTATOR],
            cfg.dur_grip_hold_s,
        ),
        phase(
            "A4_holder_lift",
            holder_closed,
            homes[ROTATOR],
            cfg.dur_lift_s,
            CHECK_HOLDER_LIFTED,
        ),
        phase("B1_rotator_descend", holder_closed, rotator_open, cfg.dur_approach_s),
        phase(
            "B2_rotator_squeeze",
            holder_closed,
            rotator_closed,
            cfg.dur_squeeze_s,
            CHECK_ROTATOR_GRIP,
        ),
        phase("B3_layer_unlock", holder_closed, rotator_closed, cfg.dur_unlock_s),
        phase("C1_wrist_roll", holder_closed, roll, cfg.dur_roll_s),
        phase(
            "C2_roll_hold",
            holder_closed,
            roll,
            cfg.dur_roll_hold_s,
            CHECK_LAYER_TURNED,
        ),
        phase(
            "D1_rotator_release",
            holder_closed,
            released,
            cfg.dur_release_s,
            CHECK_ROTATOR_RELEASED,
        ),
        phase("D2_end_settle", holder_closed, released, cfg.dur_end_s),
    ]


def plan_duration_s(plan: list[oracle.Phase]) -> float:
    """Total planned duration of an episode."""
    return sum(p.duration_s for p in plan)


def layer_angle_ok(layer_angle_deg: float, cfg: E1Config) -> bool:
    """True when the layer hinge is within ``cfg.layer_turn_tol_deg`` of the target."""
    return abs(float(layer_angle_deg) - float(cfg.roll_deg)) <= float(cfg.layer_turn_tol_deg)


def final_success(
    *,
    layer_angle_deg: float,
    cubelet_dev_mm: float,
    holder_pads_touching_cube: int,
    rotator_pads_touching_cube: int,
    cube_center: np.ndarray,
    cubelet_speed: float,
    cubelet_wspeed: float,
    finite: bool,
    torques_saturated: bool,
    forbidden_contacts: bool,
    layer_unlocked: bool,
    welds_intact: bool,
    cfg: E1Config,
    nom_center: tuple[float, float] = (0.0, 0.0),
) -> tuple[bool, list[str]]:
    """E1 success predicate and the list of violated criteria.

    Success = the whole turn on the unified scene: the holder still holds the
    cube at the working height (the episode ends with the cube in the holder's
    hand), the rotator has released the layer, the layer hinge rests on its
    90 deg stop, the cube is still assembled (weld integrity) and nothing
    forbidden touched.
    """
    violations: list[str] = []
    if not layer_angle_ok(layer_angle_deg, cfg):
        violations.append(f"layer_angle={layer_angle_deg:.2f}")
    if cubelet_dev_mm > cfg.cubelet_dev_tol_mm:
        violations.append(f"cubelet_dev_mm={cubelet_dev_mm:.2f}")
    if holder_pads_touching_cube < 2:
        violations.append(f"holder_pads={holder_pads_touching_cube}")
    if rotator_pads_touching_cube > 0:
        violations.append(f"rotator_still_touching={rotator_pads_touching_cube}")
    if (
        abs(float(cube_center[0]) - nom_center[0]) > cfg.success_xy_tol
        or abs(float(cube_center[1]) - nom_center[1]) > cfg.success_xy_tol
    ):
        violations.append(f"xy_off={[float(v) for v in cube_center[:2]]}")
    if abs(float(cube_center[2]) - cfg.work_height) > cfg.success_z_tol:
        violations.append(f"z_off={float(cube_center[2]) - cfg.work_height:+.4f}")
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
    if not layer_unlocked:
        violations.append("layer_not_unlocked")
    if not welds_intact:
        violations.append("cube_not_assembled")
    return (not violations), violations
