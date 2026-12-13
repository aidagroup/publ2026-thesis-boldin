"""Configuration for the two-arm scene and the E0 oracle (joint hold + handover).

Everything sim-related for step 2R (scene geometry, arm servo tuning, collision
classes, phase timings, E0 gates) lives here so that `config.py` (the cube's own
tunables from step 0/1) stays untouched. `Scene2Config` may override the cube's
weld/servo parameters for the assembled scene only — the cube asset files
themselves are regenerated with `build_cube2.py` and stay as committed.

E0 v2 (2026-12-13): both arms hold the cube simultaneously and one hands it to
the other without any wrist rotation. That requires a horizontal side grasp
(tilt 0, gripper main frames vertical behind the hands) at the arms' shoulder
height, so the cube sits on a stand: the arms face each other (270/90 deg) and
grip the same pair of opposite (pm x) faces from both sides, with the contact
bands separated along the approach axis. With the cube on the tabletop the side
grasp is out of reach (wrist-pitch needs ~180 deg vs the +-95 deg limit); with
the cube at the shoulder height it solves to ~2 mm / ~1.4 deg.

Fields marked "baked" are compiled into the committed `assets/scene2.xml`; any
override needs `scripts/experiments/bicube/build_scene2.py` to regenerate it.

`layer_axes` selects which per-axis layer-turn mechanisms the scene's cube
fragment carries: the default `("z",)` embeds the committed z-only cube
(`assets/cube2_separate.xml`) and keeps every gate unchanged, while
`("x", "y", "z")` embeds the full 3-axis asset
(`assets/cube2_separate_3axis.xml`, see `build_cube2.py --layer-axes`) needed to
execute all 12 face moves of a 2x2 solve.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from callosum.experiments.bicube.config import BiCubeConfig

# Arm prefixes in scene2.xml: `left` is the holder side (base at y = -d),
# `right` is the receiver side (base at y = +d). Roles are fixed in E0; the
# names stay geometric so later steps can swap roles without renaming.
SIDES: tuple[str, str] = ("left", "right")

# -- layer-turn mechanisms in the cube asset ---------------------------------
# The cube asset ships one layer hinge per cube axis (a body with a hinge joint
# plus a set of switchable welds that attach a four-cubie layer to that body).
# Only the z mechanism is in the committed E0/E1/assembly scene
# (`cube2_separate.xml`, hinge limited to [0, 90 deg]); the full 12-move 2x2
# solve needs the x and y mechanisms too, so the generator also emits the
# separate `cube2_separate_3axis.xml` whose three hinges all cover
# [-90 deg, +90 deg] (a move and its inverse are each one physical wrist roll).
# The choice below only selects the cube fragment source in
# `scene_xml._extract_cube`, so the default keeps the committed E0 asset
# byte-for-byte identical.
LAYER_AXES_Z_ONLY: tuple[str, ...] = ("z",)
LAYER_AXES_FULL: tuple[str, ...] = ("x", "y", "z")


def _check_layer_axis(axis: str) -> str:
    if axis not in LAYER_AXES_FULL:
        raise ValueError(f"layer axis must be one of {LAYER_AXES_FULL}, got {axis!r}")
    return axis


def layer_frame_name(axis: str) -> str:
    """Name of the body carrying one axis' layer hinge.

    The z mechanism keeps its historical names (it is the committed E0/E1
    asset and every env/oracle looks it up through ``logic``); the extra x/y
    mechanisms are suffixed.
    """
    axis = _check_layer_axis(axis)
    return "layer_frame" if axis == "z" else f"layer_frame_{axis}"


def layer_hinge_name(axis: str) -> str:
    """Name of one axis' layer hinge joint (see :func:`layer_frame_name`)."""
    axis = _check_layer_axis(axis)
    return "layer_hinge" if axis == "z" else f"layer_hinge_{axis}"


def layer_servo_name(axis: str) -> str:
    """Name of one axis' layer position servo (see :func:`layer_frame_name`)."""
    axis = _check_layer_axis(axis)
    return "layer_servo" if axis == "z" else f"layer_servo_{axis}"


def layer_weld_name(axis: str, cubelet: str) -> str:
    """Name of the (inactive by default) weld attaching ``cubelet`` to an axis' frame."""
    axis = _check_layer_axis(axis)
    prefix = "layer_weld" if axis == "z" else f"layer_weld_{axis}"
    return f"{prefix}_{cubelet}"


# Collision classes (contype/conaffinity bit masks). Each class owns exactly one
# bit (contype); `conaffinity` lists the classes it may touch. Pairs absent from
# every conaffinity never generate contacts, which implements the contact map:
# cubelets do not collide with each other; arm geoms do not collide with their
# own arm; fingers collide with the cube, the stand/table and the *other* arm;
# finger-finger contact is disabled (the two parallel grippers grip the same
# face pair from opposite sides, so their jaw fingers never need to touch).
CONT_LEFT_ARM = 1
CONT_RIGHT_ARM = 2
CONT_LEFT_FINGER = 4
CONT_RIGHT_FINGER = 8
CONT_CUBE = 16
CONT_WORLD = 32

# Pad-frame midpoint in the link5 frame (metres): the EE site (TCP). Both pad
# frames coincide with this point at zero opening and the jaws separate
# symmetrically along +-x of the site frame, so it is opening-independent.
# Site axes: x = jaw closing direction, -y = finger approach direction,
# z = pad long axis (vertical for a side grasp).
EE_SITE_POS = (0.000438, -0.119373, -0.000066)


@dataclass(frozen=True)
class Scene2Config:
    """All tunables of the two-arm bicube scene and the E0 gate probes."""

    # -- scene layout (BAKED into scene2.xml) ---------------------------------
    table_top_z: float = 0.05  # height of the tabletop surface
    table_half: tuple[float, float, float] = (0.25, 0.5, 0.025)  # box half-sizes
    arm_dist: float = 0.28  # base distance of each arm from the cube centre
    arm_base_z: float = 0.05  # arms are bolted on the tabletop (== table_top_z)
    # Per-arm approach azimuth (deg, world yaw of the base position from the
    # cube centre). E0 v2: the arms face each other along +-y and grip the same
    # pm x face pair from both sides (a physically valid simultaneous dual grip;
    # the adjacent-face layout makes the two jaw fingers interpenetrate).
    left_azimuth_deg: float = 270.0
    right_azimuth_deg: float = 90.0
    # Cube stand (baked): a box on the tabletop that brings the cube centre to
    # the arms' shoulder height (0.1694 m) so a horizontal side grasp is
    # reachable. Centre z = table_top_z + stand_height.
    stand_half_xy: float = 0.032
    stand_height: float = 0.090
    # The stand is part of the committed E0 asset. The E1 base scene drops it:
    # the cube lies directly on the tabletop and the holder picks it up from
    # there (see `table_cube_center_z`). Disabling it only removes the static
    # `stand` geom, so with the default the generated MJCF is unchanged.
    stand_enabled: bool = True

    # -- layer-turn mechanisms (selects the cube fragment) --------------------
    # Which per-axis layer hinges the cube asset carries (see the module-level
    # `LAYER_AXES_*`): `("z",)` is the committed z-only mechanism, `("x", "y",
    # "z")` the full 3-axis asset of `cube2_separate_3axis.xml`. Everything else
    # in the scene (arms, table, stand) is identical; a full-axis scene can
    # therefore be built at runtime with `e0_config.temp_scene` (like the E1
    # unified scene) without baking a second scene asset.
    layer_axes: tuple[str, ...] = LAYER_AXES_Z_ONLY

    # -- servo tuning (BAKED) --- the working E0 v1 values are now defaults ---
    # kp sized for gravity-load tracking: the extended arm carries ~3 N*m of
    # gravity torque; kp=40 sagged ~3 cm, kp=1000 holds ~3 mm.
    arm_kp: float = 3000.0  # N*m/rad, position servo stiffness
    arm_kv: float = 30.0  # N*m*s/rad, position servo damping
    # gravity torque of the extended arm is ~5-6 N*m: +-30 keeps the servos
    # unsaturated at the working poses while still bounding contact forces.
    arm_forcerange: tuple[float, float] = (-30.0, 30.0)
    joint_armature: float = 0.02  # reflected servo inertia
    joint_damping: float = 0.1
    joint_frictionloss: float = 0.05
    gripper_kp: float = 2000.0  # N/m on the right_clamp prismatic joint
    gripper_kv: float = 2.0
    # Gripper force limits: the holder is firmer than the receiver so the
    # receiver's closing cannot slide the cube out of the holder's clamp during
    # the handover (measured on the smooth C1 trajectory: 10/8 x 9-12 mm close
    # depth gives 64/64 on the pod; a symmetric 8/6 read back as grip_lost_left
    # in ~5% of episodes).
    gripper_forcerange: tuple[float, float] = (-12.0, 12.0)  # bounds the squeeze
    # The receiver's gripper is deliberately softer than the holder's. In the
    # joint hold both grippers press the same pm x faces; the second one to
    # close pushes the cube against the first's clamp, and at equal 8 N force
    # limits the cube shifts ~2 mm, the holder's jaw yields and one of its pads
    # loses contact (grip_lost_left in ~3% of episodes). At 6 N the shift stays
    # inside the contact band and both pads keep pressing. 6 N is still far
    # above the lift requirement (cube weight ~0.7 N, pad friction 3).
    receiver_gripper_forcerange: tuple[float, float] = (-8.0, 8.0)

    # -- gripper geometry (BAKED; grasp width == cube side) -------------------
    gripper_open_q: float = 0.037  # fully open (URDF limit)
    # Pad half-width along the cube face (the pad box's z half-size, vertical
    # for the side grasp). The URDF ships 9.5 mm (19 mm pads); the working E0
    # value is 17.5 mm: a 35 mm band tolerates the residual cube drift under the
    # squeeze. The pad height stays stock (taller pads reach the table/stand).
    pad_face_half: float = 0.0175
    finger_friction: float = 3.0  # slide friction of pads/fingers vs the cube
    # pad/finger-cubelet contact stiffness: MuJoCo averages the two geoms'
    # solref into the contact, so the finger-class geoms must carry the same
    # short time constant as the upgraded cubelets.
    finger_solref: tuple[float, float] = (0.004, 1.0)
    # sharp impedance: full stiffness by ~0.3 mm penetration, dmax near 1.
    finger_solimp: tuple[float, float, float] = (0.95, 0.999, 0.0003)
    # gripper jaw-couple (mimic) equality stiffness.
    couple_solref: tuple[float, float] = (0.005, 1.0)
    # frictional-to-normal constraint impedance ratio: with the default-derived
    # ratio the regularized friction creeps under a below-limit load (~1/impratio);
    # 25 keeps the creep inside the E0 gates.
    solver_impratio: float = 25.0
    cubelet_condim: int = 3  # the cube asset ships frictionless (condim=1)
    cubelet_friction: float = 1.0
    cubelet_solref: tuple[float, float] = (0.004, 1.0)
    cubelet_solimp: tuple[float, float, float] = (0.95, 0.99, 0.001)
    weld_solref: tuple[float, float] = (0.005, 1.0)
    weld_solimp: tuple[float, float, float] = (0.95, 0.99, 0.0001)

    # -- IK (runtime) ---------------------------------------------------------
    # Tolerances follow the autumn scripted expert (IK_POSITION_TOL 3 mm,
    # IK_ANGLE_TOL 8 deg): the folded postures this arm needs are near
    # singularities, so exact 6-D convergence is not achievable and not needed
    # (the pads straddle the cube and the servo tracks the EE target anyway).
    ik_damping: float = 0.08  # lambda^2 floor of the DLS normal equations
    ik_max_iters: int = 150
    ik_step_limit: float = 0.25  # max |dq| (rad) per DLS iteration
    ik_tol_pos: float = 4e-3  # metres (pads straddle the cube; squeeze compensates)
    ik_tol_rot: float = 0.14  # radians (~8 deg)
    # The side-grasp target pose is structurally ~2 mm short along the jaw axis;
    # a ~1.4 deg hand yaw is a legal grasp. Weighting position above rotation
    # makes the DLS trade that yaw for the position instead of stopping ~8 mm
    # short (equal weighting; measured on the Mac).
    ik_pos_weight: float = 1.0
    ik_rot_weight: float = 0.15

    # -- control ---------------------------------------------------------------
    control_dt: float = 0.01  # IK runs at 100 Hz; oracle targets refresh per phase
    settle_steps: int = 250  # 0.5 s settle after reset
    # The joint-space trajectory is C1-continuous across the phase boundaries
    # (Hermite pass-through with zero velocity at holds and direction changes):
    # plain per-phase linear interpolation makes the joint velocity jump from 0
    # to full speed at every one of the 21 boundaries, which reads as a jerk in
    # the demo (measured: 20-38 rad/s^2 acceleration spikes exactly at those
    # times). The joint speed is clamped to keep the pass-through gentle.
    max_joint_speed: float = 1.8  # rad/s, per-joint velocity clamp on the spline
    # the jaws close/open over this ramp instead of jumping to the new command
    # (a step would shake the cube through the stiff pad contact)
    gripper_ramp_s: float = 0.25

    # -- E0 oracle targets (runtime; metres; relative to the cube centre) ------
    # Side grasp: the jaws close on the same pm x face pair from both sides and
    # the TCP sits grasp_offset_y from the cube centre along the arm's base
    # direction; the two arms' contact bands are separated by 2*grasp_offset_y
    # (48 mm at the working 24 mm offset) so the two grippers' pads, which are
    # rotated 45 deg about the jaw axis and project 42 mm along the face, stay
    # 6 mm apart (static measurement). The hand is
    # pitched 45 deg about the jaw axis (which leaves the pad faces parallel to
    # the cube faces): a truly horizontal hand sits exactly on the elbow-fold
    # reach boundary, where the reset yaw jitter pushes the IK short (~5-8 mm
    # residual, ~35% of episodes); at 45 deg the nominal residual is ~1 mm /
    # 0.8 deg and the worst over 256 jittered episodes is ~3.7 mm / 3.3 deg
    # (static measurement on the Mac, 2026-12-13). The orientation is constant
    # in every phase, so the arms still never rotate their wrists.
    grasp_tilt_rad: float = math.radians(45.0)
    grasp_offset_y: float = 0.024
    grasp_z_offset: float = 0.0
    # finger-clearance gap of the closing law: close_q = pitch - clearance
    # (the squeeze force is bounded by `gripper_forcerange`).
    # Commanded jaw-closing depth past the cube faces. A deeper close makes both
    # pads seat even when the receiver's approach pose is a few mm off (IK
    # residual + the cube hanging slightly off-centre after the lift); the jaws
    # stall at the force limit, so the visible penetration stays small.
    close_q_clearance: float = 0.009
    # Per-hand closing depth used by the E1 primitives (same unit and law as
    # `close_q_clearance`, see `close_q`). The defaults keep the E0 gate values;
    # the E1 configuration softens both hands (the E1 grips only stabilise the
    # cube / drive the light layer hinge, so a shallower squeeze keeps the cube
    # from being pinched between the pads).
    holder_close_depth: float = 0.009
    rotator_close_depth: float = 0.009
    # Home = the grasp xy, this far above the grasp pose, same orientation (so
    # the arm never rotates its wrist); the descent and the retreat are vertical.
    home_lift_z: float = 0.090
    descend_segments: int = 3
    # E0 v3 handover: the holder lifts the cube by this much and the receiver
    # takes it in the air at that height, then lowers it back onto the stand.
    # 40 mm is comfortably reachable for both arms (static IK ~1.6 mm / 0.8 deg)
    # and visibly clears the stand.
    lift_height: float = 0.040
    lift_segments: int = 3
    cube_jitter_xy: float = 0.005  # reset jitter: +-5 mm xy
    cube_jitter_yaw_deg: float = 3.0  # reset jitter: +-3 deg yaw

    # -- E0 phase durations (s); each >= 0.2 s so targets stay at ~5 Hz --------
    dur_descend_seg: float = 0.4
    dur_squeeze: float = 0.8
    dur_joint_hold: float = 0.6
    dur_release: float = 0.8
    dur_retreat_seg: float = 0.4
    dur_lift_seg: float = 0.5
    dur_settle: float = 5.0

    # -- E0 success/failure gates (runtime) ------------------------------------
    drop_z_margin: float = 0.012  # cube centre below nominal-margin => dropped
    wander_xy: float = 0.06  # cube centre beyond this from the origin => off table
    success_xy_tol: float = 0.03  # final cube centre within 3 cm of the origin
    success_z_tol: float = 0.01  # final height vs the (lifted) grasp height
    success_speed_tol: float = 0.02  # m/s max cubelet linear speed at the end
    success_wspeed_tol: float = 0.3  # rad/s max cubelet angular speed at the end
    torque_saturation_frac: float = 0.98  # |force| > frac*forcerange => saturated
    drift_tol_mm: float = 2.0  # welded cubelets stay assembled (G1 tolerance)
    # Joint hold: both pad pairs must touch the cube with at least this normal
    # force for at least this many control ticks (20 ticks = 0.2 s).
    joint_hold_min_ticks: int = 20
    grip_contact_min_force: float = 0.5  # N per pad-cube contact

    def __post_init__(self) -> None:
        """Validate the layer-axis selection (only the two generated assets exist)."""
        if tuple(self.layer_axes) not in (LAYER_AXES_Z_ONLY, LAYER_AXES_FULL):
            raise ValueError(
                f"layer_axes must be {LAYER_AXES_Z_ONLY} (committed z-only mechanism) or "
                f"{LAYER_AXES_FULL} (full 3-axis asset), got {tuple(self.layer_axes)!r}"
            )

    @property
    def full_layer_axes(self) -> bool:
        """True when the scene must embed the full 3-axis layer mechanism."""
        return tuple(self.layer_axes) == LAYER_AXES_FULL

    @property
    def gripper_close_q(self) -> float:
        """Closing target for `right_clamp` at the finger-clearance limit.

        The finger bodies ride behind the pads; the pads must press
        `clearance` into each face (force bounded by `gripper_forcerange`).
        """
        return self.close_q(self.close_q_clearance)

    def close_q(self, depth: float) -> float:
        """Commanded `right_clamp` target for a jaw closure of ``depth`` metres.

        ``depth`` is the commanded closing travel past the nominal jaw opening
        at which the pad faces touch the cube faces (``pitch``); the servo
        stalls at the gripper force limit, so the visible pad penetration is
        much smaller than the command. ``depth == cfg.close_q_clearance`` is
        the E0 gate squeeze.
        """
        return BiCubeConfig().pitch - depth

    @property
    def stand_top_z(self) -> float:
        """Top surface of the cube stand (= the cube's bottom face height)."""
        return self.table_top_z + self.stand_height

    @property
    def cube_center_z(self) -> float:
        """Nominal cube centre height at reset (on the stand)."""
        return self.stand_top_z + BiCubeConfig().pitch

    @property
    def table_cube_center_z(self) -> float:
        """Cube centre height when the cube lies directly on the tabletop.

        The cube side equals ``2 * pitch`` and the cube rests on one of its
        faces, so its centre sits ``pitch`` above the tabletop (E1 base scene:
        no stand, the cube lies on the table, see `E1Config`).
        """
        return self.table_top_z + BiCubeConfig().pitch

    def azimuth_rad(self, side: str) -> float:
        """Approach azimuth of one arm in radians (see `left_azimuth_deg`)."""
        return math.radians(self.left_azimuth_deg if side == "left" else self.right_azimuth_deg)
