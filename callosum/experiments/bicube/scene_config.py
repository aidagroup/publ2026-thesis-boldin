"""Configuration for the two-arm scene and the E0 oracle (static hold + handoff).

Everything sim-related for step 2 (scene geometry, arm servo tuning, collision
classes, phase timings, E0 gates) lives here so that `config.py` (the cube's
own tunables from step 0/1) stays untouched. `Scene2Config` may override the
cube's weld/servo parameters for the assembled scene only — the cube asset
files themselves are regenerated with `build_cube2.py` and stay as committed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from callosum.experiments.bicube.config import BiCubeConfig

# Arm prefixes in scene2.xml: `left` is the holder side (base at y = -d),
# `right` is the receiver side (base at y = +d). Roles are fixed in E0; the
# names stay geometric so later steps can swap roles without renaming.
SIDES: tuple[str, str] = ("left", "right")

# Collision classes (contype/conaffinity bit masks). Each class owns exactly one
# bit (contype); `conaffinity` lists the classes it may touch. Pairs absent from
# every conaffinity never generate contacts, which implements the contact map:
# cubelets do not collide with each other; arm geoms do not collide with their
# own arm; fingers collide with the cube, the table/world and the *other* arm;
# finger-finger contact is disabled (a legal grasp approaches the cube from
# opposite sides and never needs it).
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
# z = pad long axis. Pad inner faces sit at site-local x = +-q at opening q.
EE_SITE_POS = (0.000438, -0.119373, -0.000066)


@dataclass(frozen=True)
class Scene2Config:
    """All tunables of the two-arm bicube scene and the E0 gate probes."""

    # -- scene layout ---------------------------------------------------------
    table_top_z: float = 0.05  # height of the tabletop surface
    table_half: tuple[float, float, float] = (0.25, 0.5, 0.025)  # box half-sizes
    arm_dist: float = 0.28  # base distance of each arm from the cube centre
    arm_base_z: float = 0.05  # arms are bolted on the tabletop (== table_top_z)
    # Per-arm approach azimuth (deg, world yaw of the base position from the
    # cube centre): the left arm stays on -y (270, grips the +-x faces), the
    # right arm stands on +x (0, grips the +-y faces) — the adjacent-faces
    # layout. With the diametral +-y placement the two ~200 mm wrist plates
    # overlapped in every handoff configuration (~200 N contacts, measured);
    # at 90 deg azimuth each plate leans over its own face, which is also the
    # layout the E1 layer turn needs (adjacent-face grips).
    left_azimuth_deg: float = 270.0
    right_azimuth_deg: float = 0.0

    # -- servo tuning (both arms) ---------------------------------------------
    # kp sized for gravity-load tracking: the extended arm carries ~3 N*m of
    # gravity torque; kp=40 sagged ~3 cm, kp=1000 holds ~3 mm (the autumn
    # ManiSkill agent used stiffness 1000 / damping 100).
    arm_kp: float = 1000.0  # N*m/rad, position servo stiffness
    arm_kv: float = 30.0  # N*m*s/rad, position servo damping
    # gravity torque of the extended arm is ~5-6 N*m: the autumn ManiSkill
    # agent used force_limit 100; +-30 keeps the servos unsaturated at the
    # working poses while still bounding contact forces.
    arm_forcerange: tuple[float, float] = (-30.0, 30.0)
    joint_armature: float = 0.02  # reflected servo inertia
    joint_damping: float = 0.1
    joint_frictionloss: float = 0.05
    gripper_kp: float = 800.0  # N/m on the right_clamp prismatic joint
    gripper_kv: float = 2.0
    gripper_forcerange: tuple[float, float] = (-8.0, 8.0)  # bounds the squeeze (~4 N per pad)

    # -- gripper geometry (nominal, metres; grasp width == cube side) ----------
    gripper_open_q: float = (
        0.037  # fully open (URDF limit): clears the yawed cube's corners on descent
    )
    # closing law: see `gripper_close_q` (finger-clearance limit; the squeeze
    # force is bounded by `gripper_forcerange`).
    # grasp band on the cube faces: EE target z = cube centre z + offset
    # (negative = lower band: keeps the finger bodies clear of the top face so
    # a deeper close is possible without clipping).
    grasp_z_offset: float = 0.0
    # finger-clearance gap of the closing law: close_q = pitch - clearance
    # (2.14 mm keeps the finger bodies clear at tau = 90; a sweep tunes it).
    close_q_clearance: float = 0.006  # working base: press = k_contact * clearance

    # -- contact/collision parameters -----------------------------------------
    finger_friction: float = 1.5  # slide friction of pads/fingers vs the cube
    # Pad half-width along the cube face (the pad box's z half-size). The URDF
    # ships 9.5 mm (19 mm pads), which grips the side faces on a 7 mm edge
    # strip at offset_y = 31 mm — a +-6 mm cube drift (the holder's lift
    # ratchet) plus yaw jitter eats the strip and the pads slip off (~1.6% of
    # episodes). 17.5 mm half-width (35 mm pads) gives a ~15 mm strip and a
    # ~20 mm drift tolerance. Bigger collision, honest contact, visual mesh
    # untouched.
    pad_face_half: float = 0.0175
    # pad/finger-cubelet contact stiffness: MuJoCo averages the two geoms'
    # solref into the contact (equal priority, solmix 1), so the finger-class
    # geoms must carry the same short time constant as the upgraded cubelets —
    # with the compiler default (0.02, 1) the pair contact stays soft
    # (~0.15 N/mm), the squeeze press collapses to ~0.3 N per pad and the
    # cube slips out of the jaws mid-lift.
    finger_solref: tuple[float, float] = (0.004, 1.0)
    # sharp impedance: full stiffness by ~0.3 mm penetration, dmax near 1 —
    # the squeeze press is k_contact-limited, and a soft impedance would need
    # millimetres of pad penetration (wedge contacts, weak normal force)
    finger_solimp: tuple[float, float, float] = (0.95, 0.999, 0.0003)
    # gripper jaw-couple (mimic) equality stiffness: the compiler default
    # (0.02, 1) lets the slave jaw lag the master by ~0.2 mm under load.
    couple_solref: tuple[float, float] = (0.005, 1.0)
    # frictional-to-normal constraint impedance ratio; MuJoCo's regularized
    # friction creeps under loads well below the cone limit with the default
    # ratio 1 (the cube slides down the pads at ~10 mm/s under a 15 N
    # friction capacity); 10+ makes the friction constraints effectively stick
    # 25: the regularized friction creeps under a below-limit load at a rate
    # ~1/impratio; at the default-derived 10 the cube slid ~11 mm down the
    # receiver's grip over the 6 s lift+settle (z_off gate), at 25 the same
    # hold keeps the creep inside the +-10 mm gate.
    solver_impratio: float = 25.0
    cubelet_condim: int = 3  # the cube asset ships frictionless (condim=1)
    cubelet_friction: float = 1.0
    # pad-cubelet contact stiffness: MuJoCo soft contacts scale stiffness with
    # effective mass, so the light jaws need a short time constant to press
    # with newtons instead of ~0.1 N (see scene_xml cubelet upgrade)
    cubelet_solref: tuple[float, float] = (0.004, 1.0)
    cubelet_solimp: tuple[float, float, float] = (0.95, 0.99, 0.001)
    # welds may need more strength under gravity + grasp loads than in the
    # gravity-free G1 probe; these override the cube XML inside the scene only.
    weld_solref: tuple[float, float] = (0.005, 1.0)
    weld_solimp: tuple[float, float, float] = (0.95, 0.99, 0.0001)

    # -- IK --------------------------------------------------------------------
    # Tolerances follow the autumn scripted expert (IK_POSITION_TOL 3 mm,
    # IK_ANGLE_TOL 8 deg): the folded postures this arm needs are near
    # singularities, so exact 6-D convergence is not achievable and not needed
    # (the pads straddle the cube and the servo tracks the EE target anyway).
    ik_damping: float = 0.08  # lambda^2 floor of the DLS normal equations
    ik_max_iters: int = 100
    ik_step_limit: float = 0.3  # max |dq| (rad) per DLS iteration
    ik_tol_pos: float = 4e-3  # metres (pads straddle the cube; squeeze compensates)
    ik_tol_rot: float = 0.14  # radians (~8 deg)

    # -- control ---------------------------------------------------------------
    control_dt: float = 0.01  # IK runs at 100 Hz; oracle targets refresh per phase
    settle_steps: int = 250  # 0.5 s settle after reset

    # -- E0 oracle targets (metres; relative to the cube centre) ---------------
    grasp_tilt_rad: float = math.radians(
        90.0
    )  # fingers straight down: the finger bodies clear the cube
    # per-arm tilt override for the receiver: at tilt < 90 both grippers'
    # wrist housings lean toward their own bases, which is what lets the two
    # arms dual-grip the cube at y = +-31 mm at all — the housings are ~200 mm
    # tall and their facing edges collide around z ~ +180 mm at tilt 90
    # (~200 N contacts blocked the receiver's approach). The pad press normal
    # stays along the cube face normal for any tilt (the pitch is about world
    # x), so the grasp quality is unchanged; the receiver tilt costs IK
    # reach margin, hence 80, not less.
    receiver_tilt_rad: float | None = None
    grasp_offset_y: float = 0.024  # site offset at grasp (13 mm face strips)
    approach_depth: float = 0.02  # pre-grasp back-off along the finger direction
    lift_height: float = 0.05
    # lift granularity: joint-space interpolation between far-apart IK
    # waypoints arcs the TCP toward the arm's base mid-segment, and the pads'
    # friction ratchets the cube along with it (the receiver dragged its cube
    # +60 mm over a 3-segment 30 mm lift). Short segments keep every arc small.
    lift_segments: int = 6
    home_offset_y: float = 0.13  # site y of the home pose (parked clear of the lift corridor)
    home_lift_z: float = 0.03  # home floats this far above the cube centre height
    cube_jitter_xy: float = 0.005  # reset jitter: +-5 mm xy
    cube_jitter_yaw_deg: float = 3.0  # reset jitter: +-3 deg yaw

    # -- E0 phase durations (s); each >= 0.2 s so targets stay at ~5 Hz --------
    dur_pregrasp: float = 1.4
    dur_approach: float = 0.6
    # hover phase: swing first to a point backed off along the approach axis
    # (at grasp altitude), then pass forward beside the faces with open jaws
    # (a direct low swing home->pregrasp knocks the cube away; an "above the
    # cube" hover is out of this arm's workspace)
    dur_hover: float = 1.2
    hover_backoff: float = 0.05
    dur_squeeze: float = 0.8
    dur_lift: float = 2.0
    dur_receiver_pregrasp: float = 2.0
    dur_release: float = 1.6
    # 6 s: the cube's yaw/tilt rocking in the off-centre grip decays with a
    # time constant of a few seconds; at 4 s ~1% of episodes still exceeded
    # the wspeed gate (0.3 rad/s) at the final measurement.
    dur_settle: float = 6.0

    # -- E0 success/failure gates ----------------------------------------------
    drop_z_margin: float = 0.012  # cube centre below nominal-0.012 => dropped
    wander_xy: float = 0.06  # cube centre beyond this from the origin => off table
    success_xy_tol: float = 0.03  # final cube centre within 3 cm of the origin
    success_z_tol: float = 0.01  # final height vs the (lifted) grasp height
    success_speed_tol: float = 0.02  # m/s max cubelet linear speed at the end
    success_wspeed_tol: float = 0.3  # rad/s max cubelet angular speed at the end
    torque_saturation_frac: float = 0.98  # |force| > frac*forcerange => saturated
    drift_tol_mm: float = 2.0  # welded cubelets stay assembled (G1 tolerance)

    @property
    def gripper_close_q(self) -> float:
        """Closing target for `right_clamp` at the finger-clearance limit.

        The finger bodies ride behind the pads; with the fingers straight down
        (tau = 90 deg) their inner edges reach x_local = q + clearance, so they
        clip the cube's side faces unless q >= pitch - clearance. Closing to
        that limit presses each pad `clearance` into the face (force bounded by
        `gripper_forcerange`); `grasp_z_offset` can lower the band to buy a
        deeper close.
        """
        return BiCubeConfig().pitch - self.close_q_clearance

    def tilt_for(self, side: str) -> float:
        """Grasp tilt of one arm (the receiver may lean out per `receiver_tilt_rad`)."""
        if side == "right" and self.receiver_tilt_rad is not None:
            return self.receiver_tilt_rad
        return self.grasp_tilt_rad

    def azimuth_rad(self, side: str) -> float:
        """Approach azimuth of one arm in radians (see `left_azimuth_deg`)."""
        return math.radians(self.left_azimuth_deg if side == "left" else self.right_azimuth_deg)
