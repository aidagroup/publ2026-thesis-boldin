"""Two-arm bicube environment over the assembled scene MJCF (E0 v3 harness).

`TwoArmCubeEnv` compiles the committed `assets/scene2.xml`, resets both arms to
their home poses and the (jittered) cube onto its stand, then executes an
oracle plan: each phase's boundary EE targets are solved with the
damped-least-squares IK of `ik.py` once per phase, and execution interpolates
in JOINT space between the boundary solutions (Cartesian per-tick IK fails on
straight-line paths that cross unreachable (position x orientation) sets;
joint-space interpolation cannot leave the reachable set). A phase target that
is identical to the previous one (position + quaternion + gripper) is not
re-solved: the arm holds its current joints, which is what keeps a parked arm
perfectly still through the other arm's descend/squeeze/hold phases.

E0 v3 accounting: after every control tick the env counts the pads that press a
cubelet with at least `cfg.grip_contact_min_force` (6D contact force from
`mj_contactForce`), accumulates `joint_hold_ticks` while BOTH pad pairs press
the cube, and polices the latched grips (`grip_lost_<side>` after a short grace
while a latched arm has no proper two-pad grip). Phase-end checks and the final
success gates implement the E0 v3 contract (`oracle.py`).

mujoco is imported lazily inside `__init__` so that the module (and the pure
oracle/logic tests) stay importable in CI, which installs only the dev extra.
"""

from __future__ import annotations

import math
import pathlib
from dataclasses import dataclass, field

import numpy as np

from callosum.experiments.bicube import ik, logic, oracle
from callosum.experiments.bicube.config import BiCubeConfig
from callosum.experiments.bicube.scene_config import (
    CONT_CUBE,
    CONT_LEFT_ARM,
    CONT_LEFT_FINGER,
    CONT_RIGHT_ARM,
    CONT_RIGHT_FINGER,
    SIDES,
    Scene2Config,
)
from callosum.experiments.bicube.scene_xml import default_scene_path

# A latched grip may stay below the contact-force threshold for this many
# control ticks (0.1 s at the 100 Hz control rate) before the episode hard-fails
# with `grip_lost_<side>`; the grace absorbs solver noise while the pads are
# still mechanically holding the cube.
GRIP_LOST_GRACE_TICKS = 10


def smoothstep(u: float) -> float:
    """C1 easing of the unit interval (0 -> 0, 1 -> 1, zero end velocities)."""
    u = min(1.0, max(0.0, u))
    return u * u * (3.0 - 2.0 * u)


def boundary_velocities(
    boundaries: list[np.ndarray], times: list[float], max_speed: float
) -> list[np.ndarray]:
    """Joint velocities at the phase boundaries for a C1 Hermite trajectory.

    A boundary velocity is zero when either adjacent segment has (almost) no
    displacement for that joint (a hold: arrive at rest / leave from rest) or
    when the motion reverses direction there (corner). Otherwise it is the mean
    of the two segment slopes, which makes the joint pass through the boundary
    without a velocity jump (plain linear interpolation jumps 0 -> full speed at
    every phase start, which is the jerk visible in the demo). The result is
    clamped to ``max_speed`` per joint.
    """
    n = len(boundaries)
    if len(times) != n:
        raise ValueError("boundaries and times must have the same length")
    velocities = [np.zeros_like(boundaries[0]) for _ in range(n)]
    for i in range(1, n - 1):
        dt_prev = times[i] - times[i - 1]
        dt_next = times[i + 1] - times[i]
        if dt_prev <= 0.0 or dt_next <= 0.0:
            continue
        prev_seg = boundaries[i] - boundaries[i - 1]
        next_seg = boundaries[i + 1] - boundaries[i]
        v = np.zeros_like(boundaries[i])
        moving_prev = np.abs(prev_seg) > 1e-9
        moving_next = np.abs(next_seg) > 1e-9
        same_dir = (prev_seg * next_seg) > 0.0
        mask = moving_prev & moving_next & same_dir  # pass through
        v[mask] = 0.5 * (prev_seg[mask] / dt_prev + next_seg[mask] / dt_next)
        velocities[i] = np.clip(v, -max_speed, max_speed)
    return velocities


def hermite(
    q0: np.ndarray, q1: np.ndarray, v0: np.ndarray, v1: np.ndarray, dt: float, u: float
) -> np.ndarray:
    """Cubic Hermite position for the interval [q0, q1] with end velocities."""
    u2 = u * u
    u3 = u2 * u
    h00 = 2.0 * u3 - 3.0 * u2 + 1.0
    h10 = u3 - 2.0 * u2 + u
    h01 = -2.0 * u3 + 3.0 * u2
    h11 = u3 - u2
    return h00 * q0 + h10 * dt * v0 + h01 * q1 + h11 * dt * v1


@dataclass
class _HoldState:
    """Per-episode simultaneous-hold accounting and latched grip checks."""

    # a side latches once its phase-end grip check has passed (and unlatches
    # when the holder deliberately opens to hand the cube over)
    latched: dict[str, bool] = field(default_factory=lambda: {side: False for side in SIDES})
    # consecutive control ticks on which a latched side had no two-pad grip
    lost_ticks: dict[str, int] = field(default_factory=lambda: {side: 0 for side in SIDES})
    # control ticks on which BOTH pad pairs pressed the cube hard enough
    joint_hold_ticks: int = 0
    # the holder deliberately released the cube (set at CHECK_HOLDER_RELEASED);
    # after that any renewed holder-cube contact hard-fails the episode
    holder_released: bool = False
    recontact_ticks: int = 0


@dataclass
class EpisodeResult:
    """Outcome and metrics of one executed episode."""

    success: bool
    reason: str  # "" on success, else the failure label
    phase: str  # phase where the episode stopped
    steps: int
    cube_center: np.ndarray
    pads_on_cube: int
    max_cubelet_speed: float
    max_cubelet_wspeed: float
    weld_drift_mm: float
    violations: list[str]
    # E0 v3 additions (defaulted so existing positional constructions keep working)
    joint_hold_ticks: int = 0
    holder_pads_final: int = 0
    receiver_pads_final: int = 0
    # Unified-scene additions (defaulted: the E0 v3 result fields, smoke rows and
    # gate JSON are unchanged; the E0-table primitive reports the cube rotation
    # drift and the pad count of its receiver grip check)
    cube_rotation_deg: float = 0.0
    max_cube_rotation_deg: float = 0.0
    receiver_grip_pads: int = 0
    forbidden_contact: str | None = None


class TwoArmCubeEnv:
    """Single-world MuJoCo env for the E0 simultaneous-hold-and-handoff task."""

    def __init__(
        self, cfg: Scene2Config | None = None, xml_path: str | pathlib.Path | None = None
    ) -> None:
        import mujoco  # lazy: keeps CI (dev extra only) clean

        self._mj = mujoco
        self.cfg = cfg if cfg is not None else Scene2Config()
        self.xml_path = pathlib.Path(xml_path) if xml_path else default_scene_path()
        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self._pitch = BiCubeConfig().pitch  # cube half-side
        # the cube sits on its stand: its centre is cfg.cube_center_z above the
        # table (the stand brings it to the arms' shoulder height)
        self._cube_center_nominal = np.array([0.0, 0.0, self.cfg.cube_center_z])
        self._nominal = logic.nominal_positions(self._pitch)
        self._hold = _HoldState()

        def obj_id(obj, name: str) -> int:
            jid = int(mujoco.mj_name2id(m, obj, name))
            if jid < 0:
                raise ValueError(f"{self.xml_path}: object {name!r} not found")
            return jid

        self._cube_root = obj_id(mujoco.mjtObj.mjOBJ_BODY, logic.ROOT_BODY)
        self._cubelet_geoms = {
            n: obj_id(mujoco.mjtObj.mjOBJ_GEOM, logic.geom_name(n)) for n in logic.cubelet_names()
        }
        self._cubelet_bodies = {
            n: obj_id(mujoco.mjtObj.mjOBJ_BODY, n) for n in logic.cubelet_names()
        }
        self._pad_geoms = {
            s: [
                obj_id(mujoco.mjtObj.mjOBJ_GEOM, f"{s}_clamp_1_pad"),
                obj_id(mujoco.mjtObj.mjOBJ_GEOM, f"{s}_clamp_2_pad"),
            ]
            for s in SIDES
        }
        self._gripper_act = {
            s: obj_id(mujoco.mjtObj.mjOBJ_ACTUATOR, f"{s}_right_clamp") for s in SIDES
        }
        # arm actuators: (side, arm joint index) -> actuator id; ctrl = joint target
        self._arm_act: dict[tuple[str, int], int] = {}
        for side in SIDES:
            for j, name in enumerate(ik.ARM_JOINT_NAMES):
                self._arm_act[(side, j)] = obj_id(mujoco.mjtObj.mjOBJ_ACTUATOR, f"{side}_{name}")
        # actuator id -> joint qpos address (for writing ctrl targets)
        self._act_qadr = {
            aid: int(m.jnt_qposadr[int(m.actuator_trnid[aid, 0])]) for aid in self._arm_act.values()
        }
        self.iks = {
            s: ik.ArmIK(
                m,
                s,
                damping=self.cfg.ik_damping,
                max_iters=self.cfg.ik_max_iters,
                step_limit=self.cfg.ik_step_limit,
                tol_pos=self.cfg.ik_tol_pos,
                tol_rot=self.cfg.ik_tol_rot,
                pos_weight=self.cfg.ik_pos_weight,
                rot_weight=self.cfg.ik_rot_weight,
            )
            for s in SIDES
        }
        self._home_q = self._solve_homes()
        self.reset(seed=0)

    # -- construction helpers --------------------------------------------------

    # Generic folded-arm posture: the E0 v3 side grasp at shoulder height folds
    # the arm; this seed is a proven basin for the folded working range and is
    # only a fallback (the analytic seed and the warm/home seeds come first).
    _KEYFRAME_SEED = np.array([-0.055, -0.90, 1.20, -1.52, 0.045])

    def _clipped_seed(
        self, solver: ik.ArmIK, base: np.ndarray, scale: float, rng: np.random.Generator
    ) -> np.ndarray:
        """Gaussian jitter around ``base``, clipped to the joint limits."""
        return np.clip(
            base + rng.normal(0.0, scale, len(solver.jnt_range)),
            solver.jnt_range[:, 0],
            solver.jnt_range[:, 1],
        )

    def _seed_fallbacks(self, side: str, warm: np.ndarray) -> list[np.ndarray]:
        """Seed ladder for one IK solve: home, keyframe jitter, uniform draws.

        E0 v3 works in folded side-grasp postures, so the ladder is warm (the
        caller's current joints), home-biased and then broad: the analytic seed
        and the warm start are tried before these, and the budget is generous
        because the posture sits near a fold where random restarts rarely land
        and the boundary poses are near-singular.
        """
        solver = self.iks[side]
        rng = np.random.default_rng(int(abs(float(warm[solver.qpos_adr[1]])) * 1e6) + 17)
        seeds = [self._home_q[side]]
        # warm home/grasp basins: jitter around the solved home pose
        seeds += [self._clipped_seed(solver, self._home_q[side], 0.3, rng) for _ in range(40)]
        seeds += [self._clipped_seed(solver, self._KEYFRAME_SEED, 0.5, rng) for _ in range(90)]
        seeds += [rng.uniform(solver.jnt_range[:, 0], solver.jnt_range[:, 1]) for _ in range(20)]
        return seeds

    def _solve_homes(self) -> dict[str, np.ndarray]:
        """Solve the home pose of each arm once, with a generous seed budget.

        Home is the grasp pose raised by ``cfg.home_lift_z`` with the grasp
        orientation (no wrist rotation anywhere in E0 v3), so the posture sits
        close to the folded side grasp; the seed ladder has to be wide. The home
        solve is warm-chained from the grasp solve: the grasp pose is reachable
        (statically verified) and home is only 9 cm above it, so its joints are
        a far better seed than any random draw.
        """
        homes: dict[str, np.ndarray] = {}
        cube = oracle.CubePose(tuple(float(v) for v in self._cube_center_nominal), 0.0)
        q_template = np.zeros(self.model.nq)
        for side in SIDES:
            solver = self.iks[side]
            rng = np.random.default_rng(20261213)
            extra = [self._clipped_seed(solver, self._KEYFRAME_SEED, 0.5, rng) for _ in range(40)]
            extra += [
                rng.uniform(solver.jnt_range[:, 0], solver.jnt_range[:, 1]) for _ in range(120)
            ]
            grasp = oracle.grasp_target(cube, side, self.cfg)
            ok, q_grasp, ep, er = solver.solve_with_seeds(
                np.asarray(grasp.pos), np.asarray(grasp.quat), q_template, extra
            )
            if not ok:
                raise RuntimeError(
                    f"grasp pose of the {side} arm is unreachable (ep={1000 * ep:.1f} mm, "
                    f"er={np.degrees(er):.1f} deg); adjust scene_config grasp targets"
                )
            target = oracle.home_target(side, cube, self.cfg)
            warm = np.array(q_template)
            warm[solver.qpos_adr] = q_grasp
            home_seeds = [
                q_grasp,
                *[self._clipped_seed(solver, q_grasp, 0.3, rng) for _ in range(40)],
                *[self._clipped_seed(solver, self._KEYFRAME_SEED, 0.5, rng) for _ in range(40)],
                *[rng.uniform(solver.jnt_range[:, 0], solver.jnt_range[:, 1]) for _ in range(80)],
            ]
            ok, q, ep, er = solver.solve_with_seeds(
                np.asarray(target.pos), np.asarray(target.quat), warm, home_seeds
            )
            if not ok:
                raise RuntimeError(
                    f"home pose of the {side} arm is unreachable (ep={1000 * ep:.1f} mm, "
                    f"er={np.degrees(er):.1f} deg); adjust scene_config home/grasp targets"
                )
            homes[side] = q
        return homes

    def _home_targets(self, cube: oracle.CubePose) -> dict[str, oracle.ArmTarget]:
        """Open-jaws parked pose of both arms at the start of the episode.

        E0 parks each arm directly above its grasp: the EE target of
        :func:`oracle.home_target` (same xy and orientation as the grasp, raised
        by ``cfg.home_lift_z``). The E0-table primitive overrides this because its
        receiver starts above the *airborne* cube and both homes are canonical
        (independent of the reset jitter).
        """
        return {side: oracle.home_target(side, cube, self.cfg) for side in SIDES}

    # -- reset -----------------------------------------------------------------

    def reset(self, seed: int | None = None) -> oracle.CubePose:
        """Reset arms to home, place the jittered cube on the stand, settle."""
        cfg = self.cfg
        rng = np.random.default_rng(seed)
        jitter = rng.uniform(-cfg.cube_jitter_xy, cfg.cube_jitter_xy, size=2)
        yaw = math.radians(rng.uniform(-cfg.cube_jitter_yaw_deg, cfg.cube_jitter_yaw_deg))
        self._mj.mj_resetData(self.model, self.data)
        center = self._cube_center_nominal + np.array([jitter[0], jitter[1], 0.0])
        yaw_quat = logic.quat_about_axis("z", yaw)
        root_jnt = int(self.model.body_jntadr[self._cube_root])
        qadr = int(self.model.jnt_qposadr[root_jnt])
        self.data.qpos[qadr : qadr + 3] = center
        self.data.qpos[qadr + 3 : qadr + 7] = yaw_quat
        # cubelets: nominal positions rotated with the cube (weld relposes stay nominal)
        for name, body in self._cubelet_bodies.items():
            jadr = int(self.model.jnt_qposadr[int(self.model.body_jntadr[body])])
            pos = center + logic.quat_rotate(yaw_quat, self._nominal[name])
            self.data.qpos[jadr : jadr + 3] = pos
            self.data.qpos[jadr + 3 : jadr + 7] = yaw_quat
        # arms: home poses, jaws open, ctrl targets consistent with qpos
        for side in SIDES:
            self.data.qpos[self.iks[side].qpos_adr] = self._home_q[side]
            for j, name in enumerate(ik.ARM_JOINT_NAMES):
                self.data.ctrl[self._arm_act[(side, j)]] = self._home_q[side][j]
            self.data.ctrl[self._gripper_act[side]] = cfg.gripper_open_q
            for jname, sign in (("right_clamp", 1.0), ("left_clamp", -1.0)):
                jid = self._mj.mj_name2id(
                    self.model, self._mj.mjtObj.mjOBJ_JOINT, f"{side}_{jname}"
                )
                self.data.qpos[int(self.model.jnt_qposadr[jid])] = sign * cfg.gripper_open_q
        self._settle()
        return oracle.CubePose(tuple(float(v) for v in center), float(yaw))

    def _settle(self) -> None:
        for _ in range(self.cfg.settle_steps):
            self._mj.mj_step(self.model, self.data)

    # -- measurements ----------------------------------------------------------

    def cube_center(self) -> np.ndarray:
        """Cube root body origin (the cube centre) in world coordinates."""
        return np.asarray(self.data.xpos[self._cube_root], dtype=float).copy()

    def cubelet_speeds(self) -> tuple[float, float]:
        """Max cubelet linear/angular speeds (freejoint qvel slices)."""
        v_max = w_max = 0.0
        for body in self._cubelet_bodies.values():
            vadr = int(self.model.jnt_dofadr[int(self.model.body_jntadr[body])])
            v_max = max(v_max, float(np.abs(self.data.qvel[vadr : vadr + 3]).max()))
            w_max = max(w_max, float(np.abs(self.data.qvel[vadr + 3 : vadr + 6]).max()))
        return v_max, w_max

    def weld_drift_mm(self) -> float:
        """Max cubelet deviation (mm) from its nominal pose in the root frame."""
        root_pos = self.data.xpos[self._cube_root]
        root_mat = self.data.xmat[self._cube_root].reshape(3, 3)
        worst = 0.0
        for name, gid in self._cubelet_geoms.items():
            pos = root_mat.T @ (self.data.geom_xpos[gid] - root_pos)
            worst = max(worst, float(np.linalg.norm(pos - self._nominal[name])))
        return 1000.0 * worst

    def pads_on_cube(self, side: str, min_force: float = 0.0) -> int:
        """Number of the side's pads pressing a cubelet with >= ``min_force`` N.

        The normal force is the first component of the 6D contact force returned
        by ``mj_contactForce`` (force:torque in the contact frame, x = normal);
        its absolute value makes the sign convention irrelevant. ``min_force=0``
        accepts any touching contact. Force values are only meaningful after a
        constraint solve (``mj_step``/``mj_forward``): in a kinematics-only
        state the forces are zero, so static probes must use ``min_force=0``.
        """
        count = 0
        force = np.zeros(6)
        for pad in self._pad_geoms[side]:
            for i in range(self.data.ncon):
                con = self.data.contact[i]
                other = -1
                if con.geom1 == pad:
                    other = int(con.geom2)
                elif con.geom2 == pad:
                    other = int(con.geom1)
                if other < 0 or int(self.model.geom_contype[other]) != CONT_CUBE:
                    continue
                self._mj.mj_contactForce(self.model, self.data, i, force)
                if abs(float(force[0])) >= min_force:
                    count += 1
                    break
        return count

    def is_finite(self) -> bool:
        """True while qpos/qvel/ctrl contain no NaN/inf."""
        return bool(
            np.isfinite(self.data.qpos).all()
            and np.isfinite(self.data.qvel).all()
            and np.isfinite(self.data.ctrl).all()
        )

    def forbidden_contact_pair(self) -> str | None:
        """Description of the first contact violating the E0 rules, if any."""
        left_arm = CONT_LEFT_ARM | CONT_LEFT_FINGER
        right_arm = CONT_RIGHT_ARM | CONT_RIGHT_FINGER
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            t1 = int(self.model.geom_contype[con.geom1])
            t2 = int(self.model.geom_contype[con.geom2])
            if t1 == CONT_CUBE and t2 == CONT_CUBE:
                return "cubelet-cubelet"
            # Cross-arm contact is forbidden outright: the contact masks make
            # finger-finger pairs ungeneratable, so no exemption is needed.
            cross = (t1 & left_arm and t2 & right_arm) or (t2 & left_arm and t1 & right_arm)
            if cross:
                n1 = self._mj.mj_id2name(self.model, self._mj.mjtObj.mjOBJ_GEOM, con.geom1)
                n2 = self._mj.mj_id2name(self.model, self._mj.mjtObj.mjOBJ_GEOM, con.geom2)
                return f"{n1} x {n2}"
        return None

    def forbidden_contact(self) -> bool:
        """True when a contact violates the E0 contact rules."""
        return self.forbidden_contact_pair() is not None

    def torques_saturated(self) -> bool:
        """True when any arm actuator force sits near its forcerange bound."""
        frac = self.cfg.torque_saturation_frac
        for aid in self._arm_act.values():
            lo, hi = self.model.actuator_forcerange[aid]
            f = float(self.data.actuator_force[aid])
            if f <= frac * lo or f >= frac * hi:
                return True
        return False

    # -- hold accounting -------------------------------------------------------

    def _update_hold(self) -> None:
        """Advance the simultaneous-hold counter and the latched grip checks.

        Called after every control tick (``steps_per_tick`` physics steps). A
        tick counts towards ``joint_hold_ticks`` when BOTH arms have at least
        two pads pressing the cube with the required normal force. A latched
        side that loses its two-pad grip starts a countdown; the hard-fail is
        raised by `_hard_fail` after `GRIP_LOST_GRACE_TICKS`.
        """
        force = self.cfg.grip_contact_min_force
        left = self.pads_on_cube("left", force)
        right = self.pads_on_cube("right", force)
        if left >= 2 and right >= 2:
            self._hold.joint_hold_ticks += 1
        for side, count in (("left", left), ("right", right)):
            if not self._hold.latched[side]:
                continue
            self._hold.lost_ticks[side] = 0 if count >= 2 else self._hold.lost_ticks[side] + 1
        if self._hold.holder_released:
            touching = self.pads_on_cube("left", 0.0) > 0
            self._hold.recontact_ticks = self._hold.recontact_ticks + 1 if touching else 0

    def _latch_phase_check(self, ph: oracle.Phase) -> None:
        """Latch the grips whose phase-end check just passed."""
        if ph.check == oracle.CHECK_HOLDER_GRIP:
            self._hold.latched["left"] = True
        elif ph.check == oracle.CHECK_RECEIVER_GRIP:
            self._hold.latched["right"] = True
        elif ph.check == oracle.CHECK_JOINT_HOLD:
            self._hold.latched["left"] = True
            self._hold.latched["right"] = True
        elif ph.check == oracle.CHECK_HOLDER_RELEASED:
            self._hold.holder_released = True

    # -- execution ---------------------------------------------------------------

    def run_episode(self, plan: list[oracle.Phase], seed: int | None = None) -> EpisodeResult:
        """Execute an oracle plan; returns the episode outcome and metrics.

        Pass 1 solves the phase-boundary joint targets with IK once per phase
        (a target that equals the previous one keeps the current joints, so a
        parked arm costs no solve). Pass 2 executes a C1-continuous joint-space
        trajectory through those boundaries (see :func:`boundary_velocities`):
        the velocity is continuous everywhere, zero at holds and direction
        changes, and clamped to ``cfg.max_joint_speed``; the gripper commands
        ramp with :func:`smoothstep` over ``cfg.gripper_ramp_s`` instead of
        stepping. Joint-space interpolation (rather than per-tick Cartesian IK)
        cannot leave the reachable set on straight-line paths. Every control
        tick updates the simultaneous-hold counter and the latched grip checks
        before the always-on failure conditions are evaluated.
        """
        cfg = self.cfg
        cube = self.reset(seed=seed)
        homes = self._home_targets(cube)
        self._hold = _HoldState()
        steps_per_tick = max(1, round(cfg.control_dt / self.model.opt.timestep))
        steps = 0
        nominal_z = float(self._cube_center_nominal[2])
        open_q = 0.5 * (cfg.gripper_open_q + cfg.gripper_close_q)

        result = EpisodeResult(
            success=False,
            reason="unfinished",
            phase="",
            steps=0,
            cube_center=self.cube_center(),
            pads_on_cube=0,
            max_cubelet_speed=0.0,
            max_cubelet_wspeed=0.0,
            weld_drift_mm=0.0,
            violations=[],
        )

        # ---- pass 1: phase-boundary joint targets (warm-chained IK) ---------
        boundaries: list[dict[str, np.ndarray]] = [
            {side: np.array(self._home_q[side], dtype=float) for side in SIDES}
        ]
        prev_cmd: dict[str, oracle.ArmTarget] = dict(homes)
        phase_ticks: list[int] = []
        releases: list[tuple[str, ...]] = []
        gripper_targets: list[dict[str, float]] = []
        for ph in plan:
            releases.append(
                tuple(
                    side
                    for side in SIDES
                    if prev_cmd[side].gripper_q <= open_q < ph.side_cmds[side].gripper_q
                )
            )
            tgt_q = {side: boundaries[-1][side].copy() for side in SIDES}
            for side in SIDES:
                tgt = ph.side_cmds[side]
                if prev_cmd[side] == tgt:
                    continue  # parked arm: hold the current joints
                warm = np.array(self.data.qpos, dtype=float)
                warm[self.iks[side].qpos_adr] = boundaries[-1][side]
                ok, q_sol, _, _ = self.iks[side].solve_with_seeds(
                    np.asarray(tgt.pos),
                    np.asarray(tgt.quat),
                    warm,
                    self._seed_fallbacks(side, warm),
                )
                if not ok:
                    return self._finish(result, False, f"ik_{side}", ph.name, steps)
                tgt_q[side] = np.array(q_sol, dtype=float)
            boundaries.append(tgt_q)
            phase_ticks.append(max(1, round(ph.duration_s / cfg.control_dt)))
            gripper_targets.append({side: float(ph.side_cmds[side].gripper_q) for side in SIDES})
            prev_cmd = {side: ph.side_cmds[side] for side in SIDES}

        times = [0.0]
        for n_ticks in phase_ticks:
            times.append(times[-1] + n_ticks * cfg.control_dt)
        velocities = {
            side: boundary_velocities([b[side] for b in boundaries], times, cfg.max_joint_speed)
            for side in SIDES
        }
        boundary_q = {side: [b[side] for b in boundaries] for side in SIDES}

        # ---- pass 2: execute the smooth trajectory ---------------------------
        gripper_start = {side: float(homes[side].gripper_q) for side in SIDES}
        gripper_cmd = dict(gripper_start)
        for i, ph in enumerate(plan):
            for side in releases[i]:  # deliberate release: stop policing the grip
                self._hold.latched[side] = False
            n_ticks = phase_ticks[i]
            dt_ph = times[i + 1] - times[i]
            q0 = {side: boundary_q[side][i] for side in SIDES}
            q1 = {side: boundary_q[side][i + 1] for side in SIDES}
            v0 = {side: velocities[side][i] for side in SIDES}
            v1 = {side: velocities[side][i + 1] for side in SIDES}
            for k in range(n_ticks):
                u = (k + 1) / n_ticks
                ramp = min(1.0, (k + 1) * cfg.control_dt / max(cfg.gripper_ramp_s, 1e-6))
                ease = smoothstep(ramp)
                for side in SIDES:
                    q = hermite(q0[side], q1[side], v0[side], v1[side], dt_ph, u)
                    for j, name in enumerate(ik.ARM_JOINT_NAMES):
                        self.data.ctrl[self._arm_act[(side, j)]] = float(q[j])
                    g_tgt = gripper_targets[i][side]
                    gripper_cmd[side] = gripper_start[side] + ease * (g_tgt - gripper_start[side])
                    self.data.ctrl[self._gripper_act[side]] = float(gripper_cmd[side])
                for _ in range(steps_per_tick):
                    self._mj.mj_step(self.model, self.data)
                steps += steps_per_tick
                self._update_hold()
                early = self._hard_fail(ph.name, steps, nominal_z)
                if early is not None:
                    return early
            # phase-end predicate and latch bookkeeping
            fail = self._phase_check(ph, nominal_z)
            if fail is not None:
                return self._finish(result, False, fail, ph.name, steps)
            self._latch_phase_check(ph)
            gripper_start = {
                side: gripper_start[side]
                + smoothstep(1.0) * (gripper_targets[i][side] - gripper_start[side])
                for side in SIDES
            }

        # final gates
        ok, violations = self._final_gates(nominal_z)
        result.violations = violations
        return self._finish(result, ok, "" if ok else "gates", plan[-1].name, steps)

    def _final_gates(self, nominal_z: float) -> tuple[bool, list[str]]:
        """E0 v3 final success gates (see `oracle.final_success`).

        Extracted from :meth:`run_episode` so a primitive on the unified scene can
        replace the end-of-episode contract without copying the executor.
        """
        cfg = self.cfg
        v, w = self.cubelet_speeds()
        force = cfg.grip_contact_min_force
        return oracle.final_success(
            holder_pads_touching_cube=self.pads_on_cube("left", force),
            receiver_pads_touching_cube=self.pads_on_cube("right", force),
            joint_hold_ticks=self._hold.joint_hold_ticks,
            cube_center=self.cube_center(),
            nominal_center_z=nominal_z,
            cubelet_speed=v,
            cubelet_wspeed=w,
            finite=self.is_finite(),
            torques_saturated=self.torques_saturated(),
            forbidden_contacts=self.forbidden_contact(),
            weld_drift_mm=self.weld_drift_mm(),
            cfg=cfg,
        )

    def _hard_fail(self, phase_name: str, steps: int, nominal_z: float) -> EpisodeResult | None:
        """Always-on failure conditions, checked every control tick."""
        cfg = self.cfg
        result = EpisodeResult(
            False, "", phase_name, steps, self.cube_center(), 0, 0.0, 0.0, 0.0, []
        )
        if not self.is_finite():
            return self._finish(result, False, "nonfinite", phase_name, steps)
        c = self.cube_center()
        if c[2] < nominal_z - cfg.drop_z_margin:
            return self._finish(result, False, "dropped", phase_name, steps)
        if float(np.linalg.norm(c[:2])) > cfg.wander_xy:
            return self._finish(result, False, "off_table", phase_name, steps)
        if self.forbidden_contact():
            pair = self.forbidden_contact_pair()
            return self._finish(result, False, f"forbidden_contact:{pair}", phase_name, steps)
        for side in SIDES:
            if self._hold.latched[side] and self._hold.lost_ticks[side] >= GRIP_LOST_GRACE_TICKS:
                return self._finish(result, False, f"grip_lost_{side}", phase_name, steps)
        if self._hold.holder_released and self._hold.recontact_ticks >= GRIP_LOST_GRACE_TICKS:
            return self._finish(result, False, "holder_recontact", phase_name, steps)
        return None

    def _phase_check(self, ph: oracle.Phase, nominal_z: float) -> str | None:
        """Evaluate the phase-end predicate; return a failure label or None."""
        cfg = self.cfg
        lift = cfg.lift_height
        if ph.check == oracle.CHECK_HOLDER_GRIP:
            if self.pads_on_cube("left") < 2:
                return "holder_grip_failed"
        elif ph.check == oracle.CHECK_RECEIVER_GRIP:
            if self.pads_on_cube("right") < 2:
                return "receiver_grip_failed"
        elif ph.check == oracle.CHECK_JOINT_HOLD:
            if (
                self.pads_on_cube("left") < 2
                or self.pads_on_cube("right") < 2
                or self._hold.joint_hold_ticks <= 0
            ):
                return "joint_hold_failed"
        elif ph.check == oracle.CHECK_HOLDER_LIFTED:
            if self.cube_center()[2] < nominal_z + 0.5 * lift or self.pads_on_cube("left") < 2:
                return "holder_lift_failed"
        elif ph.check == oracle.CHECK_HOLDER_RELEASED:
            if (
                self.pads_on_cube("left") > 0
                or self.pads_on_cube("right") < 2
                or self.cube_center()[2] < nominal_z + 0.5 * lift
            ):
                return "holder_release_failed"
        elif ph.check == oracle.CHECK_PLACED and (
            abs(self.cube_center()[2] - nominal_z) > cfg.success_z_tol
            or self.pads_on_cube("right") < 2
        ):
            return "place_failed"
        return None

    def _finish(
        self, result: EpisodeResult, success: bool, reason: str, phase: str, steps: int
    ) -> EpisodeResult:
        """Fill the measurement fields and return the episode result."""
        force = self.cfg.grip_contact_min_force
        v, w = self.cubelet_speeds()
        result.success = success
        result.reason = reason
        result.phase = phase
        result.steps = steps
        result.cube_center = self.cube_center()
        result.pads_on_cube = self.pads_on_cube("right")
        result.max_cubelet_speed = v
        result.max_cubelet_wspeed = w
        result.weld_drift_mm = self.weld_drift_mm()
        result.joint_hold_ticks = self._hold.joint_hold_ticks
        result.holder_pads_final = self.pads_on_cube("left", force)
        result.receiver_pads_final = self.pads_on_cube("right", force)
        result.forbidden_contact = self.forbidden_contact_pair()
        return result
