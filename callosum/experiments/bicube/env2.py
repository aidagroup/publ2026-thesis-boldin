"""Two-arm bicube environment over the assembled scene MJCF (E0 harness).

`TwoArmCubeEnv` compiles the committed `assets/scene2.xml`, resets both arms
to their home poses and the (jittered) cube onto the table, then executes an
oracle plan: each phase's boundary EE targets are solved with the
damped-least-squares IK of `ik.py` once per phase, and execution interpolates
in JOINT space between the boundary solutions (Cartesian per-tick IK fails on
straight-line paths that cross unreachable (position x orientation) sets;
joint-space interpolation cannot leave the reachable set). Phase-end checks
and the final success gates implement the E0 contract (`oracle.py`).

mujoco is imported lazily inside `__init__` so that the module (and the pure
oracle/logic tests) stay importable in CI, which installs only the dev extra.
"""

from __future__ import annotations

import math
import pathlib
from dataclasses import dataclass

import numpy as np

from callosum.experiments.bicube import ik, logic, oracle
from callosum.experiments.bicube.config import BiCubeConfig
from callosum.experiments.bicube.scene_config import (
    CONT_CUBE,
    CONT_LEFT_ARM,
    CONT_LEFT_FINGER,
    CONT_RIGHT_ARM,
    CONT_RIGHT_FINGER,
    Scene2Config,
)
from callosum.experiments.bicube.scene_xml import default_scene_path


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


class TwoArmCubeEnv:
    """Single-world MuJoCo env for the E0 static-hold-and-handoff task."""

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
        self._cube_center_nominal = np.array([0.0, 0.0, self.cfg.table_top_z + self._pitch])
        self._nominal = logic.nominal_positions(self._pitch)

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
            for s in ("left", "right")
        }
        self._gripper_act = {
            s: obj_id(mujoco.mjtObj.mjOBJ_ACTUATOR, f"{s}_right_clamp") for s in ("left", "right")
        }
        # arm actuators: (side, arm joint index) -> actuator id; ctrl = joint target
        self._arm_act: dict[tuple[str, int], int] = {}
        for side in ("left", "right"):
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
            )
            for s in ("left", "right")
        }
        self._home_q = self._solve_homes()
        self.reset(seed=0)

    # -- construction helpers --------------------------------------------------

    # a proven low-reach posture: seeds near it cover the working IK basins
    _KEYFRAME_SEED = np.array([-0.055, -0.90, 1.20, -1.52, 0.045])

    def _seed_fallbacks(self, side: str, warm: np.ndarray) -> list[np.ndarray]:
        """Seed ladder for one IK solve: analytic (in solve_with_seeds), warm,
        home, then keyframe jitter. The ladder is generous because the working
        grasp/hover postures sit near the workspace edge and individual seeds
        frequently fail to converge."""
        rng = np.random.default_rng(int(abs(float(warm[self.iks[side].qpos_adr[1]])) * 1e6) + 17)
        return [
            self._home_q[side],
            *[
                np.clip(
                    self._KEYFRAME_SEED + rng.normal(0, 0.5, 5),
                    self.iks[side].jnt_range[:, 0],
                    self.iks[side].jnt_range[:, 1],
                )
                for _ in range(150)
            ],
        ]

    def _solve_homes(self) -> dict[str, np.ndarray]:
        """Solve the home pose of each arm once, with a generous seed budget."""
        homes: dict[str, np.ndarray] = {}
        z = float(self._cube_center_nominal[2]) + self.cfg.home_lift_z
        q_template = np.zeros(self.model.nq)
        for side in ("left", "right"):
            target = oracle.home_target(side, z, self.cfg)  # side sign already applied
            pos = np.asarray(target.pos, dtype=float)
            solver = self.iks[side]
            rng = np.random.default_rng(20261212)
            extra = [
                np.clip(
                    self._KEYFRAME_SEED + rng.normal(0, 0.5, 5),
                    solver.jnt_range[:, 0],
                    solver.jnt_range[:, 1],
                )
                for _ in range(20)
            ]
            extra += [
                rng.uniform(solver.jnt_range[:, 0], solver.jnt_range[:, 1]) for _ in range(60)
            ]
            ok, q, ep, er = solver.solve_with_seeds(pos, np.asarray(target.quat), q_template, extra)
            if not ok:
                raise RuntimeError(
                    f"home pose of the {side} arm is unreachable (ep={1000 * ep:.1f} mm, "
                    f"er={np.degrees(er):.1f} deg); adjust scene_config.home_offset_y"
                )
            homes[side] = q
        return homes

    # -- reset -----------------------------------------------------------------

    def reset(self, seed: int | None = None) -> oracle.CubePose:
        """Reset arms to home, drop the jittered cube on the table, settle."""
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
        for side in ("left", "right"):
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

    def pads_on_cube(self, side: str) -> int:
        """Number of the side's pads touching a cubelet right now."""
        count = 0
        for pad in self._pad_geoms[side]:
            for i in range(self.data.ncon):
                con = self.data.contact[i]
                other = -1
                if con.geom1 == pad:
                    other = int(con.geom2)
                elif con.geom2 == pad:
                    other = int(con.geom1)
                if other >= 0 and int(self.model.geom_contype[other]) == CONT_CUBE:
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

    # -- execution ---------------------------------------------------------------

    def run_episode(self, plan: list[oracle.Phase], seed: int | None = None) -> EpisodeResult:
        """Execute an oracle plan; returns the episode outcome and metrics."""
        cfg = self.cfg
        self.reset(seed=seed)
        steps_per_tick = max(1, round(cfg.control_dt / self.model.opt.timestep))
        steps = 0

        # Joint-space execution: phase boundary targets are solved with IK once
        # per phase; the path between them interpolates the joint angles.
        # Cartesian per-tick IK fails on straight-line paths that cross
        # unreachable (position x orientation) sets mid-phase; joint-space
        # interpolation cannot leave the reachable set.
        cur_q: dict[str, np.ndarray] = {}
        for side in ("left", "right"):
            cur_q[side] = np.array(self._home_q[side], dtype=float)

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
        nominal_z = float(self._cube_center_nominal[2])

        for ph in plan:
            tgt_q: dict[str, np.ndarray] = {}
            for side in ("left", "right"):
                tgt = ph.side_cmds[side]
                warm = np.array(self.data.qpos, dtype=float)
                warm[self.iks[side].qpos_adr] = cur_q[side]
                ok, q_sol, _, _ = self.iks[side].solve_with_seeds(
                    np.asarray(tgt.pos),
                    np.asarray(tgt.quat),
                    warm,
                    self._seed_fallbacks(side, warm),
                )
                if not ok:
                    return self._finish(result, False, f"ik_{side}", ph.name, steps)
                tgt_q[side] = q_sol
            q0 = {side: cur_q[side].copy() for side in ("left", "right")}
            n_ticks = max(1, round(ph.duration_s / cfg.control_dt))
            for k in range(n_ticks):
                t = (k + 1) / n_ticks
                for side in ("left", "right"):
                    tgt = ph.side_cmds[side]
                    cur_q[side] = q0[side] + t * (tgt_q[side] - q0[side])
                    for j, name in enumerate(ik.ARM_JOINT_NAMES):
                        self.data.ctrl[self._arm_act[(side, j)]] = float(cur_q[side][j])
                    self.data.ctrl[self._gripper_act[side]] = float(tgt.gripper_q)
                for _ in range(steps_per_tick):
                    self._mj.mj_step(self.model, self.data)
                steps += steps_per_tick
                early = self._hard_fail(ph.name, steps, nominal_z)
                if early is not None:
                    return early
            # phase-end predicate
            fail = self._phase_check(ph, nominal_z)
            if fail is not None:
                return self._finish(result, False, fail, ph.name, steps)

        # final gates (phase E)
        v, w = self.cubelet_speeds()
        pads = self.pads_on_cube("right")
        ok, violations = oracle.final_success(
            pads_touching_cube=pads,
            cube_center=self.cube_center(),
            grasp_center_z=nominal_z + cfg.lift_height,
            cubelet_speed=v,
            cubelet_wspeed=w,
            finite=self.is_finite(),
            torques_saturated=self.torques_saturated(),
            forbidden_contacts=self.forbidden_contact(),
            weld_drift_mm=self.weld_drift_mm(),
            cfg=cfg,
        )
        result.violations = violations
        return self._finish(result, ok, "" if ok else "gates", plan[-1].name, steps)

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
        return None

    def _phase_check(self, ph: oracle.Phase, nominal_z: float) -> str | None:
        """Evaluate the phase-end predicate; return a failure label or None."""
        lift = self.cfg.lift_height
        if ph.check == oracle.CHECK_HOLDER_GRIP:
            if self.pads_on_cube("left") < 2:
                return "holder_grip_failed"
        elif ph.check == oracle.CHECK_LIFTED:
            if self.cube_center()[2] < nominal_z + 0.5 * lift:
                return "lift_failed"
        elif ph.check == oracle.CHECK_RECEIVER_GRIP:
            if self.pads_on_cube("right") < 2:
                return "receiver_grip_failed"
        elif ph.check == oracle.CHECK_RELEASED and (
            self.pads_on_cube("right") < 1 or self.cube_center()[2] < nominal_z + 0.5 * lift
        ):
            return "release_failed"
        elif ph.check == oracle.CHECK_PLACED and (
            self.pads_on_cube("left") > 0
            or abs(self.cube_center()[2] - nominal_z) > 0.5 * self.cfg.drop_z_margin
        ):
            return "place_failed"
        return None

    def _finish(
        self, result: EpisodeResult, success: bool, reason: str, phase: str, steps: int
    ) -> EpisodeResult:
        """Fill the measurement fields and return the episode result."""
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
        return result
