"""Unified table scene environment + the E1 side-layer-turn primitive.

`E1CubeEnv` runs the E1 oracle plan (`oracle_e1.build_e1_plan`) on the stand-less
unified scene (`E1Config`): the cube lies on the tabletop, the holder lifts it to
the working height, the rotator grips the presented layer and rolls its wrist by
90 deg. It reuses the E0 v3 execution machinery of `env2.TwoArmCubeEnv`:

- the same joint-space C1-continuous execution (`boundary_velocities`/`hermite`,
  gripper ramp, `ik.ArmIK` phase-boundary solves with the warm-home seed ladder),
- the same contact bookkeeping (`pads_on_cube`, `forbidden_contact_pair`,
  `torques_saturated`, `cubelet_speeds`), and
- the same latched-grip policing (a latched hand that loses its two-pad grip
  hard-fails the episode after `GRIP_LOST_GRACE_TICKS`).

Grip accounting: the holder closes on the cube while it is free on the table, so
the symmetric jaws centre it and both holder pads press. The rotator closes on
the layer *after* the holder has made the cube rigid, and a symmetric parallel
gripper can only get both pads onto an already-rigid cube that is centred between
them to ~0.1 mm; the verified prototype therefore turns the layer on a
single-pad press (the pad still presses with up to the 8 N jaw force limit, i.e.
~20 N of friction drive, which is far above what the light hinge needs). The
rotator grip is policed with `_ROTATOR_MIN_PADS = 1` and reported in
`E1EpisodeResult.rotator_grip_pads`.

Differences from E0:

- the cube rests on the table (``cfg.table_cube_center_z``) instead of on the
  riser and is laid on its side by ``cfg.cube_lay_tilt_rad``;
- the layer servo is disabled (``forcerange = 0``): the hinge is passive and
  only the hand drives it, which is what makes the layer follow the wrist;
- the layer welds are switched from ``cube_root`` to ``layer_frame`` when the
  rotator's grip check passes (``_unlock_layer``), so the presented four
  cubelets are pulled free of the rest of the cube and ride the hinge;
- the success gate is the E1 one (`oracle_e1.final_success`): layer on its
  90 deg stop, welded cube intact, cube still in the holder's hand at the
  working height, rotator pads off the cube.

mujoco is imported lazily by `env2` so the module (and the pure oracle/config
tests) stay importable in CI, which installs only the dev extra.
"""

from __future__ import annotations

import math
import pathlib
from dataclasses import dataclass, field

import numpy as np

from callosum.experiments.bicube import ik, logic, oracle, oracle_e1
from callosum.experiments.bicube.e1_config import E1Config
from callosum.experiments.bicube.env2 import (
    GRIP_LOST_GRACE_TICKS,
    TwoArmCubeEnv,
    boundary_velocities,
    hermite,
    smoothstep,
)
from callosum.experiments.bicube.scene_config import SIDES
from callosum.experiments.bicube.scene_xml import default_scene_path

# Pads that must press during a latched grip: the holder clamps the cube
# symmetrically (both pads), the rotator drives the layer with a single-pad
# press (see the module docstring and `oracle_e1.CHECK_ROTATOR_GRIP`).
_HOLDER_MIN_PADS = 2
_ROTATOR_MIN_PADS = 1
_MIN_PADS = {oracle_e1.HOLDER: _HOLDER_MIN_PADS, oracle_e1.ROTATOR: _ROTATOR_MIN_PADS}


@dataclass
class E1EpisodeResult:
    """Outcome and metrics of one executed E1 episode."""

    success: bool
    reason: str  # "" on success, else the failure label
    phase: str  # phase where the episode stopped / the last phase
    steps: int
    cube_center: np.ndarray
    layer_angle_deg: float  # final layer hinge angle
    cubelet_dev_mm: float  # final max cubelet deviation from its welded nominal pose
    max_cubelet_dev_mm: float  # worst deviation seen during the episode
    cube_rotation_deg: float  # final cube orientation change vs the reset pose
    max_cube_rotation_deg: float
    joint_hold_ticks: int  # control ticks with both hands on the cube
    rotator_grip_pads: int  # rotator pads pressing when its grip check passed
    holder_pads_final: int
    rotator_pads_final: int
    max_cubelet_speed: float
    max_cubelet_wspeed: float
    forbidden_contact: str | None = None
    violations: list[str] = field(default_factory=list)


class E1CubeEnv(TwoArmCubeEnv):
    """Single-world MuJoCo env for the E1 unified-scene side-layer-turn primitive."""

    def __init__(
        self, cfg: E1Config | None = None, xml_path: str | pathlib.Path | None = None
    ) -> None:
        cfg = E1Config() if cfg is None else cfg
        if not isinstance(cfg, E1Config):
            raise TypeError(f"E1CubeEnv needs an E1Config, got {type(cfg).__name__}")
        super().__init__(cfg=cfg, xml_path=xml_path if xml_path else default_scene_path())

    @property
    def e1_cfg(self) -> E1Config:
        """The E1 configuration (narrowed type of ``self.cfg``)."""
        cfg = self.cfg
        assert isinstance(cfg, E1Config)
        return cfg

    # -- model / scene setup ---------------------------------------------------

    def _setup_model(self) -> None:
        """One-time model surgery: passive hinge, weld bookkeeping, cube geometry."""
        if getattr(self, "_e1_model_ready", False):
            return
        cfg = self.e1_cfg
        mj, m = self._mj, self.model

        def obj_id(obj, name: str) -> int:
            oid = int(mj.mj_name2id(m, obj, name))
            if oid < 0:
                raise ValueError(f"{self.xml_path}: object {name!r} not found")
            return oid

        self._layer_cubelets = oracle_e1.layer_cubelets(cfg)
        self._root_weld = {
            name: obj_id(mj.mjtObj.mjOBJ_EQUALITY, logic.root_weld_name(name))
            for name in logic.cubelet_names()
        }
        self._layer_weld = {
            name: obj_id(mj.mjtObj.mjOBJ_EQUALITY, logic.layer_weld_name(name))
            for name in logic.cubelet_names()
        }
        self._layer_servo = obj_id(mj.mjtObj.mjOBJ_ACTUATOR, logic.LAYER_SERVO)
        # The hinge must be passive: the E0 cube asset ships a weak position servo
        # on it (it would drag the turned layer back to 0). The hand is the only
        # thing that may drive the layer.
        m.actuator_forcerange[self._layer_servo] = (0.0, 0.0)
        self._hinge_qadr = int(m.jnt_qposadr[obj_id(mj.mjtObj.mjOBJ_JOINT, logic.LAYER_HINGE)])
        self._layer_frame = obj_id(mj.mjtObj.mjOBJ_BODY, logic.LAYER_FRAME)
        # E0 sized this from the stand; the E1 cube lies on the tabletop.
        self._cube_center_nominal = np.array([0.0, 0.0, cfg.table_cube_center_z])
        self._pose = oracle_e1.CubeLay(
            (0.0, 0.0, cfg.table_cube_center_z), 0.0, cfg.cube_lay_tilt_rad
        )
        self._e1_model_ready = True

    def _solve_homes(self) -> dict[str, np.ndarray]:
        """Solve the E1 home poses of both arms once (they never change)."""
        cfg = self.e1_cfg
        targets = oracle_e1.home_targets(cfg)
        homes: dict[str, np.ndarray] = {}
        for side in SIDES:
            solver = self.iks[side]
            rng = np.random.default_rng(20261213)
            extra = [self._clipped_seed(solver, self._KEYFRAME_SEED, 0.5, rng) for _ in range(60)]
            extra += [
                rng.uniform(solver.jnt_range[:, 0], solver.jnt_range[:, 1]) for _ in range(120)
            ]
            target = targets[side]
            ok, q, ep, er = solver.solve_with_seeds(
                np.asarray(target.pos), np.asarray(target.quat), np.zeros(self.model.nq), extra
            )
            if not ok:
                raise RuntimeError(
                    f"E1 home pose of the {side} arm is unreachable "
                    f"(ep={1000 * ep:.1f} mm, er={np.degrees(er):.1f} deg); "
                    "adjust e1_config home/grasp targets"
                )
            homes[side] = np.array(q, dtype=float)
        return homes

    def _home_targets(self) -> dict[str, oracle.ArmTarget]:
        """Home targets of both arms (canonical: independent of the reset jitter)."""
        return oracle_e1.home_targets(self.e1_cfg)

    # -- reset -----------------------------------------------------------------

    def _reset_welds(self) -> None:
        """Put the cube back into its assembled state (root welds on, layer off)."""
        for name in logic.cubelet_names():
            self.data.eq_active[self._root_weld[name]] = 1
            self.data.eq_active[self._layer_weld[name]] = 0

    def reset(self, seed: int | None = None) -> oracle_e1.CubeLay:
        """Reset arms to home, lay the jittered cube on the tabletop, settle."""
        self._setup_model()
        cfg = self.e1_cfg
        rng = np.random.default_rng(seed)
        jitter = rng.uniform(-cfg.cube_jitter_xy, cfg.cube_jitter_xy, size=2)
        yaw = math.radians(rng.uniform(-cfg.cube_jitter_yaw_deg, cfg.cube_jitter_yaw_deg))
        self._mj.mj_resetData(self.model, self.data)
        pose = oracle_e1.CubeLay(
            (float(jitter[0]), float(jitter[1]), cfg.table_cube_center_z),
            float(yaw),
            cfg.cube_lay_tilt_rad,
        )
        self._place_cube(pose)
        self._reset_welds()
        # arms: E1 home poses, jaws open, ctrl targets consistent with qpos
        for side in SIDES:
            self.data.qpos[self.iks[side].qpos_adr] = self._home_q[side]
            for j in range(len(ik.ARM_JOINT_NAMES)):
                self.data.ctrl[self._arm_act[(side, j)]] = self._home_q[side][j]
            self.data.ctrl[self._gripper_act[side]] = cfg.gripper_open_q
            for jname, sign in (("right_clamp", 1.0), ("left_clamp", -1.0)):
                jid = self._mj.mj_name2id(
                    self.model, self._mj.mjtObj.mjOBJ_JOINT, f"{side}_{jname}"
                )
                self.data.qpos[int(self.model.jnt_qposadr[jid])] = sign * cfg.gripper_open_q
        self._settle()
        self._reset_episode_state(pose)
        return pose

    def _place_cube(self, pose: oracle_e1.CubeLay) -> None:
        """Write the laid (and yawed) cube into qpos: root + all eight cubelets."""
        quat = oracle_e1.cube_quat(pose)
        root_jnt = int(self.model.body_jntadr[self._cube_root])
        qadr = int(self.model.jnt_qposadr[root_jnt])
        self.data.qpos[qadr : qadr + 3] = np.asarray(pose.center, dtype=float)
        self.data.qpos[qadr + 3 : qadr + 7] = quat
        for name, body in self._cubelet_bodies.items():
            jadr = int(self.model.jnt_qposadr[int(self.model.body_jntadr[body])])
            pos = np.asarray(pose.center, dtype=float) + logic.quat_rotate(
                quat, self._nominal[name]
            )
            self.data.qpos[jadr : jadr + 3] = pos
            self.data.qpos[jadr + 3 : jadr + 7] = quat

    def _reset_episode_state(self, pose: oracle_e1.CubeLay) -> None:
        """Per-episode bookkeeping (grip latches, weld switch flag, extremes)."""
        self._pose = pose
        self._latched: dict[str, bool] = {side: False for side in SIDES}
        self._lost_ticks: dict[str, int] = {side: 0 for side in SIDES}
        self.joint_hold_ticks = 0
        self.rotator_grip_pads = 0
        self._holder_lifted = False
        self._rotator_released = False
        self._layer_unlocked = False
        self.dev_max_mm = 0.0
        self.cube_rot_max_deg = 0.0

    # -- measurements ----------------------------------------------------------

    def layer_angle_deg(self) -> float:
        """Current layer hinge angle in degrees (0 = assembled, 90 = turned)."""
        return math.degrees(float(self.data.qpos[self._hinge_qadr]))

    def cubelet_deviation_mm(self) -> float:
        """Max cubelet deviation (mm) from its nominal pose in the welded body frame.

        The nominal pose is taken in the body each cubelet is welded to: the four
        layer cubelets in ``layer_frame`` (which rotates with the hinge) and the
        others in ``cube_root``. A cube that is still assembled reads ~0 whatever
        the layer hinge angle is, so the metric survives the turn (unlike the E0
        ``weld_drift_mm``, which is measured in the root frame only).
        """
        root_pos = self.data.xpos[self._cube_root]
        root_quat = self.data.xquat[self._cube_root]
        layer_pos = self.data.xpos[self._layer_frame]
        layer_quat = self.data.xquat[self._layer_frame]
        worst = 0.0
        for name, body in self._cubelet_bodies.items():
            if name in self._layer_cubelets:
                base_p, base_q = layer_pos, layer_quat
            else:
                base_p, base_q = root_pos, root_quat
            expect = base_p + logic.quat_rotate(base_q, self._nominal[name])
            worst = max(worst, float(np.linalg.norm(self.data.xpos[body] - expect)))
        return 1000.0 * worst

    def cube_rotation_deg(self) -> float:
        """Angle between the cube's current and reset orientation (degrees)."""
        return logic.quat_angle_deg(
            self.data.xquat[self._cube_root], oracle_e1.cube_quat(self._pose)
        )

    def layer_welds_engaged(self) -> bool:
        """True when the layer welds and the root welds are in the expected state."""
        for name in self._layer_cubelets:
            if int(self.data.eq_active[self._root_weld[name]]) != 0:
                return False
            if int(self.data.eq_active[self._layer_weld[name]]) != 1:
                return False
        for name in logic.cubelet_names():
            if name in self._layer_cubelets:
                continue
            if int(self.data.eq_active[self._root_weld[name]]) != 1:
                return False
        return True

    # -- layer unlock ----------------------------------------------------------

    def _unlock_layer(self) -> None:
        """Free the turned layer: its welds move from the cube root to the layer frame."""
        for name in self._layer_cubelets:
            self.data.eq_active[self._root_weld[name]] = 0
            self.data.eq_active[self._layer_weld[name]] = 1
        self._layer_unlocked = True

    # -- execution -------------------------------------------------------------

    def run_episode(self, plan: list[oracle.Phase], seed: int | None = None) -> E1EpisodeResult:
        """Execute an E1 oracle plan; returns the episode outcome and metrics.

        Pass 1 solves the phase-boundary joint targets with the arm IK once per
        phase (a target that equals the previous one keeps the current joints, so
        a parked arm costs no solve). Pass 2 executes a C1-continuous joint-space
        trajectory through those boundaries (see `env2.boundary_velocities`) with
        the jaws ramping over ``cfg.gripper_ramp_s``. The layer welds are switched
        when the rotator grip check passes; every control tick advances the hold
        counters and the latched-grip checks before the always-on failure
        conditions are evaluated.
        """
        cfg = self.e1_cfg
        pose = self.reset(seed=seed)
        homes = self._home_targets()
        steps_per_tick = max(1, round(cfg.control_dt / self.model.opt.timestep))
        steps = 0
        grip_threshold = 0.5 * (
            cfg.gripper_open_q + min(oracle_e1.holder_close_q(cfg), oracle_e1.rotator_close_q(cfg))
        )
        result = E1EpisodeResult(
            success=False,
            reason="unfinished",
            phase="",
            steps=0,
            cube_center=self.cube_center(),
            layer_angle_deg=self.layer_angle_deg(),
            cubelet_dev_mm=0.0,
            max_cubelet_dev_mm=0.0,
            cube_rotation_deg=0.0,
            max_cube_rotation_deg=0.0,
            joint_hold_ticks=0,
            rotator_grip_pads=0,
            holder_pads_final=0,
            rotator_pads_final=0,
            max_cubelet_speed=0.0,
            max_cubelet_wspeed=0.0,
        )

        # ---- pass 1: phase-boundary joint targets (warm-chained IK) ---------
        boundaries: list[dict[str, np.ndarray]] = [
            {side: np.array(self._home_q[side], dtype=float) for side in SIDES}
        ]
        prev_cmd = {side: homes[side] for side in SIDES}
        phase_ticks: list[int] = []
        releases: list[tuple[str, ...]] = []
        gripper_targets: list[dict[str, float]] = []
        for ph in plan:
            releases.append(
                tuple(
                    side
                    for side in SIDES
                    if prev_cmd[side].gripper_q <= grip_threshold < ph.side_cmds[side].gripper_q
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
                    return self._finish(result, False, f"ik_{side}", ph.name, steps, pose)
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
                self._latched[side] = False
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
                    for j in range(len(ik.ARM_JOINT_NAMES)):
                        self.data.ctrl[self._arm_act[(side, j)]] = float(q[j])
                    gripper_cmd[side] = gripper_start[side] + ease * (
                        gripper_targets[i][side] - gripper_start[side]
                    )
                    self.data.ctrl[self._gripper_act[side]] = float(gripper_cmd[side])
                for _ in range(steps_per_tick):
                    self._mj.mj_step(self.model, self.data)
                steps += steps_per_tick
                self._record_tick()
                early = self._hard_fail(ph.name, steps, pose)
                if early is not None:
                    return early
            fail = self._phase_check(ph)
            if fail is not None:
                return self._finish(result, False, fail, ph.name, steps, pose)
            self._latch_phase_check(ph)
            gripper_start = {
                side: gripper_start[side]
                + smoothstep(1.0) * (gripper_targets[i][side] - gripper_start[side])
                for side in SIDES
            }

        ok, violations = self._final_gates()
        result.violations = violations
        return self._finish(
            result, ok, "" if ok else "gates", plan[-1].name, steps, pose, violations
        )

    # -- per-tick bookkeeping --------------------------------------------------

    def _record_tick(self) -> None:
        """Advance the hold/latch counters and the deviation/cube-rotation extremes."""
        cfg = self.e1_cfg
        force = cfg.grip_contact_min_force
        left = self.pads_on_cube("left", force)
        right = self.pads_on_cube("right", force)
        if left >= _HOLDER_MIN_PADS and right >= _ROTATOR_MIN_PADS:
            self.joint_hold_ticks += 1
        for side, count in (("left", left), ("right", right)):
            if not self._latched[side]:
                continue
            enough = count >= _MIN_PADS[side]
            self._lost_ticks[side] = 0 if enough else self._lost_ticks[side] + 1
        self.dev_max_mm = max(self.dev_max_mm, self.cubelet_deviation_mm())
        self.cube_rot_max_deg = max(self.cube_rot_max_deg, self.cube_rotation_deg())

    def _hard_fail(
        self, phase_name: str, steps: int, pose: oracle_e1.CubeLay
    ) -> E1EpisodeResult | None:
        """Always-on failure conditions, checked every control tick."""
        cfg = self.e1_cfg
        result = E1EpisodeResult(
            success=False,
            reason="",
            phase=phase_name,
            steps=steps,
            cube_center=self.cube_center(),
            layer_angle_deg=self.layer_angle_deg(),
            cubelet_dev_mm=self.cubelet_deviation_mm(),
            max_cubelet_dev_mm=self.dev_max_mm,
            cube_rotation_deg=self.cube_rotation_deg(),
            max_cube_rotation_deg=self.cube_rot_max_deg,
            joint_hold_ticks=self.joint_hold_ticks,
            rotator_grip_pads=self.rotator_grip_pads,
            holder_pads_final=0,
            rotator_pads_final=0,
            max_cubelet_speed=0.0,
            max_cubelet_wspeed=0.0,
        )
        if not self.is_finite():
            return self._finish(result, False, "nonfinite", phase_name, steps, pose)
        center = self.cube_center()
        reference_z = cfg.work_height if self._holder_lifted else cfg.table_cube_center_z
        if center[2] < reference_z - cfg.drop_z_margin:
            return self._finish(result, False, "dropped", phase_name, steps, pose)
        if float(np.linalg.norm(center[:2])) > cfg.wander_xy:
            return self._finish(result, False, "off_table", phase_name, steps, pose)
        pair = self.forbidden_contact_pair()
        if pair is not None:
            return self._finish(result, False, f"forbidden_contact:{pair}", phase_name, steps, pose)
        for side in SIDES:
            if self._latched[side] and self._lost_ticks[side] >= GRIP_LOST_GRACE_TICKS:
                return self._finish(result, False, f"grip_lost_{side}", phase_name, steps, pose)
        return None

    def _phase_check(self, ph: oracle.Phase) -> str | None:
        """Evaluate the phase-end predicate; return a failure label or None."""
        cfg = self.e1_cfg
        force = cfg.grip_contact_min_force
        lift_span = float(cfg.work_height) - float(cfg.table_cube_center_z)
        if ph.check == oracle_e1.CHECK_HOLDER_GRIP:
            if self.pads_on_cube(oracle_e1.HOLDER, force) < 2:
                return "holder_grip_failed"
        elif ph.check == oracle_e1.CHECK_HOLDER_LIFTED:
            if (
                self.cube_center()[2] < cfg.table_cube_center_z + 0.5 * lift_span
                or self.pads_on_cube(oracle_e1.HOLDER, force) < 2
            ):
                return "holder_lift_failed"
        elif ph.check == oracle_e1.CHECK_ROTATOR_GRIP:
            self.rotator_grip_pads = self.pads_on_cube(oracle_e1.ROTATOR, force)
            if self.rotator_grip_pads < _ROTATOR_MIN_PADS:
                return "rotator_grip_failed"
        elif ph.check == oracle_e1.CHECK_LAYER_TURNED:
            if not oracle_e1.layer_angle_ok(self.layer_angle_deg(), cfg):
                return f"layer_turn_failed({self.layer_angle_deg():.2f}deg)"
        elif ph.check == oracle_e1.CHECK_ROTATOR_RELEASED:
            if self.pads_on_cube(oracle_e1.ROTATOR, 0.0) > 0:
                return "rotator_release_failed"
            if self.pads_on_cube(oracle_e1.HOLDER, force) < 2:
                return "holder_lost_during_release"
        return None

    def _latch_phase_check(self, ph: oracle.Phase) -> None:
        """Book-keep the grips/weld switch whose phase-end check just passed."""
        if ph.check == oracle_e1.CHECK_HOLDER_GRIP:
            self._latched[oracle_e1.HOLDER] = True
        elif ph.check == oracle_e1.CHECK_HOLDER_LIFTED:
            self._holder_lifted = True
        elif ph.check == oracle_e1.CHECK_ROTATOR_GRIP:
            self._latched[oracle_e1.ROTATOR] = True
            # the layer's four cubelets now belong to the hinge, not the cube root
            self._unlock_layer()
        elif ph.check == oracle_e1.CHECK_ROTATOR_RELEASED:
            self._rotator_released = True

    # -- gates / result --------------------------------------------------------

    def _final_gates(self) -> tuple[bool, list[str]]:
        """E1 final success gates (see `oracle_e1.final_success`)."""
        cfg = self.e1_cfg
        force = cfg.grip_contact_min_force
        v, w = self.cubelet_speeds()
        ok, violations = oracle_e1.final_success(
            layer_angle_deg=self.layer_angle_deg(),
            cubelet_dev_mm=self.cubelet_deviation_mm(),
            holder_pads_touching_cube=self.pads_on_cube(oracle_e1.HOLDER, force),
            rotator_pads_touching_cube=self.pads_on_cube(oracle_e1.ROTATOR, 0.0),
            cube_center=self.cube_center(),
            cubelet_speed=v,
            cubelet_wspeed=w,
            finite=self.is_finite(),
            torques_saturated=self.torques_saturated(),
            forbidden_contacts=self.forbidden_contact(),
            layer_unlocked=self._layer_unlocked,
            welds_intact=self.layer_welds_engaged(),
            cfg=cfg,
        )
        return ok, violations

    def _finish(
        self,
        result: E1EpisodeResult,
        success: bool,
        reason: str,
        phase: str,
        steps: int,
        pose: oracle_e1.CubeLay,
        violations: list[str] | None = None,
    ) -> E1EpisodeResult:
        """Fill the measurement fields and return the episode result."""
        del pose  # the reset pose is stored on the env; kept for signature symmetry
        cfg = self.e1_cfg
        force = cfg.grip_contact_min_force
        v, w = self.cubelet_speeds()
        result.success = success
        result.reason = reason
        result.phase = phase
        result.steps = steps
        result.cube_center = self.cube_center()
        result.layer_angle_deg = self.layer_angle_deg()
        result.cubelet_dev_mm = self.cubelet_deviation_mm()
        result.max_cubelet_dev_mm = max(self.dev_max_mm, result.cubelet_dev_mm)
        result.cube_rotation_deg = self.cube_rotation_deg()
        result.max_cube_rotation_deg = max(self.cube_rot_max_deg, result.cube_rotation_deg)
        result.joint_hold_ticks = self.joint_hold_ticks
        result.rotator_grip_pads = self.rotator_grip_pads
        result.holder_pads_final = self.pads_on_cube(oracle_e1.HOLDER, force)
        result.rotator_pads_final = self.pads_on_cube(oracle_e1.ROTATOR, 0.0)
        result.max_cubelet_speed = v
        result.max_cubelet_wspeed = w
        result.forbidden_contact = self.forbidden_contact_pair()
        if violations is not None:
            result.violations = violations
        return result
