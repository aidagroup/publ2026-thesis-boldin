"""Unified table scene environment + the E0 handover primitive (pick, lift, transfer).

`E0TableCubeEnv` runs the E0-table oracle plan (`oracle_e0_table.build_e0_table_plan`)
on the *same* unified table scene as E1 (`E0TableConfig`, a stand-less rebuild of
the E0 scene with the arms at `arm_dist=0.30`): the cube lies on the tabletop,
the holder (left) picks it up, lifts it to the E1 working height, the receiver
(right) takes it in the air, both hands hold it, the holder releases and
retreats, and the episode ends with the receiver holding the cube.

It is a thin subclass of the E0 v3 harness `env2.TwoArmCubeEnv` and reuses the
whole validated executor: the C1-continuous joint-space trajectory
(`boundary_velocities`/`hermite`, gripper ramp), the warm-chained `ik.ArmIK`
phase-boundary solves with the warm-home seed ladder, the contact accounting
(`pads_on_cube`, `forbidden_contact_pair`, `torques_saturated`, `cubelet_speeds`),
the simultaneous-hold counter and the latched-grip / holder-recontact policing.
Only the E0-specific parts are replaced:

- the reset places the cube on the **tabletop** (`cfg.table_cube_center_z`)
  instead of on the stand; the cube rests upright (no E1 lay tilt);
- both homes are canonical and different from E0: the holder waits above its
  table grasp, the receiver above the *airborne* grasp it will take after the
  lift (`_home_targets`, `_solve_homes`);
- the phase-end checks (`_phase_check`) and the final gate (`_final_gates`,
  `oracle_e0_table.final_success`) are the E0-table contract: the cube ends at
  `cfg.work_height` in the receiver's two-pad grip, the holder is off it, the
  cube never sank below the table margin and its rotation drift stayed small -
  there is no lowering phase and no `placed_on_stand` check.

The cube stays fully assembled for the whole episode (the committed cube asset's
default welds: all root welds active, layer welds inactive), so no weld switching
or layer-servo surgery is needed - the E0 physics is used as-is.

mujoco is imported lazily by `env2` so this module (and the pure oracle/config
tests) stay importable in CI, which installs only the dev extra.

Verified on the pod 2026-12-13 (`run_e0_table_gate.py`): 256/256 episodes
(rate 1.0000) on 4 batches x 64 seeds; the 8-episode smoke and the full bicube
pytest (220 passed) pass as well.
"""

from __future__ import annotations

import pathlib

import numpy as np

from callosum.experiments.bicube import logic, oracle, oracle_e0_table
from callosum.experiments.bicube.e0_table_config import E0TableConfig
from callosum.experiments.bicube.env2 import EpisodeResult, TwoArmCubeEnv
from callosum.experiments.bicube.scene_config import SIDES
from callosum.experiments.bicube.scene_xml import default_scene_path

# Deterministic seed of the env-construction home solve (the homes never change).
_HOME_SEED = 20261213
# Seed ladder of the home solve: the folded side-grasp postures sit near the arm
# fold, so the ladder is home/keyframe-biased first and broad afterwards (same
# shape as the E1 home solve).
_HOME_KEYFRAME_SEEDS = 80
_HOME_RANDOM_SEEDS = 160


class E0TableCubeEnv(TwoArmCubeEnv):
    """Single-world MuJoCo env for the E0 handover primitive on the unified scene."""

    def __init__(
        self, cfg: E0TableConfig | None = None, xml_path: str | pathlib.Path | None = None
    ) -> None:
        cfg = E0TableConfig() if cfg is None else cfg
        if not isinstance(cfg, E0TableConfig):
            raise TypeError(f"E0TableCubeEnv needs an E0TableConfig, got {type(cfg).__name__}")
        super().__init__(cfg=cfg, xml_path=xml_path if xml_path else default_scene_path())

    @property
    def e0t_cfg(self) -> E0TableConfig:
        """The E0-table configuration (narrowed type of ``self.cfg``)."""
        cfg = self.cfg
        assert isinstance(cfg, E0TableConfig)
        return cfg

    # -- model / scene setup ---------------------------------------------------

    def _setup_model(self) -> None:
        """One-time model surgery: the cube's reset height comes from the tabletop.

        The E0 scene sized the nominal cube height from its riser; the unified
        scene has no riser, so the nominal cube centre is `table_cube_center_z`
        (the drop/wander hard fails and the phase checks are relative to it).
        """
        if getattr(self, "_e0table_model_ready", False):
            return
        self._cube_center_nominal = np.array([0.0, 0.0, self.e0t_cfg.table_cube_center_z])
        self._e0table_model_ready = True

    def _solve_homes(self) -> dict[str, np.ndarray]:
        """Solve the two canonical home poses once (they never change)."""
        targets = oracle_e0_table.home_targets(self.e0t_cfg)
        homes: dict[str, np.ndarray] = {}
        for side in SIDES:
            solver = self.iks[side]
            rng = np.random.default_rng(_HOME_SEED)
            extra = [
                self._clipped_seed(solver, self._KEYFRAME_SEED, 0.5, rng)
                for _ in range(_HOME_KEYFRAME_SEEDS)
            ]
            extra += [
                rng.uniform(solver.jnt_range[:, 0], solver.jnt_range[:, 1])
                for _ in range(_HOME_RANDOM_SEEDS)
            ]
            target = targets[side]
            ok, q, ep, er = solver.solve_with_seeds(
                np.asarray(target.pos), np.asarray(target.quat), np.zeros(self.model.nq), extra
            )
            if not ok:
                raise RuntimeError(
                    f"E0-table home pose of the {side} arm is unreachable "
                    f"(ep={1000 * ep:.1f} mm, er={np.degrees(er):.1f} deg); "
                    "adjust e0_table_config home/grasp targets"
                )
            homes[side] = np.array(q, dtype=float)
        return homes

    def _home_targets(self, cube: oracle.CubePose) -> dict[str, oracle.ArmTarget]:
        """Home targets of both arms (canonical: independent of the reset jitter)."""
        del cube  # the E0-table homes are canonical, the holder tracks the jitter itself
        return oracle_e0_table.home_targets(self.e0t_cfg)

    # -- reset -----------------------------------------------------------------

    def reset(self, seed: int | None = None) -> oracle.CubePose:
        """Reset arms to home, place the jittered cube on the tabletop, settle.

        Reuses `TwoArmCubeEnv.reset` (cube placement, arms, ctrl, settle) after
        `_setup_model` has pointed the nominal cube height at the tabletop. The
        cube welds stay at the MJCF defaults: the cube is fully assembled and is
        never disassembled by this primitive.
        """
        self._setup_model()
        pose = super().reset(seed=seed)
        self._reset_pose = pose
        self._min_cube_z = float(self.cube_center()[2])
        self._max_cube_rotation_deg = 0.0
        self.receiver_grip_pads = 0
        return pose

    # -- measurements ----------------------------------------------------------

    def cube_rotation_deg(self) -> float:
        """Angle between the cube's current and reset orientation (degrees)."""
        return logic.quat_angle_deg(
            self.data.xquat[self._cube_root],
            logic.quat_about_axis("z", self._reset_pose.yaw_rad),
        )

    # -- per-tick bookkeeping --------------------------------------------------

    def _update_hold(self) -> None:
        """E0 hold accounting plus the cube drop and rotation-drift extremes."""
        super()._update_hold()
        self._min_cube_z = min(self._min_cube_z, float(self.cube_center()[2]))
        self._max_cube_rotation_deg = max(self._max_cube_rotation_deg, self.cube_rotation_deg())

    # -- phase checks ----------------------------------------------------------

    def _phase_check(self, ph: oracle.Phase, nominal_z: float) -> str | None:
        """Evaluate the E0-table phase-end predicate; return a failure label or None."""
        cfg = self.e0t_cfg
        force = cfg.grip_contact_min_force
        lifted_z = float(nominal_z) + 0.5 * cfg.table_lift_height
        if ph.check == oracle_e0_table.CHECK_HOLDER_GRIP:
            if self.pads_on_cube(oracle_e0_table.HOLDER, force) < 2:
                return "holder_grip_failed"
        elif ph.check == oracle_e0_table.CHECK_HOLDER_LIFTED:
            if (
                self.cube_center()[2] < lifted_z
                or self.pads_on_cube(oracle_e0_table.HOLDER, force) < 2
            ):
                return "holder_lift_failed"
        elif ph.check == oracle_e0_table.CHECK_RECEIVER_GRIP:
            self.receiver_grip_pads = self.pads_on_cube(oracle_e0_table.RECEIVER, force)
            if self.receiver_grip_pads < 2:
                return "receiver_grip_failed"
        elif ph.check == oracle_e0_table.CHECK_JOINT_HOLD:
            if (
                self.pads_on_cube(oracle_e0_table.HOLDER, force) < 2
                or self.pads_on_cube(oracle_e0_table.RECEIVER, force) < 2
                or self._hold.joint_hold_ticks <= 0
            ):
                return "joint_hold_failed"
        elif ph.check == oracle_e0_table.CHECK_HOLDER_RELEASED:
            if self.pads_on_cube(oracle_e0_table.HOLDER, 0.0) > 0:
                return "holder_release_failed"
            if self.pads_on_cube(oracle_e0_table.RECEIVER, force) < 2:
                return "receiver_lost_during_release"
            if self.cube_center()[2] < lifted_z:
                return "release_drop_failed"
        return None

    # -- gates / result --------------------------------------------------------

    def _final_gates(self, nominal_z: float) -> tuple[bool, list[str]]:
        """E0-table final success gates (see `oracle_e0_table.final_success`)."""
        del nominal_z  # the drop margin is measured against the configured table height
        cfg = self.e0t_cfg
        force = cfg.grip_contact_min_force
        v, w = self.cubelet_speeds()
        return oracle_e0_table.final_success(
            holder_pads_touching_cube=self.pads_on_cube(oracle_e0_table.HOLDER, force),
            receiver_pads_touching_cube=self.pads_on_cube(oracle_e0_table.RECEIVER, force),
            joint_hold_ticks=self._hold.joint_hold_ticks,
            cube_center=self.cube_center(),
            min_cube_z=self._min_cube_z,
            max_cube_rotation_deg=max(self._max_cube_rotation_deg, self.cube_rotation_deg()),
            cubelet_speed=v,
            cubelet_wspeed=w,
            weld_drift_mm=self.weld_drift_mm(),
            finite=self.is_finite(),
            torques_saturated=self.torques_saturated(),
            forbidden_contacts=self.forbidden_contact(),
            cfg=cfg,
        )

    def _finish(
        self,
        result: EpisodeResult,
        success: bool,
        reason: str,
        phase: str,
        steps: int,
    ) -> EpisodeResult:
        """Fill the measurement fields and return the episode result."""
        result = super()._finish(result, success, reason, phase, steps)
        result.cube_rotation_deg = self.cube_rotation_deg()
        result.max_cube_rotation_deg = max(self._max_cube_rotation_deg, result.cube_rotation_deg)
        result.receiver_grip_pads = self.receiver_grip_pads
        return result
