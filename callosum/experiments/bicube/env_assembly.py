"""Unified table scene environment + the fixed-role CoP assembly executor.

`AssemblyCubeEnv` runs the multi-move assembly scenario (`AssemblyConfig`,
PLAN.md Step 3.5, increment 2) on the same stand-less unified scene as E1: the
cube lies on the tabletop, the holder (left) picks it up and lifts it to the
working height, the turner (right) then executes every move of the solve plan on
that single hold, and the episode ends with the solved cube still in the
holder's hand.

The episode flow (`run_assembly`):

1. `plan_for_seed(seed)` resets the scene (`E1CubeEnv.reset`) and applies the
   **kinematic scramble**: the random quarter turns of the presented layer
   (`oracle_assembly.random_scramble`) are applied to the solved combinatorial
   state (`cube_logic.apply_moves`), the eight cubies are placed at the poses of
   that state (`cube_logic.cubie_poses`, rotated by the lay tilt), and every
   root weld relpose is rewritten to the cubie's scrambled pose relative to the
   cube root. The cube is therefore physically scrambled (not teleported during
   the episode) while the outer cube shape - and thus the E1 pick/lift grasp
   geometry - is unchanged.
2. The state is read back from the simulated cubie poses (`logical_state`,
   `cube_logic.state_from_cubie_poses`) and solved with `cube_solver.solve_moves`.
3. `E1CubeEnv.run_episode` executes the E1 pick/lift phases followed by one turn
   plan per move (`oracle_assembly`). Around each move the env switches the welds
   of the presented layer between the cube root and the ``layer_frame``:

   - at the grip check the four presented cubies are re-welded to
     ``layer_frame`` with their current relposes (the layer becomes the hinge's
     free half - exactly the E1 ``_unlock_layer`` mechanics);

   - at the roll-hold check the turned layer is **committed**: its stored
     relpose is rotated by the commanded ``direction * 90`` deg and written back
     as the root weld target, the hinge qpos is reset to 0 (the frame then
     carries no cubie) and the settled end state is later compared with the
     expected ``apply(state, move)``. Committing the commanded quarter turn (not
     the measured pose) keeps the stored relposes exact lattice rotations, so the
     physical weld deformation cannot accumulate over a chain; the measured
     hinge angle is still the per-move gate. The next move starts from hinge 0
     again, so arbitrary move sequences (and both roll directions) fit in the
     hinge's {+-90} deg range, which the env widens from the asset's [0, 90] deg
     (E1 keeps the committed asset as is).

4. The final gates (`oracle_assembly.final_success`) require the combinatorial
   state read from the real cubie poses to be solved, the cube to be rigid
   (cubie-to-weld deviation), the holder to still hold it at the working height,
   the turner to be off it, the cube not to have rotated away from the
   presentation, and the generic episode invariants.

Because the turner can only grip the layer that faces it, one episode executes
the moves of its presented layer only (`presented_layer`); the fixed-role
increment does not re-present the cube, so a mixed-layer move list would be
unexecutable (the solver's solution for a single-layer scramble is single-layer
as well, see `tests/experiments/bicube/test_env_assembly.py`). The second hinge
(about y) and the role-swap/re-grasp increments extend the move language later.

mujoco is imported lazily by `env2` (through `env_e1`) so the pure oracle/config
tests stay importable in CI, which installs only the dev extra.
"""

from __future__ import annotations

import math
import pathlib
from dataclasses import dataclass

import numpy as np

from callosum.experiments.bicube import (
    cube_logic,
    cube_solver,
    logic,
    oracle,
    oracle_assembly,
    oracle_e1,
)
from callosum.experiments.bicube.assembly_config import AssemblyConfig
from callosum.experiments.bicube.env_e1 import E1CubeEnv, E1EpisodeResult
from callosum.experiments.bicube.scene_config import SIDES
from callosum.experiments.bicube.scene_xml import default_scene_path

# MuJoCo weld layout in `mjModel.eq_data`: anchor xyz (3), relpose position (3),
# relpose quaternion wxyz (4), torquescale (1), then one unused slot.
_EQ_RELPOSE_POS = 3
_EQ_RELPOSE_QUAT = 6

# The asset's hinge is limited to [0, 90] deg because the E1 verification only
# turned the layer one way. The assembly executor commits the layer after every
# move (so each move starts from hinge 0) and rolls either direction, which needs
# the symmetric range.
_HINGE_RANGE_RAD = (-math.pi / 2.0, math.pi / 2.0)


def _quat_conjugate(quat: np.ndarray) -> np.ndarray:
    """Conjugate (= inverse for a unit quaternion) in MuJoCo (w, x, y, z) order."""
    return np.array([quat[0], -quat[1], -quat[2], -quat[3]])


def _state_payload(state: cube_logic.State | None) -> dict | None:
    """JSON-friendly combinatorial state (permutation + corner orientations)."""
    if state is None:
        return None
    return {"perm": [int(v) for v in state.perm], "ori": [int(v) for v in state.ori]}


@dataclass
class AssemblyEpisodeResult(E1EpisodeResult):
    """Outcome and metrics of one executed assembly episode.

    Extends the E1 result with the assembly bookkeeping: the scramble/solve move
    lists, the per-move hinge angles and errors, the per-move state-integrity
    flags and the final logical state the success gate is built on.
    """

    scramble_moves: tuple[str, ...] = ()
    planned_moves: tuple[str, ...] = ()
    executed_moves: tuple[str, ...] = ()
    move_angles_deg: tuple[float, ...] = ()
    move_errors_deg: tuple[float, ...] = ()
    state_match: tuple[bool, ...] = ()
    solved: bool = False
    expected_solved: bool = False
    final_state: dict | None = None
    state_error: str | None = None
    weld_dev_mm: float = 0.0
    turner_grip_pads: int = 0


class AssemblyCubeEnv(E1CubeEnv):
    """Single-world MuJoCo env for the fixed-role CoP assembly executor."""

    def __init__(
        self, cfg: AssemblyConfig | None = None, xml_path: str | pathlib.Path | None = None
    ) -> None:
        cfg = AssemblyConfig() if cfg is None else cfg
        if not isinstance(cfg, AssemblyConfig):
            raise TypeError(f"AssemblyCubeEnv needs an AssemblyConfig, got {type(cfg).__name__}")
        super().__init__(cfg=cfg, xml_path=xml_path if xml_path else default_scene_path())

    @property
    def asm_cfg(self) -> AssemblyConfig:
        """The assembly configuration (narrowed type of ``self.cfg``)."""
        cfg = self.cfg
        assert isinstance(cfg, AssemblyConfig)
        return cfg

    # -- model / scene setup ---------------------------------------------------

    def _setup_model(self) -> None:
        """E1 model surgery plus the assembly's symmetric hinge range and weld maps."""
        if getattr(self, "_assembly_model_ready", False):
            return
        super()._setup_model()
        cfg = self.asm_cfg
        mj, m = self._mj, self.model
        self._hinge_joint = int(mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, logic.LAYER_HINGE))
        if self._hinge_joint < 0:
            raise ValueError(f"{self.xml_path}: joint {logic.LAYER_HINGE!r} not found")
        self._hinge_dof = int(m.jnt_dofadr[self._hinge_joint])
        m.jnt_range[self._hinge_joint] = _HINGE_RANGE_RAD
        self._moving_cubelets = tuple(cfg.presented_layer_cubelets)
        self._anchor_cubelets = tuple(cfg.anchor_cubelets)
        self._assembly_model_ready = True

    def _solve_homes(self) -> dict[str, np.ndarray]:
        """Solve the two canonical assembly home poses once (E1 home layout)."""
        targets = oracle_assembly.home_targets(self.asm_cfg)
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
                    f"assembly home pose of the {side} arm is unreachable "
                    f"(ep={1000 * ep:.1f} mm, er={np.degrees(er):.1f} deg); "
                    "adjust assembly_config home/grasp targets"
                )
            homes[side] = np.array(q, dtype=float)
        return homes

    def _home_targets(self) -> dict[str, oracle.ArmTarget]:
        """Home targets of both arms (canonical: independent of the reset jitter)."""
        return oracle_assembly.home_targets(self.asm_cfg)

    # -- reset / scramble ------------------------------------------------------

    def reset(self, seed: int | None = None) -> oracle_e1.CubeLay:
        """E1 reset (cube on the table, arms home) plus the kinematic scramble."""
        self._setup_model()
        pose = super().reset(seed=seed)
        self._scramble(pose, seed)
        return pose

    def _reset_welds(self) -> None:
        """Put the cube back into its assembled state *and* its nominal weld relposes.

        The assembly executor rewrites the weld relposes at every scramble and
        every committed move, so a reset must restore the asset's nominal targets
        (cubie pose relative to the body it is welded to) before E1's
        `_place_cube` writes the assembled cube into qpos - otherwise a fresh
        episode would inherit the previous episode's committed state.
        """
        super()._reset_welds()
        for name in logic.cubelet_names():
            nominal = np.asarray(self._nominal[name], dtype=float)
            identity = np.array([1.0, 0.0, 0.0, 0.0])
            self._set_weld_relpose(self._root_weld[name], nominal, identity)
            self._set_weld_relpose(self._layer_weld[name], nominal, identity)

    def _reset_episode_state(self, pose: oracle_e1.CubeLay) -> None:
        """E1 per-episode bookkeeping plus the assembly move/state bookkeeping."""
        super()._reset_episode_state(pose)
        self._turner_released = False
        self._scramble_moves: tuple[cube_logic.Move, ...] = ()
        self._scramble_state = cube_logic.SOLVED
        self._expected_state = cube_logic.SOLVED
        self._executed_moves: list[cube_logic.Move] = []
        self._move_angles: list[float] = []
        self._move_errors: list[float] = []
        self._state_match: list[bool] = []
        self._logical_state: cube_logic.State | None = None
        self._state_error: str | None = None
        self._solved = False
        self.turner_grip_pads = 0
        if not hasattr(self, "_planned_moves"):
            self._planned_moves: tuple[cube_logic.Move, ...] = ()

    def _set_weld_relpose(self, eid: int, pos: np.ndarray, quat: np.ndarray) -> None:
        """Write a weld's target (body2 pose relative to body1) into the model."""
        self.model.eq_data[eid, _EQ_RELPOSE_POS : _EQ_RELPOSE_POS + 3] = np.asarray(
            pos, dtype=float
        )
        self.model.eq_data[eid, _EQ_RELPOSE_QUAT : _EQ_RELPOSE_QUAT + 4] = np.asarray(
            quat, dtype=float
        )

    def _weld_relpose(self, eid: int) -> tuple[np.ndarray, np.ndarray]:
        """Read a weld's target back (position, quaternion)."""
        pos = np.asarray(self.model.eq_data[eid, _EQ_RELPOSE_POS : _EQ_RELPOSE_POS + 3], float)
        quat = np.asarray(self.model.eq_data[eid, _EQ_RELPOSE_QUAT : _EQ_RELPOSE_QUAT + 4], float)
        return pos, quat

    def _cubelet_world_poses(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """World poses of the eight cubie bodies (position, wxyz quaternion)."""
        return {
            name: (
                np.asarray(self.data.xpos[body], dtype=float).copy(),
                np.asarray(self.data.xquat[body], dtype=float).copy(),
            )
            for name, body in self._cubelet_bodies.items()
        }

    def _scramble(self, pose: oracle_e1.CubeLay, seed: int | None) -> None:
        """Place the eight cubies at the poses of a random scrambled state.

        The cube root body is left where the E1 reset put it; the cubies are
        written kinematically around it (`cube_logic.cubie_poses`), and every root
        weld relpose is rewritten to the cubie's pose relative to the root so the
        cube is rigid and physically scrambled. A short settle lets the table
        contact re-establish before the holder descends.
        """
        cfg = self.asm_cfg
        rng = np.random.default_rng(seed)
        moves = oracle_assembly.random_scramble(cfg, rng)
        state = oracle_assembly.scramble_moves(cfg, moves)
        centre = np.asarray(self.data.xpos[self._cube_root], dtype=float).copy()
        frame = np.asarray(self.data.xquat[self._cube_root], dtype=float).copy()
        frame_inv = _quat_conjugate(frame)
        poses = cube_logic.cubie_poses(state, centre, frame)
        for name, (pos, quat) in poses.items():
            body = self._cubelet_bodies[name]
            jadr = int(self.model.jnt_qposadr[int(self.model.body_jntadr[body])])
            self.data.qpos[jadr : jadr + 3] = pos
            self.data.qpos[jadr + 3 : jadr + 7] = quat
            vadr = int(self.model.jnt_dofadr[int(self.model.body_jntadr[body])])
            self.data.qvel[vadr : vadr + 6] = 0.0
            rel_pos = logic.quat_rotate(frame_inv, np.asarray(pos, dtype=float) - centre)
            rel_quat = logic.quat_multiply(frame_inv, np.asarray(quat, dtype=float))
            self._set_weld_relpose(self._root_weld[name], rel_pos, rel_quat)
            self.data.eq_active[self._root_weld[name]] = 1
            self.data.eq_active[self._layer_weld[name]] = 0
        self.data.qpos[self._hinge_qadr] = 0.0
        self.data.qvel[self._hinge_dof] = 0.0
        for _ in range(int(cfg.assembly_settle_steps)):
            self._mj.mj_step(self.model, self.data)
        self._scramble_moves = tuple(moves)
        self._scramble_state = self.logical_state()
        if self._scramble_state != state:
            raise RuntimeError(
                f"kinematic scramble is not reproducible: cube_logic state "
                f"{self._scramble_state} != commanded {state} (the settled cube may "
                f"have been disturbed)"
            )
        self._expected_state = state
        self._logical_state = state

    # -- logical state ---------------------------------------------------------

    def logical_state(self) -> cube_logic.State:
        """Combinatorial state read from the actual simulated cubie poses.

        The cube root body is the extraction frame, so the state is the cubies'
        arrangement in the root's frame - the same frame the scramble and the
        committed weld relposes use. Raises ValueError (from `cube_logic`) when
        the cube is mid-turn or a cubie came loose.
        """
        centre = np.asarray(self.data.xpos[self._cube_root], dtype=float)
        frame = np.asarray(self.data.xquat[self._cube_root], dtype=float)
        return cube_logic.state_from_cubie_poses(self._cubelet_world_poses(), centre, frame)

    def _record_state_error(self, error: Exception) -> None:
        """Store the first state-extraction failure for the result/gate."""
        if self._state_error is None:
            self._state_error = str(error)

    # -- measurements ----------------------------------------------------------

    def cubelet_deviation_mm(self) -> float:
        """Max cubie deviation (mm) from its active weld target.

        This generalizes the E1 cubelet metric: the cube may be scrambled, but
        every cubie must still sit on the pose its active weld (root or layer
        frame) commands - the physical definition of "the cube is still
        assembled". An unconstrained cubie returns ``inf``.
        """
        worst = 0.0
        for name, body in self._cubelet_bodies.items():
            root_eid = self._root_weld[name]
            layer_eid = self._layer_weld[name]
            if int(self.data.eq_active[root_eid]):
                parent = self._cube_root
                eid = root_eid
            elif int(self.data.eq_active[layer_eid]):
                parent = self._layer_frame
                eid = layer_eid
            else:
                return float("inf")
            rel_pos, rel_quat = self._weld_relpose(eid)
            expect = self.data.xpos[parent] + logic.quat_rotate(self.data.xquat[parent], rel_pos)
            worst = max(worst, float(np.linalg.norm(self.data.xpos[body] - expect)))
            del rel_quat
        return 1000.0 * worst

    def cube_rotation_deg(self) -> float:
        """Whole-cube rotation drift vs the canonical presentation orientation."""
        presentation = oracle_assembly.presentation_pose(self.asm_cfg)
        return logic.quat_angle_deg(
            self.data.xquat[self._cube_root], oracle_e1.cube_quat(presentation)
        )

    # -- weld surgery ----------------------------------------------------------

    def _unlock_moving_layer(self) -> None:
        """Free the presented layer: its welds move from the cube root to the hinge frame.

        The hinge is re-zeroed first (the frame carries no cubie between moves, so
        teleporting it is free) and the layer weld targets are taken from the
        *stored* (ideal) root weld targets: both welds then command the same pose,
        so the switch itself is a no-op for the constraints and the cube's
        bookkeeping stays at exact quarter-turn relposes instead of accumulating
        the physical weld deformation.
        """
        self.data.qpos[self._hinge_qadr] = 0.0
        self.data.qvel[self._hinge_dof] = 0.0
        self._mj.mj_forward(self.model, self.data)
        for name in self._moving_cubelets:
            rel_pos, rel_quat = self._weld_relpose(self._root_weld[name])
            self._set_weld_relpose(self._layer_weld[name], rel_pos, rel_quat)
            self.data.eq_active[self._root_weld[name]] = 0
            self.data.eq_active[self._layer_weld[name]] = 1

    def _commit_moving_layer(self, move: cube_logic.Move) -> None:
        """Re-weld the turned layer to the cube root at its commanded pose.

        The stored (ideal) layer relpose is rotated by the commanded
        ``direction * 90`` deg about the cube-frame z axis and written back as the
        root weld target. Committing the *commanded* quarter turn - instead of the
        measured pose - keeps every cubie's stored relpose an exact quarter turn
        of the solved layout, so the physical weld deformation cannot accumulate
        over a multi-move chain (the measured hinge angle is still the per-move
        gate). The hinge is then reset to 0, so the next move starts from a fresh
        {+-90} deg range, and the extracted state is compared with the expected
        ``apply(state, move)``.
        """
        angle = self.layer_angle_deg()
        snap_quat = logic.quat_about_axis(
            "z", math.radians(oracle_assembly.expected_hinge_deg(move))
        )
        for name in self._moving_cubelets:
            rel_pos, rel_quat = self._weld_relpose(self._layer_weld[name])
            self._set_weld_relpose(
                self._root_weld[name],
                logic.quat_rotate(snap_quat, np.asarray(rel_pos, dtype=float)),
                logic.quat_multiply(snap_quat, np.asarray(rel_quat, dtype=float)),
            )
            self.data.eq_active[self._root_weld[name]] = 1
            self.data.eq_active[self._layer_weld[name]] = 0
        self.data.qpos[self._hinge_qadr] = 0.0
        self.data.qvel[self._hinge_dof] = 0.0
        self._mj.mj_forward(self.model, self.data)
        self._move_angles.append(float(angle))
        self._move_errors.append(abs(float(angle) - oracle_assembly.expected_hinge_deg(move)))
        expected = cube_logic.apply(self._expected_state, move)
        self._expected_state = expected
        self._executed_moves.append(move)
        try:
            state = self.logical_state()
        except ValueError as error:
            self._state_match.append(False)
            self._record_state_error(error)
            return
        self._state_match.append(state == expected)

    # -- episode flow ----------------------------------------------------------

    def plan_for_seed(self, seed: int | None = None) -> list[oracle.Phase]:
        """Reset + scramble the cube, read its state, solve it, build the episode plan.

        The solver's move list is rewritten by `oracle_assembly.executable_moves`
        so the turner's *cumulative* wrist roll stays inside the joint range (a
        two-move chain is executed on the negative-roll side).
        """
        cfg = self.asm_cfg
        self._setup_model()
        pose = self.reset(seed=seed)
        state = self.logical_state()
        if state != self._scramble_state:
            raise RuntimeError(
                f"the scramble read back from the poses ({state}) differs from the "
                f"commanded one ({self._scramble_state})"
            )
        try:
            solver_moves = cube_solver.solve_moves(state, max_moves=cfg.max_solve_moves)
        except cube_solver.SolveError as error:
            raise ValueError(f"the scrambled state is not solvable: {error}") from error
        moves = oracle_assembly.executable_moves(cfg, solver_moves)
        if not cube_logic.is_solved(cube_logic.apply_moves(state, moves)):
            raise RuntimeError(
                f"the executable move list {[m.value for m in moves]} does not solve the "
                f"scrambled state {state}"
            )
        self._planned_moves = tuple(moves)
        return oracle_assembly.build_assembly_plan(pose, cfg, moves)

    def run_assembly(self, seed: int | None = None) -> AssemblyEpisodeResult:
        """Run one full assembly episode: scramble -> solve -> execute -> gates."""
        plan = self.plan_for_seed(seed)
        result = super().run_episode(plan, seed=seed)
        assert isinstance(result, AssemblyEpisodeResult)
        return result

    # -- phase checks ----------------------------------------------------------

    def _phase_check(self, ph: oracle.Phase) -> str | None:
        """Evaluate an assembly phase-end predicate; returns a failure label or None."""
        fail = super()._phase_check(ph)  # the reused E1 pick/lift checks
        if fail is not None:
            return fail
        cfg = self.asm_cfg
        force = cfg.grip_contact_min_force
        if ph.check == oracle_assembly.CHECK_TURNER_GRIP:
            self.turner_grip_pads = self.pads_on_cube(cfg.turner_side, force)
            if self.turner_grip_pads < cfg.turner_grip_min_pads:
                return "turner_grip_failed"
        elif ph.check == oracle_assembly.CHECK_MOVE_TURNED:
            move = getattr(ph, "move", None)
            if move is None:
                return "move_label_missing"
            if not oracle_assembly.move_turn_ok(self.layer_angle_deg(), move, cfg):
                return f"move_turn_failed({self.layer_angle_deg():.2f}deg)"
            if self.pads_on_cube(cfg.holder_side, force) < 2:
                return "holder_lost_during_roll"
        elif ph.check == oracle_assembly.CHECK_TURNER_RELEASED:
            if self.pads_on_cube(cfg.turner_side, 0.0) > 0:
                return "turner_release_failed"
            if self.pads_on_cube(cfg.holder_side, force) < 2:
                return "holder_lost_during_release"
        return None

    def _latch_phase_check(self, ph: oracle.Phase) -> None:
        """Book-keep the grips/weld switches whose phase-end check just passed."""
        cfg = self.asm_cfg
        if ph.check == oracle_assembly.CHECK_HOLDER_GRIP:
            self._latched[cfg.holder_side] = True
        elif ph.check == oracle_assembly.CHECK_HOLDER_LIFTED:
            self._holder_lifted = True
        elif ph.check == oracle_assembly.CHECK_TURNER_GRIP:
            self._latched[cfg.turner_side] = True
            self._unlock_moving_layer()
        elif ph.check == oracle_assembly.CHECK_MOVE_TURNED:
            move = getattr(ph, "move", None)
            if move is not None:
                self._commit_moving_layer(move)
        elif ph.check == oracle_assembly.CHECK_TURNER_RELEASED:
            self._turner_released = True

    # -- gates / result --------------------------------------------------------

    def _final_gates(self) -> tuple[bool, list[str]]:
        """Assembly final success gates (see `oracle_assembly.final_success`)."""
        cfg = self.asm_cfg
        force = cfg.grip_contact_min_force
        state: cube_logic.State | None = None
        try:
            state = self.logical_state()
        except ValueError as error:
            self._record_state_error(error)
        solved = state is not None and cube_logic.is_solved(state)
        # The end state must be exactly the state the committed move list
        # predicts (`_expected_state`); the per-commit flags are reported for
        # diagnostics, but the cube is still relaxing under the pads when a commit
        # happens, so only the settled end state is authoritative.
        state_matches_plan = state is not None and state == self._expected_state
        self._solved = solved
        self._logical_state = state
        v, w = self.cubelet_speeds()
        return oracle_assembly.final_success(
            solved=solved,
            state_matches_plan=state_matches_plan,
            state_error=self._state_error,
            weld_dev_mm=self.cubelet_deviation_mm(),
            holder_pads_touching_cube=self.pads_on_cube(cfg.holder_side, force),
            turner_pads_touching_cube=self.pads_on_cube(cfg.turner_side, 0.0),
            move_errors_deg=tuple(self._move_errors),
            cube_center=self.cube_center(),
            cube_rotation_deg=self.cube_rotation_deg(),
            cubelet_speed=v,
            cubelet_wspeed=w,
            finite=self.is_finite(),
            torques_saturated=self.torques_saturated(),
            forbidden_contacts=self.forbidden_contact(),
            cfg=cfg,
        )

    def _finish(
        self,
        result: E1EpisodeResult,
        success: bool,
        reason: str,
        phase: str,
        steps: int,
        pose: oracle_e1.CubeLay,
        violations: list[str] | None = None,
    ) -> AssemblyEpisodeResult:
        """Fill the E1 measurement fields and wrap the result in the assembly type."""
        filled = super()._finish(result, success, reason, phase, steps, pose, violations)
        out = AssemblyEpisodeResult(**vars(filled))
        out.scramble_moves = oracle_assembly.move_tokens(self._scramble_moves)
        out.planned_moves = oracle_assembly.move_tokens(getattr(self, "_planned_moves", ()))
        out.executed_moves = oracle_assembly.move_tokens(tuple(self._executed_moves))
        out.move_angles_deg = tuple(float(value) for value in self._move_angles)
        out.move_errors_deg = tuple(float(value) for value in self._move_errors)
        out.state_match = tuple(bool(value) for value in self._state_match)
        out.solved = bool(self._solved)
        out.expected_solved = self._expected_state == cube_logic.SOLVED
        out.final_state = _state_payload(self._logical_state)
        out.state_error = self._state_error
        out.weld_dev_mm = float(self.cubelet_deviation_mm())
        out.turner_grip_pads = int(self.turner_grip_pads)
        return out
