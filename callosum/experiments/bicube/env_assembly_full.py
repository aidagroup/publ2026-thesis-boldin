"""Unified table scene environment + the full 2x2 solve executor (PLAN.md Step 3.10).

`AssemblyFullEnv` executes the full solution of a real 2x2 solver on the unified
table scene with the full three-axis cube asset:

1. `reset` lays the cube on the tabletop (the E1 reset) and applies a random
   full-group scramble **kinematically** (12-16 quarter turns over the 12-move
   set; the eight cubie freejoints and the cube-root welds are written from
   `cube_logic.cubie_poses`, so the cube is rigid and physically scrambled while
   its outer box - and therefore the E1 pick/lift geometry - is unchanged).
2. `plan_for_seed` reads the combinatorial state back from the actual cubie poses,
   solves it optimally with `cube_solver_full.solve_moves`, rewrites the move list
   for the wrist range (`oracle_assembly_full.executable_moves`), and sets the
   cube's *initial presentation* on the table to the first move's presentation
   (a setup step, like the scramble itself: no robot action).
3. The holder (left) picks the cube up and lifts it to the E1 working height
   once; it keeps holding it for the whole solve.
4. For every presentation group (maximal run of moves that turn the same layer)
   the turner (right) approaches the presented layer, grips it, the environment
   switches that layer's four root welds to the group's axis hinge frame
   (`layer_weld_{x,y,z}`), the turner rolls its wrist by ``sign * direction * 90``
   deg (the E1 side-layer-turn primitive, verified per axis by
   `smoke_layer_axes`), the environment commits the commanded quarter turn back
   to the cube root, resets the hinge and compares the state read back from the
   real cubie poses with ``cube_logic.apply``.
5. Between presentation groups the cube has to be re-presented (a different layer
   must face the turner).

Kinematic re-presentation placeholder (explicitly marked)
---------------------------------------------------------
Rotating the whole cube in space is physically impossible for these 5-DOF arms
(no re-grasp/reorientation primitive; PLAN.md Steps 3.5/3.7). An axis change is
therefore implemented as a **kinematic placeholder**: the turner retreats to its
home and the environment re-places the cube - cube root plus the eight cubie
joints, consistently derived from the logical state and the new presentation - at
the working height (`_place_presentation`). The holder keeps its grip across the
re-placement: a 90 deg rotation about the cube centre is an exact symmetry of the
cube's *outer* body (a cube maps onto itself), so the pads still press the same
flat box faces; the re-placement also re-seats the cube on the canonical
presentation pose, which is where the world-fixed turner targets are verified.
The placeholder counts as one presentation change in the robot cost, and the
cube's drift measured just before the re-placement (after the open-pad retreat,
which is the phase that could drag it) is reported and gated.

The turner's retreat is deliberately staged (the E1/assembly lesson: any open-pad
path through the cube's height band sweeps it, and the turner cannot back off
along its own approach axis - the arm sits on a joint limit there, measured on
the pod): the *holder* first pulls the cube away from the turner along world
``-y`` (its IK tracks that pull with ~1 mm residual), the turner lifts straight
up with its rolled orientation (its pads pass beside the pulled-away cube and end
above it), only then unwinds its wrist roll on the way to its home, and finally
the holder brings the cube back to its work pose, where the kinematic
re-placement happens.

Physics telemetry recorded per episode: per-move hinge angles and errors, the
state match after every committed move, the holder/turner pad counts per move,
the cube's height/xy over the whole solve, weld deviation, whole-cube rotation
vs the last presentation, forbidden contacts, re-presentation drifts and the
final solved state. `run_full_solve(seed)` returns a `FullSolveEpisodeResult`.

mujoco is imported lazily by `env2` (through `env_e1`/`env_assembly`), so the
pure oracle/config tests stay importable in CI, which installs only dev extras.
"""

from __future__ import annotations

import math
import pathlib
from dataclasses import dataclass

import numpy as np

from callosum.experiments.bicube import (
    cube_logic,
    cube_solver_full,
    logic,
    oracle,
    oracle_e1,
)
from callosum.experiments.bicube import (
    oracle_assembly_full as oaf,
)
from callosum.experiments.bicube.assembly_full_config import AssemblyFullConfig
from callosum.experiments.bicube.env_assembly import AssemblyCubeEnv, AssemblyEpisodeResult
from callosum.experiments.bicube.env_e1 import E1CubeEnv, E1EpisodeResult
from callosum.experiments.bicube.scene_config import (
    LAYER_AXES_FULL,
    layer_frame_name,
    layer_hinge_name,
    layer_servo_name,
    layer_weld_name,
)
from callosum.experiments.bicube.scene_xml import default_scene_path


def _quat_conjugate(quat: np.ndarray) -> np.ndarray:
    """Conjugate (= inverse for a unit quaternion) in MuJoCo (w, x, y, z) order."""
    return np.array([quat[0], -quat[1], -quat[2], -quat[3]])


@dataclass
class FullSolveEpisodeResult(AssemblyEpisodeResult):
    """Outcome and metrics of one full 2x2 solve episode.

    Extends the assembly result with the solver/execution bookkeeping: the
    solver's optimal length, the presentation groups, the per-move hinge angles,
    axes and pad counts, the re-presentation placeholder drifts and the cube's
    height/xy extremes over the whole solve.
    """

    solver_moves: tuple[str, ...] = ()
    optimal_length: int = 0
    quarter_turns: int = 0
    planned_presentation_changes: int = 0
    presentation_changes: int = 0
    presentations: tuple[str, ...] = ()
    executed_presentations: tuple[str, ...] = ()
    move_axes: tuple[str, ...] = ()
    move_hinge_angles_deg: tuple[float, ...] = ()
    move_turner_pads: tuple[int, ...] = ()
    move_holder_pads: tuple[int, ...] = ()
    representation_retreat_drifts_mm: tuple[float, ...] = ()
    representation_retreat_rots_deg: tuple[float, ...] = ()
    representation_drifts_mm: tuple[float, ...] = ()
    representation_rots_deg: tuple[float, ...] = ()
    min_cube_z: float = 0.0
    max_cube_xy: float = 0.0


class AssemblyFullEnv(AssemblyCubeEnv):
    """Single-world MuJoCo env for the full 12-move 2x2 solve executor."""

    def __init__(
        self,
        cfg: AssemblyFullConfig | None = None,
        xml_path: str | pathlib.Path | None = None,
    ) -> None:
        # The presentation the next `reset` places the cube in (set by
        # `plan_for_seed` after the solver run) and an explicit scramble override
        # (the presentation-coverage smoke mode). Both are read by the resets that
        # the base constructor already performs.
        self._reset_presentation: oaf.Presentation | None = None
        self._forced_scramble: tuple[cube_logic.Move, ...] | None = None
        # Plan-level fields set by `plan_for_seed`; they must survive the reset
        # that the episode executor performs before running the plan.
        self._solver_moves: tuple[cube_logic.Move, ...] = ()
        self._optimal_length = 0
        cfg = AssemblyFullConfig() if cfg is None else cfg
        if not isinstance(cfg, AssemblyFullConfig):
            raise TypeError(
                f"AssemblyFullEnv needs an AssemblyFullConfig, got {type(cfg).__name__}"
            )
        super().__init__(cfg=cfg, xml_path=xml_path if xml_path else default_scene_path())

    @property
    def full_cfg(self) -> AssemblyFullConfig:
        """The full-solve configuration (narrowed type of ``self.cfg``)."""
        cfg = self.cfg
        assert isinstance(cfg, AssemblyFullConfig)
        return cfg

    # -- model / scene setup ---------------------------------------------------

    def _setup_model(self) -> None:
        """E1/assembly model surgery plus the full three-axis layer bookkeeping."""
        if getattr(self, "_full_model_ready", False):
            return
        super()._setup_model()  # E1 surgery + the z-only assembly bookkeeping
        mj, m = self._mj, self.model

        def obj_id(obj, name: str) -> int:
            oid = int(mj.mj_name2id(m, obj, name))
            if oid < 0:
                raise ValueError(f"{self.xml_path}: object {name!r} not found")
            return oid

        self._axis_hinge: dict[str, int] = {}
        self._axis_hinge_qadr: dict[str, int] = {}
        self._axis_hinge_dof: dict[str, int] = {}
        self._axis_frame: dict[str, int] = {}
        self._axis_welds: dict[str, dict[str, int]] = {}
        for axis in LAYER_AXES_FULL:
            # All three layer servos are passive: the hand is the only thing that
            # may drive a hinge (in full mode every axis is used).
            servo = obj_id(mj.mjtObj.mjOBJ_ACTUATOR, layer_servo_name(axis))
            m.actuator_forcerange[servo] = (0.0, 0.0)
            joint = obj_id(mj.mjtObj.mjOBJ_JOINT, layer_hinge_name(axis))
            self._axis_hinge[axis] = joint
            self._axis_hinge_qadr[axis] = int(m.jnt_qposadr[joint])
            self._axis_hinge_dof[axis] = int(m.jnt_dofadr[joint])
            self._axis_frame[axis] = obj_id(mj.mjtObj.mjOBJ_BODY, layer_frame_name(axis))
            self._axis_welds[axis] = {
                name: obj_id(mj.mjtObj.mjOBJ_EQUALITY, layer_weld_name(axis, name))
                for name in logic.cubelet_names()
            }
        self._moving_cubelets: tuple[str, ...] = ()
        self._moving_axis: str = "z"
        self._full_model_ready = True

    # -- reset / scramble ------------------------------------------------------

    def reset(self, seed: int | None = None) -> oracle_e1.CubeLay:
        """E1 reset, kinematic full-group scramble, initial presentation placement."""
        pose = super().reset(seed=seed)  # E1 reset + `_scramble`
        presentation = self._reset_presentation
        if presentation is not None:
            self._place_presentation(presentation, in_air=False)
        return pose

    def _reset_welds(self) -> None:
        """Assembled cube with the asset's nominal weld relposes (all three axes)."""
        identity = np.array([1.0, 0.0, 0.0, 0.0])
        for name in logic.cubelet_names():
            nominal = np.asarray(self._nominal[name], dtype=float)
            self._set_weld_relpose(self._root_weld[name], nominal, identity)
            self.data.eq_active[self._root_weld[name]] = 1
            for axis in LAYER_AXES_FULL:
                self._set_weld_relpose(self._axis_welds[axis][name], nominal, identity)
                self.data.eq_active[self._axis_welds[axis][name]] = 0

    def _reset_episode_state(self, pose: oracle_e1.CubeLay) -> None:
        """Assembly bookkeeping plus the full-solve telemetry and presentation state."""
        super()._reset_episode_state(pose)
        self._cube_reference_quat: np.ndarray | None = None
        self._cube_reference_centre: np.ndarray | None = None
        self._work_offset: np.ndarray | None = None
        self._current_presentation: oaf.Presentation | None = None
        self._release_centre: np.ndarray | None = None
        self._release_quat: np.ndarray | None = None
        self._presentation_drifts: list[float] = []
        self._presentation_rots: list[float] = []
        self._presentation_totals: list[float] = []
        self._presentation_total_rots: list[float] = []
        self._executed_presentations: list[oaf.Presentation] = []
        self._move_holder_pads: list[int] = []
        self._move_turner_pads: list[int] = []
        self._min_cube_z = float("inf")
        self._max_cube_xy = 0.0

    def _scramble(self, pose: oracle_e1.CubeLay, seed: int | None) -> None:
        """Place the eight cubies at the poses of a random full-group scrambled state."""
        cfg = self.full_cfg
        forced = self._forced_scramble
        if forced is None:
            rng = np.random.default_rng(seed)
            moves = oaf.random_scramble(cfg, rng)
        else:
            moves = tuple(forced)
        state = cube_logic.apply_moves(cube_logic.SOLVED, moves)
        centre = np.asarray(self.data.xpos[self._cube_root], dtype=float).copy()
        frame = np.asarray(self.data.xquat[self._cube_root], dtype=float).copy()
        self._place_cube_state(centre, frame, state)
        self._step_physics(int(cfg.assembly_settle_steps))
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

    # -- kinematic cube placement ---------------------------------------------

    def _place_cube_state(
        self, centre: np.ndarray, quat: np.ndarray, state: cube_logic.State
    ) -> None:
        """Write a whole cube (root + cubies + welds) into the model at one pose.

        Sets the cube root pose, the eight cubie freejoint poses
        (`cube_logic.cubie_poses`), every root weld relpose (cubie pose relative
        to the cube root) and zeroes the three layer hinges and all velocities.
        The layer welds are left inactive: they are re-targeted from the root
        welds when a move unlocks its layer.
        """
        centre = np.asarray(centre, dtype=float)
        quat = np.asarray(quat, dtype=float)
        quat = quat / float(np.linalg.norm(quat))
        root_jnt = int(self.model.body_jntadr[self._cube_root])
        root_qadr = int(self.model.jnt_qposadr[root_jnt])
        root_vadr = int(self.model.jnt_dofadr[root_jnt])
        self.data.qpos[root_qadr : root_qadr + 3] = centre
        self.data.qpos[root_qadr + 3 : root_qadr + 7] = quat
        self.data.qvel[root_vadr : root_vadr + 6] = 0.0
        frame_inv = _quat_conjugate(quat)
        poses = cube_logic.cubie_poses(state, centre, quat)
        for name, (pos, quat_c) in poses.items():
            body = self._cubelet_bodies[name]
            body_jnt = int(self.model.body_jntadr[body])
            jadr = int(self.model.jnt_qposadr[body_jnt])
            vadr = int(self.model.jnt_dofadr[body_jnt])
            self.data.qpos[jadr : jadr + 3] = pos
            self.data.qpos[jadr + 3 : jadr + 7] = quat_c
            self.data.qvel[vadr : vadr + 6] = 0.0
            rel_pos = logic.quat_rotate(frame_inv, np.asarray(pos, dtype=float) - centre)
            rel_quat = logic.quat_multiply(frame_inv, np.asarray(quat_c, dtype=float))
            self._set_weld_relpose(self._root_weld[name], rel_pos, rel_quat)
            self.data.eq_active[self._root_weld[name]] = 1
            for axis in LAYER_AXES_FULL:
                self.data.eq_active[self._axis_welds[axis][name]] = 0
        for axis in LAYER_AXES_FULL:
            self.data.qpos[self._axis_hinge_qadr[axis]] = 0.0
            self.data.qvel[self._axis_hinge_dof[axis]] = 0.0
        self._mj.mj_forward(self.model, self.data)

    def _step_physics(self, steps: int) -> None:
        """Advance the simulation by ``steps`` physics steps."""
        for _ in range(int(steps)):
            self._mj.mj_step(self.model, self.data)

    def _place_presentation(self, presentation: oaf.Presentation, *, in_air: bool) -> None:
        """KINEMATIC re-presentation placeholder: put the cube into ``presentation``.

        The cube root and the eight cubie joints are re-written from the current
        logical state and the presentation's lattice orientation, at the working
        height (``in_air``, between presentation groups) or at the jittered table
        pose (the initial setup, before the holder picks the cube up). This is a
        placeholder for the missing whole-cube reorientation primitive: the arms
        cannot rotate the cube in space, so the environment rotates it directly.
        The holder keeps holding the cube across an in-air re-placement (a 90 deg
        rotation about the cube centre maps the cube's outer body onto itself, so
        the pads still press the same flat box faces).

        The in-air placement restores the cube to the *measured* work pose of the
        lift (the canonical work height plus the lifted cube's own offset, see
        ``_work_offset``), not the bare canonical pose: the E1/assembly turner
        grasp is verified with that offset, and re-centring the cube at the bare
        canonical pose shrinks the single-pad layer strip grip from ~10 mm to
        2.7 mm (measured on the pod), which makes the turn slip. Restoring the
        same offset every time also stops the per-group drift from accumulating.
        """
        cfg = self.full_cfg
        state = self._expected_state
        if in_air:
            offset = self._work_offset
            if offset is None:  # pragma: no cover - set right after the lift
                offset = np.zeros(3)
            centre = np.array([0.0, 0.0, float(cfg.work_height)]) + np.asarray(offset, dtype=float)
            quat = oaf.presentation_quat(presentation)
        else:
            pose = self._pose
            centre = np.asarray(pose.center, dtype=float)
            quat = logic.quat_multiply(
                logic.quat_about_axis("z", pose.yaw_rad), oaf.presentation_quat(presentation)
            )
        self._place_cube_state(centre, quat, state)
        self._step_physics(int(cfg.presentation_settle_steps))
        read_back = self.logical_state()
        if read_back != state:
            raise RuntimeError(
                f"the kinematic re-presentation to {presentation.name} changed the logical "
                f"state: {read_back} != {state}"
            )
        self._cube_reference_quat = np.asarray(quat, dtype=float).copy()
        self._cube_reference_centre = np.asarray(centre, dtype=float).copy()
        self._current_presentation = presentation

    def _measure_pose_drift(self, centre: np.ndarray, quat: np.ndarray) -> tuple[float, float]:
        """Cube drift (mm, deg) relative to a reference pose."""
        now_centre = self.cube_center()
        now_quat = np.asarray(self.data.xquat[self._cube_root], dtype=float)
        drift_mm = 1000.0 * float(np.linalg.norm(now_centre - np.asarray(centre, dtype=float)))
        rot_deg = logic.quat_angle_deg(now_quat, np.asarray(quat, dtype=float))
        return drift_mm, rot_deg

    # -- measurements ----------------------------------------------------------

    def cubelet_deviation_mm(self) -> float:
        """Max cubie deviation (mm) from its active weld target (root or any axis frame)."""
        worst = 0.0
        for name, body in self._cubelet_bodies.items():
            found = False
            candidates: list[tuple[int, int]] = [(self._root_weld[name], self._cube_root)]
            candidates.extend(
                (self._axis_welds[axis][name], self._axis_frame[axis]) for axis in LAYER_AXES_FULL
            )
            for eid, parent in candidates:
                if not int(self.data.eq_active[eid]):
                    continue
                rel_pos, _rel_quat = self._weld_relpose(eid)
                expect = self.data.xpos[parent] + logic.quat_rotate(
                    self.data.xquat[parent], rel_pos
                )
                worst = max(worst, float(np.linalg.norm(self.data.xpos[body] - expect)))
                found = True
                break
            if not found:
                return float("inf")
        return 1000.0 * worst

    def cube_rotation_deg(self) -> float:
        """Whole-cube rotation drift vs the last presentation's canonical orientation."""
        reference = self._cube_reference_quat
        if reference is None:
            return 0.0
        return logic.quat_angle_deg(self.data.xquat[self._cube_root], reference)

    def axis_angle_deg(self, axis: str) -> float:
        """Current hinge angle (deg) of one cube axis' layer mechanism."""
        return math.degrees(float(self.data.qpos[self._axis_hinge_qadr[axis]]))

    def _record_tick(self) -> None:
        """E1 per-tick bookkeeping plus the cube's height/xy extremes while held."""
        super()._record_tick()
        if self._holder_lifted:
            centre = self.cube_center()
            self._min_cube_z = min(self._min_cube_z, float(centre[2]))
            self._max_cube_xy = max(self._max_cube_xy, float(np.linalg.norm(centre[:2])))

    # -- weld surgery (per move's layer/axis) ----------------------------------

    def _unlock_layer(self, move: cube_logic.Move) -> None:
        """Free the move's layer: its root welds switch to the move's axis hinge frame.

        The hinge is re-zeroed first (the frame carries no cubie between moves)
        and the layer weld targets are copied from the *stored* (ideal) root weld
        targets, so the switch itself is a no-op for the constraints and the
        cube's bookkeeping stays at exact quarter-turn relposes instead of
        accumulating the physical weld deformation (the assembly mechanics).
        """
        presentation = oaf.presentation_of_move(move)
        axis = presentation.axis_letter
        # the *bodies* currently occupying the layer slots: on a full-group
        # scramble they are a mixture of home cubies (see `presented_bodies`)
        moving = oaf.presented_bodies(self._expected_state, presentation)
        self.data.qpos[self._axis_hinge_qadr[axis]] = 0.0
        self.data.qvel[self._axis_hinge_dof[axis]] = 0.0
        self._mj.mj_forward(self.model, self.data)
        for name in moving:
            rel_pos, rel_quat = self._weld_relpose(self._root_weld[name])
            self._set_weld_relpose(self._axis_welds[axis][name], rel_pos, rel_quat)
            self.data.eq_active[self._root_weld[name]] = 0
            self.data.eq_active[self._axis_welds[axis][name]] = 1
        self._moving_cubelets = moving
        self._moving_axis = axis

    def _commit_layer(self, move: cube_logic.Move) -> None:
        """Re-weld the turned layer to the cube root at its commanded quarter turn.

        The stored (ideal) layer relposes are rotated by the commanded
        ``direction * 90`` deg about the move's positive cube axis and written
        back as the root weld targets (exact lattice rotations, so the physical
        weld deformation cannot accumulate); the hinge is reset to 0 so the next
        move of the group starts from a fresh {+-90} deg range. The state read
        back from the real cubie poses is compared with ``apply(state, move)``.
        """
        presentation = oaf.presentation_of_move(move)
        axis = presentation.axis_letter
        angle = self.axis_angle_deg(axis)
        snap_quat = logic.quat_about_axis(axis, math.radians(oaf.expected_hinge_deg(move)))
        for name in self._moving_cubelets:
            rel_pos, rel_quat = self._weld_relpose(self._axis_welds[axis][name])
            self._set_weld_relpose(
                self._root_weld[name],
                logic.quat_rotate(snap_quat, np.asarray(rel_pos, dtype=float)),
                logic.quat_multiply(snap_quat, np.asarray(rel_quat, dtype=float)),
            )
            self.data.eq_active[self._root_weld[name]] = 1
            self.data.eq_active[self._axis_welds[axis][name]] = 0
        self.data.qpos[self._axis_hinge_qadr[axis]] = 0.0
        self.data.qvel[self._axis_hinge_dof[axis]] = 0.0
        self._mj.mj_forward(self.model, self.data)
        self._move_angles.append(float(angle))
        self._move_errors.append(abs(float(angle) - oaf.expected_hinge_deg(move)))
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

    def plan_for_seed(
        self,
        seed: int | None = None,
        scramble: tuple[cube_logic.Move, ...] | None = None,
    ) -> list[oracle.Phase]:
        """Reset + scramble + solve, then build the whole-episode execution plan.

        ``scramble`` overrides the seeded random scramble (the presentation
        coverage smoke mode uses single-move scrambles to exercise every move).
        The cube's initial presentation is set to the first executable move's
        presentation while the cube still lies on the table (a setup step, not a
        robot action).
        """
        cfg = self.full_cfg
        self._setup_model()
        self._reset_presentation = None
        self._forced_scramble = None if scramble is None else tuple(scramble)
        pose = self.reset(seed=seed)
        state = self.logical_state()
        if state != self._scramble_state:
            raise RuntimeError(
                f"the scramble read back from the poses ({state}) differs from the "
                f"commanded one ({self._scramble_state})"
            )
        try:
            solver_moves = cube_solver_full.solve_moves(state, max_moves=cfg.max_solve_moves)
        except cube_solver_full.SolveError as error:
            raise ValueError(f"the scrambled state is not solvable: {error}") from error
        executable = oaf.executable_moves(cfg, solver_moves)
        if not cube_logic.is_solved(cube_logic.apply_moves(state, executable)):
            raise RuntimeError(
                f"the executable move list {oaf.move_tokens(executable)} does not solve the "
                f"scrambled state {state}"
            )
        self._solver_moves = tuple(solver_moves)
        self._planned_moves = tuple(executable)
        self._optimal_length = len(solver_moves)
        if executable:
            self._reset_presentation = oaf.presentation_of_move(executable[0])
            self._place_presentation(self._reset_presentation, in_air=False)
        return oaf.build_full_plan(pose, cfg, executable)

    def run_full_solve(
        self,
        seed: int | None = None,
        scramble: tuple[cube_logic.Move, ...] | None = None,
    ) -> FullSolveEpisodeResult:
        """Run one full-solve episode: scramble -> solve -> execute -> gates."""
        plan = self.plan_for_seed(seed=seed, scramble=scramble)
        result = super().run_episode(plan, seed=seed)
        assert isinstance(result, FullSolveEpisodeResult)
        return result

    # -- phase checks ----------------------------------------------------------

    def _phase_check(self, ph: oracle.Phase) -> str | None:
        """Evaluate a full-solve phase-end predicate; returns a failure label or None."""
        fail = E1CubeEnv._phase_check(self, ph)  # the reused E1 pick/lift checks
        if fail is not None:
            return fail
        cfg = self.full_cfg
        force = cfg.grip_contact_min_force
        if ph.check == oaf.CHECK_TURNER_GRIP:
            self._move_turner_pads.append(self.pads_on_cube(cfg.turner_side, force))
            self.turner_grip_pads = self._move_turner_pads[-1]
            if self._move_turner_pads[-1] < cfg.turner_grip_min_pads:
                return "turner_grip_failed"
        elif ph.check == oaf.CHECK_MOVE_TURNED:
            move = getattr(ph, "move", None)
            if move is None:
                return "move_label_missing"
            axis = oaf.presentation_of_move(move).axis_letter
            angle = self.axis_angle_deg(axis)
            if not oaf.move_turn_ok(angle, move, cfg):
                return f"move_turn_failed({angle:.2f}deg)"
            self._move_holder_pads.append(self.pads_on_cube(cfg.holder_side, force))
            if self._move_holder_pads[-1] < 2:
                return "holder_lost_during_roll"
        elif ph.check == oaf.CHECK_TURNER_RELEASED:
            if self.pads_on_cube(cfg.turner_side, 0.0) > 0:
                return "turner_release_failed"
            if self.pads_on_cube(cfg.holder_side, force) < 2:
                return "holder_lost_during_release"
        elif ph.check in (oaf.CHECK_PRESENTATION_CLEAR, oaf.CHECK_REPRESENTED):
            if ph.check == oaf.CHECK_REPRESENTED and getattr(ph, "presentation", None) is None:
                return "presentation_label_missing"
            if self.pads_on_cube(cfg.turner_side, 0.0) > 0:
                return "turner_not_clear_for_representation"
            if self.pads_on_cube(cfg.holder_side, force) < 2:
                return "holder_lost_before_representation"
            try:
                state = self.logical_state()
            except ValueError as error:
                self._record_state_error(error)
                return "state_unreadable_before_representation"
            if state != self._expected_state:
                return "state_before_representation_mismatch"
        return None

    def _latch_phase_check(self, ph: oracle.Phase) -> None:
        """Book-keep the grips/weld switches and perform the re-presentation placeholder."""
        cfg = self.full_cfg
        if ph.check == oaf.CHECK_HOLDER_GRIP:
            self._latched[cfg.holder_side] = True
        elif ph.check == oaf.CHECK_HOLDER_LIFTED:
            self._holder_lifted = True
            # The lifted cube's actual work pose: the canonical work height plus
            # the cube's own offset in the holder's grip. This offset is part of
            # the verified E1 layer grasp (it widens the turner's pad strip) and
            # every in-air re-presentation restores exactly this pose.
            self._work_offset = self.cube_center() - np.array([0.0, 0.0, float(cfg.work_height)])
            # The first presentation group's drift reference.
            if self._current_presentation is not None:
                self._cube_reference_quat = oaf.presentation_quat(self._current_presentation)
                self._cube_reference_centre = self.cube_center()
        elif ph.check == oaf.CHECK_TURNER_GRIP:
            move = getattr(ph, "move", None)
            if move is None:
                raise RuntimeError(f"{ph.name}: turner grip phase without a move label")
            self._latched[cfg.turner_side] = True
            self._unlock_layer(move)
        elif ph.check == oaf.CHECK_MOVE_TURNED:
            move = getattr(ph, "move", None)
            if move is not None:
                self._commit_layer(move)
        elif ph.check == oaf.CHECK_TURNER_RELEASED:
            self._turner_released = True
            self._release_centre = self.cube_center()
            self._release_quat = np.asarray(self.data.xquat[self._cube_root], dtype=float).copy()
        elif ph.check == oaf.CHECK_PRESENTATION_CLEAR:
            self._measure_pull_retreat_drift()
        elif ph.check == oaf.CHECK_REPRESENTED:
            presentation = getattr(ph, "presentation", None)
            if presentation is None:
                raise RuntimeError(f"{ph.name}: presentation phase without a label")
            self._re_present(presentation)

    def _measure_pull_retreat_drift(self) -> None:
        """Drift of the pull + turner retreat vs the release pose (gated telemetry).

        The expected pose is the cube pose at the end of the last move's release
        translated by the commanded holder pull, so the measured drift isolates
        the two motions that could drag the cube (the pull through the open pads
        and the turner's open-pad retreat), not the turn-induced drift of the
        group.
        """
        cfg = self.full_cfg
        if self._release_centre is None or self._release_quat is None:
            self._presentation_drifts.append(0.0)
            self._presentation_rots.append(0.0)
            return
        expected_centre = np.asarray(self._release_centre, dtype=float) + np.array(
            [0.0, -float(cfg.holder_pull_y), 0.0]
        )
        centre = self.cube_center()
        quat = np.asarray(self.data.xquat[self._cube_root], dtype=float)
        self._presentation_drifts.append(1000.0 * float(np.linalg.norm(centre - expected_centre)))
        self._presentation_rots.append(logic.quat_angle_deg(quat, self._release_quat))

    def _re_present(self, presentation: oaf.Presentation) -> None:
        """Record the return-to-canonical drift, then perform the kinematic re-presentation."""
        reference_quat = self._cube_reference_quat
        reference_centre = self._cube_reference_centre
        if reference_quat is not None and reference_centre is not None:
            drift_mm, rot_deg = self._measure_pose_drift(reference_centre, reference_quat)
            self._presentation_totals.append(float(drift_mm))
            self._presentation_total_rots.append(float(rot_deg))
        self._executed_presentations.append(presentation)
        self._place_presentation(presentation, in_air=True)

    # -- gates / result --------------------------------------------------------

    def _final_gates(self) -> tuple[bool, list[str]]:
        """Full-solve final gates (see `oracle_assembly_full.final_success`)."""
        cfg = self.full_cfg
        force = cfg.grip_contact_min_force
        state: cube_logic.State | None = None
        try:
            state = self.logical_state()
        except ValueError as error:
            self._record_state_error(error)
        solved = state is not None and cube_logic.is_solved(state)
        state_matches_plan = state is not None and state == self._expected_state
        self._solved = solved
        self._logical_state = state
        v, w = self.cubelet_speeds()
        min_cube_z = self._min_cube_z if self._min_cube_z != float("inf") else 0.0
        return oaf.final_success(
            solved=solved,
            state_matches_plan=state_matches_plan,
            state_error=self._state_error,
            optimal_length=int(self._optimal_length),
            quarter_turns=len(self._executed_moves),
            move_errors_deg=tuple(self._move_errors),
            weld_dev_mm=self.cubelet_deviation_mm(),
            holder_pads_touching_cube=self.pads_on_cube(cfg.holder_side, force),
            turner_pads_touching_cube=self.pads_on_cube(cfg.turner_side, 0.0),
            cube_center=self.cube_center(),
            cube_rotation_deg=self.cube_rotation_deg(),
            cubelet_speed=v,
            cubelet_wspeed=w,
            finite=self.is_finite(),
            torques_saturated=self.torques_saturated(),
            forbidden_contacts=self.forbidden_contact(),
            presentation_drifts_mm=tuple(self._presentation_drifts),
            presentation_rots_deg=tuple(self._presentation_rots),
            min_cube_z=float(min_cube_z),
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
    ) -> FullSolveEpisodeResult:
        """Fill the E1/assembly measurement fields and wrap in the full-solve result type."""
        filled = super()._finish(result, success, reason, phase, steps, pose, violations)
        out = FullSolveEpisodeResult(**vars(filled))
        planned = tuple(getattr(self, "_planned_moves", ()))
        groups = oaf.presentation_groups(planned)
        out.solver_moves = oaf.move_tokens(getattr(self, "_solver_moves", ()))
        out.optimal_length = int(getattr(self, "_optimal_length", 0))
        out.quarter_turns = len(out.executed_moves)
        out.presentations = tuple(presentation.name for presentation, _ in groups)
        out.planned_presentation_changes = max(0, len(groups) - 1)
        out.executed_presentations = tuple(p.name for p in self._executed_presentations)
        out.presentation_changes = len(self._executed_presentations)
        out.move_axes = tuple(
            oaf.presentation_of_move(move).axis_letter for move in self._executed_moves
        )
        out.move_hinge_angles_deg = tuple(float(value) for value in self._move_angles)
        out.move_turner_pads = tuple(int(value) for value in self._move_turner_pads)
        out.move_holder_pads = tuple(int(value) for value in self._move_holder_pads)
        out.representation_retreat_drifts_mm = tuple(
            float(value) for value in self._presentation_drifts
        )
        out.representation_retreat_rots_deg = tuple(
            float(value) for value in self._presentation_rots
        )
        out.representation_drifts_mm = tuple(float(value) for value in self._presentation_totals)
        out.representation_rots_deg = tuple(float(value) for value in self._presentation_total_rots)
        out.min_cube_z = 0.0 if self._min_cube_z == float("inf") else float(self._min_cube_z)
        out.max_cube_xy = float(self._max_cube_xy)
        return out


__all__ = ["AssemblyFullEnv", "FullSolveEpisodeResult"]
