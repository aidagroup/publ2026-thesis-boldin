"""Scene/IK/physics tests of the full-solve env (skip when mujoco is unavailable).

They compile the full three-axis unified scene, create the full-solve env (home
solves + a settling reset), check the three layer mechanisms and their servo/
weld bookkeeping, the kinematic full-group scramble and the presentation
placement, test the per-axis layer unlock/commit surgery statically (a kinematic
quarter turn is written into the cubie qpos, so the commit + state extraction can
be checked without evolving physics), and run one short full-solve episode
(a one-move scramble, so the whole pick/lift/turn/gate path executes).

On CI (no mujoco) the whole module is skipped; on the pod it runs as part of
`pytest tests/experiments/bicube`, and the 16-episode full-solve gate (rate >=
0.99) is `scripts/experiments/bicube/run_assembly_full_gate.py`.
"""

import math

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from callosum.experiments.bicube import (
    cube_logic,
    cube_solver_full,
    logic,
    oracle_e1,
)
from callosum.experiments.bicube import (
    oracle_assembly_full as oaf,
)
from callosum.experiments.bicube.assembly_full_config import AssemblyFullConfig, episode_env
from callosum.experiments.bicube.env_assembly_full import AssemblyFullEnv, FullSolveEpisodeResult
from callosum.experiments.bicube.scene_config import (
    LAYER_AXES_FULL,
    layer_frame_name,
    layer_hinge_name,
    layer_servo_name,
    layer_weld_name,
)

CFG = AssemblyFullConfig()


@pytest.fixture(scope="module")
def env() -> AssemblyFullEnv:
    with episode_env(CFG, "testfull") as full_env:
        yield full_env


# -- model surgery -------------------------------------------------------------


def test_env_types_and_model_surgery(env: AssemblyFullEnv) -> None:
    assert isinstance(env, AssemblyFullEnv)
    assert isinstance(env.full_cfg, AssemblyFullConfig)
    with pytest.raises(TypeError):
        AssemblyFullEnv(cfg="not-a-config")  # type: ignore[arg-type]
    model = env.model
    assert (
        set(env._axis_hinge)
        == set(env._axis_hinge_qadr)
        == set(env._axis_frame)
        == set(LAYER_AXES_FULL)
    )
    assert set(env._axis_welds) == set(LAYER_AXES_FULL)
    for axis in LAYER_AXES_FULL:
        assert int(env._axis_hinge[axis]) == int(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, layer_hinge_name(axis))
        )
        assert int(env._axis_frame[axis]) == int(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, layer_frame_name(axis))
        )
        # every axis' hinge covers the symmetric +-90 deg range (a move and its
        # inverse are each one physical wrist roll)
        lo, hi = model.jnt_range[env._axis_hinge[axis]]
        assert float(lo) == pytest.approx(-0.5 * math.pi)
        assert float(hi) == pytest.approx(0.5 * math.pi)
        # every axis' layer servo stays passive: the hand drives the hinge
        servo = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, layer_servo_name(axis))
        force_lo, force_hi = model.actuator_forcerange[servo]
        assert float(force_lo) == 0.0 and float(force_hi) == 0.0
        assert set(env._axis_welds[axis]) == set(logic.cubelet_names())
        for name in logic.cubelet_names():
            weld = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_EQUALITY, layer_weld_name(axis, name)
            )
            assert int(env._axis_welds[axis][name]) == int(weld)


# -- reset / scramble / presentation -------------------------------------------


def test_reset_scrambles_the_cube(env: AssemblyFullEnv) -> None:
    env._reset_presentation = None
    pose = env.reset(seed=3)
    cfg = env.full_cfg
    assert pose.tilt_rad == pytest.approx(cfg.cube_lay_tilt_rad)
    center = env.cube_center()
    assert center[2] == pytest.approx(cfg.table_cube_center_z, abs=1e-3)
    # the full-group scramble is a valid 12-16 move sequence written into the poses
    assert cfg.scramble_min_moves <= len(env._scramble_moves) <= cfg.scramble_max_moves
    assert env.logical_state() == env._scramble_state
    assert env._scramble_state == cube_logic.apply_moves(cube_logic.SOLVED, env._scramble_moves)
    assert not cube_logic.is_solved(env._scramble_state)
    # assembled, scrambled cube: root welds on, every axis' layer welds off, hinges 0
    for axis in LAYER_AXES_FULL:
        assert env.axis_angle_deg(axis) == pytest.approx(0.0, abs=1e-9)
    for name in logic.cubelet_names():
        assert int(env.data.eq_active[env._root_weld[name]]) == 1
        for axis in LAYER_AXES_FULL:
            assert int(env.data.eq_active[env._axis_welds[axis][name]]) == 0
    assert env.cubelet_deviation_mm() < cfg.cubelet_weld_dev_tol_mm
    assert env.forbidden_contact_pair() is None
    for side in ("left", "right"):
        assert np.asarray(env.data.qpos[env.iks[side].qpos_adr]) == pytest.approx(
            env._home_q[side], abs=5e-3
        )


def test_reset_places_the_requested_presentation(env: AssemblyFullEnv) -> None:
    presentation = oaf.Presentation(0, -1)
    env._reset_presentation = presentation
    pose = env.reset(seed=5)
    state = env.logical_state()
    expected_quat = logic.quat_multiply(
        logic.quat_about_axis("z", pose.yaw_rad), oaf.presentation_quat(presentation)
    )
    assert np.asarray(env.data.xquat[env._cube_root]) == pytest.approx(expected_quat, abs=1e-6)
    assert env.logical_state() == state  # the presentation does not change the state
    # the cube still rests on the table after the re-placement
    assert env.cube_center()[2] == pytest.approx(env.full_cfg.table_cube_center_z, abs=1.5e-3)
    assert env.cubelet_deviation_mm() < env.full_cfg.cubelet_weld_dev_tol_mm
    env._reset_presentation = None


def test_plan_for_seed_solves_the_scramble(env: AssemblyFullEnv) -> None:
    cfg = env.full_cfg
    plan = env.plan_for_seed(seed=4)
    solver_moves = cube_solver_full.solve_moves(env._scramble_state)
    assert env._optimal_length == len(solver_moves)
    assert env._solver_moves == tuple(solver_moves)
    assert env._planned_moves == oaf.executable_moves(cfg, solver_moves)
    assert oaf.plan_moves(plan) == env._planned_moves
    assert cube_logic.is_solved(cube_logic.apply_moves(env._scramble_state, env._planned_moves))
    assert len(env._planned_moves) == env._optimal_length
    # the initial presentation is the first executable move's one
    assert env._reset_presentation == oaf.presentation_of_move(env._planned_moves[0])
    assert plan[0].name == "A1_holder_descend"
    assert plan[-1].name == "Z_end_settle"
    assert plan[3].check == oaf.CHECK_HOLDER_LIFTED
    # the scramble is deterministic: a second reset restores the same state
    scramble_state = env._scramble_state
    env.reset(seed=4)
    assert env._scramble_state == scramble_state


def test_presentation_placement_keeps_the_state(env: AssemblyFullEnv) -> None:
    cfg = env.full_cfg
    env._reset_presentation = oaf.Presentation(1, 1)
    pose = env.reset(seed=6)
    state = env.logical_state()
    presentation = oaf.Presentation(2, -1)
    env._place_presentation(presentation, in_air=False)
    assert env.logical_state() == state
    expected_quat = logic.quat_multiply(
        logic.quat_about_axis("z", pose.yaw_rad), oaf.presentation_quat(presentation)
    )
    assert np.asarray(env.data.xquat[env._cube_root]) == pytest.approx(expected_quat, abs=1e-6)
    for axis in LAYER_AXES_FULL:
        assert env.axis_angle_deg(axis) == pytest.approx(0.0, abs=1e-9)
    assert env._current_presentation == presentation
    assert env.cubelet_deviation_mm() < cfg.cubelet_weld_dev_tol_mm
    env._reset_presentation = None


# -- per-axis weld surgery -----------------------------------------------------


def _kinematic_quarter_turn(env: AssemblyFullEnv, move: cube_logic.Move):
    """Write a quarter turn of the move's layer into qpos (no physics evolution)."""
    state_before = env.logical_state()
    env._unlock_layer(move)
    presentation = oaf.presentation_of_move(move)
    axis = presentation.axis_letter
    root_pos = np.asarray(env.data.xpos[env._cube_root], dtype=float)
    root_quat = np.asarray(env.data.xquat[env._cube_root], dtype=float)
    cube_axis = np.zeros(3)
    cube_axis[presentation.axis] = 1.0
    axis_world = logic.quat_rotate(root_quat, cube_axis)
    angle = math.radians(oaf.expected_hinge_deg(move))
    rotation = oracle_e1.quat_about_vector(axis_world, angle)
    for name in env._moving_cubelets:
        body = env._cubelet_bodies[name]
        jadr = int(env.model.jnt_qposadr[int(env.model.body_jntadr[body])])
        pos = np.asarray(env.data.xpos[body], dtype=float)
        quat = np.asarray(env.data.xquat[body], dtype=float)
        env.data.qpos[jadr : jadr + 3] = root_pos + logic.quat_rotate(rotation, pos - root_pos)
        env.data.qpos[jadr + 3 : jadr + 7] = logic.quat_multiply(rotation, quat)
    env.data.qpos[env._axis_hinge_qadr[axis]] = angle
    env._mj.mj_forward(env.model, env.data)
    return state_before


def test_unlock_and_commit_turns_the_state(env: AssemblyFullEnv) -> None:
    """Every axis' unlock -> quarter turn -> commit applies exactly that move."""
    moves = (
        cube_logic.Move.U,
        cube_logic.Move.D_PRIME,
        cube_logic.Move.R,
        cube_logic.Move.L_PRIME,
        cube_logic.Move.F_PRIME,
        cube_logic.Move.B,
    )
    for index, move in enumerate(moves):
        env._reset_presentation = oaf.presentation_of_move(move)
        env.reset(seed=10 + index)
        state_before = _kinematic_quarter_turn(env, move)
        presentation = oaf.presentation_of_move(move)
        axis = presentation.axis_letter
        assert env.axis_angle_deg(axis) == pytest.approx(oaf.expected_hinge_deg(move), abs=1e-6)
        env._commit_layer(move)
        assert env.logical_state() == cube_logic.apply(state_before, move)
        assert env._state_match == [True]
        assert env._move_errors[0] <= 1e-6
        assert env._move_angles[0] == pytest.approx(oaf.expected_hinge_deg(move), abs=1e-6)
        # the hinge was reset and the layer is welded back to the cube root
        assert env.axis_angle_deg(axis) == pytest.approx(0.0, abs=1e-9)
        for name in logic.cubelet_names():
            assert int(env.data.eq_active[env._root_weld[name]]) == 1
            for other_axis in LAYER_AXES_FULL:
                assert int(env.data.eq_active[env._axis_welds[other_axis][name]]) == 0
        assert env.cubelet_deviation_mm() < 0.1
    env._reset_presentation = None


# -- full episode --------------------------------------------------------------


def test_full_solve_episode_with_presentation_changes(env: AssemblyFullEnv) -> None:
    """A short end-to-end full solve: four moves on four presentations.

    The explicit scramble mixes all three axes, so the executed solution needs
    real re-presentation placeholders and its layer welds must pick the bodies
    occupying the scrambled slots (not the home-named cubelets).
    """
    cfg = env.full_cfg
    scramble = tuple(
        cube_logic.inverse_move(move)
        for move in (
            cube_logic.Move.R,
            cube_logic.Move.U,
            cube_logic.Move.F,
            cube_logic.Move.L,
        )
    )
    result = env.run_full_solve(seed=7, scramble=scramble)
    assert isinstance(result, FullSolveEpisodeResult)
    assert result.success, (result.reason, result.phase, result.violations)
    assert result.solved and result.expected_solved
    assert result.scramble_moves == tuple(move.value for move in scramble)
    assert result.planned_moves == result.executed_moves
    assert result.optimal_length == result.quarter_turns == len(result.executed_moves)
    assert len(result.executed_moves) >= 1
    assert result.presentation_changes == result.planned_presentation_changes
    assert all(result.state_match)
    assert result.state_error is None
    assert len(result.move_axes) == len(result.executed_moves)
    assert len(result.move_hinge_angles_deg) == len(result.executed_moves)
    for angle, move in zip(result.move_hinge_angles_deg, result.executed_moves, strict=True):
        assert abs(angle - oaf.expected_hinge_deg(cube_logic.Move(move))) <= (cfg.move_turn_tol_deg)
    assert min(result.move_turner_pads) >= cfg.turner_grip_min_pads
    assert min(result.move_holder_pads) >= 2
    assert result.weld_dev_mm < cfg.cubelet_weld_dev_tol_mm
    assert result.cubelet_dev_mm < cfg.cubelet_weld_dev_tol_mm
    assert result.holder_pads_final >= 2
    assert result.rotator_pads_final == 0
    assert result.cube_center[2] == pytest.approx(cfg.work_height, abs=1e-2)
    assert abs(result.cube_center[0]) <= cfg.success_xy_tol
    assert abs(result.cube_center[1]) <= cfg.success_xy_tol
    assert result.min_cube_z >= cfg.work_height - cfg.drop_z_margin
    assert result.forbidden_contact is None
    assert result.joint_hold_ticks > 0
