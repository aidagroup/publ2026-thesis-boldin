"""Scene/IK/physics tests of the assembly env (skip when mujoco is unavailable).

They compile the unified stand-less scene, create the assembly env (home solves +
a settling reset), check the kinematic scramble and the weld bookkeeping, test the
layer unlock/commit surgery statically (a kinematic quarter turn is written into
the cubie qpos, so the commit + state extraction can be checked without evolving
physics), and run full assembly episodes - one on the U presentation and one on
the D presentation. On CI (no mujoco) the whole module is skipped; on the pod it
runs as part of `pytest tests/experiments/bicube`, and the 128-episode check (rate
>= 0.99) is `scripts/experiments/bicube/run_assembly_gate.py`.
"""

import math

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from callosum.experiments.bicube import (
    cube_logic,
    cube_solver,
    logic,
    oracle_assembly,
    oracle_e1,
)
from callosum.experiments.bicube.assembly_config import AssemblyConfig, episode_env
from callosum.experiments.bicube.env_assembly import AssemblyCubeEnv


@pytest.fixture(scope="module")
def env() -> AssemblyCubeEnv:
    with episode_env(AssemblyConfig(), "testasm") as assembly_env:
        yield assembly_env


@pytest.fixture(scope="module")
def env_d() -> AssemblyCubeEnv:
    with episode_env(AssemblyConfig(presented_layer="D"), "testasmd") as assembly_env:
        yield assembly_env


def test_env_types_and_model_surgery(env: AssemblyCubeEnv) -> None:
    assert isinstance(env, AssemblyCubeEnv)
    assert isinstance(env.cfg, AssemblyConfig)
    with pytest.raises(TypeError):
        AssemblyCubeEnv(cfg="not-a-config")  # type: ignore[arg-type]
    # the hinge range is widened to the symmetric +-90 deg used by the commits
    lo, hi = env.model.jnt_range[env._hinge_joint]
    assert float(lo) == pytest.approx(-0.5 * math.pi)
    assert float(hi) == pytest.approx(0.5 * math.pi)
    # the presented layer is the moving group, the other four cubies are anchored
    assert set(env._moving_cubelets) == set(env.asm_cfg.presented_layer_cubelets)
    assert set(env._anchor_cubelets) == set(env.asm_cfg.anchor_cubelets)
    assert set(env._moving_cubelets) | set(env._anchor_cubelets) == set(logic.cubelet_names())
    # the layer servo stays passive (the hand drives the hinge)
    aid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_ACTUATOR, logic.LAYER_SERVO)
    force_lo, force_hi = env.model.actuator_forcerange[aid]
    assert float(force_lo) == 0.0 and float(force_hi) == 0.0


def test_presentation_hinge_axis_relation(env: AssemblyCubeEnv, env_d: AssemblyCubeEnv) -> None:
    """The presented layer axis must point along +y for both presentations."""
    for assembly_env in (env, env_d):
        cfg = assembly_env.asm_cfg
        presentation = oracle_assembly.presentation_pose(cfg)
        layer_axis_world = oracle_e1.layer_axis_world(presentation, cfg)
        assert float(layer_axis_world[1]) == pytest.approx(1.0, abs=1e-6)
        # the hinge (cube-frame z) axis in the world
        root_z = logic.quat_rotate(oracle_e1.cube_quat(presentation), np.array([0.0, 0.0, 1.0]))
        expected = 1.0 if cfg.presented_layer == "U" else -1.0
        assert float(np.dot(root_z, layer_axis_world)) == pytest.approx(expected, abs=1e-6)


def test_reset_scrambles_the_cube(env: AssemblyCubeEnv) -> None:
    pose = env.reset(seed=3)
    cfg = env.asm_cfg
    assert pose.tilt_rad == pytest.approx(cfg.cube_lay_tilt_rad)
    center = env.cube_center()
    assert center[2] == pytest.approx(cfg.table_cube_center_z, abs=1e-3)
    # the cube stayed on the table through the scramble, and the state written
    # into the cubie poses is exactly the state read back from them
    assert env.logical_state() == env._scramble_state
    assert env._scramble_moves  # a non-empty scramble
    assert all(
        oracle_assembly.move_layer(move) == cfg.presented_layer for move in env._scramble_moves
    )
    assert env._scramble_state == cube_logic.apply_moves(cube_logic.SOLVED, env._scramble_moves)
    # the assembled, scrambled cube: root welds on, layer welds off, hinge at 0
    assert env.layer_angle_deg() == pytest.approx(0.0, abs=1e-6)
    for name in logic.cubelet_names():
        assert int(env.data.eq_active[env._root_weld[name]]) == 1
        assert int(env.data.eq_active[env._layer_weld[name]]) == 0
    assert env.cubelet_deviation_mm() < cfg.cubelet_weld_dev_tol_mm
    assert env.forbidden_contact_pair() is None
    # the arms are parked at their solved homes
    for side in ("left", "right"):
        q = env.data.qpos[env.iks[side].qpos_adr]
        assert np.asarray(q) == pytest.approx(env._home_q[side], abs=5e-3)


def test_plan_for_seed_solves_the_scramble(env: AssemblyCubeEnv) -> None:
    seed = 1  # a two-move solve: U' U' -> U U (see `random_scramble`)
    plan = env.plan_for_seed(seed=seed)
    cfg = env.asm_cfg
    solver_moves = cube_solver.solve_moves(env._scramble_state)
    assert env._planned_moves == oracle_assembly.executable_moves(cfg, solver_moves)
    assert len(env._planned_moves) == 2
    assert oracle_assembly.plan_moves(plan) == env._planned_moves
    assert all(
        oracle_assembly.move_layer(move) == cfg.presented_layer for move in env._planned_moves
    )
    # the plan is the E1 pick/lift, the first move's approach + turn plan, one
    # re-grasp turn plan per later move, and the end settle
    assert len(plan) == 4 + 6 + 5 * (len(env._planned_moves) - 1) + 1
    assert plan[0].name == "A1_holder_descend"
    assert plan[3].check == oracle_assembly.CHECK_HOLDER_LIFTED
    assert plan[-1].name == "Z_end_settle"
    # the scramble is deterministic: a second reset restores the same state
    scramble_state = env._scramble_state
    env.reset(seed=seed)
    assert env._scramble_state == scramble_state


def _kinematic_quarter_turn(env: AssemblyCubeEnv, move: cube_logic.Move):
    """Write a quarter turn of the presented layer into qpos (no physics)."""
    state_before = env.logical_state()
    env._unlock_moving_layer()
    root_pos = np.asarray(env.data.xpos[env._cube_root], dtype=float)
    root_quat = np.asarray(env.data.xquat[env._cube_root], dtype=float)
    axis_world = logic.quat_rotate(root_quat, np.array([0.0, 0.0, 1.0]))
    angle = math.radians(oracle_assembly.expected_hinge_deg(move))
    rotation = oracle_e1.quat_about_vector(axis_world, angle)
    for name in env._moving_cubelets:
        body = env._cubelet_bodies[name]
        jadr = int(env.model.jnt_qposadr[int(env.model.body_jntadr[body])])
        pos = np.asarray(env.data.xpos[body], dtype=float)
        quat = np.asarray(env.data.xquat[body], dtype=float)
        env.data.qpos[jadr : jadr + 3] = root_pos + logic.quat_rotate(rotation, pos - root_pos)
        env.data.qpos[jadr + 3 : jadr + 7] = logic.quat_multiply(rotation, quat)
    env.data.qpos[env._hinge_qadr] = angle
    env._mj.mj_forward(env.model, env.data)
    return state_before, oracle_assembly.expected_hinge_deg(move)


def test_commit_turns_the_state(env: AssemblyCubeEnv, env_d: AssemblyCubeEnv) -> None:
    """Unlock -> quarter turn -> commit must apply exactly that move to the state."""
    cases = [
        (env, cube_logic.Move.U),
        (env, cube_logic.Move.U_PRIME),
        (env_d, cube_logic.Move.D),
        (env_d, cube_logic.Move.D_PRIME),
    ]
    for assembly_env, move in cases:
        assembly_env.reset(seed=11)
        state_before, angle = _kinematic_quarter_turn(assembly_env, move)
        assert assembly_env.layer_angle_deg() == pytest.approx(
            oracle_assembly.expected_hinge_deg(move), abs=1e-6
        )
        assembly_env._commit_moving_layer(move)
        expected = cube_logic.apply(state_before, move)
        assert assembly_env.logical_state() == expected
        assert assembly_env._state_match == [True]
        assert assembly_env._move_errors[0] <= 1e-6
        assert assembly_env._move_angles[0] == pytest.approx(angle, abs=1e-6)
        # the hinge was reset and the cube is welded back to the root
        assert assembly_env.layer_angle_deg() == pytest.approx(0.0, abs=1e-9)
        for name in logic.cubelet_names():
            assert int(assembly_env.data.eq_active[assembly_env._root_weld[name]]) == 1
            assert int(assembly_env.data.eq_active[assembly_env._layer_weld[name]]) == 0
        # the committed relposes are exact; only the physical weld strain of the
        # scramble settle shows up (0.03 mm in the probe)
        assert assembly_env.cubelet_deviation_mm() < 0.1


def test_full_episode_chain(env: AssemblyCubeEnv) -> None:
    """A full two-move assembly episode on the U presentation."""
    cfg = env.asm_cfg
    result = env.run_assembly(seed=1)
    assert result.success, (result.reason, result.phase, result.violations)
    assert result.solved
    assert result.expected_solved
    assert result.scramble_moves
    assert len(result.planned_moves) == 2
    assert result.executed_moves == result.planned_moves
    assert all(result.state_match)
    assert result.state_error is None
    assert len(result.move_angles_deg) == 2
    assert max(result.move_errors_deg) <= cfg.move_turn_tol_deg
    assert result.weld_dev_mm < cfg.cubelet_weld_dev_tol_mm
    assert result.cubelet_dev_mm < cfg.cubelet_weld_dev_tol_mm
    assert result.holder_pads_final >= 2
    assert result.rotator_pads_final == 0
    assert result.cube_center[2] == pytest.approx(cfg.work_height, abs=1e-2)
    assert abs(result.cube_center[0]) <= cfg.success_xy_tol
    assert abs(result.cube_center[1]) <= cfg.success_xy_tol
    assert result.forbidden_contact is None
    assert result.joint_hold_ticks > 0


def test_full_episode_d_presentation(env_d: AssemblyCubeEnv) -> None:
    """A full assembly episode on the D presentation (the mirrored layer)."""
    cfg = env_d.asm_cfg
    result = env_d.run_assembly(seed=3)
    assert result.success, (result.reason, result.phase, result.violations)
    assert result.solved
    assert all(move.startswith("D") for move in result.planned_moves)
    assert all(move.startswith("D") for move in result.executed_moves)
    assert max(result.move_errors_deg, default=0.0) <= cfg.move_turn_tol_deg
    assert result.holder_pads_final >= 2
    assert result.rotator_pads_final == 0
