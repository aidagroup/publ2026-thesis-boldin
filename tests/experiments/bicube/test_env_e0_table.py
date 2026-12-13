"""Scene/IK/physics tests of the E0-table unified-scene env (skip without mujoco).

They compile the stand-less unified scene, create the env (home solves + a
settling reset), run static checks on the reset state and one full E0-table
episode (holder picks the cube off the tabletop, lifts, receiver takes it in the
air, holder releases and retreats, receiver keeps the cube at the working
height). On CI (no mujoco) the whole module is skipped; on the pod it runs as
part of `pytest tests/experiments/bicube`, and the 256-episode gate is
`scripts/experiments/bicube/run_e0_table_gate.py`.
"""

import math

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from callosum.experiments.bicube import ik, logic, oracle_e0_table
from callosum.experiments.bicube.e0_table_config import E0_TABLE_CFG, E0TableConfig, episode_env
from callosum.experiments.bicube.env_e0_table import E0TableCubeEnv


@pytest.fixture(scope="module")
def env():
    with episode_env(E0_TABLE_CFG, "testenv") as e0_table_env:
        yield e0_table_env


def test_env_types_and_scene(env: E0TableCubeEnv) -> None:
    assert isinstance(env, E0TableCubeEnv)
    assert isinstance(env.cfg, E0TableConfig)
    # the riser is gone, the arms are at the unified E1 arm_dist
    assert mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "stand") < 0
    for side, y in (("left", -0.30), ("right", 0.30)):
        bid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_base_link")
        assert float(env.model.body_pos[bid][1]) == pytest.approx(y)
    with pytest.raises(TypeError):
        E0TableCubeEnv(cfg="not-a-config")  # type: ignore[arg-type]


def test_reset_lays_the_upright_cube_on_the_table(env: E0TableCubeEnv) -> None:
    pose = env.reset(seed=3)
    cfg = env.e0t_cfg
    center = env.cube_center()
    assert center[2] == pytest.approx(cfg.table_cube_center_z, abs=1e-3)
    assert center[0] == pytest.approx(pose.center[0], abs=1e-3)
    assert center[1] == pytest.approx(pose.center[1], abs=1e-3)
    # upright (no E1 lay tilt): the cube orientation is the reset yaw only
    yaw_quat = logic.quat_about_axis("z", pose.yaw_rad)
    assert logic.quat_angle_deg(env.data.xquat[env._cube_root], yaw_quat) < 0.5
    # fully assembled: the cube welds sit at their MJCF defaults (all root welds
    # active, the layer welds inactive) and the cubelets are on their nominal poses
    assert np.array_equal(env.data.eq_active, np.asarray(env.model.eq_active0))
    assert env.weld_drift_mm() < 1.0
    # arms at the solved canonical homes (servos sag ~0.05 deg during the settle)
    for side in ("left", "right"):
        q = env.data.qpos[env.iks[side].qpos_adr]
        assert np.asarray(q) == pytest.approx(env._home_q[side], abs=5e-3)
    assert env.forbidden_contact_pair() is None


def test_homes_reach_the_oracle_targets(env: E0TableCubeEnv) -> None:
    env.reset(seed=0)
    homes = oracle_e0_table.home_targets(env.e0t_cfg)
    for side in ("left", "right"):
        solver = env.iks[side]
        q_full = np.zeros(env.model.nq)
        q_full[solver.qpos_adr] = env._home_q[side]
        pos, rot = solver.site_pose(q_full)
        target_pos = np.asarray(homes[side].pos)
        target_rot = np.empty(9)
        mujoco.mju_quat2Mat(target_rot, np.asarray(homes[side].quat))
        err_p = float(np.linalg.norm(pos - target_pos))
        err_r = float(np.linalg.norm(ik.rotation_error(target_rot.reshape(3, 3), rot)))
        assert err_p < 6e-3, (side, err_p)
        assert math.degrees(err_r) < 6.0, (side, math.degrees(err_r))


def test_plan_boundaries_are_reachable(env: E0TableCubeEnv) -> None:
    """Every plan phase target is solvable with the env's own seed ladder."""
    pose = env.reset(seed=1)
    cfg = env.e0t_cfg
    plan = oracle_e0_table.build_e0_table_plan(pose, cfg)
    homes = oracle_e0_table.home_targets(cfg)
    for ph in plan:
        for side in ("left", "right"):
            if ph.side_cmds[side] == homes[side]:
                continue
            warm = np.array(env.data.qpos, dtype=float)
            ok, _q, ep, er = env.iks[side].solve_with_seeds(
                np.asarray(ph.side_cmds[side].pos),
                np.asarray(ph.side_cmds[side].quat),
                warm,
                env._seed_fallbacks(side, warm),
            )
            assert ok, (ph.name, side, 1000 * ep, math.degrees(er))


def test_episode_hands_the_cube_over_in_the_air(env: E0TableCubeEnv) -> None:
    """One full E0-table episode on the verified configuration."""
    seed = 1
    pose = env.reset(seed=seed)
    plan = oracle_e0_table.build_e0_table_plan(pose, env.e0t_cfg)
    result = env.run_episode(plan, seed=seed)
    assert result.success, (result.reason, result.phase, result.violations)
    cfg = env.e0t_cfg
    # the cube ends up in the receiver's two-pad grip at the working height ...
    assert result.receiver_pads_final == 2
    assert result.holder_pads_final == 0
    assert result.receiver_grip_pads == 2
    assert result.cube_center[2] == pytest.approx(cfg.work_height, abs=cfg.success_z_tol)
    # ... it was never lowered back onto the table ...
    assert result.cube_center[2] > cfg.table_cube_center_z + 0.5 * cfg.table_lift_height
    # ... both hands held it simultaneously, and its rotation drift stayed small
    assert result.joint_hold_ticks >= cfg.joint_hold_min_ticks
    assert result.max_cube_rotation_deg < cfg.cube_rotation_tol_deg
    assert result.weld_drift_mm < cfg.drift_tol_mm
    assert result.forbidden_contact is None
    # the plan is the 9-phase E0-table one, with no lowering phase
    assert plan[-1].name == "D_end_settle"
    assert not any("lower" in ph.name for ph in plan)
