"""Scene/IK/physics tests of the E1 unified-scene env (skip when mujoco is unavailable).

They compile the stand-less scene, create the env (home solves + a settling
reset), run static checks on the reset state and one full E1 episode. On CI (no
mujoco) the whole module is skipped; on the pod it runs as part of
`pytest tests/experiments/bicube`, and the 256-episode gate is
`scripts/experiments/bicube/run_e1_gate.py`.
"""

import math

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from callosum.experiments.bicube import ik, logic, oracle_e1
from callosum.experiments.bicube.e1_config import E1_CFG, E1Config, episode_env
from callosum.experiments.bicube.env_e1 import E1CubeEnv


@pytest.fixture(scope="module")
def env():
    with episode_env(E1_CFG, "testenv") as e1_env:
        yield e1_env


def test_env_types_and_scene(env: E1CubeEnv) -> None:
    assert isinstance(env, E1CubeEnv)
    assert isinstance(env.cfg, E1Config)
    # the riser is gone, the arms are at arm_dist
    assert mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "stand") < 0
    for side, y in (("left", -0.30), ("right", 0.30)):
        bid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_base_link")
        assert float(env.model.body_pos[bid][1]) == pytest.approx(y)
    with pytest.raises(TypeError):
        E1CubeEnv(cfg="not-a-config")  # type: ignore[arg-type]


def test_layer_servo_is_passive(env: E1CubeEnv) -> None:
    """The hinge must be driven by the hand only (no servo drag on the layer)."""
    aid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_ACTUATOR, logic.LAYER_SERVO)
    lo, hi = env.model.actuator_forcerange[aid]
    assert float(lo) == 0.0 and float(hi) == 0.0


def test_reset_lays_the_cube_on_the_table(env: E1CubeEnv) -> None:
    pose = env.reset(seed=3)
    assert pose.tilt_rad == pytest.approx(env.e1_cfg.cube_lay_tilt_rad)
    center = env.cube_center()
    assert center[2] == pytest.approx(env.e1_cfg.table_cube_center_z, abs=1e-3)
    assert center[0] == pytest.approx(pose.center[0], abs=1e-3)
    assert center[1] == pytest.approx(pose.center[1], abs=1e-3)
    # assembled: layer hinge at 0, root welds on, layer welds off
    assert env.layer_angle_deg() == pytest.approx(0.0, abs=1e-6)
    assert env.layer_welds_engaged() is False
    assert env.cubelet_deviation_mm() < 1.0
    # arms at the solved homes (the position servos sag ~0.05 deg under gravity
    # during the reset settle, so compare with the servo tolerance)
    for side in ("left", "right"):
        q = env.data.qpos[env.iks[side].qpos_adr]
        assert np.asarray(q) == pytest.approx(env._home_q[side], abs=5e-3)
    # no forbidden contacts in the reset scene
    assert env.forbidden_contact_pair() is None


def test_homes_reach_the_oracle_targets(env: E1CubeEnv) -> None:
    env.reset(seed=0)
    homes = oracle_e1.home_targets(env.e1_cfg)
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


def test_plan_boundaries_are_reachable(env: E1CubeEnv) -> None:
    """Every plan phase target is solvable with the env's own seed ladder."""
    pose = env.reset(seed=1)
    cfg = env.e1_cfg
    plan = oracle_e1.build_e1_plan(pose, cfg)
    homes = oracle_e1.home_targets(cfg)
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


def test_episode_turns_the_side_layer(env: E1CubeEnv) -> None:
    """One full E1 episode on the verified gate configuration."""
    seed = 7
    pose = env.reset(seed=seed)
    plan = oracle_e1.build_e1_plan(pose, env.e1_cfg)
    result = env.run_episode(plan, seed=seed)
    assert result.success, (result.reason, result.phase, result.violations)
    assert result.layer_angle_deg == pytest.approx(env.e1_cfg.roll_deg, abs=1.0)
    assert result.cubelet_dev_mm < env.e1_cfg.cubelet_dev_tol_mm
    assert result.max_cubelet_dev_mm < 2.0  # transient weld strain stays small
    assert result.holder_pads_final >= 2  # the holder still holds the turned cube
    assert result.rotator_pads_final == 0  # ... and the rotator let go
    # the layer is driven by a single-pad press (see env_e1 module docstring)
    assert 1 <= result.rotator_grip_pads <= 2
    assert result.cube_center[2] == pytest.approx(env.e1_cfg.work_height, abs=1e-2)
    assert result.joint_hold_ticks > 0  # both hands held the cube simultaneously
    assert result.forbidden_contact is None
