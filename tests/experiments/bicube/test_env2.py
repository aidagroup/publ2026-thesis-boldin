"""Scene/IK physics tests of the E0 v2 env (skip when mujoco is unavailable, e.g. CI without sandbox).

Integration tests: they compile the committed scene, create the env (which
solves the home poses and settles the cube on its stand) and run only static
kinematics/collision checks on the double-grip pose — no episode is executed.
"""

import dataclasses
import math

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from callosum.experiments.bicube import ik, oracle
from callosum.experiments.bicube.config import BiCubeConfig
from callosum.experiments.bicube.e0_config import temp_scene
from callosum.experiments.bicube.env2 import (
    GRIP_LOST_GRACE_TICKS,
    EpisodeResult,
    TwoArmCubeEnv,
)
from callosum.experiments.bicube.scene_config import Scene2Config
from callosum.experiments.bicube.scene_xml import grasp_quat_world

CFG = Scene2Config()
PITCH = BiCubeConfig().pitch


@pytest.fixture(scope="module")
def env() -> TwoArmCubeEnv:
    return TwoArmCubeEnv(cfg=CFG)


# -- IK / kinematics -----------------------------------------------------------


def test_rotation_error_matches_jacobian_finite_difference(env) -> None:
    """The log3 error must agree with the world-frame rotational Jacobian."""
    model = env.model
    solver = env.iks["right"]
    q_full = np.zeros(model.nq)
    q_full[solver.qpos_adr] = [0.0, -0.9, 1.2, -0.5, 0.1]
    _, r0 = solver.site_pose(q_full)
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    solver.data.qpos[:] = q_full
    mujoco.mj_kinematics(model, solver.data)
    mujoco.mj_comPos(model, solver.data)
    mujoco.mj_jacSite(model, solver.data, jacp, jacr, solver.site_id)
    dq = 1e-5
    for j in range(5):
        q_pert = q_full.copy()
        q_pert[solver.qpos_adr[j]] += dq
        _, r1 = solver.site_pose(q_pert)
        w_fd = ik.rotation_error(r1, r0) / dq
        assert w_fd == pytest.approx(jacr[:, solver.dof_adr[j]], abs=5e-4)


def test_analytic_seed_lands_near_the_grasp_target(env) -> None:
    """The closed-form seed is a useful basin selector for the side grasp."""
    solver = env.iks["right"]
    cube = oracle.CubePose((0.0, 0.0, CFG.cube_center_z), 0.0)
    target = oracle.grasp_target(cube, "right", CFG)
    q_full = solver.analytic_seed(np.asarray(target.pos), np.asarray(target.quat))
    q_arm = q_full[solver.qpos_adr]
    lo, hi = solver.jnt_range[:, 0], solver.jnt_range[:, 1]
    assert np.all(q_arm >= lo - 1e-9)
    assert np.all(q_arm <= hi + 1e-9)
    pos, rot = solver.site_pose(q_full)
    assert float(np.linalg.norm(pos - np.asarray(target.pos))) < 0.03
    r_target = np.empty(9)
    mujoco.mju_quat2Mat(r_target, np.asarray(target.quat, dtype=float))
    assert float(np.linalg.norm(ik.rotation_error(r_target.reshape(3, 3), rot))) < 0.2


def test_home_pose_matches_the_oracle_target(env) -> None:
    """`_solve_homes` actually reaches the plan home pose (grasp orientation, +9 cm)."""
    nominal = oracle.CubePose((0.0, 0.0, CFG.cube_center_z), 0.0)
    for side in ("left", "right"):
        target = oracle.home_target(side, nominal, CFG)
        q_full = np.zeros(env.model.nq)
        q_full[env.iks[side].qpos_adr] = env._home_q[side]
        pos, rot = env.iks[side].site_pose(q_full)
        assert float(np.linalg.norm(pos - np.asarray(target.pos))) < CFG.ik_tol_pos
        r_target = np.empty(9)
        mujoco.mju_quat2Mat(r_target, np.asarray(target.quat, dtype=float))
        assert float(np.linalg.norm(ik.rotation_error(r_target.reshape(3, 3), rot))) < (
            CFG.ik_tol_rot
        )
        # home is exactly above the grasp: no wrist rotation, xy unchanged
        grasp = oracle.grasp_target(nominal, side, CFG)
        assert target.pos[0] == pytest.approx(grasp.pos[0])
        assert target.pos[1] == pytest.approx(grasp.pos[1])
        assert target.pos[2] == pytest.approx(grasp.pos[2] + CFG.home_lift_z)


def test_ik_solves_the_e0_plan_targets(env) -> None:
    """The plan's phase targets are solvable statically (home phases must always be)."""
    pose = env.reset(seed=3)
    plan = oracle.build_e0_plan(pose, CFG)
    solved = total = 0
    for phase in plan:
        for side in ("left", "right"):
            target = phase.side_cmds[side]
            q_template = np.zeros(env.model.nq)
            q_template[env.iks[side].qpos_adr] = env._home_q[side]
            ok, _q, err_pos, err_rot = env.iks[side].solve_with_seeds(
                np.asarray(target.pos),
                np.asarray(target.quat),
                q_template,
                env._seed_fallbacks(side, q_template),
            )
            solved += int(ok)
            total += 1
            if phase.name in ("A1_holder_descend_1", "C2_holder_retreat_3", "D2_settle"):
                # the plans' home poses are the env's own solved home poses
                assert ok, (
                    f"home {side} in {phase.name}: "
                    f"ep={1000 * err_pos:.1f} mm er={np.degrees(err_rot):.1f} deg"
                )
    assert solved >= 0.8 * total, f"only {solved}/{total} plan targets solvable"


def test_site_is_the_pad_midpoint(env) -> None:
    """The EE site coincides with the pad-frame midpoint (the TCP contract)."""
    solver = env.iks["left"]
    data = solver.data
    data.qpos[:] = 0.0
    data.qpos[solver.qpos_adr] = [0.05, -1.1, 1.3, -0.8, 0.1]
    mujoco.mj_kinematics(env.model, data)
    mujoco.mj_comPos(env.model, data)
    site = data.site_xpos[solver.site_id].copy()
    pads = []
    for pad in ("left_clamp_1_pad", "left_clamp_2_pad"):
        geom = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, pad)
        pads.append(data.geom_xpos[geom].copy())
    assert site == pytest.approx((pads[0] + pads[1]) / 2, abs=3e-4)


# -- reset ---------------------------------------------------------------------


def test_reset_puts_the_cube_on_the_stand(env) -> None:
    for seed in range(5):
        pose = env.reset(seed=seed)
        assert abs(pose.center[0]) <= CFG.cube_jitter_xy + 1e-9
        assert abs(pose.center[1]) <= CFG.cube_jitter_xy + 1e-9
        assert abs(math.degrees(pose.yaw_rad)) <= CFG.cube_jitter_yaw_deg + 1e-9
        assert pose.center[2] == pytest.approx(CFG.cube_center_z)


def test_reset_has_no_forbidden_contacts_and_settles(env) -> None:
    env.reset(seed=0)
    assert not env.forbidden_contact()
    assert env.is_finite()
    v, w = env.cubelet_speeds()
    assert v < 0.01 and w < 0.1  # the cube rests on the stand after the settle
    assert env.weld_drift_mm() < CFG.drift_tol_mm
    assert np.asarray(env._cube_center_nominal) == pytest.approx([0.0, 0.0, CFG.cube_center_z])


# -- contact rules and the static double grip ----------------------------------


def test_contact_map_excludes_own_arm_and_cubelet_pairs(env) -> None:
    """Fold the arm onto itself: no self-collision contacts may appear."""
    solver = env.iks["left"]
    data = solver.data
    data.qpos[:] = 0.0
    data.qpos[solver.qpos_adr] = [0.5, -3.0, 3.0, 1.0, 0.5]
    mujoco.mj_kinematics(env.model, data)
    mujoco.mj_comPos(env.model, data)
    mujoco.mj_collision(env.model, data)
    left_bits = (1, 4)  # CONT_LEFT_ARM, CONT_LEFT_FINGER
    for i in range(data.ncon):
        contact = data.contact[i]
        type1 = int(env.model.geom_contype[contact.geom1])
        type2 = int(env.model.geom_contype[contact.geom2])
        assert not (type1 in left_bits and type2 in left_bits), f"own-arm contact at {contact.pos}"


def _set_double_grip(env: TwoArmCubeEnv, solutions: dict) -> None:
    """Put the model into the static double-grip pose (no physics step)."""
    for side in ("left", "right"):
        env.data.qpos[env.iks[side].qpos_adr] = solutions[side]
        for joint_name, sign in (("right_clamp", 1.0), ("left_clamp", -1.0)):
            joint_id = mujoco.mj_name2id(
                env.model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_{joint_name}"
            )
            env.data.qpos[int(env.model.jnt_qposadr[joint_id])] = sign * CFG.gripper_close_q
    mujoco.mj_kinematics(env.model, env.data)
    mujoco.mj_comPos(env.model, env.data)
    mujoco.mj_collision(env.model, env.data)


def test_static_joint_hold_pose(env) -> None:
    """Both pad pairs touch the cube in the double-grip pose; no forbidden contacts.

    Static only (`mj_kinematics`/`mj_collision`): the pads are placed at the E0
    squeeze opening and must mechanically touch the cube. Contact *forces* are
    not available without a constraint solve, so the checks use min_force=0.
    """
    pose = env.reset(seed=3)
    solutions = {}
    for side in ("left", "right"):
        target = oracle.grasp_target(pose, side, CFG)
        q_template = np.zeros(env.model.nq)
        q_template[env.iks[side].qpos_adr] = env._home_q[side]
        ok, q_sol, err_pos, err_rot = env.iks[side].solve_with_seeds(
            np.asarray(target.pos),
            np.asarray(target.quat),
            q_template,
            env._seed_fallbacks(side, q_template),
        )
        assert ok, f"{side} grasp IK failed ({1000 * err_pos:.1f} mm, {err_rot:.2f} rad)"
        solutions[side] = q_sol
    _set_double_grip(env, solutions)
    assert not env.forbidden_contact(), env.forbidden_contact_pair()
    pads = {side: env.pads_on_cube(side) for side in ("left", "right")}
    assert pads["left"] >= 2, pads
    assert pads["right"] >= 2, pads
    # hand-to-hand clearances stay positive in the joint-hold pose
    pad_geoms = {side: list(env._pad_geoms[side]) for side in ("left", "right")}
    gaps = [
        float(mujoco.mj_geomDistance(env.model, env.data, g_left, g_right, 0.5, None))
        for g_left in pad_geoms["left"]
        for g_right in pad_geoms["right"]
    ]
    assert min(gaps) > 0.0, f"the two pad sets overlap: {1000 * min(gaps):.2f} mm"


def test_pads_on_cube_accepts_the_force_filter(env) -> None:
    """`pads_on_cube(side, min_force)` filters contacts by normal force."""
    pose = env.reset(seed=3)
    solutions = {}
    for side in ("left", "right"):
        target = oracle.grasp_target(pose, side, CFG)
        q_template = np.zeros(env.model.nq)
        q_template[env.iks[side].qpos_adr] = env._home_q[side]
        ok, q_sol, _err_pos, _err_rot = env.iks[side].solve_with_seeds(
            np.asarray(target.pos),
            np.asarray(target.quat),
            q_template,
            env._seed_fallbacks(side, q_template),
        )
        assert ok
        solutions[side] = q_sol
    _set_double_grip(env, solutions)
    # kinematics-only state: forces are zero, so the force-filtered count is 0
    assert env.pads_on_cube("left", CFG.grip_contact_min_force) == 0
    assert env.pads_on_cube("left", 0.0) >= 2
    assert env.pads_on_cube("right", 0.0) >= 2


# -- compiled scene invariants -------------------------------------------------


def test_episode_result_has_the_e0_v2_fields() -> None:
    """The env result contract: joint-hold accounting plus final pad counts."""
    names = {field.name for field in dataclasses.fields(EpisodeResult)}
    assert {
        "joint_hold_ticks",
        "holder_pads_final",
        "receiver_pads_final",
    } <= names
    result = EpisodeResult(
        success=False,
        reason="",
        phase="",
        steps=0,
        cube_center=np.zeros(3),
        pads_on_cube=0,
        max_cubelet_speed=0.0,
        max_cubelet_wspeed=0.0,
        weld_drift_mm=0.0,
        violations=[],
    )
    assert result.joint_hold_ticks == 0
    assert result.holder_pads_final == 0
    assert result.receiver_pads_final == 0
    assert GRIP_LOST_GRACE_TICKS == 10


def test_generated_scene_compiles_with_the_e0_v2_invariants() -> None:
    """A fresh rebuild from the config compiles to the expected model sizes."""
    with temp_scene(CFG, "test") as xml_path:
        model = mujoco.MjModel.from_xml_path(str(xml_path))
    assert model.nq == 78
    assert model.nv == 69
    assert model.nu == 13
    assert model.neq == 18
    assert model.ngeom == 48
    # grasp orientation helper and the side layout stay consistent
    for side in ("left", "right"):
        quat = grasp_quat_world(side, 0.0, CFG.grasp_tilt_rad, CFG.azimuth_rad(side))
        assert quat == pytest.approx(
            np.asarray(
                oracle.grasp_target(
                    oracle.CubePose((0.0, 0.0, CFG.cube_center_z), 0.0), side, CFG
                ).quat
            )
        )
