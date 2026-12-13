"""Scene/IK physics tests of the E0 v3 env (skip when mujoco is unavailable, e.g. CI without sandbox).

Integration tests: they compile the committed scene, create the env (which
solves the home poses and settles the cube on its stand) and run only static
kinematics/collision checks — on the reset pose and on the airborne joint-hold
pose of the v3 plan (the cube lifted by the holder, both grippers closed) — no
episode is executed. On CI (no mujoco) the whole module is skipped; on the pod
it runs as part of `pytest tests/experiments/bicube`.
"""

import dataclasses
import math

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from callosum.experiments.bicube import ik, logic, oracle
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
            if phase.name in ("A1_holder_descend_1", "C2_holder_retreat_3", "D3_settle"):
                # the plan's home/retreat poses are the env's own solved home poses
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


def _solve_phase_targets(env: TwoArmCubeEnv, phase: oracle.Phase) -> dict[str, np.ndarray]:
    """Solve both arms' targets of one plan phase (static, no physics steps)."""
    solutions: dict[str, np.ndarray] = {}
    for side in ("left", "right"):
        target = phase.side_cmds[side]
        q_template = np.zeros(env.model.nq)
        q_template[env.iks[side].qpos_adr] = env._home_q[side]
        ok, q_sol, err_pos, err_rot = env.iks[side].solve_with_seeds(
            np.asarray(target.pos),
            np.asarray(target.quat),
            q_template,
            env._seed_fallbacks(side, q_template),
        )
        assert ok, f"{phase.name} {side} IK failed ({1000 * err_pos:.1f} mm, {err_rot:.2f} rad)"
        solutions[side] = q_sol
    return solutions


def _set_cube_pose(env: TwoArmCubeEnv, center: np.ndarray, yaw_rad: float) -> None:
    """Move the cube root and every welded cubelet to the given pose (no physics)."""
    yaw_quat = logic.quat_about_axis("z", yaw_rad)
    qadr = int(env.model.jnt_qposadr[int(env.model.body_jntadr[env._cube_root])])
    env.data.qpos[qadr : qadr + 3] = center
    env.data.qpos[qadr + 3 : qadr + 7] = yaw_quat
    for name, body in env._cubelet_bodies.items():
        jadr = int(env.model.jnt_qposadr[int(env.model.body_jntadr[body])])
        env.data.qpos[jadr : jadr + 3] = np.asarray(center) + logic.quat_rotate(
            yaw_quat, env._nominal[name]
        )
        env.data.qpos[jadr + 3 : jadr + 7] = yaw_quat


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


def _joint_hold_setup(env: TwoArmCubeEnv, seed: int = 3) -> dict[str, np.ndarray]:
    """Put the model into the v3 B3 joint-hold pose: cube lifted, both jaws closed.

    The E0 v3 joint hold happens in the air: the holder has already lifted the
    cube by ``cfg.lift_height`` and the receiver has closed its jaws on it. The
    cube pose is shifted up before the arms are placed; the two grasps keep their
    relative geometry to the cube, so both pad pairs must still touch it.
    """
    pose = env.reset(seed=seed)
    plan = oracle.build_e0_plan(pose, CFG)
    joint_hold = next(ph for ph in plan if ph.name == "B3_joint_hold")
    assert joint_hold.check == oracle.CHECK_JOINT_HOLD
    solutions = _solve_phase_targets(env, joint_hold)
    lifted = np.array([pose.center[0], pose.center[1], pose.center[2] + CFG.lift_height])
    _set_cube_pose(env, lifted, pose.yaw_rad)
    _set_double_grip(env, solutions)
    return solutions


def test_static_joint_hold_pose(env) -> None:
    """Both pad pairs touch the lifted cube in the v3 B3 pose; no forbidden contacts.

    Static only (`mj_kinematics`/`mj_collision`): the pads are placed at the E0
    squeeze opening and must mechanically touch the cube. Contact *forces* are
    not available without a constraint solve, so the checks use min_force=0.
    """
    _joint_hold_setup(env)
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
    _joint_hold_setup(env)
    # kinematics-only state: forces are zero, so the force-filtered count is 0
    assert env.pads_on_cube("left", CFG.grip_contact_min_force) == 0
    assert env.pads_on_cube("left", 0.0) >= 2
    assert env.pads_on_cube("right", 0.0) >= 2


# -- compiled scene invariants -------------------------------------------------


def test_episode_result_has_the_e0_v3_fields() -> None:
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


def test_latch_phase_check_dispatches_the_v3_checks(env) -> None:
    """The env latches exactly the grips/handover state named by the v3 checks."""
    cases = [
        # (check label, expected latched sides, expected holder_released flag)
        (oracle.CHECK_HOLDER_GRIP, {"left": True, "right": False}, False),
        (oracle.CHECK_RECEIVER_GRIP, {"left": False, "right": True}, False),
        (oracle.CHECK_JOINT_HOLD, {"left": True, "right": True}, False),
        (oracle.CHECK_HOLDER_RELEASED, {"left": False, "right": False}, True),
        # pure phase-end predicates: they latch nothing
        (oracle.CHECK_HOLDER_LIFTED, {"left": False, "right": False}, False),
        (oracle.CHECK_PLACED, {"left": False, "right": False}, False),
    ]
    for check, expected_latched, expected_released in cases:
        env._hold.latched = {"left": False, "right": False}
        env._hold.holder_released = False
        env._latch_phase_check(oracle.Phase(f"probe_{check}", {}, 0.0, check))
        assert env._hold.latched == expected_latched, check
        assert env._hold.holder_released is expected_released, check


def test_holder_recontact_after_release_is_a_hard_fail(env) -> None:
    """v3: once the holder has released the cube, touching it again hard-fails."""
    env.reset(seed=0)
    env._hold.latched = {"left": False, "right": False}
    env._hold.holder_released = True
    env._hold.recontact_ticks = GRIP_LOST_GRACE_TICKS
    result = env._hard_fail("D3_settle", 0, float(env._cube_center_nominal[2]))
    assert result is not None
    assert not result.success and result.reason == "holder_recontact"


def test_generated_scene_compiles_with_the_e0_v3_invariants() -> None:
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
