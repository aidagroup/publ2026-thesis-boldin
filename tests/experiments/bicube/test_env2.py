"""IK and scene physics tests (skip when mujoco is unavailable, e.g. CI)."""

import math

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from callosum.experiments.bicube import ik, oracle
from callosum.experiments.bicube.config import BiCubeConfig
from callosum.experiments.bicube.env2 import TwoArmCubeEnv
from callosum.experiments.bicube.scene_config import Scene2Config
from callosum.experiments.bicube.scene_xml import (
    build_scene_xml,
    default_scene_path,
    grasp_quat_world,
)

CFG = Scene2Config()
PITCH = BiCubeConfig().pitch


@pytest.fixture(scope="module")
def env() -> TwoArmCubeEnv:
    return TwoArmCubeEnv(cfg=CFG)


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


def test_analytic_seed_lands_near_target(env) -> None:
    """The closed-form seed is a useful basin selector for reachable poses."""
    solver = env.iks["right"]
    center = np.array([0.0, 0.0, CFG.table_top_z + PITCH])
    quat = grasp_quat_world("right", 0.0, CFG.grasp_tilt_rad, CFG.azimuth_rad("right"))
    # the receiver stands on +x (azimuth 0): its grasp TCP is offset along +x
    target = center + np.array([CFG.grasp_offset_y, 0.0, 0.0])
    q_full = solver.analytic_seed(target, quat)
    q_arm = q_full[solver.qpos_adr]
    lo, hi = solver.jnt_range[:, 0], solver.jnt_range[:, 1]
    assert np.all(q_arm >= lo - 1e-9)
    assert np.all(q_arm <= hi + 1e-9)
    # The seed must land in the designed basin: the FK residual has to be
    # small enough for DLS to converge from it (regression guard for the
    # seed-mapping bugs found in review).
    pos, r_mat = solver.site_pose(q_full)
    assert float(np.linalg.norm(pos - target)) < 0.03
    r_target = np.empty(9)
    mujoco.mju_quat2Mat(r_target, np.asarray(quat, dtype=float))
    err_r = float(np.linalg.norm(ik.rotation_error(r_target.reshape(3, 3), r_mat)))
    assert err_r < 0.2


def test_ik_solves_e0_key_targets(env) -> None:
    """The E0 plan targets are solvable from static seeds (tolerance 4 mm / 8 deg).

    A small fraction of heavily jittered targets may sit at the reach boundary
    (the folded postures are near-singular); require the bulk to converge and
    the home poses to solve exactly.
    """
    pose = env.reset(seed=3)
    plan = oracle.build_e0_plan(pose, CFG)
    solved = total = 0
    for ph in plan:
        for side in ("left", "right"):
            tgt = ph.side_cmds[side]
            q_template = np.zeros(env.model.nq)
            q_template[env.iks[side].qpos_adr] = env._home_q[side]
            ok, _, ep, er = env.iks[side].solve_with_seeds(
                np.asarray(tgt.pos),
                np.asarray(tgt.quat),
                q_template,
                env._seed_fallbacks(side, q_template),
            )
            solved += int(ok)
            total += 1
            if ph.name in ("A0_holder_rotate", "D3_holder_roll_home", "E0_receiver_rotate"):
                # rotate phases sit at the home poses: they must always solve
                assert ok, (
                    f"home {side} in {ph.name}: ep={1000 * ep:.1f} mm er={np.degrees(er):.1f} deg"
                )
    # ~55% from static seeds; the in-episode warm-start chain covers the rest
    assert solved >= 0.5 * total, f"only {solved}/{total} plan targets solvable"


def test_site_is_the_pad_midpoint(env) -> None:
    """The EE site coincides with the pad-frame midpoint (the TCP contract)."""
    solver = env.iks["left"]
    d = solver.data
    d.qpos[:] = 0.0
    d.qpos[solver.qpos_adr] = [0.05, -1.1, 1.3, -0.8, 0.1]
    mujoco.mj_kinematics(env.model, d)
    mujoco.mj_comPos(env.model, d)
    site = d.site_xpos[solver.site_id].copy()
    pads = []
    for pad in ("left_clamp_1_pad", "left_clamp_2_pad"):
        gid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, pad)
        pads.append(d.geom_xpos[gid].copy())
    assert site == pytest.approx((pads[0] + pads[1]) / 2, abs=3e-4)


def test_reset_jitter_within_bounds(env) -> None:
    for seed in range(5):
        pose = env.reset(seed=seed)
        assert abs(pose.center[0]) <= CFG.cube_jitter_xy + 1e-9
        assert abs(pose.center[1]) <= CFG.cube_jitter_xy + 1e-9
        assert abs(math.degrees(pose.yaw_rad)) <= CFG.cube_jitter_yaw_deg + 1e-9
        assert pose.center[2] == pytest.approx(CFG.table_top_z + PITCH)


def test_reset_has_no_forbidden_contacts_and_settles(env) -> None:
    env.reset(seed=0)
    assert not env.forbidden_contact()
    assert env.is_finite()
    v, w = env.cubelet_speeds()
    assert v < 0.01 and w < 0.1  # the cube rests on the table after the settle
    assert env.weld_drift_mm() < CFG.drift_tol_mm


def test_contact_map_excludes_own_arm_and_cubelet_pairs(env) -> None:
    """Fold the arm onto itself: no self-collision contacts may appear."""
    solver = env.iks["left"]
    d = solver.data
    d.qpos[:] = 0.0
    d.qpos[solver.qpos_adr] = [0.5, -3.0, 3.0, 1.0, 0.5]  # heavily folded
    mujoco.mj_kinematics(env.model, d)
    mujoco.mj_comPos(env.model, d)
    mujoco.mj_collision(env.model, d)
    left_bits = (1, 4)  # CONT_LEFT_ARM, CONT_LEFT_FINGER
    for i in range(d.ncon):
        con = d.contact[i]
        t1, t2 = int(env.model.geom_contype[con.geom1]), int(env.model.geom_contype[con.geom2])
        same_arm = t1 in left_bits and t2 in left_bits
        assert not same_arm, f"own-arm contact at {con.pos}"


def test_generated_scene_compiles_from_text() -> None:
    """The generator output (fresh text) compiles with the same object counts."""
    from pathlib import Path

    urdf = (
        Path(__file__).resolve().parents[3]
        / "callosum"
        / "assets"
        / "so101_parallel_gripper"
        / "so101_parallel_gripper.urdf"
    )
    import mujoco as mj

    spec = mj.MjSpec.from_file(str(urdf))
    text = build_scene_xml(CFG, spec.to_xml())
    model = mj.MjModel.from_xml_string(
        text,
        {name: blob for name, blob in _walk_assets()},
    )
    assert model.nu == 13 and model.neq == 18


def _walk_assets():
    """(relative name, bytes) for every file the scene references."""
    base = default_scene_path().parent
    mesh_base = base / "../../../assets/so101_parallel_gripper"
    tex_base = base / "../../../assets/rubik2"
    out = []
    for stl in sorted((mesh_base / "meshes" / "collision").glob("*.stl")):
        out.append((f"meshes/collision/{stl.name}", stl.read_bytes()))
    out.append(("sticker.png", (tex_base / "sticker.png").read_bytes()))
    return out
