"""E0 reachability probe: IK success rate of the required grasp poses, per arm.

For a grid of oracle targets (cube jitter +-5 mm xy / +-3 deg yaw x phase site
offsets x site jitter), the probe solves the 6-D IK for both arms and reports
the success percentage per `--arm-dists` value, plus contact-map checks at the
solved grasp configurations (cross-arm contacts are forbidden; wrist-cube
touches are counted as warnings; both pads must touch the cube). Use this to
pick the scene layout before running E0.

Run from the repo root in a one-off CPU env (macOS, no project mujoco):

    uv run --no-project --python 3.12 --with "mujoco==4.0.1" \
        env PYTHONPATH=. python scripts/experiments/bicube/probe_reach2.py \
        --arm-dists 0.22 0.24 0.26 0.28 0.30
"""

from __future__ import annotations

import argparse
import math
import pathlib
import sys
import traceback

import numpy as np

from callosum.experiments.bicube import ik, logic
from callosum.experiments.bicube.config import BiCubeConfig

# Cube geometry single-sourced from the cube config (no literals).
PITCH = BiCubeConfig().pitch
from callosum.experiments.bicube.scene_config import (
    CONT_CUBE,
    CONT_LEFT_ARM,
    CONT_LEFT_FINGER,
    CONT_RIGHT_ARM,
    CONT_RIGHT_FINGER,
    Scene2Config,
)
from callosum.experiments.bicube.scene_xml import (
    build_scene_xml,
    default_scene_path,
    grasp_quat_world,
)

# Grid: cube jitter (xy, yaw) x phase site offsets x extra site jitter.
XY_JITTERS = (-0.005, 0.0, 0.005)
YAW_JITTERS_DEG = (-3.0, 0.0, 3.0)
SITE_JITTER_Y = (0.0, 0.003)  # deeper approach (margin for tracking error)
SITE_JITTER_Z = (0.0, 0.002)

# Seeds spanning the basins the E0 poses live in: the autumn rest keyframe
# (fingers down-forward, the proven low-reach posture) and folded variants.
DEFAULT_SEEDS: tuple[tuple[float, ...], ...] = (
    (-0.055, -0.90, 1.20, -1.52, 0.045),  # autumn "rest" keyframe
    (0.0, -1.2, 1.6, -1.0, 0.0),
    (0.0, -2.4, 2.5, 0.1, 0.0),
    (0.0, -2.0, 2.4, -0.3, 0.0),
    (-0.3, -1.1, 1.7, -1.2, 0.6),
    (0.3, -1.1, 1.7, -1.2, -0.6),
    (0.0, -1.9, 1.4, 0.5, 0.0),
    (0.0, -1.3, 1.8, -0.5, 0.0),
)
N_RANDOM_RESTARTS = 40  # per target, on top of the seed list


def _load_urdf_mjcf() -> str:
    import mujoco

    urdf = (
        pathlib.Path(__file__).resolve().parents[3]
        / "callosum"
        / "assets"
        / "so101_parallel_gripper"
        / "so101_parallel_gripper.urdf"
    )
    return mujoco.MjSpec.from_file(str(urdf)).to_xml()


def compile_scene(cfg: Scene2Config, urdf_mjcf: str, tmp_xml: pathlib.Path):
    import mujoco

    tmp_xml.write_text(build_scene_xml(cfg, urdf_mjcf))
    try:
        return mujoco.MjModel.from_xml_path(str(tmp_xml))
    finally:
        tmp_xml.unlink(missing_ok=True)


def oracle_targets(
    cfg: Scene2Config, cube_center: np.ndarray, yaw: float
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """(label, pos, quat) for every site pose the E0 oracle can command."""
    r_y = logic.quat_rotate(logic.quat_about_axis("z", yaw), np.array([0.0, 1.0, 0.0]))
    z0 = float(cube_center[2])
    targets = []
    for side, sign in (("left", -1.0), ("right", 1.0)):
        quat = grasp_quat_world(side, yaw, cfg.grasp_tilt_rad)
        fingers = logic.quat_rotate(quat, np.array([0.0, -1.0, 0.0]))
        for tag in ("pregrasp", "grasp"):
            for jy in SITE_JITTER_Y:
                for jz in SITE_JITTER_Z:
                    grasp = (
                        cube_center
                        + r_y * (sign * (cfg.grasp_offset_y + jy))
                        + np.array([0.0, 0.0, jz])
                    )
                    pos = grasp - cfg.approach_depth * fingers if tag == "pregrasp" else grasp
                    targets.append((f"{side}/{tag}", pos, quat))
        for jy in SITE_JITTER_Y:  # the lifted grasp (after the 5 cm lift)
            grasp = cube_center + r_y * (sign * (cfg.grasp_offset_y + jy))
            targets.append((f"{side}/lifted", grasp + np.array([0.0, 0.0, cfg.lift_height]), quat))
        home_sign = -1.0 if side == "left" else 1.0
        targets.append(
            (
                f"{side}/home",
                np.array([0.0, home_sign * cfg.home_offset_y, z0]),
                grasp_quat_world(side, 0.0, cfg.grasp_tilt_rad),
            )
        )
    return targets


def _arm_qpos_adr(model, mujoco, side: str) -> list[int]:
    return [
        int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_{n}")])
        for n in ik.ARM_JOINT_NAMES
    ]


def _joint_qpos_adr(model, mujoco, name: str) -> int:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if jid < 0:
        raise ValueError(f"joint {name!r} not found")
    return int(model.jnt_qposadr[jid])


def _classify_contacts(model, data) -> tuple[int, int]:
    """Count (forbidden, struct-arm-touches-cube) contacts at the current state."""
    left_arm = CONT_LEFT_ARM | CONT_LEFT_FINGER
    right_arm = CONT_RIGHT_ARM | CONT_RIGHT_FINGER
    fingers = CONT_LEFT_FINGER | CONT_RIGHT_FINGER
    forbidden = warn = 0
    for i in range(data.ncon):
        c = data.contact[i]
        t1, t2 = int(model.geom_contype[c.geom1]), int(model.geom_contype[c.geom2])
        cube1, cube2 = t1 == CONT_CUBE, t2 == CONT_CUBE
        if cube1 and cube2:
            forbidden += 1
            continue
        struct_cube = (t1 in (CONT_LEFT_ARM, CONT_RIGHT_ARM) and cube2) or (
            t2 in (CONT_LEFT_ARM, CONT_RIGHT_ARM) and cube1
        )
        if struct_cube:
            warn += 1
            continue
        cross = (t1 & left_arm and t2 & right_arm) or (t2 & left_arm and t1 & right_arm)
        finger_pair = (t1 & fingers) and (t2 & fingers)
        if cross and not finger_pair:
            forbidden += 1
    return forbidden, warn


def _pad_cube_contact_count(model, mujoco, data, side: str) -> int:
    """Number of pads (0..2) of ``side`` touching a cubelet at the current state."""
    n = 0
    for pad in ("clamp_1_pad", "clamp_2_pad"):
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_{pad}")
        if gid < 0:
            continue
        for i in range(data.ncon):
            c = data.contact[i]
            other = c.geom2 if c.geom1 == gid else c.geom1 if c.geom2 == gid else -1
            if other >= 0 and int(model.geom_contype[other]) == CONT_CUBE:
                n += 1
                break
    return n


def probe_dist(
    cfg: Scene2Config, urdf_mjcf: str, tmp_xml: pathlib.Path, seeds: list[np.ndarray]
) -> dict:
    import mujoco

    rng = np.random.default_rng(12345)
    model = compile_scene(cfg, urdf_mjcf, tmp_xml)
    ik_kwargs = {
        "damping": cfg.ik_damping,
        "max_iters": cfg.ik_max_iters,
        "step_limit": cfg.ik_step_limit,
        "tol_pos": cfg.ik_tol_pos,
        "tol_rot": cfg.ik_tol_rot,
    }
    iks = {s: ik.ArmIK(model, s, **ik_kwargs) for s in ("left", "right")}
    cube_center = np.array([0.0, 0.0, cfg.table_top_z + PITCH])
    q0_full = np.zeros(model.nq)
    for side in ("left", "right"):
        adr = _arm_qpos_adr(model, mujoco, side)
        q0_full[adr] = seeds[0]

    success = {"left": [], "right": []}
    grip = {s: [0, 0] for s in ("left", "right")}  # [poses checked, with both pads on cube]
    forbidden_total = warn_total = 0
    worst_pos_ok = 0.0
    data = mujoco.MjData(model)

    for yaw_deg in YAW_JITTERS_DEG:
        yaw = math.radians(yaw_deg)
        for xy_j in XY_JITTERS:
            jvec = logic.quat_rotate(logic.quat_about_axis("z", yaw), np.array([xy_j, xy_j, 0.0]))
            center = cube_center + jvec
            for tag, pos, quat in oracle_targets(cfg, center, yaw):
                side = tag.split("/")[0]
                ok, q_arm, err_p, _ = False, None, float("inf"), None
                extra = [
                    rng.uniform(iks[side].jnt_range[:, 0], iks[side].jnt_range[:, 1])
                    for _ in range(N_RANDOM_RESTARTS)
                ]
                for seed in seeds:  # first converging seed wins
                    q0_full[iks[side].qpos_adr] = seed
                    ok, q_arm, err_p, _ = iks[side].solve(pos, quat, q0_full)
                    if ok:
                        break
                if not ok:  # analytic seed, then random restarts
                    q0_full[iks[side].qpos_adr] = seeds[0]
                    ok, q_arm, err_p, _ = iks[side].solve_with_seeds(pos, quat, q0_full, extra)
                success[side].append(ok)
                if ok:
                    worst_pos_ok = max(worst_pos_ok, err_p)
                if not (ok and ("grasp" in tag or "lifted" in tag)):
                    continue
                # Place the solved arm at the grasp and inspect the contacts.
                data.qpos[:] = 0.0
                for other in ("left", "right"):
                    data.qpos[_arm_qpos_adr(model, mujoco, other)] = seeds[0]
                data.qpos[iks[side].qpos_adr] = q_arm
                # place the cube at the jittered table pose (root + cubelets)
                root_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, logic.ROOT_BODY)
                root_jnt = int(model.body_jntadr[root_body])
                rq = int(model.jnt_qposadr[root_jnt])
                data.qpos[rq : rq + 3] = center
                yaw_q = logic.quat_about_axis("z", yaw)
                data.qpos[rq + 3 : rq + 7] = yaw_q
                nominal = logic.nominal_positions(2 * PITCH)
                for cn in logic.cubelet_names():
                    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, cn)
                    jq = int(model.jnt_qposadr[int(model.body_jntadr[bid])])
                    data.qpos[jq : jq + 3] = center + logic.quat_rotate(yaw_q, nominal[cn])
                    data.qpos[jq + 3 : jq + 7] = yaw_q
                data.qpos[_joint_qpos_adr(model, mujoco, f"{side}_right_clamp")] = (
                    cfg.gripper_close_q
                )
                data.qpos[
                    _joint_qpos_adr(model, mujoco, f"{side}_left_clamp")
                ] = -cfg.gripper_close_q
                data.qpos[_joint_qpos_adr(model, mujoco, "layer_hinge")] = 0.0
                mujoco.mj_kinematics(model, data)
                mujoco.mj_comPos(model, data)
                mujoco.mj_collision(model, data)
                n_pads = _pad_cube_contact_count(model, mujoco, data, side)
                grip[side][0] += 1
                grip[side][1] += 1 if n_pads == 2 else 0
                forb, warn = _classify_contacts(model, data)
                forbidden_total += forb
                warn_total += warn

    return {
        "arm_dist": cfg.arm_dist,
        "success": {s: float(np.mean(v)) if v else 0.0 for s, v in success.items()},
        "n": {s: len(v) for s, v in success.items()},
        "worst_pos_ok_mm": 1000.0 * worst_pos_ok,
        "grip": {s: tuple(v) for s, v in grip.items()},
        "forbidden": forbidden_total,
        "struct_cube_warn": warn_total,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arm-dists", type=float, nargs="+", default=[0.20])
    args = parser.parse_args()

    urdf_mjcf = _load_urdf_mjcf()
    tmp_xml = default_scene_path().parent / ".probe_tmp.xml"
    seeds = [np.asarray(s, dtype=float) for s in DEFAULT_SEEDS]
    header = (
        f"{'dist':>5} {'left%':>7} {'right%':>7} {'n/pose':>6} {'worst_p_mm':>10} "
        f"{'gripL':>7} {'gripR':>7} {'forb':>4} {'warn':>4}"
    )
    print(header)
    print("-" * len(header))
    exit_code = 0
    for dist in args.arm_dists:
        cfg = Scene2Config(arm_dist=float(dist))
        try:
            res = probe_dist(cfg, urdf_mjcf, tmp_xml, seeds)
        except Exception:  # noqa: BLE001 — the probe must report, not crash silently
            traceback.print_exc()
            print(f"{dist:>5.2f}  FAILED (see traceback above)")
            exit_code = 1
            continue
        grip_l = f"{res['grip']['left'][1]}/{res['grip']['left'][0]}"
        grip_r = f"{res['grip']['right'][1]}/{res['grip']['right'][0]}"
        print(
            f"{res['arm_dist']:>5.2f} {100 * res['success']['left']:>7.2f} "
            f"{100 * res['success']['right']:>7.2f} {res['n']['left']:>6d} "
            f"{res['worst_pos_ok_mm']:>10.3f} {grip_l:>7} {grip_r:>7} "
            f"{res['forbidden']:>4d} {res['struct_cube_warn']:>4d}"
        )
        if res["forbidden"]:
            exit_code = 1
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
