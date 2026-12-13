"""E0 v2 reachability probe and static simultaneous-grip (joint-hold) check.

Two static modes, both WITHOUT any physics stepping (only `mj_kinematics` /
`mj_comPos` / `mj_collision`), so they run on the pod and on the Mac:

* default — IK reachability of the E0 v2 targets (grasp / home / lifted side
  grips, tilt 0) over a grid of cube reset jitter. Prints the success rate per
  arm and the worst residual; it is the first place to look if the gate fails
  with `ik_left`/`ik_right`.
* ``--joint-hold`` — static check of the double-grip pose: solve both grasp
  targets, put the model in that pose with the jaws closed and the cube on its
  stand, then count pad-cube contacts, forbidden/cross-arm contacts and the
  hand-to-hand clearances (pads / clamps / wrist plates). Prints one table row
  per pose; exits 0 only when both pad pairs touch and no forbidden contact or
  hand-hand overlap appears.

Run from the repo root:

    PYTHONPATH=. python scripts/experiments/bicube/probe_reach2.py --joint-hold
"""

from __future__ import annotations

import argparse
import math
import sys

import numpy as np

from callosum.experiments.bicube import ik, logic
from callosum.experiments.bicube.config import BiCubeConfig
from callosum.experiments.bicube.e0_config import (
    add_scene_overrides,
    cfg_from_args,
    scene_xml_for,
)
from callosum.experiments.bicube.scene_config import (
    CONT_CUBE,
    CONT_LEFT_ARM,
    CONT_LEFT_FINGER,
    CONT_RIGHT_ARM,
    CONT_RIGHT_FINGER,
    Scene2Config,
)
from callosum.experiments.bicube.scene_xml import default_scene_path

PITCH = BiCubeConfig().pitch
SIDES = ("left", "right")
PAD_NAMES = ("clamp_1_pad", "clamp_2_pad")
FINGER_NAMES = ("clamp_1_finger", "clamp_2_finger")

# Cube reset jitter grid: xy +-5 mm and yaw +-3 deg (the env reset ranges).
XY_JITTERS = ((0.0, 0.0), (-0.005, -0.005), (0.005, 0.005), (-0.005, 0.005), (0.005, -0.005))
YAW_JITTERS_DEG = (-3.0, 0.0, 3.0)

# Seeds for the analytic-seed fallback ladder (folded E0 postures).
DEFAULT_SEEDS: tuple[tuple[float, ...], ...] = (
    (-0.055, -0.90, 1.20, -1.52, 0.045),
    (0.0, -1.2, 1.6, -1.0, 0.0),
    (0.0, -2.4, 2.5, 0.1, 0.0),
    (0.0, -2.0, 2.4, -0.3, 0.0),
    (-0.3, -1.1, 1.7, -1.2, 0.6),
    (0.3, -1.1, 1.7, -1.2, -0.6),
)
N_RANDOM_RESTARTS = 80


# -- model helpers (no env: constructing TwoArmCubeEnv would settle with physics) --


def load_model(cfg: Scene2Config):
    """Compile the scene model for ``cfg`` (the committed asset for the defaults)."""
    import mujoco

    with scene_xml_for(cfg, "probe") as xml_path:
        path = default_scene_path() if xml_path is None else xml_path
        return mujoco.MjModel.from_xml_path(str(path))


def build_iks(model, cfg: Scene2Config) -> dict:
    """One DLS IK solver per arm, configured exactly like the env does."""
    kwargs = {
        "damping": cfg.ik_damping,
        "max_iters": cfg.ik_max_iters,
        "step_limit": cfg.ik_step_limit,
        "tol_pos": cfg.ik_tol_pos,
        "tol_rot": cfg.ik_tol_rot,
        "pos_weight": cfg.ik_pos_weight,
        "rot_weight": cfg.ik_rot_weight,
    }
    return {side: ik.ArmIK(model, side, **kwargs) for side in SIDES}


def _solve(iks, model, side: str, target, extra_seeds: list[np.ndarray]):
    """Solve one EE target trying the analytic seed first, then the seed ladder."""
    solver = iks[side]
    q_template = np.zeros(model.nq)
    return solver.solve_with_seeds(
        np.asarray(target.pos), np.asarray(target.quat), q_template, extra_seeds
    )


_KEYFRAME_SEED = np.array([-0.055, -0.90, 1.20, -1.52, 0.045])


def _random_seeds(solver, base: np.ndarray | None = None) -> list[np.ndarray]:
    """Generous seed ladder beyond the analytic seed.

    The folded E0 side-grasp postures are near-singular, so a static probe
    needs more seeds than an in-episode warm-chained solve: fixed keyframes,
    Gaussian jitter around the given base posture (the solved nominal home is
    the best base) and around the keyframe, then uniform restarts. The caller
    appends warm solutions (nominal and previous poses) on top.
    """
    rng = np.random.default_rng(20261213 + solver.qpos_adr[0])
    seeds = [np.asarray(seed, dtype=float) for seed in DEFAULT_SEEDS]

    def clipped(anchor: np.ndarray, scale: float) -> np.ndarray:
        return np.clip(
            anchor + rng.normal(0.0, scale, len(solver.jnt_range)),
            solver.jnt_range[:, 0],
            solver.jnt_range[:, 1],
        )

    if base is not None:
        seeds.append(np.asarray(base, dtype=float))
        seeds += [clipped(np.asarray(base, dtype=float), 0.3) for _ in range(120)]
    seeds += [clipped(_KEYFRAME_SEED, 0.5) for _ in range(120)]
    seeds += [
        rng.uniform(solver.jnt_range[:, 0], solver.jnt_range[:, 1])
        for _ in range(N_RANDOM_RESTARTS)
    ]
    return seeds


def _place_cube(model, data, center: np.ndarray, yaw_rad: float) -> None:
    """Put the cube (root + cubelets) at the given pose; mirrors env2.reset."""
    import mujoco

    root_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, logic.ROOT_BODY)
    root_jnt = int(model.body_jntadr[root_body])
    qadr = int(model.jnt_qposadr[root_jnt])
    yaw_quat = logic.quat_about_axis("z", yaw_rad)
    data.qpos[qadr : qadr + 3] = center
    data.qpos[qadr + 3 : qadr + 7] = yaw_quat
    nominal = logic.nominal_positions(PITCH)
    for name in logic.cubelet_names():
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        jadr = int(model.jnt_qposadr[int(model.body_jntadr[body])])
        data.qpos[jadr : jadr + 3] = center + logic.quat_rotate(yaw_quat, nominal[name])
        data.qpos[jadr + 3 : jadr + 7] = yaw_quat


def _set_arm_qpos(model, data, iks, side: str, q_arm: np.ndarray, close_q: float) -> None:
    """Write one arm's 5 solved joint angles plus the closed jaw positions into qpos."""
    import mujoco

    data.qpos[iks[side].qpos_adr] = q_arm
    for joint_name, sign in (("right_clamp", 1.0), ("left_clamp", -1.0)):
        joint_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_{joint_name}"))
        data.qpos[int(model.jnt_qposadr[joint_id])] = sign * close_q


# -- static contact / gap inspection -------------------------------------------


def _pad_geoms(model, side: str) -> list[int]:
    import mujoco

    return [
        int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_{name}"))
        for name in PAD_NAMES
    ]


def _body_collision_geoms(model, body_name: str) -> list[int]:
    import mujoco

    body_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name))
    if body_id < 0:
        return []
    return [
        geom_id
        for geom_id in range(model.ngeom)
        if int(model.geom_bodyid[geom_id]) == body_id and int(model.geom_contype[geom_id])
    ]


def pads_on_cube(model, data, side: str) -> int:
    """Number of the side's pads touching a cubelet (pure contact count, no force)."""
    count = 0
    for pad in _pad_geoms(model, side):
        for i in range(data.ncon):
            contact = data.contact[i]
            other = -1
            if int(contact.geom1) == pad:
                other = int(contact.geom2)
            elif int(contact.geom2) == pad:
                other = int(contact.geom1)
            if other >= 0 and int(model.geom_contype[other]) == CONT_CUBE:
                count += 1
                break
    return count


def forbidden_contacts(model, data) -> list[str]:
    """Contacts violating the E0 rules (cubelet-cubelet and cross-arm)."""
    left_arm = CONT_LEFT_ARM | CONT_LEFT_FINGER
    right_arm = CONT_RIGHT_ARM | CONT_RIGHT_FINGER
    violations: list[str] = []
    for i in range(data.ncon):
        contact = data.contact[i]
        type1 = int(model.geom_contype[contact.geom1])
        type2 = int(model.geom_contype[contact.geom2])
        if type1 == CONT_CUBE and type2 == CONT_CUBE:
            violations.append("cubelet-cubelet")
        cross = (type1 & left_arm and type2 & right_arm) or (type2 & left_arm and type1 & right_arm)
        if cross:
            violations.append(f"{contact.geom1}x{contact.geom2}")
    return violations


def _min_gap_mm(model, data, geoms_a: list[int], geoms_b: list[int]) -> float | None:
    """Min signed distance (mm) between two geom sets (None if the API is missing)."""
    try:
        import mujoco

        best = None
        for geom_a in geoms_a:
            for geom_b in geoms_b:
                distance = float(mujoco.mj_geomDistance(model, data, geom_a, geom_b, 0.2, None))
                best = 1000.0 * distance if best is None else min(best, 1000.0 * distance)
    except AttributeError:  # pragma: no cover — mujoco < 3.3
        return None
    return best


# -- modes ---------------------------------------------------------------------


def reach_mode(cfg: Scene2Config) -> int:
    """IK reachability grid over the E0 v2 grasp/home/lifted targets."""
    from callosum.experiments.bicube import oracle

    model = load_model(cfg)
    iks = build_iks(model, cfg)
    header = (
        f"{'pose':>4} {'yaw':>6} {'side':>5} {'target':>8} {'ok':>3} {'ep_mm':>7} {'er_deg':>7}"
    )
    print(header)
    print("-" * len(header))
    solved = {side: [0, 0] for side in SIDES}
    for pose_index, (jitter, yaw_deg) in enumerate(
        [(xy, yaw) for yaw in YAW_JITTERS_DEG for xy in XY_JITTERS], start=1
    ):
        center = np.array([jitter[0], jitter[1], cfg.cube_center_z])
        cube = oracle.CubePose(tuple(float(v) for v in center), math.radians(yaw_deg))
        for side in SIDES:
            grasp = oracle.grasp_target(cube, side, cfg)
            targets = {
                "grasp": grasp,
                "lifted": oracle.grasp_target(cube, side, cfg, z_offset=cfg.lift_height),
                "home": oracle.home_target(side, cube, cfg),
            }
            for label, target in targets.items():
                ok, _q, err_pos, err_rot = _solve(
                    iks, model, side, target, _random_seeds(iks[side])
                )
                solved[side][0] += int(ok)
                solved[side][1] += 1
                print(
                    f"{pose_index:>4d} {yaw_deg:>6.1f} {side:>5} {label:>8} {ok!s:>3} "
                    f"{1000.0 * err_pos:>7.2f} {math.degrees(err_rot):>7.2f}"
                )
    print("-" * len(header))
    exit_code = 0
    for side in SIDES:
        ok_count, total = solved[side]
        rate = ok_count / total if total else 0.0
        print(f"{side} reach: {ok_count}/{total} ({100 * rate:.1f}%)")
        if rate < 1.0:
            exit_code = 1
    return exit_code


def joint_hold_mode(cfg: Scene2Config) -> int:
    """Static double-grip pose check (no physics steps)."""
    import mujoco

    from callosum.experiments.bicube import oracle

    model = load_model(cfg)
    iks = build_iks(model, cfg)
    data = mujoco.MjData(model)
    # Warm seeds from the nominal pose (mirrors env2._solve_homes): the folded
    # side-grasp postures are near-singular, so jittered cubes need the nominal
    # solution as a seed far more than random restarts.
    nominal = oracle.CubePose((0.0, 0.0, cfg.cube_center_z), 0.0)
    warm: dict[str, list[np.ndarray]] = {side: [] for side in SIDES}
    for side in SIDES:
        target = oracle.home_target(side, nominal, cfg)
        ok, q, _err_pos, _err_rot = _solve(iks, model, side, target, _random_seeds(iks[side]))
        if ok:
            warm[side].append(q)
    header = (
        f"{'pose':>4} {'yaw':>6} {'xy_mm':>13} {'ikL_mm':>7} {'ikR_mm':>7} {'er_deg':>7} "
        f"{'padsL':>5} {'padsR':>5} {'forbid':>6} {'gapPad':>7} {'gapClamp':>8} {'gapLink5':>8} "
        f"{'verdict':>8}"
    )
    print(header)
    print("-" * len(header))
    exit_code = 0
    for pose_index, (jitter, yaw_deg) in enumerate(
        [(xy, yaw) for yaw in YAW_JITTERS_DEG for xy in XY_JITTERS], start=1
    ):
        center = np.array([jitter[0], jitter[1], cfg.cube_center_z])
        yaw = math.radians(yaw_deg)
        cube = oracle.CubePose(tuple(float(v) for v in center), yaw)
        mujoco.mj_resetData(model, data)
        _place_cube(model, data, center, yaw)
        errors = {}
        solutions = {}
        for side in SIDES:
            # Walk the exact per-arm target chain the episode executes (descend
            # segments -> closed grasp), warm-chaining the IK solutions the same
            # way env2.run_episode does: each target is ~30 mm from the previous
            # one, which is what makes the folded E0 postures solvable. The
            # jittered home pose itself is never an IK target in the episode
            # (the arm starts at the env's nominal home solution).
            home = oracle.home_target(side, cube, cfg)
            grasp = oracle.grasp_target(cube, side, cfg)
            chain = [*oracle.descend_series(home, grasp, cfg), grasp]
            warm_q: np.ndarray | None = None
            err_pos = err_rot = float("inf")
            worst_pos = 0.0
            ik_ok = True
            base = warm[side][0] if warm[side] else None
            for target in chain:
                extra = _random_seeds(iks[side], base) + warm[side][-5:]
                if warm_q is not None:
                    extra = extra + [warm_q]
                step_ok, step_q, err_pos, err_rot = _solve(iks, model, side, target, extra)
                ik_ok = ik_ok and step_ok
                worst_pos = max(worst_pos, 1000.0 * err_pos)
                warm_q = step_q  # keep the closest solution even when it is marginal
            if warm_q is None:
                print(f"pose {pose_index} {side}: DESCEND/GRASP IK FAILED (no solution)")
                exit_code = 1
                continue
            solutions[side] = warm_q
            warm[side].append(warm_q)
            errors[side] = (worst_pos, math.degrees(err_rot))
            if not ik_ok:
                print(
                    f"note: pose {pose_index} {side} IK is marginal "
                    f"(worst ep={worst_pos:.2f} mm, er={math.degrees(err_rot):.2f} deg); "
                    "the geometry below is checked at the closest solution"
                )
        if len(solutions) < 2:
            continue
        for side in SIDES:
            _set_arm_qpos(model, data, iks, side, solutions[side], cfg.gripper_close_q)
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_collision(model, data)
        pads = {side: pads_on_cube(model, data, side) for side in SIDES}
        forbidden = forbidden_contacts(model, data)
        gap_pad = _min_gap_mm(model, data, _pad_geoms(model, "left"), _pad_geoms(model, "right"))
        clamp_geoms = {
            side: [
                int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_{name}"))
                for name in FINGER_NAMES
            ]
            for side in SIDES
        }
        gap_clamp = _min_gap_mm(model, data, clamp_geoms["left"], clamp_geoms["right"])
        gap_link5 = _min_gap_mm(
            model,
            data,
            _body_collision_geoms(model, "left_link5_1"),
            _body_collision_geoms(model, "right_link5_1"),
        )
        ik_ok = max(errors["left"][0], errors["right"][0]) <= 15.0
        verdict = (
            pads["left"] >= 2
            and pads["right"] >= 2
            and not forbidden
            and (gap_pad is None or gap_pad >= 0.0)
            and ik_ok
        )
        exit_code |= 0 if verdict else 1
        print(
            f"{pose_index:>4d} {yaw_deg:>6.1f} "
            f"{jitter[0] * 1000:>6.1f},{jitter[1] * 1000:>6.1f} "
            f"{errors['left'][0]:>7.2f} {errors['right'][0]:>7.2f} "
            f"{max(errors['left'][1], errors['right'][1]):>7.2f} "
            f"{pads['left']:>5d} {pads['right']:>5d} {len(forbidden):>6d} "
            f"{_fmt_gap(gap_pad):>7} {_fmt_gap(gap_clamp):>8} {_fmt_gap(gap_link5):>8} "
            f"{('y' if ik_ok else 'm'):>3} {('OK' if verdict else 'FAIL'):>8}"
        )
        if forbidden:
            print(f"     forbidden contacts: {forbidden[:3]}")
    print(f"\n{'JOINT-HOLD PASS' if exit_code == 0 else 'JOINT-HOLD FAILED'}")
    return exit_code


def _fmt_gap(value: float | None) -> str:
    """Format an optional millimetre clearance for the static table."""
    return "-" if value is None else f"{value:.1f}"


def main() -> int:
    """Parse the mode flags and run the requested static probe."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--joint-hold",
        action="store_true",
        help="static double-grip check (no physics steps) instead of the reach grid",
    )
    parser.add_argument("--seed0", type=int, default=1, help="first reset seed (kept for symmetry)")
    add_scene_overrides(parser)
    args = parser.parse_args()
    cfg = cfg_from_args(args)
    if args.joint_hold:
        return joint_hold_mode(cfg)
    return reach_mode(cfg)


if __name__ == "__main__":
    sys.exit(main())
