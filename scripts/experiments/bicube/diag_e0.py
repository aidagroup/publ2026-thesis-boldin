"""Instrumented single-episode diagnostic for the E0 v3 hand-to-hand transfer.

Runs full oracle episodes on the gate-physics scene and prints, per sampled
control tick, the telemetry of BOTH grippers: jaw joint/actuator state, per-pad
cube contacts (count, normal force, penetration, slip), the arm tracking error,
the simultaneous-hold accounting (`joint_hold_ticks` / current streak) and the
hand-to-hand clearances (pads, clamps, wrist plates). A phase-end snapshot is
printed for every phase, so a failing check can be localised to a phase; it
names the holder/receiver pad counts and compares the telemetry joint-hold count
with the env's own counter.

The instrumentation wraps `env.run_episode` (it never re-implements the
execution loop): `env._mj.mj_step` is sampled between physics steps,
`env._phase_check` marks phase ends, and `env.reset` separates the settle steps
from the episode ticks. The env's own joint-hold counter is compared with the
independently counted one at the end.

Knobs mirror smoke_e0.py. Run on the pod (repo root):

    PYTHONPATH=. python scripts/experiments/bicube/diag_e0.py --episodes 1 --seed0 1
"""

from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np

from callosum.experiments.bicube import ik, oracle
from callosum.experiments.bicube.config import BiCubeConfig
from callosum.experiments.bicube.e0_config import (
    add_scene_overrides,
    cfg_from_args,
    episode_env,
)
from callosum.experiments.bicube.scene_config import CONT_CUBE

_PAD_NAMES = ("clamp_1_pad", "clamp_2_pad")
_FINGER_NAMES = ("clamp_1_finger", "clamp_2_finger")


def parse_args() -> argparse.Namespace:
    """CLI: episode count/seed, telemetry verbosity and shared E0 overrides."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed0", type=int, default=1)
    parser.add_argument("--print-every", type=int, default=5, help="print every Nth control tick")
    parser.add_argument(
        "--phases",
        type=str,
        default="A2,A3,B2,B3,C1,D1,D3",
        help="comma-separated phase-name prefixes whose ticks are printed "
        "(v3 transfer: A1/A2/A3 holder, B1/B2 receiver, B3 joint hold, "
        "C1/C2 holder release+retreat, D1/D2/D3 receiver lower+release+settle)",
    )
    add_scene_overrides(parser)
    return parser.parse_args()


def _mj_geom_distance(env, geom1: int, geom2: int, distmax: float = 0.2) -> float | None:
    """Signed distance between two geoms in mm (None when the API is unavailable)."""
    try:
        distance = env._mj.mj_geomDistance(env.model, env.data, geom1, geom2, distmax, None)
    except AttributeError:  # pragma: no cover — mujoco < 3.3 has no geom distance
        return None
    return 1000.0 * float(distance)


def _body_collision_geoms(env, body_name: str) -> list[int]:
    """All collision-class geoms of a body (visual render-only geoms are skipped)."""
    body_id = int(env._mj.mj_name2id(env.model, env._mj.mjtObj.mjOBJ_BODY, body_name))
    if body_id < 0:
        return []
    geoms = []
    for geom_id in range(env.model.ngeom):
        if int(env.model.geom_bodyid[geom_id]) == body_id and int(env.model.geom_contype[geom_id]):
            geoms.append(geom_id)
    return geoms


class GripperProbe:
    """Per-tick telemetry of one arm's gripper (jaws, actuator, pad contacts)."""

    def __init__(self, env, side: str) -> None:
        mujoco = env._mj
        model = env.model
        self.side = side
        self.site = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_ee"))
        self.act = int(env._gripper_act[side])
        self.pads = list(env._pad_geoms[side])
        self.pad_half_x = [float(env.model.geom_size[g][0]) for g in self.pads]
        self.finger_geoms = [
            int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_{name}"))
            for name in _FINGER_NAMES
        ]
        self.finger_geoms = [g for g in self.finger_geoms if g >= 0]
        self.arm_act = [(env._arm_act[(side, j)], j) for j in range(5)]
        self.jnt_names = list(ik.ARM_JOINT_NAMES[:5])
        self.cube_root = int(env._cube_root)
        self.half = BiCubeConfig().pitch
        self.pad_cross_geoms = list(self.pads)
        self.link5_geoms = _body_collision_geoms(env, f"{side}_link5_1")

    def sample(self, env) -> dict:
        """One snapshot of this gripper: pads, actuator, tracking and contacts."""
        mujoco = env._mj
        data, model = env.data, env.model
        xhat = np.asarray(data.site_xmat[self.site]).reshape(3, 3)[:, 0]
        cube_c = np.asarray(data.xpos[self.cube_root], dtype=float)
        cube_proj = float(cube_c @ xhat)
        pads = []
        for j, (gid, half_x) in enumerate(zip(self.pads, self.pad_half_x, strict=True)):
            rot = np.asarray(data.geom_xmat[gid]).reshape(3, 3)
            # jaw1 (master) sits on +x_site, jaw2 (slave) on -x_site: the inner
            # face of jaw1 looks towards -x, jaw2's towards +x
            sign = -1.0 if j == 0 else 1.0
            face = np.asarray(data.geom_xpos[gid], dtype=float) + sign * half_x * rot[:, 0]
            proj = float(face @ xhat)
            penetration = (
                (cube_proj + self.half - proj) if j == 0 else (proj - cube_proj + self.half)
            )
            n_con = 0
            force_n = 0.0
            align = 0.0
            slip = 0.0
            bodies: list[str] = []
            jac_pad = np.zeros((3, model.nv))
            jac_other = np.zeros((3, model.nv))
            for i in range(data.ncon):
                contact = data.contact[i]
                if int(contact.geom1) == gid:
                    other = int(contact.geom2)
                elif int(contact.geom2) == gid:
                    other = int(contact.geom1)
                else:
                    continue
                if int(model.geom_contype[other]) != CONT_CUBE:
                    continue
                n_con += 1
                force6 = np.zeros(6)
                mujoco.mj_contactForce(model, data, i, force6)
                force_n += float(force6[0])
                normal = np.asarray(contact.frame[:3], dtype=float)
                align = max(align, float(abs(normal @ xhat)))
                mujoco.mj_jac(
                    model, data, jac_pad, None, np.asarray(contact.pos), int(model.geom_bodyid[gid])
                )
                mujoco.mj_jac(
                    model,
                    data,
                    jac_other,
                    None,
                    np.asarray(contact.pos),
                    int(model.geom_bodyid[other]),
                )
                rel = jac_other @ data.qvel - jac_pad @ data.qvel
                slip = max(slip, float(np.linalg.norm(rel - (rel @ normal) * normal)))
                name = mujoco.mj_id2name(
                    model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[other])
                )
                if name and name not in bodies:
                    bodies.append(name)
            pads.append(
                {
                    "n": n_con,
                    "f": force_n,
                    "pen_mm": 1000.0 * float(penetration),
                    "align": align,
                    "slip": slip,
                    "bodies": ",".join(b.split("_")[-1] for b in bodies) or "-",
                }
            )
        actuator_force = float(data.actuator_force[self.act])
        tracking = 0.0
        worst_joint = "-"
        at_limit = 0
        for actuator, joint_index in self.arm_act:
            qadr = int(model.jnt_qposadr[int(model.actuator_trnid[actuator, 0])])
            error = abs(float(data.qpos[qadr]) - float(data.ctrl[actuator]))
            if error > tracking:
                tracking = error
                worst_joint = self.jnt_names[joint_index]
            joint_id = int(model.actuator_trnid[actuator, 0])
            lo, hi = model.jnt_range[joint_id]
            q = float(data.qpos[qadr])
            if q <= lo + 1e-4 or q >= hi - 1e-4:
                at_limit += 1
        foreign: list[str] = []
        for i in range(data.ncon):
            contact = data.contact[i]
            force6 = np.zeros(6)
            mujoco.mj_contactForce(model, data, i, force6)
            name1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom1) or "?"
            name2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom2) or "?"
            if float(force6[0]) > 1.0 and (
                name1.startswith(self.side) or name2.startswith(self.side)
            ):
                label = f"{name1}x{name2}={force6[0]:.0f}N"
                if label not in foreign:
                    foreign.append(label)
        return {
            "pads": pads,
            "act_f": actuator_force,
            "ctrl_mm": 1000.0 * float(data.ctrl[self.act]),
            "jerr_mm": 1000.0 * tracking,
            "jname": worst_joint,
            "at_limit": at_limit,
            "tcp_z": float(data.site_xpos[self.site][2]),
            "foreign": " ".join(foreign[:2]) or "-",
        }


def hand_hand_gaps(env, left: GripperProbe, right: GripperProbe) -> dict[str, float | None]:
    """Min signed hand-to-hand distances (mm) for pads, clamp links and wrist plates."""

    def min_distance(geoms_a: list[int], geoms_b: list[int]) -> float | None:
        best = None
        for ga in geoms_a:
            for gb in geoms_b:
                distance = _mj_geom_distance(env, ga, gb)
                if distance is None:
                    return None
                best = distance if best is None else min(best, distance)
        return best

    return {
        "pad": min_distance(left.pad_cross_geoms, right.pad_cross_geoms),
        "clamp": min_distance(left.finger_geoms, right.finger_geoms),
        "link5": min_distance(left.link5_geoms, right.link5_geoms),
    }


def _phase_starts(plan, control_dt: float) -> list[tuple[int, str]]:
    """(first control tick, phase name) pairs of the plan."""
    starts: list[tuple[int, str]] = []
    tick = 1
    for phase in plan:
        starts.append((tick, phase.name))
        tick += max(1, round(phase.duration_s / control_dt))
    return starts


def _phase_at(tick: int, starts: list[tuple[int, str]]) -> str:
    """Phase name owning the given 1-based control tick."""
    name = starts[0][1]
    for start, phase_name in starts:
        if tick >= start:
            name = phase_name
        else:
            break
    return name


def _fmt(value: float | None, width: int) -> str:
    """Format an optional millimetre value for the telemetry table."""
    return f"{'-':>{width}}" if value is None else f"{value:>{width}.1f}"


def run_instrumented(env, probes, plan, seed: int, args) -> object:
    """Run one episode with per-tick telemetry; returns the env episode result."""
    cfg = env.cfg
    steps_per_tick = max(1, round(cfg.control_dt / model_timestep(env)))
    phase_starts = _phase_starts(plan, cfg.control_dt)
    show = tuple(part for part in args.phases.split(",") if part)
    every = max(1, args.print_every)
    state = {"step": 0, "tick": 0, "in_reset": True, "hold": 0, "streak": 0, "best": 0}
    orig_step = env._mj.mj_step
    orig_reset = env.reset
    orig_check = env._phase_check
    left, right = probes["left"], probes["right"]

    def reset(seed=None):
        state["in_reset"] = True
        try:
            return orig_reset(seed)
        finally:
            state["in_reset"] = False
            state["step"] = 0
            state["tick"] = 0
            state["hold"] = 0
            state["streak"] = 0

    def sampled_step(model, data, *a, **k):
        orig_step(model, data, *a, **k)
        if state["in_reset"]:
            return
        state["step"] += 1
        if state["step"] % steps_per_tick:
            return
        state["tick"] += 1
        tick = state["tick"]
        phase = _phase_at(tick, phase_starts)
        force = cfg.grip_contact_min_force
        left_pads = env.pads_on_cube("left", force)
        right_pads = env.pads_on_cube("right", force)
        holding = left_pads >= 2 and right_pads >= 2
        state["hold"] += int(holding)
        state["streak"] = state["streak"] + 1 if holding else 0
        state["best"] = max(state["best"], state["streak"])
        if not any(phase.startswith(prefix) for prefix in show):
            return
        if tick % every:
            return
        samples = {side: probes[side].sample(env) for side in ("left", "right")}
        gaps = hand_hand_gaps(env, left, right)
        for side in ("left", "right"):
            sample = samples[side]
            pads = sample["pads"]
            print(
                f"{phase:>20} {tick * cfg.control_dt:>5.2f} {side:>5} "
                f"{pads[0]['pen_mm']:>7.2f} {pads[0]['f']:>6.2f} "
                f"{pads[1]['pen_mm']:>7.2f} {pads[1]['f']:>6.2f} "
                f"{left_pads if side == 'left' else right_pads:>4d} "
                f"{sample['act_f']:>6.2f} {state['hold']:>5d} {state['streak']:>6d} "
                f"{_fmt(gaps['pad'], 7)} {_fmt(gaps['clamp'], 9)} {_fmt(gaps['link5'], 7)} "
                f"{sample['jerr_mm']:>6.1f} {sample['jname']:>16} {sample['at_limit']:>4d} "
                f"{sample['foreign']:>10}"
            )

    def checked(phase, nominal_z):
        fail = orig_check(phase, nominal_z)
        gaps = hand_hand_gaps(env, left, right)
        pad_counts = {
            side: env.pads_on_cube(side, cfg.grip_contact_min_force) for side in ("left", "right")
        }
        holder, receiver = oracle.HOLDER, oracle.RECEIVER
        print(
            f"== end {phase.name:>20}: check={phase.check or '-':>15} fail={fail!s:>24} "
            f"pads holder/receiver={pad_counts[holder]}/{pad_counts[receiver]} "
            f"joint_hold_ticks telem/env={state['hold']}/{env._hold.joint_hold_ticks} "
            f"best_streak={state['best']} "
            f"gap_pad={_fmt(gaps['pad'], 7)} gap_clamp={_fmt(gaps['clamp'], 9)} "
            f"cube_z={1000.0 * float(env.cube_center()[2]):.1f}mm"
        )
        return fail

    env.reset = reset
    env._mj.mj_step = sampled_step
    env._phase_check = checked
    try:
        result = env.run_episode(plan, seed=seed)
    finally:
        env.reset = orig_reset
        env._mj.mj_step = orig_step
        env._phase_check = orig_check
    print(
        f"telemetry joint_hold_ticks={state['hold']} (env counter={result.joint_hold_ticks}) "
        f"best_streak={state['best']}"
    )
    return result


def model_timestep(env) -> float:
    """Physics timestep of the env model."""
    return float(env.model.opt.timestep)


def main() -> int:
    """Diagnose the requested episodes; always returns the env inspection result."""
    args = parse_args()
    cfg = cfg_from_args(args)
    header = (
        f"{'phase':>20} {'t':>5} {'side':>5} {'pen1':>7} {'f1':>6} {'pen2':>7} {'f2':>6} "
        f"{'pads':>4} {'act_f':>6} {'hold':>5} {'streak':>6} {'gap_pad':>7} {'gap_clamp':>9} "
        f"{'gap_l5':>7} {'jerr':>6} {'joint':>16} {'lim':>4} {'contacts':>10}"
    )
    print(header)
    print("-" * len(header))
    started = time.perf_counter()
    with episode_env(cfg, "diag") as env:
        probes = {"left": GripperProbe(env, "left"), "right": GripperProbe(env, "right")}
        for ep in range(args.episodes):
            seed = args.seed0 + ep
            pose = env.reset(seed=seed)
            plan = oracle.build_e0_plan(pose, cfg)
            print(
                f"\n=== episode {ep} seed {seed} yaw={math.degrees(pose.yaw_rad):.2f}deg " + "==="
            )
            result = run_instrumented(env, probes, plan, seed, args)
            print(
                f"result success={result.success} reason={result.reason!r} "
                f"phase={result.phase} steps={result.steps} "
                f"joint_hold_ticks={result.joint_hold_ticks} "
                f"holder/receiver pads={result.holder_pads_final}/{result.receiver_pads_final} "
                f"cube_z={1000.0 * float(result.cube_center[2]):.1f}mm "
                f"nominal_z={1000.0 * cfg.cube_center_z:.1f}mm "
                f"violations={result.violations}"
            )
    print(f"\nwall={time.perf_counter() - started:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
