"""E0 v3 smoke probe: run N full oracle episodes on CPU, one env (pod/local sanity).

E0 v3 is the real hand-to-hand transfer: the holder takes the cube off the stand,
lifts it by `cfg.lift_height`, the receiver takes it in the air, the holder
releases and retreats, and the receiver lowers the cube back onto the stand and
lets go. Each episode resets with a fresh seed, builds the oracle plan from the
actual (jittered) cube pose and executes it on the gate-physics scene. Prints the
per-episode outcome, the simultaneous-hold telemetry (required by the final gate:
both pad pairs on the cube for >= `joint_hold_min_ticks` ticks) and the gripper
state of both hands at the end. Exit code 0 only when every episode succeeded;
the 256-episode gate is `run_e0_gate.py`.

Run from the repo root (pod: the project venv has mujoco; macOS: use the
one-off command in the README):

    PYTHONPATH=. python scripts/experiments/bicube/smoke_e0.py --episodes 3
"""

from __future__ import annotations

import argparse
import sys
import time

from callosum.experiments.bicube.e0_config import (
    add_scene_overrides,
    cfg_from_args,
    episode_env,
)


def parse_args() -> argparse.Namespace:
    """CLI: episode count/seed plus the shared E0 scene overrides."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed0", type=int, default=1)
    add_scene_overrides(parser)
    return parser.parse_args()


def main() -> int:
    """Run the episodes; returns 0 only when all of them succeed."""
    from callosum.experiments.bicube import oracle

    args = parse_args()
    cfg = cfg_from_args(args)
    header = (
        f"{'ep':>3} {'seed':>5} {'ok':>5} {'reason':>24} {'phase':>20} {'steps':>6} "
        f"{'hold':>5} {'L/R':>5} {'pads':>4} {'z_mm':>7} {'xy_mm':>7} {'vmax':>6} {'drift':>7}"
    )
    print(header)
    print("-" * len(header))
    successes = 0
    started = time.perf_counter()
    sim_total = 0.0
    plan_s = 0.0
    with episode_env(cfg, "smoke") as env:
        for ep in range(args.episodes):
            seed = args.seed0 + ep
            pose = env.reset(seed=seed)
            plan = oracle.build_e0_plan(pose, cfg)
            plan_s = oracle.plan_duration_s(plan)
            result = env.run_episode(plan, seed=seed)
            sim_total += result.steps * float(env.model.opt.timestep)
            successes += int(result.success)
            center = result.cube_center
            xy_mm = 1000.0 * float((center[0] ** 2 + center[1] ** 2) ** 0.5)
            print(
                f"{ep:>3d} {seed:>5d} {result.success!s:>5s} {result.reason:>24s} "
                f"{result.phase:>20s} {result.steps:>6d} {result.joint_hold_ticks:>5d} "
                f"{result.holder_pads_final:>2d}/{result.receiver_pads_final:>2d} "
                f"{result.pads_on_cube:>4d} {1000.0 * center[2]:>7.1f} {xy_mm:>7.1f} "
                f"{result.max_cubelet_speed:>6.3f} {result.weld_drift_mm:>7.2f}"
            )
            if result.violations:
                print(f"     violations: {', '.join(result.violations)}")
    elapsed = time.perf_counter() - started
    rate = successes / args.episodes if args.episodes else 0.0
    print("-" * len(header))
    print(
        f"episodes={args.episodes} success={successes}/{args.episodes} rate={rate:.2f} "
        f"plan={plan_s:.1f}s sim={sim_total:.1f}s wall={elapsed:.1f}s "
        f"(the E0 gate >= 0.99 on 256 seeds runs on the pod via run_e0_gate.py)"
    )
    if successes == args.episodes and args.episodes > 0:
        print("E0 SMOKE PASS")
        return 0
    print("E0 SMOKE FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())
