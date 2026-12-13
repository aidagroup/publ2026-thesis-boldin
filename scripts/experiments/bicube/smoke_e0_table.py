"""E0-table smoke probe: run N full handover episodes on CPU, one env (pod/local).

E0-table is the E0 transfer primitive on the unified table scene: the cube lies
on the tabletop, the holder (left) picks it up and lifts it to the working
height, the receiver (right) takes it in the air, both hands hold it, the holder
releases and retreats, and the episode ends with the receiver holding the cube
at the working height (no lowering phase, unlike the committed E0 v3 episode).
Each episode resets with a fresh seed, builds the oracle plan from the actual
(jittered) cube pose and executes it on a stand-less rebuild of the E0 scene at
`arm_dist=0.30` (`E0TableConfig`).

Prints the per-episode outcome and the telemetry the success gate uses (the
two-hand hold ticks, the cube height and rotation drift, the final pad contacts
of both hands). Exit code 0 only when every episode succeeded; the
256-episode gate is `run_e0_table_gate.py`.

Run from the repo root (pod: the project venv has mujoco):

    PYTHONPATH=. python scripts/experiments/bicube/smoke_e0_table.py --episodes 4
"""

from __future__ import annotations

import argparse
import sys
import time

from callosum.experiments.bicube.e0_table_config import (
    add_e0_table_overrides,
    cfg_from_e0_table_args,
    episode_env,
)


def parse_args() -> argparse.Namespace:
    """CLI: episode count/seed plus the shared E0-table scene overrides."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--seed0", type=int, default=1)
    add_e0_table_overrides(parser)
    return parser.parse_args()


def main() -> int:
    """Run the episodes; returns 0 only when all of them succeed."""
    from callosum.experiments.bicube import oracle_e0_table

    args = parse_args()
    cfg = cfg_from_e0_table_args(args)
    header = (
        f"{'ep':>3} {'seed':>5} {'ok':>5} {'reason':>26} {'phase':>20} {'steps':>6} "
        f"{'hold':>4} {'gripR':>5} {'L/R':>5} {'z_mm':>7} {'xy_mm':>7} {'rot':>5} "
        f"{'vmax':>6} {'drift':>6}"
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
            plan = oracle_e0_table.build_e0_table_plan(pose, cfg)
            plan_s = oracle_e0_table.plan_duration_s(plan)
            result = env.run_episode(plan, seed=seed)
            sim_total += result.steps * float(env.model.opt.timestep)
            successes += int(result.success)
            center = result.cube_center
            xy_mm = 1000.0 * float((center[0] ** 2 + center[1] ** 2) ** 0.5)
            print(
                f"{ep:>3d} {seed:>5d} {result.success!s:>5s} {result.reason:>26s} "
                f"{result.phase:>20s} {result.steps:>6d} {result.joint_hold_ticks:>4d} "
                f"{result.receiver_grip_pads:>5d} "
                f"{result.holder_pads_final:>2d}/{result.receiver_pads_final:>2d} "
                f"{1000.0 * center[2]:>7.1f} {xy_mm:>7.1f} "
                f"{result.max_cube_rotation_deg:>5.2f} {result.max_cubelet_speed:>6.3f} "
                f"{result.weld_drift_mm:>6.2f}"
            )
            if result.violations:
                print(f"     violations: {', '.join(result.violations)}")
    elapsed = time.perf_counter() - started
    rate = successes / args.episodes if args.episodes else 0.0
    print("-" * len(header))
    print(
        f"episodes={args.episodes} success={successes}/{args.episodes} rate={rate:.2f} "
        f"plan={plan_s:.1f}s sim={sim_total:.1f}s wall={elapsed:.1f}s "
        f"(the E0-table gate >= 0.99 on 256 seeds runs on the pod via run_e0_table_gate.py)"
    )
    if successes == args.episodes and args.episodes > 0:
        print("E0 TABLE SMOKE PASS")
        return 0
    print("E0 TABLE SMOKE FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())
