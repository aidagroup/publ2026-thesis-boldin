"""E1 smoke probe: run N full side-layer-turn episodes on CPU, one env (pod/local).

E1 is the unified-table-scene primitive: the cube lies on the tabletop, the
holder (left) takes it off the table and lifts it to the working height, the
rotator (right) grips the presented layer, rolls its wrist 90 deg (the layer
runs onto its hinge stop), opens and holds still; the episode ends with the
holder still holding the turned cube. Each episode resets with a fresh seed,
builds the oracle plan from the actual (jittered) cube pose and executes it on
a stand-less rebuild of the E0 scene at `arm_dist=0.30` (`E1Config`).

Prints the per-episode outcome and the E1 telemetry the success gate uses (layer
hinge angle, cubelet deviation, cube rotation, final pad contacts, cube height).
Exit code 0 only when every episode succeeded; the 256-episode gate is
`run_e1_gate.py`.

Run from the repo root (pod: the project venv has mujoco):

    PYTHONPATH=. python scripts/experiments/bicube/smoke_e1.py --episodes 4
"""

from __future__ import annotations

import argparse
import sys
import time

from callosum.experiments.bicube.e1_config import (
    add_e1_overrides,
    cfg_from_e1_args,
    episode_env,
)


def parse_args() -> argparse.Namespace:
    """CLI: episode count/seed plus the shared E1 scene overrides."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--seed0", type=int, default=1)
    add_e1_overrides(parser)
    return parser.parse_args()


def main() -> int:
    """Run the episodes; returns 0 only when all of them succeed."""
    from callosum.experiments.bicube import oracle_e1

    args = parse_args()
    cfg = cfg_from_e1_args(args)
    header = (
        f"{'ep':>3} {'seed':>5} {'ok':>5} {'reason':>26} {'phase':>20} {'steps':>6} "
        f"{'hold':>4} {'layer':>7} {'dev':>6} {'cubrot':>6} {'gripR':>5} {'L/R':>5} "
        f"{'z_mm':>7} {'xy_mm':>7} {'vmax':>6}"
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
            plan = oracle_e1.build_e1_plan(pose, cfg)
            plan_s = oracle_e1.plan_duration_s(plan)
            result = env.run_episode(plan, seed=seed)
            sim_total += result.steps * float(env.model.opt.timestep)
            successes += int(result.success)
            center = result.cube_center
            xy_mm = 1000.0 * float((center[0] ** 2 + center[1] ** 2) ** 0.5)
            print(
                f"{ep:>3d} {seed:>5d} {result.success!s:>5s} {result.reason:>26s} "
                f"{result.phase:>20s} {result.steps:>6d} {result.joint_hold_ticks:>4d} "
                f"{result.layer_angle_deg:>6.2f}d {result.cubelet_dev_mm:>5.2f}m "
                f"{result.cube_rotation_deg:>5.2f}d {result.rotator_grip_pads:>5d} "
                f"{result.holder_pads_final:>2d}/{result.rotator_pads_final:>2d} "
                f"{1000.0 * center[2]:>7.1f} {xy_mm:>7.1f} {result.max_cubelet_speed:>6.3f}"
            )
            if result.violations:
                print(f"     violations: {', '.join(result.violations)}")
    elapsed = time.perf_counter() - started
    rate = successes / args.episodes if args.episodes else 0.0
    print("-" * len(header))
    print(
        f"episodes={args.episodes} success={successes}/{args.episodes} rate={rate:.2f} "
        f"plan={plan_s:.1f}s sim={sim_total:.1f}s wall={elapsed:.1f}s "
        f"(the E1 gate >= 0.95 on 256 seeds runs on the pod via run_e1_gate.py)"
    )
    if successes == args.episodes and args.episodes > 0:
        print("E1 SMOKE PASS")
        return 0
    print("E1 SMOKE FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())
