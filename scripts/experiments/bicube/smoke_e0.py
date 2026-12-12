"""E0 smoke probe: run N full episodes of the static hold + handoff on CPU, 1 env.

Each episode resets with a fresh seed, builds the oracle plan from the actual
(jittered) cube pose and executes it. Prints the per-episode outcome and the
success rate. The G2 gate (>= 0.99 on 256 episodes) runs on the GPU pod; this
local probe is a sanity check (N small, <= ~2 min sim time total).

Run from the repo root in a one-off CPU env (macOS, no project mujoco):

    uv run --no-project --python 3.12 --with "mujoco==4.0.1" \
        env PYTHONPATH=. python scripts/experiments/bicube/smoke_e0.py --episodes 3
"""

from __future__ import annotations

import argparse
import math
import sys
import time

from callosum.experiments.bicube import oracle
from callosum.experiments.bicube.env2 import TwoArmCubeEnv
from callosum.experiments.bicube.scene_config import Scene2Config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed0", type=int, default=1)
    parser.add_argument("--arm-dist", type=float, default=None, help="override arm base |y|")
    parser.add_argument(
        "--grasp-z-offset-mm",
        type=float,
        default=None,
        help="override the grasp band offset on the cube faces (negative = lower)",
    )
    parser.add_argument(
        "--close-clearance-mm",
        type=float,
        default=None,
        help="override the finger-clearance gap of the closing law (deeper = stronger squeeze)",
    )
    parser.add_argument(
        "--tilt-deg",
        type=float,
        default=None,
        help="override the grasp tilt (90 = fingers straight down)",
    )
    parser.add_argument(
        "--lift-mm",
        type=float,
        default=None,
        help="override the lift height of phase B",
    )
    args = parser.parse_args()

    kwargs = {}
    if args.arm_dist is not None:
        kwargs["arm_dist"] = args.arm_dist
    if args.grasp_z_offset_mm is not None:
        kwargs["grasp_z_offset"] = args.grasp_z_offset_mm / 1000.0
    if args.close_clearance_mm is not None:
        kwargs["close_q_clearance"] = args.close_clearance_mm / 1000.0
    if args.tilt_deg is not None:
        kwargs["grasp_tilt_rad"] = math.radians(args.tilt_deg)
    if args.lift_mm is not None:
        kwargs["lift_height"] = args.lift_mm / 1000.0
    cfg = Scene2Config(**kwargs)
    env = TwoArmCubeEnv(cfg=cfg)
    plan_dur = None

    header = (
        f"{'ep':>3} {'seed':>5} {'ok':>3} {'reason':>22} {'phase':>22} "
        f"{'steps':>7} {'xy_off_mm':>9} {'z_mm':>7} {'pads':>4} {'vmax':>6} {'drift_mm':>8}"
    )
    print(header)
    print("-" * len(header))
    successes = 0
    started = time.perf_counter()
    sim_total = 0.0
    for ep in range(args.episodes):
        seed = args.seed0 + ep
        pose = env.reset(seed=seed)
        plan = oracle.build_e0_plan(pose, cfg)
        plan_dur = oracle.plan_duration_s(plan)
        res = env.run_episode(plan, seed=seed)
        sim_total += res.steps * cfg.control_dt
        xy_off = 1000.0 * float(np_linalg(res.cube_center[:2]))
        successes += int(res.success)
        print(
            f"{ep:>3d} {seed:>5d} {res.success!s:>3} {res.reason:>22} {res.phase:>22} "
            f"{res.steps:>7d} {xy_off:>9.1f} {1000 * float(res.cube_center[2]):>7.1f} "
            f"{res.pads_on_cube:>4d} {res.max_cubelet_speed:>6.3f} {res.weld_drift_mm:>8.3f}"
        )
        if res.violations:
            print(f"     violations: {', '.join(res.violations)}")
    elapsed = time.perf_counter() - started
    print("-" * len(header))
    print(
        f"episodes={args.episodes} success={successes}/{args.episodes} "
        f"plan={plan_dur:.1f}s sim_total={sim_total:.1f}s wall={elapsed:.1f}s"
    )
    gate = successes / args.episodes if args.episodes else 0.0
    print(
        f"E0 local {'PASS' if gate >= 1.0 else 'FAIL'} (rate {gate:.2f}; G2 >= 0.99 runs on the pod)"
    )
    return 0 if gate >= 1.0 else 1


def np_linalg(v) -> float:
    """Small helper to avoid importing numpy at module scope of the script."""
    import numpy as np

    return float(np.linalg.norm(np.asarray(v)))


if __name__ == "__main__":
    sys.exit(main())
