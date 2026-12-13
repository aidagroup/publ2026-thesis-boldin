"""G1 probe: N consecutive scripted 90-degree layer turns of the 2x2 bicube.

CPU, single env, no gravity (the cube hangs on its welds). Each turn settles the
sim, turns the layer with the position servo, holds, measures the welded-cubelet
drift and the angle error, and (separate layout) re-welds the layer at its new
pose. PASS requires every turn within the config gates (drift < 2 mm, angle
90 deg +/- 2 deg by default).

Run from the repo root in a one-off CPU env (macOS, no project mujoco):

    uv run --no-project --python 3.12 --with "mujoco==4.0.1" \
        env PYTHONPATH=. python scripts/experiments/bicube/smoke_cube2.py \
        --layout separate --turns 100
"""

from __future__ import annotations

import argparse
import math
import sys
import time

from callosum.experiments.bicube import logic
from callosum.experiments.bicube.config import BiCubeConfig
from callosum.experiments.bicube.env import BiCubeEnv

HALF_PI = 0.5 * math.pi


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--layout", choices=("separate", "halves"), default="separate")
    parser.add_argument("--turns", type=int, default=100)
    parser.add_argument("--kp", type=float, default=None, help="override the servo kp")
    parser.add_argument("--kv", type=float, default=None, help="override the servo kv")
    parser.add_argument("--xml", type=str, default=None, help="explicit MJCF path")
    args = parser.parse_args()

    cfg = BiCubeConfig()
    env = BiCubeEnv(cfg=cfg, layout=args.layout, xml_path=args.xml)
    if args.kp is not None:
        env.set_servo_kp(args.kp)
    if args.kv is not None:
        env.set_servo_kv(args.kv)

    # separate: every turn is +90 deg (the hinge rewinds unloaded after each turn);
    # halves: the moving half is rigid, so turns alternate +90/0 which is the same
    # 90-degree sweep every turn (R, R', R, ...).
    targets = [HALF_PI] * args.turns
    if args.layout == "halves":
        targets = [HALF_PI if i % 2 == 0 else 0.0 for i in range(args.turns)]

    print(
        f"layout={args.layout} turns={args.turns} pitch={cfg.pitch} "
        f"kp={env.model.actuator_gainprm[env.actuator_id, 0]:.3g} "
        f"kv={-env.model.actuator_biasprm[env.actuator_id, 2]:.3g}"
    )
    header = (
        f"{'turn':>4} {'dir':>3} {'drift_mm':>9} {'angle_err_deg':>13} "
        f"{'orient_err_deg':>14} {'servo_steps':>11} {'reached':>7} {'ok':>3}"
    )
    print(header)
    print("-" * len(header))

    results = []
    cumulative = 0.0  # layer orientation (rad about z) BEFORE the current turn
    started = time.perf_counter()
    for i, target in enumerate(targets):
        direction = 1 if target >= HALF_PI else -1
        res = env.run_turn(i, direction, target, cumulative)
        cumulative = logic.normalize_angle(cumulative + direction * HALF_PI)
        results.append(res)
        print(
            f"{res.index:>4d} {res.direction:>3d} {res.drift_mm:>9.3f} "
            f"{res.angle_err_deg:>13.4f} {res.orient_err_deg:>14.4f} "
            f"{res.servo_steps:>11d} "
            f"{res.servo_reached!s:>7} {res.ok(cfg)!s:>3}"
        )
        if res.failed(cfg):
            print(f"hard failure at turn {i}: aborting further turns")
            break
        if not res.servo_reached:
            # The turn was left uncommitted (layer still welded to the layer
            # frame mid-turn): continuing would measure a snapped state.
            print(f"servo did not reach the target at turn {i}: aborting further turns")
            break
    elapsed = time.perf_counter() - started

    if not results:
        print("no turns executed")
        return 1
    max_drift = max(r.drift_mm for r in results)
    max_err = max(r.angle_err_deg for r in results)
    max_orient = max(r.orient_err_deg for r in results)
    all_ok = all(r.ok(cfg) for r in results)
    print("-" * len(header))
    print(
        f"turns={len(results)} max_drift_mm={max_drift:.3f} (gate < {cfg.drift_tol_mm}) "
        f"max_angle_err_deg={max_err:.4f} (gate <= {cfg.angle_tol_deg}) "
        f"max_orient_err_deg={max_orient:.4f} (gate <= {cfg.orient_tol_deg}) "
        f"nonfinite={any(not r.finite for r in results)} wall={elapsed:.1f}s"
    )
    print(f"G1 {'PASS' if all_ok else 'FAIL'} ({args.layout})")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
