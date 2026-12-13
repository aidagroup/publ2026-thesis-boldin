"""Assembly smoke probe: run N full scramble -> solve -> execute episodes (pod).

The assembly scenario is the fixed-role CoP cycle on the unified table scene: the
cube lies on the tabletop, the holder (left) picks it up and lifts it to the E1
working height, the turner (right) then executes every move of the solver's plan
on that single hold (each move: grip the presented layer, unlock it onto the
hinge, roll the wrist by +-90 deg, commit it back to the cube root, release and
return home), and the episode ends when the combinatorial state read from the
actual cubie poses is solved while the holder still holds the cube.

One episode per seed: `AssemblyCubeEnv.run_assembly` resets the scene, applies a
random scramble of the presented layer kinematically, reads the state back, solves
it with `cube_solver.solve_moves` and executes the plan. Prints the per-episode
outcome, the scramble/solve move lists, the per-move hinge angles and the cube
integrity telemetry the success gate uses. Exit code 0 only when every episode
succeeded; the 128-episode check (>= 0.99) is `run_assembly_gate.py`.

Run from the repo root (pod: the project venv has mujoco):

    PYTHONPATH=. python scripts/experiments/bicube/smoke_assembly.py --episodes 4
    PYTHONPATH=. python scripts/experiments/bicube/smoke_assembly.py \\
        --episodes 4 --presented-layer D
"""

from __future__ import annotations

import argparse
import sys
import time

from callosum.experiments.bicube.assembly_config import (
    add_assembly_overrides,
    cfg_from_assembly_args,
    episode_env,
)
from callosum.experiments.bicube.e1_config import add_e1_overrides


def parse_args() -> argparse.Namespace:
    """CLI: episode count/seed plus the shared E1 and assembly overrides."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--seed0", type=int, default=1)
    add_e1_overrides(parser)
    add_assembly_overrides(parser)
    return parser.parse_args()


def _format_moves(moves: tuple[str, ...]) -> str:
    """Compact move list (``-`` for an already-solved cube)."""
    return " ".join(moves) if moves else "-"


def main() -> int:
    """Run the episodes; returns 0 only when all of them succeed."""
    args = parse_args()
    cfg = cfg_from_assembly_args(args)
    print(
        f"assembly smoke: presented layer {cfg.presented_layer}, "
        f"holder {cfg.holder_side}, turner {cfg.turner_side}, "
        f"scramble <= {cfg.scramble_length} quarter turns"
    )
    header = (
        f"{'ep':>3} {'seed':>5} {'ok':>5} {'reason':>24} {'phase':>22} {'steps':>6} "
        f"{'scramble':>8} {'solve':>6} {'solved':>6} {'angles(deg)':>14} {'err':>5} "
        f"{'weld':>5} {'cubrot':>6} {'L/R':>5} {'z_mm':>7} {'xy_mm':>7} {'state':>7}"
    )
    print(header)
    print("-" * len(header))
    successes = 0
    started = time.perf_counter()
    sim_total = 0.0
    with episode_env(cfg, "smoke") as env:
        for ep in range(args.episodes):
            seed = args.seed0 + ep
            try:
                result = env.run_assembly(seed=seed)
            except (ValueError, RuntimeError) as error:
                print(f"{ep:>3d} {seed:>5d} {False!s:>5s} {type(error).__name__:>24} {error}")
                continue
            sim_total += result.steps * float(env.model.opt.timestep)
            successes += int(result.success)
            center = result.cube_center
            xy_mm = 1000.0 * float((center[0] ** 2 + center[1] ** 2) ** 0.5)
            angles = " ".join(f"{value:+.1f}" for value in result.move_angles_deg) or "-"
            max_error = max(result.move_errors_deg, default=0.0)
            state = "SOLVED" if result.solved else ("planned" if result.expected_solved else "?")
            print(
                f"{ep:>3d} {seed:>5d} {result.success!s:>5s} {result.reason:>24s} "
                f"{result.phase:>22s} {result.steps:>6d} "
                f"{_format_moves(result.scramble_moves):>8s} "
                f"{_format_moves(result.planned_moves):>6s} "
                f"{result.solved!s:>6s} {angles:>14s} {max_error:>5.2f} "
                f"{result.weld_dev_mm:>5.2f} {result.cube_rotation_deg:>5.2f}d "
                f"{result.holder_pads_final:>2d}/{result.rotator_pads_final:<2d} "
                f"{1000.0 * center[2]:>7.1f} {xy_mm:>7.1f} {state:>7s}"
            )
            if result.violations:
                print(f"     violations: {', '.join(result.violations)}")
            if result.state_error:
                print(f"     state_error: {result.state_error}")
    elapsed = time.perf_counter() - started
    rate = successes / args.episodes if args.episodes else 0.0
    print("-" * len(header))
    print(
        f"episodes={args.episodes} success={successes}/{args.episodes} rate={rate:.2f} "
        f"sim={sim_total:.1f}s wall={elapsed:.1f}s "
        f"(the assembly gate >= {0.99:.2f} on 128 seeds runs on the pod via "
        f"run_assembly_gate.py)"
    )
    if successes == args.episodes and args.episodes > 0:
        print("ASSEMBLY SMOKE PASS")
        return 0
    print("ASSEMBLY SMOKE FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())
