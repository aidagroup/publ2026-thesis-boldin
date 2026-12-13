"""Full 2x2 solve smoke: execute the solver's whole solution on random scrambles.

Runs one full-solve episode per seed on the unified table scene with the
three-axis cube asset: a random 12-16 move full-group scramble is read back from
the actual cubie poses, solved optimally with `cube_solver_full`, and the whole
solution is executed physically (the holder lifts the cube once, the turner turns
every move's layer with the verified E1 wrist roll; presentation changes are the
kinematic placeholder of `env_assembly_full`). Each episode checks the per-move
state against `cube_logic.apply`, the hinge stops, the cube's physics telemetry
and the final solved state.

The per-episode line reports the scramble/solution, the presentation groups, the
per-move hinge angles and errors, the pad counts, the re-presentation placeholder
drifts and the cube's height/xy. `--presentations` instead runs the twelve
single-move episodes (scramble = the inverse move), which exercises every move,
every presentation and both roll signs systematically; `--json` prints one
machine-readable summary line.

Exit code 0 only when every episode succeeds. Nothing is written to the repo:
the full-axis scene is a disposable `assets/scene2_*.xml` deleted on exit.

Usage (pod, repo root):

    PYTHONPATH=. python scripts/experiments/bicube/smoke_assembly_full.py --episodes 3
    PYTHONPATH=. python scripts/experiments/bicube/smoke_assembly_full.py --presentations
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from callosum.experiments.bicube import cube_logic
from callosum.experiments.bicube.assembly_full_config import AssemblyFullConfig, episode_env

PRESENTATION_ONLY_MOVES: tuple[cube_logic.Move, ...] = tuple(cube_logic.Move)


def _moves_text(moves: tuple[str, ...]) -> str:
    """Compact space-separated move list (``-`` for an empty one)."""
    return " ".join(moves) if moves else "-"


def _row_from_result(seed: int, result, wall_s: float) -> dict:
    """JSON-serialisable episode row."""
    center = np.asarray(result.cube_center, dtype=float)
    return {
        "seed": seed,
        "success": bool(result.success),
        "reason": result.reason,
        "phase": result.phase,
        "steps": int(result.steps),
        "wall_s": float(wall_s),
        "scramble_moves": list(result.scramble_moves),
        "solver_moves": list(result.solver_moves),
        "planned_moves": list(result.planned_moves),
        "executed_moves": list(result.executed_moves),
        "optimal_length": int(result.optimal_length),
        "quarter_turns": int(result.quarter_turns),
        "planned_presentation_changes": int(result.planned_presentation_changes),
        "presentation_changes": int(result.presentation_changes),
        "presentations": list(result.presentations),
        "executed_presentations": list(result.executed_presentations),
        "move_axes": list(result.move_axes),
        "move_hinge_angles_deg": [float(v) for v in result.move_hinge_angles_deg],
        "move_angles_deg": [float(v) for v in result.move_angles_deg],
        "move_errors_deg": [float(v) for v in result.move_errors_deg],
        "move_turner_pads": [int(v) for v in result.move_turner_pads],
        "move_holder_pads": [int(v) for v in result.move_holder_pads],
        "state_match": [bool(v) for v in result.state_match],
        "solved": bool(result.solved),
        "expected_solved": bool(result.expected_solved),
        "final_state": result.final_state,
        "state_error": result.state_error,
        "weld_dev_mm": float(result.weld_dev_mm),
        "cubelet_dev_mm": float(result.cubelet_dev_mm),
        "max_cubelet_dev_mm": float(result.max_cubelet_dev_mm),
        "cube_rotation_deg": float(result.cube_rotation_deg),
        "max_cube_rotation_deg": float(result.max_cube_rotation_deg),
        "representation_retreat_drifts_mm": [
            float(v) for v in result.representation_retreat_drifts_mm
        ],
        "representation_retreat_rots_deg": [
            float(v) for v in result.representation_retreat_rots_deg
        ],
        "representation_drifts_mm": [float(v) for v in result.representation_drifts_mm],
        "representation_rots_deg": [float(v) for v in result.representation_rots_deg],
        "min_cube_z_mm": float(1000.0 * result.min_cube_z),
        "max_cube_xy_mm": float(1000.0 * result.max_cube_xy),
        "cube_center": [float(v) for v in center],
        "joint_hold_ticks": int(result.joint_hold_ticks),
        "turner_grip_pads": int(result.turner_grip_pads),
        "holder_pads_final": int(result.holder_pads_final),
        "turner_pads_final": int(result.rotator_pads_final),
        "forbidden_contact": result.forbidden_contact,
        "violations": list(result.violations),
    }


def _print_row(position: int, seed: int, row: dict, header: bool = False) -> None:
    """One compact per-episode stdout line (plus violations, if any)."""
    if header:
        print(
            f"{'ep':>3} {'seed':>5} {'ok':>5} {'reason':>22} {'phase':>20} {'steps':>6} "
            f"{'optimal':>7} {'turns':>5} {'groups':>6} {'repr':>4} {'scramble':>16} "
            f"{'solution':>18} {'hinges(deg)':>22} {'gripR':>5} {'L/R':>5} {'drift':>6} "
            f"{'z_mm':>7} {'xy_mm':>6}"
        )
        print("-" * 210)
    hinges = " ".join(f"{float(v):+.1f}" for v in row["move_hinge_angles_deg"]) or "-"
    drifts = row["representation_retreat_drifts_mm"]
    drift_text = f"{max(drifts):.2f}" if drifts else "-"
    center = row["cube_center"]
    print(
        f"{position:>3d} {seed:>5d} {row['success']!s:>5s} {row['reason']:>22s} "
        f"{row['phase']:>20s} {row['steps']:>6d} {row['optimal_length']:>7d} "
        f"{row['quarter_turns']:>5d} {len(row['presentations']):>6d} "
        f"{row['presentation_changes']:>4d} {_moves_text(tuple(row['scramble_moves'])):>16s} "
        f"{_moves_text(tuple(row['solver_moves'])):>18s} {hinges:>22s} "
        f"{row['turner_grip_pads']:>5d} "
        f"{row['holder_pads_final']:>2d}/{row['turner_pads_final']:<2d} {drift_text:>6s} "
        f"{1000.0 * center[2]:>7.1f} {row['max_cube_xy_mm']:>6.1f}"
    )
    if row["violations"]:
        print(f"     violations: {', '.join(row['violations'])}")
    if row["state_error"]:
        print(f"     state_error: {row['state_error']}")


def parse_args() -> argparse.Namespace:
    """CLI: episode count/seed range, the presentation-coverage mode, JSON output."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed0", type=int, default=1)
    parser.add_argument(
        "--presentations",
        action="store_true",
        help="run the 12 single-move episodes (one per move/presentation) instead",
    )
    parser.add_argument("--json", action="store_true", help="also print one JSON summary line")
    return parser.parse_args()


def main() -> int:
    """Run the smoke episodes; returns 0 only when all of them succeed."""
    args = parse_args()
    cfg = AssemblyFullConfig()
    if args.presentations:
        cases: list[tuple[int, tuple[cube_logic.Move, ...]]] = [
            (index + 1, (cube_logic.inverse_move(move),))
            for index, move in enumerate(PRESENTATION_ONLY_MOVES)
        ]
    else:
        cases = [(args.seed0 + ep, None) for ep in range(args.episodes)]
    print(
        f"full-solve smoke: {len(cases)} episodes, scramble "
        f"{cfg.scramble_min_moves}-{cfg.scramble_max_moves} moves, gate = every episode"
    )
    print(
        f"scene: full 3-axis unified rebuild, layer_axes={tuple(cfg.layer_axes)}, "
        f"work_height={1000.0 * cfg.work_height:.1f} mm"
    )
    rows: list[dict] = []
    successes = 0
    started = time.perf_counter()
    with episode_env(cfg, "smokefull") as env:
        for position, (seed, scramble) in enumerate(cases, start=1):
            t0 = time.perf_counter()
            try:
                result = env.run_full_solve(seed=seed, scramble=scramble)
            except (ValueError, RuntimeError) as error:
                print(f"{position:>3d} {seed:>5d}  FAIL plan_error: {error}")
                rows.append({"seed": seed, "success": False, "violations": [str(error)]})
                continue
            row = _row_from_result(seed, result, time.perf_counter() - t0)
            rows.append(row)
            successes += int(result.success)
            _print_row(position, seed, row, header=position == 1)
    elapsed = time.perf_counter() - started
    rate = successes / len(cases) if cases else 0.0
    summary = {
        "episodes": len(cases),
        "successes": successes,
        "rate": rate,
        "wall_s": elapsed,
        "scramble_min_moves": cfg.scramble_min_moves,
        "scramble_max_moves": cfg.scramble_max_moves,
        "presentations_mode": bool(args.presentations),
        "rows": rows,
    }
    print("-" * 210)
    print(
        f"episodes={len(cases)} success={successes}/{len(cases)} rate={rate:.2f} "
        f"wall={elapsed:.1f}s"
    )
    if args.json:
        print("SMOKE_JSON " + json.dumps(summary, sort_keys=True))
    if successes == len(cases) and cases:
        print("FULL-SOLVE SMOKE PASS")
        return 0
    print("FULL-SOLVE SMOKE FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())
