"""Full 2x2 solve gate: N random full-group scrambles, optimum-length check, >= 0.99.

Executes one full-solve episode per seed on the three-axis unified table scene:
a random 12-16 move full-group scramble is read back from the actual cubie poses,
solved optimally with `cube_solver_full.solve_moves`, and the whole solution is
executed physically (a single holder lift, one real wrist-roll turn per move, the
kinematic re-presentation placeholder between presentation groups). The gate
requires **every** episode to pass:

- the probe succeeded end to end and the combinatorial state read from the
  simulated cubie poses is solved;
- the executed quarter-turn count equals the solver's optimal length and the
  executed move list is the planned one;
- every committed move matched `cube_logic.apply` (``state_match``);
- every move's hinge angle is within ``move_turn_tol_deg`` of its target;
- the physics telemetry is within tolerance: cubelet weld deviation, the cube's
  minimum height while held, the final holder/turner pad counts, no forbidden
  contact, no non-finite state/torque saturation, the cube's final xy/height and
  the whole-cube rotation, and the open-pad retreat drift before every kinematic
  re-presentation;
- the success rate is at least ``--gate`` (default 0.99).

The per-episode line, the total rate and the machine-readable summary (written
atomically after every episode) are printed. The last stdout line is the check
trigger consumed by `pod_job.sh`; nothing may be printed after it:

    ASSEMBLY FULL GATE PASS <n>/<total> rate=<rate>          (exit code 0)
    ASSEMBLY FULL GATE FAILED <n>/<total> rate=<rate> ...    (exit code 1)

Usage (pod, repo root; the JSON output is git-ignored under runs/):

    PYTHONPATH=. python scripts/experiments/bicube/run_assembly_full_gate.py
    PYTHONPATH=. python scripts/experiments/bicube/run_assembly_full_gate.py --episodes 16
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pathlib
import platform
import subprocess
import sys
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]

DEFAULT_EPISODES = 16
DEFAULT_SEED0 = 1
DEFAULT_GATE = 0.99
DEFAULT_OUT = REPO_ROOT / "runs" / "assembly_full_gate" / "assembly_full_gate.json"

_RUN_STARTED = time.perf_counter()


# -- run plumbing --------------------------------------------------------------


def _git_sha() -> str:
    """Current HEAD SHA (``unknown`` outside a git checkout)."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _versions() -> dict[str, str]:
    """Python and simulator versions recorded in the gate JSON."""
    versions = {"python": platform.python_version(), "platform": platform.platform()}
    try:
        import numpy

        versions["numpy"] = numpy.__version__
    except ImportError:  # pragma: no cover - numpy is a hard dependency in practice
        pass
    try:
        import mujoco

        versions["mujoco"] = mujoco.__version__
    except ImportError:  # pragma: no cover - CI without the simulator extra
        versions["mujoco"] = "unavailable"
    return versions


def _write_json(path: pathlib.Path, payload: dict) -> None:
    """Write the gate JSON atomically (temporary file in the same directory)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp, path)


def _row_from_result(seed: int, result, sim_s: float) -> dict:
    """JSON-serialisable episode row from a `FullSolveEpisodeResult`."""
    return {
        "seed": seed,
        "success": bool(result.success),
        "reason": result.reason,
        "phase": result.phase,
        "steps": int(result.steps),
        "sim_s": float(sim_s),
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
        "cube_center": [float(v) for v in result.cube_center],
        "joint_hold_ticks": int(result.joint_hold_ticks),
        "turner_grip_pads": int(result.turner_grip_pads),
        "holder_pads_final": int(result.holder_pads_final),
        "turner_pads_final": int(result.rotator_pads_final),
        "forbidden_contact": result.forbidden_contact,
        "violations": list(result.violations),
    }


def _failed_row(seed: int, reason: str) -> dict:
    """A failed episode row for a planning/execution error raised before a result."""
    return {
        "seed": seed,
        "success": False,
        "reason": reason,
        "phase": "",
        "steps": 0,
        "sim_s": 0.0,
        "scramble_moves": [],
        "solver_moves": [],
        "planned_moves": [],
        "executed_moves": [],
        "optimal_length": 0,
        "quarter_turns": 0,
        "planned_presentation_changes": 0,
        "presentation_changes": 0,
        "presentations": [],
        "executed_presentations": [],
        "move_axes": [],
        "move_hinge_angles_deg": [],
        "move_angles_deg": [],
        "move_errors_deg": [],
        "move_turner_pads": [],
        "move_holder_pads": [],
        "state_match": [],
        "solved": False,
        "expected_solved": False,
        "final_state": None,
        "state_error": None,
        "weld_dev_mm": 0.0,
        "cubelet_dev_mm": 0.0,
        "max_cubelet_dev_mm": 0.0,
        "cube_rotation_deg": 0.0,
        "max_cube_rotation_deg": 0.0,
        "representation_retreat_drifts_mm": [],
        "representation_retreat_rots_deg": [],
        "representation_drifts_mm": [],
        "representation_rots_deg": [],
        "min_cube_z_mm": 0.0,
        "max_cube_xy_mm": 0.0,
        "cube_center": [0.0, 0.0, 0.0],
        "joint_hold_ticks": 0,
        "turner_grip_pads": 0,
        "holder_pads_final": 0,
        "turner_pads_final": 0,
        "forbidden_contact": None,
        "violations": [reason],
    }


def episode_checks(row: dict, cfg) -> list[str]:
    """The gate's per-episode acceptance checks (beyond the env's own success flag)."""
    problems: list[str] = []
    if not row["success"]:
        problems.append("episode_failed")
    if not row["solved"]:
        problems.append("not_solved")
    if not row["expected_solved"]:
        problems.append("plan_not_solved")
    if row["quarter_turns"] != row["optimal_length"]:
        problems.append(f"quarter_turns={row['quarter_turns']}!=optimal={row['optimal_length']}")
    if list(row["executed_moves"]) != list(row["planned_moves"]):
        problems.append("executed_moves_differ_from_plan")
    if row["presentation_changes"] != row["planned_presentation_changes"]:
        problems.append(
            f"presentation_changes={row['presentation_changes']}"
            f"!={row['planned_presentation_changes']}"
        )
    if not row["state_match"] or not all(row["state_match"]):
        problems.append("state_match_failed")
    if row["move_errors_deg"] and max(row["move_errors_deg"]) > cfg.move_turn_tol_deg:
        problems.append(f"move_angle_err={max(row['move_errors_deg']):.2f}")
    if row["weld_dev_mm"] > cfg.cubelet_weld_dev_tol_mm:
        problems.append(f"weld_dev_mm={row['weld_dev_mm']:.2f}")
    if row["min_cube_z_mm"] < 1000.0 * (cfg.work_height - cfg.drop_z_margin):
        problems.append(f"cube_low={row['min_cube_z_mm']:.1f}")
    if row["holder_pads_final"] < 2:
        problems.append(f"holder_pads_final={row['holder_pads_final']}")
    if row["turner_pads_final"] > 0:
        problems.append(f"turner_pads_final={row['turner_pads_final']}")
    if row["forbidden_contact"]:
        problems.append(f"forbidden_contact={row['forbidden_contact']}")
    if row["representation_retreat_drifts_mm"] and (
        max(row["representation_retreat_drifts_mm"]) > cfg.presentation_drift_tol_mm
    ):
        problems.append(
            f"representation_drift_mm={max(row['representation_retreat_drifts_mm']):.2f}"
        )
    if row["representation_retreat_rots_deg"] and (
        max(row["representation_retreat_rots_deg"]) > cfg.presentation_rot_tol_deg
    ):
        problems.append(f"representation_rot_deg={max(row['representation_retreat_rots_deg']):.2f}")
    if row["move_turner_pads"] and min(row["move_turner_pads"]) < cfg.turner_grip_min_pads:
        problems.append(f"turner_grip_pads={min(row['move_turner_pads'])}")
    if row["move_holder_pads"] and min(row["move_holder_pads"]) < 2:
        problems.append(f"holder_pads={min(row['move_holder_pads'])}")
    return problems


def _payload(
    cfg,
    args: argparse.Namespace,
    rows: dict[int, dict],
    sim_s: float,
    started_at: str,
    finished: bool,
) -> dict:
    """The full gate JSON document."""
    seeds = sorted(rows)
    checked = [rows[seed] for seed in seeds]
    problems = {str(seed): episode_checks(rows[seed], cfg) for seed in seeds}
    passed = sum(1 for seed in seeds if not problems[str(seed)])
    return {
        "experiment": "assembly_full_gate",
        "gate": args.gate,
        "episodes": args.episodes,
        "seed0": args.seed0,
        "cfg_fingerprint": _config_fingerprint(cfg),
        "cfg": dataclasses.asdict(cfg),
        "git_sha": _git_sha(),
        "versions": _versions(),
        "started_at": started_at,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seeds": [seeds[0], seeds[-1]] if seeds else [],
        "rows": checked,
        "episode_problems": problems,
        "success": sum(1 for row in checked if row["success"]),
        "checked_pass": passed,
        "total": len(checked),
        "rate": (sum(1 for row in checked if row["success"]) / len(checked)) if checked else 0.0,
        "checked_rate": (passed / len(checked)) if checked else 0.0,
        "pass": bool(checked) and passed >= args.gate * len(checked),
        "wall_s": time.perf_counter() - _RUN_STARTED,
        "sim_s": sim_s,
        "finished": finished,
    }


def _config_fingerprint(cfg) -> str:
    """Short stable hash of the config dataclass (recorded in the JSON)."""
    import hashlib

    payload = json.dumps(dataclasses.asdict(cfg), sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _run_episode(env, seed: int) -> dict:
    """Run one full-solve episode; returns its JSON row (a failed row on errors)."""
    try:
        result = env.run_full_solve(seed=seed)
    except (ValueError, RuntimeError) as error:
        return _failed_row(seed, f"plan_error:{type(error).__name__}: {error}")
    sim_s = result.steps * float(env.model.opt.timestep)
    return _row_from_result(seed, result, sim_s)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI arguments: episode count/seed range, gate, output JSON and overrides."""
    from callosum.experiments.bicube.assembly_full_config import add_full_cli_overrides

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--episodes", type=int, default=DEFAULT_EPISODES)
    parser.add_argument("--seed0", type=int, default=DEFAULT_SEED0)
    parser.add_argument("--gate", type=float, default=DEFAULT_GATE)
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    add_full_cli_overrides(parser)
    return parser.parse_args(argv)


def _print_row(position: int, row: dict, header: bool = False) -> None:
    """One compact per-episode stdout line (plus violations/problems, if any)."""
    if header:
        print(
            f"{'ep':>3} {'seed':>5} {'ok':>5} {'reason':>22} {'phase':>20} {'steps':>6} "
            f"{'optimal':>7} {'turns':>5} {'repr':>4} {'scramble':>17} {'solution':>19} "
            f"{'hinges(deg)':>20} {'err':>5} {'weld':>5} {'cubrot':>6} {'L/R':>5} "
            f"{'drift':>6} {'minz':>7} {'xy':>6}"
        )
        print("-" * 200)
    hinges = " ".join(f"{float(v):+.1f}" for v in row["move_hinge_angles_deg"]) or "-"
    scramble = " ".join(row["scramble_moves"]) or "-"
    solution = " ".join(row["solver_moves"]) or "-"
    drifts = row["representation_retreat_drifts_mm"]
    text = f"{max(drifts):.2f}" if drifts else "-"
    max_err = max(row["move_errors_deg"], default=0.0)
    print(
        f"{position:>3d} {row['seed']:>5d} {row['success']!s:>5s} {row['reason']:>22s} "
        f"{row['phase']:>20s} {row['steps']:>6d} {row['optimal_length']:>7d} "
        f"{row['quarter_turns']:>5d} {row['presentation_changes']:>4d} {scramble:>17s} "
        f"{solution:>19s} {hinges:>20s} {max_err:>5.2f} {row['weld_dev_mm']:>5.2f} "
        f"{row['cube_rotation_deg']:>5.2f}d {row['holder_pads_final']:>2d}/"
        f"{row['turner_pads_final']:<2d} {text:>6s} {row['min_cube_z_mm']:>7.1f} "
        f"{row['max_cube_xy_mm']:>6.1f}"
    )
    if row["violations"]:
        print(f"     violations: {', '.join(row['violations'])}")
    if row["state_error"]:
        print(f"     state_error: {row['state_error']}")


def main(argv: list[str] | None = None) -> int:
    """Run the full-solve gate; returns the process exit code."""
    args = parse_args(argv)
    from callosum.experiments.bicube.assembly_full_config import (
        cfg_from_full_args,
        episode_env,
    )

    cfg = cfg_from_full_args(args)
    if tuple(cfg.layer_axes) != ("x", "y", "z"):
        raise SystemExit(f"the full-solve gate needs the 3-axis asset, got {cfg.layer_axes}")
    seeds = list(range(args.seed0, args.seed0 + args.episodes))
    started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    print(
        f"assembly full gate: {args.episodes} episodes (seeds {seeds[0]}-{seeds[-1]}), "
        f"gate >= {args.gate:.2f}, scramble "
        f"{cfg.scramble_min_moves}-{cfg.scramble_max_moves} moves\nout: {args.out}"
    )
    header = True
    rows: dict[int, dict] = {}
    sim_s = 0.0
    with episode_env(cfg, "gatefull") as env:
        for position, seed in enumerate(seeds, start=1):
            row = _run_episode(env, seed)
            rows[seed] = row
            sim_s += float(row["sim_s"])
            _print_row(position, row, header=header)
            header = False
            _write_json(args.out, _payload(cfg, args, rows, sim_s, started_at, finished=False))
        payload = _payload(cfg, args, rows, sim_s, started_at, finished=True)
        _write_json(args.out, payload)
    print("-" * 200)
    print(
        f"episodes={payload['total']} success={payload['success']} "
        f"checked={payload['checked_pass']}/{payload['total']} rate={payload['rate']:.4f} "
        f"checked_rate={payload['checked_rate']:.4f} gate={args.gate:.2f} "
        f"sim={sim_s:.0f}s wall={time.perf_counter() - _RUN_STARTED:.0f}s -> {args.out}"
    )
    for seed, problems in payload["episode_problems"].items():
        if problems:
            print(f"  seed {seed}: {', '.join(problems)}")
    if payload["pass"]:
        print(
            f"ASSEMBLY FULL GATE PASS {payload['checked_pass']}/{payload['total']} "
            f"rate={payload['checked_rate']:.4f}"
        )
        return 0
    print(
        f"ASSEMBLY FULL GATE FAILED {payload['checked_pass']}/{payload['total']} "
        f"rate={payload['checked_rate']:.4f} gate={args.gate:.2f}"
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
