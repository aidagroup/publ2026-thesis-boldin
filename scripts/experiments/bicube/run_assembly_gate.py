"""Assembly gate runner: scramble -> solve -> execute, gate >= 0.99 (default 4x32).

Executes the fixed-role CoP assembly cycle on the unified table scene, one
episode per seed: the holder picks the cube off the table and lifts it to the E1
working height, a random scramble of the presented layer is read back from the
actual cubie poses, solved with `cube_solver`, and the solve move list is
executed as a chain of layer turns on that single hold; the episode succeeds when
the combinatorial state read from the simulated cubie poses is solved and the
cube is still rigidly held by the holder.

The per-episode line, the per-batch line and the total rate are printed, and the
machine-readable summary is written ATOMICALLY after every batch (so a killed run
never leaves a torn JSON and `--resume` continues from the last complete batch).
The last stdout line is the check trigger consumed by `pod_job.sh`:

    ASSEMBLY GATE PASS <n>/<total> rate=<rate>          (exit code 0)
    ASSEMBLY GATE FAILED <n>/<total> rate=<rate> ...    (exit code 1)

"FAILED" in the last line is the pod_job failure trigger, so nothing may be
printed after it.

Usage (pod, repo root; the JSON output is git-ignored under runs/):

    PYTHONPATH=. python scripts/experiments/bicube/run_assembly_gate.py
    PYTHONPATH=. python scripts/experiments/bicube/run_assembly_gate.py --resume
    PYTHONPATH=. python scripts/experiments/bicube/run_assembly_gate.py \\
        --presented-layer D --out runs/assembly_gate/assembly_gate_d.json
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

from callosum.experiments.bicube.gate import (
    batch_line,
    batch_spans,
    config_fingerprint,
    summarize,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]

DEFAULT_BATCHES = 4
DEFAULT_BATCH_SIZE = 32
DEFAULT_SEED0 = 1
DEFAULT_GATE = 0.99
DEFAULT_OUT = REPO_ROOT / "runs" / "assembly_gate" / "assembly_gate.json"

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
    """JSON-serialisable episode row from an `env_assembly.AssemblyEpisodeResult`."""
    return {
        "seed": seed,
        "success": bool(result.success),
        "reason": result.reason,
        "phase": result.phase,
        "steps": int(result.steps),
        "sim_s": float(sim_s),
        "scramble_moves": list(result.scramble_moves),
        "planned_moves": list(result.planned_moves),
        "executed_moves": list(result.executed_moves),
        "move_angles_deg": [float(v) for v in result.move_angles_deg],
        "move_errors_deg": [float(v) for v in result.move_errors_deg],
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
        "joint_hold_ticks": int(result.joint_hold_ticks),
        "turner_grip_pads": int(result.turner_grip_pads),
        "holder_pads_final": int(result.holder_pads_final),
        "turner_pads_final": int(result.rotator_pads_final),
        "cube_center": [float(v) for v in result.cube_center],
        "max_cubelet_speed": float(result.max_cubelet_speed),
        "max_cubelet_wspeed": float(result.max_cubelet_wspeed),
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
        "planned_moves": [],
        "executed_moves": [],
        "move_angles_deg": [],
        "move_errors_deg": [],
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
        "joint_hold_ticks": 0,
        "turner_grip_pads": 0,
        "holder_pads_final": 0,
        "turner_pads_final": 0,
        "cube_center": [0.0, 0.0, 0.0],
        "max_cubelet_speed": 0.0,
        "max_cubelet_wspeed": 0.0,
        "forbidden_contact": None,
        "violations": [reason],
    }


def _payload(
    cfg: object,
    args: argparse.Namespace,
    rows: dict[int, dict],
    stats: dict,
    sim_s: float,
    started_at: str,
    finished: bool,
) -> dict:
    """The full gate JSON document."""
    seed_list = sorted(rows)
    return {
        "experiment": "cop_assembly_gate",
        "gate": args.gate,
        "batches": args.batches,
        "batch_size": args.batch_size,
        "seed0": args.seed0,
        "cfg_fingerprint": config_fingerprint(cfg),
        "cfg": dataclasses.asdict(cfg),
        "git_sha": _git_sha(),
        "versions": _versions(),
        "started_at": started_at,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seeds": [seed_list[0], seed_list[-1]] if seed_list else [],
        "rows": [rows[seed] for seed in seed_list],
        "batch_stats": stats["batches"],
        "success": stats["success"],
        "total": stats["total"],
        "rate": stats["rate"],
        "pass": stats["pass"],
        "wall_s": time.perf_counter() - _RUN_STARTED,
        "sim_s": sim_s,
        "finished": finished,
    }


def _format_moves(moves: list[str]) -> str:
    """Compact move list (``-`` for an empty one)."""
    return " ".join(moves) if moves else "-"


def _print_row(position: int, seed: int, row: dict) -> None:
    """One compact per-episode stdout line (plus violations, if any)."""
    center = row["cube_center"]
    xy_mm = 1000.0 * float((center[0] ** 2 + center[1] ** 2) ** 0.5)
    angles = " ".join(f"{value:+.1f}" for value in row["move_angles_deg"]) or "-"
    max_error = max(row["move_errors_deg"], default=0.0)
    print(
        f"{position:>3d} {seed:>5d} {row['success']!s:>5s} {row['reason']:>24s} "
        f"{row['phase']:>22s} {row['steps']:>6d} "
        f"{_format_moves(row['scramble_moves']):>8s} "
        f"{_format_moves(row['planned_moves']):>6s} {row['solved']!s:>6s} "
        f"{angles:>14s} {max_error:>5.2f} {row['weld_dev_mm']:>5.2f} "
        f"{row['cube_rotation_deg']:>5.2f}d "
        f"{row['holder_pads_final']:>2d}/{row['turner_pads_final']:<2d} "
        f"z={1000.0 * center[2]:>6.1f}mm xy={xy_mm:>5.1f}mm"
    )
    if row["violations"]:
        print(f"     violations: {', '.join(row['violations'])}")
    if row["state_error"]:
        print(f"     state_error: {row['state_error']}")


def _run_episode(env, seed: int) -> dict:
    """Run one full assembly episode; returns its JSON row (a failed row on errors)."""
    try:
        result = env.run_assembly(seed=seed)
    except (ValueError, RuntimeError) as error:
        return _failed_row(seed, f"plan_error:{type(error).__name__}: {error}")
    sim_s = result.steps * float(env.model.opt.timestep)
    return _row_from_result(seed, result, sim_s)


def _load_resume(path: pathlib.Path, fingerprint: str, expected_seeds: set[int]) -> dict[int, dict]:
    """Load already recorded rows from a previous (compatible) run."""
    if not path.exists():
        print(f"resume: no {path}, starting from scratch")
        return {}
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        print(f"resume: cannot read {path} ({exc}), starting from scratch")
        return {}
    if payload.get("cfg_fingerprint") != fingerprint:
        print("resume: recorded config differs from the requested one, starting from scratch")
        return {}
    rows = {
        int(row["seed"]): row
        for row in payload.get("rows", [])
        if int(row["seed"]) in expected_seeds
    }
    print(f"resume: {len(rows)} of {len(expected_seeds)} episodes already recorded in {path}")
    return rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI arguments: batch geometry, gate, output JSON and the shared overrides."""
    from callosum.experiments.bicube.assembly_config import add_assembly_overrides
    from callosum.experiments.bicube.e1_config import add_e1_overrides

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batches", type=int, default=DEFAULT_BATCHES)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--seed0", type=int, default=DEFAULT_SEED0)
    parser.add_argument("--gate", type=float, default=DEFAULT_GATE)
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    parser.add_argument("--resume", action="store_true", help="continue from the existing JSON")
    add_e1_overrides(parser)
    add_assembly_overrides(parser)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run (or resume) the assembly gate; returns the process exit code."""
    args = parse_args(argv)
    from callosum.experiments.bicube.assembly_config import (
        ASSEMBLY_CFG,
        cfg_from_assembly_args,
        episode_env,
    )

    cfg = cfg_from_assembly_args(args)
    fingerprint = config_fingerprint(cfg)
    seeds = list(range(args.seed0, args.seed0 + args.batches * args.batch_size))
    started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    print(
        f"assembly gate: {args.batches} batches x {args.batch_size} episodes "
        f"(seeds {seeds[0]}-{seeds[-1]}), gate >= {args.gate:.2f}"
    )
    scene = "default cfg" if cfg == ASSEMBLY_CFG else "overridden cfg"
    print(
        f"scene: stand-less unified rebuild ({scene}), presented layer "
        f"{cfg.presented_layer}, scramble <= {cfg.scramble_length} quarter turns\n"
        f"out: {args.out}"
    )

    rows = _load_resume(args.out, fingerprint, set(seeds)) if args.resume else {}
    sim_s = sum(float(row.get("sim_s", 0.0)) for row in rows.values())
    header = (
        f"{'ep':>3} {'seed':>5} {'ok':>5} {'reason':>24} {'phase':>22} {'steps':>6} "
        f"{'scramble':>8} {'solve':>6} {'solved':>6} {'angles(deg)':>14} {'err':>5} "
        f"{'weld':>5} {'cubrot':>6} {'L/R':>5} {'z':>9} {'xy':>8}"
    )
    print(header)
    print("-" * len(header))

    json_writes = 0
    with episode_env(cfg, "gate") as env:
        for index, (start, stop) in enumerate(batch_spans(len(seeds), args.batch_size), start=1):
            for position, seed in enumerate(seeds[start:stop], start=start + 1):
                if seed in rows:
                    continue
                row = _run_episode(env, seed)
                rows[seed] = row
                sim_s += float(row["sim_s"])
                _print_row(position, seed, row)
            stats = summarize(rows, seeds, args.batch_size, args.gate)
            _write_json(
                args.out,
                _payload(cfg, args, rows, stats, sim_s, started_at, finished=False),
            )
            json_writes += 1
            current = stats["batches"][index - 1]
            print(
                batch_line(
                    index,
                    current["seed_start"],
                    current["seed_end"],
                    current["success"],
                    current["total"],
                )
            )
            print(
                f"  total: {stats['success']}/{stats['total']} rate={stats['rate']:.4f} "
                f"sim={sim_s:.0f}s wall={time.perf_counter() - _RUN_STARTED:.0f}s"
            )

    stats = summarize(rows, seeds, args.batch_size, args.gate)
    _write_json(args.out, _payload(cfg, args, rows, stats, sim_s, started_at, finished=True))
    print("-" * len(header))
    print(
        f"episodes={stats['total']} success={stats['success']} rate={stats['rate']:.4f} "
        f"gate={stats['gate']:.2f} sim={sim_s:.0f}s wall={time.perf_counter() - _RUN_STARTED:.0f}s "
        f"json_writes={json_writes + 1} -> {args.out}"
    )
    if stats["pass"]:
        print(f"ASSEMBLY GATE PASS {stats['success']}/{stats['total']} rate={stats['rate']:.4f}")
        return 0
    print(
        f"ASSEMBLY GATE FAILED {stats['success']}/{stats['total']} rate={stats['rate']:.4f} "
        f"gate={stats['gate']:.2f}"
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
