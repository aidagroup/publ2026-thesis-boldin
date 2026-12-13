"""E0-table gate runner: 4 batches x 64 episodes (seeds 1-256), gate >= 0.99.

Executes the E0 handover oracle on the unified table scene (a stand-less rebuild
of the E0 scene at `arm_dist=0.30`, one episode per seed) and reports a
per-episode line, a per-batch line and a total success rate. The machine-readable
summary is written ATOMICALLY after every batch (so a killed run never leaves a
torn JSON and `--resume` can continue from the last complete batch). The last
stdout line is the gate trigger consumed by `pod_job.sh`:

    E0TABLE GATE PASS <n>/<total> rate=<rate>       (exit code 0)
    E0TABLE GATE FAILED <n>/<total> rate=<rate> ... (exit code 1)

"FAILED" in the last line is the pod_job failure trigger, so nothing may be
printed after it.

Usage (pod, repo root; the JSON output is git-ignored under runs/):

    PYTHONPATH=. python scripts/experiments/bicube/run_e0_table_gate.py
    PYTHONPATH=. python scripts/experiments/bicube/run_e0_table_gate.py --resume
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
DEFAULT_BATCH_SIZE = 64
DEFAULT_SEED0 = 1
DEFAULT_GATE = 0.99
DEFAULT_OUT = REPO_ROOT / "runs" / "e0_table_gate" / "e0_table_gate.json"

_RUN_STARTED = time.perf_counter()

# The batch/gate math and the `--resume` config fingerprint are shared with the
# E0 and E1 runners: see `callosum.experiments.bicube.gate`.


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
    except ImportError:  # pragma: no cover — numpy is a hard dependency in practice
        pass
    try:
        import mujoco

        versions["mujoco"] = mujoco.__version__
    except ImportError:  # pragma: no cover — CI without the sandbox extra
        versions["mujoco"] = "unavailable"
    return versions


def _write_json(path: pathlib.Path, payload: dict) -> None:
    """Write the gate JSON atomically (temporary file in the same directory)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp, path)


def _row_from_result(seed: int, result, sim_s: float) -> dict:
    """JSON-serialisable episode row from an `env_e0_table` episode result."""
    return {
        "seed": seed,
        "success": bool(result.success),
        "reason": result.reason,
        "phase": result.phase,
        "steps": int(result.steps),
        "sim_s": float(sim_s),
        "joint_hold_ticks": int(result.joint_hold_ticks),
        "receiver_grip_pads": int(result.receiver_grip_pads),
        "holder_pads_final": int(result.holder_pads_final),
        "receiver_pads_final": int(result.receiver_pads_final),
        "cube_center": [float(v) for v in result.cube_center],
        "cube_rotation_deg": float(result.cube_rotation_deg),
        "max_cube_rotation_deg": float(result.max_cube_rotation_deg),
        "weld_drift_mm": float(result.weld_drift_mm),
        "max_cubelet_speed": float(result.max_cubelet_speed),
        "max_cubelet_wspeed": float(result.max_cubelet_wspeed),
        "forbidden_contact": result.forbidden_contact,
        "violations": list(result.violations),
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
        "experiment": "e0_table_handover_gate",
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


def _print_row(position: int, seed: int, row: dict) -> None:
    """One compact per-episode stdout line (plus violations, if any)."""
    center = row["cube_center"]
    xy_mm = 1000.0 * float((center[0] ** 2 + center[1] ** 2) ** 0.5)
    print(
        f"{position:>3d} {seed:>5d} {row['success']!s:>5s} {row['reason']:>26s} "
        f"{row['phase']:>20s} {row['steps']:>6d} {row['joint_hold_ticks']:>4d} "
        f"{row['receiver_grip_pads']:>5d} "
        f"{row['holder_pads_final']:>2d}/{row['receiver_pads_final']:>2d} "
        f"{1000.0 * center[2]:>7.1f}mm xy={xy_mm:>5.1f}mm "
        f"rot={row['max_cube_rotation_deg']:>5.2f}d drift={row['weld_drift_mm']:>4.2f}mm "
        f"v={row['max_cubelet_speed']:>5.3f}"
    )
    if row["violations"]:
        print(f"     violations: {', '.join(row['violations'])}")


def _run_episode(env, cfg, seed: int) -> dict:
    """Build and execute one E0-table oracle episode; returns its JSON row."""
    from callosum.experiments.bicube import oracle_e0_table

    pose = env.reset(seed=seed)
    plan = oracle_e0_table.build_e0_table_plan(pose, cfg)
    result = env.run_episode(plan, seed=seed)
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
    """CLI arguments: batch geometry, gate, output JSON and shared E0-table overrides."""
    from callosum.experiments.bicube.e0_table_config import add_e0_table_overrides

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batches", type=int, default=DEFAULT_BATCHES)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--seed0", type=int, default=DEFAULT_SEED0)
    parser.add_argument("--gate", type=float, default=DEFAULT_GATE)
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    parser.add_argument("--resume", action="store_true", help="continue from the existing JSON")
    add_e0_table_overrides(parser)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run (or resume) the E0-table gate; returns the process exit code."""
    args = parse_args(argv)
    from callosum.experiments.bicube.e0_table_config import (
        E0_TABLE_CFG,
        cfg_from_e0_table_args,
        episode_env,
    )

    cfg = cfg_from_e0_table_args(args)
    fingerprint = config_fingerprint(cfg)
    seeds = list(range(args.seed0, args.seed0 + args.batches * args.batch_size))
    started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    print(
        f"E0-table gate: {args.batches} batches x {args.batch_size} episodes "
        f"(seeds {seeds[0]}-{seeds[-1]}), gate >= {args.gate:.2f}"
    )
    scene = "default cfg" if cfg == E0_TABLE_CFG else "overridden cfg"
    print(f"scene: stand-less unified rebuild ({scene})\nout: {args.out}")
    print(
        f"grips: holder close depth {1000 * cfg.holder_close_depth:.1f} mm, "
        f"receiver {1000 * cfg.receiver_close_depth:.1f} mm; "
        f"lift span {1000 * cfg.table_lift_height:.1f} mm to z={1000 * cfg.work_height:.1f} mm"
    )

    rows = _load_resume(args.out, fingerprint, set(seeds)) if args.resume else {}
    sim_s = sum(float(row.get("sim_s", 0.0)) for row in rows.values())
    header = (
        f"{'ep':>3} {'seed':>5} {'ok':>5} {'reason':>26} {'phase':>20} {'steps':>6} "
        f"{'hold':>4} {'gR':>2} {'L/R':>5} {'z':>9} {'xy':>11} {'rot':>7} "
        f"{'drift':>9} {'v':>5}"
    )
    print(header)
    print("-" * len(header))

    json_writes = 0
    with episode_env(cfg, "gate") as env:
        for index, (start, stop) in enumerate(batch_spans(len(seeds), args.batch_size), start=1):
            for position, seed in enumerate(seeds[start:stop], start=start + 1):
                if seed in rows:
                    continue
                row = _run_episode(env, cfg, seed)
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
        print(f"E0TABLE GATE PASS {stats['success']}/{stats['total']} rate={stats['rate']:.4f}")
        return 0
    print(
        f"E0TABLE GATE FAILED {stats['success']}/{stats['total']} rate={stats['rate']:.4f} "
        f"gate={stats['gate']:.2f}"
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
