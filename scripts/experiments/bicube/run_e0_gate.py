"""E0 v2 gate runner: 4 batches x 64 episodes (seeds 1-256), gate >= 0.99.

Executes the scripted oracle on the gate-physics scene (the committed
`assets/scene2.xml` whenever the config is the default), one episode per seed,
and reports a per-episode line, a per-batch line and a total success rate. The
machine-readable summary is written ATOMICALLY after every batch (so a killed
run never leaves a torn JSON and `--resume` can continue from the last complete
batch). The last stdout line is the gate trigger consumed by `pod_job.sh`:

    E0 GATE PASS <n>/<total> rate=<rate>       (exit code 0)
    E0 GATE FAILED <n>/<total> rate=<rate> ... (exit code 1)

"FAILED" in the last line is the pod_job failure trigger, so nothing may be
printed after it.

Usage (pod, repo root; the JSON output is git-ignored under runs/):

    PYTHONPATH=. python scripts/experiments/bicube/run_e0_gate.py
    PYTHONPATH=. python scripts/experiments/bicube/run_e0_gate.py --resume
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import pathlib
import platform
import subprocess
import sys
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]

DEFAULT_BATCHES = 4
DEFAULT_BATCH_SIZE = 64
DEFAULT_SEED0 = 1
DEFAULT_GATE = 0.99
DEFAULT_OUT = REPO_ROOT / "runs" / "e0_gate" / "e0_gate.json"

_RUN_STARTED = time.perf_counter()


# -- pure gate math (unit-tested offline, no mujoco) ---------------------------


def batch_spans(num_seeds: int, batch_size: int) -> list[tuple[int, int]]:
    """Index ranges ``[start, stop)`` of the consecutive episode batches."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    return [
        (start, min(start + batch_size, num_seeds)) for start in range(0, num_seeds, batch_size)
    ]


def success_rate(success: int, total: int) -> float:
    """Success fraction of one batch/run (0.0 for an empty set)."""
    return success / total if total else 0.0


def passes_gate(success: int, total: int, gate: float) -> bool:
    """The E0 gate: at least ``gate`` of the episodes succeeded (``>=``, not ``>``)."""
    return total > 0 and success_rate(success, total) >= gate


def batch_line(index: int, seed_start: int, seed_end: int, success: int, total: int) -> str:
    """The per-batch progress line (``n/m`` successes, seed range inclusive)."""
    return f"batch {index} seeds {seed_start}-{seed_end}: {success}/{total}"


def summarize(rows: dict[int, dict], seeds: list[int], batch_size: int, gate: float) -> dict:
    """Per-batch and total statistics for the expected ``seeds``.

    ``rows`` maps seed -> episode row; missing seeds (a resumed, incomplete run)
    are not counted in the totals, so a batch line always reflects the episodes
    actually recorded for that seed range.
    """
    batches = []
    for index, (start, stop) in enumerate(batch_spans(len(seeds), batch_size), start=1):
        batch_seeds = [seed for seed in seeds[start:stop] if seed in rows]
        success = sum(1 for seed in batch_seeds if rows[seed]["success"])
        batches.append(
            {
                "batch": index,
                "seed_start": seeds[start],
                "seed_end": seeds[stop - 1],
                "success": success,
                "total": len(batch_seeds),
                "rate": success_rate(success, len(batch_seeds)),
            }
        )
    success = sum(1 for row in rows.values() if row["success"])
    total = len(rows)
    return {
        "batches": batches,
        "success": success,
        "total": total,
        "rate": success_rate(success, total),
        "gate": gate,
        "pass": passes_gate(success, total, gate),
    }


def config_fingerprint(cfg) -> str:
    """Short stable hash of a `Scene2Config` (used to validate `--resume`)."""
    payload = json.dumps(dataclasses.asdict(cfg), sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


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
    """JSON-serialisable episode row from an `env2.EpisodeResult`."""
    return {
        "seed": seed,
        "success": bool(result.success),
        "reason": result.reason,
        "phase": result.phase,
        "steps": int(result.steps),
        "sim_s": float(sim_s),
        "joint_hold_ticks": int(result.joint_hold_ticks),
        "pads_on_cube": int(result.pads_on_cube),
        "holder_pads_final": int(result.holder_pads_final),
        "receiver_pads_final": int(result.receiver_pads_final),
        "cube_center": [float(v) for v in result.cube_center],
        "max_cubelet_speed": float(result.max_cubelet_speed),
        "max_cubelet_wspeed": float(result.max_cubelet_wspeed),
        "weld_drift_mm": float(result.weld_drift_mm),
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
        "experiment": "e0_v2_gate",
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
        f"{position:>3d} {seed:>5d} {row['success']!s:>5s} {row['reason']:>24s} "
        f"{row['phase']:>20s} {row['steps']:>6d} {row['joint_hold_ticks']:>4d} "
        f"{row['holder_pads_final']:>2d}/{row['receiver_pads_final']:>2d} "
        f"z={1000.0 * center[2]:>6.1f}mm xy={xy_mm:>5.1f}mm "
        f"v={row['max_cubelet_speed']:>5.3f} drift={row['weld_drift_mm']:>5.2f}mm"
    )
    if row["violations"]:
        print(f"     violations: {', '.join(row['violations'])}")


def _run_episode(env, cfg, seed: int) -> dict:
    """Build and execute one oracle episode; returns its JSON row."""
    from callosum.experiments.bicube import oracle

    pose = env.reset(seed=seed)
    plan = oracle.build_e0_plan(pose, cfg)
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
    """CLI arguments: batch geometry, gate, output JSON and shared E0 overrides."""
    from callosum.experiments.bicube.e0_config import add_scene_overrides

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batches", type=int, default=DEFAULT_BATCHES)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--seed0", type=int, default=DEFAULT_SEED0)
    parser.add_argument("--gate", type=float, default=DEFAULT_GATE)
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    parser.add_argument("--resume", action="store_true", help="continue from the existing JSON")
    add_scene_overrides(parser)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run (or resume) the E0 gate; returns the process exit code."""
    args = parse_args(argv)
    from callosum.experiments.bicube.e0_config import (
        E0_CFG,
        cfg_from_args,
        episode_env,
    )

    cfg = cfg_from_args(args)
    fingerprint = config_fingerprint(cfg)
    seeds = list(range(args.seed0, args.seed0 + args.batches * args.batch_size))
    started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    print(
        f"E0 v2 gate: {args.batches} batches x {args.batch_size} episodes "
        f"(seeds {seeds[0]}-{seeds[-1]}), gate >= {args.gate:.2f}"
    )
    scene = "committed asset (default cfg)" if cfg == E0_CFG else "temp rebuild"
    print(f"scene: {scene}\nout: {args.out}")

    rows = _load_resume(args.out, fingerprint, set(seeds)) if args.resume else {}
    sim_s = sum(float(row.get("sim_s", 0.0)) for row in rows.values())
    header = (
        f"{'ep':>3} {'seed':>5} {'ok':>5} {'reason':>24} {'phase':>20} {'steps':>6} "
        f"{'hold':>4} {'L/R':>5} {'z':>9} {'xy':>8} {'v':>5} {'drift':>8}"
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
        print(f"E0 GATE PASS {stats['success']}/{stats['total']} rate={stats['rate']:.4f}")
        return 0
    print(
        f"E0 GATE FAILED {stats['success']}/{stats['total']} rate={stats['rate']:.4f} "
        f"gate={stats['gate']:.2f}"
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
