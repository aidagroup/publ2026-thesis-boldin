"""Shared gate math for the scripted-oracle gate runners (E0/E1, no mujoco).

The gate runners (`scripts/experiments/bicube/run_e0_gate.py`,
`run_e1_gate.py`) execute one oracle episode per seed in batches, record a
JSON row per episode, and decide a success-rate gate at the end. Everything
that can be tested without the simulator - batch splitting, success rate,
the inclusive gate comparison, the per-batch summary and the config
fingerprint used by `--resume` - lives here so both runners share one
implementation (and `tests/experiments/bicube/test_*_gate.py` test it).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json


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
    """The gate: at least ``gate`` of the episodes succeeded (``>=``, not ``>``)."""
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
    """Short stable hash of a config dataclass (used to validate `--resume`)."""
    payload = json.dumps(dataclasses.asdict(cfg), sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]
