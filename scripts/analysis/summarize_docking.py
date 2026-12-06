"""Summarise the deterministic observation-delay sweep of `Docking-v0`.

Reads `results_docking/<name>_base<base>.json` files produced by
`python -m callosum.experiments.docking.eval` for the runs of
`scripts/experiments/docking/run_docking_grid.sh` (run names
`docking_K<K>_<mode>_s<seed>`, modes `none`/`oracle`/`predicted`) and prints a markdown table:
per delay `K`, the success rate of each mode as mean ± std over the three training seeds -- each
seed first averaged over its three held-out evaluation bases -- plus the `oracle - none` and
`predicted - none` gaps at that K. Also writes `summary.json` and `summary.md` into the results
directory.

`Docking-v0` hands each ship its own randomly assigned berth that the partner cannot observe, so
the delay regime (`PLAN.md` "A"/"B") is what makes the partner's intent genuinely hidden:
`oracle - none` at a given K is the headline number of the line (the privileged partner block
includes the partner berth one-hot and its applied action), and `predicted - none` is whether
the Bi-JEPA latent closes part of that gap.

Usage:
    python scripts/analysis/summarize_docking.py --results-dir results_docking
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

MODES = ("none", "oracle", "predicted")
TASK = "docking"

_NAME = re.compile(
    r"docking_K(?P<delay>\d+)_(?P<mode>none|oracle|predicted)_s(?P<seed>\d+)_base(?P<base>\d+)"
)
"""The run-name pattern of the sweep driver (one JSON per training seed and eval seed base)."""


def parse_name(path: Path) -> tuple[int, str, int, int] | None:
    """`docking_K<K>_<mode>_s<seed>_base<base>.json` -> (K, mode, seed, base)."""
    match = _NAME.fullmatch(path.stem)
    if match is None:
        return None
    return (
        int(match["delay"]),
        match["mode"],
        int(match["seed"]),
        int(match["base"]),
    )


def collect(results_dir: Path) -> dict[tuple[int, str], list[dict]]:
    """Group the eval JSONs by (delay, mode), keeping one row per (seed, base)."""
    grouped: dict[tuple[int, str], list[dict]] = defaultdict(list)
    for path in sorted(results_dir.glob("*_base*.json")):
        parsed = parse_name(path)
        if parsed is None:
            continue
        delay, mode, seed, base = parsed
        payload = json.loads(path.read_text())
        if payload.get("task", TASK) != TASK:
            raise SystemExit(
                f"{path.name}: the eval JSON records task={payload.get('task')!r}, not {TASK!r}"
            )
        recorded_delay = payload.get("obs_delay_steps")
        if recorded_delay is not None and int(recorded_delay) != delay:
            raise SystemExit(
                f"{path.name}: the eval JSON records obs_delay_steps={recorded_delay} but the "
                f"run name says K={delay}; the checkpoint and the name disagree"
            )
        grouped[(delay, mode)].append(
            {
                "seed": seed,
                "base": base,
                "success_rate": float(payload["success_rate"]),
                "mean_episode_len": float(
                    payload.get("mean_episode_len", payload.get("steps_mean", 0.0))
                ),
                "mean_distance": float(payload.get("mean_diagnostic", 0.0)),
            }
        )
    return grouped


def _seed_stats(rows: list[dict], key: str) -> dict:
    """Mean ± sample std of `key` over the training seeds (each seed averaged over its bases)."""
    per_seed_values: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        per_seed_values[row["seed"]].append(row[key])
    per_seed = {seed: sum(values) / len(values) for seed, values in sorted(per_seed_values.items())}
    values = list(per_seed.values())
    mean = sum(values) / len(values)
    if len(values) > 1:
        std = math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1))
    else:
        std = 0.0
    return {
        "per_seed": per_seed,
        "mean": mean,
        "std": std,
        "min": min(values),
        "max": max(values),
        "n_seeds": len(values),
        "n_evals": len(rows),
    }


def summarize(grouped: dict[tuple[int, str], list[dict]]) -> dict:
    """The JSON-ready summary: delay -> mode stats plus the two gaps at that delay."""
    summary: dict = {"task": TASK, "delays": {}}
    for delay in sorted({delay for (delay, _mode) in grouped}):
        block: dict = {}
        for mode in MODES:
            rows = grouped.get((delay, mode), [])
            if not rows:
                continue
            block[mode] = {
                "success": _seed_stats(rows, "success_rate"),
                "mean_episode_len": _seed_stats(rows, "mean_episode_len"),
                "mean_distance": _seed_stats(rows, "mean_distance"),
            }
        if "oracle" in block and "none" in block:
            block["gap_oracle_none"] = (
                block["oracle"]["success"]["mean"] - block["none"]["success"]["mean"]
            )
        if "predicted" in block and "none" in block:
            block["gap_predicted_none"] = (
                block["predicted"]["success"]["mean"] - block["none"]["success"]["mean"]
            )
        summary["delays"][str(delay)] = block
    return summary


def render_markdown(summary: dict) -> str:
    """The per-K mode table plus the two gap tables, as markdown."""
    lines = [
        "| K | mode | success (mean ± std) | per-seed | mean episode len | n eval |",
        "|---|---|---|---|---|---|",
    ]
    for delay, block in summary["delays"].items():
        for mode in MODES:
            if mode not in block:
                continue
            success = block[mode]["success"]
            per_seed = " / ".join(f"{value:.3f}" for value in success["per_seed"].values())
            lines.append(
                f"| {delay} | {mode} | **{success['mean']:.3f} ± {success['std']:.3f}** | "
                f"{per_seed} | {block[mode]['mean_episode_len']['mean']:.1f} | "
                f"{success['n_evals']} |"
            )
    rows = [
        (delay, block)
        for delay, block in summary["delays"].items()
        if "gap_oracle_none" in block or "gap_predicted_none" in block
    ]
    if rows:
        lines += [
            "",
            "| K | oracle − none | predicted − none |",
            "|---|---|---|",
        ]
        for delay, block in rows:
            oracle_gap = block.get("gap_oracle_none")
            predicted_gap = block.get("gap_predicted_none")
            lines.append(
                f"| {delay} | "
                f"{'-' if oracle_gap is None else f'{oracle_gap:+.3f}'} | "
                f"{'-' if predicted_gap is None else f'{predicted_gap:+.3f}'} |"
            )
        lines += [
            "",
            (
                "Success is the held-out mean ± sample std over the training seeds (each seed "
                "averaged over its held-out eval bases; 128 greedy episodes per base). The delay "
                "is applied to the whole observation vector, the privileged `oracle` partner "
                "block included. `Docking-v0` gives each ship a hidden own berth, so "
                "`oracle − none` is the value of the partner's intent and `predicted − none` is "
                "what the Bi-JEPA latent closes of it."
            ),
        ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default="results_docking")
    parser.add_argument(
        "--out-dir",
        default=None,
        help="where to write summary.json/summary.md (default: the results directory)",
    )
    args = parser.parse_args()
    results_dir = Path(args.results_dir)
    grouped = collect(results_dir)
    if not grouped:
        raise SystemExit(f"no docking eval JSON files in {args.results_dir}")
    summary = summarize(grouped)
    markdown = render_markdown(summary)
    out_dir = Path(args.out_dir) if args.out_dir is not None else results_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (out_dir / "summary.md").write_text(markdown + "\n")
    print(markdown)
    print(f"\nwrote {out_dir / 'summary.json'} and {out_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
