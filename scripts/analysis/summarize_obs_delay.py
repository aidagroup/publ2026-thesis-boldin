"""Summarise the deterministic observation-delay sweep of the two-agent coop suite.

Reads `results_obsdelay/<name>_base<base>.json` files produced by
`python -m callosum.experiments.coop_tasks.eval` for the runs of
`scripts/experiments/cube_wrench/run_obs_delay_sweep.sh` (run names
`obsdelay_<task>_K<K>_<mode>_s<seed>`, modes `none`/`oracle`/`predicted`) and prints a markdown
table: per task and delay `K`, the success rate of each mode as mean ± std over the three
training seeds -- each seed first averaged over its three held-out evaluation bases -- plus the
`oracle - none` and `predicted - none` gaps at that K. Also writes `summary.json` and
`summary.md` into the results directory.

The delay is applied to the whole observation vector (the privileged `oracle` block included),
so `oracle - none` at a given K is the headline number of the regime: if it stays at zero the
task is still reactively sufficient and Bi-JEPA has nothing to close.

Usage:
    python scripts/analysis/summarize_obs_delay.py --results-dir results_obsdelay
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

MODES = ("none", "oracle", "predicted")
TASKS = ("cartpole", "toss")

_NAME = re.compile(
    r"obsdelay_(?P<task>[a-z]+)_K(?P<delay>\d+)_"
    r"(?P<mode>none|oracle|predicted)_s(?P<seed>\d+)_base(?P<base>\d+)"
)
"""The run-name pattern of the sweep driver (one JSON per training seed and eval seed base)."""


def parse_name(path: Path) -> tuple[str, int, str, int, int] | None:
    """`obsdelay_<task>_K<K>_<mode>_s<seed>_base<base>.json` -> (task, K, mode, seed, base)."""
    match = _NAME.fullmatch(path.stem)
    if match is None or match["task"] not in TASKS:
        return None
    return (
        match["task"],
        int(match["delay"]),
        match["mode"],
        int(match["seed"]),
        int(match["base"]),
    )


def collect(results_dir: Path) -> dict[tuple[str, int, str], list[dict]]:
    """Group the eval JSONs by (task, delay, mode), keeping one row per (seed, base)."""
    grouped: dict[tuple[str, int, str], list[dict]] = defaultdict(list)
    for path in sorted(results_dir.glob("*_base*.json")):
        parsed = parse_name(path)
        if parsed is None:
            continue
        task, delay, mode, seed, base = parsed
        payload = json.loads(path.read_text())
        recorded_delay = payload.get("obs_delay_steps")
        if recorded_delay is not None and int(recorded_delay) != delay:
            raise SystemExit(
                f"{path.name}: the eval JSON records obs_delay_steps={recorded_delay} but the "
                f"run name says K={delay}; the checkpoint and the name disagree"
            )
        grouped[(task, delay, mode)].append(
            {
                "seed": seed,
                "base": base,
                "success_rate": float(payload["success_rate"]),
                "steps_mean": float(payload.get("steps_mean", 0.0)),
                "diagnostic": float(payload.get("mean_diagnostic", 0.0)),
            }
        )
    return grouped


def _seed_stats(rows: list[dict]) -> dict:
    """Mean ± sample std over the training seeds (each seed averaged over its eval bases)."""
    per_seed_values: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        per_seed_values[row["seed"]].append(row["success_rate"])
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


def summarize(grouped: dict[tuple[str, int, str], list[dict]]) -> dict:
    """The JSON-ready summary: task -> delay -> mode stats plus the two gaps at that delay."""
    summary: dict = {"tasks": {}}
    for task in TASKS:
        delays = sorted({delay for (group_task, delay, _mode) in grouped if group_task == task})
        task_summary: dict = {}
        for delay in delays:
            block: dict = {}
            for mode in MODES:
                rows = grouped.get((task, delay, mode), [])
                if not rows:
                    continue
                block[mode] = _seed_stats(rows)
            if "oracle" in block and "none" in block:
                block["gap_oracle_none"] = block["oracle"]["mean"] - block["none"]["mean"]
            if "predicted" in block and "none" in block:
                block["gap_predicted_none"] = block["predicted"]["mean"] - block["none"]["mean"]
            task_summary[str(delay)] = block
        if task_summary:
            summary["tasks"][task] = task_summary
    return summary


def render_markdown(summary: dict) -> str:
    """The per-K mode table plus the two gap tables, as markdown."""
    lines = [
        "| task | K | mode | success (mean ± std) | per-seed | n eval |",
        "|---|---|---|---|---|---|",
    ]
    for task, task_summary in summary["tasks"].items():
        for delay, block in task_summary.items():
            for mode in MODES:
                if mode not in block:
                    continue
                row = block[mode]
                per_seed = " / ".join(f"{value:.3f}" for value in row["per_seed"].values())
                lines.append(
                    f"| {task} | {delay} | {mode} | **{row['mean']:.3f} ± {row['std']:.3f}** | "
                    f"{per_seed} | {row['n_evals']} |"
                )
    rows = [
        (task, delay, block)
        for task, task_summary in summary["tasks"].items()
        for delay, block in task_summary.items()
        if "gap_oracle_none" in block or "gap_predicted_none" in block
    ]
    if rows:
        lines += [
            "",
            "| task | K | oracle − none | predicted − none |",
            "|---|---|---|---|",
        ]
        for task, delay, block in rows:
            oracle_gap = block.get("gap_oracle_none")
            predicted_gap = block.get("gap_predicted_none")
            lines.append(
                f"| {task} | {delay} | "
                f"{'-' if oracle_gap is None else f'{oracle_gap:+.3f}'} | "
                f"{'-' if predicted_gap is None else f'{predicted_gap:+.3f}'} |"
            )
        lines += [
            "",
            (
                "Success is the held-out mean ± sample std over the three training seeds "
                "(each seed averaged over its held-out eval bases). The delay is applied to "
                "the whole observation vector, the privileged `oracle` block included."
            ),
        ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default="results_obsdelay")
    parser.add_argument(
        "--out-dir",
        default=None,
        help="where to write summary.json/summary.md (default: the results directory)",
    )
    args = parser.parse_args()
    results_dir = Path(args.results_dir)
    grouped = collect(results_dir)
    if not grouped:
        raise SystemExit(f"no obs-delay eval JSON files in {args.results_dir}")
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
