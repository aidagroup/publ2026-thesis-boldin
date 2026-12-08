"""Summarise the deterministic observation-delay sweep of `Docking-v0`.

Reads `results_docking/<name>_base<base>.json` files produced by
`python -m callosum.experiments.docking.eval` for the runs of
`scripts/experiments/docking/run_docking_grid.sh` (run names
`docking_K<K>_<mode>_s<seed>`, modes `none`/`oracle`/`predicted`) and prints a markdown table:
per delay `K`, the success rate of each mode as mean ± std over the three training seeds -- each
seed first averaged over its three held-out evaluation bases -- plus the `oracle - none` and
`predicted - none` gaps at that K. Also writes `summary.json` and `summary.md` into the results
directory.

The no-partner-velocity variant of the docking line
(`scripts/experiments/docking/run_docking_novel_grid.sh`, run names
`docking_novel_K<K>_<mode>_s<seed>`, results in `results_docking_novel/`) is summarised the same
way: the name pattern accepts both spellings, and the JSON's `observe_partner_velocity` field is
checked against the name. One results directory holds ONE layout variant (the two drivers write
two directories); a mixed directory is rejected instead of silently merging the layouts.

`Docking-v0` hands each ship its own randomly assigned berth that the partner cannot observe, so
the delay regime (`PLAN.md` "A"/"B") is what makes the partner's intent genuinely hidden:
`oracle - none` at a given K is the headline number of the line (the privileged partner block
includes the partner berth one-hot and its applied action), and `predicted - none` is whether
the Bi-JEPA latent closes part of that gap.

Usage:
    python scripts/analysis/summarize_docking.py --results-dir results_docking
    python scripts/analysis/summarize_docking.py --results-dir results_docking_novel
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
    r"docking(?P<variant>_novel)?_K(?P<delay>\d+)_(?P<mode>none|oracle|predicted)"
    r"_s(?P<seed>\d+)_base(?P<base>\d+)"
)
"""The run-name pattern of the sweep drivers: `docking_K...` (partner velocity observed) and
`docking_novel_K...` (the no-velocity variant), one JSON per training seed and eval seed base."""


def parse_name(path: Path) -> tuple[str, int, str, int, int] | None:
    """`docking[_novel]_K<K>_<mode>_s<seed>_base<base>.json` -> (variant, K, mode, seed, base).

    The variant is `"novel"` for the no-partner-velocity layout and `"legacy"` otherwise.
    """
    match = _NAME.fullmatch(path.stem)
    if match is None:
        return None
    return (
        "novel" if match["variant"] else "legacy",
        int(match["delay"]),
        match["mode"],
        int(match["seed"]),
        int(match["base"]),
    )


def collect(results_dir: Path) -> tuple[dict[tuple[int, str], list[dict]], str]:
    """Group the eval JSONs by (delay, mode), keeping one row per (seed, base).

    Returns the grouped rows and the layout variant detected in the run names. The JSONs of
    one directory must all come from the same variant; a mixed directory is an error, because
    the two layouts' success rates are not comparable.
    """
    grouped: dict[tuple[int, str], list[dict]] = defaultdict(list)
    variants: set[str] = set()
    for path in sorted(results_dir.glob("*_base*.json")):
        parsed = parse_name(path)
        if parsed is None:
            continue
        variant, delay, mode, seed, base = parsed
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
        # Old eval JSONs predate the observation-layout key: only a recorded value is checked.
        recorded_velocity = payload.get("observe_partner_velocity")
        if recorded_velocity is not None and bool(recorded_velocity) != (variant == "legacy"):
            expected = "a docking_K... run" if variant == "legacy" else "a docking_novel_K... run"
            raise SystemExit(
                f"{path.name}: the eval JSON records observe_partner_velocity="
                f"{recorded_velocity} but the run name is {expected}; the checkpoint and the "
                "name disagree"
            )
        variants.add(variant)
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
    if len(variants) > 1:
        raise SystemExit(
            f"{results_dir} mixes docking_... and docking_novel_... eval JSONs; summarise one "
            "layout per directory (the drivers write results_docking/ and "
            "results_docking_novel/)"
        )
    return grouped, (variants.pop() if variants else "legacy")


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


def summarize(grouped: dict[tuple[int, str], list[dict]], variant: str = "legacy") -> dict:
    """The JSON-ready summary: delay -> mode stats plus the two gaps at that delay."""
    summary: dict = {"task": TASK, "variant": variant, "delays": {}}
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
    if summary.get("variant") == "novel":
        lines += [
            "",
            (
                "Layout: `docking_novel_*` hides the partner's VELOCITY block "
                "(`observe_partner_velocity=False`, 11/17 fields instead of 13/19), so only "
                "the partner's position is visible and its heading is not readable from one "
                "frame: the intent has to come from the `oracle` berth or from the Bi-JEPA "
                "history (`--history-len 4` on `predicted`)."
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
    grouped, variant = collect(results_dir)
    if not grouped:
        raise SystemExit(f"no docking eval JSON files in {args.results_dir}")
    summary = summarize(grouped, variant=variant)
    markdown = render_markdown(summary)
    out_dir = Path(args.out_dir) if args.out_dir is not None else results_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (out_dir / "summary.md").write_text(markdown + "\n")
    print(markdown)
    print(f"\nwrote {out_dir / 'summary.json'} and {out_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
