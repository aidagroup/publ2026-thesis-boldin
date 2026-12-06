"""Plot the observation-delay sweep: success vs `K` per mode, one panel per task.

Reads `summary.json` written by `scripts/analysis/summarize_obs_delay.py` (so the numbers are
the same as the tables) and writes a PNG with one panel per task: success (mean ± std over the
training seeds) against the observation delay `K` for `none` / `oracle` / `predicted`, with the
`oracle - none` gap annotated at every `K`. The figure is the paper-style summary of the delay
regime (`docs/results-obs-delay.md`).

`summary.json` layout: `{"tasks": {task: {K: {mode: {mean, std, ...}, "gap_oracle_none": x,
"gap_predicted_none": y}}}}`.

Usage:
    python scripts/analysis/plot_obs_delay_gap.py --results-dir results_obsdelay \
        --out docs/figures/fig_obs_delay.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: the pod has no display
import matplotlib.pyplot as plt  # noqa: E402  (after the backend selection)

MODES = ("none", "oracle", "predicted")
_STYLES = {
    "none": {"color": "#1f77b4", "marker": "o", "label": "none (control)"},
    "oracle": {"color": "#2ca02c", "marker": "s", "label": "oracle (upper bound)"},
    "predicted": {"color": "#d62728", "marker": "^", "label": "predicted (Bi-JEPA)"},
}


def _series(task_rows: dict, mode: str) -> tuple[list[int], list[float], list[float]]:
    """`(K, mean, std)` series of one mode, sorted by `K`."""
    cells = [
        (int(delay), float(row[mode]["mean"]), float(row[mode]["std"]))
        for delay, row in task_rows.items()
        if mode in row
    ]
    cells.sort()
    return [c[0] for c in cells], [c[1] for c in cells], [c[2] for c in cells]


def main(argv: list[str] | None = None) -> int:
    """Plot the sweep and return the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default="results_obsdelay", help="summary.json directory")
    parser.add_argument("--out", default="docs/figures/fig_obs_delay.png", help="output PNG")
    args = parser.parse_args(argv)

    summary = json.loads((Path(args.results_dir) / "summary.json").read_text())
    tasks = sorted(summary["tasks"])
    figure, axes = plt.subplots(1, len(tasks), figsize=(5.2 * len(tasks), 4.2), squeeze=False)
    for axis, task in zip(axes[0], tasks, strict=True):
        task_rows = summary["tasks"][task]
        for mode in MODES:
            delays, means, stds = _series(task_rows, mode)
            if not means:
                continue
            axis.errorbar(
                delays,
                means,
                yerr=stds,
                capsize=3,
                linewidth=1.6,
                markersize=6,
                **_STYLES[mode],
            )
        for delay, row in sorted(task_rows.items(), key=lambda item: int(item[0])):
            gap = row.get("gap_oracle_none")
            if gap is None:
                continue
            axis.annotate(
                f"gap {gap:+.2f}",
                xy=(int(delay), 0.03),
                ha="center",
                fontsize=8,
                color="#555555",
            )
        axis.set_title(task)
        axis.set_xlabel("observation delay K (control steps)")
        axis.set_ylabel("held-out success rate")
        axis.set_ylim(0.0, 1.02)
        axis.set_xticks(sorted({int(delay) for delay in task_rows}))
        axis.grid(alpha=0.3)
    axes[0][0].legend(loc="upper right", fontsize=9)
    figure.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=160)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
