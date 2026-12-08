#!/usr/bin/env bash
# E1: OccludedToss-v0 ablation driver — hidden partner in the two-agent toss-catch task.
#
# The task (`--task toss --occlusion partner`): each agent sees its own paddle, the ball and
# its own goal/time, but NOT the partner's paddle pose/velocity/tilt. Three policy input
# modes are compared: `none` (the hidden-partner control), `oracle` (privileged partner
# block, the upper bound) and `predicted` (Bi-JEPA: partner_mode="none" + use_bijepa=True,
# the policy gets a predicted partner latent ẑ_j instead of the masked block).
#
# Runs ON THE POD (mujoco_warp, A40), from /root/callosum. The optional Warp stack must be
# installed first (a plain `uv sync --frozen` removes it; do NOT rerun sync concurrently
# with other agents' runs):
#   uv pip install --python /root/.callosum/venv/bin/python mujoco-warp==4.0.1
#
# Usage (from the repo checkout on the pod):
#   bash scripts/experiments/cube_wrench/run_toss_occlusion_grid.sh grid      # 9 runs: 3 modes x seeds 0,1,2
#   bash scripts/experiments/cube_wrench/run_toss_occlusion_grid.sh eval      # 128-episode greedy evals, 3 held-out bases
#   bash scripts/experiments/cube_wrench/run_toss_occlusion_grid.sh probe     # Bi-JEPA probe/latent scalars from TB
#   bash scripts/experiments/cube_wrench/run_toss_occlusion_grid.sh summary   # summarize_coop.py -> summary.json/.md
#   bash scripts/experiments/cube_wrench/run_toss_occlusion_grid.sh all       # grid, eval, probe, summary
#
# Grid (`grid`, K=3 concurrent so the GPU is not oversubscribed and other agents' runs fit):
#   coop_toss_occ_none_s0/1/2    --partner-mode none
#   coop_toss_occ_oracle_s0/1/2  --partner-mode oracle
#   coop_toss_occ_pred_s0/1/2    --partner-mode none --use-bijepa
# Each run: 250 updates x 1024 envs x rollout 64, eval every 50 updates, 32 eval episodes
# on 32 eval envs. A killed run is continued with `--resume runs/<name>` (the trainer's saved
# config wins over the flags); complete runs are skipped on a second invocation.
# Checkpoints/logs: runs/<name>/ and runs/<name>.log (runs/ is a symlink to the persistent
# /workspace/callosum-runs volume on the pod).
#
# Eval (`eval`): every checkpoint with the SAME policy input mode it was trained with, greedy,
# warp backend, 128 episodes for three DIFFERENT held-out seed sets (bases 0 / 1_000_000 /
# 2_000_000; the evaluator adds its EVAL_SEED_OFFSET). JSON in
# results_coop_occl/<name>_base<base>.json — the file names must keep the
# `coop_<task>_<mode>_s<seed>_base<base>` shape for scripts/analysis/summarize_coop.py.
#
# Probe (`probe`): the `predicted` runs only. Reads the TensorBoard events of each run and
# writes results_coop_occl/probe.json with the FINAL `aux/probe/*` (linear-probe quality of
# ẑ_j), `latent/*` (std / effective rank), `aux/*` (VICReg terms), plus the last training eval
# success and SPS. The probe is an optimistic in-rollout held-out split (see
# `probe_predictions`), not an unbiased generalisation estimate.
#
# Summary (`summary`): summarize_coop.py prints the mode table + gaps and writes
# results_coop_occl/summary.json; the markdown table is also saved as summary.md and the whole
# results directory is copied to /workspace/callosum-results/ for persistence.
#
# Overrides: K, UPDATES, NUM_ENVS, ROLLOUT, EVAL_EVERY, EVAL_EPISODES, EVAL_ENVS, EVAL_BASES,
#            RESULTS, PY. Everything is GPU-only (`--backend warp --device cuda`).
set -u

cd /root/callosum
export PYTHONUNBUFFERED=1
export WRENCH_TORCH_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY="${PY:-/root/.callosum/venv/bin/python}"
K="${K:-3}"
UPDATES="${UPDATES:-250}"
NUM_ENVS="${NUM_ENVS:-1024}"
ROLLOUT="${ROLLOUT:-64}"
EVAL_EVERY="${EVAL_EVERY:-50}"
EVAL_EPISODES="${EVAL_EPISODES:-32}"
EVAL_ENVS="${EVAL_ENVS:-32}"
EVAL_BASES="${EVAL_BASES:-0 1000000 2000000}"
EVAL_EPISODES_HELDOUT="${EVAL_EPISODES_HELDOUT:-128}"
RESULTS="${RESULTS:-results_coop_occl}"
PERSIST="${PERSIST:-/workspace/callosum-results}"

MODES=(none oracle pred)
SEEDS=(0 1 2)

# The optional Warp stack: never sync/reinstall here (other agents share the venv); fail
# loudly with the fix instead.
if ! "$PY" -c 'import mujoco_warp, warp' >/dev/null 2>&1; then
  echo "ERROR: mujoco_warp/warp missing from $PY." >&2
  echo "Install it once (not concurrently with a run):" >&2
  echo "  uv pip install --python $PY mujoco-warp==4.0.1" >&2
  exit 2
fi

name_of() {  # $1 mode, $2 seed -> run name
  echo "coop_toss_occ_${1}_s${2}"
}

mode_of() {  # $1 run name -> policy input mode (none|oracle|pred)
  case "$1" in
    *_pred_s*) echo pred ;;
    *_oracle_s*) echo oracle ;;
    *) echo none ;;
  esac
}

is_complete() {  # $1 run name: latest.pt exists and its update counter reached UPDATES
  local name="$1"
  [ -f "runs/$name/latest.pt" ] || return 1
  "$PY" - "runs/$name/latest.pt" "$UPDATES" <<'PY' >/dev/null 2>&1
import sys

import torch

payload = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
sys.exit(0 if int(payload.get("update", 0)) >= int(sys.argv[2]) else 1)
PY
}

train_one() {  # $1 mode (none|oracle|pred), $2 seed
  local mode="$1" seed="$2"
  local name; name="$(name_of "$mode" "$seed")"
  local partner="$mode" extra=() resume=()
  if [ "$mode" = "pred" ] || [ "$mode" = "predicted" ]; then
    partner="none"
    extra=(--use-bijepa)
  fi
  if [ -f "runs/$name/latest.pt" ]; then
    # Continue a killed run; the trainer's saved config wins over the flags.
    resume=(--resume "runs/$name")
  fi
  echo "launch $name $(date -u +%H:%M:%S)"
  "$PY" -m callosum.experiments.cube_wrench.train \
    --task toss --occlusion partner \
    --backend warp --device cuda \
    --partner-mode "$partner" "${extra[@]}" \
    --num-envs "$NUM_ENVS" --rollout-steps "$ROLLOUT" \
    --total-updates "$UPDATES" \
    --eval-every "$EVAL_EVERY" --eval-episodes "$EVAL_EPISODES" --eval-envs "$EVAL_ENVS" \
    --seed "$seed" --exp-name "$name" --runs-dir runs \
    "${resume[@]}" \
    > "runs/$name.log" 2>&1
  local status=$?
  echo "done $name status=$status $(date -u +%H:%M:%S)"
  return "$status"
}

grid() {
  mkdir -p "$RESULTS"
  local specs=()
  local mode seed
  for mode in "${MODES[@]}"; do
    for seed in "${SEEDS[@]}"; do
      specs+=("$mode $seed")
    done
  done
  local failures=0 wave=0 i spec
  # Waves of K concurrent runs (equal-length runs, so a wave barrier wastes little).
  for ((i = 0; i < ${#specs[@]}; i += K)); do
    local batch=("${specs[@]:i:K}")
    local pids=()
    wave=$((wave + 1))
    echo "wave $wave/${#specs[@]}/K: ${batch[*]}"
    for spec in "${batch[@]}"; do
      set -- $spec
      train_one "$1" "$2" &
      pids+=($!)
      sleep 2
    done
    for pid in "${pids[@]}"; do
      wait "$pid" || failures=$((failures + 1))
    done
  done
  # Safety net: anything that did not reach the update budget is resumed once, sequentially.
  local name
  for spec in "${specs[@]}"; do
    set -- $spec
    name="$(name_of "$1" "$2")"
    if ! is_complete "$name"; then
      echo "retry $name (did not reach update $UPDATES)"
      train_one "$1" "$2" || failures=$((failures + 1))
    fi
  done
  if [ "$failures" -ne 0 ]; then
    echo "GRID_FAILED failures=$failures $(date -u +%H:%M:%S)" >&2
    exit 1
  fi
  echo "GRID_DONE $(date -u +%H:%M:%S)"
}

eval_one() {  # $1 run name, $2 eval seed base
  local name="$1" base="$2"
  local mode out="$RESULTS/${name}_base${base}.json"
  mode="$(mode_of "$name")"
  local input_mode="$mode"
  if [ "$mode" = "pred" ]; then input_mode="predicted"; fi
  if [ -f "$out" ]; then
    if "$PY" -c 'import json,sys; json.load(open(sys.argv[1]))' "$out" >/dev/null 2>&1; then
      echo "skip $out (exists)"
      return 0
    fi
    echo "rewrite $out (unreadable partial JSON)"
    rm -f "$out"
  fi
  "$PY" -m callosum.experiments.coop_tasks.eval \
    --checkpoint "runs/$name/latest.pt" \
    --input-mode "$input_mode" \
    --backend warp --device cuda \
    --episodes "$EVAL_EPISODES_HELDOUT" --seed "$base" \
    --out "$out" \
    > "runs/${name}_eval_base${base}.log" 2>&1
  local status=$?
  echo "eval $name base $base status=$status -> $out"
  return "$status"
}

eval_grid() {
  mkdir -p "$RESULTS"
  local jobs=0 failures=0 pid base mode seed name
  local queue=()
  for mode in "${MODES[@]}"; do
    for seed in "${SEEDS[@]}"; do
      name="$(name_of "$mode" "$seed")"
      if [ ! -f "runs/$name/latest.pt" ]; then
        echo "skip $name (no checkpoint)" >&2
        failures=$((failures + 1))
        continue
      fi
      for base in $EVAL_BASES; do
        queue+=("$name $base")
      done
    done
  done
  local pids=()
  local i
  for ((i = 0; i < ${#queue[@]}; i += K)); do
    local batch=("${queue[@]:i:K}")
    pids=()
    for spec_pair in "${batch[@]}"; do
      set -- $spec_pair
      eval_one "$1" "$2" &
      pids+=($!)
      sleep 1
    done
    for pid in "${pids[@]}"; do
      wait "$pid" || failures=$((failures + 1))
    done
  done
  if [ "$failures" -ne 0 ]; then
    echo "EVAL_FAILED failures=$failures $(date -u +%H:%M:%S)" >&2
    exit 1
  fi
  echo "EVAL_DONE $(date -u +%H:%M:%S)"
}

probe() {
  mkdir -p "$RESULTS"
  "$PY" - <<'PY'
"""Final scalar diagnostics of the 9 E1 runs from their TensorBoard events.

For every run: the greedy-eval success curve (`eval/success_rate`, logged every 50 updates)
and SPS. For the `predicted` runs additionally the Bi-JEPA `aux/probe/*` linear-probe
quality of ẑ_j, the `latent/*` statistics and the VICReg `aux/*` terms.
"""

import json
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

RUNS = Path("runs")
RESULTS = Path("results_coop_occl")
BATCH = 1024 * 64  # num_envs * rollout_steps: global_step / BATCH = the PPO update index
MODES = ("none", "oracle", "pred")
SEEDS = (0, 1, 2)
PROBE_TAGS = (
    "aux/probe/wrench_r2",
    "aux/probe/latent_r2",
    "aux/probe/wrench_mse",
    "aux/probe/latent_mse",
    "aux/probe/wrench_baseline_mse",
    "aux/probe/latent_baseline_mse",
)
LATENT_TAGS = ("latent/std", "latent/effective_rank", "aux/mse", "aux/loss")
EVAL_TAG = "eval/success_rate"
TRAIN_TAG = "train/success_rate"

runs: dict[str, dict] = {}
for mode in MODES:
    for seed in SEEDS:
        name = f"coop_toss_occ_{mode}_s{seed}"
        events = sorted((RUNS / name).glob("events.out.tfevents.*"), key=lambda p: p.stat().st_mtime)
        if not events:
            print(f"probe: no TensorBoard events for {name}")
            continue
        accumulator = EventAccumulator(str(events[-1]), size_guidance={"scalars": 0})
        accumulator.Reload()
        available = set(accumulator.Tags()["scalars"])
        row: dict = {"mode": mode, "seed": seed}
        if EVAL_TAG in available:
            row["eval_success_curve"] = [
                {"update": int(ev.step) // BATCH, "value": ev.value}
                for ev in accumulator.Scalars(EVAL_TAG)
            ]
        for tag in PROBE_TAGS + LATENT_TAGS:
            if tag in available:
                scalars = accumulator.Scalars(tag)
                row[tag] = {
                    "last": scalars[-1].value,
                    "last_update": int(scalars[-1].step) // BATCH,
                    "max": max(scalar.value for scalar in scalars),
                }
        for tag in (TRAIN_TAG, "charts/SPS"):
            if tag in available:
                row[tag] = accumulator.Scalars(tag)[-1].value
        runs[name] = row

summary: dict = {"runs": runs, "mean": {}}
for tag in PROBE_TAGS + LATENT_TAGS:
    values = [row[tag]["last"] for row in runs.values() if tag in row]
    if values:
        summary["mean"][tag] = {
            "mean": sum(values) / len(values),
            "min": min(values),
            "max": max(values),
            "n": len(values),
        }
for mode in MODES:
    finals = [
        row["eval_success_curve"][-1]["value"]
        for row in runs.values()
        if row["mode"] == mode and "eval_success_curve" in row
    ]
    if finals:
        summary["mean"][f"final_eval_success/{mode}"] = {
            "mean": sum(finals) / len(finals),
            "min": min(finals),
            "max": max(finals),
            "n": len(finals),
        }
(RESULTS / "probe.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

print("| run | eval@50 | eval@100 | eval@150 | eval@200 | eval@250 | best eval | SPS |")
print("|---|---|---|---|---|---|---|---|")
for name, row in sorted(runs.items()):
    curve = row.get("eval_success_curve", [])
    by_update = {point["update"]: point["value"] for point in curve}
    cells = " | ".join(
        format(by_update[update], ".3f") if update in by_update else "-"
        for update in (50, 100, 150, 200, 250)
    )
    best = format(max(point["value"] for point in curve), ".3f") if curve else "-"
    sps = format(row["charts/SPS"], ".0f") if "charts/SPS" in row else "-"
    print(f"| {name} | {cells} | {best} | {sps} |")

print(
    "\n| predicted run | wrench r2 | latent r2 | wrench mse (baseline) | latent mse (baseline) | "
    "latent std | eff. rank |"
)
print("|---|---|---|---|---|---|---|")
for name, row in sorted(runs.items()):
    if "aux/probe/wrench_r2" not in row:
        continue
    fmt = lambda tag, spec=".3f": (  # noqa: E731
        format(row[tag]["last"], spec) if tag in row else "-"
    )
    print(
        f"| {name} | {fmt('aux/probe/wrench_r2')} | {fmt('aux/probe/latent_r2')} | "
        f"{fmt('aux/probe/wrench_mse')} ({fmt('aux/probe/wrench_baseline_mse')}) | "
        f"{fmt('aux/probe/latent_mse')} ({fmt('aux/probe/latent_baseline_mse')}) | "
        f"{fmt('latent/std')} | {fmt('latent/effective_rank', '.1f')} |"
    )
print(f"\nwrote {RESULTS / 'probe.json'}")
PY
}

summary() {
  mkdir -p "$RESULTS"
  "$PY" scripts/analysis/summarize_coop.py \
    --results-dir "$RESULTS" \
    --out "$RESULTS/summary.json" | tee "$RESULTS/summary.md"
  mkdir -p "$PERSIST/$(basename "$RESULTS")"
  cp -R "$RESULTS/." "$PERSIST/$(basename "$RESULTS")/"
  echo "persisted results to $PERSIST/$(basename "$RESULTS")"
}

case "${1:-}" in
  grid)
    grid
    ;;
  eval)
    eval_grid
    ;;
  probe)
    probe
    ;;
  summary)
    summary
    ;;
  all)
    grid
    eval_grid
    probe
    summary
    ;;
  *)
    echo "usage: $0 grid|eval|probe|summary|all" >&2
    exit 2
    ;;
esac
