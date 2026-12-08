#!/usr/bin/env bash
# E2: deterministic observation-delay sweep of the two-agent coop suite (PLAN.md regime A).
#
# The task: both agents see the WHOLE observation vector delayed by K control steps
# (`--obs-delay-steps K`, `0..8`, one value per run), so the partner's current/future action is
# no longer recoverable from the shared state. Three policy input modes are compared at every
# K: `none` (control), `oracle` (privileged partner block, the upper bound) and `predicted`
# (Bi-JEPA: partner_mode="none" + use_bijepa=True, the policy gets the predicted latent ẑ_j);
# the delay is applied to the oracle block too, so all modes share the same sensing latency.
#
# Runs ON THE POD (mujoco_warp, A40), from /root/callosum. The optional Warp stack must be
# installed first (a plain `uv sync --frozen` removes it; do NOT rerun sync concurrently with
# other agents' runs):
#   uv pip install --python /root/.callosum/venv/bin/python mujoco-warp==4.0.1
#
# Usage (from the repo checkout on the pod; every run is GPU-only: --backend warp --device cuda):
#   bash scripts/experiments/cube_wrench/run_obs_delay_sweep.sh grid      # train (skip complete / --resume partial)
#   bash scripts/experiments/cube_wrench/run_obs_delay_sweep.sh eval      # 128-episode greedy evals, 3 held-out bases
#   bash scripts/experiments/cube_wrench/run_obs_delay_sweep.sh summary   # summarize_obs_delay.py -> summary.json/.md
#   bash scripts/experiments/cube_wrench/run_obs_delay_sweep.sh all       # grid, eval, summary
#
# PILOT (K=2, cartpole+toss, 3 modes x 3 seeds = 18 runs):
#   KS="2" bash scripts/experiments/cube_wrench/run_obs_delay_sweep.sh grid
#   KS="2" bash scripts/experiments/cube_wrench/run_obs_delay_sweep.sh eval
#   bash scripts/experiments/cube_wrench/run_obs_delay_sweep.sh summary   # reads all JSONs present
#
# FULL SWEEP (K in {0,1,2,3}, 72 runs):
#   bash scripts/experiments/cube_wrench/run_obs_delay_sweep.sh grid
#   bash scripts/experiments/cube_wrench/run_obs_delay_sweep.sh eval
#   bash scripts/experiments/cube_wrench/run_obs_delay_sweep.sh summary
#
# Grid: `KS` x `TASKS` x `SEEDS`, one run per (task, K, mode, seed), named
# `obsdelay_<task>_K<K>_<mode>_s<seed>` (mode is none/oracle/predicted; the `predicted` run is
# `--partner-mode none --use-bijepa`). Each run: 256 envs x rollout 64, 400 updates for
# cartpole / 250 for toss, eval every 50 updates. `JOBS=3` waves keep the GPU from being
# oversubscribed so other agents' runs still fit.
#
# Idempotency: a run whose checkpoint reached its update budget is skipped; a partial run is
# continued with `--resume runs/<name>` (the trainer's saved config wins over the flags); an
# existing readable eval JSON is skipped and an unreadable partial one is rewritten. There are
# no sleep/poll loops: a failed run is retried once at the end of the grid.
# Checkpoints/logs: runs/<name>/ and runs/<name>.log (runs/ is a symlink to the persistent
# /workspace/callosum-runs volume on the pod).
#
# Eval (`eval`): every checkpoint with the SAME policy input mode it was trained with, greedy,
# warp backend, 128 episodes for three DIFFERENT held-out seed sets (bases 0 / 1_000_000 /
# 2_000_000; the evaluator adds its EVAL_SEED_OFFSET). JSON in
# results_obsdelay/<name>_base<base>.json (the evaluator records `obs_delay_steps` there).
#
# Summary (`summary`): summarize_obs_delay.py prints the per-K mode table and the
# `oracle - none` / `predicted - none` gaps, and writes results_obsdelay/summary.json +
# summary.md; the whole results directory is copied to /workspace/callosum-results/ for
# persistence.
#
# Overrides: JOBS, KS, SEEDS, TASKS, NUM_ENVS, ROLLOUT, UPDATES_CARTPOLE, UPDATES_TOSS,
#            EVAL_EVERY, EVAL_EPISODES, EVAL_ENVS, EVAL_EPISODES_HELDOUT, EVAL_BASES, RESULTS,
#            PERSIST, PY.
set -u

cd /root/callosum
export PYTHONUNBUFFERED=1
export WRENCH_TORCH_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY="${PY:-/root/.callosum/venv/bin/python}"
JOBS="${JOBS:-3}"
KS="${KS:-0 1 2 3}"
SEEDS="${SEEDS:-0 1 2}"
MODES=(none oracle predicted)
# `TASKS` can be narrowed from the environment (`TASKS=cartpole ...`), e.g. to run one task's
# missing K cells without retraining the other task's whole grid; the summary always reads
# every JSON present in the results directory.
TASKS=(${TASKS:-cartpole toss})
NUM_ENVS="${NUM_ENVS:-256}"
ROLLOUT="${ROLLOUT:-64}"
UPDATES_CARTPOLE="${UPDATES_CARTPOLE:-400}"
UPDATES_TOSS="${UPDATES_TOSS:-250}"
EVAL_EVERY="${EVAL_EVERY:-50}"
EVAL_EPISODES="${EVAL_EPISODES:-32}"
EVAL_ENVS="${EVAL_ENVS:-32}"
EVAL_EPISODES_HELDOUT="${EVAL_EPISODES_HELDOUT:-128}"
EVAL_BASES="${EVAL_BASES:-0 1000000 2000000}"
RESULTS="${RESULTS:-results_obsdelay}"
PERSIST="${PERSIST:-/workspace/callosum-results}"

modes_csv="$(printf '%s,' "${MODES[@]}")"
tasks_csv="$(printf '%s,' "${TASKS[@]}")"
# The delay domain is the pure `logic.MAX_OBS_DELAY_STEPS` (0..8): reject a typo before any
# GPU time is spent (the config would fail too, but only after the process starts).
for delay in $KS; do
  case "$delay" in
    0|1|2|3|4|5|6|7|8) ;;
    *)
      echo "ERROR: KS must be integers in 0..8, got '$KS' (tasks: $tasks_csv modes: $modes_csv)" >&2
      exit 2
      ;;
  esac
done
if ! [ "$JOBS" -ge 1 ] 2>/dev/null; then
  echo "ERROR: JOBS must be a positive integer, got '$JOBS'" >&2
  exit 2
fi

# The optional Warp stack: never sync/reinstall here (other agents share the venv); fail
# loudly with the fix instead.
if ! "$PY" -c 'import mujoco_warp, warp' >/dev/null 2>&1; then
  echo "ERROR: mujoco_warp/warp missing from $PY." >&2
  echo "Install it once (not concurrently with a run):" >&2
  echo "  uv pip install --python $PY mujoco-warp==4.0.1" >&2
  exit 2
fi

name_of() {  # $1 task, $2 K, $3 mode, $4 seed -> run name (the summarizer's pattern)
  echo "obsdelay_${1}_K${2}_${3}_s${4}"
}

updates_for() {  # $1 task -> update budget of the run
  if [ "$1" = "cartpole" ]; then
    echo "$UPDATES_CARTPOLE"
  else
    echo "$UPDATES_TOSS"
  fi
}

is_complete() {  # $1 run name, $2 update budget: latest.pt reached the budget
  local name="$1" updates="$2"
  [ -f "runs/$name/latest.pt" ] || return 1
  "$PY" - "runs/$name/latest.pt" "$updates" <<'PY' >/dev/null 2>&1
import sys

import torch

payload = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
sys.exit(0 if int(payload.get("update", 0)) >= int(sys.argv[2]) else 1)
PY
}

train_one() {  # $1 task, $2 K, $3 mode (none|oracle|predicted), $4 seed
  local task="$1" delay="$2" mode="$3" seed="$4"
  local name updates
  name="$(name_of "$task" "$delay" "$mode" "$seed")"
  updates="$(updates_for "$task")"
  if is_complete "$name" "$updates"; then
    echo "skip $name (complete at update $updates)"
    return 0
  fi
  local partner="$mode" extra=() resume=()
  if [ "$mode" = "predicted" ]; then
    partner="none"
    extra=(--use-bijepa)
  fi
  if [ -f "runs/$name/latest.pt" ]; then
    # Continue a killed run; the trainer's saved config wins over the flags.
    resume=(--resume "runs/$name")
  fi
  echo "launch $name updates=$updates $(date -u +%H:%M:%S)"
  "$PY" -m callosum.experiments.cube_wrench.train \
    --task "$task" --obs-delay-steps "$delay" \
    --backend warp --device cuda \
    --partner-mode "$partner" "${extra[@]}" \
    --num-envs "$NUM_ENVS" --rollout-steps "$ROLLOUT" \
    --total-updates "$updates" \
    --eval-every "$EVAL_EVERY" --eval-episodes "$EVAL_EPISODES" --eval-envs "$EVAL_ENVS" \
    --seed "$seed" --exp-name "$name" --runs-dir runs \
    "${resume[@]}" \
    > "runs/$name.log" 2>&1
  local status=$?
  echo "done $name status=$status $(date -u +%H:%M:%S)"
  return "$status"
}

grid() {
  mkdir -p runs "$RESULTS"
  local specs=() task delay mode seed
  for task in "${TASKS[@]}"; do
    for delay in $KS; do
      for mode in "${MODES[@]}"; do
        for seed in $SEEDS; do
          specs+=("$task $delay $mode $seed")
        done
      done
    done
  done
  local failures=0 wave=0 i spec
  # Waves of JOBS concurrent runs (runs of different tasks have different lengths, so the
  # barrier trades a little idle GPU time for a simple, non-polling driver).
  for ((i = 0; i < ${#specs[@]}; i += JOBS)); do
    local batch=("${specs[@]:i:JOBS}")
    local pids=()
    wave=$((wave + 1))
    echo "wave $wave: ${#batch[@]}/${#specs[@]} runs (K='$KS', jobs=$JOBS)"
    for spec in "${batch[@]}"; do
      set -- $spec
      train_one "$1" "$2" "$3" "$4" &
      pids+=($!)
      sleep 1
    done
    for pid in "${pids[@]}"; do
      wait "$pid" || failures=$((failures + 1))
    done
  done
  # Safety net: anything that did not reach its update budget is resumed once, sequentially.
  local name updates
  for spec in "${specs[@]}"; do
    set -- $spec
    name="$(name_of "$1" "$2" "$3" "$4")"
    updates="$(updates_for "$1")"
    if ! is_complete "$name" "$updates"; then
      echo "retry $name (did not reach update $updates)"
      train_one "$1" "$2" "$3" "$4" || failures=$((failures + 1))
    fi
  done
  if [ "$failures" -ne 0 ]; then
    echo "GRID_FAILED failures=$failures $(date -u +%H:%M:%S)" >&2
    exit 1
  fi
  echo "GRID_DONE runs=${#specs[@]} $(date -u +%H:%M:%S)"
}

eval_one() {  # $1 task, $2 K, $3 mode, $4 seed, $5 eval seed base
  local task="$1" delay="$2" mode="$3" seed="$4" base="$5"
  local name out
  name="$(name_of "$task" "$delay" "$mode" "$seed")"
  out="$RESULTS/${name}_base${base}.json"
  if [ -f "$out" ]; then
    if "$PY" -c 'import json,sys; json.load(open(sys.argv[1]))' "$out" >/dev/null 2>&1; then
      echo "skip $out (exists)"
      return 0
    fi
    echo "rewrite $out (unreadable partial JSON)"
    rm -f "$out"
  fi
  if [ ! -f "runs/$name/latest.pt" ]; then
    echo "skip $name (no checkpoint)" >&2
    return 1
  fi
  # `mode` is the policy input mode: none/oracle are env partner modes, predicted is Bi-JEPA.
  "$PY" -m callosum.experiments.coop_tasks.eval \
    --checkpoint "runs/$name/latest.pt" \
    --input-mode "$mode" \
    --backend warp --device cuda \
    --episodes "$EVAL_EPISODES_HELDOUT" --seed "$base" \
    --out "$out" \
    > "runs/${name}_eval_base${base}.log" 2>&1
  local status=$?
  echo "eval $name base $base status=$status -> $out"
  return "$status"
}

eval_grid() {
  mkdir -p runs "$RESULTS"
  local queue=() task delay mode seed base i
  for task in "${TASKS[@]}"; do
    for delay in $KS; do
      for mode in "${MODES[@]}"; do
        for seed in $SEEDS; do
          for base in $EVAL_BASES; do
            queue+=("$task $delay $mode $seed $base")
          done
        done
      done
    done
  done
  local failures=0 pids=()
  for ((i = 0; i < ${#queue[@]}; i += JOBS)); do
    local batch=("${queue[@]:i:JOBS}")
    pids=()
    for spec in "${batch[@]}"; do
      set -- $spec
      eval_one "$1" "$2" "$3" "$4" "$5" &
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
  echo "EVAL_DONE evals=${#queue[@]} $(date -u +%H:%M:%S)"
}

summary() {
  mkdir -p "$RESULTS"
  "$PY" scripts/analysis/summarize_obs_delay.py --results-dir "$RESULTS"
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
  summary)
    summary
    ;;
  all)
    grid
    eval_grid
    summary
    ;;
  *)
    echo "usage: $0 grid|eval|summary|all (env: KS='0 1 2 3' JOBS=3 ...)" >&2
    exit 2
    ;;
esac
