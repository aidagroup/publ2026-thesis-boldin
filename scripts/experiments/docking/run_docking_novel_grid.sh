#!/usr/bin/env bash
# Docking-v0, NO-partner-velocity variant: hiding the partner's velocity to hide its intent
# (the second Docking iteration of PLAN.md "B. Docking-v0").
#
# Hypothesis. The K=2 sweep of the original 13-wide observation (`run_docking_grid.sh`) came
# out none 0.883 > oracle 0.669 > predicted 0.227: the observation contained the partner's
# VELOCITY, so its berth (intent) was readable from a single frame and the task was reactively
# sufficient. This driver trains the SAME K protocol with the 2-wide partner velocity block
# removed (`--no-docking-observe-partner-velocity`: width 11 under `none`, 17 under `oracle`),
# so the agent only sees the partner's position. If the hypothesis holds, the intent must come
# from the partner berth (the `oracle` block) or from the Bi-JEPA latent built on the agent's
# OWN observation history (`predicted` runs with `--history-len 4`, because one position frame
# cannot show the heading), i.e. `oracle - none` and/or `predicted - none` turn positive at
# K=2. If `none` stays high, the position alone is still reactively sufficient and the negative
# result of the line is stronger.
#
# Protocol (identical to the K=2 grid run so the two are directly comparable): 256 envs x
# rollout 64, 400 updates, eval every 50 updates; modes none/oracle/predicted, training seeds
# 0,1,2. The prediction arm is `--partner-mode none --use-bijepa --history-len 4`; none/oracle
# keep the default history. Held-out eval: 128 greedy episodes for three different held-out
# seed sets (bases 0 / 1_000_000 / 2_000_000; the evaluator adds its EVAL_SEED_OFFSET).
#
# Runs ON THE POD, from /root/callosum (the persistent layout of docs/server-runbook.md), GPU
# only (the analytic env is pure torch, but the GPU-first rule applies).
#
# Exact commands:
#   train (predicted adds `--use-bijepa --history-len 4`; $PY = /root/.callosum/venv/bin/python):
#     $PY -m callosum.experiments.cube_wrench.train \
#       --task docking --obs-delay-steps 2 --no-docking-observe-partner-velocity \
#       --backend warp --device cuda --partner-mode none \
#       --num-envs 256 --rollout-steps 64 --total-updates 400 \
#       --eval-every 50 --eval-episodes 32 --eval-envs 32 \
#       --seed 0 --exp-name docking_novel_K2_none_s0 --runs-dir runs
#   eval (`--input-mode` is the mode in the run name):
#     $PY -m callosum.experiments.docking.eval \
#       --checkpoint runs/docking_novel_K2_none_s0/latest.pt --input-mode none \
#       --episodes 128 --seed 0 --num-envs 64 --device cuda \
#       --out results_docking_novel/docking_novel_K2_none_s0_base0.json
#   summary:
#     $PY scripts/analysis/summarize_docking.py --results-dir results_docking_novel
#
# Usage:
#   bash scripts/experiments/docking/run_docking_novel_grid.sh grid      # train (skip complete, --resume partial)
#   bash scripts/experiments/docking/run_docking_novel_grid.sh eval      # 128-episode greedy evals, 3 held-out bases
#   bash scripts/experiments/docking/run_docking_novel_grid.sh summary   # summarize_docking.py -> summary.json/.md
#   bash scripts/experiments/docking/run_docking_novel_grid.sh all       # grid, eval, summary
#
# PILOT (K=2, 3 modes x 3 seeds = 9 runs):
#   KS="2" bash scripts/experiments/docking/run_docking_novel_grid.sh all
#   # or step by step:
#   KS="2" bash scripts/experiments/docking/run_docking_novel_grid.sh grid
#   KS="2" bash scripts/experiments/docking/run_docking_novel_grid.sh eval
#   bash scripts/experiments/docking/run_docking_novel_grid.sh summary
#
# Grid: `KS` x `SEEDS`, one run per (K, mode, seed), named `docking_novel_K<K>_<mode>_s<seed>`
# (mode is none/oracle/predicted). `JOBS=3` waves keep the GPU from being oversubscribed.
#
# Idempotency: a run whose checkpoint reached its update budget is skipped; a partial run is
# continued with `--resume runs/<name>` (the trainer's saved config wins over the flags); an
# existing readable eval JSON is skipped and an unreadable partial one is rewritten. There are
# no sleep/poll loops: a failed run is retried once at the end of the grid.
# Checkpoints/logs: runs/<name>/ and runs/<name>.log (runs/ is a symlink to the persistent
# /workspace/callosum-runs volume on the pod).
#
# Eval (`eval`): every checkpoint with the SAME policy input mode it was trained with, greedy,
# GPU, 128 episodes for three DIFFERENT held-out seed sets; JSON in
# results_docking_novel/<name>_base<base>.json (the evaluator records
# `obs_delay_steps`/`observe_partner_velocity`/`partner_mode`/`input_mode` there).
#
# Summary (`summary`): summarize_docking.py prints the per-K mode table and the
# `oracle - none` / `predicted - none` gaps, and writes results_docking_novel/summary.json +
# summary.md; the whole results directory is copied to /workspace/callosum-results/ for
# persistence.
#
# Overrides: JOBS, KS, SEEDS, NUM_ENVS, ROLLOUT, UPDATES, EVAL_EVERY, EVAL_EPISODES, EVAL_ENVS,
#            EVAL_EPISODES_HELDOUT, EVAL_ENVS_HELDOUT, EVAL_BASES, RESULTS, PERSIST, PY.
set -u

cd /root/callosum
export PYTHONUNBUFFERED=1
export WRENCH_TORCH_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY="${PY:-/root/.callosum/venv/bin/python}"
JOBS="${JOBS:-3}"
KS="${KS:-2}"
SEEDS="${SEEDS:-0 1 2}"
MODES=(none oracle predicted)
NUM_ENVS="${NUM_ENVS:-256}"
ROLLOUT="${ROLLOUT:-64}"
UPDATES="${UPDATES:-400}"
EVAL_EVERY="${EVAL_EVERY:-50}"
EVAL_EPISODES="${EVAL_EPISODES:-32}"
EVAL_ENVS="${EVAL_ENVS:-32}"
EVAL_EPISODES_HELDOUT="${EVAL_EPISODES_HELDOUT:-128}"
EVAL_ENVS_HELDOUT="${EVAL_ENVS_HELDOUT:-64}"
EVAL_BASES="${EVAL_BASES:-0 1000000 2000000}"
RESULTS="${RESULTS:-results_docking_novel}"
PERSIST="${PERSIST:-/workspace/callosum-results}"

modes_csv="$(printf '%s,' "${MODES[@]}")"
# The delay domain is the pure `obs_delay.MAX_OBS_DELAY_STEPS` (0..8): reject a typo before any
# GPU time is spent (the config would fail too, but only after the process starts).
for delay in $KS; do
  case "$delay" in
    0|1|2|3|4|5|6|7|8) ;;
    *)
      echo "ERROR: KS must be integers in 0..8, got '$KS' (modes: $modes_csv)" >&2
      exit 2
      ;;
  esac
done
if ! [ "$JOBS" -ge 1 ] 2>/dev/null; then
  echo "ERROR: JOBS must be a positive integer, got '$JOBS'" >&2
  exit 2
fi

# The task is GPU-first (PLAN.md "GPU-first rule"): the analytic env needs only torch, but a CPU
# sweep on the pod's ~7.65-core quota is pointless, so fail loudly instead of silently running on
# the CPU.
if ! "$PY" -c 'import torch; assert torch.cuda.is_available(), "no CUDA device"' >/dev/null 2>&1; then
  echo "ERROR: torch reports no CUDA device for $PY." >&2
  echo "The docking env is pure torch; run the sweep on the GPU pod (--backend warp --device cuda)," >&2
  echo "or use --device cpu explicitly for a parity check/short smoke." >&2
  exit 2
fi

name_of() {  # $1 K, $2 mode, $3 seed -> run name (the summarizer's pattern)
  echo "docking_novel_K${1}_${2}_s${3}"
}

is_complete() {  # $1 run name: latest.pt reached the UPDATES budget
  local name="$1"
  [ -f "runs/$name/latest.pt" ] || return 1
  "$PY" - "runs/$name/latest.pt" "$UPDATES" <<'PY' >/dev/null 2>&1
import sys

import torch

payload = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
sys.exit(0 if int(payload.get("update", 0)) >= int(sys.argv[2]) else 1)
PY
}

train_one() {  # $1 K, $2 mode (none|oracle|predicted), $3 seed
  local delay="$1" mode="$2" seed="$3"
  local name
  name="$(name_of "$delay" "$mode" "$seed")"
  if is_complete "$name"; then
    echo "skip $name (complete at update $UPDATES)"
    return 0
  fi
  local partner="$mode" extra=() resume=()
  if [ "$mode" = "predicted" ]; then
    partner="none"
    # The removed partner velocity has to be recovered from the agent's own observation
    # history: a single latent frame only sees one partner position, so the window is 4 steps.
    extra=(--use-bijepa --history-len 4)
  fi
  if [ -f "runs/$name/latest.pt" ]; then
    # Continue a killed run; the trainer's saved config wins over the flags.
    resume=(--resume "runs/$name")
  fi
  echo "launch $name updates=$UPDATES $(date -u +%H:%M:%S)"
  "$PY" -m callosum.experiments.cube_wrench.train \
    --task docking --obs-delay-steps "$delay" \
    --no-docking-observe-partner-velocity \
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
  mkdir -p runs "$RESULTS"
  local specs=() delay mode seed
  for delay in $KS; do
    for mode in "${MODES[@]}"; do
      for seed in $SEEDS; do
        specs+=("$delay $mode $seed")
      done
    done
  done
  local failures=0 wave=0 i spec
  # Waves of JOBS concurrent runs (all runs have the same length, so the barrier is cheap).
  for ((i = 0; i < ${#specs[@]}; i += JOBS)); do
    local batch=("${specs[@]:i:JOBS}")
    local pids=()
    wave=$((wave + 1))
    echo "wave $wave: ${#batch[@]}/${#specs[@]} runs (K='$KS', jobs=$JOBS)"
    for spec in "${batch[@]}"; do
      set -- $spec
      train_one "$1" "$2" "$3" &
      pids+=($!)
    done
    for pid in "${pids[@]}"; do
      wait "$pid" || failures=$((failures + 1))
    done
  done
  # Safety net: anything that did not reach its update budget is resumed once, sequentially.
  local name
  for spec in "${specs[@]}"; do
    set -- $spec
    name="$(name_of "$1" "$2" "$3")"
    if ! is_complete "$name"; then
      echo "retry $name (did not reach update $UPDATES)"
      train_one "$1" "$2" "$3" || failures=$((failures + 1))
    fi
  done
  if [ "$failures" -ne 0 ]; then
    echo "GRID_FAILED failures=$failures $(date -u +%H:%M:%S)" >&2
    exit 1
  fi
  echo "GRID_DONE runs=${#specs[@]} $(date -u +%H:%M:%S)"
}

eval_one() {  # $1 K, $2 mode, $3 seed, $4 eval seed base
  local delay="$1" mode="$2" seed="$3" base="$4"
  local name out
  name="$(name_of "$delay" "$mode" "$seed")"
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
  # The no-velocity observation layout and the delay come from the checkpoint's config.
  "$PY" -m callosum.experiments.docking.eval \
    --checkpoint "runs/$name/latest.pt" \
    --input-mode "$mode" \
    --episodes "$EVAL_EPISODES_HELDOUT" --seed "$base" \
    --num-envs "$EVAL_ENVS_HELDOUT" --device cuda \
    --out "$out" \
    > "runs/${name}_eval_base${base}.log" 2>&1
  local status=$?
  echo "eval $name base $base status=$status -> $out"
  return "$status"
}

eval_grid() {
  mkdir -p runs "$RESULTS"
  local queue=() delay mode seed base i
  for delay in $KS; do
    for mode in "${MODES[@]}"; do
      for seed in $SEEDS; do
        for base in $EVAL_BASES; do
          queue+=("$delay $mode $seed $base")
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
      eval_one "$1" "$2" "$3" "$4" &
      pids+=($!)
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
  "$PY" scripts/analysis/summarize_docking.py --results-dir "$RESULTS"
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
    echo "usage: $0 grid|eval|summary|all (env: KS='2' JOBS=3 ...)" >&2
    exit 2
    ;;
esac
