#!/usr/bin/env bash
# R-gate and seat diagnostics on the GPU pod (ManiSkill + lavapipe) in one command.
#
# The skill env needs a Vulkan render device even for state observations, and on the fresh pod
# that is the conda-forge lavapipe installed per docs/setup.md. This wrapper exports those paths
# and runs the requested diagnostic, so the next C session does not have to rebuild the command
# line by hand. Runs ON THE POD from /root/callosum; never on the Mac.
#
# Usage:
#   bash scripts/experiments/arm/run_gate.sh gate  [envs] [decisions]  # scripted R-gate (~0.6)
#   bash scripts/experiments/arm/run_gate.sh seat  [envs] [decisions]  # seat-diagnosis table
#   bash scripts/experiments/arm/run_gate.sh plan  "<notation>" [decisions]  # full multi-move plan
#
# `gate` prints one row per event plus the success summary (the current R-gate baseline is 0.60
# on 10 envs); `seat` prints the cube height / drift / wrist-pitch table from
# `probe_seat_descent.py`; `plan` traces an arbitrary plan (the sexy move is "R U R' U'").
set -uo pipefail

cd /root/callosum
export LD_LIBRARY_PATH="/root/.callosum/vklib:${LD_LIBRARY_PATH:-}"
export VK_ICD_FILENAMES="/root/.callosum/mesa/share/vulkan/icd.d/lvp_icd.x86_64.json"

PY="${PY:-/root/.callosum/venv/bin/python}"
cmd="${1:-gate}"
shift || true

case "$cmd" in
  gate)
    envs="${1:-10}"
    decisions="${2:-320}"
    shift 2 || true
    exec "$PY" scripts/experiments/arm/trace_flip_drift.py \
      --plan-notation R --num-envs "$envs" --decisions "$decisions" "$@"
    ;;
  seat)
    envs="${1:-10}"
    decisions="${2:-320}"
    shift 2 || true
    exec "$PY" scripts/experiments/arm/probe_seat_descent.py \
      --plan-notation R --num-envs "$envs" --decisions "$decisions" "$@"
    ;;
  plan)
    notation="${1:-R U R' U'}"
    decisions="${2:-600}"
    exec "$PY" scripts/experiments/arm/trace_flip_drift.py \
      --plan-notation "$notation" --num-envs 10 --decisions "$decisions"
    ;;
  *)
    sed -n '2,18p' "$0"
    exit 2
    ;;
esac
