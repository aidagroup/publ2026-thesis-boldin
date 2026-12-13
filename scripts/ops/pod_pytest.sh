#!/usr/bin/env bash
# Run the test suite on the GPU pod from the local HEAD and stream the results live.
#
# Thin wrapper over scripts/ops/pod_run.sh: the checkout, streaming, reconnects and
# exit-code handling all live there; this script only translates pytest-style options.
#
#   scripts/ops/pod_pytest.sh                          # whole suite (tests/)
#   scripts/ops/pod_pytest.sh tests/experiments/bicube  # one directory
#   scripts/ops/pod_pytest.sh -q -x tests/experiments/bicube/test_env_e1.py
#   scripts/ops/pod_pytest.sh --egl tests/experiments/bicube   # MUJOCO_GL=egl
#   scripts/ops/pod_pytest.sh --commit HEAD~1 -- tests -q     # older commit
#   scripts/ops/pod_pytest.sh --no-wait                 # start only, print the job name
#
# Options: --commit REF, --dir DIR, --job NAME, --python PATH, --egl, --no-push,
#          --no-wait; everything after `--` is passed to pytest verbatim.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
POD_RUN="$HERE/pod_run.sh"

PASS=()
PYTEST_ARGS=()
PYTHON="/root/callosum/.venv/bin/python"
while [ $# -gt 0 ]; do
    case "$1" in
        --commit|--dir|--job) PASS+=("$1" "$2"); shift 2 ;;
        --python) PYTHON="$2"; shift 2 ;;
        --egl|--no-push|--no-wait) PASS+=("$1"); shift ;;
        --) shift; PYTEST_ARGS=("$@"); break ;;
        -h|--help) sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) PYTEST_ARGS+=("$1"); shift ;;
    esac
done
[ ${#PYTEST_ARGS[@]} -eq 0 ] && PYTEST_ARGS=(tests)

QUOTED=""
for token in "$PYTHON" -m pytest "${PYTEST_ARGS[@]}" -p no:cacheprovider; do
    QUOTED+=" $(printf '%q' "$token")"
done

exec "$POD_RUN" ${PASS[@]+"${PASS[@]}"} --python "$PYTHON" -- bash -lc "$QUOTED"
