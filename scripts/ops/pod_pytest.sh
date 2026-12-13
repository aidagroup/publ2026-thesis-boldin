#!/usr/bin/env bash
# Run the test suite on the GPU pod from the local HEAD and stream the results live.
#
# One command covers the whole loop: push the local HEAD, check it out on the pod as an
# isolated git worktree (so a running session's working tree is never touched), run
# pytest there as a pod job, stream its output until the job finishes and return its
# exit code. No `sleep`/polling: the blocking wait is `pod_job.sh wait --follow`, which
# returns exactly on the pod's `finished` event.
#
#   scripts/ops/pod_pytest.sh                          # whole suite (tests/)
#   scripts/ops/pod_pytest.sh tests/experiments/bicube  # one directory
#   scripts/ops/pod_pytest.sh -q -x tests/experiments/bicube/test_env_e1.py
#   scripts/ops/pod_pytest.sh --egl tests/experiments/bicube   # MUJOCO_GL=egl
#   scripts/ops/pod_pytest.sh --commit HEAD~1 -- tests -q     # older commit
#   scripts/ops/pod_pytest.sh --no-wait                 # start only, print the job name
#
# Options:
#   --commit REF     commit to test (default: local HEAD)
#   --dir DIR        pod checkout directory (default /workspace/callosum-test)
#   --job NAME       pod job name (default podtest_<timestamp>)
#   --python PATH    pod python (default /root/callosum/.venv/bin/python)
#   --egl            export MUJOCO_GL=egl (render tests)
#   --no-push        do not push the local branch to origin first
#   --no-wait        start the job and exit without streaming
#   -- -q -x ...     everything after `--` goes to pytest verbatim
#
# Connection comes from POD_HOST / POD_PORT / POD_KEY (same as pod_job.sh).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
POD_JOB="$HERE/pod_job.sh"

COMMIT="HEAD"
POD_DIR="/workspace/callosum-test"
JOB_NAME=""
MUJOCO_GL_VALUE=""
NO_WAIT=0
NO_PUSH=0
PYTHON="/root/callosum/.venv/bin/python"
PYTEST_ARGS=()

while [ $# -gt 0 ]; do
    case "$1" in
        --commit) COMMIT="$2"; shift 2 ;;
        --dir) POD_DIR="$2"; shift 2 ;;
        --job) JOB_NAME="$2"; shift 2 ;;
        --python) PYTHON="$2"; shift 2 ;;
        --egl) MUJOCO_GL_VALUE="egl"; shift ;;
        --no-wait) NO_WAIT=1; shift ;;
        --no-push) NO_PUSH=1; shift ;;
        --) shift; PYTEST_ARGS=("$@"); break ;;
        -h|--help) sed -n '2,30p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) PYTEST_ARGS+=("$1"); shift ;;
    esac
done
[ ${#PYTEST_ARGS[@]} -eq 0 ] && PYTEST_ARGS=(tests)

SHA="$(cd "$REPO_ROOT" && git -C "$REPO_ROOT" rev-parse "$COMMIT")"
BRANCH="$(cd "$REPO_ROOT" && git -C "$REPO_ROOT" rev-parse --abbrev-ref HEAD)"
[ -z "$JOB_NAME" ] && JOB_NAME="podtest_$(date +%H%M%S)"

echo "== pod pytest =="
echo "   commit:  $SHA ($BRANCH)"
echo "   pod:     ${POD_HOST:-194.68.245.206}:${POD_PORT:-22009}"
echo "   checkout: $POD_DIR   job: $JOB_NAME"
echo "   pytest:  ${PYTEST_ARGS[*]}"

# 1) Publish the commit, then make the pod fetch it.
if [ "$NO_PUSH" -eq 0 ]; then
    git -C "$REPO_ROOT" push -q origin "$BRANCH"
fi
"$POD_JOB" start "prep_$JOB_NAME" -- bash -lc "
    set -euo pipefail
    cd /root/callosum
    git fetch -q origin
    git cat-file -e $SHA^{commit}
    rm -rf $POD_DIR
    git worktree prune
    git worktree add --detach $POD_DIR $SHA >/dev/null
    echo PREPARED $SHA
" >/dev/null
"$POD_JOB" wait "prep_$JOB_NAME" --follow 2>&1 | grep -E "PREPARED|finished" || true

# 2) Run pytest as a pod job; the job's exit code is pytest's.
ENV_PREFIX="PYTHONPATH=. PYTHONUNBUFFERED=1"
[ -n "$MUJOCO_GL_VALUE" ] && ENV_PREFIX="$ENV_PREFIX MUJOCO_GL=$MUJOCO_GL_VALUE"
"$POD_JOB" start "$JOB_NAME" -- bash -lc "
    cd $POD_DIR
    set -o pipefail
    $ENV_PREFIX $PYTHON -m pytest ${PYTEST_ARGS[*]} -p no:cacheprovider 2>&1
"

if [ "$NO_WAIT" -eq 1 ]; then
    echo "   started (not waiting): scripts/ops/pod_job.sh wait $JOB_NAME --follow"
    exit 0
fi

# 3) Stream the pytest output until the pod records `finished`; the wait returns the
#    job's exit code, so this script's exit status is the test result.
set +e
"$POD_JOB" wait "$JOB_NAME" --follow
STATUS=$?
set -e
exit "$STATUS"
