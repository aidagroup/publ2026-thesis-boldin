#!/usr/bin/env bash
# Run anything on the GPU pod from the local HEAD and stream the result live.
#
# Universal probe/command runner: it checks the local HEAD out on the pod as an
# isolated git worktree, optionally copies local probe files there, runs the command
# (or a local probe script) as a pod job, streams the output until the job finishes
# and returns the command's exit code. No `sleep`/polling: the blocking wait is
# `pod_job.sh wait --follow`, which returns exactly on the pod's `finished` event.
#
#   scripts/ops/pod_run.sh -- python scripts/experiments/bicube/smoke_e1.py --episodes 4
#   scripts/ops/pod_run.sh --egl -- python scripts/experiments/bicube/render_e1_demo.py --out /workspace/callosum-runs/x
#   scripts/ops/pod_run.sh --script /tmp/probe.py -- --fast
#   scripts/ops/pod_run.sh --file /tmp/data.json -- python -c "print(open('data.json').read())"
#   scripts/ops/pod_run.sh --commit HEAD~1 -- python -m pytest tests/experiments/bicube -q
#
# Options:
#   --commit REF     commit to check out (default: local HEAD)
#   --dir DIR        pod worktree directory (default /workspace/callosum-test)
#   --job NAME       pod job name (default podrun_<timestamp>)
#   --python PATH    pod python (default /root/callosum/.venv/bin/python)
#   --script PATH    local script copied to <dir>/.podprobes/ and run with the venv python
#                    (its own arguments come after `--`)
#   --file PATH[:DEST]  copy an extra local file to the pod (DEST defaults to the basename)
#   --env KEY=VALUE  extra environment for the remote command (repeatable)
#   --egl            export MUJOCO_GL=egl (render/probe jobs)
#   --no-push        do not push the local branch to origin first
#   --no-wait        start the job and exit without streaming
#   --status NAME    print one pod job's status and exit
#   -- -q style args: everything after `--` goes to the remote command / probe script
#
# Connection comes from POD_HOST / POD_PORT / POD_KEY (same as pod_job.sh).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
POD_JOB="$HERE/pod_job.sh"

HOST="${POD_HOST:-194.68.245.206}"
PORT="${POD_PORT:-22009}"
KEY="${POD_KEY:-$HOME/.ssh/runpod_gpu}"
SSH_OPTS=(-i "$KEY" -o IdentitiesOnly=yes -o StrictHostKeyChecking=no
          -o UserKnownHostsFile=/dev/null -o ServerAliveInterval=15 -p "$PORT")
SCP_OPTS=(-i "$KEY" -o IdentitiesOnly=yes -o StrictHostKeyChecking=no
          -o UserKnownHostsFile=/dev/null -P "$PORT")

COMMIT="HEAD"
POD_DIR="/workspace/callosum-test"
JOB_NAME=""
MUJOCO_GL_VALUE=""
NO_WAIT=0
NO_PUSH=0
PYTHON="/root/callosum/.venv/bin/python"
SCRIPT=""
EXTRA_FILES=()
ENV_PAIRS=()
CMD=()

while [ $# -gt 0 ]; do
    case "$1" in
        --commit) COMMIT="$2"; shift 2 ;;
        --dir) POD_DIR="$2"; shift 2 ;;
        --job) JOB_NAME="$2"; shift 2 ;;
        --python) PYTHON="$2"; shift 2 ;;
        --script) SCRIPT="$2"; shift 2 ;;
        --file) EXTRA_FILES+=("$2"); shift 2 ;;
        --env) ENV_PAIRS+=("$2"); shift 2 ;;
        --egl) MUJOCO_GL_VALUE="egl"; shift ;;
        --no-wait) NO_WAIT=1; shift ;;
        --no-push) NO_PUSH=1; shift ;;
        --status) "$POD_JOB" status "$2"; exit 0 ;;
        -h|--help) sed -n '2,36p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        --) shift; CMD=("$@"); break ;;
        *) CMD+=("$1"); shift ;;
    esac
done

if [ -z "$SCRIPT" ] && [ ${#CMD[@]} -eq 0 ]; then
    echo "error: nothing to run (pass a command after -- or --script PATH)" >&2
    exit 2
fi
[ -n "$SCRIPT" ] && [ ! -f "$SCRIPT" ] && { echo "error: no such script: $SCRIPT" >&2; exit 2; }

SHA="$(git -C "$REPO_ROOT" rev-parse "$COMMIT")"
BRANCH="$(git -C "$REPO_ROOT" rev-parse --abbrev-ref HEAD)"
[ -z "$JOB_NAME" ] && JOB_NAME="podrun_$(date +%H%M%S)"

echo "== pod run =="
echo "   commit:   $SHA ($BRANCH)"
echo "   pod:      $HOST:$PORT"
echo "   checkout: $POD_DIR   job: $JOB_NAME"
if [ -n "$SCRIPT" ]; then
    echo "   script:   $SCRIPT ${CMD[*]:-}"
else
    echo "   command:  ${CMD[*]}"
fi

# 1) Publish the commit, then prepare the pod worktree (idempotent).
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
    mkdir -p $POD_DIR/.podprobes
    echo PREPARED $SHA
" >/dev/null
PREP_OUT="$("$POD_JOB" wait "prep_$JOB_NAME" --follow 2>&1 || true)"
printf '%s\n' "$PREP_OUT" | grep -E "PREPARED|finished" || true
if ! printf '%s\n' "$PREP_OUT" | grep -q "PREPARED"; then
    echo "error: could not prepare the pod checkout, see the output above" >&2
    exit 1
fi

# 2) Copy local probe files next to the checkout.
if [ -n "$SCRIPT" ]; then
    REMOTE_SCRIPT="$(basename "$SCRIPT")"
    scp "${SCP_OPTS[@]}" "$SCRIPT" "root@$HOST:$POD_DIR/.podprobes/$REMOTE_SCRIPT"
    if [ ${#CMD[@]} -gt 0 ]; then
        CMD=("$PYTHON" ".podprobes/$REMOTE_SCRIPT" "${CMD[@]}")
    else
        CMD=("$PYTHON" ".podprobes/$REMOTE_SCRIPT")
    fi
fi
for entry in "${EXTRA_FILES[@]+"${EXTRA_FILES[@]}"}"; do
    local_path="${entry%%:*}"
    remote_name="${entry#*:}"
    [ "$remote_name" = "$entry" ] && remote_name="$(basename "$local_path")"
    [ -f "$local_path" ] || { echo "error: no such file: $local_path" >&2; exit 2; }
    scp "${SCP_OPTS[@]}" "$local_path" "root@$HOST:$POD_DIR/.podprobes/$remote_name"
done

# 3) Run the command as a pod job; the job's exit code is the command's.
ENV_PREFIX="PYTHONPATH=. PYTHONUNBUFFERED=1"
[ -n "$MUJOCO_GL_VALUE" ] && ENV_PREFIX="$ENV_PREFIX MUJOCO_GL=$MUJOCO_GL_VALUE"
for pair in "${ENV_PAIRS[@]+"${ENV_PAIRS[@]}"}"; do
    ENV_PREFIX="$ENV_PREFIX $pair"
done
QUOTED=""
for token in "${CMD[@]}"; do QUOTED+=" $(printf '%q' "$token")"; done
"$POD_JOB" start "$JOB_NAME" -- bash -lc "
    set +e
    cd $POD_DIR
    $ENV_PREFIX$QUOTED
    POD_RUN_EXIT=\$?
    echo POD_RUN_EXIT=\$POD_RUN_EXIT
    exit \$POD_RUN_EXIT
"

if [ "$NO_WAIT" -eq 1 ]; then
    echo "   started (not waiting): scripts/ops/pod_job.sh wait $JOB_NAME --follow"
    exit 0
fi

# 4) Stream until the pod records `finished`; pod_job.sh reconnects on SSH drops.
#    `wait` itself returns 0 for any finished job, so the job's real exit code is
#    parsed from the final `JOB <name> <status> exit=<code>` line.
set +e
WAIT_OUT="$("$POD_JOB" wait "$JOB_NAME" --follow 2>&1)"
WRAPPER_STATUS=$?
set -e
printf '%s\n' "$WAIT_OUT" | grep -v '^JOB prep_' | tail -n 40
MARKER="$(printf '%s\n' "$WAIT_OUT" | grep -E "^POD_RUN_EXIT=[0-9]+$" | tail -n 1)"
if [ -n "$MARKER" ]; then
    exit "${MARKER#POD_RUN_EXIT=}"
fi
FINAL_LINE="$(printf '%s\n' "$WAIT_OUT" | grep -E "^JOB $JOB_NAME " | tail -n 1)"
if printf '%s' "$FINAL_LINE" | grep -q "finished exit="; then
    exit "$(printf '%s' "$FINAL_LINE" | sed -E 's/.*exit=([0-9]+).*/\1/')"
fi
[ "$WRAPPER_STATUS" -ne 0 ] && exit "$WRAPPER_STATUS"
echo "error: pod job $JOB_NAME did not report a clean finish" >&2
exit 1
