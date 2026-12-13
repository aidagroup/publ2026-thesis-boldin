# Канал статусов под→агент (без sleep-поллинга)

Проблема: под — отдельная машина, push-уведомлений от неё нет; агент либо спит в цикле, либо
тратит раунды на `sleep && ssh`. Решение — **durable status channel** из двух частей:

- **на поде**: `scripts/ops/jobctl.py` — запускает задачу detached, пишет
  `/workspace/callosum-jobs/<job>.state.json` (status/pid/exit/timestamps), лог
  `/workspace/callosum-jobs/<job>.log` и строку в `events.jsonl`; watchdog фиксирует завершение.
- **на маке**: `scripts/ops/pod_job.sh` — тонкая SSH-обёртка; `wait` держит один поток и
  возвращается ровно по событию `finished`, опционально стримит лог (`--follow`).

## Как пользоваться

```bash
# 0) один раз после поднятия пода: скопировать jobctl
scripts/ops/pod_job.sh install

# 1) запустить задачу на поде (detached, переживает обрыв SSH)
scripts/ops/pod_job.sh start tess-occl-250 -- \
  /root/.callosum/venv/bin/python -m callosum.experiments.cube_wrench.train \
  --task toss --backend warp --device cuda --num-envs 256 --total-updates 250 \
  --partner-mode none --exp-name gpu_occ_toss_none_s0_250

# 2) статус — один SSH round-trip, без циклов
scripts/ops/pod_job.sh status tess-occl-250

# 3) ждать завершения и стримить лог; запускать как DSH background job
scripts/ops/pod_job.sh wait tess-occl-250 --follow
```

`wait` — блокирующий вызов: DSH сам уведомит о завершении фонового job'а, когда задача
закончится. Никаких `sleep` в агенте: максимум один фоновый процесс на ожидание.

Для задач, запущенных не через `jobctl` (например, старый grid-скрипт), есть ожидание по маркеру:

```bash
scripts/ops/pod_job.sh wait-file /root/gpu_toss_phys_grid.log --pattern GPU_PHYS_DONE
```

## Детали

- Состояние и логи лежат на network volume (`/workspace/callosum-jobs`), поэтому переживают
  перезапуск контейнера; `jobctl status` покажет их и после рестарта.
- `jobctl` не требует установки зависимостей (stdlib Python 3).
- `start` выставляет `WRENCH_TORCH_THREADS/OMP/MKL=1` по умолчанию (как у GPU-first прогонов).
- `wait --timeout N` возвращает управление, если задача не уложилась в N секунд.
- Переменные подключения: `POD_HOST`, `POD_PORT`, `POD_KEY` (по умолчанию текущий A40-под).

## Правило для субагентов

Все агенты (и главный поток) запускают длинные команды на поде **только** через
`scripts/ops/pod_job.sh`: `start` → `wait`/`wait-file` (фоновый DSH job, уведомление по
`finished`). Никаких `sleep`-циклов и ручных опросов: `wait` сам переподключается при обрывах
SSH, состояние и логи лежат на volume. Для коротких проверок — `status`/`logs` (один SSH).

## Universal runner: tests and probes on the pod (streamed, no polling)

`scripts/ops/pod_run.sh` runs **anything** on the pod from the local HEAD and streams
the output live; it pushes the branch, checks the commit out as an isolated git
worktree (`/workspace/callosum-test`, so a running session's tree is never touched),
copies local probe files, starts a pod job and blocks on `pod_job.sh wait --follow`.
The script's exit code is the command's real exit code (a log marker is used because
the pod job watchdog cannot capture a detached process' code).

```bash
scripts/ops/pod_run.sh -- python -c "import mujoco; print(mujoco.__version__)"
scripts/ops/pod_run.sh --egl -- python scripts/experiments/bicube/smoke_e1.py --episodes 4
scripts/ops/pod_run.sh --script /tmp/probe.py -- --diag /tmp/out      # local probe
scripts/ops/pod_run.sh --file /tmp/data.json -- python -c "print(open('data.json').read())"
scripts/ops/pod_run.sh --commit HEAD~1 -- python -m pytest tests/experiments/bicube -q
```

Options: `--commit`, `--dir`, `--job`, `--python`, `--script`, `--file`, `--env`,
`--egl`, `--no-push`, `--no-wait`, `--status NAME`; everything after `--` goes to the
remote command or probe script.

`scripts/ops/pod_pytest.sh` is the pytest shortcut on top of it:

```bash
scripts/ops/pod_pytest.sh                              # whole suite
scripts/ops/pod_pytest.sh tests/experiments/bicube     # one directory
scripts/ops/pod_pytest.sh --egl tests/experiments/bicube
scripts/ops/pod_pytest.sh --commit HEAD~1 -- tests -q
```

## Pod lifecycle from the dev machine (RunPod API)

`scripts/ops/pod_ctl.py` controls the RunPod pod itself (the working REST base is
`https://api.runpod.io/v2`; `rest.runpod.io` does not resolve here). The key is read
from `$RUNPOD_API_KEY` or `~/.runpod_api_key` (mode 600) and never echoed;
`POD_ID` defaults to the current A40 pod.

```bash
scripts/ops/pod_ctl.py status      # state, cost/hr, uptime, GPU, SSH endpoint
scripts/ops/pod_ctl.py list        # all pods on the account
scripts/ops/pod_ctl.py start       # start a stopped pod and wait for RUNNING
scripts/ops/pod_ctl.py restart     # restart (kills running jobs; volume persists)
scripts/ops/pod_ctl.py stop        # stop (billing stops; volume persists)
scripts/ops/pod_ctl.py endpoint    # print "<host> <port>" for SSH
scripts/ops/pod_ctl.py gpus        # GPU types and prices
```

The pod ID is `miu56crwst55ag` (name `pod_2026-12-12-migration`, EU-SE-1, A40 50 GB,
$0.59/h); the SSH endpoint is printed by `status`/`endpoint` (the public port can
change after a restart).
