# HANDOVER — передача стейта (2026-11-29 ~23:50 MSK)

Для следующего агента-руководителя (прораба). Читай вместе с `AGENTS.md`, `PLAN.md` (раздел
«Открытые issues после предзащиты»), `docs/results-arm-skill-e1.md`.

## Роль

Ты — прораб: сам задачи НЕ выполняешь, только ставишь агентам (`subagent`), ревьюишь,
коммитишь (коммиты строго `type: msg`, хук добавит префикс ветки; без атрибуции). Пользователь
сказал: «решения принимай сам, выдай мне готовый результат». Все вопросы — только если реально
блокирует.

## Инфраструктура

- **Под (RunPod A40):** `ssh -i ~/.ssh/runpod_gpu -o IdentitiesOnly=yes -o StrictHostKeyChecking=no
  -o UserKnownHostsFile=/dev/null -p 22179 root@194.68.245.206`. Порт меняется при каждом
  рестарте (спросить у пользователя из RunPod Connect → SSH).
  - Репо `/root/callosum` (клон GitHub, main `82ac147` + scp-синк WIP), venv `/root/.callosum/venv`
    (torch 2.11 cu128, mujoco 4.0.1, mujoco_warp 4.0.1, warp 1.19, mani_skill 3.0.1), EGL-паки
    установлены. `runs` → симлинк на `/workspace/callosum-runs` (network volume, там все чекпоинты).
  - **Все длинные команды на поде — только через `POD_PORT=22179 scripts/ops/pod_job.sh
    start NAME -- cmd` + `wait`/`wait-file`** (правило в AGENTS.md, без sleep; wait переподключается
    при обрывах SSH). Статусы/логи: `/workspace/callosum-jobs/`.
  - Network volume: `/workspace/callosum-transfer-2026-11-21` (полный срез: bundle, чекпоинты,
    результаты, MANIFEST.md) + новые артефакты в `callosum-runs/`.
- **Локально (мак):** только ruff/pytest/чтение. Никаких симуляций (перегрев). `.venv/bin/python`.

## Git

- Ветка `step/2.4-wrench-cube`, HEAD `d9c2884`. **PR #1–#6 влиты в main** (main = `82ac147`,
  включая docs PR #6 со списком открытых issues). CI зелёный.
- **Незакоммиченный WIP в рабочем дереве** — работа двух агентов (см. ниже), тесты
  `pytest -q` = 801 passed / 28 skipped, ruff чист. Файлы: `skills_bijepa.py` (Bi-JEPA для
  skill-линии), `train_skills_bc.py` (+446 строк, `--use-bijepa`), `trainer.py` (+308),
  flip-фиксы `skills_runtime.py` (+210), `trace_flip_drift.py`, тесты. **Закоммитить после
  отчётов агентов** (обязателен ревью + тесты).

## Что происходит прямо сейчас (СРОК — под работает до ~00:45 MSK 30.11)

Два агента работают (упали без отчёта → перезапущены 23:10, сейчас активны):

1. **bijepa-finish** — E1-абляция Bi-JEPA, план "U": 6 прогонов seeds 1–2 × {none, oracle, pred}
   идут на поде (`/workspace/callosum-jobs/skills_e1_*_s[12].log`, в eval-фазе, ~10 мин).
   Seed 0 готов: **none 0.781 / oracle 0.781 / pred 0.797** (64 эп., honest per-episode reset).
   Пробы Bi-JEPA (seed 0): next-partner-primitive из латента holder 0.955 (own 0.917, oracle
   0.938), rotator 0.921 (own 0.901, oracle 0.955); anticipation AUC 0.97–1.0. После завершения
   агент должен: агрегировать 3×3, написать `docs/results-arm-bijepa-e1.md`.
   **ВАЖНО (пользователь):** абляция шла на CPU-sim (ManiSkill); пользователь недоволен —
   велел проверить GPU-sim (`--sim-backend gpu`) parity+скорость и при возможности перегнать
   прогон на GPU. Флип-трейсы уже на GPU.
2. **sexy-finish** — flip-drift для плана "R": R-гейт поднят с 0.00 до **0.50** (10 envs, 320
   decisions, `/workspace/callosum-jobs/gate-r.log`); провалы: часть envs куб падает (z→9-10),
   часть недо-дотягивание. Агент чинит (re-seat/дотягивание flip-home), цель ≥0.8, затем полный
   `R U R' U'` conductor + демо `demo_sexy_move_conductor.mp4` (куб целиком виден!).

## Состояние демо (после фикса от cube-visual, коммит `d9c2884`)

- `demo/arms_face_turn/demo_arms_learned_turn.mp4` — learned BC, 90°, SUCCESS, 14 с, куб виден
  (все 6 цветных граней, маркер поворота читается; программная пиксель-проверка прошла, глазами
  пользователь ещё не смотрел).
- `demo/bridge/bridge_wrench_to_skills.mp4` — мост reduced→arms, 19.7 с, аналогично.
- `demo/cube_wrench/`, `demo/coop/{cartpole,pendulum,toss}/` — финальные GPU-клипы (готово).

## Приоритеты пользователя (выбраны явно)

1. ✅ Фикс визуала куба в демо (закрыт `d9c2884`, требует взгляд пользователя).
2. Sexy move `R U R' U'` (в работе, агент 2).
3. Bi-JEPA на руках (в работе, агент 1) — **главный научный вопрос** диплома: везде пока
   отрицательный результат (predicted не бьёт none); честно фиксировать.

## Следующие шаги (по порядку)

1. Дождаться отчётов обоих агентов; если снова упали без отчёта — данные на поде в логах,
   поднять цифры самому (`grep "LEARNED eval" /workspace/callosum-jobs/skills_e1_*.log`).
2. Ревью WIP, `pytest -q` + ruff, закоммитить Bi-JEPA интеграцию + flip-фиксы.
3. GPU-sim проверка/перегон E1-абляции (см. выше) — приоритет пользователя.
4. Демо sexy move (если гейт прошёл), обновить `docs/results-arm-skill-e1.md` и README.
5. PR в main (логические блоки, как раньше: feat Bi-JEPA skills, fix flip, docs), CI зелёный → merge.
6. Обновить transfer-срез на volume (`/workspace/callosum-transfer-2026-11-21`, новые демо/JSON).
7. Под отключается ~00:45 — до этого успеть сохранить всё на volume; после — просить пользователя
   поднять под (порт сменится!).

## Ключевые правила (кратко)

- GPU-first: все прогоны на GPU; CPU — только parity/CI (ManiSkill-линия сейчас исключение,
  см. выше — пользователь требует исправить).
- Под-задачи через `pod_job.sh`, никакого sleep.
- Коммиты `type: msg`; docs русские, код английский; в main — только проверенное.
- Предзащита 14.12.2026 (~2 недели).
- read_image НЕ работает в этой сессии (glm-5.3 не поддерживает image input) — проверка демо
  только программная или глазами пользователя.
