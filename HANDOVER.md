# HANDOVER — фиксация стейта (2026-11-30 ~01:00 MSK)

Для следующего агента-руководителя (прораба). Читай вместе с `AGENTS.md`, `PLAN.md`
(раздел «Открытые issues после предзащиты»), `docs/results-arm-bijepa-e1.md`,
`docs/results-arm-flip-fix.md`, `docs/results-arm-skill-e1.md`.

## Роль

Ты — прораб: сам задачи НЕ выполняешь, только ставишь агентам (`subagent`), ревьюишь,
коммитишь (`type: msg`, без атрибуции). Пользователь: «решения принимай сам».

## Состояние git (на момент фиксации)

- Ветка `step/2.4-wrench-cube`, HEAD `7582b0e` (merge origin/main). **main = `5962e7c`**,
  PR #1–#7 влиты, CI зелёный.
- Рабочее дерево **чистое** (все WIP-агентские изменения закоммичены: Bi-JEPA skill-интеграция,
  flip-фиксы, отчёты, PLAN/HANDOVER).
- Тесты: `pytest -q` = 801 passed / 28 skipped; ruff check/format чисто.

## Результаты цикла (PR #7, в main)

1. **Bi-JEPA на skill-уровне (issue #3)** — `predicted` больше не zero-stub:
   `skills_bijepa.py` + интеграция в `trainer.py`/`train_skills_bc.py`, пробы, чекпоинты.
   - E1-абляция (plan U, honest eval 64 эп., CPU PhysX): none 0.781 / oracle 0.781 /
     **predicted 0.781±0.022** (0.797/0.750/0.797) → по success прироста нет.
   - Пробы: next-partner-primitive из латента holder **0.955** (own 0.917, oracle 0.938,
     chance 0.645), rotator 0.921 (own 0.901, oracle 0.955, chance 0.603); AUC 0.90–1.00.
   - GPU-path: `--sim-backend gpu` работает (contact/is_grasping живы), НО не bit-parity
     (51 vs 33 decisions) и ~3.5× медленнее CPU (нет батчевого GPU-бэкенда для ManiSkill
     skills-env) → все числа честно CPU, ограничение задокументировано.
   - Отчёт: `docs/results-arm-bijepa-e1.md`.
2. **Flip-макрос / sexy move (issue #2)** — фиксы: `wait` держит позу (был «свободной рукой»),
   drag-overshoot, seat-press, IK-reach кламп спавна (`cube_home_x_max=0.033`), retrace roll.
   - **R-гейт: 0.70** (10 envs, GPU; было 0.00→0.50). Полный `R U R' U'` не сходится →
     **sexy move остаётся BLOCKED**, демо не рендерилось.
   - Отчёт: `docs/results-arm-flip-fix.md`; инструменты `trace_flip_drift.py`,
     `probe_holder_reach.py`.
3. **Визуал куба в демо (issue #1) — НЕ ЗАКРЫТ.** Пользователь: в
   `demo/arms_face_turn/demo_arms_learned_turn.mp4` куб выглядит сломанным, «цвета не двигаются
   вместе с гранями». Причина: физический multi-face куб — 6 перекрывающихся full-face slab'ов,
   слой вращается в своей плоскости (квадрат симметричен) → поворот не читается, цвета не
   циклируются как у кубика Рубика.
   - **Эталон пользователя:** `demo/arms_face_turn/scripted_expert/demo_arms_face_turn.mp4`
     (FaceTurn-v0, scripted expert): pulled-back камера, обе руки целиком, куб по центру —
     красный корпус + жёлтая верхняя грань + бирюзовая полоса; HUD: step/phase/face angle/
     body drift/holder clamps/rotator clamps; заголовок.
   - Агент `cube-visual-2` был запущен и перенаправлен на этот стиль (core + active layer +
     полоса, остальные slabs скрыть, HUD как эталон). **Работа не завершена — остановлена по
     команде пользователя.**

## Под (RunPod A40)

- Порт **22179** (меняется при рестарте; спросить у пользователя). На момент фиксации под
  ещё жив, но работа остановлена; venv/repo на месте (`/root/callosum`, `/root/.callosum/venv`,
  mani_skill 3.0.1, EGL).
- **Все долгие команды — только через `POD_PORT=22179 scripts/ops/pod_job.sh start NAME -- cmd`
  + `wait`, без sleep.**
- Volume: `/workspace/callosum-transfer-2026-11-21` (полный срез) и
  `/workspace/callosum-handover-2026-11-29/final` (66 МБ: логи Bi-JEPA абляции, GPU-parity,
  gate-трейсы, probe-reach, BC-чекпоинты, README). Артефакты Bi-JEPA/флипов сохранены и после
  остановки пода.
- Незавершённые прогоны (оборваны): none/oracle seeds 1–2 абляции, полный GPU-прогон, R-гейт
  trace7 (был 0.70 на trace6), рендер нового визуала куба.

## Следующие шаги (по приоритету)

1. **Демо-визуал куба под эталон** (issue #1, приоритет пользователя): core + активная плита +
   бирюзовая полоса, остальные slabs скрыть; pulled-back камера как в scripted_expert; HUD как
   в эталоне. Перерендерить `demo/arms_face_turn/demo_arms_learned_turn.mp4` (learned BC, plan U,
   чекпоинт `runs/skills_bc_U/bc.pt`) и правую панель bridge. Проверка: кадры start/mid/success —
   куб читается, поворот виден; сравнение с эталоном. Требует под.
2. Sexy move (issue #2): R-гейт 0.70 → ≥0.8 (остаток: досаживание куба при wrist-pitch саге +
   смахивание при retreat/release), затем полный `R U R' U'` conductor + демо, затем BC-learned
   sexy move (multi-move — где Bi-JEPA должна проявиться).
3. Bi-JEPA на multi-move: перемерить абляцию none/oracle/predicted на `R U R' U'` (E1 упирается
   в BC-ceiling, предсказанию негде проявиться).
4. Честно обновить docs/PLAN по итогам.

## Правила

- GPU-first (CPU — только parity/CI/ManiSkill-исключение, задокументировано);
- под-задачи через `pod_job.sh`, никакого sleep;
- коммиты `type: msg`; docs русские, код английский; в main — только проверенное;
- предзащита 14.12.2026;
- read_image работает (deepseek-flash) — визуальная проверка демо обязательна.

## Дополнение к фиксации (остановлено по команде пользователя)

Последний агент (`cube-visual-2`) был остановлен; он ничего не запускал и не коммитил,
но оставил **WIP-файл** `callosum/experiments/arm/cube_visual.py` (155 строк, untracked,
ничего его не импортирует, тестов нет): pure-Python render-only геометрия «эталонного»
кубика — body/plate/bar в frame активной грани, `visual_boxes`, `face_frame_quaternion`,
`ease_toward`, цвета. Полезная заготовка для переделки демо под эталон; можно использовать
или удалить.

### Findings из эталонного демо (важно для фикса визуала)

- **Камера эталона:** eye `(0.46, -0.46, 0.36)`, target `(0, 0, 0)`, fov `0.85`, 640×480,
  15 fps; визуал: красный корпус + жёлтая верхняя плита + бирюзовая полоса; HUD снизу-слева:
  `step`, `phase`, `face angle: X/90`, `body drift`, `holder clamps body | rotator clamps face`;
  SUCCESS справа-снизу.
- **Root cause нечитаемого поворота глубже, чем симметрия slab'ов:** в старом learned-клипе
  физический U-слой **свободно крутится** (JSON `final_raw_accumulated_angle_deg: 5158°`;
  кадр на 8 с: `active layer: 794.0 deg -> target 90.0 deg`) — план «завершается», когда
  накопленный угол случайно проходит 90°. Поэтому визуальную плиту нельзя позить от raw qpos:
  её надо вести от progress плана (rate-limited ease к committed target).
- Старая learned-камера была слишком близко (`0.26,-0.29,0.19`, fov 0.75) и обрезала руки —
  в эталоне руки видны целиком.
