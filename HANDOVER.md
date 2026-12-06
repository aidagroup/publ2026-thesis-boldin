# HANDOVER — состояние на 2026-12-06/07

Для следующего агента-руководителя. Читай вместе с `AGENTS.md`, `PLAN.md` (разделы
«Исследование-2» и «План отчёта НИР»), `docs/results-obs-delay.md`, `docs/results-docking.md`,
`docs/results-arm-flip-fix.md`, `docs/research-report.md`.

## Правила (кратко)

- Роль: прораб — планировать, ревьюить, коммитить; сложный дебаг/алгоритмы — главный поток.
- GPU-first: все прогоны — только на поде через `scripts/ops/pod_job.sh` (без sleep-циклов);
  на маке — ruff, pytest, чтение кода. Симуляции на маке не запускать.
- Коммиты `type: msg`, без атрибуции; docs русские, код/комментарии английские.
- Под: `POD_HOST`/`POD_PORT`/`POD_KEY` (пользователь выключил под 2026-12-06; после рестарта
  порт **сменится** — спросить у пользователя). На volume всё сохранено.

## Git

- Ветка `step/2.4-wrench-cube`, HEAD `b65fc05` (+ коммит с `probe_seat_descent.py`).
  `main` = `5962e7c` (PR #1–#7 влиты); step-ветка впереди на цикл исследования-2.
- Незакоммичено: `callosum/experiments/arm/cube_visual.py` (WIP-заготовка визуала куба),
  `docs/figures/` (PNG отчёта и результатов).
- Тесты: **898 passed / 29 skipped**; ruff check/format чисты.

## Что сделано в цикле 2026-12-06 (исследование-2)

### A. Задержка наблюдения — главный положительный результат

- Реализовано: `--obs-delay-steps K` (0..8), весь вектор наблюдения задерживается на `K`
  control steps (1 шаг = 0.04 с); CPU-петля и GPU-бэкенд дают паритет, `K=0` поведенчески
  идентичен прежнему; старые чекпоинты совместимы. Файлы: `coop_tasks/{logic,base,env_gpu,config}`,
  `cube_wrench/ppo_config.py`, `callosum/common/obs_delay.py`, драйвер
  `scripts/experiments/cube_wrench/run_obs_delay_sweep.sh`, сводка
  `scripts/analysis/summarize_obs_delay.py`, рисунок `scripts/analysis/plot_obs_delay_gap.py`.
- Результат (held-out 128×3, 3 сида): cartpole `K=0` gap −0.048 → **`K=2` gap +0.364**
  (none 0.273 против oracle 0.636); `K=1` −0.088; `K=3` +0.078 (режим рушится у всех).
  toss: `K=0` −0.043, `K=2` −0.007, `K=4` −0.088 — баллистика остаётся реактивно достаточной.
- Bi-JEPA `predicted` хуже `none` во всех ячейках; `history_len=4` на K=2 дал 0.144 против
  0.113 при `h=1` — история не спасает. Полный отчёт: `docs/results-obs-delay.md`,
  `docs/figures/fig_obs_delay.png`, секция 4.4 отчёта НИР.

### B. Стыковка (Docking-v0) — два варианта, второй положительный по H2

- Реализовано: аналитическая 2D-среда на чистом torch (`callosum/experiments/docking/`),
  `--task docking` в тренере, свой eval, 82 теста. Вариант 1 (скорость партнёра видна,
  `K=2`): none 0.883 / oracle 0.669 / predicted 0.227 — реактивно достаточно.
- Вариант 2 (`--no-docking-observe-partner-velocity`, наблюдение 11/17 полей, predicted с
  `--history-len 4`): none **0.411±0.253** / oracle **0.896±0.072** / predicted 0.092±0.025 →
  **`oracle−none = +0.485`**. Значит, намерение читалось из одного кадра, а не задача проста;
  Bi-JEPA разрыв не закрывает (−0.319). Отчёт `docs/results-docking.md`, секция 4.5 и
  таблица 9 отчёта НИР.

### C. Руки — заблокировано на R-гейте 0.60

- На новом поде поднят ManiSkill: conda-forge `mesalib`/`vulkan-tools` через micromamba,
  рецепт в `docs/setup.md` (lavapipe); `trace_flip_drift.py` снова работает.
- R-гейт (10 env, 320 решений, seed 0): **0.60** (было 0.70 на trace6) — цель ≥0.8 не взята.
- Разложение провала: flip roll даёт +3 см; seat оставляет куб на ~6–7 см (рука не
  дожимает под нагрузкой — лимит wrist-pitch), release роняет его и добавляет 5–7 см.
- **Диагностика seat (2026-12-06):** по прогону `probe_seat_descent.py` (10 env) root cause —
  unroll-нога не успевает довернуть кисть с +90° к 0, а descend строит цель по ТЕКУЩЕЙ
  (вертикальной) ориентации и снова командует +90°, блокируя кисть; куб остаётся на 6–7 см.
  Фикс «descend на горизонтальную позу» проверен: гейт **0.50** против 0.60, откачен.
  Субшаговый трейс (`--watch-env`) показал: команда кисти постоянна (−0.008), а фактический угол
  ползёт ~0.024 рад/100 субшагов — wrist-roll **застревает под нагрузкой** куба, а не из-за
  перепланирования. Планерный фикс не поможет; варианты: (а) опустить куб на стол и разгрузить
  кисть, потом довернуть; (б) поднять лимит момента сустава (осознанно); (в) переделать флип
  без ухода кисти на 90°. Детали — `docs/results-arm-flip-fix.md`.
- Попытка фикса: повтор seat-пути с ослабленным допуском ориентации (`SEAT_ANGLE_TOL`,
  25°) — гейт **не изменился**; значит, дело не в допуске IK, а в динамике/лимите.
- Новый диагностический скрипт `scripts/experiments/arm/probe_seat_descent.py` (на поде
  **не проверялся**): печатает по env и стадиям (`flip done`, `lower`, `release`) высоту куба,
  дрейф, значение wrist-pitch и запас до лимита. С него начинать следующий заход по C.

### Отчёт НИР

- 30 с., 4 рис., 9 табл., DOCX+PDF в `docs/`.
- Титул заполнен (02.04.01 «Математика и компьютерные науки», «Машинное обучение (ML)»);
  аннотация исправлена под факты; добавлены 4.4 (задержка), 4.5 (стыковка, оба варианта),
  4.6, заключение, А.10, строки E4/E5 в матрицу Б.1.
- Оформление: ГОСТ-поля/шрифты/интервалы, подписи «Таблица N – …» над таблицей и
  «Рисунок N – …» под рисунком, единый стандарт: **«–» — тире, «-» — только дефис**
  (в PDF 0 «—», 0 « - »); диапазоны «0.98–0.99», «150–200». СОДЕРЖАНИЕ сверено со
  страницами (2, 3, 4, 5, 6, 6, 10, 12, 15, 21, 23, 26, 30).
- Языковые правки по замечаниям: «каждый робот должен сам выбирать действие», «Каждый видит
  только своё наблюдение», «коэффициент усиления привода», «изложена в работах [1, 2]»,
  «изучали Фёрстер и др. [13] и Сухбаатар и др. [14]», «Левин и др. [20], Андричович и др.
  [21] и Пенг и др. [22]», убраны «Отчёт устроен так…» и вводное «В работе используются
  такие термины», двоеточия перед перечислениями.
- Важно: в одной из правок DOCX терял все рисунки (остались только в медиапакете) —
  восстановлены и проверены постранично; при следующих правках проверять `inline_shapes`.

## Под и артефакты

- Под (до выключения): A40, `194.68.245.220:22046`, repo `/root/callosum`, venv
  `/root/.callosum/venv` (torch 2.11+cu128, mujoco 4.0.1, mujoco-warp 4.0.1, mani_skill 3.0.1).
- Volume `/workspace`: `callosum-runs/` (чекпоинты `obsdelay_*`, `docking_novel_*`, `skills_*`,
  `coop_*`, BC), `callosum-results/` (сводки eval), `callosum-jobs/` (jobctl + логи),
  `callosum-handover-2026-11-29/final` (артефакты прошлого цикла).
- Для ManiSkill нужны (после рестарта):
  `LD_LIBRARY_PATH=/root/.callosum/vklib VK_ICD_FILENAMES=/root/.callosum/mesa/share/vulkan/icd.d/lvp_icd.x86_64.json`.
- Все прогоны шли через `scripts/ops/pod_job.sh start/wait/logs`.

## Следующие шаги (по приоритету)

1. **C, R-гейт 0.60 → 0.8**: на поде запустить `probe_seat_descent.py --num-envs 10
   --decisions 320` и по таблице определить: seat-путь выполним, но wrist-pitch упирается в
   лимит под нагрузкой, или seat не вызывается. Затем фикс (варианты: дос ash-прижим другой
   позой кисти, отдельный `press` после release, смена высоты seat) и повторный гейт.
   После ≥0.8 — conductor-демо полного `R U R' U'`, затем BC-learned sexy move.
2. **Bi-JEPA на многоходовом плане** — там, где предсказанию есть что предсказывать.
3. **Bi-JEPA в режиме задержки**: почему латент не даёт преимущества (h=1 и h=4 оба хуже
   `none`). В тренер добавлен `--bijepa-freeze-after N` (0 = не замораживать; после N апдейтов
   энкодер/предиктор замораживаются, политика продолжает получать `ẑ`). Гипотеза: мешает
   дрейф признака. Команда для пода (3 сида, cartpole K=2, predicted):
   `--partner-mode none --use-bijepa --history-len 4 --obs-delay-steps 2 --bijepa-freeze-after 100`
   (и вариант 200); метрика — `predicted−none` после eval 128×3. Если не помогает — следующий
   кандидат: предобучение энкодера на BC-роллаутах с заморозкой с первого шага.
4. Опционально: docking при `K=3/5`, шум наблюдений; cartpole `K=1` уже посчитан.

## Команды-напоминания

```bash
# под: подключение и окружение
export POD_HOST=<host> POD_PORT=<port> POD_KEY=~/.ssh/runpod_gpu
scripts/ops/pod_job.sh install
# задержка наблюдения
KS="2" bash scripts/experiments/cube_wrench/run_obs_delay_sweep.sh grid
KS="1 2 3 4" bash scripts/experiments/cube_wrench/run_obs_delay_sweep.sh eval
bash scripts/experiments/cube_wrench/run_obs_delay_sweep.sh summary
# стыковка (оба варианта)
KS="2" bash scripts/experiments/docking/run_docking_grid.sh all
KS="2" bash scripts/experiments/docking/run_docking_novel_grid.sh all
# руки (обёртка сама выставляет Vulkan/lavapipe)
bash scripts/experiments/arm/run_gate.sh gate 10 320   # текущий R-гейт
bash scripts/experiments/arm/run_gate.sh seat 10 320   # диагностика seat
bash scripts/experiments/arm/run_gate.sh plan "R U R' U'" 600
```
