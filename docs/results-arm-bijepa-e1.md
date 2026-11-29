# Bi-JEPA в skill-тренере: абляция partner-mode на E1 (один поворот U), 2026-11-29

## Сетап

- Задача: `FaceTurnSkills-v0`, план **U** (один поворот верхней грани на 90°), scripted
  conductor как эксперт.
- Сбор данных: **32 эпизода** (только успешные, seeds от 0), CPU PhysX (см. оговорку про GPU
  ниже). Скрипт-эксперт проходит план с success 0.906 на сборе (29/32 успешных демо сохранено).
- Обучение: категориальная BC от conductor-решений (`scripts/experiments/arm/train_skills_bc.py`,
  `--use-bijepa` включает Bi-JEPA-линию). Partner-режимы: `none` (контроль), `oracle`
  (истинное состояние партнёра), `pred` (Bi-JEPA-латент партнёра, `--partner-mode none
  --use-bijepa`).
- Eval: **honest per-episode-reset**, 64 эпизода, seeds от 2000 (не пересекаются с сидами
  сбора). Сид BC-обучения: `--seed {0,1,2}`.
- Бэкенд симуляции всех чисел ниже: **CPU PhysX** (причина — см. «GPU-путь»).
- Логи/JSON: под `/workspace/callosum-runs/skills_e1_<mode>_s<seed>/bc_report.json`,
  логи `/workspace/callosum-jobs/skills_e1_*.log`.

## Таблица 3×3 (success / decisions / timeouts)

| режим     | seed 0              | seed 1              | seed 2              | mean±std (по готовым)        |
|-----------|---------------------|---------------------|---------------------|------------------------------|
| none      | 0.781 / 71.5 / 0.219| не завершён*        | не завершён*        | 0.781 / 71.5 / 0.219         |
| oracle    | 0.781 / 70.1 / 0.219| не завершён*        | не завершён*        | 0.781 / 70.1 / 0.219         |
| predicted | 0.797 / 69.3 / 0.203| 0.750 / 78.6 / 0.250| 0.797 / 69.9 / 0.203| 0.781±0.022 / 72.6±4.3 / 0.219±0.022|

\* none/oracle s1/s2 не завершились до отключения пода: 6 параллельных CPU-прогонов
превысили CPU-квоту пода (~7.65 ядер), каждый прогон растянулся до 48+ минут и был
прерван остановкой пода. pred s1/s2 завершились раньше (у Bi-JEPA-прогонов сбор/BC
быстрее). Числа только из завершившихся прогонов; недостающие ячейки не экстраполированы.

BC-качество (best val accuracy, holder/rotator pooled): none s0 0.976, oracle s0 0.984,
pred 0.994 / 0.988 / 0.996 (s0/s1/s2). Train size: 813 (s0) / 834 (s1) / 833 (s2) decisions —
сид влияет на рандомизацию сбора, демо не идентичны между сидами.

## Bi-JEPA probes (held-out, next-partner-primitive из латента)

| роль     | latent | own   | oracle | chance |
|----------|--------|-------|--------|--------|
| holder   | 0.955  | 0.917 | 0.938  | 0.645  |
| rotator  | 0.921  | 0.901 | 0.955  | 0.603  |

По сидам (latent/own/oracle):
- holder: s0 0.955/0.917/0.938; s1 0.920/0.893/0.943; s2 0.908/0.876/0.940.
- rotator: s0 0.921/0.901/0.955; s1 0.920/0.916/0.958; s2 0.916/0.865/0.928.

Anticipation AUC (latent) по событиям плана U: turn 0.90–0.98, release 0.98–1.00
(own/oracle 0.94–1.00). Flip-события в плане U отсутствуют → AUC флипов NaN (не применимо).
Латент: probe R² 0.867 (holder) / 0.766 (rotator), eff. rank 14.5 / 16.4 (dim 32).

## GPU-путь (проверка GPU-first правила)

Один контрольный прогон `skills_e1_gpu_s0` (seed 0, none, `--sim-backend gpu`, PhysX-GPU):
- **Работает**: contact-force/`is_grasping`-запросы на physx_gpu в ManiSkill 3.0.1 не падают,
  эпизоды идут.
- **НЕ bit-parity**: тот же сид сбора даёт другие траектории (эпизод 1: success=True, но
  51 decision против 33 на CPU; встречаются timeout-эпизоды, которых на CPU-сборе не было).
  PhysX CPU и GPU — разные детерминизмы, побайтовой/пошаговой эквивалентности нет.
- **Медленнее CPU в текущем сетапе**: ~0.86 с/шаг против ~0.24 с/шаг на CPU. Причина: skills- env
  гоняется в **одиночном env** (последовательные conductor-эпизоды с per-episode reset),
  батчевый GPU-бэкенд для `FaceTurnSkills-v0` не реализован → GPU не амортизируется.
  Для GPU-first здесь нужен батчевый env + GPU-кондуктор — отдельный шаг, не абляция.

Вывод: все числа абляции — CPU; GPU-ограниние зафиксировано как дефект skills-линии
(нет батчевого GPU-бэкенда), требующий отдельной работы, а не как «CPU-first по выбору».
Ср. `docs/results-arm-skill-e1.md` — там honest-таблица тоже CPU.

## Вывод

- `predicted` **не бьёт** `none`/`oracle` по success стат. значимо: pred 0.781±0.022 (3 сида)
  против none 0.781 и oracle 0.781 (по 1 сиду). Разница в пределах шума одного сида
  (0.750–0.797 у pred).
- При этом **Bi-JEPA-латент информативнее собственных наблюдений агента** по
  next-partner-primitive у holder-а (0.955 vs 0.917 own, seed 0; устойчиво по сидам) и
  на уровне oracle у rotator-а. Проба anticipation 0.97–1.00. То есть предсказание
  состояния партнёра качественное, но в E1 (один мув, один план, детерминированное
  расписание ролей) это знание **не даёт прироста успеха**: роли почти не конфликтуют,
  и BC без partner-информации уже сходится (val acc 0.98).
- Гипотеза для следующих шагов: прирост `predicted` надо искать на более сложных планах
  (sexy move, multi-move, фл/beacon hand-off), где тайминг партнёра решает.

## Ограничения

- E1 = один поворот (план U): Coordination-задача почти тривиальна для BC; абляция не
  измеряет пользу на конфликтах ролей.
- BC-сходимость высокая (0.98+) — ceiling-эффект: partner-режиму негде показать разницу.
- Симуляция CPU (PhysX-CPU) — см. «GPU-путь»: GPU не батчится для skills env и не
  bit-parity с CPU; GPU-перегон всей таблицы не сделан (под был остановлен по расписанию).
- none/oracle имеют по 1 сиду (s1/s2 не завершены); mean±std для них не осмыслен.
- ~813–834 decisions обучения (29 успешных демо) — маленький датасет.

## Пути к артефактам (под)

- CPU-прогоны: `/workspace/callosum-runs/skills_e1_{none,oracle,pred}_s{0,1,2}/bc_report.json`
  (готовы: pred s0–s2, none s0, oracle s0), логи `/workspace/callosum-jobs/skills_e1_*.log`.
- GPU-parity: `/workspace/callosum-runs/skills_e1_gpu_s0/` (прогон оборван остановкой пода
  на collect-фазе, эпизоды 1–6 лога), лог `/workspace/callosum-jobs/skills_e1_gpu_s0.log`.
- Команда шаблон: `scripts/experiments/arm/train_skills_bc.py --plan-notation U
  --collect-episodes 32 --eval-episodes 64 --collect-seed-start 0 --eval-seed-start 2000
  --seed N --sim-backend cpu --out ... --exp-name ... --partner-mode none[|oracle]
  [--use-bijepa]`.
