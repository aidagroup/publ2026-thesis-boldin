# PLAN.md

Рабочий план. Утверждён: **2026-11-21** (раунды гриллинга 1–5). Предзащита: **2026-12-14**.
Актуальная дорожная карта: `openspec/project.md`; историческое пошаговое ТЗ: `docs/implementation-plan.md` (архив).

## Решение 2026-11-21 (после разбора бенчмарков и гриллинга)

- **Главная линия к предзащите — reduced-модель `CubeWrench-v0` (MuJoCo, не ManiSkill):** изолированный куб «core + активный слой на шарнире», два децентрализованных агента прикладывают **непрерывные 6D-моменты**: holder — стабилизирующий к ядру, rotator — крутящий к слою. Руки SO-ARM101 в предзащиту не входят.
- **Arms-линия замораживается** (`FaceTurnSkills`, `_multi_face_cube`, conductor и т.д. на ветке `step/2.3-skill-level-marl` не меняются) — это **весенний мост**: те же профили моментов будут реализовываться скриптовыми примитивами рук (`hold`/`turn`), интерфейс сохраняется.
- **Handover-задача отложена** (fallback/весна): по аудиту она M–L (IK-досягаемость между двумя руками, два захвата одного блока, физика release-before-grasp, переделка obs-контракта) — это тот же класс риска, что уже съел время на кубе.
- **Бенчмарки:** ManiSkill `TwoRobotPickCube-v1` / `TwoRobotStackCube-v1` — опциональный in-stack reference (не сейчас); RoboFactory — весна, для сравнимости с CLS-DP/CARE; VMAS-прокси (`joint_passage`, `wheel`, `transport`) — только если разрыв `oracle−none` окажется слабым.
- **Prior art обновляется сейчас** (docs-only): LatentToM (CoRL 2025), CLS-DP (IROS 2026), CARE (2026), MA-JEPA (2026), коллизия имени «BiJEPA» (SSL, arXiv 2603.00049). Заявляемая ниша сужается: state-only, ablation `none/oracle/predicted`, reduced-model + arms bridge — а не «первый JEPA-teammate».
- **`mujoco_cube` — только визуал**: это puzzle-state модель (27 тел; 6 центральных на hinge-актуаторах, 20 рёбер/углов на ball-джойнтах), механизма поворота слоя в ней нет. Визуальные меши можно взять для демо, механизм строим сами.

## Научный вопрос предзащиты

Показываем в reduced-модели: два агента с приватными наблюдениями и без связи **координируют моменты** (ни один в одиночку не может одновременно повернуть слой и удержать ядро), а **Bi-JEPA (`predicted`) закрывает часть разрыва `oracle−none`** по успеху/времени. Формализация из `openspec/project.md` сохраняется: (1) неаддитивная командная награда, (2) приватная случайность партнёра, (3) неполная наблюдаемость партнёра.

Допущения (проговариваются в тексте): моторика в reduced-модели — непрерывные моменты (учится и стабилизация); руки и примитивы — отдельный, весенний уровень; планирование (последовательность ходов) не обучается.

## Среда `CubeWrench-v0`

- **MJCF** `callosum/experiments/cube_wrench/assets/cube_wrench.xml`: core — свободное тело, box 5.7 см, масса ~0.2 кг; активный слой — дочернее тело на hinge `[0, 90°]` с трением/демпфированием; `<compiler angle="radian">`, `timestep=0.005`, `integrator=implicitfast`, без гравитации (куб «парит»).
- **Шаг управления** = 8–10 физических подшагов (0.04–0.05 с); эпизод 300–400 шагов управления (решение — в конфиге).
- **Действие агента**: 6D-wrench (force + torque), нормализованный в `[-1,1]`, масштабируется лимитом; holder применяет к core, rotator — к layer (`xfrc_applied`).
- **Наблюдение агента**: свой wrench и лимиты, свои приватные параметры (латентность/жёсткость/сlip), состояние куба (поза/скорости ядра, угол/скорость слоя), цель (90°), доля времени эпизода. Данные партнёра — только по режиму.
- **Награда (командная)**: `+1` за успех, `−0.01` за шаг; опциональный shaping «прогресс угла» — только в конфиге, включается по результатам первых прогонов.
- **Успех**: `|angle − 90°| ≤ 0.05 рад`, дрейф ядра ≤ 1 см и ≤ 0.1 рад, скорости ≈ 0. **Провал**: дрейф > 5 см или |yaw| > 0.5 рад.
- **Приватная случайность/сбои (per-agent, в конфиге):** латентность и жёсткость holder'а, лимит момента, slip-события (кратковременная потеря момента); gain/латентность/лимит rotator'а, трение слоя; общие задержки старта и импульсные возмущения.
- **Неаддитивность:** угол слоя меняется только моментом rotator'а; без стабилизации holder'ом реакция уводит ядро (дрейф → провал); holder один не меняет угол. Успех — конъюнкция, оба нужны в окне времени.

## Режимы партнёра

- `none` — контроль: только своё наблюдение.
- `oracle` — привилегированная информация о партнёре (его текущий wrench и приватные параметры) — верхняя граница.
- `predicted` — Bi-JEPA: латент своего наблюдения → предсказанный латент партнёра `ẑ_j` → вход политики; aux-лосс в латенте (EMA-target, stop-grad), `callosum/common/bijepa.py` из `step/3.1-bijepa-module`.
- `predicted-direct` — дешёвый baseline: регрессор текущего wrench партнёра из своего наблюдения (если останется время; иначе весна).

## План работ (ветка `step/2.4-wrench-cube` от `step/2.3-skill-level-marl`)

### 0. Каркас (главный поток + implementer)
- Extra `sandbox = ["mujoco"]` в `pyproject.toml`, `uv lock`, проверка `import mujoco` (macOS 4.0.1 уже проверен).
- Новый пакет `callosum/experiments/cube_wrench/` (env, assets), `callosum/experiments/cube_wrench/config.py`, `scripts/experiments/cube_wrench/smoke_wrench_cube.py`.
- Чистая логика `callosum/experiments/cube_wrench/logic.py` (без mujoco/torch): раскладка obs, видимость партнёра, сэмплер рандомизации, success/reward — юнит-тесты на маке.
- openspec change `add-wrench-cube-reduced-model` (proposal/design/tasks; specs — при стабилизации).
- Критерий: `uv run ruff check .`, `uv run pytest -q` зелёные; `import callosum.experiments.cube_wrench.logic` на маке.

### 1. Среда MVP + скриптовый oracle-контроллер
- MJCF + `WrenchCubeEnv` (Gymnasium API: `reset(seed)`, `step({a,b})`, dict obs/action, info).
- Скриптовый oracle-контроллер (для валидации среды и верхней границы): holder стабилизирует, rotator P-D-моментом доводит слой до 90°.
- `scripts/experiments/cube_wrench/smoke_wrench_cube.py --envs 2 --episodes 5 --controller oracle` (локально, 1–2 env): печатает успех, угол, дрейф, число шагов.
- **Гейт G1:** oracle ≥ 0.95 на ≥ 256 эпизодах (RunPod) и стабильный поворот на локальных 1–2 env; без него дальше не идём.

### 2. Тренер непрерывного IPPO (none/oracle)
- `callosum/experiments/cube_wrench/train.py`: две независимые гауссовы политики (переиспользовать `callosum/common/ppo_core.py`: `ActorCritic`, GAE, clipped update), MuJoCo-векторизация циклом по envs (измерить throughput; при необходимости process pool), TensorBoard, чекпоинты, resume.
- Конфиг `callosum/experiments/cube_wrench/ppo_config.py`; `callosum/experiments/cube_wrench/eval.py` поверх `callosum/common/metrics.py` (success, угол, дрейф, время; `cross_play`/`recovery` — позже).
- **Гейт G2:** `oracle` ≥ 0.9 и разрыв `oracle−none` ≥ 0.3 (абсолютный) после подбора рандомизации; иначе усилить рандомизацию, а не двигаться дальше.

### 3. Интеграция Bi-JEPA (`predicted`)
- Влить модуль из `step/3.1-bijepa-module`: `callosum/common/bijepa.py`, `callosum/common/bijepa_config.py`, `tests/test_bijepa.py` (чистый torch).
- В тренере: энкодер своего наблюдения, предиктор латента партнёра, EMA-target, aux-лосс; `ẑ_j` — вход политики; лог `latent_stats` (std/effective rank).
- `predicted-direct`: регрессор текущего wrench партнёра (опционально, после базовой тройки).
- **Гейт G3 (2026-12-05):** если к этой дате `predicted` не даёт измеримого результата — предзащита идёт с `none/oracle` + прогрессом предсказания; не жертвуем остальными пунктами.

### 4. Абляция и метрики
- ≥3 сида × `none/oracle/predicted`, одинаковые бюджеты; метрики: success rate, угол (град.), дрейф (мм/рад), время до успеха, бесполезные действия/сбои, закрытая доля разрыва `(S_pred−S_none)/(S_oracle−S_none)`.
- Сводка: JSON + TensorBoard + таблица mean ± разброс; конфиги и сиды в репозитории.
- **Гейт G4 (2026-12-10):** все числа и графики готовы, прогоны воспроизводимы по командам из отчёта.

### 5. Демо и документы
- MuJoCo-рендер демо (локально; на RunPod — опционально): стабильный поворот, «момент помощи» (rotator без holder'а → дрейф/провал), slip и восстановление.
- Обновить `README.md`, `openspec/project.md`, `docs/thesis/02-related-work.md` (prior art), `docs/thesis/03–04` (reduced-модель и протокол), `docs/cloud-gpu.md` (команды MuJoCo-прогонов).
- Материал предзащиты: постановка, ablation-таблица, демо, план весеннего моста на руки.

## Статус (2026-11-21, итог дня)

- **Сделано:** reduced-среда `CubeWrench-v0` (CPU + GPU `mujoco_warp` с CUDA graph), скриптовый oracle, continuous IPPO (2 агента), Bi-JEPA `predicted` (aux-лосс + проба), eval-harness с исправленным held-out протоколом, демо-рендер (EGL), 518 локальных тестов + 12 GPU/parity/determinism-тестов. Всё запушено в `step/2.4-wrench-cube`.
- **G1 пройден:** oracle 0.96–0.99 на 256 эпизодах; `rotator-only` 0.0 (дрейф 29.8° > 28.6° — неаддитивность).
- **Главный результат (честный, held-out 128 эп. × 3 сида):** default — none 1.000, oracle 0.901 (0.990/0.992/0.721), predicted 0.932; harsh — oracle 0.969 (стабильно), none 0.839 (0.977/0.810/0.729), **gap +0.130** на 2/3 сидов. **Асимптотического разрыва нет**; привилегированная информация даёт скорость обучения (0.5/0.8/0.9: u166/246/272 у oracle vs 198/262/288 у none) и устойчивость к приватной случайности, но не потолок.
- **Bi-JEPA `predicted` в текущей реализации не обгоняет `none`** (default 0.932 vs 1.000; sweep aux/history: лучший 0.716, u150 0.19 vs none 0.30). Это отрицательный промежуточный результат, честно зафиксирован; план улучшения — aux-warmup, предобучение энкодера/предиктора, horizon>1, сравнение с `predicted-direct`/реконструктивным baseline, применение в harsh/occluded-режиме.
- **Демо:** обученные децентрализованные политики (none/oracle/predicted) реально решают задачу — `demo/demo_policy_vs_oracle.mp4`, `demo/demo_preview.gif`, стиллы; скриптовая пара oracle vs rotator-only — «момент помощи».
- **Дальше (после предзащиты):** улучшить Bi-JEPA по плану выше; сравнение с реконструктивным/дистилляционным teammate-моделированием; внешние бенчмарки (RoboFactory/TwoRobot); весенний arms-мост (профили моментов → примитивы SO-ARM101).

## Hidden-partner regime (2026-11-21, следующая итерация)

Простые coop-задачи оказались «реактивно достаточными»: партнёр виден через общий объект, и
Bi-JEPA `predicted` не даёт выигрыша (см. `docs/results-coop-suite.md`). Чтобы проверить метод
там, где партнёр **реально скрыт**, добавляем:

### Физика ракеток toss: реальная динамика (2026-11-21, требование пользователя)
- Планшетные ракетки больше не MOCAP: динамические rigid body на slide(x,z)+hinge(tilt) с
  actuators, массами и ограниченными силами; **включены контакты ракетка–ракетка и
  ракетка–мяч**, поэтому ракетки не могут проходить друг через друга.
- Action по-прежнему normalized `(dx,dz,dtheta)` → цель серво (позиция/тильт) с теми же
  speed/tilt-пределами и рандомизацией gain/limit/latency; PD-серво с ограниченной силой,
  без телепорта суставов. Pass-правило (partner-half + min interval 4 + floor margin +
  failure priority) и успех/награда сохраняются.
- CPU (`toss_catch.py`) и GPU (`env_gpu.py`) должны давать parity; тесты на отсутствие
  пересечения ракеток и детерминизм; oracle sanity ≥0.8. После этого — переобучение всех
  toss-чекпоинтов и перерендер демо.

**Статус 2026-11-21 (локально, под недоступен):** реализовано.
- `assets/toss_catch.xml`: две динамические плиты (0.6×0.6×0.06 м, 0.8 кг) на slide(x)+slide(z)+
  hinge(y), 6 `<position>`-сервоприводов с ограниченными силами (`kp/kv`, forcerange); контакты
  мяч↔плита (soft, рандомизируются на reset) и плита↔плита (отдельные жёсткие collision-shells,
  `contype/conaffinity`), MOCAP удалён (`nmocap=0`).
- `toss_catch.py`: команда `(dx,dz,dtheta)` двигает ЦЕЛЬ серво (накопление на target, не на
  измеренной позе → серво держит плиту, саг ~1 мм), 3 servo-target'а на сторону, контактный
  учёт pass'ов сохранён; добавлен модуль `paddle_model.py` (чистая геометрия/проекция целей:
  target-пара раздвигается, если плиты загоняют друг друга; SAT-диагностика перекрытия).
  Ready-поза: `pad_start_z 0.30 → 0.22`, `_READY_X_OFFSET=0.22` (`|x|=0.27`, зазор плит 6.7 см).
- `env_gpu.py`: ctrl-моторы per world (`data.ctrl`), те же target/проекция/контакты, CUDA graph
  без mocap-банков; pass-счётчик и pad-контакты через warp-ядра; диагностика `pad_min_gap/
  pad_penetration/pad_contact_steps` в terminal info.
- `oracle.py`: планирование в target-space, `reach_margin 0.10→0.02`, `catch_clearance 0.10→0.08`,
  антиципация по `|vx|==0` (устраняет физический размах плиты из-за flip-flop цели).
- Локальные проверки (CPU 256 эп., мак): oracle **0.891**, only-left **0.012**, max
  `pad_penetration == 0`, min SAT-gap 0.27 м; `pytest` (кроме чужого occlusion-теста) и ruff чисты.
- **Не проверено (нужен под):** GPU parity CPU↔GPU (zero/oracle), детерминизм GPU, throughput,
  smoke/обучение 3 режима × 3 сида × 250 апдейтов, eval 128 × 3 базы; + перерендер демо.

### OccludedToss-v0 (быстрый эксперимент)
- Новый режим `occlusion="partner"` для `TossCatch-v0`: каждый агент видит **свою** ракетку, мяч,
  свои параметры/действие/цель/время, но **не видит ракетку партнёра** (её позу/скорость/тильт).
  Партнёрский блок остаётся только в `oracle` (privилегированная верхняя граница).
- `none` — скрытый партнёр; `predicted` (Bi-JEPA) должен восстановить латент партнёра из истории
  собственных наблюдений/действий; гейт: `predicted > none` на раннем фиксированном бюджете.
- Реализация: флаг в `TossConfig`/CLI, маска в `logic.build_observation` (pure), зеркально в
  `env_gpu.CoopBatchGPU`, parity CPU↔GPU, тесты на отсутствие утечки партнёрских полей.
- Протокол: GPU-only (`--backend warp`), 3 режима × 3 сида, **250 и 500 апдейтов** (проверка
  сходимости/асимптотики), eval 128 эпизодов × 3 held-out базы.

**Статус 2026-11-21 (локально, под недоступен):** реализовано, GPU-прогонов ещё не было.
- `logic.py`: `OCCLUSION_MODES`, `CoopTaskSpec.shared_field_owners` (мяч — оба, `*_pad_*` — свой),
  `shared_fields_for`/`shared_field_indices`, `obs_fields`/`obs_size`/`build_observation`/
  `task_obs_size` с `occlusion`; `"none"` байт-в-байт прежний layout. Ширины: toss 26→20 (`none`),
  36→30 (`oracle`); partner-блок oracle НЕ маскируется (верхняя граница).
- `config.py`: `TossConfig.occlusion: "none"|"partner"` (валидация), `coop_obs_size(..., occlusion)`.
- `base.py`: CPU-env читает вариант из конфига, маска в obs, `info["occlusion_partner"]`.
- `env_gpu.py` (toss-physical): та же маска в батчевой сборке (`shared_field_indices` на роль,
  per-role валидация `observation_blocks`), `occlusion_partner` в terminal info.
- `__init__.py`: зарегистрирован `TossCatchOccluded-v0` (`make_occluded_toss_env`).
- Тренер: `WrenchPPOConfig.occlusion` (`--occlusion` только для `--task toss`), `env_obs_size`/
  `coop_env_config`/`check_checkpoint_compat` учитывают вариант; eval пишет `occlusion` в JSON;
  parity-скрипт и `smoke_coop.py` получили `--occlusion`.
- Локальные проверки: `pytest -q` **729 passed, 27 skipped**; ruff/format чисты; тесты
  `test_toss_occlusion_logic.py` (pure+CPU env, 24) и `test_toss_occlusion_trainer.py` (9) —
  утечки партнёрской ракетки нет, CPU env/vec-env дают masked-obs, checkpoint-compat по варианту.
- **Не проверено (нужен под):** GPU parity CPU↔GPU под occlusion (zero/oracle), детерминизм,
  обучение 3 режима × 3 сида × {250,500} апдейтов, eval 128 × 3 базы, разрыв `oracle−none` /
  `predicted−none`.

### Docking-v0 (кандидат на новый эксперимент, спека)
- Два «космических корабля» (chaser/target) в 2D/3D с ньютоновской динамикой и дискретными
 /непрерывными thrusters; target имеет приватную цель/манёвр (например, желаемый порт стыковки
  и скрытый боковой импульс), chaser видит только собственное состояние + зашумлённую/задержанную
  относительную позицию.
- Успех: относительная позиция/скорость/ориентация в допусках одновременно; провал — дрейф/контакт
  вне допусков. Награда: успех +2, шаг −0.001, провал −2, potential по дистанции/скорости.
- Bi-JEPA: `predicted` латент партнёра должен кодировать его намерение (цель/манёвр); `oracle` даёт
  полное состояние партнёра. Ожидание: `predicted` > `none` при скрытой цели.
- Реализация: чистый torch-векторизованный аналитический env (GPU-only, без MuJoCo) + IPPO;
  протокол как у suite (3 режима × 3 сида, held-out eval, demo-рендер 2D/3D).
- Это следующий шаг после OccludedToss: сначала проверить механизм на существующей задаче, потом
  вкладываться в новую физику.

## GPU-first rule (2026-11-21)

Все экспериментальные прогоны (обучение, held-out eval, демо-рендер) идут **только на GPU**:
`callosum_warp`-бэкенд (`mujoco_warp`+CUDA, CUDA graph), по умолчанию для всех задач.
CPU — только для unit/parity-тестов, CI и коротких 1–2 env smoke; CPU-обучение задачи считается
дефектом реализации. Причина: на поде квота ~7.65 CPU-ядер, CPU-прогоны длятся часами, тогда как
GPU даёт 10–50× и позволяет параллельные симуляции.

## Two-robot task suite (решение 2026-11-21, после предзащитной линии)

Пользователь хочет набор **простых задач, где два робота выполняют одну задачу** (раскачивание маятника, перекидывание мяча/куба). Решение: reduced MuJoCo suite из 3 задач на общем харнессе (2 агента, общий reward, held-out eval, oracle-контроллер), чтобы не хоронить всё в одном кубе и получить несколько независимых измерений координации.

| Задача | Ось координации | Физика | Сложность |
| --- | --- | --- | --- |
| `CartPoleCoop-v0` | стабилизация общего неустойчивого объекта; силы агентов однонаправленные (L→вправо, R→влево), чтобы один не мог всё | тележка на рельсе + шест (2 DOF), ветровые импульсы, лимиты сил | S |
| `PendulumPump-v0` | фаза/тайминг: двое по очереди качают маятник до целевой амплитуды | маятник на шарнире, силы/моменты ограничены, случайное демпфирование | S–M |
| `TossCatch-v0` | антиципация намерения партнёра: один бросает, другой ловит и возвращает N передач | мяч (rigid body) + две «ракетки»/губки, скрытый импульс броска и латентность | M |

Архитектура: новый пакет `callosum/experiments/coop_tasks/` (base env + MJCF + per-task configs), общий `callosum/experiments/coop_tasks/logic.py` (obs/visibility/success/reward/randomization, pure logic, mac-тесты), интеграция в тренер через `--task {cube,cartpole,pendulum,toss}` (по умолчанию cube, старый путь не меняется), `scripts/experiments/coop_tasks/smoke_coop.py`/eval. GPU-бэкенд `mujoco_warp` сделан для всех трёх задач (`coop_tasks/env_gpu.py`, см. блок ниже) и на Linux+CUDA является дефолтом для suite; CPU-петля остаётся для parity/CI/мака. Приоритет реализации: харнесс + cart-pole + pendulum, затем toss&catch. Критерий качества задачи: на раннем фиксированном бюджете измеримый `oracle−none` (иначе задача реактивно тривиальна — урок куба).

**Статус прогонов (2026-11-21, под A40, GPU `mujoco_warp`, CPU только для пилота/parity):** все три задачи реализованы и обучаются. Pendulum: 400 апдейтов × 3 сида × {none,oracle,predicted} — обучение сходится (train eval ~1.0). Cart-pole: 400 апдейтов мало (~0.44), дотренирован до **1200** (none/oracle ×3 сида + predicted ×3, train eval 0.78–1.0). Toss: 400 апдейтов × {oracle,none ×2 сида, predicted ×1} (contact-rich, ~530 sps/процесс). Дальше: held-out eval 128 эп. × 3 набора сидов по всем чекпоинтам, демо-клипы (render.py) и отчёт `docs/results-coop-suite.md`. Из-за квоты CPU прогоны идут батчами ≤7 процессов; старые цифры 25–34 sps были из переподписки 27 процессов.

**Статус харнесса и задач (2026-11-21, реализовано локально, под не запускался):**
- **Сделано:** `callosum/experiments/coop_tasks/` (`base.CoopTaskEnv`, `CartPoleCoop-v0`, `PendulumPump-v0`, скриптовые oracle), `callosum/experiments/coop_tasks/logic.py`, `callosum/experiments/coop_tasks/config.py`, MJCF-ассеты, `callosum/experiments/coop_tasks/vec_env.py`, `--task` в `WrenchPPOConfig`/тренере (`cube` — дефолт, старый путь не изменён; Bi-JEPA `predicted` работает через ширину obs из env), `scripts/experiments/coop_tasks/smoke_coop.py`, `callosum/experiments/coop_tasks/eval.py`, `tests/test_coop_logic.py` + `tests/test_coop_envs.py`. `toss&catch` — следующий агент.
- **Локальные проверки:** smoke `oracle` — cartpole success 1.00 / only-left 0.00 (mean 89 шагов), pendulum oracle 1.00 / only-left 0.00 (mean 116 шагов), gap +1.00; `pytest -q` 595 passed, 5 skipped; cube-путь не тронут: `smoke_wrench_cube` oracle 1.0, rotator-only 0.0 (дрейф 29.8° > 28.6°); реальные trainer-пробы 2 env × 1 update для `none`/`oracle`/`predicted`.
- **Не проверено (сервер):** обучение до сходимости и разрыв `oracle−none` на 256 env × ≥3 сида; throughput `_vec_coop`. Команды — в отчёте шага.
- **Отступления (осознанные):** oracle cart-pole — LQR-стейт-фидбек + Smith-predictor задержки (чистый PD неустойчив при латентности до 0.3 с); PendulumPump: target 65° (а не 60°), damping 0.11–0.15 — так only-left стабильно не добирает амплитуду, а oracle добирает; бюджет/награда — в `configs/coop_tasks.py`.

**TossCatch-v0 (2026-11-21, реализовано локально, под не запускался):**
- **Сделано:** `callosum/experiments/coop_tasks/toss_catch.py` (`TossCatch-v0`), `assets/toss_catch.xml` (мяч — свободное тело, две наклонные position-controlled «ракетки» на mocap-телах, физический контакт), per-episode `TossRandomization`/`TossEpisodeRandomization` (скрытый импульс броска + задержка релиза + упругость/трение контакта + латентность/стартовые задержки), `TossOracle` (баллистическая интерцепция с компенсацией латентности + оценка упругости по наблюдённым отскокам), регистрация `TossCatch-v0`, `--task toss` в `WrenchPPOConfig`/тренере/eval/smoke, `coop_obs_size`=26/36 (`none`/`oracle`), `coop_action_size`=3, тесты `test_toss_logic.py` (+ `test_coop_envs.py` toss-ветки).
- **Локальные проверки:** smoke `--task toss --controller oracle --envs 2 --episodes 10` — oracle 0.90, only-left 0.00, gap +0.90 (PASS); random ≈ 0.0–0.1; `pytest -q` 639 passed, 5 skipped; ruff чистый. Oracle-параметры подобраны на 24–30 сидах (0.9); остаточные провалы — низкий третий приём при затухании отскока.
- **Не проверено (сервер):** обучение `--task toss` до сходимости и разрыв `oracle−none` (256 env × ≥3 сида), throughput `_vec_coop` на toss; серверный smoke.
- **Отступления (осознанные):** ракетки — кинематические mocap-тела (предел жёсткого position-серво), поза интерполируется по физическим субшагам (без телепорта); скорость ракетки 9 м/с и латентность 0.04–0.16 с (иначе полёт 0.5–0.8 с не оставляет времени на интерцепцию при ограниченной скорости); N=3 оставлено (N=2 не помогал — узкое место первый приём); наклон 44° — компромисс между возвратом по x и подбросом по z.


### GPU-бэкенд coop suite (2026-11-21, реализовано и проверено на поде)

- **Сделано:** `callosum/experiments/coop_tasks/env_gpu.py` (`CoopBatchGPU`, `scripts/experiments/coop_tasks/bench_coop_gpu.py`, `check_coop_gpu_parity.py`) — батчевый `mujoco_warp`-бэкенд всех трёх задач. All `nworld` миров в одной Warp `Model`/`Data`; control step (latency-очереди, start-delay, односторонняя активация, `control_every=8` физических substeps, наблюдения, награда, success/failure, авто-reset) — тензорная алгебра на GPU; CUDA graph на control step. `toss` — контактная физика: свободный мяч + две MOCAP-ракетки, позы интерполируются по substeps через pose/quat-банк, контакты мяч-ракетка детектируются per-substep warp-ядрами (счётчик передач — как в CPU `_on_substep`); per-world `dof_damping` (cartpole/pendulum) и `geom_solref`/`geom_friction` (toss). Наблюдения/награда/правила — из `logic.py` (не дублируются), seed-поток авто-reset тот же, что у `VecCoopEnv`.
- **Интеграция:** `--backend warp` в `train.py` (+ `--task`); `--backend` по умолчанию для suite — `warp` на Linux+CUDA (`ppo_config.default_backend`: cube по-прежнему cpu, coop — warp, при отсутствии CUDA — понятный warning и CPU); `coop_tasks/eval.py` — батчевый GPU-eval (`--backend warp --num-envs`); чекпоинты/resume/device — как у cube.
- **Parity (под, A40):** 8/8 прогонов PASS: `cartpole`/`pendulum` (zero/oracle) qpos ≤ 3e-7…1.6e-6, obs ≤ 8e-7…4e-6, reward ≤ 7e-7, finished-stats Δreturn ≤ 3e-7, 0 terminal-flag mismatches; `cartpole oracle` — с амплифицированным порогом (неустойчивый объект: 1.8e-4 за 120 шагов из-за роста float32-возмущения), `toss` zero/oracle — qpos ≤ 2.2e-6/1.8e-3, obs ≤ 3e-6/2.4e-3 (контакты). Детерминизм двух одинаковых инстансов — bit-identical (28 GPU-тестов на поде: `tests/experiments/coop_tasks/test_coop_gpu.py`).
- **Throughput (A40, control steps/s, warp vs CPU-петля на поде с 5 параллельными CPU-прогонами):** cartpole 52k/179k/449k vs 9.9k/10.9k/10.9k (256/1024/4096 миров) = **5×/16×/41×**; pendulum 104k/400k/1412k vs 14.3k/13.8k/13.2k = **7×/29×/107×**; toss 37k/117k/276k vs 662/649/681 = **56×/181×/405×**. (Тoss медленнее на мир — контактный солвер; CPU toss тоже самый медленный.)
- **Обучение (2 апдейта, 1024 env × 64 rollout):** cartpole 1.3–1.5 с/апдейт (49–53k sps), pendulum 1.2–2.9 с (55–61k), toss 4.9–5.3 с (12–14k); `latest.pt` пишется; GPU-eval на том же чекпоинте даёт ровно те же метрики, что CPU-eval (cartpole 0/16 успехов, 45.19 шагов; toss 0.188 success, 19.94 шагов). Оценка 1200 апдейтов на 1024 env: **cartpole ~28 мин, pendulum ~41 мин, toss ~100 мин** (CPU-прогоны — часы).
- **Ограничение:** контактный солвер warp (float32) редко даёт non-finite состояние на глубоком быстром ударе мяча о ракетку; env считает такой мир FAILED-эпизодом и авто-ресетит (`CoopBatchGPU.physics_failures`), NaN в политику не попадает. Контактные траектории toss чувствительны к float32 → порог parity для toss мягче.

## Открытые issues после предзащиты (2026-11-22, следующий цикл)

Фиксируем как известные проблемы; **сейчас не чиним**, берём в следующий слот.

1. **Визуал куба в arm-демо сломан (высокий приоритет).**
   `demo/arms_face_turn/demo_arms_learned_turn.mp4` и `demo/bridge/bridge_wrench_to_skills.mp4`:
   куба фактически не видно — в кадре «странная модель» вместо кубика Рубика. Причина — при
   полировке рендера скрыли неактивные slabs multi-face куба и оставили только ядро+активный
   слой с маркерами; close-up камера/скрытые грани дают нечитаемый объект. Нужно:
   восстановить вид куба (6 цветных граней, читаемая геометрия) и при этом сохранить
   читаемость 90°-поворота (маркер/полоса на активном слое, angle dial, фазы hold/turn);
   перерендерить learned-E1 и bridge-демо; проверить PNG через `read_image`, что куб явно
   виден и поворот читается. Скрипты: `scripts/experiments/arm/render_sexy_move_skills.py`,
   `scripts/experiments/arm/bridge_wrench_to_skills.py`.
2. **Sexy move `R U R' U'` заблокирован на post-flip drift.**
   `R` завершает поворот (90°, plan_index 1/1), но env success=False: drift **3.9 см** при
   `body_pos_tol=0.03` (при 0.05 — 5.6 см; уменьшение lift ломает флип). Полный план — 2/6
   мувов за 600 решений, 3 флипа. Нужно: довести hand-off/flip-home так, чтобы drift
   укладывался в допуск, затем conductor-демо sexy move, затем learned sexy move (BC/IPPO).
3. **Bi-JEPA на skill-level не подключён.**
   В skill-тренере `predicted` — zero-stub; partner-prediction пробы считались только с
   BC-роллаутов (own obs next-primitive 0.90/0.87, oracle 0.96/0.97; anticipation turn
   AUC 0.97–0.98), это **не** Bi-JEPA. Нужно: подключить предиктор в skill-тренер, провести
   честную абляцию none/oracle/predicted и next-primitive/probe-метрики.
4. **Learned E1: honest eval 0.719/64 эп.** (timeout 0.281, 36.8 решений в успешных);
   learned-демо — success, 90°, 37 решений. Для диплома желательно ≥0.85: больше
   демонстраций/эпох BC, seed-усреднение, возможно DAgger; honest eval на merged-коде.
5. **Финальный визуальный QA демо** (все задачи): куб/мяч/тележка/маятник видны, HUD
   GOAL/SUCCESS читается, длины 12–20 с, нет «сломанных» моделей; после фиксов 1 и 2
   перерендерить cube/coop/arm/bridge финальный набор.

## Compute

- **Локально (мак):** ruff, чистые unit-тесты, **1–2-средовые CPU-пробы MuJoCo** (короткие; тяжёлое — нет). MuJoCo 4.0.1 на macOS arm64 проверен.
- **RunPod GPU-под:** 256+ env обучение, абляция ≥3 сидов, рендер (если понадобится). Понадобится на шаге 2; попросить пользователя поднять под, команды — в отчёте шага.
- Чекпоинты/логи — на network volume; артефакты не коммитить.

## Риски и гейты

- **Непрерывный уровень действий** меняет формулировку диплома: в доках явно фиксируем, что reduced-модель — механизменная (wrench-level), а руки — весенний мост; научный вопрос (децентрализованная координация) сохраняется.
- **Слишком лёгкая среда:** с идеальной стабилизацией `none` может стать = `oracle`; лечится рандомизацией (лимиты, латентности, slip, трение) — гейт G2.
- **`predicted` к 14.12** — главный риск; гейт G3 с fallback-скоупом.
- **MuJoCo как второй стек:** отдельный extra `sandbox`, CI не ставит его; чистые тесты без mujoco; на сервере — обычный `uv sync --extra sandbox`.
- **Throughput:** измерять на RunPod; при нехватке — process pool / `mujoco_warp` (не раньше MVP).

## Открытые вопросы

- Точные масса/инерция/параметры шарнира и лимиты моментов — подобрать на G1/G2.
- Нормализация действий и нужность shaping-награды — по первым прогонам.
- `latent_dim`, `history_len`, коэффициент aux-лосса — по стабильности `latent_stats`.
- Число env/шагов на сид и бюджет RunPod — после замера throughput.
- Нужен ли рендер на сервере или достаточно локального видео.

## Standing rules

- Доки — на русском; код, комментарии, коммиты — на английском; коммит `type: msg`, без атрибуции.
- В `main` — только проверенное на сервере; push в step-ветку регулярно.
- Никаких симуляций/тренировок на маке, кроме разрешённых 1–2-средовых CPU-проб.
- Отчёты экспериментов: метрики + артефакты (логи/видео) на cloud-диске.


### Bi-JEPA на skill-уровне (issue #3, ветка step/2.4-wrench-cube, 2026-11-29)

Цель: заменить zero-stub `predicted`-режим арм-skill тренера настоящим Bi-JEPA (`callosum/common/bijepa.py`) и честно измерить абляцию `none`/`oracle`/`predicted` на E1.

- [x] `callosum/experiments/arm/skills_bijepa.py` — интеграционный слой: построение BiJEPA (obs-ширины = own-блоки ролей), `SkillsLatentBuilder` (катящиеся own-obs окна + ẑ_partner к входу политики), aux-лосс с целью «own-история → латент obs ПАРТНЁРА НА СЛЕДУЮЩЕМ решении» (EMA-target), сохранение/загрузка `bijepa_*.pt`, пробы (next-partner-primitive / AUC-anticipation / latent MSE-R² / latent_stats).
- [x] `ppo_config.py`: флаги `--use-bijepa`, `--latent-dim` (32), `--bijepa-history-len` (4), `--aux-coef`; валидация `use_bijepa → partner_mode=none`.
- [x] `trainer.py` (discrete-ветка): `--use-bijepa` — ẑ на входе CategoricalPolicy, буферы own-историй, aux-апдейт на каждой итерации, latent_stats+probe в TensorBoard, bijepa-состояние в чекпоинтах (`bijepa_latest.pt`/`bijepa_best.pt`), resume.
- [x] `train_skills_bc.py`: `--use-bijepa` — энкодер/предиктор обучаются aux-лоссом на BC-роллаутах (train-сплит эпизодов), политика получает [own, ẑ]; проб-метрики в отчёте.
- [x] Тесты `tests/experiments/arm/test_skills_bijepa.py`: ширины, маски без утечки oracle, aux-градиенты/EMA, checkpoint round-trip, конфиг-валидация.
- [x] Абляция на поде: E1 (plan U), 3 режима × 3 сида × ≥64 эп. честного eval + пробы Bi-JEPA.
- Результат: зафиксирован в `docs/results-arm-bijepa-e1.md`.

Решение по сходимости: IPPO на CPU PhysX зажат в 1 env (`clamp_envs_for_cpu_backend`) — обучение с нуля там неосуществимо за разумное время; рабочая линия E1 — BC (0.719/64 на main). Абляция идёт через BC-пайплайн (как разрешено заданием), IPPO-интеграция — кодом + smoke-проверкой.

### R-гейт и flip-drift фикс (2026-11-29, агент sexy-finish)

Цель: R success ≥0.8 на 10 envs (conductor, без инъекций), затем полный план R U R' U' и демо.

- [x] Диагностика по `trace_flip_drift.py` (gate-r-trace*.log на поде). Провалы двух типов:
  1. env1/7/8: подход держателя IK-парковался на краю спавн-бокса (x≥3.6 см) — захват закрывался на воздухе, 8 ретраев, капитуляция.
  2. env2/3: seat-`lower` (unroll) поднимал куб до 10–13 см и прижимал между паддами — release не открывался.
- [x] Фиксы в `skills_runtime.py`: loose angle_tol на sweep-этапе подхода держателя; расширение `_IK_SEED_NUDGES` (pitch/shoulder); кламп спавна `cube_home_x_max=0.033` (`skills_config.py`/`skills_env.py`); seat-unroll теперь РЕТРЕЙС записанной дельты roll флипа (`_roll_delta`), descend — live-relative press+drag; медленный retreat (`speed_scale=SEAT_SPEED`).
- [x] Проба достижимости `scripts/experiments/arm/probe_holder_reach.py`: 0.60 → 0.89 → (с клампом) ~1.0 по 100 envs.
- [~] R-гейт: 0.50 → 0.70 (trace6, seed 0, 10 envs, 320 решений; провалы: недосаженный куб + смахивание при retreat). trace7 (медленный retreat) — на проверке.
- [ ] Полный план R U R' U' и демо — не начаты (бюджет времени).

## План отчёта НИР: E1–E3 (утверждён 2026-12-06)

**Цель:** отчёт, доказывающий, что работа имеет смысл. Три независимых аргумента + честные ограничения; предзащита 2026-12-14.

### Аргументы
1. **Неаддитивность** — одна рука ~0, пара >> 0 (E2).
2. **Ценность партнёрского знания** — `oracle > none` под приватной случайностью (`gap +0.13`, harsh, 2/3 сидов) (E3).
3. **Bi-JEPA под скрытым партнёром** — `predicted` закрывает часть `oracle−none`, иначе латент информативен (probe), ограничение зафиксировано (G3) (E1).

### Артефакты
- `docs/research-report.md` — итоговый отчёт (рус., markdown): постановка → метод → E1–E3 → таблицы/графики → вывод + ограничения.
- `docs/results-occluded-toss.md` — E1; `docs/results-coop-suite.md` — E2; `docs/results-wrench-cube.md` — E3.
- Графики — `docs/figures/` (или рядом с результатами в `results_*`).

### Шаги
1. **Подготовка пода (после пересоздания).** SSH работает на `194.68.245.220:22046` (проверено 2026-12-06). Контейнер пуст: `git clone -b step/2.4-wrench-cube https://github.com/aidagroup/publ2026-thesis-boldin.git /root/callosum`, затем `bash scripts/ops/setup_server.sh --smoke`, затем `uv pip install --python /root/.callosum/venv/bin/python mujoco-warp==4.0.1` (если setup не поставил), `scripts/ops/pod_job.sh install`.
2. **E1 OccludedToss** (флагман): `--task toss --occlusion partner --backend warp --device cuda`; none/oracle/predicted × seeds 0,1,2; 250 updates (1024 env, rollout 64); predicted = `--partner-mode none --use-bijepa`. Eval: `python -m callosum.experiments.coop_tasks.eval --checkpoint runs/<name>/latest.pt --input-mode <mode> --backend warp --episodes 128 --seed <base> --out results_coop/<name>_base<base>.json`, базы 0/1e6/2e6. Сводка: `scripts/analysis/summarize_coop.py`.
3. **E2 Неаддитивность:** smoke-контроллеры `oracle` vs `only-left`/`rotator-only` по cube/cartpole/pendulum/toss (`scripts/experiments/*/smoke_*.py`), свести в таблицу.
4. **E3 Куб:** добрать недостающие ячейки (`harsh predicted`, seeds 0–2), eval 128×3 по всем ячейкам, кривые (`plot_wrench_curves.py`), сводка (`summarize_wrench_gpu.py`).
5. **Отчёт:** `docs/research-report.md` — 3 таблицы, ≥2 графика, ограничения, команды воспроизведения.
6. **Проверка:** локально `uv run ruff check .`, `uv run ruff format --check .`, `uv run pytest -q`; все числа — только GPU-под.

### Гейты
- E1: `oracle−none > 0` (иначе усилить occlusion/рандомизацию); `predicted−none` измерен; probe > chance.
- E2: каждая задача one-agent ≤ 0.1, пара ≥ 0.7.
- E3: все ячейки 3×3, gap, кривые.
- Отчёт: 3 таблицы, ≥2 графика, ограничения, воспроизводимые команды.

### Риски / открыто
- `predicted` не обгонит `none` → честный негативный результат (G3), отчёт с probe + ограничением.
- Под пересоздаётся: repo/venv на контейнерном диске теряются (volume `/workspace` жив) — повторный clone+setup.
- Бюджет E1: 250 vs 500 апдейтов — по первым кривым.

### Статус 2026-12-06 (все агенты закончили)
- T1–T5 `completed`. Под: `provision` упал только на Vulkan (ManiSkill не нужен для MuJoCo),
  `provision2` поставил `mujoco 4.0.1` + `mujoco-warp 4.0.1`, warp CUDA OK (A40).
- **E2:** неаддитивность — one-agent 0.000, пара 0.900–1.000 на четырёх задачах.
- **E3:** финальные чекпоинты — default none 1.000 / oracle 0.991 / predicted 0.931;
  harsh none 0.991 / oracle 0.969 / predicted 0.923; gap `oracle−none` = −0.009 / −0.023.
  Прежний «+0.13 на harsh» — артефакт промежуточных чекпоинтов, **отозван**.
- **E1:** none 0.994 / oracle 0.986 / predicted 0.985; gap −0.0078 / −0.0087; probe R² 0.79,
  eff. rank 24.2/32 — латент информативен, но задаче реактивно не нужен.
- **Отчёт:** `docs/Болдин-Илюхин Иван Трифонович_Отчёт НИР_3 сем.docx` (18 с.) + PDF;
  `docs/research-report.md` синхронизирован.
- **Открыто:** поля «Направление подготовки» / «Направленность (профиль)» на титуле;
  при желании — более жёсткий hidden-режим для положительного результата Bi-JEPA.

## Исследование-2: три линии (утверждено пользователем 2026-12-06)

Отчёт НИР закрыт, но главный научный вопрос остался без положительного ответа: во всех трёх
сетях `oracle − none` ≤ 0, т.е. задачи «реактивно достаточны» и Bi-JEPA нечего закрывать.
Пользователь выбрал три направления продолжения; порядок — по стоимости, линии независимы.

### A. Режим задержки наблюдения (первая линия, сейчас)

**Гипотеза.** «Реактивная достаточность» — следствие нулевой сенсорной задержки: общий объект
выдаёт эффект партнёра почти сразу. Если каждый агент получает наблюдение, задержанное на `K`
control steps (детерминированно, оба агента, все режимы), то текущее/будущее действие партнёра
становится невосстановимым из общего состояния — ровно та информация, которую даёт
привилегированный блок `oracle` и должен давать латент Bi-JEPA. `K` — единственный параметр;
это управляемый переход «реактивно достаточно → реально скрытый партнёр».

**Реализация (IMPLEMENT-задача):** поле `obs_delay_steps: int = 0` в конфигах трёх задач +
`coop_config(..., obs_delay_steps=)`; кольцевой буфер наблюдений на агента в CPU-петле
(`base.CoopTaskEnv`) и в батчевом GPU-бэкенде (`env_gpu.CoopBatchGPU`, по образцу очереди
латентности действий, вне CUDA-graph); `WrenchPPOConfig.obs_delay_steps` + CLI `--obs-delay-steps`
(только coop-задачи; в cube — ошибка), в сериализуемом конфиге чекпоинта, поэтому `eval.py`
подхватывает его автоматически; ширина obs не меняется (старые чекпоинты совместимы).
Семантика: `reset()` возвращает начальное наблюдение без задержки и заполняет им буфер;
`step()` возвращает наблюдение K шагов назад; после авто-ресета мира буфер этого мира
перезаполняется новым начальным наблюдением; `final_obs` не задерживается.

**Протокол (после имплементации):** пилот `K=2` на `cartpole` и `toss`, 3 режима × 3 сида,
256 env × 250–400 апдейтов, held-out eval 128 × 3 базы. Если `oracle − none ≥ 0.05` при
success ≥ 0.5 у обоих режимов — свип `K ∈ {0,1,2,3,4}` и кривые `gap(K)`; иначе `K=3,4` и/или
сочетание с occlusion. Гейт положительного результата Bi-JEPA: `predicted − none > 0` в той же
точке `K`, где `oracle − none > 0`.

**Файлы:** `callosum/experiments/coop_tasks/{logic,base,env_gpu,config,eval}.py`,
`callosum/experiments/cube_wrench/{ppo_config,train}.py`, `tests/experiments/coop_tasks/*`,
новый драйвер `scripts/experiments/cube_wrench/run_obs_delay_sweep.sh`, отчёт
`docs/results-obs-delay.md`.

**Риски:** при больших `K` падает success у всех режимов (разрыв не измерим) — лечится свипом
до первой точки коллапса; `predicted` может снова отстать — тогда фиксируем честно, что латент
не заменяет наблюдение партнёра при задержке, и это отрицательный результат линии.

### B. Docking-v0 — задача со скрытым намерением (вторая линия)

**Решение 2026-12-06 (после линии A).** Аналитический 2D-env на чистом torch (GPU-only, без
MuJoCo): два точечных корабля (a/b) с ограниченной тягой на плоскости; станция — диск в центре
(пролёт сквозь неё = провал) с 4 причалами на окружности радиуса 0.38. Каждому кораблю на
эпизод выдаётся **свой причал** (случайная перестановка из 4, значит чужой причал — один из
трёх и из своего не выводится); свой причал агент знает, чужой — нет. Наблюдение: своё p/v,
one-hot своего причала, p/v партнёра, время; `oracle` добавляет причал партнёра и его
применённое действие; `predicted` — латент Bi-JEPA из своей истории. Задержка наблюдения —
тот же `obs_delay_steps` (линия A), так что намерение партнёра надо выводить из его
устаревшего движения, а не видеть напрямую.

**Почему скрытое намерение важно:** траектория захода к своему причалу конфликтует с
траекторией партнёра (пересечение путей/коридора); зная его причал заранее, агент выбирает
неконфликтующий заход, а без этого вынужден реагировать по факту (при задержке — поздно).
**Почему Bi-JEPA может это выучить:** причал партнёра входит в его наблюдение, поэтому
aux-цель «латент obs партнёра» содержит one-hot причала; probe может прямо измерять
декодирование причала из `ẑ_j`.

**Успех:** оба корабля у своих причалов (позиция ≤ 0.05 м, скорость ≤ 0.05 м/с) одновременно
в пределах 120 control steps. **Провал:** столкновение кораблей (< 0.12 м), удар в станцию
(< 0.25 м), выход из арены (> 1.5 м). **Награда:** success +2, шаг −0.001, провал −2,
potential-shaping по расстоянию/скорости до своего причала.

**Файлы:** `callosum/experiments/docking/{logic,config,env,eval}.py`, `callosum/common/obs_delay.py`
(перенос чистого буфера из coop_tasks.logic с re-export, чтобы обе линии использовали один код),
`ppo_config.py`/`train.py` (`--task docking`), тесты `tests/experiments/docking/*`, драйвер
`scripts/experiments/docking/run_docking_grid.sh`, сводка `scripts/analysis/summarize_docking.py`,
отчёт `docs/results-docking.md`.

**Гейт:** `oracle − none > 0` при success ≥ 0.5 обоих режимов на K=2; `predicted − none > 0` —
положительный результат линии; иначе задача упрощается/репортится честно.

### C. Руки: sexy move → multi-move Bi-JEPA (третья линия, после A/B)

1. R-гейт 0.70 → ≥0.8: остаток — drift 3.9 см при `body_pos_tol=0.03` (post-flip) и смахивание
   при retreat; инструменты `trace_flip_drift.py`, `probe_holder_reach.py` уже есть.
2. Conductor-демо полного `R U R' U'`, затем BC-learned sexy move.
3. Bi-JEPA на многоходовом плане — там у предсказания появляется цель (в E1 один мув,
   BC-ceiling ≈0.98, предсказывать нечего).

**Блокер:** на текущем поде нет ManiSkill (контейнер создан под MuJoCo/warp). Нужен отдельный
venv или отдельный под, чтобы не сломать coop-стек (`uv sync --frozen` удаляет mujoco-warp).
Поэтому линия C стартует после GPU-прогонов A/B.

**Общие правила:** всё обучение/eval — только на поде `194.68.245.220:22046` через
`scripts/ops/pod_job.sh` (без sleep-циклов); на маке — ruff, pytest, чтение кода; коммиты
`type: msg`; docs русские, код английский; результаты — только из JSON прогонов.

### Статус исследования-2 (2026-12-06, идёт)

- **A (задержка наблюдения): ЗАВЕРШЕНО.** Реализовано и проверено (`--obs-delay-steps`,
  CPU+GPU-паритет, 882+ тестов), полный свип + held-out eval 128×3, рисунок `gap(K)`:
  - cartpole: `K=0` none 0.957 / oracle 0.909 (gap −0.048); `K=1` 0.783 / 0.695 (−0.088);
    **`K=2` 0.273 / 0.636 (gap +0.364)**; `K=3` 0.037 / 0.115 (+0.078, режим рушится у всех);
  - toss: `K=0` 0.966 / 0.923 (−0.043); `K=2` 0.864 / 0.857 (−0.007); `K=4` 0.804 / 0.716
    (−0.088) — баллистика остаётся реактивно достаточной, граница применимости;
  - predicted везде хуже none (кроме вырожденного `K=3`), H2 положительна в окне `K=2`,
    H3 — нет; отчёт `docs/results-obs-delay.md`, секция 4.4 отчёта НИР, рисунок
    `docs/figures/fig_obs_delay.png`.
- **B (Docking-v0): ЗАВЕРШЕНО (два варианта).** Реализовано (чистый torch env, тренер, eval,
  82 теста). Вариант 1 (`K=2`, скорость партнёра видна): none 0.883 / oracle 0.669 / predicted
  0.227 — реактивно достаточно, oracle не помогает. Вариант 2 (`--no-docking-observe-partner-velocity`,
  скорость скрыта, `predicted` с `history_len=4`): none 0.411±0.253 / oracle **0.896±0.072** /
  predicted 0.092±0.025 → **`oracle−none = +0.485`** (против −0.214): намерение было читаемым
  из одного кадра, а не задача была проста. Bi-JEPA разрыв не закрывает (−0.319). Отчёт
  `docs/results-docking.md`, секция 4.5 отчёта НИР.
- **C (руки): ЧАСТИЧНО, ЗАБЛОКИРОВАНО.** На новом поде поднят ManiSkill через conda-forge
  mesalib/lavapipe (рецепт в `docs/setup.md`), R-гейт на текущем коде = **0.60** (10 env,
  было 0.70 на trace6); медленный retreat его не поднял. Разложение провала: flip roll +3 см,
  seat оставляет куб на z≈6.2 см, release роняет его и добавляет 5–7 см. Целевые ≥0.8 не
  достигнуты → multi-move `R U R' U'` и Bi-JEPA на нём остаются заблокированными (честно);
  статус — `docs/results-arm-flip-fix.md`.
- **Отчёт НИР:** обновлён (30 с., 4 рис., 9 табл.): титул заполнен, аннотация исправлена,
  новые 4.4/4.5 (включая второй вариант стыковки), обсуждение/заключение, А.10 и матрица Б.1,
  ГОСТ-оформление и единый стандарт тире. DOCX+PDF — в `docs/`.
- **Задел на следующий запуск пода:** `--bijepa-freeze-after N` в тренере (заморозка
  энкодера/предиктора после N апдейтов; гипотеза о дрейфе латента, см. HANDOVER) и
  `scripts/experiments/arm/probe_seat_descent.py` (диагностика seat для линии C).

### Итог цикла 2026-12-06 и пауза

Под выключен пользователем по окончании прогонов; все артефакты на volume, код и отчёты
запушены. Линии A и B закрыты (см. статусы выше), линия C заблокирована на R-гейте 0.60.
Для следующего запуска подготовлен `scripts/experiments/arm/probe_seat_descent.py` (диагностика
seat: высота куба, дрейф, wrist-pitch и запас до лимита по env) — он ещё не проверялся на поде.
Полное состояние и команды — `HANDOVER.md`.

- **Статистическая оговорка (2026-12-07):** при трёх сидах знак разрыва совпадает на всех
  сидах в ключевых ячейках (cart-pole K=2: +0.620/+0.120/+0.352; стыковка без скорости:
  +0.443/+0.696/+0.318), но 95% ДИ широкий (t, 2 ст.св.), значимости нет; закрытая доля
  Bi-JEPA отрицательна (−0.44 и −0.66). Записано в `docs/results-obs-delay.md`,
  `docs/results-docking.md` и в ограничениях отчёта.

## baseline-first: контракт и журнал (2026-12-08)

Переход на методологию «от базы к сложному». Текущая проблема H3: Bi-JEPA оценивался только
против `none` и `oracle`, без простого объяснимого предсказателя. Пока такая база не проверена,
нельзя ни улучшать Bi-JEPA, ни утверждать, что «предсказание не помогает»: непонятно, дело в
методе или в самой идее.

### Контракт

- **Вопрос:** даёт ли простое предсказание партнёра из собственной истории выигрыш в режиме,
  где партнёр не читается из текущего наблюдения (cart-pole, `K=2`)?
- **Метрика:** held-out success, 128 эпизодов × 3 набора баз × 3 сида (как в E4).
- **Тривиальный уровень:** `none` = 0.273.
- **Верхняя граница:** `oracle` = 0.636, разрыв 0.364.
- **Baseline:** `predicted-linear` – ridge-регрессия по своей истории наблюдений (`h=4`) в
  наблюдение партнёра; обучается офлайн на роллаутах, замораживается, добавляется к входу
  политики. Полностью объясним: один линейный слой, известные признаки и цель.
- **Критерий «готово»:** baseline либо закрывает не менее 30% разрыва (≥ 0.11), либо устойчиво
  не помогает на трёх сидах. Во втором случае H3 закрывается как «предсказание само по себе не
  даёт выигрыша в этой задаче», и только потом Bi-JEPA получает право на улучшения.

### План шагов

1. **Baseline, код (локально):** `callosum/common/partner_predictor.py` – ridge-предиктор
   (fit/save/load, R² на отложенных эпизодах, чистая numpy/torch, без симулятора); режим
   `--partner-mode linear` в тренере (env остаётся `none`, к входу политики добавляется
   предсказанное наблюдение партнёра); юнит-тесты на формы, утечку и константный предиктор.
2. **Сбор данных и fit (GPU):** роллауты политики `none` при `K=2`, fit ridge, честная
   проверка R² на отложенных эпизодах (сплит по эпизодам, не по шагам).
3. **Прогон (GPU):** `linear` 3 сида × 400 апдейтов, eval 128×3; сравнение с `none`, `oracle`,
   Bi-JEPA.
4. **Инкремент (только если baseline сработал):** один параметр за шаг – длина истории,
   цель предсказания (наблюдение партнёра против его действия), затем Bi-JEPA на той же базе.

### Журнал

| шаг | изменение | метрика | вывод | решение |
| --- | --- | --- | --- | --- |
| 0 | контракт зафиксирован | – | – | – |

### Линия рук (C) по baseline-first

R-гейт 0.60 упирается в посадку куба; следующий шаг – не очередной фикс гейта, а один
переменный физический опыт: довернуть кисть с кубом (а) висящим в захвате и (б) уже стоящим
на столе, и сравнить достигнутый угол. Это даёт ответ «момент или планировщик» до любых
изменений в conductor'е.

## Bi-JEPA lead-цель: план исправления (утверждён 2026-12-09)

**Диагноз (исследование кода 2026-12-09).** Bi-JEPA нигде не предсказывает будущее: в
cube/coop/docking цель aux-лосса синхронна (`forward_both` на окнах одного шага, `history_len=1`)
— предиктор реконструирует «сейчас»; в skills цель жёстко +1 решение (≈0.5 c,
`skills_bijepa.aux_loss_terms`). Замысел (`docs/thesis/03-method-bijepa.md`: ẑ_j^{t+k}, k>1,
антиципация) не реализован. Задержка наблюдения K (coop/docking, `callosum/common/obs_delay.py`)
сдвигает весь поток, включая aux-цель: при K>0 предиктор по построению восстанавливает прошлое
(t−K); смещение нигде не компенсируется и не измеряется — probe'ы смотрят на тот же задержанный
поток. Эмпирика: `predicted` не обгоняет `none` ни в одной ячейке (`docs/results-obs-delay.md`),
на cartpole K=2 закрытая доля −0.44.

**Цель:** сделать смещение цели Bi-JEPA настраиваемым (lead) и измеримым (staleness-проба);
проверить, закрывает ли антиципация разрыв `oracle−none` в режиме задержки.

**Решения (гриллинг 2026-12-09):**
1. Порядок: cube/coop (cartpole K=2) → skills.
2. GO/NO-GO (pre-registered): закрытая доля > 0 на cartpole K=2 И пик пробы смещается от
   δ′=0 к δ′=K (для lead=K+1 — к δ′=K+1); иначе откат lead (default 0 сохраняет старое
   поведение), проба-инструмент остаётся.
3. Смешение кадров в GAE-бутстрапе (`final_obs` незадержан, хвост окна свежее обучающих окон):
   не чинить — задокументировать в коде + тест-пин текущей семантики.
4. Skills default lead = 1 (текущее поведение), 2/4 — opt-in.
5. Pod-этапы — через `scripts/ops/pod_job.sh` (job'ы запускает агент; под поднимает пользователь
   по сигналу «Этап 1/2 готовы»).

**Семантика lead в задержанном потоке:** истинное смещение цели = lead − K control steps
(lead=K — «настоящее», lead=K+1 — антиципация на шаг); осмысленный sweep lead ∈ {K, K+1}.

### Этап 1 — staleness-проба (диагноз; pod, без обучения)
- `scripts/analysis/probe_latent_staleness.py`: сбор роллаутов существующих чекпойнтов
  `obsdelay_*_predicted_*` штатным eval-путём (32 env × ~500 шагов, GPU) → поток
  (задержанные obs, ẑ_j); офлайн ridge `ẑ(t) → o_j^delayed(t+δ′)`, δ′ = 0…2K+2 (колонка δ′=K —
  истинное настоящее); для skills — офлайн по собранным демо (решения t+δ).
- Проверка: юнит на Mac (синтетический поток с известным сдвигом → пик R² в нужной колонке).
- Ожидание (pre-registered): у sync-таргетов пик при δ′=0 (его цель обучения), колонка δ′=K
  (истинное настоящее) заметно ниже — численная мера K-шаговой устарелости; числа — база
  сравнения для Этапа 5.

### Этап 2 — lead-цель в cube/coop/docking (одно изменение за шаг)
- `cube_wrench/ppo_config.py`: `bijepa_target_lead: int = 0` рядом с `history_len`/`aux_coef`,
  CLI-флаг, валидация, сериализация в конфиг чекпоинта (resume со старыми чекпойнтами — default 0).
- `cube_wrench/train.py`: буфер будущих obs (lead+1), пары «окно на t → цель партнёра на t+lead»,
  маски same-episode и хвоста роллаута; `compute_aux_loss`/`aux_update` принимают готовые цели.
  `callosum/common/bijepa.py` НЕ меняется (caller сам ставит t+k в последний слот — так уже
  задокументировано).
- Политика и eval не трогаются: ширина входа и inference-путь прежние, старые чекпойнты
  совместимы.
- Проверка: **A (Mac):** ruff + pytest — точность выбора цели (различимые obs →
  `z_target == encode_target(obs[t+lead])`); lead=0 поэлементно ≡ старые пары (пин);
  границы эпизодов/роллаута без кросс-эпизодных пар; resume со старым чекпойнтом. **B (pod,
  минуты):** tiny probe `--task cartpole --obs-delay-steps 2 --bijepa-target-lead 2 --num-envs 8
  --rollout-steps 8 --total-updates 3 --backend warp --device cuda` — конечные лоссы, пары не
  пустые (нет WARNING «no same-episode transition»), probe-метрики пишутся. **C (pod,
  короткое обучение):** cartpole K=2, lead=2, 1 сид, ~100 апдейтов vs sync того же сида —
  дельта success; при регрессе откат.

### Этап 3 — lead в skills (после сигнала «Этап 2-C пройден»)
- `arm/ppo_config.py`: `IPPOConfig.bijepa_target_lead = 1` (default прежний);
  `arm/trainer.py`: маска `valid_next` на lead шагов; `arm/skills_bijepa.py`: обобщение
  `aux_loss_terms`; `scripts/experiments/arm/train_skills_bc.py`: `_transition_tensors(..., lead)`.
- Проверка: юниты Mac; tiny BC на срезе демо (pod, CPU допустимо — симуляции нет); tiny GPU probe.

### Этап 4 — документация
- `docs/thesis/03-method-bijepa.md`: реализованная семантика горизонта, lead, числа пробы;
  limitation «history_len=1 — вероятная причина» в `docs/results-obs-delay.md` снимается только
  после реального прогона. Доки — русские, код/комментарии — английские.

### Этап 5 — полный эксперимент (после сигнала «Этап 2-C пройден»)
- cartpole K=2 и toss K=4, 3 сида, lead ∈ {K, K+1}, через `run_obs_delay_sweep.sh`
  (+ env-переменная LEAD), eval 128×3 базы; сводка против базы Этапа 1. GO/NO-GO — по
  критерию из решений.

### За скобками (не бандлить)
Sweep `history_len`/`aux_coef`; кондиционирование предиктора на собственный план; правка
bootstrap-кадра (только документация + пин, внутри Этапа 2); vision-фаза; `predicted-direct`.

### Журнал

| шаг | изменение | метрика | вывод | решение |
| --- | --- | --- | --- | --- |
| 0 | план утверждён, GO на локальную подготовку | – | – | – |
| 1 | Этапы 1–2 локально: `bijepa_target_lead` (пары через `bijepa_lead_pairs`, lead=0 ≡ старое поведение, пин), скрипт `probe_latent_staleness.py`, 15 новых тестов; ревью: исправлено перевёрнутое ожидание δ-пика (sync → δ′=0, сдвиг к δ′=K — признак работы lead) | ruff/format чисто; 915 passed / 29 skipped | инструмент диагноза и lead-фикс готовы локально; pod-проверки (Этап 1 сбор, 2-B, 2-C) впереди | оставить |
| 2 | Pod (A40): новый контейнер настроен (runpod_gpu → 194.68.245.178:22109, branch step/2.5, mujoco-warp 4.0.1; setup упал только на Vulkan-пробе — линии не нужен); Этап 2-B tiny probe пройден (lead=2, конечные лоссы, без warning) | exit 0, aux 0.183→0.118 | код lead-цели работает на GPU | оставить |
| 3 | Этап 1 диагноз: δ-проба на sync-чекпойнтах cartpole K=2 ×3 сида — **пик R² = δ′=0 у всех** (0.922/0.924/0.910), колонка δ′=2 (=K, истинное настоящее) 0.849/0.827/0.834; toss K=4 ×3 сида ×2 направления — пик δ′=0 во всех шести (R² 0.96–0.98), резкий спад к δ′=1 (0.74), в δ′=4 0.65–0.70 | peak_delta=0 во всех ячейках | «латент = прошлое» измерено на обеих задачах; числа — база сравнения Этапа 5 | оставить |
| 4 | Этап 2-C: cartpole K=2, 100 апдейтов, сид 0: lead=2 → 0.031 (1/32) на u100, sync → 0.000; кривые 25/50/75 нули у обоих | Δsuccess +0.031 (шумно), регресса нет | слабый позитивный сигнал — идём в полный grid (Этап 5) | оставить |
| 5 | Этап 5 запущен: cartpole K2 lead∈{2,3} ×3 сида ×400 апд., toss K4 lead∈{4,5} ×3 сида ×250 апд., eval 128×3 базы, δ-проба на новых чекпойнтах; сводка (summarize_obs_delay.py не матчит имена lgrid_* — сводить отдельной маленькой сводкой) | – | идёт (~2 ч) | – |
| 6 | Этап 5 завершён (48/48 job'ов ok): cartpole l2 0.061 / **l3 0.219** (sync 0.113, none 0.273, oracle 0.636); toss l4 0.639 / **l5 0.702** (sync 0.611, none 0.804, oracle 0.716 — l5 ≈ oracle); проба на lead-чекпойнтах: argmax остался δ=0, но подъём R² на горизонте toss +0.14 (профиль «провал→рост»), cartpole +0.03 | closed fraction −0.15 (было −0.44); argmax-критерий не выполнен | **NO-GO по букве критерия**; lead=K+1 > sync на обеих задачах, toss ≈ oracle; argmax-критерий методологически слаб (автокорреляция) — дальше мерить R² на горизонте | lead-код оставить (default 0), линию зафиксировать как честный негатив с позитивным механизмом; отчёт `docs/results-bijepa-lead.md` |
