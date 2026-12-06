# CubeWrench-v0 — итоги (reduced-модель; сетка 3×3 обновлена 2026-12-06, E3)

Промежуточный отчёт по главной линии предзащиты: изолированный куб + прикладываемые моменты,
два децентрализованных агента, Bi-JEPA (латентное предсказание партнёра). Полный план и гейты —
`PLAN.md`; спецификации — `openspec/changes/add-wrench-cube-reduced-model/`; теория и протокол —
`docs/thesis/03–04`.

## Что построено

- **Среда `CubeWrench-v0` (MuJoCo, CPU):** core (свободный куб 5.7 см) + активный слой на hinge
  `[0,90°]`, без рук/гравитации; два агента прикладывают непрерывные 6D-моменты (holder стабилизирует
  ядро, rotator крутит слой). Приватная случайность: латентность 0.1–0.3 с, gain/limit, slip (1–3
  решения, p≤0.3), start delay, импульс, трение слоя, начальный угол. Неаддитивность гарантирована
  инвариантом конфига и smoke-контроллером `rotator-only`.
- **Среда `CubeWrench-v0` (GPU, `mujoco_warp`):** те же семантика и раскладка наблюдений, батч
  1024–4096 миров, CUDA graph для 8 физ-подшагов; per-world friction/force; автоматический сброс.
  Parity GPU↔CPU по траекториям: qpos 1.5e-6, obs 1.4e-6 (документированное расхождение ~1e-4 на
  смене знака скорости при sampled-трении — float32 Warp).
- **Тренер:** непрерывный IPPO на двух независимых гауссовых политиках (`_ppo_core`), GAE, чекпоинты,
  resume, TensorBoard; `--backend cpu|warp --device cuda`, веса переносимы между бэкендами.
- **Bi-JEPA:** модуль из `step/3.1-bijepa-module` (энкодер 26→32, предиктор латента партнёра,
  EMA-target, VICReg) интегрирован как aux-лосс + вход `ẑ_j` политики (вход 28+32=60); на исполнении
  данные партнёра не используются; лог `aux/probe/*` (ridge-проба `ẑ_j → wrench партнёра`).
- **Eval-harness:** greedy-оценка success/angle/drift/steps; CPU и batched GPU; честный протокол
  «один эпизод на фиксированный held-out seed», 128 эпизодов × 3 набора held-out-сидов (финальная
  версия — см. E3 ниже).
- **Демо-рендер:** MuJoCo EGL на поде, три сцены: oracle success, rotator-only failure («момент
  помощи»), learned policy vs oracle; mp4/GIF/stills.
- **Тесты/линт:** `pytest -q` → 513 passed, 2 skipped (CPU; GPU-тесты скипаются без warp);
  `ruff check` чистый; на поде `tests/test_wrench_gpu.py` → 12 passed (warp+CUDA).

## Проверенные результаты

- **G1 (среда валидна):** скриптовый oracle — **0.988 успеха** на 256 эпизодах; `rotator-only` —
  **0.000** (дрейф ядра 29.8° > порога 28.6°) → неаддитивность работает. Повторено на финальной
  версии среды.
- **GPU-ускорение:** env-throughput 10.8×/26.3×/53.5× на 256/1024/4096 мирах; обучение oracle
  300 апдейтов × 1024 env — 543 с (vs ~2.8k sps на CPU-цикле). Параллельно на поде шла сетка
  сидов/пресетов.
- **Демо обученных политик (визуально проверено):** learned policy (`none`) доходит до SUCCESS за
  ~30 control steps (91.0°, drift 3.2 мм/4.2°), oracle — за 55 шагов (87.1°); predicted (Bi-JEPA) —
  SUCCESS за 45 шагов (90.1°). Эпизоды реальные, HUD с углом/дрейфом/шагами.
- **G2/G3 + E3 — финальная сетка 3×3 (GPU, 2026-12-06).** Дообучены недостающие `harsh predicted`
  s0/s1/s2 (300 апдейтов × 1024 env × rollout 64, `--partner-mode none --use-bijepa`); **все 18
  чекпоинтов** сетки переоценены на финале (update 300) по честному протоколу: 128 greedy-эпизодов
  × 3 held-out набора сидов (базы 0 / 1_000_000 / 2_000_000) × 3 обучающих сида = **1152 эпизода
  на ячейку**. JSON — `results_gpu/<run>_evalseed<base>.json` (у всех `checkpoint_update: 300`),
  сводка — `results_gpu/summary.json`.

| preset | режим | success, mean ± std (9 оценок) | по сидам: s0 / s1 / s2 | min…max |
| --- | --- | --- | --- | --- |
| default | none | 1.000 ± 0.000 | 1.000 / 1.000 / 1.000 | 1.000…1.000 |
| default | oracle | 0.991 ± 0.006 | 0.990 / 0.992 / 0.992 | 0.984…1.000 |
| default | predicted (Bi-JEPA) | 0.931 ± 0.042 | 0.964 / 0.883 / 0.948 | 0.836…0.984 |
| harsh | none | 0.991 ± 0.009 | 0.995 / 0.984 / 0.995 | 0.977…1.000 |
| harsh | oracle | 0.969 ± 0.014 | 0.971 / 0.966 / 0.969 | 0.953…0.992 |
| harsh | predicted (Bi-JEPA) | 0.923 ± 0.037 | 0.940 / 0.893 / 0.935 | 0.852…0.969 |

  - **Исправление предыдущей версии таблицы:** в отчёте от 2026-11-21 четыре прогона из 15 были
    сняты с *промежуточных* чекпоинтов, потому что eval шёл параллельно с обучением: `default oracle
    s2` — update 125 (0.721), `harsh none` s0/s1/s2 — update 250/200/200 (0.977/0.810/0.729). На
    финальных чекпоинтах (update 300) они дают **0.992 / 0.995 / 0.984 / 0.995**. Остальные 33 из
    45 прежних оценок воспроизвелись **бит-в-бит** (та же команда eval, те же held-out seed'ы), т.е.
    изменение чисел объясняется только фиксацией чекпоинтов, а не другим протоколом.
  - **gap oracle − none:** default **−0.009** (0.991 vs 1.000; по сидам −0.010/−0.008/−0.008),
    harsh **−0.023** (0.969 vs 0.991; по сидам −0.023/−0.018/−0.026). Асимптотического выигрыша от
    привилегированной информации нет ни на одном пресете: на финале `none` решает задачу не хуже
    (разница 1–2 п.п. в пользу `none`). Прежний «**+0.130 на harsh**» — артефакт промежуточных
    чекпоинтов `none`, на финале он исчезает.
  - **gap predicted − none:** default **−0.069**, harsh **−0.069**; Bi-JEPA отстаёт от `none` на
    всех сидах (по сидам: default −0.037/−0.117/−0.052, harsh −0.055/−0.091/−0.060), т.е. закрывать
    разрыв ему по-прежнему нечем; в текст диплома утверждение «Bi-JEPA закрывает разрыв» не идёт.
  - **Где положительный эффект всё же есть — скорость начального обучения.** Парные 32-эп.
    периодические evals тренера (seed'ы eval'а совпадают для oracle/none при одном обучающем сиде):
    oracle − none по успеху на u50 = **+0.34/+0.19/+0.25**, на u100 = **+0.34/+0.25/+0.06**
    (default, сиды 0/1/2); к u200 разрыв 0. На harsh ранний разрыв мал: u100 +0.03/+0.09/+0.12,
    u150 +0.06/+0.09/+0.12. Итог: привилегированный партнёр ускоряет старт (на default сильнее,
    на harsh слабее), но не поднимает асимптотический потолок; на финале `none` даже чуть лучше.
  - **Sample efficiency (train-кривые; среднее по сидам, где порог достигнут):** порог train-успеха
    0.5/0.8/0.9 — default oracle 162/237/271, none 192/257/284; predicted 227/294/— (0.9 не
    достигает). На harsh 0.5/0.8: oracle 180/288, none 207/285, predicted 240/— (0.8 не достигает).
    Т.е. знание партнёра ускоряет обучение (сильнее всего на default), Bi-JEPA — замедляет.
  - **Кривые:** `demo/cube_wrench/learning_curves_honest_seed0.png`, `..._harsh.png`; обновлённая
    harsh-кривая E3 (`runs/wrench_gpu_harsh_*.log` → `plot_wrench_curves.py`) лежит на поде:
    `/workspace/callosum-jobs/learning_curves_harsh_e3.png`.

## Как запускать

```bash
# CPU-среда (macOS/Linux), локально только 1-2 env:
./.venv/bin/python scripts/experiments/cube_wrench/smoke_wrench_cube.py --envs 2 --episodes 10 --controller oracle
./.venv/bin/python scripts/experiments/cube_wrench/smoke_wrench_cube.py --envs 2 --episodes 10 --controller rotator-only
./.venv/bin/python scripts/experiments/cube_wrench/smoke_wrench_cube.py --envs 2 --episodes 10 --controller random

# тесты/линт:
./.venv/bin/python -m pytest -q && ./.venv/bin/ruff check .

# Pod (RunPod A40): сначала warp-стек (uv sync --frozen его удаляет):
cd ~/callosum && git fetch && git checkout -B step/2.4-wrench-cube origin/step/2.4-wrench-cube
env UV_PROJECT_ENVIRONMENT=/root/.callosum/venv uv sync --frozen --extra train --extra dev \
  --extra sandbox --extra sandbox-gpu
# CPU-обучение (fallback):
/root/.callosum/venv/bin/python -m callosum.experiments.cube_wrench.train --partner-mode oracle \
  --seed 0 --exp-name wrench_oracle_s0 --total-updates 300 --num-envs 96
# GPU-обучение (1024 env):
/root/.callosum/venv/bin/python -m callosum.experiments.cube_wrench.train --backend warp --device cuda \
  --partner-mode oracle --seed 0 --exp-name wrench_warp_oracle_s0 \
  --total-updates 300 --num-envs 1024 --rollout-steps 64
# GPU-обучение с Bi-JEPA:
... --backend warp --partner-mode none --use-bijepa --exp-name wrench_warp_pred_s0 ...
# eval:
/root/.callosum/venv/bin/python callosum/experiments/cube_wrench/eval.py \
  --checkpoint runs/<run>/latest.pt --input-mode none|oracle|predicted \
  --episodes 128 --seed 0 --out results/<run>.json [--backend warp]
# E3: добор недостающих ячеек harsh predicted s0..s2 (не больше 2 прогонов параллельно):
/root/.callosum/venv/bin/python -m callosum.experiments.cube_wrench.train --backend warp --device cuda \
  --randomization harsh --partner-mode none --use-bijepa --seed <k> \
  --exp-name wrench_gpu_harsh_predicted_s<k> --total-updates 300 --num-envs 1024 --rollout-steps 64 \
  --eval-every 50 --eval-episodes 32 --eval-envs 32 --runs-dir runs
# полный eval сетки 18 ранов × базы 0/1_000_000/2_000_000 (K=2 параллельно) и сводка:
K=2 bash scripts/experiments/cube_wrench/run_wrench_gpu_grid.sh eval grid
bash scripts/experiments/cube_wrench/run_wrench_gpu_grid.sh summary
# кривые (harsh-группа):
python scripts/analysis/plot_wrench_curves.py runs/wrench_gpu_harsh_*.log \
  -o demo/learning_curves_harsh.png
# демо:
MUJOCO_GL=egl /root/.callosum/venv/bin/python callosum/experiments/cube_wrench/render.py \
  --out /workspace/callosum-runs/render --scene policy-vs-oracle \
  --checkpoint runs/wrench_warp_none_s0/latest.pt --input-mode none
```

## Артефакты демо (`demo/`, локально; на поде — `/workspace/callosum-runs/render*`)

- `demo_policy_vs_oracle.mp4` + `demo_preview.gif` — **главная демка**: learned policy (`none`) vs
  oracle, обе стороны SUCCESS.
- `demo_wrench_arrows.mp4` — та же сцена с HUD и стрелками: видно, что **holder** прикладывает
  стабилизирующий wrench, а **rotator** — момент к слою; в правой половине holder-off (|F|=0) и куб
  уводит — «момент помощи» наглядно.
- `demo_policy_vs_oracle_predicted.mp4` — Bi-JEPA (`predicted`) vs oracle.
- `demo_arms_face_turn.mp4` + `demo_arms_success.png` — **реальные две SO-ARM101** в ManiSkill
  (SAPIEN, software Vulkan): скриптовый эксперт поворачивает грань на 90.0°, дрейф 0.08 см,
  `success=True`. Это отдельная робототехническая демка; reduced-модель рук не содержит по дизайну.
- `demo_oracle.mp4`, `demo_rotator_only.mp4`, `demo_side_by_side.mp4` — скриптовые сцены:
  успех вдвоём vs провал rotator-only.
- `policy_vs_oracle_final.png`, `policy_vs_oracle_mid.png`, `oracle_final.png`,
  `rotator_only_final.png`, `demo_arms_*.png` — стиллы; `demo_policy_summary.json` — метрики
  эпизодов/ffprobe.

## Состояние репозитория (после рефакторинга 2026-11-21)

Код разложен по экспериментам: `callosum/common/` (переиспользуемое), `callosum/experiments/
{cube_wrench, coop_tasks, arm}/`; `scripts/` и `tests/` зеркалят эту структуру. Все entry points
обновлены (`python -m callosum.experiments.cube_wrench.{train,eval,render}` и т.п.); `pytest -q` —
595 passed / 5 skipped, `ruff check/format` чисто. Полное дерево и политика переносов —
`docs/refactor-plan.md`; backup-ветка до рефакторинга — `pre-refactor-2026-11-21`.

## Известные ограничения / следующие шаги

1. **Eval-протокол:** 128 greedy-эпизодов × 3 held-out набора (базы 0/1_000_000/2_000_000), один
   эпизод на seed, сбор только первых эпизодов; `check_wrench_gpu_determinism.py` — bit-identical
   повторяемость. В E3 переоценены все 18 финальных чекпоинтов (`checkpoint_update: 300`); 33 из
   45 прежних оценок воспроизвелись бит-в-бит, 4 прогона (12 оценок) были сняты с промежуточных
   чекпоинтов и исправлены (см. таблицу выше).
2. **Асимптотика:** на 300 апдейтах `none` не хуже `oracle` на обоих пресетах (default 1.000 vs
   0.991; harsh 0.991 vs 0.969) — асимптотического выигрыша от привилегированной информации нет;
   единственный положительный эффект — **ускорение начального обучения** (default: +0.19…+0.34
   успеха на u50 в 32-эп. eval; на harsh слабее). Тезис «oracle нужен для устойчивости к private
   randomness» данными не подтверждается: на финале `none` (0.977–1.000 по eval'ам) не менее
   устойчив, чем oracle (0.953–0.992).
3. **Bi-JEPA** в текущем виде проигрывает `none` на обоих пресетах (default 0.931 vs 1.000, harsh
   0.923 vs 0.991; на всех сидах) и медленнее обучается; чтобы получить положительный вклад,
   нужны: aux-warmup (сначала чистый PPO, потом включить предсказание), предобучение
   энкодера/предиктора на данных партнёра (self-supervised), horizon>1 и явная цель «будущее
   действие партнёра», сравнение с `predicted-direct`/реконструктивным baseline; возможно,
   применять Bi-JEPA только в harsh/occluded-режиме, где обратная связь запаздывает. Это план
   после предзащиты.
4. **Harsh-рандомизация** (slip 0.2–0.5, start delay 0–0.5) — сетка E3 завершена (18 чекпоинтов):
   асимптотического разрыва нет; прежний «+0.130» был артефактом оценки промежуточных чекпоинтов
   `none` (update 200/250). Harsh остаётся полезным как стресс-тест скорости обучения и
   seed-стабильности.
5. `mujoco-warp` не входит в обычный `uv sync` (linux-marked extra); команды выше это учитывают.
   Версия запинена в extra/доках.
6. Сравнение с реконструктивным/дистилляционным teammate-моделированием (Dreamer/CLS-DP) и
   RoboFactory — весна, после предзащиты; prior-art позиционирование обновлено в `docs/thesis/02`.
7. **Статистика:** 3 обучающих сида × 3 eval-базы, 300 апдейтов; mean±std по 9 оценкам —
   описательная статистика, не доверительные интервалы. Парные сравнения по одинаковым held-out
   seed'ам дают малые систематические разницы (oracle − none ≈ −1…−2 п.п.); для утверждений о
   значимости нужны больше сидов и bootstrap/парный тест. Bi-JEPA-sweep (`aux_coef × history_len`)
   в E3 не переоценивался.
