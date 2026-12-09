# Lead-цель Bi-JEPA: диагностикой «латент = прошлое» и проверка антиципации (2026-12-09)

Продолжение линии «задержка наблюдения» (`docs/results-obs-delay.md`). Там был зафиксирован
отрицательный результат: `predicted` не обгоняет `none` ни в одной ячейке, а исследование кода
(2026-12-09, `PLAN.md` «Bi-JEPA lead-цель») показало почему по построению: aux-цель
**синхронна** (последний шаг того же задержанного потока), поэтому предиктор обучается
восстанавливать партнёра с отставанием `K` control steps и не обязан смотреть вперёд. Эта
линия (1) измеряет устарелость латента прямой пробой, (2) сдвигает aux-цель в будущее
(`--bijepa-target-lead`, семантика: истинное смещение цели = `lead − K`) и (3) повторяет
грид. Ветка `step/2.5-bijepa-target-lead`.

## 1. Диагноз: латент синхронного чекпойнта = задержанное настоящее

Проба: ridge `ẑ(t) → o_partner^delayed(t+δ)`, δ = 0…2K+2, held-out сплит внутри
(`scripts/analysis/probe_latent_staleness.py`; сбор 32 env × 500 шагов greedy). В задержанном
потоке колонка δ=0 — это «задержанное настоящее» (учебная цель sync-лосса), колонка δ=K —
**истинное настоящее** партнёра.

`peak_delta = 0` во всех ячейках, R² деградирует к истинному настоящему:

| задача | R²@δ=0 | R²@δ=K | направлений с пиком в δ=0 |
|---|---|---|---|
| cartpole K=2, 3 сида | 0.922 / 0.924 / 0.910 | 0.849 / 0.827 / 0.834 | 3/3 |
| toss K=4, 3 сида × 2 напр. | 0.958–0.976 | 0.639–0.706 | 6/6 |

Диагноз научного руководителя подтверждён численно: sync-латент точно кодирует свой
(запаздывающий на K шагов) учебный таргет и «старее» относительно реального настоящего.

## 2. Исправление: lead-цель

`bijepa_target_lead` (control steps): пары «окно на t → наблюдение партнёра на t+lead»,
same-episode маска, `lead=0` поэлементно ≡ старое поведение (пин тестами). `lead=K` — цель в
истинном настоящем, `lead=K+1` — антиципация на один шаг.

## 3. Грид: success (held-out 128 эпизодов × 3 базы, mean по 3 сидам)

Протокол как в obs-delay-сети: cartpole 400 апдейтов, toss 250, 256 env, сиды 0/1/2.

| ячейка | lead | success | sync-предиктор | none | oracle |
|---|---|---|---|---|---|
| cartpole K2 | K=2 | 0.061 | 0.113 | 0.273 | 0.636 |
| cartpole K2 | **K+1=3** | **0.219** | 0.113 | 0.273 | 0.636 |
| toss K4 | K=4 | 0.639 | 0.611 | 0.804 | 0.716 |
| toss K4 | **K+1=5** | **0.702** | 0.611 | 0.804 | 0.716 |

- **lead=K+1 улучшает sync-предиктор на обеих задачах** (cartpole +0.106, toss +0.091);
  toss lead-5 выходит на уровень oracle (0.702 vs 0.716).
- На cartpole `predicted` по-прежнему ниже `none`: закрытая доля
  (0.219−0.273)/(0.636−0.273) = **−0.15** (у sync было −0.44) — тренд положительный, но не
  плюс. На toss знаменатель отрицателен (oracle < none), доля не определена.

## 4. Проба на lead-чекпойнтах: антиципация видна в профиле, argmax не сдвинулся

Pre-registered признак был «пик смещается от δ=0 к δ=K». Фактически argmax остался в δ=0 —
критерий оказался плохо откалиброван: при плавной динамике автокорреляция состояний даёт
высокое R² в δ=0 при любом латенте. Механизм читается по форме профиля:

| направление | R²@δ=0 | R²@δ=K | R²@δ=horizon (lead) | профиль |
|---|---|---|---|---|
| toss lead-5, s0, left→right | 0.912 | 0.762 (δ=4) | **0.767** (δ=5) | провал к δ=2, затем **рост к горизонту** |
| toss sync, s0, left→right | 0.969 | 0.652 | 0.631 (δ=5) | монотонный спад |
| cartpole lead-3, 3 сида | 0.861–0.901 | 0.845–0.876 | 0.840–0.855 (δ=3) | уплощение против sync |

Подъём R² на горизонте обучения относительно sync-чекпойнта: **toss +0.14** (0.631 → 0.767),
cartpole +0.03. Lead-латент действительно несёт информацию о будущем партнёре, которой не
было у sync-латента.

## 5. Вывод

По pre-registered критериям (закрытая доля > 0 на cartpole K=2 И argmax-пик уходит в δ=K) —
**NO-GO**: критерий не выполнен ни в одной части. Честные позитивы линии:

1. lead=K+1 стабильно улучшает sync-предиктор на обеих задачах и выводит toss на уровень
   oracle; механизм антиципации в латенте демонстрируется профилем пробы (+0.14 R² на
   горизонте);
2. argmax-критерий пробы методологически слаб (автокорреляция состояний) — для следующих
   итераций мерить подъём R² на горизонте обучения, а не argmax;
3. отрицательный результат по `none` на cartpole сохраняется и уточнён: даже латент с
   антиципацией не превращается в преимущество политики на неустойчивой задаче при данном
   бюджете (400 апдейтов) и ёмкости (latent 32, history 1, aux_coef 0.1 — без sweep'а).

## Ограничения

- 3 обучающих сида; разброс success на cartpole огромен (per-seed l3: 0.141–0.286).
- Одна конфигурация Bi-JEPA (latent 32, history_len 1, aux_coef 0.1); lead только {K, K+1}.
- Проба читает argmax через автокорреляцию; сравнивались со старыми sync-числами той же
  сети протокола (без повторного прогона sync в этой сессии).

## Воспроизведение (под, GPU `--backend warp --device cuda`)

```bash
# обучение ячейки
python -m callosum.experiments.cube_wrench.train --task cartpole --obs-delay-steps 2 \
  --partner-mode none --use-bijepa --bijepa-target-lead 3 --backend warp --device cuda \
  --num-envs 256 --rollout-steps 64 --total-updates 400 --eval-every 50 \
  --eval-episodes 32 --eval-envs 32 --seed 0 --exp-name lgrid_cartpole_K2_l3_s0 --runs-dir runs
# held-out eval
python -m callosum.experiments.coop_tasks.eval --checkpoint runs/lgrid_cartpole_K2_l3_s0/latest.pt \
  --input-mode predicted --backend warp --device cuda --episodes 128 --seed 0 \
  --out /workspace/callosum-results/leadgrid/lgrid_cartpole_K2_l3_s0_base0.json
# δ-проба
python scripts/analysis/probe_latent_staleness.py --collect \
  --checkpoint runs/lgrid_cartpole_K2_l3_s0/latest.pt --num-envs 32 --steps 500 \
  --backend warp --device cuda --out /workspace/callosum-results/staleness/stream_lgrid_cartpole_K2_l3_s0.pt
python scripts/analysis/probe_latent_staleness.py \
  --stream /workspace/callosum-results/staleness/stream_lgrid_cartpole_K2_l3_s0.pt \
  --out /workspace/callosum-results/staleness/staleness_lgrid_cartpole_K2_l3_s0.json
```

Артефакты: `/workspace/callosum-results/{staleness,leadgrid}/`, чекпойнты
`/workspace/callosum-runs/lgrid_*`.
