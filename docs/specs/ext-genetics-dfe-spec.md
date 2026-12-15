# Genesis Эпоха 1 — Спецификация расширения `genetics_ext` (`ext_id = 4`, 2-классовый DFE, *Muller's Ratchet*, *Mutational Meltdown* и *Genetic Rescue*)

> **Статус:** `Draft v1.0` — численно верифицированная спецификация (`14.12.2026`).  
> **Базовая платформа:** `genesis-epoch1-v0.2` (`schema_version = "2.0"`, `semantics_version = "2.0"`) + каркас подключаемых расширений [ADR-0003 v1.1](../adr/0003-extension-kernel-architecture.md) + базовые события `V0` (`region.kind = "component"`, `migration`).  
> **Идентификатор расширения:** `name = "genetics_ext"`, `ext_id = 4`, `priority = 200`, `state_schema_version = "1.0"`, диапазон `SplitMix64 purpose = [4_000_000 .. 4_999_999]`.  
> **Связанные документы:** [ADR-0003](../adr/0003-extension-kernel-architecture.md), [ext-virology-spec.md](ext-virology-spec.md), [epoch1-v0.2-spec.md](epoch1-v0.2-spec.md), [13_12_26-v02_scientific_experiments_e8_e11.md](../reports/13_12_26-v02_scientific_experiments_e8_e11.md).

---

## 0. Зачем нужен 2-классовый DFE и почему это расширение ADR-0003

### 0.1. Выявленное ограничение однородного 64-битного груза `v0.2`
Базовый 64-битный рецессивный груз в [recessive_load.py](../../src/genesis/core/recessive_load.py) отлично воспроизводит *Purifying Selection* и *Genetic Purging* (подтверждено в [V02-SCI E8](../reports/13_12_26-v02_scientific_experiments_e8_e11.md)), но **все 64 локуса имеют одинаковую силу отбора и доминирование** (`h_dom = 0.04`, `s_mort = 0.032`, `s_met = 0.12`).

Предварительное численное моделирование (`100` поколений, `20` повторов, материк `K = 300` vs малый остров `K = 20`) выявило фундаментальное следствие однородной модели:
- В однородном `v0.2` на малом острове (`K = 20`) отбор достаточно силён, чтобы **очистить гетерозиготы** (`het`: `1.90 → 1.15`) при **нулевой фиксации вредных аллелей (`fix = 0.00`)** и нулевом мутационном вырождении (`0/10` вымираний).
- Из-за этого при заносе `4` мигрантов с материка на остров **эффект *Genetic Rescue* в однородном `v0.2` не возникает** (`F1: −0.3%`, `+10 поколений: −0.4%`): материк несёт *больше* замаскированных рецессивов, а на острове нет фиксированного слабо-вредного груза для комплементации.

В реальной популяционной генетике *Genetic Purging* и *Mutational Meltdown / Genetic Rescue* сосуществуют за счёт **неоднородного распределения эффектов мутаций (DFE — Distribution of Fitness Effects)**:
1. **Класс `L` (сублетальные сильно рецессивные мутации, `64` диплоидных локуса):** низкое доминирование ($h_L = 0.02$), высокая ювенильная летальность ($s_{\text{mort},L} = 0.11$) → при инбридинге быстро выявляются в гомозиготе и **очищаются (*Genetic Purging*)**, почти никогда не фиксируются дрейфом.
2. **Класс `M` (слабо-вредные частично аддитивные мутации, `64` диплоидных локуса):** умеренное доминирование ($h_M = 0.15$), слабый метаболический и ювенильный эффект ($s_{\text{met},M} = 0.032$, $s_{\text{mort},M} = 0.0030$), высокая частота возникновения ($U_M = 0.256$) → плохо поддаются *purging*, **накапливаются и фиксируются дрейфом в малых изолятах** ($4 N_e h_M s_M \lesssim 1$), вызывая **мутационное вырождение (*Mutational Meltdown*)**, **необратимые щелчки храповика Мёллера (*Muller's Ratchet*)** в клонах и **выраженный доминантный гетерозис + *Genetic Rescue*** при притоке мигрантов.

### 0.2. Почему `genetics_ext` (`ext_id = 4`), а не правка `genesis.core`
1. **Нулевой риск для эталона `v0.2`:** базовый `genesis.core` (`recessive_load.py`, `GeneticsConfig`, `config_hash_sha256()`, `semantics_version = "2.0"`) остаётся **полностью нетронутым**.
2. **128 диплоидных локусов вместо тесных 64 бит:** две независимые пары `uint64` (`lethal_a/b`, `mild_a/b`) требуют лишь **`32` байта/агент** (`320 КБ` на `10k`) и `~0.03 мкс/агент` (4 SWAR `popcount64`), без квантования малых выборок на 16 битах.
3. **Нативная композиция с `virology`:** `genetics_ext` (`priority = 200`) и `virology` (`priority = 300`) коммутативно складываются в `CouplingPorts` (`ext_met_mult`, `ext_mort_hazard`) и используют одно и то же базовое событие `migration` из `V0`.
4. **Защита от двойного счёта:** валидатор `genetics_ext` по умолчанию требует `genetics.inbreeding_effect_mode == "off"` (явная ошибка `ValueError` при забытом базовом грузе, если не установлен флаг `allow_core_load_stacking: true`).

### 0.3. Поэтапный план реализации (`G1 → G2`)

| Этап | Область изменений | Главный проверяемый результат |
|---|---|---|
| **`G1`** *(модуль `genetics_ext`)* | `src/genesis/extensions/genetics_ext/` (`ext_id = 4`, `priority = 200`), 128-битный 2-классовый DFE (`lethal_a/b`, `mild_a/b`), `on_init` / `on_branch_attach` / `on_pre_metabolism` / `on_post_metabolism` / `on_post_actions`, 12 статических метрик (`min_load_mild`, `fixed_mild_loci`, ...) | Прохождение `C3-ext`/`C4-ext` (замкнутые леджеры, снапшоты, `pool_auto_grow`, композиция с `virology`), теорема монотонности `min_load_mild(t+1) >= min_load_mild(t)` в `asexual` (храповик Мёллера), оверхед `< 0.05 мкс/агент`. |
| **`G2`** *(научные серии `E16–E17`)* | Скрипты `E16` (*Purging vs Meltdown & Genetic Rescue* на `isolated_island` с `migration`) и `E17` (*Muller's Ratchet* в `asexual` vs `sexual`), 30-сидовые серии и научный отчёт | Статистическое подтверждение ($\alpha = 0.01$, Холм): одновременная очистка `L` + фиксация `M` на острове, достоверный прирост выживаемости/фитнеса после `migration` (+4 мигранта), монотонный дрейф `min_load_mild` в клонах. |

---

## 1. Структуры данных (`ExtensionState`) и `SplitMix64 purpose`

### 1.1. Персистентные массивы `ExtensionState.arrays`

| Массив (`arrays[key]`) | Форма и тип | Дефолт (`agent_array_defaults`) | Смысл |
|---|---|---:|---|
| `lethal_a` | `uint64[cap]` | `0` | Материнская хромосома класса `L` (64 сублетальных рецессивных локуса) |
| `lethal_b` | `uint64[cap]` | `0` | Отцовская хромосома класса `L` |
| `mild_a` | `uint64[cap]` | `0` | Материнская хромосома класса `M` (64 слабо-вредных аддитивных локуса) |
| `mild_b` | `uint64[cap]` | `0` | Отцовская хромосома класса `M` |

**Сеточные массивы:** не требуются (`0` байт). **Scratch-буферы:** не требуются.  
**Метаданные (`ExtensionState.meta`):** `cum_lethal_deaths_est` не хранится (смертность фиксируется централизованно ядром в `TickStats.deaths_ext`), `meta = {}` (полностью без лишнего состояния).  
**Бюджет памяти:** ровно **`32` байта/агент** (`320 КБ` на `10k`, `1.92 МБ` на `cap = 60k`).

### 1.2. Реестр `SplitMix64 purpose` (`ext_id = 4`, диапазон `4_000_000 .. 4_999_999`)

Все вызовы строго ключуются по `np.uint64(agent_id[slot])` (никогда не по `slot`, [ADR-0003 §3.5](../adr/0003-extension-kernel-architecture.md#35-изоляция-prng-и-пространство-кодов-splitmix64-purpose)):

| Диапазон `purpose` | Ключ `agent_id` | Назначение |
|---|---|---|
| `4_000_000 .. 4_000_063` | агент (`tick=0` / `state.tick`) | Инициализация 64 бит `lethal_a` с вероятностью `init_q_lethal` |
| `4_000_064 .. 4_000_127` | агент (`tick=0` / `state.tick`) | Инициализация 64 бит `lethal_b` с вероятностью `init_q_lethal` |
| `4_000_128 .. 4_000_191` | агент (`tick=0` / `state.tick`) | Инициализация 64 бит `mild_a` с вероятностью `init_q_mild` |
| `4_000_192 .. 4_000_255` | агент (`tick=0` / `state.tick`) | Инициализация 64 бит `mild_b` с вероятностью `init_q_mild` |
| `4_001_000 .. 4_001_003` | потомок `cid` | 64-битные маски свободной менделевской рекомбинации (`0: lethal_a`, `1: lethal_b`, `2: mild_a`, `3: mild_b`) |
| `4_100_000 + step` | потомок `cid` | Цикл Пуассона Кнута (`k ~ Poisson(64·mu_L)`, `step ≤ 64`) для гаметы `lethal_a` |
| `4_150_000 + step` | потомок `cid` | Цикл Пуассона Кнута для гаметы `lethal_b` |
| `4_200_000 + step` | потомок `cid` | Цикл Пуассона Кнута (`k ~ Poisson(64·mu_M)`) для гаметы `mild_a` |
| `4_250_000 + step` | потомок `cid` | Цикл Пуассона Кнута для гаметы `mild_b` |
| `4_300_000 + j` | потомок `cid` | Выбор позиций битов `0→1` (`j < k ≤ 64`) для `lethal_a` |
| `4_350_000 + j` | потомок `cid` | Выбор позиций битов `0→1` для `lethal_b` |
| `4_400_000 + j` | потомок `cid` | Выбор позиций битов `0→1` для `mild_a` |
| `4_450_000 + j` | потомок `cid` | Выбор позиций битов `0→1` для `mild_b` |

*(Глобальные вызовы `ext_global_u64` не используются — вся стохастика строго индивидуальна на агента.)*

---

## 2. Математическая модель и контракт фаз ADR-0003

### 2.1. Инициализация (`on_init` и `on_branch_attach`)
Для каждого живого агента `s` (`alive_by_id[:n_alive]`):
- каждый из 128 битов `lethal_a/b` независимо ставится в `1` с вероятностью `init_q_lethal`;
- каждый из 128 битов `mild_a/b` независимо ставится в `1` с вероятностью `init_q_mild`;
- в `on_init` передаётся `tick = 0`, в `on_branch_attach` — `tick = state.tick`; `state.food` и `state.energy` не изменяются.

### 2.2. Действие груза в фазе 3 (`on_pre_metabolism`)
Для каждого живого слота `s` (`alive_by_id[:n_alive]`):
1. Подсчёт гомо- и гетерозигот через SWAR `popcount64`:
   $$n_{\text{hom},L} = \text{popcount64}(\text{lethal\_a} \mathbin{\&} \text{lethal\_b}), \qquad n_{\text{het},L} = \text{popcount64}(\text{lethal\_a} \oplus \text{lethal\_b})$$
   $$n_{\text{hom},M} = \text{popcount64}(\text{mild\_a} \mathbin{\&} \text{mild\_b}), \qquad n_{\text{het},M} = \text{popcount64}(\text{mild\_a} \oplus \text{mild\_b})$$
2. Эффективный груз двух классов:
   $$L_L = n_{\text{hom},L} + h_L \cdot n_{\text{het},L}, \qquad L_M = n_{\text{hom},M} + h_M \cdot n_{\text{het},M}$$
3. **Метаболический налог (на протяжении всей жизни):**
   $$\text{met\_factor}(s) = 1.0 + s_{\text{met},L} \cdot L_L + s_{\text{met},M} \cdot L_M \ge 1.0$$
   `ports.ext_met_mult[s] *= met_factor`
   *(Математически коммутативно с `elder_met_slope` и `rest_discount` внутри фазы 3 и полностью закрыто в `EnergyLedger.tick_metabolism_burn`.)*
4. **Вероятностная смертность от груза (с точным учётом инкремента возраста фазы 3!):**
   Поскольку `_step_aging_and_metabolism_kernel` инкрементирует `a = age[s] + 1` **до** проверки `a < maturity_age`, расширение вычисляет `a_next = int(state.age[s]) + 1`:
   - если `a_next < maturity_age` (ювенильное окно `1 .. maturity_age - 1`):
     $$\lambda_{\text{mort}} = s_{\text{mort},L} \cdot L_L + s_{\text{mort},M} \cdot L_M$$
   - иначе (взрослые `a_next >= maturity_age`):
     $$\lambda_{\text{mort}} = s_{\text{mort\_adult},M} \cdot L_M \qquad (\text{по умолчанию } s_{\text{mort\_adult},M} = 0.0)$$
   - при $\lambda_{\text{mort}} > 0$:
     $$h_{\text{gen}} = 1.0 - \exp(-\lambda_{\text{mort}}), \qquad \text{ports.ext\_mort\_hazard}[s] \leftarrow h_{\text{old}} + h_{\text{gen}} \cdot (1.0 - h_{\text{old}})$$
   *(При `metabolism_enabled = False` фаза 3 не применяет `ext_met_mult` и `ext_mort_hazard` согласно ADR-0003 §3.4.)*

### 2.3. Очистка слотов (`on_post_metabolism`)
Для каждого умершего `s = died_slot[i]` (`i < died_count`):
`lethal_a[s] = 0; lethal_b[s] = 0; mild_a[s] = 0; mild_b[s] = 0`.

### 2.4. Наследование, рекомбинация и односторонние мутации `0 → 1` (`on_post_actions`)
Для каждого новорождённого `i < born_count` (`c = born_slot[i]`, `pa = born_parent_a_slot[i]`, `pb = born_parent_b_slot[i]`, `cid = uint64(born_agent_id[i])`):
- **Половой режим (`pb >= 0`):** независимая свободная менделевская рекомбинация для класса `L` (`mask_a, mask_b`) и класса `M` (`mask_c, mask_d`), затем односторонние пуассоновские мутации `0 → 1` с интенсивностями `64 · mu_lethal` и `64 · mu_mild` на гамету (`_apply_de_novo_poisson`).
- **Бесполый режим (`pb < 0`):** прямое клональное копирование `(lethal_a[pa], lethal_b[pa], mild_a[pa], mild_b[pa])` + те же односторонние пуассоновские мутации `0 → 1` без рекомбинации.

> **Теорема монотонности храповика Мёллера (инвариант автотеста `G1`):** в бесполом режиме (`reproduction.mode = "asexual"`) без внешней миграции при `n_alive > 0` величины `min_load_lethal(t)`, `min_load_mild(t)` и `min_load_total(t)` **математически не убывают** на каждом тике ($k_{\min}(t+1) \ge k_{\min}(t)$), поскольку копирование с операцией `|=` не способно уменьшить число единичных битов, а смерть лишь удаляет элементы из множества. В половом режиме менделевская рекомбинация способна *снижать* $k_{\min}(t)$.

---

## 3. Численная верификация калибровочных параметров (`DFE_C2`)

### 3.1. Аналитическая согласованность с эталоном `v0.2`
Для калиброванных дефолтов (`maturity_age = 15`, т.е. ровно `14` ювенильных тиков `a_next ∈ {1 .. 14}`):
- **Класс `L` (`64` сублетальных):** `init_q_lethal = 0.012`, `mu_lethal = 0.0003`, `h_lethal = 0.02`, `s_mort_lethal = 0.11` ($e^{-14\cdot 0.11} = 0.214$, т.е. `78.6%` ювенильной летальности гомозиготы), `s_met_lethal = 0.14`:
  - ювенильные летальные эквиваленты $B_{\text{juv},L} = 64 \cdot (14 \cdot 0.11) \cdot (1 - 2\cdot 0.02) \cdot 0.012 = \mathbf{1.135}$;
  - метаболический инбредный груз $\kappa_{\text{met},L} = 64 \cdot 0.14 \cdot 0.96 \cdot 0.012 = \mathbf{0.103}$;
  - диплоидная скорость мутаций $U_L = 128 \cdot 0.0003 = 0.0384$ / рождение.
- **Класс `M` (`64` слабо-вредных):** `init_q_mild = 0.05`, `mu_mild = 0.0020`, `h_mild = 0.15`, `s_mort_mild = 0.0030` (`4.1%` ювенильной гибели гомозиготы), `s_met_mild = 0.032` (`+3.2%` метаболизма на гомозиготу, `+0.48%` на гетерозиготу):
  - $B_{\text{juv},M} = 64 \cdot (14 \cdot 0.003) \cdot (1 - 2\cdot 0.15) \cdot 0.05 = \mathbf{0.094}$;
  - $\kappa_{\text{met},M} = 64 \cdot 0.032 \cdot 0.70 \cdot 0.05 = \mathbf{0.072}$;
  - $U_M = 128 \cdot 0.0020 = 0.256$ / рождение.
- **Суммарный стартовый инбредный груз:** $B_{\text{juv}} = \mathbf{1.229}$ и $\kappa_{\text{met}} = \mathbf{0.175}$ — полностью сопоставимы с эталоном `v0.2` (`B_juv = 0.85–1.10`, `kappa_met = 0.212`).

### 3.2. Сравнительная численная верификация: `v0.2 uniform` vs `genetics_ext` (`DFE_C2`)
*(Симуляция диплоидной популяции на `100` поколениях ≈ `3 500` тиков Genesis, `10` повторов на режим; тест Genetic Rescue — `20` повторов, `K_island = 20`, изоляция `70` поколений + `4` мигранта с материка `K = 300`):*

| Режим (`g = 100`) | Модель | Выж. | `w` | `+met` | `L`: `hom / het / fix` | `M`: `hom / het / fix` | `min_load_M` |
|---|---|---:|---:|---:|---|---|---:|
| Материк (`K = 300`, половой) | `v0.2 uniform` | `10/10` | `0.937` | `+1.3%` | `0.03 / 1.90 / 0.00` | — | — |
| | **`DFE_C2`** | **`10/10`** | **`0.787`** | **`+7.7%`** | **`0.01 / 0.81 / 0.00`** | **`0.72 / 10.53 / 0.00`** | **`3.8`** |
| Остров (`K = 60`, половой) | `v0.2 uniform` | `10/10` | `0.933` | `+1.5%` | `0.06 / 1.54 / 0.00` | — | — |
| | **`DFE_C2`** | **`10/10`** | **`0.779`** | **`+8.2%`** | **`0.01 / 0.58 / 0.00`** | **`1.17 / 8.58 / 0.00`** | **`5.2`** |
| Малый остров (`K = 20`, половой) | `v0.2 uniform` | `10/10` | `0.918` | `+2.0%` | `0.12 / 1.15 / 0.00` | — | — |
| | **`DFE_C2`** | **`10/10`** | **`0.610`** | **`+17.5%`** | **`0.02 / 0.43 / 0.00`** *(−47% purging!)* | **`4.39 / 6.40 / 2.50`** *(фиксация!)* | **`10.3`** |
| Малый остров + демо-связь (`K = 20`) | `v0.2 uniform` | `10/10` | `0.917` | `+2.0%` | `0.12 / 1.12 / 0.00` | — | — |
| | **`DFE_C2`** | **`7/10`** *(30% meltdown)* | **`0.606`** | **`+17.2%`** | **`0.04 / 0.53 / 0.00`** | **`4.41 / 5.10 / 2.43`** | **`9.9`** |
| Клоны (`K = 60`, `asexual`) | `v0.2 uniform` | `10/10` | `0.840` | `+3.3%` | `0.01 / 6.55 / 0.00` | — | — |
| | **`DFE_C2`** | **`10/10`** | **`0.668`** | **`+12.2%`** | **`0.00 / 2.22 / 0.00`** | **`0.70 / 19.38 / 0.00`** | **`16.6`** *(3.2× щелчки!)* |

**Тест *Genetic Rescue* и доминантного гетерозиса (`K_island = 20`, `70` поколений изоляции, `+4` мигранта с материка `K = 300`, `20` повторов):**

| Метрика | `v0.2 uniform` | **`genetics_ext` (`DFE_C2`)** |
|---|---:|---:|
| Фитнес до миграции (`w_before`) | `0.948` | `0.688` (`hom_M = 3.10`) |
| **Гибрид F1 (резидент × мигрант)** | `0.944` (`−0.3%`) | **`0.808` (`+17.3%`**, `hom_M → 0.46`, **−85%**) |
| **Эффект через `+10` поколений vs контроль** | `0.931` vs `0.934` (`−0.4%`) | **`0.693` vs `0.668` (`+3.6%`)**, `fixed_M`: **`1.25 → 0.20` (−84%)** |

---

## 4. Конфигурация YAML и статическая схема метрик

### 4.1. Конфигурация `GeneticsExtConfig`

```yaml
tier: advanced
genetics:
  inbreeding_effect_mode: "off"   # обязательно "off" (иначе ошибка двойного счёта!)

extensions:
  genetics_ext:
    enabled: true
    allow_core_load_stacking: false
    # Класс L: 64 сублетальных сильно рецессивных локуса (Purging)
    init_q_lethal: 0.012
    mu_lethal: 0.0003
    h_lethal: 0.02
    s_mort_lethal: 0.11
    s_met_lethal: 0.14
    # Класс M: 64 слабо-вредных частично аддитивных локуса (Drift / Meltdown / Ratchet / Rescue)
    init_q_mild: 0.05
    mu_mild: 0.0020
    h_mild: 0.15
    s_mort_mild: 0.0030
    s_met_mild: 0.032
    s_mort_adult_mild: 0.0        # опциональная взрослая смертность от класса M
```

**Валидация (`validate_config(sim_cfg, ext_cfg)`):**
- все `init_q_*`, `h_*`, `mu_*` ∈ `[0.0, 1.0]`; все `s_*` ≥ `0.0`;
- если `not allow_core_load_stacking` и `sim_cfg.genetics.inbreeding_effect_mode != "off"` → `ValueError`.

### 4.2. Статическая схема метрик (`metric_columns()`, префикс `ext_genetics_ext_*`)
Все `12` колонок вычисляются за один `@njit`-проход по `alive_by_id[:n_alive]` (с явной защитой **`if n_alive == 0: return 0 / 0.0`**, чтобы побитовое `AND` по пустому множеству никогда не возвращало `64` фиксированных локуса!):
- `ext_genetics_ext_mean_n_hom_lethal`, `ext_genetics_ext_mean_n_het_lethal`, `ext_genetics_ext_fixed_lethal_loci` (`popcount64(AND_all(lethal_a & lethal_b))`);
- `ext_genetics_ext_mean_n_hom_mild`, `ext_genetics_ext_mean_n_het_mild`, `ext_genetics_ext_fixed_mild_loci` (`popcount64(AND_all(mild_a & mild_b))`);
- `ext_genetics_ext_min_load_lethal`, `ext_genetics_ext_min_load_mild`, `ext_genetics_ext_min_load_total` (минимум `2·n_hom + n_het` по живым — точный счётчик щелчков храповика Мёллера);
- `ext_genetics_ext_mean_met_load_mult` (средний множитель `1 + s_met_L·L_L + s_met_M·L_M`);
- `ext_genetics_ext_lethal_allele_freq`, `ext_genetics_ext_mild_allele_freq` (средняя частота вредного аллеля `q ∈ [0, 1]` на локус).

---

## 5. Научная программа верификации (этап `G2`: эксперименты `E16–E17`)

Проводятся по стандарту `V02-SCI` (`N = 30` парных сидов, $\alpha = 0.01$, Холм, нейтральные контроли `neutral_0/1`):

1. **`E16` — Одновременный *Genetic Purging* + *Mutational Meltdown* и *Genetic Rescue* на острове:**
   - Карта `isolated_island` в компактной конфигурации **`64×64`** (или `96×96` с уменьшенной ёмкостью острова через `biome_overrides` / `min_island_cells` так, чтобы предшоковая медиана численности острова попадала в целевой режим **`N_isl ∈ [20, 40]`**, поскольку дефолтный `96×96` из [V02-PERF](../reports/13_12_26-v02_benchmarks_and_extreme_stress.md) держит `N_isl ≈ 75–82`, где по §3.2 фиксация класса `M` ещё близка к нулю!), горизонт `2 500` тиков, `genetics_ext` включён с тика `0` (`inbreeding_effect_mode = "off"`).
   - Парное A/B-ветвление на тике `1 500`:
     - **Ветвь `A` (контроль изоляции):** без миграции (`1 501 .. 2 500`).
     - **Ветвь `B` (*Genetic Rescue*):** базовое событие `migration` (`V0`) на тике `1 501` — перенос `4` случайных агентов с `component: "mainland"` на `component: "island"`.
   - Покомпонентные метрики (раздельно `mainland` и `island`, с учётом пространственной вязкости из `V02-PERF`):
     - *$H_{1a}$ (дивергенция классов `L` vs `M` к тику `1 500`):* на острове `island_mean_n_het_lethal` значимо ниже, чем на материке (*Purging*), тогда как `island_mean_n_hom_mild` и `island_fixed_mild_loci` значимо выше (*Drift / Meltdown*).
     - *$H_{1b}$ (эффект *Genetic Rescue* `B − A` на окне `1 501 .. 2 500`):* приток `4` мигрантов значимо снижает `island_fixed_mild_loci` и `island_mean_n_hom_mild`, снижает долю вымираний острова и повышает равновесную численность `island_pop` против ветви `A`.
2. **`E17` — Храповик Мёллера (*Muller's Ratchet*: `asexual` vs `sexual`):**
   - Карта `two_oases` (`64×64`, `2 000` тиков), `reproduction.mode = "asexual"` vs `"sexual"` с `genetics_ext`.
   - *Гипотеза:* в `asexual` `min_load_mild` монотонно растёт (необратимые щелчки) и к тику `2 000` значимо превышает `sexual`, а `mean_met_load_mult` и смертность **`TickStats.deaths_ext`** (при `inbreeding_effect_mode = "off"` базовый счётчик `deaths_load == 0`) / голода значимо выше при чистых нейтральных маркерах `neutral_0/1`.

---

## 6. Проверка покрытия контракта ADR-0003

- Используются только штатные хуки `on_init`, `on_branch_attach`, `on_pool_grow`, `on_pre_metabolism`, `on_post_metabolism`, `on_post_actions` и 2 порта (`ext_met_mult`, `ext_mort_hazard`).
- Нулевые изменения базового ядра `genesis.core` сверх этапа `V0` (`ADR-0003` + `migration` + `region: component`).
- Полная совместимость при одновременном запуске `genetics_ext` (`priority = 200`) + `virology` (`priority = 300`) — в частности, позволяет расширить `E12` совместным тестом *Genetic Rescue* сразу по MHC и по DFE.
