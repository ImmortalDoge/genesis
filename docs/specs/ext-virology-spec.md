# Genesis Эпоха 1 — Спецификация расширения `virology` (`ext_id = 1`, `ADR-0003 v1.1`)

> **Статус:** `Draft v1.1` — ревизия после математического и инженерного ревью (`14.12.2026`, численно калиброванная динамика `V1–V3`).  
> **Базовая платформа:** `genesis-epoch1-v0.2` (`schema_version = "2.0"`, `semantics_version = "2.0"`) + каркас подключаемых расширений [ADR-0003](../adr/0003-extension-kernel-architecture.md).  
> **Идентификатор расширения:** `name = "virology"`, `ext_id = 1`, `priority = 300`, `state_schema_version = "1.0"`, диапазон `SplitMix64 purpose = [1_000_000 .. 1_999_999]`.  
> **Связанные документы:** [ADR-0003](../adr/0003-extension-kernel-architecture.md), [EPOCH_ROADMAP.md](../EPOCH_ROADMAP.md), [epoch1-v0.2-spec.md](epoch1-v0.2-spec.md), [SIMULATION_REFERENCE.md](../SIMULATION_REFERENCE.md).

---

## 0. Философия модели и поэтапный план поставки (`V0 → V4`)

### 0.1. Вирус как неживой молекулярный репликатор
В отличие от классических эпидемиологических SIR-моделей с булевым флагом `infected`, в Genesis вирус моделируется **механистически — как неживой репликатор на границе информации и термодинамики**:
1. **Нет собственного метаболизма, поведения и Utility AI:** вне клетки вирус — это внеклеточная концентрация «информационной пыльцы» (`env_virion[H, W]`), пассивно распадающаяся под действием температуры (с учётом сезонности и `climate_shift`) и сухости.
2. **Паразитизм на чужом энергобюджете:** репликация внутри хозяина и разгон адаптивного иммунитета напрямую расходуют энергию агента через `ports.ext_energy_drain` (строго учитывается в замкнутом `EnergyLedger.tick_ext_energy_drain`).
3. **Молекулярный «ключ-замок» на `uint64` и острая динамика иммунитета:** диплоидные 64-битные иммунные аллели хозяина (`mhc_a, mhc_b`) и кольцевой буфер памяти (`imm_mem[4]`) управляют разгоном внутрихозяинного адаптивного ответа (`imm_act`) по расстоянию Хэмминга (SWAR `popcount64`), порождая **реальную острую волну (*рост → пик → клиренс → память*)**, **сверхдоминирование MHC (*Overdominance Heterosis*)**, **антигенный дрейф** и **динамику Красной Королевы**.
4. **Граница между болезнью и геномом:** на этапе `V3` вирус получает эволюционирующую склонность к латентности (лизогении) и способен встраиваться в зародышевую линию хозяина как **эндогенный ретровирус (ERV)** — передаваться менделевски, защищать от родственных штаммов (*superinfection exclusion*) и реактивироваться при голодном стрессе.

### 0.2. Пять логических этапов реализации

Каждый этап является автономным инкрементом со своими тестами, замкнутыми леджерами и проверяемым научным эффектом:

| Этап | Область изменений | Главный проверяемый результат |
|---|---|---|
| **`V0`** *(пререквизит)* | Каркас [ADR-0003](../adr/0003-extension-kernel-architecture.md) (`src/genesis/extensions/{base,registry}.py`, `CouplingPorts`, `TickLifecycleBuffers`, 2D-поддержка `grow_agent_arrays`, `OUTCOME_DIED_EXT = 10`, `ext:<name>:<kind>`, `ext_global_u64`, снапшоты и `reconcile_extensions`) **плюс 2 общих дополнения `EventEngine`/`config.py`:** `region.kind = "component"` и базовое one-shot событие **`migration`** | Прохождение всех 4 гейтов **`C1-ext` — `C4-ext`** (`0` битов расхождения при `extensions: {}`, оверхед `< 1.5%`, `forkserver`, `NoOpExtension`), юнит-тесты `region: component` и `migration` с сохранением леджеров и `agent_count`. |
| **`V1`** *(базовый репликатор)* | Модуль `src/genesis/extensions/virology/`: диплоидный 64-бит **MHC** (`mhc_a/b`), адаптивный титр `imm_act`, иммунная память (`imm_mem[4]`), 2D внутрихозяинная динамика `(V_t, imm_act)`, внеклеточные вирионы `env_virion[H, W]` с сезонно-климатическим распадом, 3 канала передачи (1-кольцо `G1` с буфером `256`, среда с резервуарным обновлением метаданных, вертикальная материнская + посмертный выброс), блокировка `ext_mate_eligible`, `ext:virology:seed_outbreak` | Замкнутые `FoodLedger`/`EnergyLedger`, детерминизм и порядок-независимость передачи, воспроизводимые острые волны эпидемии с реальным выздоровлением (`cum_recoveries > 0`), защита памятью, профилирование `10k` (`≥ 15 тик/с`). |
| **`V2`** *(коэволюция штаммов)* | Мутации антигена (`antigenic escape`), эволюция вирулентности $\nu \in [0, 1]$ с выпуклым trade-off Андерсона–Мэя ($g(\nu)$ против $k_{\text{mort}}\nu^{\gamma_\nu}$ и `ext_move_cost_mult`), опциональная суперинфекция / реассортация штаммов (`ACTIVE` в шаге 2) | Эмерджентный антигенный дрейф раньше естественного угасания памяти, циклы Красной Королевы, дивергенция равновесной вирулентности $\bar{\nu}$ в плотной vs разреженной среде, рост гетерозиготности MHC выше нейтрального контроля. |
| **`V3`** *(латентность, ERV и HGT)* | 3-я ось штамма — латентность $\ell \in [0, 1]$, переход `ACTIVE ↔ LATENT`, стрессовая реактивация при голоде/зиме, эндогенизация в геном хозяина (**ERV** с `erv_virulence`: менделевское наследование + *superinfection exclusion*), опциональный безопасный **HGT** по 4 генам (без `GENE_STORAGE`, `hgt_enabled = False`) | Персистенция вируса через «бутылочные горлышки» зимы и малых островов, эволюция $\bar{\ell}$ в сезонном климате, симбиотическая защита от ERV, `0` нарушений `energy <= E_max`. |
| **`V4`** *(визуализация и наука)* | Запись `ext_replay.bin.gz` (`env_virion`, `inf_state`, `mhc_het`) + поддержка в JS-фронтенде Web Viewer (`binary_codec.js`, `renderer.js`, `main.js`) + 4 предзаданных 30-сидовых эксперимента **`E12–E15`** ($\alpha = 0.01$, Холм) и научный отчёт | Статистическая верификация: «остров vs материк + Genetic Rescue» (`E12`), «Красная Королева и сверхдоминирование MHC» (`E13`), «trade-off вирулентности» (`E14`), «латентность/ERV в сезонном климате» (`E15`). |

---

## 1. Структуры данных (`ExtensionState`), бюджет памяти и `purpose`-коды

### 1.1. Персистентные массивы `ExtensionState.arrays`

Ключевое архитектурное решение: **характеристики текущего штамма хранятся прямо в SoA-массивах заражённого агента (и доминирующего штамма клетки)**, без глобального словаря штаммов и сборщика мусора в горячем цикле. Это даёт $O(1)$ доступ в `@njit`, нулевые аллокации и полноценное пространство антигенов $2^{64}$.

| Массив (`arrays[key]`) | Форма и тип | Дефолт (`agent_array_defaults`) | Этап | Смысл |
|---|---|---:|:---:|---|
| `mhc_a` | `uint64[cap]` | `0` | `V1` | Материнский 64-битный иммунный аллель (MHC) |
| `mhc_b` | `uint64[cap]` | `0` | `V1` | Отцовский 64-битный иммунный аллель (MHC) |
| `inf_state` | `uint8[cap]` | `0` | `V1` | `0 = SUSCEPTIBLE`, `1 = ACTIVE`, `2 = LATENT` (`V3`) |
| `viral_load` | `float64[cap]` | `0.0` | `V1` | Текущая вирусная нагрузка $V_t \in [0, V_{\max}]$ |
| `imm_act` | `float32[cap]` | `0.0` | `V1` | Текущий внутрихозяинный адаптивный иммунный ответ $A_t \in [0, 1]$ |
| `virus_antigen` | `uint64[cap]` | `0` | `V1` | 64-битный антиген текущего (активного/латентного) штамма |
| `virus_clade_antigen` | `uint64[cap]` | `0` | `V2` | Якорный 64-битный антиген текущей клады `virus_strain_id` (для точного `strain_split_hamming`) |
| `virus_virulence` | `float32[cap]` | `0.0` | `V1` | Вирулентность штамма $\nu \in [0, 1]$ |
| `virus_latency` | `float32[cap]` | `0.0` | `V3` | Склонность штамма к латентности $\ell \in [0, 1]$ *(в `V1–V2` = `0.0`)* |
| `virus_strain_id` | `int32[cap]` | `0` | `V1` | Родословный идентификатор клады штамма (для филогении) |
| `imm_mem` | `uint64[cap, 4]` | `0` | `V1` | Кольцевой буфер последних `4` перенесённых антигенов *(2D!)* |
| `imm_mem_tick` | `int32[cap, 4]` | `-1` | `V1` | Тик выздоровления (`-1` = пустой слот памяти) *(2D!)* |
| `imm_mem_ptr` | `uint8[cap]` | `0` | `V1` | Индекс следующей записи в кольцевой буфер `0..3` |
| `erv_antigen` | `uint64[cap]` | `0` | `V3` | Антиген эндогенного ретровируса, встроенного в геном хозяина |
| `erv_virulence` | `float32[cap]` | `0.0` | `V3` | Сохранённая вирулентность встроенного ERV (для реактивации) |
| `erv_flags` | `uint8[cap]` | `0` | `V3` | Биты ERV: `bit 0 = has_erv`, `bit 1 = silenced` (дефектный/приручённый, не реактивируется) |
| `erv_strain_id` | `int32[cap]` | `0` | `V3` | Родословный `strain_id` встроенного ERV (восстанавливается при реактивации) |
| `hgt_gene_idx` | `int8[cap]` | `-1` | `V3` | Индекс захваченного гена (`0, 2, 3, 4`; `-1` = нет; **`GENE_STORAGE=1` запрещён**) |
| `hgt_gene_val` | `float32[cap]` | `0.0` | `V3` | Значение захваченного гена для редкой трансдукции (`hgt_enabled`) |
| `env_virion` | `float64[H, W]` | *(grid)* | `V1` | Концентрация внеклеточных вирионов в клетке $[0, V_{\text{env,max}}]$ |
| `env_antigen` | `uint64[H, W]` | *(grid)* | `V1` | 64-битный антиген доминирующего штамма клетки |
| `env_clade_antigen` | `uint64[H, W]` | *(grid)* | `V2` | Якорный 64-битный антиген клады доминирующего штамма клетки |
| `env_virulence` | `float32[H, W]` | *(grid)* | `V1` | Вирулентность доминирующего штамма клетки |
| `env_latency` | `float32[H, W]` | *(grid)* | `V3` | Латентность доминирующего штамма клетки |
| `env_strain_id` | `int32[H, W]` | *(grid)* | `V1` | `strain_id` доминирующего штамма клетки |

> **Требование к `V0`:** `ExtensionState.grow_agent_arrays(old_cap, new_cap)` обязан поддерживать произвольные массивы вида `(cap, *trailing_dims)`, включая 2D-буферы `imm_mem[cap, 4]` и `imm_mem_tick[cap, 4]`.

**Несериализуемые буферы (`ExtensionState.scratch`, синхронизируются при `on_pool_grow`):**
- `pend_inf_state: uint8[cap]`, `pend_antigen: uint64[cap]`, `pend_clade_antigen: uint64[cap]`, `pend_virulence: float32[cap]`, `pend_latency: float32[cap]`, `pend_strain_id: int32[cap]`, `pend_load: float64[cap]`, `pend_hgt_idx: int8[cap]`, `pend_hgt_val: float32[cap]` — двухфазный буфер синхронного коммита новых заражений в `on_post_actions` (исключает мгновенные цепочки передачи за 1 тик и зависимость от порядка обхода).
- `donor_slots: int32[256]`, `donor_aids: int64[256]`, `donor_weights: float64[256]` — фиксированные локальные буферы на **`256`** доноров (по стандарту `matching.py` / `decision.py`, с запасом над максимальным 1-кольцом `9 × max_density ≈ 108`, что полностью исключает усечение в порядке `cell_head`).
- `cell_shed_seq: int32[H * W]` — потиковый счётчик обращений клетки (сбрасывается в `0` в начале `on_post_metabolism` и `on_post_actions`) для детерминированного резервуарного обновления метаданных `env_*`.

**Метаданные (`ExtensionState.meta`):**
- `next_strain_id: int` (начинается с `1000`, чтобы не пересекаться со стартовыми `strain_id` событий), `cum_infections: int`, `cum_recoveries: int`, `cum_vertical_infections: int`, `cum_erv_integrations: int`.

**Бюджет памяти:** `116` байт/агент персистентных + `~33` байт/агент scratch (`~1.5 МБ` на `10k`, `~9.0 МБ` на `cap = 60k`) + `32` байт/клетка (`~820 КБ` на `160×160`) — `< 2%` от текущего RSS `482 МБ`.

### 1.2. Реестр `SplitMix64 purpose` (`ext_id = 1`, диапазон `1_000_000 .. 1_999_999`)

В строгом соответствии с [ADR-0003 §3.5](../adr/0003-extension-kernel-architecture.md#35-изоляция-prng-и-пространство-кодов-splitmix64-purpose), все агентские вызовы используют **только `np.uint64(agent_id[slot])`** (никогда `slot`), а глобальные — `ext_global_u64(sim_seed, tick, ext_id=1, draw_index)`.

| Код `purpose` | Ключ `agent_id` | Этап | Назначение |
|---|---|---:|---|
| `1_000_001`, `1_000_002` | агент (`tick=0` / `state.tick`) | `V1` | Выбор стартовых аллелей `mhc_a`, `mhc_b` из пула `init_mhc_alleles` (или 64-бит случайных при `0`) |
| `1_000_010`, `1_000_011` | потомок `cid` | `V1` | Менделевский выбор `mhc_a` от матери (`10`) и `mhc_b` от отца (`11`) |
| `1_000_012` .. `1_000_015` | потомок `cid` | `V1` | Триггер (`12`, `14`) и позиция бита (`13`, `15`) точечной мутации `mhc_a` / `mhc_b` |
| `1_000_020`, `1_000_021` | потомок `cid` | `V1/V3` | Вероятность материнской вертикальной передачи от `ACTIVE` (`20`) и от `LATENT` (`21`, в `V3`) |
| `1_000_030` .. `1_000_032` | реципиент | `V1` | Контактное заражение (`30`), выбор донора после сортировки по `agent_id` (`31`), средовое заражение (`32`) |
| `1_000_040` .. `1_000_049` | реципиент *(при передаче)* | `V2/V3` | Антиген (`40` триггер, `41` бит), вирулентность (`42` триггер, `43..44` Box–Muller), суперинфекция (`45` триггер, `46` маска реассортации), латентность $\ell$ (`47` триггер, `48..49` Box–Muller) |
| `1_000_050` .. `1_000_055` | носитель *(внутри тика)* | `V2` | Внутрихозяинная мутация антигена (`50` триггер, `51` бит) и вирулентности (`52` триггер, `53..54` Box–Muller) |
| `1_000_060` .. `1_000_072` | носитель / потомок | `V3` | Вход в латентность (`60`), реактивация `LATENT` (`61`), интеграция ERV (`62`), наследование ERV от матери (`63`), от отца (`64`), тай-брейк двух ERV (`65`), сайленсинг ERV (`66`), реактивация ERV (`67`), захват HGT (`68` триггер, `69` выбор из 4 генов), применение HGT к потомку (`70`) |

Глобальные `ext_global_u64(..., ext_id=1, draw_index)` (полное `uint64`-пространство `draw_index`):
- `draw_index = 0 .. K_mhc - 1` (`tick = 0`): генерация фиксированного пула `K_mhc` полиморфных 64-битных аллелей MHC (единый пул и для `on_init`, и для `on_branch_attach`);
- `draw_index = 1_000_000 + event_idx * 10_000 + k`: выборка без возвращения в событии `ext:virology:seed_outbreak` (сдвиг по `event_idx` исключает коллизию, когда два `seed_outbreak` срабатывают на одном тике, как материк + остров в `E12`);
- `draw_index = 2_000_000 + strain_id` (`tick = 0`): генерация детерминированного 64-битного антигена штамма по `strain_id` (если явный `antigen_hex` не задан);
- `draw_index = 1_000_000_000 + cell_idx * 1_000 + seq` (Hook 3 `necro-transmission`) и `2_000_000_000 + cell_idx * 1_000 + seq` (Hook 5 `shedding`): раздельные безколлизионные домены вероятностного резервуарного обновления доминирующих метаданных клетки `(env_antigen, env_clade_antigen, ...)`.

---

## 2. Математическая модель по этапам

### 2.1. Этап `V1`: Иммунитет MHC, адаптивный титр `imm_act`, память и 3 канала передачи

#### A. Полиморфизм и наследование MHC
1. **Стартовый пул (`on_init` / `on_branch_attach`):**
   - Если `init_mhc_alleles > 0` (по умолчанию `16`), генерируется фиксированный пул из `K = init_mhc_alleles` различных `uint64`-аллелей через `ext_global_u64(sim_seed, 0, 1, k)`.
   - Каждый агент независимо получает `mhc_a = pool[u64 % K]` и `mhc_b = pool[u64 % K]` (ключ `tick = 0` в `on_init`, `tick = state.tick` в `on_branch_attach`; начальная ожидаемая гетерозиготность $H_e = 1 - 1/K = 0.9375$; при `init_mhc_alleles == 0` каждый аллель независим `uint64`).
   - *Зачем конечный пул `K = 16`?* Чтобы дрейф и инбридинг на малых островах реально создавали гомозиготы `mhc_a == mhc_b` и потерю аллельного разнообразия $N_e = 1 / \sum p_i^2$ за `500` тиков.
2. **Наследование (`on_post_actions`, по `born_slot[:born_count]`):**
   - В половом режиме (`born_parent_b_slot >= 0`): `mhc_a` выбирается 50/50 из `(mhc_a, mhc_b)` матери (`born_parent_a_slot`), `mhc_b` — 50/50 из `(mhc_a, mhc_b)` отца (`born_parent_b_slot`).
   - В бесполом режиме (`born_parent_b_slot < 0`): клональное копирование `(mhc_a, mhc_b)` от родителя.
   - На каждую хромосому с вероятностью `p_mhc_mut` (`0.002`) выполняется симметричная точечная мутация: `chrom ^= uint64(1) << (u64 & 63)`.

#### B. Распознавание антигена (MHC + память) и 2D-динамика острой инфекции `(V_t, imm_act)`
Для активной инфекции с антигеном $A_v$:
1. **Врождённое диплоидное распознавание MHC (источник *Overdominance Heterosis*):**
   $$d_{\text{mhc}} = \min\Big(\text{popcount64}(A_v \oplus \text{mhc\_a}),\; \text{popcount64}(A_v \oplus \text{mhc\_b})\Big)$$
   *(На этапе `V3`, если у агента `erv_flags & 1 != 0`, в этот же `min` добавляется `popcount64(A_v ^ erv_antigen)` — симбиотическое исключение суперинфекции!)*
   $$r_{\text{mhc}} = \frac{1}{1 + \exp\big(\beta_{\text{mhc}} \cdot (d_{\text{mhc}} - d_{0,\text{mhc}})\big)}$$
   При $d_{0,\text{mhc}} = 28.0$, $\beta_{\text{mhc}} = 0.35$: среднее случайное совпадение гомозиготы ($d = 32$) даёт $r_{\text{mhc}} \approx 0.20$, среднее гетерозиготы ($d \approx 30$) — $0.33$, хорошее ($d = 28$) — $0.50$, сильное ($d = 24$) — $0.80$.
2. **Адаптивная иммунная память (`imm_mem[slot, 0..3]`):**
   $$r_{\text{mem}} = \max_{m \in \{0..3\},\; t_m \ge 0} \left[\exp\big(-\lambda_{\text{imm}} \cdot (t - t_m)\big) \cdot \frac{1}{1 + \exp\big(\beta_{\text{mem}} \cdot (d_m - d_{0,\text{mem}})\big)}\right]$$
   где $d_m = \text{popcount64}(A_v \oplus \text{imm\_mem}[m])$, $d_{0,\text{mem}} = 4.0$, $\beta_{\text{mem}} = 1.1$, $\lambda_{\text{imm}} = 0.0025$ (полураспад памяти ~277 тиков — дольше средней жизни агента). Точный повторный штамм ($d_m = 0$) даёт $r_{\text{mem}} \approx 0.99$, `4` мутации битов снижают защиту до `0.50`, а `6–8` мутаций обеспечивают полноценное ускользание (*antigenic escape*) раньше естественного угасания памяти.
3. **Энергетический фактор иммунитета (синергия голода и болезней):**
   $$f_E = \text{clip}_{[f_{E,\min},\, 1.0]}\!\left(\frac{E_{\text{slot}}}{E_{\text{ref,imm}}}\right)$$
4. **Нарастание адаптивного иммунного титра `imm_act` (с насыщением Михаэлиса–Ментен по антигену):**
   $$\text{stim}(V_t) = \frac{V_t}{V_t + k_{v,\text{act}}}, \qquad A_{t+1} = \text{clip}_{[0, 1]}\!\Big(A_t + \big(k_{\text{act,mhc}} \cdot r_{\text{mhc}} + k_{\text{act,mem}} \cdot r_{\text{mem}}\big) \cdot \text{stim}(V_t) \cdot f_E - \delta_{\text{act}} \cdot A_t\Big)$$
   Насыщение `V_t / (V_t + k_v_act)` гарантирует, что адаптивный ответ не схлопывается раньше полного клиренса (исключая артефактное лотко-вольтерровское «зависание» на $V^* > V_{\text{clear}}$).
5. **Эффективный клиренс и логистическая репликация (`on_pre_metabolism`):**
   $$c_{\text{imm}} = c_{\text{base}} + c_{\text{mhc}} \cdot r_{\text{mhc}} + c_{\text{act}} \cdot A_{t+1} + c_{\text{mem,dir}} \cdot r_{\text{mem}}, \qquad c_{\text{eff}} = c_{\text{imm}} \cdot f_E$$
   $$g(\nu) = g_{\min} + (g_{\max} - g_{\min}) \cdot \nu, \qquad V_{t+1} = \text{clip}_{[0, V_{\max}]}\!\left(V_t + \big(g(\nu)\cdot (1 - V_t / V_{\max}) - c_{\text{eff}}\big)\cdot V_t\right)$$

**Численная верификация калиброванных дефолтов (§3.1, $\nu = 0.45$, $g = 0.338$):**

| Профиль хозяина | Исход | Длительность (тиков) | Пик $V_t$ | Тиков с симптомами | Вирусная летальность (CFR) | Суммарный выброс $\sum S \cdot V$ |
|---|---|---:|---:|---:|---:|---:|
| Наивный слабый MHC (`d = 35`, `f_E = 1.0`) | `CLEARED` | `187` | `0.67` | `78` | **`69.2%`** | `18.8` |
| Наивный ср. гомозигота (`d = 32`, `f_E = 1.0`) | `CLEARED` | `59` | `0.46` | `28` | **`23.1%`** | `10.3` |
| Наивный ср. гетерозигота (`d = 30`, `f_E = 1.0`) | `CLEARED` | `37` | `0.32` | `15` | **`5.6%`** *(4× ниже!)* | `5.8` |
| Наивный сильный MHC (`d = 24`, `f_E = 1.0`) | `CLEARED` | `18` | `0.15` | `0` | **`0.0%`** | `1.7` |
| Наивный голодающий (`d = 30`, `f_E = 0.30`) | `CHRONIC` | `>200` | `0.86` | `197` | **`99.4%`** | `19.6` |
| Память, точный штамм (`d = 32`, `d_m = 0`) | `CLEARED` | **`4`** | `0.10` | `0` | **`0.0%`** | **`0.17`** *(60× ниже!)* |
| Память, `4` мутации (`d = 32`, `d_m = 4`) | `CLEARED` | `7` | `0.10` | `0` | `0.0%` | `0.40` |
| Память, `6–8` мутаций (`d = 32`, `d_m = 8`) | `CLEARED` | `46` | `0.39` | `20` | `13.2%` | `7.9` *(ускользание!)* |

*(По вирулентности $\nu \in [0.1..1.0]$ суммарный выброс имеет чистый внутренний максимум Андерсона–Мэя на $\nu^* \approx 0.50$ для `d=32` и $\nu^* \approx 0.60$ для `d=30`.)*

#### C. Выздоровление и отображение в `CouplingPorts`
В **`on_pre_metabolism`** для каждого живого слота с `inf_state == ACTIVE`:
1. Обновляются $A_{t+1}$ и $V_{t+1}$ по формулам п. B.
2. **Выздоровление (clearance):** если $V_{t+1} < V_{\text{clear}}$:
   - `inf_state = SUSCEPTIBLE`, `viral_load = 0.0`, `imm_act = 0.0`, `hgt_gene_idx = -1`;
   - антиген $A_v$ и текущий тик `t` записываются в `imm_mem[slot, ptr]` / `imm_mem_tick[slot, ptr]`, `ptr = (ptr + 1) & 3`; `cum_recoveries += 1`.
3. **Запись в `CouplingPorts` (при сохранении `ACTIVE`):**
   - **Кража энергии репликацией + цена иммунитета** (строго в `EnergyLedger.tick_ext_energy_drain`):
     $$\Delta E_{\text{drain}} = k_{\text{rep\_drain}} \cdot g(\nu) \cdot V_{t+1} + k_{\text{imm\_cost}} \cdot c_{\text{eff}}$$
     `ports.ext_energy_drain[slot] += delta_e_drain`
   - **Нелинейный риск гибели (trade-off Андерсона–Мэя):**
     $$h_{\text{vir}} = 1 - \exp\Big(-k_{\text{mort}} \cdot \nu^{\gamma_\nu} \cdot \max(0,\; V_{t+1} - V_{\text{symp}})\Big)$$
     `ports.ext_mort_hazard[slot] = h_old + h_vir * (1.0 - h_old)` (численно устойчивая формула [ADR-0003 §3.4](../adr/0003-extension-kernel-architecture.md)).

В **`on_post_metabolism`**:
1. Для каждого умершего `s = died_slot[i]` (`i < died_count`, уже упорядочены по `alive_by_id` из фазы 3):
   - если `inf_state[s] == ACTIVE` и `env_transmission_enabled`: **посмертный выброс вирионов (*necro-transmission*)** $\Delta V_{\text{necro}} = q_{\text{necro}} \cdot V_s$ в клетку `(died_x[i], died_y[i])` **через единую процедуру `_deposit_env_virion`** (с обновлением `env_antigen`, `env_virulence`, `env_latency`, `env_strain_id`!);
   - полная очистка всех per-agent массивов `virology` для слота `s` к дефолтам (`agent_array_defaults`), гарантирующая чистоту при переиспользовании слота в фазе 5.
2. Для всех живых агентов (`alive_by_id[:n_alive]`):
   - блокировка спаривания при тяжёлой инфекции: `ports.ext_mate_eligible[s] &= (inf_state[s] != ACTIVE or viral_load[s] < v_mate_block)`.

В **`on_pre_actions`**:
- Для всех живых с `inf_state == ACTIVE` и $V_t > V_{\text{symp}}$:
  $$u_V = \frac{V_t - V_{\text{symp}}}{V_{\max} - V_{\text{symp}}} \in [0, 1]$$
  - `ports.ext_harvest_mult[s] *= max(harvest_floor, 1.0 - k_harv * u_V)`
  - `ports.ext_move_cost_mult[s] *= (1.0 + k_move * u_V)`

#### D. Внеклеточные вирионы (сезонно-климатический распад) и 3 канала передачи
1. **Единая процедура депонирования вирионов в клетку `_deposit_env_virion(y, x, delta_v, antigen, vir, lat, strain_id)`:**
   - Вызывается и при `necro-transmission` (хук 3), и при `shedding` (хук 5) строго в детерминированном порядке `alive_by_id` / `died_slot`.
   - `cur = env_virion[y, x]`, `new_v = min(v_env_max, cur + delta_v)`.
   - **Вероятностное резервуарное обновление доминирующего штамма** (устраняет залипание старого штамма на горячих клетках и смещение по `agent_id`):
     - если `cur <= 0.0` **или** `ext_global_uniform(sim_seed, tick, 1, 3_000_000 + cidx * 1_000 + seq) < delta_v / (cur + delta_v)`, обновляются `(env_antigen, env_virulence, env_latency, env_strain_id)`.
   - `env_virion[y, x] = new_v`, `cell_shed_seq[cidx] += 1`.
2. **Сезонно-климатический распад (`on_pre_environment`):**
   Для каждой проходимой клетки `(y, x)` с `env_virion[y, x] > 0` вычисляется эффективная температура и влажность с учётом **сезона** и активного **`climate_shift`** (читается read-only из `EventEngine.last_climate_maps`, включая `delta_t_map` и `delta_m_map`):
   $$T_{\text{eff}}(y, x, t) = T_{\text{base}}(y, x) + \Delta T_{\text{season}} \cdot \sin\!\left(\frac{2\pi t}{P_{\text{season}}}\right) + \Delta T_{\text{shift}}(y, x)$$
   $$M_{\text{eff}}(y, x, t) = \text{clip}_{[0, 1]}\big(M_{\text{base}}(y, x) + \Delta M_{\text{shift}}(y, x)\big)$$
   $$\delta_{\text{env}}(y, x, t) = \text{clip}_{[\delta_{\min}, 1.0]}\!\Big(\delta_0 \cdot \exp\big(\alpha_T \cdot \max(0, T_{\text{eff}} - T_{\text{ref}}) + \alpha_M \cdot (1 - M_{\text{eff}})\big)\Big)$$
   `env_virion[y, x] *= (1.0 - delta_env)`. При падении ниже `1e-6` клетка полностью очищается (`env_virion = 0.0`, `env_antigen = 0`, `env_virulence = 0.0`, `env_latency = 0.0`, `env_strain_id = 0`). *(Установка `delta_t_season = 0.0` отключает сезонный распад среды для чистой абляции в `E15`.)*
3. **Порядок-независимая передача и выброс (`on_post_actions`, синхронный 4-шаговый цикл):**
   - **Шаг 1 (новорождённые `born_slot[:born_count]`):**
     - Наследование `mhc_a/b` (и ERV/HGT в `V3`).
     - Материнская вертикальная передача от `m = born_parent_a_slot`:
       - если `inf_state[m] == ACTIVE`: потомок с вероятностью $p_{\text{vert}} \cdot (V_m / V_{\max})$ (по `PURPOSE_VERT_ACT`) ставится в `pend_*` как `ACTIVE` с дозой $V_0$;
       - если `latency_enabled` и `inf_state[m] == LATENT`: потомок с вероятностью $p_{\text{vert\_lat}}$ (по `PURPOSE_VERT_LAT`) ставится в `pend_*` как `LATENT` (`V = 0.0`).
     - Новорождённые не участвуют как доноры в тик рождения.
   - **Шаг 2 (горизонтальный контакт и среда — только чтение pre-commit `inf_state == ACTIVE`):**
     Для каждого живого агента `s` из `alive_by_id[:n_alive]` (если `pend_inf_state[s] == 0`), имеющего `inf_state[s] == SUSCEPTIBLE` *(либо также `ACTIVE` при `superinfection_enabled = True`)*:
     - **Контакт в 1-кольце `G1`:** проход по `cell_head / agent_next` в своей клетке (`w = 1.0`) и допустимых соседях (`is_step_allowed`, `w = w_adj = 0.35`). Собираются доноры с `inf_state == ACTIVE` в буферы до **`256`** слотов (`donor_slots/aids/weights`, вклад $w_j = \beta_{\text{contact}} \cdot w_{\text{dist}} \cdot V_j$).
     - Суммарная интенсивность $\Lambda = \sum w_j$. Если $\Lambda > 0$ и `agent_uniform(..., PURPOSE_CON_INFECT) < 1 - exp(-Lambda)`:
       доноры сортируются по `donor_aids` (вставками), и один донор выбирается пропорционально $w_j / \Lambda$ через `agent_uniform(..., PURPOSE_CON_DONOR)`. Это **полностью исключает зависимость от `order_buf` и `free_slots`**.
     - **Средовое заражение (только для `SUSCEPTIBLE`, если контакт не сработал):** при `env_virion[y, x] > 0` и `agent_uniform(..., PURPOSE_ENV_INFECT) < 1 - exp(-beta_env * env_virion[y, x])` агент записывается в `pend_*` доминирующим штаммом клетки `(y, x)` с дозой $V_0$.
   - **Шаг 3 (сброс вирионов живых `ACTIVE` в среду):** проход строго по `alive_by_id[:n_alive]` (pre-commit): для каждого `ACTIVE` вызывается `_deposit_env_virion(y, x, q_shed * V_s, ...)`.
   - **Шаг 4 (коммит `pend_*` → `arrays` строго в порядке `alive_by_id[:n_alive]`):** все новые заражения шагов 1–2 (с применением мутаций передачи этапа `V2` и детерминированным выделением `next_strain_id`) фиксируются в `arrays` с `imm_act[s] = 0.0` (для новых заражений).

---

### 2.2. Этап `V2`: Эволюция вирусов (антигенный дрейф, вирулентность и реассортация)

Включается флагом `evolution_enabled: bool = True` (в чистых тестах `V1` выключается для стационарного штамма):
1. **Мутация при передаче (в шаге 4 `on_post_actions`, строго в порядке `alive_by_id`):**
   - **Антигенный дрейф:** с вероятностью `p_v_antigen_mut` (`0.14`) флипается случайный бит антигена `antigen ^= uint64(1) << bit`.
   - **Эволюция вирулентности:** с вероятностью `p_v_vir_mut` (`0.08`) выполняется шаг `virulence = reflect_01(virulence + sigma_v_vir * z)`.
   - **Детерминированная маркировка клады (`next_strain_id`):** новый `strain_id = next_strain_id; next_strain_id += 1` (с обновлением якорного антигена `virus_clade_antigen = antigen`) присваивается строго при реассортации или когда у нового мутанта произошёл флип антигена и расстояние от якорного антигена его текущей клады `popcount64(antigen ^ virus_clade_antigen) >= strain_split_hamming` (дефолт `4`). Порядок `alive_by_id` гарантирует 100% детерминизм `next_strain_id`.
2. **Внутрихозяинная мутация (`on_pre_metabolism`):** у `ACTIVE` носителя с высокой нагрузкой ($V_t > V_{\text{mut\_thresh}}$) с вероятностью `p_intra_antigen_mut * (V_t / V_max)` флипается бит антигена (и с `p_intra_vir_mut` мутирует $\nu$), моделируя хроническое ускользание внутри хозяина.
3. **Суперинфекция и реассортация (`superinfection_enabled: bool = False`):**
   - Когда флаг включён, шаг 2 `on_post_actions` сканирует также `ACTIVE`-агентов против pre-commit доноров с отличным антигеном ($A' \ne A$).
   - Если у выбранного донора более высокая скорость чистого роста на текущем хозяине $g(\nu') - c_{\text{eff}}(A') > g(\nu) - c_{\text{eff}}(A)$, с вероятностью `p_superinfect` (`PURPOSE_SUPER_TRIG`) происходит **реассортация**: `antigen_new = (A & mask) | (A' & ~mask)` (`mask = agent_u64(..., PURPOSE_SUPER_MASK)`), `virulence_new = 0.5 * (nu + nu')`, `latency_new = 0.5 * (ell + ell')`, новый `strain_id`, `viral_load = max(V_t, v_init)` (текущий `imm_act` сбрасывается пропорционально смене антигена: `imm_act *= 0.5`).

---

### 2.3. Этап `V3`: Латентность, эндогенные ретровирусы (ERV) и безопасный HGT

Включается независимыми флагами `latency_enabled: bool = False`, `erv_enabled: bool = False`, `hgt_enabled: bool = False`:
1. **Эволюционирующая латентность ($\ell \in [0, 1]$):**
   - В `on_pre_metabolism` **после** шага роста $V_{t+1}$ у `ACTIVE` носителя с $\ell > 0$ (и не реактивировавшегося на текущем тике!) при $V_{t+1} < V_{\text{lat\_max}}$ с вероятностью $p_{\text{enter\_lat}} \cdot \ell \cdot (0.5 + 0.5 \cdot r_{\text{mhc}})$ вирус переходит в **`inf_state = LATENT`** (`viral_load = 0.0`, `imm_act = 0.0`, нулевой дренаж энергии, невидим для клиренса, не передаётся горизонтально).
   - **Стрессовая реактивация (`LATENT → ACTIVE`):** в `on_pre_metabolism` (отдельной веткой для `LATENT`, без входа обратно в `LATENT` на том же тике): если $E / E_{\max} < \theta_{\text{stress}}$ или возраст $\ge \text{senescence\_age}$, то с вероятностью $p_{\text{react\_stress}}$ (а в норме — $p_{\text{react\_base}}$) вирус пробуждается в `ACTIVE` с дозой $V_0$ и `imm_act = 0.0`.
   - При передаче (шаг 4) $\ell$ мутирует: `reflect_01(latency + sigma_v_lat * z)`.
2. **Эндогенизация (ERV — «приручённый вирус в геноме»):**
   - У `LATENT` носителя (если **`(erv_flags[s] & 1) == 0`**, т.е. слот ERV ещё свободен) с вероятностью `p_erv_integrate` вирус встраивается в геном: `erv_antigen[s] = virus_antigen[s]`, `erv_virulence[s] = virus_virulence[s]`, `erv_flags[s] = 1` (`has_erv`); `cum_erv_integrations += 1`.
   - **Менделевское наследование (`on_post_actions`, `born_slot`):**
     - если ERV есть у матери (`m_has`), она передаёт его с вероятностью `0.5` (`PURPOSE_ERV_INH_M`); если у отца (`f_has`), он передаёт его с вероятностью `0.5` (`PURPOSE_ERV_INH_F`); если сработали оба — равновероятный выбор материнского/отцовского ERV (`PURPOSE_ERV_INH_TIE`); в бесполом режиме — клональное копирование.
     - при наследовании не-`silenced` ERV с вероятностью `p_erv_silence` (`PURPOSE_ERV_SIL`) выставляется `bit 1` (`silenced`), навсегда превращая ERV в безопасный защитный локус.
   - **Симбиотическая выгода:** любой `has_erv` (`erv_flags & 1 != 0`) участвует в `min` Хэмминга при распознавании экзогенных вирусов (*superinfection exclusion*).
   - **Цена / риск:** не-`silenced` ERV (`erv_flags == 1`) при условии **`inf_state[s] == SUSCEPTIBLE`** и стрессе $E / E_{\max} < \theta_{\text{stress}}$ с вероятностью `p_erv_react` (`PURPOSE_ERV_REACT`) порождает `ACTIVE`-инфекцию с `virus_antigen = virus_clade_antigen = erv_antigen[s]`, `virus_virulence = erv_virulence[s]`, `virus_strain_id = erv_strain_id[s]`, `virus_latency = init_latency`, `viral_load = v_init` (и инкрементирует `cum_infections`).
3. **Горизонтальный перенос генов (HGT / трансдукция, `hgt_enabled = False` по умолчанию):**
   - Работает только через прямую контактную передачу (внеклеточные вирионы `env_*` HGT не переносят).
   - При контактной передаче от донора `A` с вероятностью `p_hgt_capture` (`PURPOSE_HGT_CAP`) вирион захватывает **один из 4 безопасных адаптивных генов** из кортежа **`_SAFE_HGT_GENES = (GENE_VISION=0, GENE_MOBILITY=2, GENE_REPRO_STRATEGY=3, GENE_SOCIALITY=4)`** (`PURPOSE_HGT_GENE`). **`GENE_STORAGE = 1` строго исключён**, что математически гарантирует сохранность инварианта `energy[c_slot] <= E_max` и замкнутости `EnergyLedger`.
   - Если заражённый хозяин рождает потомка `c_slot`, в `on_post_actions` с вероятностью `p_hgt_apply` (`PURPOSE_HGT_APPLY`) ген новорождённого мягко сдвигается:
     $$g_{\text{child}}[k] \leftarrow \text{reflect\_01}\big((1 - \alpha_{\text{hgt}}) \cdot g_{\text{child}}[k] + \alpha_{\text{hgt}} \cdot g_{\text{hgt}}\big)$$
   - *Явное исключение ADR-0003:* запись в `state.genome[born_slot, k]` (`k ∈ {0, 2, 3, 4}`) при `hgt_enabled = True` — единственное санкционированное расширением изменение базового генома, затрагивающее строго новорождённых до их первого хода.

---

## 3. Конфигурация YAML, события и статическая схема метрик

### 3.1. Стартовые численно-верифицированные параметры `VirologyConfig`

```yaml
extensions:
  virology:
    enabled: true
    # --- V1: базовый цикл, MHC, адаптивный титр imm_act и передача ---
    init_mhc_alleles: 16        # 0 = уникальные 64-бит на каждую хромосому
    p_mhc_mut: 0.002            # вер. точечной мутации 1 бита MHC на рождение
    init_infected: 0            # 0 = чистый дрейф MHC до события seed_outbreak
    init_virulence: 0.45
    init_latency: 0.0
    v_max: 1.0
    v_init: 0.10
    v_clear: 0.02
    v_symp: 0.22
    v_mate_block: 0.50
    g_min: 0.14
    g_max: 0.58
    c_base: 0.04
    c_mhc: 0.10
    c_act: 0.62
    c_mem_direct: 0.22
    k_act_mhc: 0.085
    k_act_mem: 0.45
    k_v_act: 0.05
    delta_act: 0.006
    d0_mhc: 28.0
    beta_mhc: 0.35
    d0_mem: 4.0                 # порог памяти ~4 бита -> реальный antigenic escape!
    beta_mem: 1.10
    lambda_imm: 0.0025          # полураспад памяти ~277 тиков (> ср. срока жизни)
    e_ref_imm: 12.0
    f_e_min: 0.25
    k_rep_drain: 0.35           # кража энергии репликацией
    k_imm_cost: 0.16            # энергоцена иммунного ответа (с учётом c_act)
    k_mort: 0.45
    gamma_vir: 2.4              # выпуклость trade-off вирулентности (> 1!)
    k_harv: 0.45
    harvest_floor: 0.35
    k_move: 0.60
    beta_contact: 0.32
    w_adj: 0.35
    p_vert: 0.45
    p_vert_lat: 0.20
    env_transmission_enabled: true
    beta_env: 0.22
    q_shed: 0.12
    q_necro: 0.65
    v_env_max: 3.0
    delta_env_base: 0.22
    delta_env_min: 0.05
    delta_t_season: 6.0         # сезонная амплитуда T_eff для среды (0.0 = абляция)
    alpha_t_decay: 0.04
    t_ref_decay: 15.0
    alpha_m_decay: 0.60
    # --- V2: эволюция штаммов ---
    evolution_enabled: true
    p_v_antigen_mut: 0.14
    p_v_vir_mut: 0.08
    sigma_v_vir: 0.05
    p_intra_antigen_mut: 0.005
    p_intra_vir_mut: 0.003
    v_mut_thresh: 0.45
    strain_split_hamming: 4
    superinfection_enabled: false
    p_superinfect: 0.05
    # --- V3: латентность, ERV и HGT ---
    latency_enabled: false
    v_lat_max: 0.35
    p_enter_lat: 0.12
    theta_stress: 0.30
    p_react_stress: 0.15
    p_react_base: 0.004
    p_v_lat_mut: 0.08
    sigma_v_lat: 0.05
    erv_enabled: false
    p_erv_integrate: 0.008
    p_erv_silence: 0.15
    p_erv_react: 0.005
    hgt_enabled: false
    p_hgt_capture: 0.01
    p_hgt_apply: 0.10
    alpha_hgt: 0.25
```

### 3.2. События (`V0` базовые + `ext:virology:*`)
1. **Новое расширение `region` в базовом `config.py` / `events.py` (`V0`):**
   - `{"kind": "component", "target": "mainland" | "island" | <int>}` — разрешается лениво по `state.component_id` при первом вызове `EventEngine.apply_for_tick(state)` (`"mainland"` = крупнейшая проходимая компонента, `"island"` = вторая по площади компонента; ошибка, если компонента не найдена). Работает для всех событий (`drought`, `blight`, `climate_shift`, `migration`, `ext:*`).
2. **Новое базовое one-shot событие `migration` в `EventEngine` (`V0`):**
   - `type: "migration"`, `start_tick`, `duration: 1`, `region` (откуда, например `{"kind": "component", "target": "mainland"}`), `params`: `target_region` (куда, например `{"kind": "component", "target": "island"}`), `count: int`, `only_healthy: bool = False`.
   - Выбирает до `count` живых агентов без возвращения (через `RNG_EVENTS`) из `region`, перемещает их на свободные (`agent_count < max_density`) проходимые клетки `target_region`, синхронно обновляет `x`, `y`, `agent_count` (сброс `mem_x/y = -1`, `heading` сохраняется; фаза 4 пересоберёт `cell_head`), фиксирует `ev.id` в `state.applied_one_shot_events`. Леджеры `FoodLedger`/`EnergyLedger` инвариантны (`0` создания/потери энергии).
3. **Событие расширения `ext:virology:seed_outbreak`** (one-shot на `start_tick`, фиксируется в `applied_one_shot_events`):
   - `region`: `all` | `circle` | `rect` | `component`;
   - `params`: `count: int`, `strain_id: int = 1`, `antigen_hex: str | None = None`, `virulence: float`, `latency: float = 0.0`, `initial_load: float = 0.15`.
   - Выбирает до `min(count, n_cand)` агентов **строго без возвращения** из `SUSCEPTIBLE` кандидатов внутри `region`, предварительно отсортированных по возрастанию `agent_id`, используя `ext_global_u64(sim_seed, tick, 1, 1_000_000 + event_idx * 10_000 + k)`.

### 3.3. Статическая схема метрик (`metric_columns()`, префикс `ext_virology_*`)
Обязательные колонки для `metrics.csv` / `runs.parquet` (строго по [ADR-0003 §3.7](../adr/0003-extension-kernel-architecture.md)):
- `ext_virology_n_active`, `ext_virology_n_latent`, `ext_virology_n_erv` — численности состояний;
- `ext_virology_prevalence` — доля `ACTIVE` среди живых;
- `ext_virology_mean_load`, `ext_virology_mean_virulence` — средние по **`ACTIVE`** (`0.0` при `n_active == 0`);
- `ext_virology_mean_latency` — среднее по **`ACTIVE + LATENT`** (`0.0` при `n_active + n_latent == 0`, чтобы корректно измерять зимнюю латентность в `E15`);
- `ext_virology_env_virion_total`, `ext_virology_env_cells_pos` — масса и площадь «облака вирионов»;
- `ext_virology_mhc_het_frac` — доля гетерозигот (`mhc_a != mhc_b`) среди живых;
- `ext_virology_mhc_eff_alleles` — эффективное число аллелей $N_e = 1 / \sum p_i^2$;
- `ext_virology_antigen_div` — среднее попарное расстояние Хэмминга по детерминированной стратифицированной подвыборке до `64` `ACTIVE`-носителей (равномерный шаг `i * n_active // 64` вдоль `alive_by_id`, **без обращений к PRNG**);
- `ext_virology_cum_infections`, `ext_virology_cum_recoveries`, `ext_virology_cum_erv`.

---

## 4. Научная программа верификации (этап `V4`: эксперименты `E12–E15`)

Все 4 эксперимента проектируются по стандарту `V02-SCI` (`N = 30` свежих парных сидов, $\alpha = 0.01$, поправка Холма, обязательная проверка нейтральных маркеров `neutral_0/1` и областей смены знака эффекта по [EPOCH_ROADMAP.md §5](../EPOCH_ROADMAP.md)):

1. **`E12` — Изолированный остров vs материк («эффект bottleneck» + *Genetic Rescue*):**
   - `isolated_island` (`96×96`, `2 000` тиков): `0..400` тик — чистый дрейф MHC (`init_infected = 0`); ветвление на тике `400`: ветвь `A` без миграции, ветвь `B` с базовым событием `migration` (`4` здоровых мигранта `mainland → island` на тике `401`); на тике `501` — два независимых `ext:virology:seed_outbreak` (`event_idx` разведены!) на `mainland` и `island`.
   - *Учёт пространственной вязкости из `V02-PERF`:* скрипт `E12` обязан измерять `mhc_eff_alleles` ($N_e$) и `mhc_het_frac` **раздельно по компонентам `mainland` и `island`** (и включать контрольный рукав `mate_choice = avoid_close_kin`).
   - *Гипотеза:* остров с обеднённым MHC ($N_e$ ниже материка) переживает более глубокий провал численности и больше вымираний, а *Genetic Rescue* (`4` мигранта) значимо снижает смертность острова от вируса.
2. **`E13` — Красная Королева и сверхдоминирование MHC (`sexual` vs `asexual`):**
   - `two_oases` (`64×64`, `2 000` тиков), `2×2` дизайн: (`sexual` vs `asexual`) × (`virology V2 ON` vs `OFF`).
   - *Гипотеза:* при `virology ON` в `sexual` гетерозиготность `mhc_het_frac` и `mhc_eff_alleles` значимо **выше**, чем в нейтральном контроле `virology OFF` (строгое доказательство балансирующего отбора), а `asexual` несёт кратно более высокую долю `deaths_ext`.
3. **`E14` — Эволюция вирулентности (trade-off плотности Андерсона–Мэя):**
   - Сравнение плотной связной карты (`uniform_control`, высокий `r_mult`) vs разреженной/фрагментированной (`two_oases` / низкий `r_mult`) с эволюцией $\nu$ (`V2`).
   - *Гипотеза:* в фрагментированной/разреженной среде равновесная вирулентность $\bar{\nu}$ значимо ниже, чем в плотной среде.
4. **`E15` — Латентность и ERV как адаптация к сезонности (`V3`):**
   - Сравнение суровой сезонности (`A_season = 0.75`) vs вечного лета (`A_season = 0.0`) при `latency_enabled = True, erv_enabled = True` (дополнительно — абляция `delta_t_season = 0.0` vs `6.0`, чтобы отделить эффект голода от выживаемости вирионов в холоде).
   - *Гипотеза:* в сезонном климате равновесная латентность $\bar{\ell}$ (по `ACTIVE + LATENT`) и доля сохранённых эпидемий к тику `2 000` значимо выше, чем при отсутствии зимы.

---

## 5. Проверка покрытия контракта ADR-0003 (результат сверки)

Сверка спецификации `virology v1.1` с [ADR-0003 v1.1](../adr/0003-extension-kernel-architecture.md) подтверждает полную совместимость с **двумя явными, универсальными дополнениями базового `EventEngine` на этапе `V0`** и **одним документированным исключением в `V3`**:
- все 5 хуков тика (`on_pre_environment` → `on_post_actions`), `on_init`, `on_branch_attach`, `on_pool_grow` (с 2D-массивами) задействованы строго по назначению;
- все порты (`ext_energy_drain`, `ext_mort_hazard`, `ext_mate_eligible`, `ext_harvest_mult`, `ext_move_cost_mult`) достаточны для полного цикла `V1–V3`;
- два общих дополнения `V0` (`region.kind = "component"` и базовое one-shot событие `migration` в `EventEngine`) полезны для любых экспериментов на `isolated_island` и сохраняют строгий запрет расширениям на мутацию координат/пула;
- опциональный `HGT` в `V3` (`hgt_enabled = False`) ограничен 4 безопасными генами (исключая `GENE_STORAGE`) и является единственным документированным правом записи в `state.genome[born_slot]`;
- расчётный оверхед полного стека `virology` на `10k` агентов оценивается в **`+0.30..0.50 мкс/агент`** поверх `1.48 мкс/агент` (`~50–55 тик/с`, **`> 3×` запас** к порогу `15 тик/с` гейта `C2-ext`).
