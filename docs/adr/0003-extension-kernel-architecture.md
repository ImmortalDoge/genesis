# ADR-0003: Архитектура подключаемых расширений ядра Genesis (`genesis.extensions`)

- **Статус:** `Accepted (Implemented)` (ревизия `v1.1`, этапы `V0`, `V1–V4` (`virology`), `G1–G2` (`genetics_ext`) и гейты `C1-ext`–`C4-ext` верифицированы `14.12.2026`)
- **Дата создания:** `14.12.2026` | **Дата утверждения:** `14.12.2026`
- **Связанные документы:** [ADR-0001](0001-simulation-engine-and-technology-stack.md), [ADR-0002](0002-geometry-and-v02-architecture.md), [EPOCH_ROADMAP.md](../EPOCH_ROADMAP.md), [SIMULATION_REFERENCE.md](../SIMULATION_REFERENCE.md), [13_12_26-v02_benchmarks_and_extreme_stress.md](../reports/13_12_26-v02_benchmarks_and_extreme_stress.md), [13_12_26-v02_scientific_experiments_e8_e11.md](../reports/13_12_26-v02_scientific_experiments_e8_e11.md)

---

## 1. Контекст, мотивация и границы этапа 1

К завершению релиза `genesis-epoch1-v0.2` (`schema_version = 2.0`, `semantics_version = 2.0`) расчётное ядро подтвердило большой запас по производительности и памяти ([V02-PERF](../reports/13_12_26-v02_benchmarks_and_extreme_stress.md)):
- полный стек `v0.2d` (`G1 + SplitMix64 + sexual matching + IBD D=5 + 64-bit load + pheromones + ACTION_SHARE + 3-phase aging`) работает со скоростью **`~67.6 тик/с`** в пересчёте на `10 000` агентов (`1.48 мкс/агент`, запас **`4.5×`** к гейту `15 тик/с` из [ADR-0001](0001-simulation-engine-and-technology-stack.md)) при пиковом RSS `482 МБ` (`pool_capacity = 60 000`).

При этом **инженерная и научная сложность базового ядра** приближается к пределу монолитной архитектуры:
1. [engine.py](../../src/genesis/core/engine.py) уже превышает `1 500` строк, а сигнатура `_step_agents_kernel` принимает `62` аргумента.
2. Предстоящие исследовательские подсистемы Эпохи 1 — **вирусология/патогены и адаптивный/MHC-иммунитет (`virology`)**, **многовидовая/токсичная флора (`flora`)**, а в перспективе **расширения генетики (`genetics_ext`)** и **многовидовая фауна (`fauna`)** — требуют собственных SoA- и сеточных массивов, метрик и независимых абляций.
3. Научная методология Genesis требует:
   - сохранения **100% побитовой воспроизводимости** (`compute_state_hash`, `config_hash_sha256`, снапшоты `schema_version = 2.0`) чистого `v0.2` при выключенных расширениях;
   - строгой замкнутости `FoodLedger` и `EnergyLedger` (`rtol=1e-10, atol=1e-8`) при любых активных расширениях;
   - полной независимости потоков ГСЧ (включение одного расширения не должно сдвигать случайную последовательность базового ядра или другого расширения);
   - полной сериализуемости в `.npz + .json` снапшоты с поддержкой `pool_auto_grow` и **контрфактического A/B-ветвления** (включая занос патогена на тике `T` в ветви `B` поверх чистого снапшота `v0.2`).

**Границы этапа 1 (`ADR-0003 v1.0`, фокус `virology` + `flora` + наблюдатели):**
- В этап 1 включаются порты среды, метаболизма/смертности фазы 3, **порт допуска к спариванию в фазе `4b` (`ext_mate_eligible`)**, модификаторы добычи/движения фазы 5 и возврат питательных веществ через `ports` в хуках 1, 3 и 5.
- **Осознанно отложено в `ADR-0003 v1.1` (фаза 2):** прямое хищничество `fauna` (немедленное убийство жертвы внутри фазы 5 и межпуловый перенос энергии `ext_energy_inflow`) и дисассортативный выбор партнёра по MHC внутри `sexual_matching_phase_kernel`. Такое ограничение сохраняет фазу 5 строго свободной от смертей, а `EnergyLedger` и `DecisionTracker` — максимально простыми и верифицируемыми.

---

## 2. Рассмотренные альтернативы

| Вариант | Суть | Плюсы | Минусы / причина решения |
|---|---|---|---|
| **A. Монолит в `core/engine.py`** | Новые флаги `if p.virology_enabled:` и массивы напрямую в `WorldState` и `_step_agents_kernel`. | Нулевая Python-прослойка внутри тика. | **Отклонено.** Экспоненциальный рост аргументов `@njit` (75–100+), рост времени компиляции Numba, сильная связность всех подсистем, постоянный расход RAM на неиспользуемые массивы. |
| **B. ООП-плагины с хуками на агента** | Вызов Python-методов `plugin.on_agent_step(agent)` внутри цикла по агентам. | Простой привычный API. | **Отклонено.** Несовместимо с Numba `nopython` mode: выход в Python на каждого агента обрушивает скорость в `50–100×` (аналогично Mesa в [ADR-0001](0001-simulation-engine-and-technology-stack.md)). |
| **C. Фазовые `@njit`-расширения + `NamedTuple`-порты (`Phase Extensions`)** | Расширения вызываются на границах крупных фаз тика (`~5–15 мкс` Python-оркестрации на тик), хранят SoA-массивы в `state.extensions[name]`, исполняют тяжёлую логику в `@njit` и взаимодействуют с ядром через предвыделенные `NamedTuple`-буферы (`CouplingPorts`, `TickLifecycleBuffers`). | **Выбрано.** Нулевой оверхед и 100% побитовая совместимость с `v0.2` при выключенных расширениях; полная скорость `@njit`; компактные сигнатуры ядер; строгие леджеры, A/B-ветвление и снапшоты. | Требует формализованного контракта фаз, портов связи и явного батч-журнала рождений/смертей. |

---

## 3. Принятое решение: архитектура `genesis.extensions`

### 3.1. Структура пакета, реестр и совместимость с `forkserver`

Вводится пакет `src/genesis/extensions/`:
- `base.py` — протокол `SimulationExtension`, контейнер `ExtensionState`, `NamedTuple`-буферы `CouplingPorts` и `TickLifecycleBuffers`, а также оркестратор-держатель `ExtensionRuntime`.
- `registry.py` — `ExtensionRegistry` (регистрация встроенных и пользовательских расширений по уникальному `name` и `ext_id`, проверка `depends_on` / `conflicts_with`, детерминированное упорядочивание, валидация YAML-конфигов).
- Модули конкретных расширений: `virology/` (первый референсный потребитель), далее `flora/`, `genetics_ext/`, и др.

**Детерминированный порядок исполнения:** активные расширения всегда сортируются по кортежу `(priority, name)`. Зарезервированные диапазоны приоритетов:
- `100` — среда и флора (`flora`, внеклеточные поля);
- `200` — расширенная генетика и физиология (`genetics_ext`);
- `300` — патологии, вирусы и иммунитет (`virology`);
- `400` — будущие межвидовые взаимодействия (`fauna`, `v1.1`);
- `500+` — наблюдатели / экспериментальные пользовательские модули.

**Совместимость с `ProcessPoolExecutor` (`Python 3.14` / `forkserver`):**
Поскольку [SeriesRunner](../../src/genesis/experiments/runner.py) запускает воркеры через `ProcessPoolExecutor`, а в `Python 3.14` на Linux дефолтный метод старта — **`forkserver`**, динамическая регистрация расширений только в главном процессе **не видна воркерам**. Поэтому:
1. Все встроенные расширения (`virology`, `flora`, …) регистрируются декларативно при импорте `genesis.extensions`.
2. Пользовательские расширения подключаются либо через Python entry points (`genesis.extensions`), либо через явный импортируемый путь `module:ClassName` в конфиге/реестре — `ExtensionRegistry` подгружает их идемпотентно в каждом воркере.

---

### 3.2. Владение буферами (`ExtensionRuntime`) и Numba-совместимые `NamedTuple`

В Genesis `step(state, ...)` в [engine.py](../../src/genesis/core/engine.py) — **модульная функция** (класса `SimulationEngine` нет). Чтобы избежать аллокаций `O(cap)` и `O(H·W)` на каждом тике и не раздувать сигнатуру `_step_agents_kernel` (уже `62` аргумента), вводится:

1. **`ExtensionRuntime`** (передаётся в `step()` аналогично `event_engine`, `params` и `decision_tracker`, либо лениво кэшируется на `state._ext_runtime` при прямых вызовах `step(state)`):
   - держит упорядоченный список инстансов активных `SimulationExtension` с их скомпилированными параметрами (`NamedTuple`);
   - владеет предвыделенными буферами `CouplingPorts` и `TickLifecycleBuffers`;
   - централизованно выполняет `ports.reset_env()`, `ports.reset_metabolism()`, `ports.reset_matching()`, `ports.reset_actions()` перед соответствующими фазами и валидацию портов в debug/test-режиме;
   - синхронно перевыделяет агентские буферы `CouplingPorts` и `TickLifecycleBuffers` при вызове `grow_pool_if_needed(state)` вместе с `ext.on_pool_grow(ext_state, old_cap, new_cap)`.
2. **Строго `NamedTuple` (не `@dataclass`!) для всех структур, передаваемых в `@nb.njit`:**
   По проверенному образцу `TickDecisionBuffers` ([decision_log.py](../../src/genesis/core/decision_log.py)), Numba компилирует `NamedTuple` из NumPy-массивов без boxing и с полной поддержкой `cache=True`, добавляя в сигнатуру ядра лишь `1–2` аргумента вместо `12+` отдельных массивов. Счётчики `died_count` и `born_count` возвращаются из `@njit`-ядер как обычные `int` (аналогично `n_logged`).

```python
class TickLifecycleBuffers(NamedTuple):
    # Заполняется в фазе 3 (_step_aging_and_metabolism_kernel), возвращает died_count: int
    died_slot: np.ndarray           # int32[cap]
    died_agent_id: np.ndarray       # int64[cap]
    died_cause: np.ndarray          # uint8[cap] (STARV=0, AGE=1, LOAD=2, EXT=3)
    died_x: np.ndarray              # int16[cap]
    died_y: np.ndarray              # int16[cap]
    # Заполняется в фазе 5 (_step_agents_kernel), возвращает born_count: int
    born_slot: np.ndarray           # int32[cap]
    born_agent_id: np.ndarray       # int64[cap]
    born_parent_a_slot: np.ndarray  # int32[cap] (в sexual-режиме строго мать m_slot!)
    born_parent_b_slot: np.ndarray  # int32[cap] (в sexual-режиме строго отец f_slot; -1 для asexual)
```

> **Инвариант `born_parent_a_slot / b_slot`:** в половом режиме [engine.py](../../src/genesis/core/engine.py) всегда нормализует пару в `(m_slot, f_slot)` (мать `sex == 0`, отец `sex == 1`). `TickLifecycleBuffers` обязан записывать `born_parent_a_slot = m_slot` и `born_parent_b_slot = f_slot`, что критично для корректной материнской вертикальной передачи патогенов и материнских эффектов.

---

### 3.3. Конвейер тика `step()`, фазовые хуки и события расширений

Ключевой структурный инвариант базового ядра `v0.2` (сохраняется на этапе 1 `ADR-0003`):
- в **фазе 3** (`_step_aging_and_metabolism_kernel`) происходят **только смерти** (освобождённые слоты возвращаются в `free_slots`, но **не переиспользуются** до фазы 5);
- в **фазе 5** (`_step_agents_kernel`) происходят **только рождения** (родители в фазе 5 **не умирают**, а новорождённые не входят в `order[:n_order]` и не ходят в тик рождения).

Полный жизненный цикл одного тика `step()` с точками подключения расширений:

```mermaid
flowchart TD
    S0["0. grow_pool_if_needed -> resize(ports, lifecycle_bufs) + ext.on_pool_grow()"] --> S1
    S1["1. EventEngine (drought, blight, climate_shift, migration + region:component + ext:{name}:{kind})"] --> H1
    H1["HOOK 1: ext.on_pre_environment(state, ext_state, ports, ext_events, climate_ctx)"] --> S2
    S2["2. step_environment_kernel (+ ext_r_mult, ext_k_mult без мутации m_r/m_k) & step_trail_kernel"] --> H2
    H2["HOOK 2: ext.on_pre_metabolism(state, ext_state, ports)"] --> S3
    S3["3. _step_aging_and_metabolism_kernel (cost -> drain; STARV -> EXT -> LOAD -> GOMPERTZ; died_*; ENG-07)"] --> H3
    H3["HOOK 3: ext.on_post_metabolism(state, ext_state, lifecycle_view, ports)"] --> S4
    S4["4. Activation order + build_cell_linked_list (сброс и при n_alive==0!) + 4b sexual_matching (+ ext_mate_eligible)"] --> H4
    H4["HOOK 4: ext.on_pre_actions(state, ext_state, ports)"] --> S5
    S5["5. _step_agents_kernel (+ ext_harvest_mult, ext_move_cost_mult; born_*)"] --> H5
    H5["HOOK 5: ext.on_post_actions(state, ext_state, lifecycle_view, ports)"] --> S6
    S6["6. Closed FoodLedger / EnergyLedger & TickStats (+ ext.collect_metrics)"]
```

**Контракт каждого хука:**
1. `on_init(state, ext_state)` — однократная инициализация SoA- и сеточных слоёв на тике `0` сразу после `_spawn_initial_population` (например, инициализация `mhc_a/b` у основателей, стартовый посев штамма). **Запрещено** напрямую менять `state.food` или `state.energy` внутри `on_init`, чтобы сохранять тик-0 тождества леджеров.
2. `on_branch_attach(state, ext_state)` — инициализация расширения при подключении к **существующему снапшоту** на тике `T > 0` (A/B-ветвление от чистого `v0.2` снапшота; например, генерация нейтрального `mhc_a/b` для текущих живых агентов по `SplitMix64(sim_seed, tick=T, agent_id, ...)` без модификации `food`/`energy`).
3. `on_pool_grow(ext_state, old_cap, new_cap)` — синхронное расширение всех per-agent массивов расширения при `grow_pool_if_needed`.
4. `on_pre_environment(state, ext_state, ports, ext_events, climate_ctx)` — обработка отложенных событий `ext:<name>:<kind>` (например, `ext:virology:seed_outbreak` на тике `T` в регионе `all`/`circle`/`rect`/`component` с учётом `state.applied_one_shot_events`), модификация `ext_r_mult[H, W]`, `ext_k_mult[H, W]`, эволюция внеклеточных полей (вирионы, споры, токсины с read-only доступом к `climate_ctx`: `has_climate_shift`, `delta_t_map`, `delta_m_map` из `EventEngine`) или изменение `state.food` на проходимых клетках с обязательной регистрацией дельты в `ports.food_inflow / food_outflow`.
   - *Инвариант `EventEngine` и общие дополнения `V0`:* `EventEngine.apply_for_tick()` возвращает read-only `_m_ones` или внутренний буфер `_clim_m_r` ([events.py](../../src/genesis/events.py)); `step_environment_kernel` обязан умножать на `ext_r_mult`/`ext_k_mult` локально в цикле, **не мутируя** `m_r_map`/`m_k_map`. В рамках `V0` в базовый `EventEngine` и `config.py` также добавляются два универсальных механизма (не нарушающих чистоту `v0.2`): `region.kind = "component"` (`mainland`/`island`/`<int>`, лениво разрешаемый по `state.component_id`) и one-shot событие `migration` (детерминированный перенос `count` живых агентов между регионами с сохранением леджеров и `agent_count`), а `EventEngine` дополнительно отдаёт read-only `delta_m_map` рядом с `delta_t_map`.
5. `on_pre_metabolism(state, ext_state, ports)` — внутриклеточная динамика (репликация вируса, иммунный ответ) и заполнение `ext_met_mult`, `ext_energy_drain`, `ext_mort_hazard`.
6. `on_post_metabolism(state, ext_state, lifecycle_view, ports)` — обработка всех смертей фазы 3 по `died_slot[:died_count]` **до** переиспользования слотов в фазе 5 (сброс слотов, посмертный выброс вирионов на `(died_x, died_y)`, возврат питательных веществ в `state.food` с записью в `ports.food_inflow`), а также заполнение **`ports.ext_mate_eligible[slot]`** перед фазой `4b`.
   - *Инвариант `cell_head` при вымирании:* в фазе 4 `cell_head` обязан сбрасываться в `-1` **даже при `n_alive == 0`** (закрывает баг устаревших мёртвых слотов в [engine.py](../../src/genesis/core/engine.py)).
7. `on_pre_actions(state, ext_state, ports)` — заполнение `ext_harvest_mult` и `ext_move_cost_mult` перед Utility AI; актуальные `cell_head / agent_next` и результаты `4b` (`mate_slot`) доступны read-only.
8. `on_post_actions(state, ext_state, lifecycle_view, ports)` — обработка всех рождений фазы 5 по `born_*[:born_count]` (наследование `mhc_a/b`, материнская вертикальная передача), пространственные контакты после ходов по актуальному `cell_head / agent_next` (горизонтальная передача патогенов) и опциональное изменение `state.food` с записью в `ports.food_inflow / food_outflow`.

---

### 3.4. Порты связи (`CouplingPorts`), точная математика фазы 3 и замкнутые леджеры

Чтобы расширения **никогда не нарушали** замкнутость учёта (`rtol=1e-10, atol=1e-8`) и **не мутировали напрямую** `alive`, `free_slots`, `alive_by_id`, `agent_count`, `lineage_counts` и `energy`, взаимодействие с ядром идёт через строго типизированные `NamedTuple`-буферы **`CouplingPorts`**:

| Буфер / поле порта | Форма и тип | Нейтральное значение | Правило композиции $N$ расширений | Допустимая область и валидация | Куда попадает в ядре и леджерах |
|---|---|---|---|---|---|
| `ext_r_mult` | `float64[H, W]` | `1.0` | `*= val` | конечное, $\ge 0$ | Умножает `r_eff` в `step_environment_kernel` |
| `ext_k_mult` | `float64[H, W]` | `1.0` | `*= val` | конечное, $\ge 0$ | Умножает `k_eff` в `step_environment_kernel` (`cap_clip_loss` учтётся автоматически) |
| `food_inflow` / `food_outflow` | `float64` (скаляры в `ExtensionRuntime`) | `0.0` | `+= val` | конечное, $\ge 0$; `food[y,x] >= 0`, только `passable` | Фиксируются в `FoodLedger` (накапливаются из хуков 1, 3, 5) |
| `ext_met_mult` | `float64[cap]` | `1.0` | `*= val` | конечное, $\ge 0$ | Умножает базовый метаболизм `cost` в фазе 3 (относится к `metabolism_burn`) |
| `ext_energy_drain` | `float64[cap]` | `0.0` | `+= val` | конечное, $\ge 0$ | Второй шаг списания в фазе 3; списывается в **`EnergyLedger.tick_ext_energy_drain`** |
| `ext_mort_hazard` | `float64[cap]` | `0.0` | **`h_old + h_i * (1.0 - h_old)`** | конечное, $\in [0, 1]$ | Розыгрыш смерти `EXT` в фазе 3 (`PURPOSE_EXT_MORT`); остаток энергии → `death_loss`, счётчик → **`TickStats.deaths_ext`** |
| `ext_mate_eligible` | `bool[cap]` | `True` | `&= val` | `bool` | Фильтр `mate_ready` в фазе `4b` (`sexual_matching_phase_kernel`) |
| `ext_harvest_mult` | `float64[cap]` | `1.0` | `*= val` | конечное, $\ge 0$ | Умножает `harvest_rate` в фазе 5, `evaluate_agent_decision_v2` и `explain_agent_decision` |
| `ext_move_cost_mult` | `float64[cap]` | `1.0` | `*= val` | конечное, $> 0$ | Умножает `move_base` в фазе 5, `evaluate_agent_decision_v2` и `explain_agent_decision` |

> **Численная устойчивость композиции вероятностей:** формула `h_old + h_i * (1.0 - h_old)` математически тождественна `1 - (1 - h_old)(1 - h_i)`, но **не подвержена катастрофической потере точности** при малых $h_i \ll 1$ (когда `1.0 - (1.0 - h_i)` обнуляется в IEEE 754 `float64`).

**Точный порядок расчёта и списания в фазе 3 (`_step_aging_and_metabolism_kernel`):**
Весь блок метаболизма и смертности (включая `ext_met_mult`, `ext_energy_drain` и `ext_mort_hazard`) выполняется **внутри `if p.metabolism_enabled:`** — таким образом, при абляции `metabolism_enabled = False` полностью останавливаются все виды смертности и энергозатрат фазы 3 (единообразно с `v0.2`). При `p.metabolism_enabled == True` для каждого живого слота строго последовательно выполняются 5 шагов:

1. **Базовый метаболизм (шаг 1 двухшагового списания):**
   - `cost` вычисляется по формулам `v0.2` (с учётом генов, груза/IBD, 3-фазного старения, `rest_discount`) и при `ports_active` умножается на `ext_met_mult[slot]`.
   - Если `e <= cost`: `metabolism_burn += e`, `energy[slot] = 0.0`, агент умирает с причиной **`STARV`** (`deaths_starvation += 1`, `OUTCOME_DIED_STARVATION`).
   - Иначе: `e_rem = e - cost`, `metabolism_burn += cost`.
2. **Дополнительный энергетический дренаж расширения (шаг 2 двухшагового списания):**
   - При `ports_active` и `drain = ext_energy_drain[slot] > 0.0`:
   - Если `e_rem <= drain`: `ext_energy_drain_total += e_rem`, `energy[slot] = 0.0`, агент умирает с причиной **`EXT`** (`deaths_ext += 1`, `OUTCOME_DIED_EXT`).
   - Иначе: `energy[slot] = e_rem - drain`, `ext_energy_drain_total += drain`.
3. **Прямая смертность от расширений (`EXT`, приоритет перед `LOAD` и `GOMPERTZ`):**
   - При `ports_active` и `h = ext_mort_hazard[slot] > 0.0`:
   - Если `h >= 1.0` (детерминированная гибель, без вызова ГСЧ) **или** `agent_uniform(p.sim_seed_u64, u_tick, aid_u64, PURPOSE_EXT_MORT) < h`:
     `death_loss += energy[slot]`, `energy[slot] = 0.0`, агент умирает с причиной **`EXT`** (`deaths_ext += 1`, `OUTCOME_DIED_EXT`).
4. **Ювенильная смертность от рецессивного груза / IBD (`LOAD`):** без изменений `v0.2`.
5. **Возрастная смертность (`hard_max_age` / `GOMPERTZ`):** без изменений `v0.2`.

**Интеграция с ENG-07 (`DecisionTracker`):**
В [decision_log.py](../../src/genesis/core/decision_log.py) добавляется код исхода **`OUTCOME_DIED_EXT = 10`** (`"DIED_EXT"`):
- при гибели отслеживаемого агента на шагах 2 или 3 фазы 3 вызывается `record_terminal_death(..., OUTCOME_DIED_EXT)`;
- в `DecisionTracker.commit_tick()` `OUTCOME_DIED_EXT` добавляется в условие удаления из `_active_set` (иначе квота `max_tracked` утекает);
- таблица исходов в оффлайн-вьюере (`inspector.js` / `binary_codec.js`) дополняется кодом `10 -> "DIED_EXT"` с сохранением бинарной совместимости `GND2` для `0..9`.

**Расширенные замкнутые тождества учёта:**

1. **`FoodLedger`:**
   $$\sum F_t - \sum F_{t-1} = \text{regen}_t - \text{harvested}_t - \text{cap\_clip\_loss}_t - \text{shock\_loss}_t + \text{ext\_food\_inflow}_t - \text{ext\_food\_outflow}_t$$
2. **`EnergyLedger`:**
   $$\sum E_t - \sum E_{t-1} = \text{conv\_eff}\cdot \text{harvested}_t + \text{external\_inflow}_t - \text{metabolism\_burn}_t - \text{move\_burn}_t - \text{repro\_overhead}_t - \text{share\_loss}_t - \text{death\_loss}_t - \text{ext\_energy\_drain}_t$$

При `has_extensions == False` все `ext_*` строго равны `0.0` (или `1.0`/`True`), и уравнения тождественно совпадают с `v0.2`.

---

### 3.5. Изоляция PRNG и пространство кодов `SplitMix64 purpose`

В [rng.py](../../src/genesis/core/rng.py) базовое ядро использует `purpose` в диапазоне `1 .. 400_127` и 5 глобальных потоков `xoshiro256**` (`RNG_ENV..RNG_AUX`).

Для полной изоляции расширений от базового ядра и друг от друга вводится жёсткое разбиение `uint64`-пространства `purpose`:

| Диапазон `purpose` (`uint64`) | Владелец | Назначение |
|---|---|---|
| `0 .. 999_999` | **`genesis.core`** | Все текущие (`1..400_127`) и будущие коды базового ядра. Добавляется `PURPOSE_EXT_MORT = uint64(3)` для розыгрыша `ext_mort_hazard` в фазе 3 (вызывается строго при `0.0 < ext_mort_hazard[slot] < 1.0`). |
| `ext_id × 1_000_000 .. (ext_id + 1) × 1_000_000 - 1` | **Расширение `ext_id ≥ 1`** | Непересекающийся блок из `1 000 000` кодов `agent_u64 / agent_uniform / agent_normal` на каждое расширение. |

**Зарезервированные официальные `ext_id`:**
- `ext_id = 1` — `virology` (`1_000_000 .. 1_999_999`);
- `ext_id = 2` — `flora` (`2_000_000 .. 2_999_999`);
- `ext_id = 3` — `fauna` (`3_000_000 .. 3_999_999`, резерв для `v1.1`);
- `ext_id = 4` — `genetics_ext` (`4_000_000 .. 4_999_999`);
- `ext_id = 100 .. 999` — пользовательские/экспериментальные расширения (`ExtensionRegistry` запрещает дублирование `ext_id`).

**Обязательные правила PRNG для расширений:**
1. **Запрет ключа по `slot`:** для агентских вызовов `agent_u64/uniform/normal` разрешено передавать **только `np.uint64(agent_id[slot])`**, никогда не индекс слота `slot` (иначе траектория начнёт зависеть от переиспользования кучи `free_slots`).
2. **Безсостоятельный глобальный ГСЧ с явным доменным разделением (domain separation):** расширениям **запрещено** трогать общие потоки `state.rng_states`. В [rng.py](../../src/genesis/core/rng.py) добавляются `@njit`-функции с выделенным 64-битным доменным тегом `_EXT_GLOBAL_DOMAIN = np.uint64(0xE7E05A17B3C9412D)`:
   ```python
   ext_global_u64(sim_seed: uint64, tick: uint64, ext_id: uint64, draw_index: uint64) -> uint64
   ext_global_uniform(sim_seed: uint64, tick: uint64, ext_id: uint64, draw_index: uint64) -> float64
   ```
   ```python
   # Доменное разделение гарантирует, что ext_id=1 НИКОГДА не совпадёт с основателем agent_id=1 в agent_u64:
   h = splitmix64(sim_seed ^ _EXT_GLOBAL_DOMAIN ^ (tick * np.uint64(0xD1B54A32D192ED03)))
   h = splitmix64(h ^ (ext_id * np.uint64(0x94D049BB133111EB)))
   return splitmix64(h ^ (draw_index * np.uint64(0xBF58476D1CE4E5B9)))
   ```
   Диапазон `draw_index` — полный `uint64` (не ограничен `1_000_000`), что позволяет безопасно адресовать клетки крупных карт `512×512+` (например, `draw_index = sub_stream * 1_000_000_000 + y * width + x`).

---

### 3.6. Хранение состояния (`ExtensionState`), снапшоты (`SCHEMA_VERSION = "2.0"`) и канонический хэш

Каждое активное расширение владеет объектом `ExtensionState` в словаре `state.extensions[name]`:
- `arrays: dict[str, np.ndarray]` — все персистентные SoA- и сеточные массивы, участвующие в снапшоте и `compute_state_hash`;
- `agent_array_defaults: dict[str, int | float | bool]` — декларация всех массивов `arrays`, чья ось 0 имеет размер `cap` (включая многомерные массивы формы `(cap, *trailing_dims)`, например `imm_mem[cap, 4]`), вместе с детерминированным значением заполнения при `grow_pool_if_needed` (используется для автоматического роста и проверки длин в тестах);
- `scratch: dict[str, np.ndarray]` — несериализуемые рабочие буферы `@njit`;
- `meta: dict[str, Any]` — компактные JSON-сериализуемые скаляры (`allow_nan=False`).

**Политика `SCHEMA_VERSION` и контракт `save_snapshot` / `load_snapshot` ([storage.py](../../src/genesis/storage.py)):**
1. **`SCHEMA_VERSION = "2.0"` сохраняется для чистого режима `v0.2`:**
   - если `not state.extensions`, `save_snapshot` **не пишет** секцию `"extensions"` и **не включает** нулевые `ext_*` ключи в `food_ledger` / `energy_ledger` JSON (полная прямая и обратная совместимость со снапшотами `v0.2`);
   - в датаклассах `FoodLedger` и `EnergyLedger` новые поля `ext_*` имеют значения по умолчанию `0.0`, а `to_dict(include_ext=...)` / `to_array(include_ext=...)` управляются флагом `bool(state.extensions)`.
2. **При активных расширениях (`bool(state.extensions)`):**
   - в `<prefix>.npz` массивы сохраняются под ключами `ext__{name}__{array_key}` (подстрока `"__"` запрещена в `name` и `array_key`);
   - в `<prefix>.json` добавляется блок `"extensions"` (для каждого расширения: `name`, `ext_id`, `version`, `state_schema_version`, `meta`), а в `food_ledger` / `energy_ledger` записываются поля `ext_*`;
   - `load_snapshot` восстанавливает расширения через `ExtensionRegistry` и проверяет совпадение `ext_id` и `state_schema_version` (иначе `IncompatibleSnapshotError`).
3. **A/B-ветвление с подключением расширения на тике `T` (`reconcile_extensions`):**
   - в [execute_single_run](../../src/genesis/experiments/runner.py) после `state = load_snapshot(...)` и `state.config = copy.deepcopy(config)` вызывается `reconcile_extensions(state)`:
     - если расширение уже есть в `state.extensions` и включено в `new_config` — сохраняется его `ExtensionState` и пересобираются скомпилированные параметры `ExtensionRuntime`;
     - если расширение отсутствует в `state.extensions`, но включено в `new_config` (например, ветвь `B` включает `virology` поверх чистого снапшота `v0.2`) — создаётся `ExtensionState` и вызывается **`ext.on_branch_attach(state, ext_state)`**;
     - попытка **отключить** расширение, уже присутствующее в загруженном снапшоте, по умолчанию вызывает `IncompatibleSnapshotError` (явный запрет тихого отбрасывания состояния, если не указан флаг `allow_detach`).

**Контракт `compute_state_hash(state)` ([state.py](../../src/genesis/core/state.py)):**
- **Обратная совместимость:** при `not state.extensions` используются `food_ledger.to_array(include_ext=False)` и `energy_ledger.to_array(include_ext=False)` — `compute_state_hash` исполняет **в точности прежнюю последовательность байт `v0.2`**.
- Если `state.extensions` непустой, **после** базового блока в хэш детерминированно добавляются:
  1. маркер `b"EXT\x00"` + расширенные поля леджеров `ext_food_inflow/outflow` (tick+cum) и `ext_energy_drain` (tick+cum);
  2. для каждого `name` в `sorted(state.extensions.keys())`:
     - `name.encode("utf-8") + b"\x00"`, `np.uint64(ext_id).tobytes()`, `state_schema_version.encode("utf-8") + b"\x00"`;
     - для каждого `k` в `sorted(ext_state.arrays.keys())`: `k.encode("utf-8") + b"\x00"`, `arr.dtype.str.encode("utf-8") + b"\x00"`, `repr(arr.shape).encode("utf-8") + b"\x00"`, `_canonical_bytes(arr)`;
     - канонический JSON `json.dumps(ext_state.meta, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\x00"`.

---

### 3.7. Формат YAML-конфигурации, метрики, Replay и Handover

В `SimConfig` ([config.py](../../src/genesis/config.py)) добавляется опциональная секция верхнего уровня `extensions` (используется фактический ключ схемы **`tier: advanced`**):

```yaml
tier: advanced
sim_seed: 42
horizon: 2000
# ... стандартные секции map, genetics, reproduction, pheromones, aging ...

extensions:
  virology:
    enabled: true
    # Параметры валидируются датаклассом расширения (строгий _check_unknown_keys)
    init_infected: 0
    virion_decay: 0.25
    mhc_mut_prob: 0.002
  flora:
    enabled: false

events:
  - id: mainland_strain_t500
    type: "ext:virology:seed_outbreak"
    start_tick: 501
    duration: 1
    region: {kind: circle, cx: 48, cy: 32, radius: 6}
    params: {strain_id: 1, count: 5}
```

Правила валидации, хэширования и интеграции:
1. **Обратная совместимость `config_hash_sha256()`:** если секция `extensions` пуста (`{}`), `SimConfig.to_dict()` **опускает ключ `"extensions"`**, сохраняя побитовое совпадение `config_hash_sha256()` для всех конфигов `v0.2`. Если все перечисленные расширения имеют `enabled: false`, движок работает в чистом базовом режиме `v0.2` (`has_extensions = False`).
2. **Строгая валидация и кросс-проверка с `SimConfig`:** неизвестное имя расширения, неизвестный ключ внутри его конфига или событие `ext:<name>:<kind>` для отключённого/неизвестного расширения немедленно вызывают `ValueError` при `SimConfig.validate()`. Протокол `SimulationExtension` включает метод **`validate_config(sim_cfg: SimConfig, ext_cfg: Any) -> None`**, вызываемый в `SimConfig.validate()`, что позволяет расширениям проверять кросс-инварианты с базовым конфигом (например, запрет двойного счёта рецессивного груза в `genetics_ext` при `sim_cfg.genetics.inbreeding_effect_mode != "off"`).
3. **Манифесты и сравнение серий:** в `manifest.json` и `snapshot.json` при наличии активных расширений пишется:
   ```json
   "active_extensions": [
     {"name": "virology", "ext_id": 1, "version": "0.1.0", "config_sha256": "..."}
   ]
   ```
   Проверку совпадения `active_extensions` при парных сравнениях выполняют `experiments/runner.py`, `experiments/stats.py` и вьюер `compare.js` (модуль `analytics.py` остаётся чистым I/O слоем CSV/Parquet/DuckDB).
4. **Статическая схема метрик (CSV/Parquet):** каждое расширение обязано декларировать метод **`metric_columns() -> tuple[str, ...]`** (ключи автоматически префиксируются `ext_{name}_*`), а `collect_metrics(state, ext_state)` возвращает ровно этот набор скаляров. В `execute_single_run` список колонок `fieldnames` формируется как `METRICS_COLUMNS + tuple(ext_cols)`, чтобы `analytics.write_table_csv(..., extrasaction="ignore")` и Polars Parquet никогда не отбрасывали колонки расширений.
5. **Replay и Web Viewer:** предусмотрены опциональные методы `export_grid_overlays(state, ext_state) -> dict[str, np.ndarray]` (например, концентрация вирионов `[H, W]`) и **`export_agent_overlays(state, ext_state) -> dict[str, np.ndarray]`** (например, статус S/I/R на живых агентах для раскраски в `virology`). При отсутствии расширений бинарный формат `GNF2` не меняется; оверлеи расширений пишутся в опциональный sidecar-файл (`ext_replay.bin.gz`) без ломки существующего парсера `GNF2`.
6. **Handover `1→2` ([handover.py](../../src/genesis/handover.py)):** на этапе 1 `export_handover_1_to_2` фиксирует список `active_extensions` в `handover_meta.json`, а расширения могут опционально реализовать `export_handover(state, ext_state) -> dict[str, np.ndarray]` (по умолчанию `{}` — экономика Эпохи 2 не зависит от расширений Эпохи 1).

---

### 3.8. Производительность: нулевой оверхед на `fast-path`

Чтобы добавление `CouplingPorts` и `TickLifecycleBuffers` не замедляло базовый `v0.2`, применяется паттерн **0-элементных singleton-буферов** (идентичный `_EMPTY_DECISION_BUFFERS` в [decision_log.py](../../src/genesis/core/decision_log.py)):
- При `has_extensions == False` в `@njit`-ядра передаются скалярный флаг `ports_active = False` и нулевые 0-элементные `NamedTuple`-заглушки `_EMPTY_MET_PORTS`, `_EMPTY_ACTION_PORTS`, `_EMPTY_LIFECYCLE_BUFS` (никаких аллокаций `O(cap)` и `O(H·W)`, а случайное неэкранированное обращение без проверки `if ports_active:` сразу ловится в отладке).
- Внутри `@njit`-циклов ветка `if ports_active:` предсказательно не выполняется `100%` раз, давая оверхед `< 1%`.

---

## 4. Критерии приёмки и матрица верификации (`C1-ext` — `C4-ext`)

Внедрение каркаса `genesis.extensions` считается завершённым только при прохождении 4 обязательных гейтов:

1. **`C1-ext` (Побитовая совместимость и zero-overhead):**
   - `config_hash_sha256()` всех существующих YAML-конфигов `v0.2` совпадает с эталоном `v0.2`;
   - на `5` сидах × `1 000` тиков (`two_oases`, `isolated_island` с активными `drought`/`climate_shift`) `compute_state_hash` при `extensions: {}` **побитово совпадает** с `v0.2`, а снапшоты читаются без новых ключей `ext_*`;
   - на парном чередующемся (interleaved A/B, `≥ 10` повторов, чтобы исключить шум `±1.4%` из [V02-PERF](../reports/13_12_26-v02_benchmarks_and_extreme_stress.md)) бенчмарке `sustained_10k` деградация мкс/агент при выключенных расширениях не превышает **`+1.5%`** (проверка 95% ДИ разности `B − A`).
2. **`C2-ext` (Гейт скорости ADR-0001):**
   - с подключённым `NoOpExtension` и с первым боевым модулем `virology` на `10k` агентов нижняя граница 95% ДИ пропускной способности строго **`≥ 15.0 тик/с`**.
3. **`C3-ext` (Замкнутые леджеры, пул, ENG-07 и A/B-ветвление):**
   - `0` нарушений `FoodLedger` и `EnergyLedger` (`rtol=1e-10, atol=1e-8`) при всех активных портах (включая граничный случай `e <= cost + drain` и двухшаговое списание, `ext_mort_hazard = 1.0`, `ext_mate_eligible = False`, `food_inflow` в хуках 1/3/5);
   - проверка `DecisionTracker`: агент, погибший по `OUTCOME_DIED_EXT`, получает терминальную запись и корректно удаляется из `_active_set`;
   - `save_snapshot` / `load_snapshot` в середине прогона, в момент `grow_pool_if_needed`, при идемпотентном срабатывании one-shot события `ext:<name>:<kind>` и при A/B-подключении нового расширения к чистому `v0.2` снапшоту (`on_branch_attach`) дают побитовое совпадение `compute_state_hash` с непрерывным прогоном;
   - проверка `IncompatibleSnapshotError` при несовпадении `ext_id`, `state_schema_version` или несанкционированном отключении расширения снапшота;
   - проверка вымирания (`n_alive == 0`): сброс `cell_head` без чтения устаревших слотов и запись `ext_{name}_*` колонок в CSV/Parquet.
4. **`C4-ext` (Изоляция PRNG, `forkserver` и композиция):**
   - подключение «наблюдательного» расширения, активно использующего `agent_u64(..., ext_base + k)` и `ext_global_u64(...)`, но не записывающего в `CouplingPorts`, не меняет ни единого бита базовых массивов `WorldState` и `rng_states`;
   - проверка доменного разделения: `ext_global_u64(seed, tick, 1, p) != agent_u64(seed, tick, 1, p)`;
   - композиция `2` независимых расширений в `CouplingPorts` побитово коммутативна, а композиция `3` расширений инвариантна к порядку в пределах `rtol=1e-12` (IEEE 754) и не теряет точность на малых `ext_mort_hazard` (`1e-15`);
   - прогон серии с активным расширением через `SeriesRunner` (`ProcessPoolExecutor` / `forkserver`).

---

## 5. Последствия решения и риски

### Положительные последствия
- Базовое ядро `genesis.core` остаётся компактным, побитово совместимым эталоном для серий `E1–E11`.
- Появляется безопасная, `@njit`-быстрая площадка для `virology` и `flora` с полноценным A/B-ветвлением, отложенными событиями, ENG-07 и замкнутыми леджерами.
- Единый контракт снапшотов, `SplitMix64` и статической схемы метрик исключает «тихую» потерю воспроизводимости или колонок аналитики.

### Риски и меры контроля
- **Риск 1: Расширению понадобится изменить логику *внутри* Utility AI (например, «избегать больных соседей» или «выбирать вид растения») или дисассортативный выбор партнёра по MHC.**
  - *Митигация:* на этапе 1 (`v1.0`) Utility AI получает скалярные модификаторы эффективности (`ext_harvest_mult`, `ext_move_cost_mult`), а фаза `4b` — булев фильтр `ext_mate_eligible`. При переходе к `v1.1` (`flora`/`fauna`/MHC-выбор) в `CouplingPorts` добавляются сеточный порт `ext_cell_utility_bias[H, W]` и опциональный скоринг пар без ломки контракта `v1.0`.
- **Риск 2: Забытый сброс буфера, нефизичные значения в портах или рассинхрон длин при росте пула.**
  - *Митигация:* `CouplingPorts.reset_*()` выполняется централизованно в `ExtensionRuntime` перед каждой фазой; `ExtensionState.agent_array_defaults` автоматизирует рост и проверку длин; в debug/test-режиме проверяются конечность и границы всех портов.
- **Риск 3: Скрытые кросс-зависимости между активными расширениями.**
  - *Митигация:* каждое расширение декларирует `depends_on: tuple[str, ...]` и `conflicts_with: tuple[str, ...]`, проверяемые `ExtensionRegistry` до запуска симуляции.
- **Риск 4: Неокупаемость каркаса при смене фокуса на Эпоху 2 (YAGNI).**
  - *Митигация:* в [EPOCH_ROADMAP.md](../EPOCH_ROADMAP.md) Маршрут A (`ADR-0003` + `virology`) зафиксирован как основной следующий этап Эпохи 1; объём каркаса строго ограничен этапом 1 (`virology` + `flora`) без преждевременного усложнения под `fauna`.

---

## 6. Протокол приёмки реализации (`14.12.2026`)

Все 4 обязательных гейта приёмки проверены на ветке `feat/adr0003-extensions` относительно релизного тега **`v0.2`**:

| Гейт | Проверка | Результат |
|---|---|---|
| **`C1-ext` (хэши конфигов)** | `config_hash_sha256()` всех `9` эталонных YAML-конфигов `v0.2` (`configs/*.yaml`, `configs/presets/*.yaml`) | **PASS (`9/9`, `0` расхождений)** |
| **`C1-ext` (побитовая эквивалентность)** | `5` сидов × `1 000` тиков (`two_oases` + `isolated_island` с активными `drought` и `climate_shift`) vs тег `v0.2` | **PASS (`10/10` побитовое совпадение `compute_state_hash`)** |
| **`C1-ext` (zero-overhead A/B)** | Парный чередующийся бенчмарк (`10` повторов, `10 000` агентов `uniform_control`): `v0.2` (`1.5590 мкс/аг`) vs `ADR-0003` (`1.5421 мкс/аг`) | **PASS (`−1.08%`, 95% ДИ `[−1.68%, −0.48%]` $\le +1.5\%$)** |
| **`C2-ext` (скорость `10k`)** | `clean`: `1.595 мкс/аг` (`62.7 тик/с @10k`), `noop`: `1.561` (`64.1`), `genetics_ext`: `1.588` (`63.0`), `virology V2`: `1.872` (`53.4`), `virology V3`: `1.855` (`53.9`), `joint genetics+virology`: `1.865` (`53.6`, RSS `287 МБ`) | **PASS (`> 3.5×` запас к гейту `15.0 тик/с`)** |
| **`C3-ext` / `C4-ext` / `GNE1`** | Замкнутые леджеры, `OUTCOME_DIED_EXT = 10`, 2D `pool_auto_grow`, снапшоты и `on_branch_attach`, `SplitMix64` изоляция, `forkserver`, `ext_replay.bin.gz` (`GNE1`) + Node.js-паритет `binary_codec.js`, `E12–E17` | **PASS (полный пакет автотестов зелёный)** |
