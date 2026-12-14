# Genesis Эпоха 1 — Спецификация и план реализации `v0.1c` (Offline Web Viewer, `replay` и `ENG-07`)

> **Статус:** утверждена к реализации (`11.12.2026`, обновлена по итогам технического ревью и решений раздела 5).  
> **Базовая версия:** `genesis-epoch1-v0.1b` (`main@b42d39b`, `schema_version = "1.3"`, `semantics_version = "1.0"`) + модульный пакет `experiments/` и слой `analytics.py` из ветки `feat/eng05-experiments-analytics@92845a4` *(рекомендуется слить `ENG-05` в `main` до старта реализации `v0.1c`)*.  
> **Целевая версия:** `genesis-epoch1-v0.1c` (`__version__ = "0.1.0rc0"` — канонический PEP 440, `MODEL_ID = "genesis-epoch1-v0.1c"`, `SCHEMA_VERSION = "1.3"`, `SEMANTICS_VERSION = "1.0"`, `REPLAY_FORMAT_VERSION = "1.0"`).  
> **Связанные документы:** [epoch1-spec.md](epoch1-spec.md), [epoch1-v0.1b-spec.md](epoch1-v0.1b-spec.md), [SIMULATION_REFERENCE.md](../SIMULATION_REFERENCE.md), [ADR-0001](../adr/0001-simulation-engine-and-technology-stack.md), [04-evolution-plan-and-roadmap-updates.md](../evaluation/04-evolution-plan-and-roadmap-updates.md).

---

## 0. Область изменений и жёсткие ограничения

### 0.1. Что входит в `v0.1c`
1. **`ENG-07` — Истинное пред-тиковое логирование решений Utility AI (`tracked_agent_ids`):**
   - Запись точных пред-тиковых полезностей (`u_forage`, `u_move`, `u_reproduce`, `u_rest`), `score_c0`, `best_target`, причины движения (`move_reason`), `chosen_action`, `move_dir`, а также точного состояния агента и клетки (`x`, `y`, `energy`, `age`, `heading`, `food_c0`, `others_c0`, `mem_x/y/v_mem`) **в момент принятия решения** внутри `@njit`-цикла.
   - Устранение пост-тикового расхождения функции `explain_agent_decision(state, slot)` (которая оценивает карту уже *после* того, как сам агент и последующие агенты в `order` изменили `food` и `agent_count`).
   - Нулевые накладные расходы при пустом списке `tracked_agent_ids` и детерминированный автовыбор агентов для инспектора без единого обращения к симуляционным PRNG.
2. **Компактный оффлайн-формат `replay` (`replay_stride = 1` по умолчанию, настраиваемый шаг вплоть до `1000+`):**
   - Разделённое бинарное хранение (`replay_meta.json` + сжатые `gzip` типизированные массивы `static.bin.gz`, `roster.bin.gz`, `frames.bin.gz`, `decisions.bin.gz`), гарантирующее единицы мегабайт на диске, десятки мегабайт в RAM браузера и нулевой overhead на `JSON.parse()`.
   - По умолчанию `replay_stride = 1` (полная покадровая точность и 1-к-1 совпадение с пред-тиковыми логами `ENG-07`); опциональный `--replay-stride N` (`N >= 1`, включая `5, 10, 100, 1000+`) для тяжёлых или сверхдлинных прогонов (на сотни тысяч / миллионы тиков) с предупреждением-защитой от переполнения диска/RAM (которое пользователь может явно проигнорировать).
   - Поддержка записи реплея как из `genesis run`, так и из веток `genesis branch` (при `start_tick > 0` с привязкой к `parent_snapshot`).
3. **Оффлайн веб-плеер (`src/genesis/viewer/` + CLI `genesis view`):**
   - Строго read-only, 100% оффлайн, без Node.js/npm/сборщиков и без CDN (чистый модульный HTML5 Canvas 2D + ES2022-модули + CSS, упакованные как `package-data` внутри пакета `genesis`).
   - Локальный HTTP-сервер на stdlib `http.server.ThreadingHTTPServer` (`127.0.0.1`, без CORS-проблем, с RFC-корректной отдачей `Content-Encoding: gzip` по `Accept-Encoding`, `Cache-Control: no-store`, явными MIME-типами ES-модулей и защитой от обхода директорий).
   - Переключаемые слои карты (7 биомов вкл. `BIOME_WATER = 6`, еда `food / K_eff`, рельеф, температура `T_base`/`T_eff`, влажность + реки, климатический отклик `ΔT` / `m_r_climate` + зоны `drought`/`blight`), режимы раскраски агентов и династий (вкл. материк vs остров), таймлайн с `Chronicle` и мини-графиками, **side-by-side A/B сравнение двух веток** (с синхронной камерой, курсором, дельтами и картой разницы `B − A`), инспектор агента с разбором `ENG-07`.
   - Чёткое разделение `SimulationDataSource` (`ReplayDataSource`) и `WorldCanvasRenderer` как прямой архитектурный задел под Live-режим `v0.3` (WebSocket/FastAPI).

### 0.2. Жёсткие инварианты и запреты (нарушать запрещено)
1. **Нулевое влияние на симуляцию и побитовая совместимость (`SEMANTICS_VERSION = "1.0"`):**
   - Ни запись `replay`, ни логирование `tracked_agent_ids` (`ENG-07`) **ни при каких условиях** не имеют права изменять траекторию, состояние `WorldState`, порядок или число обращений к 4 потокам `xoshiro256**` PRNG и канонический `compute_state_hash()`.
   - Обязательный автотест: `compute_state_hash(run без replay и трекинга) == compute_state_hash(run с replay stride=1 и track_all=True)` на пресетах, процедурных картах и при активных `drought`/`blight`/`climate_shift`, а также сохранение `10/10` золотых SHA-256 тестов против `v0.1a.2` (`tests/test_p1a_c3_matrix.py`).
2. **Физика и биология ядра НЕ меняются:**
   - Все формулы `core/genetics.py`, `core/environment.py`, `core/decision.py` и `core/engine.py` остаются побитово идентичными `v0.1b` / `v0.1a.2`. Все правки физики из [epoch1-spec.md §10](epoch1-spec.md) остаются в `v0.2`.
3. **Зависимости:**
   - В базовый `[project.dependencies]` в [pyproject.toml](../../pyproject.toml) **не добавляется ни одной новой зависимости** (`numpy`, `numba`, `scipy`, `pyyaml`).
   - Сервер и бинарный формат `replay` используют строго stdlib Python (`http.server`, `gzip`, `struct`, `json`, `webbrowser`, `urllib.parse`).
   - В `src/genesis/viewer/static/` — ноль внешних JS-библиотек, ноль CDN, ноль шагов сборки.
   - `pickle` строго запрещён.
4. **Инженерные стандарты `@njit`:**
   - Сохраняется `@njit(fastmath=False, parallel=False, cache=True)` на всех вычислительных ядрах.

---

## 1. Архитектура `ENG-07`: пред-тиковое логирование решений Utility AI

### 1.1. Почему `explain_agent_decision` расходится с реальным решением
В текущем `v0.1b` функция `explain_agent_decision(state, slot)` ([src/genesis/core/decision.py:510](../../src/genesis/core/decision.py#L510-L563)) вызывается *после* завершения тика `step(state)`. К этому моменту:
1. Сам агент уже изменил `food[ay, ax]` (при `FORAGE`), `x/y/energy/heading` (при `MOVE`), `energy/agent_count` (при `REPRODUCE`) и `mem_x/mem_y/mem_food/mem_tick` (на шаге обновления памяти внутри `evaluate_agent_decision_p1a_plus`).
2. Все агенты, стоявшие *после* данного слота в случайном порядке активации `order`, уже съели часть пищи и переместились по соседним клеткам.
3. Состояние `rng_states` продвинулось вперёд, что меняет тай-брейки и выбор направления в персистентном исследовании.
4. Агент, умерший в фазе 3 (голод или старение Гомперца), вообще не доходит до фазы 5.

**Вывод:** истинные полезности, выбранная цель и пред-тиковое окружение клетки могут быть зафиксированы **только внутри `@njit`-цикла непосредственно в момент оценки решения агента**.

*(Обратная совместимость: существующая `explain_agent_decision(state, slot)` сохраняется для unit-тестов вроде `test_explain_agent_decision_is_read_only`, с явным предупреждением в docstring, что она оценивает текущее пост-тиковое состояние.)*

### 1.2. Расширение возвращаемого кортежа `evaluate_agent_decision_p1a_plus`
В [src/genesis/core/decision.py](../../src/genesis/core/decision.py) функция `evaluate_agent_decision_p1a_plus` уже вычисляет `score_c0`, `best_target_score`, `best_target_dir`, `v_mem`, `mx`, `my`, `u_forage`, `u_move`, `u_repro`, `u_rest`, `pool_full_blocked`. Для полного объяснения решения достаточно отслеживать в локальных скалярных регистрах (нулевые аллокации в памяти, ноль обращений к PRNG):

- `best_target_x: int = -1`, `best_target_y: int = -1` — координаты цели, давшей `best_target_score` (обновляются синхронно с `best_target_dir` как в ветке строгого улучшения `if sc > ...`, так и **внутри `elif`-ветки reservoir-тай-брейка** при срабатывании `rng_uniform(...) < 1/ties` в строках 379–387 для видимых клеток и 430–438 для памяти);
- `best_target_kind: int = 0` — источник `best_target`: `0 = none`, `1 = visible`, `2 = memory` (также обновляется в обеих ветках синхронно с `best_target_dir`);
- `move_reason: int = 0` — точная причина ветки `U_move`:
  - `0 = MOVE_NONE` (`"none"` — недопустимо или не перебило `score_c0 + margin` при `f_c0 >= f_mem_min`);
  - `1 = MOVE_VISIBLE_TARGET` (`"visible_target"` — `best_target_kind == 1` и `best_target_score > score_c0 + margin`);
  - `2 = MOVE_MEMORY_TARGET` (`"memory_target"` — `best_target_kind == 2` и `best_target_score > score_c0 + margin`);
  - `3 = MOVE_EXPLORE_HEADING` (`"explore_heading"` — персистентный поиск по `heading` ±45°);
  - `4 = MOVE_EXPLORE_RANDOM` (`"explore_random"` — случайный допустимый сосед при недоступном `heading` или `heading < 0`);
- `target_x`, `target_y` — итоговая целевая клетка для `MOVE` (`best_target_x/y` при `move_reason ∈ {1, 2}`, либо сосед `(ax + DX_8[cand_dir], ay + DY_8[cand_dir])` при `move_reason ∈ {3, 4}`, иначе `-1, -1`). *(Семантика для UI: при `move_reason ∈ {3, 4}` координаты `(target_x, target_y)` указывают на клетку шага исследования, тогда как `best_target_score` сохраняет отклонённую оценку лучшей просканированной цели — или `NaN`, если целей не было — чтобы объяснить, почему сработало исследование вместо целевого перехода.)*

Функция возвращает плоский кортеж скаляров (в Numba компилируется на регистры CPU без heap-аллокаций):
```python
(
    best_action,        # int (0..3)
    chosen_move_dir,    # int (-1..7)
    u_forage,           # float64
    u_move,             # float64
    u_repro,            # float64
    u_rest,             # float64
    pool_full_blocked,  # bool
    score_c0,           # float64
    best_target_score,  # float64
    target_x,           # int
    target_y,           # int
    move_reason,        # int (0..4)
    v_mem_used,         # float64 (актуальная память после шага 2, вошедшая в шаг 3)
    mem_x_used,         # int
    mem_y_used,         # int
)
```
**Гарантия побитовой идентичности:** ни одна арифметическая операция с плавающей точкой, ни один `if` ветвления Utility AI и ни один вызов `rng_uniform`/`rng_randint` не добавляются и не переставляются.

### 1.3. Механизм нулевых накладных расходов (`tracked_agent_ids`) внутри `@njit`

Чтобы при пустом списке отслеживаемых агентов накладные расходы были **строго нулевыми**, а при отслеживании $K$ агентов — $O(\log K)$ без аллокаций в памяти:

1. **Представление фильтра трекинга и буферов:**
   - В Python-обёрточном классе **`DecisionTracker`** (`src/genesis/core/decision_log.py`) хранится отсортированный уникальный массив **активных (живых)** отслеживаемых ID `active_tracked_ids: np.ndarray[int64]` (пустой `np.empty(0, dtype=np.int64)` при выключенном трекинге), флаг `track_all: bool = False`, а также предвычисленные границы `min_tid: int64`, `max_tid: int64`.
   - При вызове `step(..., decision_tracker=None)` передаются `track_mode: int8` (`0 = OFF`, `1 = IDS`, `2 = ALL`), `active_tracked_ids`, `min_tid`, `max_tid` и предварительно выделенные плоские SoA-буферы `TickDecisionBuffers` на один тик.
   - **Размер буфера (`buf_cap`) и сквозной курсор `n_logged`:** `buf_cap` вычисляется по `n_alive_before_phase3` (**до** фазы 3 старения/смерти: `n_alive_before_phase3` при `ALL`, `min(n_alive_before_phase3, len(active_tracked_ids))` при `IDS`). Каждый живой на начало тика агент производит не более одной записи (либо терминальную смерть в фазе 3, либо решение в фазе 5; новорождённые в фазе 5 не ходят). Фаза 3 возвращает число записанных смертей `n_logged`, а фаза 5 продолжает запись в тот же буфер с индекса `n_logged`.
   - **Нулевые аллокации при `track_mode == 0`:** при `decision_tracker is None` (или `track_mode == 0`) в `@njit`-ядра передаётся модульный синглтон `_EMPTY_DECISION_BUFFERS` (массивы нулевой длины), поэтому `step()` не делает ни одной аллокации NumPy на тик.

2. **Проверка внутри горячего цикла `_step_agents_kernel`:**
   ```python
   # Быстрая проверка вне / внутри цикла:
   if track_mode != 0:
       is_tracked = (track_mode == 2) or _is_id_tracked(
           agent_id[slot], tracked_ids, min_tid, max_tid
       )
   ```
   Где `_is_id_tracked` — `@njit`-функция с мгновенным отсечением по диапазону и бинарным поиском:
   ```python
   @nb.njit(fastmath=False, parallel=False, cache=True)
   def _is_id_tracked(aid: int, sorted_ids: np.ndarray, min_tid: int, max_tid: int) -> bool:
       if aid < min_tid or aid > max_tid:
           return False
       lo = 0
       hi = sorted_ids.shape[0] - 1
       while lo <= hi:
           mid = (lo + hi) >> 1
           v = sorted_ids[mid]
           if v == aid:
               return True
           if v < aid:
               lo = mid + 1
           else:
               hi = mid - 1
       return False
   ```
   - При `track_mode == 0`: **одна скалярная ветка `if track_mode != 0:`**, идеально предсказываемая branch predictor CPU (`0` обращений к памяти, `0` аллокаций, измеримый оверхед `< 1%`, в пределах шума замеров).
   - При `track_mode == 1` ($K \le 1024$): массив `active_tracked_ids` ($\le 8\text{ КБ}$) целиком помещается в L1-кэш CPU; если `aid` вне `[min_tid, max_tid]` — 2 целочисленных сравнения; иначе $\le 10$ сравнений (`~5–10 нс` на агента, `< 1%` от времени тика).

3. **Фиксация терминальной смерти до фазы действий (фаза 3):**
   - В `_step_aging_and_metabolism_kernel` дополнительно передаются `agent_id`, `food`, `heading`, `mem_x`, `mem_y` и `TickDecisionBuffers`. При `track_mode != 0` ядро фиксирует терминальную запись, если отслеживаемый агент умер от голода (`OUTCOME_DIED_STARVATION = 4`) либо от старения Гомперца (`OUTCOME_DIED_AGE = 5`).
   - **Чёткая семантика полей терминальной записи (без перегрузки `score_c0`):** `order_index = -1`, `chosen_action = 255 (DEAD)`, `outcome_code ∈ {4, 5}`, `energy` = энергия непосредственно перед обнулением (`e` до списания метаболизма при голоде; остаток `e - cost` при смерти от возраста), `food_c0 = food[y, x]`, `others_c0 = max(0, agent_count[y, x] - 1)` до декремента, `age` = возраст после инкремента, `heading`/`mem_x`/`mem_y` = текущие значения слота, `score_c0 = u_forage = u_move = u_reproduce = u_rest = best_target_score = v_mem = NaN`, `target_x = target_y = -1`, `move_dir = -1`, `move_reason = 0`, `flags = 0`. *(Стоимость метаболизма `metabolism_cost` инспектор при необходимости вычисляет точно из генома и `last_action`.)*

4. **Фиксация фактического исхода действия (фаза 5):**
   - Если `action == ACTION_REPRODUCE`, но при исполнении сработал fallback в `REST` (например, `not metabolism_enabled` или исчерпан пул/свободные клетки), в поле `outcome_code` пишется `OUTCOME_REPRO_FALLBACK_REST = 6`, при этом `chosen_action` сохраняет исходный выбор Utility AI (`ACTION_REPRODUCE = 2`).

### 1.4. Схема записи одного пред-тикового решения (`DecisionTrace`)
Буфер `TickDecisionBuffers` внутри `@njit` использует `float64` для точной совместимости с Python API (`DecisionTracker.last_tick_records()`), а при сериализации в `replay/decisions.bin.gz` упаковывается в выровненный бинарный SoA (`float32` + `int16/int32/uint8`):

| Поле | Тип в `@njit` | Тип в `decisions.bin` | Описание (строго *в момент принятия решения*) |
|---|---|---|---|
| `tick` | `int32` | `int32` (4 B) | Номер тика $t$ |
| `agent_id` | `int64` | `uint32` (4 B) | Уникальный ID агента |
| `order_index` | `int32` | `int32` (4 B) | Позиция агента в `order` на этом тике (`-1` при смерти в фазе 3) |
| `x`, `y` | `int16`, `int16` | `int16`, `int16` (4 B) | Координаты агента *до* выполнения действия |
| `energy` | `float64` | `float32` (4 B) | Энергия агента *после* метаболизма фазы 3 и *до* действия |
| `food_c0` | `float64` | `float32` (4 B) | Точный остаток еды `food[y, x]` в момент хода агента |
| `score_c0` | `float64` | `float32` (4 B) | Вычисленный `unified_cell_score` текущей клетки |
| `u_forage` | `float64` | `float32` (4 B) | Полезность `FORAGE` (`NaN` при недопустимости `-1e300`) |
| `u_move` | `float64` | `float32` (4 B) | Полезность `MOVE` (`NaN` при недопустимости) |
| `u_reproduce` | `float64` | `float32` (4 B) | Полезность `REPRODUCE` (`NaN` при недопустимости) |
| `u_rest` | `float64` | `float32` (4 B) | Полезность `REST` |
| `best_target_score` | `float64` | `float32` (4 B) | Лучший `score` среди достижимых целей (`NaN`, если цели нет) |
| `v_mem` | `float64` | `float32` (4 B) | Затухшая ценность памяти $V_{\text{mem}}(t)$, вошедшая в шаг 3 |
| `age` | `int32` | `uint16` (2 B) | Возраст агента после инкремента фазы 3 (насыщение `min(age, 65535)`) |
| `target_x`, `target_y` | `int16`, `int16` | `int16`, `int16` (4 B) | Координаты выбранной цели `MOVE` (`-1, -1` если нет) |
| `mem_x`, `mem_y` | `int16`, `int16` | `int16`, `int16` (4 B) | Координаты активной памяти на шаге 3 (`-1, -1` если пусто) |
| `others_c0` | `uint16` | `uint8` (1 B) | Число *других* агентов в `(x, y)` в момент хода (насыщение `min(others, 255)`) |
| `chosen_action` | `uint8` | `uint8` (1 B) | Выбор Utility AI (`0=FORAGE, 1=MOVE, 2=REPRODUCE, 3=REST, 255=DEAD`) |
| `outcome_code` | `uint8` | `uint8` (1 B) | Фактический исход (`0..3`, `4=DIED_STARV`, `5=DIED_AGE`, `6=REPRO_FALLBACK`) |
| `move_dir` | `int8` | `int8` (1 B) | Направление шага `0..7` или `-1` |
| `move_reason` | `uint8` | `uint8` (1 B) | `0=none, 1=visible_target, 2=memory_target, 3=explore_heading, 4=explore_random` |
| `heading` | `int8` | `int8` (1 B) | `heading` агента *до* шага (`-1` или `0..7`) |
| `flags` | `uint8` | `uint8` (1 B) | Битовая маска: `b0=forage_ok, b1=move_ok, b2=repro_ok, b3=rest_ok, b4=pool_full_blocked` |

**Итоговый размер (SoA):** `12×4 + 7×2 + 7×1 = 69 байт/запись` raw (`~15–20 байт/запись` после `gzip`) + одно финальное выравнивание `pad4` в конце файла `decisions.bin` (см. §2.4.5).

> **Почему `NaN` + `flags` вместо `-1e300` в `float32`:** в `decision.py` используется `neg_inf = -1e300`, что переполняет `float32` в `-Infinity`. Преобразование `val <= -1e290 → NaN` + явные биты допустимости в `flags` (`b0..b3` строго эквивалентны `not isnan(u_*)`, а на терминальной смерти `flags = 0`) делает формат однозначным для JS `Float32Array`, UI-графиков и round-trip преобразования `bin ↔ jsonl`.

### 1.5. Автовыбор отслеживаемых агентов, приоритет флагов и UX для UI-инспектора
Поскольку в прогоне рождаются тысячи агентов, а пользователь хочет открыть плеер и сразу исследовать решения, `DecisionTracker` поддерживает **5 детерминированных режимов** (ни один из них не обращается к `state.rng_states`!):
1. **Отключённый трекинг (`--track-auto none`):** `track_mode = 0`, нулевые накладные расходы (даже при активном `--record-replay`).
2. **Явный список (`--track-agents 0,5,12,42` и/или `config.tracked_agent_ids`):** отслеживаются указанные `agent_id`. Существующее поле `SimConfig.tracked_agent_ids` ([src/genesis/config.py:459](../../src/genesis/config.py#L459)) объединяется с `--track-agents`, при этом CLI-флаги **никогда не мутируют `SimConfig`** (сохраняя неизменным `config_hash_sha256`).
3. **Автовыборка представителей (`--track-auto sample:K`, по умолчанию `sample:12` при `--record-replay`):** перед первым тиком детерминированно выбираются `K` живых агентов из `alive_by_id[:n_alive]` со **стратификацией по активным компонентам связности `component_id`** (сначала гарантируется минимум по одному агенту в каждом обитаемом острове/материке, оставшаяся квота распределяется с равномерным шагом индексов). Это гарантирует охват острова и материка как в `genesis run` (тик 0), так и в `genesis branch` (тик 400+).
4. **Сопровождение династии (`--track-descendants`, лимит `--max-tracked N`, по умолчанию `64`, без искусственного потолка — допустимы `256`, `1024` и т.д.):**
   - Лимит `--max-tracked` ограничивает число **одновременно живых** отслеживаемых агентов (`len(active_tracked_ids) <= max_tracked`), а **не** кумулятивную сумму за весь прогон. После каждого тика на стороне Python (вне симуляционных PRNG!) `DecisionTracker` удаляет умерших агентов из `active_tracked_ids` (их прошлые решения остаются в логе) и сканирует только хвост `alive_by_id[:n_alive]` с `birth_tick == state.tick` ($O(\text{births})$).
   - Если родитель ребёнка отслеживается и есть свободные слоты до `max_tracked`, ребёнок добавляется в `active_tracked_ids` со следующего тика. При нехватке слотов среди нескольких новорождённых на одном тике приоритет детерминированно отдаётся детям из отслеживаемых династий с **наименьшим числом живых отслеживаемых представителей** (тай-брейк — меньший `agent_id`). Это гарантирует непрерывное прослеживание всех выживших отслеживаемых династий (включая остров) через тик 401 до тика 800–1 000+ без «исчерпания» лимита на 2–3 поколении!
5. **Полный трекинг (`--track-all`):** отслеживаются все живые агенты (для отладки, малых прогонов и обязательного автотеста побитовой независимости).

**Правило приоритета флагов трекинга:**
`--track-all` > явный `--track-agents` / непустой `config.tracked_agent_ids` > явный `--track-auto <none|sample:K>` > дефолт `sample:12` (только если включён `--record-replay`; без `--record-replay` трекинг выключен).  
*Защита от дурака (с возможностью проигнорировать):* при сочетании `--decisions-format jsonl` с `--track-all` или `--max-tracked >= 256` CLI печатает предупреждение о риске огромного JSONL-файла (сотни МБ / торможение браузера) и предлагает бинарный формат `bin`, не блокируя запуск при явном намерении пользователя.

**Поведение инспектора при клике на любого агента на холсте:**
- Для **любого** живого агента (даже вне `tracked_agent_ids`) плеер отображает полную карточку: `agent_id`, `lineage_id`, `parent_id` *(с корректной обработкой случая, когда родитель умер до `start_tick` ветки или вне записанных кадров)*, `generation`, `age`, `energy / E_max`, `birth_tick`, `birth_biome`, все 5 генов в сырых `[0, 1]` и физических единицах (`R_cont`, `E_max`, `move_base`, `harvest_rate`, `metabolism`), `heading`, активную память `(mem_x, mem_y, mem_food, mem_tick)`, визуальный круг обзора `R_cont`, вектор памяти и траекторию движения по записанным кадрам.
- Для агента **из `tracked_agent_ids`** дополнительно отображается блок **«Utility AI (истинный пред-тик, ENG-07)»**: столбчатая диаграмма `U_forage / U_move / U_reproduce / U_rest`, `score_c0`, порог гистерезиса `score_c0 + margin`, стрелка к `best_target` на холсте, `food_c0` и `others_c0` на момент хода, причина `move_reason`, `order_index` и мини-лента решений за соседние тики.
- В верхней панели плеера предусмотрен быстрый список **«Отслеживаемые агенты (ENG-07)»** с фильтром/поиском по `agent_id`/`lineage_id` и сортировкой «живые на текущем кадре сверху / умершие на тике T ниже» (комфортная навигация даже при 256–1024 отслеживаемых агентах).
- Для агента **вне `tracked_agent_ids`** в блоке Utility AI отображается честная пометка «Агент не отслеживался (ENG-07)» + кнопка копирования готовой CLI-команды `--track-agents <id>` для точного перепрогона (пост-тиковые приближения в JS не вычисляются, чтобы исключить рассинхронизацию с `decision.py`, см. §5.3).

---

## 2. Спецификация компактного оффлайн-формата `replay`

### 2.1. Политика версионирования (`REPLAY_FORMAT_VERSION` vs `SCHEMA_VERSION`)
В проекте уже чётко разделены две оси версионирования (ADR-0001 `C2`):
- `SCHEMA_VERSION` — бинарно-файловая совместимость снапшотов (`snapshot.npz` + `snapshot.json`);
- `SEMANTICS_VERSION` — побитовая эквивалентность физики, формул и последовательности PRNG (`"1.0"`).

В `v0.1c` формат `WorldState`, `snapshot.npz`, `snapshot.json` и `compute_state_hash()` **не изменяются ни на один байт**. Поэтому утверждена следующая схема:
- **Сохранить `SCHEMA_VERSION = "1.3"`** и **`SEMANTICS_VERSION = "1.0"`** — это обеспечивает 100% совместимость с существующими снапшотами `v0.1b` (можно напрямую запускать `genesis branch --parent-snapshot <snap_v01b> --record-replay` без перегенерации родительских снапшотов!).
- Ввести независимую константу **`REPLAY_FORMAT_VERSION = "1.0"`** в [src/genesis/__init__.py](../../src/genesis/__init__.py) и фиксировать её в `replay/replay_meta.json` и заголовках бинарных файлов (см. §5.1).

### 2.2. Сравнение форматов хранения `replay`

Сравниваются 3 варианта (все 100% без `pickle`, без сторонних JS-библиотек, грузятся из локального `http.server`):

| Критерий | **A: `JSONL` / `NDJSON` (`.jsonl.gz`)** | **B1: Плоский бинарный SoA по кадрам** | **B2 (рекомендуется): Бинарный SoA + `roster` + `gzip`** |
|---|---|---|---|
| Структура агента на кадр | ~195 B текст (`JSON`) | `56 B` (все поля в каждом кадре) | **`28 B/кадр`** (динамика) + **`35 B` 1 раз в `roster`** (статика/гены, вкл. `generation: uint32`) |
| Поле `food` на кадр | ~6 B/кл. текст | `2 B/кл.` (`uint16` квантование) | **`2 B/кл.`** (`uint16` квантование, ошибка `< 3e-4`) |
| `delta_t` / `m_r_climate` / `k_eff` | В каждом кадре | Условно по `frame_flags` (`0 B` без шока) | Условно по `frame_flags` (`0 B` без шока) |
| Парсинг в браузере | `JSON.parse()` — сотни тыс. JS-объектов, GC-фризы `2–5 с` | Zero-copy `TypedArray` (`< 20 мс`) | **Zero-copy `TypedArray` (`< 10 мс`)**, `O(1)` индекс `roster_idx` |
| Читаемость без кода | Высокая | Через `genesis.replay` | Через `genesis.replay` (+ `replay_meta.json` читаем глазами) |
| Масштабирование до `10k` агентов / A/B | **Провал** (OOM > 2 ГБ RAM) | Удовлетворительно (`~120 МБ` RAM / ветку) | **Отлично** (`~70 МБ` RAM при `stride=5`, `~38 МБ` при `stride=10`) |

### 2.3. Бюджет размера на диске (`gzip`) и памяти в браузере (RAM)

Расчёт для **рекомендуемого формата B2** (с учётом статических слоёв `26 B/кл.`, `roster` `35 B/уник.агент` при ~15–20 сменах поколений за 1 000 тиков, динамики агентов `28 B/агент/кадр`, `food` `2 B/кл./кадр`, `metrics` + `chronicle` + `20` отслеживаемых агентов `ENG-07` на каждом тике; сжатие `gzip` `compresslevel=3` — в 5–8× быстрее уровня 9 при ~90% эффективности, консервативный коэффициент: `0.35` для `food`, `0.42` для SoA агентов и `roster`):

| Сценарий прогона | Кадров | Уник. агентов (`roster`) | **B2: RAM в браузере (1 ветка)** | **B2: Диск `.gz` (1 ветка)** | **B2: RAM A/B (2 ветки)** | Для сравнения: B1 (RAM / Диск) | Для сравнения: JSONL (RAM / Диск `.gz`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`64×64`, `~300` аг., `1 000` тик., `stride=1` *(по умолчанию)*** | `1 001` | `~6 000` | **`17.8 МБ`** | **`6.6 МБ`** | `35.6 МБ` | `25.2 / 9.8 МБ` | `~420 / 18.0 МБ` |
| **`64×64`, `~1 000` аг., `1 000` тик., `stride=1`** | `1 001` | `~18 000` | **`38.0 МБ`** | **`14.2 МБ`** | `76.0 МБ` | `64.0 / 24.5 МБ` | `~1.2 ГБ / 55 МБ` |
| **`64×64`, `~300` аг., `1 000` тик., `stride=5`** | `201` | `~5 000` | **`4.1 МБ`** | **`1.5 МБ`** | `8.2 МБ` | `5.2 / 2.1 МБ` | `~85 / 3.8 МБ` |
| **`128×128`, `~2 000` аг., `1 000` тик., `stride=5`** | `201` | `~30 000` | **`19.9 МБ`** | **`7.4 МБ`** | `39.8 МБ` | `29.6 / 11.5 МБ` | `~520 / 24.0 МБ` |
| **`128×128`, `~10 000` аг., `1 000` тик., `stride=5`** | `201` | `~150 000` | **`69.8 МБ`** | **`27.1 МБ`** | `139.6 МБ` | `119.6 / 46.0 МБ` | **OOM (>2 ГБ)** / `105 МБ` |
| **`128×128`, `~10 000` аг., `1 000` тик., `stride=10`** | `101` | `~130 000` | **`38.4 МБ`** | **`14.6 МБ`** | `76.8 МБ` | `60.5 / 23.5 МБ` | `~1.1 ГБ` / `53 МБ` |
| **`64×64`, `~300` аг., `1 000 000` тик., `stride=1000`** | `1 001` | `~300 000` | **`27.5 МБ`** | **`10.5 МБ`** | `55.0 МБ` | `25.2 / 9.8 МБ` | `~420 / 18.0 МБ` |

*Надбавка при активном `climate_shift` на 250 тиках: `N_act × (k_eff + delta_t + m_r) × 2 B/кл.`: для `64×64` при `stride=1` (`250` кадров) `+6.0 МБ` RAM (`+1.2 МБ` диск), при `stride=5` (`50` кадров) `+1.2 МБ` RAM (`+0.25 МБ` диск). На тиках без активного шока надбавка равна строго `0 Б`.*

### 2.4. Файловая раскладка директории `replay/` (внутри `<run_dir>/`)

```text
<run_dir>/
├── config.yaml              # Без изменений
├── manifest.json            # Без изменений (+ "replay": "replay/replay_meta.json" в artifacts)
├── metrics.csv              # И/или metrics.parquet (ENG-05 / C4)
├── chronicle.jsonl          # Без изменений
├── snapshots/               # Без изменений (schema_version = "1.3")
└── replay/                  # Создаётся только при --record-replay
    ├── replay_meta.json     # Метаданные, конфиг фенотипов/климата, интервенции, палитра, статистика
    ├── static.bin.gz        # Статические слои карты (1 раз)
    ├── roster.bin.gz        # Реестр уникальных агентов (неизменные гены/родословная)
    ├── frames.bin.gz        # Покадровые снимки (таблица смещений + выровненные кадры)
    └── decisions.bin.gz     # Пред-тиковые логи ENG-07 (по умолчанию `bin`, либо текстовый `decisions.jsonl`)
```

**Правило 4-байтового выравнивания (критично для JS `TypedArray`):**
В JavaScript `new Float32Array(buf, off, n)` / `new Uint32Array(buf, off, n)` требуют `off % 4 === 0`, а `Uint16Array`/`Int16Array` — `off % 2 === 0`. Все бинарные файлы **Little-Endian (`<`)**, все массивы внутри секции упорядочены по убыванию размера элемента (`4 B` → `2 B` → `1 B`), а каждая секция/кадр дополняется `0..3` нулевыми байтами до границы 4 байт.

#### 1. `replay/replay_meta.json`
```json
{
  "replay_format_version": "1.0",
  "schema_version": "1.3",
  "semantics_version": "1.0",
  "model_id": "genesis-epoch1-v0.1c",
  "experiment_id": "warming_ab_test",
  "branch_name": "warming",
  "parent_snapshot_id": "runs/base/snapshots/tick_000400",
  "seeds": { "map_seed": 42, "sim_seed": 7 },
  "start_tick": 400,
  "final_tick": 1000,
  "replay_stride": 1,
  "n_frames": 601,
  "n_roster_agents": 8420,
  "n_decision_records": 7200,
  "decisions_format": "bin",
  "track_mode": "auto",
  "tracked_agent_ids": [0, 16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176],
  "food_scale": 16.06,
  "map": {
    "width": 64,
    "height": 64,
    "mode": "procedural",
    "preset": "two_oases",
    "world_archetype": "isolated_island",
    "wind_dir": "west",
    "e_sea": 0.12,
    "e_highlands": 0.72,
    "e_barrier": 0.88,
    "biome_names": ["barrier", "arid", "highlands", "plains", "forest_fertile", "river_oasis", "water"],
    "biome_rgb": [[78,78,86],[216,192,140],[156,140,122],[188,198,134],[74,128,76],[116,168,92],[34,92,168]]
  },
  "season": { "amplitude": 0.75, "period": 100, "s_min": 0.1 },
  "genetics": {
    "r_min": 1.0, "r_span": 4.0, "e_max_min": 10.0, "e_max_span": 40.0,
    "move_base_max": 1.6, "move_base_span": 1.1, "harvest_max": 3.2, "harvest_span": 1.8,
    "m0": 0.25, "c_v": 0.01, "c_s": 0.0015, "rest_discount": 0.6
  },
  "lifecycle": {
    "maturity_age": 20, "senescence_age": 80, "hard_max_age": 150,
    "e_repro_threshold": 9.0, "e_overhead": 3.0
  },
  "decision": { "h_plan": 20, "margin": 0.01, "f_mem_min": 1.0, "lambda_mem": 0.02 },
  "climate": { "mode": "tpc_moisture", "t_opt": 18.0, "sigma_cold": 14.0, "sigma_warm": 9.0 },
  "interventions": [ "... полный список EventSpec из config.events ..." ],
  "files": {
    "static": "static.bin.gz",
    "roster": "roster.bin.gz",
    "frames": "frames.bin.gz",
    "decisions": "decisions.bin.gz"
  }
}
```
*Примечания к `replay_meta.json`:*
- **`width`, `height`** всегда берутся из `state.width`, `state.height` (критично для `genesis branch`, где карта наследуется из снапшота, а не из branch-конфига).
- **`food_scale` (динамический расчёт перед записью первого кадра):**
  `food_scale = max(float(np.max(state.k_base)) * max(1.0, cfg.climate.m_max ** cfg.climate.alpha_k), float(np.max(state.food)), 1.0) * 1.05`. Это гарантирует отсутствие переполнения `uint16` при `map.biome_overrides` и повышенном `climate.m_max`, а также исключает деление на `0` на пустых картах.
- **`tracked_agent_ids` при `track_mode == "all"`:** чтобы не раздувать `replay_meta.json` на мегабайты при 100k+ агентов, при `"track_mode": "all"` в JSON пишется пустой список `[]`, а список уникальных отслеживаемых ID в UI извлекается напрямую из `decisions.bin`.

#### 2. `replay/static.bin.gz` (Little-Endian, `C = W × H`)
- **Header (16 B):** `magic = b"GNS1"` (4 B), `version = uint16(1)` (2 B), `flags = uint16(0)` (2 B), `width = uint32(W)` (4 B), `height = uint32(H)` (4 B).
- **Body (4 B → 2 B → 1 B + pad4):**
  - `elevation`: `float32[C]`
  - `temperature_base`: `float32[C]`
  - `moisture`: `float32[C]`
  - `k_base`: `float32[C]`
  - `r_base`: `float32[C]`
  - `component_id`: `int16[C]` (`0 = impassable`, `1 = материк`, `>= 2 = острова`)
  - `max_density`: `uint16[C]` (насыщение `min(v, 65535)`)
  - `biome_id`: `uint8[C]` (`0..6`)
  - `river_mask`: `uint8[C]` (`0/1`)
  - `pad4` (`0..3` нулевых байта).

#### 3. `replay/roster.bin.gz` (Little-Endian, `M = n_roster_agents`, строго отсортирован по возрастанию `agent_id`)
- **Header (16 B):** `magic = b"GNR1"` (4 B), `version = uint16(1)` (2 B), `flags = uint16(0)` (2 B), `n_agents = uint32(M)` (4 B), `reserved = uint32(0)` (4 B).
- **Body (SoA, 4 B → 2 B → 1 B + pad4; `35 B`/агент):**
  - `agent_id`: `uint32[M]`
  - `lineage_id`: `uint32[M]`
  - `parent_id`: `int32[M]` (`-1` для основателей)
  - `birth_tick`: `uint32[M]`
  - `generation`: `uint32[M]` *(расширено до `uint32` с запасом под прогоны на миллионы тиков, где поколения могут превысить `65 535`)*
  - `birth_x`: `int16[M]`
  - `birth_y`: `int16[M]`
  - `genome_q_0..4`: 5 отдельных смежных массивов `uint16[M]` (`round(clip(g, 0, 1) * 65535)`, точность `1.5e-5`)
  - `birth_biome`: `uint8[M]`
  - `pad4`.

*Гарантия сортировки `roster` и полноты при `stride > 1` + `--track-descendants`:* в `roster` попадают все агенты, появившиеся хотя бы в одном кадре `frames.bin.gz`, **плюс** все отслеживаемые агенты `ENG-07` (даже если отслеживаемый потомок родился и умер между записанными кадрами при `stride > 1`). В ходе прогона `ReplayRecorder` регистрирует метаданные агентов и сохраняет сырые кадры с `agent_id` во временный буфер/файл; в `close()` формируется строго отсортированный по возрастанию `agent_id` массив `roster`, выполняется $O(1)$ ремаппинг `agent_id → roster_idx` в каждом кадре (что также гарантирует **строгую сортировку `roster_idx` по возрастанию внутри каждого кадра**), после чего записываются `roster.bin.gz` и `frames.bin.gz` (`gzip compresslevel=3`).

#### 4. `replay/frames.bin.gz` (Little-Endian, `K = n_frames`, `C = W × H`)
- **Header (24 B):** `magic = b"GNF1"` (4 B), `version = uint16(1)` (2 B), `flags = uint16(0)` (2 B), `n_frames = uint32(K)` (4 B), `width = uint32(W)` (4 B), `height = uint32(H)` (4 B), `food_scale = float32` (4 B).
- **Index Table (`8 × K` B, 4-байтовое выравнивание):**
  - `frame_ticks`: `int32[K]` (список тиков всех кадров для $O(\log K)$ поиска по тику и A/B синхронизации)
  - `frame_offsets`: `uint32[K]` (точное байтовое смещение начала каждого кадра от начала файла; зарезервированный флаг `flags & 1` позволяет в будущем перейти на `uint64` при файлах $> 4\text{ ГБ}$)
- **Последовательность `K` кадров (каждый выровнен на 4 байта):**
  - **Frame Header (16 B):**
    - `tick`: `int32` (4 B)
    - `n_alive`: `uint32` (4 B)
    - `frame_flags`: `uint16` (`bit 0 = HAS_K_EFF`, `bit 1 = HAS_CLIMATE_MAPS`) (2 B)
    - `active_event_mask`: `uint16` (битовая маска первых 16 активных событий из `meta.interventions`; при `> 16` событий UI дополнительно сверяет окна активности по `meta.interventions`) (2 B)
    - `season_s_t`: `float32` (точный сезонный множитель $S(t)$ на этом тике; на кадре `start_tick` вычисляется напрямую из `state.tick` и `config.season`) (4 B)
  - **Dynamic Grid Layers (с обязательным clamping/saturation при квантовании):**
    - `food_q`: `uint16[C]` (`round(clip(food / food_scale, 0, 1) * 65535)`)
    - Если `frame_flags & 1` (`HAS_K_EFF`): `k_eff_q`: `uint16[C]` (в том же масштабе `food_scale`; флаг выставляется при активном `drought` **или** `climate_shift`, а на кадре `start_tick` ветки — если `not np.array_equal(state.k_eff, state.k_base)`)
    - Если `frame_flags & 2` (`HAS_CLIMATE_MAPS`): `delta_t_q`: `int16[C]` (`round(clip(dt * 100, -32768, 32767))`, шаг `0.01°C`), `m_r_clim_q`: `uint16[C]` (`round(clip(m_r * 10000, 0, 65535))`, шаг `0.0001`)
    - `pad4` (если нечётное число `uint16` элементов в секции Dynamic Grid Layers)
  - **Dynamic Agent SoA (длина `n = n_alive`, 4 B → 2 B → 1 B + pad4):**
    - `roster_idx`: `uint32[n]` (прямой $O(1)$ индекс в `roster`; **инвариант: строго отсортирован по возрастанию внутри кадра**, что даёт $O(\log n)$ бинарный поиск траектории без хэш-таблицы в RAM)
    - `energy`: `float32[n]`
    - `mem_food`: `float32[n]`
    - `mem_tick`: `int32[n]`
    - `x`: `int16[n]`, `y`: `int16[n]`, `age`: `uint16[n]` *(насыщение `min(age, 65535)`)*, `mem_x`: `int16[n]`, `mem_y`: `int16[n]`
    - `last_action`: `uint8[n]`, `heading`: `int8[n]`
    - `pad4`.

**Правило выбора кадров (`replay_stride = 1` по умолчанию, настраиваемо до `1000+`):**
- Всегда записывается **стартовый кадр** `start_tick` (тик `0` для `genesis run`, либо тик родительского снапшота для `genesis branch`).
- Далее записывается каждый тик `t`, для которого `(t - start_tick) % S == 0`.
- **Ключевые кадры событий (`C4`):** при любом `S >= 1` всегда форсируется запись кадра на тиках, где непусты `started_ev` или `ended_ev` (это гарантирует точную фиксацию 1-тикового `blight` и границ шоков даже при `stride = 5..1000` ценой `+1..2` кадра на событие).
- Всегда записывается **финальный кадр** `final_tick` (или тик вымирания), даже если `(final_tick - start_tick) % S != 0`.
- **Потоковая запись и защита от дурака (с возможностью проигнорировать):**
  - Чтобы не держать сырые кадры в RAM Python на длинных прогонах, `ReplayRecorder` сбрасывает кадры инкрементально во временный файл (spool) и собирает финальный `frames.bin.gz` (`compresslevel=3`) в `close()`.
  - Перед стартом прогона CLI оценивает ожидаемый несжатый объём кадров `(ticks_to_run / stride) * est_frame_bytes`: если оценка превышает `512 МБ`, печатается предупреждение с рекомендуемым `--replay-stride N` (с возможностью продолжить); если оценка грозит превысить `4 ГБ` лимит `uint32 frame_offsets`, CLI отказывает с рекомендацией `--replay-stride`, но оставляет явный override-флаг `--allow-large-replay` для настойчивого пользователя (в будущем эта же двухуровневая защита «предупреждение + кнопка игнорировать» переносится в UI).

#### 5. Логи решений `ENG-07`: `replay/decisions.bin.gz` (по умолчанию) или текстовый `replay/decisions.jsonl`
Записи `ENG-07` сохраняются на **каждом тике** (независимо от `replay_stride`) в одном из двух форматов, выбираемых флагом `--decisions-format bin|jsonl`. Если за прогон не записано ни одного решения (`D == 0`, например `--track-auto none`), файл всё равно создаётся валидным и пустым (16-байтовый заголовок `GND1` с `n_records = 0`, либо пустой `decisions.jsonl`), чтобы сервер никогда не возвращал `404`.

1. **Бинарный формат `bin` *(по умолчанию)* — `replay/decisions.bin.gz` (Little-Endian, `D = n_decision_records`):**
   - **Header (16 B):** `magic = b"GND1"` (4 B), `version = uint16(1)` (2 B), `flags = uint16(0)` (2 B), `n_records = uint32(D)` (4 B), `reserved = uint32(0)` (4 B).
   - **Body (SoA по всем `D` записям в хронологическом порядке `(tick, order_index)`):**
     - 4-байтовые массивы: `tick (int32)`, `agent_id (uint32)`, `order_index (int32)`, `energy (float32)`, `food_c0 (float32)`, `score_c0 (float32)`, `u_forage (float32)`, `u_move (float32)`, `u_reproduce (float32)`, `u_rest (float32)`, `best_target_score (float32)`, `v_mem (float32)` (`12 × 4 = 48 B`).
     - 2-байтовые массивы: `x (int16)`, `y (int16)`, `age (uint16)`, `target_x (int16)`, `target_y (int16)`, `mem_x (int16)`, `mem_y (int16)` (`7 × 2 = 14 B`).
     - 1-байтовые массивы: `others_c0 (uint8)`, `chosen_action (uint8)`, `outcome_code (uint8)`, `move_dir (int8)`, `move_reason (uint8)`, `heading (int8)`, `flags (uint8)` (`7 × 1 = 7 B`).
     - `pad4` (итого `69 B/запись` raw, `~15–20 B/запись` после `gzip`).
2. **Текстовый формат `jsonl` *(опционально, `--decisions-format jsonl`)* — `replay/decisions.jsonl` (UTF-8 NDJSON, по аналогии с `chronicle.jsonl`):**
   - Каждая строка — самодокументируемый JSON-объект одного решения (недопустимые полезности кодируются как `null`, `move_reason` использует канонический enum `"none" | "visible_target" | "memory_target" | "explore_heading" | "explore_random"`, числа с плавающей точкой сериализуются с `float32`-эквивалентной точностью без грубого округления, чтобы гарантировать точную эквивалентность `bin ↔ jsonl`; биты `flags b0..b3` восстанавливаются из `u_* is not None`, а `b4` — из `pool_full_blocked`):
     ```json
     {"tick":12,"agent_id":0,"order_index":41,"x":18,"y":31,"energy":17.4201,"age":29,"heading":2,"food_c0":6.8512,"others_c0":1,"mem_x":18,"mem_y":32,"v_mem":9.1403,"score_c0":0.42105,"u_forage":0.42105,"u_move":0.48912,"u_reproduce":0.28104,"u_rest":0.01161,"best_target_score":0.48912,"target_x":18,"target_y":32,"move_dir":4,"move_reason":"visible_target","chosen_action":"MOVE","outcome":"MOVE","pool_full_blocked":false}
     ```
   - В `replay_meta.json` фиксируются `"decisions_format": "jsonl"` и `"files.decisions": "decisions.jsonl"`.
   - И Python-функция `load_decision_log(run_dir)`, и `src/genesis/viewer/server.py`, и JS `ReplayDataSource` прозрачно поддерживают **оба** формата (`bin` и `jsonl`).

- **Хранение в `EventEngine` для `ReplayRecorder`:** `EventEngine` уже вычисляет `self._delta_t_buf` и `self._clim_m_r` на каждом тике с активным `climate_shift` ([src/genesis/events.py:89-92](../../src/genesis/events.py#L89-L92)). Добавляется строго read-only свойство `event_engine.last_climate_maps` (`(has_climate_shift, has_k_eff_mod, delta_t_buf, clim_m_r, active_event_mask)`), не влияющее ни на вычисления, ни на кэш `_m_ones`. **Обязательный сброс:** в самом начале `apply_for_tick` (включая ранний `return` при `not self.events`) флаги `_last_has_climate_shift`, `_last_has_k_eff_mod` и `_last_active_event_mask` сбрасываются в `False`/`0`, чтобы после завершения шока не протекали устаревшие буферы.

---

## 3. Архитектура оффлайн веб-плеера (`src/genesis/viewer/` и `genesis view`)

### 3.1. Разделение слоёв и задел под Live-режим `v0.3`

```mermaid
flowchart LR
  subgraph Backend["Локальный Python-сервер (src/genesis/viewer/server.py)"]
    SRV["ThreadingHTTPServer<br/>127.0.0.1 (read-only)"]
    RUNA["runs/branch_a/<br/>replay/*.bin.gz + metrics + chronicle"]
    RUNB["runs/branch_b/ (опц.)"]
    SRV --> RUNA
    SRV --> RUNB
  end

  subgraph Frontend["src/genesis/viewer/static/ (100% оффлайн ES-модули, 0 зависимостей)"]
    DS["SimulationDataSource<br/>(единый интерфейс данных)"]
    RPL["ReplayDataSource (v0.1c)<br/>fetch + TypedArray views"]
    WS["LiveWebSocketDataSource (v0.3)<br/>FastAPI WS + журнал интервенций"]
    CAM["ViewportCamera<br/>(zoom/pan/hover синхронизация)"]
    REN["WorldCanvasRenderer<br/>(чистый Canvas 2D рендер)"]
    CMP["CompareController<br/>(A/B синхронизация + Diff Map)"]
    CHR["ChartsRenderer & Timeline<br/>(синхронные спарклайны + Chronicle)"]
    INS["AgentInspector<br/>(карточка + ENG-07 Utility AI)"]

    RPL -.реализует.-> DS
    WS -.в v0.3 реализует.-> DS
    SRV --> RPL
    DS --> REN
    DS --> CHR
    DS --> INS
    DS --> CMP
    CAM --> REN
    CMP --> CAM
  end
```

**Ключевой контракт `SimulationDataSource` (`src/genesis/viewer/static/js/datasource.js`):**
Рендерер (`WorldCanvasRenderer`), графики (`ChartsRenderer`) и инспектор (`AgentInspector`) взаимодействуют **только** с интерфейсом `SimulationDataSource`:
- `meta`: объект метаданных мира/генетики/интервенций;
- `staticLayers`: объект типизированных массивов статических слоёв карты;
- `frameCount`, `getTickAt(idx)`, `findFrameByTick(tick)`, `getFrame(idx)` → `FrameView` (унифицированный снимок кадра);
- `metrics`: колоночные `Float32Array` всех метрик по тикам *(сопоставление с кадрами строго по значению `tick`, т.к. `frames` начинается с `start_tick`, а `metrics` — с `start_tick + 1`; значения `null` из JSON обязательно преобразуются в `NaN`, а не в `0`, чтобы после вымирания графики генов корректно прерывались!)*;
- `chronicle`: массив записей хроники;
- `getDecision(tick, agentId)` и `getDecisionHistory(agentId, centerTick, radius)`;
- `getTrajectory(agentId, upToFrameIdx, maxPoints)` *($O(\log n)$ бинарный поиск по строго отсортированному `roster_idx` в каждом кадре)*;
- `onDataUpdate(cb)` — заглушка в `v0.1c`, поток новых тиков в `v0.3`.

В `v0.3` подключение FastAPI + WebSocket сведётся к добавлению модуля `src/genesis/viewer/live.py`, класса `LiveWebSocketDataSource` и панели отправки детерминированных интервенций **без переписывания Canvas-рендерера, слоёв карты, инспектора и графиков**.

### 3.2. Структура подпакета `src/genesis/viewer/`

```text
src/genesis/viewer/
├── __init__.py
├── server.py                    # Локальный read-only ThreadingHTTPServer (stdlib), importlib.resources
└── static/
    ├── index.html               # Семантический каркас UI (header, canvas stage, right inspector, bottom timeline+charts)
    ├── css/
    │   └── style.css            # Тёмная научная тема (CSS Grid/Variables, адаптивная вёрстка A vs A|B)
    └── js/
        ├── main.js              # Точка входа: загрузка /api/config, инициализация single или compare режима
        ├── datasource.js        # Интерфейс SimulationDataSource + утилиты физических единиц (R_cont, E_max, met)
        ├── binary_codec.js      # Zero-copy парсер GNS1 / GNR1 / GNF1 / GND1 (проверка magic, выравнивания, версий)
        ├── replay_store.js      # ReplayDataSource: загрузка .bin/.json, бинарный поиск по тику/ID, траектории
        ├── colormaps.js         # Палитры (BIOME_RGB, terrain, coolwarm, YlGnBu, RdYlGn, diverging Diff, HSL династий)
        ├── viewport.js          # ViewportCamera (зум колесом вокруг курсора, pan, fit-to-view, grid↔screen, A/B sync)
        ├── vector_map.js        # Векторный движок (Marching Squares + Chaikin → Path2D, батиметрия, hillshade, сплайновые реки с D8-верховьями)
        ├── renderer.js          # WorldCanvasRenderer (режимы Вектор/Сетка (V) + векторные агенты/круги/память/зоны)
        ├── diff_renderer.js     # Расчёт и отрисовка карты разницы B - A (food, density, m_r_climate)
        ├── charts.js            # Синхронные мини-графики Canvas 2D (pop, food/ΔT, физ. гены, действия, A vs B)
        ├── timeline.js          # Плеер (Play/Pause, ±1 кадр, 1..60 FPS, скраббер + пины Chronicle)
        ├── inspector.js         # Карточка выбранного агента + график полезностей ENG-07 + список tracked agents с фильтром
        └── compare.js           # Оркестратор Side-by-Side A/B: синхронизация по tick, дельты (Δpop, Δmean_y, Δgenes)
```

### 3.3. Слои карты, визуализация агентов и инспектор

#### 1. Переключаемые слои карты (`Map Layer`)
| Слой | Источник данных | Визуализация |
|---|---|---|
| **Биомы (`biomes`)** *(по умолчанию)* | `biome_id[H, W]`, `elevation`, `river_mask` | Природная 7-цветная палитра `BIOME_RGB` из [preview.py](../../src/genesis/worldgen/preview.py) (синий — только `6: water` с батиметрией по глубине; `5: river_oasis` — спокойный луговой `#74a85c` с мягким двухступенчатым переходом поймы), переключатель **`Вектор (полигоны)` ↔ `Сетка (клетки)` (`V`)**, опциональный `hillshade` + изолинии, сплайновые реки с реконструкцией горных D8-верховий и полупрозрачный слой еды |
| **Запас еды (`food_ratio`)** | `food / K_eff` (или сырая `food`) | Градиент от тёмно-землистого (`0%`) к ярко-изумрудному (`100%`), непроходимые `barrier`/`water` выделены фоновым цветом |
| **Рельеф (`elevation`)** | `elevation[H, W]` | Топографическая шкала `terrain` + изолинии уровня моря (`e_sea`) и гор (`e_highlands`, `e_barrier`) |
| **Температура (`temperature`)** | `T_base` (или `T_base + ΔT` при шоке) | Шкала `coolwarm` (°C), в тултипе клетки точные `T_base` и `T_eff` |
| **Влажность + реки (`moisture`)** | `moisture[H, W]` + `river_mask` | Шкала `YlGnBu` + яркие голубые русла рек + индикатор направления ветра (`wind_dir`) |
| **Климатический отклик (`climate`)** | `ΔT` (°C) или `m_r_climate` | Шкала `RdYlGn` с нейтральным центром `1.0` (зелёный — выигрыш от сдвига, красный — деградация) |
| **Оверлей шоков (поверх любого слоя)** | `meta.interventions` + `active_event_mask` | Пунктирные контуры активных зон `drought` (оранжевый), `blight` (красная вспышка как по биту `active_event_mask`, так и при пересечении `ev.start_tick` из `meta.interventions`), локального `climate_shift` (фиолетовый) |

#### 2. Режимы раскраски агентов (`Agent Color`) и векторные оверлеи
- **`lineage` (Династии)** *(по умолчанию)*: детерминированный HSL-цвет по `lineage_id` (золотой угол `137.508°` для контраста соседних основателей) + опциональный маркер/обводка **остров vs материк** (по `component_id[birth_y, birth_x] > 1` или текущему `component_id > 1`!).
- **`energy`**: `energy / E_max` (красный → жёлтый → зелёный).
- **`vision` / `storage` / `mobility`**: градиент по адаптивному гену (в легенде — физическая шкала `R_cont ∈ [1..5]`, `E_max ∈ [10..50]`, `mobility ∈ [0..1]`).
- **`action`**: `FORAGE` (зелёный), `MOVE` (голубой), `REPRODUCE` (пурпурный), `REST` (серый).
- **`age` / `generation`**: непрерывный градиент от молодых к старым/поздним поколениям.
- **Отрисовка при большом скоплении:** при `agent_count[y, x] > 1` агенты в одной клетке детерминированно раскладываются микро-смещением (спираль внутри клетки `±0.28` клетки), чтобы не перекрывать друг друга полностью; при клике на переполненную клетку повторный клик циклически переключает агентов в этой клетке.
- **Оверлеи выбранного агента:**
  1. Евклидов круг обзора точного радиуса `R_cont` (пунктирная окружность).
  2. Пунктирная стрелка к активной памяти `(mem_x, mem_y)` (если `mem_x >= 0`).
  3. Сплошная яркая стрелка к `ENG-07` `best_target` `(target_x, target_y)` (если агент отслеживается и выбрал цель).
  4. Шлейф траектории по последним `30` записанным кадрам (убывающая прозрачность).

#### 3. Таймлайн, мини-графики и хроника
- Управление: `Play / Pause` (`Space`), шаг `±1` кадр (`← / →`), начало/конец (`Home / End`), скорость `1..60 FPS` (`[ / ]`), скраббер с маркерами `Chronicle` (цветовое кодирование: `event_start/end`, `population_drop`, `lineages_extinct`, `pool_capacity_full`, `world_extinct`).
- Кликабельная панель `Chronicle`: клик по любой записи мгновенно переносит таймлайн к соответствующему тику.
- Синхронные мини-графики (вертикальный курсор текущего тика + полупрозрачные полосы активных шоков):
  1. **Популяция и династии:** `n_alive` + `active_lineages`.
  2. **Еда и климат:** `total_food` + `mean_delta_t` (°C, правая ось).
  3. **Адаптивные гены в физических единицах:** `mean R_cont` (кл.), `mean E_max` (ед.), `mean mobility`.
  4. **Доли действий:** стековый или линейный график `FORAGE / MOVE / REPRODUCE / REST`.

#### 4. Side-by-Side A/B сравнение веток (`genesis view <branch_a> --compare <branch_b>`)
- **Синхронизация по `tick`:** общий таймлайн охватывает объединённый диапазон тиков `[min_tick, max_tick]`. Если у веток разные `start_tick`, разная длительность вымирания или разный `replay_stride`, для каждой ветки бинарным поиском выбирается ближайший кадр `<= current_tick` с явным бейджем, если тик ветки отстаёт/завершился.
- **Единая камера и синхронный курсор:** зум/панорамирование на холсте A синхронно двигает холст B (и Diff-холст); наведение мыши на клетку `(x, y)` в A показывает синхронный прицел и сравнительный тултип клетки `(A vs B: food, density, T_eff, m_r)` на обоих холстах.
- **Полоса дельт `B − A` на текущем тике:**
  - `Δpop` (и `%`), `Δtotal_food` (`%`), `Δactive_lineages`;
  - `Δmean_y` — сдвиг центра масс популяции по широте с явной подписью направления (`< 0` = `↑ север`, т.к. `y = 0` — север; напрямую визуализирует северную миграцию при потеплении из отчёта `V01B-02`!);
  - `ΔR_cont`, `ΔE_max`, `Δmobility`.
- **Двойные кривые на мини-графиках:** ветка A — сплошная линия, ветка B — пунктирная того же показателя.
- **Карта разницы (`Diff Map`, переключатель `[A | B]` ↔ `[A | B | Diff]`):**
  - `food_B − food_A` (расходящаяся палитра красный–белый–синий/зелёный);
  - `density_B − density_A` (разница числа агентов в клетках; сетка плотностей реконструируется на лету в `O(n_alive)` из `(x, y)` без хранения в `frames.bin`);
  - `m_r_climate_B − m_r_climate_A`.
  - *Краевой случай:* если у веток A и B не совпадают размеры карты `(W, H)`, переключатель `Diff Map` автоматически блокируется с поясняющим тултипом (а при разных `map_seed` показывается предупреждающий бейдж).

### 3.4. Локальный HTTP-сервер (`src/genesis/viewer/server.py` и `genesis view`)
- **Запуск:** `genesis view <run_dir> [--compare <run_dir_b>] [--host 127.0.0.1] [--port 0] [--no-browser]`
- **Безопасность, надёжность и read-only гарантии:**
  - По умолчанию слушает строго `127.0.0.1` (loopback).
  - Разрешены только `GET` и `HEAD`; любые `POST`/`PUT`/`DELETE`/`PATCH` получают `405 Method Not Allowed`.
  - **Явная таблица MIME-типов** (`".html"`, `".css"`, `".js": "text/javascript; charset=utf-8"`, `".json": "application/json; charset=utf-8"`, `".jsonl": "application/x-ndjson; charset=utf-8"`, `".bin": "application/octet-stream"`), чтобы `<script type="module">` гарантированно работал на любой ОС независимо от системного `/etc/mime.types` или реестра Windows.
  - **`Cache-Control: no-store`** на всех маршрутах `/api/*`, чтобы повторный прогон в ту же директорию `--out` не склеивал в браузере кэшированный `frames.bin` с новым `meta.json`.
  - Строгий белый список маршрутов + `urllib.parse.unquote` и проверка `Path.resolve().is_relative_to(root_resolved)` — любые попытки path traversal (`..`, `%2e%2e`) отклоняются с `403`/`404`:
    - `GET /`, `GET /css/*`, `GET /js/*` → статика из `importlib.resources.files("genesis") / "viewer" / "static"`.
    - `GET /api/config` → `{ "mode": "single" | "compare", "runs": { "a": {...}, "b": {...} } }`.
    - `GET /api/runs/<slot>/meta.json` → `replay/replay_meta.json` (`slot ∈ {"a", "b"}`).
    - `GET /api/runs/<slot>/<name>.bin` (`name ∈ {"static", "roster", "frames", "decisions"}`) → RFC-корректная отдача по `Accept-Encoding`: если клиент принимает `gzip` (все браузеры), файл `replay/<name>.bin.gz` отдаётся потоково напрямую с `Content-Encoding: gzip` и `Content-Length = compressed_size` (нулевая нагрузка на CPU Python — браузер распаковывает нативно на C++); если клиент не поддерживает `gzip` (например, stdlib `urllib.request`), сервер распаковывает поток на лету.
    - `GET /api/runs/<slot>/decisions.jsonl` → отдача текстового `replay/decisions.jsonl` (`Content-Type: application/x-ndjson; charset=utf-8`), если реплей записан с `--decisions-format jsonl`.
    - `GET /api/runs/<slot>/metrics.json` → читает `metrics.csv` (или `metrics.parquet` через `genesis.analytics.read_table`, поддерживая политику `C4`! При отсутствии `polars` для Parquet-only прогона возвращает понятную ошибку `501`/CLI-подсказку про `genesis[analytics]`) и отдаёт валидный колоночный JSON (`allow_nan=False`, пустые `""`/`None`/`NaN` → JSON `null`) `{ "tick": [...], "n_alive": [...], ... }`.
    - `GET /api/runs/<slot>/chronicle.jsonl` → `chronicle.jsonl`.
  - Если у `<run_dir>` отсутствует `replay/replay_meta.json`, CLI сразу завершается с понятной подсказкой:
    `Replay not found in <run_dir>. Re-run with: genesis run ... --record-replay`.

---

## 4. План изменений по файлам, CLI и матрица автотестов (`pytest`)

### 4.1. Новые и обновляемые файлы

| Файл | Статус | Назначение |
|---|---|---|
| `src/genesis/__init__.py` | Изменение | `__version__ = "0.1.0rc0"`, `MODEL_ID = "genesis-epoch1-v0.1c"`, `REPLAY_FORMAT_VERSION = "1.0"` (при сохранении `SCHEMA_VERSION = "1.3"`, `SEMANTICS_VERSION = "1.0"`) |
| `src/genesis/core/decision.py` | Изменение | Расширение кортежа `evaluate_agent_decision_p1a_plus` скалярами `score_c0`, `best_target_score`, `target_x`, `target_y`, `move_reason`, `v_mem`, `mem_x`, `mem_y` (0 изменений в формулах и PRNG) |
| `src/genesis/core/decision_log.py` | **Новый** | `DecisionTracker`, `TickDecisionBuffers`, `_EMPTY_DECISION_BUFFERS`, `@njit` `_is_id_tracked`, режимы `none / ids / sample:K / descendants / all` (лимит `max_tracked` по живым агентам + fairness по династиям), сериализация/чтение `decisions.bin.gz` и `decisions.jsonl` |
| `src/genesis/core/engine.py` | Изменение | Подключение опционального `decision_tracker: DecisionTracker | None = None` в `step()`/`run()`, `_step_aging_and_metabolism_kernel` и `_step_agents_kernel` со сквозным счётчиком `n_logged` и веткой `if track_mode != 0:` |
| `src/genesis/events.py` | Изменение | Read-only свойство `last_climate_maps` (`has_climate_shift`, `has_k_eff_mod`, `delta_t_buf`, `clim_m_r`, `active_event_mask`) с обязательным сбросом в начале `apply_for_tick` |
| `src/genesis/replay.py` | **Новый** | `ReplayRecorder` (потоковый spool, динамический `food_scale`, clamping, ключевые кадры событий, перемаппинг отсортированного `roster`), `ReplayReader`, кодеки `GNS1`/`GNR1`/`GNF1`/`GND1` с 4-байтовым выравниванием и `gzip (compresslevel=3)` |
| `src/genesis/experiments/runner.py` | Изменение | Опциональные параметры `record_replay`, `replay_stride=1`, `track_agents`, `track_auto`, `track_descendants`, `max_tracked=64`, `track_all`, `decisions_format` (`"bin" \| "jsonl"`), `allow_large_replay` в `execute_single_run` + запись `artifacts.replay` в `manifest.json` |
| `src/genesis/viewer/` (`__init__.py`, `server.py`, `static/**`) | **Новый пакет** | Локальный read-only `ThreadingHTTPServer` (`Accept-Encoding`, `Cache-Control: no-store`, явные MIME-типы, CSV/Parquet → `metrics.json`) + 100% оффлайн ES-модульный HTML5 Canvas плеер (13 JS-модулей по §3.2, включая векторный движок `vector_map.js`) |
| `src/genesis/cli.py` | Изменение | Флаги `--record-replay`, `--replay-stride` (по умолчанию `1`), `--allow-large-replay`, `--track-agents`, `--track-auto`, `--track-descendants`, `--max-tracked`, `--track-all`, `--decisions-format {bin,jsonl}` в `run` и `branch`; новая подкоманда `genesis view` |
| `pyproject.toml` | Изменение | Обновление `version = "0.1.0rc0"`, включение `[tool.setuptools.package-data]` (`genesis = ["viewer/static/*", "viewer/static/css/*", "viewer/static/js/*"]`); **0 новых зависимостей** |
| `SIMULATION_REFERENCE.md`, `README.md` | Изменение | Документация команд `genesis run --record-replay`, `genesis branch --record-replay`, `genesis view` и `ENG-07` |

### 4.2. CLI-интерфейс `v0.1c`

```bash
# 1. Одиночный прогон с полной покадровой записью replay (stride=1 по умолчанию) и авто-трекингом ENG-07
genesis run --config configs/basic_procedural.yaml --seed 42 --ticks 1000 \
    --snapshot-at 400 --record-replay \
    --track-auto sample:12 --track-descendants --out runs/demo_base

# 2. A/B ветвление от снапшота с записью replay для обеих веток
genesis branch --parent-snapshot runs/demo_base/snapshots/tick_000400 \
    --config configs/basic_procedural.yaml --name control --ticks 1000 \
    --record-replay --track-auto sample:12 --out runs/demo_control

genesis branch --parent-snapshot runs/demo_base/snapshots/tick_000400 \
    --config configs/advanced_climate_shift.yaml --name warming --ticks 1000 \
    --record-replay --track-auto sample:12 --out runs/demo_warming

# 3. Точечный трекинг конкретных агентов (с текстовым логом решений JSONL для прямого чтения/jq)
genesis run --config configs/presets/two_oases.yaml --seed 1 --ticks 500 \
    --record-replay --track-agents 0,7,42,108 \
    --decisions-format jsonl --out runs/inspect_run

# 4. Сверхдлинный / тяжёлый прогон с прореживанием кадров и расширенным трекингом
genesis run --config configs/basic_procedural.yaml --seed 42 --ticks 100000 \
    --record-replay --replay-stride 100 --track-auto sample:24 \
    --track-descendants --max-tracked 256 --out runs/long_evo

# 5. Запуск оффлайн веб-плеера (одиночный и Side-by-Side A/B)
genesis view runs/demo_base
genesis view runs/demo_control --compare runs/demo_warming --port 8765
```

### 4.3. Матрица автотестов (`pytest`)

| № | Файл тестов | Проверяемые инварианты и сценарии |
|---|---|---|
| **1** | `tests/test_p1a_c3_matrix.py` *(сущ.)* + `tests/test_eng07_and_replay_invariants.py` | **Жёсткий инвариант побитовой независимости:** `compute_state_hash(без replay/трекинга) == compute_state_hash(replay stride=1 + track_all=True)` на `two_oases`, `north_south_gradient`, `procedural (isolated_island)` с активными `drought`, `blight`, `climate_shift`. Все `10/10` золотых хэшей `v0.1a.2` совпадают побитово как без трекера, так и с `DecisionTracker(track_all=True)`. Проверка неизменности `config_hash_sha256` при CLI-трекинге и отсутствия регрессии скорости (`< 3%` шум) при `track_mode == 0`. |
| **2** | `tests/test_eng07_decision_logging.py` | **Точность пред-тикового `ENG-07`:** (а) синтетический кейс с двумя агентами на одной клетке, где агент A съедает еду до хода B → пред-тиковый `food_c0` и `u_forage` агента B совпадают с промежуточным состоянием, в то время как пост-тиковый `explain_agent_decision` расходится; (б) точное совпадение `u_forage/u_move/u_repro/u_rest/score_c0/target_x/target_y/move_reason` со всеми 4 ветками (`visible_target`, `memory_target`, `explore_heading`, `explore_random`) и reservoir-тай-брейком на кейсах B1 и B3; (в) логирование `DIED_STARVATION`, `DIED_AGE` (с чистыми `NaN` в `score_c0/u_*`, `flags=0`) и `REPRO_FALLBACK_REST`; (г) детерминизм стратифицированного `sample:K` (охват острова в `run` и `branch`), объединение с `config.tracked_agent_ids`, `--track-auto none` и непрерывное отслеживание потомков через 500+ тиков при активном лимите `--max-tracked` с lineage fairness. |
| **3** | `tests/test_replay_format.py` | **Кодеки `GNS1/GNR1/GNF1/GND1`, текстовый `decisions.jsonl` и краевые случаи:** round-trip точность (`|Δgene| < 1e-4`, `|Δfood| < 3e-4`, `|ΔT| < 0.01°C`) и эквивалентность чтения `decisions.bin.gz` vs `decisions.jsonl` (вкл. пустой лог `D == 0`); проверка 4-байтового выравнивания каждого поля на нечётных размерах карты (`63×65`) и нечётных `n_alive` (`0, 1, 3, 17`); динамический `food_scale` при `biome_overrides` (`k_base=30`) и `m_max > 1` + clamping; строгая сортировка `roster.agent_id` и `frame.roster_idx` даже при `stride=5` + отслеживаемых агентах, умерших между кадрами; форс-кадр на 1-тиковом `blight` при `stride=5`; корректность `HAS_K_EFF` при `drought` и `branch` из снапшота внутри шока (`0 Б` без шока); `generation: uint32`; проверка бюджета диска (`64×64, stride=1` < `10 МБ`, `stride=5` < `3 МБ`). |
| **4** | `tests/test_viewer_server.py` | **HTTP-сервер и read-only безопасность:** запуск на эфемерном порту (`port=0`), корректные ответы `GET /`, `/js/main.js` (`text/javascript`), `/api/config`, `/api/runs/a/meta.json` (`Cache-Control: no-store`), `/api/runs/a/frames.bin` (как с `Accept-Encoding: gzip` → `Content-Encoding: gzip`, так и без него → распакованный `GNF1`), `/api/runs/a/decisions.bin` (вкл. `D == 0`) и `/api/runs/a/decisions.jsonl`, `/api/runs/a/metrics.json` (из CSV и Parquet; валидный JSON `allow_nan=False` с `null` после вымирания), режим `--compare` (`a` + `b`); отклонение path traversal (`..`, `%2e%2e` → `403`/`404`) и write-методов (`POST/PUT/DELETE → 405`); понятная ошибка CLI при отсутствии `replay/`. |
| **5** | Все существующие тесты (`tests/*.py`) | 100% прохождение всех существующих тестов (`v0.1a.2`, `v0.1b`, `C3`, `ENG-05`) без единой регрессии. |

---

## 5. Утверждённые решения владельца (`11.12.2026`)

1. **Версионирование (`SCHEMA_VERSION` vs `REPLAY_FORMAT_VERSION` — Вариант A):** сохраняются `SCHEMA_VERSION = "1.3"` и `SEMANTICS_VERSION = "1.0"` (100% совместимость со снапшотами `v0.1b`), вводится отдельная константа `REPLAY_FORMAT_VERSION = "1.0"`, а версия пакета выровнена по каноническому PEP 440 (`__version__ = "0.1.0rc0"`, `MODEL_ID = "genesis-epoch1-v0.1c"`).
2. **Структура директорий и упаковка плеера (`src/genesis/viewer/`):** веб-плеер оформляется как подпакет `src/genesis/viewer/` (`server.py` + `static/{index.html, css/, js/}`) с включением в `package-data` в `pyproject.toml` и загрузкой через `importlib.resources` (полная работоспособность после wheel-установки и естественное расширение под `live.py` в `v0.3`).
3. **Бинарная раскладка `replay` и шаг записи кадров (Вариант B2 + `replay_stride = 1` по умолчанию):** разделённый бинарный SoA (`static.bin.gz` + отсортированный `roster.bin.gz` с `35 B`/уникальный агент, вкл. `generation: uint32` с запасом под миллионы тиков + `frames.bin.gz` с `28 B`/агент/кадр и динамическим `food_scale`), 4-байтовое выравнивание, `gzip compresslevel=3` и RFC-корректная отдача по `Accept-Encoding`. По умолчанию `replay_stride = 1` (полная покадровая детализация и 1-к-1 совпадение с `ENG-07`); поддерживается произвольный `--replay-stride N` (вплоть до `1000+`) с ключевыми кадрами событий (`blight`/границы шоков) и предупреждениями-защитами от переполнения диска/RAM с возможностью явного игнорирования (`--allow-large-replay`).
4. **Инспектор, активный лимит `--max-tracked` и авто-трекинг по умолчанию:** при `--record-replay` по умолчанию включается детерминированный `--track-auto sample:12` (стратификация по `component_id` — гарантированный охват острова в `run` и `branch`; отключается через `--track-auto none`). Лимит `--max-tracked` (по умолчанию `64`, без искусственного потолка — доступны `256`, `1024`+) ограничивает число **одновременно живых** отслеживаемых агентов с честным распределением по династиям. При клике на неотслеживаемого агента показывается полная карточка + кнопка копирования `--track-agents <id>` без пост-тикового приближения в JS.
5. **Формат и частота записи `ENG-07`:** логи решений пишутся на **каждом тике** (независимо от `replay_stride`). По умолчанию используется компактный бинарный `replay/decisions.bin.gz` (`69 B/запись` raw, `--decisions-format bin`), с дополнительной опцией `--decisions-format jsonl` (`replay/decisions.jsonl`, с предупреждением при опасном сочетании с `--track-all` / `--max-tracked >= 256`). Оба формата прозрачно поддерживаются в `load_decision_log()`, `src/genesis/viewer/server.py` и JS `ReplayDataSource`.
6. **Карта разницы (`Diff Map`) в Side-by-Side A/B режиме:** в режиме `--compare` реализуется переключатель `[A | B]` (по умолчанию) ↔ `[A | B | Diff]` (`food_B − food_A`, `density_B − density_A`, `m_r_climate_B − m_r_climate_A`, автоотключение при несовпадении `(W, H)`) плюс верхняя полоса численных дельт (`Δpop`, `Δfood`, `Δmean_y` с направлением `↑ север`, `ΔR_cont`, `ΔE_max`, `Δmobility`).
