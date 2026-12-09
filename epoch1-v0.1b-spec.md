# Genesis Эпоха 1 — Спецификация и план реализации `v0.1b`

> **Статус:** утверждён к реализации в ветке `feat/v0.1b` (`07.12.2026`, с учётом утверждённого [ADR-0001](docs/adr/0001-simulation-engine-and-technology-stack.md) и всех решений раздела 5).  
> **Базовая версия:** `genesis-epoch1-v0.1a.2` (`schema_version = 1.2`, `semantics_version = 1.0`, коммит `27287a6`).  
> **Целевая версия:** `genesis-epoch1-v0.1b` (`schema_version = 1.3`, `semantics_version = 1.0`, `__version__ = "0.1.0b0"`, дата проектирования: `07.12.2026`).  
> **Связанные документы:** [epoch1-spec.md](epoch1-spec.md), [SIMULATION_REFERENCE.md](SIMULATION_REFERENCE.md), [ADR-0001](docs/adr/0001-simulation-engine-and-technology-stack.md), [04-evolution-plan-and-roadmap-updates.md](docs/evaluation/04-evolution-plan-and-roadmap-updates.md), [reports/README.md](reports/README.md).

---

## 0. Область изменений и жёсткие ограничения

**Входит в `v0.1b`:**
1. Многослойный процедурный и гибридный генератор мира (`worldgen/procedural.py` + `worldgen/generator.py`) с сохранением всех 3 пресетов `v0.1a` и визуализацией PNG (`worldgen/preview.py`).
2. Двухуровневая конфигурация запуска (`basic` + `advanced`) со строгим YAML-валидатором.
3. Климатический сдвиг (`ΔT`) и событие `climate_shift` в `EventEngine` с честным списанием излишка еды в `cap_clip_loss` и 100% замкнутостью `FoodLedger` и `EnergyLedger`.
4. **Побитово-совместимый с `v0.1a.2` инженерный пакет оптимизации ядра `P1a + P1a+`** (по утверждённому [ADR-0001](docs/adr/0001-simulation-engine-and-technology-stack.md), `ENG-00`–`ENG-04`, `ENG-06`):
   - введение явного поля `semantics_version = "1.0"` (отдельно от `schema_version = "1.3"`) в `manifest.json` и `snapshot.json` (`C2`);
   - `P1a`: упаковка аргументов в `KernelParams(NamedTuple)`, инвариант `alive_by_id[:n_alive]` за $O(N)$, инкрементальный счётчик `lineage_counts` за $O(1)$, кэш `m_ones` в `EventEngine` (только при отсутствии активных событий), однопроходный подсчёт статистики в `@njit`, опциональное расширение пула (`pool_auto_grow: bool = False` по умолчанию с сохранением `max_pool_capacity` и `pool_full_hit`), полные `.npz`-снапшоты (включая статические слои карты) и проверка `@njit(cache=True)`;
   - `P1a+`: предвычисление допустимости и стоимости шага 8 соседей один раз на агента с **точным сохранением формул и порядка обращений к `RNG_AGENTS` из `v0.1a.2`** (`2.55×–2.76×` ускорения на агента при 100% побитовом совпадении траекторий на пресетах);
   - обновление `genesis benchmark` под честный сценарий с активной биологией (`metabolism_enabled = True`), выровненными окнами, 95% ДИ и нормировкой мкс/агент.

**Строго НЕ затрагивается в `v0.1b`:**
- Биология, генетика, старение Гомперца, размножение, **формулы и порядок обращений к `RNG_AGENTS` в Utility AI** (`core/genetics.py`, семантика `core/decision.py`, формулы агентов в `core/engine.py`) — остаются **побитово идентичными `v0.1a.2`** (`semantics_version = "1.0"`). Все правки физики и семантики ядра (`c_s · energy`, `k_patch`, `repro_strategy`, половое размножение, `P1b`, раздельные потоки PRNG и счётчиковый ГСЧ на агента) отложены единым пакетом в **`v0.2`** (`semantics_version = "2.0"`, см. раздел 10 [epoch1-spec.md](epoch1-spec.md) и [ADR-0001](docs/adr/0001-simulation-engine-and-technology-stack.md)).
- Инженерные стандарты неизменны: `@njit(fastmath=False, parallel=False)`, строгий детерминизм по `map_seed` и `sim_seed`, сжатые снапшоты `.npz + .json` без `pickle`, базовые зависимости ядра без `polars`/`duckdb` (аналитические пакеты изолированы в опциональном `genesis[analytics]`, CSV остаётся форматом по умолчанию), лимиты для серий прогонов `≤ 80% CPU` и `≤ 8 ГБ RAM`.

---

## 1. Многослойный генератор мира (`worldgen/procedural.py` + `worldgen/generator.py`)

Единая точка входа `generate_map(map_cfg, r_multiplier)` заменяет прямые вызовы `generate_preset_map` в `core/state.py` и `storage.py` и поддерживает **3 режима** (`map.mode`):

| Режим (`map.mode`) | Поведение | Зависимость от `map_seed` |
|---|---|---|
| **`preset`** *(по умолчанию)* | Существующие 3 пресета (`uniform_control`, `two_oases`, `north_south_gradient`) без изменений геометрии, биомов и зон спавна. Дополнительно заполняются референтные физические поля (`elevation`, `temperature_base`, `moisture`, `river_mask`), чтобы на пресетах работал `climate_shift`. | Нет (фиксированная геометрия) |
| **`procedural`** | Полная многослойная генерация (`elevation` → `temperature_base` → орография + реки + `moisture` → классификация 7 биомов) на основе `np.random.SeedSequence(map_seed)`. | Да (100% детерминизм, независимо от `sim_seed`) |
| **`hybrid`** | Макро-шаблон высоты и влажности из выбранного `preset` смешивается с процедурными слоями по параметру `preset_blend` $\beta \in [0, 1]$ (`0` = чисто процедурный, `1` = макро-шаблон пресета), после чего выполняются температура, орография, реки и классификация биомов. | Да |

Формула смешивания для `hybrid`:
$$E_{\text{hyb}} = \text{clip}_{[0,1]}\!\big(\beta \cdot E_{\text{preset}} + (1 - \beta) \cdot E_{\text{proc}}\big), \qquad M_{\text{hyb}} = \text{clip}_{[0,1]}\!\big(\beta \cdot M_{\text{preset}} + (1 - \beta) \cdot M_{\text{proc}}\big)$$

### 1.1. Четыре физических слоя (`procedural.py`)

#### Слой 1 — Рельеф `elevation` $E(y, x) \in [0, 1]$
- Многооктавный когерентный 2D-шум (градиентный шум Перлина / fBm[^fbm] на чистом NumPy, без сторонних C-библиотек, с таблицей перестановок от `map_seed`):
  $$f_{\text{fBm}}(x, y) = \frac{\sum_{k=0}^{O-1} p^k \cdot N\!\left(\frac{x \cdot \ell^k}{\lambda_0},\; \frac{y \cdot \ell^k}{\lambda_0}\right)}{\sum_{k=0}^{O-1} p^k}$$
- Лёгкое искажение координат (domain warping[^warp]) с амплитудой `warp_strength` для естественной геометрии хребтов и долин.
- Квантильная нормировка высот в $[0, 1]$ (гарантирует стабильные доли воды и горных барьеров на любом `map_seed`) + опциональный архетип **`world_archetype = "natural" | "isolated_island"`**:
  - `natural` *(по умолчанию)*: естественный рельеф с континентами, заливами, озёрами и редкими естественными изолированными островами;
  - `isolated_island`: гарантированная (100%) генерация материка и крупного изолированного острова («эффект Австралии»), разделённых непроходимым водным проливом, с посадкой отдельного стартового очага на остров для экспериментов по независимой эволюции.

#### Слой 2 — Базовая температура `temperature_base` $T_{\text{base}}(y, x)$ (в °C)
$$T_{\text{base}}(y, x) = T_{\text{north}} + (T_{\text{south}} - T_{\text{north}}) \cdot \frac{y}{H - 1} - \Gamma_{\text{lapse}} \cdot \max\!\big(0,\; E(y, x) - e_{\text{ref}}\big) + \sigma_T \cdot N_T(x, y)$$
*Пояснение:* температура плавно меняется с севера на юг (широтный градиент), падает при подъёме в горы (высотный градиент) и имеет небольшую локальную неоднородность $\sigma_T$.

Референтная температура для режима `preset`:
- `uniform_control`: равномерно $18.0^\circ\text{C}$ (оптимум).
- `two_oases`: мягкий широтный градиент от $14^\circ\text{C}$ на севере до $22^\circ\text{C}$ на юге (с небольшим охлаждением угловых `highlands` на $-4^\circ\text{C}$).
- `north_south_gradient`: широтный градиент от $16^\circ\text{C}$ (`y = 0`, северный оазис) до $30^\circ\text{C}$ (`y = H - 1`, засушливый юг).

#### Слой 3 — Орографическая дождевая тень, трассировка рек и влажность `moisture` $M(y, x) \in [0, 1]$
1. **Орографическая дождевая тень:**
   - Вдоль преобладающего ветра `wind_dir` $\in \{\text{west}, \text{east}, \text{north}, \text{south}\}$ переносится воздушная масса с текущим запасом влаги $W_{\text{air}}$ (старт от `base_moisture`):
     - при подъёме по склону ($\Delta E = E_{\text{curr}} - E_{\text{prev}} > 0$) воздух отдаёт усиленные осадки (`orographic_gain * ΔE`) на наветренном склоне и теряет запас влаги $W_{\text{air}}$;
     - за хребтом запас влаги истощён — образуется **подветренная дождевая тень** (сухие степи и `arid`);
     - на равнинах и низинах $W_{\text{air}}$ постепенно восстанавливается (`moisture_recovery`) к фону.
   - К орографической влажности добавляется мягкий fBm-шум (`moisture_noise_weight`), а жара усиливает испарение (`evap_coeff * max(0, T_base - 20)`).
2. **Трассировка рек (`river_mask`, `flow_accum`):**
   - Алгоритм **Priority-Flood**[^pflood] (сложность $O(WH \log(WH))$, $< 2$ мс для `64×64`) устраняет мелкие ложные ямки рельефа; сток направлен к границам карты и к клеткам глубокой воды ($E < e_{\text{sea}}$).
   - По подготовленному рельефу строится сток D8 (каждая сухопутная клетка сбрасывает локальные осадки + пришедший сток в самого низкого из 8 соседей) и считается накопление стока `flow_accum` (в клетках `water` реки останавливаются на береговой линии).
   - Сухопутные проходимые клетки с `flow_accum >= threshold` (масштабируемый порог по линейному размеру карты с привязкой к `river_quantile`) образуют русла рек (`river_mask = True`).
3. **Речной приток влажности:** по евклидову расстоянию до русел $d_{\text{river}}$ (`scipy.ndimage.distance_transform_edt`):
   $$M_{\text{final}}(y, x) = \text{clip}_{[0,1]}\!\left(M_{\text{oro}}(y, x) + \alpha_{\text{river}} \cdot \exp\!\left(-\frac{d_{\text{river}}(y, x)^2}{2 \sigma_{\text{river}}^2}\right)\right)$$

#### Слой 4 — Детерминированная классификация 7 биомов (`BIOME_WATER = 6`)
Правила применяются строго сверху вниз (все пороги настраиваются в `advanced`):
1. Если $e_{\text{sea}} > 0$ и $E < e_{\text{sea}}$ → **`6: water`** (глубокая непроходимая вода: моря, проливы, глубокие озёра; $K=0, r=0, \text{max\_density}=0, \text{passable}=\text{False}$). На пресетах `v0.1a` 0 клеток `water`, побитовая совместимость с `v0.1a.2` сохраняется на 100%.
2. Иначе если $E \ge e_{\text{barrier}}$ → **`0: barrier`** (непроходимые горные хребты).
3. Иначе если `river_mask[y, x]` или ($d_{\text{river}} \le r_{\text{oasis}}$ и $E < e_{\text{highlands}}$ и $T_{\text{base}} \ge T_{\text{oasis\_min}}$) → **`5: river_oasis`**.
4. Иначе если $E \ge e_{\text{highlands}}$ или $T_{\text{base}} < T_{\text{cold\_highlands}}$ → **`2: highlands`**.
5. Иначе если $M_{\text{final}} < m_{\text{arid}}$ → **`1: arid`**.
6. Иначе если $M_{\text{final}} \ge m_{\text{forest}}$ и $T_{\text{base}} \in [T_{\text{forest\_min}}, T_{\text{forest\_max}}]$ → **`4: forest_fertile`**.
7. Иначе → **`3: plains`**.

### 1.2. Сводная таблица дефолтных параметров `ProceduralMapConfig`

| Параметр | Значение по умолчанию | Диапазон | Смысл |
|---|---:|---|---|
| `octaves` | `4` | `1..8` | Число октав fBm-шума рельефа |
| `base_scale` | `24.0` | `> 1.0` | Базовый пространственный масштаб рельефа (клетки) |
| `persistence` | `0.50` | `(0, 1)` | Затухание амплитуды на каждой следующей октаве |
| `lacunarity` | `2.0` | `> 1.0` | Рост частоты на каждой следующей октаве |
| `warp_strength` | `0.25` | `≥ 0` | Сила искажения координат (domain warping) |
| `elevation_exponent` | `1.15` | `> 0` | Степень перераспределения высот (равнинность vs пики) |
| `t_north` / `t_south` | `6.0` / `26.0` | °C | Базовая температура у северного и южного краёв (`temperate`) |
| `lapse_rate` | `18.0` | `≥ 0` (°C) | Спад температуры от `e_ref` до `E = 1.0` |
| `e_ref` | `0.35` | `[0, 1]` | Опорная высота равнины для расчёта спада температуры |
| `temp_noise_std` | `1.5` | `≥ 0` (°C) | Локальная вариация температуры |
| `wind_dir` | `"west"` | `west/east/north/south` | Направление преобладающего переноса влаги |
| `base_moisture` | `0.65` | `[0, 1]` | Стартовая влажность воздушной массы (`temperate`) |
| `orographic_gain` | `2.2` | `≥ 0` | Сила выпадения осадков на наветренных склонах и дождевой тени |
| `moisture_recovery` | `0.06` | `[0, 1]` | Скорость восстановления влаги воздуха над равнинами |
| `evap_coeff` | `0.015` | `≥ 0` | Усиление испарения при $T_{\text{base}} > 20^\circ\text{C}$ |
| `river_quantile` | `0.955` | `(0.8, 0.999)` | Квантиль `flow_accum` для выделения русел рек (~4.5% клеток) |
| `river_moisture_gain` ($\alpha_{\text{river}}$) | `0.45` | `≥ 0` | Приток влажности от речного русла |
| `river_moisture_sigma` ($\sigma_{\text{river}}$) | `3.0` | `> 0` (кл.) | Ширина речного буфера влажности |
| `e_sea` | `0.12` | `[0, e_highlands)` | Уровень глубокой непроходимой воды (`6: water`; при квантильной нормировке ~12% карты) |
| `e_highlands` | `0.72` | `(e_sea, e_barrier)` | Нижняя граница нагорий |
| `e_barrier` | `0.88` | `(e_highlands, 1.0]` | Нижняя граница непроходимых горных хребтов (`0: barrier`, ~12% карты) |
| `world_archetype` | `"natural"` | `natural \| isolated_island` | Обычный мир (редкие естественные острова) или 100% генерация материк + изолированный остров |
| `spawn_mode` | `"multi_focus"` | `multi_focus \| clustered \| dispersed` | Режим стартового расселения (`multi_focus`: 2–3 очага) |
| `spawn_on_islands` | `True` | `bool` | Разрешить посадку отдельного очага `multi_focus` на крупный изолированный остров (вместимость $\ge 2 N_{\text{focus}}$) |
| `m_arid` / `m_forest` | `0.33` / `0.62` | `0 < m_arid < m_forest < 1` | Пороги влажности для `arid` и `forest_fertile` |
| `t_cold_highlands` | `4.0` | °C | Порог холодных предгорий |
| `t_forest_min` / `t_forest_max` | `7.0` / `27.0` | °C | Температурное окно лесов |
| `min_passable_frac` | `0.55` | `(0, 1]` | Минимальная доля крупнейшей 8-связной проходимой компоненты |

### 1.3. Проходимость, вместимость, достижимость спавна и визуализация
- `k_base`, `r_base`, `max_density`, `move_cost_mult`, `passable` по умолчанию берутся из таблицы [worldgen/biomes.py](src/genesis/worldgen/biomes.py) (`v0.1a.2`); в `advanced` допускаются `biome_overrides` с проверкой инвариантов.
- **Проверка 8-связности[^conn8] и спавна:**
  - Находятся все 8-связные компоненты проходимых клеток (`passable == True`); выбирается крупнейшая `main_component`.
  - Проверяется, что доля `main_component` $\ge \text{min\_passable\_frac}$ и суммарная вместимость $\sum_{(y,x) \in \text{main}} \text{max\_density}[y,x] \ge 2 \cdot N_0$; при нарушении выбрасывается явная ошибка `MapGenerationError`.
  - Все стартовые очаги `spawn_groups` формируются **строго внутри `main_component`** (приоритет: `river_oasis` → `forest_fertile` → `plains`), что гарантирует проходимость и взаимную достижимость точек спавна.
- **Визуализация (`src/genesis/worldgen/preview.py` + CLI `genesis map-preview`):**
  - Генерирует 4-панельный PNG через `matplotlib`:
    1. **Биомы** (контрастная палитра 7 биомов + % площади каждого биома в легенде + маркеры зон спавна).
    2. **Рельеф (`elevation`)** с изолиниями и подсветкой `barrier`.
    3. **Базовая температура (`temperature_base`, °C)** с цветовой шкалой.
    4. **Влажность (`moisture`) + русла рек (`river_mask`) + стрелка направления ветра**.

---

## 2. Двухуровневая конфигурация запуска (`basic` + `advanced`)

### 2.1. Простой режим (`tier: basic`)
Минимальный понятный YAML (разворачивается функцией `compile_basic_config()` в полный валидированный `SimConfig`):

```yaml
tier: basic
map_seed: 42
sim_seed: 0
horizon: 1000
mode: procedural            # preset | procedural | hybrid
preset: two_oases           # используется для preset и hybrid
preset_blend: 0.5           # только для hybrid (0.0..1.0)
map_size: 64                # целое N (квадрат N×N) или [W, H]
climate_profile: temperate  # temperate | arid | cold | lush
world_archetype: natural    # natural | isolated_island
spawn_mode: multi_focus     # multi_focus | clustered | dispersed
initial_population: 200
quick_shock: none           # none | drought_global | drought_local | blight | warming | cooling | aridification
```

**Профили климата (`climate_profile`):**

| Профиль | `t_north` / `t_south` (°C) | `base_moisture` | Характер получаемого мира |
|---|---:|---:|---|
| `temperate` | `6.0` / `26.0` | `0.65` | Сбалансированное присутствие всех 6 биомов |
| `arid` | `14.0` / `34.0` | `0.40` | Обширные пустыни и узкие речные оазисы |
| `cold` | `-2.0` / `16.0` | `0.58` | Преобладание холодных нагорий и равнин |
| `lush` | `10.0` / `24.0` | `0.82` | Влажный плодородный мир с крупными лесами и реками |

**Быстрые шоки (`quick_shock`):**
- `none` — без событий.
- `drought_global` — глобальная засуха на тиках `401..550` (`m_r = 0.35`, `m_K = 0.60`).
- `drought_local` — локальная засуха кругом радиуса `12` в центре карты (или вокруг левого оазиса на `two_oases`) на тиках `401..550` (`m_r = 0.30`, `m_K = 0.60`).
- `blight` — одноразовая вспышка гнили (`destroy_fraction = 0.5`) на тике `401`.
- `warming` — глобальное потепление (`climate_shift`, `delta_t = +6.0°C`, `ramp_ticks = 30`, тики `401..650`).
- `cooling` — глобальное похолодание (`climate_shift`, `delta_t = -6.0°C`, `ramp_ticks = 30`, тики `401..650`).

### 2.2. Расширенный режим (`tier: advanced` и обратная совместимость)
- Полный доступ ко всем секциям: `map.procedural`, `map.biome_overrides`, `climate` (кривая отклика `ΔT`), `season`, `events` (список `drought`, `blight`, `climate_shift`), а также прежние секции.
- **Строгий валидатор:**
  - Отклоняет **неизвестные ключи** в любом уровне YAML (защита от тихих опечаток).
  - Проверяет типы, диапазоны, строгий порядок порогов (`0 ≤ e_sea < e_highlands < e_barrier ≤ 1`, `0 < m_arid < m_forest < 1`, `t_forest_min < t_forest_max`) и все инварианты `v0.1a.2`.
- Все старые YAML из `configs/presets/*.yaml` загружаются без изменений (отсутствие поля `tier` трактуется как `advanced` с дефолтным `map.mode = "preset"`).
- Новые примеры в `configs/`:
  - `configs/basic_procedural.yaml`
  - `configs/basic_hybrid.yaml`
  - `configs/advanced_worldgen.yaml`
  - `configs/advanced_climate_shift.yaml`

---

## 3. Климатический сдвиг (`ΔT` и событие `climate_shift` в `EventEngine`)

### 3.1. Утверждённая формула по умолчанию (`D-lite`, `mode: "tpc_moisture"`)

В каждой клетке $(y, x)$ на тике $t$ текущая температура и сдвиг влажности:
$$T(y, x, t) = T_{\text{base}}(y, x) + \Delta T(y, x, t), \qquad M_{\text{eff}}(y, x, t) = \text{clip}_{[0, 1]}\!\big(M(y, x) + \Delta M(y, x, t)\big)$$
где $\Delta T$ и опциональный $\Delta M$ — суммы вкладов всех активных событий `climate_shift`.

1. Базовая асимметричная тепловая функция пригодности $\Phi(T) \in (0, 1]$ вокруг оптимума $T_{\text{opt}}$ (`18.0°C`, $\sigma_{\text{warm}} = 9.0^\circ\text{C} < \sigma_{\text{cold}} = 14.0^\circ\text{C}$):
   $$\Phi(T) = \begin{cases} \exp\!\left(-\dfrac{(T - T_{\text{opt}})^2}{2\,\sigma_{\text{cold}}^2}\right), & T \le T_{\text{opt}} \\[10pt] \exp\!\left(-\dfrac{(T - T_{\text{opt}})^2}{2\,\sigma_{\text{warm}}^2}\right), & T > T_{\text{opt}} \end{cases}, \qquad m_{\text{TPC}} = \frac{\Phi(T_{\text{base}} + \Delta T)}{\max\big(\Phi_{\text{floor}},\; \Phi(T_{\text{base}})\big)}$$
2. **Водный лимит бонуса роста** (закон Либиха при $m_{\text{TPC}} > 1$; предотвращает ложный «расцвет пустыни» при похолодании):
   $$m_{\text{lim}} = \begin{cases} 1 + (m_{\text{TPC}} - 1) \cdot M_{\text{eff}}^{\beta_w}, & m_{\text{TPC}} > 1 \\ m_{\text{TPC}}, & m_{\text{TPC}} \le 1 \end{cases}$$
3. **Аридизация от жары и речной буфер (VPD-фактор)** + прямой вклад $\Delta M$:
   $$m_{\text{vpd}} = \exp\!\Big(-\kappa_{\text{vpd}} \cdot \max(0,\; \Delta T) \cdot \big(1 - M_{\text{eff}}\big)\Big), \qquad m_{\text{moist}} = \exp\!\big(\kappa_m \cdot \Delta M\big)$$
   $$m_{\text{climate}}(y, x, t) = \text{clip}_{[m_{\min},\, m_{\max}]}\!\big(m_{\text{lim}} \cdot m_{\text{vpd}} \cdot m_{\text{moist}}\big)$$
   Дефолты: $\Phi_{\text{floor}} = 0.05$, $m_{\min} = 0.05$, $m_{\max} = 1.50$, $\beta_w = 1.0$, $\kappa_{\text{vpd}} = 0.05$, $\kappa_m = 1.0$. При $\Delta T = 0, \Delta M = 0$ строго $m_{\text{climate}} \equiv 1.0$.
4. Раздельное влияние на скорость роста $r$ и потолок биомассы $K$:
   $$m_{r,\text{climate}} = \big(m_{\text{climate}}\big)^{\alpha_r}, \qquad m_{K,\text{climate}} = \big(m_{\text{climate}}\big)^{\alpha_K}$$
   Дефолты: $\alpha_r = 1.0$, $\alpha_K = 0.6$.

Итоговые эффективные параметры клетки на шаге среды (`step_environment_kernel`):
$$K_{\text{eff}} = \max\!\big(0,\; K_{\text{base}} \cdot m_{K,\text{event}} \cdot m_{K,\text{climate}}\big), \qquad r_{\text{eff}} = \max\!\big(0,\; r_{\text{base}} \cdot S(t) \cdot m_{r,\text{event}} \cdot m_{r,\text{climate}}\big)$$
*(В коде `r_base` уже включает глобальный `r_multiplier`.)*

### 3.2. Альтернативные режимы для абляций и контроля
- **`mode: "tpc"`** (чистый Вариант A: эквивалент `D-lite` при $\beta_w = 0, \kappa_{\text{vpd}} = 0, \Delta M = 0$) — для изоляции чистого температурного эффекта.
- **`mode: "uniform_asymmetric"`** (Вариант B) — пространственно-однородный контроль:
  $$m_{\text{uni}} = \begin{cases} \exp(-k_{\text{warm}} \cdot \Delta T), & \Delta T > 0 \\ \exp(-k_{\text{cold}} \cdot |\Delta T|), & \Delta T \le 0 \end{cases}$$
  с дефолтами $k_{\text{warm}} = 0.12$, $k_{\text{cold}} = 0.07$. По умолчанию используется **`mode: "tpc_moisture"` (`D-lite`)**.

### 3.3. Временной профиль `climate_shift` и замкнутость балансов
Параметры события `type: "climate_shift"` в `EventSpec`:
- `region`: `all` | `circle` | `rect`.
- `start_tick`, `duration` (или `params.permanent: true` для бессрочного сдвига до конца прогона).
- `params.delta_t`: величина сдвига в °C (может быть положительной или отрицательной).
- `params.ramp_ticks` (дефолт `0`): линейный выход от `0` до `delta_t` за `ramp_ticks` тиков.
- `params.recovery_ticks` (дефолт `0`): плавный линейный возврат к `0` после окончания `duration` (при `permanent: false`).

**Гарантия 100% замкнутости `FoodLedger` и `EnergyLedger`:**
- Климатические множители вычисляются детерминированным `@njit(fastmath=False, parallel=False)` ядром и передаются в `step_environment_kernel` вместе с `m_r_map, m_k_map`.
- Любое уменьшение $K_{\text{eff}}$ ниже текущей пищи $F_t$ списывает разницу $F_t - K_{\text{eff}}$ непосредственно в `cap_clip_loss` внутри `step_environment_kernel`, гарантируя тождества `FoodLedger` и `EnergyLedger` с допуском `rtol=1e-10, atol=1e-8` на каждом тике.

---

## 4. Схема снапшотов, файлы, тесты и документация

- **Версионирование (`src/genesis/__init__.py`):**
  - `__version__ = "0.1.0b0"`
  - `MODEL_ID = "genesis-epoch1-v0.1b"`
  - `SCHEMA_VERSION = "1.3"` (повышается с `"1.2"`, старые снапшоты отклоняются `IncompatibleSnapshotError`).
  - `SEMANTICS_VERSION = "1.0"` (новое явное поле в `manifest.json` и `snapshot.json` отдельно от `SCHEMA_VERSION`, по условию `C2` [ADR-0001](docs/adr/0001-simulation-engine-and-technology-stack.md); фиксирует побитовую совместимость физики и порядка PRNG на пресетах с `v0.1a.2`).
- **`WorldState`, оптимизации `P1a + P1a+` и сжатые снапшоты (`.npz + .json`, без `pickle`):**
  - `KernelParams(NamedTuple)` для скалярных параметров `@njit`-ядер, `alive_by_id[:n_alive]` ($O(N)$), `lineage_counts` ($O(1)$), однопроходная статистика в `@njit`, кэш `m_ones` при отсутствии активных событий, предвычисление 8 соседей с сохранением порядка `RNG_AGENTS` (`P1a+`), опциональный `pool_auto_grow: bool = False` с сохранением детекции `pool_full_hit` в `Chronicle`, `@njit(cache=True)`.
  - Новые массивы в `MapData`, `WorldState` и `snapshot.npz`: `elevation` (`float64[H, W]`), `temperature_base` (`float64[H, W]`), `moisture` (`float64[H, W]`), `river_mask` (`bool[H, W]`), а также полные статические слои карты `k_base`, `r_base`, `max_density`, `move_cost_mult`, `passable`, плюс `applied_one_shot_events` и `lineage_counts`.
  - Все статические слои карты, `free_slots`, `lineage_counts` и `applied_one_shot_events` включаются в канонический `compute_state_hash()`.
  - В `TickStats` и `metrics.csv` добавляется колонка `mean_delta_t` (средний активный $\Delta T$ по проходимым клеткам на тике).
  - В `manifest.json` фиксируется `semantics_version = "1.0"` и обновляется раздел `limitations`.
- **Новые и обновляемые файлы:**
  - `src/genesis/worldgen/procedural.py` — fBm, domain warping, температура, орография, Priority-Flood + D8 реки, классификация биомов.
  - `src/genesis/worldgen/generator.py` — единый диспетчер `preset / procedural / hybrid` + проверка 8-связности и достижимости спавна + `biome_overrides`.
  - `src/genesis/worldgen/preview.py` — 4-панельный PNG-превью (+ CLI-подкоманда `genesis map-preview`).
  - `src/genesis/config.py` — `ProceduralMapConfig`, `ClimateConfig`, `BasicConfig`, `compile_basic_config`, `pool_auto_grow`, строгая валидация YAML.
  - `src/genesis/events.py` + `src/genesis/core/environment.py` — `climate_shift`, кэш `m_ones`, расчёт `delta_t_map` и `@njit`-ядро TPC-множителей.
  - `src/genesis/core/decision.py`, `src/genesis/core/state.py`, `src/genesis/core/engine.py`, `src/genesis/storage.py`, `src/genesis/cli.py` — `P1a + P1a+`, `SEMANTICS_VERSION`, полные `.npz`-снапшоты, честный `genesis benchmark`.
  - `configs/basic_procedural.yaml`, `configs/basic_hybrid.yaml`, `configs/advanced_worldgen.yaml`, `configs/advanced_climate_shift.yaml`.
  - `SIMULATION_REFERENCE.md` — обновление под `v0.1b`.
- **План тестирования (`pytest`) и обязательная матрица приёмки `C3` (из ADR-0001 §3.3):**
  - Сохранение прохождения всех 24 существующих тестов без регрессий.
  - **Матрица `C3` для `P1a + P1a+`:**
    1. **Побитовая регрессия против `v0.1a.2`:** ≥ 5 сидов × ≥ 1 000 тиков × ≥ 2 пресета (`two_oases`, `north_south_gradient`) с активными событиями `drought` и `blight` — строгое совпадение канонического `compute_state_hash` (режим `preset`, `pool_auto_grow = False`).
    2. **Снапшоты и ветвление:** `save/load` в середине активного события (`drought`, `blight`, `climate_shift`) и в момент динамического расширения пула (`pool_auto_grow = True`); парный A/B-форк с модифицированным слоем карты.
    3. **Полнота канонического хэша:** чувствительность `compute_state_hash` к статическим слоям карты, `free_slots`, `lineage_counts` и `applied_one_shot_events`.
    4. **Крайние случаи:** полное вымирание (`n_alive == 0`), `max_density == 1`, непроходимые барьеры вокруг агента (`n_feasible == 0`), обзор у границ карты, достижение потолка пула (`pool_full_hit`), детерминизм `@njit(cache=True)`.
    5. **Замер ускорения и политика TOST:** верификация ускорения на реальных пресетах с активной биологией, выровненными окнами, 95% ДИ и нормировкой мкс/агент (TOST обязателен при любой будущей смене `semantics_version` в `v0.2`).
  - `tests/test_worldgen_procedural.py` — детерминизм по `map_seed`, независимость от `sim_seed`, орографическая дождевая тень на синтетическом хребте, реки, гибридный `preset_blend`, 8-связность спавна, `MapGenerationError` при вырожденных порогах, генерация PNG-превью.
  - `tests/test_config_tiers.py` — загрузка `basic` и `advanced` YAML, строгий отлов опечаток/неизвестных ключей, проверка всех `climate_profile` и `quick_shock`, обратная совместимость `configs/presets/*.yaml`.
  - `tests/test_climate_shift.py` — тождество $m_{\text{TPC}} = 1.0$ при $\Delta T = 0$, асимметрия жара/холод, широтное расхождение потепления, `ramp_ticks` и `permanent`, **100% замкнутость `FoodLedger` и `EnergyLedger` с ненулевым `cap_clip_loss`**, эквивалентность снапшота посреди активного `climate_shift`.

---

## 5. Утверждённые решения владельца (`07.12.2026`)

1. **Формула `climate_shift`:** утверждён **`D-lite` (`mode: "tpc_moisture"`)** по умолчанию (TPC + водный лимит бонуса $\beta_w = 1.0$ + VPD-аридизация $\kappa_{\text{vpd}} = 0.05$ + опциональный `delta_m`), с поддержкой `tpc` и `uniform_asymmetric` для абляций/контроля.
2. **Водоёмы и острова:** добавляется отдельный 7-й биом **`6: water`** (`BIOME_WATER = 6`, непроходимый); квантильная нормировка высот (`e_sea = 0.12`, `e_barrier = 0.88`); режим `world_archetype = "natural"` (редкие естественные острова) и `world_archetype = "isolated_island"` (100% генерация материк + изолированный остров для экспериментов по независимой эволюции).
3. **Стартовый спавн:** `spawn_mode = "multi_focus"` по умолчанию (`clustered` и `dispersed` доступны в `advanced`); `spawn_on_islands = True` для посадки отдельного очага на крупные изолированные острова.
4. **Границы релиза `v0.1b`:** рефакторинг `experiments.py` + `Parquet` (`ENG-05`) выносится в отдельный PR сразу после `v0.1b`.
5. **Проверочный эксперимент:** обязателен после реализации и тестов (парный A/B `climate_shift` на процедурных картах + демонстрационный прогон `isolated_island`, отчёт в `reports/`).

---

## Сноски

[^fbm]: **fBm (Fractional Brownian Motion, фрактальное броуновское движение)** — сложение нескольких слоёв плавного шума («октав») разного масштаба: крупные волны формируют континенты и хребты, а мелкие добавляют естественную детализацию склонов.
[^warp]: **Domain warping (искажение координат)** — сдвиг координат $(x, y)$ дополнительным плавным полем шума перед расчётом высоты; превращает однообразные «пятна» в изогнутые горные цепи и долины.
[^pflood]: **Priority-Flood** — быстрый детерминированный алгоритм гидрологической подготовки рельефа: минимально «поднимает» мелкие локальные ямки, чтобы вода стекала по единой связной речной сети, а не застревала в случайных впадинах.
[^conn8]: **8-связность (окрестность Мура)** — две клетки считаются соединёнными, если они граничат по стороне или по диагонали (ровно так, как перемещаются агенты в Genesis). Нахождение всех зон спавна в одной 8-связной компоненте гарантирует наличие проходимого пути между ними.
[^tpc]: **TPC (Thermal Performance Curve, температурная кривая продуктивности)** — стандартная в экологии колоколообразная (обычно асимметричная) зависимость продуктивности растительности от температуры: плавный рост при приближении к оптимуму и более резкий спад при перегреве выше оптимума.
