# Genesis — Единый справочник формул и настроек симуляции (Эпоха 1)

> **Актуальная версия ядра:** `genesis-epoch1-v0.3` (`schema_version = 2.0`, `semantics_version = 2.0`, `replay_format_version = 2.0` + `GNE1`, дата актуализации: 16.12.2026).  
> **Назначение файла:** единый источник истины по всем математическим формулам, параметрам по умолчанию, единицам измерения и истории изменений ядра (`v0.1a` → `v0.1a.1` → `v0.1a.2` → `v0.1b` → `v0.1c` → `v0.2` → **`v0.3`**). Полная спецификация механик `v0.2` — в [epoch1-v0.2-spec.md](specs/epoch1-v0.2-spec.md) и [ADR-0002](adr/0002-geometry-and-v02-architecture.md); архитектура расширений `v0.3` — в [ADR-0003](adr/0003-extension-kernel-architecture.md), [ext-virology-spec.md](specs/ext-virology-spec.md) и [ext-genetics-dfe-spec.md](specs/ext-genetics-dfe-spec.md).  
> **Связанный код:** [config.py](../src/genesis/config.py), [biomes.py](../src/genesis/worldgen/biomes.py), [procedural.py](../src/genesis/worldgen/procedural.py), [generator.py](../src/genesis/worldgen/generator.py), [genetics.py](../src/genesis/core/genetics.py), [pedigree.py](../src/genesis/core/pedigree.py), [recessive_load.py](../src/genesis/core/recessive_load.py), [matching.py](../src/genesis/core/matching.py), [environment.py](../src/genesis/core/environment.py), [decision.py](../src/genesis/core/decision.py), [decision_log.py](../src/genesis/core/decision_log.py), [engine.py](../src/genesis/core/engine.py), [events.py](../src/genesis/events.py), [replay.py](../src/genesis/replay.py), [handover.py](../src/genesis/handover.py), [server.py](../src/genesis/viewer/server.py).

---

## 1. История версий параметров (`v0.1a` → `v0.1a.1` → `v0.1a.2` → `v0.1b`)

> **Крупный релиз `v0.2` (`schema_version = 2.0`, `semantics_version = 2.0`, `replay_format_version = 2.0`):**
> - **Геометрия `G1` (`geometry.mode = "octile_sqrt2"`, `no_corner_cutting = True`):** цена диагонального шага $\times\sqrt{2}$, рельефно-точная оценка пути `est_travel(c, d)` без двойного учёта, запрет диагональных проколов через стык воды/барьеров (эквивалентно 4-связным компонентам в `worldgen`).
> - **`ENG-08` PRNG + `P1b`:** `SeedSequence.spawn(5)` (`ENV`, `EVENTS`, `ORDER`, `SPAWN`, `AUX`) + безсостоятельный счётчиковый `SplitMix64(sim_seed, tick, agent_id, purpose)`, `O(N)` спавн основателей.
> - **Физика и 5-осевой геном (`NUM_GENES = 7`):** двухкомпонентный налог хранения (`c_s_load = 0.0020`, `c_s_cap = 0.0002`, `c_soc = 0.005`), `k_patch = 0.0`, новые оси `repro_strategy (g3)` и `sociality (g4)` + `temperament` (`σ = 0.06`, `±0.15`).
> - **Половое размножение, IBD и 64-битный рецессивный груз:** `O(N)` cell linked-list (с инкрементальной синхронизацией в фазе 5), фаза 4b парного matching (`random` / `avoid_close_kin`), симметричное исполнение пар (`act_reproduce == 2 * births`), откалиброванные дефолты полового режима и 3-фазного старения (`maturity_age = 15`, `post_repro_age = senescence_age = 130`, `hard_max_age = 210`, `juvenile_harvest_floor = 0.70`, `e_overhead = 1.8`, `e_repro = 5.0 + 10.0·g3`, `cooldown_max = 6`, `phi = 0.40 + 0.20·g3`, `w_r = 5.5`), плоский `PedigreeTable` + табличный `@njit` IBD (`D = 5`, `ibd_nodes[128]`), 64-битные хромосомы `chrom_a/b` (SWAR `popcount64`, `deaths_load`, *genetic purging*).
> - **Феромоны, родственный делёж и 3-фазное старение:** консервативный симметричный `G1` лапласиан `trail[H, W]` с анти-ant-mill защитой и скидкой прото-дорог (`-15%`), 5-е действие `ACTION_SHARE` (правило Гамильтона + `EnergyLedger.share_loss`), 3-фазное старение с компенсаторами опыта и «эффекта бабушки».
> - **`replay v2.0`, `Handover 1→2` и эксперименты `E8–E11`:** форматы `GNS2/GNR2/GNF2/GND2`, обновлённый оффлайн веб-плеер, экспорт `export_handover_1_to_2` (`pedigree_dag_csr.npz` + `alive_kinship_csr.npz`), `SeriesRunner.table_format = "auto"`.

> **Важно про `v0.1b` / `v0.1c` (`schema_version = 1.3`, `semantics_version = 1.0`, `replay_format_version = 1.0`):** биология, генетика, старение Гомперца, Utility AI и порядок обращений к `RNG_AGENTS` **побитово идентичны `v0.1a.2`** (подтверждено `10/10` тестами SHA-256 на 1 000 тиках с активными `drought` и `blight`, как без записи, так и при `replay stride=1 + track_all=True`). В `v0.1b` добавлены: побитово-совместимые оптимизации `P1a + P1a+`, многослойный `worldgen` с `6: water` и `isolated_island`, двухуровневый YAML и `climate_shift` (`D-lite`). В `v0.1c` добавлены: истинное пред-тиковое логирование решений Utility AI (`ENG-07`, `DecisionTracker`, `bin`/`jsonl`), компактный бинарный `replay` (`GNS1/GNR1/GNF1/GND1`) и 100% оффлайн read-only HTML5 Canvas веб-плеер (`genesis view`, включая синхронное A/B сравнение `--compare` и карту разницы `B − A`).

Чтобы было легко сравнивать старые и новые отчёты в `reports/`, все изменения параметров между версиями сведены в одну таблицу:

| Параметр (в коде) | `v0.1a` (`schema 1.0`) | `v0.1a.1` (`schema 1.1`) | **`v0.1a.2` (`schema 1.2`, тек.)** | Зачем меняли |
|---|---:|---:|---:|---|
| `season.amplitude` (`A_season`) | `0.30` | `0.75` | **`0.75`** | Сделали зиму ощутимой (`S_trough = 0.25` вместо `0.70`), чтобы запас энергии стал нужен |
| `season.period` (`T_season`) | `50` тик | `100` тик | **`100` тик** | Зима ~50 тиков вместо ~15 |
| `genetics.c_s` | `0.003` | `0.0015` | **`0.0015`** | Снизили налог на хранение энергии вдвое |
| `genetics.e_max_min` / `e_max_span` | `20` / `60` (`[20, 80]`) | `20` / `60` (`[20, 80]`) | **`10` / `40` (`[10, 50]`)** | При `E_max_min = 20` агент с `storage=0` жил 69 тиков без еды (> зимы); при `10` — ~36 тиков (< зимы) |
| Порог размножения | `0.7 · E_max` (`theta_repro`) | `16.0` (`e_repro_threshold`) | **`9.0` (`e_repro_threshold`)** | Отвязали порог от `E_max`, чтобы большой запас не тормозил размножение в 4 раза |
| `lifecycle.e_overhead` | `5.0` | `5.0` | **`3.0`** | Согласовано с `e_repro_threshold = 9.0` (правило `threshold > overhead + 1`) |
| `decision.e_ref` (знаменатель полезностей) | личный `E_max` | личный `E_max` | **`30.0` (фиксированный)** | Убрали скрытый перекос `U_repro` и `U_move` против крупного `E_max` |
| `decision.u_explore_max` | `0.08` | `0.08` | **`0.12`** | Гарантирует, что голодный агент на пустой клетке исследует мир, а не «отдыхает до смерти» |
| `e_room_arrival` (в `unified_cell_score`) | `E_max − E` | `E_max − E` | **`min(E_max, E_room + travel)`** | Учитывает энергию, сжигаемую по дороге к далёкому оазису |

---

## 2. Среда, биомы и рост еды

### 2.1. Параметры карты и сезонов (`MapConfig`, `SeasonConfig`)

| Параметр в коде | Символ | Значение (`v0.1b`) | Ед. | Простой смысл |
|---|---|---:|---|---|
| `map.width`, `map.height` | `W`, `H` | `64`, `64` | клетки | Размер ограниченной 2D-сетки (без зацикливания краёв) |
| `map.mode` | — | `"preset"` | — | Режим карты: `preset` (по умолчанию), `procedural`, `hybrid` (`preset_blend ∈ [0, 1]`) |
| `map.preset` | — | `"two_oases"` | — | Пресет (`uniform_control`, `two_oases`, `north_south_gradient`) для `preset` и `hybrid` |
| `map.map_seed` | — | `42` | — | Сид карты (отделён от `sim_seed` симуляции) |
| `map.procedural.world_archetype` | — | `"natural"` | — | `"natural"` (редкие естественные острова) или `"isolated_island"` (100% материк + остров) |
| `map.procedural.spawn_mode` | — | `"multi_focus"` | — | Режим стартового спавна: `multi_focus` (`3` очага, `spawn_on_islands=true`), `clustered`, `dispersed` |
| `r_multiplier` | `r_mult` | `1.0` | — | Глобальный множитель скорости роста еды по всей карте |
| `season.amplitude` | `A_season` | `0.75` | — | Глубина сезонной волны (летом `1 + A = 1.75×`, зимой `1 − A = 0.25×`) |
| `season.period` | `T_season` | `100` | тик | Длина полного года (~50 тиков лета, ~50 тиков зимы) |
| `season.s_min` | `S_min` | `0.1` | — | Аварийный нижний зажим сезонного множителя |
| `season.epsilon` | `ε` | `0.05` | ед. еды | «Семена в почве»: не даёт выеденной до `0` клетке умереть навсегда |

### 2.2. Таблица биомов (`worldgen/biomes.py`)

| ID | Биом | Проходим | Потолок `K` | Рост `r` | `MSY = rK/4`[^msy] | Зима `MSY·0.25` | `max_density` | `move_cost_mult` |
|---:|---|:---:|---:|---:|---:|---:|---:|---:|
| `5` | `river_oasis` | Да | `12.0` | `0.30` | `0.900` | `0.225` | `12` | `1.0` |
| `4` | `forest_fertile` | Да | `7.0` | `0.20` | `0.350` | `0.088` | `8` | `1.1` |
| `3` | `plains` | Да | `4.0` | `0.15` | `0.150` | `0.038` | `6` | `1.0` |
| `2` | `highlands` | Да | `3.0` | `0.12` | `0.090` | `0.023` | `3` | `1.5` |
| `1` | `arid` | Да | `1.5` | `0.08` | `0.030` | `0.008` | `3` | `1.2` |
| `0` | `barrier` | Нет | `0.0` | `0.00` | `0.000` | `0.000` | `0` | `∞` |
| `6` | `water` *(новое в `v0.1b`)* | Нет | `0.0` | `0.00` | `0.000` | `0.000` | `0` | `∞` |

### 2.3. Формулы обновления среды (`core/environment.py`)
На каждом тике $t$:
1. **Сезонный множитель:**
   $$S(t) = \max\left(S_{\min},\; 1 + A_{\text{season}} \cdot \sin\left(\frac{2\pi t}{T_{\text{season}}}\right)\right)$$
   *Пояснение:* плавная синусоида — полгода трава растёт быстрее обычного, полгода медленнее (до `S_trough = max(S_min, 1 − A_season) = 0.25`).
2. **Эффективные потолок и скорость роста с учётом событий (`drought`) и климата (`climate_shift`, `v0.1b`):**
   $$K_{\text{eff}} = \max(0,\; K_{\text{base}} \cdot m_{K,\text{event}} \cdot m_{K,\text{climate}}), \qquad r_{\text{eff}} = \max(0,\; r_{\text{base}} \cdot r_{\text{mult}} \cdot S(t) \cdot m_{r,\text{event}} \cdot m_{r,\text{climate}})$$
   В режиме по умолчанию **`D-lite` (`climate.mode = "tpc_moisture"`)** при активном сдвиге $(\Delta T, \Delta M)$:
   - $\Phi(T) = \exp\!\big(-\frac{(T - T_{\text{opt}})^2}{2\sigma^2}\big)$, где $T_{\text{opt}} = 18^\circ\text{C}$, $\sigma_{\text{cold}} = 14^\circ\text{C}$ ($T \le T_{\text{opt}}$), $\sigma_{\text{warm}} = 9^\circ\text{C}$ ($T > T_{\text{opt}}$); $m_{\text{TPC}} = \Phi(T_{\text{base}} + \Delta T) / \max(0.05, \Phi(T_{\text{base}}))$;
   - водный лимит бонуса (закон Либиха при $m_{\text{TPC}} > 1$): $m_{\text{lim}} = 1 + (m_{\text{TPC}} - 1) \cdot M_{\text{eff}}^{\beta_w}$ ($\beta_w = 1.0$, $M_{\text{eff}} = \text{clip}_{[0,1]}(M + \Delta M)$);
   - VPD-аридизация от жары и прямой вклад $\Delta M$: $m_{\text{vpd}} = \exp(-\kappa_{\text{vpd}} \max(0, \Delta T)(1 - M_{\text{eff}}))$ ($\kappa_{\text{vpd}} = 0.05$), $m_{\text{moist}} = \exp(\kappa_m \Delta M)$ ($\kappa_m = 1.0$);
   - $m_{\text{climate}} = \text{clip}_{[0.05, 1.50]}(m_{\text{lim}} \cdot m_{\text{vpd}} \cdot m_{\text{moist}})$, $m_{r,\text{climate}} = m_{\text{climate}}^{\alpha_r}$ ($\alpha_r = 1.0$), $m_{K,\text{climate}} = m_{\text{climate}}^{\alpha_K}$ ($\alpha_K = 0.6$).
   - При $\Delta T = 0, \Delta M = 0$ строго $m_{r,\text{climate}} = m_{K,\text{climate}} = 1.0$. Доступны также режимы абляции `tpc` и `uniform_asymmetric`.
3. **Списание излишка при сжатии потолка (`cap_clip_loss`):**
   если $F_t > K_{\text{eff}}$, то лишняя пища $F_t - K_{\text{eff}}$ уходит в статью `cap_clip_loss`, а $F_t \leftarrow K_{\text{eff}}$.
4. **Логистическая регенерация:**
   $$F_{t+1} = \min\left(K_{\text{eff}},\; F_t + r_{\text{eff}} \cdot (F_t + \varepsilon) \cdot \left(1 - \frac{F_t}{K_{\text{eff}}}\right)\right)$$
   *Пояснение:* пока клетка пустая (`F ≈ 0`), она прорастает медленно за счёт `ε`; быстрее всего растёт при половинной заполненности (`F = K/2`); у потолка (`F = K`) рост останавливается.

---

## 3. Агент: геном, метаболизм и мутации

### 3.1. Пять генов (`genome[slot, 0..4]`, каждый $g_k \in [0, 1]$)

| Индекс | Ген | Формула фенотипа (`v0.1a.2`) | Диапазон | Компромисс (чем платит агент) |
|---:|---|---|---|
| `0` | `vision` ($g_0$) | $R_{\text{cont}} = 1.0 + 4.0 \cdot g_0$ | `[1.0, 5.0]` клеток | Круг обзора $dx^2 + dy^2 \le R_{\text{cont}}^2$ ↔ расход $+c_v \cdot R_{\text{cont}}^{1.5}$ |
| `1` | `storage` ($g_1$) | $E_{\max} = 10.0 + 40.0 \cdot g_1$ | `[10.0, 50.0]` ед. | Размер бака на зиму/дорогу ↔ расход $+c_s \cdot E_{\max}$ |
| `2` | `mobility` ($g_2$) | $\text{move\_base} = 1.6 - 1.1 \cdot g_2$ <br/> $\text{harvest\_rate} = 3.2 - 1.8 \cdot g_2$ | шаг `[0.5, 1.6]` <br/> сбор `[1.4, 3.2]` | Чем дешевле шаг (**кочевник**), тем медленнее сбор пищи с клетки (**оседлый**) |
| `3` | `neutral_0` ($g_3$) | нет эффекта | `[0, 1]` | Ген-пустышка для проверки отсутствия скрытого перекоса |
| `4` | `neutral_1` ($g_4$) | нет эффекта | `[0, 1]` | Ген-пустышка для проверки отсутствия скрытого перекоса |

### 3.2. Метаболизм и параметры генетики (`GeneticsConfig`)

$$m(g) = m_0 + c_v \cdot R_{\text{cont}}^{1.5} + c_s \cdot E_{\max}$$

- Если на прошлом тике агент отдыхал (`last_action == REST`), расход умножается на `rest_discount = 0.6`.
- **Цена шага в клетку `dest`:** $\text{move\_cost}(\text{dest}) = \text{move\_base} \cdot \text{move\_cost\_mult}(\text{dest})$.
- **Значения в `v0.1a.2`:** для среднего агента `g = (0.5, 0.5, 0.5)` (`R = 3.0`, `E_max = 30.0`) расход **`m_avg = 0.347` ед./тик** (`m_min = 0.275`, `m_max = 0.437`).

| Параметр в коде | Значение (`v0.1a.2`) | Ед. | Простой смысл |
|---|---:|---|---|
| `genetics.m0` | `0.25` | ед./тик | Базовая цена жизни (до надбавок за гены) |
| `genetics.c_v` | `0.01` | ед./тик | Коэффициент цены зрения (`+c_v · R^1.5`) |
| `genetics.c_s` | `0.0015` | ед./тик/ед. | Коэффициент цены запаса (`+c_s · E_max`) |
| `genetics.conv_eff` | `1.0` | доля | КПД перевода съеденной пищи в энергию (`1 − conv_eff` → потери усвоения) |
| `genetics.rest_discount` | `0.6` | доля | Скидка на метаболизм следующего тика после `REST` |
| `genetics.p_mut` | `0.10` | вер./ген | Вероятность мутации каждого из 5 генов при рождении |
| `genetics.sigma_mut` | `0.05` | — | Стандартное отклонение гауссова шага мутации |
| `genetics.init_mean` / `init_std` | `0.50` / `0.15` | — | Стартовое распределение генов на тике 0 |

**Отражающие границы мутаций (`reflect_01`):** если $g + \delta < 0$ → $-x$, если $> 1$ → $2 - x$. Это не даёт генам искусственно «прилипать» к краям `0` и `1`.

---

## 4. Жизненный цикл: старение, голод, размножение (`LifecycleConfig`)

| Параметр в коде | Значение (`v0.1a.2`) | Ед. | Простой смысл |
|---|---:|---|---|
| `lifecycle.maturity_age` | `20` | тик | Минимальный возраст для размножения |
| `lifecycle.senescence_age` | `80` | тик | Возраст начала вероятностного старения |
| `lifecycle.hard_max_age` | `150` | тик | Абсолютный потолок жизни (смерть с вероятностью 1) |
| `lifecycle.gompertz_b` | `0.005` | 1/тик | Начальный риск смерти от старости в `senescence_age` |
| `lifecycle.gompertz_gamma` | `0.08` | 1/тик | Скорость экспоненциального роста риска смерти с возрастом |
| `lifecycle.e_repro_threshold` | `9.0` | ед. | Минимальная энергия родителя для размножения |
| `lifecycle.e_overhead` | `3.0` | ед. | Невозвратная трата энергии на сам акт рождения (уходит в сток) |
| `lifecycle.phi_child` | `0.40` | доля | Доля оставшейся энергии родителя, передаваемая потомку |
| `lifecycle.metabolism_enabled` | `true` | bool | Выключается (`false`) только в стресс-бенчмарке фиксированной популяции |

1. **Кривая старения (Гомперц):**
   $$p_{\text{death}}(a) = \begin{cases} 0, & a < 80 \\ \min\big(1,\; b \cdot e^{\gamma (a - 80)}\big), & 80 \le a < 150 \\ 1, & a \ge 150 \end{cases}$$
   *Пояснение:* плавный рост смертности после 80 тиков исключает искусственные «синхронные волны вымирания» поколений.
2. **Смерть от голода (до фазы действий):** если `energy <= metabolism_cost`, агент сжигает весь остаток энергии и умирает до хода.
3. **Энергия при рождении (замкнутая без утечек):**
   $$E_{\text{child}} = \min\big(\phi_{\text{child}} \cdot (E - E_{\text{overhead}}),\; E_{\max}(\text{child})\big), \qquad E_{\text{parent\_new}} = E - E_{\text{overhead}} - E_{\text{child}}$$
   Валидатор конфига гарантирует `e_overhead + 1.0 < e_repro_threshold ≤ e_max_min`, поэтому остаток родителя всегда строго больше нуля.

---

## 5. Принятие решений (Utility AI) и локальная память (`DecisionConfig`)

### 5.1. Параметры решений (`v0.1a.2`)

| Параметр в коде | Значение | Ед. | Простой смысл |
|---|---:|---|---|
| `decision.h_plan` | `20` | тик | Горизонт планирования (одинаковый для видимых клеток и памяти) |
| `decision.k_patch` | `0.15` | 1/тик | Ожидаемый прирост доступной еды в очаге за каждый лишний тик пребывания |
| `decision.e_ref` | `30.0` | ед. | Фиксированный масштаб нормировки всех полезностей |
| `decision.w_f`, `w_m`, `w_r` | `1.0`, `1.0`, `1.0` | — | Веса `FORAGE`, `MOVE`, `REPRODUCE` |
| `decision.w_rest` | `0.02` | — | Вес отдыха `REST` |
| `decision.w_crowd` | `0.05` | — | Штраф за заполненность клетки другими агентами |
| `decision.w_dist` | `1.0` | — | Вес шагов пути кроме первого |
| `decision.margin` | `0.01` | — | Гистерезис `MOVE` (против бессмысленного дрожания между клетками) |
| `decision.u_explore_max` | `0.12` | — | Максимальная полезность исследования при полном голоде |
| `decision.p_straight` | `0.70` | вер. | Вероятность идти прямо по `heading` при поиске (поворот ±45° по `0.15`) |
| `decision.lambda_mem` | `0.02` | 1/тик | Скорость забывания памяти (полураспад ~35 тиков) |
| `decision.f_mem_min` | `1.0` | ед. | Порог «богатой» клетки для запоминания и сброса памяти |

### 5.2. Формулы оценки целей и 4 действий (`core/decision.py`)

1. **Память (1 клетка):** $V_{\text{mem}}(t) = \text{mem\_food} \cdot e^{-\lambda_{\text{mem}}(t - \text{mem\_tick})}$. Перезаписывается, если видна клетка с $F \ge F_{\text{mem\_min}}$ и $F > V_{\text{mem}}(t)$; очищается, если $V_{\text{mem}} < F_{\text{mem\_min}}$ или агент пришёл в `(mem_x, mem_y)` и увидел там $F < F_{\text{mem\_min}}$.
2. **Единая оценка клетки `score(c)`** (для своей клетки $d = 0$, видимых в круге $R_{\text{cont}}$ и памяти `c_mem` вне круга):
   - Полная цена пути: $\text{travel} = 0$ при $d = 0$, иначе $\text{move\_cost}(\text{first\_step}) + w_{\text{dist}} \cdot (d - 1) \cdot \text{move\_cost}(c)$.
   - Свободное место в желудке по прибытии: $E_{\text{room\_arr}} = \min(E_{\max},\; E_{\max} - E + \text{travel})$.
   - Тики кормёжки в горизонте: $t_{\text{eat}} = \max(0,\; H_{\text{plan}} - d)$.
   - Оценка добычи: $F_{\text{est}} = F_{\text{val}} \cdot (1 + k_{\text{patch}} \cdot \max(0, t_{\text{eat}} - 1))$,
     $$\text{gain} = \text{conv\_eff} \cdot \min\left(F_{\text{est}},\; t_{\text{eat}} \cdot \text{harvest\_rate},\; \frac{E_{\text{room\_arr}}}{\text{conv\_eff}}\right)$$
   - Итоговая оценка:
     $$\text{score}(c) = \frac{\text{gain} - \text{travel}}{e_{\text{ref}}} - w_{\text{crowd}} \cdot \frac{\text{count\_others}(c)}{\text{max\_density}(c)}$$
3. **Полезности 4 действий (приоритет при равенстве: `FORAGE > REPRODUCE > MOVE > REST`):**
   - `U_forage = w_f · score(c0)` (если $F_{c_0} > 0$ и $E < E_{\max}$, иначе $-\infty$).
   - `U_move` (соседний шаг `dest` разрешён строго при проходимости, `agent_count < max_density` и **`E ≥ move_cost(dest)`**):
     - если лучшая цель бьёт текущую клетку (`best_score > score(c0) + margin`): `U_move = w_m · best_score`;
     - иначе, если текущая клетка пуста ($F_{c_0} < F_{\text{mem\_min}}$): персистентный поиск по `heading` с $U_{\text{move}} = w_m \cdot \big(u_{\text{explore\_max}}(1 - E/E_{\max}) - \text{move\_cost}/e_{\text{ref}}\big)$;
     - иначе $-\infty$.
   - `U_repro = w_r · (E − e_repro_threshold) / e_ref` (если `age ≥ maturity_age`, `E ≥ e_repro_threshold`, `n_alive < cap` и есть свободный слот плотности в своей или соседней клетке).
   - `U_rest = w_rest · (E / E_max)`.

---

## 6. Стартовые условия, пул слотов, PRNG и замкнутые балансы

### 6.1. Стартовая популяция (`PopulationConfig`)
- `initial_count = 200`, `init_energy_frac = 0.6` (`0.6 · E_max`), `init_max_age = 60` (`age ~ U{0..60}`), `heading ~ U{0..7}`, `lineage_id = 0..199`, `pool_capacity = 20 000`.
- Освободившиеся слоты возвращаются в бинарную мин-кучу `free_slots` и переиспользуются строго по возрастанию индекса.
- Живые агенты на шаге 4 всегда сортируются по `agent_id`, после чего при `activation_order = "random"` перемешиваются Fisher–Yates через `rng_order`.

### 6.2. 4 потока PRNG (`core/rng.py`)
`SeedSequence(sim_seed).spawn(4)` → `.generate_state(4, dtype=uint64)` → 4 независимых `xoshiro256**` внутри `@njit(fastmath=False, parallel=False)`:
`RNG_ENV (0)`, `RNG_EVENTS (1)`, `RNG_ORDER (2)`, `RNG_AGENTS (3)`.

### 6.3. События (`events.py`)
- **`drought`:** круг/прямоугольник/вся карта; на тиках `[start_tick, start_tick + duration)` умножает `r` на `m_r` и `K` на `m_K`; избыток еды над новым `K_eff` уходит в `cap_clip_loss`.
- **`blight`:** одноразово на тике `start_tick` уничтожает долю `destroy_fraction` текущей еды в области (уходит в `shock_loss`).
- **`climate_shift` *(новое в `v0.1b`)*:** пространственно-временной сдвиг температуры `delta_t` (°C) и/или влажности `delta_m` с плавным выходом (`ramp_ticks`), плато (`duration` или `permanent: true`) и плавным возвратом (`recovery_ticks`); работает через `@njit`-ядро `D-lite` (`tpc_moisture`), полностью сохраняя замкнутость `FoodLedger`/`EnergyLedger` (`cap_clip_loss`). Средний активный сдвиг пишется в `metrics.csv` как `mean_delta_t`.

### 6.4. Замкнутые тождества учёта (проверяются с `rtol=1e-10, atol=1e-8`)
1. **Карта (`FoodLedger`):**
   $$\sum F_t - \sum F_{t-1} = \text{regen}_t - \text{harvested}_t - \text{cap\_clip\_loss}_t - \text{shock\_loss}_t + \text{ext\_food\_inflow}_t - \text{ext\_food\_outflow}_t$$
2. **Энергия популяции (`EnergyLedger`):**
   $$\sum E_t - \sum E_{t-1} = \text{conv\_eff} \cdot \text{harvested}_t + \text{external\_inflow}_t - \text{metabolism\_burn}_t - \text{move\_burn}_t - \text{repro\_overhead}_t - \text{share\_loss}_t - \text{death\_loss}_t - \text{ext\_energy\_drain}_t$$
   На тике `0`: $\sum E_0 = \text{external\_inflow}_0$; при выключенных расширениях (`extensions: {}`) все `ext_*` строго равны `0.0`.

---

## 7. Каркас фазовых расширений `genesis.extensions` (`ADR-0003 v1.1`, `v0.3`)

Начиная с `v0.3` ([ADR-0003](adr/0003-extension-kernel-architecture.md)), Эпоха 1 поддерживает подключаемые `@njit`-расширения без оверхеда на `fast-path` (`ports_active = False` при пустой секции `extensions`):

- **Порты связи (`CouplingPorts`) и батч-жизненный цикл (`TickLifecycleBuffers`):** 5 фазовых хуков тика (`on_pre_environment` → `on_post_actions`), двухшаговое списание энергии фазы 3 (`STARV → EXT → LOAD → GOMPERTZ`), `OUTCOME_DIED_EXT = 10` в ENG-07, доменная изоляция PRNG (`ext_global_u64` + блоки `SplitMix64 purpose` `[ext_id×10⁶ .. (ext_id+1)×10⁶−1]`), снапшоты `schema_version = 2.0` (`ext__{name}__{key}` + `on_branch_attach`) и sidecar-реплей `ext_replay.bin.gz` (`GNE1`) для Web Viewer.
- **Универсальные события `V0` (`events.py`):** `region.kind = "component"` (`mainland`/`island`/`<int>`), базовое one-shot событие `migration` (с фильтром `only_healthy`) и маршрутизация `ext:<name>:<kind>`.
- **Встроенные научные расширения:**
  - **`virology` (`ext_id = 1`, `priority = 300`, [ext-virology-spec.md](specs/ext-virology-spec.md)):** диплоидный 64-битный MHC, 2D внутрихозяинная динамика `(V_t, imm_act)`, 4-слотовая память, внеклеточные вирионы `env_virion[H, W]`, антигенный дрейф и trade-off вирулентности (`V2`), латентность, ERV и опциональный безопасный HGT (`V3`), визуализация `GNE1` и серии `E12–E15`.
  - **`genetics_ext` (`ext_id = 4`, `priority = 200`, [ext-genetics-dfe-spec.md](specs/ext-genetics-dfe-spec.md)):** 128-битный 2-классовый DFE (`lethal_a/b` для *Genetic Purging* + `mild_a/b` для *Drift / Meltdown / Muller's Ratchet / Genetic Rescue*), защита от двойного счёта с базовым `inbreeding_effect_mode` и серии `E16–E17`.
- **Научный отчёт верификации `v0.3`:** [15_12_26-v03_virology_and_dfe_experiments.md](reports/15_12_26-v03_virology_and_dfe_experiments.md).

---

## Сноски

[^msy]: **`MSY = r·K / 4`** — максимальный постоянный урожай клетки за 1 тик, который она может давать бесконечно долго при половинной заполненности (`F = K/2`). Если `MSY < m_min` (как в `arid`: `0.030 < 0.275`), одна клетка не может прокормить даже самого экономного оседлого агента — это чисто транзитный биом.
