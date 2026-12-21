# Genesis Studio MVP — Спецификация и поэтапный план реализации постоянного Web UI

> **Статус:** `Draft / Ready for Implementation` (подготовлено `16.12.2026`; старт реализации — после закрытия текущих доработок `v0.3.x`).  
> **Базовая версия:** `genesis-epoch1-v0.3` (`schema_version = "2.0"`, `semantics_version = "2.0"`, `replay_format_version = "2.0"` + `GNE1`).  
> **Целевая команда CLI:** `genesis studio` (при полном сохранении существующей read-only команды `genesis view`).  
> **Связанные документы:** [ADR-0004](../adr/0004-studio-ui-architecture.md), [ADR-0001](../adr/0001-simulation-engine-and-technology-stack.md), [ADR-0003](../adr/0003-extension-kernel-architecture.md), [EPOCH_ROADMAP.md](../EPOCH_ROADMAP.md), [epoch1-v0.1c-spec.md](epoch1-v0.1c-spec.md).

---

## 0. Область изменений, границы MVP и жёсткие инварианты

### 0.1. Что входит в MVP (`studio-ui-mvp`)
1. **Постоянный локальный Web UI (`genesis studio`)** на базе опционального extra `genesis[ui]` (`fastapi`, `uvicorn`), открываемый в браузере на `127.0.0.1`.
2. **Каталог одиночных прогонов (`Workspace / Runs`):**
   - сканирование директории `runs/` с метаданными из `manifest.json`, `replay/replay_meta.json` и `snapshots/`;
   - динамическая загрузка любого прогона в слот `A` и/или второго прогона в слот `B` (A/B Compare + Diff) **без перезапуска сервера**;
   - безопасное отображение (пропуск без ошибок) директорий серий (`series_manifest.json`) с пометкой *«Серия (поддержка в Фазе 2)»*.
3. **Конструктор и запуск (`Launcher / Configurator`):**
   - два уровня настройки, соответствующие [src/genesis/config.py](../../src/genesis/config.py): **Basic (`13` полей)** и **Advanced (`168` полей + `extensions.virology` `75` полей + `extensions.genetics_ext` `12` полей)**, рендерящиеся по автоматически генерируемой JSON-схеме из Python `dataclasses`;
   - конструктор событий `events` (`drought`, `blight`, `climate_shift`, `migration`, `ext:<name>:<kind>`) с возможностью выбора географического региона (`circle`, `rect`, `component`) прямо на превью карты;
   - вкладка **RAW YAML** с двусторонней синхронизацией, серверной валидацией `SimConfig.from_dict()`, предпросмотром канонического `config_hash_sha256` и оценкой размера реплея (`estimate_replay_uncompressed_bytes`);
   - загрузка любого пресета из `configs/` или `config.yaml` существующего прогона как шаблона, а также сохранение пользовательского пресета в `configs/`;
   - **интерактивное превью карты (`Map Preview`)** до старта расчёта с использованием нативного бинарного формата `GNS2` и существующего `WorldCanvasRenderer` / `VectorMapGeometry`;
   - отдельная панель **`LabSettings`** (`configs/lab_settings.local.yaml`, `8` полей I/O и трекинга `ENG-07`) с явным разделением от `SimConfig`.
4. **Фоновый менеджер запусков (`JobManager`):**
   - запуск одиночных прогонов (`run`) и контрфактических веток (`branch`) в изолированном дочернем процессе;
   - потоковый прогресс по SSE (`QUEUED` → `JIT_WARMUP` → `RUNNING` с `tick/horizon`, `n_alive`, `total_food`, `ETA` → `FINALIZING` → `COMPLETED` / `CANCELLED` / `FAILED`);
   - кооперативная и принудительная отмена расчёта с честной маркировкой `run_status` в `manifest.json`;
   - автооткрытие завершённого прогона (или A/B-сравнения для ветки) по кнопке или опциональному автопереходу.
5. **Контрфактическое ветвление прямо из плеера (`Branch from Timeline`):**
   - кнопка «Создать ветку B от текущего тика `T`» в интегрированном плеере;
   - прямой запуск от существующего снапшота `snapshots/tick_TTTTTT` ИЛИ (если снапшота на тике `T` нет) автоматический двухфазный догон родительского `config.yaml` до тика `T` с верификацией детерминизма и последующим запуском ветки `B`.

### 0.2. Что осознанно НЕ входит в MVP (отложено в следующие фазы)
- **Live-stepping во время расчёта** (стриминг покадровой карты по WebSocket, пауза и инъекция шоков на лету) — Фаза 3 поверх существующего контракта `SimulationDataSource` ([datasource.js](../../src/genesis/viewer/static/js/datasource.js#L73-L91)).
- **Запуск и визуализация многосидовых серий (`E1–E17`)** и встроенная **DuckDB SQL-консоль** — Фаза 2.
- **Desktop-оболочка `pywebview` (`genesis studio --desktop`)** — после стабилизации Web MVP.
- **Фронтенд-сборщик (`Vite` / `React` / `Svelte`)** — MVP строится на чистых ES2022-модулях без `npm` (триггер пересмотра зафиксирован в [ADR-0004 §4](../adr/0004-studio-ui-architecture.md#измеримые-триггеры-пересмотра-решений)).
- **Многопользовательский / сетевой доступ** — Studio работает строго локально на `127.0.0.1`.

### 0.3. Жёсткие инварианты (нарушать запрещено)
1. **Нулевое влияние на научное ядро:**
   - Ни один файл в `src/genesis/core/` не изменяется (кроме отсутствия изменений вообще: прогресс-коллбэк и проверка отмены встраиваются на уровне Python-цикла в [src/genesis/experiments/runner.py](../../src/genesis/experiments/runner.py#L251-L266), *вне* `@njit`-ядер и *вне* PRNG).
   - `SCHEMA_VERSION = "2.0"`, `SEMANTICS_VERSION = "2.0"`, `REPLAY_FORMAT_VERSION = "2.0"` не изменяются.
   - Обязательный автотест: `compute_state_hash(execute_single_run без callback)` **побитово равен** `compute_state_hash(execute_single_run с progress_callback и cancel_check)`, а `config_hash_sha256` идентичен CLI-запуску.
2. **Минимальные зависимости ядра (`ADR-0001`):**
   - Базовый `[project.dependencies]` в [pyproject.toml](../../pyproject.toml) остаётся неизменным (`numpy`, `numba`, `scipy`, `pyyaml`).
   - Зависимости Studio выносятся в `[project.optional-dependencies] ui = ["fastapi>=0.115", "uvicorn>=0.32"]`.
   - При вызове `genesis studio` без установленного `genesis[ui]` CLI выводит понятную инструкцию `pip install -e ".[ui]"` и завершается с ненулевым кодом без трассировки `ImportError`.
3. **100% обратная совместимость `genesis view`:**
   - Read-only stdlib-сервер [src/genesis/viewer/server.py](../../src/genesis/viewer/server.py) и все тесты [tests/test_viewer_server.py](../../tests/test_viewer_server.py) продолжают проходить без изменений контракта.
   - `pickle` запрещён (в т.ч. для IPC воркера — используется строго JSON / бинарные форматы Genesis).

---

## 1. Продуктовая и информационная архитектура UX

### 1.1. Основные объекты, их владельцы и жизненные циклы

| Объект | Источник истины | Жизненный цикл | Где просматривается / редактируется |
|---|---|---|---|
| **Config Preset** | `configs/**/*.yaml` | Постоянный (чтение всех, запись пользовательских в `configs/custom/` или `configs/`) | Загрузка/сохранение в `Launcher` |
| **Config Draft** | Память вкладки + резерв в `localStorage` | Живёт между переключениями вкладок и перезагрузкой браузера до явного сброса | `Launcher` (`Basic` / `Advanced` / `YAML`) |
| **Map Preview** | Эфемерный `GNS2` из `generate_map(cfg)` | Генерируется по запросу (`POST /api/studio/map-preview`), не пишет на диск | Правая/центральная панель `Launcher` |
| **LabSettings** | `configs/lab_settings.local.yaml` (поверх `lab_settings.yaml`) | Постоянный; **никогда** не влияет на `config_hash_sha256` | Модальная панель `Инструменты (LabSettings)` |
| **Job** | В памяти `JobManager` + лог в `runs/<id>/.studio_job.json` | `QUEUED → JIT_WARMUP → RUNNING → FINALIZING → COMPLETED \| CANCELLED \| FAILED` | Сквозная верхняя/нижняя полоса `Jobs` + drawer очереди |
| **Run** | `runs/<run_id>/` (`manifest.json`, `config.yaml`, `metrics.*`, `replay/`, `snapshots/`) | Постоянный; статус из `manifest.json` (`run_status`) | `Runs Browser` → загрузка в `Viewer` (Slot A / B) |
| **Snapshot** | `runs/<run_id>/snapshots/tick_TTTTTT.{npz,json}` | Постоянный (неизменяемый срез состояния для `branch`) | Карточка прогона в `Runs` и маркеры на таймлайне `Viewer` |

### 1.2. Навигация и раскладка интерфейса

Верхняя постоянная навигационная полоса (`Studio Topbar`, высота `44 px`) содержит:
1. **Переключатель 3 рабочих пространств:**
   - **`Запуски` (`Runs`)** — каталог `runs/`, быстрый выбор слотов `A` и `B` для просмотра/сравнения.
   - **`Конструктор` (`Launcher`)** — настройка параметров + живое `Map Preview` + запуск `run` / `branch`.
   - **`Плеер` (`Viewer`)** — интегрированный визуализатор (single или A/B + Diff), сохраняющий текущую раскладку и шорткаты (`Space`, `←/→`, `V`, `D`, `R`).
2. **Индикатор активных слотов** (`A: <run_id>` / `B: <run_id>` с кнопкой быстрой смены/очистки слота `B`).
3. **Компактный индикатор очереди задач (`Jobs Pill`):** показывает текущий статус (`Idle`, `JIT…`, `tick 340/1000 · 42% · ETA 8s`) с раскрытием панели `Jobs Drawer` по клику.
4. **Кнопка `Инструменты` (`LabSettings`)** — открывает панель настроек I/O (`table_format`, `record_replay`, `replay_stride`, `ENG-07` трекинг, статус `Polars/DuckDB`).

**Сохранение контекста (Deep Links и перезагрузка):**
- Текущий вид и выбранные слоты отражаются в URL hash:
  - `#/runs`
  - `#/launcher` (или `#/launcher?from_run=<id>&branch_tick=<T>`)
  - `#/viewer?a=<run_a>` или `#/viewer?a=<run_a>&b=<run_b>&tick=<T>`
- Переключение между `Запуски`, `Конструктор` и `Плеер` **не сбрасывает** черновик конфига (`Config Draft`) и **не перезагружает** уже открытый в `Viewer` реплей (вкладка `Viewer` скрывается через CSS/state без уничтожения `ReplayDataSource`, пока пользователь явно не сменит слот `A`/`B`).

### 1.3. Ключевые пользовательские потоки (с обработкой сбоев)

#### Поток 1: Настройка и запуск одиночного прогона (`Basic` / `Advanced`)
- **Триггер:** пользователь открывает `Конструктор`, выбирает пресет (или начинает с дефолтного `Basic`), правит поля.
- **Предусловия и защита от ошибок:**
  - При изменении параметров карты/климата пользователь нажимает **«Обновить превью карты»** (или включён авто-debounce `500 ms` для `Basic`-полей карты) — на холсте рисуется актуальная карта `GNS2`, а под ней показываются метаданные (`размер`, `доля проходимых клеток`, `число компонент связности`, `остров найден: да/нет`, доли биомов).
  - При каждом изменении параметров запускается лёгкая валидация `POST /api/studio/validate` (debounce `350 ms`):
    - при ошибке подсвечивается конкретное поле/путь и точное сообщение из `SimConfig.validate()`; кнопка **«Запустить»** блокируется;
    - при валидном конфиге отображаются короткий `config_hash_sha256` (`8` символов + копирование) и предварительная оценка размера реплея (`~X МБ RAM / ~Y МБ диск`); если оценка превышает `512 МБ` (порог `LARGE_REPLAY_WARN_BYTES`), выводится предупреждение с кнопкой автоподбора `replay_stride`; если `>= 4 ГБ` (`LARGE_REPLAY_HARD_BYTES`), требуется явный чекбокс подтверждения `allow_large_replay` или увеличение `replay_stride`.
  - В блоке запуска указываются: `Имя прогона (run_id)` (автогенерация вида `20261216_1710_basic_s0` с проверкой уникальности — перезапись существующей директории **запрещена**), `Записать реплей` (по умолчанию `true` в Studio Launcher, с переопределением `LabSettings`), `Снапшоты на тиках` (например `300, 500`, по умолчанию опционально предлагается 1–2 контрольные точки для удобного ветвления).
- **Подтверждение и обратная связь:** нажатие **«Запустить»** отправляет `POST /api/studio/jobs/run` → немедленно появляется карточка задачи в `Jobs` (`QUEUED` → `JIT_WARMUP` → `RUNNING`) → при завершении показывается уведомление с кнопкой **«Открыть в плеере»** (или автооткрытие, если включена галочка).
- **Восстановление при сбое:** при `FAILED` или `CANCELLED` черновик конфига в `Конструкторе` остаётся нетронутым; в карточке джоба отображаются код/причина ошибки и последние строки stderr/диагностики.

#### Поток 2: Контрфактическое ветвление (`Branch from Timeline`)
- **Триггер:** во время просмотра прогона `A` в `Плеере` на тике `T` пользователь нажимает кнопку **«Ветвить от тика T»** (рядом с таймлайном).
- **Предусловия и два честных сценария:**
  1. **На тике `T` есть сохранённый снапшот** (на таймлайне такие тики отмечены отдельными маркерами-ромбами): открывается `Конструктор` в режиме **«Ветка от `<run_a>` @ tick `T`»** с предзагруженным `config.yaml` родителя; неизменяемые после снапшота поля генерации карты (`map.width`, `map.height`, `map.map_seed`, `map.mode`, `map.procedural`) визуально заблокированы с пояснением *«Карта наследуется из снапшота»*; открыты для редактирования `horizon`, `events`, `climate`, `season`, параметры биологии и `extensions` (согласно `reconcile_extensions` в [runner.py](../../src/genesis/experiments/runner.py#L201-L204)).
  2. **На тике `T` снапшота нет:** UI честно предупреждает: *«Снапшот на тике T не сохранён. Studio детерминированно воспроизведёт родительский прогон до тика T (шаг 1/2), затем запустит ветку B (шаг 2/2).»* (Если есть более ранний снапшот `T_prev < T`, догон стартует от `T_prev`, сокращая время расчёта!) При этом по умолчанию промежуточный снапшот сохраняется внутри директории ветки (`<branch_run>/_parent_snapshot/tick_TTTTTT`) и **не мутирует** завершённую директорию родителя (с опциональной галочкой *«Сохранить снапшот также в родительский прогон»*).
- **Итог и следующий фокус:** после завершения джоба `branch` пользователь одним кликом (или автоматически) переходит в `Плеер` в режиме **A/B Compare (`A = родитель`, `B = новая ветка`)**, с позиционированием таймлайна на тик `T` (точку расхождения).

#### Поток 3: Конструктор событий `events` и выбор региона на карте
- В `Advanced`-режиме (и в режиме `Branch`) список `events` редактируется как набор карточек (`+ Добавить событие`: `drought`, `blight`, `climate_shift`, `migration`, а также `ext:virology:seed_outbreak` при включённом `virology`).
- Для поля `region`:
  - `all` — вся карта;
  - `component` — выпадающий список `mainland` / `island` / номер компоненты;
  - `circle` — кнопка **«Указать на карте»** включает режим выбора центра `(cx, cy)` и радиуса кликом/протягиванием прямо на холсте `Map Preview` (с отображением контура зоны);
  - `rect` — выбор прямоугольника `(x0, x1, y0, y1)` на `Map Preview`.

#### Поток 4: Состояния данных и доступность (по принципам Data Interfaces)
- Каждый статус прогона и джоба кодируется **текстовой меткой + иконкой + цветом** (не только цветом):
  - `COMPLETED` (`✓ Готов`), `RUNNING` (`● Расчёт`), `JIT_WARMUP` (`⚙ Компиляция JIT`), `QUEUED` (`◷ В очереди`), `CANCELLED` (`⊘ Отменён`), `FAILED` (`✕ Ошибка`), `INTERRUPTED` (`! Прерван`).
- Прогон без `replay/replay_meta.json` явно помечен `Нет реплея` (кнопка «Открыть в плеере» недоступна, но доступны «Использовать конфиг как шаблон» и просмотр `manifest.json`).
- Прогон с устаревшим `replay_format_version != REPLAY_FORMAT_VERSION` явно помечен `Несовместимая версия реплея (vX.Y)` без падения всего списка.

---

## 2. Архитектура бэкенда (`src/genesis/studio/`) и контракты API

### 2.1. Структура пакетов и минимальные изменения в существующих модулях

```text
src/genesis/
├── studio/                     # НОВЫЙ пакет (требует опциональный genesis[ui])
│   ├── __init__.py             # Публичный экспорт serve_studio, create_studio_app
│   ├── app.py                  # FastAPI приложение, роуты, middleware безопасности, раздача статики
│   ├── auth.py                 # Per-session токен, cookie/header проверка, Host/Origin, path sandbox
│   ├── runs_index.py           # Сканирование runs/ и configs/, метаданные, защита от битых/старых папок
│   ├── schema.py               # Интроспекция dataclasses -> JSON Schema + UI-метаданные
│   ├── preview.py              # Генерация MapData -> бинарный GNS2 + сводка карты + оценка реплея
│   ├── jobs.py                 # JobManager, очередь процессов, SSE-бродкастер, отмена, cleanup
│   └── worker.py               # Точка входа дочернего процесса (`python -m genesis.studio.worker`)
├── viewer/
│   ├── server.py               # БЕЗ ИЗМЕНЕНИЙ контракта (read-only stdlib `genesis view`)
│   └── static/
│       ├── index.html          # БЕЗ ИЗМЕНЕНИЙ контракта для `genesis view`
│       ├── studio.html         # НОВАЯ оболочка Studio
│       ├── css/
│       │   ├── style.css       # Существующие стили плеера (общие токены)
│       │   └── studio.css      # НОВЫЕ стили оболочки Studio
│       └── js/
│           ├── ...             # Существующие модули плеера (+ лёгкий рефакторинг replay_store/main)
│           └── studio/         # НОВЫЕ ES2022-модули Studio (api, runs, config_form, events, preview, jobs)
├── experiments/runner.py       # Минимальная правка: опциональные progress_callback / cancel_check / run_status
├── storage.py                  # Минимальная правка: опциональное поле run_status в manifest.json
├── replay.py                   # Минимальная правка: переиспользуемый encode_static_bytes_from_arrays(...)
└── cli.py                      # Новая подкоманда `genesis studio`
```

### 2.2. Минимальные изменения в `runner.py`, `storage.py`, `replay.py` и `cli.py`

1. **`src/genesis/experiments/runner.py` (`execute_single_run`):**
   Добавить 3 строго опциональных keyword-аргумента со значениями по умолчанию `None` / `25` (100% обратная совместимость):
   - `progress_callback: Callable[[dict[str, Any]], None] | None = None`
   - `progress_every: int = 25` (вызывается на тике `0`, каждые `progress_every` тиков и на финальном тике; передаёт `{"tick": state.tick, "start_tick": start_tick, "horizon": config.horizon, "n_alive": stats.n_alive, "total_food": float(state.total_food()), "elapsed_sec": ...}`)
   - `cancel_check: Callable[[], bool] | None = None` (проверяется в начале итерации цикла тиков; если вернул `True` — корректный выход из цикла, закрытие `ReplayRecorder`, запись `manifest["run_status"] = "cancelled"`, возврат `RunCancelledError` или кортежа с пометкой отмены).
   - **Инвариант:** `progress_callback` и `cancel_check` вызываются строго *между* вызовами `step(...)`, не читают и не изменяют `rng_states`, не мутируют `WorldState`.
   - При старте `execute_single_run` пишет начальный `manifest.json` с `"run_status": "running"`, а по завершении перезаписывает с `"run_status": "completed"` (при отмене — `"cancelled"`, при исключении — `"failed"` + `"error"`). Старые `manifest.json` без ключа `run_status` интерпретируются как `"completed"`.

2. **`src/genesis/replay.py`:**
   Выделить чистую вспомогательную функцию `encode_static_bytes_from_map(map_data: MapData) -> bytes` (или сделать `encode_static_bytes` принимающей любой объект с нужными полями — `WorldState` и `MapData` уже имеют одинаковые имена массивов!). Это позволит `/api/studio/map-preview` отдавать `GNS2` напрямую без создания `WorldState` и инициализации агентов.

3. **`src/genesis/cli.py` (`genesis studio`):**
   ```text
   genesis studio [--host 127.0.0.1] [--port 8765] [--runs-dir runs] [--configs-dir configs] [--no-browser]
   ```
   - Если `host` не loopback (`127.0.0.1` / `localhost` / `::1`) — немедленный отказ с ошибкой безопасности.
   - Порт по умолчанию `0` (автовыбор свободного) либо заданный `--port`.
   - При старте печатает URL с одноразовым/сессионным токеном и (если не задан `--no-browser`) открывает браузер через `webbrowser.open(...)`.

### 2.3. Модель безопасности локального RW-сервера (`auth.py`)

Поскольку Studio создаёт файлы, редактирует `lab_settings.local.yaml` и запускает Python-процессы, применяются 5 уровней защиты:
1. **Loopback-only bind:** сервер принимает только `127.0.0.1` (и `::1` при явном указании).
2. **Валидация заголовков `Host` и `Origin`:**
   - Middleware отклоняет (`403`) любой запрос с `Host` вне `{127.0.0.1:<port>, localhost:<port>}` (защита от DNS rebinding).
   - Для всех мутирующих методов (`POST`, `PUT`, `DELETE`, `PATCH`) и `GET /api/studio/jobs/*/events` заголовок `Origin` (если присутствует) обязан точно совпадать с `http://127.0.0.1:<port>` или `http://localhost:<port>`.
3. **Сессионный токен + защита от утечки в URL:**
   - При запуске сервера генерируются два независимых криптостойких токена (`secrets.token_urlsafe(32)`): `session_cookie_token` и `csrf_token`.
   - Автооткрытие браузера ведёт на `GET /?token=<bootstrap_token>`. Сервер проверяет токен (через `hmac.compare_digest`), выставляет `Set-Cookie: genesis_studio_session=<session_cookie_token>; HttpOnly; SameSite=Strict; Path=/` и отвечает `302 Found` на `/` (удаляя токен из адресной строки и истории браузера).
   - После загрузки `studio.html` клиент запрашивает `GET /api/studio/session` (защищено `HttpOnly` cookie) и получает в памяти `csrf_token`, который прикладывается заголовком `X-Genesis-Token` ко всем `POST`/`PUT`/`DELETE` запросам.
4. **Файловая песочница (`Path Sandbox`):**
   - `runs_root = Path(runs_dir).resolve()`, `configs_root = Path(configs_dir).resolve()`.
   - Все идентификаторы `run_id` и имена пресетов проходят строгий regex `^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$` (запрещены `/`, `\`, `..`, ведущая точка, `\x00`).
   - Любой вычисленный путь проверяется через `resolved = target.resolve(); resolved.is_relative_to(root)` (блокирует symlink escape).
   - Запись конфигов разрешена только для `*.yaml` внутри `configs_root` и `configs/lab_settings.local.yaml`; запись результатов прогона — только в новую несуществующую поддиректорию `runs_root/<run_id>/`.
5. **Запрет произвольного выполнения команд:** `worker.py` принимает исключительно валидированный JSON-манифест задачи (выбор строго между `kind: "run"` и `kind: "branch"`), никаких `shell=True` и произвольных флагов.

### 2.4. Контракт REST + SSE API (`/api/studio/...`)

Все JSON-ответы сериализуются строго по RFC (`allow_nan=False`) с заголовком `Cache-Control: no-store`.

| Метод и путь | Назначение | Ключевые поля запроса / ответа |
|---|---|---|
| `GET /` | Раздача `studio.html` (или bootstrap по `?token=...` → `302 /`) | HTML + `HttpOnly` cookie |
| `GET /api/studio/session` | Выдача `csrf_token` и версии Studio для авторизованной вкладки | `{csrf_token, version, runs_dir, configs_dir, replay_format_version}` |
| `GET /api/studio/capabilities` | Возможности рантайма (обёртка над `runtime_capabilities()`) | `{has_polars, has_duckdb, parquet_available, sql_enabled, settings_source, tools}` |
| `GET /api/studio/settings` | Текущие эффективные `LabSettings` + источник файла | `{source_path, local_path, tools: {...}}` |
| `PUT /api/studio/settings` | Валидация и сохранение `LabSettings` в `configs/lab_settings.local.yaml` | Тело: `{tools: {...}}` → валидация `LabSettings.from_dict()` → атомарная запись (`tmp + os.replace`) |
| `GET /api/studio/schema` | Автогенерируемая схема `BasicConfig`, `SimConfig`, `extensions` (`virology`, `genetics_ext`), `EventSpec`, `LabSettings` | `{version, basic: [...], advanced: [...], extensions: {...}, events: {...}, lab_settings: [...]}` |
| `GET /api/studio/configs` | Список YAML-конфигов в `configs/` (рекурсивно, без `lab_settings*.yaml`) | `[{id, rel_path, tier, summary}]` |
| `GET /api/studio/configs/{id}` | Чтение YAML-конфига как raw text + распарсенный dict | `{rel_path, yaml_text, parsed, tier}` |
| `POST /api/studio/configs` | Сохранение пользовательского пресета в `configs/custom/<name>.yaml` | `{name, yaml_text, overwrite?: false}` → валидация перед записью |
| `POST /api/studio/validate` | Валидация конфига (`dict` или `yaml_text`), расчёт хэша и оценки реплея | Вход: `{yaml_text? \| config_dict?, replay_stride?, record_replay?}` → Выход: `{valid, errors: [{path, message}], normalized_config?, config_hash_sha256?, yaml_canonical?, replay_estimate: {uncompressed_bytes, est_disk_bytes, warn, hard_block, recommended_stride}}` |
| `POST /api/studio/map-preview` | Генерация превью карты без запуска симуляции | Вход: `{config_dict \| yaml_text}` → Выход `multipart` или JSON-метаданные + base64/бинарный эндпоинт: оптимально — `POST` возвращает `{preview_id, meta, summary}` (короткоживущий in-memory LRU-кэш на `8` последних превью), а `GET /api/studio/map-preview/{preview_id}/static.bin` отдаёт чистый `GNS2` (с `Content-Encoding: gzip` при поддержке клиента) |
| `GET /api/studio/runs` | Индекс директорий в `runs/` (сортировка по `mtime` desc) | `{runs: [{run_id, kind: "single"\|"series", run_status, experiment_id, branch_name, parent_snapshot_id, model_id, schema_version, semantics_version, config_hash_sha256, has_replay, replay_compatible, replay_format_version, ticks, n_alive_final, snapshots: [tick, ...], active_extensions: [...], updated_at}]}` |
| `GET /api/studio/runs/{run_id}` | Подробная карточка прогона (`manifest.json`, `config.yaml`, список снапшотов, метаданные реплея) | `{manifest, config_yaml, snapshots, replay_meta?}` |
| `GET /api/studio/runs/{run_id}/replay/{resource}` | Отдача `meta.json`, `metrics.json`, `chronicle.jsonl`, `decisions.jsonl`, `{static,roster,frames,decisions,ext_replay}.bin` | Переиспользует логику `server.py` (RFC `Accept-Encoding: gzip`, `Cache-Control: no-store`, `load_columnar_metrics_json_bytes`) |
| `GET /api/studio/jobs` | Список всех джобов текущей сессии (активные + история) | `{jobs: [JobSnapshot, ...]}` |
| `POST /api/studio/jobs/run` | Постановка одиночного прогона в очередь | `{run_id, config_dict \| yaml_text, run_options: {record_replay, replay_stride, decisions_format, track_auto, track_agents, track_descendants, max_tracked, track_all, allow_large_replay, snapshot_ticks: [...], output_format?}}` → `202 Accepted` `{job}` |
| `POST /api/studio/jobs/branch` | Постановка контрфактической ветки от прогона `parent_run_id` на тике `branch_tick` | `{run_id, parent_run_id, branch_tick, branch_name, save_snapshot_to_parent?: false, config_dict \| yaml_text, run_options: {...}}` → `202 Accepted` `{job}` |
| `POST /api/studio/jobs/{job_id}/cancel` | Запрос отмены джоба (из `QUEUED`, `JIT_WARMUP` или `RUNNING`) | `202 Accepted` `{job}` |
| `GET /api/studio/jobs/events` | Единый SSE-поток событий очереди и прогресса всех джобов (`text/event-stream`) | События `job_queued`, `job_phase`, `job_progress`, `job_log`, `job_finished`, `heartbeat` |

### 2.5. Schema-driven интроспекция (`schema.py`)

Чтобы не верстать вручную `255+` полей и автоматически поддерживать будущие параметры и эпохи:
- `schema.py` рекурсивно обходит `dataclasses.fields()` для `BasicConfig`, `SimConfig`, `VirologyConfig`, `GeneticsExtConfig` и `LabSettings`.
- Для каждого листового поля извлекается дескриптор:
  ```json
  {
    "path": "map.procedural.e_sea",
    "section": "map.procedural",
    "label": "e_sea",
    "type": "float",
    "default": 0.12,
    "enum": null,
    "min": 0.0,
    "max": 1.0,
    "step": 0.01,
    "widget": "number",
    "description": "Порог уровня моря (water < e_sea)",
    "immutable_on_branch": true
  }
  ```
- Ограничения `enum` подтягиваются напрямую из констант `VALID_*` в [config.py](../../src/genesis/config.py#L14-L48) и [settings.py](../../src/genesis/settings.py#L15).
- Лёгкий словарь аннотаций (`UI_HINTS`) дополняет русские подписи, группировку аккордеонов, подсказки диапазонов и флаг `immutable_on_branch` (поля `map.*`, которые при ветвлении наследуются из снапшота). Неизвестные поля (добавленные в будущем в dataclass без записи в `UI_HINTS`) автоматически рендерятся по их Python-типу (`bool → checkbox`, `int/float → number`, `str → text/select`, `list/dict → compact JSON/YAML`).
- Межполевые инварианты (например, `extensions.genetics_ext` требует `genetics.inbreeding_effect_mode == "off"`, если не включён `allow_core_load_stacking`) проверяются сервером в `POST /api/studio/validate` и подсвечиваются в UI с подсказкой-быстрым исправлением.

### 2.6. `JobManager` и протокол дочернего процесса (`jobs.py`, `worker.py`)

#### Почему `subprocess.Popen` предпочтительнее `fork` / `ProcessPoolExecutor` для одиночных Studio-задач
- `uvicorn` работает поверх `asyncio` и многопоточного пула; `fork()` внутри многопоточного процесса небезопасен и может приводить к дедлокам в Numba/LLVM.
- Явный `subprocess.Popen([sys.executable, "-m", "genesis.studio.worker", str(job_spec_path)])` с `start_new_session=True`:
  - полностью изолирует память и Numba-кэш (`@njit(cache=True)` загружается с диска за `~1–2 с` после первого прогрева);
  - даёт гарантированную отмену (сначала кооперативный флаг через файл/сигнал `SIGTERM` для корректного закрытия `ReplayRecorder` и записи `run_status="cancelled"`, при таймауте `5 с` — принудительный `SIGKILL` процесс-группы);
  - выставляет `_worker_process_init()` (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMBA_NUM_THREADS=1`, `os.nice(5)`), сохраняя отзывчивость ОС и UI.

#### Протокол обмена `worker.py → JobManager`
- Во избежание повреждения JSON-потока сторонним выводом (`warnings.warn`, `print` из библиотек) все структурированные события воркера пишутся в отдельный файловый дескриптор/файл или в `stdout` со строгим префиксом `__GENESIS_STUDIO_EVT__ ` + однострочный JSON; обычный `stdout`/`stderr` копируется в кольцевой буфер логов джоба (`tail 200` строк) и пишется в `<run_dir>/.studio_worker.log`.
- Типы событий воркера:
  - `{"event": "phase", "phase": "jit_warmup" | "snapshot_catchup" | "running" | "finalizing"}`
  - `{"event": "progress", "phase": "...", "tick": 250, "start_tick": 0, "horizon": 1000, "n_alive": 312, "total_food": 14820.5, "elapsed_sec": 3.4, "ticks_per_sec": 73.5, "eta_sec": 10.2}`
  - `{"event": "completed", "run_id": "...", "final_tick": 1000, "n_alive": 298, "has_replay": true}`
  - `{"event": "cancelled", "run_id": "...", "last_tick": 412}`
  - `{"event": "failed", "error_type": "ValueError", "message": "...", "traceback_tail": "..."}`

#### Двухфазный алгоритм `branch` без существующего снапшота на тике `T`
1. `JobManager` проверяет наличие `runs/<parent_run_id>/snapshots/tick_<T:06d>.npz` и `.json`.
2. Если снапшот существует → сразу запускается `execute_single_run(..., parent_snapshot_prefix=...)`.
3. Если снапшота на тике `T` нет:
   - проверяется наличие `runs/<parent_run_id>/config.yaml`;
   - ищется ближайший более ранний снапшот родителя `T_prev < T` (если есть — стартуем от него, иначе с `tick = 0`);
   - **Фаза 1 (`snapshot_catchup`):** в `worker.py` выполняется детерминированный прогон родительского конфига до `horizon = T` (без записи лишнего реплея, только с `save_snapshot` на тике `T`); путь снапшота:
     - по умолчанию `runs/<branch_run_id>/_parent_snapshot/tick_<T:06d>` (родительская папка остаётся неизменной);
     - если пользователь явно выбрал `save_snapshot_to_parent = true` — `runs/<parent_run_id>/snapshots/tick_<T:06d>`;
   - **Фаза 2 (`running`):** загружается созданный снапшот, применяется конфиг ветки `B` (с `reconcile_extensions(state)`), исполняется ветка `B` до целевого `horizon` с записью реплея и метрик.

#### Ограничение конкурентности и обработка перезапуска Studio
- В MVP `max_concurrent_jobs = 1` (FIFO-очередь): гарантирует предсказуемый расход RAM/CPU без конкуренции за ядра и простую модель прогресса.
- При старте `genesis studio` индекс `runs_index.py` проверяет прогоны с `manifest["run_status"] == "running"`: если соответствующего активного джоба в текущем процессе нет, API помечает их статус как `"interrupted"` (без несанкционированной перезаписи `manifest.json` на диске).

---

## 3. Архитектура фронтенда (Zero-Build ES2022 + переиспользование `viewer/`)

### 3.1. Неразрушающий рефакторинг текущего плеера (`src/genesis/viewer/static/js/`)

Чтобы переиспользовать `~5 500` строк готового плеера и не сломать `genesis view`:
1. **`replay_store.js` (`ReplayDataSource`):**
   - Сигнатура конструктора расширяется обратно-совместимо: `constructor(slot, { apiBase = null } = {})`.
   - По умолчанию `apiBase = /api/runs/${slot}` (как сейчас для `genesis view`); Studio передаёт `/api/studio/runs/${encodeURIComponent(runId)}/replay`.
   - Добавляется метод `dispose()`, очищающий `_frameCache`, ссылки на `ArrayBuffer` и внутренние массивы (предотвращает утечки RAM при многократном переключении прогонов в долгоживущей вкладке).
2. **`main.js` → выделение `ViewerController`:**
   - Вся логика контроллера плеера выносится в экспортируемый класс `ViewerController` (`viewer_controller.js`) с явным жизненным циклом:
     - `mount(containerEl, callbacks)` (`callbacks`: `{ onBranchAtTick(slot, tick) }`);
     - `async loadRuns({ runA, runB = null, initialTick = null })` (корректно вызывает `pause()`, `dispose()` старых `srcA`/`srcB`, перенастраивает `single`/`compare`, перерисовывает маркеры снапшотов на скраббере);
     - `setVisible(bool)` (останавливает `requestAnimationFrame` при уходе со вкладки `Плеер`, экономя CPU);
     - `dispose()` (снимает window-слушатели клавиатуры/resize).
   - Файл `main.js` (точка входа для `genesis view` и `index.html`) становится тонкой обёрткой (~30 строк), инстанцирующей `ViewerController` с `/api/config` — **нулевые регрессии** для `genesis view`.
3. **Расширение скраббера (`timeline.js`) и панели управления:**
   - Отрисовка меток доступных снапшотов (`snapshots: [300, 500]`) на `scrubber-pins` (ромбики в нижней части шкалы, отличимые от пинов хроники).
   - В режиме Studio рядом с таймлайном появляется кнопка **«Ветвить от тика T»** (в standalone `genesis view` элемент скрыт).

### 3.2. Структура новых модулей `src/genesis/viewer/static/js/studio/`

| Файл | Ответственность |
|---|---|
| `api_client.js` | Единый клиент REST + `X-Genesis-Token` + автопереподключение `EventSource` (`/api/studio/jobs/events`) + нормализация ошибок |
| `studio_app.js` | Корневой роутер (`#/runs`, `#/launcher`, `#/viewer`), глобальное состояние (`activeSlotA`, `activeSlotB`, `configDraft`, `jobs`), сохранение черновика в `localStorage` |
| `epoch_registry.js` | Реестр визуализаторов по `model_id` (в MVP зарегистрирован `Epoch1ViewerAdapter` поверх `ViewerController`; точка расширения для Эпох 2 и 5) |
| `runs_view.js` | Таблица/карточки `runs/`, фильтры (статус, наличие реплея/снапшотов, расширения), выбор слотов `A`/`B`, клонирование конфига |
| `launcher_view.js` | Координатор конструктора: переключение `Basic` / `Advanced` / `RAW YAML`, запуск `run`/`branch`, отображение `config_hash_sha256` и оценки реплея |
| `schema_form.js` | Универсальный рендерер форм по JSON-схеме из `/api/studio/schema` (секции-аккордеоны, поиск по имени параметра, подсветка изменённых от дефолта полей, отображение ошибок валидации на конкретных путях) |
| `events_editor.js` | Карточки событий `events` + интеграция с клик-выбором зоны на `map_preview.js` |
| `map_preview.js` | Интерактивное превью карты `GNS2` через `decodeStatic` + `WorldCanvasRenderer` (переключатель слоёв `biomes/elevation/temperature/moisture`, вектор/сетка, пикер координат/радиуса для событий) |
| `jobs_bar.js` | Индикатор активного джоба в шапке + выдвижной `Jobs Drawer` с прогрессом, телеметрией, логом и кнопкой отмены |
| `settings_modal.js` | Модальная панель `LabSettings` (`GET/PUT /api/studio/settings`) + статус опциональных инструментов (`Polars`, `DuckDB`) |

---

## 4. Заделы для пост-MVP эволюции (без переусложнения MVP)

1. **Переход на `pywebview` Desktop (`genesis studio --desktop`):**
   - Все API-вызовы используют относительные пути `/api/studio/...`, нет зависимостей от внешних URL/CDN, нет reliance на `window.open` / мульти-вкладочность.
   - При включении `pywebview` достаточно запустить `uvicorn` в фоновом потоке на `127.0.0.1:<free_port>` и открыть `webview.create_window("Genesis Studio", url_with_token)`.
2. **Будущий Live-режим (`LiveWebSocketDataSource`):**
   - `ViewerController` работает строго через интерфейс `SimulationDataSource`; подключение WebSocket-источника потребует только добавления новой реализации источника и WS-эндпоинта в `studio/jobs.py` без переписывания рендерера.
3. **Будущие эпохи (`EPOCH_ROADMAP.md`: Эпоха 5 и Эпоха 2):**
   - `runs_index.py`, `schema.py`, `jobs.py`, `settings_modal.js` и `studio_app.js` не завязаны на биологию Эпохи 1; визуализация эпохи изолирована за `epoch_registry.js` по полю `model_id` в `manifest.json`.

---

## 5. Поэтапный план реализации (`S0 → S5`) и матрица приёмки

Реализация выполняется строго последовательными проверяемыми этапами после закрытия ветки `v0.3.x`:

### Этап `S0` — Подготовка контрактов ядра и зависимостей
- **Объём работ:**
  - добавить `[project.optional-dependencies] ui = ["fastapi>=0.115", "uvicorn>=0.32"]` и `package-data` для `viewer/static/js/studio/*` в [pyproject.toml](../../pyproject.toml);
  - добавить опциональные `progress_callback`, `progress_every`, `cancel_check` и запись `run_status` в `execute_single_run` ([runner.py](../../src/genesis/experiments/runner.py));
  - обобщить `encode_static_bytes` ([replay.py](../../src/genesis/replay.py)) для работы с `MapData`.
- **Критерий готовности (DoD):** побитовый регрессионный тест `compute_state_hash` (с callback и без), тест отмены (`run_status == "cancelled"`), все существующие тесты репозитория (`pytest`) зелёные.

### Этап `S1` — Бэкенд Studio: безопасность, каталог, схема, валидация, превью карты
- **Объём работ:** `auth.py`, `runs_index.py`, `schema.py`, `preview.py`, базовый `app.py`, подкоманда `genesis studio` в `cli.py`, раздача replay-ресурсов по `run_id`.
- **Критерий готовности (DoD):** автотесты `TestClient` на auth/CSRF/Origin/Host/path-traversal/symlink-escape, интроспекцию `BasicConfig`/`SimConfig`/`VirologyConfig`/`GeneticsExtConfig`/`LabSettings`, `POST /api/studio/validate`, `POST /api/studio/map-preview` (`GNS2` декодируется `decode_static_bytes`), `GET/PUT /api/studio/settings` (не мутирует `lab_settings.yaml`, пишет атомарно в `lab_settings.local.yaml`).

### Этап `S2` — `JobManager`, дочерний воркер, SSE и двухфазный `branch`
- **Объём работ:** `jobs.py`, `worker.py`, эндпоинты `/api/studio/jobs/*` и SSE `/api/studio/jobs/events`.
- **Критерий готовности (DoD):** интеграционные тесты реального подпроцесса:
  - `POST /api/studio/jobs/run` → события `phase`/`progress`/`completed` → валидный `manifest.json` (`run_status == "completed"`) и открываемый `replay/`;
  - отмена активного джоба → процесс завершён, `run_status == "cancelled"`, зомби-процессов нет;
  - `POST /api/studio/jobs/branch` в обоих режимах (со снапшотом на тике `T` и без снапшота с `snapshot_catchup`), проверка побитового совпадения контрольной ветки `B` (без изменений) с родителем `A`!

### Этап `S3` — Рефакторинг плеера в переиспользуемый `ViewerController`
- **Объём работ:** параметризация `apiBase` в `replay_store.js`, выделение `viewer_controller.js` с `mount/loadRuns/setVisible/dispose`, маркеры снапшотов на `timeline.js`, кнопка `Branch at tick T` в Studio-режиме.
- **Критерий готовности (DoD):** `tests/test_viewer_server.py` 100% PASS; ручная проверка standalone `genesis view` (single и A/B compare) без визуальных/функциональных регрессий.

### Этап `S4` — Фронтенд Studio UI (`studio.html` + `js/studio/*`)
- **Объём работ:** `studio.html`, `studio.css`, `api_client.js`, `studio_app.js`, `runs_view.js`, `launcher_view.js`, `schema_form.js`, `events_editor.js`, `map_preview.js`, `jobs_bar.js`, `settings_modal.js`, `epoch_registry.js`.
- **Критерий готовности (DoD):** сквозной рабочий сценарий в браузере (Chromium/Firefox): выбор пресета → превью карты → правка параметров и `events` → запуск → наблюдение прогресса → открытие в плеере → ветвление от тика `T` → A/B + Diff сравнение → перезагрузка страницы с сохранением контекста.

### Этап `S5` — Стресс-проверка, UX-чек-лист и актуализация документации
- **Объём работ:** проверка граничных и негативных сценариев, актуализация [README.md](../../README.md), [ADR-0004](../adr/0004-studio-ui-architecture.md) (статус `Accepted (Implemented)`) и краткого руководства пользователя.
- **Обязательный чек-лист приёмки (normal + difficult states):**
  - [ ] Первый «холодный» запуск показывает фазу `Компиляция JIT`, а не зависший индикатор `0%`.
  - [ ] Невалидный YAML и конфликт расширений (`genetics_ext` + `inbreeding_effect_mode != off`) блокируют запуск с понятной ошибкой и указанием поля; черновик не теряется.
  - [ ] Попытка запустить реплей `>= 512 МБ` показывает предупреждение и рекомендуемый `replay_stride`; `>= 4 ГБ` требует явного подтверждения.
  - [ ] Отмена запущенного прогона корректно освобождает CPU, помечает прогон `Отменён` и не ломает последующий запуск.
  - [ ] Попытка перезаписать существующий `run_id` отклоняется (`409 Conflict`).
  - [ ] Прогоны без реплея, директории серий `series_manifest.json` и старые версии `replay_format_version` отображаются в каталоге с честными метками и не ломают UI.
  - [ ] При переключении между 5+ прогонами в `Viewer` нет утечки памяти (`dispose()` освобождает старые буферы) и дублирования обработчиков клавиатуры.
  - [ ] Полный прогон `pytest` (`core` + `viewer` + `studio`) зелёный; при удалённом `genesis[ui]` команда `genesis view` работает штатно, а `genesis studio` даёт понятную подсказку по установке.
