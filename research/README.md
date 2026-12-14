# Исследовательские прототипы и воспроизводимые бенчмарки Genesis (`research/`)

Данная директория в ветке **`master`** содержит только артефакты, запускаемые на **базовом окружении `.venv`** ядра Genesis (без `mesa`, `polars`, `duckdb`, `pyarrow` и Rust-тулчейна):
- прототипы эволюции собственного ядра (`A0`, `A1+`, `A1`),
- побитовый автотест `P1a+` против `v0.1a.2`,
- скрипты пофазового профилирования и контролируемой абляции `P1a+` vs `P1b`,
- скрипты независимого ревью `REV-ADR0001` и все сырые JSON/CSV-результаты исследования (`EVAL-01`).

> **Архив отклонённых/отложенных прототипов (`B/C/D/E` и Rust):** исходный код прототипов **Mesa 3.5.4** (`b_mesa_full.py`, `c_mesa_hybrid.py`), **Polars** (`d_polars_vec.py`), **Rust + PyO3** (`e_rust_pyo3.py` и `rust_kernel/`), полные межстековые скрипты (`run_benchmarks.py`, `verify_correctness.py`, `bench_analytics_and_graphs.py`, `plot_benchmarks.py`) и lock-файл `research/requirements-research.lock` сохранены для полной воспроизводимости отрицательных результатов в архивной ветке **`research/engine-evaluation-archive`** (коммит утверждения [ADR-0001](../docs/adr/0001-simulation-engine-and-technology-stack.md)).

---

## 1. Состав прототипов в `master` (`research/prototypes/`)

Все прототипы реализуют единый контракт [`SimulationPrototype`](prototypes/common.py) и эквивалентную предметную модель Эпохи 1 (`v0.1a.2`, см. [SIMULATION_REFERENCE.md](../docs/SIMULATION_REFERENCE.md)):

| Код | Модуль | Архитектура и статус по ADR-0001 |
|---|---|---|
| **`A0`** | [a0_genesis_baseline.py](prototypes/a0_genesis_baseline.py) | Неизменённое текущее ядро Genesis `v0.1a.2` (`src/genesis/core/`, NumPy SoA + Numba `@njit`) |
| **`A1+`** | [a1_plus_legacy_rng.py](prototypes/a1_plus_legacy_rng.py) | **Принято для `v0.1b` (`P1a+`):** `KernelParams`, `alive_by_id`, `lineage_counts`, предвычисление 8 соседей с точным порядком `RNG_AGENTS` из `v0.1a.2`; `2.55×–2.76×` ускорения на агента, `10/10` побитовых тестов SHA-256 |
| **`A1`** | [a1_genesis_opt_numba.py](prototypes/a1_genesis_opt_numba.py) | **Отложено в `v0.2` (`P1b`):** прототип с изменённым порядком `RNG_AGENTS` (маржинальные `+22–27%` поверх `P1a+`) |
| **`B`, `C`, `D`, `E`** | *в ветке `research/engine-evaluation-archive`* | `B` (Mesa 3.5.4 full, `HOLD`), `C` (Mesa hybrid, `HOLD`), `D` (Polars DataFrame, `HOLD` для ядра), `E` (Rust + PyO3 `rust_kernel/`, `ASSESS`) |

---

## 2. Воспроизведение проверок в `master` (на базовом `.venv`)

```bash
# 1. Побитовая SHA-256 проверка P1a+ против v0.1a.2 (10/10) + 24 базовых теста ядра
.venv/bin/pytest tests/ research/tests/test_p1a_plus_bitwise_equiv.py -v

# 2. Контролируемая абляция A0 vs P1a+ vs A1 (P1b) на выровненных окнах с 95% ДИ
PYTHONPATH=. .venv/bin/python research/benchmarks/bench_p1a_ablation.py

# 3. Пофазовое профилирование текущего ядра v0.1a.2 (N = 100 .. 100 000)
PYTHONPATH=. .venv/bin/python research/benchmarks/profile_current_core.py
```

Для воспроизведения отрицательных результатов по Mesa / Polars / DuckDB / Rust + PyO3 переключитесь на архивную ветку `research/engine-evaluation-archive` (требует отдельного `.venv-research` по `research/requirements-research.lock` и `rustc >= 1.80`).

---

## 3. Сгенерированные сырые артефакты (`research/benchmarks/results/`)

- [correctness_verification.json](benchmarks/results/correctness_verification.json) — результаты проверки детерминизма, замкнутости балансов, эквивалентности снапшотов, отсутствия влияния аналитики, побитового совпадения `A1 == C == E` и многосидовой макро-эквивалентности.
- [core_v01a2_profile.json](benchmarks/results/core_v01a2_profile.json) — пофазовый профиль времени тика текущего ядра `v0.1a.2`.
- [comparative_benchmarks.json](benchmarks/results/comparative_benchmarks.json) и [comparative_benchmarks.csv](benchmarks/results/comparative_benchmarks.csv) — полные таблицы замеров времени инициализации, среднего/P50/P95/P99 тика, TPS, RSS памяти, размера/скорости снапшотов и накладных расходов статистики.
- [p1a_plus_ablation.json](benchmarks/results/p1a_plus_ablation.json) — контролируемая абляция `A0` vs `P1a+` (побитово совместимый) vs `A1` (`P1b`) с 95% ДИ и нормировкой мкс/агент.
- [analytics_and_graphs_bench.json](benchmarks/results/analytics_and_graphs_bench.json) — замеры чтения/агрегации 750 000 строк метрик (`CSV`, `Polars CSV`, `NumPy NPZ`, `Polars Parquet`, `DuckDB Parquet`) и графовых операций (`NetworkX` vs `SciPy CSR`).
- [review_adr0001/](review_adr0001/) — скрипты независимого ревью `REV-ADR0001`.
