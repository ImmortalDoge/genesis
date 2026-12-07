# Genesis — Итоговая оценка симуляционного движка и технологического стека

> **Рабочая ветка:** `research/engine-evaluation` (от `master@27287a6`, тег `v0.1a.2`).  
> **Статус:** исследование завершено, пройдено независимое ревью ([07_12_26-adr0001_independent_review.md](../../reports/07_12_26-adr0001_independent_review.md), вердикт `APPROVE WITH CONDITIONS`), **все обязательные условия `C1–C4` и неблокирующие замечания отработаны**. Основное ядро `src/genesis/` и существующие тесты не изменялись.

---

## Краткое резюме и рекомендация

**Рекомендуемое решение ([ADR-0001](../adr/0001-simulation-engine-and-technology-stack.md)):**
- **Сохранить и эволюционно развивать собственное SoA + Numba ядро Genesis (Вариант A):**
  - В **`v0.1b`** внедрить **побитово-совместимые `P1a + P1a+`** (упаковка параметров `KernelParams`, `alive_by_id` за $O(N)$, `lineage_counts` за $O(1)$, предвычисление 8 соседей с прежним порядком `RNG_AGENTS`, `semantics_version = "1.0"`, полные `.npz`-снапшоты) — это даёт основное ускорение **2.55×–2.76×** на агента при 100% совпадении `compute_state_hash` с `v0.1a.2` ([test_p1a_plus_bitwise_equiv.py](../../research/tests/test_p1a_plus_bitwise_equiv.py), `10/10`).
  - В **`v0.2`** (`semantics_version = "2.0"`) отложить `P1b` (маржинальные `+22–27%`) вместе с раздельными потоками PRNG и счётчиковым ГСЧ на агента.
- **Отклонить (`HOLD`)** **Mesa `3.5.4`** (`8.9` тик/с на `1 000` агентов при пороге `≥ 15` тик/с), **Mesa-Frames** (альфа `0.1.0a0`, дефектная упаковка) и **SimPy** (для дискретно-тикового ядра Genesis с ветвлением снапшотов).
- **Внедрить (`ADOPT`)** **Polars + Parquet (`zstd`)** в опциональную группу `genesis[analytics]` (CSV остаётся форматом по умолчанию в `v0.1b`, Parquet пишется при установленных extras; `5.3×` чистый выигрыш формата против `Polars scan_csv`, `3.09×` сжатие), проверить **DuckDB (`TRIAL`)**.
- **Оставить в резерве (`ASSESS`)** **NetworkX** (оффлайн-анализ графов с `v0.2`/Эпохи 2–3 при хранении рабочих связей в `scipy.sparse` CSR) и **Rust + PyO3** (активация по числовым триггерам ADR-0001 §5).

---

## Реестр подготовленных материалов (все 10 пунктов ТЗ)

| № | Требуемый материал | Документ / артефакт в репозитории |
|---:|---|---|
| **1** | Отчёт об аудите текущего ядра | [docs/evaluation/01-core-audit.md](01-core-audit.md) |
| **2** | Сравнительный анализ технологий + статусы `ADOPT/TRIAL/ASSESS/HOLD` и углублённый анализ Mesa / Mesa-Frames | [docs/evaluation/02-technology-radar-and-mesa-deep-dive.md](02-technology-radar-and-mesa-deep-dive.md) |
| **3** | Матрица архитектурных альтернатив (`A–E`) | [docs/evaluation/03-architectural-alternatives-and-risks.md](03-architectural-alternatives-and-risks.md#31-матрица-сравнения-архитектурных-альтернатив-a--e) |
| **4** | Исходный код изолированных исследовательских прототипов (`A0, A1, B, C, D, E`) | [research/prototypes/](../../research/prototypes/) и [research/README.md](../../research/README.md) |
| **5** | Воспроизводимые бенчмарки, графики и их результаты (`100` — `1 000 000` агентов) | [reports/07_12_26-engine_tech_stack_benchmarks.md](../../reports/07_12_26-engine_tech_stack_benchmarks.md), [research/benchmarks/](../../research/benchmarks/), [eval_architecture_scaling.png](../../reports/figures/eval_architecture_scaling.png), [eval_core_profile_and_speedup.png](../../reports/figures/eval_core_profile_and_speedup.png) |
| **6** | Перечень выявленных рисков и ограничений + проверка научной корректности | [docs/evaluation/03-architectural-alternatives-and-risks.md](03-architectural-alternatives-and-risks.md#32-проверка-научной-корректности-и-разграничение-гарантий-раздел-7-тз) |
| **7** | Рекомендуемая целевая архитектура | [docs/evaluation/03-architectural-alternatives-and-risks.md](03-architectural-alternatives-and-risks.md#34-рекомендуемая-целевая-архитектура-genesis) |
| **8** | Проект ADR с обоснованием архитектурного решения | [docs/adr/0001-simulation-engine-and-technology-stack.md](../adr/0001-simulation-engine-and-technology-stack.md) |
| **9** | Поэтапный план миграции / развития существующего ядра | [docs/evaluation/04-evolution-plan-and-roadmap-updates.md](04-evolution-plan-and-roadmap-updates.md#41-поэтапный-план-развития-существующего-ядра-без-миграции-на-mesa) |
| **10** | Необходимые изменения roadmap, backlog и план интеграции ветки | [docs/evaluation/04-evolution-plan-and-roadmap-updates.md](04-evolution-plan-and-roadmap-updates.md) |
| **11** | Независимое ревью ADR-0001 и побитовый автотест `P1a+` | [reports/07_12_26-adr0001_independent_review.md](../../reports/07_12_26-adr0001_independent_review.md), [test_p1a_plus_bitwise_equiv.py](../../research/tests/test_p1a_plus_bitwise_equiv.py), [p1a_plus_ablation.json](../../research/benchmarks/results/p1a_plus_ablation.json) |
