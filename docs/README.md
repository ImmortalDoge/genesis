# Genesis — Документация и научные отчёты (`docs/`)

Единая директория для всей документации, спецификаций, ADR, исследовательских концепций и научных отчётов проекта Genesis.

## Структура `docs/`

| Раздел | Назначение | Ключевые файлы |
|---|---|---|
| **Справочник** | Живой источник истины по всем формулам, параметрам и истории изменений ядра | [SIMULATION_REFERENCE.md](SIMULATION_REFERENCE.md) |
| **Карта эпох** | Генеральная архитектура многомасштабной лаборатории (`Эпохи 1 → 5`), переходы `Handover` и научные предохранители | [EPOCH_ROADMAP.md](EPOCH_ROADMAP.md) |
| **`specs/`** | Спецификации и поэтапные планы реализации Эпохи 1 (`v0.1a` → `v0.2`, расширения `ADR-0003`, постоянный UI `Studio MVP`) | [studio-ui-mvp-spec.md](specs/studio-ui-mvp-spec.md), [epoch1-v0.2-spec.md](specs/epoch1-v0.2-spec.md), [ext-virology-spec.md](specs/ext-virology-spec.md), [ext-genetics-dfe-spec.md](specs/ext-genetics-dfe-spec.md), [epoch1-v0.1c-spec.md](specs/epoch1-v0.1c-spec.md), [epoch1-v0.1b-spec.md](specs/epoch1-v0.1b-spec.md), [epoch1-spec.md](specs/epoch1-spec.md), [epoch1-params.md](specs/epoch1-params.md) |
| **`adr/`** | Архитектурные решения (Architecture Decision Records) | [ADR-0001](adr/0001-simulation-engine-and-technology-stack.md), [ADR-0002](adr/0002-geometry-and-v02-architecture.md), [ADR-0003](adr/0003-extension-kernel-architecture.md), [ADR-0004](adr/0004-studio-ui-architecture.md) |
| **`reports/`** | Журнал постоянных научных отчётов, шаблон и графики (`figures/`) | [reports/README.md](reports/README.md), [reports/TEMPLATE.md](reports/TEMPLATE.md) |
| **`evaluation/`** | Аудит ядра, технологический радар, сравнение альтернатив и план эволюции | [evaluation/README.md](evaluation/README.md) |
| **`concepts/`** | Исходные и отложенные исследовательские концепции и идеи расширений | [02-genesis.md](concepts/02-genesis.md), [07-genesis-economic-civilization-lab.md](concepts/07-genesis-economic-civilization-lab.md), [08-macroeconomic-policy-simulator.md](concepts/08-macroeconomic-policy-simulator.md), [09-financial-contagion-lab.md](concepts/09-financial-contagion-lab.md), [12-economic-sandbox.md](concepts/12-economic-sandbox.md), [genesis-game-sandbox-concept.md](concepts/genesis-game-sandbox-concept.md) |
