# Genesis — Epoch 1 (`v0.3`)

Headless deterministic artificial-life & spatial-ecology simulation core (`schema_version = 2.0`, `semantics_version = 2.0`, `replay_format_version = 2.0` + `GNE1` extension replay) with closed food/energy ledgers (incl. `share_loss` and extension flows), Numba `@njit(fastmath=False, parallel=False, cache=True)` SoA kernels, **`G1` Octile + √2 + no-corner-cutting** geometry, **`ENG-08` `SeedSequence.spawn(5)` + stateless per-agent `SplitMix64` + `P1b`**, 5-axis continuous genome (`vision`, `storage`, `mobility`, `repro_strategy`, `sociality`) + `2` neutral markers + `temperament`, sexual pair matching (`O(N)` spatial index, Allee effect, `avoid_close_kin`), flat `PedigreeTable` + exact `@njit` tabular IBD ($F, r$) + 64-bit diploid recessive genetic load (*genetic purging*), conservative `G1` pheromone proto-roads, `ACTION_SHARE` kin altruism (Hamilton's rule), 3-phase aging with experience & grandmother compensators, **`ADR-0003` phase extension kernel (`genesis.extensions`)** with built-in **`virology`** (diploid 64-bit MHC, 2D within-host dynamics, environmental virions, antigenic drift & virulence evolution, latency/ERV) and **`genetics_ext`** (128-bit 2-class DFE: *Purging*, *Meltdown*, *Muller's Ratchet*, *Genetic Rescue*), compact binary `replay v2.0` (`GNS2/GNR2/GNF2/GND2` + `GNE1`), `Handover 1→2` sparse CSR export, and a 100% offline HTML5 Canvas/vector web viewer (`genesis view`).

See the [Documentation Index](docs/README.md) — including [SIMULATION_REFERENCE.md](docs/SIMULATION_REFERENCE.md), [EPOCH_ROADMAP.md](docs/EPOCH_ROADMAP.md), [ADR-0003](docs/adr/0003-extension-kernel-architecture.md), [ADR-0002](docs/adr/0002-geometry-and-v02-architecture.md), [ADR-0001](docs/adr/0001-simulation-engine-and-technology-stack.md), and the [Scientific Reports](docs/reports/README.md) — for architecture, formulas, design specifications, and experiment results (`E1–E17`).

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
# Optional analytics extras (Polars Parquet zstd + DuckDB SQL, outside genesis.core):
# .venv/bin/pip install -e ".[analytics]"

.venv/bin/pytest -v
.venv/bin/genesis benchmark --ticks 60 --n-seeds 5
.venv/bin/genesis benchmark --extensions --ticks 40 --n-seeds 5
.venv/bin/genesis map-preview --config configs/advanced_isolated_island.yaml --delta-t 6.0 --out runs/map_preview.png

# Record a compact offline replay (stride=1 default, stratified ENG-07 tracking):
.venv/bin/genesis run --config configs/basic_procedural.yaml --ticks 500 --snapshot-at 300 \
  --record-replay --track-auto sample:12 --track-descendants --out runs/demo

# Fork an A/B branch with optional text JSONL decision log:
.venv/bin/genesis branch --parent-snapshot runs/demo/snapshots/tick_000300 \
  --config configs/advanced_climate_shift.yaml --name warming --ticks 500 \
  --record-replay --decisions-format jsonl --out runs/demo_warming

# Launch the 100% offline read-only HTML5 Canvas viewer (single run or A/B compare):
.venv/bin/genesis view runs/demo
.venv/bin/genesis view runs/demo --compare runs/demo_warming

# Inspect active lab_settings.yaml & installed optional tools (Polars/DuckDB):
.venv/bin/genesis settings

# Ad-hoc DuckDB SQL over Parquet/CSV archives (requires genesis[analytics]):
# .venv/bin/genesis query "SELECT COUNT(*) FROM read_parquet('runs/**/runs.parquet')"

.venv/bin/genesis plot runs/demo
.venv/bin/genesis experiment e8 --out runs/e8 --n-seeds 10
.venv/bin/genesis experiment e12 --out runs/e12 --n-seeds 10
.venv/bin/genesis handover --snapshot runs/demo/snapshots/tick_000300 --out runs/handover_1_to_2
```
