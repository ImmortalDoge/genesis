# Genesis — Epoch 1 (`v0.1c`)

Headless deterministic artificial-life & spatial-ecology simulation core with closed food/energy ledgers, Numba `@njit(fastmath=False, parallel=False, cache=True)` SoA kernels (`P1a + P1a+`), multi-layer procedural & hybrid worldgen (`BIOME_WATER`, `isolated_island`), two-tier YAML configs (`basic` / `advanced`), spatial `D-lite` `climate_shift`, full compressed snapshots, counterfactual branching, modular statistical experiment runners (`genesis.experiments`), true pre-tick Utility AI logging (`ENG-07`), compact binary `replay` (`GNS1/GNR1/GNF1/GND1`), and a 100% offline read-only HTML5 Canvas web viewer (`genesis view`) with synchronized A/B branch comparison.

See [epoch1-spec.md](epoch1-spec.md), [epoch1-v0.1b-spec.md](epoch1-v0.1b-spec.md), [epoch1-v0.1c-spec.md](epoch1-v0.1c-spec.md), [SIMULATION_REFERENCE.md](SIMULATION_REFERENCE.md), and [ADR-0001](docs/adr/0001-simulation-engine-and-technology-stack.md) for the architecture, formulas, and design specifications.

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
# Optional analytics extras (Polars Parquet zstd + DuckDB SQL, outside genesis.core):
# .venv/bin/pip install -e ".[analytics]"

.venv/bin/pytest -v
.venv/bin/genesis benchmark --ticks 60 --n-seeds 5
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
.venv/bin/genesis experiment climate_ab --out runs/climate_ab --n-seeds 10 --format csv
```
