# Genesis — Epoch 1 (`v0.1b`)

Headless deterministic artificial-life & spatial-ecology simulation core with closed food/energy ledgers, Numba `@njit(fastmath=False, parallel=False, cache=True)` SoA kernels (`P1a + P1a+`), multi-layer procedural & hybrid worldgen (`BIOME_WATER`, `isolated_island`), two-tier YAML configs (`basic` / `advanced`), spatial `D-lite` `climate_shift`, full compressed snapshots, counterfactual branching, and modular statistical experiment runners (`genesis.experiments`).

See [epoch1-spec.md](epoch1-spec.md), [epoch1-v0.1b-spec.md](epoch1-v0.1b-spec.md), [SIMULATION_REFERENCE.md](SIMULATION_REFERENCE.md), and [ADR-0001](docs/adr/0001-simulation-engine-and-technology-stack.md) for the architecture, formulas, and design specifications.

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
# Optional analytics extras (Polars Parquet zstd + DuckDB SQL, outside genesis.core):
# .venv/bin/pip install -e ".[analytics]"

.venv/bin/pytest -v
.venv/bin/genesis benchmark --ticks 60 --n-seeds 5
.venv/bin/genesis map-preview --config configs/advanced_isolated_island.yaml --delta-t 6.0 --out runs/map_preview.png
.venv/bin/genesis run --config configs/basic_procedural.yaml --ticks 500 --snapshot-at 300 --out runs/demo
.venv/bin/genesis plot runs/demo
.venv/bin/genesis experiment climate_ab --out runs/climate_ab --n-seeds 10 --format csv
```
