# Genesis — Epoch 1 (`v0.1a`)

Headless deterministic artificial-life & spatial-ecology simulation core with closed food/energy ledgers, Numba `@njit` kernels, full compressed snapshots, counterfactual branching, and statistical experiment runners (E1–E4).

See [epoch1-spec.md](epoch1-spec.md) and [epoch1-params.md](epoch1-params.md) for the full design specification and parameter table.

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest -v
.venv/bin/genesis benchmark --ticks 100
.venv/bin/genesis run --config configs/presets/two_oases.yaml --ticks 500 --snapshot-at 300 --out runs/demo
.venv/bin/genesis plot runs/demo
```
