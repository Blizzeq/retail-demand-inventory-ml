# Retail Demand Forecasting and Inventory Policy (`(R, S)`)

[![CI](https://github.com/Blizzeq/retail-demand-inventory-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/Blizzeq/retail-demand-inventory-ml/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB.svg)](https://www.python.org/)
[![Managed with uv](https://img.shields.io/badge/managed%20with-uv-4B32C3.svg)](https://docs.astral.sh/uv/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Weekly SKU-level quantile forecasting wired directly into a lost-sales periodic-review `(R, S)` inventory simulator, tested on **UCI Online Retail II** (`CC BY 4.0`). You can also point it at your own 3-column orders CSV and get a reorder plan plus an offline HTML report.

This is a portfolio and experimentation repo. The benchmark uses a single UK wholesaler dataset (`2009-12` to `2011-12`) with uniform holding and stockout costs across SKUs, so read the numbers as a clean methodological test, not an ERP drop-in.

## What Surprised Us

1. **The textbook Newsvendor quantile over-orders in multi-period lost sales.** Across `b / h` in `{2, 4, 9}`, the empirical cost-minimizing order-up-to quantile sat `0.10` to `0.17` below `q* = b / (b + h)` for LightGBM and `0.10` to `0.30` below `q*` for `MA(4) + Normal`. At `b / h = 4` (`q* = 0.80`), ordering to `q = 0.70` cut simulated LightGBM cost from **2,467k** to **2,331k** (**-5.53%**). Unsold units carry over and pay holding cost every week, while lost sales happen once and vanish.
2. **Smooth top-selling SKUs do not need gradient boosting.** In causal ABC-XYZ segmentation, `MA(4) + Normal` beat LightGBM on the 5 `AX` items (`52,425` vs `54,278` total cost, `+3.5%` worse for LightGBM). LightGBM earned its gains on variable and lumpy `AY`, `AZ`, `BY`, `BZ`, and `CY` segments (`-10.5%` to `-15.6%` cost).
3. **Aggregate cost and per-SKU win rate diverge on intermittent C-items.** On the 44 `CZ` SKUs, LightGBM cut total cost by **16.1%** (`-64,589`), yet `MA(4) + Normal` tied or beat it on **26 of 44** SKUs (median SKU delta `0.0`); two SKUs (`18007` at `-46,476` and `84568` at `-15,105`) account for `95.3%` of the gain. Across all 300 SKUs, `MA(4) + Normal` still tied or beat LightGBM on **97 / 300 SKUs (32.3%)**.

![Empirical cost-minimizing quantile vs single-period Newsvendor q*](docs/figures/newsvendor_vs_lost_sales.png)

## Benchmark Results (26-Week Walk-Forward, 300 SKUs, `L = 1`, `b / h = 4`)

SKUs are selected using only history on or before `2011-05-23` (no survivorship leakage). Evaluation covers 26 chronological weekly origins, 13 bi-weekly expanding-window refits with strict target-window purging, 7,800 scored rows per model, and 1,274,058 total units of demand.

| Model | WAPE (P50) | Pinball (q*=0.80) | Coverage (q*=0.80) | Fill Rate | Total Cost | vs MA(4)+Normal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `oracle` (cost lower bound) | n/a | n/a | n/a | 98.70% | 361,661 | n/a |
| `lightgbm_quantile` | **46.98%** | **67.56** | **78.97%** | 81.98% | **2,456,173** | **-12.81%** |
| `sku_empirical_quantile` | 56.24% | 80.03 | 82.14% | 81.55% | 2,725,708 | -3.24% |
| `moving_avg_normal` | 53.88% | 73.29 | 74.86% | **82.54%** | 2,817,000 | baseline |
| `ridge_log_quantile` | 61.68% | 96.86 | 72.42% | 78.31% | 3,680,817 | +30.66% |

LightGBM cuts holding cost by **389,577** compared to `MA(4) + Normal` while taking **+28,749** more stockout penalty (fill rate `81.98%` vs `82.54%`). Linear `Ridge` on `log1p(y)` with one global residual quantile fails badly because variance scales differently across SKU sizes (`66.0%` coverage on high-volume SKUs vs `80.2%` on low-volume).

At lead time `L = 2` (`H = 3`, cohort re-selected strictly at `2011-05-16`), LightGBM drops total cost by **14.51%** vs `MA(4) + Normal` (`3,097,041` vs `3,622,622`).

![Walk-forward forecast metrics](docs/figures/walkforward_metrics.png)

![Inventory cost tradeoff and b/h sensitivity](docs/figures/inventory_cost_tradeoff.png)

![Volume-tier diagnostics and aggregate forecast tracking](docs/figures/sku_error_and_forecast.png)

## Try It on Your Own CSV

You only need three columns (`sku,date,qty`). Optional columns `on_hand`, `in_transit`, and `unit_price` refine stock positions and ABC revenue share; otherwise pass defaults with CLI flags (`--on-hand`, `--holding-cost`, `--stockout-cost`, `--lead-time`).

```csv
sku,date,qty,unit_price,on_hand,in_transit
MUG-WHT,2025-12-08,142,6.50,105,0
NEW-JAR,2025-12-08,21,11.50,7,20
```

Run it on the included synthetic sample (`examples/sample_orders.csv`, 15 SKUs across 32 weeks, zero downloads):

```bash
uv sync --frozen --extra dev
uv run retail-ml plan --input examples/sample_orders.csv --output reports/reorder_plan.csv
```

Sample output rows (short-history SKUs fall back to `moving_avg_normal` automatically):

| sku | abc_xyz | model_used | on_hand | in_transit | forecast_target_q | order_up_to_S | recommended_order_qty | note |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `MUG-WHT` | `AX` | `lightgbm_quantile` | 105.0 | 0.0 | 276.5 | 277 | 172 | `ml_quantile` |
| `TEA-TIN` | `AY` | `lightgbm_quantile` | 32.0 | 0.0 | 118.7 | 119 | 87 | `ml_quantile` |
| `NEW-JAR` | `CX` | `moving_avg_normal` | 7.0 | 20.0 | 57.0 | 58 | 31 | `cold_start (4w < 10w)` |
| `CANDLE-OAK` | `AX` | `lightgbm_quantile` | 144.0 | 48.0 | 155.9 | 156 | 0 | `ml_quantile` |

Build the self-contained offline HTML dashboard (129 KB, no CDN, searchable/filterable/sortable SKU table):

```bash
uv run retail-ml report --reports-dir reports --output reports/dashboard.html
```

## Reproduce the UCI Benchmark

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/). On macOS, install `libomp` via Homebrew for LightGBM.

```bash
uv sync --frozen --extra dev
uv run retail-ml fetch --config configs/default.yaml
uv run retail-ml run --config configs/default.yaml
uv run retail-ml monitor --config configs/default.yaml
uv run retail-ml report --reports-dir reports --output reports/dashboard.html
```

Checks and offline smoke run (no network required):

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy src tests
uv run pytest --cov=retail_ml --cov-report=term-missing
uv run retail-ml run --config configs/ci_smoke.yaml --input tests/fixtures/synthetic_weekly.csv --no-figures
```

## Repository Structure

```text
configs/
  default.yaml                 # Cohort, cost, model, sweep, and monitor settings
  ci_smoke.yaml                # Fast offline config for CI
examples/
  sample_orders.csv            # Synthetic 15-SKU CSV for `retail-ml plan`
src/retail_ml/
  data/fetch.py                # Atomic UCI download, SHA-256 audit, hygiene, weekly panel
  data/schemas.py              # Schema checks (types, ranges, Mondays, unique keys)
  features/build.py            # Causal cohort selection, zero-filled grid, 36 features, purge
  models/predictors.py         # MA(4)+Normal, SKU Empirical Q, Ridge(log1p), LightGBM Quantile
  simulation/backtest.py       # Lost-sales (R, S) simulator and lost-sales oracle lower bound
  evaluation.py                # Pinball loss, WAPE, coverage, volume tiers, causal ABC-XYZ
  planning.py                  # BYO-CSV reorder planner with cold-start fallback
  report.py                    # Offline HTML dashboard generator (XSS-safe, zero CDN)
  monitoring.py                # Shadow-scoring replay and PSI drift monitor
  plots.py                     # Diagnostic PNG charts
  pipeline.py                  # Walk-forward CV, sensitivity, and quantile sweep orchestrator
  cli.py                       # `retail-ml {fetch,run,monitor,plan,report}`
tests/                         # Synthetic fixture plus unit, leakage, XSS, and smoke tests
.github/workflows/
  ci.yml                       # Ruff, mypy, pytest --cov, offline plan/report smoke checks
  weekly_monitor.yml           # Scheduled Monday cron monitor with step summary
```

## Docs

- [data/README.md](data/README.md) for source attribution, SHA-256 checksums, cleaning audit, and calendar edge cases
- [docs/problem_spec.md](docs/problem_spec.md) for exact `(R, S)` timing, Newsvendor cost math, and leakage rules
- [docs/experiments.md](docs/experiments.md) for full tables, ABC-XYZ breakdown, quantile sweep, monitor replay, and failure modes
- [docs/model_card.md](docs/model_card.md) for model details, features, and known limits

## License and Attribution

Code and docs are released under the [MIT License](LICENSE). The benchmark dataset is **UCI Online Retail II** under **CC BY 4.0** (Daqing Chen, Sai Laing Sain, and Kun Guo, 2012). Raw dataset files are gitignored and fetched on demand by `retail-ml fetch`.
