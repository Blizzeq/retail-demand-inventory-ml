# retail-demand-inventory-ml

Weekly SKU-level probabilistic demand forecasting connected directly to a lost-sales periodic-review `(R, S)` inventory policy simulation, evaluated chronologically on **UCI Online Retail II** (`CC BY 4.0`).

Most forecasting demos stop at point-error metrics (MAE/RMSE) with random splits. This repository frames demand forecasting as the input to an asymmetric replenishment decision under lead time `L`, Newsvendor critical fractile `q* = b / (b + h)`, strict future-target purging, zero survivorship bias in SKU selection, and a lightweight weekly shadow-scoring and PSI drift monitor.

## Key Results (26-week Walk-Forward, 300 SKUs, `L = 1`, `b / h = 4`)

Cohort selection uses only history on or before `2011-05-23` (7,800 out-of-sample SKU-origin predictions across 13 bi-weekly expanding-window refits, totaling 1,274,058 units of realized demand).

| Model | WAPE (P50) | Pinball (q*=0.80) | Coverage (q*=0.80) | Fill Rate | Total Cost | vs MA(4)+Normal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `oracle` (cost lower bound) | n/a | n/a | n/a | 98.70% | 361,661 | n/a |
| `lightgbm_quantile` | **46.98%** | **67.56** | **78.97%** | 81.98% | **2,456,173** | **-12.81%** |
| `sku_empirical_quantile` | 56.24% | 80.03 | 82.14% | 81.55% | 2,725,708 | -3.24% |
| `moving_avg_normal` | 53.88% | 73.29 | 74.86% | **82.54%** | 2,817,000 | baseline |
| `ridge_log_quantile` | 61.68% | 96.86 | 72.42% | 78.31% | 3,680,817 | +30.66% |

Key takeaways and honest caveats:

- `lightgbm_quantile` beats the textbook `MA(4) + Normal` heuristic on Pinball Loss (`-7.81%`), WAPE (`-6.89 pp`), calibration (`78.97%` vs target `80%`), and simulated total cost (`-12.81%` at `L = 1`, `-14.51%` at `L = 2`).
- It wins mainly by cutting excess holding inventory (`183.1` vs `229.4` avg ending units, `-389,577` holding cost) at a small stockout increase (`+28,749` penalty, fill rate `81.98%` vs `82.54%`).
- At the individual SKU level, `MA(4) + Normal` still ties or beats LightGBM on **97 / 300 SKUs (32.33%)**.
- A linear `Ridge` baseline in `log1p` space with global residual quantiles fails badly (`+30.66%` cost) because heteroscedastic variance breaks global spread calibration across volume tiers.
- Full sensitivity sweeps (`b / h` in `{2, 4, 9}`, matched `P90`, and `L = 2`) and failure modes are documented in [docs/experiments.md](docs/experiments.md).

## Visual Diagnostics

![Walk-forward forecast metrics](docs/figures/walkforward_metrics.png)

![Inventory cost tradeoff and b/h sensitivity](docs/figures/inventory_cost_tradeoff.png)

![Volume-tier diagnostics and aggregate forecast tracking](docs/figures/sku_error_and_forecast.png)

## Quickstart

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/) (on macOS, install `libomp` via Homebrew for LightGBM).

```bash
uv sync --frozen --extra dev
uv run retail-ml fetch --config configs/default.yaml
uv run retail-ml run --config configs/default.yaml
```

To run tests, lint, type checks, and the offline CI smoke pipeline (uses the synthetic fixture, no network required):

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy
uv run pytest --cov=retail_ml --cov-report=term-missing
uv run retail-ml run --config configs/ci_smoke.yaml --input tests/fixtures/synthetic_weekly.csv --no-figures
```

## Architecture

```text
configs/default.yaml           # Reproducible cohort, cost, model, and monitor settings
src/retail_ml/
  data/fetch.py                # UCI zip download, SHA-256 audit, hygiene, Monday weekly panel
  data/schemas.py              # Strict typed contracts (types, ranges, Mondays, unique keys)
  features/build.py            # Causal cohort selection, zero-filled grid, 36 features, purge rule
  models/predictors.py         # MA(4)+Normal, SKU Empirical Q, Ridge(log1p), LightGBM Quantile
  simulation/backtest.py       # Exact lost-sales (R, S) balance + lost-sales oracle lower bound
  evaluation.py                # Pinball loss, WAPE, empirical coverage, volume-tier breakdown
  monitoring.py                # Shadow-scoring replay and PSI feature drift monitor (JSON + MD)
  plots.py                     # Diagnostic PNG generation
  pipeline.py                  # Walk-forward CV orchestrator and sensitivity suite
  cli.py                       # `retail-ml {fetch,run,monitor}` entrypoint
.github/workflows/
  ci.yml                       # Ruff, mypy, pytest --cov, offline synthetic smoke run
  weekly_monitor.yml           # Scheduled Monday cron + manual shadow monitor with step summary
```

## Documentation

- [data/README.md](data/README.md) for dataset attribution, SHA-256 checksums, cleaning audit, and calendar edge cases
- [docs/problem_spec.md](docs/problem_spec.md) for exact `(R, S)` timing, Newsvendor cost math, and leakage-free protocol
- [docs/experiments.md](docs/experiments.md) for full real-data tables, sensitivity analysis, monitor replay, and failure modes
- [docs/model_card.md](docs/model_card.md) for model descriptions, feature list, and known limitations

## License and Attribution

- Code: [MIT License](LICENSE).
- Dataset: UCI Online Retail II, licensed under **CC BY 4.0** (Daqing Chen, Sai Laing Sain, and Kun Guo, 2012). Raw dataset files are excluded from version control and downloaded on demand by `retail-ml fetch`.
