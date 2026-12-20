# retail-demand-inventory-ml

[![CI](https://github.com/Blizzeq/retail-demand-inventory-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/Blizzeq/retail-demand-inventory-ml/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB.svg)](https://www.python.org/)
[![Managed with uv](https://img.shields.io/badge/managed%20with-uv-4B32C3.svg)](https://docs.astral.sh/uv/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Weekly SKU demand forecasting tied to an actual lost-sales `(R, S)` inventory simulator, tested on **UCI Online Retail II** (`CC BY 4.0`). You can also point it at any CSV with `sku,date,qty` to generate a reorder plan and an offline HTML report.

I built this because I wanted to check whether quantile LightGBM actually saves money in a warehouse simulation instead of just improving MAE on a random split. Turns out the answer is mostly yes, with a few genuinely weird surprises along the way.

## What happened when I actually simulated it

I expected the textbook Newsvendor rule `q* = b / (b + h)` to be the cost minimum for a quantile model. It wasn't. Across every cost ratio I tested (`b / h = 2, 4, 9`), ordering to a lower quantile beat `q*` for both LightGBM and a plain 4-week moving average (`MA(4) + Normal`). For LightGBM the best quantile sat `0.10` to `0.17` below `q*`; for `MA(4) + Normal` it sat `0.10` to `0.30` below `q*`. At `b / h = 4` (`q* = 0.80`), dropping LightGBM's order-up-to target to `q = 0.70` cut simulated cost from `2,467k` to `2,331k` (`-5.53%`). Makes sense in hindsight: with lost sales and weekly review, leftover stock sits there paying holding cost every single week, while a stockout happens once and disappears.

![Empirical cost-minimizing quantile vs single-period Newsvendor q*](docs/figures/newsvendor_vs_lost_sales.png)

Next I broke the 300 SKUs down into ABC-XYZ classes using only training-period data (cutoff `2011-05-23`). Smooth high-revenue `AX` items didn't benefit from LightGBM at all. There are only 5 `AX` SKUs in the cohort and `MA(4) + Normal` beat LightGBM on total cost (`52,425` vs `54,278`, `+3.5%` worse for ML). Most of LightGBM's wins came from variable and lumpy `AY`, `AZ`, `BY`, `BZ`, and `CY` items (`-10.5%` to `-15.6%`).

![ABC-XYZ cost delta heatmap](docs/figures/abc_xyz_heatmap.png)

The `CZ` cell looks funny at first glance: `-16.1%` lower total cost for LightGBM (`-64,589`), yet `MA(4) + Normal` tied or won on 26 of 44 SKUs (median SKU delta is literally `0.0`). Plotting all 300 SKUs explains why. Two outlier SKUs in `CZ` (`18007` at `+46.5k` saved and `84568` at `+15.1k` saved) account for `95.3%` of LightGBM's gain in that cell. Across the entire cohort, `MA(4) + Normal` still tied or beat LightGBM on **97 out of 300 SKUs (32.3%)**.

![Per-SKU savings distribution and cumulative concentration](docs/figures/sku_delta_distribution.png)

Here's what that looks like on two real SKUs from the 26-week backtest: `84879` (high-volume `AY` where LightGBM saved `13,706` with slightly better fill rate) next to `21212` (smooth `AX` where the simple moving average saved `3,242` with slightly better fill rate).

![Warehouse replay of two contrasting SKUs](docs/figures/sku_inventory_replay.png)

## Benchmark numbers (`L = 1`, `b / h = 4`, 26 weeks)

The cohort is the top 300 SKUs with at least 30 active weeks and 200 units sold before `2011-05-23`. Everything runs chronologically across 13 bi-weekly expanding-window refits (7,800 SKU-origin forecasts per model, 1,274,058 total units demanded). Rows whose target window would overlap the evaluation cutoff are dropped before fitting.

| Model | WAPE (P50) | Pinball (q*=0.80) | Coverage (q*=0.80) | Fill Rate | Total Cost | vs MA(4)+Normal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `oracle` (cost lower bound) | n/a | n/a | n/a | 98.70% | 361,661 | n/a |
| `lightgbm_quantile` | **46.98%** | **67.56** | **78.97%** | 81.98% | **2,456,173** | **-12.81%** |
| `sku_empirical_quantile` | 56.24% | 80.03 | 82.14% | 81.55% | 2,725,708 | -3.24% |
| `moving_avg_normal` | 53.88% | 73.29 | 74.86% | **82.54%** | 2,817,000 | baseline |
| `ridge_log_quantile` | 61.68% | 96.86 | 72.42% | 78.31% | 3,680,817 | +30.66% |

Notice how LightGBM actually saves money: it cuts holding cost by `389,577` and eats `+28,749` more in stockout penalty (`81.98%` fill rate vs `82.54%` for `MA(4)`). The linear `Ridge` model in `log1p` space with one global residual quantile got crushed (`+30.66%` cost) because variance scales unevenly across SKU volumes (`66.0%` coverage on high-volume SKUs vs `80.2%` on low-volume).

I also re-ran the full walk-forward for lead time `L = 2` (`H = 3` weeks, cohort re-selected at `2011-05-16`). LightGBM came out `14.51%` cheaper than `MA(4) + Normal` (`3,097,041` vs `3,622,622`).

LightGBM's quantiles track the diagonal reliability curve much closer than the normal approximation, and the weekly monitor picks up the Q4 demand shift (`roll_mean_4` PSI `0.0638`, still below the `0.10` warning line).

![Quantile calibration curve and Q4 feature drift](docs/figures/calibration_and_drift.png)

More charts (model comparison bars, `b / h` cost curves, and tier errors): [walkforward_metrics.png](docs/figures/walkforward_metrics.png), [inventory_cost_tradeoff.png](docs/figures/inventory_cost_tradeoff.png), and [sku_error_and_forecast.png](docs/figures/sku_error_and_forecast.png).

## Try it on your own CSV

If you just want to test it on your own order history, give it a CSV with `sku,date,qty`. You can optionally include `on_hand`, `in_transit`, and `unit_price`, or pass defaults via CLI flags (`--on-hand`, `--holding-cost`, `--stockout-cost`, `--lead-time`).

```csv
sku,date,qty,unit_price,on_hand,in_transit
MUG-WHT,2025-12-08,142,6.50,105,0
NEW-JAR,2025-12-08,21,11.50,7,20
```

There's a small synthetic sample at `examples/sample_orders.csv` (15 SKUs, 32 weeks, no downloads needed):

```bash
uv sync --frozen --extra dev
uv run retail-ml plan --input examples/sample_orders.csv --output reports/reorder_plan.csv
```

Short-history SKUs automatically fall back to `moving_avg_normal` instead of guessing with LightGBM:

| sku | abc_xyz | model_used | on_hand | in_transit | forecast_target_q | order_up_to_S | recommended_order_qty | note |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `MUG-WHT` | `AX` | `lightgbm_quantile` | 105.0 | 0.0 | 276.5 | 277 | 172 | `ml_quantile` |
| `TEA-TIN` | `AY` | `lightgbm_quantile` | 32.0 | 0.0 | 118.7 | 119 | 87 | `ml_quantile` |
| `NEW-JAR` | `CX` | `moving_avg_normal` | 7.0 | 20.0 | 57.0 | 58 | 31 | `cold_start (4w < 10w)` |
| `CANDLE-OAK` | `AX` | `lightgbm_quantile` | 144.0 | 48.0 | 155.9 | 156 | 0 | `ml_quantile` |

To inspect everything in a browser without any server or external CDNs (writes a single ~129 KB HTML file with search, ABC-XYZ filters, and sortable columns):

```bash
uv run retail-ml report --reports-dir reports --output reports/dashboard.html
```

## Reproducing the benchmark and running checks

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/). On macOS you'll also need `libomp` from Homebrew for LightGBM.

```bash
uv sync --frozen --extra dev
uv run retail-ml fetch --config configs/default.yaml
uv run retail-ml run --config configs/default.yaml
uv run retail-ml monitor --config configs/default.yaml
uv run retail-ml report --reports-dir reports --output reports/dashboard.html
```

Lint, type checks, tests, and the offline CI smoke run (uses `tests/fixtures/synthetic_weekly.csv`, no internet needed):

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy src tests
uv run pytest --cov=retail_ml --cov-report=term-missing
uv run retail-ml run --config configs/ci_smoke.yaml --input tests/fixtures/synthetic_weekly.csv --no-figures
```

## Where things live

- `src/retail_ml/` holds data loading/schemas, feature engineering, models, lost-sales simulation, ABC-XYZ scoring, PSI monitoring, the CSV planner (`planning.py`), HTML report builder (`report.py`), plotting, and the `retail-ml` CLI.
- `configs/` has `default.yaml` (UCI benchmark) and `ci_smoke.yaml` (fast offline CI config).
- `examples/sample_orders.csv` is the synthetic 15-SKU input for `retail-ml plan`.
- `.github/workflows/` runs CI (`ci.yml`) and a weekly Monday shadow monitor (`weekly_monitor.yml`).
- [data/README.md](data/README.md) covers the UCI checksums, duplicate/cancellation filtering, and Christmas shutdown weeks.
- [docs/problem_spec.md](docs/problem_spec.md) documents the `(R, S)` timing and leakage checks.
- [docs/experiments.md](docs/experiments.md) has the full tables, ABC-XYZ numbers, quantile sweep, and failure modes.
- [docs/model_card.md](docs/model_card.md) lists model specs, features, and limits (single UK wholesaler, uniform costs, no stockout censoring correction).

## License and data

Code and docs are MIT ([LICENSE](LICENSE)). The benchmark uses **UCI Online Retail II** under **CC BY 4.0** (Daqing Chen, Sai Laing Sain, and Kun Guo, 2012). Raw data files stay gitignored and are downloaded on demand by `retail-ml fetch`.
