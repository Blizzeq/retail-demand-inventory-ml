# Experiment Results (UCI Online Retail II)

## Evaluation Setup

- Panel span: `2009-11-30` to `2011-11-28` (105 Monday calendar weeks; 103 observed plus 2 Christmas shutdown weeks zero-filled; partial final week `2011-12-05` dropped).
- Cohort: **300 SKUs** selected strictly using history `<= 2011-05-23` (`min_active_weeks = 30`, `min_total_units = 200`, top 300 by training-period unit volume).
- Walk-forward evaluation: **26 weekly origins** (`2011-05-23` to `2011-11-14`), expanding training window with strict target-window purge (`week_start + H weeks <= cutoff`), refitted every 2 weeks (13 refits), totaling **7,800** `(stock_code, origin_week)` scored predictions per model.
- Baseline replenishment parameters: `R = 1`, `L = 1` (`H = 2` weeks), `h = 1.0` per unit per week held, `b = 4.0` per unit lost, Newsvendor critical fractile `q* = 0.80`.
- Initial stock: `2.0` weeks of strictly pre-evaluation mean weekly demand (`week_start < 2011-05-23`), identical across all policies with zero initial pipeline.

## Out-of-Sample Forecast Metrics (`H = 2`, `q* = 0.80`)

| Model | MAE (P50) | WAPE (P50) | Bias (P50) | Pinball (P50) | Pinball (q*=0.80) | Pinball (P90) | Coverage (q*=0.80) | Coverage (P90) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lightgbm_quantile` | 142.82 | 46.98% | -54.50 | 71.41 | **67.56** | 51.70 | **78.97%** | 88.13% |
| `moving_avg_normal` | 163.77 | 53.88% | -10.23 | 81.89 | 73.29 | 56.49 | 74.86% | 81.54% |
| `sku_empirical_quantile` | 170.96 | 56.24% | -56.88 | 85.48 | 80.03 | 58.83 | 82.14% | 91.12% |
| `ridge_log_quantile` | 187.48 | 61.68% | -94.59 | 93.74 | 96.86 | 77.54 | 72.42% | 84.58% |

Relative to `moving_avg_normal`, `lightgbm_quantile` reduces Pinball Loss at `q* = 0.80` by **7.81%** (15.58% vs `sku_empirical_quantile`, 30.25% vs `ridge_log_quantile`) and lowers P50 WAPE by **6.89 pp**.

Note on the aggregate tracking plot (`docs/figures/sku_error_and_forecast.png`, right panel): the blue line sums each SKU's individual `q* = 0.80` quantile forecast rather than estimating a joint portfolio quantile, so it sits cleanly above realized total cohort demand while still delivering `78.97%` empirical coverage at the SKU level.

## Lost-Sales `(R, S)` Inventory Simulation (`L = 1`, `b / h = 4`)

Total cohort demand over the simulation window is **1,274,058 units**.

| Policy | Total Cost | Holding Cost | Stockout Cost | Fill Rate | Stockout Week Rate | Avg End On-Hand |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `oracle` (cost lower bound) | 361,661 | 295,360 | 66,301 | 98.70% | 0.81% | 35.2 |
| `lightgbm_quantile` | **2,456,173** | 1,537,784 | 918,388 | 81.98% | 15.18% | 183.1 |
| `sku_empirical_quantile` | 2,725,708 | 1,785,423 | 940,285 | 81.55% | 13.90% | 212.6 |
| `moving_avg_normal` | 2,817,000 | 1,927,361 | 889,639 | **82.54%** | 17.44% | 229.4 |
| `ridge_log_quantile` | 3,680,817 | 2,575,515 | 1,105,301 | 78.31% | 17.69% | 306.6 |

`lightgbm_quantile` lowers total cost by **12.81%** (-360,827) vs `moving_avg_normal` and **9.89%** (-269,536) vs `sku_empirical_quantile`. Decomposing the difference reveals **how** it wins: it cuts holding cost by **389,577** while incurring **+28,749** higher stockout cost (fill rate `81.98%` vs `82.54%`). Total cost remains **6.79x** the perfect-foresight oracle lower bound, reflecting genuine weekly demand volatility in wholesale giftware.

## Volume-Tier Breakdown (Pinball Loss at `q* = 0.80`)

Volume tiers are assigned strictly from training-window demand (`100` SKUs per tier, `2,600` eval rows each).

| Tier | `lightgbm_quantile` | `moving_avg_normal` | `sku_empirical_quantile` | `ridge_log_quantile` | LGB vs MA Delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| High volume | **106.06** (76.9% cov) | 113.54 (75.6% cov) | 126.58 (82.0% cov) | 165.36 (66.0% cov) | -6.58% |
| Mid volume | **57.34** (76.5% cov) | 63.88 (73.9% cov) | 65.10 (81.6% cov) | 74.45 (71.1% cov) | -10.23% |
| Low volume | **39.28** (83.5% cov) | 42.45 (75.0% cov) | 48.40 (82.8% cov) | 50.75 (80.2% cov) | -7.47% |

## Sensitivity Analysis

### Cost-Ratio Sweep (`L = 1`, fixed `q* = 0.80` policy plus matched `P90` at `b / h = 9`)

| Scenario | Policy | `oracle` | `lightgbm_quantile` | `sku_empirical_quantile` | `moving_avg_normal` | `ridge_log_quantile` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `b / h = 2` | `q = 0.80` | 328,510 | **1,996,979** | 2,255,565 | 2,372,180 | 3,128,166 |
| `b / h = 4` | `q = 0.80` | 361,661 | **2,456,173** | 2,725,708 | 2,817,000 | 3,680,817 |
| `b / h = 9` | `q = 0.80` | 444,537 | **3,604,158** | 3,901,065 | 3,929,048 | 5,062,443 |
| `b / h = 9` | `P90` | n/a | 3,648,280 | 4,194,708 | 3,989,379 | 6,311,994 |

At `b / h = 2`, LightGBM reduces cost by **15.82%** vs `moving_avg_normal`; at `b / h = 9` (with `q = 0.80`), by **8.27%**. Notably, at `b / h = 9`, switching from `q = 0.80` to the static Newsvendor-matched `P90` slightly **increases** LightGBM cost by **+44,123** (fill rate rises from `81.98%` to `87.65%`, stockout weeks drop from `15.18%` to `8.93%`, but carryover inventory pushes holding cost up sharply). That illustrates why single-period Newsvendor fractiles slightly over-order in multi-period lost-sales systems with carryover stock.

### Lead-Time Sweep (`b / h = 4`, re-trained end-to-end for `H = R + L`)

| Lead Time | Protection Window | `oracle` | `lightgbm_quantile` | `sku_empirical_quantile` | `moving_avg_normal` | `ridge_log_quantile` | LGB vs MA |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `L = 1` | `H = 2` weeks | 361,661 | **2,456,173** | 2,725,708 | 2,817,000 | 3,680,817 | -12.81% |
| `L = 2` | `H = 3` weeks | 445,591 | **3,097,041** | 3,513,734 | 3,622,622 | 4,815,108 | -14.51% |

## Honest Failure Modes and Where ML Does Not Win

1. **Simple heuristic still wins on ~1 in 3 SKUs**: At the SKU level (`L = 1`, `b / h = 4`), `lightgbm_quantile` achieves lower total cost than `moving_avg_normal` on **203 / 300 SKUs (67.67%)**, meaning the textbook `MA(4) + Normal` rule equals or beats ML on **97 / 300 SKUs (32.33%)**.
2. **Median under-prediction bias**: `lightgbm_quantile` shows `bias_p50 = -54.50` units vs `-10.23` for `moving_avg_normal`, typical of `log1p`-transformed skewed demand where conditional medians trail conditional means and sudden Q4 wholesale bulk orders lag behind.
3. **Global residual calibration fails on Ridge**: `ridge_log_quantile` performs substantially worse than both baselines (`96.86` pinball loss, `3.68M` cost). Applying one global homoscedastic residual quantile in `log1p` space severely under-covers high-volume SKUs (`66.0%` coverage vs `80.2%` on low-volume SKUs).
4. **Slightly lower fill rate than `moving_avg_normal`**: LightGBM's cost win comes from cutting excess inventory (`183.1` vs `229.4` avg ending units), not from maximizing service level (`81.98%` vs `82.54%` fill rate).

## Weekly Monitor Replay Snapshot

Running `retail-ml monitor` chronologically on the final 8-week Q4 ramp (`2011-10-10` to `2011-11-28`) against the preceding 12-week reference (`2011-07-18` to `2011-10-03`):

- Overall status: `OK`
- `pinball_target`: `62.99` (earlier eval) to `77.85` (current Q4 ramp), reflecting higher seasonal demand volume
- `coverage_target`: `0.7941` (earlier eval) to `0.7800` (current), gap `0.0200` (tolerance `0.08`)
- Max feature PSI: `0.0638` on `roll_mean_4` (mean shifted from `143.6` to `176.4` units; warn threshold `0.10`, alert `0.25`)
