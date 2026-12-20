# Experiment Results (UCI Online Retail II, `v1.0.0`)

## Evaluation Setup

- Panel span `2009-11-30` to `2011-11-28` (105 Monday calendar weeks; 103 observed plus 2 Christmas shutdown weeks zero-filled; partial final week `2011-12-05` dropped).
- Cohort for `L = 1` contains **300 SKUs** selected strictly using history `<= 2011-05-23` (`min_active_weeks = 30`, `min_total_units = 200`, top 300 by training-period unit volume). For `L = 2`, the cohort is re-selected strictly at `2011-05-16`.
- Walk-forward evaluation covers **26 weekly origins** (`2011-05-23` to `2011-11-14` for `L = 1`), expanding training window with strict target-window purge (`week_start + H weeks <= cutoff`), refitted every 2 weeks (13 refits), totaling **7,800** `(stock_code, origin_week)` scored predictions per model.
- Baseline replenishment parameters use `R = 1`, `L = 1` (`H = 2` weeks), `h = 1.0` per unit per week held, `b = 4.0` per unit lost, Newsvendor critical fractile `q* = 0.80`.
- Initial stock is `2.0` weeks of strictly pre-evaluation mean weekly demand (`week_start < eval_first_origin`), identical across all policies with zero initial pipeline.

## Out-of-Sample Forecast Metrics (`H = 2`, `q* = 0.80`)

| Model | MAE (P50) | WAPE (P50) | Bias (P50) | Pinball (P50) | Pinball (q*=0.80) | Pinball (P90) | Coverage (q*=0.80) | Coverage (P90) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lightgbm_quantile` | 142.82 | 46.98% | -54.50 | 71.41 | **67.56** | 51.70 | **78.97%** | 88.13% |
| `moving_avg_normal` | 163.77 | 53.88% | -10.23 | 81.89 | 73.29 | 56.49 | 74.86% | 81.54% |
| `sku_empirical_quantile` | 170.96 | 56.24% | -56.88 | 85.48 | 80.03 | 58.83 | 82.14% | 91.12% |
| `ridge_log_quantile` | 187.48 | 61.68% | -94.59 | 93.74 | 96.86 | 77.54 | 72.42% | 84.58% |

Relative to `moving_avg_normal`, `lightgbm_quantile` reduces Pinball Loss at `q* = 0.80` by **7.81%** (15.58% vs `sku_empirical_quantile`, 30.25% vs `ridge_log_quantile`) and lowers P50 WAPE by **6.89 pp**.

Note on the aggregate tracking plot (`docs/figures/sku_error_and_forecast.png`, right panel). The blue line sums each SKU's individual `q* = 0.80` quantile forecast rather than estimating a joint portfolio quantile, so it sits above realized total cohort demand while still delivering `78.97%` empirical coverage at the SKU level.

## Lost-Sales `(R, S)` Inventory Simulation (`L = 1`, `b / h = 4`)

Total cohort demand over the simulation window is **1,274,058 units**.

| Policy | Total Cost | Holding Cost | Stockout Cost | Fill Rate | Stockout Week Rate | Avg End On-Hand |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `oracle` (cost lower bound) | 361,661 | 295,360 | 66,301 | 98.70% | 0.81% | 35.2 |
| `lightgbm_quantile` | **2,456,173** | 1,537,784 | 918,388 | 81.98% | 15.18% | 183.1 |
| `sku_empirical_quantile` | 2,725,708 | 1,785,423 | 940,285 | 81.55% | 13.90% | 212.6 |
| `moving_avg_normal` | 2,817,000 | 1,927,361 | 889,639 | **82.54%** | 17.44% | 229.4 |
| `ridge_log_quantile` | 3,680,817 | 2,575,515 | 1,105,301 | 78.31% | 17.69% | 306.6 |

`lightgbm_quantile` lowers total cost by **12.81%** (-360,827) vs `moving_avg_normal` and **9.89%** (-269,536) vs `sku_empirical_quantile`. It cuts holding cost by **389,577** while incurring **+28,749** higher stockout cost (fill rate `81.98%` vs `82.54%`). Total cost remains **6.79x** the perfect-foresight oracle lower bound.

## Causal ABC-XYZ Segment Breakdown (`L = 1`, `b / h = 4`)

ABC classes use cumulative training-period revenue share (`A <= 80%`, `B <= 95%`, `C > 95%`). XYZ classes use weekly demand coefficient of variation over each SKU's active dense grid up to `2011-05-23` (`X < 0.50`, `Y` in `[0.50, 1.00]`, `Z > 1.00`).

| Class | SKUs | LGB WAPE | MA WAPE | LGB Pinball | MA Pinball | Pinball Delta | LGB Cost | MA Cost | Cost Delta | LGB Win Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `AX` | 5 | 36.79% | 39.33% | 81.25 | 82.52 | -1.55% | 54,278 | **52,425** | **+3.53%** | 40.0% |
| `AY` | 86 | 39.39% | 44.95% | 77.13 | 86.23 | -10.56% | **782,264** | 895,173 | -12.61% | 76.7% |
| `AZ` | 51 | 49.81% | 55.27% | 87.63 | 91.31 | -4.03% | **506,700** | 572,183 | -11.44% | 72.5% |
| `BY` | 44 | 46.95% | 54.51% | 45.97 | 49.36 | -6.86% | **249,313** | 278,708 | -10.55% | 70.5% |
| `BZ` | 41 | 60.15% | 72.09% | 70.27 | 76.08 | -7.64% | **360,018** | 426,398 | -15.57% | 63.4% |
| `CY` | 29 | 47.74% | 56.17% | 48.68 | 57.44 | -15.25% | **165,888** | 189,812 | -12.60% | 79.3% |
| `CZ` | 44 | 67.96% | 78.64% | 55.56 | 57.81 | -3.91% | **337,711** | 402,300 | -16.05% | 40.9% |

No cohort SKU fell into `BX` or `CX`. On smooth high-revenue `AX` items, `MA(4) + Normal` wins on total cost (`-3.5%` lower than LightGBM). On intermittent `CZ` items, LightGBM saves `-16.05%` aggregate cost even though `MA(4) + Normal` wins on 26 of 44 individual SKUs.

## Empirical Policy Quantile Sweep vs Newsvendor `q* = b / (b + h)`

To test whether the single-period Newsvendor fractile `q* = b / (b + h)` minimizes cost under multi-period lost sales (`R = 1`, `L = 1`), we sweep policy quantiles `[0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]` across `b / h` in `{2, 4, 9}`.

| Cost Ratio | Newsvendor `q*` | Model | Best Empirical `q` | Cost at Best `q` | Cost at Nearest `q*` | Savings vs `q*` | Fill at Best `q` |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `b / h = 2` | 0.67 | `lightgbm_quantile` | **0.50** | 1,583,329 | 1,730,059 (`q=0.70`) | **-8.48%** | 66.77% |
| `b / h = 2` | 0.67 | `moving_avg_normal` | **0.50** | 1,862,373 | 2,134,867 (`q=0.70`) | -12.76% | 71.39% |
| `b / h = 4` | 0.80 | `lightgbm_quantile` | **0.70** | 2,330,753 | 2,467,181 (`q=0.80`) | **-5.53%** | 76.43% |
| `b / h = 4` | 0.80 | `moving_avg_normal` | **0.50** | 2,591,278 | 2,817,000 (`q=0.80`) | -8.01% | 71.39% |
| `b / h = 9` | 0.90 | `lightgbm_quantile` | **0.80** | 3,597,092 | 3,669,952 (`q=0.90`) | **-1.99%** | 82.26% |
| `b / h = 9` | 0.90 | `moving_avg_normal` | **0.80** | 3,929,048 | 3,989,379 (`q=0.90`) | -1.51% | 82.54% |

Note that at `b / h = 4`, the 8-quantile LightGBM sweep reports `2,467,181` at `q = 0.80` versus `2,456,173` in the 3-quantile benchmark table (`0.45%` difference from monotonic non-crossing clamping across the denser quantile grid). Across all three ratios and both models, the empirical optimum stays below single-period `q*` because unsold inventory carries over and pays `h` every week while lost sales never accumulate.

## Volume-Tier Breakdown (Pinball Loss at `q* = 0.80`)

| Tier | `lightgbm_quantile` | `moving_avg_normal` | `sku_empirical_quantile` | `ridge_log_quantile` | LGB vs MA Delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| High volume | **106.06** (76.9% cov) | 113.54 (75.6% cov) | 126.58 (82.0% cov) | 165.36 (66.0% cov) | -6.58% |
| Mid volume | **57.34** (76.5% cov) | 63.88 (73.9% cov) | 65.10 (81.6% cov) | 74.45 (71.1% cov) | -10.23% |
| Low volume | **39.28** (83.5% cov) | 42.45 (75.0% cov) | 48.40 (82.8% cov) | 50.75 (80.2% cov) | -7.47% |

## Lead-Time Sensitivity (`b / h = 4`, independent cohort cutoff per `L`)

| Lead Time | Cohort Cutoff | Protection Window | `oracle` | `lightgbm_quantile` | `sku_empirical_quantile` | `moving_avg_normal` | `ridge_log_quantile` | LGB vs MA |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `L = 1` | `2011-05-23` | `H = 2` weeks | 361,661 | **2,456,173** | 2,725,708 | 2,817,000 | 3,680,817 | -12.81% |
| `L = 2` | `2011-05-16` | `H = 3` weeks | 445,591 | **3,097,041** | 3,513,734 | 3,622,622 | 4,815,108 | -14.51% |

## Honest Failure Modes

1. **Simple heuristic still wins on ~1 in 3 SKUs.** At the SKU level (`L = 1`, `b / h = 4`), `lightgbm_quantile` beats `moving_avg_normal` on **203 / 300 SKUs (67.67%)**, leaving **97 / 300 SKUs (32.33%)** where `MA(4) + Normal` ties or wins (notably `AX` and `CZ`). In `CZ` (44 SKUs), median SKU cost delta is `0.0` and two SKUs (`18007` at `-46,476` and `84568` at `-15,105`) drive `61,581 / 64,589` (`95.3%`) of LightGBM's aggregate `CZ` savings.
2. **Median under-prediction bias.** `lightgbm_quantile` has `bias_p50 = -54.50` units vs `-10.23` for `moving_avg_normal`, reflecting right-skewed demand in `log1p` space and sudden Q4 wholesale bulk orders.
3. **Global residual calibration fails on Ridge.** Applying one homoscedastic residual quantile in `log1p` space severely under-covers high-volume SKUs (`66.0%` coverage vs `80.2%` on low-volume SKUs), pushing cost `+30.66%` above `MA(4) + Normal`.
4. **Lower fill rate than `moving_avg_normal`.** LightGBM wins on cost by reducing ending inventory (`183.1` vs `229.4` units), not by achieving higher fill rate (`81.98%` vs `82.54%`).

## Weekly Monitor Replay Snapshot

Running `retail-ml monitor` chronologically on the final 8-week Q4 ramp (`2011-10-10` to `2011-11-28`) against the preceding 12-week reference (`2011-07-18` to `2011-10-03`):

- Overall status `OK`
- `pinball_target` moved from `62.99` (earlier eval) to `77.85` (Q4 ramp)
- `coverage_target` moved from `0.7941` to `0.7800` (gap `0.0200`, tolerance `0.08`)
- Max feature PSI `0.0638` on `roll_mean_4` (`143.6` to `176.4` units; warn `0.10`, alert `0.25`)
