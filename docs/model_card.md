# Model Card

## Intended Use

Portfolio and research tool for SKU-level probabilistic demand forecasting connected to a lost-sales periodic-review `(R, S)` inventory simulator, plus a lightweight BYO-CSV reorder planner (`retail-ml plan`) and offline HTML report (`retail-ml report`). Not intended for live ERP replenishment without supplier constraints, MOQ/case-pack rounding, promotion calendars, and stockout-censoring correction.

## Models Compared

| Model | Description |
| --- | --- |
| `moving_avg_normal` | Textbook heuristic `H * MA(4) + z(q) * sqrt(H) * STD(12)` assuming stationary normal errors |
| `sku_empirical_quantile` | Non-parametric SKU-level empirical quantile of purged historical `H`-week demand sums |
| `ridge_log_quantile` | `StandardScaler + Ridge` on `log1p(target_sum)` with residual quantiles calibrated on the last chronological 20% of unique training weeks |
| `lightgbm_quantile` | Gradient-boosted quantile regression (`objective="quantile"`) trained in `log1p(target_sum)` space across all cohort SKUs jointly |
| `oracle` | Perfect-foresight lost-sales cost lower bound (simulation benchmark only, never deployable) |

## Feature Set

36 causal features per `(stock_code, week_start)`:

- Demand lags: `qty_t`, lags `1, 2, 3, 4, 8, 12`
- Rolling distribution stats: mean, std (`4, 8, 12, 26`), median (`4`), empirical 80th percentile (`4, 8, 12`), EWM mean (`span=4`)
- Intermittency and velocity: nonzero demand rates (`8, 12`), trend ratio (`4 / 12`), CV (`12`), mean order size (`4`), active customer count (`4`)
- Price context: causal `avg_unit_price` and ratio vs 12-week rolling mean
- SKU lifecycle: causal `sku_age_weeks`, expanding mean and std
- Calendar for target week `t + 1`: week-of-year and month sin/cos encodings plus `is_q4`

## Key Limitations and Biases

1. **Demand censoring unobserved**: Transactions record fulfilled sales only, not historical stockouts. True demand may exceed observed sales during stockout periods.
2. **No promotional or macro features**: Wholesale bulk deals, holiday timing shifts, and marketing events are unobserved.
3. **Single retailer, 2-year window**: Online Retail II represents a UK non-store giftware wholesaler (`2009-12` to `2011-12`). Two Q4 peaks provide minimal year-over-year seasonality evidence, so Q4 ramp-up generalization is limited.
4. **Simplified cost model**: Uniform `h = 1.0`, `b = 4.0` across SKUs ignores unit price differences, storage cube, shelf life, MOQ, and order-fixed setup cost `K`.
5. **No post-hoc conformal recalibration**: Raw quantile forecasts can exhibit under-coverage during sudden seasonal spikes (tracked explicitly in the weekly monitor report).
