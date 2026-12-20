# Problem Specification and Decision Timing

## Business Decision

Each SKU is replenished under a **periodic-review order-up-to `(R, S)` inventory policy with lost sales**:

- Review period `R = 1` week.
- Lead time `L = 1` week in the baseline configuration (sensitivity sweep tests `L = 2` weeks).
- Protection window `H = R + L` weeks (`H = 2` for `L = 1`, `H = 3` for `L = 2`).

At the end of week `t`, the planner observes realized demand up to and including week `t`, computes the inventory position `IP_t = on_hand_end_t + in_transit_t`, sets order-up-to level `S_t = y_hat_q*(t)`, and places order:

```text
order_qty_t = max(0, S_t - IP_t)
```

An order placed at the end of week `t` arrives at the **start of week `t + L + 1`** (`t + 2` for `L = 1`, `t + 3` for `L = 2`). Unmet demand is lost (no backorders).

## Target and Cost Alignment

The forecasting target at origin week `t` is cumulative protection-window demand:

```text
target_sum_t = sum_{k=1}^{H} quantity_{t+k}
```

Costs are defined in consistent unit terms:

- Holding cost `h = 1.0` per unit held in ending inventory per week.
- Stockout penalty `b = 4.0` per unit of lost sales.

Under the single-period Newsvendor approximation, the optimal critical fractile balancing overage (`h`) and underage (`b`) costs is:

```text
q* = b / (b + h) = 4.0 / (4.0 + 1.0) = 0.80
```

We forecast quantiles `[0.50, 0.80, 0.90]` across all models. Sensitivity analysis checks robustness of the `q* = 0.80` policy across `b / h` in `{2, 4, 9}`, evaluates the matched `P90` forecast at `b / h = 9`, and re-trains end-to-end for `L = 2` (`H = 3`).

## Leakage-Free Protocol

1. **Cohort selection (no survivorship bias)**: SKUs are selected using **only** history on or before the first evaluation origin `t_0` (`min_active_weeks = 30`, `min_total_units = 200`, top `max_skus = 300` by training-period volume).
2. **Causal features**: Every feature at row `t` depends solely on weeks `<= t`. Calendar encodings describe target week `t + 1`, which is deterministically known at decision time `t`. Price forward-fill runs causally within each SKU.
3. **Strict target purge**: When refitting at origin `cutoff`, a training row is retained if and only if `week_start + H weeks <= cutoff`. Rows whose target window overlaps the evaluation period are excluded.
4. **Identical initial inventory**: All policies begin week `t_0` with the same starting stock per SKU (`2.0` weeks of strictly pre-evaluation mean weekly demand, computed over `week_start < t_0`) and zero initial pipeline.
5. **Chronological walk-forward CV**: Expanding window over the final 26 eligible decision origins, refitting every 2 weeks (13 chronological refits for `L = 1`).
6. **Lost-sales oracle bound**: The oracle benchmark uses exact forward simulation through `t + L` under lost sales before ordering, avoiding phantom over-ordering after unavoidable lead-time spikes.

## Verification

Unit tests enforce these invariants directly:

- `tests/test_schemas.py` enforces column, type, non-negativity, Monday alignment, and key uniqueness contracts.
- `tests/test_leakage.py` mutates all future rows `week_start > t` and asserts bit-identical feature matrices for `week_start <= t`, verifies strict purge boundaries across all walk-forward splits, and proves cohort selection ignores future volume spikes.
- `tests/test_backtest.py` checks hand-calculated lost-sales balance equations and confirms `oracle_cost <= non_oracle_cost` even with large unavoidable demand spikes.
