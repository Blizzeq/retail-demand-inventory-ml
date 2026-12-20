"""Hand-calculated lost-sales (R, S) inventory simulation tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from retail_ml.simulation.backtest import _simulate_single_sku, run_backtest


def test_hand_calculated_lost_sales_balance() -> None:
    # R=1, L=1 -> order placed at end of week w arrives at start of week w+2.
    demands = np.array([10.0, 20.0, 5.0, 10.0], dtype=float)
    forecasts = np.array([25.0, 25.0, 25.0, 25.0], dtype=float)

    res = _simulate_single_sku(
        demands=demands,
        forecasts_by_origin=forecasts,
        initial_on_hand=15.0,
        review_period=1,
        lead_time=1,
        holding_cost=1.0,
        stockout_cost=4.0,
        is_oracle=False,
    )

    # w=0: avail=15, d=10 -> fulfilled=10, lost=0, end_oh=5, in_transit=0 -> order=20 (arrives w=2)
    # w=1: avail=5,  d=20 -> fulfilled=5,  lost=15, end_oh=0, in_transit=20 -> order=5 (arrives w=3)
    # w=2: avail=20, d=5  -> fulfilled=5, lost=0, end_oh=15, in_transit=5
    #      order=0 (arrival w=4 >= n_weeks)
    # w=3: avail=20, d=10 -> fulfilled=10, lost=0, end_oh=10, in_transit=0 -> order=0
    np.testing.assert_allclose(res["arrived"], [0.0, 0.0, 20.0, 5.0])
    np.testing.assert_allclose(res["fulfilled"], [10.0, 5.0, 5.0, 10.0])
    np.testing.assert_allclose(res["lost_sales"], [0.0, 15.0, 0.0, 0.0])
    np.testing.assert_allclose(res["on_hand_end"], [5.0, 0.0, 15.0, 10.0])
    np.testing.assert_allclose(res["order_qty"], [20.0, 5.0, 0.0, 0.0])
    np.testing.assert_allclose(res["holding_cost"], [5.0, 0.0, 15.0, 10.0])
    np.testing.assert_allclose(res["stockout_cost"], [0.0, 60.0, 0.0, 0.0])
    assert float(res["total_cost"].sum()) == 90.0


def test_oracle_never_exceeds_non_oracle_cost_including_spikes() -> None:
    weeks = pd.date_range("2024-01-01", periods=10, freq="W-MON")
    # Includes a massive unavoidable spike in week 1 where naive oracle would over-order.
    demands = [5.0, 200.0, 4.0, 6.0, 50.0, 3.0, 8.0, 5.0, 7.0, 4.0]
    dense = pd.DataFrame(
        {
            "stock_code": ["SKU1"] * len(weeks),
            "week_start": weeks,
            "quantity": demands,
            "revenue": [d * 10.0 for d in demands],
            "n_invoices": [1] * len(weeks),
            "n_customers": [1] * len(weeks),
            "avg_unit_price": [10.0] * len(weeks),
        }
    )

    eval_origins = list(weeks[:8])
    preds = pd.DataFrame(
        {
            "stock_code": ["SKU1"] * len(eval_origins) * 2,
            "origin_week": eval_origins * 2,
            "model": ["under"] * len(eval_origins) + ["over"] * len(eval_origins),
            "target_sum": [10.0] * len(eval_origins) * 2,
            "y_pred_p50": [5.0] * len(eval_origins) + [80.0] * len(eval_origins),
            "y_pred_target": [5.0] * len(eval_origins) + [120.0] * len(eval_origins),
            "y_pred_p90": [10.0] * len(eval_origins) + [160.0] * len(eval_origins),
        }
    )

    res = run_backtest(
        dense_panel=dense,
        predictions=preds,
        eval_origins=eval_origins,
        initial_inventory_by_sku={"SKU1": 10.0},
        review_period=1,
        lead_time=1,
        holding_cost=1.0,
        stockout_cost=4.0,
        include_oracle=True,
    )
    costs = res.summary.set_index("model")["total_cost"]
    assert costs["oracle"] <= costs["under"]
    assert costs["oracle"] <= costs["over"]
