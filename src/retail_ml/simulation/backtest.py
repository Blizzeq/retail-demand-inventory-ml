"""Exact lost-sales periodic-review (R, S) inventory simulation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SimulationResult:
    summary: pd.DataFrame
    weekly_ledger: pd.DataFrame
    sku_summary: pd.DataFrame


def _simulate_single_sku(
    demands: np.ndarray,
    forecasts_by_origin: np.ndarray,
    initial_on_hand: float,
    review_period: int,
    lead_time: int,
    holding_cost: float,
    stockout_cost: float,
    is_oracle: bool = False,
) -> dict[str, np.ndarray]:
    """Run exact lost-sales (R, S) balance for one SKU over T weeks.

    At week w:
    - Start of week: scheduled order pipeline[w] arrives.
    - Demand d[w] is served from available = on_hand + arrived; excess is lost.
    - End of week w: holding cost applies to end_on_hand; stockout cost to lost_sales.
    - End of week w (if w % R == 0): place order arriving at start of w + lead_time + 1.
    """
    n_weeks = len(demands)
    protection_window = review_period + lead_time
    pipeline = np.zeros(n_weeks + lead_time + review_period + 2, dtype=float)

    on_hand_start = np.zeros(n_weeks, dtype=float)
    arrived_arr = np.zeros(n_weeks, dtype=float)
    fulfilled_arr = np.zeros(n_weeks, dtype=float)
    lost_sales_arr = np.zeros(n_weeks, dtype=float)
    on_hand_end = np.zeros(n_weeks, dtype=float)
    order_qty_arr = np.zeros(n_weeks, dtype=float)
    in_transit_arr = np.zeros(n_weeks, dtype=float)
    hold_cost_arr = np.zeros(n_weeks, dtype=float)
    stock_cost_arr = np.zeros(n_weeks, dtype=float)

    on_hand = float(max(0.0, initial_on_hand))

    for w in range(n_weeks):
        arrived = pipeline[w]
        on_hand_start[w] = on_hand
        arrived_arr[w] = arrived
        available = on_hand + arrived

        d = float(max(0.0, demands[w]))
        fulfilled = min(available, d)
        lost = max(0.0, d - available)
        end_oh = available - fulfilled

        fulfilled_arr[w] = fulfilled
        lost_sales_arr[w] = lost
        on_hand_end[w] = end_oh
        hold_cost_arr[w] = holding_cost * end_oh
        stock_cost_arr[w] = stockout_cost * lost

        in_transit = float(pipeline[w + 1 : w + lead_time + 1].sum())
        in_transit_arr[w] = in_transit

        order_qty = 0.0
        if w % review_period == 0:
            arrival_week = w + lead_time + 1
            if arrival_week < n_weeks:
                if is_oracle:
                    # Simulate forward through w + lead_time under lost sales so unavoidable
                    # lead-time stockouts do not cause excess phantom arrivals at arrival_week.
                    proj_oh = end_oh
                    for k in range(w + 1, arrival_week):
                        proj_avail = proj_oh + pipeline[k]
                        proj_d = float(max(0.0, demands[k]))
                        proj_oh = max(0.0, proj_avail - proj_d)
                    cover_end = min(n_weeks, w + protection_window + 1)
                    needed_after_arrival = float(demands[arrival_week:cover_end].sum())
                    order_qty = max(0.0, needed_after_arrival - proj_oh)
                else:
                    order_up_to = float(max(0.0, forecasts_by_origin[w]))
                    inv_position = end_oh + in_transit
                    order_qty = max(0.0, order_up_to - inv_position)

                pipeline[arrival_week] += order_qty

        order_qty_arr[w] = order_qty
        on_hand = end_oh

    return {
        "on_hand_start": on_hand_start,
        "arrived": arrived_arr,
        "demand": demands.astype(float),
        "fulfilled": fulfilled_arr,
        "lost_sales": lost_sales_arr,
        "on_hand_end": on_hand_end,
        "in_transit_end": in_transit_arr,
        "order_qty": order_qty_arr,
        "holding_cost": hold_cost_arr,
        "stockout_cost": stock_cost_arr,
        "total_cost": hold_cost_arr + stock_cost_arr,
    }


def run_backtest(
    dense_panel: pd.DataFrame,
    predictions: pd.DataFrame,
    eval_origins: list[pd.Timestamp],
    initial_inventory_by_sku: dict[str, float],
    review_period: int,
    lead_time: int,
    holding_cost: float,
    stockout_cost: float,
    policy_column: str = "y_pred_target",
    include_oracle: bool = True,
) -> SimulationResult:
    """Simulate lost-sales (R, S) policies across all SKUs and models.

    Simulation starts at the first origin week w_0 and runs through
    last_origin + lead_time + 1 (or max available week in dense_panel) so every
    order placed inside the evaluation origins arrives and is evaluated.
    """
    origins = sorted(pd.Timestamp(w).normalize() for w in eval_origins)
    first_week = origins[0]
    last_sim_week = min(
        dense_panel["week_start"].max(),
        origins[-1] + pd.Timedelta(days=7 * (lead_time + review_period)),
    )
    sim_weeks = pd.date_range(first_week, last_sim_week, freq="W-MON")
    n_weeks = len(sim_weeks)

    skus = sorted(predictions["stock_code"].unique().tolist())
    panel_sub = dense_panel.loc[
        dense_panel["stock_code"].isin(skus) & dense_panel["week_start"].isin(sim_weeks)
    ]
    demand_lookup = panel_sub.pivot(index="stock_code", columns="week_start", values="quantity")
    demand_lookup = demand_lookup.reindex(index=skus, columns=sim_weeks, fill_value=0.0)

    models = sorted(predictions["model"].unique().tolist())
    if include_oracle:
        models.append("oracle")

    ledgers: list[pd.DataFrame] = []
    for model_name in models:
        is_oracle = model_name == "oracle"
        if not is_oracle:
            pred_sub = predictions.loc[predictions["model"] == model_name]
            pred_lookup = pred_sub.pivot(
                index="stock_code", columns="origin_week", values=policy_column
            ).reindex(index=skus, columns=sim_weeks)
            # Forward-fill last forecast for trailing settlement weeks after final origin.
            pred_lookup = pred_lookup.ffill(axis=1).fillna(0.0)
        else:
            pred_lookup = None

        for sku in skus:
            demands = demand_lookup.loc[sku].to_numpy(dtype=float)
            fc = (
                np.zeros(n_weeks, dtype=float)
                if is_oracle or pred_lookup is None
                else pred_lookup.loc[sku].to_numpy(dtype=float)
            )
            init_oh = float(initial_inventory_by_sku.get(sku, 0.0))
            res = _simulate_single_sku(
                demands=demands,
                forecasts_by_origin=fc,
                initial_on_hand=init_oh,
                review_period=review_period,
                lead_time=lead_time,
                holding_cost=holding_cost,
                stockout_cost=stockout_cost,
                is_oracle=is_oracle,
            )
            ledgers.append(
                pd.DataFrame(
                    {
                        "model": model_name,
                        "stock_code": sku,
                        "week_start": sim_weeks,
                        **res,
                    }
                )
            )

    weekly_ledger = pd.concat(ledgers, ignore_index=True)

    def _agg_metrics(grp: pd.DataFrame) -> pd.Series:
        total_demand = float(grp["demand"].sum())
        fulfilled = float(grp["fulfilled"].sum())
        lost = float(grp["lost_sales"].sum())
        stockout_weeks = int((grp["lost_sales"] > 1e-9).sum())
        hold = float(grp["holding_cost"].sum())
        stock = float(grp["stockout_cost"].sum())
        total = hold + stock
        fill_rate = fulfilled / total_demand if total_demand > 0 else 1.0
        stockout_rate = stockout_weeks / len(grp) if len(grp) > 0 else 0.0
        return pd.Series(
            {
                "total_demand": total_demand,
                "fulfilled_units": fulfilled,
                "lost_sales_units": lost,
                "fill_rate": fill_rate,
                "stockout_week_rate": stockout_rate,
                "avg_on_hand_end": float(grp["on_hand_end"].mean()),
                "holding_cost": hold,
                "stockout_cost": stock,
                "total_cost": total,
            }
        )

    summary = (
        weekly_ledger.groupby("model", sort=False)[
            ["demand", "fulfilled", "lost_sales", "on_hand_end", "holding_cost", "stockout_cost"]
        ]
        .apply(_agg_metrics)
        .reset_index()
        .sort_values("total_cost")
        .reset_index(drop=True)
    )

    sku_summary = (
        weekly_ledger.groupby(["model", "stock_code"], sort=False)[
            ["demand", "fulfilled", "lost_sales", "on_hand_end", "holding_cost", "stockout_cost"]
        ]
        .apply(_agg_metrics)
        .reset_index()
    )

    return SimulationResult(summary=summary, weekly_ledger=weekly_ledger, sku_summary=sku_summary)
