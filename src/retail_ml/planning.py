"""Bring-your-own-CSV reorder planner using LightGBM quantiles with cold-start fallback."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import pandas as pd

from retail_ml.evaluation import assign_abc_xyz
from retail_ml.features.build import (
    FEATURE_COLUMNS,
    build_dense_panel,
    build_features,
    purged_train_mask,
)
from retail_ml.models.predictors import LightGBMQuantileModel, MovingAvgNormalBaseline

logger = logging.getLogger(__name__)

REQUIRED_INPUT_COLUMNS = ("sku", "date", "qty")


class PlanningInputError(ValueError):
    """Raised when a user-supplied orders CSV fails validation."""


def load_user_orders_csv(
    path: Path,
    default_on_hand: float = 0.0,
    default_in_transit: float = 0.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate and aggregate a user CSV (`sku,date,qty[,on_hand,in_transit,unit_price]`).

    Returns `(weekly_panel, sku_state)` where `weekly_panel` matches the internal
    Monday-aligned weekly schema and `sku_state` holds latest on_hand/in_transit per SKU.
    """
    if not path.exists():
        raise PlanningInputError(f"Input CSV not found: {path}")

    try:
        raw = pd.read_csv(path)
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise PlanningInputError(f"Could not read CSV '{path}': {exc}") from exc

    if raw.empty:
        raise PlanningInputError(f"Input CSV '{path}' has no rows.")

    col_map = {str(c).strip().lower(): str(c) for c in raw.columns}
    missing = [c for c in REQUIRED_INPUT_COLUMNS if c not in col_map]
    if missing:
        found = ", ".join(str(c) for c in raw.columns)
        raise PlanningInputError(
            f"Missing required column(s): {', '.join(missing)}. "
            f"Expected at least sku,date,qty. Found: {found}"
        )

    df = pd.DataFrame(
        {
            "stock_code": raw[col_map["sku"]].astype(str).str.strip().str.upper(),
            "date": pd.to_datetime(raw[col_map["date"]], errors="coerce"),
            "quantity": pd.to_numeric(raw[col_map["qty"]], errors="coerce"),
        }
    )

    if (df["stock_code"] == "").any() or raw[col_map["sku"]].isna().any():
        raise PlanningInputError("Column 'sku' contains blank or null values.")
    if df["date"].isna().any():
        bad_idx = int(df.index[df["date"].isna()][0]) + 2
        raise PlanningInputError(f"Invalid date value near CSV line {bad_idx}.")
    if df["quantity"].isna().any():
        bad_idx = int(df.index[df["quantity"].isna()][0]) + 2
        raise PlanningInputError(f"Non-numeric qty value near CSV line {bad_idx}.")
    if (df["quantity"] < 0).any():
        raise PlanningInputError(
            "Column 'qty' contains negative values. Filter returns/cancellations before planning."
        )

    if "unit_price" in col_map:
        price = pd.to_numeric(raw[col_map["unit_price"]], errors="coerce")
        if price.isna().any() or (price < 0).any():
            raise PlanningInputError("Column 'unit_price' must contain non-negative numbers.")
        df["unit_price"] = price.astype(float)
    else:
        df["unit_price"] = 1.0

    if "on_hand" in col_map:
        oh = pd.to_numeric(raw[col_map["on_hand"]], errors="coerce")
        if oh.isna().any() or (oh < 0).any():
            raise PlanningInputError("Column 'on_hand' must contain non-negative numbers.")
        df["on_hand"] = oh.astype(float)
    else:
        df["on_hand"] = float(max(0.0, default_on_hand))

    if "in_transit" in col_map:
        it = pd.to_numeric(raw[col_map["in_transit"]], errors="coerce")
        if it.isna().any() or (it < 0).any():
            raise PlanningInputError("Column 'in_transit' must contain non-negative numbers.")
        df["in_transit"] = it.astype(float)
    else:
        df["in_transit"] = float(max(0.0, default_in_transit))

    # Extract latest inventory snapshot per SKU (by transaction date).
    latest = df.sort_values("date").groupby("stock_code", as_index=False).last()
    sku_state = latest[["stock_code", "on_hand", "in_transit"]].copy()

    df["norm_date"] = df["date"].dt.normalize()
    df["week_start"] = df["norm_date"] - pd.to_timedelta(df["norm_date"].dt.day_of_week, unit="D")
    df["revenue"] = df["quantity"] * df["unit_price"]

    weekly = df.groupby(["stock_code", "week_start"], as_index=False).agg(
        quantity=("quantity", "sum"),
        revenue=("revenue", "sum"),
        n_invoices=("date", "count"),
        n_customers=("stock_code", "count"),
    )
    weekly["avg_unit_price"] = 0.0
    pos = weekly["quantity"] > 0
    weekly.loc[pos, "avg_unit_price"] = weekly.loc[pos, "revenue"] / weekly.loc[pos, "quantity"]
    return weekly, sku_state


def generate_reorder_plan(
    input_csv: Path,
    output_csv: Path | None = None,
    holding_cost: float = 1.0,
    stockout_cost: float = 4.0,
    review_period: int = 1,
    lead_time: int = 1,
    default_on_hand: float = 0.0,
    default_in_transit: float = 0.0,
    min_history_weeks_ml: int = 10,
    lgb_params: dict[str, Any] | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Produce a SKU-level reorder plan from a user CSV (`sku,date,qty`).

    Uses LightGBM quantile regression on SKUs with at least `min_history_weeks_ml`
    weeks since first observation (and enough global purged training rows), and
    explicitly falls back to `moving_avg_normal` for cold-start or short-history SKUs.
    """
    if holding_cost <= 0 or stockout_cost <= 0:
        raise PlanningInputError("holding_cost and stockout_cost must be strictly positive.")
    if review_period < 1 or lead_time < 0:
        raise PlanningInputError("review_period must be >= 1 and lead_time must be >= 0.")

    weekly, sku_state = load_user_orders_csv(
        input_csv,
        default_on_hand=default_on_hand,
        default_in_transit=default_in_transit,
    )
    skus = sorted(weekly["stock_code"].unique().tolist())
    min_week = weekly["week_start"].min()
    max_week = weekly["week_start"].max()
    pw = review_period + lead_time
    q_star = stockout_cost / (stockout_cost + holding_cost)
    quantiles = tuple(sorted({0.50, round(q_star, 4), 0.90}))

    dense = build_dense_panel(weekly, skus, min_week=min_week, max_week=max_week)
    feats = build_features(dense, protection_window=pw)

    abc_xyz = assign_abc_xyz(dense, skus, train_end_week=max_week)
    abc_map = abc_xyz.set_index("stock_code")["abc_xyz"].to_dict()

    # Count observed span (weeks since first sale up to max_week) per SKU.
    sku_span = {}
    for code in skus:
        sub = weekly.loc[weekly["stock_code"] == code]
        first_w = sub["week_start"].min()
        span_weeks = int(((max_week - first_w).days // 7) + 1)
        sku_span[code] = span_weeks

    latest_rows = feats.loc[feats["week_start"] == max_week].sort_values("stock_code").copy()
    latest_rows = latest_rows.reset_index(drop=True)

    # Purged training set from history ending on or before max_week.
    train_mask = purged_train_mask(feats, max_week, protection_window=pw)
    train_df = feats.loc[train_mask].copy()
    ml_eligible_skus = {c for c, span in sku_span.items() if span >= min_history_weeks_ml}
    ml_train = train_df.loc[train_df["stock_code"].isin(ml_eligible_skus)]

    ma_model = MovingAvgNormalBaseline(protection_window=pw, quantiles=quantiles)
    ma_preds = ma_model.predict(latest_rows, FEATURE_COLUMNS)

    lgb_preds: dict[float, Any] | None = None
    min_global_rows = 80
    if len(ml_train) >= min_global_rows and ml_eligible_skus:
        params = dict(
            lgb_params
            or {
                "n_estimators": 120,
                "learning_rate": 0.05,
                "num_leaves": 15,
                "min_child_samples": 10,
                "subsample": 0.85,
                "subsample_freq": 1,
                "colsample_bytree": 0.85,
                "n_jobs": 1,
            }
        )
        lgb_model = LightGBMQuantileModel(quantiles=quantiles, params=params, seed=seed)
        lgb_model.fit(ml_train, FEATURE_COLUMNS)
        lgb_preds = lgb_model.predict(latest_rows, FEATURE_COLUMNS)
    else:
        logger.info(
            "Insufficient purged training history (%d rows); using moving_avg_normal for all SKUs.",
            len(ml_train),
        )

    state_map = sku_state.set_index("stock_code").to_dict(orient="index")
    q_key = round(q_star, 4)

    rows = []
    for i, row in latest_rows.iterrows():
        idx = int(i) if isinstance(i, (int, float)) else 0
        code = str(row["stock_code"])
        span_w = sku_span[code]
        use_ml = lgb_preds is not None and code in ml_eligible_skus

        if use_ml and lgb_preds is not None:
            model_used = "lightgbm_quantile"
            p50 = float(lgb_preds[0.50][idx])
            pq = float(lgb_preds[q_key][idx])
            p90 = float(lgb_preds[0.90][idx])
            note = "ml_quantile"
        else:
            model_used = "moving_avg_normal"
            p50 = float(ma_preds[0.50][idx])
            pq = float(ma_preds[q_key][idx])
            p90 = float(ma_preds[0.90][idx])
            if span_w < min_history_weeks_ml:
                note = f"cold_start ({span_w}w < {min_history_weeks_ml}w)"
            else:
                note = "fallback_insufficient_global_rows"

        st = state_map.get(code, {"on_hand": default_on_hand, "in_transit": default_in_transit})
        on_hand = float(st["on_hand"])
        in_transit = float(st["in_transit"])
        inv_pos = on_hand + in_transit
        order_up_to = math.ceil(pq)
        rec_order = max(0, math.ceil(order_up_to - inv_pos))
        risk_ratio = round(inv_pos / p50, 2) if p50 > 0 else (99.99 if inv_pos > 0 else 0.0)

        rows.append(
            {
                "sku": code,
                "as_of_week": max_week.strftime("%Y-%m-%d"),
                "history_weeks": span_w,
                "abc_xyz": str(abc_map.get(code, "CZ")),
                "model_used": model_used,
                "on_hand": round(on_hand, 1),
                "in_transit": round(in_transit, 1),
                "forecast_p50": round(p50, 1),
                "forecast_target_q": round(pq, 1),
                "forecast_p90": round(p90, 1),
                "target_q_star": round(q_star, 4),
                "order_up_to_S": order_up_to,
                "recommended_order_qty": rec_order,
                "stockout_risk_ratio": risk_ratio,
                "note": note,
            }
        )

    plan_df = pd.DataFrame(rows).sort_values(
        ["recommended_order_qty", "abc_xyz", "sku"], ascending=[False, True, True]
    )
    plan_df = plan_df.reset_index(drop=True)

    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        plan_df.to_csv(output_csv, index=False)
        logger.info("Saved reorder plan (%d SKUs) to %s", len(plan_df), output_csv)

    return plan_df
