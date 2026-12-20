"""Strict typed schema validation for weekly demand panels and predictions."""

from __future__ import annotations

import pandas as pd

WEEKLY_PANEL_REQUIRED_COLUMNS = (
    "stock_code",
    "week_start",
    "quantity",
    "revenue",
    "n_invoices",
    "n_customers",
    "avg_unit_price",
)

PREDICTION_REQUIRED_COLUMNS = (
    "stock_code",
    "origin_week",
    "model",
    "target_sum",
    "y_pred_p50",
    "y_pred_target",
    "y_pred_p90",
)


class SchemaValidationError(ValueError):
    """Raised when a dataframe violates a required data contract."""


def validate_weekly_panel(df: pd.DataFrame) -> pd.DataFrame:
    """Validate weekly SKU demand panel contract.

    Checks required columns, non-null constraints, Monday alignment,
    numeric non-negativity, and primary key uniqueness on (stock_code, week_start).
    """
    if df.empty:
        raise SchemaValidationError("Weekly panel dataframe is empty")

    missing = [col for col in WEEKLY_PANEL_REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise SchemaValidationError(f"Missing required weekly panel columns: {missing}")

    out = df.copy()
    out["stock_code"] = out["stock_code"].astype(str).str.strip().str.upper()
    if (out["stock_code"] == "").any() or out["stock_code"].isna().any():
        raise SchemaValidationError("stock_code contains null or empty values")

    out["week_start"] = pd.to_datetime(out["week_start"], errors="raise").dt.normalize()
    non_mondays = out.loc[out["week_start"].dt.day_of_week != 0, "week_start"]
    if not non_mondays.empty:
        sample = non_mondays.iloc[0].strftime("%Y-%m-%d")
        raise SchemaValidationError(f"week_start must be Monday-aligned, found {sample}")

    for col in ("quantity", "revenue", "n_invoices", "n_customers", "avg_unit_price"):
        if out[col].isna().any():
            raise SchemaValidationError(f"Column '{col}' contains null values")
        numeric = pd.to_numeric(out[col], errors="coerce")
        if numeric.isna().any():
            raise SchemaValidationError(f"Column '{col}' contains non-numeric values")
        if (numeric < 0).any():
            min_val = float(numeric.min())
            raise SchemaValidationError(f"Column '{col}' contains negative value {min_val}")
        out[col] = numeric.astype(
            float if col in {"quantity", "revenue", "avg_unit_price"} else int
        )

    dup_mask = out.duplicated(subset=["stock_code", "week_start"], keep=False)
    if dup_mask.any():
        sample_row = out.loc[dup_mask, ["stock_code", "week_start"]].iloc[0]
        raise SchemaValidationError(
            f"Duplicate (stock_code, week_start) key found: "
            f"{sample_row['stock_code']} @ {sample_row['week_start'].strftime('%Y-%m-%d')}"
        )

    return out.sort_values(["stock_code", "week_start"]).reset_index(drop=True)


def validate_predictions(df: pd.DataFrame) -> pd.DataFrame:
    """Validate out-of-sample forecast dataframe contract."""
    if df.empty:
        raise SchemaValidationError("Predictions dataframe is empty")

    missing = [col for col in PREDICTION_REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise SchemaValidationError(f"Missing required prediction columns: {missing}")

    out = df.copy()
    out["origin_week"] = pd.to_datetime(out["origin_week"], errors="raise").dt.normalize()

    for col in ("target_sum", "y_pred_p50", "y_pred_target", "y_pred_p90"):
        if out[col].isna().any():
            raise SchemaValidationError(f"Prediction column '{col}' contains nulls")
        if (out[col] < 0).any():
            raise SchemaValidationError(f"Prediction column '{col}' contains negative values")

    dup_mask = out.duplicated(subset=["stock_code", "origin_week", "model"], keep=False)
    if dup_mask.any():
        raise SchemaValidationError("Duplicate (stock_code, origin_week, model) rows detected")

    return out.sort_values(["model", "stock_code", "origin_week"]).reset_index(drop=True)
