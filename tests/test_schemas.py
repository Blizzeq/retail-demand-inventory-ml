"""Contract tests for weekly demand panel and forecast prediction schemas."""

from __future__ import annotations

import pandas as pd
import pytest

from retail_ml.data.schemas import (
    SchemaValidationError,
    validate_predictions,
    validate_weekly_panel,
)


def _valid_panel() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "stock_code": ["SKU001", "SKU001", "SKU002"],
            "week_start": ["2024-01-01", "2024-01-08", "2024-01-01"],
            "quantity": [10.0, 12.0, 5.0],
            "revenue": [100.0, 120.0, 25.0],
            "n_invoices": [3, 4, 2],
            "n_customers": [2, 3, 2],
            "avg_unit_price": [10.0, 10.0, 5.0],
        }
    )


def test_validate_weekly_panel_accepts_valid() -> None:
    out = validate_weekly_panel(_valid_panel())
    assert len(out) == 3
    assert pd.api.types.is_datetime64_any_dtype(out["week_start"])
    assert (out["week_start"].dt.day_of_week == 0).all()


def test_validate_weekly_panel_rejects_missing_column() -> None:
    df = _valid_panel().drop(columns=["avg_unit_price"])
    with pytest.raises(SchemaValidationError, match="Missing required"):
        validate_weekly_panel(df)


def test_validate_weekly_panel_rejects_negative_quantity() -> None:
    df = _valid_panel()
    df.loc[0, "quantity"] = -1.0
    with pytest.raises(SchemaValidationError, match="negative value"):
        validate_weekly_panel(df)


def test_validate_weekly_panel_rejects_duplicate_key() -> None:
    df = pd.concat([_valid_panel(), _valid_panel().iloc[[0]]], ignore_index=True)
    with pytest.raises(SchemaValidationError, match="Duplicate"):
        validate_weekly_panel(df)


def test_validate_weekly_panel_rejects_non_monday() -> None:
    df = _valid_panel()
    df.loc[0, "week_start"] = "2024-01-02"
    with pytest.raises(SchemaValidationError, match="Monday-aligned"):
        validate_weekly_panel(df)


def test_validate_weekly_panel_rejects_null() -> None:
    df = _valid_panel()
    df.loc[1, "revenue"] = float("nan")
    with pytest.raises(SchemaValidationError, match="null values"):
        validate_weekly_panel(df)


def test_validate_predictions_rejects_negative_or_duplicate() -> None:
    preds = pd.DataFrame(
        {
            "stock_code": ["SKU001", "SKU001"],
            "origin_week": ["2024-02-05", "2024-02-05"],
            "model": ["m1", "m1"],
            "target_sum": [10.0, 10.0],
            "y_pred_p50": [8.0, 8.0],
            "y_pred_target": [11.0, 11.0],
            "y_pred_p90": [14.0, 14.0],
        }
    )
    with pytest.raises(SchemaValidationError, match="Duplicate"):
        validate_predictions(preds)

    bad = preds.iloc[[0]].copy()
    bad["y_pred_p50"] = -0.5
    with pytest.raises(SchemaValidationError, match="negative values"):
        validate_predictions(bad)
