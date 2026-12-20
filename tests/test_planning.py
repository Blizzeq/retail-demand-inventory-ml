"""Tests for bring-your-own-CSV reorder planner (`retail-ml plan`)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from retail_ml.cli import main as cli_main
from retail_ml.planning import PlanningInputError, generate_reorder_plan, load_user_orders_csv

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_CSV = REPO_ROOT / "examples" / "sample_orders.csv"


def test_load_user_orders_csv_validates_bad_inputs(tmp_path: Path) -> None:
    missing_col = tmp_path / "missing.csv"
    missing_col.write_text("sku,date\nA,2025-01-01\n", encoding="utf-8")
    with pytest.raises(PlanningInputError, match="Missing required column"):
        load_user_orders_csv(missing_col)

    neg_qty = tmp_path / "neg.csv"
    neg_qty.write_text("sku,date,qty\nA,2025-01-01,-3\n", encoding="utf-8")
    with pytest.raises(PlanningInputError, match="negative values"):
        load_user_orders_csv(neg_qty)

    bad_date = tmp_path / "date.csv"
    bad_date.write_text("sku,date,qty\nA,not-a-date,5\n", encoding="utf-8")
    with pytest.raises(PlanningInputError, match="Invalid date"):
        load_user_orders_csv(bad_date)


def test_generate_reorder_plan_cold_start_fallback(tmp_path: Path) -> None:
    out_csv = tmp_path / "plan.csv"
    plan = generate_reorder_plan(
        input_csv=SAMPLE_CSV,
        output_csv=out_csv,
        holding_cost=1.0,
        stockout_cost=4.0,
        lead_time=1,
        review_period=1,
    )
    assert out_csv.exists()
    assert len(plan) == 15
    assert (plan["recommended_order_qty"] >= 0).all()
    assert set(plan["model_used"].unique()) == {"lightgbm_quantile", "moving_avg_normal"}

    cold = plan.loc[plan["sku"].isin(["NEW-COASTER", "NEW-JAR"])]
    assert len(cold) == 2
    assert (cold["model_used"] == "moving_avg_normal").all()
    assert cold["note"].str.startswith("cold_start").all()

    mature = plan.loc[plan["sku"] == "MUG-WHT"]
    assert mature["model_used"].iloc[0] == "lightgbm_quantile"
    assert str(mature["abc_xyz"].iloc[0]).startswith("A")


def test_cli_plan_returns_exit_2_on_invalid_csv(tmp_path: Path) -> None:
    bad = tmp_path / "empty.csv"
    bad.write_text("", encoding="utf-8")
    rc = cli_main(["plan", "--input", str(bad), "--output", str(tmp_path / "out.csv")])
    assert rc == 2


def test_load_user_orders_csv_minimal_three_columns(tmp_path: Path) -> None:
    minimal = tmp_path / "minimal.csv"
    rows = ["sku,date,qty"]
    for i in range(12):
        d = (pd.Timestamp("2025-01-06") + pd.Timedelta(days=7 * i)).strftime("%Y-%m-%d")
        rows.append(f"ITEM1,{d},{10 + i}")
    minimal.write_text("\n".join(rows) + "\n", encoding="utf-8")

    plan = generate_reorder_plan(
        input_csv=minimal,
        default_on_hand=5.0,
        default_in_transit=2.0,
    )
    assert len(plan) == 1
    assert float(plan["on_hand"].iloc[0]) == 5.0
    assert float(plan["in_transit"].iloc[0]) == 2.0
    assert plan["model_used"].iloc[0] == "moving_avg_normal"
