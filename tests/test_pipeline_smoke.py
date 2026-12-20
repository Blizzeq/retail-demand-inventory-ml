"""End-to-end smoke tests on synthetic fixture and raw-cleaning unit checks."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd

from retail_ml.config import load_config
from retail_ml.data.fetch import build_weekly_panel
from retail_ml.pipeline import run_full_pipeline

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_build_weekly_panel_drops_cancellations_and_non_products() -> None:
    raw = pd.DataFrame(
        {
            "invoice": ["10001", "10001", "C10002", "10003", "10004", "10005", "10006"],
            "stock_code": ["22423", "22423", "22423", "POST", "22423", "22423", "22423"],
            "description": ["CAKESTAND"] * 7,
            "quantity": [5, 5, -2, 1, 0, 3, 4],
            "invoice_date": pd.to_datetime(
                [
                    "2024-01-03 10:00",
                    "2024-01-03 10:00",  # exact duplicate
                    "2024-01-04 11:00",  # cancellation
                    "2024-01-04 12:00",  # non-product
                    "2024-01-05 09:00",  # non-positive qty
                    "2024-01-05 15:00",  # valid with missing customer_id
                    "2024-01-17 12:00",  # partial final week (Wednesday)
                ]
            ),
            "price": [10.0, 10.0, 10.0, 15.0, 10.0, 10.0, 10.0],
            "customer_id": [12345.0, 12345.0, 12345.0, 12345.0, 12345.0, None, 12345.0],
            "country": ["United Kingdom"] * 7,
        }
    )

    panel, audit = build_weekly_panel(
        raw,
        excluded_stock_codes=("POST", "DOT", "M"),
        drop_incomplete_last_week=True,
    )
    assert audit["exact_duplicate_rows_dropped"] == 1
    assert audit["cancelled_invoice_rows"] == 1
    assert audit["non_product_stock_code_rows"] == 1
    assert audit["last_week_dropped"] is True
    assert audit["clean_missing_customer_id_rows"] == 1
    assert len(panel) == 1
    assert float(panel["quantity"].iloc[0]) == 8.0
    assert int(panel["n_customers"].iloc[0]) == 1


def test_full_pipeline_smoke_on_synthetic_fixture(tmp_path: Path) -> None:
    cfg = load_config(REPO_ROOT / "configs" / "ci_smoke.yaml")
    mon = replace(
        cfg.monitoring,
        reports_dir=tmp_path / "reports",
        figures_dir=tmp_path / "figures",
    )
    cfg = replace(cfg, monitoring=mon)

    result = run_full_pipeline(
        cfg=cfg,
        input_path=REPO_ROOT / "tests" / "fixtures" / "synthetic_weekly.csv",
        generate_figures=True,
        run_sensitivity=True,
        data_source_label="synthetic_smoke",
    )

    assert result["meta"]["cohort_size"] == 12
    assert len(result["forecast_metrics"]) == 4
    assert "oracle" in result["simulation_summary"]["model"].tolist()
    assert (tmp_path / "reports" / "monitor_report.json").exists()
    assert (tmp_path / "reports" / "monitor_report.md").exists()
    assert (tmp_path / "figures" / "walkforward_metrics.png").exists()
    assert (tmp_path / "figures" / "inventory_cost_tradeoff.png").exists()
    assert (tmp_path / "figures" / "sku_error_and_forecast.png").exists()
