"""Tests for PSI drift calculation and monitor report rendering."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from retail_ml.config import MonitoringConfig
from retail_ml.monitoring import build_monitor_report, compute_psi, render_monitor_markdown


def test_compute_psi_identical_vs_shifted() -> None:
    rng = np.random.default_rng(7)
    ref = rng.normal(loc=50.0, scale=10.0, size=2000)
    same = rng.normal(loc=50.0, scale=10.0, size=2000)
    shifted = rng.normal(loc=80.0, scale=10.0, size=2000)

    psi_same = compute_psi(ref, same)
    psi_shifted = compute_psi(ref, shifted)

    assert psi_same < 0.05
    assert psi_shifted > 0.25


def test_build_monitor_report_triggers_alert_on_large_shift() -> None:
    weeks = pd.date_range("2024-01-01", periods=20, freq="W-MON")
    rows = []
    for i, w in enumerate(weeks):
        mult = 1.0 if i < 12 else 5.0
        for s in range(10):
            rows.append(
                {
                    "stock_code": f"S{s}",
                    "week_start": w,
                    "qty_t": 10.0 * mult + s,
                    "roll_mean_4": 10.0 * mult + s,
                    "roll_std_12": 2.0 * mult,
                    "nonzero_rate_12": 0.9,
                    "price_t": 5.0,
                }
            )
    feat_df = pd.DataFrame(rows)

    preds = pd.DataFrame(
        {
            "stock_code": [f"S{s}" for w in weeks[-8:] for s in range(10)],
            "origin_week": [w for w in weeks[-8:] for _ in range(10)],
            "model": "lightgbm_quantile",
            "target_sum": 20.0,
            "y_pred_p50": 18.0,
            "y_pred_target": 22.0,
            "y_pred_p90": 26.0,
        }
    )
    ledger = pd.DataFrame(
        {
            "model": "lightgbm_quantile",
            "stock_code": [f"S{s}" for w in weeks[-8:] for s in range(10)],
            "week_start": [w for w in weeks[-8:] for _ in range(10)],
            "demand": 10.0,
            "fulfilled": 9.5,
            "lost_sales": 0.5,
        }
    )
    cfg = MonitoringConfig(
        reference_weeks=12,
        current_weeks=8,
        psi_warn_threshold=0.10,
        psi_alert_threshold=0.25,
        coverage_tolerance=0.08,
        reports_dir=Path("reports"),
        figures_dir=Path("docs/figures"),
    )

    report = build_monitor_report(
        features_df=feat_df,
        predictions=preds,
        weekly_ledger=ledger,
        model_name="lightgbm_quantile",
        target_quantile=0.80,
        mon_cfg=cfg,
        data_source="synthetic_test",
    )
    assert report["overall_status"] == "ALERT"
    assert report["feature_drift"]["qty_t"]["status"] == "ALERT"

    md = render_monitor_markdown(report)
    assert "Weekly Monitor Report (ALERT)" in md
    assert "Feature Drift (PSI)" in md
