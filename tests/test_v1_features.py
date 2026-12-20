"""Tests for ABC-XYZ segmentation, HTML dashboard XSS safety, atomic download, and L=2 cohort."""

from __future__ import annotations

import json
import urllib.error
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from retail_ml.config import load_config
from retail_ml.data.fetch import download_zip
from retail_ml.evaluation import assign_abc_xyz
from retail_ml.pipeline import run_full_pipeline
from retail_ml.report import build_dashboard_html

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_assign_abc_xyz_is_causal_and_classifies_shapes() -> None:
    weeks = pd.date_range("2024-01-01", periods=24, freq="W-MON")
    rows = []
    for i, w in enumerate(weeks):
        # Smooth high-revenue SKU -> AX
        rows.append(
            {
                "stock_code": "SMOOTH_A",
                "week_start": w,
                "quantity": 100.0 + (2.0 if i % 2 == 0 else -2.0),
                "revenue": 1000.0,
            }
        )
        # Intermittent low-revenue SKU -> CZ
        q_lumpy = 40.0 if i % 5 == 0 else 0.0
        rows.append(
            {
                "stock_code": "LUMPY_C",
                "week_start": w,
                "quantity": q_lumpy,
                "revenue": q_lumpy * 1.0,
            }
        )
    df = pd.DataFrame(rows)
    cutoff = weeks[15]

    base = assign_abc_xyz(df, ["SMOOTH_A", "LUMPY_C"], train_end_week=cutoff)
    seg_map = base.set_index("stock_code")["abc_xyz"].to_dict()
    assert seg_map["SMOOTH_A"] == "AX"
    assert seg_map["LUMPY_C"] == "CZ"

    # Mutate future revenue/quantity massively; segmentation must stay identical.
    mutated = df.copy()
    mutated.loc[
        (mutated["week_start"] > cutoff) & (mutated["stock_code"] == "LUMPY_C"), "revenue"
    ] = 1e9
    after = assign_abc_xyz(mutated, ["SMOOTH_A", "LUMPY_C"], train_end_week=cutoff)
    pd.testing.assert_frame_equal(base, after)


def test_dashboard_html_escapes_untrusted_sku_strings(tmp_path: Path) -> None:
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()
    evil_sku = '<script>alert("xss")</script>'
    pd.DataFrame(
        {
            "stock_code": [evil_sku],
            "abc_class": ["A"],
            "xyz_class": ["X"],
            "abc_xyz": ["AX"],
            "train_total_units": [100.0],
            "train_cv": [0.2],
            "lgb_cost": [50.0],
            "ma_cost": [70.0],
            "cost_delta": [-20.0],
            "winner": ["lightgbm_quantile"],
            "lgb_fill_rate": [0.9],
            "ma_fill_rate": [0.85],
        }
    ).to_csv(reports_dir / "sku_breakdown.csv", index=False)
    (reports_dir / "run_summary.json").write_text(
        json.dumps({"cohort_size": 1, "data_source": evil_sku}),
        encoding="utf-8",
    )

    out_html = tmp_path / "dashboard.html"
    build_dashboard_html(reports_dir, out_html)
    content = out_html.read_text(encoding="utf-8")

    assert '<script>alert("xss")</script>' not in content
    assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in content
    assert "http://" not in content
    assert "https://" not in content
    assert "aria-sort" not in content or 'command="--sort"' in content
    assert 'role="region"' in content


def test_download_zip_cleans_temp_file_on_failure(tmp_path: Path) -> None:
    with (
        patch(
            "retail_ml.data.fetch.urllib.request.urlopen",
            side_effect=urllib.error.URLError("network down"),
        ),
        pytest.raises(urllib.error.URLError),
    ):
        download_zip("https://example.invalid/data.zip", tmp_path)

    assert not (tmp_path / "online_retail_ii.zip").exists()
    assert not (tmp_path / ".online_retail_ii.zip.part").exists()


def test_lead_time_sweep_reselects_cohort_strictly_at_l2_cutoff(tmp_path: Path) -> None:
    cfg = load_config(REPO_ROOT / "configs" / "ci_smoke.yaml")
    mon = replace(cfg.monitoring, reports_dir=tmp_path / "r", figures_dir=tmp_path / "f")
    cfg = replace(cfg, monitoring=mon)

    with patch(
        "retail_ml.pipeline.select_cohort",
        wraps=__import__("retail_ml.features.build", fromlist=["select_cohort"]).select_cohort,
    ) as spy:
        res = run_full_pipeline(
            cfg=cfg,
            input_path=REPO_ROOT / "tests" / "fixtures" / "synthetic_weekly.csv",
            generate_figures=True,
            run_sensitivity=True,
            data_source_label="synthetic_l2_check",
        )

    assert spy.call_count == 2
    l1_cutoff = pd.Timestamp(spy.call_args_list[0].kwargs["train_end_week"])
    l2_cutoff = pd.Timestamp(spy.call_args_list[1].kwargs["train_end_week"])
    assert l2_cutoff == l1_cutoff - pd.Timedelta(days=7)
    assert not res["quantile_sweep"].empty
    assert not res["abc_xyz_metrics"].empty
    assert (tmp_path / "f" / "newsvendor_vs_lost_sales.png").exists()
    assert (tmp_path / "f" / "abc_xyz_heatmap.png").exists()
    assert (tmp_path / "f" / "sku_inventory_replay.png").exists()
    assert (tmp_path / "f" / "sku_delta_distribution.png").exists()
    assert (tmp_path / "f" / "calibration_and_drift.png").exists()
    assert not res["quantile_calibration"].empty
    assert np.isfinite(res["quantile_sweep"]["total_cost"].to_numpy()).all()
