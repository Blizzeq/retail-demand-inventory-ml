"""End-to-end walk-forward forecasting, simulation, sensitivity, and monitoring pipeline."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from retail_ml.config import AppConfig
from retail_ml.data.schemas import validate_predictions, validate_weekly_panel
from retail_ml.evaluation import (
    assign_volume_tiers,
    score_by_volume_tier,
    score_predictions,
)
from retail_ml.features.build import (
    FEATURE_COLUMNS,
    build_dense_panel,
    build_features,
    make_walk_forward_origins,
    purged_train_mask,
    select_cohort,
)
from retail_ml.models.predictors import build_models
from retail_ml.monitoring import build_monitor_report, write_monitor_outputs
from retail_ml.plots import (
    plot_inventory_cost_tradeoff,
    plot_sku_error_and_forecast,
    plot_walkforward_metrics,
)
from retail_ml.simulation.backtest import SimulationResult, run_backtest

logger = logging.getLogger(__name__)


def _closest_quantile(quantiles: tuple[float, ...], value: float) -> float:
    return min(quantiles, key=lambda q: abs(q - value))


def run_walk_forward(
    features_df: pd.DataFrame,
    eval_origins: list[pd.Timestamp],
    protection_window: int,
    cfg: AppConfig,
) -> pd.DataFrame:
    """Run expanding-window walk-forward CV with strict target-window purging."""
    origins = sorted(eval_origins)
    quantiles = cfg.problem.quantiles
    q50 = _closest_quantile(quantiles, 0.50)
    qt = cfg.problem.target_quantile
    q90 = _closest_quantile(quantiles, 0.90)

    models = build_models(
        protection_window=protection_window,
        quantiles=quantiles,
        lgb_params=cfg.models.lightgbm,
        ridge_alpha=float(cfg.models.ridge.get("alpha", 10.0)),
        seed=cfg.seed,
    )

    records: list[pd.DataFrame] = []
    refit_step = max(1, cfg.problem.refit_every_weeks)

    for block_start in range(0, len(origins), refit_step):
        block_origins = origins[block_start : block_start + refit_step]
        cutoff = block_origins[0]
        train_mask = purged_train_mask(features_df, cutoff, protection_window)
        train_df = features_df.loc[train_mask]
        if train_df.empty:
            raise ValueError(f"Empty purged training set for cutoff {cutoff.date()}")

        eval_df = features_df.loc[
            features_df["week_start"].isin(block_origins) & features_df["target_sum"].notna()
        ].copy()
        if eval_df.empty:
            continue

        # Defensive assertion: latest training label ends <= cutoff.
        max_target_end = train_df["week_start"].max() + pd.Timedelta(days=7 * protection_window)
        assert max_target_end <= cutoff, (
            f"Purge violation: max target end {max_target_end} > cutoff {cutoff}"
        )

        for model in models:
            model.fit(train_df, FEATURE_COLUMNS)
            preds = model.predict(eval_df, FEATURE_COLUMNS)
            chunk = pd.DataFrame(
                {
                    "stock_code": eval_df["stock_code"].to_numpy(),
                    "origin_week": eval_df["week_start"].to_numpy(),
                    "model": model.name,
                    "target_sum": eval_df["target_sum"].to_numpy(dtype=float),
                    "y_pred_p50": preds[q50],
                    "y_pred_target": preds[qt],
                    "y_pred_p90": preds[q90],
                }
            )
            records.append(chunk)

        logger.info(
            "Refit @ %s | train_rows=%d | eval_origins=%d (%s..%s)",
            cutoff.strftime("%Y-%m-%d"),
            len(train_df),
            len(block_origins),
            block_origins[0].strftime("%Y-%m-%d"),
            block_origins[-1].strftime("%Y-%m-%d"),
        )

    out = pd.concat(records, ignore_index=True)
    return validate_predictions(out)


def _compute_initial_inventory(
    dense_panel: pd.DataFrame,
    stock_codes: list[str],
    eval_start_week: pd.Timestamp,
    cover_weeks: float,
) -> dict[str, float]:
    """Initialize identical starting stock per SKU from strictly pre-evaluation mean demand."""
    hist = dense_panel.loc[
        dense_panel["stock_code"].isin(stock_codes) & (dense_panel["week_start"] < eval_start_week)
    ]
    means = hist.groupby("stock_code")["quantity"].mean().to_dict()
    return {sku: float(max(0.0, cover_weeks * means.get(sku, 0.0))) for sku in stock_codes}


def run_sensitivity_suite(
    weekly_panel: pd.DataFrame,
    stock_codes: list[str],
    dense_panel: pd.DataFrame,
    base_predictions: pd.DataFrame,
    base_origins: list[pd.Timestamp],
    initial_inventory: dict[str, float],
    cfg: AppConfig,
) -> pd.DataFrame:
    """Run b/h cost-ratio sweep (L=default) and lead-time sweep (L=1 vs L=2)."""
    rows: list[pd.DataFrame] = []
    h = cfg.problem.holding_cost_per_unit
    r = cfg.problem.review_period_weeks
    base_lt = cfg.problem.lead_time_weeks

    # 1. Cost-ratio sweep under default lead time (evaluates robustness of q*=0.80 policy).
    for ratio in cfg.simulation.sensitivity_ratios:
        b = h * ratio
        res = run_backtest(
            dense_panel=dense_panel,
            predictions=base_predictions,
            eval_origins=base_origins,
            initial_inventory_by_sku=initial_inventory,
            review_period=r,
            lead_time=base_lt,
            holding_cost=h,
            stockout_cost=b,
            policy_column="y_pred_target",
            include_oracle=True,
        )
        df_s = res.summary.copy()
        df_s["lead_time"] = base_lt
        df_s["b_over_h"] = float(ratio)
        df_s["policy_quantile_col"] = "y_pred_target"
        rows.append(df_s)

    # Also evaluate matched p90 policy if b/h = 9.0 is in ratios (q* = 0.90).
    if 9.0 in cfg.simulation.sensitivity_ratios:
        res_p90 = run_backtest(
            dense_panel=dense_panel,
            predictions=base_predictions,
            eval_origins=base_origins,
            initial_inventory_by_sku=initial_inventory,
            review_period=r,
            lead_time=base_lt,
            holding_cost=h,
            stockout_cost=h * 9.0,
            policy_column="y_pred_p90",
            include_oracle=False,
        )
        df_p90 = res_p90.summary.copy()
        df_p90["lead_time"] = base_lt
        df_p90["b_over_h"] = 9.0
        df_p90["policy_quantile_col"] = "y_pred_p90"
        rows.append(df_p90)

    # 2. Lead-time sweep (properly re-runs walk-forward forecasts for H = R + L).
    base_ratio = cfg.problem.stockout_cost_per_unit / h
    all_weeks = pd.DatetimeIndex(sorted(dense_panel["week_start"].unique()))
    for lt in cfg.simulation.sensitivity_lead_times:
        if lt == base_lt:
            continue
        pw = r + lt
        lt_features = build_features(dense_panel, protection_window=pw)
        lt_origins = make_walk_forward_origins(all_weeks, cfg.problem.eval_weeks, pw)
        lt_preds = run_walk_forward(lt_features, lt_origins, pw, cfg)
        lt_init = _compute_initial_inventory(
            dense_panel, stock_codes, lt_origins[0], cfg.simulation.initial_cover_weeks
        )
        lt_res = run_backtest(
            dense_panel=dense_panel,
            predictions=lt_preds,
            eval_origins=lt_origins,
            initial_inventory_by_sku=lt_init,
            review_period=r,
            lead_time=lt,
            holding_cost=h,
            stockout_cost=cfg.problem.stockout_cost_per_unit,
            policy_column="y_pred_target",
            include_oracle=True,
        )
        df_lt = lt_res.summary.copy()
        df_lt["lead_time"] = int(lt)
        df_lt["b_over_h"] = float(base_ratio)
        df_lt["policy_quantile_col"] = "y_pred_target"
        rows.append(df_lt)

    return pd.concat(rows, ignore_index=True)


def run_full_pipeline(
    cfg: AppConfig,
    input_path: Path | None = None,
    generate_figures: bool = True,
    run_sensitivity: bool = True,
    data_source_label: str = "uci_online_retail_ii",
) -> dict[str, Any]:
    """Execute full forecasting, simulation, sensitivity, monitoring, and artifact export."""
    panel_path = input_path if input_path is not None else cfg.data.weekly_panel_path
    if panel_path.suffix == ".csv":
        raw_panel = pd.read_csv(panel_path)
    else:
        raw_panel = pd.read_parquet(panel_path)
    weekly_panel = validate_weekly_panel(raw_panel)

    min_week = weekly_panel["week_start"].min()
    max_week = weekly_panel["week_start"].max()
    all_weeks = pd.date_range(min_week, max_week, freq="W-MON")

    pw = cfg.problem.protection_window_weeks
    eval_origins = make_walk_forward_origins(all_weeks, cfg.problem.eval_weeks, pw)
    train_end_week = eval_origins[0]

    # Cohort selection uses ONLY observations strictly <= train_end_week (no survivorship bias).
    stock_codes = select_cohort(
        weekly_panel=weekly_panel,
        train_end_week=train_end_week,
        min_active_weeks=cfg.cohort.min_active_weeks,
        min_total_units=cfg.cohort.min_total_units,
        max_skus=cfg.cohort.max_skus,
    )
    logger.info(
        "Selected cohort of %d SKUs using history <= %s",
        len(stock_codes),
        train_end_week.strftime("%Y-%m-%d"),
    )

    dense_panel = build_dense_panel(weekly_panel, stock_codes, min_week=min_week, max_week=max_week)
    features_df = build_features(dense_panel, protection_window=pw)

    predictions = run_walk_forward(features_df, eval_origins, pw, cfg)
    forecast_metrics = score_predictions(predictions, cfg.problem.target_quantile)
    sku_tiers = assign_volume_tiers(weekly_panel, stock_codes, train_end_week)
    tier_metrics = score_by_volume_tier(predictions, sku_tiers, cfg.problem.target_quantile)

    init_inv = _compute_initial_inventory(
        dense_panel, stock_codes, train_end_week, cfg.simulation.initial_cover_weeks
    )
    sim_result: SimulationResult = run_backtest(
        dense_panel=dense_panel,
        predictions=predictions,
        eval_origins=eval_origins,
        initial_inventory_by_sku=init_inv,
        review_period=cfg.problem.review_period_weeks,
        lead_time=cfg.problem.lead_time_weeks,
        holding_cost=cfg.problem.holding_cost_per_unit,
        stockout_cost=cfg.problem.stockout_cost_per_unit,
        policy_column="y_pred_target",
        include_oracle=True,
    )

    reports_dir = cfg.monitoring.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)
    forecast_metrics.to_csv(reports_dir / "forecast_metrics.csv", index=False)
    tier_metrics.to_csv(reports_dir / "tier_metrics.csv", index=False)
    sim_result.summary.to_csv(reports_dir / "simulation_summary.csv", index=False)

    # SKU-level win rate: LightGBM vs MA(4)+Normal on total simulated cost.
    sku_pivot = sim_result.sku_summary.pivot(
        index="stock_code", columns="model", values="total_cost"
    )
    lgb_win_rate = None
    if {"lightgbm_quantile", "moving_avg_normal"}.issubset(sku_pivot.columns):
        lgb_win_rate = float(
            (sku_pivot["lightgbm_quantile"] < sku_pivot["moving_avg_normal"]).mean()
        )

    sensitivity_df = pd.DataFrame()
    if run_sensitivity:
        sensitivity_df = run_sensitivity_suite(
            weekly_panel=weekly_panel,
            stock_codes=stock_codes,
            dense_panel=dense_panel,
            base_predictions=predictions,
            base_origins=eval_origins,
            initial_inventory=init_inv,
            cfg=cfg,
        )
        sensitivity_df.to_csv(reports_dir / "sensitivity_summary.csv", index=False)

    monitor_report = build_monitor_report(
        features_df=features_df,
        predictions=predictions,
        weekly_ledger=sim_result.weekly_ledger,
        model_name="lightgbm_quantile",
        target_quantile=cfg.problem.target_quantile,
        mon_cfg=cfg.monitoring,
        data_source=data_source_label,
    )
    write_monitor_outputs(monitor_report, reports_dir)

    if generate_figures:
        figs_dir = cfg.monitoring.figures_dir
        plot_walkforward_metrics(
            forecast_metrics, cfg.problem.target_quantile, figs_dir / "walkforward_metrics.png"
        )
        if not sensitivity_df.empty:
            plot_inventory_cost_tradeoff(
                sim_result.summary,
                sensitivity_df.loc[sensitivity_df["policy_quantile_col"] == "y_pred_target"],
                figs_dir / "inventory_cost_tradeoff.png",
            )
        plot_sku_error_and_forecast(
            predictions,
            tier_metrics,
            cfg.problem.target_quantile,
            figs_dir / "sku_error_and_forecast.png",
        )

    # Save concise run metadata summary.
    meta = {
        "data_source": data_source_label,
        "panel_min_week": min_week.strftime("%Y-%m-%d"),
        "panel_max_week": max_week.strftime("%Y-%m-%d"),
        "panel_calendar_weeks": int(len(all_weeks)),
        "cohort_size": int(len(stock_codes)),
        "train_end_week_first_origin": train_end_week.strftime("%Y-%m-%d"),
        "eval_first_origin": eval_origins[0].strftime("%Y-%m-%d"),
        "eval_last_origin": eval_origins[-1].strftime("%Y-%m-%d"),
        "eval_origins_count": int(len(eval_origins)),
        "protection_window_weeks": int(pw),
        "critical_fractile_q_star": round(cfg.problem.critical_fractile, 4),
        "target_quantile_used": cfg.problem.target_quantile,
        "lgb_sku_win_rate_vs_ma_normal": round(lgb_win_rate, 4)
        if lgb_win_rate is not None
        else None,
        "total_eval_sku_origin_rows": int(
            len(predictions) // max(predictions["model"].nunique(), 1)
        ),
        "monitor_overall_status": monitor_report["overall_status"],
    }
    with (reports_dir / "run_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    return {
        "meta": meta,
        "forecast_metrics": forecast_metrics,
        "tier_metrics": tier_metrics,
        "simulation_summary": sim_result.summary,
        "sensitivity_summary": sensitivity_df,
        "monitor_report": monitor_report,
        "sku_win_rate_vs_ma": lgb_win_rate,
    }


def run_monitor_only(
    cfg: AppConfig,
    input_path: Path | None = None,
    data_source_label: str = "uci_online_retail_ii",
) -> dict[str, Any]:
    """Run lightweight forecasting + shadow-scoring monitor without full sensitivity/figures."""
    result = run_full_pipeline(
        cfg=cfg,
        input_path=input_path,
        generate_figures=False,
        run_sensitivity=False,
        data_source_label=data_source_label,
    )
    return dict(result["monitor_report"])
