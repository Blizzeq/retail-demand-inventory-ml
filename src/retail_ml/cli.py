"""Command-line interface for retail-demand-inventory-ml."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from retail_ml.config import load_config
from retail_ml.data.fetch import fetch_and_prepare
from retail_ml.pipeline import run_full_pipeline, run_monitor_only
from retail_ml.planning import PlanningInputError, generate_reorder_plan
from retail_ml.report import build_dashboard_html


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="retail-ml",
        description="Probabilistic weekly demand forecasting and (R, S) inventory simulation.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_fetch = sub.add_parser("fetch", help="Download and prepare UCI Online Retail II panel.")
    p_fetch.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    p_fetch.add_argument("--overwrite", action="store_true")

    p_run = sub.add_parser("run", help="Run walk-forward CV, simulation, sensitivity, and plots.")
    p_run.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    p_run.add_argument("--input", type=Path, default=None, help="Optional parquet/csv panel path.")
    p_run.add_argument("--no-figures", action="store_true")
    p_run.add_argument("--no-sensitivity", action="store_true")
    p_run.add_argument("--source-label", type=str, default="uci_online_retail_ii")

    p_mon = sub.add_parser("monitor", help="Run shadow-scoring and PSI drift report.")
    p_mon.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    p_mon.add_argument("--input", type=Path, default=None, help="Optional parquet/csv panel path.")
    p_mon.add_argument("--source-label", type=str, default="uci_online_retail_ii")

    p_plan = sub.add_parser(
        "plan",
        help="Generate a SKU reorder plan from a CSV with columns sku,date,qty.",
    )
    p_plan.add_argument("--input", type=Path, required=True, help="Orders CSV path.")
    p_plan.add_argument(
        "--output",
        type=Path,
        default=Path("reports/reorder_plan.csv"),
        help="Destination CSV path.",
    )
    p_plan.add_argument("--on-hand", type=float, default=0.0, help="Default on-hand stock.")
    p_plan.add_argument("--in-transit", type=float, default=0.0, help="Default in-transit stock.")
    p_plan.add_argument("--holding-cost", type=float, default=1.0, help="Holding cost per unit/wk.")
    p_plan.add_argument("--stockout-cost", type=float, default=4.0, help="Stockout penalty/unit.")
    p_plan.add_argument("--lead-time", type=int, default=1, help="Lead time in weeks.")
    p_plan.add_argument("--review-period", type=int, default=1, help="Review period in weeks.")

    p_rep = sub.add_parser(
        "report",
        help="Generate a self-contained offline HTML dashboard from run artifacts.",
    )
    p_rep.add_argument("--reports-dir", type=Path, default=Path("reports"))
    p_rep.add_argument("--output", type=Path, default=Path("reports/dashboard.html"))
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _build_parser().parse_args(argv)

    if args.command == "plan":
        try:
            plan_df = generate_reorder_plan(
                input_csv=args.input,
                output_csv=args.output,
                holding_cost=args.holding_cost,
                stockout_cost=args.stockout_cost,
                review_period=args.review_period,
                lead_time=args.lead_time,
                default_on_hand=args.on_hand,
                default_in_transit=args.in_transit,
            )
        except PlanningInputError as exc:
            print(f"Input error: {exc}", file=sys.stderr)
            return 2

        cols = [
            "sku",
            "abc_xyz",
            "model_used",
            "on_hand",
            "in_transit",
            "forecast_p50",
            "forecast_target_q",
            "order_up_to_S",
            "recommended_order_qty",
            "stockout_risk_ratio",
            "note",
        ]
        print(plan_df[cols].to_string(index=False))
        return 0

    if args.command == "report":
        out_path = build_dashboard_html(args.reports_dir, args.output)
        print(f"Wrote offline dashboard to {out_path}")
        return 0

    cfg = load_config(args.config)

    if args.command == "fetch":
        _, audit = fetch_and_prepare(cfg.data, overwrite=args.overwrite)
        print(json.dumps(audit, indent=2))
        return 0

    if args.command == "run":
        result = run_full_pipeline(
            cfg=cfg,
            input_path=args.input,
            generate_figures=not args.no_figures,
            run_sensitivity=not args.no_sensitivity,
            data_source_label=args.source_label,
        )
        print("=== Run Summary ===")
        print(json.dumps(result["meta"], indent=2))
        print("\n=== Forecast Metrics ===")
        print(result["forecast_metrics"].to_string(index=False))
        print("\n=== Inventory Simulation Summary ===")
        print(result["simulation_summary"].to_string(index=False))
        if not result["abc_xyz_metrics"].empty:
            print("\n=== ABC-XYZ Metrics ===")
            print(result["abc_xyz_metrics"].to_string(index=False))
        if not result["sensitivity_summary"].empty:
            print("\n=== Sensitivity Summary ===")
            print(result["sensitivity_summary"].to_string(index=False))
        if not result["quantile_sweep"].empty:
            print("\n=== Empirical Quantile Sweep (LightGBM) ===")
            lgb_sw = result["quantile_sweep"].loc[
                result["quantile_sweep"]["model"] == "lightgbm_quantile"
            ]
            print(
                lgb_sw[
                    [
                        "b_over_h",
                        "newsvendor_q_star",
                        "policy_quantile",
                        "total_cost",
                        "holding_cost",
                        "stockout_cost",
                        "fill_rate",
                    ]
                ].to_string(index=False)
            )
        return 0

    if args.command == "monitor":
        report = run_monitor_only(
            cfg=cfg,
            input_path=args.input,
            data_source_label=args.source_label,
        )
        print(json.dumps(report, indent=2))
        return 0

    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
