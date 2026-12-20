"""Command-line interface for retail-demand-inventory-ml."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from retail_ml.config import load_config
from retail_ml.data.fetch import fetch_and_prepare
from retail_ml.pipeline import run_full_pipeline, run_monitor_only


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
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _build_parser().parse_args(argv)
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
        if not result["sensitivity_summary"].empty:
            print("\n=== Sensitivity Summary ===")
            print(result["sensitivity_summary"].to_string(index=False))
        print("\n=== Volume Tier Metrics ===")
        print(result["tier_metrics"].to_string(index=False))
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
