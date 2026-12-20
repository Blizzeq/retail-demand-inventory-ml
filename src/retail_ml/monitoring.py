"""Lightweight shadow-scoring and feature drift monitor using PSI."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from retail_ml.config import MonitoringConfig
from retail_ml.evaluation import empirical_coverage, pinball_loss, wape

DRIFT_FEATURES: tuple[str, ...] = (
    "qty_t",
    "roll_mean_4",
    "roll_std_12",
    "nonzero_rate_12",
    "price_t",
)


def compute_psi(
    reference: np.ndarray,
    current: np.ndarray,
    n_bins: int = 10,
    eps: float = 1e-4,
) -> float:
    """Compute Population Stability Index using reference quantile bin edges."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return 0.0

    edges = np.unique(np.quantile(ref, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) < 3:
        return 0.0

    # Expand outer edges so extreme current values stay inside end bins.
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    ref_pct = np.clip(ref_counts / max(len(ref), 1), eps, None)
    cur_pct = np.clip(cur_counts / max(len(cur), 1), eps, None)
    ref_pct = ref_pct / ref_pct.sum()
    cur_pct = cur_pct / cur_pct.sum()
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def _status_from_psi(psi: float, warn: float, alert: float) -> str:
    if psi >= alert:
        return "ALERT"
    if psi >= warn:
        return "WARN"
    return "OK"


def build_monitor_report(
    features_df: pd.DataFrame,
    predictions: pd.DataFrame,
    weekly_ledger: pd.DataFrame,
    model_name: str,
    target_quantile: float,
    mon_cfg: MonitoringConfig,
    data_source: str,
) -> dict[str, Any]:
    """Build deterministic shadow-scoring and drift summary JSON."""
    all_weeks = sorted(pd.Timestamp(w).normalize() for w in features_df["week_start"].unique())
    needed = mon_cfg.reference_weeks + mon_cfg.current_weeks
    if len(all_weeks) < needed:
        cur_len = max(2, len(all_weeks) // 3)
        ref_len = max(2, len(all_weeks) - cur_len)
    else:
        cur_len = mon_cfg.current_weeks
        ref_len = mon_cfg.reference_weeks

    cur_weeks = all_weeks[-cur_len:]
    ref_weeks = all_weeks[-(cur_len + ref_len) : -cur_len]

    ref_feat = features_df.loc[features_df["week_start"].isin(ref_weeks)]
    cur_feat = features_df.loc[features_df["week_start"].isin(cur_weeks)]

    feature_drift: dict[str, dict[str, Any]] = {}
    max_psi = 0.0
    for col in DRIFT_FEATURES:
        if col not in features_df.columns:
            continue
        psi = compute_psi(ref_feat[col].to_numpy(dtype=float), cur_feat[col].to_numpy(dtype=float))
        max_psi = max(max_psi, psi)
        feature_drift[col] = {
            "psi": round(psi, 4),
            "status": _status_from_psi(
                psi, mon_cfg.psi_warn_threshold, mon_cfg.psi_alert_threshold
            ),
            "ref_mean": round(float(ref_feat[col].mean()), 3),
            "cur_mean": round(float(cur_feat[col].mean()), 3),
        }

    pred_sub = predictions.loc[predictions["model"] == model_name].copy()
    pred_weeks = sorted(pd.Timestamp(w).normalize() for w in pred_sub["origin_week"].unique())
    split_idx = max(1, len(pred_weeks) - cur_len)
    prev_pred_weeks = pred_weeks[:split_idx]
    cur_pred_weeks = pred_weeks[split_idx:]

    def _slice_perf(weeks_list: list[pd.Timestamp]) -> dict[str, float]:
        sl = pred_sub.loc[pred_sub["origin_week"].isin(weeks_list)]
        if sl.empty:
            return {"n_obs": 0, "wape_p50": 0.0, "pinball_target": 0.0, "coverage_target": 0.0}
        y = sl["target_sum"].to_numpy(dtype=float)
        p50 = sl["y_pred_p50"].to_numpy(dtype=float)
        pt = sl["y_pred_target"].to_numpy(dtype=float)
        return {
            "n_obs": int(len(sl)),
            "wape_p50": round(wape(y, p50), 4),
            "pinball_target": round(pinball_loss(y, pt, target_quantile), 4),
            "coverage_target": round(empirical_coverage(y, pt), 4),
        }

    prev_perf = _slice_perf(prev_pred_weeks)
    cur_perf = _slice_perf(cur_pred_weeks)

    led_sub = weekly_ledger.loc[
        (weekly_ledger["model"] == model_name) & (weekly_ledger["week_start"].isin(cur_pred_weeks))
    ]
    if led_sub.empty:
        led_sub = weekly_ledger.loc[weekly_ledger["model"] == model_name]
    cur_stockout_rate = float((led_sub["lost_sales"] > 1e-9).mean()) if not led_sub.empty else 0.0
    cur_fill_rate = (
        float(led_sub["fulfilled"].sum() / led_sub["demand"].sum())
        if not led_sub.empty and float(led_sub["demand"].sum()) > 0
        else 1.0
    )

    cov_gap = abs(cur_perf["coverage_target"] - target_quantile)
    cov_status = "OK" if cov_gap <= mon_cfg.coverage_tolerance else "WARN"
    drift_status = _status_from_psi(
        max_psi, mon_cfg.psi_warn_threshold, mon_cfg.psi_alert_threshold
    )

    overall_status = "OK"
    if drift_status == "ALERT":
        overall_status = "ALERT"
    elif drift_status == "WARN" or cov_status == "WARN":
        overall_status = "WARN"

    return {
        "generated_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "data_source": data_source,
        "model": model_name,
        "target_quantile": target_quantile,
        "overall_status": overall_status,
        "reference_window": {
            "start": ref_weeks[0].strftime("%Y-%m-%d"),
            "end": ref_weeks[-1].strftime("%Y-%m-%d"),
            "n_weeks": len(ref_weeks),
        },
        "current_window": {
            "start": cur_weeks[0].strftime("%Y-%m-%d"),
            "end": cur_weeks[-1].strftime("%Y-%m-%d"),
            "n_weeks": len(cur_weeks),
        },
        "performance": {
            "earlier_eval": prev_perf,
            "current_eval": cur_perf,
            "coverage_gap": round(cov_gap, 4),
            "coverage_status": cov_status,
            "current_stockout_week_rate": round(cur_stockout_rate, 4),
            "current_fill_rate": round(cur_fill_rate, 4),
        },
        "feature_drift": feature_drift,
        "thresholds": {
            "psi_warn": mon_cfg.psi_warn_threshold,
            "psi_alert": mon_cfg.psi_alert_threshold,
            "coverage_tolerance": mon_cfg.coverage_tolerance,
        },
    }


def render_monitor_markdown(report: dict[str, Any]) -> str:
    """Render concise Markdown summary suitable for GitHub Actions step summary."""
    perf_prev = report["performance"]["earlier_eval"]
    perf_cur = report["performance"]["current_eval"]
    lines = [
        f"# Weekly Monitor Report ({report['overall_status']})",
        "",
        f"- Generated (UTC): `{report['generated_at_utc']}`",
        f"- Data source: `{report['data_source']}`",
        f"- Monitored model: `{report['model']}`",
        f"- Target quantile `q*`: `{report['target_quantile']:.2f}`",
        f"- Reference window: `{report['reference_window']['start']}` to "
        f"`{report['reference_window']['end']}` ({report['reference_window']['n_weeks']} weeks)",
        f"- Current window: `{report['current_window']['start']}` to "
        f"`{report['current_window']['end']}` ({report['current_window']['n_weeks']} weeks)",
        "",
        "## Shadow Scoring Performance",
        "",
        "| Slice | Obs | WAPE (P50) | Pinball (q*) | Empirical Coverage |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| Earlier eval | {perf_prev['n_obs']} | {perf_prev['wape_p50']:.4f} | "
        f"{perf_prev['pinball_target']:.4f} | {perf_prev['coverage_target']:.4f} |",
        f"| Current eval | {perf_cur['n_obs']} | {perf_cur['wape_p50']:.4f} | "
        f"{perf_cur['pinball_target']:.4f} | {perf_cur['coverage_target']:.4f} |",
        "",
        f"- Coverage gap vs `q*`: `{report['performance']['coverage_gap']:.4f}` "
        f"({report['performance']['coverage_status']})",
        f"- Current fill rate: `{report['performance']['current_fill_rate']:.4f}`",
        f"- Current stockout week rate: "
        f"`{report['performance']['current_stockout_week_rate']:.4f}`",
        "",
        "## Feature Drift (PSI)",
        "",
        "| Feature | PSI | Status | Ref Mean | Cur Mean |",
        "| --- | ---: | --- | ---: | ---: |",
    ]
    for feat, stats in report["feature_drift"].items():
        lines.append(
            f"| `{feat}` | {stats['psi']:.4f} | {stats['status']} | "
            f"{stats['ref_mean']:.3f} | {stats['cur_mean']:.3f} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_monitor_outputs(report: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    """Write monitor report JSON and Markdown files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "monitor_report.json"
    md_path = out_dir / "monitor_report.md"
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    md_path.write_text(render_monitor_markdown(report), encoding="utf-8")
    return json_path, md_path
