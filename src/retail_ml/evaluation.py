"""Forecast accuracy, quantile loss, calibration, and volume-tier breakdowns."""

from __future__ import annotations

import numpy as np
import pandas as pd


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, quantile: float) -> float:
    """Mean pinball (check) loss at the given quantile."""
    diff = y_true - y_pred
    loss = np.maximum(quantile * diff, (quantile - 1.0) * diff)
    return float(np.mean(loss))


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Weighted absolute percentage error."""
    denom = float(np.sum(np.abs(y_true)))
    if denom == 0.0:
        return 0.0
    return float(np.sum(np.abs(y_true - y_pred)) / denom)


def empirical_coverage(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Fraction of actuals less than or equal to the predicted quantile."""
    return float(np.mean(y_true <= y_pred))


def score_predictions(
    predictions: pd.DataFrame,
    target_quantile: float,
) -> pd.DataFrame:
    """Compute overall forecast and probabilistic metrics per model."""
    rows = []
    for model_name, grp in predictions.groupby("model", sort=True):
        y = grp["target_sum"].to_numpy(dtype=float)
        p50 = grp["y_pred_p50"].to_numpy(dtype=float)
        pt = grp["y_pred_target"].to_numpy(dtype=float)
        p90 = grp["y_pred_p90"].to_numpy(dtype=float)
        rows.append(
            {
                "model": str(model_name),
                "n_obs": int(len(grp)),
                "mae_p50": float(np.mean(np.abs(y - p50))),
                "wape_p50": wape(y, p50),
                "bias_p50": float(np.mean(p50 - y)),
                "pinball_p50": pinball_loss(y, p50, 0.50),
                "pinball_target": pinball_loss(y, pt, target_quantile),
                "pinball_p90": pinball_loss(y, p90, 0.90),
                "mean_pinball": float(
                    np.mean(
                        [
                            pinball_loss(y, p50, 0.50),
                            pinball_loss(y, pt, target_quantile),
                            pinball_loss(y, p90, 0.90),
                        ]
                    )
                ),
                "coverage_p50": empirical_coverage(y, p50),
                "coverage_target": empirical_coverage(y, pt),
                "coverage_p90": empirical_coverage(y, p90),
                "interval_width_p50_p90": float(np.mean(p90 - p50)),
            }
        )
    return pd.DataFrame(rows).sort_values("pinball_target").reset_index(drop=True)


def assign_volume_tiers(
    weekly_panel: pd.DataFrame,
    stock_codes: list[str],
    train_end_week: pd.Timestamp,
) -> pd.DataFrame:
    """Assign SKU volume tiers strictly using training-window volume (no leakage)."""
    cutoff = pd.Timestamp(train_end_week).normalize()
    hist = weekly_panel.loc[
        weekly_panel["stock_code"].isin(stock_codes) & (weekly_panel["week_start"] <= cutoff)
    ]
    vol = hist.groupby("stock_code", as_index=False).agg(train_total_units=("quantity", "sum"))
    missing = set(stock_codes) - set(vol["stock_code"].tolist())
    if missing:
        extra = pd.DataFrame({"stock_code": sorted(missing), "train_total_units": 0.0})
        vol = pd.concat([vol, extra], ignore_index=True)

    vol = vol.sort_values("train_total_units", ascending=False).reset_index(drop=True)
    n = len(vol)
    t1 = max(1, n // 3)
    t2 = max(t1 + 1, (2 * n) // 3)
    tiers = []
    for idx in range(n):
        if idx < t1:
            tiers.append("high_volume")
        elif idx < t2:
            tiers.append("mid_volume")
        else:
            tiers.append("low_volume")
    vol["volume_tier"] = tiers
    return vol


def score_by_volume_tier(
    predictions: pd.DataFrame,
    sku_tiers: pd.DataFrame,
    target_quantile: float,
) -> pd.DataFrame:
    """Break down forecast quality across training-defined SKU volume tiers."""
    merged = predictions.merge(
        sku_tiers[["stock_code", "volume_tier"]], on="stock_code", how="left"
    )
    rows = []
    for (tier, model_name), grp in merged.groupby(["volume_tier", "model"], sort=True):
        y = grp["target_sum"].to_numpy(dtype=float)
        p50 = grp["y_pred_p50"].to_numpy(dtype=float)
        pt = grp["y_pred_target"].to_numpy(dtype=float)
        rows.append(
            {
                "volume_tier": str(tier),
                "model": str(model_name),
                "n_obs": int(len(grp)),
                "wape_p50": wape(y, p50),
                "pinball_target": pinball_loss(y, pt, target_quantile),
                "coverage_target": empirical_coverage(y, pt),
            }
        )
    return pd.DataFrame(rows).sort_values(["volume_tier", "pinball_target"]).reset_index(drop=True)
