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


def assign_abc_xyz(
    dense_panel: pd.DataFrame,
    stock_codes: list[str],
    train_end_week: pd.Timestamp,
) -> pd.DataFrame:
    """Assign causal ABC-XYZ demand classes using only history <= train_end_week.

    ABC uses cumulative share of training-period revenue (falling back to unit volume
    if total revenue is zero): A <= 80%, B <= 95%, C > 95%.
    XYZ uses weekly demand coefficient of variation (std / mean) over the dense grid
    starting from each SKU's first positive week: X < 0.50, Y in [0.50, 1.00], Z > 1.00.
    """
    cutoff = pd.Timestamp(train_end_week).normalize()
    hist = dense_panel.loc[
        dense_panel["stock_code"].isin(stock_codes) & (dense_panel["week_start"] <= cutoff)
    ].copy()

    rows = []
    for code in sorted(stock_codes):
        grp = hist.loc[hist["stock_code"] == code].sort_values("week_start")
        qty = grp["quantity"].to_numpy(dtype=float)
        rev = grp["revenue"].to_numpy(dtype=float) if "revenue" in grp.columns else qty
        total_units = float(qty.sum())
        total_rev = float(rev.sum())

        pos_idx = np.flatnonzero(qty > 0.0)
        if len(pos_idx) == 0:
            mean_q = 0.0
            cv = float("inf")
        else:
            active_qty = qty[pos_idx[0] :]
            mean_q = float(np.mean(active_qty))
            std_q = float(np.std(active_qty, ddof=0))
            cv = std_q / mean_q if mean_q > 0.0 else float("inf")

        if cv < 0.50:
            xyz = "X"
        elif cv <= 1.00:
            xyz = "Y"
        else:
            xyz = "Z"

        rows.append(
            {
                "stock_code": str(code),
                "train_total_units": total_units,
                "train_total_revenue": total_rev,
                "train_weekly_mean": mean_q,
                "train_cv": float(cv) if np.isfinite(cv) else 99.99,
                "xyz_class": xyz,
            }
        )

    out = pd.DataFrame(rows)
    value_col = (
        "train_total_revenue"
        if float(out["train_total_revenue"].sum()) > 0
        else "train_total_units"
    )
    out = out.sort_values([value_col, "stock_code"], ascending=[False, True]).reset_index(drop=True)
    total_val = float(out[value_col].sum())
    if total_val <= 0.0:
        out["abc_share"] = 0.0
        out["abc_cum_share"] = 1.0
        out["abc_class"] = "C"
    else:
        out["abc_share"] = out[value_col] / total_val
        prior_cum = out["abc_share"].cumsum() - out["abc_share"]
        out["abc_cum_share"] = out["abc_share"].cumsum()
        out["abc_class"] = np.where(prior_cum < 0.80, "A", np.where(prior_cum < 0.95, "B", "C"))
    out["abc_xyz"] = out["abc_class"].astype(str) + out["xyz_class"].astype(str)
    return out


def score_by_abc_xyz(
    predictions: pd.DataFrame,
    abc_xyz_df: pd.DataFrame,
    sku_summary: pd.DataFrame | None,
    target_quantile: float,
) -> pd.DataFrame:
    """Summarize forecast accuracy and simulated cost comparison by ABC-XYZ segment."""
    merged = predictions.merge(
        abc_xyz_df[["stock_code", "abc_class", "xyz_class", "abc_xyz"]],
        on="stock_code",
        how="left",
    )
    cost_lookup: pd.DataFrame | None = None
    if sku_summary is not None and not sku_summary.empty:
        piv = sku_summary.pivot(index="stock_code", columns="model", values="total_cost")
        if {"lightgbm_quantile", "moving_avg_normal"}.issubset(piv.columns):
            cost_lookup = (
                piv[["lightgbm_quantile", "moving_avg_normal"]]
                .reset_index()
                .merge(abc_xyz_df[["stock_code", "abc_xyz"]], on="stock_code", how="left")
            )

    rows = []
    for seg, seg_grp in merged.groupby("abc_xyz", sort=True):
        n_skus = int(seg_grp["stock_code"].nunique())
        lgb = seg_grp.loc[seg_grp["model"] == "lightgbm_quantile"]
        ma = seg_grp.loc[seg_grp["model"] == "moving_avg_normal"]
        if lgb.empty or ma.empty:
            continue

        y_l = lgb["target_sum"].to_numpy(dtype=float)
        y_m = ma["target_sum"].to_numpy(dtype=float)
        pb_l = pinball_loss(y_l, lgb["y_pred_target"].to_numpy(dtype=float), target_quantile)
        pb_m = pinball_loss(y_m, ma["y_pred_target"].to_numpy(dtype=float), target_quantile)
        wape_l = wape(y_l, lgb["y_pred_p50"].to_numpy(dtype=float))
        wape_m = wape(y_m, ma["y_pred_p50"].to_numpy(dtype=float))
        cov_l = empirical_coverage(y_l, lgb["y_pred_target"].to_numpy(dtype=float))

        lgb_cost = float("nan")
        ma_cost = float("nan")
        lgb_win_rate = float("nan")
        if cost_lookup is not None:
            c_sub = cost_lookup.loc[cost_lookup["abc_xyz"] == seg]
            if not c_sub.empty:
                lgb_cost = float(c_sub["lightgbm_quantile"].sum())
                ma_cost = float(c_sub["moving_avg_normal"].sum())
                lgb_win_rate = float(
                    (c_sub["lightgbm_quantile"] < c_sub["moving_avg_normal"]).mean()
                )

        rows.append(
            {
                "abc_xyz": str(seg),
                "n_skus": n_skus,
                "n_obs_per_model": int(len(lgb)),
                "lgb_wape_p50": wape_l,
                "ma_wape_p50": wape_m,
                "lgb_pinball_target": pb_l,
                "ma_pinball_target": pb_m,
                "pinball_delta_pct": ((pb_l / pb_m) - 1.0) * 100.0 if pb_m > 0 else 0.0,
                "lgb_coverage_target": cov_l,
                "lgb_total_cost": lgb_cost,
                "ma_total_cost": ma_cost,
                "cost_delta_pct": (
                    ((lgb_cost / ma_cost) - 1.0) * 100.0
                    if np.isfinite(ma_cost) and ma_cost > 0
                    else float("nan")
                ),
                "lgb_sku_win_rate": lgb_win_rate,
            }
        )
    return pd.DataFrame(rows).sort_values("abc_xyz").reset_index(drop=True)
