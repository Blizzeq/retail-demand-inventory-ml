"""Cohort selection, panel densification, causal feature engineering, and purged splits."""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS: tuple[str, ...] = (
    "qty_t",
    "qty_lag_1",
    "qty_lag_2",
    "qty_lag_3",
    "qty_lag_4",
    "qty_lag_8",
    "qty_lag_12",
    "roll_mean_4",
    "roll_std_4",
    "roll_median_4",
    "roll_q80_4",
    "roll_mean_8",
    "roll_std_8",
    "roll_q80_8",
    "roll_mean_12",
    "roll_std_12",
    "roll_q80_12",
    "roll_mean_26",
    "roll_std_26",
    "ewm_mean_4",
    "nonzero_rate_8",
    "nonzero_rate_12",
    "trend_4_12",
    "cv_12",
    "avg_order_qty_4",
    "customers_mean_4",
    "price_t",
    "price_rel_12",
    "sku_age_weeks",
    "sku_hist_mean",
    "sku_hist_std",
    "woy_sin",
    "woy_cos",
    "month_sin",
    "month_cos",
    "is_q4",
)


def select_cohort(
    weekly_panel: pd.DataFrame,
    train_end_week: pd.Timestamp,
    min_active_weeks: int,
    min_total_units: int,
    max_skus: int,
) -> list[str]:
    """Select SKU universe using ONLY history on or before train_end_week.

    Prevents survivorship bias from leaking evaluation-window volume or activity
    into SKU selection.
    """
    cutoff = pd.Timestamp(train_end_week).normalize()
    hist = weekly_panel.loc[weekly_panel["week_start"] <= cutoff]
    if hist.empty:
        raise ValueError(f"No observations on or before train_end_week {cutoff.date()}")

    stats = hist.groupby("stock_code", as_index=False).agg(
        active_weeks=("quantity", lambda s: int((s > 0).sum())),
        total_units=("quantity", "sum"),
    )
    eligible = stats.loc[
        (stats["active_weeks"] >= min_active_weeks) & (stats["total_units"] >= min_total_units)
    ].copy()
    if eligible.empty:
        raise ValueError(
            "No SKUs satisfy cohort filters "
            f"(min_active_weeks={min_active_weeks}, min_total_units={min_total_units})"
        )

    eligible = eligible.sort_values(["total_units", "stock_code"], ascending=[False, True])
    return eligible["stock_code"].head(max_skus).tolist()


def build_dense_panel(
    weekly_panel: pd.DataFrame,
    stock_codes: list[str],
    min_week: pd.Timestamp | None = None,
    max_week: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Create a complete (stock_code, week_start) Monday-aligned grid with zero-filled demand."""
    sub = weekly_panel.loc[weekly_panel["stock_code"].isin(stock_codes)].copy()
    if sub.empty:
        raise ValueError("Filtered weekly panel is empty for selected stock_codes")

    start = pd.Timestamp(min_week).normalize() if min_week is not None else sub["week_start"].min()
    end = pd.Timestamp(max_week).normalize() if max_week is not None else sub["week_start"].max()
    weeks = pd.date_range(start, end, freq="W-MON")

    idx = pd.MultiIndex.from_product(
        [sorted(stock_codes), weeks], names=["stock_code", "week_start"]
    )
    dense = sub.set_index(["stock_code", "week_start"]).reindex(idx).reset_index()

    for col in ("quantity", "revenue", "n_invoices", "n_customers"):
        dense[col] = dense[col].fillna(0.0)
    dense["n_invoices"] = dense["n_invoices"].astype(int)
    dense["n_customers"] = dense["n_customers"].astype(int)

    # Strictly causal price imputation within each SKU.
    dense = dense.sort_values(["stock_code", "week_start"]).reset_index(drop=True)
    dense["avg_unit_price"] = (
        dense.groupby("stock_code", sort=False)["avg_unit_price"].ffill().fillna(0.0)
    )
    return dense


def _add_sku_features(group: pd.DataFrame, protection_window: int) -> pd.DataFrame:
    g = group.sort_values("week_start").copy()
    qty = g["quantity"].astype(float)
    inv = g["n_invoices"].astype(float)
    cust = g["n_customers"].astype(float)
    price = g["avg_unit_price"].astype(float)

    g["qty_t"] = qty
    for lag in (1, 2, 3, 4, 8, 12):
        g[f"qty_lag_{lag}"] = qty.shift(lag).fillna(0.0)

    for win in (4, 8, 12, 26):
        roll = qty.rolling(win, min_periods=1)
        g[f"roll_mean_{win}"] = roll.mean()
        g[f"roll_std_{win}"] = roll.std(ddof=0).fillna(0.0)
        if win == 4:
            g["roll_median_4"] = roll.median()
        if win in (4, 8, 12):
            g[f"roll_q80_{win}"] = roll.quantile(0.80)

    g["ewm_mean_4"] = qty.ewm(span=4, adjust=False).mean()
    is_pos = (qty > 0).astype(float)
    g["nonzero_rate_8"] = is_pos.rolling(8, min_periods=1).mean()
    g["nonzero_rate_12"] = is_pos.rolling(12, min_periods=1).mean()

    g["trend_4_12"] = g["roll_mean_4"] / (g["roll_mean_12"] + 1.0)
    g["cv_12"] = g["roll_std_12"] / (g["roll_mean_12"] + 1.0)

    qty_sum_4 = qty.rolling(4, min_periods=1).sum()
    inv_sum_4 = inv.rolling(4, min_periods=1).sum()
    g["avg_order_qty_4"] = np.where(inv_sum_4 > 0, qty_sum_4 / inv_sum_4, 0.0)
    g["customers_mean_4"] = cust.rolling(4, min_periods=1).mean()

    g["price_t"] = price
    price_roll_12 = price.rolling(12, min_periods=1).mean()
    g["price_rel_12"] = np.where(price_roll_12 > 0, price / price_roll_12, 1.0)

    # Causal SKU age measured from its first positive-demand week up to week t.
    first_pos_idx = np.flatnonzero(qty.to_numpy() > 0)
    positions = np.arange(len(g), dtype=float)
    if len(first_pos_idx) > 0:
        first_pos = float(first_pos_idx[0])
        g["sku_age_weeks"] = np.maximum(0.0, positions - first_pos)
    else:
        g["sku_age_weeks"] = 0.0

    g["sku_hist_mean"] = qty.expanding(min_periods=1).mean()
    g["sku_hist_std"] = qty.expanding(min_periods=1).std(ddof=0).fillna(0.0)

    # Future target: cumulative demand over weeks (t+1 .. t+protection_window).
    # Never referenced by any feature above.
    target = np.zeros(len(g), dtype=float)
    valid = np.ones(len(g), dtype=bool)
    for step in range(1, protection_window + 1):
        shifted = qty.shift(-step)
        valid &= shifted.notna().to_numpy()
        target += shifted.fillna(0.0).to_numpy()
    g["target_sum"] = np.where(valid, target, np.nan)
    return g


def build_features(dense_panel: pd.DataFrame, protection_window: int) -> pd.DataFrame:
    """Build strictly causal features at decision time t (end of week_start).

    Every feature at row t depends solely on observations with week_start <= t.
    Calendar features encode target week (t + 1 week), which is deterministically known at t.
    """
    if protection_window < 1:
        raise ValueError("protection_window must be >= 1")

    parts = [
        _add_sku_features(grp, protection_window=protection_window)
        for _, grp in dense_panel.groupby("stock_code", sort=True)
    ]
    out = pd.concat(parts, ignore_index=True)

    target_next_week = out["week_start"] + pd.Timedelta(days=7)
    woy = target_next_week.dt.isocalendar().week.astype(float)
    month = target_next_week.dt.month.astype(float)
    out["woy_sin"] = np.sin(2.0 * np.pi * woy / 52.0)
    out["woy_cos"] = np.cos(2.0 * np.pi * woy / 52.0)
    out["month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
    out["month_cos"] = np.cos(2.0 * np.pi * month / 12.0)
    out["is_q4"] = (month >= 10).astype(float)

    out = out.sort_values(["stock_code", "week_start"]).reset_index(drop=True)
    return out


def purged_train_mask(
    frame: pd.DataFrame,
    train_end_week: pd.Timestamp,
    protection_window: int,
) -> pd.Series:
    """Return boolean mask keeping only rows whose full target window ends <= train_end_week.

    Enforces: week_start + protection_window weeks <= train_end_week.
    """
    cutoff = pd.Timestamp(train_end_week).normalize()
    target_end = frame["week_start"] + pd.Timedelta(days=7 * protection_window)
    return (target_end <= cutoff) & frame["target_sum"].notna()


def make_walk_forward_origins(
    all_weeks: pd.DatetimeIndex,
    eval_weeks: int,
    protection_window: int,
) -> list[pd.Timestamp]:
    """Return chronological decision origins with complete target observation windows.

    The last eligible origin satisfies origin + protection_window weeks <= max(all_weeks).
    """
    sorted_weeks = pd.DatetimeIndex(sorted(all_weeks.unique()))
    max_week = sorted_weeks[-1]
    eligible = sorted_weeks[sorted_weeks + pd.Timedelta(days=7 * protection_window) <= max_week]
    if len(eligible) <= eval_weeks:
        raise ValueError(
            f"Not enough eligible weeks ({len(eligible)}) for eval_weeks={eval_weeks} "
            f"and protection_window={protection_window}"
        )
    return [pd.Timestamp(w).normalize() for w in eligible[-eval_weeks:]]
