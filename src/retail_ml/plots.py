"""Publication-quality diagnostic figures for forecasting and inventory backtests."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODEL_LABELS = {
    "moving_avg_normal": "MA(4) + Normal",
    "sku_empirical_quantile": "SKU Empirical Q",
    "ridge_log_quantile": "Ridge (log1p)",
    "lightgbm_quantile": "LightGBM Quantile",
    "oracle": "Oracle (cost lower bound)",
}

MODEL_COLORS = {
    "moving_avg_normal": "#6B7280",
    "sku_empirical_quantile": "#0F766E",
    "ridge_log_quantile": "#D97706",
    "lightgbm_quantile": "#1D4ED8",
    "oracle": "#111827",
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#CBD5E1",
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.7,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
        }
    )


def plot_walkforward_metrics(
    forecast_metrics: pd.DataFrame,
    target_quantile: float,
    out_path: Path,
) -> Path:
    """Plot Pinball Loss (q*), WAPE (P50), and empirical coverage vs target q*."""
    _apply_style()
    df = forecast_metrics.sort_values("pinball_target").reset_index(drop=True)
    labels = [MODEL_LABELS.get(m, m) for m in df["model"]]
    colors = [MODEL_COLORS.get(m, "#475569") for m in df["model"]]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
    y_pos = np.arange(len(df))

    # Pinball loss at q*
    axes[0].barh(y_pos, df["pinball_target"], color=colors, height=0.6)
    axes[0].set_yticks(y_pos, labels)
    axes[0].invert_yaxis()
    axes[0].set_xlabel(f"Pinball Loss at q* = {target_quantile:.2f} (units)")
    axes[0].set_title("Quantile Loss (lower is better)")
    for i, val in enumerate(df["pinball_target"]):
        axes[0].text(
            val + df["pinball_target"].max() * 0.02, i, f"{val:.2f}", va="center", fontsize=9
        )
    axes[0].set_xlim(0, df["pinball_target"].max() * 1.22)

    # WAPE at P50
    axes[1].barh(y_pos, df["wape_p50"] * 100.0, color=colors, height=0.6)
    axes[1].set_yticks(y_pos, [""] * len(df))
    axes[1].invert_yaxis()
    axes[1].set_xlabel("WAPE at P50 (%)")
    axes[1].set_title("Median Error (lower is better)")
    for i, val in enumerate(df["wape_p50"] * 100.0):
        axes[1].text(
            val + (df["wape_p50"].max() * 100.0) * 0.02, i, f"{val:.1f}%", va="center", fontsize=9
        )
    axes[1].set_xlim(0, df["wape_p50"].max() * 122.0)

    # Empirical coverage at q*
    axes[2].barh(y_pos, df["coverage_target"] * 100.0, color=colors, height=0.6)
    axes[2].axvline(
        target_quantile * 100.0,
        color="#DC2626",
        linestyle="--",
        linewidth=1.5,
        label=f"Target q* = {target_quantile * 100:.0f}%",
    )
    axes[2].set_yticks(y_pos, [""] * len(df))
    axes[2].invert_yaxis()
    axes[2].set_xlabel("Empirical Coverage P(y <= y_hat) (%)")
    axes[2].set_title("Calibration at q*")
    axes[2].set_xlim(0, 105)
    for i, val in enumerate(df["coverage_target"] * 100.0):
        axes[2].text(val + 1.5, i, f"{val:.1f}%", va="center", fontsize=9)
    axes[2].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False)

    fig.suptitle(
        "Out-of-Sample Walk-Forward Forecast Metrics (2-week protection window)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_inventory_cost_tradeoff(
    sim_summary: pd.DataFrame,
    sensitivity_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Plot stacked holding vs stockout costs and b/h cost-ratio sensitivity."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8))

    df = sim_summary.sort_values("total_cost").reset_index(drop=True)
    labels = [MODEL_LABELS.get(m, m) for m in df["model"]]
    x = np.arange(len(df))

    hold = df["holding_cost"].to_numpy() / 1000.0
    stock = df["stockout_cost"].to_numpy() / 1000.0
    axes[0].bar(x, hold, color="#3B82F6", width=0.58, label="Holding cost")
    axes[0].bar(x, stock, bottom=hold, color="#EF4444", width=0.58, label="Stockout penalty")
    axes[0].set_xticks(x, labels, rotation=18, ha="right")
    axes[0].set_ylabel("Total simulated cost (thousands)")
    axes[0].set_title("Baseline Backtest Cost Breakdown (L=1, b/h=4)")
    axes[0].legend(frameon=True)
    max_total = float((hold + stock).max())
    for i, (h_val, s_val, fr) in enumerate(zip(hold, stock, df["fill_rate"], strict=True)):
        tot = h_val + s_val
        axes[0].text(
            i,
            tot + max_total * 0.02,
            f"{tot:.0f}k\n({fr * 100:.1f}% fill)",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    axes[0].set_ylim(0, max_total * 1.24)

    # b/h sensitivity curve (for default lead time L=1)
    min_lt = int(sensitivity_df["lead_time"].min())
    sens_lt = sensitivity_df.loc[sensitivity_df["lead_time"] == min_lt]
    for model_name in sens_lt["model"].unique():
        sub = sens_lt.loc[sens_lt["model"] == model_name].sort_values("b_over_h")
        linestyle = "--" if model_name == "oracle" else "-"
        marker = "s" if model_name == "lightgbm_quantile" else "o"
        axes[1].plot(
            sub["b_over_h"],
            sub["total_cost"] / 1000.0,
            label=MODEL_LABELS.get(model_name, model_name),
            color=MODEL_COLORS.get(model_name, "#475569"),
            linestyle=linestyle,
            marker=marker,
            linewidth=2.0,
        )
    axes[1].set_xlabel("Stockout-to-holding cost ratio (b / h)")
    axes[1].set_ylabel("Total simulated cost (thousands)")
    axes[1].set_title(f"Cost Sensitivity Across b/h Ratios (L={min_lt})")
    axes[1].set_xticks(sorted(sens_lt["b_over_h"].unique()))
    axes[1].legend(
        frameon=True,
        fontsize=8.3,
        loc="lower center",
        bbox_to_anchor=(0.56, 0.14),
        ncol=2,
    )

    fig.suptitle(
        "Lost-Sales Periodic-Review (R, S) Inventory Simulation",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_sku_error_and_forecast(
    predictions: pd.DataFrame,
    tier_metrics: pd.DataFrame,
    target_quantile: float,
    out_path: Path,
) -> Path:
    """Plot volume-tier Pinball Loss breakdown and an example SKU probabilistic fan."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.7))

    # Left: pinball loss by volume tier for each model
    tier_order = ["high_volume", "mid_volume", "low_volume"]
    present_tiers = [t for t in tier_order if t in tier_metrics["volume_tier"].values]
    models = [
        m
        for m in (
            "moving_avg_normal",
            "sku_empirical_quantile",
            "ridge_log_quantile",
            "lightgbm_quantile",
        )
        if m in tier_metrics["model"].values
    ]
    x = np.arange(len(present_tiers))
    width = 0.8 / max(len(models), 1)
    for idx, model_name in enumerate(models):
        sub = tier_metrics.loc[tier_metrics["model"] == model_name].set_index("volume_tier")
        vals = [
            float(np.asarray(sub.loc[t, "pinball_target"]).item()) if t in sub.index else 0.0
            for t in present_tiers
        ]
        offset = (idx - (len(models) - 1) / 2.0) * width
        axes[0].bar(
            x + offset,
            vals,
            width=width * 0.92,
            color=MODEL_COLORS.get(model_name, "#475569"),
            label=MODEL_LABELS.get(model_name, model_name),
        )
    axes[0].set_xticks(x, [t.replace("_", " ").title() for t in present_tiers])
    axes[0].set_ylabel(f"Pinball Loss at q* = {target_quantile:.2f} (units)")
    axes[0].set_title("Forecast Loss by Training-Period Volume Tier")
    axes[0].legend(frameon=True, fontsize=8.5)

    # Right: aggregate weekly portfolio forecast vs realized protection-window demand for LightGBM
    lgb_df = predictions.loc[predictions["model"] == "lightgbm_quantile"]
    if lgb_df.empty:
        lgb_df = predictions.loc[predictions["model"] == predictions["model"].iloc[0]]
    agg = (
        lgb_df.groupby("origin_week", as_index=False)[
            ["target_sum", "y_pred_p50", "y_pred_target", "y_pred_p90"]
        ]
        .sum()
        .sort_values("origin_week")
    )
    ma_df = predictions.loc[predictions["model"] == "moving_avg_normal"]
    ma_agg = (
        ma_df.groupby("origin_week", as_index=False)[["y_pred_target"]]
        .sum()
        .sort_values("origin_week")
        if not ma_df.empty
        else None
    )

    axes[1].fill_between(
        agg["origin_week"],
        agg["y_pred_p50"] / 1000.0,
        agg["y_pred_p90"] / 1000.0,
        color="#93C5FD",
        alpha=0.45,
        label="LightGBM P50-P90 band",
    )
    axes[1].plot(
        agg["origin_week"],
        agg["y_pred_target"] / 1000.0,
        color="#1D4ED8",
        linewidth=2.0,
        label=f"LightGBM q*={target_quantile:.2f}",
    )
    if ma_agg is not None:
        axes[1].plot(
            ma_agg["origin_week"],
            ma_agg["y_pred_target"] / 1000.0,
            color="#6B7280",
            linestyle=":",
            linewidth=1.8,
            label=f"MA(4)+Normal q*={target_quantile:.2f}",
        )
    axes[1].plot(
        agg["origin_week"],
        agg["target_sum"] / 1000.0,
        color="#111827",
        linewidth=2.0,
        marker="o",
        markersize=3.5,
        label="Actual 2-week demand",
    )
    axes[1].set_ylabel("Total cohort demand (thousand units)")
    axes[1].set_xlabel("Decision origin week")
    axes[1].set_title("Portfolio Protection-Window Demand vs Forecasts")
    axes[1].xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axes[1].tick_params(axis="x", rotation=22)
    axes[1].legend(frameon=True, fontsize=8.3, loc="upper left")

    fig.suptitle(
        "Segment Diagnostics and Aggregate Forecast Tracking",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_newsvendor_vs_lost_sales(
    quantile_sweep: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Plot total simulated cost vs policy quantile against single-period Newsvendor q*."""
    _apply_style()
    ratios = sorted(quantile_sweep["b_over_h"].unique().tolist())
    n_panels = max(len(ratios), 1)
    fig, axes = plt.subplots(1, n_panels, figsize=(4.5 * n_panels, 4.4), sharey=False)
    axes_list = [axes] if n_panels == 1 else list(axes)

    for ax, ratio in zip(axes_list, ratios, strict=True):
        sub = quantile_sweep.loc[quantile_sweep["b_over_h"] == ratio]
        q_star = float(ratio) / (float(ratio) + 1.0)
        ax.axvline(
            q_star,
            color="#DC2626",
            linestyle="--",
            linewidth=1.5,
            label="Newsvendor q* = b/(b+h)",
        )
        for model_name in ("lightgbm_quantile", "moving_avg_normal"):
            msub = sub.loc[sub["model"] == model_name].sort_values("policy_quantile")
            if msub.empty:
                continue
            q_vals = msub["policy_quantile"].to_numpy(dtype=float)
            c_vals = msub["total_cost"].to_numpy(dtype=float) / 1000.0
            ax.plot(
                q_vals,
                c_vals,
                color=MODEL_COLORS.get(model_name, "#475569"),
                marker="o",
                linewidth=2.0,
                label=MODEL_LABELS.get(model_name, model_name),
            )
            if model_name == "lightgbm_quantile":
                best_idx = int(np.argmin(c_vals))
                best_q = float(q_vals[best_idx])
                best_c = float(c_vals[best_idx])
                ax.scatter(
                    [best_q],
                    [best_c],
                    color="#1D4ED8",
                    edgecolor="white",
                    s=110,
                    zorder=5,
                    label="LGB min cost",
                )
                x_off = 24 if best_q < 0.55 else 0
                ax.annotate(
                    f"min @ {best_q:.2f}\n({best_c:.0f}k)",
                    xy=(best_q, best_c),
                    xytext=(x_off, -28),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8.2,
                    color="#1E3A8A",
                    fontweight="bold",
                )
        ax.set_title(f"b / h = {float(ratio):.0f}")
        ax.set_xlabel("Order-up-to quantile q")
        if ax is axes_list[0]:
            ax.set_ylabel("Total simulated cost (thousands)")
        ax.set_xlim(0.47, 0.98)
        y_min, y_max = ax.get_ylim()
        span = max(y_max - y_min, 100.0)
        ax.set_ylim(y_min - span * 0.22, y_max + span * 0.08)

    handles, labels = axes_list[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.05),
        ncol=4,
        frameon=False,
        fontsize=9.0,
    )
    fig.suptitle(
        "Empirical Cost-Minimizing Quantile vs Single-Period Newsvendor q* = b / (b + h)",
        fontsize=12.5,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path
