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


def plot_abc_xyz_heatmap(
    abc_xyz_metrics: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Plot 3x3 ABC-XYZ heatmap of LightGBM vs MA(4)+Normal % cost delta and SKU win rate."""
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    _apply_style()
    abc_order = ["A", "B", "C"]
    xyz_order = ["X", "Y", "Z"]
    seg_map = abc_xyz_metrics.set_index("abc_xyz") if not abc_xyz_metrics.empty else pd.DataFrame()

    grid = np.full((3, 3), np.nan, dtype=float)
    for r_i, a in enumerate(abc_order):
        for c_i, x in enumerate(xyz_order):
            seg = f"{a}{x}"
            if seg in seg_map.index:
                val = seg_map.loc[seg, "cost_delta_pct"]
                grid[r_i, c_i] = float(np.asarray(val).item()) if pd.notna(val) else np.nan

    cmap = LinearSegmentedColormap.from_list(
        "cost_delta",
        ["#1D4ED8", "#93C5FD", "#F8FAFC", "#FCA5A5", "#DC2626"],
    )
    finite_vals = grid[np.isfinite(grid)]
    v_abs = max(float(np.max(np.abs(finite_vals))) if len(finite_vals) else 10.0, 5.0)
    v_min = -max(v_abs, 10.0)
    v_max = max(float(np.max(finite_vals)) if len(finite_vals) else 5.0, 5.0)
    norm = TwoSlopeNorm(vmin=v_min, vcenter=0.0, vmax=v_max)

    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)

    for r_i, a in enumerate(abc_order):
        for c_i, x in enumerate(xyz_order):
            seg = f"{a}{x}"
            val = grid[r_i, c_i]
            if np.isnan(val):
                face = "#F1F5F9"
                rect = plt.Rectangle(
                    (c_i - 0.47, r_i - 0.45), 0.94, 0.90, facecolor=face, edgecolor="#CBD5E1"
                )
                ax.add_patch(rect)
                ax.text(
                    c_i, r_i - 0.08, seg, ha="center", va="center", fontsize=10, color="#94A3B8"
                )
                ax.text(
                    c_i,
                    r_i + 0.14,
                    "no SKUs",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="#94A3B8",
                )
                continue

            face = cmap(norm(val))
            edge = "#94A3B8"
            rect = plt.Rectangle(
                (c_i - 0.47, r_i - 0.45), 0.94, 0.90, facecolor=face, edgecolor=edge, linewidth=1.0
            )
            ax.add_patch(rect)
            row = seg_map.loc[seg]
            n_skus = int(np.asarray(row["n_skus"]).item())
            win_rate = float(np.asarray(row["lgb_sku_win_rate"]).item())
            text_color = "white" if val < v_min * 0.65 else "#0F172A"

            ax.text(
                c_i,
                r_i - 0.22,
                f"{val:+.1f}%",
                ha="center",
                va="center",
                fontsize=14,
                fontweight="bold",
                color=text_color,
            )
            ax.text(
                c_i,
                r_i + 0.03,
                f"n = {n_skus} SKUs | win {win_rate * 100:.0f}%",
                ha="center",
                va="center",
                fontsize=8.6,
                color=text_color,
            )
            if val > 0:
                tag = "MA(4) wins"
            elif win_rate < 0.5:
                tag = "tail-driven"
            else:
                tag = "ML wins"
            ax.text(
                c_i,
                r_i + 0.25,
                tag,
                ha="center",
                va="center",
                fontsize=8.2,
                style="italic",
                color=text_color,
            )

    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(2.55, -0.55)
    ax.set_xticks(
        [0, 1, 2], ["X (CV < 0.50)\nSmooth", "Y (0.50-1.00)\nVariable", "Z (CV > 1.00)\nLumpy"]
    )
    ax.set_yticks([0, 1, 2], ["A\nTop 80% rev", "B\nNext 15% rev", "C\nBottom 5% rev"])
    ax.tick_params(length=0, labelsize=9.5)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.042, pad=0.03)
    cbar.set_label("Total cost delta (LGB - MA) / MA (%)")

    ax.set_title(
        "ABC-XYZ Cost Delta: LightGBM vs MA(4)+Normal (L=1, b/h=4)",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    fig.text(
        0.5,
        -0.01,
        "Blue = LightGBM cheaper in aggregate. Red = MA(4)+Normal cheaper. "
        "'tail-driven' = lower total cost, <50% SKU win rate.",
        ha="center",
        fontsize=8.4,
        color="#475569",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _pick_replay_skus(sku_breakdown: pd.DataFrame) -> list[tuple[str, str]]:
    """Select one clear LightGBM win (prefer AY) and one MA(4) win (prefer AX)."""
    df = sku_breakdown.copy()
    df["savings"] = df["ma_cost"] - df["lgb_cost"]
    picks: list[tuple[str, str]] = []

    ay_wins = df.loc[(df["abc_xyz"] == "AY") & (df["savings"] > 0)].sort_values(
        "savings", ascending=False
    )
    if not ay_wins.empty:
        row = ay_wins.iloc[0]
        picks.append(
            (
                str(row["stock_code"]),
                f"{row['stock_code']} ({row['abc_xyz']}, LGB saves {row['savings']:,.0f})",
            )
        )
    else:
        best = df.sort_values("savings", ascending=False).iloc[0]
        picks.append(
            (
                str(best["stock_code"]),
                f"{best['stock_code']} ({best['abc_xyz']}, LGB saves {best['savings']:,.0f})",
            )
        )

    ax_losses = df.loc[(df["abc_xyz"] == "AX") & (df["savings"] < 0)].sort_values("savings")
    if not ax_losses.empty:
        row = ax_losses.iloc[0]
        picks.append(
            (
                str(row["stock_code"]),
                f"{row['stock_code']} ({row['abc_xyz']}, MA saves {-row['savings']:,.0f})",
            )
        )
    else:
        used = {p[0] for p in picks}
        rest = df.loc[~df["stock_code"].isin(used)].sort_values("savings")
        if not rest.empty:
            row = rest.iloc[0]
            label = (
                f"MA saves {-row['savings']:,.0f}"
                if float(row["savings"]) < 0
                else f"LGB saves {row['savings']:,.0f}"
            )
            picks.append(
                (str(row["stock_code"]), f"{row['stock_code']} ({row['abc_xyz']}, {label})")
            )
    return picks


def plot_sku_inventory_replay(
    weekly_ledger: pd.DataFrame,
    predictions: pd.DataFrame,
    sku_breakdown: pd.DataFrame,
    out_path: Path,
) -> tuple[Path, list[str]]:
    """Plot 26-week forecast vs actual and inventory/lost-sales replay for 2 contrasting SKUs."""
    _apply_style()
    picks = _pick_replay_skus(sku_breakdown)
    n_cols = len(picks)
    fig, axes = plt.subplots(2, n_cols, figsize=(6.8 * n_cols, 6.4), sharex="col")
    if n_cols == 1:
        axes = axes.reshape(2, 1)

    for col_idx, (sku, title) in enumerate(picks):
        ax_top = axes[0, col_idx]
        ax_bot = axes[1, col_idx]

        p_lgb = predictions.loc[
            (predictions["stock_code"] == sku) & (predictions["model"] == "lightgbm_quantile")
        ].sort_values("origin_week")
        p_ma = predictions.loc[
            (predictions["stock_code"] == sku) & (predictions["model"] == "moving_avg_normal")
        ].sort_values("origin_week")

        ax_top.fill_between(
            p_lgb["origin_week"],
            p_lgb["y_pred_p50"],
            p_lgb["y_pred_target"],
            color="#93C5FD",
            alpha=0.45,
            label="LGB P50-P80 band",
        )
        ax_top.plot(
            p_lgb["origin_week"],
            p_lgb["y_pred_target"],
            color="#1D4ED8",
            linewidth=1.9,
            label="LGB q*=0.80",
        )
        if not p_ma.empty:
            ax_top.plot(
                p_ma["origin_week"],
                p_ma["y_pred_target"],
                color="#6B7280",
                linestyle="--",
                linewidth=1.6,
                label="MA(4) q*=0.80",
            )
        ax_top.plot(
            p_lgb["origin_week"],
            p_lgb["target_sum"],
            color="#111827",
            marker="o",
            markersize=3.2,
            linewidth=1.8,
            label="Actual 2-week sum",
        )
        ax_top.set_title(title, fontsize=11, fontweight="bold")
        if col_idx == 0:
            ax_top.set_ylabel("2-week demand (units)")
        ax_top.legend(frameon=True, fontsize=7.6, loc="upper right")

        l_lgb = weekly_ledger.loc[
            (weekly_ledger["stock_code"] == sku) & (weekly_ledger["model"] == "lightgbm_quantile")
        ].sort_values("week_start")
        l_ma = weekly_ledger.loc[
            (weekly_ledger["stock_code"] == sku) & (weekly_ledger["model"] == "moving_avg_normal")
        ].sort_values("week_start")

        ax_bot.plot(
            l_lgb["week_start"],
            l_lgb["on_hand_end"],
            color="#1D4ED8",
            linewidth=1.9,
            label="LGB ending stock",
        )
        ax_bot.plot(
            l_ma["week_start"],
            l_ma["on_hand_end"],
            color="#6B7280",
            linestyle="--",
            linewidth=1.7,
            label="MA(4) ending stock",
        )
        ax_bot.bar(
            l_lgb["week_start"],
            -l_lgb["lost_sales"],
            width=4.0,
            color="#EF4444",
            alpha=0.75,
            label="LGB lost sales (below 0)",
        )
        ax_bot.axhline(0.0, color="#334155", linewidth=0.9)
        if col_idx == 0:
            ax_bot.set_ylabel("On-hand / -lost sales (units)")
        ax_bot.set_xlabel("Week start")
        ax_bot.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
        ax_bot.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax_bot.tick_params(axis="x", rotation=22)
        ax_bot.legend(frameon=True, fontsize=7.6, loc="lower right")

    fig.suptitle(
        "Warehouse Replay: Strong ML Win vs Smooth Item Where MA(4) Wins",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path, [p[0] for p in picks]


def plot_sku_delta_distribution(
    sku_breakdown: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Plot sorted per-SKU net savings and cumulative share of total net savings."""
    _apply_style()
    df = sku_breakdown.copy()
    df["savings"] = (df["ma_cost"] - df["lgb_cost"]).astype(float)
    df = df.sort_values("savings", ascending=False).reset_index(drop=True)

    n_skus = len(df)
    n_lgb_win = int((df["savings"] > 0).sum())
    n_ma_win = n_skus - n_lgb_win
    total_net = float(df["savings"].sum())
    top10_sum = float(df["savings"].head(min(10, n_skus)).sum())
    top10_share = (top10_sum / total_net * 100.0) if total_net != 0 else 0.0

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.7))
    x = np.arange(1, n_skus + 1)
    sav_k = df["savings"].to_numpy() / 1000.0
    bar_colors = np.where(sav_k > 0, "#1D4ED8", "#DC2626")

    axes[0].bar(x, sav_k, width=1.0, color=bar_colors, edgecolor="none")
    axes[0].axhline(0.0, color="#0F172A", linewidth=0.9)
    axes[0].axvline(n_lgb_win + 0.5, color="#475569", linestyle=":", linewidth=1.2)
    axes[0].set_xlabel("SKUs ranked by net savings (MA cost - LGB cost)")
    axes[0].set_ylabel("Net savings (thousand cost units)")
    axes[0].set_title(f"Per-SKU Savings: {n_lgb_win} LGB wins vs {n_ma_win} MA wins/ties")

    if n_skus >= 5:
        axes[0].set_ylim(float(sav_k.min()) * 1.18, float(sav_k.max()) * 1.12)
        top1 = df.iloc[0]
        axes[0].annotate(
            f"{top1['stock_code']} ({top1['abc_xyz']})\n+{top1['savings'] / 1000:.1f}k",
            xy=(1, top1["savings"] / 1000.0),
            xytext=(38, -14),
            textcoords="offset points",
            fontsize=8.0,
            color="#1E3A8A",
            arrowprops={"arrowstyle": "->", "color": "#1E3A8A", "lw": 0.9},
        )
        top3 = df.iloc[2]
        axes[0].annotate(
            f"{top3['stock_code']} ({top3['abc_xyz']})\n+{top3['savings'] / 1000:.1f}k",
            xy=(3, top3["savings"] / 1000.0),
            xytext=(48, -28),
            textcoords="offset points",
            fontsize=7.8,
            color="#1E3A8A",
            arrowprops={"arrowstyle": "->", "color": "#1E3A8A", "lw": 0.9},
        )
        worst = df.iloc[-1]
        if float(worst["savings"]) < 0:
            axes[0].annotate(
                f"{worst['stock_code']} ({worst['abc_xyz']})\n{worst['savings'] / 1000:.1f}k",
                xy=(n_skus, worst["savings"] / 1000.0),
                xytext=(-78, -6),
                textcoords="offset points",
                fontsize=7.8,
                color="#991B1B",
                arrowprops={"arrowstyle": "->", "color": "#991B1B", "lw": 0.9},
            )

    cum_pct = (
        np.cumsum(df["savings"].to_numpy()) / total_net * 100.0
        if total_net > 0
        else np.zeros(n_skus)
    )
    axes[1].plot(x, cum_pct, color="#1D4ED8", linewidth=2.2, label="Cumulative net savings")
    axes[1].axhline(
        100.0, color="#475569", linestyle="--", linewidth=1.2, label="100% total net gain"
    )
    if n_skus >= 10:
        axes[1].scatter([10], [cum_pct[9]], color="#1D4ED8", edgecolor="white", s=70, zorder=5)
        axes[1].annotate(
            f"Top 10 SKUs:\n{top10_share:.1f}% of net gain",
            xy=(10, cum_pct[9]),
            xytext=(28, -18),
            textcoords="offset points",
            fontsize=8.3,
            color="#1E3A8A",
            fontweight="bold",
            arrowprops={"arrowstyle": "->", "color": "#1E3A8A", "lw": 0.9},
        )
    axes[1].set_xlabel("Number of SKUs (sorted best to worst)")
    axes[1].set_ylabel("Share of total net savings (%)")
    axes[1].set_title(f"Concentration of Gains (total net = {total_net / 1000:,.1f}k)")
    axes[1].legend(frameon=True, fontsize=8.3, loc="lower left")

    fig.suptitle(
        "How LightGBM Savings Distribute Across All SKUs",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_calibration_and_drift(
    calibration_df: pd.DataFrame,
    features_df: pd.DataFrame,
    monitor_report: dict[str, object],
    out_path: Path,
) -> Path:
    """Plot quantile reliability curve and Q4 reference vs current shift for max-PSI feature."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.7))

    # Left: reliability / calibration curve
    axes[0].plot(
        [0.48, 0.97],
        [0.48, 0.97],
        color="#111827",
        linestyle="--",
        linewidth=1.4,
        label="Ideal calibration (y = x)",
    )
    for model_name in ("lightgbm_quantile", "moving_avg_normal"):
        sub = calibration_df.loc[calibration_df["model"] == model_name].sort_values(
            "policy_quantile"
        )
        if sub.empty:
            continue
        axes[0].plot(
            sub["policy_quantile"],
            sub["empirical_coverage"],
            color=MODEL_COLORS.get(model_name, "#475569"),
            marker="o",
            linewidth=2.1,
            label=MODEL_LABELS.get(model_name, model_name),
        )
    axes[0].set_xlim(0.47, 0.98)
    axes[0].set_ylim(0.45, 1.00)
    axes[0].set_xlabel("Nominal target quantile q")
    axes[0].set_ylabel("Empirical coverage P(y <= y_hat)")
    axes[0].set_title("Quantile Calibration Curve (H = 2 weeks)")
    axes[0].legend(frameon=True, fontsize=8.4, loc="upper left")

    # Right: distribution shift for highest-PSI feature
    drift_info = monitor_report.get("feature_drift", {})
    ref_win = monitor_report.get("reference_window", {})
    cur_win = monitor_report.get("current_window", {})
    top_feat = "roll_mean_4"
    top_psi = 0.0
    if isinstance(drift_info, dict) and drift_info:
        top_feat = max(
            drift_info.keys(),
            key=lambda k: (
                float(drift_info[k].get("psi", 0.0)) if isinstance(drift_info[k], dict) else 0.0
            ),
        )
        top_psi = (
            float(drift_info[top_feat].get("psi", 0.0))
            if isinstance(drift_info[top_feat], dict)
            else 0.0
        )

    if (
        isinstance(ref_win, dict)
        and isinstance(cur_win, dict)
        and "start" in ref_win
        and "start" in cur_win
    ):
        ref_vals = features_df.loc[
            (features_df["week_start"] >= pd.Timestamp(ref_win["start"]))
            & (features_df["week_start"] <= pd.Timestamp(ref_win["end"])),
            top_feat,
        ].to_numpy(dtype=float)
        cur_vals = features_df.loc[
            (features_df["week_start"] >= pd.Timestamp(cur_win["start"]))
            & (features_df["week_start"] <= pd.Timestamp(cur_win["end"])),
            top_feat,
        ].to_numpy(dtype=float)
    else:
        ref_vals = features_df[top_feat].to_numpy(dtype=float)
        cur_vals = ref_vals

    all_pos = np.concatenate([np.maximum(ref_vals, 0.0), np.maximum(cur_vals, 0.0)])
    cap = float(np.quantile(all_pos, 0.98)) if len(all_pos) else 100.0
    cap = max(cap, 1.0)
    bins = np.linspace(0.0, cap, 28)
    axes[1].hist(
        np.clip(ref_vals, 0.0, cap),
        bins=bins,
        density=True,
        alpha=0.45,
        color="#64748B",
        label=f"Ref mean = {float(np.mean(ref_vals)):.1f}",
    )
    axes[1].hist(
        np.clip(cur_vals, 0.0, cap),
        bins=bins,
        density=True,
        alpha=0.45,
        color="#1D4ED8",
        label=f"Q4 cur mean = {float(np.mean(cur_vals)):.1f}",
    )
    axes[1].axvline(float(np.mean(ref_vals)), color="#475569", linestyle="--", linewidth=1.4)
    axes[1].axvline(float(np.mean(cur_vals)), color="#1D4ED8", linestyle="--", linewidth=1.4)
    axes[1].set_xlabel(f"{top_feat} (clipped at P98 = {cap:.0f} units)")
    axes[1].set_ylabel("Density")
    axes[1].set_title(f"Highest-PSI Feature Shift: {top_feat} (PSI = {top_psi:.4f})")
    axes[1].legend(frameon=True, fontsize=8.4, loc="upper right")

    fig.suptitle(
        "Forecast Calibration and Monitoring Drift Check",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path
