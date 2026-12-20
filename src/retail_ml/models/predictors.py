"""Forecasting baselines and quantile ML models for protection-window demand."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _enforce_monotonic_non_negative(
    preds: dict[float, np.ndarray], quantiles: tuple[float, ...]
) -> dict[float, np.ndarray]:
    ordered_q = sorted(quantiles)
    stacked = np.vstack([np.maximum(0.0, preds[q]) for q in ordered_q])
    stacked = np.maximum.accumulate(stacked, axis=0)
    return {q: stacked[i] for i, q in enumerate(ordered_q)}


class QuantileModel(Protocol):
    name: str

    def fit(self, train_df: pd.DataFrame, feature_cols: tuple[str, ...]) -> None: ...

    def predict(
        self, eval_df: pd.DataFrame, feature_cols: tuple[str, ...]
    ) -> dict[float, np.ndarray]: ...


@dataclass
class MovingAvgNormalBaseline:
    """Textbook periodic-review baseline: H * MA(4) + z(q) * sqrt(H) * STD(12)."""

    protection_window: int
    quantiles: tuple[float, ...]
    name: str = "moving_avg_normal"

    def fit(self, train_df: pd.DataFrame, feature_cols: tuple[str, ...]) -> None:
        return None

    def predict(
        self, eval_df: pd.DataFrame, feature_cols: tuple[str, ...]
    ) -> dict[float, np.ndarray]:
        h = float(self.protection_window)
        mean_h = h * eval_df["roll_mean_4"].to_numpy(dtype=float)
        std_h = np.sqrt(h) * eval_df["roll_std_12"].to_numpy(dtype=float)
        raw = {q: mean_h + float(norm.ppf(q)) * std_h for q in self.quantiles}
        return _enforce_monotonic_non_negative(raw, self.quantiles)


@dataclass
class EmpiricalSkuQuantileBaseline:
    """Non-parametric SKU-level empirical quantile of purged historical H-week sums."""

    quantiles: tuple[float, ...]
    name: str = "sku_empirical_quantile"

    def __post_init__(self) -> None:
        self._sku_quantiles: dict[str, dict[float, float]] = {}
        self._global_quantiles: dict[float, float] = {}

    def fit(self, train_df: pd.DataFrame, feature_cols: tuple[str, ...]) -> None:
        self._sku_quantiles = {}
        for q in self.quantiles:
            self._global_quantiles[q] = float(np.quantile(train_df["target_sum"].to_numpy(), q))
        for code, grp in train_df.groupby("stock_code", sort=False):
            vals = grp["target_sum"].to_numpy(dtype=float)
            self._sku_quantiles[str(code)] = {
                q: float(np.quantile(vals, q)) for q in self.quantiles
            }

    def predict(
        self, eval_df: pd.DataFrame, feature_cols: tuple[str, ...]
    ) -> dict[float, np.ndarray]:
        codes = eval_df["stock_code"].astype(str).tolist()
        raw: dict[float, np.ndarray] = {}
        for q in self.quantiles:
            fallback = self._global_quantiles[q]
            raw[q] = np.array(
                [self._sku_quantiles.get(c, {}).get(q, fallback) for c in codes], dtype=float
            )
        return _enforce_monotonic_non_negative(raw, self.quantiles)


@dataclass
class RidgeQuantileModel:
    """Linear Ridge model on log1p(target) with chronologically calibrated residual quantiles."""

    quantiles: tuple[float, ...]
    alpha: float = 10.0
    name: str = "ridge_log_quantile"

    def __post_init__(self) -> None:
        self._pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=self.alpha)),
            ]
        )
        self._residual_quantiles: dict[float, float] = {}

    def fit(self, train_df: pd.DataFrame, feature_cols: tuple[str, ...]) -> None:
        ordered = train_df.sort_values("week_start").reset_index(drop=True)
        x_all = ordered[list(feature_cols)].to_numpy(dtype=float)
        y_all = np.log1p(ordered["target_sum"].to_numpy(dtype=float))

        # Calibrate residual spread on the last chronological 20% of unique training weeks.
        weeks = np.sort(ordered["week_start"].unique())
        if len(weeks) >= 10:
            split_week = weeks[int(len(weeks) * 0.8)]
            cal_mask = (ordered["week_start"] >= split_week).to_numpy()
            fit_mask = ~cal_mask
            self._pipe.fit(x_all[fit_mask], y_all[fit_mask])
            resid = y_all[cal_mask] - self._pipe.predict(x_all[cal_mask])
        else:
            self._pipe.fit(x_all, y_all)
            resid = y_all - self._pipe.predict(x_all)

        self._residual_quantiles = {q: float(np.quantile(resid, q)) for q in self.quantiles}
        # Refit point model on full purged training history after calibrating residual spread.
        self._pipe.fit(x_all, y_all)

    def predict(
        self, eval_df: pd.DataFrame, feature_cols: tuple[str, ...]
    ) -> dict[float, np.ndarray]:
        x_eval = eval_df[list(feature_cols)].to_numpy(dtype=float)
        mu_log = self._pipe.predict(x_eval)
        raw = {
            q: np.expm1(np.clip(mu_log + self._residual_quantiles[q], -2.0, 14.0))
            for q in self.quantiles
        }
        return _enforce_monotonic_non_negative(raw, self.quantiles)


@dataclass
class LightGBMQuantileModel:
    """Gradient-boosted quantile regression trained in log1p space for multi-scale SKUs."""

    quantiles: tuple[float, ...]
    params: dict[str, Any]
    seed: int = 42
    use_log1p: bool = True
    name: str = "lightgbm_quantile"

    def __post_init__(self) -> None:
        self._models: dict[float, lgb.LGBMRegressor] = {}

    def fit(self, train_df: pd.DataFrame, feature_cols: tuple[str, ...]) -> None:
        x_train = train_df[list(feature_cols)].to_numpy(dtype=float)
        y_raw = train_df["target_sum"].to_numpy(dtype=float)
        y_train = np.log1p(y_raw) if self.use_log1p else y_raw

        self._models = {}
        for q in self.quantiles:
            model = lgb.LGBMRegressor(
                objective="quantile",
                alpha=q,
                random_state=self.seed,
                verbose=-1,
                **self.params,
            )
            model.fit(x_train, y_train)
            self._models[q] = model

    def predict(
        self, eval_df: pd.DataFrame, feature_cols: tuple[str, ...]
    ) -> dict[float, np.ndarray]:
        x_eval = eval_df[list(feature_cols)].to_numpy(dtype=float)
        raw: dict[float, np.ndarray] = {}
        for q in self.quantiles:
            pred = np.asarray(self._models[q].predict(x_eval), dtype=float)
            raw[q] = np.expm1(np.clip(pred, -2.0, 14.0)) if self.use_log1p else pred
        return _enforce_monotonic_non_negative(raw, self.quantiles)


def build_models(
    protection_window: int,
    quantiles: tuple[float, ...],
    lgb_params: dict[str, Any],
    ridge_alpha: float,
    seed: int,
) -> list[QuantileModel]:
    """Instantiate the standard suite of comparison models."""
    return [
        MovingAvgNormalBaseline(protection_window=protection_window, quantiles=quantiles),
        EmpiricalSkuQuantileBaseline(quantiles=quantiles),
        RidgeQuantileModel(quantiles=quantiles, alpha=ridge_alpha),
        LightGBMQuantileModel(quantiles=quantiles, params=lgb_params, seed=seed, use_log1p=True),
    ]
