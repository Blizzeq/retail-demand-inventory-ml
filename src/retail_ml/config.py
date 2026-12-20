"""Typed configuration loader for YAML experiment configs."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class DataConfig:
    url: str
    raw_dir: Path
    processed_dir: Path
    weekly_panel_path: Path
    audit_path: Path
    drop_incomplete_last_week: bool
    excluded_stock_codes: tuple[str, ...]


@dataclass(frozen=True)
class CohortConfig:
    min_active_weeks: int
    min_total_units: int
    max_skus: int


@dataclass(frozen=True)
class ProblemConfig:
    review_period_weeks: int
    lead_time_weeks: int
    eval_weeks: int
    refit_every_weeks: int
    holding_cost_per_unit: float
    stockout_cost_per_unit: float
    quantiles: tuple[float, ...]
    target_quantile: float

    @property
    def protection_window_weeks(self) -> int:
        return self.review_period_weeks + self.lead_time_weeks

    @property
    def critical_fractile(self) -> float:
        return self.stockout_cost_per_unit / (
            self.stockout_cost_per_unit + self.holding_cost_per_unit
        )


@dataclass(frozen=True)
class ModelsConfig:
    lightgbm: dict[str, Any] = field(default_factory=dict)
    ridge: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SimulationConfig:
    initial_cover_weeks: float
    sensitivity_ratios: tuple[float, ...]
    sensitivity_lead_times: tuple[int, ...]
    sweep_quantiles: tuple[float, ...] = (0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)


@dataclass(frozen=True)
class MonitoringConfig:
    reference_weeks: int
    current_weeks: int
    psi_warn_threshold: float
    psi_alert_threshold: float
    coverage_tolerance: float
    reports_dir: Path
    figures_dir: Path


@dataclass(frozen=True)
class AppConfig:
    seed: int
    data: DataConfig
    cohort: CohortConfig
    problem: ProblemConfig
    models: ModelsConfig
    simulation: SimulationConfig
    monitoring: MonitoringConfig


def _require_mapping(raw: dict[str, Any], key: str) -> dict[str, Any]:
    val = raw.get(key)
    if not isinstance(val, dict):
        raise ValueError(f"Expected mapping for config section '{key}'")
    return val


def load_config(path: str | Path) -> AppConfig:
    """Load and validate an AppConfig from a YAML file."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"Config at {cfg_path} must be a YAML mapping")

    d = _require_mapping(raw, "data")
    c = _require_mapping(raw, "cohort")
    p = _require_mapping(raw, "problem")
    m = _require_mapping(raw, "models")
    s = _require_mapping(raw, "simulation")
    mon = _require_mapping(raw, "monitoring")

    quantiles = tuple(float(q) for q in p["quantiles"])
    target_q = float(p["target_quantile"])
    if not all(0.0 < q < 1.0 for q in quantiles):
        raise ValueError("All quantiles must lie strictly in (0, 1)")
    if target_q not in quantiles:
        raise ValueError(f"target_quantile {target_q} must be present in quantiles {quantiles}")

    h = float(p["holding_cost_per_unit"])
    b = float(p["stockout_cost_per_unit"])
    if h <= 0.0 or b <= 0.0:
        raise ValueError("Holding and stockout costs must be strictly positive")

    return AppConfig(
        seed=int(raw.get("seed", 42)),
        data=DataConfig(
            url=str(d["url"]),
            raw_dir=Path(d["raw_dir"]),
            processed_dir=Path(d["processed_dir"]),
            weekly_panel_path=Path(d["weekly_panel_path"]),
            audit_path=Path(d["audit_path"]),
            drop_incomplete_last_week=bool(d.get("drop_incomplete_last_week", True)),
            excluded_stock_codes=tuple(str(x).upper().strip() for x in d["excluded_stock_codes"]),
        ),
        cohort=CohortConfig(
            min_active_weeks=int(c["min_active_weeks"]),
            min_total_units=int(c["min_total_units"]),
            max_skus=int(c["max_skus"]),
        ),
        problem=ProblemConfig(
            review_period_weeks=int(p["review_period_weeks"]),
            lead_time_weeks=int(p["lead_time_weeks"]),
            eval_weeks=int(p["eval_weeks"]),
            refit_every_weeks=int(p["refit_every_weeks"]),
            holding_cost_per_unit=h,
            stockout_cost_per_unit=b,
            quantiles=quantiles,
            target_quantile=target_q,
        ),
        models=ModelsConfig(
            lightgbm=dict(m.get("lightgbm", {})),
            ridge=dict(m.get("ridge", {})),
        ),
        simulation=SimulationConfig(
            initial_cover_weeks=float(s["initial_cover_weeks"]),
            sensitivity_ratios=tuple(float(r) for r in s["sensitivity_ratios"]),
            sensitivity_lead_times=tuple(int(lt) for lt in s["sensitivity_lead_times"]),
            sweep_quantiles=tuple(
                float(q)
                for q in s.get("sweep_quantiles", (0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95))
            ),
        ),
        monitoring=MonitoringConfig(
            reference_weeks=int(mon["reference_weeks"]),
            current_weeks=int(mon["current_weeks"]),
            psi_warn_threshold=float(mon["psi_warn_threshold"]),
            psi_alert_threshold=float(mon["psi_alert_threshold"]),
            coverage_tolerance=float(mon["coverage_tolerance"]),
            reports_dir=Path(mon["reports_dir"]),
            figures_dir=Path(mon["figures_dir"]),
        ),
    )
