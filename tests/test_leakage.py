"""Leakage tests guaranteeing causal features, purged splits, and causal cohort selection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from retail_ml.features.build import (
    FEATURE_COLUMNS,
    build_dense_panel,
    build_features,
    make_walk_forward_origins,
    purged_train_mask,
    select_cohort,
)

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "synthetic_weekly.csv"


def _load_fixture() -> pd.DataFrame:
    df = pd.read_csv(FIXTURE_PATH)
    df["week_start"] = pd.to_datetime(df["week_start"])
    return df


def test_future_mutation_leaves_features_bit_identical() -> None:
    raw = _load_fixture()
    skus = sorted(raw["stock_code"].unique().tolist())
    dense = build_dense_panel(raw, skus)

    weeks = sorted(dense["week_start"].unique())
    cutoff_week = weeks[30]

    mutated = dense.copy()
    future_mask = mutated["week_start"] > cutoff_week
    mutated.loc[future_mask, "quantity"] = mutated.loc[future_mask, "quantity"] * 17.0 + 999.0
    mutated.loc[future_mask, "revenue"] = mutated.loc[future_mask, "revenue"] * 23.0 + 5000.0
    mutated.loc[future_mask, "n_invoices"] = mutated.loc[future_mask, "n_invoices"] + 50
    mutated.loc[future_mask, "n_customers"] = mutated.loc[future_mask, "n_customers"] + 40
    mutated.loc[future_mask, "avg_unit_price"] = mutated.loc[future_mask, "avg_unit_price"] * 9.0

    feat_orig = build_features(dense, protection_window=2)
    feat_mut = build_features(mutated, protection_window=2)

    check_orig = feat_orig.loc[feat_orig["week_start"] <= cutoff_week, list(FEATURE_COLUMNS)]
    check_mut = feat_mut.loc[feat_mut["week_start"] <= cutoff_week, list(FEATURE_COLUMNS)]

    np.testing.assert_array_equal(
        check_orig.to_numpy(dtype=float),
        check_mut.to_numpy(dtype=float),
    )

    # Confirm future targets at cutoff_week DID change (proving the mutation test has teeth).
    t_orig = feat_orig.loc[feat_orig["week_start"] == cutoff_week, "target_sum"].to_numpy()
    t_mut = feat_mut.loc[feat_mut["week_start"] == cutoff_week, "target_sum"].to_numpy()
    assert not np.allclose(t_orig, t_mut)


def test_purged_train_mask_blocks_target_overlap() -> None:
    raw = _load_fixture()
    skus = sorted(raw["stock_code"].unique().tolist())
    dense = build_dense_panel(raw, skus)
    pw = 2
    feats = build_features(dense, protection_window=pw)

    weeks = pd.DatetimeIndex(sorted(dense["week_start"].unique()))
    origins = make_walk_forward_origins(weeks, eval_weeks=12, protection_window=pw)

    for cutoff in origins:
        mask = purged_train_mask(feats, cutoff, protection_window=pw)
        train_weeks = feats.loc[mask, "week_start"]
        assert not train_weeks.empty
        max_target_end = train_weeks.max() + pd.Timedelta(days=7 * pw)
        assert max_target_end <= cutoff

        # Rows strictly inside the purge gap must be excluded.
        gap_mask = (feats["week_start"] > cutoff - pd.Timedelta(days=7 * pw)) & (
            feats["week_start"] <= cutoff
        )
        assert not mask.loc[gap_mask].any()


def test_cohort_selection_ignores_future_spike() -> None:
    raw = _load_fixture()
    weeks = sorted(raw["week_start"].unique())
    cutoff = weeks[30]

    base_cohort = select_cohort(
        raw, train_end_week=cutoff, min_active_weeks=10, min_total_units=50, max_skus=6
    )

    future_spike = raw.copy()
    future_spike.loc[future_spike["week_start"] > cutoff, "quantity"] = 1_000_000.0
    spike_cohort = select_cohort(
        future_spike, train_end_week=cutoff, min_active_weeks=10, min_total_units=50, max_skus=6
    )
    assert base_cohort == spike_cohort
