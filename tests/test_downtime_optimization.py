"""Временной внутренний сплит и контракт изолированного эксперимента."""

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from telecom_ml.tasks.downtime_baseline import fit_baselines
from telecom_ml.tasks.downtime_features import FEATURE_COLUMNS
from telecom_ml.tasks.downtime_optimization import (
    configurations,
    confirmed_window,
    feature_frame,
    hybrid,
    keyed_predictions,
)

START = datetime(2014, 7, 1)
BOUNDARY = datetime(2014, 9, 1)


def examples() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "station_id": [1] * 5,
            "station_group": ["g"] * 5,
            "elapsed_min": [30] * 5,
            "prediction_is_night": [False] * 5,
            "episode_id": ["a", "b", "c", "d", "e"],
            "prediction_time": [BOUNDARY - timedelta(hours=2)] * 4 + [BOUNDARY],
            "target_available_time": [
                BOUNDARY - timedelta(minutes=1),
                BOUNDARY,
                BOUNDARY + timedelta(minutes=1),
                None,
                BOUNDARY + timedelta(hours=1),
            ],
            "remaining_duration_min": [1, 2, 900, None, 999],
            "regression_target_known": [True, True, True, False, True],
            "split": ["train"] * 5,
        }
    )


def test_inner_training_confirmation_inclusive() -> None:
    f = confirmed_window(examples(), START, BOUNDARY)
    assert isinstance(f, pl.DataFrame)
    assert f["episode_id"].to_list() == ["a", "b"]
    assert f["target_available_time"].max() == BOUNDARY


def test_lazy_and_eager_temporal_filter_agree() -> None:
    f = confirmed_window(examples().lazy(), START, BOUNDARY)
    assert isinstance(f, pl.LazyFrame)
    expected = confirmed_window(examples(), START, BOUNDARY)
    assert isinstance(expected, pl.DataFrame)
    assert f.collect().equals(expected)


def test_september_cannot_affect_inner_b2() -> None:
    a = confirmed_window(examples(), START, BOUNDARY)
    changed = examples().with_columns(
        pl.when(pl.col("target_available_time") > BOUNDARY)
        .then(99999)
        .otherwise(pl.col("remaining_duration_min"))
        .alias("remaining_duration_min")
    )
    b = confirmed_window(changed, START, BOUNDARY)
    assert isinstance(a, pl.DataFrame)
    assert isinstance(b, pl.DataFrame)
    assert fit_baselines(a, 1).equals(fit_baselines(b, 1))
    assert (
        fit_baselines(a, 1).filter(pl.col("level") == "global")["prediction"].item()
        == 1.5
    )


def test_september_validation_only_confirmed_by_october() -> None:
    f = confirmed_window(examples(), BOUNDARY, datetime(2014, 10, 1))
    assert isinstance(f, pl.DataFrame)
    assert f["episode_id"].to_list() == ["e"]


@pytest.mark.parametrize("alpha", [0.25, 0.5, 0.75, 1.0])
def test_fixed_hybrid(alpha: float) -> None:
    p = hybrid(np.array([0.0, 20]), np.array([10.0, 0]), alpha)
    np.testing.assert_array_equal(p, [10 * (1 - alpha), 20 * alpha])
    assert np.isfinite(p).all()
    assert np.all(p >= 0)


@pytest.mark.parametrize("values", [[np.nan], [np.inf], [-1.0]])
def test_invalid_predictions_rejected(values: list[float]) -> None:
    with pytest.raises(ValueError, match="конечными"):
        hybrid(np.array(values), np.array([1.0]), 0.5)


def test_keys_and_unknown_targets_preserved() -> None:
    f = examples()
    out = keyed_predictions(f, np.ones(f.height))
    assert out.height == f.height
    assert out["episode_id"].to_list() == f["episode_id"].to_list()
    assert f["remaining_duration_min"].null_count() == 1
    with pytest.raises(ValueError, match="ключи"):
        keyed_predictions(pl.concat([f, f]), np.ones(2 * f.height))


def test_feature_allowlist_and_fixed_experiment_budget() -> None:
    f = pl.DataFrame({c: [1] for c in FEATURE_COLUMNS}).with_columns(
        pl.lit(999).alias("remaining_duration_min")
    )
    assert feature_frame(f).columns == list(FEATURE_COLUMNS)
    assert "remaining_duration_min" not in feature_frame(f).columns
    params = configurations(42)
    assert list(params) == ["control", "E1", "E2", "E3", "E4"]
    assert params["control"]["iterations"] == 600
    assert all(p["iterations"] <= 1000 for p in params.values())
    assert all(p["allow_writing_files"] is False for p in params.values())
