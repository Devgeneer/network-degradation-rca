"""Контракт признаков, небольшой CatBoost и ключевое соединение интерфейса."""

from datetime import datetime, timedelta
from pathlib import Path
from typing import cast

import numpy as np
import polars as pl
import pytest
from catboost import CatBoostRegressor

from telecom_ml.tasks.downtime_features import FEATURE_COLUMNS
from telecom_ml.tasks.downtime_model import (
    CAT_COLUMNS,
    FORECAST_COLUMNS,
    assemble_predictions,
    fit_or_load,
    known_rows,
    model_parameters,
    predict_remaining,
    prepare_features,
)


def features(n: int = 12) -> pl.DataFrame:
    data = {
        c: (np.arange(n) % 4).astype(float)
        for c in FEATURE_COLUMNS
        if c not in CAT_COLUMNS
    }
    return (
        pl.DataFrame(data)
        .with_columns(
            pl.Series("station_id", np.arange(n) % 3),
            pl.lit("Средние").alias("station_group"),
            pl.lit("station").alias("historical_duration_source"),
        )
        .select(FEATURE_COLUMNS)
    )


def test_allowlist_order_and_categories() -> None:
    f = prepare_features(features().select(list(reversed(FEATURE_COLUMNS))))
    assert f.columns.to_list() == list(FEATURE_COLUMNS)
    for c in CAT_COLUMNS:
        assert all(isinstance(v, str) for v in f[c])


@pytest.mark.parametrize("mode", ["extra", "missing"])
def test_forbidden_or_missing_features(mode: str) -> None:
    f = (
        features().with_columns(pl.lit(1).alias("remaining_duration_min"))
        if mode == "extra"
        else features().drop("elapsed_min")
    )
    with pytest.raises(ValueError, match="FEATURE_COLUMNS"):
        prepare_features(f)


def test_missing_values_identical_preprocessing() -> None:
    f = features().with_columns(
        pl.lit(None, dtype=pl.String).alias("station_group"),
        pl.lit(None, dtype=pl.Float64).alias("historical_median_duration"),
    )
    a, b = prepare_features(f), prepare_features(f.clone())
    assert a.equals(b)
    assert a["station_group"].to_list() == ["__MISSING__"] * 12
    assert a["historical_median_duration"].isna().all()


def test_unknown_fit_targets_excluded() -> None:
    f = features(3).with_columns(
        pl.Series("remaining_duration_min", [None, 0, 10]),
        pl.Series("regression_target_known", [False, True, False]),
    )
    assert known_rows(f)["remaining_duration_min"].to_list() == [0]


def test_small_training_serialization_and_cache(tmp_path: Path) -> None:
    f = features().with_columns(
        pl.Series("remaining_duration_min", list(range(12))),
        pl.lit(True).alias("regression_target_known"),
    )
    params = model_parameters(42, 1)
    params.update(iterations=5, depth=2, early_stopping_rounds=2)
    model, metadata = fit_or_load(f, f, tmp_path, params, {"synthetic": "v1"})
    restored, _ = fit_or_load(f, f, tmp_path, params, {"synthetic": "v1"})
    np.testing.assert_array_equal(
        predict_remaining(model, features()), predict_remaining(restored, features())
    )
    assert metadata["train_rows"] == 12
    with pytest.raises(ValueError, match="устарела"):
        fit_or_load(f, f, tmp_path, params, {"synthetic": "v2"})


def test_negative_predictions_clipped() -> None:
    class Fake:
        def predict(self, data: object) -> np.ndarray:
            return np.array([-3.0, 2.0])

    p = predict_remaining(cast(CatBoostRegressor, Fake()), features(2))
    np.testing.assert_array_equal(p, [0, 2])


def interface_data() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    t = datetime(2014, 10, 1, 1)
    samples = pl.DataFrame(
        {
            "station_id": [1, 2],
            "episode_id": ["1:2", "2:3"],
            "station_group": ["g", "g"],
            "prediction_time": [t, t],
            "silence_start": [t - timedelta(minutes=30)] * 2,
            "elapsed_min": [30, 30],
            "remaining_duration_min": [None, 0],
            "regression_target_known": [False, True],
            "observed_remaining_min": [60, 0],
            "observed_end": [t + timedelta(minutes=60), t],
            "target_available_time": [None, t + timedelta(minutes=15)],
            "continues_60_min": [True, False],
            "continues_120_min": [None, False],
            "continues_60_known": [True, True],
            "continues_120_known": [False, True],
            "prediction_in_blackout": [False, False],
            "history_bins_7d": [2, 2],
        }
    )
    keys = samples.select("station_id", "episode_id", "prediction_time")
    base = keys.with_columns(
        *[
            pl.lit("station").alias(c)
            if "source" in c
            else pl.lit(False).alias(c)
            if c.startswith("anomaly")
            else pl.lit(100.0).alias(c)
            for c in FORECAST_COLUMNS
            if c != "predicted_remaining_min"
        ]
    )
    predictions = keys.with_columns(pl.Series("predicted_remaining_min", [10.0, 20.0]))
    return samples, base.reverse(), predictions.reverse()


def test_output_key_join_preserves_unknown_targets() -> None:
    samples, base, pred = interface_data()
    out = assemble_predictions(
        samples, base, pred, datetime(2014, 10, 11), datetime(2014, 10, 12)
    )
    assert out.height == 2
    assert out["predicted_remaining_min"].to_list() == [10, 20]
    assert out["remaining_duration_min"].to_list() == [None, 0]
    assert out.width == 28
    assert "evaluation_affected" in out.columns


@pytest.mark.parametrize("mode", ["duplicates", "missing", "invalid_prediction"])
def test_invalid_output_contract_rejected(mode: str) -> None:
    samples, base, pred = interface_data()
    if mode == "duplicates":
        base = pl.concat([base, base])
    if mode == "missing":
        base = base.head(1)
    if mode == "invalid_prediction":
        pred = pred.with_columns(pl.lit(-1.0).alias("predicted_remaining_min"))
    with pytest.raises(ValueError, match=r"ключи|Набор|прогноз"):
        assemble_predictions(
            samples, base, pred, datetime(2014, 10, 11), datetime(2014, 10, 12)
        )
