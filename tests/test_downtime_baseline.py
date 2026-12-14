"""Проверки статистик, цензурирования, fallback и масок оценки."""

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from telecom_ml.tasks.downtime_baseline import (
    detect,
    evaluation_affected,
    fit_baselines,
    fit_detector,
    km_quantile,
    predict_baselines,
    regression_metrics,
)


def training() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "station_id": [1, 1, 1, 1],
            "station_group": ["g"] * 4,
            "elapsed_min": [15, 15, 30, 30],
            "prediction_is_night": [False] * 4,
            "episode_id": ["a", "b", "a", "b"],
            "remaining_duration_min": [0, 20, 40, 60],
        }
    )


def features() -> pl.DataFrame:
    return training().select(
        "station_id", "station_group", "elapsed_min", "prediction_is_night"
    )


def test_conditional_medians_include_zero() -> None:
    p = predict_baselines(features(), fit_baselines(training(), min_episodes=2))
    assert p["B0"].to_list() == [10, 10, 50, 50]
    assert p["B2"].to_list() == [10, 10, 50, 50]
    assert p["B2_source"].to_list() == ["station_context"] * 4


def test_unique_episode_support_not_row_count() -> None:
    t = training().with_columns(pl.lit("a").alias("episode_id"))
    s = fit_baselines(t, min_episodes=2)
    assert s["level"].unique().to_list() == ["global"]
    assert predict_baselines(features(), s)["B2_source"].to_list() == ["global_age"] * 4


def test_unknown_targets_excluded() -> None:
    t = training().with_columns(
        pl.when(pl.col("episode_id") == "b")
        .then(None)
        .otherwise(pl.col("remaining_duration_min"))
        .alias("remaining_duration_min")
    )
    assert predict_baselines(features(), fit_baselines(t, 1))["B0"].to_list() == [
        0,
        0,
        40,
        40,
    ]


def test_unconfirmed_future_targets_cannot_change_fit() -> None:
    t = training().with_columns(
        (pl.col("episode_id") == "a").alias("regression_target_known")
    )
    changed = t.with_columns(
        pl.when(~pl.col("regression_target_known"))
        .then(99999)
        .otherwise(pl.col("remaining_duration_min"))
        .alias("remaining_duration_min")
    )
    assert not t.equals(changed)
    assert fit_baselines(t, 1).equals(fit_baselines(changed, 1))


def test_unseen_age_lower_age_and_no_history() -> None:
    f = features().head(2).with_columns(pl.Series("elapsed_min", [5, 1440]))
    p = predict_baselines(f, fit_baselines(training(), 2))
    assert p["B0"].to_list() == [None, 50]
    assert p["B2_source"].to_list() == ["unavailable", "global_lower_age"]


def test_unseen_station_group_fallback() -> None:
    f = features().with_columns(pl.lit(99).alias("station_id"))
    assert (
        predict_baselines(f, fit_baselines(training(), 2))["B2_source"].to_list()
        == ["group_context"] * 4
    )


def test_no_known_training_targets_produce_null_predictions() -> None:
    t = training().with_columns(
        pl.lit(None, dtype=pl.Int64).alias("remaining_duration_min")
    )
    predictions = predict_baselines(features(), fit_baselines(t, 2))
    for column in ["B0", "B1", "B2"]:
        assert predictions[column].null_count() == predictions.height


def test_forbidden_fields_rejected() -> None:
    with pytest.raises(ValueError, match="Запрещённые"):
        predict_baselines(training(), fit_baselines(training(), 2))


def test_validation_not_accepted_for_fit() -> None:
    with pytest.raises(ValueError, match="Train"):
        fit_baselines(training().with_columns(pl.lit("validation").alias("split")))


def test_frozen_statistics_future_targets_cannot_change_predictions() -> None:
    s = fit_baselines(training(), 2)
    f = features()
    before = s.clone()
    p = predict_baselines(f, s)
    future = training().with_columns(pl.lit(9999).alias("remaining_duration_min"))
    assert not training().equals(future)
    assert p.equals(predict_baselines(f, s))
    assert s.equals(before)


def test_km_ties_and_censoring() -> None:
    assert km_quantile(np.array([10, 10, 20]), np.array([True, False, True]), 0.5) == 20
    assert km_quantile(np.array([10, 20]), np.array([True, False]), 0.95) is None
    assert km_quantile(np.array([10, 20]), np.array([True, True]), 0.5) == 10


def test_km_all_censored_and_empty() -> None:
    assert km_quantile(np.array([10]), np.array([False]), 0.9) is None
    assert km_quantile(np.array([]), np.array([]), 0.9) is None


def episodes() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "station_id": [1, 1, 1],
            "episode_id": [1, 2, 3],
            "is_night": [False, False, True],
            "left_censored": [False] * 3,
            "right_censored": [False] * 3,
            "observed_duration_min": [15, 30, 60],
        }
    )


def test_detector_strict_exceedance() -> None:
    th = fit_detector(
        episodes(), pl.DataFrame({"station_id": [1], "station_group": ["g"]}), 2
    )
    f = pl.DataFrame(
        {"station_id": [1, 1], "start_hour": [12, 12], "elapsed_min": [30, 45]}
    )
    assert detect(f, th)["anomaly_p95"].to_list() == [False, True]


def test_detector_station_fallback_and_unavailable() -> None:
    cat = pl.DataFrame({"station_id": [1, 2], "station_group": ["g", "g"]})
    th = fit_detector(episodes(), cat, 2)
    assert (
        th.filter((pl.col("station_id") == 1) & pl.col("start_is_night"))[
            "source_p95"
        ].item()
        == "station"
    )
    th = fit_detector(
        episodes().with_columns(pl.lit(True).alias("right_censored")), cat, 2
    )
    assert th["threshold_p95"].null_count() == 4


def test_metrics_and_equal_episode_weighting() -> None:
    f = pl.DataFrame(
        {
            "episode_id": ["a", "a", "b"],
            "remaining_duration_min": [0, 0, 10],
            "p": [0, 0, 0],
        }
    )
    m = regression_metrics(f, "p")
    assert m["mae"] == pytest.approx(10 / 3)
    assert m["episode_mae"] == 5
    assert m["medae"] == 0
    assert m["rmse"] == pytest.approx(np.sqrt(100 / 3))


@pytest.mark.parametrize(
    ("end_min", "confirm_min", "expected"),
    [(0, 15, True), (-15, 0, False), (15, 30, True)],
)
def test_evaluation_confirmation_and_empty_target(
    end_min: int, confirm_min: int, expected: bool
) -> None:
    b = datetime(2014, 10, 11, 23)
    t = b + timedelta(minutes=end_min)
    f = pl.DataFrame(
        {
            "prediction_time": [t],
            "observed_end": [t],
            "silence_start": [t - timedelta(minutes=15)],
            "target_available_time": [b + timedelta(minutes=confirm_min)],
            "history_bins_7d": [1],
        }
    )
    assert evaluation_affected(f, b, b + timedelta(hours=1)).item() == expected
