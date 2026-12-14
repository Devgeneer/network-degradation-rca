"""Границы доступности, fallback и причинность на искусственной истории."""

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pyarrow as pa
import pytest

from telecom_ml.tasks.downtime import ActivityMatrices, build_activity
from telecom_ml.tasks.downtime_features import (
    FEATURE_COLUMNS,
    SERVICE_COLUMNS,
    TARGET_COLUMNS,
    make_prediction_samples,
    make_warmup_profile,
)

ORIGIN = datetime(2014, 6, 1)


def time(bin_index: int) -> datetime:
    return ORIGIN + timedelta(minutes=15 * bin_index)


def matrix(active: list[int]) -> ActivityMatrices:
    a = np.array([active], dtype=bool)
    return ActivityMatrices(
        np.array([10], dtype=np.int64), a.astype(np.int32), a.copy(), a
    )


def samples(
    m: ActivityMatrices, start: int = 4, stop: int | None = None
) -> pl.DataFrame:
    return make_prediction_samples(
        m,
        make_warmup_profile(m, ORIGIN, time(4)),
        ORIGIN,
        time(4),
        time(start),
        time(stop if stop is not None else m.activity.shape[1]),
        "synthetic",
        time(500),
        time(600),
    )


def test_multiple_candidates_and_reached_age() -> None:
    f = samples(matrix([1, 0, 1, 1] + [0] * 8 + [1] * 4))
    assert f["elapsed_min"].to_list() == [15, 30, 60, 120]
    assert f["prediction_time"].to_list() == [time(i) for i in [5, 6, 8, 12]]
    assert f["remaining_duration_min"].to_list() == [105, 90, 60, 0]
    assert f["target_available_time"].to_list() == [time(13)] * 4


def test_no_candidate_before_first_age() -> None:
    assert samples(matrix([1, 1, 1, 1, 0, 1]), stop=5).is_empty()


def test_left_censor_and_no_monitoring_before_first_activity() -> None:
    assert samples(matrix([0] * 12)).is_empty()
    f = samples(matrix([0] * 6 + [1, 0, 0, 1, 1, 1]))
    assert f["silence_start"].to_list() == [time(7)] * 2
    assert f["elapsed_min"].to_list() == [15, 30]


def test_right_censor_keeps_candidates_and_unknown_regression() -> None:
    f = samples(matrix([1] * 4 + [0] * 12))
    assert f.height == 4
    assert f["remaining_duration_min"].null_count() == f.height
    assert not f["regression_target_known"].any()
    assert f["observed_end"].to_list() == [time(16)] * f.height
    assert f["target_available_time"].null_count() == f.height


def test_censored_positive_and_insufficient_horizon() -> None:
    f = samples(matrix([1] * 4 + [0] * 12))
    first, last = f.row(0, named=True), f.row(-1, named=True)
    assert first["continues_60_min"] is True
    assert first["continues_120_min"] is True
    assert last["continues_60_min"] is True
    assert last["continues_120_min"] is None


@pytest.mark.parametrize("quiet_bins", [4, 8])
def test_binary_threshold_equality(quiet_bins: int) -> None:
    # Первая точка возраста 15м: остаток ровно h должен быть положительным.
    f = samples(matrix([1] * 4 + [0] * (quiet_bins + 1) + [1, 1]))
    r = f.row(0, named=True)
    assert r[f"continues_{quiet_bins * 15}_min"] is True
    assert r["remaining_duration_min"] == quiet_bins * 15


def test_zero_remaining_and_negative_binary() -> None:
    f = samples(matrix([1] * 4 + [0] + [1, 1]))
    r = f.row(0, named=True)
    assert r["remaining_duration_min"] == 0
    assert r["continues_60_min"] is False
    assert r["continues_120_min"] is False


def test_confirmation_exactly_at_split_boundary() -> None:
    m = matrix([1] * 4 + [0] * 2 + [1] * 6)
    unknown = samples(m, stop=6)
    known = samples(m, stop=7)
    assert unknown["remaining_duration_min"].null_count() == unknown.height
    assert known["remaining_duration_min"].to_list() == [15, 0]
    assert known["target_available_time"].to_list() == [time(7)] * 2


def test_split_crossing_preserves_age_and_id() -> None:
    m = matrix([1] * 4 + [0] * 12 + [1] * 4)
    train = samples(m, stop=10)
    val = samples(m, start=10, stop=20)
    assert train["remaining_duration_min"].null_count() == train.height
    assert train["observed_end"].max() == time(10)
    assert train["target_available_time"].null_count() == train.height
    assert val["elapsed_min"].to_list() == [120]
    assert (
        train["episode_id"].unique().to_list() == val["episode_id"].unique().to_list()
    )
    assert val["remaining_duration_min"].to_list() == [60]


def test_rolling_prefix_excludes_current_window_and_pre_monitoring() -> None:
    m = matrix([0, 0, 1, 1, 0, 0, 1, 1])
    f = samples(m)
    assert f["history_bins_24h"].to_list() == [3, 4]
    assert f["activity_share_24h"].to_list() == [2 / 3, 2 / 4]
    assert f["start_share_7d"].to_list() == [2 / 3, 2 / 4]


def test_rolling_window_is_bounded_to_24h() -> None:
    m = matrix([1] * 100 + [0, 0, 1, 1])
    f = samples(m)
    assert f["history_bins_24h"].to_list() == [96, 96]
    assert f["activity_share_24h"].to_list() == [95 / 96, 94 / 96]
    assert f["history_bins_7d"].to_list() == [101, 102]


def test_no_warmup_history_network_fallback() -> None:
    a = np.array([[1, 0, 1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 1, 0, 0, 1]], dtype=bool)
    m = ActivityMatrices(np.array([10, 99]), a.astype(np.int32), a.copy(), a)
    p = make_warmup_profile(m, ORIGIN, time(4))
    cold = p.filter(pl.col("station_id") == 99).row(0, named=True)
    assert cold["has_historical_profile"] is False
    assert cold["historical_activity_share"] is None
    assert cold["historical_episode_count"] == 0
    assert cold["historical_duration_source"] == "network"
    assert cold["historical_median_duration"] == 15
    assert cold["historical_fallback"] is True
    f = samples(m)
    assert f["station_id"].to_list() == [99, 99]


def test_fallback_unavailable_is_null_not_invented() -> None:
    p = make_warmup_profile(matrix([1] * 8), ORIGIN, time(4))
    assert p["historical_duration_source"].to_list() == ["unavailable"]
    assert p["historical_median_duration"].null_count() == 1


def test_profile_ignores_future_of_crossing_episode() -> None:
    a = matrix([1, 0, 1, 0] + [0] * 5 + [1] * 3)
    b = matrix([1, 0, 1, 0] + [1] * 8)
    assert make_warmup_profile(a, ORIGIN, time(4)).equals(
        make_warmup_profile(b, ORIGIN, time(4))
    )
    # Текущая пауза в конце Warm-up не участвует в исторической длительности.
    assert make_warmup_profile(a, ORIGIN, time(4))[
        "historical_episode_count"
    ].to_list() == [1]


def test_unique_objects_and_allowlist() -> None:
    f = samples(matrix([1] * 4 + [0] * 8 + [1] * 4))
    assert (
        f.unique(subset=["station_id", "silence_start", "prediction_time"]).height
        == f.height
    )
    assert not set(FEATURE_COLUMNS) & set(TARGET_COLUMNS + SERVICE_COLUMNS)
    assert set(f.columns) == set(FEATURE_COLUMNS + TARGET_COLUMNS + SERVICE_COLUMNS)
    assert "episode_id" not in FEATURE_COLUMNS
    assert not any("blackout" in c for c in FEATURE_COLUMNS)
    assert "observed_end" not in FEATURE_COLUMNS


def event_matrix(future_end: int, future_start: int) -> ActivityMatrices:
    rows = [(0, 1), (30, future_end), (future_start, future_start + 10)]
    table = pa.table(
        {
            "station_id": [10] * len(rows),
            "start_time": [ORIGIN + timedelta(minutes=s) for s, _ in rows],
            "end_time": [ORIGIN + timedelta(minutes=e) for _, e in rows],
        }
    )
    return build_activity(table.to_batches(), np.array([10]), ORIGIN, time(32))


def test_future_events_preserve_earlier_objects_and_features() -> None:
    # t=120м. До него одинаковые реальные события; последующие окончания различны.
    a = event_matrix(60, 150)
    b = event_matrix(60, 300)
    assert np.any(a.activity[:, 8:] != b.activity[:, 8:])
    fa, fb = samples(a), samples(b)
    past_a = fa.filter(pl.col("prediction_time") <= time(8))
    past_b = fb.filter(pl.col("prediction_time") <= time(8))
    assert past_a.height > 0
    assert past_a.select(*FEATURE_COLUMNS, "prediction_time", "silence_start").equals(
        past_b.select(*FEATURE_COLUMNS, "prediction_time", "silence_start")
    )
    assert not past_a["remaining_duration_min"].equals(past_b["remaining_duration_min"])


def test_validation_cannot_change_training_rows_or_targets() -> None:
    a = matrix([1] * 4 + [0] * 8 + [1] * 8)
    b = matrix([1] * 4 + [0] * 14 + [1] * 2)
    assert np.any(a.activity[:, 10:] != b.activity[:, 10:])
    assert samples(a, stop=10).equals(samples(b, stop=10))


def test_daily_schedule_after_first_day() -> None:
    f = samples(matrix([1] * 4 + [0] * 300))
    assert f["elapsed_min"].to_list() == [
        15,
        30,
        60,
        120,
        240,
        480,
        720,
        1440,
        2880,
        4320,
    ]


def test_blackout_masks_are_service_only_and_clipped() -> None:
    m = matrix([1] * 4 + [0] * 20)
    f = make_prediction_samples(
        m,
        make_warmup_profile(m, ORIGIN, time(4)),
        ORIGIN,
        time(4),
        time(4),
        time(10),
        "train",
        time(12),
        time(14),
    )
    assert not f["observed_interval_overlaps_blackout"].any()
    assert not f["prediction_in_blackout"].any()
