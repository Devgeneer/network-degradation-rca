"""Искусственные примеры активности и цензурирования, без реальных данных."""

from datetime import datetime, timedelta

import numpy as np
import pyarrow as pa
import pytest

from telecom_ml.tasks.downtime import (
    ActivityMatrices,
    build_activity,
    extract_silence_episodes,
)

START = datetime(2014, 9, 30, 23)
END = START + timedelta(hours=1)


def matrices(
    rows: list[tuple[int, int, int]], stations: tuple[int, ...] = (10,)
) -> ActivityMatrices:
    table = pa.table(
        {
            "station_id": pa.array([r[0] for r in rows], type=pa.int64()),
            "start_time": pa.array(
                [START + timedelta(minutes=r[1]) for r in rows], type=pa.timestamp("us")
            ),
            "end_time": pa.array(
                [START + timedelta(minutes=r[2]) for r in rows], type=pa.timestamp("us")
            ),
        }
    )
    return build_activity(
        table.to_batches(max_chunksize=1), np.array(stations), START, END
    )


@pytest.mark.parametrize(
    ("rows", "occupancy", "activity"),
    [
        ([(10, 2, 10)], [1, 0, 0, 0], [1, 0, 0, 0]),
        ([(10, 2, 25), (10, 5, 20)], [2, 2, 0, 0], [1, 1, 0, 0]),
        ([(10, 0, 15)], [1, 0, 0, 0], [1, 1, 0, 0]),
        ([(10, 15, 15)], [0, 0, 0, 0], [0, 1, 0, 0]),
        ([(-1, 0, 60)], [0, 0, 0, 0], [0, 0, 0, 0]),
        ([(10, -10, 10)], [1, 0, 0, 0], [1, 0, 0, 0]),
        ([(10, 50, 80)], [0, 0, 0, 1], [0, 0, 0, 1]),
        ([(10, 60, 75)], [0, 0, 0, 0], [0, 0, 0, 0]),
        ([], [0, 0, 0, 0], [0, 0, 0, 0]),
    ],
)
def test_activity_boundaries(
    rows: list[tuple[int, int, int]], occupancy: list[int], activity: list[int]
) -> None:
    result = matrices(rows)
    np.testing.assert_array_equal(result.occupancy[0], occupancy)
    np.testing.assert_array_equal(result.activity[0], activity)
    assert result.activity.dtype == np.bool_
    assert (result.occupancy >= 0).all()


def test_non_contiguous_station_mapping() -> None:
    result = matrices([(42, 0, 1), (10, 30, 31)], stations=(42, 10, 99))
    np.testing.assert_array_equal(result.station_ids, [10, 42, 99])
    np.testing.assert_array_equal(
        result.activity, [[0, 0, 1, 0], [1, 0, 0, 0], [0, 0, 0, 0]]
    )


def test_future_events_do_not_change_completed_windows() -> None:
    a = matrices([(10, 5, 80)])
    b = matrices([(10, 5, 120), (10, 60, 60), (10, 75, 90)])
    np.testing.assert_array_equal(a.activity, b.activity)
    np.testing.assert_array_equal(a.occupancy, b.occupancy)


@pytest.mark.parametrize(
    ("active", "expected"),
    [
        ([1, 0, 0, 1], [(1, 3, 30, False, False)]),
        ([1, 1, 1, 1], []),
        ([0, 0, 1, 1], [(0, 2, None, True, False)]),
        ([1, 1, 0, 0], [(2, 4, None, False, True)]),
        ([0, 0, 0, 0], [(0, 4, None, True, True)]),
        ([1, 0, 1, 0], [(1, 2, 15, False, False), (3, 4, None, False, True)]),
    ],
)
def test_episode_edges(
    active: list[int], expected: list[tuple[int, int, int | None, bool, bool]]
) -> None:
    frame = extract_silence_episodes(
        np.array([active], dtype=bool), np.array([10]), START, END
    )
    assert (
        frame.select(
            "start_bin", "stop_bin", "duration_min", "left_censored", "right_censored"
        ).rows()
        == expected
    )
    assert frame["observed_duration_min"].to_list() == [
        (r[1] - r[0]) * 15 for r in expected
    ]
    assert frame["n_quiet_bins"].sum() == active.count(0)
    assert frame["episode_id"].n_unique() == frame.height
    for row in frame.iter_rows(named=True):
        assert row["silence_start"] == START + timedelta(minutes=row["start_bin"] * 15)
        assert row["observed_end"] == START + timedelta(minutes=row["stop_bin"] * 15)
        assert row["is_night"]
        assert row["start_dayofweek"] == START.weekday()


def test_empty_station_population() -> None:
    result = build_activity([], np.array([], dtype=np.int64), START, END)
    assert result.activity.shape == (0, 4)
    assert extract_silence_episodes(
        result.activity, result.station_ids, START, END
    ).is_empty()


def test_negative_duration_rejected() -> None:
    with pytest.raises(ValueError, match="Отрицательная"):
        matrices([(10, 20, 10)])


def test_missing_catalog_station_rejected() -> None:
    with pytest.raises(ValueError, match="справочнике"):
        matrices([(99, 0, 10)])


def test_invalid_period_rejected() -> None:
    with pytest.raises(ValueError, match="Период"):
        build_activity([], np.array([10]), START, START + timedelta(minutes=16))


@pytest.mark.parametrize("elapsed", [15, 30])
def test_future_changes_preserve_internal_prefix(elapsed: int) -> None:
    """До внутренней границы t история одинакова, после неё реально различается."""
    past = [(10, 0, 3)]
    short = matrices([*past, (10, 5, elapsed + 1)])
    long = matrices([*past, (10, 5, 58), (10, elapsed + 5, 59)])
    prefix = elapsed // 15
    for name in ("activity", "occupancy", "has_start"):
        np.testing.assert_array_equal(
            getattr(short, name)[:, :prefix], getattr(long, name)[:, :prefix]
        )
    assert np.any(short.activity[:, prefix:] != long.activity[:, prefix:])
    assert np.any(short.occupancy[:, prefix:] != long.occupancy[:, prefix:])
    assert np.any(short.has_start[:, prefix:] != long.has_start[:, prefix:])
